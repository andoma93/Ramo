"""Optional single-token Qwen3 MoE gate, up and SwiGLU on MLX Metal."""

from functools import lru_cache

import mlx.core as mx
import numpy as np
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwiGLU


# One SIMD group consumes two rows from each projection. Match MLX 0.33's
# affine gather reduction order (16 features per lane, 4 consecutive tiles).
# Gate and up weights stay in their original tables. The kernel emits the
# activation and checked slot IDs for the native down projection.
_HEADER = """
inline float ramo_dot16(uint low, uint high, thread const float4 *v) {
    ushort4 q = as_type<ushort4>(uint2(low, high));
    float r = 0;
    for (int j = 0; j < 4; ++j) {
        r += v[j].x * (q[j] & 15) + v[j].y * (q[j] & 240) +
             v[j].z * (q[j] & 3840) + v[j].w * (q[j] & 61440);
    }
    return r;
}
"""

_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint pick = thread_position_in_grid.y;
    uint row = (thread_position_in_grid.x >> 5) * 2;
    uint slot = uint(slots[pick]);
    bool valid = slot < uint(gw_shape[0]);
    if (!valid) slot = 0;
    if (thread_position_in_grid.x == 0) checked[pick] = slot;
    size_t base = size_t(slot) * 768 + row;
    float2 gate = 0, up = 0;
    for (uint tile = 0; tile < 4; ++tile) {
        uint pos = tile * 512 + lane * 16;
        float4 v[4];
        float sum = 0;
        for (uint j = 0; j < 4; ++j) {
            uint i = pos + 4 * j;
            float4 a = float4(hidden[i], hidden[i+1], hidden[i+2], hidden[i+3]);
            sum += a.x + a.y + a.z + a.w;
            v[j] = a * float4(1, 0.0625f, 0.00390625f, 0.000244140625f);
        }
        for (uint j = 0; j < 2; ++j) {
            size_t w = (base + j) * 256 + pos / 8;
            size_t g = (base + j) * 32 + pos / 64;
            float gd = ramo_dot16(gw[w], gw[w+1], v);
            float ud = ramo_dot16(uw[w], uw[w+1], v);
            gate[j] += float(gs[g]) * gd + sum * float(gb[g]);
            up[j] += float(us[g]) * ud + sum * float(ub[g]);
        }
    }
    for (uint j = 0; j < 2; ++j) {
        T g = T(simd_sum(gate[j]));
        T u = T(simd_sum(up[j]));
        if (lane == 0) {
            auto tail = 1 / (1 + metal::precise::exp(metal::abs(g)));
            T sigmoid = T(g < 0 ? tail : 1 - tail);
            out[pick * 768 + row + j] = valid ? T(T(g * sigmoid) * u) : T(NAN);
        }
    }
"""


@lru_cache(maxsize=2)
def _kernel(full):
    # MLX encodes inputs with fewer than eight elements in constant memory.
    # Keep both signatures cached when a mixed route is split into two calls.
    return mx.fast.metal_kernel(
        name="ramo_q4_swiglu" if full else "ramo_q4_swiglu_partial",
        input_names=["hidden", "slots", "gw", "gs", "gb", "uw", "us", "ub"],
        output_names=["out", "checked"], header=_HEADER, source=_SOURCE,
    )


def _compatible(bank):
    if type(bank) is not SwitchGLU or type(bank.activation) is not SwiGLU:
        return False
    gate = bank.gate_proj
    if type(gate) is not QuantizedSwitchLinear or "weight" not in gate or gate.weight.ndim != 3:
        return False
    n = gate.weight.shape[0]
    for proj, rows, width in ((gate, 768, 2048), (bank.up_proj, 768, 2048), (bank.down_proj, 2048, 768)):
        if (type(proj) is not QuantizedSwitchLinear or proj.mode != "affine" or proj.bits != 4
                or proj.group_size != 64 or "bias" in proj or proj.global_scale is not None):
            return False
        for name, dtype, columns in (("weight", mx.uint32, width // 8),
                                     ("scales", mx.bfloat16, width // 64),
                                     ("biases", mx.bfloat16, width // 64)):
            array = proj.get(name)
            if array is None or array.dtype != dtype or array.shape != (n, rows, columns):
                return False
    return n > 0


def _activate(g, u, x, indices):
    k = indices.shape[-1]
    return _kernel(k == 8)(
        inputs=[x, indices, g["weight"], g["scales"], g["biases"], u["weight"], u["scales"], u["biases"]],
        template=[("T", mx.bfloat16)], grid=(384 * 32, k, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, k, 1, 768), indices.shape], output_dtypes=[mx.bfloat16, mx.uint32],
    )


def bind_experts(bank):
    """Validate a bound pool once. Rebind after changing its layout or capacity."""
    if (not mx.metal.is_available() or mx.default_device() != mx.gpu
            or not hasattr(mx.fast, "metal_kernel") or not _compatible(bank)):
        return None
    # Capture projection modules only. When the pool drops the nine weight
    # entries on resize, this closure retains no references to those arrays.
    gate, up, down = bank.gate_proj, bank.up_proj, bank.down_proj

    def run(x, indices):
        if (x.shape != (1, 1, 2048) or x.dtype != mx.bfloat16
                or not isinstance(indices, (np.ndarray, mx.array)) or indices.ndim != 3
                or indices.shape[:2] != (1, 1) or not 1 <= indices.shape[-1] <= 8):
            return None
        if isinstance(indices, np.ndarray):
            if indices.dtype not in (np.int32, np.uint32):
                return None
            slots = indices.tolist()[0][0]
            if min(slots) < 0 or max(slots) >= gate["weight"].shape[0]:
                raise ValueError("Expert slot outside the shared pool.")
            indices = mx.array(indices, dtype=mx.uint32)
        elif indices.dtype == mx.int32:
            indices = indices.astype(mx.uint32)
        elif indices.dtype != mx.uint32:
            return None
        # Keep device-only indices on the GPU. The guarded kernel emits bounded
        # indices for down_proj and a NaN activation for any invalid route.
        hidden, checked = _activate(gate, up, x, indices)
        return down(hidden, checked).squeeze(-2)

    return run


def fused_experts(bank, x, indices):
    """Return one routed BF16 batch, or None to use the ordinary SwitchGLU."""
    run = bind_experts(bank)
    return run(x, indices) if run is not None else None
