"""Local optional adapters. One fixed untrained model, no network or remote paths."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

MODEL = "ramo-tiny-llama-v1"
DIM, HEADS, FFN, LAYERS, VOCAB = 64, 2, 128, 2, 64
EPS = 1e-5
DEFAULT = [1, 2, 17, 26, 19, 40, 4, 17]


def weights(np):
    rng = np.random.default_rng(42)
    values = {}

    def matrix(name, rows, cols=DIM):
        values[name + ".weight"] = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.035)

    matrix("token_embd", VOCAB)
    matrix("output", VOCAB)
    values["output_norm.weight"] = np.ones(DIM, dtype=np.float32)
    for i in range(LAYERS):
        prefix = f"blk.{i}."
        for name in ("attn_norm", "ffn_norm"):
            values[prefix + name + ".weight"] = np.ones(DIM, dtype=np.float32)
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            matrix(prefix + name, DIM)
        matrix(prefix + "ffn_gate", FFN)
        matrix(prefix + "ffn_up", FFN)
        matrix(prefix + "ffn_down", DIM, FFN)
    return values


def forward(xp, weights, tokens):
    """FP32 Llama forward pass shared by NumPy and MLX for typed token IDs."""
    n = len(tokens)
    d = DIM // HEADS
    f = xp.float32
    w = {k: xp.array(v) for k, v in weights.items()}
    x = w["token_embd.weight"][xp.array(tokens)]
    pos = xp.arange(n, dtype=f)
    phase = pos[:, None] * xp.exp(-9.210340371976184 * xp.arange(0, d, 2, dtype=f) / d)
    cos, sin = xp.cos(phase), xp.sin(phase)
    mask = xp.where(pos[:, None] < pos[None, :], xp.array(-1e9, dtype=f), xp.array(0, dtype=f))

    def rms(h, name):
        return h / xp.sqrt(xp.mean(h * h, axis=-1, keepdims=True) + EPS) * w[name + ".weight"]

    def rotate(h):
        a, b = h[..., ::2], h[..., 1::2]
        return xp.stack((a * cos - b * sin, b * cos + a * sin), axis=-1).reshape(HEADS, n, d)

    for i in range(LAYERS):
        prefix = f"blk.{i}."

        def project(h, key):
            return h @ w[prefix + key + ".weight"].T

        h = rms(x, prefix + "attn_norm")
        q, k, v = [project(h, "attn_" + key).reshape(n, HEADS, d).transpose(1, 0, 2)
                   for key in ("q", "k", "v")]
        scores = rotate(q) @ rotate(k).transpose(0, 2, 1) / (d ** 0.5) + mask
        attn = xp.exp(scores - xp.max(scores, axis=-1, keepdims=True))
        mix = (attn / xp.sum(attn, axis=-1, keepdims=True)) @ v
        x = x + project(mix.transpose(1, 0, 2).reshape(n, DIM), "attn_output")
        h = rms(x, prefix + "ffn_norm")
        gate = project(h, "ffn_gate")
        x = x + project(gate / (1 + xp.exp(-gate)) * project(h, "ffn_up"), "ffn_down")
    return rms(x, "output_norm") @ w["output.weight"].T


def llama_cpu(values, tokens):
    import gguf
    import llama_cpp

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "fixture.gguf"
        writer = gguf.GGUFWriter(path, "llama")
        writer.add_name(MODEL)
        writer.add_context_length(256)
        writer.add_embedding_length(DIM)
        writer.add_block_count(LAYERS)
        writer.add_feed_forward_length(FFN)
        writer.add_head_count(HEADS)
        writer.add_head_count_kv(HEADS)
        writer.add_rope_dimension_count(DIM // HEADS)
        writer.add_rope_freq_base(10000.0)
        writer.add_layer_norm_rms_eps(EPS)
        writer.add_tokenizer_model("llama")
        writer.add_token_list(["<unk>", "<s>", "</s>"] + [f"id{i}" for i in range(3, VOCAB)])
        writer.add_token_types([2, 3, 3] + [1] * (VOCAB - 3))
        writer.add_token_scores([0.0] * VOCAB)
        writer.add_bos_token_id(1)
        writer.add_eos_token_id(2)
        writer.add_unk_token_id(0)
        for name, value in values.items():
            writer.add_tensor(name, value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        model = llama_cpp.Llama(model_path=str(path), n_ctx=256, n_batch=64, logits_all=True,
                             n_gpu_layers=0, offload_kqv=False, op_offload=False,
                             n_threads=1, n_threads_batch=1, verbose=False)
        try:
            model.eval(tokens)
            return model.scores[:len(tokens)].copy()
        finally:
            model.close()


def probe(backend, gpu, tokens):
    import numpy as np
    values = weights(np)
    expected = forward(np, values, tokens)
    if backend == "llama":
        actual = llama_cpu(values, tokens)
    else:
        import mlx.core as mx
        if gpu and not mx.metal.is_available():
            raise SystemExit("Metal is unavailable.")
        with mx.stream(mx.gpu if gpu else mx.cpu):
            result = forward(mx, values, tokens)
            mx.eval(result)
            actual = np.asarray(result)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise SystemExit("Invalid model result.")
    delta = float(np.max(np.abs(actual - expected)))
    ids = actual.argmax(-1)
    exact = bool(np.array_equal(ids, expected.argmax(-1)))
    print(json.dumps(dict(model=MODEL, backend=backend, gpu=gpu, max_abs_error=delta,
                          top1_match=exact, predictions=ids.tolist())))
    # llama.cpp may use lower precision for intermediate attention buffers.
    if not exact or delta > 0.001:
        raise SystemExit("Reference mismatch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=[MODEL])
    parser.add_argument("--backend", required=True, choices=["mlx", "llama"])
    parser.add_argument("--cpu", action="store_true", required=True, help="Allow local CPU reference and execution")
    parser.add_argument("--gpu", action="store_true", help="Allow MLX to use Metal for this run")
    parser.add_argument("--tokens", type=int, nargs="+", default=DEFAULT)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpu and args.backend != "mlx":
        parser.error("The llama.cpp prototype is CPU only.")
    if not 1 <= len(args.tokens) <= 64 or not all(0 <= i < VOCAB for i in args.tokens):
        parser.error("Use 1–64 token IDs between 0 and 63.")
    if args.worker:
        return probe(args.backend, args.gpu, args.tokens)
    try:
        job = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--worker", *sys.argv[1:]],
                             timeout=60, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        parser.error("The local worker exceeded 60 seconds.")
    raise SystemExit(job.returncode)


if __name__ == "__main__":
    main()
