// Qwen3 4-bit public benchmark only. No peer can select a kernel or supply
// shader code. The loader has already verified the full checkpoint.
namespace prefill {
inline bool needsAlignment() {
    const auto& info = mx::device_info(mx::Device::gpu);
    auto entry = info.find("device_name");
    if (entry == info.end()) return false;
    auto model = std::get_if<std::string>(&entry->second);
    return model && *model == "Apple M2 Pro";
}

// Match the arithmetic of the MLX 0.33 affine wide projection. In particular,
// the order of the FP32 partial sums affects BF16 rounding and expert routing.
// K is the input width, N the output width. Each packed word has eight weights.
inline mx::array wide(const mx::array& x, const mx::array& w,
                      const mx::array& scales, const mx::array& biases) {
    const int k = x.shape(-1), n = w.shape(0), rows = x.shape(1);
    require((k == 2048 || k == 4096) && n > 0 && n <= 4096 && n % 8 == 0 &&
            rows >= 4 && rows <= 21 && x.shape() == mx::Shape{1, rows, k} &&
            w.shape() == mx::Shape{n, k / 8} && scales.shape() == mx::Shape{n, k / 64} &&
            biases.shape() == scales.shape() && x.dtype() == mx::bfloat16 &&
            w.dtype() == mx::uint32 && scales.dtype() == mx::bfloat16 && biases.dtype() == mx::bfloat16);
    static auto run = mx::fast::metal_kernel(
        "ramo_qwen_prefill", {"inputs", "weights", "scales", "biases"}, {"result"}, R"metal(
    // A SIMD group computes four outputs. Eight lanes split each dot product.
    const int row = thread_position_in_grid.x >> 3;
    const int lane = thread_index_in_simdgroup & 7;
    const int token = thread_position_in_grid.y;
    float total = 0.0f;
    for (int group = lane; group < K/64; group += 8) {
        const int gi = row * (K/64) + group;
        float scale = scales[gi];
        float offset = biases[gi];
        #pragma unroll
        for (int block = 0; block < 8; ++block) {
            uint word = weights[8*gi+block];
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float w = float((word >> (4*j)) & 15u) * scale + offset;
                dot += float(inputs[token*K + 64*group + 8*block + j]) * w;
            }
            total += dot;
        }
    }
    total += simd_shuffle_down(total, 4);
    total += simd_shuffle_down(total, 2);
    total += simd_shuffle_down(total, 1);
    if (!lane) { result[token*N + row] = bfloat(total); }
)metal");
    return run({x, w, scales, biases}, {{1, rows, n}}, {mx::bfloat16},
               {8 * n, rows, 1}, {64, 1, 1}, {{"K", k}, {"N", n}},
               std::nullopt, false, {}).front();
}

// Joining two 512-output projections reaches the matrix kernel on both chips
// without changing the order of any dot product or padding the prompt.
inline std::pair<mx::array, mx::array> joinedKV(const mx::array& x,
                                               const std::vector<mx::array>& tensors,
                                               std::size_t k, std::size_t v) {
    auto join = [&](std::size_t i) { return mx::concatenate({tensors.at(k + i), tensors.at(v + i)}, 0); };
    auto kv = mx::quantized_matmul(x, join(0), join(1), join(2), true, 64, 4, "affine");
    auto parts = mx::split(kv, 2, -1);
    return {mx::contiguous(parts[0]), mx::contiguous(parts[1])};
}

// MLX uses an unfused attention path for 5–8 rows with eight queries per KV
// head. Keep the 128-element reduction in the same order on both GPUs.
// The caller supplies only initial causal prompts, with no preceding KV.
inline mx::array shortAttention(const mx::array& q, const mx::array& k, const mx::array& v,
                                float scale) {
    const int rows = q.shape(2);
    require(rows >= 5 && rows <= 8 && q.shape() == mx::Shape{1, 32, rows, 128} &&
            k.shape() == mx::Shape{1, 4, rows, 128} && v.shape() == k.shape() &&
            q.dtype() == mx::bfloat16 && k.dtype() == q.dtype() && v.dtype() == q.dtype());
    static auto run = mx::fast::metal_kernel(
        "ramo_prefill_scores", {"query", "key"}, {"scores"}, R"metal(
    // One SIMD group per query/key pair in a group of eight query heads.
    const int pair = thread_position_in_grid.x >> 5;
    const int col = pair % L;
    const int row = pair / L;
    const int head = row / L;
    const int lane = thread_index_in_simdgroup;
    const int iq = 128 * row + 4 * lane;
    const int ik = 128 * (L * (head / 8) + col) + 4 * lane;
    float4 a, b;
    for (int j = 0; j < 4; ++j) {
        a[j] = float(query[iq + j]);
        b[j] = float(key[ik + j]);
    }
    float score = dot(a, b);
    for (int stride = 16; stride; stride >>= 1)
        score += simd_shuffle_down(score, stride);
    if (!lane) scores[pair] = bfloat(col <= row % L ? score : -1.0e30f);
)metal");
    auto scaled = mx::multiply(q, mx::array(scale, q.dtype()));
    auto scores = run({scaled, k}, {{1, 4, 8, rows, rows}}, {mx::bfloat16},
                      {32 * 32 * rows * rows, 1, 1}, {128, 1, 1}, {{"L", rows}},
                      std::nullopt, false, {}).front();
    auto weights = mx::softmax(scores, -1, true);
    return mx::reshape(mx::matmul(weights, mx::expand_dims(v, 2)), q.shape());
}
} // namespace prefill
