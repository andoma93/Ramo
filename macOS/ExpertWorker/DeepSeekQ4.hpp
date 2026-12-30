// Long local sequences need at most 270 MiB of KV. Grow in
// 128-token pages so two short jobs do not reserve all of it.
inline void growDeepSeekKV(std::optional<mx::array>& slot, int position, int capacity,
                           int heads, int d, bool paged) {
    if (slot && position < slot->shape(2)) return;
    require(position < capacity && (slot ? position == slot->shape(2) : position == 0));
    const int rows = paged ? std::min(128, capacity - position) : capacity;
    auto extra = mx::zeros({1, heads, rows, d}, mx::bfloat16);
    if (slot) slot = mx::concatenate({*slot, extra}, 2);
    else slot = extra;
}

// Fixed DeepSeek V2 Lite expert projections. The selected weights stay
// packed all the way to Metal. One SIMD group computes one output row.
inline mx::array deepseekQ4(const mx::array& x, const mx::array& packed,
                            const mx::array& slots, bool down) {
    const int k = down ? 1408 : 2048, n = down ? 2048 : 1408;
    require(x.shape() == mx::Shape{1, 1, down ? 6 : 1, 1, k} && x.dtype() == mx::bfloat16 &&
            packed.shape() == mx::Shape{6, n, k / 32 * 5} && packed.dtype() == mx::uint32 &&
            slots.shape() == mx::Shape{1, 1, 6} && slots.dtype() == mx::uint32);
    static auto run = mx::fast::metal_kernel(
        "ramo_deepseek_q4", {"inputs", "weights", "slots"}, {"result"}, R"metal(
    const uint row = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint expert = thread_position_in_grid.y;
    const uint slot = slots[expert];
    const uint matrix = (slot * N + row) * (K / 32);
    const uint start = DOWN ? expert * K : 0;
    float total = 0.0f;
    // The first word holds BF16 base and scale. Each byte of the
    // remaining words packs codes j and j + 16 in that order.
    for (uint word = lane; word < K/8; word += 32) {
        const uint group = word >> 2;
        const uint at = (matrix + group) * 5;
        const uint parameters = weights[at];
        const float base = as_type<float>(parameters << 16);
        const float scale = as_type<float>(parameters & 0xffff0000u);
        const uint codes = weights[at + 1 + (word & 3)];
        const uint offset = start + 32 * group + 4 * (word & 3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint pair = codes >> (8 * j);
            // Match the BF16 weight reconstruction of the Vulkan worker.
            float a = float(bfloat(base + scale * float(pair & 15)));
            float b = float(bfloat(base + scale * float((pair >> 4) & 15)));
            total = fma(a, float(inputs[offset+j]), total);
            total = fma(b, float(inputs[offset+16+j]), total);
        }
    }
    total = simd_sum(total);
    if (!lane) result[expert * N + row] = bfloat(total);
)metal");
    return run({x, packed, slots}, {{1, 1, 6, 1, n}}, {mx::bfloat16},
               {32 * n, 6, 1}, {128, 1, 1}, {{"K", k}, {"N", n}, {"DOWN", down}},
               std::nullopt, false, {}).front();
}
