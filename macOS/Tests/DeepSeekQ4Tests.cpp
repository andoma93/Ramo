// Exercise both projection shapes with deterministic data and no checkpoint.
#include <mlx/mlx.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>

namespace mx = mlx::core;

void require(bool ok) {
    if (!ok) throw std::runtime_error("DeepSeek Q4 Metal check failed");
}

#include "../ExpertWorker/DeepSeekQ4.hpp"

static void check(bool down) {
    using BF = mx::bfloat16_t;
    const int k = down ? 1408 : 2048, n = down ? 2048 : 1408;
    const int groups = k / 32;
    auto input = mx::array(mx::allocator::malloc((down ? 6 : 1) * k * 2),
                           {1, 1, down ? 6 : 1, 1, k}, mx::bfloat16);
    auto packed = mx::array(mx::allocator::malloc(6 * n * groups * 20),
                            {6, n, groups * 5}, mx::uint32);
    std::array<std::uint32_t, 6> order = {5, 0, 3, 4, 2, 1};
    auto slots = mx::array(order.data(), {1, 1, 6}, mx::uint32);
    auto* x = input.data<BF>();
    auto* weights = packed.data<std::uint32_t>();
    // Integer inputs and binary fractions give exactly representable sums
    // even when Metal reduces products in a different order from the CPU.
    for (int j = 0; j < (down ? 6 : 1) * k; ++j) x[j] = BF((j*7) % 29 - 14);
    for (int j = 0; j < 6*n*groups; ++j) {
        weights[5*j] = j % 3 ? 0x3e00bf80u : 0x00003f00u;
        for (int b = 0; b < 4; ++b) weights[5*j+1+b] = (j*4u+b)*2654435761u;
    }
    auto y = deepseekQ4(input, packed, slots, down);
    y.eval();
    for (int i = 0; i < 6; ++i) {
        for (int row = 0; row < n; ++row) {
            float sum = 0;
            for (int j = 0; j < k; ++j) {
                int group = (order[i]*n + row) * groups + j/32;
                const auto* bytes = reinterpret_cast<const std::uint8_t*>(weights + 5*group + 1);
                int code = (bytes[j%16] >> (j%32 < 16 ? 0 : 4)) & 15;
                float w = group % 3 ? -1.f + code*0.125f : 0.5f;
                sum += float(x[(down ? i*k : 0) + j]) * w;
            }
            require(float(y.data<BF>()[i*n+row]) == float(BF(sum)));
        }
    }
}

static void checkGrowth() {
    std::optional<mx::array> cache;
    // Cover the complete 448 prompt + 512 output window without the
    // cost of running an entire 27-layer network for every position.
    constexpr int steps = 448 + 512 - 1;
    for (int p = 0; p < steps; ++p) {
        growDeepSeekKV(cache, p, 1024, 1, 16, true);
        require(cache->shape(2) == (p / 128 + 1) * 128);
        auto value = mx::full({1, 1, 1, 16}, mx::array(p % 251), mx::bfloat16);
        cache = mx::slice_update(*cache, value, {0, 0, p, 0}, {1, 1, p + 1, 16});
        if (p % 64 == 63) cache->eval();
    }
    cache->eval();
    for (int p = 0; p < 1024; ++p)
        require(float(cache->data<mx::bfloat16_t>()[16*p]) == float(p < steps ? p % 251 : 0));
}

int main() {
    mx::set_default_device(mx::Device::gpu);
    check(false);
    check(true);
    checkGrowth();
    std::puts("DeepSeek packed projections and 959 KV positions passed.");
}
