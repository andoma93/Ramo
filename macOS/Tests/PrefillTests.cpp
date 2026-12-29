// Fixed synthetic tensors exercise every public prefix length without a model.
#include <CommonCrypto/CommonDigest.h>
#include <mlx/mlx.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace mx = mlx::core;

void require(bool valid) {
    if (!valid) throw std::runtime_error("Invalid prefill projection");
}

#include "../ExpertWorker/Prefill.hpp"

namespace {
std::uint32_t sample() {
    static std::uint32_t state = 173;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

mx::array values(const mx::Shape& shape, float scale) {
    std::size_t count = 1;
    for (auto dim : shape) count *= dim;
    std::vector<float> data(count);
    for (auto& f : data) f = (int(sample() % 1024) - 512) * scale;
    return mx::array(data.data(), shape, mx::bfloat16);
}

void append(std::vector<mx::array>& tensors, int k, int n) {
    std::vector<std::uint32_t> data(n * k / 8);
    for (auto& word : data) word = sample();
    tensors.emplace_back(data.data(), mx::Shape{n, k / 8}, mx::uint32);
    tensors.push_back(values({n, k / 64}, 1.0f / 65536));
    tensors.push_back(values({n, k / 64}, 1.0f / 8192));
}
}

int main() {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(8 << 20);
    std::vector<std::uint8_t> bytes;
    for (int rows : {4, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20, 21}) {
        for (auto [k, n] : {std::pair{2048, 128}, {2048, 4096}, {4096, 2048}, {2048, 512}}) {
            auto x = values({1, rows, k}, 1.0f / 256);
            std::vector<mx::array> weights;
            append(weights, k, n);
            if (n == 512) append(weights, k, n);
            auto add = [&](mx::array y) {
                y = mx::contiguous(y);
                y.eval();
                require(y.shape() == mx::Shape{1, rows, n} && y.dtype() == mx::bfloat16);
                auto begin = y.data<std::uint8_t>();
                bytes.insert(bytes.end(), begin, begin + y.nbytes());
            };
            if (n == 512 && rows <= 16) {
                auto [keys, values] = prefill::joinedKV(x, weights, 0, 3);
                add(keys);
                add(values);
            } else {
                for (std::size_t i = 0; i < weights.size(); i += 3) {
                    auto& w = weights[i];
                    auto& s = weights[i + 1];
                    auto& b = weights[i + 2];
                    if (n == 128 || rows > 16) add(prefill::wide(x, w, s, b));
                    else add(mx::quantized_matmul(x, w, s, b, true, 64, 4, "affine"));
                }
            }
        }
    }
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data());
    // Reference from five separate native MLX 0.33.0 projections on Apple M5.
    constexpr std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> reference{
        253, 85, 140, 200, 94, 153, 79, 219, 221, 161, 227, 93, 249, 232, 68, 40,
        100, 120, 23, 77, 239, 109, 57, 254, 42, 139, 175, 65, 61, 36, 95, 191};
    require(digest == reference);
    bytes.clear();
    for (int rows = 5; rows <= 8; ++rows) {
        for (int sample = 0; sample < 16; ++sample) {
            auto q = values({1, 32, rows, 128}, 1.0f / 256);
            auto k = values({1, 4, rows, 128}, 1.0f / 256);
            auto v = values({1, 4, rows, 128}, 1.0f / 256);
            const float scale = 1.0f / std::sqrt(128.0f);
            auto y = mx::contiguous(prefill::shortAttention(q, k, v, scale));
            y.eval();
            require(y.shape() == q.shape() && y.dtype() == q.dtype());
            auto begin = y.data<std::uint8_t>();
            bytes.insert(bytes.end(), begin, begin + y.nbytes());
        }
    }
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest.data());
    // Separate native M5 causal attention, with one score per query/key pair.
    constexpr std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> attention{
        233, 52, 251, 167, 40, 38, 165, 186, 246, 132, 29, 244, 251, 204, 110, 235,
        74, 147, 68, 234, 82, 92, 152, 71, 79, 217, 108, 154, 234, 231, 34, 174};
    require(digest == attention);
    std::cout << "All 60 prefill projections and 64 attention cases match the M5 reference.\n";
}
