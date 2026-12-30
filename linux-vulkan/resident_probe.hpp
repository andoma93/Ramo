#pragma once
#include "q4.hpp"
#include <array>
#include <cstring>

namespace ramo {
// Exercise the exact production shapes without opening model files. Compare
// all 2,048 output words with the existing two-pass path on this same device.
inline bool checkResidentQ4(Device& gpu) {
    if (!gpu.supportsResidentQ4()) return false;
    constexpr int width = 2048, inner = 1408;
    auto bf = [](float x){ return q4::widen(q4::narrow(x)); };
    Vec x(width), shared(width);
    for (int i = 0; i < width; ++i) {
        x[i] = bf(float(i * 29 % 263 - 131) / 97);
        shared[i] = bf(float(i * 5 % 61 - 30) / 127);
    }
    const std::array<float, 6> weights{0.25f, 0.125f, 0.09375f, 0.03125f, 0.015625f, 0.0078125f};
    std::array<int, 18> slots{};
    std::array<int, 12> gateUp{};
    std::array<int, 6> down{};
    std::vector<q4::Block> blocks(width * inner / 32);
    std::vector<uint16_t> packed(blocks.size() * 10);
    for (int slot = 0; slot < 18; ++slot) {
        int id = slots[slot] = 100 + (slot * 7) % 18;
        if (slot % 3 == 2) down[slot / 3] = id;
        else gateUp[2 * (slot / 3) + slot % 3] = id;
        for (size_t j = 0; j < blocks.size(); ++j) {
            blocks[j].base = q4::narrow(-float((slot * 17 + j) % 29 + 30) / 1024);
            blocks[j].scale = q4::narrow(float((slot * 13 + j) % 17 + 14) / 4096);
            for (int k = 0; k < 16; ++k)
                blocks[j].codes[k] = uint8_t(slot * 37 + j * 121 + k * 83);
        }
        std::memcpy(packed.data(), blocks.data(), packed.size() * 2);
        gpu.uploadQ4(id, packed.data(), packed.size());
    }
    bool matched = true;
    for (int run = 0; run < 2; ++run) {
        auto pairs = gpu.projectQ4(RoutedPass::GateUp, gateUp, x);
        Vec activated(6 * inner);
        for (int e = 0; e < 6; ++e) {
            for (int j = 0; j < inner; ++j) {
                float gate = bf(pairs[2 * e * inner + j]);
                float up = bf(pairs[(2 * e + 1) * inner + j]);
                float sigmoid = bf(1.f / (1.f + std::exp(-gate)));
                activated[e * inner + j] = bf(bf(gate * sigmoid) * up);
            }
        }
        auto projected = gpu.projectQ4(RoutedPass::Down, down, activated);
        Vec expected(width);
        for (int i = 0; i < width; ++i) {
            for (int e = 0; e < 6; ++e)
                expected[i] = bf(expected[i] + bf(bf(projected[e * width + i]) * weights[e]));
            expected[i] = bf(expected[i] + shared[i]);
        }
        const auto result = gpu.mixQ4(slots, x, weights, shared);
        matched &= result.size() == expected.size() &&
                   std::memcmp(result.data(), expected.data(), width * sizeof(float)) == 0;
        gpu.clearActivations();
        std::reverse(x.begin(), x.end());
    }
    for (int slot : slots) gpu.drop(slot);
    return matched;
}
}
