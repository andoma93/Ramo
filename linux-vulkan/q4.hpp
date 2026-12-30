#pragma once
#include "stream.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace ramo::q4 {
// DeepSeek V2 Lite, routed weights only. Within each 32-value group,
// byte i holds code i in the low nibble and code i+16 in the high nibble.
// The two BF16 parameters permit asymmetric ranges, including constants.
struct Block {
    uint16_t base, scale;
    uint8_t codes[16];
};
static_assert(sizeof(Block) == 20 && std::endian::native == std::endian::little);
constexpr uint64_t fileBytes = 26ULL * 64 * 3 * 1408 * 2048 / 32 * sizeof(Block);

inline float widen(uint16_t x) {
    return std::bit_cast<float>(uint32_t(x) << 16);
}
inline uint16_t narrow(float x) {
    auto bits = std::bit_cast<uint32_t>(x);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
inline Block encode(const uint16_t* src) {
    float x[32];
    float lo = widen(*src), hi = lo;
    for (int i = 0; i < 32; ++i) {
        x[i] = widen(src[i]);
        if (!std::isfinite(x[i])) throw std::runtime_error("Invalid source weight");
        lo = std::min(lo, x[i]);
        hi = std::max(hi, x[i]);
    }
    Block block{narrow(lo), narrow((hi - lo) / 15.f), {}};
    if (hi == lo) return block;
    const float inv = 1.f / widen(block.scale);
    if (!std::isfinite(inv) || !inv) throw std::runtime_error("Invalid Q4 range");
    auto code = [&](float value) { return int(std::min(15.f, (value-lo) * inv + 0.5f)); };
    for (int i = 0; i < 16; ++i)
        block.codes[i] = uint8_t(code(x[i]) | (code(x[i+16]) << 4));
    return block;
}

// Keep a portable x86-64 path. The hot loops reconstruct contiguous
// half-blocks so AVX2 machines can process eight weights at a time.
#if defined(__linux__) && defined(__x86_64__)
__attribute__((target_clones("avx2", "default")))
#endif
inline void expand(const Block* __restrict__ blocks, size_t count, uint16_t* __restrict__ dest) {
    for (size_t j = 0; j < count; ++j) {
        const auto& b = blocks[j];
        const float base = widen(b.base), scale = widen(b.scale);
        for (int i = 0; i < 16; ++i) {
            dest[i] = narrow(base + scale * (b.codes[i] & 15));
            dest[16+i] = narrow(base + scale * (b.codes[i] >> 4));
        }
        dest += 32;
    }
}

// Follow physical order, independent of JSON key order. Both processes
// derive offsets from the pinned BF16 headers, with no sidecar metadata.
inline std::vector<Plane*> routed(Planes& planes) {
    std::vector<Plane*> items;
    for (auto& [name, p] : planes) {
        if (name.find(".mlp.experts.") == std::string::npos) continue;
        if (p.packed || !((p.rows == 1408 && p.cols == 2048) || (p.rows == 2048 && p.cols == 1408)))
            throw std::runtime_error("Invalid routed plane");
        items.push_back(&p);
    }
    if (items.size() != 26 * 64 * 3) throw std::runtime_error("Incomplete routed weights");
    std::sort(items.begin(), items.end(), [](const Plane* a, const Plane* b) {
        return std::tie(a->fd, a->offset) < std::tie(b->fd, b->offset);
    });
    return items;
}

// Group physically contiguous BF16 projections without bridging gaps
// containing dense weights or crossing shard boundaries.
template<class F> void replacedRanges(const std::vector<Plane*>& sorted, F visit) {
    for (size_t i = 0; i < sorted.size();) {
        auto* p = sorted[i++];
        auto end = p->offset + p->bytes();
        while (i < sorted.size() && sorted[i]->fd == p->fd && sorted[i]->offset == end)
            end += sorted[i++]->bytes();
        visit(p->fd, p->offset, end - p->offset);
    }
}
}
