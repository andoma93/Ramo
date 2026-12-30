#include "stage.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ramo {
namespace {
constexpr int layers = 27, width = 2048, vocab = 102400;
constexpr int heads = 16, head = 128, rotary = 64, latent = 512;
constexpr int experts = 64, top = 6, inner = 1408, denseInner = 10944;
static_assert(heads * head == width);

void check(bool valid) {
    if (!valid) throw std::runtime_error("Invalid DeepSeek stage data.");
}

// GPU products accumulate in float. Match the BF16 boundaries of the Mac
// worker, including round-to-nearest-even, without requiring BF16 hardware.
float bf16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    check(std::isfinite(x) && (bits & 0x7f800000U) != 0x7f800000U);
    return std::bit_cast<float>(bits & 0xffff0000U);
}

void roundRow(Vec& x, int length) {
    check(x.size() == size_t(length));
    for (float& value : x) value = bf16(value);
}

// Both projections and the rotated key are already rounded to BF16.
// Store their high words so a longer context uses the same host budget.
uint16_t highWord(float value) { return uint16_t(std::bit_cast<uint32_t>(value) >> 16); }
float expand(uint16_t word) { return std::bit_cast<float>(uint32_t(word) << 16); }
float expand(float value) { return value; }

template<int count, class Right>
float dot(const float* a, const Right* b) {
    // Independent partial sums keep long attention rows vectorizable.
    static_assert(count % 8 == 0);
    float lanes[8]{};
    for (int i = 0; i < count; i += 8) {
        for (int j = 0; j < 8; ++j) lanes[j] += a[i+j] * expand(b[i+j]);
    }
    return std::accumulate(lanes, lanes + 8, 0.f);
}

void softmax(Vec& x) {
    const float maximum = *std::max_element(x.begin(), x.end());
    float total = 0;
    for (float& v : x) {
        v = std::exp(v - maximum);
        total += v;
    }
    check(std::isfinite(total) && total > 0);
    for (float& v : x) v /= total;
}

// The pinned YaRN schedule uses a 40x interpolation and a linear correction
// over pairs 10..23. The 64 rotated key components are shared by all heads.
struct Rotation {
    float cosine[rotary / 2], sine[rotary / 2];

    explicit Rotation(int position) {
        for (int i = 0; i < rotary / 2; ++i) {
            float ramp = std::clamp((i - 10.f) / 13.f, 0.f, 1.f);
            float angle = position * (1.f - ramp + ramp / 40.f) / std::pow(10000.f, i / 32.f);
            cosine[i] = std::cos(angle);
            sine[i] = std::sin(angle);
        }
    }

    void apply(float* row) const {
        for (int i = 0; i < rotary / 2; ++i) {
            float a = row[2*i], b = row[2*i+1];
            row[2*i] = bf16(a * cosine[i] - b * sine[i]);
            row[2*i+1] = bf16(b * cosine[i] + a * sine[i]);
        }
    }
};

struct KV {
    std::array<uint16_t, rotary> rotated;
    std::array<uint16_t, width> keys, values;
};
static_assert(sizeof(KV) * 2 * layers * 1024 <= 439 * 1024 * 1024);
} // namespace

struct Stage::Impl {
    Weights& weights;
    const int first, capacity;
    int skip;
    int position = 0;
    bool failed = false;
    std::array<std::vector<KV>, layers> history;
    // At most 64 KiB of prompt rows. Keep this well below the per-frame
    // watchdog, even on a worker that must stream most routed projections.
    std::array<Vec, 8> block;
    int buffered = 0;

    Impl(Weights& w, int firstLayer, int limit, int skipped)
        : weights(w), first(firstLayer), capacity(limit), skip(skipped) {
        check(first >= 0 && first < layers && capacity >= 1 &&
              (capacity <= 512 || (first == 0 && capacity == 1024)) &&
              skip >= 0 && skip < capacity);
        for (int i = first; i < layers; ++i) history[i].reserve(capacity);
    }

    void reset(int skipped) {
        check(first == 0 && !failed && skipped >= 0 && skipped < 448 && skipped + 64 <= capacity);
        failed = true;
        // Retain the bounded allocation, never the previous sequence's KV.
        for (auto& cache : history) {
            std::fill(cache.begin(), cache.end(), KV{});
            cache.clear();
        }
        for (auto& row : block) std::fill(row.begin(), row.end(), 0.f);
        buffered = 0;
        weights.resetSequence();
        position = 0;
        skip = skipped;
        failed = false;
    }

    Vec linear(const std::string& name, int rows, const Vec& x) {
        auto y = weights.linear(name + ".weight", rows, x);
        roundRow(y, rows);
        return y;
    }

    Vec norm(Vec x, const std::string& name) {
        auto gain = weights.vector(name + ".weight", int(x.size()));
        check(gain.size() == x.size());
        check(x.size() == width || x.size() == latent);
        float square = x.size() == width ? dot<width>(x.data(), x.data())
                                         : dot<latent>(x.data(), x.data());
        check(std::isfinite(square));
        float inv = 1.f / std::sqrt(square / float(x.size()) + 1e-6f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = bf16(bf16(x[i] * inv) * gain[i]);
        return x;
    }

    Vec attention(const Vec& x, int layer, const std::string& base,
                  const Rotation& rotation, bool cacheOnly) {
        auto& cache = history[layer];
        auto& row = cache.emplace_back();
        auto a = linear(base + "kv_a_proj_with_mqa", latent + rotary, x);
        rotation.apply(a.data() + latent);
        std::transform(a.begin() + latent, a.end(), row.rotated.begin(), highWord);
        a.resize(latent);
        auto b = linear(base + "kv_b_proj", 2*width, norm(std::move(a), base + "kv_a_layernorm"));
        for (int h = 0; h < heads; ++h) {
            auto* key = b.data() + 2*h*head;
            std::transform(key, key + head, row.keys.data() + h*head, highWord);
            std::transform(key + head, key + 2*head, row.values.data() + h*head, highWord);
        }
        // Earlier prompt positions only need the last layer's keys and values.
        if (cacheOnly) return {};

        constexpr int qwidth = head + rotary;
        auto q = linear(base + "q_proj", heads*qwidth, x);
        const double mscale = 1.0 + 0.0707 * std::log(40.0);
        const float scale = float(mscale * mscale / std::sqrt(double(qwidth)));
        Vec attended(width), scores(cache.size());
        for (int h = 0; h < heads; ++h) {
            auto* query = q.data() + h*qwidth;
            rotation.apply(query + head);
            for (size_t t = 0; t < cache.size(); ++t) {
                float plain = dot<head>(query, cache[t].keys.data() + h*head);
                float spun = dot<rotary>(query + head, cache[t].rotated.data());
                scores[t] = (plain + spun) * scale;
                check(std::isfinite(scores[t]));
            }
            softmax(scores);
            auto* output = attended.data() + h*head;
            for (size_t t = 0; t < cache.size(); ++t) {
                const auto* values = cache[t].values.data() + h*head;
                for (int j = 0; j < head; ++j) output[j] += scores[t] * expand(values[j]);
            }
        }
        roundRow(attended, width);
        return linear(base + "o_proj", width, attended);
    }

    static float activate(float gate, float up) {
        float sigmoid = bf16(1.f / (1.f + std::exp(-gate)));
        return bf16(bf16(gate * sigmoid) * up);
    }

    Vec glu(const Vec& x, const std::string& base, int size) {
        auto gate = linear(base + "gate_proj", size, x);
        auto up = linear(base + "up_proj", size, x);
        for (int i = 0; i < size; ++i) gate[i] = activate(gate[i], up[i]);
        return linear(base + "down_proj", width, gate);
    }

    Vec groupedExperts(const Vec& x) {
        auto pairs = weights.projectQ4(RoutedPass::GateUp, x);
        roundRow(pairs, 2 * top * inner);
        Vec activated(top * inner);
        for (int e = 0; e < top; ++e) {
            const auto* gate = pairs.data() + 2 * e * inner;
            for (int i = 0; i < inner; ++i)
                activated[e * inner + i] = activate(gate[i], gate[i + inner]);
        }
        auto projected = weights.projectQ4(RoutedPass::Down, activated);
        roundRow(projected, top * width);
        return projected;
    }

    Vec mixture(const Vec& x, int layer, const std::string& base) {
        auto p = linear(base + "gate", experts, x);
        softmax(p);
        roundRow(p, experts);
        std::vector<int> ids(experts);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + top, ids.end(), [&](int a, int b) {
            return p[a] > p[b] || (p[a] == p[b] && a < b);
        });
        ids.resize(top);
        // The shared branch can run while the SSD serves routed cache misses.
        weights.prepare(layer, ids);
        auto shared = glu(x, base + "shared_experts.", 2*inner);
        if (weights.residentQ4()) {
            std::array<float, top> scores{};
            for (int e = 0; e < top; ++e) scores[e] = p[ids[e]];
            auto mixed = weights.mixQ4(x, scores, shared);
            roundRow(mixed, width);
            return mixed;
        }
        Vec mixed(width);
        // Preserve the router's accumulation order and every BF16 boundary.
        auto accumulate = [&](int id, const float* out) {
            for (int i = 0; i < width; ++i) mixed[i] = bf16(mixed[i] + bf16(out[i] * p[id]));
        };
        if (weights.groupedQ4()) {
            auto outputs = groupedExperts(x);
            for (int e = 0; e < top; ++e) accumulate(ids[e], outputs.data() + e * width);
        } else {
            for (const int id : ids) {
                auto out = glu(x, base + "experts." + std::to_string(id) + ".", inner);
                accumulate(id, out.data());
            }
        }
        for (int i = 0; i < width; ++i) mixed[i] = bf16(mixed[i] + shared[i]);
        return mixed;
    }

    void append(const Vec& input) {
        check(!failed && position + buffered < capacity && input.size() == width);
        // A failed read or kernel can leave a partially appended session.
        // Never allow its KV rows to be reused in another forward pass.
        failed = true;
        auto& next = block[buffered++];
        next = input;
        roundRow(next, width);
    }

    void visit(int layer, const std::string& base, const std::vector<Rotation>& rotations) {
        const bool cacheOnly = position < skip && layer == layers - 1;
        for (int j = 0; j < buffered; ++j) {
            auto& x = block[j];
            auto attn = attention(norm(x, base + "input_layernorm"), layer,
                                  base + "self_attn.", rotations[j], cacheOnly);
            if (cacheOnly) continue;
            for (int i = 0; i < width; ++i) x[i] = bf16(x[i] + attn[i]);
            auto hidden = norm(x, base + "post_attention_layernorm");
            auto delta = layer == 0 ? glu(hidden, base + "mlp.", denseInner)
                                    : mixture(hidden, layer, base + "mlp.");
            for (int i = 0; i < width; ++i) x[i] = bf16(x[i] + delta[i]);
        }
    }

    uint32_t finish() {
        uint32_t token = UINT32_MAX;
        if (position >= skip) {
            auto logits = linear("lm_head", vocab, norm(std::move(block[buffered-1]), "model.norm"));
            token = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        position += buffered;
        buffered = 0;
        return token;
    }

    static std::array<uint32_t, 2> forward(std::array<Impl*, 2> slots, bool flush) {
        std::array<uint32_t, 2> result{UINT32_MAX, UINT32_MAX};
        // Drain before a prediction, on suffix steps, or when the combined
        // prompt block is full. Decoding never waits for the other sequence.
        int firstLayer = layers;
        for (auto* s : slots) if (s) {
            firstLayer = s->first;
            flush |= s->first != 0 || s->position + s->buffered >= s->skip;
        }
        if (flush) {
            std::array<std::vector<Rotation>, 2> rotations;
            for (size_t i = 0; i < slots.size(); ++i) if (auto* s = slots[i]) {
                rotations[i].reserve(s->buffered);
                for (int j = 0; j < s->buffered; ++j) rotations[i].emplace_back(s->position + j);
            }
            // Both slots visit a layer before moving on. They can reuse
            // resident projections while each builds its own causal KV.
            for (int layer = firstLayer; layer < layers; ++layer) {
                auto base = "model.layers." + std::to_string(layer) + ".";
                for (size_t i = 0; i < slots.size(); ++i) if (auto* s = slots[i])
                    s->visit(layer, base, rotations[i]);
            }
            for (size_t i = 0; i < slots.size(); ++i) if (slots[i]) result[i] = slots[i]->finish();
        }
        for (auto* s : slots) if (s) s->failed = false;
        return result;
    }
};

Stage::Stage(Weights& weights, int firstLayer, int capacity, int skip)
    : impl(std::make_unique<Impl>(weights, firstLayer, capacity, skip)) {}
Stage::~Stage() = default;
void Stage::reset(int skip) { impl->reset(skip); }
uint32_t Stage::step(const Vec& x) {
    impl->append(x);
    return Impl::forward({impl.get(), nullptr}, size_t(impl->buffered) == impl->block.size())[0];
}
std::array<uint32_t, 2> Stage::stepPair(Stage& other, const std::array<Vec, 2>& rows) {
    check(this != &other && &impl->weights == &other.impl->weights &&
          impl->first == 0 && other.impl->first == 0 && !impl->failed && !other.impl->failed);
    std::array<Impl*, 2> active{impl.get(), other.impl.get()};
    for (size_t i = 0; i < active.size(); ++i) {
        if (rows[i].empty()) active[i] = nullptr;
        else active[i]->append(rows[i]);
    }
    // Reserve room for two new rows even if the caller switches slots.
    const size_t buffered = impl->buffered + other.impl->buffered;
    return Impl::forward(active, buffered + 2 > impl->block.size());
}
} // namespace ramo
