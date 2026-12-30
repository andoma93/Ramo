// One local bank, one decoder stage or the bounded offline Qwen benchmark.
#include <mlx/mlx.h>
#include "Checkpoint.hpp"
#include "LargeCheckpoint.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <dispatch/dispatch.h>
#include <list>
#include <mach/mach.h>
#include <poll.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

#include <unistd.h>

namespace {
namespace mx = mlx::core;
using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
using Input = std::span<const Byte>;
constexpr Byte marker = 0xa7;
constexpr Byte ok = 1;
constexpr std::size_t chunk = 262144;
constexpr int maxRows = 32;
static_assert(std::endian::native == std::endian::little);

struct Invalid {};
void require(bool valid) {
    if (!valid) throw Invalid{};
}

#include "Prefill.hpp"

struct Layout {
    int experts;
    int width;
    int inner;
    int top;

    constexpr std::size_t bankBytes() const {
        // Three projections. Each has 4-bit weights and two BF16 values per group.
        return std::size_t{3} * experts * width * inner / 64 * (32 + 2 + 2);
    }
};
constexpr Layout tiny{8, 128, 128, 2};
constexpr Layout qwen{128, 2048, 768, 8};
static_assert(tiny.bankBytes() == 221184 && qwen.bankBytes() == 339738624);

constexpr int heads = 32, kvHeads = 4, headDim = 128;
constexpr int maxLayers = 4, maxTokens = 4096;
constexpr int queryWidth = heads * headDim, kvWidth = kvHeads * headDim;
constexpr std::size_t layerBytes = 350511616;
// Indices of the four norms and the first tensor of each affine projection.
enum Field : std::size_t {
    inputNorm = 0, postNorm = 1, queryNorm = 2, keyNorm = 3,
    query = 4, key = 7, value = 10, output = 13, router = 16,
    expertBank = 19, layerFields = 28
};

// BF16 is little-endian on the local pipe. Reads may be unaligned.
void finite(Input bytes) {
    require(bytes.size() % 2 == 0);
    for (std::size_t i = 0; i < bytes.size(); i += 2) {
        require((bytes[i + 1] & 0x7f) != 0x7f || (bytes[i] & 0x80) == 0);
    }
}

float probability(const Byte* src) {
    std::uint32_t bits = std::uint32_t(src[0]) << 16 | std::uint32_t(src[1]) << 24;
    return std::bit_cast<float>(bits);
}

void validateRoutes(Layout layout, int rows, Input ids, Input scores) {
    finite(scores);
    for (int row = 0; row < rows; ++row) {
        std::array<float, 8> p{};
        for (int j = 0; j < layout.top; ++j) {
            const int pos = row * layout.top + j;
            require(ids[pos] < layout.experts);
            for (int k = 0; k < j; ++k) require(ids[pos] != ids[row * layout.top + k]);
            p[j] = probability(scores.data() + pos * 2);
            require(p[j] >= 0 && p[j] <= 1);
        }
        // Widen for validation only. Keep the original raw scores for Metal.
        const float total = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        require(std::abs(total - 1.0f) <= 0.01f);
    }
}

mx::array bf16(Input bytes, mx::Shape shape) {
    mx::array value(mx::allocator::malloc(bytes.size()), shape, mx::bfloat16);
    require(value.nbytes() == bytes.size());
    std::memcpy(value.data<Byte>(), bytes.data(), bytes.size());
    return value;
}

// Match MLX-LM's compiled shapeless SwiGLU, including the BF16 operation order.
mx::array swiglu(const mx::array& gate, const mx::array& up) {
    static const auto activation = mx::compile([](const std::vector<mx::array>& args) {
        auto silu = mx::multiply(args[0], mx::sigmoid(args[0]));
        return std::vector<mx::array>{mx::multiply(silu, args[1])};
    }, true);
    return activation({gate, up})[0];
}

struct KVCache {
    std::optional<mx::array> keys, values;

    // Keep a BF16 prefix per layer. Match the 256-token growth of MLX-LM's
    // KVCache without ever backing more than the negotiated context limit.
    static mx::array append(std::optional<mx::array>& slot, const mx::array& update, int pos) {
        const int end = pos + update.shape(2);
        auto prefix = [](const mx::array& cache, int length) {
            return mx::slice(cache, {0, 0, 0, 0}, {1, kvHeads, length, headDim});
        };
        if (pos == 0) slot.reset();
        if (!slot || end > slot->shape(2)) {
            auto extra = mx::zeros({1, kvHeads, std::min(256, maxTokens - pos), headDim}, mx::bfloat16);
            if (pos) {
                require(slot && pos <= slot->shape(2));
                slot = mx::concatenate({prefix(*slot, pos), extra}, 2);
            } else {
                slot = extra;
            }
        }
        slot = mx::slice_update(*slot, update, {0, 0, pos, 0}, {1, kvHeads, end, headDim});
        return prefix(*slot, end);
    }

    // Only the newly written rows can introduce nonfinite cache state.
    void validate(int pos, int rows) const {
        for (auto buffer : {&keys, &values}) {
            require(buffer->has_value());
            const auto& data = buffer->value();
            require(data.dtype() == mx::bfloat16 && data.flags().row_contiguous);
            const auto stride = data.shape(2);
            require(pos + rows <= stride);
            for (int h = 0; h < kvHeads; ++h) {
                auto start = data.data<Byte>() + (h * stride + pos) * headDim * 2;
                finite({start, std::size_t(rows) * headDim * 2});
            }
        }
    }
};

struct Tensor {
    mx::Shape shape;
    mx::Dtype type;
    std::size_t bytes;
};

class Provider {
    std::optional<Layout> layout;
    Byte catalog = 0;
    mx::Dtype scalar() const { return catalog == 2 ? mx::float16 : mx::bfloat16; }

    void validatePlane(Input bytes) const {
        if (catalog != 2) return finite(bytes);
        require(bytes.size() % 2 == 0);
        for (std::size_t i = 1; i < bytes.size(); i += 2) require((bytes[i] & 0x7c) != 0x7c);
    }
    std::size_t remaining = 0;
    std::size_t offset = 0;
    std::vector<Tensor> fields;
    std::vector<mx::array> tensors;
    std::vector<KVCache> caches;
    int position = 0;

    void describe(mx::Shape shape, mx::Dtype type) {
        std::size_t bytes = mx::size_of(type);
        for (auto size : shape) bytes *= size;
        fields.push_back({shape, type, bytes});
        remaining += bytes;
    }

    void projection(int inputs, int outputs, int count = 0) {
        for (int i = 0; i < 3; ++i) {
            mx::Shape shape;
            if (count) shape.push_back(count);
            shape.push_back(outputs);
            shape.push_back(inputs / (i == 0 ? 8 : 64));
            describe(shape, i == 0 ? mx::uint32 : scalar());
        }
    }

    void begin(Input body) {
        require(body.size() == (body[0] == 8 ? 3 : 2));
        if (body[0] == 8) {
            // Local agent only. Inputs already contain the selected rows in slot order.
            catalog = body[1];
            require(catalog == 1 || catalog == 2);
            require(body[2] >= 1 && body[2] <= (catalog == 1 ? 128 : 64));
            layout = Layout{int(body[2]), 2048, catalog == 1 ? 768 : 1408, catalog == 1 ? 8 : 6};
        } else if (body[0] == 5) {
            require(body[1] >= 1 && body[1] <= maxLayers);
            layout = qwen;
            caches.resize(body[1]);
            for (int width : {qwen.width, qwen.width, headDim, headDim}) describe({width}, mx::bfloat16);
            projection(qwen.width, queryWidth);
            projection(qwen.width, kvWidth);
            projection(qwen.width, kvWidth);
            projection(queryWidth, qwen.width);
            projection(qwen.width, qwen.experts);
        } else {
            require(body[0] == 1 && (body[1] == 1 || body[1] == 2));
            layout = body[1] == 1 ? tiny : qwen;
        }
        const auto [experts, width, inner, top] = *layout;
        projection(width, inner, experts);
        projection(width, inner, experts);
        projection(inner, width, experts);
        if (!caches.empty()) {
            require(fields.size() == layerFields && remaining == layerBytes);
            remaining *= caches.size();
        } else {
            require(fields.size() == 9 && remaining == layout->bankBytes());
        }
    }

    void nextTensor() {
        const auto& tensor = fields[tensors.size() % fields.size()];
        require(tensor.bytes <= remaining);
        // Upload directly into the final MLX allocation, one tensor at a time.
        tensors.emplace_back(mx::allocator::malloc(tensor.bytes), tensor.shape, tensor.type);
    }

    // A fixed bank is quiescent between requests. A patch overwrites
    // selected slots in existing allocations in plane-major order. While
    // bytes are pending only upload frames are legal. A failed transfer
    // terminates this helper, so no partial bank is visible to an evaluator.
    Bytes targets;
    std::size_t patchRow = 0;

    void beginPatch(Input slots) {
        require(catalog && !slots.empty() && slots.size() <= std::size_t(layout->experts));
        require(fields.size() == 9 && tensors.size() == fields.size() && !offset && !remaining);
        std::array<bool, 128> seen{};
        for (auto slot : slots) {
            require(slot < layout->experts && !seen[slot]);
            seen[slot] = true;
        }
        mx::synchronize();
        targets.assign(slots.begin(), slots.end());
        patchRow = 0;
        remaining = targets.size() * (layout->bankBytes() / layout->experts);
    }

    void patch(Input data) {
        while (!data.empty()) {
            const auto plane = patchRow / targets.size();
            require(plane < tensors.size());
            auto& field = tensors[plane];
            const auto stride = field.nbytes() / layout->experts;
            const auto slot = targets[patchRow % targets.size()];
            auto* row = field.data<Byte>() + slot * stride;
            const auto part = std::min(data.size(), stride - offset);
            std::memcpy(row + offset, data.data(), part);
            offset += part;
            remaining -= part;
            data = data.subspan(part);
            if (offset == stride) {
                if (field.dtype() == scalar()) validatePlane({row, stride});
                offset = 0;
                ++patchRow;
            }
        }
        if (!remaining) {
            require(!offset && patchRow == fields.size() * targets.size());
            targets.clear();
        }
    }

    void upload(Input data) {
        require(remaining && data.size() == std::min(chunk, remaining));
        if (!targets.empty()) return patch(data);
        while (!data.empty()) {
            if (offset == 0) nextTensor();
            auto& field = tensors.back();
            const auto part = std::min(data.size(), field.nbytes() - offset);
            std::memcpy(field.data<Byte>() + offset, data.data(), part);
            offset += part;
            remaining -= part;
            data = data.subspan(part);
            if (offset == field.nbytes()) {
                if (field.dtype() == scalar()) validatePlane({field.data<Byte>(), field.nbytes()});
                offset = 0;
            }
        }
        const auto expected = caches.empty() ? fields.size() : layerFields * caches.size();
        require(remaining || (offset == 0 && tensors.size() == expected));
    }

public:
    static mx::array apply(const std::vector<mx::array>& tensors, Layout layout,
                           const mx::array& input, const mx::array& indices,
                           const mx::array& scores, std::size_t base = 0, int bits = 4) {
        const auto [experts, width, inner, top] = layout;
        const int rows = indices.shape(1);
        const bool sorted = indices.size() >= 64;
        auto ids = indices;
        auto x = mx::reshape(input, {1, rows, 1, 1, width});
        std::optional<mx::array> inverse;
        if (sorted) {
            auto flat = mx::reshape(indices, {-1});
            auto order = mx::argsort(flat);
            inverse = mx::argsort(order);
            ids = mx::take(flat, order, 0);
            auto sources = mx::floor_divide(order, mx::array(top, mx::uint32));
            x = mx::take(mx::reshape(input, {rows, 1, width}), sources, 0);
        }

        auto project = [&](const mx::array& value, std::size_t start) {
            start += base;
            return mx::gather_qmm(value, tensors[start], tensors[start + 1], tensors[start + 2],
                                  std::nullopt, ids, true, 64, bits, "affine", std::nullopt, sorted);
        };
        auto up = project(x, 3);
        auto gate = project(x, 0);
        auto y = project(swiglu(gate, up), 6);
        if (inverse) y = mx::take(y, *inverse, 0);
        y = mx::reshape(y, {1, rows, top, width});
        auto result = mx::sum(mx::multiply(y, scores), -2);
        return mx::contiguous(mx::astype(result, mx::bfloat16));
    }

    struct Route {
        mx::array residual, hidden, indices, scores;
    };

    static Route route(const std::vector<mx::array>& tensors, std::size_t base,
                       KVCache& cache, const mx::array& x, int pos, bool alignPrefix = false,
                       int bits = 4, float ropeBase = 1000000.0f) {
        const int rows = x.shape(1);
        auto norm = [&](const mx::array& input, Field index) {
            return mx::fast::rms_norm(input, tensors[base + index], 1e-6f);
        };
        const bool align = alignPrefix && bits == 4 && pos == 0 && rows >= 4 && rows <= 21;
        auto linear = [&](const mx::array& input, Field index) {
            auto i = base + index;
            if (align && (index == router || rows > 16)) {
                return prefill::wide(input, tensors[i], tensors[i + 1], tensors[i + 2]);
            }
            return mx::quantized_matmul(input, tensors[i], tensors[i + 1], tensors[i + 2],
                                        true, 64, bits, "affine");
        };
        auto transpose = [](const mx::array& input) {
            return mx::transpose(input, {0, 2, 1, 3});
        };
        auto rope = [&](const mx::array& input) {
            return mx::fast::rope(transpose(input), headDim, false, ropeBase, 1.0f, pos);
        };

        auto normalized = norm(x, inputNorm);
        auto q = rope(norm(mx::reshape(linear(normalized, query), {1, rows, heads, headDim}), queryNorm));
        auto [rawK, rawV] = align && rows <= 16
            ? prefill::joinedKV(normalized, tensors, base + key, base + value)
            : std::pair{linear(normalized, key), linear(normalized, value)};
        const mx::Shape kvShape{1, rows, kvHeads, headDim};
        auto k = rope(norm(mx::reshape(rawK, kvShape), keyNorm));
        auto v = transpose(mx::reshape(rawV, kvShape));
        auto keys = KVCache::append(cache.keys, k, pos);
        auto values = KVCache::append(cache.values, v, pos);
        const float scale = 1.0f / std::sqrt(float(headDim));
        auto attended = align && rows >= 5 && rows <= 8
            ? prefill::shortAttention(q, keys, values, scale)
            : mx::fast::scaled_dot_product_attention(q, keys, values, scale, -1, rows == 1 ? "" : "causal");
        auto h = mx::add(x, linear(mx::reshape(transpose(attended), {1, rows, queryWidth}), output));

        auto hidden = norm(h, postNorm);
        auto probabilities = mx::softmax(linear(hidden, router), -1, true);
        auto partition = mx::argpartition(probabilities, -qwen.top, -1);
        auto indices = mx::slice(partition, {0, 0, qwen.experts - qwen.top}, {1, rows, qwen.experts});
        auto scores = mx::take_along_axis(probabilities, indices, -1);
        scores = mx::divide(scores, mx::sum(scores, -1, true));
        return {h, hidden, indices, mx::expand_dims(scores, -1)};
    }

private:
    mx::array decode(const mx::array& x, std::size_t layer, int pos) {
        const auto base = layer * layerFields;
        auto r = route(tensors, base, caches[layer], x, pos);
        auto mixed = apply(tensors, *layout, r.hidden, r.indices, r.scores, base + expertBank);
        return mx::add(r.residual, mixed);
    }

    static Bytes encode(mx::array result, int rows, int width) {
        const auto n = std::size_t(rows) * width * 2;
        require(result.shape() == mx::Shape{1, rows, width} && result.dtype() == mx::bfloat16);
        result.eval();
        require(result.flags().row_contiguous && result.nbytes() == n);
        finite({result.data<Byte>(), n});
        Bytes reply(n + 1);
        reply.front() = ok;
        std::memcpy(reply.data() + 1, result.data<Byte>(), n);
        return reply;
    }

    Bytes stage(Input body) {
        require(body.size() >= 4 && body[1] >= 1 && body[1] <= maxRows);
        const int rows = body[1];
        const int pos = int(body[2]) * 256 + body[3];
        require((pos == 0 || pos == position) && pos + rows <= maxTokens);
        const auto bytes = body.subspan(4);
        require(bytes.size() == std::size_t(rows) * qwen.width * 2);
        finite(bytes);
        auto x = bf16(bytes, {1, rows, qwen.width});
        for (std::size_t i = 0; i < caches.size(); ++i) x = decode(x, i, pos);
        auto reply = encode(mx::contiguous(x), rows, qwen.width);
        for (const auto& cache : caches) cache.validate(pos, rows);
        position = pos + rows;
        return reply;
    }

    // Return unweighted per-expert results. The owner performs the original
    // reduction in router order, including experts evaluated on that machine.
    Bytes selected(Input body) const {
        require(catalog && body.size() >= 2 && body[1] && body[1] <= layout->top);
        const int n = body[1], width = layout->width;
        require(body.size() == std::size_t(2 + n + width * 2));
        auto slots = body.subspan(2, n);
        for (int i = 0; i < n; ++i) {
            require(slots[i] < layout->experts);
            for (int j = 0; j < i; ++j) require(slots[i] != slots[j]);
        }
        auto input = body.subspan(2 + n);
        validatePlane(input);
        mx::array x(mx::allocator::malloc(input.size()), {1, 1, 1, 1, width}, scalar());
        std::memcpy(x.data<Byte>(), input.data(), input.size());
        auto ids = mx::array(slots.data(), {1, 1, n}, mx::uint32);
        auto project = [&](const mx::array& value, int i) {
            return mx::gather_qmm(value, tensors[i], tensors[i + 1], tensors[i + 2],
                                  std::nullopt, ids, true, 64, 4, "affine", std::nullopt, false);
        };
        auto y = mx::contiguous(project(swiglu(project(x, 0), project(x, 3)), 6));
        y.eval();
        require(y.dtype() == scalar() && y.flags().row_contiguous && y.nbytes() == std::size_t(n * width * 2));
        validatePlane({y.data<Byte>(), y.nbytes()});
        Bytes result(1 + y.nbytes());
        result[0] = ok;
        std::memcpy(result.data() + 1, y.data<Byte>(), y.nbytes());
        return result;
    }

    Bytes forward(Input body) const {
        require(body.size() >= 2 && body[1] >= 1 && body[1] <= maxRows);
        const int rows = body[1];
        const int width = layout->width;
        const int top = layout->top;
        const std::size_t n = rows * width * 2;
        const std::size_t slots = rows * top;
        require(body.size() == 2 + n + slots * 3);
        auto input = body.subspan(2, n);
        auto ids = body.subspan(2 + n, slots);
        auto scores = body.subspan(2 + n + slots);
        finite(input);
        validateRoutes(*layout, rows, ids, scores);
        auto result = apply(tensors, *layout, bf16(input, {1, rows, width}),
                            mx::array(ids.data(), {1, rows, top}, mx::uint32),
                            bf16(scores, {1, rows, top, 1}));
        return encode(result, rows, width);
    }

public:
    Bytes handle(Input body) {
        require(!body.empty() && body.size() <= chunk + 1);
        if (!layout) {
            begin(body);
        } else if (remaining) {
            require(body[0] == 2);
            upload(body.subspan(1));
        } else if (body[0] == 12 && catalog) {
            beginPatch(body.subspan(1));
        } else if (body[0] == 10 && catalog) {
            return selected(body);
        } else if (body[0] == 3 && caches.empty()) {
            require(!catalog || (catalog == 1 && layout->experts == qwen.experts));
            return forward(body);
        } else if (body[0] == 6 && !caches.empty()) {
            return stage(body);
        } else {
            require(body.size() == 1 && body[0] == 4);
            caches.clear();
            position = 0;
            fields.clear();
            tensors.clear();
            layout.reset();
            catalog = 0;
            mx::synchronize();
            mx::clear_cache();
        }
        return {ok};
    }
};

bool readExact(std::span<Byte> target) {
    const auto full = target.size();
    while (!target.empty()) {
        const auto n = ::read(STDIN_FILENO, target.data(), target.size());
        if (n < 0 && errno == EINTR) continue;
        if (!n && target.size() == full) return false;
        require(n > 0);
        target = target.subspan(n);
    }
    return true;
}

void send(int channel, Input data) {
    while (!data.empty()) {
        const auto n = ::write(channel, data.data(), data.size());
        if (n < 0 && errno == EINTR) continue;
        require(n > 0);
        data = data.subspan(n);
    }
}

void run(int channel) {
    require(mx::metal::is_available());
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(32 * 1024 * 1024);
    Provider provider;
    send(channel, {&ok, 1});
    std::array<Byte, 5> header;
    while (readExact(header)) {
        const auto length = std::uint32_t(header[1]) << 24 | std::uint32_t(header[2]) << 16 |
                            std::uint32_t(header[3]) << 8 | header[4];
        require(header[0] == marker && length >= 1 && length <= chunk + 1);
        Bytes request(length);
        require(readExact(request));
        const auto reply = provider.handle(request);
        const auto count = reply.size();
        require(count >= 1 && count <= chunk + 1);
        header = {marker, Byte(count >> 24), Byte(count >> 16), Byte(count >> 8), Byte(count)};
        send(channel, header);
        send(channel, reply);
    }
}
#include "Whole.hpp"
#include "DeepSeekQ4.hpp"
#include "LargeStage.hpp"
} // namespace

int main(int argc, char** argv) {
    const bool whole = argc == 2 && std::strcmp(argv[1], "--whole-qwen") == 0;
    const bool large = argc == 2 && std::strcmp(argv[1], "--large-stage") == 0;
    const bool routedQ4 = argc == 2 && std::strcmp(argv[1], "--large-stage-q4") == 0;
    if (!whole && !large && !routedQ4 && argc != 1) return 1;
    // Keep diagnostics from native libraries out of the protocol stream.
    const int channel = ::dup(STDOUT_FILENO);
    if (channel < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    try {
        if (whole) runWhole(channel);
        else if (large || routedQ4) runLargeStage(channel, routedQ4);
        else run(channel);
        return 0;
    } catch (...) {
        // EOF revokes this single grant. Do not log model inputs or paths.
        return 1;
    }
}
