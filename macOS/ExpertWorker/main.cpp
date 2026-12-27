// One local qwen3-mlx-q4-v1 bank. Only the two compiled tensor layouts are valid.
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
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

class Provider {
    std::optional<Layout> layout;
    std::size_t remaining = 0;
    std::size_t offset = 0;
    std::vector<mx::array> tensors;

    void nextTensor() {
        const auto [experts, width, inner, top] = *layout;
        const auto index = tensors.size();
        require(index < 9);
        const bool down = index >= 6;
        const bool weight = index % 3 == 0;
        const int outputs = down ? width : inner;
        const int columns = (down ? inner : width) / (weight ? 8 : 64);
        const std::size_t bytes = std::size_t(experts) * outputs * columns * (weight ? 4 : 2);
        // Upload directly into the final MLX allocation, one tensor at a time.
        tensors.emplace_back(mx::allocator::malloc(bytes), mx::Shape{experts, outputs, columns},
                             weight ? mx::uint32 : mx::bfloat16);
    }

    void upload(Input data) {
        require(remaining && data.size() == std::min(chunk, remaining));
        while (!data.empty()) {
            if (offset == 0) nextTensor();
            auto& field = tensors.back();
            const auto part = std::min(data.size(), field.nbytes() - offset);
            std::memcpy(field.data<Byte>() + offset, data.data(), part);
            offset += part;
            remaining -= part;
            data = data.subspan(part);
            if (offset == field.nbytes()) {
                if (field.dtype() == mx::bfloat16) finite({field.data<Byte>(), field.nbytes()});
                offset = 0;
            }
        }
        require(remaining || (offset == 0 && tensors.size() == 9));
    }

    mx::array apply(const mx::array& input, const mx::array& indices, const mx::array& scores) const {
        const auto [experts, width, inner, top] = *layout;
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
            return mx::gather_qmm(value, tensors[start], tensors[start + 1], tensors[start + 2],
                                  std::nullopt, ids, true, 64, 4, "affine", std::nullopt, sorted);
        };
        auto up = project(x, 3);
        auto gate = project(x, 0);
        auto y = project(swiglu(gate, up), 6);
        if (inverse) y = mx::take(y, *inverse, 0);
        y = mx::reshape(y, {1, rows, top, width});
        auto result = mx::sum(mx::multiply(y, scores), -2);
        return mx::contiguous(mx::astype(result, mx::bfloat16));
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
        auto result = apply(bf16(input, {1, rows, width}),
                            mx::array(ids.data(), {1, rows, top}, mx::uint32),
                            bf16(scores, {1, rows, top, 1}));
        require(result.shape() == mx::Shape{1, rows, width} && result.nbytes() == n);
        result.eval();
        finite({result.data<Byte>(), n});
        Bytes reply(n + 1);
        reply.front() = ok;
        std::memcpy(reply.data() + 1, result.data<Byte>(), n);
        return reply;
    }

public:
    Bytes handle(Input body) {
        require(!body.empty() && body.size() <= chunk + 1);
        if (!layout) {
            require(body.size() == 2 && body[0] == 1 && (body[1] == 1 || body[1] == 2));
            layout = body[1] == 1 ? tiny : qwen;
            remaining = layout->bankBytes();
        } else if (remaining) {
            require(body[0] == 2);
            upload(body.subspan(1));
        } else if (body[0] == 3) {
            return forward(body);
        } else {
            require(body.size() == 1 && body[0] == 4);
            tensors.clear();
            layout.reset();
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
} // namespace

int main(int argc, char**) {
    if (argc != 1) return 1;
    // Keep diagnostics from native libraries out of the protocol stream.
    const int channel = ::dup(STDOUT_FILENO);
    if (channel < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    try {
        run(channel);
        return 0;
    } catch (...) {
        // EOF revokes this single grant. Do not log model inputs or paths.
        return 1;
    }
}
