#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ramo {
using Vec = std::vector<float>;

// Gate and up matrices alternate in router order and share one input.
// Down matrices use one distinct, contiguous activation per expert.
enum class RoutedPass { GateUp, Down };
struct RoutedShape {
    int count, rows, cols, inputFloats;
};
constexpr RoutedShape routedShape(RoutedPass pass) {
    return pass == RoutedPass::GateUp ? RoutedShape{12, 1408, 2048, 2048}
                                      : RoutedShape{6, 2048, 1408, 6 * 1408};
}

// A single stage owns the device. Upload removes the previous contents of
// the same slot. Resident slots must never exceed the configured budget.
class Device {
public:
    virtual ~Device() = default;
    virtual std::string name() const = 0;
    // Current ceiling for all weight buffers, including resident slots.
    // External memory pressure can reduce this between calls.
    virtual size_t budget() const = 0;
    virtual void upload(int slot, const uint16_t *bf16, size_t count) = 0;
    virtual bool supportsQ4() const { return false; }
    virtual bool supportsGroupedQ4() const { return false; }
    virtual Vec projectQ4(RoutedPass, std::span<const int>, const Vec&) {
        throw std::runtime_error("Grouped Q4 projections unavailable");
    }
    // A complete routed Q4 branch, including its shared-row addition.
    // Each consecutive slot triple is gate, up, down in router order.
    virtual bool supportsResidentQ4() const { return false; }
    virtual Vec mixQ4(std::span<const int>, const Vec&, std::span<const float>, const Vec&) {
        throw std::runtime_error("Resident Q4 experts unavailable");
    }
    // Packed 20-byte blocks, with the length expressed in 16-bit words.
    virtual void uploadQ4(int, const uint16_t*, size_t) {
        throw std::runtime_error("Q4 storage unavailable");
    }
    virtual void drop(int slot) = 0;
    virtual void clearActivations() = 0;
    virtual Vec matvec(int slot, int rows, int cols, const Vec &x) = 0;
};
// On production paths only allow a dedicated AMD device. The optional
// routed shader is needed only for a packed worker or its numeric probes.
std::unique_ptr<Device> openDevice(bool allowSoftware = false, bool residentQ4 = false);
}
