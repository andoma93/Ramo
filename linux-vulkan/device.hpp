#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ramo {
using Vec = std::vector<float>;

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
    // Packed 20-byte blocks, with the length expressed in 16-bit words.
    virtual void uploadQ4(int, const uint16_t*, size_t) {
        throw std::runtime_error("Q4 storage unavailable");
    }
    virtual void drop(int slot) = 0;
    virtual void clearActivations() = 0;
    virtual Vec matvec(int slot, int rows, int cols, const Vec &x) = 0;
};
// On production paths only allow a dedicated AMD device.
std::unique_ptr<Device> openDevice(bool allowSoftware = false);
}
