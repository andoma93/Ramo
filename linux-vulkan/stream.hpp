#pragma once
#include "stage.hpp"
#include <functional>
#include <map>

namespace ramo {
struct Plane {
    int fd;
    uint64_t offset;
    int rows, cols; // cols == 0 for a normalization vector
    bool packed = false;
    size_t bytes() const { return 2ULL * rows * (cols ? cols : 1); }
    size_t readBytes() const { return packed ? bytes() / 64 * 20 : bytes(); }
    size_t uploadBytes(bool nativeQ4) const { return nativeQ4 ? readBytes() : bytes(); }
    size_t residentBytes(bool nativeQ4) const {
        if (!packed || !nativeQ4) return bytes();
        // A routed matrix is 1,760 KiB on disk. All supported Vulkan
        // weight granularities (64, 128 and 256 KiB) reserve 1,792 KiB.
        constexpr size_t page = 64 * 1024;
        return (readBytes() + page - 1) / page * page;
    }
};
using Planes = std::map<std::string, Plane>;
Planes checkpoint();
// The agent must verify the sidecar digest and pass its open descriptor.
void applyQ4(Planes& planes, int fd);

struct StreamStats {
    uint64_t readBytes = 0, uploads = 0, hits = 0, evictions = 0;
    uint64_t scheduled = 0, peakBytes = 0;
    uint64_t warmUploads = 0, warmHits = 0;
    // Bytes issued by idle prefetch and still in flight at demand time.
    // These are already included in readBytes at submission.
    uint64_t warmStallBytes = 0, readWaitMicros = 0;
};

// Per-grant state. The only paths to disk are pread calls on the verified
// read-only descriptors. Release all queued work and VRAM with the session.
class Stream final : public Weights {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Stream(Device& device, Planes planes, int firstLayer = 23);
    ~Stream();
    Vec embedding(uint32_t token);
    Vec vector(const std::string& name, int length) override;
    Vec linear(const std::string& name, int rows, const Vec& x) override;
    void prepare(int layer, const std::vector<int>& ids) override;
    bool groupedQ4() const override;
    Vec projectQ4(RoutedPass pass, const Vec& x) override;
    bool residentQ4() const override;
    Vec mixQ4(const Vec& x, std::span<const float> scores, const Vec& shared) override;
    void resetSequence() override;
    // Called on the Vulkan owner thread between frames, after replying.
    // Stop scheduling work as soon as the next input or EOF is available.
    void warmIdle(int firstLayer, const std::function<bool()>& inputReady,
                  const std::function<bool()>& waitForInput = {});
    StreamStats stats() const;
};
}
