#pragma once
#include "stage.hpp"
#include <functional>
#include <map>

namespace ramo {
struct Plane {
    int fd;
    uint64_t offset;
    int rows, cols; // cols == 0 for a normalization vector
    size_t bytes() const { return 2ULL * rows * (cols ? cols : 1); }
};
using Planes = std::map<std::string, Plane>;
Planes checkpoint();

struct StreamStats {
    uint64_t readBytes = 0, uploads = 0, hits = 0, evictions = 0;
    uint64_t scheduled = 0, peakBytes = 0;
    uint64_t warmUploads = 0, warmHits = 0;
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
    void resetSequence() override;
    // Called on the Vulkan owner thread between frames, after replying.
    // Stop scheduling work as soon as the next input or EOF is available.
    void warmIdle(int firstLayer, const std::function<bool()>& inputReady);
    StreamStats stats() const;
};
}
