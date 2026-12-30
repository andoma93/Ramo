#pragma once
#include "device.hpp"
#include <array>
namespace ramo {
// The stage deals in named, row-major BF16 matrices. The weight store owns
// the loader, resident device slots and per-session counters.
class Weights {
public:
    virtual ~Weights() = default;
    virtual Vec vector(const std::string& name, int length) = 0;
    virtual Vec linear(const std::string& name, int rows, const Vec& x) = 0;
    // Schedule reads for the six active experts as soon as the router returns.
    virtual void prepare(int layer, const std::vector<int>& ids) = 0;
    // Only the active routed experts from prepare() are eligible.
    virtual bool groupedQ4() const { return false; }
    virtual Vec projectQ4(RoutedPass, const Vec&) {
        throw std::runtime_error("Grouped Q4 projections unavailable");
    }
    virtual bool residentQ4() const { return false; }
    virtual Vec mixQ4(const Vec&, std::span<const float>, const Vec&) {
        throw std::runtime_error("Resident Q4 experts unavailable");
    }
    virtual void resetSequence() = 0;
};

// One DeepSeek V2 Lite BF16 sequence ending after layer 26 and the LM head.
// Layer zero starts from a local embedding. A suffix starts from a hidden row.
class Stage {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Stage(Weights& weights, int firstLayer, int capacity, int skip);
    ~Stage();
    // Only a healthy full-model worker can start another independent prompt.
    void reset(int skip);
    uint32_t step(const Vec& x);
    // Both full-model sequences must share a weight store. An empty row
    // pauses that slot without advancing its attention history.
    std::array<uint32_t, 2> stepPair(Stage& other, const std::array<Vec, 2>& rows);
};
}
