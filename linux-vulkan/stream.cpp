#include "stream.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace ramo {
namespace {
using Data = std::vector<uint16_t>;
constexpr size_t MiB = 1024 * 1024;
void require(bool ok) {
    if (!ok) throw std::runtime_error("Invalid weight or cache budget");
}
Data load(Plane p) {
    require(p.bytes() > 0 && p.bytes() <= 400 * MiB);
    Data out(p.bytes() / 2);
    size_t cursor = 0;
    while (cursor < p.bytes()) {
        auto n = pread(p.fd, reinterpret_cast<char*>(out.data()) + cursor,
                       std::min(p.bytes() - cursor, MiB), p.offset + cursor);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0);
        cursor += size_t(n);
    }
    return out;
}

// Up to 18 routed reads (99 MiB) can overlap the last idle batch (at most
// one 400 MiB head or three small projections). Only the owner uses Vulkan.
class Readers {
    std::mutex lock;
    std::condition_variable changed;
    std::deque<std::packaged_task<Data()>> jobs;
    bool stop = false;
    std::vector<std::thread> threads;
    void run() {
        for (;;) {
            std::unique_lock guard(lock);
            changed.wait(guard, [this]{ return stop || !jobs.empty(); });
            if (stop) return;
            auto next = std::move(jobs.front());
            jobs.pop_front();
            guard.unlock();
            next();
        }
    }
    void close() {
        { std::lock_guard guard(lock); stop = true; }
        changed.notify_all();
        for (auto& t : threads) t.join();
    }
public:
    Readers() {
        try {
            for (int i = 0; i < 3; ++i) threads.emplace_back([this]{ run(); });
        } catch (...) { close(); throw; }
    }
    ~Readers() { close(); }
    auto submit(Plane p) {
        std::packaged_task<Data()> job([p]{ return load(p); });
        auto reply = job.get_future();
        { std::lock_guard guard(lock); jobs.push_back(std::move(job)); }
        changed.notify_one();
        return reply;
    }
};
}

struct Stream::Impl {
    struct Slot {
        int id;
        size_t bytes;
        uint64_t age;
        unsigned reuse;
        bool routed;
    };
    struct Warm {
        std::string name;
        std::future<Data> data;
    };
    Device& gpu;
    const Planes planes;
    const int firstLayer;
    std::map<std::string, Slot> resident;
    std::map<std::string, Vec> norms;
    std::map<std::string, std::future<Data>> pending;
    std::set<std::string> active;
    std::deque<std::string> ahead;
    std::deque<Warm> warm;
    size_t footprint = 0;
    int warmFirst = 0;
    Readers readers;
    StreamStats counters;
    size_t used = 0;
    uint64_t clock = 0;
    unsigned groups = 0;
    int serial = 0;

    Impl(Device& d, Planes p, int first) : gpu(d), planes(std::move(p)), firstLayer(first) {
        require(first == 0 || first == 23);
    }
    ~Impl() {
        for (const auto& [name, entry] : resident) gpu.drop(entry.id);
    }

    Plane plane(const std::string& name, int rows, int cols) const {
        auto p = planes.at(name);
        require(rows > 0 && p.rows == rows && p.cols == cols);
        return p;
    }

    void makeRoom(size_t bytes, size_t limit) {
        require(bytes <= limit);
        // Each reuse protects a projection for half a cache scan. Cap and
        // age credits so an old hot set cannot crowd out a changing prompt.
        constexpr size_t projectionBytes = 2048 * 1408 * sizeof(uint16_t);
        const auto credit = limit / (2 * projectionBytes);
        auto priority = [credit](const Slot& s) { return s.age + s.reuse * credit; };
        while (used > limit - bytes) {
            // Keep the head, shared experts, attention and the current six
            // routed experts. Evict old routed projections before new ones.
            auto victim = resident.end();
            for (auto it = resident.begin(); it != resident.end(); ++it) {
                if (!it->second.routed || active.contains(it->first)) continue;
                if (victim == resident.end() || priority(it->second) < priority(victim->second)) victim = it;
            }
            // The full model's dense projections and head alone use 2,101.5
            // MiB. On smaller budgets stream those too, after routed misses.
            if (victim == resident.end() && firstLayer == 0) {
                for (auto it = resident.begin(); it != resident.end(); ++it) {
                    if (it->second.routed) continue;
                    if (victim == resident.end() || it->second.age < victim->second.age) victim = it;
                }
            }
            require(victim != resident.end());
            gpu.drop(victim->second.id);
            used -= victim->second.bytes;
            resident.erase(victim);
            ++counters.evictions;
        }
    }

    auto warming(const std::string& name) {
        return std::find_if(warm.begin(), warm.end(), [&](const auto& w){ return w.name == name; });
    }

    int upload(const std::string& name, const Data& data, bool speculative) {
        const size_t bytes = data.size() * sizeof(uint16_t);
        require(serial < std::numeric_limits<int>::max());
        int id = ++serial;
        gpu.upload(id, data.data(), data.size());
        bool routed = name.find(".experts.") != std::string::npos;
        resident.emplace(name, Slot{id, bytes, speculative ? 0 : ++clock, 0, routed});
        used += bytes;
        ++counters.uploads;
        if (speculative) ++counters.warmUploads;
        counters.peakBytes = std::max<uint64_t>(counters.peakBytes, used);
        return id;
    }

    int bind(const std::string& name, Plane p) {
        if (auto slot = resident.find(name); slot != resident.end()) {
            if (!slot->second.age) ++counters.warmHits;
            else slot->second.reuse = std::min(3u, slot->second.reuse + 1);
            slot->second.age = ++clock;
            ++counters.hits;
            return slot->second.id;
        }
        makeRoom(p.bytes(), gpu.budget());
        // A prompt can arrive while a reader is still in flight. Consume
        // that exact read instead of dispatching it twice.
        if (auto it = warming(name); it != warm.end()) {
            auto data = it->data.get();
            warm.erase(it);
            return upload(name, data, false);
        }
        auto job = pending.extract(name);
        auto data = job.empty() ? load(p) : job.mapped().get();
        counters.readBytes += p.bytes();
        return upload(name, data, false);
    }

    void plan(int first) {
        warmFirst = first;
        std::deque<std::string> routed;
        // Only the approved stage. Never read an embedding or upstream
        // layer speculatively, even if its descriptor is present.
        for (int layer = first; layer < first + 4; ++layer) {
            const auto prefix = "model.layers." + std::to_string(layer) + ".";
            for (auto it = planes.lower_bound(prefix); it != planes.end() && it->first.starts_with(prefix); ++it) {
                if (!it->second.cols) continue;
                footprint += it->second.bytes();
                if (it->first.find(".experts.") == std::string::npos) ahead.push_back(it->first);
                else routed.push_back(it->first);
            }
        }
        if (auto it = planes.find("lm_head.weight"); it != planes.end()) {
            footprint += it->second.bytes();
            ahead.push_back(it->first);
        }
        ahead.insert(ahead.end(), routed.begin(), routed.end());
    }

    void idle(int first, const std::function<bool()>& ready) {
        require(pending.empty() && (!warmFirst || warmFirst == first));
        active.clear();
        if (ready()) return;
        if (!warmFirst) plan(first);
        while (!ready()) {
            auto limit = gpu.budget();
            makeRoom(0, limit);
            // Three small projections or one 400 MiB head may be in
            // flight. The six routed experts still get demand priority.
            while (warm.size() < 3 && !ahead.empty()) {
                const auto& name = ahead.front();
                if (resident.contains(name)) {
                    ahead.pop_front();
                    continue;
                }
                if (footprint > limit && name.find(".experts.") != std::string::npos) break;
                if (ready()) return;
                if (!warm.empty() && (warm.front().name == "lm_head.weight" || name == "lm_head.weight"))
                    break;
                auto p = planes.at(name);
                warm.push_back({name, readers.submit(p)});
                counters.readBytes += p.bytes();
                ahead.pop_front();
            }
            if (warm.empty()) return;
            auto& w = warm.front();
            if (w.data.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) continue;
            if (ready()) return;
            auto data = w.data.get();
            // No speculative upload may displace a useful weight. Shrink
            // or skip unfinished warm-up when another app needs the card.
            limit = gpu.budget();
            if (used <= limit && data.size() * sizeof(uint16_t) <= limit - used)
                upload(w.name, data, true);
            warm.pop_front();
        }
    }
};

Stream::Stream(Device& d, Planes p, int firstLayer)
    : impl(std::make_unique<Impl>(d, std::move(p), firstLayer)) {}
Stream::~Stream() = default;
StreamStats Stream::stats() const { return impl->counters; }
void Stream::resetSequence() {
    // All routed reads must have been consumed by the previous forward pass.
    auto& s = *impl;
    require(s.firstLayer == 0 && s.pending.empty() && s.warm.empty());
    s.gpu.clearActivations();
    s.active.clear();
    s.groups = 0;
    s.clock = 1;
    for (auto& [name, slot] : s.resident) {
        slot.age = s.clock;
        slot.reuse = 0;
    }
    s.makeRoom(0, s.gpu.budget());
    s.counters = {};
    s.counters.peakBytes = s.used;
}

void Stream::warmIdle(int firstLayer, const std::function<bool()>& inputReady) {
    require(firstLayer == 23 && impl->firstLayer == 23);
    impl->idle(firstLayer, inputReady);
}

Vec Stream::embedding(uint32_t token) {
    require(impl->firstLayer == 0 && token < 102400);
    auto row = impl->plane("model.embed_tokens.weight", 102400, 2048);
    row.rows = 1;
    row.offset += token * row.bytes();
    const auto raw = load(row);
    impl->counters.readBytes += row.bytes();
    Vec output;
    output.reserve(raw.size());
    for (auto b : raw) output.push_back(std::bit_cast<float>(uint32_t(b) << 16));
    return output;
}

Vec Stream::vector(const std::string& name, int length) {
    if (auto it = impl->norms.find(name); it != impl->norms.end()) {
        require(int(it->second.size()) == length);
        return it->second;
    }
    require(length == 2048 || length == 512);
    auto raw = load(impl->plane(name, length, 0));
    impl->counters.readBytes += raw.size() * 2;
    Vec result;
    result.reserve(raw.size());
    for (auto b : raw) result.push_back(std::bit_cast<float>(uint32_t(b) << 16));
    impl->norms.emplace(name, result);
    return result;
}

Vec Stream::linear(const std::string& name, int rows, const Vec& x) {
    require(!x.empty() && x.size() <= 16384);
    auto p = impl->plane(name, rows, int(x.size()));
    return impl->gpu.matvec(impl->bind(name, p), rows, p.cols, x);
}

void Stream::prepare(int layer, const std::vector<int>& ids) {
    require(impl->pending.empty() && layer > 0 && layer >= impl->firstLayer && layer <= 26 && ids.size() == 6);
    impl->active.clear();
    std::vector<std::pair<std::string, Plane>> requests;
    for (int id : ids) {
        require(id >= 0 && id < 64);
        const auto base = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(id) + ".";
        for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            const auto name = base + part;
            require(impl->active.insert(name).second);
            bool down = part[0] == 'd';
            auto p = impl->plane(name, down ? 2048 : 1408, down ? 1408 : 2048);
            if (!impl->resident.contains(name) && impl->warming(name) == impl->warm.end())
                requests.emplace_back(name, p);
        }
    }
    if (++impl->groups % 16 == 0) {
        for (auto& [name, slot] : impl->resident) slot.reuse /= 2;
    }
    impl->makeRoom(0, impl->gpu.budget());
    for (const auto& [name, p] : requests) {
        impl->pending.emplace(name, impl->readers.submit(p));
        ++impl->counters.scheduled;
    }
}
}
