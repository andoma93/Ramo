#include "stream.hpp"
#include "q4.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fcntl.h>
#include <future>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ramo {
namespace {
using Data = std::vector<uint16_t>;
constexpr size_t MiB = 1024 * 1024;
void require(bool ok) {
    if (!ok) throw std::runtime_error("Invalid weight or cache budget");
}
void readPlane(Plane p, void* dest) {
    size_t cursor = 0;
    while (cursor < p.readBytes()) {
        auto n = pread(p.fd, static_cast<char*>(dest) + cursor,
                       std::min(p.readBytes() - cursor, MiB), p.offset + cursor);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0);
        cursor += size_t(n);
    }
}
Data load(Plane p, bool nativeQ4 = false) {
    require(p.bytes() > 0 && p.bytes() <= 400 * MiB);
    require(!p.packed || p.bytes() == 2048 * 1408 * sizeof(uint16_t));
    Data out(p.uploadBytes(nativeQ4) / sizeof(uint16_t));
    if (p.packed && !nativeQ4) {
        const size_t count = out.size() / 32;
        auto blocks = std::make_unique_for_overwrite<q4::Block[]>(count);
        readPlane(p, blocks.get());
        q4::expand(blocks.get(), count, out.data());
    } else {
        readPlane(p, out.data());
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
    auto submit(Plane p, bool nativeQ4) {
        std::packaged_task<Data()> job([p, nativeQ4]{ return load(p, nativeQ4); });
        auto reply = job.get_future();
        { std::lock_guard guard(lock); jobs.push_back(std::move(job)); }
        changed.notify_one();
        return reply;
    }
};
}

void applyQ4(Planes& planes, int fd) {
    struct stat st{};
    require(fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && uint64_t(st.st_size) == q4::fileBytes);
    require((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
    uint64_t offset = 0;
    for (auto* p : q4::routed(planes)) {
        p->fd = fd;
        p->packed = true;
        p->offset = offset;
        offset += p->readBytes();
    }
    require(offset == q4::fileBytes);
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
    const bool nativeQ4;
    const Planes planes;
    const int firstLayer;
    std::map<std::string, Slot> resident;
    std::map<std::string, Vec> norms;
    std::map<std::string, std::future<Data>> pending;
    std::set<std::string> active;
    // The set protects live projections during eviction. Keep router order
    // separately so each grouped result still belongs to the right expert.
    std::vector<std::string> ordered;
    bool expectDown = false;
    std::deque<std::string> ahead;
    std::deque<Warm> warm;
    size_t footprint = 0;
    int warmFirst = -1;
    Readers readers;
    StreamStats counters;
    std::chrono::steady_clock::duration readWait{};
    size_t used = 0;
    uint64_t clock = 0;
    unsigned groups = 0;
    int serial = 0;

    Impl(Device& d, Planes p, int first)
        : gpu(d), nativeQ4(d.supportsQ4()), planes(std::move(p)), firstLayer(first) {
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

    // Measure only foreground stalls, including CPU unpacking that did
    // not overlap other work. Adding up reader times would overcount it.
    template<typename F> Data wait(F read) {
        const auto start = std::chrono::steady_clock::now();
        Data data = read();
        readWait += std::chrono::steady_clock::now() - start;
        return data;
    }

    // A replacement of exactly the same size can overwrite the victim's
    // GPU slot. Shrinking the budget (bytes == 0) always releases storage.
    int makeRoom(size_t bytes, size_t limit) {
        require(bytes <= limit);
        // Each reuse protects a projection for half a cache scan. Cap and
        // age credits so an old hot set cannot crowd out a changing prompt.
        auto priority = [limit](const Slot& s) { return s.age + s.reuse * (limit / (2 * s.bytes)); };
        while (used > limit - bytes) {
            // Keep the head, shared experts, attention and the current six
            // routed experts. Evict old routed projections before new ones.
            auto victim = resident.end();
            uint64_t best = 0;
            for (auto it = resident.begin(); it != resident.end(); ++it) {
                if (!it->second.routed) continue;
                auto rank = priority(it->second);
                // Checking long names on every cached matrix can dominate
                // the selection. Compare only potential victims by name.
                if (victim != resident.end() && rank >= best) continue;
                if (active.contains(it->first)) continue;
                victim = it;
                best = rank;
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
            int id = victim->second.id;
            bool recycle = bytes == victim->second.bytes && used <= limit;
            used -= victim->second.bytes;
            resident.erase(victim);
            ++counters.evictions;
            if (recycle) return id;
            gpu.drop(id);
        }
        return 0;
    }

    auto warming(const std::string& name) {
        return std::find_if(warm.begin(), warm.end(), [&](const auto& w){ return w.name == name; });
    }

    int upload(const std::string& name, const Data& data, bool speculative) {
        const auto& p = planes.at(name);
        require(data.size() * sizeof(uint16_t) == p.uploadBytes(nativeQ4));
        const size_t bytes = p.residentBytes(nativeQ4);
        require(serial < std::numeric_limits<int>::max());
        int id = speculative ? 0 : makeRoom(bytes, gpu.budget());
        if (!id) id = ++serial;
        try {
            if (nativeQ4 && p.packed) gpu.uploadQ4(id, data.data(), data.size());
            else gpu.upload(id, data.data(), data.size());
            bool routed = name.find(".experts.") != std::string::npos;
            resident.emplace(name, Slot{id, bytes, speculative ? 0 : ++clock, 0, routed});
        } catch (...) {
            gpu.drop(id);
            throw;
        }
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
        // A prompt can arrive while a reader is still in flight. Consume
        // that exact read instead of dispatching it twice.
        if (auto it = warming(name); it != warm.end()) {
            const bool ready = it->data.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
            auto data = ready ? it->data.get() : wait([&]{ return it->data.get(); });
            if (!ready) counters.warmStallBytes += p.readBytes();
            warm.erase(it);
            return upload(name, data, false);
        }
        auto job = pending.extract(name);
        auto data = wait([&]{ return job.empty() ? load(p, nativeQ4) : job.mapped().get(); });
        counters.readBytes += p.readBytes();
        return upload(name, data, false);
    }

    void plan(int first) {
        warmFirst = first;
        if (first == 0) {
            // Both slots always need these early projections. Queue in
            // execution order. No token IDs, routed experts or 400 MiB head.
            for (int layer = 0; layer < 4; ++layer) {
                auto prefix = "model.layers." + std::to_string(layer) + ".";
                auto add = [&](const std::string& path) {
                    auto name = prefix + path + ".weight";
                    if (planes.contains(name)) ahead.push_back(std::move(name));
                };
                for (auto part : {"kv_a_proj_with_mqa", "kv_b_proj", "q_proj", "o_proj"})
                    add(std::string("self_attn.") + part);
                if (layer) add("mlp.gate");
                for (auto part : {"gate_proj", "up_proj", "down_proj"})
                    add(std::string(layer ? "mlp.shared_experts." : "mlp.") + part);
            }
            return;
        }
        std::deque<std::string> routed;
        // Only the approved stage. Never read an embedding or upstream
        // layer speculatively, even if its descriptor is present.
        for (int layer = first; layer < first + 4; ++layer) {
            const auto prefix = "model.layers." + std::to_string(layer) + ".";
            for (auto it = planes.lower_bound(prefix); it != planes.end() && it->first.starts_with(prefix); ++it) {
                if (!it->second.cols) continue;
                footprint += it->second.residentBytes(nativeQ4);
                if (it->first.find(".experts.") == std::string::npos) ahead.push_back(it->first);
                else routed.push_back(it->first);
            }
        }
        if (auto it = planes.find("lm_head.weight"); it != planes.end()) {
            footprint += it->second.residentBytes(nativeQ4);
            ahead.push_back(it->first);
        }
        ahead.insert(ahead.end(), routed.begin(), routed.end());
    }

    void idle(int first, const std::function<bool()>& ready, const std::function<bool()>& waitInput) {
        require(pending.empty() && (warmFirst == -1 || warmFirst == first));
        if (first == 0 && warmFirst == 0 && ahead.empty() && warm.empty()) return;
        active.clear();
        if (ready()) return;
        if (warmFirst == -1) plan(first);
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
                if (first == 0) {
                    // Skip speculative reads on a full cache. Keep at most
                    // one large layer-zero matrix or three small ones.
                    if (used > limit || p.residentBytes(nativeQ4) > limit - used) break;
                    if (!warm.empty() && (p.bytes() > 16 * MiB ||
                        planes.at(warm.front().name).bytes() > 16 * MiB)) break;
                }
                warm.push_back({name, readers.submit(p, nativeQ4)});
                counters.readBytes += p.readBytes();
                ahead.pop_front();
            }
            if (warm.empty()) return;
            auto& w = warm.front();
            if (w.data.wait_for(std::chrono::milliseconds(waitInput ? 0 : 1)) != std::future_status::ready) {
                if (waitInput && waitInput()) return;
                continue;
            }
            if (ready()) return;
            auto data = w.data.get();
            // No speculative upload may displace a useful weight. Shrink
            // or skip unfinished warm-up when another app needs the card.
            limit = gpu.budget();
            if (used <= limit && planes.at(w.name).residentBytes(nativeQ4) <= limit - used)
                upload(w.name, data, true);
            warm.pop_front();
        }
    }
};

Stream::Stream(Device& d, Planes p, int firstLayer)
    : impl(std::make_unique<Impl>(d, std::move(p), firstLayer)) {}
Stream::~Stream() = default;
StreamStats Stream::stats() const {
    StreamStats out = impl->counters;
    out.readWaitMicros = std::chrono::duration_cast<std::chrono::microseconds>(impl->readWait).count();
    return out;
}
void Stream::resetSequence() {
    // All routed reads must have been consumed by the previous forward pass.
    auto& s = *impl;
    // Outstanding deterministic reads contain only verified weights and
    // survive slot changes just like resident projections.
    require(s.firstLayer == 0 && s.pending.empty());
    s.gpu.clearActivations();
    s.active.clear();
    s.ordered.clear();
    s.expectDown = false;
    s.groups = 0;
    s.clock = 1;
    for (auto& [name, slot] : s.resident) {
        slot.age = s.clock;
        slot.reuse = 0;
    }
    s.makeRoom(0, s.gpu.budget());
    s.counters = {};
    s.readWait = {};
    s.counters.peakBytes = s.used;
}

void Stream::warmIdle(int firstLayer, const std::function<bool()>& inputReady,
                      const std::function<bool()>& waitForInput) {
    require(firstLayer == impl->firstLayer);
    impl->idle(firstLayer, inputReady, waitForInput);
}

Vec Stream::embedding(uint32_t token) {
    require(impl->firstLayer == 0 && token < 102400);
    auto row = impl->plane("model.embed_tokens.weight", 102400, 2048);
    row.rows = 1;
    row.offset += token * row.bytes();
    const auto raw = impl->wait([&]{ return load(row); });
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
    auto raw = impl->wait([&]{ return load(impl->plane(name, length, 0)); });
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

bool Stream::groupedQ4() const {
    return impl->ordered.size() == 18;
}

bool Stream::residentQ4() const {
    return groupedQ4() && !impl->expectDown && impl->gpu.supportsResidentQ4();
}

Vec Stream::mixQ4(const Vec& x, std::span<const float> scores, const Vec& shared) {
    auto& s = *impl;
    require(residentQ4() && x.size() == 2048 && scores.size() == 6 && shared.size() == 2048);
    s.makeRoom(0, s.gpu.budget());
    std::array<int, 18> slots{};
    // Match the old two-pass upload order and keep all 18 active slots
    // protected from eviction until the whole dispatch completes.
    for (auto pass : {RoutedPass::GateUp, RoutedPass::Down}) {
        auto shape = routedShape(pass);
        for (size_t i = 0; i < slots.size(); ++i) {
            if ((i % 3 == 2) != (pass == RoutedPass::Down)) continue;
            const auto& name = s.ordered[i];
            require(s.active.contains(name));
            slots[i] = s.bind(name, s.plane(name, shape.rows, shape.cols));
        }
    }
    auto result = s.gpu.mixQ4(slots, x, scores, shared);
    s.ordered.clear();
    return result;
}

Vec Stream::projectQ4(RoutedPass pass, const Vec& x) {
    auto& s = *impl;
    const auto [count, rows, cols, inputs] = routedShape(pass);
    require(groupedQ4() && x.size() == size_t(inputs) &&
            pass == (s.expectDown ? RoutedPass::Down : RoutedPass::GateUp));
    s.makeRoom(0, s.gpu.budget());
    std::array<int, 12> slots{};
    int n = 0;
    for (size_t i = 0; i < s.ordered.size(); ++i) {
        // prepare() stores the gate, up and down projections of each expert.
        if ((i % 3 == 2) != s.expectDown) continue;
        const auto& name = s.ordered[i];
        require(s.active.contains(name));
        slots[n++] = s.bind(name, s.plane(name, rows, cols));
    }
    require(n == count);
    auto result = s.gpu.projectQ4(pass, std::span(slots).first(n), x);
    if (s.expectDown) s.ordered.clear();
    s.expectDown = !s.expectDown;
    return result;
}

void Stream::prepare(int layer, const std::vector<int>& ids) {
    require(impl->pending.empty() && layer > 0 && layer >= impl->firstLayer && layer <= 26 && ids.size() == 6);
    impl->active.clear();
    impl->ordered.clear();
    impl->expectDown = false;
    const bool group = impl->firstLayer == 0 && impl->nativeQ4 && impl->gpu.supportsGroupedQ4();
    std::vector<std::pair<std::string, Plane>> requests;
    for (int id : ids) {
        require(id >= 0 && id < 64);
        const auto base = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(id) + ".";
        for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            const auto name = base + part;
            require(impl->active.insert(name).second);
            bool down = part[0] == 'd';
            auto p = impl->plane(name, down ? 2048 : 1408, down ? 1408 : 2048);
            if (group && p.packed) impl->ordered.push_back(name);
            if (!impl->resident.contains(name) && impl->warming(name) == impl->warm.end())
                requests.emplace_back(name, p);
        }
    }
    if (++impl->groups % 16 == 0) {
        for (auto& [name, slot] : impl->resident) slot.reuse /= 2;
    }
    impl->makeRoom(0, impl->gpu.budget());
    for (const auto& [name, p] : requests) {
        impl->pending.emplace(name, impl->readers.submit(p, impl->nativeQ4));
        ++impl->counters.scheduled;
    }
}
}
