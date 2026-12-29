#include "stream.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <future>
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

// At most 18 outstanding projections (99 MiB) across three readers.
// Workers never access the Vulkan queue or the mutable cache.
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
    struct Slot { int id; size_t bytes; uint64_t age; };
    Device& gpu;
    const Planes planes;
    std::map<std::string, Slot> resident;
    std::map<std::string, Vec> norms;
    std::map<std::string, std::future<Data>> pending;
    std::set<std::string> active;
    Readers readers;
    StreamStats counters;
    size_t used = 0;
    uint64_t clock = 0;
    int serial = 0;

    Impl(Device& d, Planes p) : gpu(d), planes(std::move(p)) {}
    ~Impl() {
        for (const auto& [name, entry] : resident) gpu.drop(entry.id);
    }

    Plane plane(const std::string& name, int rows, int cols) const {
        auto p = planes.at(name);
        require(rows > 0 && p.rows == rows && p.cols == cols);
        return p;
    }

    void makeRoom(size_t bytes) {
        require(bytes <= gpu.budget());
        while (used > gpu.budget() - bytes) {
            // Keep the head, shared experts, attention and the current six
            // routed experts. Evict old routed projections before new ones.
            auto victim = resident.end();
            for (auto it = resident.begin(); it != resident.end(); ++it) {
                if (active.contains(it->first) || it->first.find(".experts.") == std::string::npos) continue;
                if (victim == resident.end() || it->second.age < victim->second.age) victim = it;
            }
            require(victim != resident.end());
            gpu.drop(victim->second.id);
            used -= victim->second.bytes;
            resident.erase(victim);
            ++counters.evictions;
        }
    }

    int bind(const std::string& name, Plane p) {
        if (auto slot = resident.find(name); slot != resident.end()) {
            slot->second.age = ++clock;
            ++counters.hits;
            return slot->second.id;
        }
        makeRoom(p.bytes());
        auto job = pending.extract(name);
        auto data = job.empty() ? load(p) : job.mapped().get();
        counters.readBytes += p.bytes();
        int id = ++serial;
        gpu.upload(id, data.data(), data.size());
        resident.emplace(name, Slot{id, p.bytes(), ++clock});
        used += p.bytes();
        ++counters.uploads;
        counters.peakBytes = std::max<uint64_t>(counters.peakBytes, used);
        return id;
    }
};

Stream::Stream(Device& d, Planes p) : impl(std::make_unique<Impl>(d, std::move(p))) {}
Stream::~Stream() = default;
StreamStats Stream::stats() const { return impl->counters; }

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
    require(impl->pending.empty() && layer >= 23 && layer <= 26 && ids.size() == 6);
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
            if (!impl->resident.contains(name)) requests.emplace_back(name, p);
        }
    }
    for (const auto& [name, p] : requests) {
        impl->pending.emplace(name, impl->readers.submit(p));
        ++impl->counters.scheduled;
    }
}
}
