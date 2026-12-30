#include "stream.hpp"
#include "q4.hpp"
#include <array>
#include <cstdio>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace ramo;
constexpr size_t matrix = 2048 * 1408 * 2;
constexpr size_t packedBytes = matrix / 64 * sizeof(q4::Block);
constexpr size_t packedReserve = 1792 * 1024;
void check(bool ok) {
    if (!ok) throw std::runtime_error("Incorrect streamed weights");
}
template<typename F> void reject(F attempt) {
    try { attempt(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected rejection");
}
class TestDevice : public Device {
public:
    std::map<int, uint16_t> slots;
    size_t maxSlots = 18;
    int clears = 0, replacements = 0;
    void clearActivations() override { ++clears; }
    std::string name() const override { return "test"; }
    size_t budget() const override { return maxSlots * matrix; }
    void upload(int id, const uint16_t *data, size_t count) override {
        replacements += slots.erase(id);
        check(slots.size() < maxSlots && count*2 == matrix && data[count-1] == data[0]);
        slots.emplace(id, data[0]);
    }
    void drop(int id) override { slots.erase(id); }
    Vec matvec(int id, int rows, int cols, const Vec& x) override {
        check(rows*cols*2 == int(matrix) && int(x.size()) == cols);
        return Vec(rows, float(slots.at(id)));
    }
};

class NativeDevice : public TestDevice {
public:
    size_t limit = 18 * packedReserve, packedUploads = 0;
    bool supportsQ4() const override { return true; }
    size_t budget() const override { return limit; }
    void uploadQ4(int id, const uint16_t* data, size_t words) override {
        check(words * 2 == packedBytes);
        ++packedUploads;
        // The first and last marker codes must survive the upload without
        // CPU expansion or the padding used only for device allocation.
        const auto* bytes = reinterpret_cast<const uint8_t*>(data);
        auto code = bytes[4] & 15;
        check(code == bytes[packedBytes-1] >> 4 && (code == 0 || code == 15));
        replacements += slots.erase(id);
        slots.emplace(id, code == 15 ? 0x3f80 : 0);
    }
};

struct GroupedDevice : NativeDevice {
    int launches = 0;
    bool supportsGroupedQ4() const override { return true; }
    Vec projectQ4(RoutedPass pass, std::span<const int> ids, const Vec& x) override {
        const auto [count, rows, cols, inputs] = routedShape(pass);
        check(ids.size() == size_t(count) && x.size() == size_t(inputs));
        check(cols == (pass == RoutedPass::GateUp ? 2048 : 1408));
        ++launches;
        Vec y;
        for (int id : ids) y.insert(y.end(), rows, float(slots.at(id)));
        return y;
    }
};

struct ResidentDevice : GroupedDevice {
    bool supportsResidentQ4() const override { return true; }
    Vec mixQ4(std::span<const int> ids, const Vec& x,
              std::span<const float> scores, const Vec& shared) override {
        check(ids.size() == 18 && x.size() == 2048 && scores.size() == 6 && shared.size() == 2048);
        // Expert zero is third in router order. Only its gate carries a marker.
        for (size_t i = 0; i < ids.size(); ++i)
            check(slots.at(ids[i]) == (i == 6 ? 0x3f80 : 0));
        ++launches;
        return shared;
    }
};

std::string prefix(int id) {
    return "model.layers.23.mlp.experts." + std::to_string(id) + ".";
}

void quantization() {
    using namespace ramo::q4;
    std::array<uint16_t, 96> raw{}, decoded{};
    for (int i = 0; i < 16; ++i) {
        raw[i] = narrow(float(i-8));
        raw[i+16] = narrow(float(7-i));
    }
    for (int i = 0; i < 32; ++i) {
        raw[i+32] = narrow(-0.25f);
        raw[i+64] = narrow((i-12) * 0.001f);
    }
    Block blocks[]{encode(raw.data()), encode(raw.data()+32), encode(raw.data()+64)};
    check(widen(blocks[0].base) == -8 && widen(blocks[0].scale) == 1);
    for (int i = 0; i < 16; ++i) check(blocks[0].codes[i] == i + 16*(15-i));
    check(blocks[1].scale == 0);
    expand(blocks, 3, decoded.data());
    for (int i = 0; i < 64; ++i) check(raw[i] == decoded[i]);
    for (int i = 64; i < 96; ++i)
        check(std::abs(widen(raw[i]) - widen(decoded[i])) < 0.0012f);
    raw[3] = 0x7f80;
    reject([&]{ encode(raw.data()); });
}

void packedStream() {
    using namespace ramo::q4;
    Plane a{3, 10, 4, 8}, b{3, 74, 4, 8}, c{3, 200, 4, 8}, d{4, 264, 4, 8};
    std::vector<std::array<uint64_t,3>> ranges;
    replacedRanges({&a,&b,&c,&d}, [&](int file, uint64_t offset, uint64_t length) {
        ranges.push_back({uint64_t(file), offset, length});
    });
    check(ranges == decltype(ranges){{3,10,128},{3,200,64},{4,264,64}});
    // A sparse file spans the real layout without requiring model weights.
    auto closeFile = [](FILE* file) { fclose(file); };
    std::unique_ptr<FILE, decltype(closeFile)> f(tmpfile(), closeFile);
    check(bool(f));
    int fd = fileno(f.get());
    int ro = open(("/proc/self/fd/" + std::to_string(fd)).c_str(), O_RDONLY);
    check(ro >= 0);
    Planes planes;
    int index = 0;
    for (int layer = 1; layer <= 26; ++layer) {
        for (int id = 0; id < 64; ++id) {
            std::string base = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(id) + ".";
            for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
                bool down = part[0] == 'd';
                planes.emplace(base+part, Plane{3+index/1300, matrix*(index%1300), down ? 2048 : 1408, down ? 1408 : 2048});
                ++index;
            }
        }
    }
    auto shared = "model.layers.1.mlp.shared_experts.gate_proj.weight";
    planes.emplace(shared, Plane{3,42,2816,2048});
    reject([&]{ applyQ4(planes, ro); });
    check(ftruncate(fd, fileBytes) == 0);
    reject([&]{ applyQ4(planes, fd); });
    auto missing = planes.extract(prefix(1)+"gate_proj.weight");
    reject([&]{ applyQ4(planes, ro); });
    planes.insert(std::move(missing));
    applyQ4(planes, ro);
    reject([&]{ applyQ4(planes, ro); });
    check(!planes.at(shared).packed && planes.at(shared).fd == 3 && planes.at(shared).offset == 42);
    const std::string first = "model.layers.1.mlp.experts.0.gate_proj.weight";
    const std::string last = "model.layers.26.mlp.experts.63.down_proj.weight";
    check(planes.at(first).offset == 0 && planes.at(first).fd == ro);
    check(planes.at(last).offset == fileBytes - packedBytes && planes.at(last).fd == ro);
    std::array<uint16_t, 32> src{};
    src[0] = src[31] = 0x3f80;
    auto one = encode(src.data());
    for (auto offset : {uint64_t(0), uint64_t(packedBytes - sizeof(Block))})
        check(pwrite(fd, &one, sizeof(one), offset) == sizeof(one));
    auto verify = [&](TestDevice& d) {
        Stream s(d, planes, 0);
        s.prepare(1, {0,1,2,3,4,5});
        for (int id = 0; id < 6; ++id) {
            for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
                auto name = "model.layers.1.mlp.experts." + std::to_string(id) + "." + part;
                auto p = planes.at(name);
                check(s.linear(name, p.rows, Vec(p.cols))[0] == (name == first ? 0x3f80 : 0));
            }
        }
        check(s.stats().scheduled == 18 && s.stats().readBytes == 18*packedBytes);
        check(s.stats().peakBytes == d.budget() && s.stats().evictions == 0);
        s.resetSequence();
        check(s.stats().readBytes == 0 && s.stats().readWaitMicros == 0);
        check(s.linear(first, 1408, Vec(2048))[0] == 0x3f80);
        check(s.stats().hits == 1 && s.stats().readBytes == 0);
        check(s.linear(last, 2048, Vec(1408))[0] == 0);
        check(s.stats().evictions == 1 && s.stats().peakBytes == d.budget());
        check(d.replacements == 1);
        check(s.stats().readBytes == packedBytes && d.slots.size() == 18);
    };
    TestDevice fallback;
    verify(fallback);
    NativeDevice direct;
    verify(direct);
    check(direct.slots.empty() && direct.packedUploads == 19);
    {
        GroupedDevice grouped;
        Stream s(grouped, planes, 0);
        auto gate = RoutedPass::GateUp, down = RoutedPass::Down;
        check(!s.groupedQ4());
        for (int round = 0; round < 2; ++round) {
            s.prepare(1, {2, 5, 0, 4, 1, 3});
            check(s.groupedQ4() && !s.residentQ4());
            reject([&]{ s.projectQ4(down, Vec(6 * 1408)); });
            reject([&]{ s.projectQ4(gate, Vec(2047)); });
            auto pairs = s.projectQ4(gate, Vec(2048));
            // The marker is the gate of expert zero, third in router order.
            check(pairs.size() == 12 * 1408 && pairs[4 * 1408] == 0x3f80 && pairs[5 * 1408] == 0);
            reject([&]{ s.projectQ4(gate, Vec(2048)); });
            check(s.projectQ4(down, Vec(6 * 1408)) == Vec(6 * 2048));
            check(!s.groupedQ4());
            reject([&]{ s.projectQ4(down, Vec(6 * 1408)); });
        }
        check(grouped.launches == 4 && grouped.packedUploads == 18);
        check(s.stats().hits == 18 && s.stats().readBytes == 18 * packedBytes);
        s.prepare(1, {0, 1, 2, 3, 4, 5});
        s.projectQ4(gate, Vec(2048));
        // No victim is eligible when all resident matrices belong to this group.
        --grouped.limit;
        reject([&]{ s.projectQ4(down, Vec(6 * 1408)); });
        check(grouped.launches == 5 && s.stats().evictions == 0);
        ++grouped.limit;
        s.resetSequence();
        check(!s.groupedQ4());
    }
    {
        ResidentDevice resident;
        Stream s(resident, planes, 0);
        Vec x(2048), scores(6), shared(2048, 2.f);
        check(!s.residentQ4());
        for (int round = 0; round < 2; ++round) {
            s.prepare(1, {2, 5, 0, 4, 1, 3});
            check(s.residentQ4());
            reject([&]{ s.mixQ4(Vec(2047), scores, shared); });
            reject([&]{ s.mixQ4(x, Vec(5), shared); });
            reject([&]{ s.mixQ4(x, scores, Vec(2049)); });
            check(s.mixQ4(x, scores, shared) == shared);
            check(!s.residentQ4() && !s.groupedQ4());
            reject([&]{ s.mixQ4(x, scores, shared); });
        }
        check(resident.launches == 2 && resident.packedUploads == 18);
        check(s.stats().hits == 18 && s.stats().readBytes == 18 * packedBytes);
        s.prepare(1, {2, 5, 0, 4, 1, 3});
        --resident.limit;
        reject([&]{ s.mixQ4(x, scores, shared); });
        check(resident.launches == 2 && s.stats().evictions == 0);
    }
    {
        // Idle planning must account for both formats and the unused last
        // page of each routed projection, including during a budget change.
        auto routed = prefix(0) + "gate_proj.weight";
        Planes small{{routed, planes.at(first)}, {"lm_head.weight", Plane{ro,matrix,1408,2048}}};
        Stream s(direct, small);
        direct.limit = matrix + packedReserve - 1;
        s.warmIdle(23, []{ return false; });
        check(s.stats().warmUploads == 1 && s.stats().peakBytes == matrix);
        ++direct.limit;
        s.warmIdle(23, []{ return false; });
        check(s.stats().warmUploads == 2 && s.stats().peakBytes == direct.limit);
        check(s.stats().readBytes == matrix + packedBytes);
        check(s.linear(routed, 1408, Vec(2048))[0] == 0x3f80 && s.stats().warmHits == 1);
        --direct.limit;
        s.warmIdle(23, []{ return false; });
        check(s.stats().evictions == 1 && direct.slots.size() == 1);
    }
    check(ftruncate(fd, fileBytes-1) == 0);
    for (auto* device : std::array<TestDevice*, 2>{&direct, &fallback}) {
        Stream s(*device, planes, 0);
        reject([&]{ s.linear(last, 2048, Vec(1408)); });
    }
    close(ro);
}

void route(Stream& s, const Planes& planes, const std::vector<int>& ids) {
    s.prepare(23, ids);
    for (auto id : ids) {
        int k = id*3;
        for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            auto name = prefix(id) + part;
            const auto& p = planes.at(name);
            check(s.linear(name, p.rows, Vec(p.cols))[0] == ++k);
        }
    }
}

void idleAndPressure(Planes planes) {
    TestDevice d;
    // The test head and attention use smaller stand-in matrices.
    auto sample = planes.at(prefix(0) + "gate_proj.weight");
    planes.emplace("model.layers.23.self_attn.q_proj.weight", sample);
    planes.emplace("lm_head.weight", sample);
    planes.emplace("model.layers.22.mlp.gate.weight", sample);
    auto idle = []{ return false; };
    {
        Stream s(d, planes);
        reject([&]{ s.warmIdle(22, idle); });
        s.warmIdle(23, []{ return true; });
        check(s.stats().readBytes == 0);
        // All 54 expert projections plus the head and attention fit.
        // Interrupt before the next dispatch and reuse the partial work.
        d.maxSlots = 56;
        s.warmIdle(23, [&]{ return s.stats().readBytes != 0; });
        check(s.stats().readBytes == matrix && s.stats().warmUploads == 0);
        // The live frame consumes that in-flight read before warming resumes.
        check(s.linear("model.layers.23.self_attn.q_proj.weight", 1408, Vec(2048))[0] == 1);
        check(s.stats().readBytes == matrix && s.stats().uploads == 1);
        s.warmIdle(23, idle);
        check(s.stats().warmUploads == 55 && s.stats().readBytes == d.budget());
        route(s, planes, {1,2,3,4,5,6});
        check(s.stats().warmHits == 18 && s.stats().scheduled == 0);
        // Headroom can fall even when all requested projections are hits.
        d.maxSlots = 20;
        route(s, planes, {1,2,3,4,5,6});
        check(d.slots.size() == 20 && s.stats().evictions == 36);
        check(s.stats().scheduled == 0 && s.stats().uploads == 56);
        check(s.linear("lm_head.weight", 1408, Vec(2048))[0] == 1);
        check(s.stats().warmHits == 19);
        d.maxSlots = 19;
        reject([&]{ s.prepare(23, {1,2,3,4,5,6}); });
    }
    check(d.slots.empty());
    {
        // On a smaller card prefetch only guaranteed dense projections.
        // A later increase in headroom allows warming the remainder.
        d.maxSlots = 20;
        Stream s(d, planes);
        s.warmIdle(23, idle);
        check(s.stats().warmUploads == 2 && s.stats().readBytes == 2 * matrix);
        route(s, planes, {0,1,2,3,4,5});
        check(s.stats().scheduled == 18);
        d.maxSlots = 56;
        s.warmIdle(23, idle);
        check(s.stats().readBytes == d.budget() && s.stats().warmUploads == 38);
    }
    check(d.slots.empty());
}

void burst(const Planes& planes) {
    TestDevice d;
    d.maxSlots = 27;
    Stream s(d, planes);
    const std::vector<int> hot{0,1,2,3,4,5};
    for (int i = 0; i < 4; ++i) route(s, planes, hot);
    route(s, planes, {6,7,8,9,10,11});
    route(s, planes, {12,13,14,15,16,17});
    // Plain LRU would have evicted every hot projection in these two
    // scans. Credit protects the three most recently reused experts.
    auto before = s.stats();
    route(s, planes, hot);
    auto after = s.stats();
    check(after.hits - before.hits == 9);
    check(after.readBytes - before.readBytes == 9 * matrix);
    check(after.peakBytes == d.budget());
    std::cout << "Returning hot set reads " << (after.readBytes - before.readBytes) / (1024. * 1024.)
              << " MiB after a two-group scan (LRU 99 MiB).\n";
}

void fullModel(Planes planes, int fd) {
    // The test file has a hole between the first and last embedding rows.
    constexpr size_t offset = 54 * matrix;
    constexpr size_t end = offset + 102400ULL * 4096;
    uint16_t one = 0x3f80, minusTwo = 0xc000;
    check(pwrite(fd, &one, 2, offset) == 2 && pwrite(fd, &minusTwo, 2, end-2) == 2);
    planes.emplace("model.embed_tokens.weight", Plane{fd,offset,102400,2048});
    const std::string dense = "model.layers.0.mlp.gate_proj.weight";
    planes.emplace(dense, planes.at(prefix(0) + "gate_proj.weight"));
    for (int id = 0; id < 6; ++id) {
        for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            const auto key = "model.layers.1.mlp.experts." + std::to_string(id) + "." + part;
            planes.emplace(key, planes.at(prefix(id)+part));
        }
    }
    TestDevice d;
    reject([&]{ Stream bad(d, planes, 1); });
    {
        // A pending prompt or a parked helper should never trigger an
        // eager full checkpoint read. Only known dense projections qualify.
        auto warm = planes;
        const auto first = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight";
        const auto later = "model.layers.4.self_attn.o_proj.weight";
        warm.emplace(first, planes.at(dense));
        warm.emplace(later, planes.at(dense));
        warm.emplace("lm_head.weight", planes.at(dense));
        TestDevice gpu;
        Stream s(gpu, warm, 0);
        s.warmIdle(0, []{ return true; });
        check(s.stats().readBytes == 0);
        s.warmIdle(0, [&]{ return s.stats().readBytes != 0; });
        check(s.stats().readBytes == matrix && s.stats().warmUploads == 0);
        // A newly arriving slot can consume the pending read after reset.
        s.resetSequence();
        check(s.linear(first, 1408, Vec(2048)).at(0) == 1);
        check(s.stats().readBytes == 0 && s.stats().uploads == 1);
        // The reader may already have finished. A foreground stall must
        // always have matching bytes, even after the slot reset.
        auto stalled = s.stats().warmStallBytes;
        check(stalled == matrix || (stalled == 0 && s.stats().readWaitMicros == 0));
        s.warmIdle(0, []{ return false; });
        check(s.stats().warmUploads == 1 && s.stats().readBytes == matrix);
        check(s.linear(dense, 1408, Vec(2048)).at(0) == 1);
        check(s.stats().warmHits == 1 && s.stats().warmStallBytes == stalled);
        s.warmIdle(0, []{ return false; });
        check(s.stats().readBytes == matrix && gpu.slots.size() == 2);
    }
    {
        Stream suffix(d, planes);
        reject([&]{ suffix.embedding(0); });
        reject([&]{ suffix.resetSequence(); });
        reject([&]{ suffix.prepare(1, {0,1,2,3,4,5}); });
        check(suffix.stats().readBytes == 0);
    }
    {
        Stream s(d, planes, 0);
        reject([&]{ s.warmIdle(23, []{ return false; }); });
        reject([&]{ s.embedding(102400); });
        reject([&]{ s.embedding(UINT32_MAX); });
        reject([&]{ s.prepare(0, {0,1,2,3,4,5}); });
        auto first = s.embedding(0), last = s.embedding(102399);
        check(first.size() == 2048 && first[0] == 1.f && first.back() == 0.f &&
              last.size() == 2048 && last[0] == 0.f && last.back() == -2.f);
        check(s.stats().readBytes == 8192 && d.slots.empty());
        // All 18 active projections fit only if a dense slot can be reclaimed.
        check(s.linear(dense, 1408, Vec(2048)).at(0) == 1.f);
        s.prepare(1, {0,1,2,3,4,5});
        reject([&]{ s.resetSequence(); }); // outstanding reads
        for (int id = 0; id < 6; ++id) {
            int k = id*3;
            for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
                const auto key = "model.layers.1.mlp.experts." + std::to_string(id) + "." + part;
                const auto& p = planes.at(key);
                check(s.linear(key, p.rows, Vec(p.cols)).at(0) == ++k);
            }
        }
        check(s.stats().evictions == 1 && s.stats().peakBytes == d.budget());
        const auto resident = d.slots;
        s.resetSequence();
        check(d.clears == 1 && d.slots == resident && s.stats().peakBytes == d.budget());
        check(s.stats().readBytes == 0 && s.stats().scheduled == 0 && s.stats().evictions == 0);
        check(s.linear("model.layers.1.mlp.experts.0.gate_proj.weight", 1408, Vec(2048)).at(0) == 1.f);
        check(s.stats().hits == 1 && s.stats().readBytes == 0);
        // A new task has no protected experts and respects a reduced budget.
        d.maxSlots = 8;
        s.resetSequence();
        check(d.clears == 2 && d.slots.size() == 8 && s.stats().peakBytes == d.budget());
        d.maxSlots = 18;
        check(ftruncate(fd, end-4) == 0);
        reject([&]{ s.embedding(102399); });
    }
    check(d.slots.empty());
}

void exercise() {
    auto closeFile = [](FILE* file) { fclose(file); };
    std::unique_ptr<FILE, decltype(closeFile)> f(tmpfile(), closeFile);
    check(bool(f));
    int fd = fileno(f.get());
    Planes planes;
    uint16_t value = 0;
    for (int i = 0; i < 18; ++i) {
        for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            size_t start = matrix*value++;
            check(pwrite(fd, &value, 2, start) == 2 && pwrite(fd, &value, 2, start+matrix-2) == 2);
            bool down = part[0] == 'd';
            planes.emplace(prefix(i)+part, Plane{fd,start,down ? 2048 : 1408,down ? 1408 : 2048});
        }
    }
    burst(planes);
    idleAndPressure(planes);
    fullModel(planes, fd);
    TestDevice d;
    {
        Stream s(d, planes);
        auto run = [&](const std::vector<int>& ids){ route(s, planes, ids); };
        reject([&]{ s.prepare(0, {0,1,2,3,4,5}); });
        reject([&]{ s.prepare(23, {1,1,2,3,4,5}); });
        reject([&]{ s.prepare(23, {1,2,3,4,5,64}); });
        reject([&]{ s.linear("unknown", 1, Vec(1)); });
        reject([&]{ s.linear(prefix(0)+"gate_proj.weight", 1, Vec(2048)); });
        run({0,1,2,3,4,5});
        check(s.stats().scheduled == 18 && s.stats().readBytes == 18 * matrix);
        run({5,4,3,2,1,0});
        check(s.stats().hits == 18 && s.stats().readBytes == 18 * matrix);
        // Insert a miss before touching older hits. All five retained experts
        // are protected even when the oldest slot belongs to a later hit.
        run({6,0,1,2,3,5});
        auto stats = s.stats();
        check(stats.hits == 33 && stats.evictions == 3 && stats.scheduled == 21);
        check(stats.readBytes == 21 * matrix && stats.peakBytes == d.budget());
        check(ftruncate(fd, 0) == 0);
        reject([&]{ run({4,0,1,2,3,5}); });
    }
    check(d.slots.empty());
}
}
int main() {
    quantization();
    packedStream();
    exercise();
    std::cout << "BF16 and Q4 reads, reuse, eviction and short reads passed.\n";
}
