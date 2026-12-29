#include "stream.hpp"
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace ramo;
constexpr size_t matrix = 2048 * 1408 * 2;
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
    std::string name() const override { return "test"; }
    size_t budget() const override { return 18*matrix; }
    void upload(int id, const uint16_t *data, size_t count) override {
        check(slots.size() < 18 && count*2 == matrix && data[count-1] == data[0]);
        slots.emplace(id, data[0]);
    }
    void drop(int id) override { slots.erase(id); }
    Vec matvec(int id, int rows, int cols, const Vec& x) override {
        check(rows*cols*2 == int(matrix) && int(x.size()) == cols);
        return Vec(rows, float(slots.at(id)));
    }
};

std::string prefix(int id) {
    return "model.layers.23.mlp.experts." + std::to_string(id) + ".";
}

void exercise() {
    auto closeFile = [](FILE* file) { fclose(file); };
    std::unique_ptr<FILE, decltype(closeFile)> f(tmpfile(), closeFile);
    check(bool(f));
    int fd = fileno(f.get());
    Planes planes;
    uint16_t value = 0;
    for (int i = 0; i < 7; ++i) {
        for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            size_t start = matrix*value++;
            check(pwrite(fd, &value, 2, start) == 2 && pwrite(fd, &value, 2, start+matrix-2) == 2);
            bool down = part[0] == 'd';
            planes.emplace(prefix(i)+part, Plane{fd,start,down ? 2048 : 1408,down ? 1408 : 2048});
        }
    }
    TestDevice d;
    {
        Stream s(d, planes);
        auto run = [&](const std::vector<int>& ids){
            s.prepare(23, ids);
            for (auto id : ids) {
                int k = id*3;
                for (auto part : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
                    auto name = prefix(id) + part;
                    const auto& p = planes.at(name);
                    check(s.linear(name, p.rows, Vec(p.cols))[0] == ++k);
                }
            }
        };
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
    exercise();
    std::cout << "Bounded concurrent reads, reuse, eviction and short reads passed.\n";
}
