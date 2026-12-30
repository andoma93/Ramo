#include "resident_probe.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace ramo;
void check(bool valid) {
    if (!valid) throw std::runtime_error("Vulkan numerical test failed");
}

template<class F> void reject(F op) {
    try {
        op();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Invalid device operation accepted");
}

uint16_t pack(float f) { return uint16_t(std::bit_cast<uint32_t>(f) >> 16); }
float unpack(uint16_t word) { return std::bit_cast<float>(uint32_t(word) << 16); }

// BF16 weights with asymmetric signs, different halves and a non-power-of-two
// vector length catch packing mistakes and missing lanes in the reduction.
void compare(Device& device, int rows, int cols) {
    std::vector<uint16_t> matrix(size_t(rows) * cols);
    Vec x(cols);
    for (size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = pack(float(int((i * 131) % 257) - 128) / 257);
    for (int j = 0; j < cols; ++j) x[j] = float((j * 17) % 103 - 51) / 89;
    device.upload(1, matrix.data(), matrix.size());
    for (int repeat = 0; repeat < 2; ++repeat) {
        Vec result = device.matvec(1, rows, cols, x);
        check(result.size() == size_t(rows));
        for (int i = 0; i < rows; ++i) {
            double expected = 0;
            for (int j = 0; j < cols; ++j)
                expected += double(unpack(matrix[size_t(i) * cols + j])) * x[j];
            check(std::abs(result[i] - expected) < 0.00005);
        }
        std::reverse(x.begin(), x.end());
    }
}

void compareQ4(Device& device, int rows, int cols) {
    std::vector<uint16_t> expanded(size_t(rows) * cols);
    std::vector<q4::Block> blocks(expanded.size() / 32);
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto& b = blocks[i];
        b.base = pack(float(int(i % 191)-135) / 257);
        b.scale = pack(float((103*i) % 161) / 4096);
        for (size_t j = 0; j < 16; ++j) b.codes[j] = uint8_t(i*193 + j*71);
    }
    q4::expand(blocks.data(), blocks.size(), expanded.data());
    std::vector<uint16_t> packed(blocks.size() * 10);
    std::memcpy(packed.data(), blocks.data(), packed.size()*2);
    device.upload(1, expanded.data(), expanded.size());
    device.uploadQ4(2, packed.data(), packed.size());
    Vec x(cols);
    for (int j = 0; j < cols; ++j) x[j] = float((j * 17) % 103 - 51) / 89;
    for (int repeat = 0; repeat < 2; ++repeat) {
        // Every pair follows the same reduction order on both paths.
        check(device.matvec(1, rows, cols, x) == device.matvec(2, rows, cols, x));
        std::reverse(x.begin(), x.end());
    }
    // Both BF16 and Q4 uploads can replace an evicted projection without
    // releasing the allocation. A stale descriptor would return old data.
    std::fill(packed.begin(), packed.end(), 0);
    std::fill(expanded.begin(), expanded.end(), 0);
    device.uploadQ4(2, packed.data(), packed.size());
    device.upload(1, expanded.data(), expanded.size());
    check(device.matvec(2, rows, cols, x) == Vec(rows));
    check(device.matvec(1, rows, cols, x) == Vec(rows));
    reject([&] { device.matvec(2, rows+1, cols, x); });
    device.drop(2);
}

// The grouped path must be bit-identical to independent products on
// this device, including distinct down inputs and the last output row.
void compareGroups(Device& device, RoutedPass pass) {
    const auto [count, rows, cols, inputs] = routedShape(pass);
    std::vector<int> slots;
    Vec x(inputs), reference;
    for (int j = 0; j < inputs; ++j) x[j] = float((j * 17) % 103 - 51) / 89;
    std::vector<q4::Block> blocks(size_t(rows) * cols / 32);
    std::vector<uint16_t> packed(blocks.size() * 10);
    std::vector<std::vector<uint16_t>> originals;
    for (int i = 0; i < count; ++i) {
        slots.push_back(30 - i);
        for (size_t j = 0; j < blocks.size(); ++j) {
            blocks[j].base = pack(float(int((i * 13 + j) % 191) - 135) / 257);
            blocks[j].scale = pack(float((103 * j) % 161) / 4096);
            for (int k = 0; k < 16; ++k)
                blocks[j].codes[k] = uint8_t(i * 193 + j * 71 + k);
        }
        std::memcpy(packed.data(), blocks.data(), packed.size() * 2);
        originals.push_back(packed);
        device.uploadQ4(slots.back(), packed.data(), packed.size());
        auto first = x.begin() + (pass == RoutedPass::GateUp ? 0 : i * cols);
        auto single = device.matvec(slots.back(), rows, cols, Vec(first, first + cols));
        reference.insert(reference.end(), single.begin(), single.end());
    }
    // The reference used one upload per dispatch. Rebuild every slot in
    // reverse order without dispatching in between. The twelve gate/up
    // matrices cross the nine-copy boundary, then the last three share
    // the compute submission. The caller may reuse its storage immediately.
    for (int i = count - 1; i >= 0; --i) {
        device.drop(slots[i]);
        auto& source = originals[i];
        device.uploadQ4(slots[i], source.data(), source.size());
        std::fill(source.begin(), source.end(), 0);
    }
    check(device.projectQ4(pass, slots, x) == reference);
    // Drop and replace queued destinations before their first dispatch.
    // Only the last upload of the final slot may affect the result.
    std::vector<uint16_t> zeros(packed.size());
    device.uploadQ4(90, zeros.data(), zeros.size());
    device.drop(90);
    device.uploadQ4(slots.back(), zeros.data(), zeros.size());
    device.uploadQ4(slots.back(), packed.data(), packed.size());
    std::fill(packed.begin(), packed.end(), 0);
    check(device.projectQ4(pass, slots, x) == reference);
    auto invalid = slots;
    invalid.back() = 0; // A BF16 matrix.
    reject([&]{ device.projectQ4(pass, invalid, x); });
    invalid.pop_back();
    reject([&]{ device.projectQ4(pass, invalid, x); });
    reject([&]{ device.projectQ4(pass, slots, Vec(inputs - 1)); });
    reject([&]{ device.projectQ4(pass, slots, Vec(inputs + 1)); });
    reject([&]{ device.projectQ4(pass, slots, Vec(inputs, std::numeric_limits<float>::quiet_NaN())); });
    device.clearActivations();
    check(device.projectQ4(pass, slots, x) == reference);
    for (auto slot : slots) device.drop(slot);
    reject([&]{ device.projectQ4(pass, slots, x); });
}

void head(Device& device) {
    // All seven chunks must contribute at the correct offset. The final
    // chunk is partial, and its last row maps to the final vocabulary ID.
    constexpr int rows = 102400, cols = 2048;
    Vec x(cols);
    for (int j = 0; j < cols; ++j) x[j] = float(j) / cols;
    std::vector<uint16_t> weights(size_t(rows) * cols);
    for (int i = 0; i < rows; ++i)
        weights[size_t(i) * cols + (i % cols)] = pack(float(i % 191 + 1));
    device.upload(9, weights.data(), weights.size());
    Vec v = device.matvec(9, rows, cols, x);
    check(v.size() == rows);
    for (int i = 0; i < rows; ++i)
        check(v[i] == float(i % 191 + 1) * x[i % cols]);
    device.drop(9);
}
} // namespace

int main(int argc, char** argv) try {
    bool software = argc >= 2 && std::string(argv[1]) == "--software";
    if (software) reject([] { openDevice(); });
    {
        // BF16 workers never opt into the routed shader. The previous
        // packed matvec path must also work with the minimal scratch binding.
        auto legacy = openDevice(software);
        check(!legacy->supportsResidentQ4() && !checkResidentQ4(*legacy));
        compareQ4(*legacy, 65, 32);
    }
    auto device = openDevice(software, true);
    std::cout << "Vulkan numerical test on " << device->name() << std::endl;
    check(device->budget() >= size_t(512) << 20);
    check(device->budget() <= (size_t(5) << 30) && device->budget() % 65536 == 0);
    const uint16_t w[4] = {pack(-2), pack(4), pack(1), pack(-8)};
    device->upload(0, w, 4);
    check(device->matvec(0, 2, 2, {2, -3}) == Vec({-16, 26}));
    compare(*device, 65, 130);
    compare(*device, 1408, 2048);
    compare(*device, 2048, 1408);
    compare(*device, 3072, 2048);
    check(device->supportsQ4() && device->supportsGroupedQ4());
#ifdef RAMO_Q4_HOST
    check(!device->supportsResidentQ4());
#else
    check(checkResidentQ4(*device));
    std::cout << "Resident Q4 activation and weighted reduction matched the host path." << std::endl;
#endif
    std::array<int, 18> ids{};
    Vec row(2048), scores(6);
    reject([&]{ device->mixQ4(ids, row, scores, row); }); // BF16 slot
    reject([&]{ device->mixQ4(std::span(ids).first(17), row, scores, row); });
    reject([&]{ device->mixQ4(ids, Vec(2047), scores, row); });
    reject([&]{ device->mixQ4(ids, row, Vec(7), row); });
    reject([&]{ device->mixQ4(ids, row, scores, Vec(2049)); });
    compareGroups(*device, RoutedPass::GateUp);
    compareGroups(*device, RoutedPass::Down);
    compareQ4(*device, 65, 32);
    compareQ4(*device, 1408, 2048);
    compareQ4(*device, 2048, 1408);
    const uint16_t block[10]{};
    reject([&] { device->uploadQ4(2, nullptr, 10); });
    reject([&] { device->uploadQ4(2, block, 8); });
    reject([&] { device->uploadQ4(2, block, 0); });
    reject([&] { device->uploadQ4(2, block, 33554440); });
    device->uploadQ4(2, block, 10);
    reject([&] { device->matvec(2, 2, 16, Vec(16)); });
    device->drop(2);
    device->clearActivations();
    device->clearActivations();
    check(device->matvec(0, 2, 2, {2, -3}) == Vec({-16, 26}));
    reject([&] { device->upload(-1, w, 4); });
    reject([&] { device->upload(2, nullptr, 4); });
    reject([&] { device->upload(2, w, 3); });
    reject([&] { device->upload(2, w, device->budget() / 2 + 2); });
    reject([&] { device->matvec(0, 0, 2, {1, 2}); });
    reject([&] { device->matvec(0, 1, 2, {1, 2}); });
    reject([&] { device->matvec(0, 2, 2, {1}); });
    reject([&] { device->matvec(0, 2, 2, {1, std::numeric_limits<float>::infinity()}); });
    device->drop(0);
    device->drop(0);
    reject([&] { device->matvec(0, 2, 2, {1, 2}); });
    device->drop(1);
    if (argc >= 2 && std::string(argv[argc - 1]) == "--head") head(*device);
    std::cout << "Vulkan BF16 and Q4 storage and FP32 GEMV passed.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
