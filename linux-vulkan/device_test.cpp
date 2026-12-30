#include "q4.hpp"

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
    reject([&] { device.matvec(2, rows+1, cols, x); });
    device.drop(2);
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
    auto device = openDevice(software);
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
    check(device->supportsQ4());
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
