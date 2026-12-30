#include "batch.hpp"
#include "resident_probe.hpp"
#include <array>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

namespace {
static_assert(std::endian::native == std::endian::little);
void require(bool ok) {
    if (!ok) throw std::runtime_error("Invalid stage frame");
}
bool readExact(void* data, size_t count) {
    size_t cursor = 0;
    while (cursor < count) {
        auto n = read(STDIN_FILENO, static_cast<char*>(data) + cursor, count - cursor);
        if (n < 0 && errno == EINTR) continue;
        if (!n && !cursor) return false;
        require(n > 0);
        cursor += size_t(n);
    }
    return true;
}
template<size_t N>
void writeFrame(int channel, const std::array<uint8_t, N>& body) {
    const uint32_t size = N;
    std::array<uint8_t, N+4> frame;
    std::memcpy(frame.data(), &size, 4);
    std::memcpy(frame.data()+4, body.data(), size);
    for (size_t cursor = 0; cursor < size+4;) {
        auto n = write(channel, frame.data()+cursor, size+4-cursor);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0);
        cursor += size_t(n);
    }
}
void reply(int channel, uint32_t token, bool init = false) {
    if (init) return writeFrame(channel, std::array<uint8_t, 1>{1});
    std::array<uint8_t, 5> body{1};
    std::memcpy(body.data()+1, &token, 4);
    writeFrame(channel, body);
}
bool pendingInput(int timeout) {
    pollfd input{STDIN_FILENO, POLLIN, 0};
    // HUP, invalid descriptors and errors also end warm-up.
    return poll(&input, 1, timeout) != 0;
}

std::unique_ptr<ramo::Device> testedDevice(bool checkPacked) {
#ifdef RAMO_SOFTWARE_TEST
    auto gpu = ramo::openDevice(true, checkPacked);
#else
    auto gpu = ramo::openDevice(false, checkPacked);
#endif
    // Exercise packed BF16 inputs, signed values, the reduction and readback
    // on the selected driver before allowing it to process a request.
    constexpr int width = 2048;
    std::vector<uint16_t> matrix(3*width, 0);
    ramo::Vec x(width);
    for (int i = 0; i < width; ++i) {
        matrix[i] = 0x3f80;
        matrix[width+i] = i%2 ? 0xbf80 : 0x3f80;
        x[i] = i%2 ? 2 : 1;
    }
    matrix.back() = 0x3f00;
    gpu->upload(0, matrix.data(), matrix.size());
    auto y = gpu->matvec(0, 3, width, x);
    gpu->drop(0);
    require(y == ramo::Vec{3072.f,-1024.f,1.f});
    if (!checkPacked) return gpu;
    // Check both halves of each packed group against the CPU expansion
    // on this driver, including BF16 rounding and a nonuniform input.
    std::vector<ramo::q4::Block> blocks(matrix.size() / 32);
    for (size_t i = 0; i < blocks.size(); ++i) {
        blocks[i].base = 0xbe80;
        blocks[i].scale = 0x3d01 + i % 13;
        for (int j = 0; j < 16; ++j) blocks[i].codes[j] = uint8_t(i + j*71);
    }
    ramo::q4::expand(blocks.data(), blocks.size(), matrix.data());
    std::vector<uint16_t> packed(blocks.size()*10);
    std::memcpy(packed.data(), blocks.data(), packed.size()*2);
    for (int j = 0; j < width; ++j) x[j] = float(j%17 - 8);
    gpu->upload(0, matrix.data(), matrix.size());
    auto expected = gpu->matvec(0, 3, width, x);
    gpu->uploadQ4(0, packed.data(), packed.size());
    require(gpu->matvec(0, 3, width, x) == expected);
    gpu->drop(0);
    return gpu;
}
void run(int first, bool batch = false, bool packed = false) {
    uint32_t n;
    std::array<uint8_t, 7> config{};
    require(readExact(&n, 4) && (n == 5 || n == 7) && readExact(config.data(), n));
    const int limit = config[3] + 256*config[4];
    int skip = config[5] + 256*config[6];
    require(config[0] == 4 && config[1] == first && config[2] == 27 &&
            ramo::validStageCapacity(batch, packed, limit) &&
            (n == 5 || (!batch && skip > 0 && skip < 448)));
    // Validate inherited descriptors before the Vulkan loader opens anything.
    auto planes = ramo::checkpoint();
    if (packed) {
        // Verification just read the original shards. On a smaller host
        // their unused pages can crowd the sidecar out of the OS cache.
        // Advise only the ranges replaced by verified Q4 projections.
        const long pages = sysconf(_SC_PHYS_PAGES), pageSize = sysconf(_SC_PAGESIZE);
        if (pages > 0 && pageSize > 0 && uint64_t(pages)*pageSize < (40ULL << 30)) {
            ramo::q4::replacedRanges(ramo::q4::routed(planes), [](int fd, uint64_t start, uint64_t size) {
                (void)posix_fadvise(fd, start, size, POSIX_FADV_DONTNEED);
            });
        }
        ramo::applyQ4(planes, 7);
    }
    // Keep driver output out of the private protocol.
    int channel = dup(STDOUT_FILENO);
    require(channel >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0);
    auto gpu = testedDevice(packed);
    ramo::Stream weights(*gpu, std::move(planes), first);
    if (batch) {
        ramo::BatchPipe pipe(weights, limit);
        ramo::BatchPipe<ramo::Stream>::Request frame;
        reply(channel, 0, true);
        for (;;) {
            if (pipe.canWarm())
                weights.warmIdle(0, []{ return pendingInput(0); }, []{ return pendingInput(1); });
            if (!readExact(&n, 4)) break;
            require(n == frame.size() && readExact(frame.data(), n));
            writeFrame(channel, pipe.step(frame));
        }
        return;
    }
    ramo::Stage stage(weights, first, limit, skip);
    reply(channel, 0, true);
    std::array<uint16_t, 2048> row;
    int position = 0;
    for (;;) {
        if (first == 23 && position < skip + 64) {
            weights.warmIdle(23, []{ return pendingInput(0); });
        }
        if (!readExact(&n, 4)) break;
        if (first == 0 && n == 3) {
            std::array<uint8_t, 3> reset;
            require(readExact(reset.data(), n) && reset[0] == 0x52);
            skip = reset[1] + 256*reset[2];
            stage.reset(skip);
            position = 0;
            reply(channel, 0, true);
            continue;
        }
        require(position++ < skip + 64);
        ramo::Vec x;
        if (first == 0) {
            uint32_t token;
            require(n == sizeof(token) && readExact(&token, n));
            x = weights.embedding(token);
        } else {
            require(n == 4096 && readExact(row.data(), n));
            x.reserve(row.size());
            for (auto v : row) {
                require((v & 0x7f80) != 0x7f80);
                x.push_back(std::bit_cast<float>(uint32_t(v) << 16));
            }
        }
        reply(channel, stage.step(x));
#ifdef RAMO_SOFTWARE_TEST
        auto s = weights.stats();
        std::fprintf(stderr, "%d positions, %llu bytes read, %llu reused, %llu evicted, %llu warmed, %llu warm hits\n", position,
            (unsigned long long)s.readBytes, (unsigned long long)s.hits, (unsigned long long)s.evictions,
            (unsigned long long)s.warmUploads, (unsigned long long)s.warmHits);
#endif
    }
}
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        const bool probePacked = !std::strcmp(argv[1], "--probe-q4");
        const bool probeResident = !std::strcmp(argv[1], "--probe-resident");
        if (probeResident || probePacked || !std::strcmp(argv[1], "--probe")) {
            auto device = testedDevice(probePacked || probeResident);
            if (probeResident || (probePacked && device->supportsResidentQ4()))
                require(ramo::checkResidentQ4(*device));
#ifdef RAMO_SOFTWARE_TEST
            std::puts("RAMO_SOFTWARE_TEST");
#else
            std::puts("RAMO_VULKAN_OK");
#endif
        } else if (!std::strcmp(argv[1], "--large-stage")) {
            run(23);
        } else if (!std::strcmp(argv[1], "--agent-model")) {
            run(0);
        } else if (!std::strcmp(argv[1], "--agent-batch")) {
            run(0, true);
        } else if (!std::strcmp(argv[1], "--agent-batch-q4")) {
            run(0, true, true);
        } else return 2;
        return 0;
    } catch (...) {
        std::fputs("Ramo could not run the Vulkan stage. Check the GPU, model and available memory.\n", stderr);
        return 1;
    }
}
