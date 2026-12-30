#include "stream.hpp"
#include <array>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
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
void reply(int channel, uint32_t token, bool init = false) {
    uint32_t size = init ? 1 : 5;
    std::array<unsigned char, 9> frame{};
    std::memcpy(frame.data(), &size, 4);
    frame[4] = 1;
    std::memcpy(frame.data()+5, &token, 4);
    for (size_t cursor = 0; cursor < size+4;) {
        auto n = write(channel, frame.data()+cursor, size+4-cursor);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0);
        cursor += size_t(n);
    }
}

std::unique_ptr<ramo::Device> testedDevice() {
#ifdef RAMO_SOFTWARE_TEST
    auto gpu = ramo::openDevice(true);
#else
    auto gpu = ramo::openDevice();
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
    return gpu;
}
void run(int first) {
    uint32_t n;
    std::array<uint8_t, 7> config{};
    require(readExact(&n, 4) && (n == 5 || n == 7) && readExact(config.data(), n));
    const int limit = config[3] + 256*config[4];
    int skip = config[5] + 256*config[6];
    require(config[0] == 4 && config[1] == first && config[2] == 27 && limit == 512 &&
            (n == 5 || (skip > 0 && skip < 448)));
    // Validate inherited descriptors before the Vulkan loader opens anything.
    auto planes = ramo::checkpoint();
    // Keep driver output out of the private protocol.
    int channel = dup(STDOUT_FILENO);
    require(channel >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0);
    auto gpu = testedDevice();
    ramo::Stream weights(*gpu, std::move(planes), first);
    ramo::Stage stage(weights, first, limit, skip);
    reply(channel, 0, true);
    std::array<uint16_t, 2048> row;
    int position = 0;
    for (;;) {
        if (first == 23 && position < skip + 64) {
            weights.warmIdle(23, []{
                pollfd input{STDIN_FILENO, POLLIN, 0};
                // HUP, invalid descriptors and errors also end warm-up.
                return poll(&input, 1, 0) != 0;
            });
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
        if (!std::strcmp(argv[1], "--probe")) {
            auto device = testedDevice();
#ifdef RAMO_SOFTWARE_TEST
            std::puts("RAMO_SOFTWARE_TEST");
#else
            std::puts("RAMO_VULKAN_OK");
#endif
        } else if (!std::strcmp(argv[1], "--large-stage")) {
            run(23);
        } else if (!std::strcmp(argv[1], "--agent-model")) {
            run(0);
        } else return 2;
        return 0;
    } catch (...) {
        std::fputs("Ramo could not run the Vulkan stage. Check the GPU, model and available memory.\n", stderr);
        return 1;
    }
}
