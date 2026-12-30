#include "q4.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

#ifdef __APPLE__
#include "../macOS/ExpertWorker/LargeCheckpoint.hpp"
ramo::Planes ramo::checkpoint() {
    Planes planes;
    for (const auto& [name, p] : largeCheckpoint(4)) {
        if (p.shape.size() == 2)
            planes.emplace(name, Plane{p.fd, p.offset, p.shape[0], p.shape[1]});
    }
    return planes;
}
#endif

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("Could not write Q4 weights");
}

void convert(int out, ramo::Planes& planes) {
    using namespace ramo::q4;
#ifdef __APPLE__
    fstore_t space{F_ALLOCATEALL, F_PEOFPOSMODE, 0, off_t(fileBytes), 0};
    require(fcntl(out, F_PREALLOCATE, &space) == 0);
#else
    require(posix_fallocate(out, 0, fileBytes) == 0);
#endif
    uint64_t offset = 0;
    for (const auto* p : routed(planes)) {
        std::vector<uint16_t> source(p->bytes() / 2);
        size_t cursor = 0;
        while (cursor < p->bytes()) {
            auto n = pread(p->fd, reinterpret_cast<char*>(source.data()) + cursor,
                           p->bytes() - cursor, p->offset + cursor);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0);
            cursor += size_t(n);
        }
        std::vector<Block> blocks(source.size() / 32);
        for (size_t i = 0; i < blocks.size(); ++i)
            blocks[i] = encode(source.data() + 32*i);
        const size_t bytes = blocks.size() * sizeof(Block);
        cursor = 0;
        while (cursor < bytes) {
            auto n = write(out, reinterpret_cast<const char*>(blocks.data()) + cursor, bytes - cursor);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0);
            cursor += size_t(n);
        }
        offset += bytes;
    }
    require(offset == fileBytes && fsync(out) == 0);
}
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fputs("Usage: ramo-pack-q4 NEW_FILE (verified shard descriptors 3 through 6)\n", stderr);
        return 2;
    }
    try {
        auto planes = ramo::checkpoint();
        std::string temp = std::string(argv[1]) + ".XXXXXXXX";
        int out = mkstemp(temp.data());
        require(out >= 0);
        try {
            convert(out, planes);
            int err = close(out);
            out = -1;
            // Publish only a complete file and never replace an existing one.
            require(err == 0 && link(temp.c_str(), argv[1]) == 0);
        } catch (...) {
            if (out >= 0) close(out);
            unlink(temp.c_str());
            throw;
        }
        require(unlink(temp.c_str()) == 0);
        return 0;
    } catch (...) {
        std::fputs("Ramo could not pack DeepSeek. Check the source, new file name and free space.\n", stderr);
        return 1;
    }
}
