#include "Checkpoint.hpp"

#import <Foundation/Foundation.h>

#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace {
void check(bool valid) {
    if (!valid) throw std::runtime_error("Invalid checkpoint.");
}

bool readAt(int fd, void* destination, std::uint64_t offset, std::size_t bytes) {
    auto* out = static_cast<std::uint8_t*>(destination);
    while (bytes) {
        auto n = ::pread(fd, out, bytes, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes -= n;
        out += n;
        offset += n;
    }
    return true;
}

std::uint64_t number(id value) {
    check([value isKindOfClass:NSNumber.class]);
    return [value unsignedLongLongValue];
}
} // namespace

bool Plane::read(void* destination, std::size_t row, std::size_t count) const {
    if (!count || row >= count || bytes % count) return false;
    const auto stride = bytes / count;
    return readAt(fd, destination, offset + stride * row, stride);
}

// The agent validates the pinned revision and digests before launch. The
// helper accepts no filenames. Validate ranges again before allocating.
std::map<std::string, Plane> checkpointPlanes() {
    std::map<std::string, Plane> planes;
    for (int fd = 3; fd <= 6; ++fd) @autoreleasepool {
        struct stat st{};
        check(fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 8);
        check((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
        std::uint64_t n;
        check(readAt(fd, &n, 0, sizeof(n)) && n > 0 && n <= (1 << 20));
        const auto start = n + sizeof(n);
        check(start < std::uint64_t(st.st_size));
        NSMutableData* data = [NSMutableData dataWithLength:n];
        check(readAt(fd, data.mutableBytes, sizeof(n), n));
        NSDictionary* header = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        check([header isKindOfClass:NSDictionary.class] && header.count <= 512);
        for (NSString* name in header) {
            if ([name isEqualToString:@"__metadata__"]) continue;
            NSDictionary* entry = header[name];
            check([entry isKindOfClass:NSDictionary.class]);
            NSArray* offsets = entry[@"data_offsets"];
            NSArray* shape = entry[@"shape"];
            check([offsets isKindOfClass:NSArray.class] && offsets.count == 2);
            check([shape isKindOfClass:NSArray.class] && shape.count > 0 && shape.count <= 3);
            auto first = number(offsets[0]), last = number(offsets[1]);
            check(first < last && last <= std::uint64_t(st.st_size) - start);
            const bool packed = [entry[@"dtype"] isEqual:@"U32"];
            check(packed || [entry[@"dtype"] isEqual:@"BF16"]);
            Plane plane{fd, start + first, last - first, packed, {}};
            std::size_t size = packed ? 4 : 2;
            for (id dim in shape) {
                auto d = number(dim);
                check(d > 0 && d <= 151936 && size <= plane.bytes / d);
                plane.shape.push_back(int(d));
                size *= d;
            }
            check(size == plane.bytes && name.length <= 128 && name.UTF8String);
            check(planes.emplace(name.UTF8String, std::move(plane)).second);
        }
    }
    check(planes.size() == 48 * 28 + 7);
    return planes;
}
