#include "LargeCheckpoint.hpp"

#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <fcntl.h>
#include <span>
#include <stdexcept>
#include <sys/stat.h>
#include <tuple>

namespace {
// Pin the exact safetensors JSON, including tensor names, shapes, types and
// offsets. The parent verifies the entire revision before opening these FDs.
// This additional check also catches swapped descriptors in the child.
struct Shard {
    off_t size;
    std::uint64_t header;
    const char* sha256;
};
// mlx-community/Qwen3-30B-A3B-Instruct-2507-8bit at cc56d334b04419b9178729f2ced9e4003f18073b
constexpr Shard qwen8[] = {
    {5199377497, 25681, "b02163000b023ebe1af4acc83ee40a681bdc5e166c01ec9a99018048995fd394"},
    {5296584322, 26234, "13c52d95cd3cf9d31aa87f15833c803ab18c8312edd889f665be33342208f5aa"},
    {5296584402, 26314, "88c51e90a2dcaec9fc974d213cf93acde6c410f0f191a75e0c7247fb5ee36f2c"},
    {5296584404, 26316, "562c8116f4ee14d64e0009bf912ad29dd70e1f76db49ca3b143f182320c74d33"},
    {5296584480, 26392, "87e8e294f2006a7d51bccc823ea59907acb0f6a9e51cb581c0281540259d6461"},
    {5296584426, 26338, "69655469238be5cff02f555e3255fef5eda88aec5f446e2ab30b1c0792c3b682"},
    {758436972, 1124, "a6ef7e991b96c28cf86fcac4dca0e7c43b75b4ec6f0ce4fefca31d1399b8a158"},
};
// deepseek-ai/DeepSeek-V2-Lite-Chat at 85864749cd611b4353ce1decdb286193298f64c7
constexpr Shard deepseek[] = {
    {8594887408, 164584, "056c53aae5fb756a78d357a49a4c307debbad90a71fd6c935df29baaed031397"},
    {8591757448, 185472, "b9214e84c2fcc4314a8d6fac30b806a2e176d62a315453c116c63e2bdc2749f0"},
    {8590718520, 185904, "da434d30c991ad4022120e71268a001bdfb90f30454c4747c06286695698b7ea"},
    {5636263200, 122136, "b4ac263aeef5f7a69c42779c5993afbeba72d99b9b75c8ad07ce47309c1580d6"},
};

void verify(bool valid) {
    if (!valid) throw std::runtime_error("Invalid stage checkpoint.");
}

std::string digest(NSData* data) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, CC_LONG(data.length), hash);
    constexpr char alphabet[] = "0123456789abcdef";
    std::string hex;
    for (auto byte : hash) {
        hex += alphabet[byte >> 4];
        hex += alphabet[byte & 15];
    }
    return hex;
}

// FD 7 is the verified, headerless Linux Q4 conversion. The pinned BF16
// headers define the projection order, even where a layer spans two shards.
void useRoutedQ4(std::map<std::string, Plane>& planes) {
    constexpr int fd = 7;
    constexpr std::size_t perMatrix = 1408 * 2048 / 32 * 20;
    constexpr std::size_t count = 26 * 64 * 3;
    struct stat st{};
    verify(fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == off_t(count * perMatrix));
    verify((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
    std::vector<Plane*> routed;
    for (auto& [name, plane] : planes) {
        if (name.find(".mlp.experts.") == std::string::npos) continue;
        verify(!plane.packed && plane.shape.size() == 2 && plane.bytes == 1408 * 2048 * 2);
        routed.push_back(&plane);
    }
    verify(routed.size() == count);
    std::sort(routed.begin(), routed.end(), [](const Plane* a, const Plane* b) {
        return std::tie(a->fd, a->offset) < std::tie(b->fd, b->offset);
    });
    std::uint64_t offset = 0;
    for (auto* p : routed) {
        p->fd = fd;
        p->offset = offset;
        p->bytes = perMatrix;
        p->packed = true;
        p->shape[1] = p->shape[1] / 32 * 5;
        offset += perMatrix;
    }
}
} // namespace

std::map<std::string, Plane> largeCheckpoint(std::uint8_t model, bool routedQ4) {
    verify((model == 3 && !routedQ4) || model == 4);
    std::span<const Shard> shards = model == 3 ? std::span<const Shard>(qwen8)
                                               : std::span<const Shard>(deepseek);
    std::map<std::string, Plane> tensors;
    int fd = 3;
    for (const auto& shard : shards) @autoreleasepool {
        struct stat st{};
        verify(fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == shard.size);
        verify((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
        std::uint64_t n;
        verify(Plane{fd, 0, sizeof(n), false, {}}.read(&n) && n == shard.header);
        auto* data = [NSMutableData dataWithLength:n];
        verify(Plane{fd, sizeof(n), n, false, {}}.read(data.mutableBytes));
        verify(digest(data) == shard.sha256);
        NSDictionary* header = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        verify([header isKindOfClass:NSDictionary.class]);
        for (NSString* name in header) {
            if ([name isEqualToString:@"__metadata__"]) continue;
            NSDictionary* entry = header[name];
            NSArray* offsets = entry[@"data_offsets"];
            auto first = [offsets[0] unsignedLongLongValue], last = [offsets[1] unsignedLongLongValue];
            verify(first < last && last <= std::uint64_t(st.st_size) - n - sizeof(n));
            const bool packed = [entry[@"dtype"] isEqual:@"U32"];
            verify((packed && model == 3) || [entry[@"dtype"] isEqual:@"BF16"]);
            Plane plane{fd, n + sizeof(n) + first, last - first, packed, {}};
            std::size_t bytes = packed ? 4 : 2;
            for (NSNumber* dim in entry[@"shape"]) {
                const int d = dim.intValue;
                verify(d > 0 && bytes <= plane.bytes / d);
                bytes *= d;
                plane.shape.push_back(d);
            }
            verify(bytes == plane.bytes && !plane.shape.empty());
            verify(tensors.emplace(name.UTF8String, std::move(plane)).second);
        }
        ++fd;
    }
    verify(tensors.size() == (model == 3 ? 1351 : 5291));
    if (routedQ4) useRoutedQ4(tensors);
    return tensors;
}
