#include "stream.hpp"
#include <array>
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace ramo {
namespace {
// Match the pinned DeepSeek V2 Lite BF16 manifest and the Metal stage.
// The agent hashes complete files before passing their open descriptors.
struct Shard { uint64_t size, length; const char *sha; };
constexpr Shard deepseek[] = {
    {8594887408, 164584, "056c53aae5fb756a78d357a49a4c307debbad90a71fd6c935df29baaed031397"},
    {8591757448, 185472, "b9214e84c2fcc4314a8d6fac30b806a2e176d62a315453c116c63e2bdc2749f0"},
    {8590718520, 185904, "da434d30c991ad4022120e71268a001bdfb90f30454c4747c06286695698b7ea"},
    {5636263200, 122136, "b4ac263aeef5f7a69c42779c5993afbeba72d99b9b75c8ad07ce47309c1580d6"},
};
void check(bool ok) {
    if (!ok) throw std::runtime_error("Invalid DeepSeek checkpoint");
}
std::string hash(const std::string& s) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> bytes{};
    check(SHA256(reinterpret_cast<const unsigned char*>(s.data()), s.size(), bytes.data()));
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for (auto v : bytes) {
        hex += digits[v >> 4];
        hex += digits[v & 15];
    }
    return hex;
}
}

Planes checkpoint() {
    Planes result;
    int fd = 3;
    for (const auto& shard : deepseek) {
        struct stat st{};
        check(fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && uint64_t(st.st_size) == shard.size);
        check((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
        uint64_t n = 0;
        check(pread(fd, &n, sizeof(n), 0) == sizeof(n) && n == shard.length);
        std::string header(n, 0);
        check(pread(fd, header.data(), n, 8) == ssize_t(n) && hash(header) == shard.sha);
        const auto entries = nlohmann::json::parse(header);
        for (auto& [name, entry] : entries.items()) {
            if (name == "__metadata__") continue;
            const auto shape = entry.at("shape").get<std::vector<int>>();
            const auto offsets = entry.at("data_offsets").get<std::vector<uint64_t>>();
            check(entry.at("dtype") == "BF16" && (shape.size() == 1 || shape.size() == 2));
            check(offsets.size() == 2 && offsets[0] < offsets[1] && offsets[1] <= shard.size - n - 8);
            for (int d : shape) check(d > 0 && d <= 102400);
            Plane item{fd, n + 8 + offsets[0], shape[0], shape.size() == 1 ? 0 : shape[1]};
            check(item.bytes() == offsets[1] - offsets[0] && result.emplace(name, item).second);
        }
        ++fd;
    }
    check(result.size() == 5291);
    return result;
}
}
