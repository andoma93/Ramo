// Read-only views of the four verified Qwen shards inherited from the agent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct Plane {
    int fd;
    std::uint64_t offset;
    std::size_t bytes;
    bool packed;
    std::vector<int> shape;

    bool read(void* destination, std::size_t row = 0, std::size_t count = 1) const;
};

std::map<std::string, Plane> checkpointPlanes();
