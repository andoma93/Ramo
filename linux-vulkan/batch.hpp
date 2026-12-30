#pragma once
#include "stage.hpp"

#include <bit>
#include <cstring>
#include <stdexcept>

namespace ramo {
// The local supervisor sends two (skip, token) records per frame. A new
// skip resets that slot, 0xffff continues it, and 0xffffffff is no input.
// Neither the connection nor the GPU weight cache changes on a refill.
template<class Store>
class BatchPipe {
    static_assert(std::endian::native == std::endian::little);
    Store& weights;
    Stage slots[2];
    std::array<unsigned, 2> remaining{};
public:
    using Request = std::array<uint8_t, 12>;
    using Response = std::array<uint8_t, 25>;

    explicit BatchPipe(Store& store)
        : weights(store), slots{Stage(store, 0, 512, 0), Stage(store, 0, 512, 0)} {}

    Response step(const Request& frame) {
        std::array<uint32_t, 2> tokens;
        // All resets occur before collecting counters or reading embeddings.
        // The store is shared, so a reset can restart its counters.
        for (size_t i = 0; i < 2; ++i) {
            uint16_t skip;
            std::memcpy(&skip, frame.data()+6*i, 2);
            std::memcpy(&tokens[i], frame.data()+6*i+2, 4);
            if (skip != UINT16_MAX) {
                slots[i].reset(skip);
                remaining[i] = skip + 64;
            }
            if (tokens[i] != UINT32_MAX && (tokens[i] >= 102400 || remaining[i] == 0))
                throw std::runtime_error("Invalid batch token or position");
        }
        const auto before = weights.stats();
        std::array<Vec, 2> rows;
        for (size_t i = 0; i < 2; ++i) if (tokens[i] != UINT32_MAX) {
            rows[i] = weights.embedding(tokens[i]);
            --remaining[i];
        }
        auto output = slots[0].stepPair(slots[1], rows);
        const auto after = weights.stats();
        const uint64_t bytes = after.readBytes - before.readBytes;
        const uint64_t micros = after.readWaitMicros - before.readWaitMicros;
        Response result{1};
        std::memcpy(result.data()+1, output.data(), 8);
        std::memcpy(result.data()+9, &bytes, 8);
        std::memcpy(result.data()+17, &micros, 8);
        return result;
    }
};
}
