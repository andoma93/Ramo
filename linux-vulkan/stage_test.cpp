#include "batch.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using ramo::Stage;
using ramo::Vec;

void expect(bool pass) {
    if (!pass) throw std::logic_error("Unexpected DeepSeek stage result.");
}

template<class F> void reject(F attempt) {
    try { attempt(); }
    catch (const std::runtime_error&) { return; }
    throw std::logic_error("Invalid stage state was accepted.");
}

// Use full projection shapes but produce sparse outputs. This exercises the
// numerical code and the weight-store contract without a model or a GPU.
struct Fixture : ramo::Weights {
    enum class Mode { Route, Attention, Short, Nan, Overflow, FailLoad };
    Mode mode = Mode::Route;
    int rowsSeen = 0, queries = 0, predictions = 0, routed = 0, shared = 0, dense = 0;
    std::vector<int> scheduled;
    Vec context, firstContext;
    int resets = 0;

    void resetSequence() override { ++resets; }

    Vec vector(const std::string& name, int length) override {
        expect(name == "model.norm.weight" || name.ends_with("_layernorm.weight"));
        expect(length == (name.ends_with("kv_a_layernorm.weight") ? 512 : 2048));
        return Vec(length, 1.f);
    }

    void prepare(int layer, const std::vector<int>& ids) override {
        expect(layer >= 1 && layer <= 26);
        if (mode == Mode::FailLoad) throw std::runtime_error("Simulated read failure.");
        if (mode == Mode::Route) expect(ids == std::vector<int>({0, 1, 2, 3, 4, 5}));
        else expect(ids == std::vector<int>({63, 62, 61, 60, 59, 58}));
        scheduled.push_back(layer);
    }

    Vec linear(const std::string& name, int rows, const Vec& x) override {
        Vec y(rows);
        expect(name.ends_with(".weight"));
        if (name.ends_with(".self_attn.kv_a_proj_with_mqa.weight")) {
            expect(rows == 576 && x.size() == 2048);
            ++rowsSeen;
            if (mode == Mode::Short) y.pop_back();
            if (mode == Mode::Nan) y.back() = std::numeric_limits<float>::quiet_NaN();
            if (mode == Mode::Overflow) y[0] = std::numeric_limits<float>::max();
            if (mode == Mode::Attention && x[0] != 0.f) {
                std::fill_n(y.begin(), 512, 1.f);
                y[512 + 30] = 8.f;
            }
        } else if (name.ends_with(".self_attn.kv_b_proj.weight")) {
            expect(rows == 4096 && x.size() == 512);
            if (mode == Mode::Attention && x[0] != 0.f) {
                y[256 + 10] = 5.f;
                for (int h = 0; h < 16; ++h) y[h*256 + 128] = 1.f;
                y.back() = -3.f;
            }
        } else if (name.ends_with(".self_attn.q_proj.weight")) {
            expect(rows == 3072 && x.size() == 2048);
            ++queries;
            y[158] = y[15*192 + 159] = 8.f;
            y[192 + 10] = 7.f;
        } else if (name.ends_with(".self_attn.o_proj.weight")) {
            expect(rows == 2048 && x.size() == 2048);
            context = x;
            if (name.starts_with("model.layers.0.")) firstContext = x;
        } else if (name.starts_with("model.layers.0.mlp.")) {
            if (name == "model.layers.0.mlp.down_proj.weight") {
                expect(rows == 2048 && x.size() == 10944 && x[0] == 1.4609375f);
                ++dense;
                y[0] = 4.f;
            } else {
                expect(name == "model.layers.0.mlp.gate_proj.weight" ||
                       name == "model.layers.0.mlp.up_proj.weight");
                expect(rows == 10944 && x.size() == 2048);
                y[0] = name.ends_with("gate_proj.weight") ? 1.f : 2.f;
            }
        } else if (name.ends_with(".mlp.gate.weight")) {
            expect(rows == 64 && x.size() == 2048);
            if (mode != Mode::Route)
                for (int i = 0; i < rows; ++i) y[i] = float(i);
        } else if (name == "lm_head.weight") {
            expect(rows == 102400 && x.size() == 2048);
            ++predictions;
            if (dense) {
                expect(x[0] > 0.f && x[1] == 0.f);
            } else if (mode == Mode::Route) {
                // Six experts weighted by 1/64, plus the shared branch.
                // RMSNorm of ones with x[4] = 7 and x[9] = 3.
                expect(x[0] == 0.98828125f && x[4] == 6.90625f && x[9] == 2.953125f);
            }
            // Tied after BF16 rounding. Greedy takes the first maximum.
            y[42] = 1.f;
            y.back() = 1.00390625f;
        } else {
            expect(!scheduled.empty());
            const bool isShared = name.find(".shared_experts.") != std::string::npos;
            const size_t inner = isShared ? 2816 : 1408;
            auto prefix = "model.layers." + std::to_string(scheduled.back()) + ".mlp.";
            int id = mode == Mode::Route ? routed % 6 : 63 - routed % 6;
            prefix += isShared ? "shared_experts." : "experts." + std::to_string(id) + ".";
            if (name == prefix + "down_proj.weight") {
                expect(rows == 2048 && x.size() == inner && x[0] == 1.4609375f);
                if (isShared) {
                    expect(shared == int(scheduled.size()) - 1);
                    ++shared;
                    y[9] = 2.f;
                } else {
                    expect(shared == int(scheduled.size()));
                    ++routed;
                    y[4] = 64.f;
                }
            } else {
                expect(x.size() == 2048 && size_t(rows) == inner);
                expect(name == prefix + "gate_proj.weight" || name == prefix + "up_proj.weight");
                y[0] = name == prefix + "gate_proj.weight" ? 1.f : 2.f;
            }
        }
        return y;
    }
};

void routing() {
    Fixture weights;
    Stage stage(weights, 26, 1, 0);
    expect(stage.step(Vec(2048, 1.f)) == 42);
    expect(weights.shared == 1 && weights.routed == 6);
    reject([&] { stage.step(Vec(2048)); });
}

struct Grouped : Fixture {
    using Pass = ramo::RoutedPass;
    int passes = 0;
    bool shortGate = false, nanDown = false;
    bool groupedQ4() const override { return true; }
    Vec projectQ4(Pass pass, const Vec& x) override {
        expect(shared == 1 && scheduled.size() == 1 && routed == 0);
        if (pass == Pass::GateUp) {
            expect(passes++ == 0 && x.size() == 2048);
            Vec pairs(12 * 1408);
            for (int i = 0; i < 6; ++i) {
                pairs[2 * i * 1408] = 1.003f; // Rounds to BF16 one before SiLU.
                pairs[(2 * i + 1) * 1408] = float(2 << i);
            }
            if (shortGate) pairs.pop_back();
            return pairs;
        }
        expect(passes++ == 1 && x.size() == 6 * 1408);
        Vec outputs(6 * 2048);
        // Accumulating 512 + 1 - 512 must round the first sum to 512.
        const float delta[] = {32768, 64, -32768, 64, 64, 256};
        for (int i = 0; i < 6; ++i) {
            expect(x[i * 1408] == 1.4609375f * (1 << i));
            outputs[i * 2048 + 4] = delta[i];
        }
        if (nanDown) outputs.back() = std::numeric_limits<float>::quiet_NaN();
        return outputs;
    }
};

void groupedRouting() {
    Grouped grouped;
    Stage stage(grouped, 26, 1, 0);
    // The existing fixture checks the final values, including the shared branch.
    expect(stage.step(Vec(2048, 1.f)) == 42 && grouped.passes == 2);
    for (bool shortGate : {false, true}) {
        Grouped broken;
        broken.shortGate = shortGate;
        broken.nanDown = !shortGate;
        Stage bad(broken, 26, 1, 0);
        reject([&]{ bad.step(Vec(2048, 1.f)); });
    }
}

void residentRouting() {
    struct Resident : Grouped {
        int calls = 0;
        bool shortRow = false, nanRow = false;
        bool residentQ4() const override { return true; }
        Vec mixQ4(const Vec& x, std::span<const float> scores, const Vec& sharedRow) override {
            expect(++calls == 1 && passes == 0 && shared == 1 && routed == 0);
            expect(x.size() == 2048 && scores.size() == 6);
            for (float score : scores) expect(score == 1.f / 64.f);
            expect(sharedRow.size() == 2048 && sharedRow[9] == 2.f);
            auto result = sharedRow;
            result[4] = 6.f;
            if (shortRow) result.pop_back();
            if (nanRow) result.back() = std::numeric_limits<float>::quiet_NaN();
            return result;
        }
    };
    Resident weights;
    Stage stage(weights, 26, 1, 0);
    expect(stage.step(Vec(2048, 1.f)) == 42 && weights.calls == 1);
    for (bool shortRow : {false, true}) {
        Resident invalid;
        invalid.shortRow = shortRow;
        invalid.nanRow = !shortRow;
        Stage bad(invalid, 26, 1, 0);
        reject([&]{ bad.step(Vec(2048, 1.f)); });
        expect(invalid.calls == 1 && invalid.predictions == 0);
    }
}

void fullModel() {
    Fixture weights;
    Stage model(weights, 0, 2, 1);
    expect(model.step(Vec(2048)) == UINT32_MAX);
    expect(weights.dense == 1 && weights.scheduled.size() == 25 && weights.predictions == 0);
    expect(model.step(Vec(2048)) == 42);
    expect(weights.dense == 2 && weights.rowsSeen == 54 && weights.predictions == 1);
    expect(weights.routed == 51*6 && weights.shared == 51);
    for (int i = 0; i < 26; ++i) {
        if (i < 25) expect(weights.scheduled.at(i) == i+1);
        expect(weights.scheduled.at(i+25) == i+1);
    }
    reject([&] { model.step(Vec(2048)); });
}

void resetModel() {
    Fixture weights;
    weights.mode = Fixture::Mode::Attention;
    Stage model(weights, 0, 512, 0);
    reject([&] { model.reset(-1); });
    reject([&] { model.reset(448); });
    Stage suffix(weights, 23, 512, 0);
    reject([&] { suffix.reset(0); });
    Stage small(weights, 0, 64, 0);
    reject([&] { small.reset(1); });
    expect(weights.resets == 0);

    model.reset(447);
    model.reset(1);
    Vec nonzero(2048);
    nonzero[0] = 1.f;
    expect(model.step(nonzero) == UINT32_MAX);
    expect(weights.firstContext.at(256) == 1.f);
    expect(model.step(Vec(2048)) == 42);
    expect(weights.firstContext.at(256) == .5f);
    model.reset(0);
    expect(model.step(Vec(2048)) == 42);
    expect(weights.firstContext == Vec(2048)); // No keys or values from the previous prompt.
    model.reset(1);
    expect(model.step(nonzero) == UINT32_MAX && model.step(Vec(2048)) == 42);
    expect(weights.firstContext.at(256) == .5f && weights.resets == 4);

    weights.mode = Fixture::Mode::FailLoad;
    reject([&] { model.step(Vec(2048)); });
    reject([&] { model.reset(0); }); // A partially failed sequence cannot be reused.
}

void promptBlocks() {
    Fixture weights, serial;
    weights.mode = serial.mode = Fixture::Mode::Attention;
    Stage model(weights, 0, 512, 11);
    // Predict on every row on the reference path, ignoring earlier logits.
    // Both paths must agree on attention across a full block and a partial one.
    Stage reference(serial, 0, 512, 0);
    Vec zero(2048), value(2048);
    value[0] = 1.f;
    for (int i = 0; i < 13; ++i) {
        const auto& row = i == 0 || i == 8 ? value : zero;
        auto expected = reference.step(row);
        expect(model.step(row) == (i < 11 ? UINT32_MAX : expected));
        if (i < 7) expect(weights.rowsSeen == 0);
        if (i == 7 || i >= 10) {
            expect(weights.firstContext == serial.firstContext);
            expect(weights.rowsSeen == serial.rowsSeen);
        }
        if (i >= 11) expect(weights.context == serial.context);
    }
    expect(weights.predictions == 2 && weights.rowsSeen == 13*27);
    expect(weights.scheduled.size() == 11*25 + 2*26);
    for (int layer = 1; layer <= 25; ++layer) {
        for (int j = 0; j < 8; ++j) expect(weights.scheduled.at((layer-1)*8+j) == layer);
        for (int j = 0; j < 3; ++j) expect(weights.scheduled.at(25*8+(layer-1)*3+j) == layer);
    }
    // Cancel with an incomplete block. No queued embedding may transfer.
    model.reset(7);
    expect(model.step(value) == UINT32_MAX);
    model.reset(0);
    expect(model.step(zero) == 42 && weights.firstContext == zero && weights.rowsSeen == 14*27);
    model.reset(2);
    expect(model.step(zero) == UINT32_MAX);
    weights.mode = Fixture::Mode::FailLoad;
    reject([&] { model.step(value); });
    reject([&] { model.reset(0); });
    reject([&] { model.step(zero); });
}

struct BatchFixture : Fixture {
    struct Stats { uint64_t readBytes = 0, warmStallBytes = 0, readWaitMicros = 0; } io;
    bool pendingPrefetch = false;
    Stats stats() const { return io; }
    Vec contexts;
    BatchFixture() { mode = Mode::Attention; }
    void resetSequence() override {
        Fixture::resetSequence();
        io = {};
    }
    Vec embedding(uint32_t token) {
        if (pendingPrefetch) {
            io.warmStallBytes += 8192;
            io.readWaitMicros += 11;
            pendingPrefetch = false;
        }
        io.readBytes += 4096;
        io.readWaitMicros += 7;
        Vec row(2048);
        row[0] = token == 1;
        return row;
    }
    Vec linear(const std::string& name, int rows, const Vec& x) override {
        if (name == "model.layers.0.self_attn.o_proj.weight") contexts.push_back(x.at(256));
        return Fixture::linear(name, rows, x);
    }
};

void batch() {
    BatchFixture weights;
    using Pipe = ramo::BatchPipe<BatchFixture>;
    Pipe pipe(weights);
    expect(pipe.canWarm());
    constexpr uint16_t carry = UINT16_MAX;
    constexpr uint32_t none = UINT32_MAX;
    auto step = [&](uint16_t skip0, uint32_t token0, uint16_t skip1, uint32_t token1,
                    uint32_t expected0, uint32_t expected1) {
        Pipe::Request frame;
        std::memcpy(frame.data(), &skip0, 2);
        std::memcpy(frame.data()+2, &token0, 4);
        std::memcpy(frame.data()+6, &skip1, 2);
        std::memcpy(frame.data()+8, &token1, 4);
        weights.contexts.clear();
        const bool waited = weights.pendingPrefetch;
        auto out = pipe.step(frame);
        uint32_t tokens[2];
        uint64_t bytes, wait;
        std::memcpy(tokens, out.data()+1, 8);
        std::memcpy(&bytes, out.data()+9, 8);
        std::memcpy(&wait, out.data()+17, 8);
        const uint64_t active = (token0 != none) + (token1 != none);
        expect(out[0] == 1 && tokens[0] == expected0 && tokens[1] == expected1);
        expect(bytes == 4096*active + 8192*waited && wait == 7*active + 11*waited);
    };
    reject([&] { step(carry, 0, carry, none, none, none); }); // No init yet.
    reject([&] { step(448, 1, carry, none, none, none); });
    reject([&] { step(carry, none, 0, 102400, none, none); });

    // Slot 0 has a longer prompt. Its nonzero first value must never
    // appear in slot 1, even though the same weights serve both rows.
    // Both slots reset, then one frame consumes the unfinished read.
    // A second frame must exclude completed idle work and the past stall.
    weights.pendingPrefetch = true;
    step(2, 1, 0, 0, none, 42);
    expect(weights.contexts == Vec({1.f, 0.f}));
    expect(weights.scheduled.size() == 51 && weights.scheduled.back() == 26);
    for (int i = 0; i < 50; ++i) expect(weights.scheduled.at(i) == i/2 + 1);
    weights.io.readBytes += 16384;
    step(carry, 0, carry, 0, none, 42);
    expect(weights.contexts == Vec({.5f, 0.f}));
    // Refill slot 1 while slot 0 starts decoding. Pause and resume 0.
    step(carry, 0, 1, 1, 42, none);
    expect(weights.contexts == Vec({.333984375f, 1.f}));
    step(carry, none, carry, 0, none, 42);
    expect(weights.contexts == Vec({.5f}));
    step(carry, 0, 0, 0, 42, 42);
    expect(weights.contexts == Vec({.25f, 0.f}));

    // Four paired rows fill the block. Discard one pending row on reset.
    step(10, 1, 10, 0, none, none);
    for (int i = 0; i < 3; ++i) {
        expect(weights.contexts.empty());
        step(carry, 0, carry, 0, none, none);
    }
    expect(weights.contexts == Vec({1.f, .5f, .333984375f, .25f, 0.f, 0.f, 0.f, 0.f}));
    step(carry, 1, carry, 1, none, none);
    expect(weights.contexts.empty());
    step(0, none, carry, none, none, none);
    expect(!pipe.canWarm());
    step(carry, 0, carry, 0, 42, none);
    expect(pipe.canWarm());
    expect(weights.contexts == Vec({0.f, .2001953125f, .1669921875f}));
    for (int i = 1; i < 64; ++i) step(carry, 0, carry, none, 42, none);
    reject([&] { step(carry, 0, carry, none, none, none); });

    weights.mode = Fixture::Mode::FailLoad;
    reject([&] { step(0, 0, 0, 0, 42, 42); });
    weights.mode = Fixture::Mode::Attention;
    reject([&] { step(0, 0, 0, 0, 42, 42); });
}

void longBatch() {
    static_assert(ramo::validStageCapacity(false, false, 512));
    static_assert(ramo::validStageCapacity(true, false, 512));
    static_assert(ramo::validStageCapacity(true, true, 512));
    static_assert(ramo::validStageCapacity(true, true, 1024));
    static_assert(!ramo::validStageCapacity(true, false, 1024));
    static_assert(!ramo::validStageCapacity(false, true, 1024));
    static_assert(!ramo::validStageCapacity(true, true, 1025));
    BatchFixture weights;
    using Pipe = ramo::BatchPipe<BatchFixture>;
    reject([&] { Pipe invalid(weights, 511); });
    reject([&] { Pipe invalid(weights, 513); });
    reject([&] { Pipe invalid(weights, 1025); });
    Pipe pipe(weights, 1024);
    auto step = [&](uint16_t skip, uint32_t token) {
        Pipe::Request frame;
        frame.fill(0xff); // Leave the second slot idle.
        std::memcpy(frame.data(), &skip, 2);
        std::memcpy(frame.data()+2, &token, 4);
        auto out = pipe.step(frame);
        uint32_t tokens[2];
        std::memcpy(tokens, out.data()+1, 8);
        expect(out[0] == 1 && tokens[1] == UINT32_MAX);
        return tokens[0];
    };
    reject([&] { step(448, 1); });
    // The final prompt row predicts the first answer token. Keep the
    // first key alive across both the old 512-position and 64-token bounds.
    expect(step(447, 1) == UINT32_MAX);
    for (int i = 1; i < 447; ++i) expect(step(UINT16_MAX, 0) == UINT32_MAX);
    for (int i = 0; i < 512; ++i) expect(step(UINT16_MAX, 0) == 42);
    expect(weights.predictions == 512 && weights.contexts.size() == 959);
    expect(weights.contexts.back() > 0.001f && weights.contexts.back() < 0.0011f);
    reject([&] { step(UINT16_MAX, 0); });
    expect(step(0, 0) == 42 && weights.contexts.back() == 0.f);
}

void attention(int count, float first, float second, float last) {
    Fixture weights;
    weights.mode = Fixture::Mode::Attention;
    Stage stage(weights, 26, count, count-1);
    // Only the first position writes a nonzero key and value. The final
    // query rotates pair 15, in the YaRN correction interval, on heads 0
    // and 15. Head 1 uses the unrotated key, and head 2 attends uniformly.
    expect(stage.step(Vec(2048, 1.f)) == UINT32_MAX);
    for (int i = 1; i < count-1; ++i) expect(stage.step(Vec(2048)) == UINT32_MAX);
    expect(weights.queries == 0 && weights.scheduled.empty() && weights.predictions == 0);
    expect(stage.step(Vec(2048)) == 42);
    expect(weights.rowsSeen == count && weights.queries == 1 && weights.predictions == 1);
    expect(weights.context.at(0) == first && weights.context.at(128) == second &&
           weights.context.at(256) == 1.f / count && weights.context.at(2047) == last);
}

void guards() {
    Fixture weights;
    reject([&] { Stage stage(weights, -1, 1, 0); });
    reject([&] { Stage stage(weights, 27, 1, 0); });
    reject([&] { Stage stage(weights, 1, 0, 0); });
    reject([&] { Stage stage(weights, 1, 513, 0); });
    reject([&] { Stage stage(weights, 23, 1024, 0); });
    reject([&] { Stage stage(weights, 1, 1, -1); });
    reject([&] { Stage stage(weights, 1, 2, 2); });
    Stage stage(weights, 26, 1, 0);
    reject([&] { stage.step(Vec(2047)); });
    reject([&] { stage.step(Vec(2048, std::numeric_limits<float>::infinity())); });
    expect(weights.rowsSeen == 0);
    for (auto mode : {Fixture::Mode::Short, Fixture::Mode::Nan, Fixture::Mode::Overflow,
                      Fixture::Mode::FailLoad}) {
        weights.mode = mode;
        Stage broken(weights, 26, 2, 0);
        reject([&] { broken.step(Vec(2048)); });
        weights.mode = Fixture::Mode::Route;
        reject([&] { broken.step(Vec(2048, 1.f)); });
    }
}
} // namespace

int main() {
    routing();
    groupedRouting();
    residentRouting();
    fullModel();
    resetModel();
    promptBlocks();
    batch();
    longBatch();
    // BF16 reference values from MLX 0.33 traditional RoPE + SDPA.
    attention(4, 1.f, 0.94921875f, -0.65234375f);
    attention(512, 7.8678131103515625e-05f, 0.09765625f, -1.765625f);
    Fixture weights;
    weights.mode = Fixture::Mode::Attention;
    Stage suffix(weights, 25, 2, 1);
    expect(suffix.step(Vec(2048)) == UINT32_MAX && suffix.step(Vec(2048)) == 42);
    expect(weights.scheduled == std::vector<int>({25, 25, 26}));
    guards();
    std::cout << "DeepSeek full model, batch refill, reset, suffix, routing, prompt KV, YaRN and bounds passed\n";
}
