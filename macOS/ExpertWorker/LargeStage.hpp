// Fixed single-token stages. Included in main.cpp after Whole.hpp so the
// existing Qwen kernels, transport, allocator and watchdog are shared.
class LargeStage {
    static constexpr int width = 2048;
    static constexpr int deepHeads = 16, deepTop = 6;
    // Reserve room under the MLX ceiling for the largest uncached layer,
    // a live expert batch, all KV buffers, scratch space and Metal cache.
    std::size_t retainedLimit() const {
        return (quantized ? 1280 : (end - first <= 15 ? 1216 : 1152)) * MiB;
    }

    struct Bank {
        Arrays tensors;
        std::array<std::uint32_t, qwen.top> expert;
    };
    std::array<Bank, layerCount> recent{};
    int cachedLayers = 0;
    Arrays packedScratch;

    static constexpr const char* quantParts[]{".weight", ".scales", ".biases"};
    static constexpr const char* projections[]{"gate_proj", "up_proj", "down_proj"};

    const bool quantized, routedQ4;
    const int first, end, capacity, vocab, layers;
    int skipped;
    const std::map<std::string, Plane> planes;
    std::map<std::string, mx::array> retained;
    std::size_t retainedBytes = 0;
    std::uint64_t peak = 0;
    int position = 0;
    std::array<KVCache, layerCount> cache;
    std::optional<mx::array> frequencies;

    void checkFootprint() {
        sampleFootprint(peak);
        require(peak <= 2048 * MiB);
    }

    // Only keep dense tensors up to a fixed budget. The output projection
    // has priority because it is the largest read on every suffix step.
    mx::array dense(const std::string& name) {
        auto it = retained.find(name);
        if (it != retained.end()) return it->second;
        auto weight = allocate(planes.at(name));
        if (weight.nbytes() <= retainedLimit() - retainedBytes) {
            retainedBytes += weight.nbytes();
            retained.emplace(name, weight);
        }
        return weight;
    }

    mx::array embedding(std::uint32_t token) const {
        require(token < std::uint32_t(vocab));
        auto row = [&](const char* part) {
            const auto& plane = planes.at(std::string("model.embed_tokens") + part);
            require(plane.shape.size() == 2 && plane.shape[0] == vocab);
            const auto bytes = plane.bytes / vocab;
            mx::array data(mx::allocator::malloc(bytes), {1, 1, plane.shape[1]},
                           plane.packed ? mx::uint32 : mx::bfloat16);
            require(data.nbytes() == bytes && plane.read(data.data<Byte>(), token, vocab));
            return data;
        };
        if (!quantized) return row(".weight");
        return mx::dequantize(row(".weight"), row(".scales"), row(".biases"), 64, 8);
    }

    // Each job fills one disjoint slot. Qwen stores all
    // experts in one tensor per part. DeepSeek has individual BF16 matrices.
    struct Read {
        const Plane* plane;
        Byte* target;
        int row, count;
        bool done = false;
    };

    static void readSlot(void* context, std::size_t index) {
        auto& item = static_cast<Read*>(context)[index];
        item.done = item.plane->read(item.target, item.row, item.count);
    }

    // Reserve all dense weights before retaining any expert slots. One
    // retained bank holds the last token's selected experts for that layer.
    // Keeping separate banks avoids evicting every hit on a sequential scan.
    void planBanks() {
        std::size_t denseBytes = retainedBytes;
        for (int layer = first; layer < end; ++layer) {
            auto prefix = "model.layers." + std::to_string(layer) + ".";
            for (auto it = planes.lower_bound(prefix); it != planes.end() && it->first.starts_with(prefix); ++it) {
                if (it->first.find(".switch_mlp.") == std::string::npos &&
                    it->first.find(".experts.") == std::string::npos) denseBytes += it->second.bytes;
            }
        }
        if (denseBytes >= retainedLimit()) return;
        const std::size_t bankBytes = quantized ? 3 * qwen.top * qwen.inner * width / 64 * (64 + 4)
                                                : 3 * deepTop * 1408 * width * 2;
        cachedLayers = int((retainedLimit() - denseBytes) / bankBytes);
    }

    std::pair<Arrays, mx::array> selected(const std::string& mlp, const mx::array& routes, int layer) {
        const int count = quantized ? qwen.top : deepTop;
        const int experts = quantized ? qwen.experts : 64;
        auto ids = mx::contiguous(routes);
        ids.eval();
        require(ids.dtype() == mx::uint32 && ids.flags().row_contiguous && ids.size() == std::size_t(count));
        const auto* indices = ids.data<std::uint32_t>();
        for (int i = 0; i < count; ++i) {
            require(indices[i] < std::uint32_t(experts));
            for (int j = 0; j < i; ++j) require(indices[i] != indices[j]);
        }
        auto& bank = recent[layer];
        const int firstRouted = quantized ? first : std::max(first, 1);
        const bool cacheable = layer - firstRouted < cachedLayers;
        const bool reuse = !bank.tensors.empty();
        // A packed layer has to finish its Metal work before another layer
        // can route. Refill one fixed staging bank across all layers.
        auto batch = routedQ4 && !cacheable ? packedScratch : bank.tensors;
        const bool allocated = !batch.empty();
        std::array<bool, qwen.top> hit{}, busy{};
        Tokens slots(count);
        if (reuse) {
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < count; ++j) {
                    if (indices[i] != bank.expert[j]) continue;
                    hit[i] = busy[j] = true;
                    slots[i] = j;
                    break;
                }
            }
        }
        // Keep router order for the weighted reduction even when physical
        // row order changes. The preceding step evaluated every read first.
        for (int i = 0, slot = 0; i < count; ++i) {
            if (hit[i]) continue;
            while (slot < count && busy[slot]) ++slot;
            require(slot < count);
            bank.expert[slot] = indices[i];
            slots[i] = slot++;
        }
        std::vector<Read> jobs;
        std::size_t field = 0;
        for (auto projection : projections) {
            for (auto part : quantParts) {
                auto source = [&](int slot) -> const Plane& {
                    auto group = quantized ? "switch_mlp." : "experts." + std::to_string(indices[slot]) + ".";
                    return planes.at(mlp + group + projection + part);
                };
                const auto& plane = source(0);
                const int rows = quantized ? experts : 1;
                const auto bytes = plane.bytes / rows;
                mx::Shape shape(plane.shape.begin(), plane.shape.end());
                if (quantized) {
                    require(shape.size() == 3 && shape.front() == experts);
                    shape.front() = count;
                } else {
                    require(shape.size() == 2);
                    shape.insert(shape.begin(), count);
                }
                if (!allocated) {
                    batch.emplace_back(mx::allocator::malloc(bytes * count), shape,
                                       plane.packed ? mx::uint32 : mx::bfloat16);
                    if (cacheable) {
                        retainedBytes += batch.back().nbytes();
                        require(retainedBytes <= retainedLimit());
                    }
                }
                auto& matrix = batch.at(field++);
                require(matrix.nbytes() == bytes * count && matrix.shape() == shape);
                auto* dst = matrix.data<Byte>();
                for (int i = 0; i < count; ++i) {
                    if (hit[i]) continue;
                    const auto& src = source(i);
                    require(src.bytes == plane.bytes && src.shape == plane.shape && src.packed == plane.packed);
                    jobs.push_back({&src, dst + slots[i] * bytes, quantized ? int(indices[i]) : 0, rows});
                }
                if (!quantized) break;
            }
        }
        if (!jobs.empty()) dispatch_apply_f(jobs.size(), DISPATCH_APPLY_AUTO, jobs.data(), readSlot);
        for (const auto& job : jobs) require(job.done);
        if (routedQ4 && !cacheable && !allocated) packedScratch = batch;
        if (cacheable && !reuse) bank.tensors = batch;
        return {std::move(batch), mx::array(slots.data(), {1, 1, count}, mx::uint32)};
    }

    Provider::Route qwenRoute(const mx::array& x, int layer, const std::string& base) {
        Arrays fields;
        for (auto norm : {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"}) {
            fields.push_back(dense(base + norm + ".weight"));
        }
        for (auto matrix : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                            "self_attn.o_proj", "mlp.gate"}) {
            for (auto part : quantParts) fields.push_back(dense(base + matrix + part));
        }
        return Provider::route(fields, 0, cache[layer], x, position, false, 8, 10000000.0f);
    }

    mx::array qwenLayer(const mx::array& x, int layer, const std::string& base) {
        auto routed = qwenRoute(x, layer, base);
        auto [bank, slots] = selected(base + "mlp.", routed.indices, layer);
        auto delta = Provider::apply(bank, qwen, routed.hidden, slots, routed.scores, 0, 8);
        return mx::add(routed.residual, delta);
    }

    mx::array linear(const mx::array& x, const std::string& name) {
        return mx::matmul(x, mx::transpose(dense(name + ".weight")));
    }

    mx::array norm(const mx::array& x, const std::string& name) {
        return mx::fast::rms_norm(x, dense(name + ".weight"), 1e-6f);
    }

    // YaRN for the pinned DeepSeek config. The correction range is
    // floor(10.47)..ceil(22.51) at beta 32/1, original context 4096.
    mx::array rotary(const mx::array& x) {
        if (!frequencies) {
            auto index = mx::arange(32, mx::float32);
            auto extra = mx::power(mx::array(10000.f), mx::divide(index, mx::array(32.f)));
            auto inter = mx::multiply(extra, mx::array(40.f));
            auto ramp = mx::divide(mx::subtract(index, mx::array(10.f)), mx::array(13.f));
            auto mask = mx::subtract(mx::array(1.f), mx::clip(ramp, mx::array(0.f), mx::array(1.f)));
            auto denom = mx::add(mx::multiply(inter, mask),
                                 mx::multiply(extra, mx::subtract(mx::array(1.f), mask)));
            frequencies = mx::divide(mx::multiply(inter, extra), denom);
        }
        return mx::fast::rope(x, 64, true, std::nullopt, 1.0f, position, frequencies);
    }

    mx::array append(std::optional<mx::array>& slot, const mx::array& update) const {
        int d = update.shape(3);
        growDeepSeekKV(slot, position, capacity, deepHeads, d, routedQ4);
        const mx::Shape endShape{1, deepHeads, position + 1, d};
        slot = mx::slice_update(*slot, update, {0, 0, position, 0}, endShape);
        return mx::slice(*slot, {0, 0, 0, 0}, endShape);
    }

    mx::array deepAttention(const mx::array& x, KVCache& state, const std::string& name) {
        auto raw = mx::reshape(linear(x, name + "q_proj"), {1, deepHeads, 1, 192});
        auto q = mx::split(raw, mx::Shape{128}, -1);
        auto latent = mx::split(linear(x, name + "kv_a_proj_with_mqa"), mx::Shape{512}, -1);
        auto expanded = linear(norm(latent[0], name + "kv_a_layernorm"), name + "kv_b_proj");
        auto kv = mx::split(mx::reshape(expanded, {1, deepHeads, 1, 256}), 2, -1);
        auto qFull = mx::concatenate({q[0], rotary(q[1])}, -1);
        auto kRotated = rotary(mx::reshape(latent[1], {1, 1, 1, 64}));
        auto kFull = mx::concatenate({kv[0], mx::repeat(kRotated, deepHeads, 1)}, -1);
        auto keys = append(state.keys, kFull);
        auto values = append(state.values, kv[1]);
        // mscale and mscale_all_dim cancel in RoPE. The latter still
        // multiplies the attention softmax scale twice.
        const auto scale = 1.0 + 0.0707 * std::log(40.0);
        auto attended = mx::fast::scaled_dot_product_attention(qFull, keys, values,
                                                              float(scale * scale / std::sqrt(192.0)));
        return linear(mx::reshape(attended, {1, 1, width}), name + "o_proj");
    }

    mx::array glu(const mx::array& x, const std::string& name) {
        return linear(swiglu(linear(x, name + "gate_proj"), linear(x, name + "up_proj")), name + "down_proj");
    }

    mx::array deepLayer(const mx::array& x, int layer, const std::string& base) {
        auto attention = deepAttention(norm(x, base + "input_layernorm"), cache[layer], base + "self_attn.");
        auto residual = mx::add(x, attention);
        auto hidden = norm(residual, base + "post_attention_layernorm");
        auto name = base + "mlp.";
        if (!layer) return mx::add(residual, glu(hidden, name));

        auto probabilities = mx::softmax(linear(hidden, name + "gate"), -1, true);
        auto partition = mx::argpartition(mx::negative(probabilities), deepTop - 1, -1);
        auto ids = mx::slice(partition, {0, 0, 0}, {1, 1, deepTop});
        // DeepSeek Lite keeps the original scores and adds both shared experts.
        auto scores = mx::expand_dims(mx::take_along_axis(probabilities, ids, -1), -1);
        auto [bank, slots] = selected(name, ids, layer);
        auto project = [&](const mx::array& input, int index) {
            if (routedQ4) return deepseekQ4(input, bank[index], slots, index == 2);
            return mx::gather_mm(input, mx::matrix_transpose(bank[index]), std::nullopt, slots);
        };
        auto input = mx::reshape(hidden, {1, 1, 1, 1, width});
        auto y = project(swiglu(project(input, 0), project(input, 1)), 2);
        auto mixed = mx::sum(mx::multiply(mx::reshape(y, {1, 1, deepTop, width}), scores), -2);
        return mx::add(residual, mx::add(mixed, glu(hidden, name + "shared_experts.")));
    }

    // A discarded prompt prediction influences future tokens solely via
    // this final layer's KV state. Evaluate just those dependencies and
    // validate the two new rows before accepting another token.
    void finalCache(const mx::array& x, int layer, const std::string& base) {
        auto& state = cache[layer];
        if (quantized) qwenRoute(x, layer, base);
        else deepAttention(norm(x, base + "input_layernorm"), state, base + "self_attn.");
        require(state.keys && state.values);
        mx::eval(*state.keys, *state.values);
        for (const auto* matrix : {&*state.keys, &*state.values}) {
            require(matrix->dtype() == mx::bfloat16 && matrix->flags().row_contiguous);
            const int rows = matrix->shape(2);
            const std::size_t stride = matrix->shape(3) * 2;
            require(position < rows);
            for (int h = 0; h < matrix->shape(1); ++h) {
                finite({matrix->data<Byte>() + (h * rows + position) * stride, stride});
            }
        }
    }

    std::uint32_t greedy(const mx::array& hidden) {
        auto x = norm(hidden, "model.norm");
        auto logits = quantized ? mx::quantized_matmul(x, dense("lm_head.weight"), dense("lm_head.scales"),
                                                        dense("lm_head.biases"), true, 64, 8, "affine")
                                : linear(x, "lm_head");
        auto valid = mx::all(mx::isfinite(logits));
        auto id = mx::argmax(logits, false);
        mx::eval(valid, id);
        require(valid.item<bool>());
        const auto token = id.item<std::uint32_t>();
        require(token < std::uint32_t(vocab));
        return token;
    }

public:
    LargeStage(Byte model, int begin, int stop, int limit, int skip, bool packed)
        : quantized(model == 3), routedQ4(packed), first(begin), end(stop), capacity(limit),
          vocab(quantized ? vocabulary : 102400), layers(quantized ? layerCount : 27), skipped(skip),
          planes(largeCheckpoint(model, packed)) {
        require(first < end && end <= layers && (first == 0 || end == layers));
        if (routedQ4) require(first == 0 && end == 27 && capacity == 1024 && skipped <= 447);
        else require(capacity >= 1 && capacity <= 512);
        require(!skipped || (end == layers && skipped > 0 && skipped < capacity));
        if (end == layers) {
            dense("model.norm.weight");
            dense("lm_head.weight");
            if (quantized) {
                dense("lm_head.scales");
                dense("lm_head.biases");
            }
        }
        if (capacity > 1) planBanks();
        checkFootprint();
    }

    std::size_t requestSize() const { return first == 0 ? 4 : width * 2; }

    // Keep the checkpoint, layer range, capacity and lifetime footprint
    // guard fixed. A new sequence must have room for a full reply.
    void reset(int skip) {
        require(skip >= 0 && skip <= 447 && skip + (routedQ4 ? 512 : 64) <= capacity && (skip == 0 || end == layers));
        mx::synchronize();
        for (auto& state : cache) {
            for (auto* slot : {&state.keys, &state.values}) {
                if (!*slot) continue;
                auto& matrix = slot->value();
                matrix.eval();
                require(matrix.dtype() == mx::bfloat16 && matrix.flags().row_contiguous);
                std::memset(matrix.data<Byte>(), 0, matrix.nbytes());
                slot->reset();
            }
        }
        // Keep only IDs indexing resident checkpoint weights. The next
        // router still computes all its own scores, selections and ordering.
        for (auto& bank : recent) {
            if (bank.tensors.empty()) bank.expert.fill(0);
        }
        position = 0;
        skipped = skip;
        mx::clear_cache();
        checkFootprint();
    }

    Bytes advance(Input body) {
        require(position < capacity && (!routedQ4 || position < skipped + 512) && body.size() == requestSize());
        auto x = [&] {
            if (first) {
                finite(body);
                return bf16(body, {1, 1, width});
            }
            std::uint32_t id;
            std::memcpy(&id, body.data(), sizeof(id));
            return embedding(id);
        }();
        const bool promptOnly = position < skipped;
        for (int layer = first; layer < end; ++layer) {
            auto base = "model.layers." + std::to_string(layer) + ".";
            if (promptOnly && layer == layers - 1) {
                finalCache(x, layer, base);
                break;
            }
            x = mx::contiguous(quantized ? qwenLayer(x, layer, base) : deepLayer(x, layer, base));
            // Finish this layer before allocating the next expert batch.
            x.eval();
            require(x.dtype() == mx::bfloat16 && x.flags().row_contiguous && x.nbytes() == width * 2);
            finite({x.data<Byte>(), x.nbytes()});
            checkFootprint();
        }
        ++position;
        Bytes result(end == layers ? 5 : 1 + width * 2, ok);
        if (end == layers) {
            const std::uint32_t token = promptOnly ? UINT32_MAX : greedy(x);
            std::memcpy(result.data() + 1, &token, sizeof(token));
        } else {
            std::memcpy(result.data() + 1, x.data<Byte>(), x.nbytes());
        }
        checkFootprint();
        return result;
    }
};

void runLargeStage(int channel, bool routedQ4) {
    require(mx::metal::is_available());
    mx::set_default_device(mx::Device::gpu);
    mx::set_memory_limit(1536 * MiB);
    mx::set_cache_limit(32 * MiB);
    std::array<Byte, 4> header;
    auto reply = [&](Input body) {
        auto n = std::uint32_t(body.size());
        std::memcpy(header.data(), &n, sizeof(n));
        send(channel, header);
        send(channel, body);
    };
    auto size = [&] {
        std::uint32_t n;
        std::memcpy(&n, header.data(), sizeof(n));
        return n;
    };
    require(readExact(header) && (size() == 5 || size() == 7));
    Bytes config(size());
    require(readExact(config));
    int skip = 0;
    if (config.size() == 7) {
        skip = config[5] | (int(config[6]) << 8);
        require(skip > 0);
    }
    LargeStage stage(config[0], config[1], config[2], config[3] | (int(config[4]) << 8), skip, routedQ4);
    reply({&ok, 1});
    Bytes input(stage.requestSize());
    while (readExact(header)) {
        // A reset is shorter than either a token ID or a BF16 row.
        if (size() == 3) {
            std::array<Byte, 3> command;
            require(readExact(command) && command[0] == 0x52);
            stage.reset(command[1] | (int(command[2]) << 8));
            std::fill(input.begin(), input.end(), 0);
            reply({&ok, 1});
            continue;
        }
        require(size() == input.size() && readExact(input));
        reply(stage.advance(input));
    }
}
