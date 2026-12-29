// Private protocol for a local, verified Qwen checkpoint. Included inside
// main.cpp's anonymous namespace to share exactly the same Metal operations.
constexpr int layerCount = 48, vocabulary = 151936;
constexpr std::size_t MiB = 1 << 20;
using Arrays = std::vector<mx::array>;
using Tokens = std::vector<std::uint32_t>;

void sampleFootprint(std::uint64_t& peak) {
    // A vanished supervisor cannot ask for another result. Drop this job
    // even if the agent itself was killed before it could cancel the child.
    pollfd input{STDIN_FILENO, POLLIN, 0};
    int status;
    do { status = poll(&input, 1, 0); } while (status < 0 && errno == EINTR);
    require(status >= 0 && !(input.revents & (POLLERR | POLLHUP | POLLNVAL)));
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    require(task_info(mach_task_self(), TASK_VM_INFO,
                      reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS);
    require(count >= TASK_VM_INFO_REV1_COUNT && info.phys_footprint > 0);
    peak = std::max<std::uint64_t>(peak, info.phys_footprint);
    require(peak <= 4096 * MiB);
}

mx::array allocate(const Plane& plane, int slots = 0) {
    mx::Shape shape(plane.shape.begin(), plane.shape.end());
    auto bytes = plane.bytes;
    if (slots) {
        require(shape.front() == qwen.experts);
        shape.front() = slots;
        bytes = bytes / qwen.experts * slots;
    }
    mx::array a(mx::allocator::malloc(bytes), shape, plane.packed ? mx::uint32 : mx::bfloat16);
    require(a.nbytes() == bytes && (slots || plane.read(a.data<Byte>())));
    return a;
}

// The LRU maps a (layer, expert) to one physical row in each of nine
// quantized planes. A layer can need at most 128 distinct rows at a time.
class StreamedBank {
    static constexpr int slots = 2048 * MiB / (qwen.bankBytes() / qwen.experts);
    static_assert(slots >= qwen.experts);
    struct Slot { int row, key; };
    std::list<Slot> recent;
    std::array<std::list<Slot>::iterator, layerCount * qwen.experts> index;
    Arrays bank;
    std::array<Byte*, 9> data{};
    struct Copy {
        const Plane* planes;
        const std::array<Byte*, 9>* data;
        int source, slot;
        bool done = false;
    };

    static void copy(void* ptr, std::size_t i) {
        auto& job = static_cast<Copy*>(ptr)[i];
        for (int p = 0; p < 9; ++p) {
            const auto& plane = job.planes[p];
            auto* target = (*job.data)[p] + job.slot * (plane.bytes / qwen.experts);
            if (!plane.read(target, job.source, qwen.experts)) return;
        }
        job.done = true;
    }

public:
    void initialize(const Plane* planes) {
        index.fill(recent.end());
        for (int row = 0; row < slots; ++row) recent.push_back({row, -1});
        for (int p = 0; p < 9; ++p) {
            bank.push_back(allocate(planes[p], slots));
            data[p] = bank.back().data<Byte>();
        }
    }

    mx::array apply(int layer, const Plane* planes, const mx::array& input,
                    const mx::array& routes, const mx::array& scores) {
        // Every current route depends on the preceding layer's output.
        // Wait for all lanes before overwriting any of its input buffers.
        auto ids = mx::contiguous(routes);
        ids.eval();
        require(ids.dtype() == mx::uint32 && ids.flags().row_contiguous);
        Tokens mapped(ids.size());
        std::vector<Copy> misses;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int expert = int(ids.data<std::uint32_t>()[i]);
            require(expert >= 0 && expert < qwen.experts);
            const int key = layer * qwen.experts + expert;
            auto& current = index[key];
            if (current == recent.end()) {
                current = std::prev(recent.end());
                if (current->key >= 0) index[current->key] = recent.end();
                current->key = key;
                misses.push_back({planes, &data, expert, current->row});
            }
            mapped[i] = current->row;
            recent.splice(recent.begin(), recent, current);
        }
        if (misses.size() == 1) copy(misses.data(), 0);
        else if (!misses.empty()) {
            dispatch_apply_f(misses.size(), DISPATCH_APPLY_AUTO, misses.data(), copy);
        }
        for (auto& miss : misses) require(miss.done);
        auto rows = mx::array(mapped.data(), ids.shape(), mx::uint32);
        return Provider::apply(bank, qwen, input, rows, scores);
    }
};

struct Sequence {
    Tokens prompt, output;
    std::array<KVCache, layerCount> cache;
    int position = 0;
};

class WholeQwen {
    std::array<Arrays, layerCount> layers;
    std::array<std::vector<Plane>, layerCount> experts;
    Arrays embed, head;
    const bool alignPrefix = prefill::needsAlignment();
    StreamedBank bank;
    std::uint64_t peak = 0;

    static mx::array embedTokens(const Arrays& weights, const Tokens& ids) {
        auto rows = mx::array(ids.data(), {1, int(ids.size())}, mx::uint32);
        auto select = [&](int i) { return mx::take(weights[i], rows, 0); };
        return mx::dequantize(select(0), select(1), select(2), 64, 4);
    }

    // Prefixes are independent. During decode, concatenate only the stateless
    // expert work. Keep normalization, attention, KV and sampling per lane.
    void advance(std::span<Sequence> lanes, bool prefix) {
        const int n = int(lanes.size());
        Arrays states;
        for (auto& seq : lanes) {
            auto& prompt = seq.prompt;
            if (prefix) states.push_back(embedTokens(embed, Tokens(prompt.begin(), prompt.end() - 1)));
            else states.push_back(embedTokens(embed, {seq.output.empty() ? prompt.back() : seq.output.back()}));
        }
        const int rows = states.front().shape(1);
        for (int layer = 0; layer < layerCount; ++layer) {
            Arrays residuals, inputs, routes, scores;
            for (int i = 0; i < n; ++i) {
                auto& seq = lanes[i];
                auto r = Provider::route(layers[layer], 0, seq.cache[layer], states[i], seq.position,
                                         prefix && alignPrefix);
                residuals.push_back(r.residual);
                inputs.push_back(r.hidden);
                routes.push_back(r.indices);
                scores.push_back(r.scores);
            }
            // The final prefix layer only contributes KV state.
            if (prefix && layer == layerCount - 1) {
                auto& cache = lanes.front().cache[layer];
                mx::eval(*cache.keys, *cache.values);
                break;
            }
            auto join = [n](const Arrays& a) { return n == 1 ? a[0] : mx::concatenate(a, 1); };
            auto values = bank.apply(layer, experts[layer].data(), join(inputs), join(routes), join(scores));
            for (int i = 0; i < n; ++i) {
                auto y = n == 1 ? values : mx::slice(values, {0, i, 0}, {1, i + 1, qwen.width});
                states[i] = mx::add(residuals[i], y);
            }
        }
        Arrays tokens;
        for (int i = 0; i < n; ++i) {
            lanes[i].position += rows;
            if (prefix) continue;
            auto x = mx::fast::rms_norm(states[i], head[0], 1e-6f);
            auto logits = mx::quantized_matmul(x, head[1], head[2], head[3], true, 64, 4, "affine");
            tokens.push_back(mx::argmax(mx::subtract(logits, mx::logsumexp(logits, true)), false));
        }
        if (!prefix) {
            mx::eval(tokens);
            for (int i = 0; i < n; ++i) lanes[i].output.push_back(tokens[i].item<std::uint32_t>());
        }
        sampleFootprint(peak);
    }

public:
    WholeQwen() {
        auto tensors = checkpointPlanes();
        auto get = [&](const std::string& name, const std::vector<int>& shape, bool packed = false) {
            auto plane = tensors.at(name);
            require(plane.packed == packed && plane.shape == shape);
            return plane;
        };
        auto projection = [&](Arrays& dense, const std::string& name, int in, int out,
                              std::vector<Plane>* streamed = nullptr) {
            const char* suffixes[] = {".weight", ".scales", ".biases"};
            for (int i = 0; i < 3; ++i) {
                std::vector<int> shape{out, in / (i == 0 ? 8 : 64)};
                if (streamed) shape.insert(shape.begin(), qwen.experts);
                auto plane = get(name + suffixes[i], shape, i == 0);
                if (streamed) streamed->push_back(plane);
                else dense.push_back(allocate(plane));
            }
        };
        projection(embed, "model.embed_tokens", qwen.width, vocabulary);
        head.push_back(allocate(get("model.norm.weight", {qwen.width})));
        projection(head, "lm_head", qwen.width, vocabulary);
        for (int i = 0; i < layerCount; ++i) {
            auto base = "model.layers." + std::to_string(i) + ".";
            auto& layer = layers[i];
            auto norm = [&](const char* name, int width) {
                layer.push_back(allocate(get(base + name + ".weight", {width})));
            };
            norm("input_layernorm", qwen.width);
            norm("post_attention_layernorm", qwen.width);
            norm("self_attn.q_norm", headDim);
            norm("self_attn.k_norm", headDim);
            projection(layer, base + "self_attn.q_proj", qwen.width, queryWidth);
            projection(layer, base + "self_attn.k_proj", qwen.width, kvWidth);
            projection(layer, base + "self_attn.v_proj", qwen.width, kvWidth);
            projection(layer, base + "self_attn.o_proj", queryWidth, qwen.width);
            projection(layer, base + "mlp.gate", qwen.width, qwen.experts);
            base += "mlp.switch_mlp.";
            projection(layer, base + "gate_proj", qwen.width, qwen.inner, &experts[i]);
            projection(layer, base + "up_proj", qwen.width, qwen.inner, &experts[i]);
            projection(layer, base + "down_proj", qwen.inner, qwen.width, &experts[i]);
            require(layer.size() == expertBank && experts[i].size() == 9);
        }
        bank.initialize(experts.front().data());
        sampleFootprint(peak);
    }

    Bytes group(Input body) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        require(body.size() >= 2 && body[0] >= 1 && body[0] <= 4 && body[1] >= 1 && body[1] <= 32);
        std::vector<Sequence> lanes(body[0]);
        const int steps = body[1];
        body = body.subspan(2);
        for (auto& seq : lanes) {
            require(!body.empty() && body[0] >= 1 && body[0] <= 64);
            const std::size_t length = body.front();
            require(body.size() >= 1 + length * 4);
            seq.prompt.resize(length);
            std::memcpy(seq.prompt.data(), body.data() + 1, length * 4);
            for (auto id : seq.prompt) require(id < vocabulary);
            body = body.subspan(1 + length * 4);
        }
        require(body.empty());
        for (auto& seq : lanes) {
            if (seq.prompt.size() > 1) advance({&seq, 1}, true);
        }
        advance(lanes, false);
        std::uint64_t first = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        for (int step = 1; step < steps; ++step) advance(lanes, false);

        std::uint64_t kv = 0;
        for (auto& seq : lanes) kv += seq.position * layerCount * kvWidth * 2 * 2;
        Bytes result{ok};
        auto append = [&](const void* item, std::size_t bytes) {
            const auto* begin = static_cast<const Byte*>(item);
            result.insert(result.end(), begin, begin + bytes);
        };
        append(&kv, 8);
        append(&peak, 8);
        append(&first, 8);
        for (auto& seq : lanes) append(seq.output.data(), steps * 4);
        return result;
    }
};

void runWhole(int channel) {
    require(mx::metal::is_available());
    mx::set_default_device(mx::Device::gpu);
    mx::set_memory_limit(3584 * MiB);
    mx::set_cache_limit(32 * MiB);
    WholeQwen worker;
    send(channel, {&ok, 1});
    std::array<Byte, 4> header;
    for (int group = 0; readExact(header); ++group) {
        require(group < 3);
        std::uint32_t count;
        std::memcpy(&count, header.data(), 4);
        require(count >= 7 && count <= 2 + 4 * (1 + 64 * 4));
        Bytes request(count);
        require(readExact(request));
        auto reply = worker.group(request);
        count = std::uint32_t(reply.size());
        std::memcpy(header.data(), &count, 4);
        send(channel, header);
        send(channel, reply);
    }
}
