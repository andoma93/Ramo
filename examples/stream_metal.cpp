// Optional benchmark-only MLX 0.33.0 extension. No model data leaves the process.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>
#include <mlx/version.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace mx = mlx::core;
namespace nb = nanobind;

namespace {
using Times = std::pair<int64_t, int64_t>;

struct Sample {
    std::mutex lock;
    std::condition_variable done;
    Times times{};
    bool ready = false;

    void finish(Times value = {}) {
        std::lock_guard guard(lock);
        times = value;
        ready = true;
        done.notify_one();
    }

    Times read() {
        std::unique_lock guard(lock);
        if (!done.wait_for(guard, std::chrono::seconds(2), [&] { return ready; }))
            throw std::runtime_error("Metal command buffer callback timed out.");
        return times;
    }
};

// A dependency on the observed array places the marker on its producer stream.
// Record only the current command buffer. MLX alone decides when to commit it.
class Marker final : public mx::UnaryPrimitive {
    std::shared_ptr<Sample> sample;
public:
    Marker(mx::Stream s, std::shared_ptr<Sample> state)
        : UnaryPrimitive(s), sample(std::move(state)) {}

    const char* name() const override { return "RamoStreamMarker"; }

    void eval_cpu(const std::vector<mx::array>& inputs, mx::array& out) override {
        out.copy_shared_buffer(inputs.front());
        sample->finish();
    }

    void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
        out.copy_shared_buffer(inputs.front());
        auto* buffer = mx::metal::get_command_encoder(stream()).get_command_buffer();
        if (!buffer || buffer->status() >= MTL::CommandBufferStatusCommitted) {
            sample->finish();
            return;
        }
        // Never capture the primitive, arrays, buffer or any Python object.
        auto state = sample;
        buffer->addCompletedHandler(^(MTL::CommandBuffer* completed) {
            if (completed->status() != MTL::CommandBufferStatusCompleted) {
                state->finish();
                return;
            }
            const double a = completed->GPUStartTime(), b = completed->GPUEndTime();
            if (!(a > 0 && b > a && b < 9e9)) {
                state->finish();
                return;
            }
            state->finish({std::llround(a * 1e9), std::llround(b * 1e9)});
        });
    }
};

Times observe(mx::array x) {
    if (x.status() != mx::array::unscheduled || !x.has_primitive()
            || x.primitive().stream().device != mx::Device::gpu) {
        x.eval();
        return {};
    }
    auto state = std::make_shared<Sample>();
    auto marker = std::make_shared<Marker>(x.primitive().stream(), state);
    mx::array(x.shape(), x.dtype(), marker, {x}).eval();
    return state->read();
}
}  // namespace

NB_MODULE(ramo_stream_metal, module) {
    if (std::string_view(mx::version()) != "0.33.0")
        throw std::runtime_error("Use MLX 0.33.0 for Metal timing.");
    module.def("observe", &observe, nb::call_guard<nb::gil_scoped_release>());
}
