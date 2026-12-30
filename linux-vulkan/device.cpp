#include "device.hpp"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "matvec_spv.hpp"

namespace ramo {
namespace {
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr size_t MiB = 1u << 20;
constexpr size_t chunkBytes = 64 * MiB;
constexpr size_t stagingBytes = 16 * MiB;
constexpr int maxRows = 102400, maxColumns = 16384;
struct DispatchShape {
    uint32_t pairs, rows, first, q4, inputPair;
};
static_assert(sizeof(DispatchShape) == 5 * sizeof(uint32_t));
// At 1.75 MiB reserved per packed expert projection a 5 GiB cache can
// hold up to 2,925 of them, in addition to smaller router buffers.
constexpr uint32_t maxChunks = 3072;
constexpr auto weightUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
enum class Placement { Weight, Staging, Input, Output };

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(VkResult result) {
    require(result == VK_SUCCESS, "Vulkan operation failed");
}

template<class T>
T info(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

struct Context {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool descriptors{};
    VkPipelineLayout pipelineLayout{};
    VkPipeline pipeline{};
    VkShaderModule shader{};
    uint32_t family{}, heap{};
    bool software = false;
    size_t granule = 0;

    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    ~Context() {
        if (device) {
            vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyShaderModule(device, shader, nullptr);
            vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            vkDestroyDescriptorPool(device, descriptors, nullptr);
            vkDestroyDescriptorSetLayout(device, layout, nullptr);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    // Only the explicit test path may select a CPU Vulkan implementation.
    // Avoid the small host-visible BAR heap on discrete AMD cards.
    bool select(VkPhysicalDevice candidate, bool testCPU) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (testCPU ? props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU
                    : props.vendorID != 0x1002 || props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            return false;
        if (props.apiVersion < VK_API_VERSION_1_1 ||
            props.limits.maxStorageBufferRange < chunkBytes ||
            props.limits.maxMemoryAllocationCount < maxChunks + 3) return false;
        if (!testCPU) {
            uint32_t n = 0;
            check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &n, nullptr));
            std::vector<VkExtensionProperties> extensions(n);
            check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &n, extensions.data()));
            if (std::none_of(extensions.begin(), extensions.end(), [](const auto& ext) {
                    return std::strcmp(ext.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
                })) return false;
        }
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, families.data());
        auto q = std::find_if(families.begin(), families.end(), [](const auto& p) {
            return p.queueCount && (p.queueFlags & VK_QUEUE_COMPUTE_BIT);
        });
        if (q == families.end()) return false;
        vkGetPhysicalDeviceMemoryProperties(candidate, &memory);
        VkDeviceSize largest = 0;
        for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
            auto h = memory.memoryHeaps[i];
            if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && h.size > largest) {
                largest = h.size;
                heap = i;
            }
        }
        if (!largest) return false;
        family = uint32_t(q - families.begin());
        software = testCPU;
        physical = candidate;
        return true;
    }

    // Reserve room for display and other applications even on an idle card.
    // Recheck headroom as the cache grows. Never grow the session's initial cap.
    size_t available(size_t resident = 0) const {
        auto total = memory.memoryHeaps[heap].size;
        if (software) return std::min<VkDeviceSize>(768 * MiB, total / 2);
        auto limits = info<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
        auto props = info<VkPhysicalDeviceMemoryProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2);
        props.pNext = &limits;
        vkGetPhysicalDeviceMemoryProperties2(physical, &props);
        // The driver includes this session's buffers. Subtract them when
        // reporting the total cache ceiling, but not during allocation.
        auto used = limits.heapUsage[heap];
        used -= std::min<VkDeviceSize>(resident, used);
        auto limit = std::min(limits.heapBudget[heap], total);
        auto spare = std::max<VkDeviceSize>(768 * MiB, total / 8);
        return limit > used && limit - used > spare ? size_t(limit - used - spare) : 0;
    }

    void open(bool allowSoftware) {
        auto app = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        app.pApplicationName = "Ramo";
        app.apiVersion = VK_API_VERSION_1_1;
        auto create = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        create.pApplicationInfo = &app;
        check(vkCreateInstance(&create, nullptr, &instance));
        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance, &n, nullptr));
        std::vector<VkPhysicalDevice> candidates(n);
        check(vkEnumeratePhysicalDevices(instance, &n, candidates.data()));
        for (auto pd : candidates) if (select(pd, false)) break;
        if (!physical && allowSoftware) {
            for (auto pd : candidates) if (select(pd, true)) break;
        }
        require(physical != VK_NULL_HANDLE, "No supported dedicated AMD Vulkan device");
        float priority = 1;
        auto qi = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        auto di = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        const char* extension = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
        if (!software) {
            di.enabledExtensionCount = 1;
            di.ppEnabledExtensionNames = &extension;
        }
        check(vkCreateDevice(physical, &di, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);
        auto pi = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pi, nullptr, &pool));
        auto ci = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ci.commandPool = pool;
        ci.commandBufferCount = 1;
        ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        check(vkAllocateCommandBuffers(device, &ci, &cmd));
        auto fi = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        check(vkCreateFence(device, &fi, nullptr, &fence));

        // Probe with the same usage as the weight blocks. Count at least a
        // 64 KiB page per allocation even if the driver binds more finely.
        auto block = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        block.size = chunkBytes;
        block.usage = weightUsage;
        block.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer probe{};
        check(vkCreateBuffer(device, &block, nullptr, &probe));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, probe, &req);
        vkDestroyBuffer(device, probe, nullptr);
        granule = std::max<size_t>(64 * 1024, req.alignment);
        // BF16 matrices are multiples of 256 KiB. A packed projection
        // rounds to 1.75 MiB for all three permitted granularities.
        require((256 * 1024) % granule == 0, "Unsupported device allocation alignment");
    }

    void buildPipeline() {
        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto li = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        li.bindingCount = 3;
        li.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &li, nullptr, &layout));
        VkDescriptorPoolSize slots{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * maxChunks};
        auto dpi = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpi.maxSets = maxChunks;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &slots;
        check(vkCreateDescriptorPool(device, &dpi, nullptr, &descriptors));
        VkPushConstantRange shape{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DispatchShape)};
        auto pl = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &shape;
        check(vkCreatePipelineLayout(device, &pl, nullptr, &pipelineLayout));

        auto subgroup = info<VkPhysicalDeviceSubgroupProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
        auto props = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        props.pNext = &subgroup;
        vkGetPhysicalDeviceProperties2(physical, &props);
        bool wave = subgroup.subgroupSize == 64 &&
                    (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                    (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
        auto module = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        module.codeSize = wave ? sizeof(ramoWave64) : sizeof(ramoPortable);
        module.pCode = wave ? ramoWave64 : ramoPortable;
        check(vkCreateShaderModule(device, &module, nullptr, &shader));
        auto cp = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        cp.layout = pipelineLayout;
        cp.stage = info<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = shader;
        cp.stage.pName = "main";
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline));
    }

    void begin() const {
        check(vkResetCommandBuffer(cmd, 0));
        auto bi = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &bi));
    }

    void complete(VkPipelineStageFlags src, VkAccessFlags writes,
                  VkPipelineStageFlags dst, VkAccessFlags reads) const {
        auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        barrier.srcAccessMask = writes;
        barrier.dstAccessMask = reads;
        vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(cmd));
        check(vkResetFences(device, 1, &fence));
        auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &submit, fence));
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }
};

struct Buffer {
    Context& context;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDescriptorSet set{};
    size_t bytes{}, reserved{};
    void* mapped{};

    explicit Buffer(Context& ctx) : context(ctx) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    ~Buffer() {
        auto d = context.device;
        if (!d) return;
        if (set) vkFreeDescriptorSets(d, context.descriptors, 1, &set);
        if (mapped) vkUnmapMemory(d, memory);
        vkDestroyBuffer(d, buffer, nullptr);
        vkFreeMemory(d, memory, nullptr);
    }

    uint32_t memoryType(uint32_t bits, Placement placement) const {
        const bool host = placement != Placement::Weight;
        constexpr auto visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const VkMemoryPropertyFlags flags = host ? visible | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : local;
        auto& m = context.memory;
        uint32_t best = UINT32_MAX;
        int priority = -1;
        for (uint32_t i = 0; i < m.memoryTypeCount; ++i) {
            auto type = m.memoryTypes[i];
            if (!(bits & (1u << i)) || (type.propertyFlags & flags) != flags) continue;
            if (!host && type.heapIndex != context.heap) continue;
            // The input is tiny but every row reads it. Prefer host-visible
            // VRAM for it, cached host memory for output and ordinary host
            // memory for the staging buffer. Never map weight allocations.
            bool onDevice = type.propertyFlags & local;
            bool cached = type.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            int score = !onDevice;
            if (!host) score = !(type.propertyFlags & visible);
            if (placement == Placement::Input) score = onDevice;
            if (placement == Placement::Output && cached) score += 2;
            if (score > priority) {
                best = i;
                priority = score;
            }
        }
        require(best != UINT32_MAX, "Required Vulkan buffer memory type unavailable");
        return best;
    }

    void create(size_t length, VkBufferUsageFlags usage, Placement placement, size_t limit = SIZE_MAX) {
        const bool host = placement != Placement::Weight;
        bytes = length;
        auto b = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        b.size = bytes;
        b.usage = usage;
        b.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        const auto d = context.device;
        check(vkCreateBuffer(d, &b, nullptr, &buffer));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(d, buffer, &req);
        reserved = req.size;
        if (!host) {
            require(req.alignment <= context.granule && reserved <= chunkBytes, "Unsupported weight alignment");
            reserved = (reserved + context.granule - 1) / context.granule * context.granule;
        }
        require(reserved <= limit, "GPU allocation exceeds cache budget");
        auto a = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        a.memoryTypeIndex = memoryType(req.memoryTypeBits, placement);
        a.allocationSize = reserved;
        check(vkAllocateMemory(d, &a, nullptr, &memory));
        check(vkBindBufferMemory(d, buffer, memory, 0));
        if (host) check(vkMapMemory(d, memory, 0, bytes, 0, &mapped));
    }

    void bind(const Buffer& input, const Buffer& output) {
        auto allocate = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        allocate.descriptorPool = context.descriptors;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &context.layout;
        check(vkAllocateDescriptorSets(context.device, &allocate, &set));
        VkDescriptorBufferInfo buffers[3] = {
            {buffer, 0, bytes}, {input.buffer, 0, input.bytes}, {output.buffer, 0, output.bytes}
        };
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            auto& w = writes[i];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.dstBinding = i;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(context.device, 3, writes, 0, nullptr);
    }
};

struct Matrix {
    size_t length = 0;
    size_t allocated = 0;
    bool packed = false;
    std::vector<std::unique_ptr<Buffer>> chunks;
};

class Vulkan final : public Device {
    Context context;
    Buffer staging{context}, input{context}, output{context};
    std::unordered_map<int, Matrix> matrices;
    size_t capacity = 0, used = 0, chunks = 0;

    // Transfer only a cache miss. The source can be released at method exit.
    // Submission makes coherent host writes visible to the transfer queue.
    void transfer(Buffer& target, const uint16_t* data) {
        for (size_t offset = 0; offset < target.bytes; offset += stagingBytes) {
            size_t bytes = std::min(stagingBytes, target.bytes - offset);
            std::memcpy(staging.mapped, data + offset / 2, bytes);
            context.begin();
            VkBufferCopy region{0, offset, bytes};
            vkCmdCopyBuffer(context.cmd, staging.buffer, target.buffer, 1, &region);
            context.complete(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
    }

public:
    explicit Vulkan(bool allowSoftware) {
        context.open(allowSoftware);
        context.buildPipeline();
        staging.create(stagingBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Placement::Staging);
        input.create(maxColumns * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Placement::Input);
        output.create(maxRows * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Placement::Output);
        capacity = std::min<size_t>(5 * 1024 * MiB, context.available());
        capacity -= capacity % context.granule;
        require(capacity >= (context.software ? 512 : 1024) * MiB, "Insufficient device memory");
    }

    std::string name() const override {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(context.physical, &props);
        return props.deviceName;
    }

    size_t budget() const override {
        size_t limit = std::min(capacity, context.available(used));
        return limit - limit % context.granule;
    }

    void drop(int slot) override {
        auto it = matrices.find(slot);
        if (it == matrices.end()) return;
        chunks -= it->second.chunks.size();
        used -= it->second.allocated;
        matrices.erase(it);
    }

    void clearActivations() override {
        // Every transfer and dispatch waits for its fence. Both mappings are
        // host coherent. The staging buffer only ever holds model weights.
        std::memset(input.mapped, 0, input.bytes);
        std::memset(output.mapped, 0, output.bytes);
    }

    void upload(int slot, const uint16_t* bf16, size_t count) override {
        uploadStorage(slot, bf16, count, false);
    }

    bool supportsQ4() const override { return true; }
    void uploadQ4(int slot, const uint16_t* packed, size_t words) override {
        // Never split a 20-byte block across two descriptor ranges.
        require(words % 10 == 0 && words <= chunkBytes/2, "Invalid packed weight size");
        uploadStorage(slot, packed, words, true);
    }

    void uploadStorage(int slot, const uint16_t* data, size_t count, bool packed) {
        require(slot >= 0 && data && count && !(count % 2) && count <= capacity / 2, "Invalid weight buffer");
        // All previous dispatches and transfers have completed. Expert
        // projections have identical storage lengths even when transposed.
        // Overwrite their whole buffer, keeping its allocation and binding.
        auto it = matrices.find(slot);
        if (it != matrices.end() && it->second.length == count * 2 &&
            it->second.packed == packed && it->second.chunks.size() == 1 && used <= budget()) {
            transfer(*it->second.chunks.front(), data);
            return;
        }
        drop(slot);
        Matrix matrix;
        matrix.length = count * 2;
        matrix.packed = packed;
        require(matrix.length <= capacity - used, "Weight cache full");
        // The language model head is 400 MiB. Keep allocations and descriptor
        // ranges below even the minimum Vulkan 1.1 storage buffer range.
        for (size_t offset = 0; offset < matrix.length; offset += chunkBytes) {
            require(chunks + matrix.chunks.size() < maxChunks, "Too many Vulkan weight buffers");
            auto part = std::make_unique<Buffer>(context);
            const size_t limit = std::min(capacity - used - matrix.allocated, context.available());
            part->create(std::min(chunkBytes, matrix.length - offset), weightUsage, Placement::Weight, limit);
            part->bind(input, output);
            transfer(*part, data + offset / 2);
            matrix.allocated += part->reserved;
            matrix.chunks.emplace_back(std::move(part));
        }
        const auto& active = matrices.emplace(slot, std::move(matrix)).first->second;
        used += active.allocated;
        chunks += active.chunks.size();
    }

private:
    const Matrix& matrixFor(int slot, int rows, int cols) const {
        const auto it = matrices.find(slot);
        require(it != matrices.end(), "Invalid weight slot");
        const auto& matrix = it->second;
        require(!matrix.packed || cols % 32 == 0, "Incomplete packed row");
        const size_t rowBytes = matrix.packed ? size_t(cols / 32) * 20 : size_t(cols) * 2;
        require(matrix.length == rows * rowBytes &&
                (matrix.length <= chunkBytes || chunkBytes % rowBytes == 0), "Invalid weight slot or shape");
        return matrix;
    }

    void beginProducts(const Vec& x) {
        require(std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }),
                "Invalid input activation");
        std::memcpy(input.mapped, x.data(), x.size() * sizeof(float));
        context.begin();
        vkCmdBindPipeline(context.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, context.pipeline);
    }

    void recordProduct(const Matrix& matrix, int rows, int cols, uint32_t first, uint32_t inputPair) {
        const size_t rowBytes = matrix.length / rows;
        auto cmd = context.cmd;
        auto layout = context.pipelineLayout;
        for (const auto& part : matrix.chunks) {
            uint32_t count = uint32_t(part->bytes / rowBytes);
            DispatchShape shape{uint32_t(cols / 2), count, first, uint32_t(matrix.packed), inputPair};
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shape), &shape);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &part->set, 0, nullptr);
            vkCmdDispatch(cmd, std::min(count, 4096u), (count + 4095) / 4096, 1);
            first += count;
        }
    }

    Vec finishProducts(int rows) {
        context.complete(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        Vec result(rows);
        std::memcpy(result.data(), output.mapped, result.size() * sizeof(float));
        require(std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }),
                "Invalid output activation");
        return result;
    }

public:
    Vec matvec(int slot, int rows, int cols, const Vec& x) override {
        require(rows > 0 && rows <= maxRows && cols > 0 && cols <= maxColumns &&
                cols % 2 == 0 && x.size() == size_t(cols), "Unsupported matrix dimensions");
        const Matrix& matrix = matrixFor(slot, rows, cols);
        beginProducts(x);
        recordProduct(matrix, rows, cols, 0, 0);
        return finishProducts(rows);
    }

    bool supportsGroupedQ4() const override { return true; }

    Vec projectQ4(RoutedPass pass, std::span<const int> slots, const Vec& x) override {
        require(pass == RoutedPass::GateUp || pass == RoutedPass::Down, "Invalid expert pass");
        const auto [count, rows, cols, inputs] = routedShape(pass);
        std::array<const Matrix*, 12> group{};
        require(slots.size() == size_t(count) && slots.size() <= group.size() &&
                x.size() == size_t(inputs) && inputs <= maxColumns && rows * count <= maxRows,
                "Invalid expert group dimensions");
        // Resolve every slot before touching the mapped input or command buffer.
        for (int i = 0; i < count; ++i) {
            group[i] = &matrixFor(slots[i], rows, cols);
            require(group[i]->packed, "Expected packed expert matrix");
        }
        beginProducts(x);
        for (int i = 0; i < count; ++i) {
            // All writes are disjoint. The existing fence covers this entire group.
            uint32_t inputPair = pass == RoutedPass::Down ? uint32_t(i * cols / 2) : 0;
            recordProduct(*group[i], rows, cols, uint32_t(i * rows), inputPair);
        }
        return finishProducts(rows * count);
    }
};
} // namespace

std::unique_ptr<Device> openDevice(bool allowSoftware) {
    return std::make_unique<Vulkan>(allowSoftware);
}
} // namespace ramo
