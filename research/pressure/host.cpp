// E09 host: device gate, one trial per stdin line, exact CPU oracle, CSV. The ptx side always
// runs on the compute-only family's queue through VK_NV_cuda_kernel_launch (E07 route
// "compute"); the gfx side on graphics-family queue 0. Run from this directory.
//
//   ./host
//   stdin:  block arm seed width blocks gfx_rounds ptx_rounds path shared
//
// elapsed_ns ends when both sides' timed work is waited on; ready_ns also includes the gfx
// readback that the transition and deferred paths submit after that.
//
// Exit status: 0 end of input, 2 setup/API/timeout failure, 3 output mismatch,
// 64 bad usage or input.
#include "common.hpp"
#include "oracle.hpp"

#include <cuda.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + ": VkResult " + std::to_string(result));
}

namespace {

constexpr uint64_t kFenceTimeoutNs = 2'000'000'000;
constexpr int kGfx = 0, kPtx = 1;
constexpr const char* kSideName[2] = {"gfx", "ptx"};
// Distinct per-side seeds expose cross-wired outputs; CSV keeps the input seed.
constexpr uint32_t kSeedXor[2] = {0x80000000u, 0};
constexpr uint32_t kWrongSeedXor = 0x40000000u;
constexpr uint32_t kMaxWidth = 256;
constexpr uint32_t kMaxBlocks = 1024;
constexpr uint32_t kBlockThreads = 256;
constexpr uint32_t kEmittedWords = 256;  // per active side

struct Arm {
    const char* name;
    int count;    // sides submitted
    int side[2];  // submission order
    bool dual;    // submit both before waiting
};
constexpr Arm kArms[] = {
    {"gfx", 1, {kGfx, kGfx}, false},    {"ptx", 1, {kPtx, kPtx}, false},
    {"gp", 2, {kGfx, kPtx}, false},     {"pg", 2, {kPtx, kGfx}, false},
    {"dual_gp", 2, {kGfx, kPtx}, true}, {"dual_pg", 2, {kPtx, kGfx}, true},
};

constexpr const char* kPathName[] = {"inline", "transition", "deferred"};  // Path order

struct Side {
    uint32_t family = UINT32_MAX;
    VkQueue queue = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t* words = nullptr;  // mapped; touched only while no work is in flight
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<uint32_t> actual;  // copy of words, checked and emitted
};

struct Host {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    Side side[2];
    // gfx copy and host barrier of the transition and deferred paths, on the gfx queue. It
    // has its own fence so that no reset falls inside the timed interval.
    VkCommandBuffer readback = VK_NULL_HANDLE;
    VkFence readback_fence = VK_NULL_HANDLE;
};

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("gate failed: ") + what);
}

void cuda_check(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS)
        throw std::runtime_error(std::string(what) + ": CUresult " + std::to_string(result));
}

CUuuid visible_cuda_uuid(CUdevice& device) {
    cuda_check(cuInit(0), "cuInit");
    int count = 0;
    cuda_check(cuDeviceGetCount(&count), "cuDeviceGetCount");
    require(count == 1, "exactly one CUDA-visible device");
    cuda_check(cuDeviceGet(&device, 0), "cuDeviceGet");
    CUuuid uuid;
    cuda_check(cuDeviceGetUuid(&uuid, device), "cuDeviceGetUuid");
    return uuid;
}

VkPhysicalDevice match_uuid(VkInstance instance, const CUuuid& uuid) {
    static_assert(sizeof(uuid.bytes) == VK_UUID_SIZE);
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices");

    VkPhysicalDevice match = VK_NULL_HANDLE;
    int matches = 0;
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties base;
        vkGetPhysicalDeviceProperties(device, &base);
        if (base.apiVersion < VK_API_VERSION_1_1) continue;  // no properties2
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(device, &props);
        if (std::memcmp(id.deviceUUID, uuid.bytes, VK_UUID_SIZE) == 0) {
            match = device;
            ++matches;
        }
    }
    require(matches == 1, "exactly one Vulkan device with the CUDA device UUID");
    return match;
}

void require_extension(VkPhysicalDevice physical) {
    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
          "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()),
          "vkEnumerateDeviceExtensionProperties");
    for (const auto& e : extensions) {
        if (std::strcmp(e.extensionName, VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME) != 0) continue;
        std::fprintf(stderr, "host: ext_revision=%u header_revision=%u\n", e.specVersion,
                     unsigned(VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION));
        // The provisional ABI may change between revisions.
        require(e.specVersion == VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION,
                "VK_NV_cuda_kernel_launch revision equals header revision");
        return;
    }
    require(false, "VK_NV_cuda_kernel_launch enumerated");
}

void create_device(Host& h) {
    CUdevice cuda_device = 0;
    const CUuuid uuid = visible_cuda_uuid(cuda_device);

    uint32_t loader = 0;
    check(vkEnumerateInstanceVersion(&loader), "vkEnumerateInstanceVersion");
    require(loader >= VK_API_VERSION_1_2, "Vulkan 1.2 instance");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    check(vkCreateInstance(&ici, nullptr, &h.instance), "vkCreateInstance");

    h.physical = match_uuid(h.instance, uuid);
    std::fprintf(stderr, "host: uuid_match=1\n");

    VkPhysicalDeviceProperties base;
    vkGetPhysicalDeviceProperties(h.physical, &base);
    std::fprintf(stderr, "host: device=\"%s\" api=%u.%u.%u driver=%u loader=%u.%u.%u\n",
                 base.deviceName, VK_API_VERSION_MAJOR(base.apiVersion),
                 VK_API_VERSION_MINOR(base.apiVersion), VK_API_VERSION_PATCH(base.apiVersion),
                 base.driverVersion, VK_API_VERSION_MAJOR(loader), VK_API_VERSION_MINOR(loader),
                 VK_API_VERSION_PATCH(loader));
    require(base.apiVersion >= VK_API_VERSION_1_2, "Vulkan 1.2 device");
    require_extension(h.physical);

    VkPhysicalDeviceCudaKernelLaunchPropertiesNV cuda_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_PROPERTIES_NV};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &cuda_props};
    vkGetPhysicalDeviceProperties2(h.physical, &props);
    // The hardware gate uses CUDA's compute capability. The Vulkan property is
    // not defined to equal it, so it is recorded only.
    int cc_major = 0, cc_minor = 0;
    cuda_check(cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                    cuda_device),
               "cuDeviceGetAttribute");
    cuda_check(cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                    cuda_device),
               "cuDeviceGetAttribute");
    std::fprintf(stderr, "host: cuda_cc=%d.%d vk_compute_code=%u.%u\n", cc_major, cc_minor,
                 cuda_props.computeCapabilityMajor, cuda_props.computeCapabilityMinor);
    require(cc_major == 8 && cc_minor == 0, "CUDA compute capability 8.0");

    VkPhysicalDeviceCudaKernelLaunchFeaturesNV cuda_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                         &cuda_features};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
    vkGetPhysicalDeviceFeatures2(h.physical, &features);
    std::fprintf(stderr,
                 "host: features cudaKernelLaunch=%u bufferDeviceAddress=%u "
                 "fragmentStoresAndAtomics=%u\n",
                 cuda_features.cudaKernelLaunchFeatures, v12.bufferDeviceAddress,
                 features.features.fragmentStoresAndAtomics);
    require(cuda_features.cudaKernelLaunchFeatures, "cudaKernelLaunchFeatures");
    require(v12.bufferDeviceAddress, "bufferDeviceAddress");
    require(features.features.fragmentStoresAndAtomics, "fragmentStoresAndAtomics");

    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(h.physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(h.physical, &count, families.data());
    uint32_t graphics_family = UINT32_MAX, compute_family = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags flags = families[i].queueFlags;
        std::fprintf(stderr, "host: queue_family index=%u flags=0x%x count=%u\n", i, flags,
                     families[i].queueCount);
        const bool graphics = flags & VK_QUEUE_GRAPHICS_BIT;
        if (graphics && graphics_family == UINT32_MAX) graphics_family = i;
        if (!graphics && (flags & VK_QUEUE_COMPUTE_BIT) && compute_family == UINT32_MAX)
            compute_family = i;
    }
    require(graphics_family != UINT32_MAX, "graphics queue family");
    require(compute_family != UINT32_MAX, "compute-only queue family");
    require(graphics_family != compute_family, "distinct queue families");
    require(families[graphics_family].queueFlags & VK_QUEUE_COMPUTE_BIT,
            "graphics queue family computes");
    require(families[graphics_family].queueCount >= 2, "two graphics-family queues");
    h.side[kGfx].family = graphics_family;
    h.side[kPtx].family = compute_family;
    std::fprintf(stderr, "host: chosen gfx_family=%u gfx_index=0 ptx_family=%u ptx_index=0 "
                         "priority=1.0\n",
                 graphics_family, compute_family);

    // Enable only what the workloads need.
    cuda_features.pNext = nullptr;
    VkPhysicalDeviceVulkan12Features enable12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cuda_features};
    enable12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures enable{};
    enable.fragmentStoresAndAtomics = VK_TRUE;

    // Same provisioning as E07: two graphics-family queues and one compute-only queue.
    const float priorities[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo queues[2]{};
    for (auto& q : queues) {
        q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        q.pQueuePriorities = priorities;
    }
    queues[0].queueFamilyIndex = graphics_family;
    queues[0].queueCount = 2;
    queues[1].queueFamilyIndex = compute_family;
    queues[1].queueCount = 1;
    const char* extension = VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable12};
    dci.queueCreateInfoCount = 2;
    dci.pQueueCreateInfos = queues;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = &extension;
    dci.pEnabledFeatures = &enable;
    check(vkCreateDevice(h.physical, &dci, nullptr, &h.device), "vkCreateDevice");
}

VkCommandBuffer allocate_cmd(VkDevice device, VkCommandPool pool) {
    VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    info.commandPool = pool;
    info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    info.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    check(vkAllocateCommandBuffers(device, &info, &cmd), "vkAllocateCommandBuffers");
    return cmd;
}

VkFence create_fence(VkDevice device) {
    VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    check(vkCreateFence(device, &info, nullptr, &fence), "vkCreateFence");
    return fence;
}

void create_side(Host& h, Side& s, uint32_t size) {
    s.actual.resize(size);
    vkGetDeviceQueue(h.device, s.family, 0, &s.queue);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size * sizeof(uint32_t);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(h.device, &bci, nullptr, &s.buffer), "vkCreateBuffer");

    VkMemoryRequirements need;
    vkGetBufferMemoryRequirements(h.device, s.buffer, &need);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(h.physical, &memory);
    constexpr VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (type < memory.memoryTypeCount &&
           !((need.memoryTypeBits >> type & 1) &&
             (memory.memoryTypes[type].propertyFlags & wanted) == wanted))
        ++type;
    require(type < memory.memoryTypeCount, "host-coherent memory type");

    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    mai.allocationSize = need.size;
    mai.memoryTypeIndex = type;
    check(vkAllocateMemory(h.device, &mai, nullptr, &s.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(h.device, s.buffer, s.memory, 0), "vkBindBufferMemory");
    void* mapped = nullptr;
    check(vkMapMemory(h.device, s.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
    s.words = static_cast<uint32_t*>(mapped);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = s.family;
    check(vkCreateCommandPool(h.device, &pci, nullptr, &s.pool), "vkCreateCommandPool");
    s.cmd = allocate_cmd(h.device, s.pool);
    s.fence = create_fence(h.device);
}

// Only reached with no work in flight.
void destroy(Host& h) {
    check(vkDeviceWaitIdle(h.device), "vkDeviceWaitIdle");
    gfx_destroy();
    ptx_destroy();
    vkDestroyFence(h.device, h.readback_fence, nullptr);
    for (Side& s : h.side) {
        vkDestroyFence(h.device, s.fence, nullptr);
        vkDestroyCommandPool(h.device, s.pool, nullptr);
        vkDestroyBuffer(h.device, s.buffer, nullptr);
        vkFreeMemory(h.device, s.memory, nullptr);
    }
    vkDestroyDevice(h.device, nullptr);
    vkDestroyInstance(h.instance, nullptr);
}

void begin(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &info), "vkBeginCommandBuffer");  // implicit reset
}

void end_cmd(VkCommandBuffer cmd) { check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer"); }

void submit(VkQueue queue, const VkCommandBuffer& cmd, VkFence fence) {
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &cmd;
    check(vkQueueSubmit(queue, 1, &info, fence), "vkQueueSubmit");
}

void wait(VkDevice device, uint32_t count, const VkFence* fences) {
    check(vkWaitForFences(device, count, fences, VK_TRUE, kFenceTimeoutNs), "vkWaitForFences");
}

struct Request {
    uint32_t block, seed, width, blocks, rounds[2], shared;
    const Arm* arm;
    Path path;
};

// Returns false if any active output word differs from the oracle.
bool run_trial(Host& h, const Request& q, bool (&wrong_seed_rejected)[2]) {
    const Arm& arm = *q.arm;
    const uint32_t size[2] = {q.width * q.width, q.blocks * kBlockThreads};
    bool active[2] = {false, false};
    VkFence fences[3];
    uint32_t fence_count = 0;
    for (int i = 0; i < arm.count; ++i) {
        const int s = arm.side[i];
        Side& side = h.side[s];
        const uint32_t seed = q.seed ^ kSeedXor[s];
        active[s] = true;
        fences[fence_count++] = side.fence;
        std::fill_n(side.words, size[s], kPoison);
        begin(side.cmd);
        if (s == kGfx) {
            begin(h.readback);
            gfx_record(side.cmd, h.readback, seed, q.rounds[s], q.width, q.path);
            end_cmd(h.readback);
        } else {
            ptx_record(side.cmd, seed, q.rounds[s], q.blocks, q.shared);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(side.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0,
                                 nullptr);
        }
        end_cmd(side.cmd);
    }
    const bool readback = active[kGfx] && q.path != Path::Inline;
    if (readback) fences[fence_count++] = h.readback_fence;
    check(vkResetFences(h.device, fence_count, fences), "vkResetFences");

    const auto launch = [&](int s) { submit(h.side[s].queue, h.side[s].cmd, h.side[s].fence); };
    const Side& first = h.side[arm.side[0]];
    const Side& second = h.side[arm.side[1]];  // the first side again in one-sided arms
    const VkFence both[2] = {first.fence, second.fence};

    using Clock = std::chrono::steady_clock;
    Clock::time_point second_returned{};
    const Clock::time_point start = Clock::now();
    launch(arm.side[0]);
    if (arm.dual) {
        launch(arm.side[1]);
        second_returned = Clock::now();
        wait(h.device, 2, both);
    } else {
        wait(h.device, 1, &first.fence);
        if (arm.count == 2) {
            launch(arm.side[1]);
            wait(h.device, 1, &second.fence);
        }
    }
    const Clock::time_point end = Clock::now();
    Clock::time_point ready = end;
    if (readback) {
        submit(h.side[kGfx].queue, h.readback, h.readback_fence);
        wait(h.device, 1, &h.readback_fence);
        ready = Clock::now();
    }

    auto ns = [start](Clock::time_point t) {
        return static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t - start).count());
    };

    uint32_t correct[2] = {0, 0};
    bool ok = true;
    std::string words;
    for (int s : {kGfx, kPtx}) {  // words column: gfx, then ptx
        if (!active[s]) continue;
        Side& side = h.side[s];
        std::copy_n(side.words, size[s], side.actual.data());
        const uint32_t seed = q.seed ^ kSeedXor[s];
        const auto matching = [&](uint32_t expected_seed) {
            return s == kGfx
                       ? check_gfx(expected_seed, q.rounds[s], q.width, side.actual.data())
                       : check_ptx(expected_seed, q.rounds[s], size[s], side.actual.data());
        };
        correct[s] = matching(seed);
        ok &= correct[s] == size[s];
        for (uint32_t w = 0; w < kEmittedWords; ++w) {
            if (!words.empty()) words += ':';
            words += std::to_string(side.actual[w]);
        }
        if (!wrong_seed_rejected[s]) {
            if (matching(seed ^ kWrongSeedXor) == size[s]) {
                std::fprintf(stderr, "host: wrong_seed_accepted side=%s\n", kSideName[s]);
                ok = false;
            } else {
                wrong_seed_rejected[s] = true;
                std::fprintf(stderr, "host: wrong_seed_rejected side=%s\n", kSideName[s]);
            }
        }
    }

    std::printf("%u,%s,%u,%u,%u,%u,%u,%s,%u,%" PRId64 ",%" PRId64 ",%" PRId64 ",%u,%u,%s\n",
                q.block, arm.name, q.seed, q.width, q.blocks, q.rounds[kGfx], q.rounds[kPtx],
                kPathName[static_cast<int>(q.path)], q.shared, ns(end),
                arm.dual ? ns(second_returned) : int64_t{0}, ns(ready), correct[kGfx],
                correct[kPtx], words.c_str());
    require(std::fflush(stdout) == 0, "stdout write");
    return ok;
}

bool parse_u32(const std::string& text, uint32_t& value) {
    const char* end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    return error == std::errc{} && ptr == end;
}

bool parse_request(const std::string& line, Request& q) {
    std::istringstream in(line);
    std::string block, arm, seed, width, blocks, gfx_rounds, ptx_rounds, path, shared, extra;
    if (!(in >> block >> arm >> seed >> width >> blocks >> gfx_rounds >> ptx_rounds >> path >>
          shared) ||
        in >> extra)
        return false;
    q.arm = nullptr;
    for (const Arm& a : kArms)
        if (arm == a.name) q.arm = &a;
    int p = 0;
    while (p < 3 && path != kPathName[p]) ++p;
    if (!q.arm || p == 3) return false;
    q.path = static_cast<Path>(p);
    return parse_u32(block, q.block) && parse_u32(seed, q.seed) && parse_u32(width, q.width) &&
           parse_u32(blocks, q.blocks) && parse_u32(gfx_rounds, q.rounds[kGfx]) &&
           parse_u32(ptx_rounds, q.rounds[kPtx]) && parse_u32(shared, q.shared) &&
           (q.width == 64 || q.width == kMaxWidth) &&
           (q.blocks == 1 || q.blocks == 16 || q.blocks == 256 || q.blocks == kMaxBlocks) &&
           q.rounds[kGfx] && q.rounds[kPtx] && (q.shared == 0 || q.shared == 49152);
}

int run() {
    Host h;
    create_device(h);
    create_side(h, h.side[kGfx], kMaxWidth * kMaxWidth);
    create_side(h, h.side[kPtx], kMaxBlocks * kBlockThreads);
    h.readback = allocate_cmd(h.device, h.side[kGfx].pool);
    h.readback_fence = create_fence(h.device);
    gfx_init(h.physical, h.device, h.side[kGfx].buffer);
    ptx_init(h.device, h.side[kPtx].buffer);
    std::fprintf(stderr,
                 "host: backend=embedded launch=VK_NV_cuda_kernel_launch module=wide.ptx "
                 "function=chain output=host_coherent wait=fence\n");

    std::puts("block,arm,seed,width,blocks,gfx_rounds,ptx_rounds,path,shared,elapsed_ns,skew_ns,"
              "ready_ns,gfx_checked,ptx_checked,words");
    require(std::fflush(stdout) == 0, "stdout write");

    int status = 0;
    bool wrong_seed_rejected[2] = {false, false};
    for (std::string line; status == 0 && std::getline(std::cin, line);) {
        Request q;
        if (!parse_request(line, q)) {
            std::fprintf(stderr, "host: bad input line\n");
            status = 64;
        } else if (!run_trial(h, q, wrong_seed_rejected)) {
            std::fprintf(stderr, "host: output mismatch\n");
            status = 3;
        }
    }
    destroy(h);
    return status;
}

}  // namespace

int main(int argc, char**) {
    if (argc != 1) {
        std::fprintf(stderr, "usage: host\n");
        return 64;
    }
    try {
        return run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "host: %s\n", error.what());
        std::fflush(nullptr);
        // Work may still be in flight: leave teardown to process exit.
        _exit(2);
    }
}
