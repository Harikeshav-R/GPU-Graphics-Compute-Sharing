// E03 host: device gate, one trial per stdin line, exact CPU oracle, CSV.
//
//   ./host GFX_ROUNDS PTX_ROUNDS [--native]
//   stdin:  block arm seed [gfx_rounds ptx_rounds]
//
// The ptx side runs through VK_NV_cuda_kernel_launch, or with --native through the CUDA
// driver API (native.hpp). Vulkan device, graphics side and CSV are the same either way.
//
// Exit status: 0 end of input, 2 setup/API/timeout failure, 3 output mismatch,
// 64 bad usage or input.
#include "common.hpp"
#include "native.hpp"

#include <unistd.h>

#include <array>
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
constexpr uint32_t kLanes[2] = {1, 32};
constexpr const char* kSideName[2] = {"gfx", "ptx"};
// Distinct per-side seeds expose cross-wired outputs; CSV keeps the input seed.
constexpr uint32_t kSeedXor[2] = {0x80000000u, 0};
constexpr uint32_t kWrongSeedXor = 0x40000000u;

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

struct Side {
    uint32_t family = UINT32_MAX;
    VkQueue queue = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    volatile uint32_t* words = nullptr;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

struct Host {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    CUdevice cuda = 0;
    Native* native = nullptr;  // non-null: ptx side launches through CUDA
    Side side[2];
};

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("gate failed: ") + what);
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
    CUdevice& cuda_device = h.cuda;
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
    require(cuda_features.cudaKernelLaunchFeatures, "cudaKernelLaunchFeatures");
    require(v12.bufferDeviceAddress, "bufferDeviceAddress");
    require(features.features.fragmentStoresAndAtomics, "fragmentStoresAndAtomics");

    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(h.physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(h.physical, &count, families.data());
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags flags = families[i].queueFlags;
        std::fprintf(stderr, "host: queue_family index=%u flags=0x%x count=%u\n", i, flags,
                     families[i].queueCount);
        const bool graphics = flags & VK_QUEUE_GRAPHICS_BIT;
        if (graphics && h.side[kGfx].family == UINT32_MAX) h.side[kGfx].family = i;
        if (!graphics && (flags & VK_QUEUE_COMPUTE_BIT) && h.side[kPtx].family == UINT32_MAX)
            h.side[kPtx].family = i;
    }
    require(h.side[kGfx].family != UINT32_MAX, "graphics queue family");
    require(h.side[kPtx].family != UINT32_MAX, "compute-only queue family");
    std::fprintf(stderr, "host: chosen gfx_family=%u compute_family=%u priority=1.0\n",
                 h.side[kGfx].family, h.side[kPtx].family);

    // Enable only what the two workloads need.
    cuda_features.pNext = nullptr;
    VkPhysicalDeviceVulkan12Features enable12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cuda_features};
    enable12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures enable{};
    enable.fragmentStoresAndAtomics = VK_TRUE;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queues[2]{};
    for (int s : {kGfx, kPtx}) {
        queues[s].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queues[s].queueFamilyIndex = h.side[s].family;
        queues[s].queueCount = 1;
        queues[s].pQueuePriorities = &priority;
    }
    const char* extension = VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable12};
    dci.queueCreateInfoCount = 2;
    dci.pQueueCreateInfos = queues;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = &extension;
    dci.pEnabledFeatures = &enable;
    check(vkCreateDevice(h.physical, &dci, nullptr, &h.device), "vkCreateDevice");
}

void create_side(Host& h, Side& s, uint32_t lanes) {
    vkGetDeviceQueue(h.device, s.family, 0, &s.queue);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = lanes * sizeof(uint32_t);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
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
    s.words = static_cast<volatile uint32_t*>(mapped);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = s.family;
    check(vkCreateCommandPool(h.device, &pci, nullptr, &s.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = s.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(h.device, &cai, &s.cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(h.device, &fci, nullptr, &s.fence), "vkCreateFence");
}

// Only reached with no work in flight.
void destroy(Host& h) {
    check(vkDeviceWaitIdle(h.device), "vkDeviceWaitIdle");
    gfx_destroy();
    ptx_destroy();
    for (Side& s : h.side) {
        vkDestroyFence(h.device, s.fence, nullptr);
        vkDestroyCommandPool(h.device, s.pool, nullptr);
        vkDestroyBuffer(h.device, s.buffer, nullptr);
        vkFreeMemory(h.device, s.memory, nullptr);
    }
    vkDestroyDevice(h.device, nullptr);
    vkDestroyInstance(h.instance, nullptr);
}

void record(const Side& s, int which, uint32_t seed, uint32_t rounds) {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(s.cmd, &begin), "vkBeginCommandBuffer");  // implicit reset
    if (which == kGfx)
        gfx_record(s.cmd, seed, rounds);
    else
        ptx_record(s.cmd, seed, rounds);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &barrier, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(s.cmd), "vkEndCommandBuffer");
}

void submit(const Side& s) {
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &s.cmd;
    check(vkQueueSubmit(s.queue, 1, &info, s.fence), "vkQueueSubmit");
}

void wait(VkDevice device, uint32_t count, const VkFence* fences) {
    check(vkWaitForFences(device, count, fences, VK_TRUE, kFenceTimeoutNs), "vkWaitForFences");
}

// CPU reference for lanes 0..lanes-1.
std::array<uint32_t, 32> oracle(uint32_t seed, uint32_t rounds, uint32_t lanes) {
    std::array<uint32_t, 32> x{};
    for (uint32_t lane = 0; lane < lanes; ++lane) x[lane] = seed + lane;
    for (uint32_t r = 0; r < rounds; ++r)
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            x[lane] ^= x[lane] >> 16;
            x[lane] = x[lane] * 1664525u + 1013904223u;
        }
    return x;
}

struct Request {
    uint32_t block, seed, rounds[2];
    const Arm* arm;
};

// Returns false if any active lane differs from the oracle.
bool run_trial(Host& h, const Request& q, bool (&wrong_seed_rejected)[2]) {
    const Arm& arm = *q.arm;
    std::array<uint32_t, 32> expected[2];
    const auto native_side = [&h](int s) { return h.native && s == kPtx; };
    VkFence fences[2];
    uint32_t fence_count = 0;
    bool native_active = false;
    for (int i = 0; i < arm.count; ++i) {
        const int s = arm.side[i];
        Side& side = h.side[s];
        const uint32_t seed = q.seed ^ kSeedXor[s];
        expected[s] = oracle(seed, q.rounds[s], kLanes[s]);
        // Poison never equals the expected word, so an unwritten lane fails.
        for (uint32_t lane = 0; lane < kLanes[s]; ++lane) side.words[lane] = ~expected[s][lane];
        if (native_side(s)) {
            native_active = true;
        } else {
            record(side, s, seed, q.rounds[s]);
            fences[fence_count++] = side.fence;
        }
    }
    if (fence_count) check(vkResetFences(h.device, fence_count, fences), "vkResetFences");

    const auto launch = [&](int s) {
        if (native_side(s))
            h.native->launch(q.seed ^ kSeedXor[s], q.rounds[s]);
        else
            submit(h.side[s]);
    };
    // Waits for the sides at submission positions [first, first + n).
    const auto finish = [&](int first, int n) {
        VkFence pending[2];
        uint32_t count = 0;
        bool cuda = false;
        for (int i = first; i < first + n; ++i) {
            if (native_side(arm.side[i]))
                cuda = true;
            else
                pending[count++] = h.side[arm.side[i]].fence;
        }
        if (h.native)  // at most the graphics fence
            h.native->wait(h.device, count ? pending[0] : VK_NULL_HANDLE, cuda);
        else
            wait(h.device, count, pending);
    };

    using Clock = std::chrono::steady_clock;
    Clock::time_point second_returned{};
    const Clock::time_point start = Clock::now();
    launch(arm.side[0]);
    if (arm.dual) {
        launch(arm.side[1]);
        second_returned = Clock::now();
        finish(0, 2);
    } else {
        finish(0, 1);
        if (arm.count == 2) {
            launch(arm.side[1]);
            finish(1, 1);
        }
    }
    const Clock::time_point end = Clock::now();
    if (native_active) h.native->synchronize();

    auto ns = [start](Clock::time_point t) {
        return static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t - start).count());
    };

    uint32_t correct[2] = {0, 0};
    bool active[2] = {false, false};
    for (int i = 0; i < arm.count; ++i) active[arm.side[i]] = true;

    bool ok = true;
    std::string words;
    for (int s : {kGfx, kPtx}) {  // words column: gfx, then ptx lanes
        if (!active[s]) continue;
        std::array<uint32_t, 32> actual{};
        for (uint32_t lane = 0; lane < kLanes[s]; ++lane) {
            actual[lane] = h.side[s].words[lane];
            correct[s] += actual[lane] == expected[s][lane];
            if (!words.empty()) words += ':';
            words += std::to_string(actual[lane]);
        }
        ok &= correct[s] == kLanes[s];
        if (!wrong_seed_rejected[s]) {
            const auto wrong =
                oracle(q.seed ^ kSeedXor[s] ^ kWrongSeedXor, q.rounds[s], kLanes[s]);
            if (std::memcmp(wrong.data(), actual.data(), kLanes[s] * sizeof(uint32_t)) == 0) {
                std::fprintf(stderr, "host: wrong_seed_accepted side=%s\n", kSideName[s]);
                ok = false;
            } else {
                wrong_seed_rejected[s] = true;
                std::fprintf(stderr, "host: wrong_seed_rejected side=%s\n", kSideName[s]);
            }
        }
    }

    std::printf("%u,%s,%u,%u,%u,%" PRId64 ",%" PRId64 ",%u,%u,%s\n", q.block, arm.name, q.seed,
                q.rounds[kGfx], q.rounds[kPtx], ns(end), arm.dual ? ns(second_returned) : int64_t{0},
                correct[kGfx], correct[kPtx], words.c_str());
    require(std::fflush(stdout) == 0, "stdout write");
    return ok;
}

bool parse_u32(const std::string& text, uint32_t& value) {
    const char* end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    return error == std::errc{} && ptr == end;
}

bool parse_request(const std::string& line, const uint32_t (&defaults)[2], Request& q) {
    std::istringstream in(line);
    std::string token[6];
    int n = 0;
    while (n < 6 && in >> token[n]) ++n;
    if (n != 3 && n != 5) return false;
    q.arm = nullptr;
    for (const Arm& arm : kArms)
        if (token[1] == arm.name) q.arm = &arm;
    if (!q.arm || !parse_u32(token[0], q.block) || !parse_u32(token[2], q.seed)) return false;
    q.rounds[kGfx] = defaults[kGfx];
    q.rounds[kPtx] = defaults[kPtx];
    if (n == 5 &&
        (!parse_u32(token[3], q.rounds[kGfx]) || !parse_u32(token[4], q.rounds[kPtx])))
        return false;
    return q.rounds[kGfx] && q.rounds[kPtx];
}

int run(const uint32_t (&defaults)[2], bool use_native) {
    static_assert(Native::kWords == 32);
    Native native;
    Host h;
    create_device(h);
    for (int s : {kGfx, kPtx}) create_side(h, h.side[s], kLanes[s]);
    gfx_init(h.device, h.side[kGfx].buffer);
    if (use_native) {
        native.init(h.cuda);
        h.native = &native;
        h.side[kPtx].words = native.words;  // the Vulkan ptx buffer stays unused
    } else {
        ptx_init(h.device, h.side[kPtx].buffer);
        std::fprintf(stderr,
                     "host: backend=embedded launch=VK_NV_cuda_kernel_launch module=kernel.ptx "
                     "function=chain output=host_coherent wait=fence\n");
    }

    std::puts("block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words");
    require(std::fflush(stdout) == 0, "stdout write");

    int status = 0;
    bool wrong_seed_rejected[2] = {false, false};
    for (std::string line; status == 0 && std::getline(std::cin, line);) {
        Request q;
        if (!parse_request(line, defaults, q)) {
            std::fprintf(stderr, "host: bad input line\n");
            status = 64;
        } else if (!run_trial(h, q, wrong_seed_rejected)) {
            std::fprintf(stderr, "host: output mismatch\n");
            status = 3;
        }
    }
    if (h.native) h.native->destroy();
    destroy(h);
    return status;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t defaults[2];
    const bool use_native = argc == 4 && std::strcmp(argv[3], "--native") == 0;
    if ((argc != 3 && !use_native) || !parse_u32(argv[1], defaults[kGfx]) ||
        !parse_u32(argv[2], defaults[kPtx]) || !defaults[kGfx] || !defaults[kPtx]) {
        std::fprintf(stderr, "usage: host GFX_ROUNDS PTX_ROUNDS [--native]\n");
        return 64;
    }
    try {
        return run(defaults, use_native);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "host: %s\n", error.what());
        std::fflush(nullptr);
        // Work may still be in flight: leave teardown to process exit.
        _exit(2);
    }
}
