// E06-E08 host: device gate, one trial per stdin line, exact CPU oracle, CSV.
//
//   ./host MODE ROUTE        MODE  = base | clock | wide | heavy
//                            ROUTE = compute | same | second | native
//   stdin:  block arm seed
//
// ROUTE places the ptx side: the compute-only family's queue 0, the graphics family's
// queue 0 (the graphics queue itself) or queue 1, all through VK_NV_cuda_kernel_launch,
// or the CUDA driver API (native.hpp). Every route creates the same Vulkan device.
//
// In clock mode, DOMAIN_BRACKETS=1 adds one stderr line per row, "bracket START_NS END_NS":
// the elapsed_ns endpoints on the host steady clock, counted from the first row's start.
//
// Exit status: 0 end of input, 2 setup/API/timeout failure, 3 output mismatch,
// 64 bad usage or input.
#include "common.hpp"
#include "native.hpp"
#include "oracle.hpp"

#include <unistd.h>

#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

Mode mode = Mode::base;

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
constexpr uint32_t kEmittedWords = 256;  // per side in wide/heavy; base/clock emit all

constexpr const char* kModeName[] = {"base", "clock", "wide", "heavy"};  // Mode order
enum class Route { compute, same, second, native };
constexpr const char* kRouteName[] = {"compute", "same", "second", "native"};  // Route order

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
    uint32_t index = 0;  // queue index within the family
    uint32_t size = 0;   // output words
    VkQueue queue = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    volatile uint32_t* words = nullptr;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<uint32_t> actual;  // copy of words, checked and emitted
};

struct Host {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    CUdevice cuda = 0;
    Native* native = nullptr;  // non-null: ptx side launches through CUDA
    Side side[2];
    bool brackets = false;  // report each row's timer endpoints on stderr
    std::chrono::steady_clock::time_point bracket_origin{};  // first row's start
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

void require_extensions(VkPhysicalDevice physical) {
    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
          "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()),
          "vkEnumerateDeviceExtensionProperties");
    bool launch = false, clock = false;
    for (const auto& e : extensions) {
        if (std::strcmp(e.extensionName, VK_KHR_SHADER_CLOCK_EXTENSION_NAME) == 0) clock = true;
        if (std::strcmp(e.extensionName, VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME) != 0) continue;
        std::fprintf(stderr, "host: ext_revision=%u header_revision=%u\n", e.specVersion,
                     unsigned(VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION));
        // The provisional ABI may change between revisions.
        require(e.specVersion == VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION,
                "VK_NV_cuda_kernel_launch revision equals header revision");
        launch = true;
    }
    require(launch, "VK_NV_cuda_kernel_launch enumerated");
    std::fprintf(stderr, "host: VK_KHR_shader_clock enumerated=%d required=%d\n", clock,
                 mode == Mode::clock);
    require(clock || mode != Mode::clock, "VK_KHR_shader_clock enumerated");
}

void create_device(Host& h, Route route) {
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
    require_extensions(h.physical);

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

    VkPhysicalDeviceShaderClockFeaturesKHR clock_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV cuda_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
    if (mode == Mode::clock) cuda_features.pNext = &clock_features;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                         &cuda_features};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
    vkGetPhysicalDeviceFeatures2(h.physical, &features);
    std::fprintf(stderr,
                 "host: features cudaKernelLaunch=%u bufferDeviceAddress=%u "
                 "fragmentStoresAndAtomics=%u",
                 cuda_features.cudaKernelLaunchFeatures, v12.bufferDeviceAddress,
                 features.features.fragmentStoresAndAtomics);
    if (mode == Mode::clock)
        std::fprintf(stderr, " shaderDeviceClock=%u", clock_features.shaderDeviceClock);
    std::fputc('\n', stderr);
    require(cuda_features.cudaKernelLaunchFeatures, "cudaKernelLaunchFeatures");
    require(v12.bufferDeviceAddress, "bufferDeviceAddress");
    require(features.features.fragmentStoresAndAtomics, "fragmentStoresAndAtomics");
    require(mode != Mode::clock || clock_features.shaderDeviceClock, "shaderDeviceClock");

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
    Side& ptx = h.side[kPtx];  // unused by the native route
    const bool on_graphics = route == Route::same || route == Route::second;
    ptx.family = on_graphics ? graphics_family : compute_family;
    ptx.index = route == Route::second ? 1 : 0;
    std::fprintf(stderr, "host: chosen gfx_family=%u gfx_index=0 ptx_family=%u ptx_index=%s "
                         "priority=1.0\n",
                 graphics_family, ptx.family,
                 route == Route::native ? "native" : ptx.index ? "1" : "0");

    // Enable only what the workloads need.
    cuda_features.pNext = nullptr;
    VkPhysicalDeviceShaderClockFeaturesKHR enable_clock{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    enable_clock.shaderDeviceClock = VK_TRUE;
    if (mode == Mode::clock) cuda_features.pNext = &enable_clock;
    VkPhysicalDeviceVulkan12Features enable12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cuda_features};
    enable12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures enable{};
    enable.fragmentStoresAndAtomics = VK_TRUE;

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
    const char* extensions[] = {VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME,
                                VK_KHR_SHADER_CLOCK_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable12};
    dci.queueCreateInfoCount = 2;
    dci.pQueueCreateInfos = queues;
    dci.enabledExtensionCount = mode == Mode::clock ? 2 : 1;
    dci.ppEnabledExtensionNames = extensions;
    dci.pEnabledFeatures = &enable;
    check(vkCreateDevice(h.physical, &dci, nullptr, &h.device), "vkCreateDevice");
}

void create_side(Host& h, Side& s, uint32_t size) {
    s.size = size;
    s.actual.resize(size);
    vkGetDeviceQueue(h.device, s.family, s.index, &s.queue);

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

struct Request {
    uint32_t block, seed;
    const Arm* arm;
};

// Returns false if any active output word differs from the oracle.
bool run_trial(Host& h, const Request& q, uint32_t rounds, bool (&wrong_seed_rejected)[2]) {
    const Arm& arm = *q.arm;
    const auto native_side = [&h](int s) { return h.native && s == kPtx; };
    VkFence fences[2];
    uint32_t fence_count = 0;
    bool native_active = false;
    for (int i = 0; i < arm.count; ++i) {
        const int s = arm.side[i];
        Side& side = h.side[s];
        for (uint32_t w = 0; w < side.size; ++w) side.words[w] = kPoison;
        if (native_side(s)) {
            native_active = true;
        } else {
            record(side, s, q.seed ^ kSeedXor[s], rounds);
            fences[fence_count++] = side.fence;
        }
    }
    if (fence_count) check(vkResetFences(h.device, fence_count, fences), "vkResetFences");

    const auto launch = [&](int s) {
        if (native_side(s))
            h.native->launch(q.seed ^ kSeedXor[s], rounds);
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
    for (int s : {kGfx, kPtx}) {  // words column: gfx, then ptx
        if (!active[s]) continue;
        Side& side = h.side[s];
        for (uint32_t w = 0; w < side.size; ++w) side.actual[w] = side.words[w];
        const uint32_t seed = q.seed ^ kSeedXor[s];
        correct[s] = check_output(seed, rounds, side.actual);
        ok &= correct[s] == side.size;
        const uint32_t emitted =
            mode == Mode::wide || mode == Mode::heavy ? kEmittedWords : side.size;
        for (uint32_t w = 0; w < emitted; ++w) {
            if (!words.empty()) words += ':';
            words += std::to_string(side.actual[w]);
        }
        if (!wrong_seed_rejected[s]) {
            if (check_output(seed ^ kWrongSeedXor, rounds, side.actual) == side.size) {
                std::fprintf(stderr, "host: wrong_seed_accepted side=%s\n", kSideName[s]);
                ok = false;
            } else {
                wrong_seed_rejected[s] = true;
                std::fprintf(stderr, "host: wrong_seed_rejected side=%s\n", kSideName[s]);
            }
        }
    }

    if (h.brackets) {
        if (h.bracket_origin == Clock::time_point{}) h.bracket_origin = start;
        const auto since_origin = [&h](Clock::time_point t) {
            return static_cast<int64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t - h.bracket_origin).count());
        };
        std::fprintf(stderr, "bracket %" PRId64 " %" PRId64 "\n", since_origin(start),
                     since_origin(end));
    }

    std::printf("%u,%s,%u,%u,%u,%" PRId64 ",%" PRId64 ",%u,%u,%s\n", q.block, arm.name, q.seed,
                rounds, rounds, ns(end), arm.dual ? ns(second_returned) : int64_t{0},
                correct[kGfx], correct[kPtx], words.c_str());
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
    std::string block, arm, seed, extra;
    if (!(in >> block >> arm >> seed) || in >> extra) return false;
    q.arm = nullptr;
    for (const Arm& a : kArms)
        if (arm == a.name) q.arm = &a;
    return q.arm && parse_u32(block, q.block) && parse_u32(seed, q.seed);
}

int run(Route route) {
    Native native;
    Host h;
    const char* brackets = std::getenv("DOMAIN_BRACKETS");
    h.brackets = mode == Mode::clock && brackets && std::strcmp(brackets, "1") == 0;
    create_device(h, route);
    create_side(h, h.side[kGfx], mode == Mode::base    ? 1
                                 : mode == Mode::clock ? 1 + 3 * kClockRecords
                                                       : 256 * 256);
    create_side(h, h.side[kPtx], ptx_shape().words);
    gfx_init(h.physical, h.device, h.side[kGfx].buffer);
    if (route == Route::native) {
        native.init(h.cuda);
        h.native = &native;
        h.side[kPtx].words = native.words;  // the Vulkan ptx buffer stays unused
    } else {
        ptx_init(h.device, h.side[kPtx].buffer);
        std::fprintf(stderr,
                     "host: backend=embedded launch=VK_NV_cuda_kernel_launch module=%s "
                     "function=chain output=host_coherent wait=fence\n",
                     ptx_shape().module);
    }

    std::puts("block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words");
    require(std::fflush(stdout) == 0, "stdout write");

    const uint32_t rounds = mode == Mode::base || mode == Mode::clock ? 1048576 : 65536;
    int status = 0;
    bool wrong_seed_rejected[2] = {false, false};
    for (std::string line; status == 0 && std::getline(std::cin, line);) {
        Request q;
        if (!parse_request(line, q)) {
            std::fprintf(stderr, "host: bad input line\n");
            status = 64;
        } else if (!run_trial(h, q, rounds, wrong_seed_rejected)) {
            std::fprintf(stderr, "host: output mismatch\n");
            status = 3;
        }
    }
    if (h.native) h.native->destroy();
    destroy(h);
    return status;
}

// Index of text in names, or -1.
template <size_t N>
int find_name(const char* const (&names)[N], const char* text) {
    for (size_t i = 0; i < N; ++i)
        if (std::strcmp(names[i], text) == 0) return static_cast<int>(i);
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    const int m = argc == 3 ? find_name(kModeName, argv[1]) : -1;
    const int r = argc == 3 ? find_name(kRouteName, argv[2]) : -1;
    if (m < 0 || r < 0) {
        std::fprintf(stderr, "usage: host base|clock|wide|heavy compute|same|second|native\n");
        return 64;
    }
    mode = static_cast<Mode>(m);
    std::fprintf(stderr, "host: mode=%s route=%s\n", kModeName[m], kRouteName[r]);
    try {
        return run(static_cast<Route>(r));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "host: %s\n", error.what());
        std::fflush(nullptr);
        // Work may still be in flight: leave teardown to process exit.
        _exit(2);
    }
}
