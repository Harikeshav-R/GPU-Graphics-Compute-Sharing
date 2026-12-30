// E12 host: E07 base (../domain/host.cpp: gates, trial, exact CPU oracle, CSV) with the
// embedded compute side optionally on a second logical device of the same physical GPU.
//
//   ./host CELL     A  one device: gfx and ptx on it
//                   B  two devices: gfx on the first, ptx submitted on the second
//                   C  A plus an idle current NVIDIA EGL OpenGL context (never draws)
//                   D  two devices: gfx and ptx on the first, the second stays idle
//   stdin:  block arm seed
//
// With two devices both hold the same ptx-side module, buffer, pool and fence; the inactive
// one is never recorded or submitted. No interop, nothing shared between the devices. Dual
// arms submit both sides, then wait for gfx and then ptx, in every cell. Run from this
// directory.
//
// Exit status: 0 end of input, 2 setup/API/timeout failure, 3 output mismatch,
// 64 bad usage or input.
#include "../bridge/gl.hpp"
#include "../domain/common.hpp"
#include "../domain/native.hpp"  // cuda_check, ptx_shape; its CUDA launch path is not used
#include "../domain/oracle.hpp"

#define EGL_NO_X11
#define MESA_EGL_NO_X11_HEADERS
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <GL/glcorearb.h>

#include <unistd.h>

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

// ../domain/ptx.cpp compiled a second time under these names (build.sh): its own module,
// function, output address and device-level entry points.
void ptx_secondary_init(VkDevice device, VkBuffer output);
void ptx_secondary_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds);
void ptx_secondary_destroy();

Mode mode = Mode::base;

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + ": VkResult " + std::to_string(result));
}

namespace {

constexpr uint64_t kFenceTimeoutNs = 2'000'000'000;
constexpr uint32_t kRounds = 1048576;
constexpr int kGfx = 0, kPtx = 1;
constexpr const char* kSideName[2] = {"gfx", "ptx"};
// Distinct per-side seeds expose cross-wired outputs; CSV keeps the input seed.
constexpr uint32_t kSeedXor[2] = {0x80000000u, 0};
constexpr uint32_t kWrongSeedXor = 0x40000000u;

struct Cell {
    char name;
    int devices;
    int ptx_owner;  // index of the device whose ptx side is submitted
    bool idle_gl;
};
constexpr Cell kCells[] = {
    {'A', 1, 0, false}, {'B', 2, 1, false}, {'C', 1, 0, true}, {'D', 2, 0, false}};

struct PtxApi {
    void (*init)(VkDevice, VkBuffer);
    void (*record)(VkCommandBuffer, uint32_t, uint32_t);
    void (*destroy)();
};
constexpr PtxApi kPtxApi[2] = {{ptx_init, ptx_record, ptx_destroy},
                               {ptx_secondary_init, ptx_secondary_record, ptx_secondary_destroy}};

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
    VkDevice device = VK_NULL_HANDLE;  // owner of every object below
    uint32_t family = UINT32_MAX;
    uint32_t size = 0;  // output words
    VkQueue queue = VK_NULL_HANDLE;  // queue 0 of the family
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
    VkDevice device[2] = {};
    uint32_t gfx_family = UINT32_MAX, compute_family = UINT32_MAX;
    Side gfx;     // on device[0]
    Side ptx[2];  // one per existing device
    Side* side[2] = {};  // the submitted gfx and ptx sides
    void (*ptx_record)(VkCommandBuffer, uint32_t, uint32_t) = nullptr;  // of side[kPtx]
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
    bool launch = false;
    for (const auto& e : extensions) {
        if (std::strcmp(e.extensionName, VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME) != 0) continue;
        std::fprintf(stderr, "host: ext_revision=%u header_revision=%u\n", e.specVersion,
                     unsigned(VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION));
        // The provisional ABI may change between revisions.
        require(e.specVersion == VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION,
                "VK_NV_cuda_kernel_launch revision equals header revision");
        launch = true;
    }
    require(launch, "VK_NV_cuda_kernel_launch enumerated");
}

// One instance and the UUID-matched physical device, with E07's gates and queue families.
void select_physical(Host& h) {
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
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags flags = families[i].queueFlags;
        std::fprintf(stderr, "host: queue_family index=%u flags=0x%x count=%u\n", i, flags,
                     families[i].queueCount);
        const bool graphics = flags & VK_QUEUE_GRAPHICS_BIT;
        if (graphics && h.gfx_family == UINT32_MAX) h.gfx_family = i;
        if (!graphics && (flags & VK_QUEUE_COMPUTE_BIT) && h.compute_family == UINT32_MAX)
            h.compute_family = i;
    }
    require(h.gfx_family != UINT32_MAX, "graphics queue family");
    require(h.compute_family != UINT32_MAX, "compute-only queue family");
    require(h.gfx_family != h.compute_family, "distinct queue families");
    require(families[h.gfx_family].queueFlags & VK_QUEUE_COMPUTE_BIT,
            "graphics queue family computes");
    require(families[h.gfx_family].queueCount >= 2, "two graphics-family queues");

    std::fprintf(stderr, "host: chosen gfx_family=%u gfx_index=0 ptx_family=%u ptx_index=0 "
                         "priority=1.0\n",
                 h.gfx_family, h.compute_family);
}

// E07's device (two graphics-family queues, one compute-only queue); every logical device
// comes from this one create info.
void create_devices(Host& h, int devices) {
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV cuda_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV};
    cuda_features.cudaKernelLaunchFeatures = VK_TRUE;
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
    queues[0].queueFamilyIndex = h.gfx_family;
    queues[0].queueCount = 2;
    queues[1].queueFamilyIndex = h.compute_family;
    queues[1].queueCount = 1;
    const char* extensions[] = {VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable12};
    dci.queueCreateInfoCount = 2;
    dci.pQueueCreateInfos = queues;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = extensions;
    dci.pEnabledFeatures = &enable;
    for (int d = 0; d < devices; ++d)
        check(vkCreateDevice(h.physical, &dci, nullptr, &h.device[d]), "vkCreateDevice");
}

void create_side(Host& h, Side& s, VkDevice device, uint32_t family, uint32_t size) {
    s.device = device;
    s.family = family;
    s.size = size;
    s.actual.resize(size);
    vkGetDeviceQueue(device, family, 0, &s.queue);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size * sizeof(uint32_t);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device, &bci, nullptr, &s.buffer), "vkCreateBuffer");

    VkMemoryRequirements need;
    vkGetBufferMemoryRequirements(device, s.buffer, &need);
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
    check(vkAllocateMemory(device, &mai, nullptr, &s.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device, s.buffer, s.memory, 0), "vkBindBufferMemory");
    void* mapped = nullptr;
    check(vkMapMemory(device, s.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
    s.words = static_cast<volatile uint32_t*>(mapped);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    check(vkCreateCommandPool(device, &pci, nullptr, &s.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = s.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device, &cai, &s.cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(device, &fci, nullptr, &s.fence), "vkCreateFence");
}

void destroy_side(const Side& s) {
    vkDestroyFence(s.device, s.fence, nullptr);
    vkDestroyCommandPool(s.device, s.pool, nullptr);
    vkDestroyBuffer(s.device, s.buffer, nullptr);
    vkFreeMemory(s.device, s.memory, nullptr);
}

// Only reached with no work in flight.
void destroy(Host& h, int devices) {
    for (int d = 0; d < devices; ++d)
        check(vkDeviceWaitIdle(h.device[d]), "vkDeviceWaitIdle");
    gfx_destroy();
    destroy_side(h.gfx);
    for (int d = 0; d < devices; ++d) {
        kPtxApi[d].destroy();
        destroy_side(h.ptx[d]);
    }
    for (int d = 0; d < devices; ++d) vkDestroyDevice(h.device[d], nullptr);
    vkDestroyInstance(h.instance, nullptr);
}

void record(const Host& h, int which, uint32_t seed) {
    const VkCommandBuffer cmd = h.side[which]->cmd;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");  // implicit reset
    if (which == kGfx)
        gfx_record(cmd, seed, kRounds);
    else
        h.ptx_record(cmd, seed, kRounds);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
}

void submit(const Side& s) {
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &s.cmd;
    check(vkQueueSubmit(s.queue, 1, &info, s.fence), "vkQueueSubmit");
}

void wait(const Side& s) {
    check(vkWaitForFences(s.device, 1, &s.fence, VK_TRUE, kFenceTimeoutNs), "vkWaitForFences");
}

struct Request {
    uint32_t block, seed;
    const Arm* arm;
};

// Returns false if any active output word differs from the oracle.
bool run_trial(Host& h, const Request& q, bool (&wrong_seed_rejected)[2]) {
    const Arm& arm = *q.arm;
    for (int i = 0; i < arm.count; ++i) {
        const int s = arm.side[i];
        Side& side = *h.side[s];
        for (uint32_t w = 0; w < side.size; ++w) side.words[w] = kPoison;
        record(h, s, q.seed ^ kSeedXor[s]);
        check(vkResetFences(side.device, 1, &side.fence), "vkResetFences");
    }

    using Clock = std::chrono::steady_clock;
    Clock::time_point second_returned{};
    const Clock::time_point start = Clock::now();
    submit(*h.side[arm.side[0]]);
    if (arm.dual) {
        submit(*h.side[arm.side[1]]);
        second_returned = Clock::now();
        wait(*h.side[kGfx]);
        wait(*h.side[kPtx]);
    } else {
        wait(*h.side[arm.side[0]]);
        if (arm.count == 2) {
            submit(*h.side[arm.side[1]]);
            wait(*h.side[arm.side[1]]);
        }
    }
    const Clock::time_point end = Clock::now();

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
        Side& side = *h.side[s];
        for (uint32_t w = 0; w < side.size; ++w) side.actual[w] = side.words[w];
        const uint32_t seed = q.seed ^ kSeedXor[s];
        correct[s] = check_output(seed, kRounds, side.actual);
        ok &= correct[s] == side.size;
        for (uint32_t w = 0; w < side.size; ++w) {
            if (!words.empty()) words += ':';
            words += std::to_string(side.actual[w]);
        }
        if (!wrong_seed_rejected[s]) {
            if (check_output(seed ^ kWrongSeedXor, kRounds, side.actual) == side.size) {
                std::fprintf(stderr, "host: wrong_seed_accepted side=%s\n", kSideName[s]);
                ok = false;
            } else {
                wrong_seed_rejected[s] = true;
                std::fprintf(stderr, "host: wrong_seed_rejected side=%s\n", kSideName[s]);
            }
        }
    }

    std::printf("%u,%s,%u,%u,%u,%" PRId64 ",%" PRId64 ",%u,%u,%s\n", q.block, arm.name, q.seed,
                kRounds, kRounds, ns(end), arm.dual ? ns(second_returned) : int64_t{0},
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

// Index of the existing device that owns the side.
int owner(const Host& h, const Side& s) {
    for (int d = 0; d < 2; ++d)
        if (h.device[d] != VK_NULL_HANDLE && h.device[d] == s.device) return d;
    throw std::runtime_error("gate failed: side owned by a created device");
}

// Creates the cell's devices, resources and idle context, then reports what exists.
void setup(Host& h, const Cell& cell) {
    select_physical(h);
    create_devices(h, cell.devices);
    create_side(h, h.gfx, h.device[0], h.gfx_family, 1);
    gfx_init(h.physical, h.device[0], h.gfx.buffer);
    for (int d = 0; d < cell.devices; ++d) {
        create_side(h, h.ptx[d], h.device[d], h.compute_family, ptx_shape().words);
        kPtxApi[d].init(h.device[d], h.ptx[d].buffer);
    }
    std::fprintf(stderr,
                 "host: backend=embedded launch=VK_NV_cuda_kernel_launch module=%s "
                 "function=chain output=host_coherent wait=fence\n",
                 ptx_shape().module);
    h.side[kGfx] = &h.gfx;
    h.side[kPtx] = &h.ptx[cell.ptx_owner];
    h.ptx_record = kPtxApi[cell.ptx_owner].record;

    if (cell.idle_gl) {
        CUdevice device = 0;
        const CUuuid uuid = visible_cuda_uuid(device);
        bridge::init_gl(reinterpret_cast<const unsigned char*>(uuid.bytes));
        glFinish();
        require(glGetError() == GL_NO_ERROR, "idle GL context drained");
    }

    const int devices = (h.device[0] != VK_NULL_HANDLE) + (h.device[1] != VK_NULL_HANDLE);
    if (devices == 2) {
        require(h.device[0] != h.device[1] && h.ptx[0].queue != h.ptx[1].queue,
                "distinct logical devices and queues");
        std::fprintf(stderr, "split: distinct_devices=1 identical_config=1\n");
    }
    const int gfx_owner = owner(h, *h.side[kGfx]);
    const int ptx_owner = owner(h, *h.side[kPtx]);
    const bool idle_gl = eglGetCurrentContext() != EGL_NO_CONTEXT;
    require(devices == cell.devices && gfx_owner == 0 && ptx_owner == cell.ptx_owner &&
                idle_gl == cell.idle_gl,
            "cell topology");
    std::fprintf(stderr, "split: cell=%c devices=%d gfx_owner=%d ptx_owner=%d idle_gl=%d\n",
                 cell.name, devices, gfx_owner, ptx_owner, int{idle_gl});
}

int run(const Cell& cell) {
    Host h;
    setup(h, cell);

    std::puts("block,arm,seed,gfx_rounds,ptx_rounds,elapsed_ns,skew_ns,gfx_checked,ptx_checked,words");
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
    if (cell.idle_gl && status == 0) bridge::destroy_gl();
    destroy(h, cell.devices);
    return status;
}

}  // namespace

int main(int argc, char** argv) {
    const Cell* cell = nullptr;
    if (argc == 2)
        for (const Cell& c : kCells)
            if (argv[1][0] == c.name && argv[1][1] == '\0') cell = &c;
    if (!cell) {
        std::fprintf(stderr, "usage: host A|B|C|D\n");
        return 64;
    }
    std::fprintf(stderr, "host: mode=base route=compute\n");
    try {
        return run(*cell);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "host: %s\n", error.what());
        std::fflush(nullptr);
        // Work may still be in flight: leave teardown to process exit.
        _exit(2);
    }
}
