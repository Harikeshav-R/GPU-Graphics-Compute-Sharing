// E02 capability gate: metadata only for the one assigned GPU. Reports the CUDA
// Vulkan-CIG attribute, GL shader extensions and Vulkan device extensions.
// No kernel, draw, dispatch or Vulkan logical device. The UUID is never printed.
// stdout: results ("no" = the query answered negatively; "query error" and
// "unavailable" = no answer). stderr: identity checks and diagnostics.
// Build after the baseline build has generated ../baseline/identity.inc:
//   g++ -std=c++17 -I../baseline -I$cuda/include capabilities.cpp -L$cuda/lib64/stubs
//       -lcuda -lvulkan -lEGL -lOpenGL -o capabilities
// Run inside the one-GPU job step: ./capabilities GPU-<uuid>
#include "identity.inc"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <iterator>

namespace {

void requireCuda(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return;
    std::fprintf(stderr, "CUDA error %d\n", static_cast<int>(result));
    fail(what);
}

const char *cudaError(CUresult result) {
    const char *name = nullptr;
    return cuGetErrorName(result, &name) == CUDA_SUCCESS && name ? name : "unknown CUDA error";
}

// Identity comes first: any mismatch here is fatal.
CUdevice requireAssignedCudaDevice(const Uuid &wanted) {
    requireCuda(cuInit(0), "cuInit");
    int count = 0;
    requireCuda(cuDeviceGetCount(&count), "cuDeviceGetCount");
    if (count != 1) fail("expected exactly one visible CUDA device");
    CUdevice device = 0;
    requireCuda(cuDeviceGet(&device, 0), "cuDeviceGet");
    CUuuid uuid{};
    requireCuda(cuDeviceGetUuid(&uuid, device), "cuDeviceGetUuid");
    if (std::memcmp(uuid.bytes, wanted.data(), wanted.size()) != 0) fail("CUDA device UUID differs from argument");
    return device;
}

void reportCuda(CUdevice device) {
    int version = 0;
    CUresult result = cuDriverGetVersion(&version);
    if (result == CUDA_SUCCESS)
        std::printf("cuda_driver_api: %d.%d\n", version / 1000, version % 1000 / 10);
    else
        std::printf("cuda_driver_api: query error (%s)\n", cudaError(result));

    int mps = 0;
    requireCuda(cuDeviceGetAttribute(&mps, CU_DEVICE_ATTRIBUTE_MPS_ENABLED, device), "MPS attribute");
    std::printf("cuda_mps_enabled: %s\n", mps ? "yes" : "no");
    if (mps) fail("MPS invalidates separate-context control");
    int supported = 0;
    result = cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED, device);
    if (result == CUDA_SUCCESS)
        std::printf("cuda_vulkan_cig_supported: %s\n", supported ? "yes" : "no");
    else
        std::printf("cuda_vulkan_cig_supported: query error (%s)\n", cudaError(result));
}

// "advertised" is the GL extension string. GLSL-only extensions need not appear
// there, so "glsl" separately compiles (never links or runs) a shader using each.
void reportGlExtensions() {
    const auto *version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    const auto *extensions = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
    requireNoGlError("GL capability strings");
    if (!version || !extensions) fail("missing GL strings");
    std::printf("gl_version: %s\n", version);

    constexpr struct {
        const char *name, *use;
    } probes[] = {
        {"GL_ARB_shader_clock", "clock2x32ARB().x"},
        {"GL_NV_shader_thread_group", "gl_SMIDNV"},
        {"GL_EXT_shader_realtime_clock", "clockRealtime2x32EXT().x"},
    };
    for (const auto &probe : probes) {
        std::printf("%s: advertised=%s glsl=", probe.name, hasExtension(extensions, probe.name) ? "yes" : "no");

        const char *const source[] = {"#version 460\n#extension ", probe.name,
                                      " : require\n"
                                      "layout(local_size_x = 1) in;\n"
                                      "layout(std430, binding = 0) buffer Out { uint value; };\n"
                                      "void main() { value = ",
                                      probe.use, "; }\n"};
        const GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
        GLint compiled = GL_FALSE;
        if (shader) {
            glShaderSource(shader, static_cast<GLsizei>(std::size(source)), source, nullptr);
            glCompileShader(shader);
            glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
        }
        const GLenum error = glGetError();
        if (!shader || error != GL_NO_ERROR) {
            std::printf("query error (GL 0x%04x)\n", error);
        } else {
            std::puts(compiled ? "yes" : "no");
            if (!compiled) {
                char log[1024] = {};
                glGetShaderInfoLog(shader, sizeof log, nullptr, log);
                std::fprintf(stderr, "%s compile log:\n%s\n", probe.name, log);
            }
        }
        glDeleteShader(shader);
    }
    requireNoGlError("GL capability teardown");
}

// Two-call enumeration, repeated if the list grows between the calls.
template <typename T, typename F> VkResult enumerate(std::vector<T> &items, F query) {
    VkResult result;
    do {
        std::uint32_t count = 0;
        result = query(&count, nullptr);
        if (result != VK_SUCCESS) return result;
        items.resize(count);
        if (!count) return VK_SUCCESS;
        result = query(&count, items.data());
        if (result == VK_SUCCESS) items.resize(count);
    } while (result == VK_INCOMPLETE);
    return result;
}

void vulkanUnavailable(const char *what, VkResult result) {
    std::printf("vulkan: unavailable (%s: VkResult %d)\n", what, static_cast<int>(result));
}

// Other devices are read only far enough to learn their UUID.
void reportVulkanDevice(VkInstance instance, const Uuid &wanted) {
    std::vector<VkPhysicalDevice> devices;
    VkResult result = enumerate(devices, [&](std::uint32_t *count, VkPhysicalDevice *out) {
        return vkEnumeratePhysicalDevices(instance, count, out);
    });
    if (result != VK_SUCCESS) return vulkanUnavailable("vkEnumeratePhysicalDevices", result);

    VkPhysicalDevice selected = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    int matches = 0, unidentified = 0;
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties basic{};
        vkGetPhysicalDeviceProperties(device, &basic);
        if (basic.apiVersion < VK_API_VERSION_1_1) {
            ++unidentified;
            continue;
        }
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 extended{};
        extended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        extended.pNext = &id;
        vkGetPhysicalDeviceProperties2(device, &extended);
        static_assert(VK_UUID_SIZE == sizeof(Uuid));
        if (std::memcmp(id.deviceUUID, wanted.data(), wanted.size()) == 0) {
            selected = device;
            properties = basic;
            ++matches;
        }
    }
    if (matches != 1) {
        std::printf("vulkan: unavailable (no unique UUID match: %d matches, %zu devices, %d below Vulkan 1.1)\n",
                    matches, devices.size(), unidentified);
        return;
    }

    std::vector<VkExtensionProperties> extensions;
    result = enumerate(extensions, [&](std::uint32_t *count, VkExtensionProperties *out) {
        return vkEnumerateDeviceExtensionProperties(selected, nullptr, count, out);
    });
    if (result != VK_SUCCESS) return vulkanUnavailable("vkEnumerateDeviceExtensionProperties", result);

    std::puts("vulkan: unique UUID match");
    const std::uint32_t api = properties.apiVersion, driver = properties.driverVersion;
    std::printf("vulkan_device: %s\n", properties.deviceName);
    std::printf("vulkan_api: %u.%u.%u\n", VK_VERSION_MAJOR(api), VK_VERSION_MINOR(api), VK_VERSION_PATCH(api));
    // NVIDIA packs driverVersion as 10.8.8.6 bits, not as a Vulkan version.
    if (properties.vendorID == 0x10de)
        std::printf("vulkan_driver: %u.%u.%u.%u\n", driver >> 22, driver >> 14 & 0xff, driver >> 6 & 0xff,
                    driver & 0x3f);
    else
        std::printf("vulkan_driver: raw %u (vendor 0x%04x)\n", driver, properties.vendorID);

    // Literal names: the system headers may predate some of these extensions.
    constexpr const char *wantedExtensions[] = {
        "VK_NV_external_compute_queue", // CUDA-in-Graphics queue handoff
        "VK_NV_cuda_kernel_launch",     // CUDA kernels recorded in Vulkan command buffers
        "VK_KHR_external_memory_fd",    // sharing and ordering with separate CUDA contexts
        "VK_KHR_external_semaphore_fd",
        "VK_KHR_timeline_semaphore",
        "VK_KHR_global_priority", // queue priority hints
        "VK_EXT_global_priority",
        "VK_KHR_shader_clock", // execution witnesses
        "VK_NV_shader_sm_builtins",
        "VK_KHR_calibrated_timestamps",
        "VK_EXT_calibrated_timestamps",
    };
    for (const char *name : wantedExtensions) {
        bool found = false;
        for (const VkExtensionProperties &extension : extensions)
            if (std::strcmp(extension.extensionName, name) == 0) {
                found = true;
                break;
            }
        std::printf("%s: %s\n", name, found ? "yes" : "no");
    }

    std::uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(selected, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(selected, &familyCount, families.data());
    for (std::uint32_t i = 0; i < familyCount; ++i) {
        const VkQueueFamilyProperties &family = families[i];
        std::printf("vulkan_queue_family %u: queues=%u graphics=%s compute=%s timestamp_bits=%u\n", i,
                    family.queueCount, family.queueFlags & VK_QUEUE_GRAPHICS_BIT ? "yes" : "no",
                    family.queueFlags & VK_QUEUE_COMPUTE_BIT ? "yes" : "no", family.timestampValidBits);
    }
}

void reportVulkan(const Uuid &wanted) {
    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &application;
    VkInstance instance = VK_NULL_HANDLE;
    const VkResult result = vkCreateInstance(&info, nullptr, &instance);
    if (result != VK_SUCCESS) return vulkanUnavailable("vkCreateInstance", result);
    reportVulkanDevice(instance, wanted);
    vkDestroyInstance(instance, nullptr);
}

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0); // keep results if a driver call crashes
    if (argc != 2) fail("usage: capabilities GPU-<uuid>");
    const Uuid wanted = parseUuid(argv[1]);
    const CUdevice device = requireAssignedCudaDevice(wanted);

    EGLDisplay display = EGL_NO_DISPLAY;
    const EGLContext context = makeContext(selectDevice(wanted), display);
    requireNvidiaGl(wanted);

    reportCuda(device);
    reportGlExtensions();
    requireEgl(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT) &&
                   eglDestroyContext(display, context) && eglTerminate(display),
               "EGL teardown");
    reportVulkan(wanted);
}
