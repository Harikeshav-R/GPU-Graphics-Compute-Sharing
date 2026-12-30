// E13r probe: ./probe MAJOR MINOR. Selection gates before any EGL call, then render_zink().
// Every gate fails closed. Stdout carries sanitized key=value lines only: no UUID, PCI address,
// device node or environment value.
#include "probe.hpp"

#include <cuda.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <vulkan/vulkan.h>

#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Stop {
    const char *reason;
};

void emit(const char *key, const char *value) {
    std::printf("%s=%s\n", key, value);
    std::fflush(stdout);
}

void require(bool ok, const char *reason) {
    if (!ok) throw Stop{reason};
}

// Prints the observation, then stops if it is false.
void gate(const char *key, bool ok, const char *reason) {
    emit(key, ok ? "1" : "0");
    require(ok, reason);
}

struct Required {
    const char *name, *value;
};
constexpr Required kRequired[] = {
    {"MESA_LOADER_DRIVER_OVERRIDE", "zink"},
    {"__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json"},
    {"VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json"},
};

// Loader, driver, layer and preload selection that must not be inherited. Set-but-empty counts.
constexpr const char *kForbidden[] = {
    "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT",
    "LIBGL_DRIVERS_PATH", "LIBGL_ALWAYS_SOFTWARE", "GBM_BACKENDS_PATH", "GALLIUM_DRIVER",
    "EGL_PLATFORM", "__EGL_VENDOR_LIBRARY_DIRS", "__EGL_EXTERNAL_PLATFORM_CONFIG_DIRS",
    "__EGL_EXTERNAL_PLATFORM_CONFIG_FILENAMES", "__GLX_VENDOR_LIBRARY_NAME",
    "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_INSTANCE_LAYERS", "VK_LAYER_PATH",
    "VK_ADD_LAYER_PATH", "VK_IMPLICIT_LAYER_PATH", "VK_ADD_IMPLICIT_LAYER_PATH",
    "VK_LOADER_LAYERS_ENABLE", "VK_LOADER_LAYERS_DISABLE", "VK_LOADER_LAYERS_ALLOW",
    "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE", "MESA_VK_DEVICE_SELECT",
    "MESA_GL_VERSION_OVERRIDE", "MESA_GLSL_VERSION_OVERRIDE", "MESA_EXTENSION_OVERRIDE",
    "ZINK_DEBUG", "ZINK_DESCRIPTORS", "DRI_PRIME", "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE",
    "__NV_PRIME_RENDER_OFFLOAD", "__NV_PRIME_RENDER_OFFLOAD_PROVIDER", "__VK_LAYER_NV_optimus",
};

void check_environment() {
    for (const auto &[name, value] : kRequired) {
        const char *actual = std::getenv(name);
        if (!actual || std::strcmp(actual, value) != 0) {
            emit("guard.env_bad", name);
            throw Stop{"env-required"};
        }
    }
    for (const char *name : kForbidden) {
        if (std::getenv(name)) {
            emit("guard.env_bad", name);
            throw Stop{"env-forbidden"};
        }
    }
    emit("guard.env", "ok");
}

bool parse_number(std::string_view text, unsigned &out) {
    const char *end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, out);
    return ec == std::errc{} && ptr == end;
}

// The one CUDA-visible device: its UUID and sysfs-spelled PCI address.
CUuuid cuda_identity(std::string &bdf) {
    require(cuInit(0) == CUDA_SUCCESS, "cuda-error");
    int count = 0;
    require(cuDeviceGetCount(&count) == CUDA_SUCCESS, "cuda-error");
    emit("guard.cuda_device_count", std::to_string(count).c_str());
    require(count == 1, "cuda-device-count");
    CUdevice device = 0;
    CUuuid uuid{};
    char bus[32] = {};
    require(cuDeviceGet(&device, 0) == CUDA_SUCCESS, "cuda-error");
    require(cuDeviceGetUuid(&uuid, device) == CUDA_SUCCESS, "cuda-error");
    require(cuDeviceGetPCIBusId(bus, sizeof bus, device) == CUDA_SUCCESS, "cuda-error");
    emit("guard.cuda_uuid", "obtained");

    unsigned domain = 0, pci_bus = 0, slot = 0, function = 0;
    int used = 0;
    require(std::sscanf(bus, "%x:%x:%x.%x%n", &domain, &pci_bus, &slot, &function, &used) == 4 &&
                bus[used] == '\0',
            "cuda-bus-id");
    char text[64];
    std::snprintf(text, sizeof text, "%04x:%02x:%02x.%x", domain, pci_bus, slot, function);
    bdf = text;
    return uuid;
}

std::string read_line(const std::string &path) {
    const std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(path.c_str(), "re"),
                                                               &std::fclose);
    char line[64] = {};
    if (!file || !std::fgets(line, sizeof line, file.get())) return {};
    line[std::strcspn(line, "\n")] = '\0';
    return line;
}

// sysfs must assign exactly one render node to the CUDA device's PCI address, numbered
// major:minor, and /dev/dri must hold that character device.
void check_render_node(const std::string &bdf, unsigned render_major, unsigned render_minor) {
    const std::string device = "/sys/bus/pci/devices/" + bdf;
    const bool nvidia = read_line(device + "/vendor") == "0x10de";
    emit("guard.pci_vendor", nvidia ? "nvidia" : "other");
    require(nvidia, "pci-vendor");

    std::vector<std::string> nodes;
    {
        const std::unique_ptr<DIR, int (*)(DIR *)> dir(opendir((device + "/drm").c_str()),
                                                       &closedir);
        require(dir != nullptr, "pci-sysfs");
        while (const dirent *entry = readdir(dir.get())) {
            const std::string_view name = entry->d_name;
            unsigned number = 0;
            if (name.substr(0, 7) == "renderD" && parse_number(name.substr(7), number))
                nodes.emplace_back(name);
        }
    }
    bool match = false;
    if (nodes.size() == 1) {
        const std::string expected =
            std::to_string(render_major) + ':' + std::to_string(render_minor);
        struct stat info{};
        match = read_line(device + "/drm/" + nodes[0] + "/dev") == expected &&
                lstat(("/dev/dri/" + nodes[0]).c_str(), &info) == 0 && S_ISCHR(info.st_mode) &&
                info.st_rdev == makedev(render_major, render_minor);
    }
    emit("guard.render_node", match ? "match" : "mismatch");
    require(match, "render-node");
}

struct Instance {
    VkInstance handle = VK_NULL_HANDLE;
    ~Instance() {
        if (handle) vkDestroyInstance(handle, nullptr);
    }
};

// Instance only, no logical device. The instance is destroyed before rendering.
void check_vulkan(const CUuuid &uuid, unsigned render_major, unsigned render_minor) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create.pApplicationInfo = &app;
    Instance instance;
    require(vkCreateInstance(&create, nullptr, &instance.handle) == VK_SUCCESS, "vk-instance");

    uint32_t count = 0;
    require(vkEnumeratePhysicalDevices(instance.handle, &count, nullptr) == VK_SUCCESS,
            "vk-enumerate");
    emit("guard.vk_device_count", std::to_string(count).c_str());
    require(count == 1, "vk-device-count");
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    require(vkEnumeratePhysicalDevices(instance.handle, &count, &physical) == VK_SUCCESS &&
                count == 1,
            "vk-enumerate");

    VkPhysicalDeviceProperties base{};
    vkGetPhysicalDeviceProperties(physical, &base);
    gate("guard.vk_vendor_nvidia", base.vendorID == 0x10de, "vk-vendor");
    // Driver properties are core in 1.2.
    require(base.apiVersion >= VK_API_VERSION_1_2, "vk-driver");

    require(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) == VK_SUCCESS,
            "vk-enumerate");
    std::vector<VkExtensionProperties> extensions(count);
    require(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()) ==
                VK_SUCCESS,
            "vk-enumerate");
    extensions.resize(count);
    const auto advertised = [&](std::string_view name) {
        for (const auto &extension : extensions)
            if (name == extension.extensionName) return true;
        return false;
    };
    const bool has_drm = advertised(VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);

    VkPhysicalDeviceDrmPropertiesEXT drm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    driver.pNext = &id;
    if (has_drm) id.pNext = &drm;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                           &driver};
    vkGetPhysicalDeviceProperties2(physical, &properties);

    gate("guard.vk_driver_nvidia_proprietary",
         driver.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY, "vk-driver");
    gate("guard.vk_device_non_cpu", base.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU,
         "vk-device-type");
    gate("guard.vk_model_a100", std::strstr(base.deviceName, "A100") != nullptr, "vk-model");
    static_assert(sizeof uuid.bytes == VK_UUID_SIZE);
    gate("guard.vk_uuid_match", std::memcmp(id.deviceUUID, uuid.bytes, VK_UUID_SIZE) == 0,
         "vk-uuid");
    if (has_drm) {
        const bool match = drm.hasRender && drm.renderMajor == render_major &&
                           drm.renderMinor == render_minor;
        emit("guard.vk_drm", match ? "match" : "mismatch");
        require(match, "vk-drm");
    } else {
        emit("guard.vk_drm", "not-advertised");
    }

    // Informational only.
    emit("guard.vk_external_memory_fd",
         advertised(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) ? "1" : "0");
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    bool compute_only = false;
    for (const auto &family : families)
        compute_only |= (family.queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) ==
                        VK_QUEUE_COMPUTE_BIT;
    emit("guard.vk_compute_only_family", compute_only ? "1" : "0");
    emit("guard.vk_nv_cuda_kernel_launch",
         advertised("VK_NV_cuda_kernel_launch") ? "1" : "0");
}

}  // namespace

int main(int argc, char **argv) {
    int status = 1;
    try {
        unsigned render_major = 0, render_minor = 0;
        if (argc != 3 || !parse_number(argv[1], render_major) ||
            !parse_number(argv[2], render_minor)) {
            status = 2;
            throw Stop{"usage"};
        }
        emit("guard.args", "ok");
        check_environment();
        std::string bdf;
        const CUuuid uuid = cuda_identity(bdf);
        check_render_node(bdf, render_major, render_minor);
        check_vulkan(uuid, render_major, render_minor);
        emit("guard.selection", "pass");

        if (render_zink(reinterpret_cast<const unsigned char *>(uuid.bytes), render_major,
                        render_minor) == 0) {
            emit("probe.result", "pass");
            return 0;
        }
        emit("probe.stop", "render");
    } catch (const Stop &stop) {
        emit("guard.stop", stop.reason);
    } catch (...) {  // messages may carry identifiers
        emit("guard.stop", "internal");
    }
    emit("probe.result", "fail");
    return status;
}
