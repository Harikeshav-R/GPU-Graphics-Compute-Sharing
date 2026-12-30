// E14 probe: ./probe L V Z E MAJOR MINOR (the assigned render node). Vulkan instance creation and
// physical-device queries only: no logical device, no EGL or GL call, no layer or instance
// extension.
//
// Stdin carries exactly the 16 raw UUID bytes of the GPU that discovery identified; the CUDA
// device must have the same ones.
//
// Stdout is exactly one JSON line with fixed keys (null when not applicable). It never carries
// a UUID, PCI address, device node or environment value. Exit 0: the row is data, whatever the
// VkResults are. Exit 2: status "guard_fail", a selection gate failed.
#include <cuda.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Stop {
    const char *reason;
};

void require(bool ok, const char *reason) {
    if (!ok) throw Stop{reason};
}

struct Matched {
    std::optional<std::string> driver_name, driver_info;
    std::optional<bool> physical_device_drm, render_advertised, render_matches;
};

struct Row {
    std::optional<int> l, v, z, e;
    bool identity_match = false;
    std::optional<int> instance_result, enumerate_result;
    std::optional<unsigned> device_count, matched_count, nvidia_count;
    std::optional<Matched> matched;
};

std::string json(bool value) { return value ? "true" : "false"; }
std::string json(int value) { return std::to_string(value); }
std::string json(unsigned value) { return std::to_string(value); }

// Driver-supplied text: anything outside printable ASCII becomes '?'.
std::string json(const std::string &value) {
    std::string out = "\"";
    for (const char c : value) {
        if (c == '"' || c == '\\') out += '\\';
        out += c >= 0x20 && c < 0x7f ? c : '?';
    }
    return out + '"';
}

template <class T>
std::string json(const std::optional<T> &value) {
    return value ? json(*value) : "null";
}

std::string json(const Matched &m) {
    return "{\"driver_name\":" + json(m.driver_name) + ",\"driver_info\":" + json(m.driver_info) +
           ",\"physical_device_drm\":" + json(m.physical_device_drm) +
           ",\"render_advertised\":" + json(m.render_advertised) +
           ",\"render_matches\":" + json(m.render_matches) + '}';
}

// reason is a fixed code, or null for status "ok".
void emit(const Row &row, const char *reason) {
    const std::string line =
        std::string("{\"schema\":\"e14.probe.v1\",\"L\":") + json(row.l) + ",\"V\":" +
        json(row.v) + ",\"Z\":" + json(row.z) + ",\"E\":" + json(row.e) + ",\"status\":" +
        (reason ? "\"guard_fail\",\"reason\":" + json(std::string(reason))
                : std::string("\"ok\",\"reason\":null")) +
        ",\"identity_match\":" + json(row.identity_match) +
        ",\"instance_result\":" + json(row.instance_result) +
        ",\"enumerate_result\":" + json(row.enumerate_result) +
        ",\"device_count\":" + json(row.device_count) +
        ",\"matched_count\":" + json(row.matched_count) +
        ",\"nvidia_count\":" + json(row.nvidia_count) + ",\"matched\":" + json(row.matched) + "}\n";
    std::fputs(line.c_str(), stdout);
    std::fflush(stdout);
}

bool parse_factor(const char *text, char max, std::optional<int> &out) {
    if (text[0] < '0' || text[0] > max || text[1] != '\0') return false;
    out = text[0] - '0';
    return true;
}

bool parse_number(std::string_view text, unsigned &out) {
    const char *end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, out);
    return ec == std::errc{} && ptr == end;
}

#define MESA_EGL "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
#define NVIDIA_EGL "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"

// The environment must be exactly what the four factors say. Set-but-empty counts as set.
void check_environment(const Row &row) {
    struct Factor {
        const char *name, *value;  // value null: the variable must be absent
    };
    const Factor factors[] = {
        {"VK_DRIVER_FILES", *row.v ? "/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json" : nullptr},
        {"MESA_LOADER_DRIVER_OVERRIDE", *row.z ? "zink" : nullptr},
        {"__EGL_VENDOR_LIBRARY_FILENAMES",
         *row.e == 0 ? nullptr : *row.e == 1 ? MESA_EGL : MESA_EGL ":" NVIDIA_EGL},
    };
    for (const auto &[name, value] : factors) {
        const char *actual = std::getenv(name);
        require(value ? actual && std::strcmp(actual, value) == 0 : !actual, "env-factor");
    }
    const char *library_path = std::getenv("LD_LIBRARY_PATH");
    require(*row.l ? library_path && *library_path : !library_path, "env-factor");

    // Diagnostics only; the runner sends it to a private stderr file.
    const char *debug = std::getenv("VK_LOADER_DEBUG");
    require(!debug || std::strcmp(debug, "error,warn") == 0, "env-forbidden");

    constexpr std::string_view kNames[] = {"LD_PRELOAD", "LD_AUDIT", "DISPLAY", "WAYLAND_DISPLAY"};
    constexpr std::string_view kPrefixes[] = {"VK_",   "__VK_",    "__EGL_",   "__GLX_",
                                              "__NV_", "EGL_",     "MESA_",    "GALLIUM_",
                                              "LIBGL_", "GBM_",    "ZINK_",    "DRI_"};
    for (char **entry = environ; *entry; ++entry) {
        const std::string_view text = *entry;
        const std::string_view name = text.substr(0, text.find('='));
        bool allowed = name == "VK_LOADER_DEBUG";
        for (const auto &factor : factors) allowed |= name == factor.name;
        if (allowed) continue;
        for (const auto forbidden : kNames) require(name != forbidden, "env-forbidden");
        for (const auto prefix : kPrefixes)
            require(name.substr(0, prefix.size()) != prefix, "env-forbidden");
    }
    const char *visible = std::getenv("CUDA_VISIBLE_DEVICES");
    require(visible && *visible, "cuda-visible-devices");
}

std::string read_line(const std::string &path) {
    const std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(path.c_str(), "re"),
                                                               &std::fclose);
    char line[64] = {};
    if (!file || !std::fgets(line, sizeof line, file.get())) return {};
    line[std::strcspn(line, "\n")] = '\0';
    return line;
}

struct Identity {
    CUuuid uuid{};
    dev_t render{};
};

using Uuid = std::array<unsigned char, 16>;

// Reads stdin to its end, which must be exactly one UUID. Never echoed.
Uuid discovered_uuid() {
    unsigned char bytes[sizeof(Uuid) + 1];  // one spare byte exposes over-long input
    std::size_t size = 0;
    while (size < sizeof bytes) {
        const ssize_t got = read(STDIN_FILENO, bytes + size, sizeof bytes - size);
        if (got == 0) break;
        require(got > 0, "uuid-input");
        size += static_cast<std::size_t>(got);
    }
    require(size == sizeof(Uuid), "uuid-input");
    Uuid uuid;
    std::memcpy(uuid.data(), bytes, uuid.size());
    return uuid;
}

// The one CUDA-visible device, which must carry the discovered UUID, and the single render node
// sysfs assigns to its PCI address, which must be an NVIDIA function and the assigned node, held
// by /dev/dri.
Identity cuda_identity(const Uuid &expected, dev_t assigned) {
    require(cuInit(0) == CUDA_SUCCESS, "cuda-error");
    int count = 0;
    require(cuDeviceGetCount(&count) == CUDA_SUCCESS, "cuda-error");
    require(count == 1, "cuda-device-count");
    Identity identity;
    CUdevice device = 0;
    char bus[32] = {};
    require(cuDeviceGet(&device, 0) == CUDA_SUCCESS, "cuda-error");
    require(cuDeviceGetUuid(&identity.uuid, device) == CUDA_SUCCESS, "cuda-error");
    static_assert(sizeof identity.uuid.bytes == sizeof(Uuid));
    require(std::memcmp(identity.uuid.bytes, expected.data(), expected.size()) == 0,
            "uuid-mismatch");
    require(cuDeviceGetPCIBusId(bus, sizeof bus, device) == CUDA_SUCCESS, "cuda-error");

    unsigned domain = 0, pci_bus = 0, slot = 0, function = 0;
    int used = 0;
    require(std::sscanf(bus, "%x:%x:%x.%x%n", &domain, &pci_bus, &slot, &function, &used) == 4 &&
                bus[used] == '\0',
            "cuda-bus-id");
    char bdf[64];
    std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%x", domain, pci_bus, slot, function);
    const std::string sysfs = std::string("/sys/bus/pci/devices/") + bdf;
    require(read_line(sysfs + "/vendor") == "0x10de", "pci-vendor");

    std::string node;
    unsigned nodes = 0;
    {
        const std::unique_ptr<DIR, int (*)(DIR *)> dir(opendir((sysfs + "/drm").c_str()),
                                                       &closedir);
        require(dir != nullptr, "pci-sysfs");
        while (const dirent *entry = readdir(dir.get())) {
            if (std::strncmp(entry->d_name, "renderD", 7) != 0) continue;
            node = entry->d_name;
            ++nodes;
        }
    }
    require(nodes == 1, "render-node");
    struct stat info{};
    const std::string number =
        std::to_string(major(assigned)) + ':' + std::to_string(minor(assigned));
    require(read_line(sysfs + "/drm/" + node + "/dev") == number &&
                lstat(("/dev/dri/" + node).c_str(), &info) == 0 && S_ISCHR(info.st_mode) &&
                info.st_rdev == assigned,
            "render-node");
    identity.render = assigned;
    return identity;
}

// Facts about the one physical device that carries the CUDA UUID. A failed extension query
// leaves the DRM fields null; the driver strings need a 1.2 device.
Matched describe(VkPhysicalDevice physical, std::uint32_t api, dev_t render) {
    Matched matched;
    std::uint32_t count = 0;
    std::vector<VkExtensionProperties> extensions;
    VkResult result = vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
    if (result == VK_SUCCESS && count) {
        extensions.resize(count);
        result = vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data());
        extensions.resize(count);
    }
    if (result == VK_SUCCESS) {
        bool found = false;
        for (const auto &extension : extensions)
            found |= std::string_view(extension.extensionName) ==
                     VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME;
        matched.physical_device_drm = found;
    }
    const bool has_drm = matched.physical_device_drm.value_or(false);
    const bool has_driver = api >= VK_API_VERSION_1_2;

    VkPhysicalDeviceDrmPropertiesEXT drm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    void **next = &properties.pNext;
    if (has_driver) {
        *next = &driver;
        next = &driver.pNext;
    }
    if (has_drm) *next = &drm;
    vkGetPhysicalDeviceProperties2(physical, &properties);

    if (has_driver) {
        matched.driver_name = driver.driverName;
        matched.driver_info = driver.driverInfo;
    }
    if (has_drm) {
        matched.render_advertised = drm.hasRender == VK_TRUE;
        if (drm.hasRender)
            matched.render_matches = drm.renderMajor == static_cast<std::int64_t>(major(render)) &&
                                     drm.renderMinor == static_cast<std::int64_t>(minor(render));
    }
    return matched;
}

// Fills the Vulkan fields. A non-success VkResult is recorded and ends the queries.
void query(VkInstance instance, const Identity &identity, Row &row) {
    std::uint32_t count = 0;
    VkResult result = vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices;
    if (result == VK_SUCCESS && count) {
        devices.resize(count);
        result = vkEnumeratePhysicalDevices(instance, &count, devices.data());
    }
    row.enumerate_result = result;
    if (result != VK_SUCCESS) return;  // VK_INCOMPLETE too: the list cannot be counted
    devices.resize(count);

    unsigned matched = 0, nvidia = 0;
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    std::uint32_t selected_api = 0;
    for (const VkPhysicalDevice physical : devices) {
        VkPhysicalDeviceProperties base{};
        vkGetPhysicalDeviceProperties(physical, &base);
        nvidia += base.vendorID == 0x10de;
        if (base.apiVersion < VK_API_VERSION_1_1) continue;  // has no device UUID to compare
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(physical, &properties);
        static_assert(sizeof identity.uuid.bytes == VK_UUID_SIZE);
        if (std::memcmp(id.deviceUUID, identity.uuid.bytes, VK_UUID_SIZE) != 0) continue;
        ++matched;
        selected = physical;
        selected_api = base.apiVersion;
    }
    row.device_count = count;
    row.matched_count = matched;
    row.nvidia_count = nvidia;
    if (matched == 1) row.matched = describe(selected, selected_api, identity.render);
}

void probe(Row &row, dev_t assigned) {
    const Identity identity = cuda_identity(discovered_uuid(), assigned);
    row.identity_match = true;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    const VkResult result = vkCreateInstance(&create, nullptr, &instance);
    row.instance_result = result;
    // After a failure the handle is indeterminate: neither used nor destroyed.
    if (result != VK_SUCCESS) return emit(row, nullptr);
    query(instance, identity, row);
    emit(row, nullptr);  // before teardown, so a crash there cannot lose the row
    vkDestroyInstance(instance, nullptr);
}

}  // namespace

int main(int argc, char **argv) {
    Row row;
    try {
        unsigned render_major = 0, render_minor = 0;
        require(argc == 7 && parse_factor(argv[1], '1', row.l) &&
                    parse_factor(argv[2], '1', row.v) && parse_factor(argv[3], '1', row.z) &&
                    parse_factor(argv[4], '2', row.e) && parse_number(argv[5], render_major) &&
                    parse_number(argv[6], render_minor),
                "usage");
        check_environment(row);
        probe(row, makedev(render_major, render_minor));
        return 0;
    } catch (const Stop &stop) {
        emit(row, stop.reason);
    } catch (...) {  // messages may carry identifiers
        emit(row, "internal");
    }
    return 2;
}
