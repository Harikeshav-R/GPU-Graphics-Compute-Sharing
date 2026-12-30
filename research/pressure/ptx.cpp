// E09 compute side: launches ../domain/wide.cu (built to wide.ptx) through the provisional
// VK_NV_cuda_kernel_launch. The device must enable the extension, cudaKernelLaunchFeatures
// and bufferDeviceAddress. wide.ptx is read from the working directory.
//
// Each row launches `blocks` x 256 threads and writes blocks * 256 words to output.
// `shared` is VkCudaLaunchInfoNV::sharedMemBytes, the dynamic shared memory per block; the
// kernel declares no static shared memory and never touches it. The host passes 0 or 49152:
// 48 KiB is CUDA's per-block limit without an opt-in (static + dynamic), and this extension
// has no opt-in call. It is a reservation that can only constrain how many blocks an SM
// holds at once; the occupancy actually reached is not observed.
#include "common.hpp"

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

VkDevice g_device = VK_NULL_HANDLE;
VkCudaModuleNV g_module = VK_NULL_HANDLE;
VkCudaFunctionNV g_function = VK_NULL_HANDLE;
VkDeviceAddress g_output = 0;
PFN_vkCmdCudaLaunchKernelNV g_launch = nullptr;
PFN_vkDestroyCudaModuleNV g_destroy_module = nullptr;
PFN_vkDestroyCudaFunctionNV g_destroy_function = nullptr;

template <class F>
F load(VkDevice device, const char *name)
{
    F f = reinterpret_cast<F>(vkGetDeviceProcAddr(device, name));
    if (!f)
        throw std::runtime_error(std::string("missing device function ") + name);
    return f;
}

} // namespace

void ptx_init(VkDevice device, VkBuffer output)
{
    const auto create_module = load<PFN_vkCreateCudaModuleNV>(device, "vkCreateCudaModuleNV");
    const auto create_function = load<PFN_vkCreateCudaFunctionNV>(device, "vkCreateCudaFunctionNV");
    g_launch = load<PFN_vkCmdCudaLaunchKernelNV>(device, "vkCmdCudaLaunchKernelNV");
    g_destroy_module = load<PFN_vkDestroyCudaModuleNV>(device, "vkDestroyCudaModuleNV");
    g_destroy_function = load<PFN_vkDestroyCudaFunctionNV>(device, "vkDestroyCudaFunctionNV");
    g_device = device;

    std::ifstream file("wide.ptx", std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open wide.ptx");
    const std::string ptx{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (file.bad() || ptx.empty())
        throw std::runtime_error("cannot read wide.ptx");

    VkCudaModuleCreateInfoNV module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV;
    module_info.dataSize = ptx.size() + 1; // PTX text is passed with its terminating NUL
    module_info.pData = ptx.c_str();
    check(create_module(device, &module_info, nullptr, &g_module), "vkCreateCudaModuleNV");

    VkCudaFunctionCreateInfoNV function_info{};
    function_info.sType = VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV;
    function_info.module = g_module;
    function_info.pName = "chain";
    check(create_function(device, &function_info, nullptr, &g_function), "vkCreateCudaFunctionNV");

    VkBufferDeviceAddressInfo address_info{};
    address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address_info.buffer = output;
    g_output = vkGetBufferDeviceAddress(device, &address_info);
    if (!g_output)
        throw std::runtime_error("vkGetBufferDeviceAddress returned 0");
}

void ptx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds, uint32_t blocks,
                uint32_t shared)
{
    // One pointer per kernel parameter, each to the argument's value (cuLaunchKernel
    // convention). The values are consumed before the record call returns.
    const void *const params[] = {&g_output, &seed, &rounds};

    VkCudaLaunchInfoNV info{};
    info.sType = VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV;
    info.function = g_function;
    info.gridDimX = blocks;
    info.gridDimY = info.gridDimZ = 1;
    info.blockDimX = 256;
    info.blockDimY = info.blockDimZ = 1;
    info.sharedMemBytes = shared;
    info.paramCount = std::size(params);
    info.pParams = params;
    g_launch(cmd, &info);
}

void ptx_destroy()
{
    if (g_function)
        g_destroy_function(g_device, g_function, nullptr);
    if (g_module)
        g_destroy_module(g_device, g_module, nullptr);
    g_function = VK_NULL_HANDLE;
    g_module = VK_NULL_HANDLE;
}
