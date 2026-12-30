// Graphics side of the E06-08 variants; the device must enable
// fragmentStoresAndAtomics, plus VK_KHR_shader_clock/shaderDeviceClock in clock mode.
//   base, clock: 1x1 attachment-less render pass, fragment writes the SSBO.
//   wide, heavy: 256x256 R32_UINT attachment, then copy into the host buffer,
//                which therefore also needs TRANSFER_DST usage.
#include "common.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSide = 256;
constexpr VkFormat kFormat = VK_FORMAT_R32_UINT;

struct PushConstants {
    uint32_t seed;
    uint32_t rounds;
};

struct State {
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer output = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;  // raster modes only, as are memory and view
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;  // SSBO modes only, as are pool and set
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule vert = VK_NULL_HANDLE;
    VkShaderModule frag = VK_NULL_HANDLE;
} s;

bool raster_mode() { return mode == Mode::wide || mode == Mode::heavy; }

uint32_t extent() { return raster_mode() ? kSide : 1; }

VkShaderModule load_shader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file ? static_cast<std::streamoff>(file.tellg()) : -1;
    if (size <= 0 || size % 4 != 0)
        throw std::runtime_error(std::string("cannot read SPIR-V: ") + path);
    std::vector<uint32_t> code(static_cast<size_t>(size) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size))
        throw std::runtime_error(std::string("short read of SPIR-V: ") + path);

    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = static_cast<size_t>(size);
    info.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(s.device, &info, nullptr, &module), "gfx vkCreateShaderModule");
    return module;
}

void create_image(VkPhysicalDevice physical) {
    VkFormatProperties format;
    vkGetPhysicalDeviceFormatProperties(physical, kFormat, &format);
    constexpr VkFormatFeatureFlags needed =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    if ((format.optimalTilingFeatures & needed) != needed)
        throw std::runtime_error("gfx: R32_UINT lacks color attachment or transfer source");

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = kFormat;
    info.extent = {kSide, kSide, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(s.device, &info, nullptr, &s.image), "gfx vkCreateImage");

    VkMemoryRequirements need;
    vkGetImageMemoryRequirements(s.device, s.image, &need);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    uint32_t type = 0;
    while (type < memory.memoryTypeCount &&
           !((need.memoryTypeBits >> type & 1) &&
             (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
        ++type;
    if (type == memory.memoryTypeCount)
        throw std::runtime_error("gfx: no device-local memory type for the attachment");
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = need.size;
    alloc.memoryTypeIndex = type;
    check(vkAllocateMemory(s.device, &alloc, nullptr, &s.memory), "gfx vkAllocateMemory");
    check(vkBindImageMemory(s.device, s.image, s.memory, 0), "gfx vkBindImageMemory");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = s.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = kFormat;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(s.device, &view, nullptr, &s.view), "gfx vkCreateImageView");
}

void create_target() {
    const bool raster = raster_mode();

    // Cleared every pass so a fragment that never ran cannot leave the previous
    // trial's value in the attachment; the pass ends ready for the copy.
    VkAttachmentDescription color{};
    color.format = kFormat;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkAttachmentReference reference{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

    VkSubpassDependency dependencies[2]{};
    // Previous trial's copy read -> this pass's layout transition and writes.
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    // Attachment writes and final transition -> copy read.
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dependencies[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    if (raster) {
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &reference;
        pass.attachmentCount = 1;
        pass.pAttachments = &color;
        pass.dependencyCount = 2;
        pass.pDependencies = dependencies;
    }
    check(vkCreateRenderPass(s.device, &pass, nullptr, &s.render_pass), "gfx vkCreateRenderPass");

    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = s.render_pass;
    fb.attachmentCount = raster ? 1 : 0;
    fb.pAttachments = raster ? &s.view : nullptr;
    fb.width = extent();
    fb.height = extent();
    fb.layers = 1;
    check(vkCreateFramebuffer(s.device, &fb, nullptr, &s.framebuffer), "gfx vkCreateFramebuffer");
}

void create_descriptors() {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout.bindingCount = 1;
    layout.pBindings = &binding;
    check(vkCreateDescriptorSetLayout(s.device, &layout, nullptr, &s.set_layout),
          "gfx vkCreateDescriptorSetLayout");

    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    check(vkCreateDescriptorPool(s.device, &pool, nullptr, &s.pool), "gfx vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = s.pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &s.set_layout;
    check(vkAllocateDescriptorSets(s.device, &alloc, &s.set), "gfx vkAllocateDescriptorSets");

    VkDescriptorBufferInfo buffer{s.output, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = s.set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer;
    vkUpdateDescriptorSets(s.device, 1, &write, 0, nullptr);
}

void create_pipeline() {
    const bool raster = raster_mode();
    VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = raster ? 0 : 1;
    layout.pSetLayouts = raster ? nullptr : &s.set_layout;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(s.device, &layout, nullptr, &s.pipeline_layout),
          "gfx vkCreatePipelineLayout");

    s.vert = load_shader("base.vert.spv");
    s.frag = load_shader(raster                 ? "wide.frag.spv"
                         : mode == Mode::clock ? "clock.frag.spv"
                                                : "base.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = s.vert;
    stages[0].pName = "main";
    stages[1] = stages[0];
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = s.frag;

    VkPipelineVertexInputStateCreateInfo vertex_input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    const float side = static_cast<float>(extent());
    const VkViewport viewport{0.0f, 0.0f, side, side, 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, {extent(), extent()}};
    VkPipelineViewportStateCreateInfo viewports{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewports.viewportCount = 1;
    viewports.pViewports = &viewport;
    viewports.scissorCount = 1;
    viewports.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo rasterization{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    rasterization.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState blend_attachment{};
    blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &blend_attachment;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewports;
    info.pRasterizationState = &rasterization;
    info.pMultisampleState = &multisample;
    info.pColorBlendState = raster ? &blend : nullptr;
    info.layout = s.pipeline_layout;
    info.renderPass = s.render_pass;
    check(vkCreateGraphicsPipelines(s.device, VK_NULL_HANDLE, 1, &info, nullptr, &s.pipeline),
          "gfx vkCreateGraphicsPipelines");
}

}  // namespace

void gfx_init(VkPhysicalDevice physical, VkDevice device, VkBuffer output) {
    s.device = device;
    s.output = output;
    if (raster_mode()) create_image(physical);
    create_target();
    if (!raster_mode()) create_descriptors();
    create_pipeline();
}

void gfx_record(VkCommandBuffer cmd, uint32_t seed, uint32_t rounds) {
    const bool raster = raster_mode();
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = s.render_pass;
    begin.framebuffer = s.framebuffer;
    begin.renderArea = {{0, 0}, {extent(), extent()}};
    VkClearValue clear{};
    clear.color.uint32[0] = ~seed;
    begin.clearValueCount = raster ? 1 : 0;
    begin.pClearValues = raster ? &clear : nullptr;
    vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.pipeline);
    if (!raster)
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.pipeline_layout, 0, 1,
                                &s.set, 0, nullptr);
    const PushConstants constants{seed, rounds};
    vkCmdPushConstants(cmd, s.pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(constants),
                       &constants);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    if (raster) {
        // Tightly packed rows: word index y*256+x. The host's barrier makes the
        // transfer write visible to host reads.
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kSide, kSide, 1};
        vkCmdCopyImageToBuffer(cmd, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.output, 1,
                               &region);
    }
}

void gfx_destroy() {
    if (s.device == VK_NULL_HANDLE) return;
    vkDestroyPipeline(s.device, s.pipeline, nullptr);
    vkDestroyShaderModule(s.device, s.frag, nullptr);
    vkDestroyShaderModule(s.device, s.vert, nullptr);
    vkDestroyPipelineLayout(s.device, s.pipeline_layout, nullptr);
    vkDestroyDescriptorPool(s.device, s.pool, nullptr);
    vkDestroyDescriptorSetLayout(s.device, s.set_layout, nullptr);
    vkDestroyFramebuffer(s.device, s.framebuffer, nullptr);
    vkDestroyRenderPass(s.device, s.render_pass, nullptr);
    vkDestroyImageView(s.device, s.view, nullptr);
    vkDestroyImage(s.device, s.image, nullptr);
    vkFreeMemory(s.device, s.memory, nullptr);
    s = State{};
}
