// Graphics side of E09: the domain wide raster at width x width, width 64 or 256,
// with the readback (layout transition, copy, host barrier) split by Path:
//   Inline      draw: render, transition, copy, host barrier   readback: empty
//   Transition  draw: render, transition                       readback: copy, host barrier
//   Deferred    draw: render                                   readback: transition, copy, host barrier
// The host must submit draw before readback on the same queue; the barriers order
// across the two command buffers by submission order, with or without a fence between.
// The output buffer holds width*width words, row major, and needs TRANSFER_DST usage.
#include "common.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWidths[2] = {64, 256};
constexpr VkFormat kFormat = VK_FORMAT_R32_UINT;

struct PushConstants {
    uint32_t seed;
    uint32_t rounds;
};

struct Target {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
};

struct State {
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer output = VK_NULL_HANDLE;
    Target targets[2];  // parallel to kWidths
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule vert = VK_NULL_HANDLE;
    VkShaderModule frag = VK_NULL_HANDLE;
} s;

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

// Every path renders with this pass: the attachment is stored and left in
// COLOR_ATTACHMENT_OPTIMAL, so the transition for the copy is always an explicit barrier.
void create_render_pass() {
    // Cleared every pass so a fragment that never ran cannot leave the previous
    // trial's value in the attachment.
    VkAttachmentDescription color{};
    color.format = kFormat;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const VkAttachmentReference reference{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;

    // Previous trial's writes, transition and copy read -> this pass's transition and writes.
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.srcStageMask =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    dependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.attachmentCount = 1;
    pass.pAttachments = &color;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    pass.dependencyCount = 1;
    pass.pDependencies = &dependency;
    check(vkCreateRenderPass(s.device, &pass, nullptr, &s.render_pass), "gfx vkCreateRenderPass");
}

void create_target(const VkPhysicalDeviceMemoryProperties& memory, uint32_t width, Target& t) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = kFormat;
    info.extent = {width, width, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(s.device, &info, nullptr, &t.image), "gfx vkCreateImage");

    VkMemoryRequirements need;
    vkGetImageMemoryRequirements(s.device, t.image, &need);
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
    check(vkAllocateMemory(s.device, &alloc, nullptr, &t.memory), "gfx vkAllocateMemory");
    check(vkBindImageMemory(s.device, t.image, t.memory, 0), "gfx vkBindImageMemory");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = t.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = kFormat;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(s.device, &view, nullptr, &t.view), "gfx vkCreateImageView");

    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = s.render_pass;
    fb.attachmentCount = 1;
    fb.pAttachments = &t.view;
    fb.width = width;
    fb.height = width;
    fb.layers = 1;
    check(vkCreateFramebuffer(s.device, &fb, nullptr, &t.framebuffer), "gfx vkCreateFramebuffer");
}

// One pipeline for both widths: viewport and scissor are dynamic.
void create_pipeline() {
    VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(s.device, &layout, nullptr, &s.pipeline_layout),
          "gfx vkCreatePipelineLayout");

    s.vert = load_shader("../domain/base.vert.spv");
    s.frag = load_shader("../domain/wide.frag.spv");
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

    VkPipelineViewportStateCreateInfo viewports{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewports.viewportCount = 1;
    viewports.scissorCount = 1;
    const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;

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
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = s.pipeline_layout;
    info.renderPass = s.render_pass;
    check(vkCreateGraphicsPipelines(s.device, VK_NULL_HANDLE, 1, &info, nullptr, &s.pipeline),
          "gfx vkCreateGraphicsPipelines");
}

// Attachment writes -> copy read, including the layout transition. As a command-buffer
// barrier it also covers a draw or copy in a later command buffer on the same queue.
void record_transition(VkCommandBuffer cmd, VkImage image) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// Tightly packed rows: word index y*width+x. Ends with the transfer write -> host read barrier.
void record_copy(VkCommandBuffer cmd, VkImage image, uint32_t width) {
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, width, 1};
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.output, 1, &region);

    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = s.output;
    barrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                         nullptr, 1, &barrier, 0, nullptr);
}

}  // namespace

void gfx_init(VkPhysicalDevice physical, VkDevice device, VkBuffer output) {
    s.device = device;
    s.output = output;

    VkFormatProperties format;
    vkGetPhysicalDeviceFormatProperties(physical, kFormat, &format);
    constexpr VkFormatFeatureFlags needed =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    if ((format.optimalTilingFeatures & needed) != needed)
        throw std::runtime_error("gfx: R32_UINT lacks color attachment or transfer source");

    create_render_pass();
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (int i = 0; i < 2; ++i) create_target(memory, kWidths[i], s.targets[i]);
    create_pipeline();
}

void gfx_record(VkCommandBuffer draw, VkCommandBuffer readback, uint32_t seed, uint32_t rounds,
                uint32_t width, Path path) {
    if (width != kWidths[0] && width != kWidths[1])
        throw std::runtime_error("gfx: width must be 64 or 256");
    const Target& target = s.targets[width == kWidths[0] ? 0 : 1];

    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = s.render_pass;
    begin.framebuffer = target.framebuffer;
    begin.renderArea = {{0, 0}, {width, width}};
    VkClearValue clear{};
    clear.color.uint32[0] = ~seed;
    begin.clearValueCount = 1;
    begin.pClearValues = &clear;
    vkCmdBeginRenderPass(draw, &begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(draw, VK_PIPELINE_BIND_POINT_GRAPHICS, s.pipeline);
    const float side = static_cast<float>(width);
    const VkViewport viewport{0.0f, 0.0f, side, side, 0.0f, 1.0f};
    vkCmdSetViewport(draw, 0, 1, &viewport);
    vkCmdSetScissor(draw, 0, 1, &begin.renderArea);
    const PushConstants constants{seed, rounds};
    vkCmdPushConstants(draw, s.pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(constants),
                       &constants);
    vkCmdDraw(draw, 3, 1, 0, 0);
    vkCmdEndRenderPass(draw);

    switch (path) {
        case Path::Inline:
            record_transition(draw, target.image);
            record_copy(draw, target.image, width);
            break;
        case Path::Transition:
            record_transition(draw, target.image);
            record_copy(readback, target.image, width);
            break;
        case Path::Deferred:
            record_transition(readback, target.image);
            record_copy(readback, target.image, width);
            break;
    }
}

void gfx_destroy() {
    if (s.device == VK_NULL_HANDLE) return;
    vkDestroyPipeline(s.device, s.pipeline, nullptr);
    vkDestroyShaderModule(s.device, s.frag, nullptr);
    vkDestroyShaderModule(s.device, s.vert, nullptr);
    vkDestroyPipelineLayout(s.device, s.pipeline_layout, nullptr);
    for (const Target& t : s.targets) {
        vkDestroyFramebuffer(s.device, t.framebuffer, nullptr);
        vkDestroyImageView(s.device, t.view, nullptr);
        vkDestroyImage(s.device, t.image, nullptr);
        vkFreeMemory(s.device, t.memory, nullptr);
    }
    vkDestroyRenderPass(s.device, s.render_pass, nullptr);
    s = State{};
}