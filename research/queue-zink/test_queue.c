/* CPU-only tests of e18_queue.h against a fabricated dispatch table. No loader
 * and no Vulkan library: handles are sentinels. CHECK does not depend on NDEBUG.
 */
#include <stdio.h>
#include <string.h>

#include "e18_queue.h"

static unsigned checks, failures;
static const char *scenario = "";

#define CHECK(cond) check((cond), #cond, __LINE__)

static void check(bool ok, const char *what, int line)
{
   checks++;
   if (!ok) {
      failures++;
      fprintf(stderr, "test_queue.c:%d [%s]: %s\n", line, scenario, what);
   }
}

#define PDEV ((VkPhysicalDevice)(uintptr_t)0x1000)
#define DEVICE ((VkDevice)(uintptr_t)0x2000)
#define QUEUE_PTX ((VkQueue)(uintptr_t)0x3000)
#define QUEUE_WRONG ((VkQueue)(uintptr_t)0x4000)
#define CUDA VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME

#define GFX (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)
#define COMP (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)
#define XFER (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT)
/* compute-only that can also serve as base's sparse family */
#define SCOMP (COMP | VK_QUEUE_SPARSE_BINDING_BIT)

#define BIG (E18_MAX_DEVICE_EXTENSIONS + 1u)

static struct {
   /* device extensions: `cuda_at` entries from the end carry the CUDA name */
   uint32_t ext_count, ext_second_count, cuda_copies, cuda_revision;
   const char *cuda_name;
   VkResult ext_result[2];
   VkBool32 feature;
   VkQueueFamilyProperties families[E18_MAX_FAMILIES + 1];
   uint32_t family_count, family_second_count;
   unsigned ext_calls, feature_calls, family_calls, queue_calls;
   bool queue_silent;
   uint32_t want_family, want_index;
} fake;

static VkResult VKAPI_CALL fake_extensions(VkPhysicalDevice pdev, const char *layer,
                                           uint32_t *count, VkExtensionProperties *out)
{
   fake.ext_calls++;
   CHECK(pdev == PDEV);
   CHECK(layer == NULL);
   if (!out) {
      *count = fake.ext_count;
      return fake.ext_result[0];
   }
   const uint32_t n = fake.ext_second_count < *count ? fake.ext_second_count : *count;
   for (uint32_t i = 0; i < n; i++) {
      memset(&out[i], 0, sizeof(out[i]));
      const bool cuda = i + fake.cuda_copies >= n;
      snprintf(out[i].extensionName, sizeof(out[i].extensionName), "%s",
               cuda ? fake.cuda_name : "VK_EXT_filler");
      out[i].specVersion = cuda ? fake.cuda_revision : 1;
   }
   *count = n;
   return fake.ext_result[1];
}

static void VKAPI_CALL fake_features(VkPhysicalDevice pdev, VkPhysicalDeviceFeatures2 *f)
{
   fake.feature_calls++;
   CHECK(pdev == PDEV);
   CHECK(f->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
   VkPhysicalDeviceCudaKernelLaunchFeaturesNV *cuda = f->pNext;
   CHECK(cuda && cuda->sType ==
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV);
   if (!cuda)
      return;
   /* a fresh struct: nothing stale may satisfy the query */
   CHECK(cuda->cudaKernelLaunchFeatures == VK_FALSE);
   CHECK(cuda->pNext == NULL);
   if (fake.feature)
      cuda->cudaKernelLaunchFeatures = VK_TRUE;
}

static void VKAPI_CALL fake_families(VkPhysicalDevice pdev, uint32_t *count,
                                     VkQueueFamilyProperties *out)
{
   fake.family_calls++;
   CHECK(pdev == PDEV);
   if (!out) {
      *count = fake.family_count;
      return;
   }
   const uint32_t n = fake.family_second_count < *count ? fake.family_second_count : *count;
   memcpy(out, fake.families, n * sizeof(*out));
   *count = n;
}

static void VKAPI_CALL fake_get_queue(VkDevice device, uint32_t family, uint32_t index,
                                      VkQueue *queue)
{
   fake.queue_calls++;
   if (fake.queue_silent)
      return;
   *queue = device == DEVICE && family == fake.want_family && index == fake.want_index
               ? QUEUE_PTX
               : QUEUE_WRONG;
}

static const struct e18_dispatch api = {fake_extensions, fake_features, fake_families};

/* Zink's shape of request: graphics family plus, optionally, a sparse family. */
static float gfx_priority, sparse_priority;
static VkDeviceQueueCreateInfo base_queues[3];
static const char *base_names[E18_MAX_ENABLED_EXTENSIONS + 1];
static VkPhysicalDeviceFeatures2 features2;
static VkPhysicalDeviceVulkan12Features vulkan12;
static VkPhysicalDeviceVulkan11Features vulkan11;
static VkDeviceCreateInfo base;
static struct e18_plan plan;

static void set_families(const VkQueueFlags *flags, const uint32_t *counts, uint32_t n)
{
   memset(fake.families, 0, sizeof(fake.families));
   for (uint32_t i = 0; i < n; i++) {
      fake.families[i].queueFlags = flags[i];
      fake.families[i].queueCount = counts[i];
   }
   fake.family_count = fake.family_second_count = n;
}

#define FAMILIES(flags, counts)                                                    \
   set_families(flags, counts, (uint32_t)(sizeof(flags) / sizeof((flags)[0])))

/* The family list observed on the A100 in E07 and E12. */
static const VkQueueFlags a100_flags[] = {0xf, 0xc, 0xe, 0x2c, 0x10c};
static const uint32_t a100_counts[] = {16, 2, 8, 5, 1};

static void set_queue(uint32_t slot, uint32_t family, const float *priority)
{
   base_queues[slot] = (VkDeviceQueueCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = priority,
   };
}

static void reset(const char *name)
{
   scenario = name;
   memset(&fake, 0, sizeof(fake));
   fake.ext_count = fake.ext_second_count = 3;
   fake.cuda_copies = 1;
   fake.cuda_revision = VK_NV_CUDA_KERNEL_LAUNCH_SPEC_VERSION;
   fake.cuda_name = CUDA;
   fake.feature = VK_TRUE;
   FAMILIES(a100_flags, a100_counts);

   /* distinct non-zero values show which priority is copied where */
   gfx_priority = 0.25f;
   sparse_priority = 0.5f;
   set_queue(0, 0, &gfx_priority);
   set_queue(1, 4, &sparse_priority);
   set_queue(2, 1, &sparse_priority);

   base_names[0] = "VK_KHR_swapchain";
   base_names[1] = "VK_EXT_robustness2";

   vulkan11 = (VkPhysicalDeviceVulkan11Features){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
   };
   vulkan12 = (VkPhysicalDeviceVulkan12Features){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &vulkan11,
      .bufferDeviceAddress = VK_TRUE,
   };
   features2 = (VkPhysicalDeviceFeatures2){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vulkan12,
   };
   base = (VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features2,
      .queueCreateInfoCount = 2,
      .pQueueCreateInfos = base_queues,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = base_names,
   };
   /* stale bytes in caller storage must not matter */
   memset(&plan, 0xff, sizeof(plan));
}

/* Runs e18_prepare and checks that nothing it was given changed. */
static bool prepare(void)
{
   VkDeviceCreateInfo info;
   VkDeviceQueueCreateInfo queues[3];
   const char *names[E18_MAX_ENABLED_EXTENSIONS + 1];
   VkPhysicalDeviceFeatures2 f2;
   VkPhysicalDeviceVulkan12Features v12;
   VkPhysicalDeviceVulkan11Features v11;
   const float gfx = gfx_priority, sparse = sparse_priority;
   /* memcpy keeps padding, so the memcmp below is exact */
   memcpy(&info, &base, sizeof(info));
   memcpy(&f2, &features2, sizeof(f2));
   memcpy(&v12, &vulkan12, sizeof(v12));
   memcpy(&v11, &vulkan11, sizeof(v11));
   memcpy(queues, base_queues, sizeof(queues));
   memcpy(names, base_names, sizeof(names));

   const bool ok = e18_prepare(&api, PDEV, &base, &plan);

   CHECK(memcmp(&base, &info, sizeof(info)) == 0);
   CHECK(memcmp(base_queues, queues, sizeof(queues)) == 0);
   CHECK(memcmp(base_names, names, sizeof(names)) == 0);
   CHECK(memcmp(&features2, &f2, sizeof(f2)) == 0);
   CHECK(memcmp(&vulkan12, &v12, sizeof(v12)) == 0);
   CHECK(memcmp(&vulkan11, &v11, sizeof(v11)) == 0);
   CHECK(gfx_priority == gfx && sparse_priority == sparse);
   CHECK(fake.queue_calls == 0);
   return ok;
}

/* Refused from the create info alone, before any physical-device query. */
static void refused_early(void)
{
   CHECK(!prepare());
   CHECK(fake.ext_calls == 0 && fake.feature_calls == 0 && fake.family_calls == 0);
}

static bool same_queue(const VkDeviceQueueCreateInfo *a, const VkDeviceQueueCreateInfo *b)
{
   return a->sType == b->sType && a->pNext == b->pNext && a->flags == b->flags &&
          a->queueFamilyIndex == b->queueFamilyIndex &&
          a->queueCount == b->queueCount && a->pQueuePriorities == b->pQueuePriorities;
}

/* The added queue is its own entry, after base's entries copied verbatim. */
static void check_appended(uint32_t family)
{
   const uint32_t n = base.queueCreateInfoCount;
   CHECK(plan.family == family && plan.index == 0);
   CHECK(plan.info.queueCreateInfoCount == n + 1);
   CHECK(plan.info.pQueueCreateInfos == plan.queues);
   for (uint32_t i = 0; i < n; i++)
      CHECK(same_queue(&plan.queues[i], &base_queues[i]));
   const VkDeviceQueueCreateInfo *q = &plan.queues[n];
   CHECK(q->sType == VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
   CHECK(q->pNext == NULL && q->flags == 0);
   CHECK(q->queueFamilyIndex == family && q->queueCount == 1);
   CHECK(q->pQueuePriorities == plan.priorities && plan.priorities[0] == gfx_priority);
}

static void test_mode(void)
{
   scenario = "mode";
   CHECK(e18_mode(NULL) == E18_OFF);
   CHECK(e18_mode("1") == E18_ON);
   const char *bad[] = {"", "0", "2", "11", "1 ", " 1", "true"};
   for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
      CHECK(e18_mode(bad[i]) == E18_INVALID);
}

static void test_request(void)
{
   reset("observed A100 families");
   static VkPhysicalDeviceFeatures enabled;
   base.pEnabledFeatures = &enabled;
   CHECK(prepare());
   check_appended(2);
   CHECK(plan.info.sType == base.sType && plan.info.flags == base.flags);
   CHECK(plan.info.pEnabledFeatures == &enabled);
   /* feature struct leads; base's chain follows by identity */
   CHECK(plan.info.pNext == &plan.cuda);
   CHECK(plan.cuda.sType ==
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV);
   CHECK(plan.cuda.cudaKernelLaunchFeatures == VK_TRUE);
   CHECK(plan.cuda.pNext == &features2);
   CHECK(plan.info.enabledExtensionCount == 3);
   CHECK(plan.info.ppEnabledExtensionNames == plan.names);
   CHECK(plan.names[0] == base_names[0] && plan.names[1] == base_names[1]);
   CHECK(strcmp(plan.names[2], CUDA) == 0);
   CHECK(fake.feature_calls == 1 && fake.ext_calls == 2 && fake.family_calls == 2);

   reset("name already listed");
   static char listed[] = CUDA; /* equal text, different pointer */
   base_names[1] = listed;
   CHECK(prepare());
   CHECK(plan.info.enabledExtensionCount == 2);
   CHECK(plan.names[0] == base_names[0] && plan.names[1] == listed);

   reset("no base names");
   base.enabledExtensionCount = 0;
   base.ppEnabledExtensionNames = NULL;
   CHECK(prepare());
   CHECK(plan.info.enabledExtensionCount == 1 && strcmp(plan.names[0], CUDA) == 0);

   reset("one base queue");
   base.queueCreateInfoCount = 1;
   CHECK(prepare());
   check_appended(2);

   reset("name capacity");
   for (uint32_t i = 0; i < E18_MAX_ENABLED_EXTENSIONS; i++)
      base_names[i] = "VK_EXT_filler";
   base.enabledExtensionCount = E18_MAX_ENABLED_EXTENSIONS - 1;
   CHECK(prepare());
   CHECK(plan.info.enabledExtensionCount == E18_MAX_ENABLED_EXTENSIONS);
   CHECK(strcmp(plan.names[E18_MAX_ENABLED_EXTENSIONS - 1], CUDA) == 0);
   CHECK(plan.family == 2 && plan.index == 0);
   fake.ext_calls = fake.feature_calls = fake.family_calls = 0;
   base.enabledExtensionCount = E18_MAX_ENABLED_EXTENSIONS;
   refused_early();
}

static void test_queue_selection(void)
{
   reset("sparse is the compute family");
   set_queue(1, 2, &sparse_priority);
   CHECK(prepare());
   CHECK(plan.family == 2 && plan.index == 1);
   CHECK(plan.info.queueCreateInfoCount == 2);
   CHECK(plan.info.pQueueCreateInfos == plan.queues);
   CHECK(same_queue(&plan.queues[0], &base_queues[0]));
   CHECK(plan.queues[1].queueFamilyIndex == 2 && plan.queues[1].queueCount == 2);
   CHECK(plan.queues[1].pQueuePriorities == plan.priorities);
   CHECK(plan.priorities[0] == gfx_priority && plan.priorities[1] == gfx_priority);

   static const VkQueueFlags two_flags[] = {GFX, SCOMP, COMP};
   static const uint32_t two_counts[] = {1, 1, 1};
   reset("saturated family skipped for a later one");
   FAMILIES(two_flags, two_counts);
   set_queue(1, 1, &sparse_priority);
   CHECK(prepare());
   check_appended(2);

   reset("saturated only compute family");
   FAMILIES(two_flags, two_counts);
   fake.family_count = fake.family_second_count = 2;
   set_queue(1, 1, &sparse_priority);
   CHECK(!prepare());

   static const VkQueueFlags order_flags[] = {XFER, COMP, COMP, GFX, COMP};
   static const uint32_t order_counts[] = {1, 0, 2, 1, 2};
   reset("first usable family, graphics not first");
   FAMILIES(order_flags, order_counts);
   base.queueCreateInfoCount = 1;
   set_queue(0, 3, &gfx_priority);
   CHECK(prepare());
   check_appended(2);

   static const VkQueueFlags none_flags[] = {
      GFX, XFER, VK_QUEUE_VIDEO_DECODE_BIT_KHR | XFER, GFX};
   static const uint32_t none_counts[] = {16, 2, 5, 8};
   reset("no compute-only family");
   FAMILIES(none_flags, none_counts);
   base.queueCreateInfoCount = 1;
   CHECK(!prepare());

   reset("first base family without graphics");
   fake.families[0].queueFlags = SCOMP;
   CHECK(!prepare());

   reset("only base family without graphics");
   base.queueCreateInfoCount = 1;
   fake.families[0].queueFlags = SCOMP;
   CHECK(!prepare());

   reset("base order swapped");
   set_queue(0, 4, &sparse_priority);
   set_queue(1, 0, &gfx_priority);
   CHECK(!prepare());

   reset("second base family without sparse binding");
   fake.families[4].queueFlags = VK_QUEUE_TRANSFER_BIT;
   CHECK(!prepare());

   reset("compute-only second base family without sparse binding");
   set_queue(1, 2, &sparse_priority);
   fake.families[2].queueFlags = COMP;
   CHECK(!prepare());

   reset("base family out of range");
   set_queue(1, 5, &sparse_priority);
   CHECK(!prepare());

   reset("base family without queues");
   fake.families[4].queueCount = 0;
   CHECK(!prepare());

   reset("no families");
   fake.family_count = fake.family_second_count = 0;
   CHECK(!prepare());

   reset("family count changed");
   base.queueCreateInfoCount = 1;
   fake.family_second_count = 4;
   CHECK(!prepare());

   static VkQueueFlags many_flags[E18_MAX_FAMILIES + 1];
   static uint32_t many_counts[E18_MAX_FAMILIES + 1];
   for (uint32_t i = 0; i <= E18_MAX_FAMILIES; i++) {
      many_flags[i] = XFER;
      many_counts[i] = 1;
   }
   many_flags[0] = GFX;
   many_flags[E18_MAX_FAMILIES - 1] = COMP;
   reset("family capacity");
   set_families(many_flags, many_counts, E18_MAX_FAMILIES);
   CHECK(prepare());
   check_appended(E18_MAX_FAMILIES - 1);

   reset("too many families");
   set_families(many_flags, many_counts, E18_MAX_FAMILIES + 1);
   CHECK(!prepare());
}

static void test_support(void)
{
   reset("extension absent");
   fake.cuda_name = CUDA "_2";
   CHECK(!prepare());
   reset("extension listed twice");
   fake.cuda_copies = 2;
   CHECK(!prepare());
   for (uint32_t revision = 1; revision <= 3; revision += 2) {
      reset("wrong revision");
      fake.cuda_revision = revision;
      CHECK(!prepare());
   }
   reset("count query fails");
   fake.ext_result[0] = VK_ERROR_OUT_OF_HOST_MEMORY;
   CHECK(!prepare());
   reset("list query fails");
   fake.ext_result[1] = VK_ERROR_OUT_OF_HOST_MEMORY;
   CHECK(!prepare());
   reset("list incomplete");
   fake.ext_result[1] = VK_INCOMPLETE;
   CHECK(!prepare());
   reset("list shrank");
   fake.ext_second_count = 2;
   CHECK(!prepare());
   reset("no extensions");
   fake.ext_count = fake.ext_second_count = 0;
   CHECK(!prepare());
   reset("extension capacity");
   fake.ext_count = fake.ext_second_count = E18_MAX_DEVICE_EXTENSIONS;
   CHECK(prepare());
   reset("too many extensions");
   fake.ext_count = fake.ext_second_count = BIG;
   CHECK(!prepare());
   reset("feature false");
   fake.feature = VK_FALSE;
   CHECK(!prepare());
}

static void test_malformed_queues(void)
{
   reset("no queues");
   base.queueCreateInfoCount = 0;
   refused_early();
   reset("three queues");
   base.queueCreateInfoCount = 3;
   refused_early();
   reset("null queue array");
   base.pQueueCreateInfos = NULL;
   CHECK(!e18_prepare(&api, PDEV, &base, &plan));
   CHECK(fake.ext_calls == 0);
   for (uint32_t slot = 0; slot < 2; slot++) {
      reset("queue sType");
      base_queues[slot].sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
      refused_early();
      reset("queue pNext");
      base_queues[slot].pNext = &vulkan11;
      refused_early();
      reset("queue flags");
      base_queues[slot].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
      refused_early();
      reset("queue count zero");
      base_queues[slot].queueCount = 0;
      refused_early();
      reset("queue count two");
      base_queues[slot].queueCount = 2;
      refused_early();
      reset("queue priority missing");
      base_queues[slot].pQueuePriorities = NULL;
      refused_early();
   }
   reset("repeated family");
   set_queue(1, 0, &sparse_priority);
   refused_early();
   reset("null name array");
   base.ppEnabledExtensionNames = NULL;
   CHECK(!e18_prepare(&api, PDEV, &base, &plan));
   CHECK(fake.ext_calls == 0);
   reset("null name");
   base_names[1] = NULL;
   refused_early();
}

static void test_chain(void)
{
   reset("no chain");
   base.pNext = NULL;
   refused_early();
   reset("no Vulkan 1.2 features");
   features2.pNext = &vulkan11;
   refused_early();
   reset("bufferDeviceAddress off");
   vulkan12.bufferDeviceAddress = VK_FALSE;
   refused_early();
   reset("Vulkan 1.2 features twice");
   /* static: the chain globals keep these addresses until the next reset */
   static VkPhysicalDeviceVulkan12Features second;
   second = vulkan12;
   second.pNext = NULL;
   vulkan11.pNext = &second;
   refused_early();

   const VkStructureType forbidden[] = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT,
   };
   for (size_t i = 0; i < sizeof(forbidden) / sizeof(forbidden[0]); i++) {
      reset("forbidden chain struct");
      static VkBaseOutStructure extra;
      extra = (VkBaseOutStructure){.sType = forbidden[i]};
      vulkan11.pNext = &extra;
      refused_early();
   }

   reset("cyclic chain");
   static VkBaseOutStructure loop = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
   loop.pNext = &loop;
   vulkan11.pNext = &loop;
   refused_early();

   /* features2, vulkan12, vulkan11, then fillers */
   static VkBaseOutStructure fill[E18_MAX_CHAIN - 2];
   for (size_t i = 0; i < E18_MAX_CHAIN - 2; i++) {
      fill[i].sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
      fill[i].pNext = i + 1 < E18_MAX_CHAIN - 2 ? &fill[i + 1] : NULL;
   }
   reset("chain at cap");
   vulkan11.pNext = &fill[0];
   fill[E18_MAX_CHAIN - 4].pNext = NULL;
   CHECK(prepare());
   reset("chain over cap");
   vulkan11.pNext = &fill[0];
   fill[E18_MAX_CHAIN - 4].pNext = &fill[E18_MAX_CHAIN - 3];
   refused_early();
}

static void test_arguments(void)
{
   reset("null arguments");
   struct e18_dispatch partial;
   CHECK(!e18_prepare(NULL, PDEV, &base, &plan));
   partial = api;
   partial.extensions = NULL;
   CHECK(!e18_prepare(&partial, PDEV, &base, &plan));
   partial = api;
   partial.features = NULL;
   CHECK(!e18_prepare(&partial, PDEV, &base, &plan));
   partial = api;
   partial.families = NULL;
   CHECK(!e18_prepare(&partial, PDEV, &base, &plan));
   CHECK(!e18_prepare(&api, VK_NULL_HANDLE, &base, &plan));
   CHECK(!e18_prepare(&api, PDEV, NULL, &plan));
   CHECK(!e18_prepare(&api, PDEV, &base, NULL));
   CHECK(fake.ext_calls == 0 && fake.feature_calls == 0 && fake.family_calls == 0);
}

/* The retrieval used after creation: the planned family and index on the
 * created device, here the merged case where index 0 is Zink's sparse queue. */
static void test_retrieval(void)
{
   reset("retrieval");
   set_queue(1, 2, &sparse_priority);
   CHECK(prepare());
   fake.want_family = 2;
   fake.want_index = 1;
   CHECK(e18_queue(fake_get_queue, DEVICE, plan.family, plan.index) == QUEUE_PTX);
   CHECK(fake.queue_calls == 1);

   CHECK(e18_queue(NULL, DEVICE, plan.family, plan.index) == VK_NULL_HANDLE);
   CHECK(e18_queue(fake_get_queue, VK_NULL_HANDLE, plan.family, plan.index) ==
         VK_NULL_HANDLE);
   CHECK(fake.queue_calls == 1);

   fake.queue_silent = true;
   CHECK(e18_queue(fake_get_queue, DEVICE, plan.family, plan.index) == VK_NULL_HANDLE);
}

int main(void)
{
   test_mode();
   test_request();
   test_queue_selection();
   test_support();
   test_malformed_queues();
   test_chain();
   test_arguments();
   test_retrieval();
   printf("e18 queue tests: %u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
