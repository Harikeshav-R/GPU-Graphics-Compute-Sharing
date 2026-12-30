/* E19 unit tests of e19_cuda.h against a fake vkGetDeviceProcAddr. No Vulkan
 * is linked, no device exists and no resolved command is ever called.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "e19_cuda.h"

#define NUM 5

static const char *const names[NUM] = {
   "vkCreateCudaModuleNV",  "vkCreateCudaFunctionNV",
   "vkCmdCudaLaunchKernelNV", "vkDestroyCudaModuleNV",
   "vkDestroyCudaFunctionNV",
};

/* Handles only need distinct addresses. */
static char obj_dev[2];
#define DEV(i) ((VkDevice)(void *)&obj_dev[i])

static unsigned checks, failures;

#define CHECK(cond)                                                \
   do {                                                            \
      checks++;                                                    \
      if (!(cond)) {                                               \
         failures++;                                               \
         fprintf(stderr, "line %d: %s\n", __LINE__, #cond);        \
      }                                                            \
   } while (0)

/* Distinct per device and name; never called. */
static void VKAPI_CALL s00(void) {}
static void VKAPI_CALL s01(void) {}
static void VKAPI_CALL s02(void) {}
static void VKAPI_CALL s03(void) {}
static void VKAPI_CALL s04(void) {}
static void VKAPI_CALL s10(void) {}
static void VKAPI_CALL s11(void) {}
static void VKAPI_CALL s12(void) {}
static void VKAPI_CALL s13(void) {}
static void VKAPI_CALL s14(void) {}

static const PFN_vkVoidFunction stubs[2][NUM] = {
   {s00, s01, s02, s03, s04},
   {s10, s11, s12, s13, s14},
};

static int missing; /* index answered with NULL, NUM for none */
static unsigned lookups;
static VkDevice expected;

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
get_proc(VkDevice device, const char *name)
{
   CHECK(device == expected);
   const unsigned n = lookups++;
   CHECK(n < NUM && !strcmp(name, names[n]));
   for (int i = 0; i < NUM; i++) {
      if (!strcmp(name, names[i]))
         return i == missing ? NULL : stubs[device == DEV(1)][i];
   }
   return NULL;
}

static bool
resolve(int dev, int without, struct e19_cuda *out)
{
   expected = DEV(dev);
   missing = without;
   lookups = 0;
   return e19_resolve(get_proc, expected, out);
}

static bool
is_table(const struct e19_cuda *c, int dev)
{
   return c->create_module == (PFN_vkCreateCudaModuleNV)stubs[dev][0] &&
          c->create_function == (PFN_vkCreateCudaFunctionNV)stubs[dev][1] &&
          c->launch == (PFN_vkCmdCudaLaunchKernelNV)stubs[dev][2] &&
          c->destroy_module == (PFN_vkDestroyCudaModuleNV)stubs[dev][3] &&
          c->destroy_function == (PFN_vkDestroyCudaFunctionNV)stubs[dev][4];
}

static bool
is_empty(const struct e19_cuda *c)
{
   return !c->create_module && !c->create_function && !c->launch &&
          !c->destroy_module && !c->destroy_function;
}

int
main(void)
{
   struct e19_cuda a, b;

   /* each device gets its own pointers, with no state carried between them */
   memset(&a, 0xa5, sizeof(a));
   memset(&b, 0xa5, sizeof(b));
   CHECK(resolve(0, NUM, &a));
   CHECK(lookups == NUM);
   CHECK(resolve(1, NUM, &b));
   CHECK(lookups == NUM);
   CHECK(is_table(&a, 0));
   CHECK(is_table(&b, 1));

   /* a missing command stops the lookups and leaves nothing published */
   for (int i = 0; i < NUM; i++) {
      CHECK(resolve(0, NUM, &a));
      CHECK(!resolve(1, i, &a));
      CHECK(lookups == (unsigned)i + 1);
      CHECK(is_empty(&a));
   }

   /* no lookup without a resolver or a device */
   CHECK(resolve(0, NUM, &a));
   lookups = 0;
   CHECK(!e19_resolve(NULL, DEV(0), &a));
   CHECK(is_empty(&a));
   CHECK(resolve(0, NUM, &a));
   lookups = 0;
   CHECK(!e19_resolve(get_proc, VK_NULL_HANDLE, &a));
   CHECK(is_empty(&a));
   CHECK(lookups == 0);
   CHECK(!e19_resolve(get_proc, DEV(0), NULL));
   CHECK(lookups == 0);

   printf("%u checks, %u failures\n", checks, failures);
   return failures ? 1 : 0;
}
