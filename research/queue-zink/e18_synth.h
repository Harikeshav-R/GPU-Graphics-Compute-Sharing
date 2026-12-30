/* E18 test-only additions to the E17 synthetic Vulkan (e17_synth.h): what the
 * fake device offers for VK_NV_cuda_kernel_launch and what it saw at
 * vkCreateDevice. Everything is invented; no creation ever succeeds.
 *
 * e18_vk.c defines both objects. The test program names no CUDA type, so it
 * builds against headers older than the ones the helper library uses.
 */
#ifndef E18_SYNTH_H
#define E18_SYNTH_H

#include <stdbool.h>
#include <stdint.h>

#define E18_MAX_FAMILIES 6
#define E18_MAX_QUEUE_INFOS 4
#define E18_MAX_NAMES 16
#define E18_RECORD_CHAIN 16
#define E18_MAX_PRIORITIES 2

#pragma GCC visibility push(default)

struct e18_family {
   uint32_t flags; /* VkQueueFlags */
   uint32_t count;
};

enum e18_ext_fault {
   E18_EXT_OK,
   E18_EXT_COUNT_FAILS,  /* E18's sizing query fails */
   E18_EXT_FILL_FAILS,   /* E18's second query fails */
   E18_EXT_FILL_SHRINKS, /* E18's second query returns one entry fewer */
};

struct e18_scenario {
   bool ext;              /* advertise VK_NV_cuda_kernel_launch */
   uint32_t ext_revision; /* its specVersion */
   enum e18_ext_fault ext_fault;
   bool feature; /* cudaKernelLaunchFeatures */
   bool bda;     /* Vulkan 1.2 bufferDeviceAddress */
   /* 0: E17's single graphics|compute|transfer family */
   uint32_t n_families;
   struct e18_family families[E18_MAX_FAMILIES];
   /* per queue info, the priorities the fake may read; 0 past the last */
   uint32_t expected_queue_count[E18_MAX_QUEUE_INFOS];
};

struct e18_counts {
   /* device-extension, lone-CUDA-feature and queue-family queries made after
    * Zink's own feature query and before the E16 gate: only E18 makes any */
   unsigned ext_queries;
   unsigned feature_queries;
   unsigned family_queries;
   unsigned bad_query; /* CUDA feature struct inside a larger feature chain */

   /* The last vkCreateDevice, as passed; nothing here comes from the case */
   bool device_match; /* on the fake's sole device */
   uint32_t queue_infos;
   uint32_t queue_family[E18_MAX_QUEUE_INFOS];
   uint32_t queue_count[E18_MAX_QUEUE_INFOS];
   uint32_t queue_flags[E18_MAX_QUEUE_INFOS];
   /* at most min(queueCount, expected_queue_count) */
   uint32_t priorities_read[E18_MAX_QUEUE_INFOS];
   float priorities[E18_MAX_QUEUE_INFOS][E18_MAX_PRIORITIES];
   bool queues_ok; /* sType, no flags or pNext, every priority exactly 0.0 */
   uint32_t n_names;
   char names[E18_MAX_NAMES][64];
   unsigned cuda_names; /* occurrences of the CUDA extension in all of them */
   /* dci.pNext; incomplete if longer than E18_RECORD_CHAIN */
   uint32_t chain_length;
   uint32_t chain[E18_RECORD_CHAIN]; /* sType values */
   bool chain_complete;
   uint32_t cuda_value; /* cudaKernelLaunchFeatures of the first CUDA struct */
   unsigned vulkan12_structs;
   uint32_t bda_value; /* bufferDeviceAddress of the last one */
   bool enabled_features_null;
   unsigned cuda_structs; /* CUDA feature structs in dci.pNext */
   int cuda_position;     /* chain index of the first, -1 if none */
   /* besides it: exactly Features2, Vulkan 1.3, 1.2, 1.1 */
   bool zink_chain_ok;
   /* every feature bool equals what the fake reported */
   bool features_exact;
   bool header_ok; /* no flags, layers or pEnabledFeatures */
};

extern struct e18_scenario e18_scn;
extern struct e18_counts e18_n;

#pragma GCC visibility pop

#endif /* E18_SYNTH_H */
