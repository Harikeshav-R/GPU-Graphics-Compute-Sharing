/* E18: one case per process, on E17's program (staged unchanged as
 * e17_test_base.c) for the EGL route, depth counters and mapping checks. Each
 * case adds the queue request, what the fake device offers and the exact
 * VkDeviceCreateInfo expected, if creation may be attempted at all.
 */
#define main e17_main
#include "e17_test_base.c"
#undef main

#include "e18_synth.h"

#define REQUEST_ENV "ZINK_E18_CUDA_QUEUE"
#define CUDA_NAME "VK_NV_cuda_kernel_launch"

/* VkQueueFlagBits */
#define G 0x1u
#define C 0x2u
#define T 0x4u
#define S 0x8u
#define VIDEO 0x20u
#define OPTICAL 0x100u

struct queues {
   uint32_t n;
   struct { uint32_t family, count; } q[3];
};

struct e18_case {
   const char *name;
   const char *request; /* NULL: unset */
   void (*setup)(void); /* E17 or E18 scenario change */
   uint32_t n_families; /* 0: E17's single family */
   struct e18_family families[E18_MAX_FAMILIES];
   struct depth first;
   bool repeat; /* initialize again: totals add only a node open */
   /* E18's own queries; it asks for queue families (count and fill) only after
    * a true feature */
   unsigned ext_queries, feature_queries;
   struct queues queues; /* asserted when first.create_device */
};

static void no_ext(void) { e18_scn.ext = false; }
static void revision_1(void) { e18_scn.ext_revision = 1; }
static void revision_3(void) { e18_scn.ext_revision = 3; }
static void count_fails(void) { e18_scn.ext_fault = E18_EXT_COUNT_FAILS; }
static void fill_fails(void) { e18_scn.ext_fault = E18_EXT_FILL_FAILS; }
static void fill_shrinks(void) { e18_scn.ext_fault = E18_EXT_FILL_SHRINKS; }
static void no_feature(void) { e18_scn.feature = false; }
static void no_bda(void) { e18_scn.bda = false; }

#define BASIC 2, {{G | C | T, 1}, {C | T, 1}}
/* Families of the A100 in the E07 and E12 records: Zink takes 0 and, as its
 * sparse queue, 4; the first compute-only family is 2. */
#define A100 5, {{G | C | T | S, 16}, {T | S, 2}, {C | T | S, 8}, \
                 {T | S | VIDEO, 5}, {T | S | OPTICAL, 1}}

#define Q(...) {__VA_ARGS__}
#define BASIC_Q Q(2, {{0, 1}, {1, 1}})

/* E18 refuses before the E16 gate asks anything. */
#define REFUSED .first = AT_ENUM(2)

static const struct e18_case e18_cases[] = {
   /* request unset: Zink's own queues, extensions and features only */
   {"off-default", NULL, nothing, 0, {{0}}, AT_CREATE,
    .queues = Q(1, {{0, 1}})},
   {"off-a100", NULL, nothing, A100, AT_CREATE,
    .queues = Q(2, {{0, 1}, {4, 1}})},
   {"off-nothing-offered", NULL, no_ext, 0, {{0}}, AT_CREATE,
    .queues = Q(1, {{0, 1}})},

   {"basic", "1", nothing, BASIC, AT_CREATE, false, 2, 1, BASIC_Q},
   {"a100", "1", nothing, A100, AT_CREATE, false, 2, 1,
    Q(3, {{0, 1}, {4, 1}, {2, 1}})},
   {"compute-family-first", "1", nothing, 2, {{C, 1}, {G | C, 1}}, AT_CREATE,
    false, 2, 1, Q(2, {{1, 1}, {0, 1}})},
   {"first-of-two-compute", "1", nothing, 4,
    {{G | C, 1}, {T, 1}, {C, 2}, {C, 4}}, AT_CREATE, false, 2, 1,
    Q(2, {{0, 1}, {2, 1}})},
   {"video-families-ignored", "1", nothing, 4,
    {{G | C, 1}, {VIDEO, 1}, {OPTICAL, 1}, {C, 1}}, AT_CREATE, false, 2, 1,
    Q(2, {{0, 1}, {3, 1}})},
   {"sparse-after-compute", "1", nothing, 3, {{G | C, 1}, {C, 1}, {T | S, 1}},
    AT_CREATE, false, 2, 1, Q(3, {{0, 1}, {2, 1}, {1, 1}})},
   {"sparse-collision-merged", "1", nothing, 3,
    {{G | C, 16}, {T | S, 2}, {C | T | S, 8}}, AT_CREATE, false, 2, 1,
    Q(2, {{0, 1}, {2, 2}})},
   {"sparse-collision-skipped", "1", nothing, 3,
    {{G | C, 1}, {C | S, 1}, {C, 1}}, AT_CREATE, false, 2, 1,
    Q(3, {{0, 1}, {1, 1}, {2, 1}})},
   {"empty-compute-skipped", "1", nothing, 3, {{G | C, 1}, {C, 0}, {C, 1}},
    AT_CREATE, false, 2, 1, Q(2, {{0, 1}, {2, 1}})},

   {"sparse-collision-single", "1", nothing, 2, {{G | C, 1}, {C | S, 1}},
    REFUSED, .ext_queries = 2, .feature_queries = 1},
   {"no-compute-only-family", "1", nothing, 0, {{0}},
    REFUSED, .ext_queries = 2, .feature_queries = 1},
   {"two-graphics-families", "1", nothing, 2, {{G | C, 1}, {G | C, 4}},
    REFUSED, .ext_queries = 2, .feature_queries = 1},
   {"compute-family-empty", "1", nothing, 2, {{G | C, 1}, {C, 0}},
    REFUSED, .ext_queries = 2, .feature_queries = 1},
   /* Zink's graphics index stays 0, a family without graphics */
   {"no-graphics-family", "1", nothing, 1, {{C | S, 2}},
    REFUSED, .ext_queries = 2, .feature_queries = 1},
   {"extension-absent", "1", no_ext, BASIC, REFUSED, .ext_queries = 2},
   {"extension-revision-1", "1", revision_1, BASIC, REFUSED, .ext_queries = 2},
   {"extension-revision-3", "1", revision_3, BASIC, REFUSED, .ext_queries = 2},
   {"extension-count-fails", "1", count_fails, BASIC, REFUSED, .ext_queries = 1},
   {"extension-fill-fails", "1", fill_fails, BASIC, REFUSED, .ext_queries = 2},
   {"extension-count-changes", "1", fill_shrinks, BASIC,
    REFUSED, .ext_queries = 2},
   {"feature-false", "1", no_feature, BASIC,
    REFUSED, .ext_queries = 2, .feature_queries = 1},
   {"bda-missing", "1", no_bda, BASIC,
    REFUSED},
   {"refusal-is-final", "1", no_feature, BASIC, REFUSED, .repeat = true,
    .ext_queries = 2, .feature_queries = 1},

   /* only "1" requests; any other set value refuses, supported or not */
   {"request-empty", "", nothing, BASIC,
    REFUSED},
   {"request-0", "0", nothing, BASIC,
    REFUSED},
   {"request-2", "2", nothing, BASIC,
    REFUSED},
   {"request-11", "11", nothing, BASIC,
    REFUSED},
   {"request-true", "true", nothing, BASIC,
    REFUSED},

   /* a fully supported request relaxes no earlier or E16 refusal */
   {"gate-libgl-software", "1", libgl_sw, BASIC, AT_EGL},
   {"gate-instance-fails", "1", instance_fails, BASIC,
    {1, 1, 1, 0, 0, 0, 0}},
   {"gate-cpu-device", "1", cpu_device, BASIC, AT_ENUM(2)},
   {"gate-uuid-unset", "1", uuid_unset, BASIC, AT_EXPECT,
    .ext_queries = 2, .feature_queries = 1},
   {"gate-wrong-uuid", "1", wrong_uuid, BASIC, AT_IDENTITY,
    .ext_queries = 2, .feature_queries = 1},
   {"gate-no-drm-extension", "1", no_drm_ext, BASIC, AT_NO_EXT,
    .ext_queries = 2, .feature_queries = 1},
   {"gate-plural-late", "1", pdev_plural_late, BASIC, AT_ENUM(3),
    .ext_queries = 2, .feature_queries = 1},
   {"gate-swapped-late", "1", pdev_swap_late, BASIC, AT_ENUM(4),
    .ext_queries = 2, .feature_queries = 1},
};

#define E18_NUM (sizeof(e18_cases) / sizeof(e18_cases[0]))

static const struct e18_case *current;

static void e18_setup(void)
{
   set(REQUEST_ENV, current->request);
   e18_scn.n_families = current->n_families;
   memcpy(e18_scn.families, current->families, sizeof(e18_scn.families));
   for (unsigned i = 0; i < current->queues.n; i++)
      e18_scn.expected_queue_count[i] = current->queues.q[i].count;
   current->setup();
}

/* The whole create info: what Zink asks for itself, plus, only on request, the
 * extension at the end, the feature at the head of pNext and the PTX queue. */
static bool check_create(const struct e18_case *c)
{
   static const char *const zink[] = {
      "VK_KHR_maintenance1",           "VK_KHR_external_memory_fd",
      "VK_KHR_create_renderpass2",     "VK_KHR_imageless_framebuffer",
      "VK_KHR_timeline_semaphore",     "VK_KHR_descriptor_update_template",
   };
   const unsigned n_zink = sizeof(zink) / sizeof(zink[0]);
   const bool on = c->request != NULL;

   bool ok = check("header_ok", e18_n.header_ok, true);
   ok &= check("n_names", e18_n.n_names, n_zink + on);
   for (unsigned i = 0; i < n_zink + on && i < e18_n.n_names; i++) {
      const char *want = i < n_zink ? zink[i] : CUDA_NAME;
      if (strcmp(e18_n.names[i], want)) {
         fprintf(stderr, "e18: extension %u is %s, expected %s\n", i,
                 e18_n.names[i], want);
         ok = false;
      }
   }

   ok &= check("queue_infos", e18_n.queue_infos, c->queues.n);
   for (unsigned i = 0; i < c->queues.n; i++) {
      ok &= check("queue_family", e18_n.queue_family[i], c->queues.q[i].family);
      ok &= check("queue_count", e18_n.queue_count[i], c->queues.q[i].count);
   }
   ok &= check("queues_ok", e18_n.queues_ok, true);

   ok &= check("cuda_structs", e18_n.cuda_structs, on);
   ok &= check("cuda_position", (unsigned)e18_n.cuda_position, on ? 0u : ~0u);
   ok &= check("cuda_value", e18_n.cuda_value, on);
   ok &= check("zink_chain_ok", e18_n.zink_chain_ok, true);
   ok &= check("features_exact", e18_n.features_exact, true);
   return ok;
}

/* Fake input, not an observation: [VkQueueFlags, queueCount] per family the
 * fake device offered. n_families 0 is E17's graphics|compute|transfer one. */
static void print_offered_families(void)
{
   printf(",\"fake_input_offered_families\":[");
   if (!e18_scn.n_families)
      printf("[%u,1]", G | C | T);
   for (unsigned i = 0; i < e18_scn.n_families; i++)
      printf("%s[%u,%u]", i ? "," : "", e18_scn.families[i].flags,
             e18_scn.families[i].count);
   printf("]");
}

static void print_optional(const char *key, bool present, uint32_t value)
{
   if (present)
      printf(",\"%s\":%u", key, value);
   else
      printf(",\"%s\":null", key);
}

/* What vkCreateDevice was actually given, for reduction independent of the
 * assertions above. No handles and no expected values. */
static void print_create(void)
{
   if (!e17_n.create_device) {
      printf("null");
      return;
   }
   printf("{\"device_match\":%s,\"queue_infos\":%u,\"queues\":[",
          e18_n.device_match ? "true" : "false", e18_n.queue_infos);
   for (unsigned i = 0; i < e18_n.queue_infos && i < E18_MAX_QUEUE_INFOS; i++) {
      printf("%s{\"family\":%u,\"flags\":%u,\"queue_count\":%u,"
             "\"priorities_read\":%u,\"priorities\":[",
             i ? "," : "", e18_n.queue_family[i], e18_n.queue_flags[i],
             e18_n.queue_count[i], e18_n.priorities_read[i]);
      for (unsigned j = 0; j < e18_n.priorities_read[i]; j++) {
         const float p = e18_n.priorities[i][j];
         /* JSON has no NaN or infinity */
         if (p - p == 0.0f)
            printf("%s%.9g", j ? "," : "", p);
         else
            printf("%snull", j ? "," : "");
      }
      printf("]}");
   }
   printf("],\"ext_count\":%u,\"cuda_ext_occurrences\":%u,\"extensions\":[",
          e18_n.n_names, e18_n.cuda_names);
   for (unsigned i = 0; i < e18_n.n_names && i < E18_MAX_NAMES; i++)
      printf("%s\"%s\"", i ? "," : "", e18_n.names[i]);
   printf("],\"chain_complete\":%s,\"chain_stypes\":[",
          e18_n.chain_complete ? "true" : "false");
   for (unsigned i = 0; i < e18_n.chain_length; i++)
      printf("%s%u", i ? "," : "", e18_n.chain[i]);
   printf("],\"cuda_structs\":%u", e18_n.cuda_structs);
   print_optional("cuda_position", e18_n.cuda_structs, (uint32_t)e18_n.cuda_position);
   print_optional("cuda_value", e18_n.cuda_structs, e18_n.cuda_value);
   printf(",\"vulkan12_structs\":%u", e18_n.vulkan12_structs);
   print_optional("bda_value", e18_n.vulkan12_structs, e18_n.bda_value);
   printf(",\"enabled_features_null\":%s}",
          e18_n.enabled_features_null ? "true" : "false");
}

int main(int argc, char **argv)
{
   if (argc == 2 && !strcmp(argv[1], "--list")) {
      for (unsigned i = 0; i < E18_NUM; i++)
         puts(e18_cases[i].name);
      return 0;
   }
   if (argc != 3)
      return 2;
   for (unsigned i = 0; i < E18_NUM; i++) {
      const struct e18_case *c = &e18_cases[i];
      if (strcmp(argv[1], c->name))
         continue;

      current = c;
      struct depth total = c->first;
      total.open_render++;
      const struct test_case base = {
         c->name, DEVICE, e18_setup, c->first,
         c->repeat ? nothing : NULL, total,
      };

      bool ok = run(&base, argv[2]);
      /* E17's run() has asserted the depth, create_device included. */
      ok &= check("ext_queries", e18_n.ext_queries, c->ext_queries);
      ok &= check("feature_queries", e18_n.feature_queries, c->feature_queries);
      ok &= check("family_queries", e18_n.family_queries,
                  c->feature_queries && e18_scn.feature ? 2 : 0);
      ok &= check("bad_query", e18_n.bad_query, 0);
      if (c->first.create_device)
         ok &= check_create(c);

      printf("{\"case\":\"%s\",\"pass\":%s,\"create_device\":%u,"
             "\"ext_queries\":%u,\"feature_queries\":%u,\"queue_infos\":%u,"
             "\"cuda_structs\":%u,\"bad_args\":%u",
             c->name, ok ? "true" : "false", e17_n.create_device,
             e18_n.ext_queries, e18_n.feature_queries, e18_n.queue_infos,
             e18_n.cuda_structs, e17_n.bad_args);
      print_offered_families();
      printf(",\"create\":");
      print_create();
      puts("}");
      return ok ? 0 : 1;
   }
   return 2;
}
