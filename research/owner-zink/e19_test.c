/* E19: one case per process, on E17's program (staged unchanged as
 * e17_test_base.c) for the EGL route, depth counters and mapping checks. Zink
 * never initializes: every case ends in a refused eglInitialize. Each record
 * carries the injected inputs and what the fake observed, for the independent
 * replay; nothing in it is an expected value.
 */
#define main e17_main
#include "e17_test_base.c"
#undef main

#include "e18_synth.h"
#include "e19_synth.h"

#define REQUEST_ENV "ZINK_E18_CUDA_QUEUE"

/* VkQueueFlagBits */
#define G 0x1u
#define C 0x2u
#define T 0x4u
#define S 0x8u
#define VIDEO 0x20u
#define OPTICAL 0x100u

#define BASIC 2, {{G | C | T, 1}, {C | T, 1}}
#define A100 5, {{G | C | T | S, 16}, {T | S, 2}, {C | T | S, 8}, \
                 {T | S | VIDEO, 5}, {T | S | OPTICAL, 1}}
#define COLLISION 3, {{G | C, 16}, {T | S, 2}, {C | T | S, 8}}

/* What the case must reach. */
struct reach {
   unsigned preflight;  /* instance lookups of vkDestroyDevice */
   unsigned created;    /* devices handed out */
   unsigned get_queue;
   unsigned cuda;       /* CUDA name lookups */
   unsigned stop;       /* time-domain queries: ownership accepted */
   unsigned destroyed, destroyed_by_instance;
   unsigned shared;     /* queue handles returned a second time */
};

#define NOT_CREATED(preflight) {preflight, 0, 0, 0, 0, 0, 0}
#define ACCEPTED(preflight, queues, cuda) {preflight, 1, queues, cuda, 2, 1, 0}
#define FAILED(queues, cuda) {1, 1, queues, cuda, 0, 1, 0}
#define ALIASED(queues) {1, 1, queues, 0, 0, 1, 0, 1}

struct e19_case {
   const char *name;
   const char *request; /* NULL: unset */
   void (*setup)(void); /* injected fault */
   uint32_t n_families;
   struct e18_family families[E18_MAX_FAMILIES];
   struct depth first;
   bool repeat; /* initialize again: totals add only a node open */
   struct reach want;
};

static void miss_create_module(void) { e19_scn.missing = 1u << 0; }
static void miss_create_function(void) { e19_scn.missing = 1u << 1; }
static void miss_launch(void) { e19_scn.missing = 1u << 2; }
static void miss_destroy_module(void) { e19_scn.missing = 1u << 3; }
static void miss_destroy_function(void) { e19_scn.missing = 1u << 4; }
static void miss_get_queue(void) { e19_scn.missing = E19_NO_GET_QUEUE; }
static void miss_table_destroy(void) { e19_scn.missing = E19_NO_DESTROY_DEVICE; }
static void miss_core_destroy(void) { e19_scn.no_trampoline = true; }

static void null_queue(uint32_t family, uint32_t index)
{
   e19_scn.null_queue = true;
   e19_scn.null_id = (struct e19_queue_id){family, index};
}
/* BASIC: graphics 0, PTX 1. A100: graphics 0, sparse 4, PTX 2. */
static void null_gfx(void) { null_queue(0, 0); }
static void null_sparse(void) { null_queue(4, 0); }
static void null_ptx(void) { null_queue(1, 0); }

/* Retrieval of (family, 0) returns the handle of (of, 0). */
static void alias_queue(uint32_t family, uint32_t of)
{
   e19_scn.alias_queue = true;
   e19_scn.alias_id = (struct e19_queue_id){family, 0};
   e19_scn.alias_of = (struct e19_queue_id){of, 0};
}
static void alias_gfx(void) { alias_queue(1, 0); }
static void alias_sparse(void) { alias_queue(2, 4); }
static void alias_sparse_gfx(void) { alias_queue(4, 0); }

static void create_error(void) { e19_scn.create_result = VK_ERROR_INITIALIZATION_FAILED; }
static void create_error_stale(void)
{
   e19_scn.create_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   e19_scn.create_stale = true;
}
static void create_null(void) { e19_scn.create_null_device = true; }
static void no_feature(void) { e18_scn.feature = false; }

static const struct e19_case e19_cases[] = {
   {"off-basic", NULL, nothing, BASIC, AT_CREATE, false, ACCEPTED(0, 1, 0)},
   {"off-a100", NULL, nothing, A100, AT_CREATE, false, ACCEPTED(0, 2, 0)},
   {"on-basic", "1", nothing, BASIC, AT_CREATE, false, ACCEPTED(1, 2, 5)},
   {"on-a100", "1", nothing, A100, AT_CREATE, false, ACCEPTED(1, 3, 5)},
   {"on-sparse-collision", "1", nothing, COLLISION, AT_CREATE, false,
    ACCEPTED(1, 3, 5)},
   {"on-repeat", "1", nothing, BASIC, AT_CREATE, true, ACCEPTED(1, 2, 5)},

   {"missing-create-module", "1", miss_create_module, BASIC, AT_CREATE, false,
    FAILED(2, 1)},
   {"missing-create-function", "1", miss_create_function, BASIC, AT_CREATE,
    false, FAILED(2, 2)},
   {"missing-launch", "1", miss_launch, BASIC, AT_CREATE, false, FAILED(2, 3)},
   {"missing-destroy-module", "1", miss_destroy_module, BASIC, AT_CREATE, false,
    FAILED(2, 4)},
   {"missing-destroy-function", "1", miss_destroy_function, BASIC, AT_CREATE,
    false, FAILED(2, 5)},

   {"null-queue-gfx", "1", null_gfx, BASIC, AT_CREATE, false, FAILED(2, 0)},
   {"null-queue-sparse", "1", null_sparse, A100, AT_CREATE, false, FAILED(3, 0)},
   {"null-queue-ptx", "1", null_ptx, BASIC, AT_CREATE, false, FAILED(2, 0)},
   {"alias-queue-gfx", "1", alias_gfx, BASIC, AT_CREATE, false, ALIASED(2)},
   {"alias-queue-sparse", "1", alias_sparse, A100, AT_CREATE, false,
    ALIASED(3)},
   {"alias-sparse-gfx", "1", alias_sparse_gfx, A100, AT_CREATE, false,
    ALIASED(3)},
   {"null-get-queue", "1", miss_get_queue, BASIC, AT_CREATE, false, FAILED(0, 0)},

   {"no-destroy-core", "1", miss_core_destroy, BASIC, AT_ENUM(2), false,
    NOT_CREATED(1)},
   {"no-destroy-table", "1", miss_table_destroy, BASIC, AT_CREATE, false,
    {1, 1, 0, 0, 0, 0, 1}},

   {"create-error", "1", create_error, BASIC, AT_CREATE, false, NOT_CREATED(1)},
   {"create-error-stale", "1", create_error_stale, BASIC, AT_CREATE, false,
    NOT_CREATED(1)},
   {"create-null-success", "1", create_null, BASIC, AT_CREATE, false,
    NOT_CREATED(1)},
   {"refuse-feature", "1", no_feature, BASIC, AT_ENUM(2), false, NOT_CREATED(0)},
   {"veto-uuid", "1", wrong_uuid, BASIC, AT_IDENTITY, false, NOT_CREATED(1)},
};

#define E19_NUM (sizeof(e19_cases) / sizeof(e19_cases[0]))

static const struct e19_case *current;

static void e19_setup(void)
{
   set(REQUEST_ENV, current->request);
   e18_scn.n_families = current->n_families;
   memcpy(e18_scn.families, current->families, sizeof(e18_scn.families));
   current->setup();
}

static const char *boolean(bool value) { return value ? "true" : "false"; }

static void print_inputs(const struct e19_case *c)
{
   printf("{\"request\":%s,\"families\":[", c->request ? "\"1\"" : "null");
   for (unsigned i = 0; i < c->n_families; i++)
      printf("%s[%u,%u]", i ? "," : "", c->families[i].flags, c->families[i].count);
   printf("],\"create\":%d,\"create_null_device\":%s,\"create_stale\":%s,"
          "\"missing_device\":[",
          e19_scn.create_result, boolean(e19_scn.create_null_device),
          boolean(e19_scn.create_stale));
   const char *sep = "";
   for (unsigned i = 0; i < E19_CUDA_NAMES; i++) {
      if (e19_scn.missing & (1u << i)) {
         printf("%s\"%s\"", sep, e19_cuda_names[i]);
         sep = ",";
      }
   }
   if (e19_scn.missing & E19_NO_DESTROY_DEVICE) {
      printf("%s\"vkDestroyDevice\"", sep);
      sep = ",";
   }
   if (e19_scn.missing & E19_NO_GET_QUEUE)
      printf("%s\"vkGetDeviceQueue\"", sep);
   printf("],\"null_queues\":[");
   if (e19_scn.null_queue)
      printf("[%u,%u]", e19_scn.null_id.family, e19_scn.null_id.index);
   /* [first, second]: a lookup of second returns first's handle */
   printf("],\"alias_queues\":[");
   if (e19_scn.alias_queue)
      printf("[[%u,%u],[%u,%u]]", e19_scn.alias_of.family, e19_scn.alias_of.index,
             e19_scn.alias_id.family, e19_scn.alias_id.index);
   printf("],\"destroy_trampoline\":%s,\"feature\":%s,\"veto\":%s,\"repeat\":%s}",
          boolean(!e19_scn.no_trampoline), boolean(e18_scn.feature),
          c->setup == wrong_uuid ? "\"wrong-uuid\"" : "null", boolean(c->repeat));
}

static bool check_reach(const struct reach *want)
{
   bool ok = true;
   ok &= check("preflight", e19_n.trampoline_lookups, want->preflight);
   ok &= check("device_created", e19_n.device_created, want->created);
   ok &= check("get_queue", e19_n.get_queue, want->get_queue);
   ok &= check("cuda_lookups", e19_n.cuda_lookups, want->cuda);
   ok &= check("shared_queues", e19_n.shared_queues, want->shared);
   ok &= check("time_domain_queries", e19_n.time_domain_queries, want->stop);
   ok &= check("destroy_device", e19_n.destroy_device, want->destroyed);
   ok &= check("destroy_device_instance", e19_n.destroy_device_instance,
               want->destroyed_by_instance);
   ok &= check("instance_cuda_lookups", e19_n.instance_cuda_lookups, 0);
   ok &= check("wrong_route", e19_n.wrong_route, 0);
   ok &= check("bad_device", e19_n.bad_device, 0);
   ok &= check("cuda_order", e19_n.cuda_order, 0);
   ok &= check("instance_before_device", e19_n.instance_before_device, 0);
   ok &= check("log_overflow", e19_n.log_overflow, 0);
   return ok;
}

int main(int argc, char **argv)
{
   if (argc == 2 && !strcmp(argv[1], "--list")) {
      for (unsigned i = 0; i < E19_NUM; i++)
         puts(e19_cases[i].name);
      return 0;
   }
   if (argc != 3)
      return 2;
   for (unsigned i = 0; i < E19_NUM; i++) {
      const struct e19_case *c = &e19_cases[i];
      if (strcmp(argv[1], c->name))
         continue;

      current = c;
      struct depth total = c->first;
      total.open_render++;
      const struct test_case base = {
         c->name, DEVICE, e19_setup, c->first,
         c->repeat ? nothing : NULL, total,
      };

      /* E17's run() asserts the refused eglInitialize, depth and bad_args. */
      bool ok = run(&base, argv[2]);
      ok &= check_reach(&c->want);

      printf("{\"case\":\"%s\",\"pass\":%s,\"inputs\":", c->name, boolean(ok));
      print_inputs(c);
      /* open_render shows that a repeated initialization ran */
      printf(",\"events\":[%s],\"status\":{\"bad_args\":%u,\"open_render\":%u,"
             "\"dl_open\":%u,\"dl_close\":%u}}\n",
             e19_events, e17_n.bad_args, e17_n.open_render, e17_n.dl_open,
             e17_n.dl_close);
      return ok ? 0 : 1;
   }
   return 2;
}
