
/* E19 test-only addition, appended to the staged copy of e17_seam.h: Zink's
 * loader lookups and close go to E19's fake, which layers over E17's.
 */
#ifndef E19_SEAM_TAIL_H
#define E19_SEAM_TAIL_H
#ifdef E17_TU_ZINK

#pragma GCC visibility push(default)
util_dl_proc e19_dl_get_proc(struct util_dl_library *lib, const char *sym);
void e19_dl_close(struct util_dl_library *lib);
#pragma GCC visibility pop

#undef util_dl_get_proc_address
#define util_dl_get_proc_address(lib, sym) e19_dl_get_proc(lib, sym)
#undef util_dl_close
#define util_dl_close(lib) e19_dl_close(lib)

#endif
#endif /* E19_SEAM_TAIL_H */
