/* std.dist's collectives for kernel programs (compiler/kc.nls), built as a shared library and handed to a kernel
   program with nls_set_collectives by the test suite's Python runner (tests/kernel_native.py; programs use
   std.kernels, runtime/nls_kernels.h). A kernel program is one C file with no dependencies, so it does not carry
   the runtime itself: the host joins the group here and passes these functions.

   The group comes from the same environment as std.dist (NLS_RANK, NLS_WORLD, NLS_LOCAL_RANK, NLS_DIST_ID), so
   `neuralese launch -n N python3 train.py` starts the ranks. Errors stop the process with std.dist's message, as in
   a program; the launcher then stops the other ranks. */
static const char *nls_files[] = {"nls_kc_dist.c"};
#include "nls_core.h"
#include "nls_sys.h"
#include "nls_tensor.h"
#include "nls_dist_plugin.h"
#include "nls_dist.h"

/* Built with -fvisibility=hidden: only these are seen from outside. */
#define NLS_KC_EXPORT __attribute__((visibility("default")))

/* Join the group; returns its size, or 0 with the reason in nls_kc_dist_error(). */
NLS_KC_EXPORT long nls_kc_dist_join(void) {
    static int hooked;
    if (!nls_dist_join()) return 0;
    if (!hooked) { hooked = 1; atexit(nls_run_at_exit); }   /* no main() here to run it */
    return nls_dist.world;
}
NLS_KC_EXPORT const char *nls_kc_dist_error(void) { return nls_dist.err; }
NLS_KC_EXPORT long nls_kc_dist_rank(void) { nls_dist_need(); return nls_dist.rank; }

static nls_tensor *nls_kc_dist_wrap(const float *in, long count) {
    int64_t shape[1] = {count};
    nls_tensor *t = nls_t_new(NLS_F32, 1, shape, 0, 0);
    memcpy(nls_tdata(t), in, sizeof(float) * (size_t)count);
    return t;
}
static int nls_kc_dist_done(nls_tensor *r, float *out, long count) {
    memcpy(out, nls_tdata(r), sizeof(float) * (size_t)count);
    nls_t_release(r);
    return 0;
}
/* out block j = what rank j sent this rank, of count floats in world-size equal blocks */
NLS_KC_EXPORT int nls_kc_dist_a2a(const float *in, float *out, long count) {
    nls_tensor *t = nls_kc_dist_wrap(in, count);
    nls_tensor *r = nls_dist_a2a_f32(t);
    nls_t_release(t);
    return nls_kc_dist_done(r, out, count);
}
NLS_KC_EXPORT int nls_kc_dist_ar(const float *in, float *out, long count) {
    nls_tensor *t = nls_kc_dist_wrap(in, count);
    nls_tensor *r = nls_dist_ar_f32(t, NLS_DIST_SUM);
    nls_t_release(t);
    return nls_kc_dist_done(r, out, count);
}
