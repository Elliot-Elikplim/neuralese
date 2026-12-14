/* std.kernels: run a kernel program (compiler/kc.nls) built as a shared library, from a program. The library exports
   nls_main_v (the inputs and outputs as two arrays of float pointers), nls_meta (the inputs' and outputs' names and
   shapes as JSON) and, when it uses collectives, nls_set_collectives; this file opens it with dlopen and gives it
   std.dist's all_to_all and all_reduce, so a kernel program run by rank r of `neuralese launch` exchanges with the
   other ranks as the program does (a program started on its own is a group of one).
   A program is one library handle; arguments are set one at a time (nls_kernels_arg) and then run. */
#define NLS_KERNELS_RUNTIME 1
#include <dlfcn.h>

typedef int (*nls_kmain_fn)(float *const *in, float *const *out);
typedef int (*nls_kcoll_fn)(const float *in, float *out, long count);
typedef int (*nls_kset_fn)(long n, nls_kcoll_fn a2a, nls_kcoll_fn ar);

#define NLS_KMAX_ARGS 256
typedef struct nls_kprog {
    void *lib;
    nls_kmain_fn main;
    const char *(*meta)(void);
    int n_in, n_out;
    float *in[NLS_KMAX_ARGS], *out[NLS_KMAX_ARGS];
    nls_tensor *held[2 * NLS_KMAX_ARGS];   /* the tensors the pointers point into, until the run */
} nls_kprog;

static nls_kprog **nls_kprogs;
static int64_t nls_kprogs_n;
static char nls_kerr[512];

static nls_tensor *nls_kernels_wrap(const float *in, long count) {
    int64_t shape[1] = {count};
    nls_tensor *t = nls_t_new(NLS_F32, 1, shape, 0, 0);
    memcpy(nls_tdata(t), in, sizeof(float) * (size_t)count);
    return t;
}
static int nls_kernels_a2a(const float *in, float *out, long count) {
    nls_tensor *t = nls_kernels_wrap(in, count);
    nls_tensor *r = nls_dist_a2a_f32(t);
    memcpy(out, nls_tdata(r), sizeof(float) * (size_t)count);
    nls_t_release(t); nls_t_release(r);
    return 0;
}
static int nls_kernels_ar(const float *in, float *out, long count) {
    nls_tensor *t = nls_kernels_wrap(in, count);
    nls_tensor *r = nls_dist_ar_f32(t, NLS_DIST_SUM);
    memcpy(out, nls_tdata(r), sizeof(float) * (size_t)count);
    nls_t_release(t); nls_t_release(r);
    return 0;
}

nls_str *nls_kernels_error(void) { return nls_str_make(nls_kerr, (long)strlen(nls_kerr)); }

/* Open the library at path: a handle from 1, or 0 with the reason in nls_kernels_error(). */
int64_t nls_kernels_open(nls_str *path) {
    char p[4096];
    if (path->len >= (long)sizeof p) { snprintf(nls_kerr, sizeof nls_kerr, "the path is too long"); return 0; }
    memcpy(p, path->data, (size_t)path->len); p[path->len] = 0;
    void *lib = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { snprintf(nls_kerr, sizeof nls_kerr, "%s", dlerror()); return 0; }
    nls_kmain_fn m = (nls_kmain_fn)dlsym(lib, "nls_main_v");
    const char *(*meta)(void) = (const char *(*)(void))dlsym(lib, "nls_meta");
    if (!m || !meta) {
        snprintf(nls_kerr, sizeof nls_kerr, "%s is not a kernel program library (no nls_main_v or nls_meta)", p);
        dlclose(lib);
        return 0;
    }
    nls_kset_fn set = (nls_kset_fn)dlsym(lib, "nls_set_collectives");
    if (set) {
        if (!nls_dist_join()) {
            snprintf(nls_kerr, sizeof nls_kerr, "cannot join the group: %s", nls_dist.err);
            dlclose(lib);
            return 0;
        }
        if (set(nls_dist.world, nls_kernels_a2a, nls_kernels_ar)) {
            snprintf(nls_kerr, sizeof nls_kerr, "cannot set the program's collectives");
            dlclose(lib);
            return 0;
        }
    }
    nls_kprog *k = (nls_kprog *)nls_malloc(sizeof *k);
    memset(k, 0, sizeof *k);
    k->lib = lib; k->main = m; k->meta = meta;
    nls_kprogs = (nls_kprog **)realloc(nls_kprogs, sizeof(nls_kprog *) * (size_t)(nls_kprogs_n + 1));
    if (!nls_kprogs) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    nls_kprogs[nls_kprogs_n++] = k;
    return nls_kprogs_n;
}

static nls_kprog *nls_kernels_get(int64_t h) {
    if (h < 1 || h > nls_kprogs_n || !nls_kprogs[h - 1]) nls_panic(0, "kernels: not an open program");
    return nls_kprogs[h - 1];
}

nls_str *nls_kernels_meta(int64_t h) {
    const char *s = nls_kernels_get(h)->meta();
    return nls_str_make(s, (long)strlen(s));
}

/* Input (out = 0) or output (out = 1) k of the next run: t, a contiguous f32 tensor on the CPU of the right size
   (std.kernels checks the shape). Returns false for k out of range. */
bool nls_kernels_arg(int64_t h, int64_t out, int64_t k, nls_tensor *t) {
    nls_kprog *p = nls_kernels_get(h);
    if (k < 0 || k >= NLS_KMAX_ARGS) return false;
    int slot = (int)(out * NLS_KMAX_ARGS + k);
    nls_t_retain(t);
    if (p->held[slot]) nls_t_release(p->held[slot]);
    p->held[slot] = t;
    if (out) { p->out[k] = (float *)nls_tdata(t); if (k >= p->n_out) p->n_out = (int)k + 1; }
    else { p->in[k] = (float *)nls_tdata(t); if (k >= p->n_in) p->n_in = (int)k + 1; }
    return true;
}

/* Run with the arguments set: the program's return code (0 ok). The arguments are let go after. */
int64_t nls_kernels_run(int64_t h) {
    nls_kprog *p = nls_kernels_get(h);
    int rc = p->main(p->in, p->out);
    for (int i = 0; i < 2 * NLS_KMAX_ARGS; i++) {
        if (p->held[i]) { nls_t_release(p->held[i]); p->held[i] = NULL; }
    }
    p->n_in = p->n_out = 0;
    return rc;
}

void nls_kernels_close(int64_t h) {
    nls_kprog *p = nls_kernels_get(h);
    for (int i = 0; i < 2 * NLS_KMAX_ARGS; i++) if (p->held[i]) nls_t_release(p->held[i]);
    dlclose(p->lib);
    free(p);
    nls_kprogs[h - 1] = NULL;
}
