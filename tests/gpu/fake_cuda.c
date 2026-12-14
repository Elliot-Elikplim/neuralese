/* A stand-in for the NVIDIA driver library (libcuda.so.1), for testing the host side of nls_gpu.h on a machine
   without a GPU: tests/gpu/test_gpu.py builds it as libcuda.so.1 and puts its folder first on LD_LIBRARY_PATH.
   Device memory is host memory. Kernels are not run from their PTX; two kernels the tests launch are done here in
   C instead, so a test can check the arguments a launch passes and the copies around it:
     nlsk_saxpy(a: f32, x: Tensor<f32>, y: Tensor<f32>)   y[i] = a * x[i] + y[i]
     nlsk_boom(...)                                       writes the error record as if check site 1 failed
     nlsk_std_Dgpu_Dmatmul__f32, __f32__t128 and __f64    std.gpu's matrix products, with the kernel's own grid
     nlsk_std_Dgpu_Dreduce__f32, f64, i32 and i64        std.gpu's reduce kernels, for std.dist's p2p transport
   FAKE_CUDA_LOG=1 prints each launch's grid, block and stream to stderr.
   FAKE_CUDA_IPC=1 makes memory shareable between processes (cuIpcGetMemHandle and friends), as on Linux with a real
   driver: every allocation is then a file in /dev/shm (fake-cuda-PID-N), the handle carries its name, and opening it
   maps the file. Without it, cuIpcGetMemHandle fails as it does on WSL.

   Streams, events and graphs (docs/decisions/0015-streams-graphs.md) are modelled so that ordering mistakes show:
   work sent to a stream made with cuStreamCreate is queued, not done, until something waits for it. The default
   (legacy) stream does its work at once, and, as on a GPU, first finishes the work queued on every other stream.
   cuStreamSynchronize, cuEventSynchronize and cuStreamWaitEvent finish the queue they wait for. While a stream
   records (cuStreamBeginCapture_v2), its work goes into the capture instead, and any work on the default stream
   breaks the capture with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906), as the driver does; cuMemFree during a capture
   fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900). A replayed graph runs its recorded work again with the
   arguments it was recorded with. Freed memory is poisoned and kept, and a kernel that touches it makes later calls
   fail with CUDA_ERROR_ILLEGAL_ADDRESS (700), so a graph that outlives its memory is caught. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef int R;
static unsigned long long err_rec[3];
static int loaded;
static R sticky;                                       /* a failure inside queued work, reported by later calls */

/* -- freed memory -------------------------------------------------------------------------------------------- */
typedef struct { unsigned long long p; size_t n; } span;
static span *freed, *live;                             /* freed blocks are kept, so their addresses are not reused */
static int nfreed, nlive;
static void check_live(unsigned long long p) {
    for (int i = 0; i < nfreed; i++) {
        if (p >= freed[i].p && p < freed[i].p + (freed[i].n ? freed[i].n : 1)) { sticky = 700; return; }
    }
}

/* -- queued work ----------------------------------------------------------------------------------------------- */
enum { OP_LAUNCH, OP_MEMSET, OP_COPY, OP_EVENT, OP_HOST };
typedef struct fevent fevent;
typedef struct {
    int kind;
    const char *name;                                  /* OP_LAUNCH */
    unsigned g[3], b[3];
    int np;
    unsigned long long pv[16];
    unsigned long long dst, src;                       /* OP_MEMSET (dst, c, n), OP_COPY (dst, src, n) */
    size_t n;
    unsigned char c;
    fevent *ev;                                        /* OP_EVENT */
    void (*fn)(void *);                                /* OP_HOST: work of fake_cublas.c, with its arguments */
    void *arg;
} op;
typedef struct { op *v; int n, cap; } ops;
typedef struct {
    int id;
    ops q;                                             /* queued, not done */
    int capturing, mode, broken;
    ops cap;                                           /* recorded while capturing */
} fstream;
struct fevent { int done; fstream *s; double t; };
typedef struct { ops v; } fgraph;

static fstream *streams[256];
static int nstreams;
static double clock_ms;                                 /* advances 0.5 ms with each piece of work done */
static int launched;                                   /* kernels actually run, for FAKE_CUDA_LOG */

static void push(ops *o, op x) {
    if (o->n == o->cap) { o->cap = o->cap ? 2 * o->cap : 8; o->v = (op *)realloc(o->v, (size_t)o->cap * sizeof(op)); }
    o->v[o->n++] = x;
}
static int nparams(const char *name) {
    if (strcmp(name, "nlsk_saxpy") == 0) return 5;
    if (strncmp(name, "nlsk_std_Dgpu_Dmatmul__", 23) == 0) return 12;
    if (strncmp(name, "nlsk_std_Dgpu_Dreduce__", 23) == 0) return 5;
    return 0;
}
static void run_kernel(const char *name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                       unsigned bz, void **p);
static void run(op *x) {
    clock_ms += 0.5;
    switch (x->kind) {
    case OP_LAUNCH: {
        void *p[16];
        for (int i = 0; i < x->np; i++) p[i] = &x->pv[i];
        run_kernel(x->name, x->g[0], x->g[1], x->g[2], x->b[0], x->b[1], x->b[2], p);
        break;
    }
    case OP_MEMSET: check_live(x->dst); if (!sticky) memset((void *)(uintptr_t)x->dst, x->c, x->n); break;
    case OP_COPY:
        check_live(x->dst); check_live(x->src);
        if (!sticky) memcpy((void *)(uintptr_t)x->dst, (void *)(uintptr_t)x->src, x->n);
        break;
    case OP_EVENT: x->ev->done = 1; x->ev->t = clock_ms; break;
    case OP_HOST: if (!sticky) x->fn(x->arg); break;
    }
}
static void flush(fstream *s) {
    for (int i = 0; i < s->q.n; i++) run(&s->q.v[i]);
    s->q.n = 0;
}
/* Work on the default stream: none while a stream records; otherwise every queue is finished first. */
static R legacy(void) {
    for (int i = 0; i < nstreams; i++) {
        if (streams[i]->capturing) { streams[i]->broken = 1; return 906; }
    }
    for (int i = 0; i < nstreams; i++) flush(streams[i]);
    return sticky;
}
/* Work for stream st: done now on the default stream, recorded while it captures, queued otherwise. */
static R submit(void *st, op x) {
    fstream *s = (fstream *)st;
    if (!s) {
        R r = legacy();
        if (r) return r;
        run(&x);
        return sticky;
    }
    if (s->capturing) push(&s->cap, x); else push(&s->q, x);
    return sticky;
}

R cuInit(unsigned f) { (void)f; return 0; }
R cuDriverGetVersion(int *v) { *v = 12080; return 0; }
R cuDeviceGetCount(int *n) {                            /* FAKE_CUDA_DEVICES=k: k GPUs, for collectives */
    const char *k = getenv("FAKE_CUDA_DEVICES");
    *n = getenv("FAKE_CUDA_NONE") ? 0 : k ? atoi(k) : 1;
    return 0;
}
R cuDeviceGet(int *d, int i) { *d = i; return 0; }
R cuDeviceGetName(char *s, int n, int d) { (void)d; snprintf(s, (size_t)n, "Fake GPU"); return 0; }
R cuDeviceTotalMem_v2(size_t *b, int d) { (void)d; *b = (size_t)8 << 30; return 0; }
R cuDeviceGetAttribute(int *v, int a, int d) {
    (void)d;
    switch (a) {
    case 41: *v = 1; break;                            /* unified addressing */
    case 1: *v = 1024; break;                          /* threads per block */
    case 2: case 3: *v = 1024; break; case 4: *v = 64; break;
    case 5: *v = 0x7fffffff; break; case 6: case 7: *v = 65535; break;
    case 16: *v = 26; break; case 75: *v = 12; break; case 76: *v = 0; break;
    default: *v = 0;
    }
    return 0;
}
static int ctx_dummy;
R cuDevicePrimaryCtxRetain(void **c, int d) { (void)d; *c = &ctx_dummy; return 0; }
R cuCtxSetCurrent(void *c) { (void)c; return 0; }
R cuCtxSynchronize(void) { return legacy(); }
R cuModuleLoadDataEx(void **m, const void *img, unsigned n, int *o, void **v) {
    (void)n; (void)o; (void)v;
    if (strncmp((const char *)img, ".version", 8) != 0) return 218;   /* CUDA_ERROR_INVALID_PTX */
    loaded++;
    *m = &loaded;
    return 0;
}
R cuModuleGetFunction(void **f, void *m, const char *name) { (void)m; *f = (void *)strdup(name); return 0; }
R cuModuleGetGlobal_v2(unsigned long long *p, size_t *s, void *m, const char *name) {
    (void)m;
    if (strcmp(name, "nls_err") != 0) return 500;
    *p = (unsigned long long)(uintptr_t)err_rec;
    *s = sizeof err_rec;
    return 0;
}
R cuFuncGetAttribute(int *v, int a, void *f) { (void)a; (void)f; *v = 1024; return 0; }
/* The matmul kernels in std.gpu. Each block loops over 64 x 64 tiles of c and over batches by the grid's size, so
   any non-empty grid covers everything; each element is the fma of its products in k order, as the kernel works it
   out. cuLaunchKernel refuses another block shape than the runtime's 16 x 16, so a change there shows up here. */
#define MATMUL(T, FMA)                                                                                              \
    {                                                                                                               \
        T *a = (T *)(uintptr_t)*(unsigned long long *)p[0];                                                         \
        T *b = (T *)(uintptr_t)*(unsigned long long *)p[2];                                                         \
        T *c = (T *)(uintptr_t)*(unsigned long long *)p[4];                                                         \
        long long m = *(long long *)p[6], n = *(long long *)p[7], k = *(long long *)p[8];                           \
        long long sa = *(long long *)p[9], sb = *(long long *)p[10], batch = *(long long *)p[11];                   \
        if (gx && gy && gz)                                                                                         \
            for (long long z = 0; z < batch; z++)                                                                   \
                for (long long i = 0; i < m; i++)                                                                   \
                    for (long long j = 0; j < n; j++) {                                                             \
                        T acc = 0;                                                                                  \
                        for (long long l = 0; l < k; l++) acc = FMA(a[z * sa + i * k + l], b[z * sb + l * n + j], acc); \
                        c[(z * m + i) * n + j] = acc;                                                               \
                    }                                                                                               \
    }

/* std.gpu's reduce kernels: acc[i] = acc[i] op x[i], NaN wins; an integer sum that overflows sets the error record
   (check site 1) as the kernel's own check would. */
#define REDUCE_F(T)                                                                                                 \
    {                                                                                                               \
        T *a = (T *)acc; const T *b = (const T *)x;                                                                 \
        for (long long i = 0; i < n; i++) {                                                                         \
            if (a[i] != a[i]) continue;                                                                             \
            if (b[i] != b[i]) a[i] = b[i];                                                                          \
            else if (op == 0) a[i] = a[i] + b[i];                                                                   \
            else if (op == 1) { if (b[i] > a[i]) a[i] = b[i]; }                                                     \
            else if (b[i] < a[i]) a[i] = b[i];                                                                      \
        }                                                                                                           \
    }
#define REDUCE_I(T, HI, LO)                                                                                         \
    {                                                                                                               \
        T *a = (T *)acc; const T *b = (const T *)x;                                                                 \
        for (long long i = 0; i < n; i++) {                                                                         \
            if (op == 0) {                                                                                          \
                long long s_;                                                                                       \
                if (__builtin_add_overflow((long long)a[i], (long long)b[i], &s_) || s_ > (HI) || s_ < (LO)) {      \
                    if (!err_rec[0]) { err_rec[0] = 1; err_rec[1] = 0; err_rec[2] = 0; }                            \
                } else a[i] = (T)s_;                                                                                \
            } else if (op == 1) { if (b[i] > a[i]) a[i] = b[i]; }                                                   \
            else if (b[i] < a[i]) a[i] = b[i];                                                                      \
        }                                                                                                           \
    }

static void run_kernel(const char *name, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                       unsigned bz, void **p) {
    (void)bz;
    launched++;
    if (strcmp(name, "nlsk_saxpy") == 0) {
        float a = *(float *)p[0];
        check_live(*(unsigned long long *)p[1]); check_live(*(unsigned long long *)p[3]);
        if (sticky) return;
        float *x = (float *)(uintptr_t)*(unsigned long long *)p[1];
        long long nx = *(long long *)p[2];
        float *y = (float *)(uintptr_t)*(unsigned long long *)p[3];
        long long total = (long long)gx * bx;
        for (long long i = 0; i < total && i < nx; i++) y[i] = a * x[i] + y[i];
    } else if (strcmp(name, "nlsk_std_Dgpu_Dmatmul__f32") == 0 || strcmp(name, "nlsk_std_Dgpu_Dmatmul__f32__t128") == 0) {
        check_live(*(unsigned long long *)p[0]); check_live(*(unsigned long long *)p[2]); check_live(*(unsigned long long *)p[4]);
        if (sticky) return;
        MATMUL(float, fmaf)
    } else if (strcmp(name, "nlsk_std_Dgpu_Dmatmul__f64") == 0) {
        check_live(*(unsigned long long *)p[0]); check_live(*(unsigned long long *)p[2]); check_live(*(unsigned long long *)p[4]);
        if (sticky) return;
        MATMUL(double, fma)
    } else if (strncmp(name, "nlsk_std_Dgpu_Dreduce__", 23) == 0) {
        const char *ty = name + 23;
        check_live(*(unsigned long long *)p[0]); check_live(*(unsigned long long *)p[2]);
        if (sticky) return;
        long long n = *(long long *)p[1], op = *(long long *)p[4];
        void *acc = (void *)(uintptr_t)*(unsigned long long *)p[0];
        const void *x = (const void *)(uintptr_t)*(unsigned long long *)p[2];
        if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "reduce %s count %lld op %lld\n", ty, n, op);
        if (!strcmp(ty, "f32")) REDUCE_F(float)
        else if (!strcmp(ty, "f64")) REDUCE_F(double)
        else if (!strcmp(ty, "i32")) REDUCE_I(int, 0x7fffffffLL, -0x80000000LL)
        else REDUCE_I(long long, 0x7fffffffffffffffLL, (-0x7fffffffffffffffLL - 1))
    } else if (strcmp(name, "nlsk_boom") == 0) {
        if (!err_rec[0]) { err_rec[0] = 1; err_rec[1] = 7; err_rec[2] = 4; }
    }
}

R cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh,
                 void *st, void **p, void **ex) {
    (void)sh; (void)ex;
    const char *name = (const char *)f;
    fstream *s = (fstream *)st;
    if (strncmp(name, "nlsk_std_Dgpu_Dmatmul__", 23) == 0 && (bx != 16 || by != 16 || bz != 1))
        return 1;                                         /* CUDA_ERROR_INVALID_VALUE: not the block shape the kernel is written for */
    if (getenv("FAKE_CUDA_LOG")) {
        fprintf(stderr, "launch %s grid %u %u %u block %u %u %u stream %d%s\n", name, gx, gy, gz, bx, by, bz,
                s ? s->id : 0, s && s->capturing ? " (recorded)" : "");
    }
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_LAUNCH; x.name = name;
    x.g[0] = gx; x.g[1] = gy; x.g[2] = gz; x.b[0] = bx; x.b[1] = by; x.b[2] = bz;
    x.np = nparams(name);
    for (int i = 0; i < x.np; i++) memcpy(&x.pv[i], p[i], 8);   /* the runtime keeps each value in 8 bytes */
    return submit(st, x);
}
/* With FAKE_CUDA_IPC, every allocation is a shared file; these are this process's own (owned) and the ones it
   opened from others. */
typedef struct { void *p; size_t n; char name[64]; int owned; } shared;
static shared shares[4096];
static int nshares, ipc_cleanup;
static void ipc_at_exit(void) {
    for (int i = 0; i < nshares; i++) if (shares[i].p && shares[i].owned) shm_unlink(shares[i].name);
}
static shared *find_share(void *p) {
    for (int i = 0; i < nshares; i++) if (shares[i].p == p) return &shares[i];
    return 0;
}
static shared *new_share(void) {
    for (int i = 0; i < nshares; i++) if (!shares[i].p) return &shares[i];
    return nshares < 4096 ? &shares[nshares++] : 0;
}
static void *map_share(const char *name, size_t *n, int create) {
    int fd = shm_open(name, O_RDWR | (create ? O_CREAT | O_EXCL : 0), 0600);
    if (fd < 0) return 0;
    if (create && ftruncate(fd, (off_t)*n) != 0) { close(fd); return 0; }
    struct stat st;
    if (!create) { fstat(fd, &st); *n = (size_t)st.st_size; }
    void *p = mmap(0, *n ? *n : 1, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? 0 : p;
}
R cuMemAlloc_v2(unsigned long long *p, size_t n) {
    if (getenv("FAKE_CUDA_OOM")) return 2;                 /* CUDA_ERROR_OUT_OF_MEMORY */
    for (int i = 0; i < nstreams; i++) {
        if (streams[i]->capturing && streams[i]->mode != 2) { streams[i]->broken = 1; return 900; }
    }
    if (getenv("FAKE_CUDA_IPC")) {
        static int counter;
        if (!ipc_cleanup) { ipc_cleanup = 1; atexit(ipc_at_exit); }
        shared *sh = new_share();
        if (!sh) return 2;
        snprintf(sh->name, sizeof sh->name, "/fake-cuda-%d-%d", (int)getpid(), ++counter);
        sh->n = n ? n : 1;
        sh->p = map_share(sh->name, &sh->n, 1);
        if (!sh->p) return 2;
        sh->owned = 1;
        *p = (unsigned long long)(uintptr_t)sh->p;
    } else {
        *p = (unsigned long long)(uintptr_t)malloc(n ? n : 1);
    }
    live = (span *)realloc(live, (size_t)(nlive + 1) * sizeof(span));
    live[nlive].p = *p; live[nlive].n = n ? n : 1;
    nlive++;
    return 0;
}
R cuMemFree_v2(unsigned long long p) {
    for (int i = 0; i < nstreams; i++) {
        if (streams[i]->capturing) return 900;           /* CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED */
    }
    R r = legacy();
    if (r) return r;
    for (int i = 0; i < nlive; i++) {
        if (live[i].p != p) continue;
        shared *sh = find_share((void *)(uintptr_t)p);
        if (sh) {                                        /* a shared file: unmapped, so not poisoned and kept */
            munmap(sh->p, sh->n);
            if (sh->owned) shm_unlink(sh->name);
            sh->p = 0;
            live[i] = live[--nlive];
            return 0;
        }
        memset((void *)(uintptr_t)p, 0xa5, live[i].n);   /* poisoned: a late read gives nonsense, a kernel stops */
        if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "free %zu bytes\n", live[i].n);
        freed = (span *)realloc(freed, (size_t)(nfreed + 1) * sizeof(span));
        freed[nfreed++] = live[i];
        live[i] = live[--nlive];
        return 0;
    }
    return 1;                                            /* not allocated, or freed twice: CUDA_ERROR_INVALID_VALUE */
}
typedef struct { char b[64]; } handle;
R cuIpcGetMemHandle(handle *h, unsigned long long p) {
    shared *s = find_share((void *)(uintptr_t)p);
    if (!getenv("FAKE_CUDA_IPC") || !s) return 801;    /* CUDA_ERROR_NOT_SUPPORTED, as on WSL */
    memset(h, 0, sizeof *h);
    snprintf(h->b, sizeof h->b, "%s", s->name);
    return 0;
}
R cuIpcOpenMemHandle_v2(unsigned long long *p, handle h, unsigned flags) {
    (void)flags;
    shared *s = new_share();
    if (!s) return 2;
    snprintf(s->name, sizeof s->name, "%s", h.b);
    s->n = 0;
    s->p = map_share(s->name, &s->n, 0);
    if (!s->p) return 400;                               /* CUDA_ERROR_INVALID_HANDLE */
    s->owned = 0;
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "ipc open %s\n", s->name);
    *p = (unsigned long long)(uintptr_t)s->p;
    return 0;
}
R cuIpcCloseMemHandle(unsigned long long p) {
    shared *s = find_share((void *)(uintptr_t)p);
    if (!s || s->owned) return 400;
    munmap(s->p, s->n);
    s->p = 0;
    return 0;
}
R cuMemcpyHtoD_v2(unsigned long long d, const void *s, size_t n) {
    R r = legacy();
    if (r) return r;
    check_live(d);
    if (sticky) return sticky;
    memcpy((void *)(uintptr_t)d, s, n);
    return 0;
}
R cuMemcpyDtoH_v2(void *d, unsigned long long s, size_t n) {
    R r = legacy();
    if (r) return r;
    check_live(s);
    if (sticky) return sticky;
    memcpy(d, (void *)(uintptr_t)s, n);
    return 0;
}
R cuMemcpyDtoD_v2(unsigned long long d, unsigned long long s, size_t n) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_COPY; x.dst = d; x.src = s; x.n = n;
    return submit(NULL, x);
}
R cuMemsetD8_v2(unsigned long long d, unsigned char c, size_t n) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_MEMSET; x.dst = d; x.c = c; x.n = n;
    return submit(NULL, x);
}
R cuMemcpyDtoDAsync_v2(unsigned long long d, unsigned long long s, size_t n, void *st) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_COPY; x.dst = d; x.src = s; x.n = n;
    return submit(st, x);
}
R cuMemcpyHtoDAsync_v2(unsigned long long d, const void *s, size_t n, void *st) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_COPY; x.dst = d; x.src = (unsigned long long)(uintptr_t)s; x.n = n;
    return submit(st, x);
}
R cuMemcpyDtoHAsync_v2(void *d, unsigned long long s, size_t n, void *st) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_COPY; x.dst = (unsigned long long)(uintptr_t)d; x.src = s; x.n = n;
    return submit(st, x);
}
R cuMemsetD8Async(unsigned long long d, unsigned char c, size_t n, void *st) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_MEMSET; x.dst = d; x.c = c; x.n = n;
    return submit(st, x);
}

/* Work of another fake library (fake_cublas.c) sent to a stream like a kernel: queued, recorded or done now. The
   arguments are copied, so a graph replays them as they were. */
R fake_cuda_host_op(void *st, void (*fn)(void *), const void *arg, size_t size) {
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_HOST; x.fn = fn; x.arg = malloc(size); memcpy(x.arg, arg, size);
    if (getenv("FAKE_CUDA_LOG")) {
        fstream *s = (fstream *)st;
        fprintf(stderr, "library work on stream %d%s\n", s ? s->id : 0, s && s->capturing ? " (recorded)" : "");
    }
    return submit(st, x);
}

/* -- streams, events, graphs --------------------------------------------------------------------------------
   Built with -DFAKE_NO_STREAMS, the driver has none of these, like one older than CUDA 11.4. */
#ifndef FAKE_NO_STREAMS
R cuStreamCreate(void **st, unsigned flags) {
    (void)flags;
    if (nstreams == 256) return 2;
    fstream *s = (fstream *)calloc(1, sizeof *s);
    s->id = nstreams + 1;
    streams[nstreams++] = s;
    *st = s;
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "stream %d made\n", s->id);
    return 0;
}
R cuStreamSynchronize(void *st) {
    fstream *s = (fstream *)st;
    if (!s) return legacy();
    if (s->capturing) { s->broken = 1; return 900; }
    flush(s);
    return sticky;
}
R cuEventCreate(void **e, unsigned flags) {
    (void)flags;
    *e = calloc(1, sizeof(fevent));
    return 0;
}
R cuEventRecord(void *e, void *st) {
    fevent *ev = (fevent *)e;
    ev->done = 0; ev->s = (fstream *)st;
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_EVENT; x.ev = ev;
    return submit(st, x);
}
R cuEventQuery(void *e) {
    fevent *ev = (fevent *)e;
    if (sticky) return sticky;
    return ev->done ? 0 : 600;                            /* CUDA_ERROR_NOT_READY */
}
R cuEventSynchronize(void *e) {
    fevent *ev = (fevent *)e;
    if (!ev->done && ev->s) {
        if (ev->s->capturing) return 900;
        flush(ev->s);
    }
    return sticky;
}
R cuStreamWaitEvent(void *st, void *e, unsigned flags) {
    (void)flags;
    fevent *ev = (fevent *)e;
    fstream *s = (fstream *)st;
    if (s && s->capturing && ev->s != s) { s->broken = 1; return 900; }   /* joining other streams is not modelled */
    if (!ev->done && ev->s && ev->s != s) flush(ev->s);  /* later work on st then runs after the event's work */
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "stream %d waits for an event\n", s ? s->id : 0);
    return sticky;
}
R cuEventElapsedTime(float *ms, void *a, void *b) {
    fevent *x = (fevent *)a, *y = (fevent *)b;
    if (!x->done || !y->done) return 600;
    *ms = (float)(y->t - x->t);
    return 0;
}
R cuStreamBeginCapture_v2(void *st, int mode) {
    fstream *s = (fstream *)st;
    if (!s) return 1;                                     /* the default stream cannot record */
    if (s->capturing) return 1;
    flush(s);
    s->capturing = 1; s->mode = mode; s->broken = 0; s->cap.n = 0;
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "stream %d records\n", s->id);
    return 0;
}
R cuStreamEndCapture(void *st, void **g) {
    fstream *s = (fstream *)st;
    if (!s || !s->capturing) return 1;
    s->capturing = 0;
    *g = NULL;
    if (s->broken) return 901;                            /* CUDA_ERROR_STREAM_CAPTURE_INVALIDATED */
    fgraph *gr = (fgraph *)calloc(1, sizeof *gr);
    for (int i = 0; i < s->cap.n; i++) push(&gr->v, s->cap.v[i]);
    *g = gr;
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "graph recorded: %d steps\n", gr->v.n);
    return 0;
}
R cuGraphInstantiateWithFlags(void **e, void *g, unsigned long long flags) {
    (void)flags;
    fgraph *src = (fgraph *)g, *gr = (fgraph *)calloc(1, sizeof *gr);
    for (int i = 0; i < src->v.n; i++) push(&gr->v, src->v.v[i]);
    *e = gr;
    return 0;
}
R cuGraphLaunch(void *e, void *st) {
    fgraph *gr = (fgraph *)e;
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "graph replayed on stream %d\n", st ? ((fstream *)st)->id : 0);
    for (int i = 0; i < gr->v.n; i++) {
        R r = submit(st, gr->v.v[i]);
        if (r) return r;
    }
    return 0;
}
R cuGraphExecDestroy(void *e) { fgraph *g = (fgraph *)e; free(g->v.v); free(g); return 0; }
R cuGraphDestroy(void *e) { fgraph *g = (fgraph *)e; free(g->v.v); free(g); return 0; }
#endif
R cuGetErrorName(R r, const char **s) {
    *s = r == 2 ? "CUDA_ERROR_OUT_OF_MEMORY" : r == 700 ? "CUDA_ERROR_ILLEGAL_ADDRESS"
       : r == 900 ? "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED" : r == 901 ? "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED"
       : r == 906 ? "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT" : "CUDA_ERROR_UNKNOWN";
    return 0;
}
R cuGetErrorString(R r, const char **s) {
    *s = r == 2 ? "out of memory" : r == 700 ? "an illegal memory access was encountered"
       : r == 900 ? "operation not permitted when stream is capturing"
       : r == 901 ? "operation failed due to a previous error during capture"
       : r == 906 ? "operation would make the legacy stream depend on a capturing blocking stream" : "unknown error";
    return 0;
}
