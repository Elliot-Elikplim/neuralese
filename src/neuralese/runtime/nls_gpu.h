/* -- GPU (docs/decisions/0012-gpu.md) --------------------------------------------------------------------------
   Pasted into a program that uses a GPU, after nls_core.h and nls_tensor.h. The NVIDIA driver library is opened when
   it is first needed (libcuda.so.1 on Linux and in WSL, nvcuda.dll on Windows); nothing is linked when the program is
   built. On a machine without the driver or a GPU the program still runs: gpu.count() is 0, and moving a tensor to a
   GPU or launching a kernel stops with the reason.

   Before this header the program defines NLS_GPU_NMODS, nls_ptxs and nls_kneed (its kernels' PTX modules, one for
   each target they need, and the compute capability each needs: 0 for any), NLS_GPU_NKERNELS, nls_knames and nls_kmod
   (the kernels' PTX names and modules, in the order the launch functions number them), and NLS_GPU_NSITES and
   nls_ksites (each check in the kernels: its line and its message, a printf format taking two long longs).

   A failed check in a kernel writes the record nls_err in its module (site number + 1, two values) and ends its
   thread. The record is read when the program waits for the GPU: copying a tensor back, gpu.sync(), and the end of
   the program. Launches and copies use each device's primary context. Work goes on the device's current stream: the
   default stream unless the program picked one of its own (gpu.stream, docs/decisions/0015-streams-graphs.md).
   Streams the program makes wait for the default stream and it for them, so a copy back to the CPU, which waits for
   the whole device, sees every kernel before it. The state here is not shared between threads safely yet: one
   thread uses the GPU. */
#define NLS_GPU_RUNTIME 1
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef int nls_curesult;
typedef int nls_cudevice;
typedef void *nls_cucontext;
typedef void *nls_cumodule;
typedef void *nls_cufunction;
typedef unsigned long long nls_cuptr;

/* The driver functions used, by their exported names (the _v2 names are the 64-bit ones). */
static struct {
    nls_curesult (*Init)(unsigned);
    nls_curesult (*DriverGetVersion)(int *);
    nls_curesult (*DeviceGetCount)(int *);
    nls_curesult (*DeviceGet)(nls_cudevice *, int);
    nls_curesult (*DeviceGetName)(char *, int, nls_cudevice);
    nls_curesult (*DeviceTotalMem)(size_t *, nls_cudevice);
    nls_curesult (*DeviceGetAttribute)(int *, int, nls_cudevice);
    nls_curesult (*DevicePrimaryCtxRetain)(nls_cucontext *, nls_cudevice);
    nls_curesult (*CtxSetCurrent)(nls_cucontext);
    nls_curesult (*CtxSynchronize)(void);
    nls_curesult (*ModuleLoadDataEx)(nls_cumodule *, const void *, unsigned, int *, void **);
    nls_curesult (*ModuleGetFunction)(nls_cufunction *, nls_cumodule, const char *);
    nls_curesult (*ModuleGetGlobal)(nls_cuptr *, size_t *, nls_cumodule, const char *);
    nls_curesult (*FuncGetAttribute)(int *, int, nls_cufunction);
    nls_curesult (*LaunchKernel)(nls_cufunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 void *, void **, void **);
    nls_curesult (*MemAlloc)(nls_cuptr *, size_t);
    nls_curesult (*MemFree)(nls_cuptr);
    nls_curesult (*MemcpyHtoD)(nls_cuptr, const void *, size_t);
    nls_curesult (*MemcpyDtoH)(void *, nls_cuptr, size_t);
    nls_curesult (*MemcpyDtoD)(nls_cuptr, nls_cuptr, size_t);
    nls_curesult (*MemsetD8)(nls_cuptr, unsigned char, size_t);
    nls_curesult (*GetErrorName)(nls_curesult, const char **);
    nls_curesult (*GetErrorString)(nls_curesult, const char **);
} nls_cu;

/* Streams, events and graphs (docs/decisions/0015-streams-graphs.md). Looked up apart from the functions above, so
   that a driver without them still runs everything else; StreamCreate is NULL then, and why_streams says why. */
static struct {
    nls_curesult (*StreamCreate)(void **, unsigned);
    nls_curesult (*StreamSynchronize)(void *);
    nls_curesult (*StreamWaitEvent)(void *, void *, unsigned);
    nls_curesult (*EventCreate)(void **, unsigned);
    nls_curesult (*EventRecord)(void *, void *);
    nls_curesult (*EventQuery)(void *);
    nls_curesult (*EventSynchronize)(void *);
    nls_curesult (*EventElapsedTime)(float *, void *, void *);
    nls_curesult (*BeginCapture)(void *, int);
    nls_curesult (*EndCapture)(void *, void **);
    nls_curesult (*GraphInstantiate)(void **, void *, unsigned long long);
    nls_curesult (*GraphLaunch)(void *, void *);
    nls_curesult (*GraphExecDestroy)(void *);
    nls_curesult (*GraphDestroy)(void *);
    nls_curesult (*MemsetD8Async)(nls_cuptr, unsigned char, size_t, void *);
    nls_curesult (*MemcpyDtoDAsync)(nls_cuptr, nls_cuptr, size_t, void *);
    nls_curesult (*MemcpyHtoDAsync)(nls_cuptr, const void *, size_t, void *);
    nls_curesult (*MemcpyDtoHAsync)(void *, nls_cuptr, size_t, void *);
} nls_cus;
static const char *const nls_cus_names[] = {
    "cuStreamCreate", "cuStreamSynchronize", "cuStreamWaitEvent", "cuEventCreate", "cuEventRecord", "cuEventQuery",
    "cuEventSynchronize", "cuEventElapsedTime", "cuStreamBeginCapture_v2", "cuStreamEndCapture",
    "cuGraphInstantiateWithFlags", "cuGraphLaunch", "cuGraphExecDestroy", "cuGraphDestroy", "cuMemsetD8Async",
    "cuMemcpyDtoDAsync_v2", "cuMemcpyHtoDAsync_v2", "cuMemcpyDtoHAsync_v2"};

static const char *const nls_cu_names[] = {
    "cuInit", "cuDriverGetVersion", "cuDeviceGetCount", "cuDeviceGet", "cuDeviceGetName", "cuDeviceTotalMem_v2",
    "cuDeviceGetAttribute", "cuDevicePrimaryCtxRetain", "cuCtxSetCurrent", "cuCtxSynchronize", "cuModuleLoadDataEx",
    "cuModuleGetFunction", "cuModuleGetGlobal_v2", "cuFuncGetAttribute", "cuLaunchKernel", "cuMemAlloc_v2",
    "cuMemFree_v2", "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuMemcpyDtoD_v2", "cuMemsetD8_v2", "cuGetErrorName",
    "cuGetErrorString"};

/* device attributes (CUdevice_attribute) and the one function attribute used */
enum {
    NLS_CU_MAX_THREADS = 1, NLS_CU_MAX_BLOCK_X = 2, NLS_CU_MAX_GRID_X = 5, NLS_CU_SMS = 16, NLS_CU_CC_MAJOR = 75,
    NLS_CU_CC_MINOR = 76, NLS_CU_FUNC_MAX_THREADS = 0
};
enum { NLS_CU_JIT_ERROR_LOG = 5, NLS_CU_JIT_ERROR_LOG_SIZE = 6 };
static void *nls_cu_lib;                            /* the driver library, for functions not every driver has */
#define NLS_GPU_MAXDEV 16

static struct {
    int tried, ok, count, version;
    char why[160];                          /* why no GPU can be used, when ok is 0 or count is 0 */
    char why_streams[160];                  /* why streams cannot be used, when nls_cus.StreamCreate is NULL */
    nls_cucontext ctx[NLS_GPU_MAXDEV];
    nls_cumodule mod[NLS_GPU_MAXDEV][NLS_GPU_NMODS];
    nls_cuptr err[NLS_GPU_MAXDEV][NLS_GPU_NMODS];   /* each loaded module's nls_err on each device */
    int pending[NLS_GPU_MAXDEV];            /* kernels launched since the record was last read */
    int limits[NLS_GPU_MAXDEV][7];          /* max threads per block, max block x y z, max grid x y z; [0] 0: not read */
    nls_cufunction fn[NLS_GPU_MAXDEV][NLS_GPU_NKERNELS + 1];
} nls_gpu;

/* A driver error: stop with the driver's own words. Errors found where no line is known (gpu.sync, the end of the
   program) are reported without one. */
static void nls_gpu_stop(long line, const char *msg) __attribute__((noreturn));
static void nls_gpu_stop(long line, const char *msg) {
    if (line > 0) nls_panic(line, msg);
    nls_run_at_exit();
    fflush(stdout);
    fprintf(stderr, "panic: %s\n", msg);
    fflush(stderr);
    _Exit(101);
}
static void nls_gpu_ok(nls_curesult r, const char *what, long line) {
    if (r == 0) return;
    const char *name = "?", *text = "unknown error";
    if (nls_cu.GetErrorName) nls_cu.GetErrorName(r, &name);
    if (nls_cu.GetErrorString) nls_cu.GetErrorString(r, &text);
    char msg[320];
    snprintf(msg, sizeof msg, "GPU error while %s: %s (%s %d)", what, text, name ? name : "?", r);
    nls_gpu_stop(line, msg);
}

static void nls_gpu_at_exit(void);
static void nls_gpu_no_capture(const char *what, long line);
static void nls_gpu_capture_check(int dev, const char *what, long line);
static nls_tensor *nls_gpu_matmul(nls_tensor *a, nls_tensor *b, long line);

/* Open the driver and count the GPUs, once. 1 when the driver works (there may still be no GPU). */
static int nls_gpu_load(void) {
    if (nls_gpu.tried) return nls_gpu.ok;
    nls_gpu.tried = 1;
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    const char *libname = "nvcuda.dll";
#else
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);   /* WSL keeps it here */
    const char *libname = "libcuda.so.1";
#endif
    if (!lib) {
        snprintf(nls_gpu.why, sizeof nls_gpu.why, "no NVIDIA driver was found (%s)", libname);
        return 0;
    }
    nls_cu_lib = (void *)lib;
    void **slots = (void **)&nls_cu;
    for (size_t i = 0; i < sizeof nls_cu_names / sizeof nls_cu_names[0]; i++) {
#ifdef _WIN32
        void *f = (void *)GetProcAddress(lib, nls_cu_names[i]);
#else
        void *f = dlsym(lib, nls_cu_names[i]);
#endif
        if (!f) {
            snprintf(nls_gpu.why, sizeof nls_gpu.why, "the NVIDIA driver is too old: it has no %s", nls_cu_names[i]);
            return 0;
        }
        slots[i] = f;
    }
    void **sslots = (void **)&nls_cus;
    for (size_t i = 0; i < sizeof nls_cus_names / sizeof nls_cus_names[0]; i++) {
#ifdef _WIN32
        void *f = (void *)GetProcAddress(lib, nls_cus_names[i]);
#else
        void *f = dlsym(lib, nls_cus_names[i]);
#endif
        if (!f) {
            snprintf(nls_gpu.why_streams, sizeof nls_gpu.why_streams, "the NVIDIA driver is too old for streams and "
                     "graphs: it has no %s (CUDA 11.4 or newer is needed)", nls_cus_names[i]);
            nls_cus.StreamCreate = NULL;
            break;
        }
        sslots[i] = f;
    }
    nls_curesult r = nls_cu.Init(0);
    if (r != 0) {
        const char *text = "unknown error";
        nls_cu.GetErrorString(r, &text);
        snprintf(nls_gpu.why, sizeof nls_gpu.why, "the NVIDIA driver could not start: %s", text ? text : "?");
        return 0;
    }
    nls_cu.DriverGetVersion(&nls_gpu.version);
    int n = 0;
    nls_cu.DeviceGetCount(&n);
    if (n > NLS_GPU_MAXDEV) n = NLS_GPU_MAXDEV;
    nls_gpu.count = n;
    if (n == 0) snprintf(nls_gpu.why, sizeof nls_gpu.why, "the NVIDIA driver found no GPU");
    nls_gpu.ok = 1;
    atexit(nls_gpu_at_exit);
    return 1;
}

static int64_t nls_gpu_count(void) { return nls_gpu_load() ? nls_gpu.count : 0; }
static nls_str *nls_gpu_why(void) {
    nls_gpu_load();
    return nls_str_make(nls_gpu.why, (long)strlen(nls_gpu.why));
}
static int64_t nls_gpu_driver_version(void) { return nls_gpu_load() ? nls_gpu.version : 0; }

/* Make device dev current on this thread, starting its context the first time. */
static void nls_gpu_use(int dev, long line) {
    if (!nls_gpu_load() || nls_gpu.count == 0) {
        char msg[200];
        snprintf(msg, sizeof msg, "no GPU can be used: %s", nls_gpu.why);
        nls_gpu_stop(line, msg);
    }
    if (dev < 0 || dev >= nls_gpu.count) {
        char msg[120];
        snprintf(msg, sizeof msg, "there is no cuda:%d; this machine has %d GPU%s", dev, nls_gpu.count,
                 nls_gpu.count == 1 ? "" : "s");
        nls_gpu_stop(line, msg);
    }
    if (!nls_gpu.ctx[dev]) {
        nls_cudevice d;
        nls_gpu_ok(nls_cu.DeviceGet(&d, dev), "opening the GPU", line);
        nls_gpu_ok(nls_cu.DevicePrimaryCtxRetain(&nls_gpu.ctx[dev], d), "opening the GPU", line);
    }
    nls_gpu_ok(nls_cu.CtxSetCurrent(nls_gpu.ctx[dev]), "selecting the GPU", line);
}

static int64_t nls_gpu_attr(int64_t dev, int attr) {
    nls_gpu_use((int)dev, 0);
    nls_cudevice d;
    int v = 0;
    nls_gpu_ok(nls_cu.DeviceGet(&d, (int)dev), "reading the GPU's properties", 0);
    nls_gpu_ok(nls_cu.DeviceGetAttribute(&v, attr, d), "reading the GPU's properties", 0);
    return v;
}
static nls_str *nls_gpu_name(int64_t dev) {
    nls_gpu_use((int)dev, 0);
    nls_cudevice d;
    char name[256] = {0};
    nls_gpu_ok(nls_cu.DeviceGet(&d, (int)dev), "reading the GPU's name", 0);
    nls_gpu_ok(nls_cu.DeviceGetName(name, (int)sizeof name - 1, d), "reading the GPU's name", 0);
    return nls_str_make(name, (long)strlen(name));
}
static int64_t nls_gpu_memory(int64_t dev) {
    nls_gpu_use((int)dev, 0);
    nls_cudevice d;
    size_t bytes = 0;
    nls_gpu_ok(nls_cu.DeviceGet(&d, (int)dev), "reading the GPU's memory size", 0);
    nls_gpu_ok(nls_cu.DeviceTotalMem(&bytes, d), "reading the GPU's memory size", 0);
    return (int64_t)bytes;
}
static int64_t nls_gpu_capability(int64_t dev) {        /* 120 for compute capability 12.0 */
    return nls_gpu_attr(dev, NLS_CU_CC_MAJOR) * 10 + nls_gpu_attr(dev, NLS_CU_CC_MINOR);
}
static int64_t nls_gpu_multiprocessors(int64_t dev) { return nls_gpu_attr(dev, NLS_CU_SMS); }

/* Whether device dev can run the kernels of module m (decision 0031). */
static int nls_gpu_module_fits(int dev, int m) { return nls_kneed[m] == 0 || nls_gpu_capability(dev) >= nls_kneed[m]; }

/* Module m of the program's kernels on device dev, compiled by the driver the first time. kname names the kernel
   that needs it, for the message when the GPU is too old for it: tensor-core fragments compile for compute capability
   8.0 (f16, bf16) or 8.9 (FP8), docs/decisions/0030-tensor-cores.md. */
static void nls_gpu_module(int dev, int m, const char *kname, long line) {
    if (nls_gpu.mod[dev][m]) return;
    if (!nls_gpu_module_fits(dev, m)) {
        int64_t cc = nls_gpu_capability(dev);
        char need[200];
        snprintf(need, sizeof need, "kernel %s uses tensor cores, which need a GPU of compute capability %d.%d or "
                 "later; GPU %d is %lld.%lld", kname, nls_kneed[m] / 10, nls_kneed[m] % 10, dev, (long long)(cc / 10),
                 (long long)(cc % 10));
        nls_gpu_stop(line, need);
    }
    char log[8192] = {0};
    int opts[2] = {NLS_CU_JIT_ERROR_LOG, NLS_CU_JIT_ERROR_LOG_SIZE};
    void *vals[2] = {log, (void *)(uintptr_t)(sizeof log - 1)};
    nls_curesult r = nls_cu.ModuleLoadDataEx(&nls_gpu.mod[dev][m], nls_ptxs[m], 2, opts, vals);
    if (r != 0) {
        const char *text = "unknown error";
        nls_cu.GetErrorString(r, &text);
        char msg[8600];
        snprintf(msg, sizeof msg, "the GPU driver could not compile this program's kernels (a compiler bug, please "
                 "report): %s\n%s", text ? text : "?", log);
        nls_gpu.mod[dev][m] = 0;
        nls_gpu_stop(line, msg);
    }
    size_t size = 0;
    nls_gpu_ok(nls_cu.ModuleGetGlobal(&nls_gpu.err[dev][m], &size, nls_gpu.mod[dev][m], "nls_err"), "loading kernels",
               line);
    nls_gpu_ok(nls_cu.MemsetD8(nls_gpu.err[dev][m], 0, size), "loading kernels", line);
}

/* Every module device dev can run, loaded now: loading clears memory, which is not allowed while a graph records. */
static void nls_gpu_modules(int dev, long line) {
    for (int m = 0; m < NLS_GPU_NMODS; m++) {
        if (nls_gpu_module_fits(dev, m)) nls_gpu_module(dev, m, "", line);
    }
}

/* Stop with the first failed check in the records rec (one per module), if one failed. */
static void nls_gpu_report(unsigned long long rec[][3]) {
    for (int m = 0; m < NLS_GPU_NMODS; m++) {
        if (rec[m][0] == 0 || rec[m][0] > NLS_GPU_NSITES) continue;
        char msg[320];
        snprintf(msg, sizeof msg, nls_ksites[rec[m][0] - 1].msg, (long long)rec[m][1], (long long)rec[m][2]);
        nls_panic(nls_ksites[rec[m][0] - 1].line, msg);
    }
}

/* Wait for device dev's kernels and stop with the first failed check, if one failed. */
static void nls_gpu_wait(int dev, long line) {
    nls_gpu_no_capture("waiting for the GPU", line);
    nls_gpu_use(dev, line);
    nls_gpu_ok(nls_cu.CtxSynchronize(), "running a kernel", line);
    if (!nls_gpu.pending[dev]) return;
    nls_gpu.pending[dev] = 0;
    unsigned long long rec[NLS_GPU_NMODS][3];
    memset(rec, 0, sizeof rec);
    for (int m = 0; m < NLS_GPU_NMODS; m++) {
        if (!nls_gpu.err[dev][m]) continue;
        nls_gpu_ok(nls_cu.MemcpyDtoH(rec[m], nls_gpu.err[dev][m], sizeof rec[m]), "reading the kernels' error record",
                   line);
    }
    nls_gpu_report(rec);
}

static void nls_gpu_sync(void) {
    if (!nls_gpu.tried || !nls_gpu.ok) return;
    for (int d = 0; d < nls_gpu.count; d++) {
        if (nls_gpu.ctx[d]) nls_gpu_wait(d, 0);
    }
}
/* -- streams, events and graphs: state (docs/decisions/0015-streams-graphs.md) ---------------------------------
   Streams, events and graphs are numbered from 1 in the order they are made; stream 0 is a device's default stream.
   cur[d] is the stream that work for device d goes on. While a graph records (cap_stream > 0), every store the
   recorded work reads or writes, and every store made, is kept (its count raised) until the graph is released, so the
   memory a replay touches stays allocated; a store freed meanwhile is freed once the recording ends, since freeing
   memory is not allowed while a stream records. */
typedef struct { void *h; int dev; } nls_gpu_stream_t;
typedef struct { void *h; int dev, recorded; } nls_gpu_event_t;
typedef struct { void *exec; int dev; nls_tstore **keep; int nkeep; } nls_gpu_graph_t;
static struct {
    nls_gpu_stream_t *st; int nst;
    nls_gpu_event_t *ev; int nev;
    nls_gpu_graph_t *gr; int ngr;
    int cur[NLS_GPU_MAXDEV];
    int cap_stream, cap_dev;                 /* the stream recording a graph, and its device; 0 and -1 when none */
    nls_tstore **keep; int nkeep, ckeep;     /* stores kept for the graph being recorded */
    nls_cuptr *later; int *later_dev; int nlater, clater;   /* memory to free once the recording ends */
} nls_gs = {.cap_dev = -1};

/* The driver handle of the stream that work for device dev goes on now (NULL: the default stream). */
static void *nls_gpu_cur(int dev) { return nls_gs.cur[dev] ? nls_gs.st[nls_gs.cur[dev] - 1].h : NULL; }
static int nls_gpu_capturing(void) { return nls_gs.cap_stream > 0; }
/* At the end of the program, wait for the GPUs; not when it stops inside gpu.capture, where nothing ran. */
static void nls_gpu_at_exit(void) {
    if (!nls_gpu_capturing()) nls_gpu_sync();
}

/* Stop when a step that cannot go in a graph is taken while one records. */
static void nls_gpu_no_capture(const char *what, long line) {
    if (!nls_gpu_capturing()) return;
    char msg[320];
    snprintf(msg, sizeof msg, "%s cannot be done while a graph records (gpu.capture on stream %d of cuda:%d); do it "
             "before the recording or after it", what, nls_gs.cap_stream, nls_gs.cap_dev);
    nls_gpu_stop(line, msg);
}
/* Work for device dev while a graph records: it must go on the recording stream. */
static void nls_gpu_capture_check(int dev, const char *what, long line) {
    if (!nls_gpu_capturing()) return;
    char msg[320];
    if (dev != nls_gs.cap_dev) {
        snprintf(msg, sizeof msg, "%s on cuda:%d while a graph records on cuda:%d; a graph holds work for one GPU",
                 what, dev, nls_gs.cap_dev);
        nls_gpu_stop(line, msg);
    }
    if (nls_gs.cur[dev] != nls_gs.cap_stream) {
        snprintf(msg, sizeof msg, "%s on stream %d of cuda:%d while a graph records on stream %d; inside gpu.capture, "
                 "work goes on the recording stream", what, nls_gs.cur[dev], dev, nls_gs.cap_stream);
        nls_gpu_stop(line, msg);
    }
}
/* Keep store s for the graph being recorded (once). */
static void nls_gpu_keep(nls_tstore *s) {
    if (!nls_gpu_capturing() || !s) return;
    for (int i = 0; i < nls_gs.nkeep; i++) if (nls_gs.keep[i] == s) return;
    if (nls_gs.nkeep == nls_gs.ckeep) {
        nls_gs.ckeep = nls_gs.ckeep ? 2 * nls_gs.ckeep : 16;
        nls_gs.keep = (nls_tstore **)realloc(nls_gs.keep, (size_t)nls_gs.ckeep * sizeof *nls_gs.keep);
        if (!nls_gs.keep) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    }
    s->rc++;
    nls_gs.keep[nls_gs.nkeep++] = s;
}
/* Drop a kept store: freed when nothing else holds it. */
static void nls_gpu_unkeep(nls_tstore *s) {
    if (--s->rc == 0) {
        nls_tfree_dev(s);
        free(s);
    }
}

/* -- memory ----------------------------------------------------------------------------------------------------- */
static nls_tstore *nls_gpu_store(int dev, size_t bytes, long line) {
    nls_gpu_use(dev, line);
    nls_cuptr p = 0;
    nls_curesult r = nls_cu.MemAlloc(&p, bytes ? bytes : 1);
    if (r != 0) {
        char what[96];
        snprintf(what, sizeof what, "allocating %zu bytes on cuda:%d", bytes, dev);
        nls_gpu_ok(r, what, line);
    }
    nls_tstore *s = (nls_tstore *)nls_malloc(sizeof *s);
    s->rc = 1; s->dev = NLS_DEV_CUDA; s->dev_index = dev; s->bytes = bytes; s->data = (void *)(uintptr_t)p;
    nls_gpu_keep(s);                                     /* made while a graph records: the graph may write it */
    return s;
}
static void nls_gpu_free_store(nls_tstore *s) {
    if (!nls_gpu.ctx[s->dev_index]) return;
    nls_cuptr p = (nls_cuptr)(uintptr_t)s->data;
    if (nls_gpu_capturing()) {                          /* not allowed now: freed when the recording ends */
        if (nls_gs.nlater == nls_gs.clater) {
            nls_gs.clater = nls_gs.clater ? 2 * nls_gs.clater : 16;
            nls_gs.later = (nls_cuptr *)realloc(nls_gs.later, (size_t)nls_gs.clater * sizeof *nls_gs.later);
            nls_gs.later_dev = (int *)realloc(nls_gs.later_dev, (size_t)nls_gs.clater * sizeof *nls_gs.later_dev);
            if (!nls_gs.later || !nls_gs.later_dev) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
        }
        nls_gs.later[nls_gs.nlater] = p;
        nls_gs.later_dev[nls_gs.nlater++] = s->dev_index;
        return;
    }
    nls_cu.CtxSetCurrent(nls_gpu.ctx[s->dev_index]);
    nls_cu.MemFree(p);                                   /* waits for kernels that use it; errors surface later */
}
static nls_tstore *nls_gpu_dup_store(nls_tstore *s) {
    int dev = s->dev_index;
    nls_tstore *d = nls_gpu_store(dev, s->bytes, 0);
    nls_cuptr to = (nls_cuptr)(uintptr_t)d->data, from = (nls_cuptr)(uintptr_t)s->data;
    if (nls_cus.StreamCreate) {
        nls_gpu_capture_check(dev, "copying a tensor", 0);
        nls_gpu_keep(s);
        nls_gpu_ok(nls_cus.MemcpyDtoDAsync(to, from, s->bytes, nls_gpu_cur(dev)), "copying a tensor on the GPU", 0);
    } else {
        nls_gpu_ok(nls_cu.MemcpyDtoD(to, from, s->bytes), "copying a tensor on the GPU", 0);
    }
    return d;
}

/* "cpu", "cuda" (cuda:0) or "cuda:N" into a device kind and index; 0 when the text is none of them. */
static int nls_gpu_parse(const nls_str *w, int *dev, int *idx) {
    if (w->len == 3 && memcmp(w->data, "cpu", 3) == 0) { *dev = NLS_DEV_CPU; *idx = 0; return 1; }
    if (w->len < 4 || memcmp(w->data, "cuda", 4) != 0) return 0;
    *dev = NLS_DEV_CUDA; *idx = 0;
    if (w->len == 4) return 1;
    if (w->data[4] != ':' || w->len == 5 || w->len > 8) return 0;
    int n = 0;
    for (long i = 5; i < w->len; i++) {
        if (w->data[i] < '0' || w->data[i] > '9') return 0;
        n = n * 10 + (w->data[i] - '0');
    }
    *idx = n;
    return 1;
}

static size_t nls_tbytes(const nls_tensor *t) { return ((size_t)t->numel * (size_t)nls_dtype_bits[t->dtype] + 7) / 8; }

/* t.to(device): the same tensor when it is already there, otherwise a contiguous copy on that device. */
static nls_tensor *nls_t_to(nls_tensor *t, nls_str *where, long line) {
    int dev, idx;
    if (!nls_gpu_parse(where, &dev, &idx)) {
        nls_tfail(line, "unknown device \"%.40s\": use \"cpu\", \"cuda\" or \"cuda:N\"", where->data);
    }
    if (t->dev == dev && t->dev_index == idx) return nls_t_retain(t);
    nls_gpu_no_capture("moving a tensor between the CPU and a GPU", line);
    nls_tfree_dev = nls_gpu_free_store;
    nls_tdup_dev = nls_gpu_dup_store;
    nls_tmatmul_dev = nls_gpu_matmul;
    if (t->dev != NLS_DEV_CPU) {                 /* GPU tensors are contiguous and start at their storage */
        nls_gpu_wait(t->dev_index, line);
        nls_tensor *c = nls_t_new(t->dtype, t->ndim, t->shape, 0, line);
        nls_gpu_ok(nls_cu.MemcpyDtoH(c->st->data, (nls_cuptr)(uintptr_t)t->st->data, nls_tbytes(t)),
                   "copying a tensor from the GPU", line);
        if (dev == NLS_DEV_CPU) return c;
        nls_tensor *r = nls_t_to(c, where, line);   /* from one GPU to another, through the CPU */
        nls_t_release(c);
        return r;
    }
    nls_tensor *c = (nls_tcontig(t) && t->offset == 0) ? nls_t_retain(t) : nls_t_clone(t, line);
    size_t bytes = nls_tbytes(c);
    nls_tstore *s = nls_gpu_store(idx, bytes, line);
    nls_gpu_ok(nls_cu.MemcpyHtoD((nls_cuptr)(uintptr_t)s->data, c->st->data, bytes), "copying a tensor to the GPU",
               line);
    nls_tensor *r = (nls_tensor *)nls_malloc(sizeof *r);
    *r = *c;
    r->rc = 1; r->offset = 0; r->dev = NLS_DEV_CUDA; r->dev_index = idx; r->st = s;
    nls_t_release(c);
    return r;
}

/* -- launches --------------------------------------------------------------------------------------------------- */
typedef struct {
    int k, dev, cpu;     /* cpu: the tensors given so far are on the CPU, so it runs there (nls_kcpu.h) */
    const char *kname;
    long line;
    unsigned grid[3], block[3];
    int n;
    unsigned long long vals[160];   /* elementwise kernels take up to 137 (nls_fuse.h) */
    void *params[160];
    nls_tstore *st[80];  /* the tensors' storage, kept when a graph records the launch: one per two vals */
    int nst;
} nls_klaunch;

static void nls_kdims(nls_list *l, unsigned out[3], const char *what, const char *kname, long line) {
    if (l->len < 1 || l->len > 3) {
        nls_tfail(line, "the %s of a launch of %s is 1 to 3 numbers, got %ld", what, kname, l->len);
    }
    for (int i = 0; i < 3; i++) {
        int64_t v = i < l->len ? ((int64_t *)l->data)[i] : 1;
        if (v < 1 || v > 0x7fffffff) {
            nls_tfail(line, "the %s of a launch of %s must be from 1 to 2147483647, got %lld", what, kname,
                      (long long)v);
        }
        out[i] = (unsigned)v;
    }
}

/* Every launch starts here, so no field is left with what was on the stack: a stale nst made gpu.capture keep
   storage that was never given and crash. dev is -1 when the tensor arguments decide it. */
static void nls_kstart(nls_klaunch *L, int k, int dev, const char *kname, long line) {
    L->k = k; L->dev = dev; L->cpu = 0; L->kname = kname; L->line = line; L->n = 0; L->nst = 0;
}

static void nls_kbegin(nls_klaunch *L, int k, const char *kname, nls_list *grid, nls_list *block, long line) {
    nls_kstart(L, k, -1, kname, line);
    nls_kdims(grid, L->grid, "grid size (blocks)", kname, line);
    nls_kdims(block, L->block, "block size (threads)", kname, line);
}
/* The index of the kernel whose PTX name is cname, for the kernels the runtime launches itself; -1 when the program
   does not have it. */
static int nls_kfind(const char *cname) {
    for (int k = 0; k < NLS_GPU_NKERNELS; k++) {
        if (strcmp(nls_knames[k], cname) == 0) return k;
    }
    return -1;
}
static void nls_kput(nls_klaunch *L, const void *v, size_t size) {
    if (L->n == 160) nls_tfail(L->line, "kernel %s takes more than 160 values (a tensor counts as two)", L->kname);
    L->vals[L->n] = 0;
    memcpy(&L->vals[L->n], v, size);
    L->params[L->n] = &L->vals[L->n];
    L->n++;
}
static void nls_karg_i64(nls_klaunch *L, int64_t v) { nls_kput(L, &v, 8); }
static void nls_karg_f64(nls_klaunch *L, double v) { nls_kput(L, &v, 8); }
static void nls_karg_f32(nls_klaunch *L, double v) { float f = (float)v; nls_kput(L, &f, 4); }
static void nls_karg_bool(nls_klaunch *L, bool v) { uint32_t b = v ? 1 : 0; nls_kput(L, &b, 4); }
static void nls_karg_i32(nls_klaunch *L, int64_t v, const char *pname) {
    if (v < INT32_MIN || v > INT32_MAX) {
        nls_tfail(L->line, "%lld does not fit in an i32, the type of %s in kernel %s", (long long)v, pname, L->kname);
    }
    int32_t x = (int32_t)v;
    nls_kput(L, &x, 4);
}
/* A tensor argument: its address and its element count. Every tensor must be on the same device: all on the CPU,
   where the kernel then runs (decision 0014), or all on one GPU. */
static void nls_karg_tensor(nls_klaunch *L, nls_tensor *t, const char *pname) {
    if (t->dev != NLS_DEV_CUDA) {
        if (L->dev >= 0) {
            nls_tfail(L->line, "%s is on the CPU, and an earlier tensor given to kernel %s is on cuda:%d; move it "
                      "there with .to(\"cuda:%d\")", pname, L->kname, L->dev, L->dev);
        }
        L->cpu = 1;
    } else if (L->cpu) {
        nls_tfail(L->line, "%s is on cuda:%d, and an earlier tensor given to kernel %s is on the CPU", pname,
                  t->dev_index, L->kname);
    } else if (L->dev < 0) L->dev = t->dev_index;
    else if (t->dev_index != L->dev) {
        nls_tfail(L->line, "%s is on cuda:%d, and an earlier tensor given to kernel %s is on cuda:%d", pname,
                  t->dev_index, L->kname, L->dev);
    }
    if (!nls_tcontig(t) || t->offset != 0) nls_tfail(L->line, "%s must be contiguous for kernel %s", pname, L->kname);
    unsigned long long p = (unsigned long long)(uintptr_t)t->st->data;
    int64_t n = t->numel;
    if (L->nst < (int)(sizeof L->st / sizeof L->st[0])) L->st[L->nst++] = t->st;
    nls_kput(L, &p, 8);
    nls_kput(L, &n, 8);
}

static void nls_klaunch_go(nls_klaunch *L) {
    int dev = L->dev < 0 ? 0 : L->dev;
    char what[160];
    snprintf(what, sizeof what, "launching kernel %s", L->kname);
    nls_gpu_capture_check(dev, what, L->line);
    nls_gpu_use(dev, L->line);
    nls_gpu_module(dev, nls_kmod[L->k], L->kname, L->line);
    if (!nls_gpu.fn[dev][L->k]) {
        nls_gpu_ok(nls_cu.ModuleGetFunction(&nls_gpu.fn[dev][L->k], nls_gpu.mod[dev][nls_kmod[L->k]], nls_knames[L->k]),
                   "loading a kernel", L->line);
    }
    int *lim = nls_gpu.limits[dev];
    if (!lim[0]) {
        nls_cudevice d;
        nls_gpu_ok(nls_cu.DeviceGet(&d, dev), "reading the GPU's limits", L->line);
        int attrs[7] = {NLS_CU_MAX_THREADS, NLS_CU_MAX_BLOCK_X, NLS_CU_MAX_BLOCK_X + 1, NLS_CU_MAX_BLOCK_X + 2,
                        NLS_CU_MAX_GRID_X, NLS_CU_MAX_GRID_X + 1, NLS_CU_MAX_GRID_X + 2};
        for (int i = 0; i < 7; i++) nls_gpu_ok(nls_cu.DeviceGetAttribute(&lim[i], attrs[i], d), "reading the GPU's limits", L->line);
    }
    static const char axes[3] = {'x', 'y', 'z'};
    for (int i = 0; i < 3; i++) {
        if ((int64_t)L->block[i] > lim[1 + i]) {
            nls_tfail(L->line, "kernel %s: a block of %u threads along %c is more than cuda:%d allows (%d)", L->kname,
                      L->block[i], axes[i], dev, lim[1 + i]);
        }
        if ((int64_t)L->grid[i] > lim[4 + i]) {
            nls_tfail(L->line, "kernel %s: a grid of %u blocks along %c is more than cuda:%d allows (%d)", L->kname,
                      L->grid[i], axes[i], dev, lim[4 + i]);
        }
    }
    int fmax = 0;
    nls_gpu_ok(nls_cu.FuncGetAttribute(&fmax, NLS_CU_FUNC_MAX_THREADS, nls_gpu.fn[dev][L->k]), "reading a kernel's limits",
               L->line);
    int64_t threads = (int64_t)L->block[0] * L->block[1] * L->block[2];
    if (threads > fmax) {
        nls_tfail(L->line, "kernel %s: a block of %lld threads is more than it can run with on cuda:%d (%d)", L->kname,
                  (long long)threads, dev, fmax);
    }
    nls_gpu_ok(nls_cu.LaunchKernel(nls_gpu.fn[dev][L->k], L->grid[0], L->grid[1], L->grid[2], L->block[0], L->block[1],
                                   L->block[2], 0, nls_gpu_cur(dev), L->params, NULL),
               "launching a kernel", L->line);
    if (nls_gpu_capturing()) {
        for (int i = 0; i < L->nst; i++) nls_gpu_keep(L->st[i]);
    } else {
        nls_gpu.pending[dev] = 1;
    }
}

/* -- NVIDIA libraries: cuBLAS ----------------------------------------------------------------------------------
   Opened the first time a program multiplies two GPU tensors. The library is looked for in the folders named by
   NLS_CUDA_LIBS (separated by ':' or ';'), then by name on the system's library path, then in the CUDA toolkit's
   folder and in Python environments that installed NVIDIA's wheels or PyTorch, which carry their own copy. Nothing is
   downloaded or installed. Where cuBLAS is not found, or NLS_CUBLAS=off, t.matmul uses the kernels in std.gpu.
   NLS_CUDA_SEARCH=off looks only in NLS_CUDA_LIBS: the tests set it so that a real cuBLAS or NCCL on the machine
   (PyTorch's, say) never stands in for their fakes. */
#ifndef _WIN32
#include <glob.h>
#endif

static void *nls_cuda_lib_at(const char *path) {
#ifdef _WIN32
    return (void *)LoadLibraryA(path);
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}
static void *nls_cuda_sym(void *lib, const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

/* names: the library's file names, newest first; sub: its folder inside NVIDIA's wheels (nvidia/<sub>/lib). */
static void *nls_cuda_lib(const char *const *names, const char *sub) {
    char path[4096];
    const char *dirs = getenv("NLS_CUDA_LIBS");
    while (dirs && *dirs) {
        size_t n = strcspn(dirs, ":;");
        for (int i = 0; names[i] && n > 0 && n < 3000; i++) {
            snprintf(path, sizeof path, "%.*s/%s", (int)n, dirs, names[i]);
            void *h = nls_cuda_lib_at(path);
            if (h) return h;
        }
        dirs += n + (dirs[n] != 0);
    }
    const char *search = getenv("NLS_CUDA_SEARCH");
    if (search && strcmp(search, "off") == 0) return NULL;
    for (int i = 0; names[i]; i++) {
        void *h = nls_cuda_lib_at(names[i]);
        if (h) return h;
    }
#ifndef _WIN32
    const char *home = getenv("HOME");
    const char *pats[] = {"/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib",
                          "%s/.local/lib/python3*/site-packages/nvidia/%s/lib", "%s/*/lib/python3*/site-packages/nvidia/%s/lib",
                          "%s/*/envs/*/lib/python3*/site-packages/nvidia/%s/lib", "/usr/lib/python3*/*-packages/nvidia/%s/lib",
                          "/usr/local/lib/python3*/*-packages/nvidia/%s/lib", "%s/.local/lib/python3*/site-packages/torch/lib",
                          "%s/*/lib/python3*/site-packages/torch/lib", "%s/*/envs/*/lib/python3*/site-packages/torch/lib"};
    for (size_t p = 0; p < sizeof pats / sizeof pats[0]; p++) {
        char pat[1024];
        if (pats[p][0] == '%') {
            if (!home) continue;
            snprintf(pat, sizeof pat, pats[p], home, sub);
        } else {
            snprintf(pat, sizeof pat, pats[p], sub);
        }
        glob_t g;
        if (glob(pat, 0, NULL, &g) != 0) continue;
        for (size_t k = g.gl_pathc; k-- > 0;) {             /* the last match is usually the newest Python */
            for (int i = 0; names[i]; i++) {
                snprintf(path, sizeof path, "%s/%s", g.gl_pathv[k], names[i]);
                void *h = nls_cuda_lib_at(path);
                if (h) { globfree(&g); return h; }
            }
        }
        globfree(&g);
    }
#endif
    return NULL;
}

static struct {
    int tried;
    int (*Create)(void **);
    int (*SetStream)(void *, void *);
    int (*Sgemm)(void *, int, int, int, int, int, const float *, const float *, int, const float *, int, const float *,
                 float *, int);
    int (*Dgemm)(void *, int, int, int, int, int, const double *, const double *, int, const double *, int,
                 const double *, double *, int);
    int (*SgemmB)(void *, int, int, int, int, int, const float *, const float *, int, long long, const float *, int,
                  long long, const float *, float *, int, long long, int);
    int (*DgemmB)(void *, int, int, int, int, int, const double *, const double *, int, long long, const double *, int,
                  long long, const double *, double *, int, long long, int);
    void *handle[NLS_GPU_MAXDEV];
} nls_cublas;

static const char *nls_cublas_status(int s) {
    switch (s) {
    case 1: return "not initialized";
    case 3: return "out of memory";
    case 7: return "invalid value";
    case 8: return "not supported by this GPU";
    case 13: return "the GPU stopped while running it";
    case 14: return "internal error";
    case 15: return "not supported";
    default: return "unknown error";
    }
}

/* Opens cuBLAS the first time; true when it was found, has every function used here, and NLS_CUBLAS is not "off". */
static bool nls_gpu_cublas(void) {
    if (!nls_cublas.tried) {
        nls_cublas.tried = 1;
#ifdef _WIN32
        static const char *const names[] = {"cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll", 0};
#else
        static const char *const names[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so", 0};
#endif
        void *lib = nls_cuda_lib(names, "cublas");
        if (lib) {
            nls_cublas.Create = (int (*)(void **))nls_cuda_sym(lib, "cublasCreate_v2");
            *(void **)&nls_cublas.SetStream = nls_cuda_sym(lib, "cublasSetStream_v2");
            *(void **)&nls_cublas.Sgemm = nls_cuda_sym(lib, "cublasSgemm_v2");
            *(void **)&nls_cublas.Dgemm = nls_cuda_sym(lib, "cublasDgemm_v2");
            *(void **)&nls_cublas.SgemmB = nls_cuda_sym(lib, "cublasSgemmStridedBatched");
            *(void **)&nls_cublas.DgemmB = nls_cuda_sym(lib, "cublasDgemmStridedBatched");
            if (!nls_cublas.Create || !nls_cublas.SetStream || !nls_cublas.Sgemm || !nls_cublas.Dgemm || !nls_cublas.SgemmB || !nls_cublas.DgemmB)
                nls_cublas.Create = NULL;
        }
    }
    const char *use = getenv("NLS_CUBLAS");
    return nls_cublas.Create != NULL && !(use && strcmp(use, "off") == 0);
}

/* The cuBLAS handle for device dev, or NULL when the library was not found. */
static void *nls_cublas_on(int dev, long line) {
    if (!nls_gpu_cublas()) return NULL;
    nls_gpu_use(dev, line);
    if (!nls_cublas.handle[dev]) {
        int s = nls_cublas.Create(&nls_cublas.handle[dev]);
        if (s != 0) {
            char msg[160];
            snprintf(msg, sizeof msg, "cuBLAS could not start on cuda:%d: %s (status %d)", dev, nls_cublas_status(s), s);
            nls_gpu_stop(line, msg);
        }
    }
    return nls_cublas.handle[dev];
}

static nls_tensor *nls_gpu_new(int dtype, int ndim, const int64_t *shape, int dev, long line) {
    nls_tensor *t = (nls_tensor *)nls_malloc(sizeof *t);
    memset(t, 0, sizeof *t);
    t->rc = 1; t->dtype = dtype; t->dev = NLS_DEV_CUDA; t->dev_index = dev; t->ndim = ndim;
    t->numel = nls_tcount(ndim, shape, dtype, line);
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    nls_tset_contig(t);
    t->st = nls_gpu_store(dev, nls_tbytes(t), line);
    return t;
}

/* a.matmul(b) for two GPU tensors, with the CPU's rules for shapes: 1-axis tensors are a row on the left and a
   column on the right, and leading axes are batches. On the GPU the batch axes must be equal for now, or one side
   must have none, and then it is used for every batch (stride 0); size-1 axes are not stretched yet. Tensors are row-major, cuBLAS is column-major, so C = A B is worked out as C^T = B^T A^T. */
static nls_tensor *nls_gpu_matmul(nls_tensor *a, nls_tensor *b, long line) {
    if (a->dev_index != b->dev_index)
        nls_tfail(line, "cannot multiply a tensor on cuda:%d by one on cuda:%d", a->dev_index, b->dev_index);
    if (a->dtype != b->dtype)
        nls_tfail(line, "cannot multiply a Tensor<%s> by a Tensor<%s>", nls_dtype_name[a->dtype], nls_dtype_name[b->dtype]);
    int narrow = a->dtype == NLS_F16 || a->dtype == NLS_BF16 || a->dtype == NLS_F8E4M3 || a->dtype == NLS_F8E5M2;
    if (a->dtype != NLS_F32 && a->dtype != NLS_F64 && !narrow)
        nls_tfail(line,
                  "a matrix product on the GPU takes f32 or f64 tensors, or f16, bf16, f8e4m3 or f8e5m2 on tensor cores, "
                  "not %s",
                  nls_dtype_name[a->dtype]);
    if (a->ndim == 0 || b->ndim == 0)
        nls_tfail(line, "a matrix product needs tensors with at least one axis, not shapes %s and %s", nls_tshp(a), nls_tshp(b));
    int va = a->ndim == 1, vb = b->ndim == 1;
    int64_t M = va ? 1 : a->shape[a->ndim - 2], K = a->shape[a->ndim - 1];
    int64_t Kb = vb ? b->shape[0] : b->shape[b->ndim - 2], N = vb ? 1 : b->shape[b->ndim - 1];
    if (K != Kb)
        nls_tfail(line, "cannot multiply shapes %s and %s: the left side has %lld columns and the right side %lld rows",
                  nls_tshp(a), nls_tshp(b), (long long)K, (long long)Kb);
    int na = va ? 0 : a->ndim - 2, nb = vb ? 0 : b->ndim - 2, nd = na > nb ? na : nb;
    int64_t shape[NLS_TMAX], batch = 1;
    for (int i = 0; i < nd; i++) {
        int ia = i - (nd - na), ib = i - (nd - nb);
        int64_t x = ia >= 0 ? a->shape[ia] : -1, y = ib >= 0 ? b->shape[ib] : -1;
        if (x != y && na != 0 && nb != 0)
            nls_tfail(line, "cannot multiply shapes %s and %s on the GPU: the batch axes must be the same there for now",
                      nls_tshp(a), nls_tshp(b));
        if (x < 0) x = y;
        shape[i] = x;
        batch *= x;
    }
    int r = nd;
    if (!va) shape[r++] = M;
    if (!vb) shape[r++] = N;
    if (M > INT32_MAX || N > INT32_MAX || K > INT32_MAX || batch > INT32_MAX)
        nls_tfail(line, "a matrix product on the GPU takes sides of at most 2147483647 for now");
    int dev = a->dev_index;
    nls_gpu_capture_check(dev, "a matrix product", line);
    nls_tensor *c = nls_gpu_new(a->dtype, r, shape, dev, line);
    if (c->numel == 0) return c;
    if (K == 0) {
        if (nls_cus.StreamCreate) {
            nls_gpu_ok(nls_cus.MemsetD8Async((nls_cuptr)(uintptr_t)c->st->data, 0, nls_tbytes(c), nls_gpu_cur(dev)),
                       "clearing a tensor", line);
        } else {
            nls_gpu_ok(nls_cu.MemsetD8((nls_cuptr)(uintptr_t)c->st->data, 0, nls_tbytes(c)), "clearing a tensor", line);
        }
        return c;
    }
    if (narrow) {                           /* tensor cores: std.gpu's own kernels (decision 0031) */
        static const char *const kn[] = {[NLS_F16] = "nlsk_std_Dgpu_Dmatmul__f16", [NLS_BF16] = "nlsk_std_Dgpu_Dmatmul__bf16",
                                         [NLS_F8E4M3] = "nlsk_std_Dgpu_Dmatmul__f8e4m3",
                                         [NLS_F8E5M2] = "nlsk_std_Dgpu_Dmatmul__f8e5m2"};
        static const char *const shown[] = {[NLS_F16] = "gpu.matmul_f16", [NLS_BF16] = "gpu.matmul_bf16",
                                            [NLS_F8E4M3] = "gpu.matmul_f8e4m3", [NLS_F8E5M2] = "gpu.matmul_f8e5m2"};
        int k = nls_kfind(kn[a->dtype]);
        if (k < 0) nls_tfail(line, "the GPU matrix product kernels are missing from this program (std.gpu)");
        nls_gpu_use(dev, line);
        if (!nls_gpu_module_fits(dev, nls_kmod[k])) {
            int64_t cc = nls_gpu_capability(dev);
            nls_tfail(line, "a matrix product of %s tensors on the GPU uses tensor cores, which need compute capability "
                      "%d.%d or later; cuda:%d is %lld.%lld (multiply .f32() copies there instead)",
                      nls_dtype_name[a->dtype], nls_kneed[nls_kmod[k]] / 10, nls_kneed[nls_kmod[k]] % 10, dev,
                      (long long)(cc / 10), (long long)(cc % 10));
        }
        nls_klaunch L;
        L.k = k; L.dev = -1; L.cpu = 0; L.kname = shown[a->dtype]; L.line = line; L.n = 0; L.nst = 0;
        L.block[0] = 128; L.block[1] = 1; L.block[2] = 1;  /* 64 x 64 tiles of c; blocks loop when the grid is short */
        int64_t gx = (N + 63) / 64, gy = (M + 63) / 64;
        L.grid[0] = (unsigned)(gx < 2147483647 ? gx : 2147483647); L.grid[1] = (unsigned)(gy < 65535 ? gy : 65535);
        L.grid[2] = (unsigned)(batch < 65535 ? batch : 65535);
        nls_karg_tensor(&L, a, "a");
        nls_karg_tensor(&L, b, "b");
        nls_karg_tensor(&L, c, "c");
        int64_t args[6] = {M, N, K, na ? M * K : 0, nb ? K * N : 0, batch};
        for (int i = 0; i < 6; i++) nls_karg_i64(&L, args[i]);
        nls_klaunch_go(&L);
        return c;
    }
    void *h = nls_cublas_on(dev, line);
    if (!h) {                               /* no cuBLAS: std.gpu's own tiled kernel (decision 0016) */
        int f32 = a->dtype == NLS_F32;
        /* 128 x 128 tiles when there are at least two for each of the GPU's multiprocessors (two blocks of the big
           kernel fit on one) and they cover at most 1/8 more of c than 64 x 64 tiles would, else 64 x 64: a side
           of 64 in 128-wide tiles works out twice what it needs, and small products need the four times as many
           blocks to keep a GPU busy (decision 0016, step 4) */
        static int64_t sms[NLS_GPU_MAXDEV];
        if (!sms[dev]) sms[dev] = nls_gpu_multiprocessors(dev);
        int64_t big = ((M + 127) / 128) * ((N + 127) / 128), small = ((M + 63) / 64) * ((N + 63) / 64);
        int64_t tile = f32 && big * batch >= 2 * sms[dev] && big * 4 * 8 <= small * 9 ? 128 : 64;
        const char *kn = tile == 128 ? "nlsk_std_Dgpu_Dmatmul__f32__t128"
                         : f32       ? "nlsk_std_Dgpu_Dmatmul__f32"
                                     : "nlsk_std_Dgpu_Dmatmul__f64";
        int k = nls_kfind(kn);
        if (k < 0) nls_tfail(line, "the GPU matrix product kernels are missing from this program (std.gpu)");
        nls_klaunch L;
        nls_kstart(&L, k, -1, f32 ? "gpu.matmul_f32" : "gpu.matmul_f64", line);
        L.block[0] = 16; L.block[1] = 16; L.block[2] = 1;  /* tile x tile pieces of c; blocks loop when the grid is short */
        int64_t gx = (N + tile - 1) / tile, gy = (M + tile - 1) / tile;
        L.grid[0] = (unsigned)(gx < 2147483647 ? gx : 2147483647); L.grid[1] = (unsigned)(gy < 65535 ? gy : 65535);
        L.grid[2] = (unsigned)(batch < 65535 ? batch : 65535);
        nls_karg_tensor(&L, a, "a");
        nls_karg_tensor(&L, b, "b");
        nls_karg_tensor(&L, c, "c");
        int64_t args[6] = {M, N, K, na ? M * K : 0, nb ? K * N : 0, batch};
        for (int i = 0; i < 6; i++) nls_karg_i64(&L, args[i]);
        nls_klaunch_go(&L);
        return c;
    }
    nls_gpu_keep(a->st);
    nls_gpu_keep(b->st);
    int s = nls_cublas.SetStream(h, nls_gpu_cur(dev));
    if (s != 0) {
        char msg[160];
        snprintf(msg, sizeof msg, "cuBLAS could not use the stream on cuda:%d: %s (status %d)", dev, nls_cublas_status(s), s);
        nls_gpu_stop(line, msg);
    }
    int m = (int)N, n = (int)M, k = (int)K;              /* the column-major product C^T (N x M) = B^T (N x K) A^T */
    const void *A = a->st->data, *B = b->st->data;
    void *C = c->st->data;
    if (a->dtype == NLS_F32) {
        const float one = 1, zero = 0;
        if (batch == 1) s = nls_cublas.Sgemm(h, 0, 0, m, n, k, &one, B, m, A, k, &zero, C, m);
        else s = nls_cublas.SgemmB(h, 0, 0, m, n, k, &one, B, m, nb ? (long long)K * N : 0, A, k, na ? (long long)M * K : 0, &zero, C, m,
                                   (long long)M * N, (int)batch);
    } else {
        const double one = 1, zero = 0;
        if (batch == 1) s = nls_cublas.Dgemm(h, 0, 0, m, n, k, &one, B, m, A, k, &zero, C, m);
        else s = nls_cublas.DgemmB(h, 0, 0, m, n, k, &one, B, m, nb ? (long long)K * N : 0, A, k, na ? (long long)M * K : 0, &zero, C, m,
                                   (long long)M * N, (int)batch);
    }
    if (s != 0) {
        nls_t_release(c);
        char msg[160];
        snprintf(msg, sizeof msg, "cuBLAS could not multiply on cuda:%d: %s (status %d)", dev, nls_cublas_status(s), s);
        nls_gpu_stop(line, msg);
    }
    return c;
}

/* -- collectives through NCCL (docs/decisions/0013-collectives.md) ----------------------------------------------------
   nls_dist.h calls these for tensors on a GPU; this is the only place that knows NCCL. NCCL is opened the first time a
   collective gets a GPU tensor, found as cuBLAS is (NLS_CUDA_LIBS, the system, the CUDA toolkit, NVIDIA's Python
   wheels under nvidia/nccl/lib, PyTorch's lib folder). Each process has one communicator, on the GPU of its local
   rank; rank 0 makes the run's id and nls_dist.h hands it to the others. Collectives go on the GPU's current stream
   (docs/decisions/0015-streams-graphs.md), after the work already sent to it, and the result is a new tensor on the
   same GPU. */
typedef struct { char internal[128]; } nls_nccl_id;
static struct {
    int tried, dev;
    char why[200], version[48];
    void *comm;
    int (*GetVersion)(int *);
    int (*GetUniqueId)(nls_nccl_id *);
    int (*CommInitRank)(void **, int, nls_nccl_id, int);
    int (*CommDestroy)(void *);
    int (*AllReduce)(const void *, void *, size_t, int, int, void *, void *);
    int (*Send)(const void *, size_t, int, int, void *, void *);
    int (*Recv)(void *, size_t, int, int, void *, void *);
    int (*GroupStart)(void);
    int (*GroupEnd)(void);
    const char *(*GetErrorString)(int);
} nls_nccl;

static int nls_nccl_load(void) {
    if (nls_nccl.tried) return nls_nccl.GetVersion != NULL;
    nls_nccl.tried = 1;
#ifdef _WIN32
    snprintf(nls_nccl.why, sizeof nls_nccl.why, "NCCL is built for Linux only, so collectives on a GPU need Linux or WSL");
    return 0;
#else
    static const char *const names[] = {"libnccl.so.2", "libnccl.so", 0};
    void *lib = nls_cuda_lib(names, "nccl");
    if (!lib) {
        snprintf(nls_nccl.why, sizeof nls_nccl.why, "NCCL was not found (libnccl.so.2); install it, or point "
                 "NLS_CUDA_LIBS at its folder");
        return 0;
    }
    static const char *const fns[] = {"ncclGetVersion", "ncclGetUniqueId", "ncclCommInitRank", "ncclCommDestroy",
                                      "ncclAllReduce", "ncclSend", "ncclRecv", "ncclGroupStart", "ncclGroupEnd",
                                      "ncclGetErrorString"};
    void **slots = (void **)&nls_nccl.GetVersion;
    for (size_t i = 0; i < sizeof fns / sizeof fns[0]; i++) {
        slots[i] = nls_cuda_sym(lib, fns[i]);
        if (!slots[i]) {
            snprintf(nls_nccl.why, sizeof nls_nccl.why, "the NCCL found is too old: it has no %s (2.7 or newer is needed)", fns[i]);
            nls_nccl.GetVersion = NULL;
            return 0;
        }
    }
    int v = 0;
    nls_nccl.GetVersion(&v);
    snprintf(nls_nccl.version, sizeof nls_nccl.version, "NCCL %d.%d.%d", v / 10000, v / 100 % 100, v % 100);
    return 1;
#endif
}

static const char *nls_gpu_coll_library(void) {
    if (!nls_gpu_load()) return nls_gpu.why;
    return nls_nccl_load() ? nls_nccl.version : nls_nccl.why;
}

static void nls_nccl_ok(int r, const char *what) {
    if (r == 0) return;
    char msg[320];
    snprintf(msg, sizeof msg, "NCCL failed in %s: %s (%d)", what, nls_nccl.GetErrorString(r), r);
    nls_gpu_stop(0, msg);
}

/* The communicator, started the first time with the GPU of this rank's local rank. */
static void *nls_nccl_comm(const nls_tensor *t, int rank, int world, int local, void (*share)(void *, size_t)) {
    char msg[240];
    if (t->dev_index != local) {
        snprintf(msg, sizeof msg, "rank %d gave a collective a tensor on cuda:%d; a rank uses the GPU of its local rank, "
                 "cuda:%d", rank, t->dev_index, local);
        nls_gpu_stop(0, msg);
    }
    nls_gpu_use(t->dev_index, 0);
    if (nls_nccl.comm) return nls_nccl.comm;
    if (!nls_nccl_load()) {
        snprintf(msg, sizeof msg, "collectives on a GPU need NCCL: %s", nls_nccl.why);
        nls_gpu_stop(0, msg);
    }
    nls_nccl_id id;
    memset(&id, 0, sizeof id);
    if (rank == 0) nls_nccl_ok(nls_nccl.GetUniqueId(&id), "making the run's id");
    share(&id, sizeof id);
    nls_nccl_ok(nls_nccl.CommInitRank(&nls_nccl.comm, world, id, rank), "starting");
    nls_nccl.dev = t->dev_index;
    return nls_nccl.comm;
}

/* A copy of t on its GPU, on the current stream: the collectives of a group of one. */
static void nls_gpu_coll_copy(nls_tensor *out, nls_tensor *t) {
    size_t total = nls_tbytes(t);
    if (!total) return;
    nls_cuptr to = (nls_cuptr)(uintptr_t)out->st->data, from = (nls_cuptr)(uintptr_t)t->st->data;
    if (nls_cus.StreamCreate) {
        nls_gpu_ok(nls_cus.MemcpyDtoDAsync(to, from, total, nls_gpu_cur(t->dev_index)), "copying a tensor on the GPU", 0);
    } else {
        nls_gpu_ok(nls_cu.MemcpyDtoD(to, from, total), "copying a tensor on the GPU", 0);
    }
}

static nls_tensor *nls_gpu_coll_a2a(nls_tensor *t, int rank, int world, int local, void (*share)(void *, size_t)) {
    nls_gpu_capture_check(t->dev_index, "all_to_all", 0);
    nls_gpu_keep(t->st);
    nls_tensor *out = nls_gpu_new(t->dtype, t->ndim, t->shape, t->dev_index, 0);
    size_t total = nls_tbytes(t), block = total / (size_t)world;
    if (world == 1 || total == 0) {
        nls_gpu_coll_copy(out, t);
        return out;
    }
    void *comm = nls_nccl_comm(t, rank, world, local, share);
    void *stream = nls_gpu_cur(t->dev_index);
    const char *src = (const char *)t->st->data;
    char *dst = (char *)out->st->data;
    nls_nccl_ok(nls_nccl.GroupStart(), "all_to_all");
    for (int j = 0; j < world; j++) {                         /* bytes: every element type goes as uint8 (1) */
        nls_nccl_ok(nls_nccl.Send(src + (size_t)j * block, block, 1, j, comm, stream), "all_to_all");
        nls_nccl_ok(nls_nccl.Recv(dst + (size_t)j * block, block, 1, j, comm, stream), "all_to_all");
    }
    nls_nccl_ok(nls_nccl.GroupEnd(), "all_to_all");
    return out;
}

static nls_tensor *nls_gpu_coll_ar(nls_tensor *t, int red, int rank, int world, int local,
                                   void (*share)(void *, size_t)) {
    static const int types[] = {[NLS_F32] = 7, [NLS_F64] = 8, [NLS_I32] = 2, [NLS_I64] = 4, [NLS_F16] = 6, [NLS_BF16] = 9};
    static const int ops[] = {0, 2, 3};                       /* sum, max, min */
    nls_gpu_capture_check(t->dev_index, "all_reduce", 0);
    nls_gpu_keep(t->st);
    nls_tensor *out = nls_gpu_new(t->dtype, t->ndim, t->shape, t->dev_index, 0);
    size_t total = nls_tbytes(t);
    if (world == 1 || total == 0) {
        nls_gpu_coll_copy(out, t);
        return out;
    }
    void *comm = nls_nccl_comm(t, rank, world, local, share);
    nls_nccl_ok(nls_nccl.AllReduce(t->st->data, out->st->data, (size_t)t->numel, types[t->dtype], ops[red], comm,
                                   nls_gpu_cur(t->dev_index)), "all_reduce");
    return out;
}

/* -- memory that other processes can open, for our own collectives ---------------------------------------------------
   std.dist's GPU transports (nls_dist.h, docs/decisions/0013-collectives.md) move data with these, so that nls_dist.h
   knows no NVIDIA names. A rank's buffer is exported as a 64-byte handle that another process on this machine opens
   to get an address it can copy to and from (CUDA IPC). Copies between GPUs go peer to peer over NVLink or PCIe when
   the GPUs allow it, and through the host otherwise; the driver picks. Windows (WDDM) and WSL have no IPC, so there
   nls_gpu_share_why says so and std.dist stages through the CPU instead. */
typedef struct { unsigned char b[64]; } nls_gpu_handle;
static struct {
    int tried;
    nls_curesult (*Get)(nls_gpu_handle *, nls_cuptr);
    nls_curesult (*Open)(nls_cuptr *, nls_gpu_handle, unsigned);
    nls_curesult (*Close)(nls_cuptr);
    char why[200];
} nls_cuipc;
enum { NLS_CU_UNIFIED_ADDRESSING = 41, NLS_CU_IPC_LAZY_PEER = 1 };

/* NULL when buffers on device dev can be shared with other processes, otherwise why not. */
static const char *nls_gpu_share_why(int dev) {
    nls_gpu_use(dev, 0);
    if (nls_cuipc.tried) return nls_cuipc.why[0] ? nls_cuipc.why : NULL;
    nls_cuipc.tried = 1;
#ifdef _WIN32
    snprintf(nls_cuipc.why, sizeof nls_cuipc.why, "Windows drivers cannot share GPU memory between processes");
    return nls_cuipc.why;
#else
    nls_cuipc.Get = (nls_curesult(*)(nls_gpu_handle *, nls_cuptr))dlsym(nls_cu_lib, "cuIpcGetMemHandle");
    void *open = dlsym(nls_cu_lib, "cuIpcOpenMemHandle_v2");
    if (!open) open = dlsym(nls_cu_lib, "cuIpcOpenMemHandle");
    nls_cuipc.Open = (nls_curesult(*)(nls_cuptr *, nls_gpu_handle, unsigned))open;
    nls_cuipc.Close = (nls_curesult(*)(nls_cuptr))dlsym(nls_cu_lib, "cuIpcCloseMemHandle");
    if (!nls_cuipc.Get || !nls_cuipc.Open || !nls_cuipc.Close) {
        snprintf(nls_cuipc.why, sizeof nls_cuipc.why, "the NVIDIA driver has no cuIpcGetMemHandle");
        return nls_cuipc.why;
    }
    if (nls_gpu_attr(dev, NLS_CU_UNIFIED_ADDRESSING) != 1) {
        snprintf(nls_cuipc.why, sizeof nls_cuipc.why, "cuda:%d has no unified addressing", dev);
        return nls_cuipc.why;
    }
    nls_cuptr p = 0;                                  /* WSL has the functions, but they fail */
    nls_gpu_handle h;
    nls_curesult r = nls_cu.MemAlloc(&p, 256);
    if (r == 0) r = nls_cuipc.Get(&h, p);
    if (p) nls_cu.MemFree(p);
    if (r != 0) {
        const char *text = "unknown error";
        nls_cu.GetErrorString(r, &text);
        snprintf(nls_cuipc.why, sizeof nls_cuipc.why, "the NVIDIA driver cannot share GPU memory between processes "
                 "here: %s", text ? text : "?");
        return nls_cuipc.why;
    }
    return NULL;
#endif
}

/* bytes on device dev that other processes can open with *h. */
static void *nls_gpu_share_alloc(int dev, size_t bytes, nls_gpu_handle *h) {
    nls_gpu_use(dev, 0);
    nls_cuptr p = 0;
    char what[96];
    snprintf(what, sizeof what, "allocating %zu bytes on cuda:%d for collectives", bytes, dev);
    nls_gpu_ok(nls_cu.MemAlloc(&p, bytes ? bytes : 1), what, 0);
    nls_gpu_ok(nls_cuipc.Get(h, p), "sharing memory for collectives", 0);
    return (void *)(uintptr_t)p;
}
static void nls_gpu_share_free(int dev, void *p) {
    nls_gpu_use(dev, 0);
    nls_gpu_ok(nls_cu.MemFree((nls_cuptr)(uintptr_t)p), "freeing memory for collectives", 0);
}
/* Another process's buffer, as an address on this process's device dev. */
static void *nls_gpu_share_open(int dev, const nls_gpu_handle *h, int rank) {
    nls_gpu_use(dev, 0);
    nls_cuptr p = 0;
    char what[96];
    snprintf(what, sizeof what, "opening rank %d's GPU memory", rank);
    nls_gpu_ok(nls_cuipc.Open(&p, *h, NLS_CU_IPC_LAZY_PEER), what, 0);
    return (void *)(uintptr_t)p;
}
static void nls_gpu_share_close(int dev, void *p) {
    nls_gpu_use(dev, 0);
    nls_gpu_ok(nls_cuipc.Close((nls_cuptr)(uintptr_t)p), "closing another rank's GPU memory", 0);
}

/* Copies for collectives. Copies between devices (and from another process's memory) only start here: nls_gpu_wait
   finishes them. Copies to and from the host finish before they return. */
static void nls_gpu_copy(int dev, void *dst, const void *src, size_t n) {
    if (!n) return;
    nls_gpu_use(dev, 0);
    nls_gpu_ok(nls_cu.MemcpyDtoD((nls_cuptr)(uintptr_t)dst, (nls_cuptr)(uintptr_t)src, n), "copying for a collective",
               0);
}
static void nls_gpu_to_host(int dev, void *dst, const void *src, size_t n) {
    if (!n) return;
    nls_gpu_wait(dev, 0);
    nls_gpu_ok(nls_cu.MemcpyDtoH(dst, (nls_cuptr)(uintptr_t)src, n), "copying from the GPU for a collective", 0);
}
static void nls_gpu_from_host(int dev, void *dst, const void *src, size_t n) {
    if (!n) return;
    nls_gpu_use(dev, 0);
    nls_gpu_ok(nls_cu.MemcpyHtoD((nls_cuptr)(uintptr_t)dst, src, n), "copying to the GPU for a collective", 0);
}

/* acc[i] = acc[i] red x[i] for count elements on device dev, with std.gpu's reduce kernels; 0 when this element type
   has none (f16 and bf16: std.dist stages those through the CPU). */
static int nls_gpu_reduce(int dev, int dtype, void *acc, const void *x, int64_t count, int red) {
    const char *names[] = {[NLS_F32] = "nlsk_std_Dgpu_Dreduce__f32", [NLS_F64] = "nlsk_std_Dgpu_Dreduce__f64",
                           [NLS_I32] = "nlsk_std_Dgpu_Dreduce__i32", [NLS_I64] = "nlsk_std_Dgpu_Dreduce__i64"};
    if (dtype != NLS_F32 && dtype != NLS_F64 && dtype != NLS_I32 && dtype != NLS_I64) return 0;
    if (count == 0) return 1;
    int k = nls_kfind(names[dtype]);
    if (k < 0) nls_gpu_stop(0, "std.gpu's reduce kernels are missing from this program");
    nls_klaunch L;
    nls_kstart(&L, k, dev, "gpu.reduce", 0);
    L.block[0] = 256; L.block[1] = 1; L.block[2] = 1;
    L.grid[0] = (unsigned)((count + 255) / 256); L.grid[1] = 1; L.grid[2] = 1;
    unsigned long long pa = (unsigned long long)(uintptr_t)acc, px = (unsigned long long)(uintptr_t)x;
    nls_kput(&L, &pa, 8);
    nls_kput(&L, &count, 8);
    nls_kput(&L, &px, 8);
    nls_kput(&L, &count, 8);
    nls_karg_i64(&L, red);
    nls_klaunch_go(&L);
    return 1;
}

/* -- streams, events and graphs: what std.gpu calls (docs/decisions/0015-streams-graphs.md) ---------------------
   Errors here have no line to report: std.gpu's functions are called with what the program gave them, and the
   messages name the function. */
static void nls_gpu_need_streams(const char *what) {
    if (!nls_gpu_load() || nls_gpu.count == 0) {
        char msg[220];
        snprintf(msg, sizeof msg, "%s: no GPU can be used: %s", what, nls_gpu.why);
        nls_gpu_stop(0, msg);
    }
    if (!nls_cus.StreamCreate) {
        char msg[220];
        snprintf(msg, sizeof msg, "%s: %s", what, nls_gpu.why_streams);
        nls_gpu_stop(0, msg);
    }
}
static void nls_gpu_bad(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
static void nls_gpu_bad(const char *fmt, ...) {
    char msg[320];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    nls_gpu_stop(0, msg);
}
static nls_gpu_stream_t *nls_gpu_stream_at(int64_t id, const char *what) {
    if (id < 1 || id > nls_gs.nst) nls_gpu_bad("%s: there is no stream %lld", what, (long long)id);
    return &nls_gs.st[id - 1];
}
static nls_gpu_event_t *nls_gpu_event_at(int64_t id, const char *what) {
    if (id < 1 || id > nls_gs.nev) nls_gpu_bad("%s: there is no event %lld", what, (long long)id);
    return &nls_gs.ev[id - 1];
}
static nls_gpu_graph_t *nls_gpu_graph_at(int64_t id, const char *what) {
    if (id < 1 || id > nls_gs.ngr || !nls_gs.gr[id - 1].exec)
        nls_gpu_bad("%s: graph %lld was released or never made", what, (long long)id);
    return &nls_gs.gr[id - 1];
}
/* The driver handle for stream id of device dev (0: the default stream), checked to be on that device. */
static void *nls_gpu_stream_h(int64_t dev, int64_t id, const char *what) {
    if (id == 0) return NULL;
    nls_gpu_stream_t *s = nls_gpu_stream_at(id, what);
    if (s->dev != dev) nls_gpu_bad("%s: stream %lld is on cuda:%d, not cuda:%lld", what, (long long)id, s->dev, (long long)dev);
    return s->h;
}

/* "cuda" or "cuda:N" into N, checking that the GPU is there. */
static int64_t nls_gpu_device_index(nls_str *name) {
    int dev, idx;
    if (!nls_gpu_parse(name, &dev, &idx) || dev != NLS_DEV_CUDA)
        nls_gpu_bad("\"%.40s\" is not a GPU: use \"cuda\" or \"cuda:N\"", name->data);
    nls_gpu_use(idx, 0);
    return idx;
}
static int64_t nls_gpu_stream_new(int64_t dev) {
    nls_gpu_need_streams("gpu.stream");
    nls_gpu_no_capture("making a stream", 0);
    nls_gpu_use((int)dev, 0);
    void *h = NULL;
    nls_gpu_ok(nls_cus.StreamCreate(&h, 0), "making a stream", 0);   /* 0: it waits for the default stream */
    nls_gs.st = (nls_gpu_stream_t *)realloc(nls_gs.st, (size_t)(nls_gs.nst + 1) * sizeof *nls_gs.st);
    if (!nls_gs.st) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    nls_gs.st[nls_gs.nst].h = h;
    nls_gs.st[nls_gs.nst].dev = (int)dev;
    return ++nls_gs.nst;
}
static int64_t nls_gpu_stream_current(int64_t dev) {
    if (dev < 0 || dev >= NLS_GPU_MAXDEV) return 0;
    return nls_gs.cur[dev];
}
/* Make stream id the one work for device dev goes on; returns the one before. */
static int64_t nls_gpu_stream_set(int64_t dev, int64_t id) {
    if (dev < 0 || dev >= NLS_GPU_MAXDEV) nls_gpu_bad("gpu.on: there is no cuda:%lld", (long long)dev);
    nls_gpu_stream_h(dev, id, "gpu.on");
    if (nls_gpu_capturing() && dev == nls_gs.cap_dev && id != nls_gs.cap_stream)
        nls_gpu_bad("gpu.on: stream %lld while a graph records on stream %d of cuda:%d; inside gpu.capture, work goes on "
                    "the recording stream", (long long)id, nls_gs.cap_stream, nls_gs.cap_dev);
    int64_t was = nls_gs.cur[dev];
    nls_gs.cur[dev] = (int)id;
    return was;
}
/* Wait for the work sent to one stream (0: the whole device), and stop if a kernel failed a check. */
static void nls_gpu_stream_sync(int64_t dev, int64_t id) {
    if (id == 0) { nls_gpu_wait((int)dev, 0); return; }
    nls_gpu_no_capture("waiting for a stream", 0);
    void *h = nls_gpu_stream_h(dev, id, "s.sync");
    nls_gpu_use((int)dev, 0);
    unsigned long long rec[NLS_GPU_NMODS][3];
    memset(rec, 0, sizeof rec);
    for (int m = 0; nls_gpu.pending[dev] && m < NLS_GPU_NMODS; m++) {
        if (!nls_gpu.err[dev][m]) continue;
        nls_gpu_ok(nls_cus.MemcpyDtoHAsync(rec[m], nls_gpu.err[dev][m], sizeof rec[m], h),
                   "reading the kernels' error record", 0);
    }
    nls_gpu_ok(nls_cus.StreamSynchronize(h), "waiting for a stream", 0);
    nls_gpu_report(rec);   /* other streams may still fail: pending stays */
}

static int64_t nls_gpu_event_new(int64_t dev) {
    nls_gpu_need_streams("gpu.event");
    nls_gpu_use((int)dev, 0);
    void *h = NULL;
    nls_gpu_ok(nls_cus.EventCreate(&h, 0), "making an event", 0);
    nls_gs.ev = (nls_gpu_event_t *)realloc(nls_gs.ev, (size_t)(nls_gs.nev + 1) * sizeof *nls_gs.ev);
    if (!nls_gs.ev) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    nls_gs.ev[nls_gs.nev].h = h;
    nls_gs.ev[nls_gs.nev].dev = (int)dev;
    nls_gs.ev[nls_gs.nev].recorded = 0;
    return ++nls_gs.nev;
}
/* Mark event e at this point of stream id of device dev. */
static void nls_gpu_event_record(int64_t e, int64_t dev, int64_t id) {
    nls_gpu_no_capture("recording an event", 0);
    nls_gpu_event_t *ev = nls_gpu_event_at(e, "s.record");
    if (ev->dev != dev) nls_gpu_bad("s.record: event %lld is on cuda:%d and the stream on cuda:%lld", (long long)e, ev->dev,
                                    (long long)dev);
    void *h = nls_gpu_stream_h(dev, id, "s.record");
    nls_gpu_use((int)dev, 0);
    nls_gpu_ok(nls_cus.EventRecord(ev->h, h), "recording an event", 0);
    ev->recorded = 1;
}
/* Work sent to stream id of device dev from now on starts after event e. */
static void nls_gpu_stream_wait(int64_t dev, int64_t id, int64_t e) {
    nls_gpu_no_capture("waiting for an event", 0);
    nls_gpu_event_t *ev = nls_gpu_event_at(e, "s.wait");
    if (!ev->recorded) nls_gpu_bad("s.wait: event %lld was never recorded, so there is nothing to wait for", (long long)e);
    void *h = nls_gpu_stream_h(dev, id, "s.wait");
    nls_gpu_use((int)dev, 0);
    nls_gpu_ok(nls_cus.StreamWaitEvent(h, ev->h, 0), "waiting for an event", 0);
}
static void nls_gpu_event_sync(int64_t e) {
    nls_gpu_no_capture("waiting for an event", 0);
    nls_gpu_event_t *ev = nls_gpu_event_at(e, "e.sync");
    if (!ev->recorded) return;
    nls_gpu_use(ev->dev, 0);
    nls_gpu_ok(nls_cus.EventSynchronize(ev->h), "waiting for an event", 0);
}
static bool nls_gpu_event_done(int64_t e) {
    nls_gpu_event_t *ev = nls_gpu_event_at(e, "e.done");
    if (!ev->recorded) return true;
    nls_gpu_use(ev->dev, 0);
    nls_curesult r = nls_cus.EventQuery(ev->h);
    if (r == 600) return false;                          /* CUDA_ERROR_NOT_READY */
    nls_gpu_ok(r, "asking about an event", 0);
    return true;
}
/* Milliseconds from event a to event b, both finished. */
static double nls_gpu_event_ms(int64_t a, int64_t b) {
    nls_gpu_event_t *x = nls_gpu_event_at(a, "e.ms_since"), *y = nls_gpu_event_at(b, "e.ms_since");
    if (!x->recorded || !y->recorded) nls_gpu_bad("e.ms_since: both events must be recorded first");
    if (x->dev != y->dev) nls_gpu_bad("e.ms_since: the events are on cuda:%d and cuda:%d", x->dev, y->dev);
    nls_gpu_use(x->dev, 0);
    nls_gpu_ok(nls_cus.EventSynchronize(y->h), "waiting for an event", 0);
    nls_gpu_ok(nls_cus.EventSynchronize(x->h), "waiting for an event", 0);
    float ms = 0;
    nls_gpu_ok(nls_cus.EventElapsedTime(&ms, x->h, y->h), "timing events", 0);
    return ms;
}

/* Start recording a graph from stream id of device dev; what is sent to it is recorded, not run. */
static void nls_gpu_capture_begin(int64_t dev, int64_t id) {
    nls_gpu_need_streams("gpu.capture");
    if (nls_gpu_capturing())
        nls_gpu_bad("gpu.capture: a graph is already recording on stream %d of cuda:%d; one records at a time",
                    nls_gs.cap_stream, nls_gs.cap_dev);
    if (id == 0) nls_gpu_bad("gpu.capture: a graph records from a stream made with gpu.stream, not the default stream");
    void *h = nls_gpu_stream_h(dev, id, "gpu.capture");
    nls_gpu_use((int)dev, 0);
    nls_gpu_modules((int)dev, 0);                       /* loading the kernels clears memory: not while recording */
    nls_cublas_on((int)dev, 0);                         /* and so does starting cuBLAS */
    nls_tfree_dev = nls_gpu_free_store;
    nls_tdup_dev = nls_gpu_dup_store;
    nls_tmatmul_dev = nls_gpu_matmul;
    nls_gpu_ok(nls_cus.BeginCapture(h, 2), "starting to record a graph", 0);   /* 2: relaxed, so memory can be made */
    nls_gs.cap_stream = (int)id;
    nls_gs.cap_dev = (int)dev;
    nls_gs.nkeep = 0;
}
/* Stop recording; the graph made, ready to replay. */
static int64_t nls_gpu_capture_end(void) {
    if (!nls_gpu_capturing()) nls_gpu_bad("gpu.capture: no graph is recording");
    int dev = nls_gs.cap_dev;
    void *h = nls_gs.st[nls_gs.cap_stream - 1].h;
    void *graph = NULL;
    nls_curesult r = nls_cus.EndCapture(h, &graph);
    nls_gs.cap_stream = 0;
    nls_gs.cap_dev = -1;
    nls_tstore **keep = nls_gs.keep;
    int nkeep = nls_gs.nkeep;
    nls_gs.keep = NULL; nls_gs.nkeep = 0; nls_gs.ckeep = 0;
    for (int i = 0; i < nls_gs.nlater; i++) {           /* memory freed while it recorded */
        nls_cu.CtxSetCurrent(nls_gpu.ctx[nls_gs.later_dev[i]]);
        nls_cu.MemFree(nls_gs.later[i]);
    }
    nls_gs.nlater = 0;
    nls_cu.CtxSetCurrent(nls_gpu.ctx[dev]);
    void *exec = NULL;
    if (r == 0) {
        r = nls_cus.GraphInstantiate(&exec, graph, 0);
        nls_cus.GraphDestroy(graph);
    }
    if (r != 0) {
        for (int i = 0; i < nkeep; i++) nls_gpu_unkeep(keep[i]);
        free(keep);
        nls_gpu_ok(r, "recording a graph (a step inside gpu.capture used the GPU in a way a graph cannot hold)", 0);
    }
    nls_gs.gr = (nls_gpu_graph_t *)realloc(nls_gs.gr, (size_t)(nls_gs.ngr + 1) * sizeof *nls_gs.gr);
    if (!nls_gs.gr) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    nls_gpu_graph_t *g = &nls_gs.gr[nls_gs.ngr];
    g->exec = exec; g->dev = dev; g->keep = keep; g->nkeep = nkeep;
    return ++nls_gs.ngr;
}
/* Run graph g again on stream id of its device (0: the default stream). */
static void nls_gpu_graph_replay(int64_t gid, int64_t id) {
    nls_gpu_no_capture("replaying a graph", 0);
    nls_gpu_graph_t *g = nls_gpu_graph_at(gid, "g.replay");
    void *h = nls_gpu_stream_h(g->dev, id, "g.replay");
    nls_gpu_use(g->dev, 0);
    nls_gpu_ok(nls_cus.GraphLaunch(g->exec, h), "replaying a graph", 0);
    nls_gpu.pending[g->dev] = 1;
}
/* Free graph g and the memory only it was keeping. */
static void nls_gpu_graph_release(int64_t gid) {
    nls_gpu_no_capture("releasing a graph", 0);
    nls_gpu_graph_t *g = nls_gpu_graph_at(gid, "g.release");
    nls_gpu_use(g->dev, 0);
    nls_gpu_ok(nls_cus.GraphExecDestroy(g->exec), "releasing a graph", 0);
    g->exec = NULL;
    for (int i = 0; i < g->nkeep; i++) nls_gpu_unkeep(g->keep[i]);
    free(g->keep);
    g->keep = NULL; g->nkeep = 0;
}

/* A tensor of zeros shaped like t, on t's device; on a GPU it is cleared on the current stream, so it can be made
   inside gpu.capture. */
static nls_tensor *nls_gpu_zeros_like(nls_tensor *t, int dtype) {
    if (t->dev != NLS_DEV_CUDA) return nls_t_new(dtype, t->ndim, t->shape, 1, 0);
    int dev = t->dev_index;
    nls_gpu_capture_check(dev, "gpu.zeros_like", 0);
    nls_tensor *z = nls_gpu_new(dtype, t->ndim, t->shape, dev, 0);
    size_t n = nls_tbytes(z);
    if (n == 0) return z;
    nls_cuptr p = (nls_cuptr)(uintptr_t)z->st->data;
    if (nls_cus.StreamCreate) nls_gpu_ok(nls_cus.MemsetD8Async(p, 0, n, nls_gpu_cur(dev)), "clearing a tensor", 0);
    else nls_gpu_ok(nls_cu.MemsetD8(p, 0, n), "clearing a tensor", 0);
    return z;
}
static nls_tensor *nls_gpu_zeros_like_f32(nls_tensor *t) { return nls_gpu_zeros_like(t, NLS_F32); }
static nls_tensor *nls_gpu_zeros_like_f64(nls_tensor *t) { return nls_gpu_zeros_like(t, NLS_F64); }

/* A new tensor of the given shape and type for kernels that write every element: on GPU dev it is not cleared (made on
   the current stream's device, so it can be made inside gpu.capture); dev -1 is the CPU, where it is zeros. */
static nls_tensor *nls_gpu_empty_on(int64_t dev, nls_list *shape, int dtype) {
    int64_t sh[NLS_TMAX];
    int nd = nls_tshape_arg(shape, sh, 0);
    if (dev < 0) return nls_t_new(dtype, nd, sh, 1, 0);
    nls_gpu_capture_check((int)dev, "a new tensor", 0);
    return nls_gpu_new(dtype, nd, sh, (int)dev, 0);
}
static nls_tensor *nls_gpu_empty_f32(int64_t dev, nls_list *shape) { return nls_gpu_empty_on(dev, shape, NLS_F32); }
static nls_tensor *nls_gpu_empty_bf16(int64_t dev, nls_list *shape) { return nls_gpu_empty_on(dev, shape, NLS_BF16); }
static nls_tensor *nls_gpu_empty_f8e4m3(int64_t dev, nls_list *shape) { return nls_gpu_empty_on(dev, shape, NLS_F8E4M3); }

/* Copy src into dst, a tensor on a GPU of the same shape and type, on the current stream: how new inputs reach a
   graph, which reads the same memory each time it runs. src may be on the CPU (not inside gpu.capture) or the same
   GPU. */
static void nls_gpu_copy_into(nls_tensor *dst, nls_tensor *src) {
    if (dst->dev != NLS_DEV_CUDA) nls_gpu_bad("gpu.copy: the tensor copied into must be on a GPU");
    if (dst->dtype != src->dtype)
        nls_gpu_bad("gpu.copy: a Tensor<%s> cannot be copied into a Tensor<%s>", nls_dtype_name[src->dtype],
                    nls_dtype_name[dst->dtype]);
    if (dst->ndim != src->ndim || memcmp(dst->shape, src->shape, (size_t)dst->ndim * sizeof dst->shape[0]) != 0) {
        char a[80], b[80];
        snprintf(a, sizeof a, "%s", nls_tshp(src));
        snprintf(b, sizeof b, "%s", nls_tshp(dst));
        nls_gpu_bad("gpu.copy: shape %s cannot be copied into shape %s", a, b);
    }
    int dev = dst->dev_index;
    size_t n = nls_tbytes(dst);
    if (n == 0) return;
    nls_cuptr to = (nls_cuptr)(uintptr_t)dst->st->data;
    if (src->dev == NLS_DEV_CUDA) {
        if (src->dev_index != dev)
            nls_gpu_bad("gpu.copy: from cuda:%d to cuda:%d; move it with .to(\"cuda:%d\") first", src->dev_index, dev, dev);
        nls_gpu_capture_check(dev, "gpu.copy", 0);
        nls_gpu_keep(src->st);
        nls_gpu_keep(dst->st);
        nls_cuptr from = (nls_cuptr)(uintptr_t)src->st->data;
        if (nls_cus.StreamCreate) nls_gpu_ok(nls_cus.MemcpyDtoDAsync(to, from, n, nls_gpu_cur(dev)), "copying a tensor", 0);
        else nls_gpu_ok(nls_cu.MemcpyDtoD(to, from, n), "copying a tensor", 0);
        return;
    }
    nls_gpu_no_capture("copying a tensor from the CPU", 0);
    nls_gpu_use(dev, 0);
    nls_tensor *c = (nls_tcontig(src) && src->offset == 0) ? nls_t_retain(src) : nls_t_clone(src, 0);
    if (nls_cus.StreamCreate) {
        void *h = nls_gpu_cur(dev);
        nls_gpu_ok(nls_cus.MemcpyHtoDAsync(to, nls_tdata(c), n, h), "copying a tensor to the GPU", 0);
        nls_gpu_ok(nls_cus.StreamSynchronize(h), "copying a tensor to the GPU", 0);   /* c may be freed next */
    } else {
        nls_gpu_ok(nls_cu.MemcpyHtoD(to, nls_tdata(c), n), "copying a tensor to the GPU", 0);
    }
    nls_t_release(c);
}
static void nls_gpu_copy_f32(nls_tensor *dst, nls_tensor *src) { nls_gpu_copy_into(dst, src); }
static void nls_gpu_copy_f64(nls_tensor *dst, nls_tensor *src) { nls_gpu_copy_into(dst, src); }
