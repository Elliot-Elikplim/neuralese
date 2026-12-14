/* Kernels on the CPU (docs/decisions/0014-kernel-features.md). Included after nls_gpu.h when a program has kernels;
   the compiler (compiler/kcpu.nls) writes each kernel and @device function a second time as C, and a launch whose
   tensors are all on the CPU runs that C here instead of on a GPU.

   The C does each operation as its own statement, in the order the PTX does, with the same checks and messages; the
   program is compiled as ISO C, so the C compiler fuses no multiply with an add, and the results are the same bits
   as on the GPU. exp and log are @device functions in std.gpu, so they are the same code on both.

   A kernel that never waits at barrier() runs its threads one after another on the calling thread. A kernel that does
   runs each block's threads on the calling thread too, each on its own stack, switching from one to the next at every
   barrier (see "barriers" below): a thread that has returned counts as arrived, and threads waiting at two different
   barrier() lines stop the program, where a GPU's result would be undefined. A failed check stops the program at once with the GPU's message; on a GPU it is reported
   when the program next waits for the GPU, which a launch on the CPU always does. */
#define NLS_KCPU_RUNTIME 1
#include <math.h>

typedef struct nls_kblock nls_kblock;
typedef struct nls_kt {
    int64_t tid[3], bid[3], bdim[3], gdim[3];
    void **sh;           /* the block's shared arrays, in the order the kernel declares them */
    nls_kblock *blk;     /* NULL when the kernel has no barrier() */
} nls_kt;
typedef void (*nls_kfn)(nls_kt *T, const unsigned long long *vals);

static void nls_kfail(long line, const char *where, const char *fmt, long long a, long long b) __attribute__((noreturn));
static void nls_kfail(long line, const char *where, const char *fmt, long long a, long long b) {
    char msg[320], all[400];
    snprintf(msg, sizeof msg, fmt, a, b);
    snprintf(all, sizeof all, "%s%s", msg, where);
    nls_panic(line, all);
    __builtin_unreachable();
}

/* Values in and out of their bits, for literals and the bit casts. */
static inline float nls_kf32(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline double nls_kf64(uint64_t b) { double f; memcpy(&f, &b, 8); return f; }
static inline int32_t nls_kbits32(float f) { int32_t b; memcpy(&b, &f, 4); return b; }
static inline int64_t nls_kbits64(double f) { int64_t b; memcpy(&b, &f, 8); return b; }

/* Integer arithmetic with the checks the PTX makes (ptx.nls int_binary). */
#define NLS_KINT(T, W, MIN, TOP)                                                                                        \
    static inline T nls_kadd##W(T a, T b, long l, const char *w) {                                                   \
        T r; if (__builtin_add_overflow(a, b, &r)) nls_kfail(l, w, "integer overflow in +", 0, 0); return r; }       \
    static inline T nls_ksub##W(T a, T b, long l, const char *w) {                                                   \
        T r; if (__builtin_sub_overflow(a, b, &r)) nls_kfail(l, w, "integer overflow in -", 0, 0); return r; }       \
    static inline T nls_kmul##W(T a, T b, long l, const char *w) {                                                   \
        T r; if (__builtin_mul_overflow(a, b, &r)) nls_kfail(l, w, "integer overflow in *", 0, 0); return r; }       \
    static inline T nls_kdiv##W(T a, T b, long l, const char *w) {                                                   \
        if (b == 0) nls_kfail(l, w, "division by zero", 0, 0);                                                       \
        if (a == MIN && b == -1) nls_kfail(l, w, "integer overflow in /", 0, 0);                                     \
        return a / b; }                                                                                              \
    static inline T nls_krem##W(T a, T b, long l, const char *w) {                                                   \
        if (b == 0) nls_kfail(l, w, "division by zero in %", 0, 0);                                                  \
        return b == -1 ? 0 : a % b; }                                                                                \
    static inline T nls_kneg##W(T a, long l, const char *w) {                                                        \
        if (a == MIN) nls_kfail(l, w, "integer overflow in -", 0, 0); return -a; }                                    \
    static inline T nls_kshift##W(T a, T b, int op, long l, const char *w) {                                         \
        if ((uint##W##_t)b > W - 1) nls_kfail(l, w, "shift count %lld is out of range (0 to " TOP ")", b, 0);       \
        if (op == 0) return (T)((uint##W##_t)a << b);                                                                \
        if (op == 1) return a >> b;                                                                                  \
        return (T)((uint##W##_t)a >> b); }
NLS_KINT(int32_t, 32, INT32_MIN, "31")
NLS_KINT(int64_t, 64, INT64_MIN, "63")

/* The same checks with the messages of the CPU's tensor operations (nls_tensor.h), for the kernels fuse.nls makes from
   elementwise expressions: ptx.nls gives their PTX the same messages. */
#define NLS_KTINT(T, W, MIN)                                                                                            \
    static inline T nls_ktadd##W(T a, T b, long l, const char *w) {                                                  \
        (void)w; T r; if (__builtin_add_overflow(a, b, &r)) nls_panic(l, "integer overflow in tensor +"); return r; } \
    static inline T nls_ktsub##W(T a, T b, long l, const char *w) {                                                  \
        (void)w; T r; if (__builtin_sub_overflow(a, b, &r)) nls_panic(l, "integer overflow in tensor -"); return r; } \
    static inline T nls_ktmul##W(T a, T b, long l, const char *w) {                                                  \
        (void)w; T r; if (__builtin_mul_overflow(a, b, &r)) nls_panic(l, "integer overflow in tensor *"); return r; } \
    static inline T nls_ktdiv##W(T a, T b, long l, const char *w) {                                                  \
        (void)w;                                                                                                     \
        if (b == 0) nls_panic(l, "division by zero in a tensor");                                                   \
        if (a == MIN && b == -1) nls_panic(l, "integer overflow in tensor /");                                       \
        return a / b; }                                                                                              \
    static inline T nls_ktneg##W(T a, long l, const char *w) {                                                       \
        (void)w; if (a == MIN) nls_panic(l, "integer overflow in a tensor"); return -a; }
NLS_KTINT(int32_t, 32, INT32_MIN)
NLS_KTINT(int64_t, 64, INT64_MIN)

static inline int32_t nls_kto32(int64_t a, long l, const char *w) {
    if (a < INT32_MIN || a > INT32_MAX) nls_kfail(l, w, "%lld does not fit in an i32", a, 0);
    return (int32_t)a;
}
static inline int32_t nls_kf2i32(double v, long l, const char *w) {
    if (!(v >= -2147483648.0 && v < 2147483648.0)) nls_kfail(l, w, "float too large for i32", 0, 0);
    return (int32_t)v;
}
static inline int64_t nls_kf2i64(double v, long l, const char *w) {
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) nls_kfail(l, w, "float too large for int", 0, 0);
    return (int64_t)v;
}
static inline void nls_kindex(int64_t i, int64_t n, const char *name, long l, const char *w) {
    if ((uint64_t)i >= (uint64_t)n) {
        char fmt[200];
        snprintf(fmt, sizeof fmt, "index %%lld is out of range for %s of %%lld elements", name);
        nls_kfail(l, w, fmt, (long long)i, (long long)n);
    }
}

/* -- tensor-core fragments (docs/decisions/0030-tensor-cores.md) ---------------------------------------------------
   On a GPU a fragment is spread over the 32 threads of a warp. On the CPU each thread holds the whole piece it needs,
   loaded from the shared array with the same checks as each GPU thread's rows, and works out its own four
   accumulators with exact products added in k order with fma. a's piece is 16 rows of K values (K is 16, or 32 for
   FP8), v[r * K + k]; b's is K rows of 8, v[k * 8 + n]; the accumulators are this thread's four, which on a GPU are
   rows g and g + 8, columns 2t and 2t + 1, for lane 4g + t. */
typedef struct { float v[16 * 32]; } nls_kfrag_a;
typedef struct { float v[32 * 8]; } nls_kfrag_b;
typedef struct { float v[4]; } nls_kfrag_c;
typedef float (*nls_kdecf)(nls_kt *T, int32_t code);
typedef int32_t (*nls_kencf)(nls_kt *T, float x);

/* The thread's lane in its warp: the threads of a block are numbered x first, then y, then z, as on a GPU. */
static inline int64_t nls_klane(const nls_kt *T) {
    return (T->tid[0] + T->bdim[0] * (T->tid[1] + T->bdim[1] * T->tid[2])) % 32;
}

/* Element (row + r) * ld + col with the GPU's wrapping 64-bit arithmetic. */
static inline int64_t nls_kfrag_at(int64_t row, int64_t r, int64_t ld, int64_t col) {
    return (int64_t)(((uint64_t)row + (uint64_t)r) * (uint64_t)ld + (uint64_t)col);
}

/* One row of a piece, as a GPU thread loads it: per elements (16 bytes) from element idx of an array of n, which must
   lie inside the array and start on 16 bytes. */
static void nls_kfrag_row(int64_t idx, int64_t per, int64_t n, int64_t ld, const char *f, const char *name, long l,
                          const char *w) {
    char fmt[240];
    if ((uint64_t)idx >= (uint64_t)n || (uint64_t)idx + (uint64_t)per - 1 >= (uint64_t)n) {
        int64_t bad = (uint64_t)idx >= (uint64_t)n ? idx : idx + per - 1;
        snprintf(fmt, sizeof fmt, "%s() reads element %%lld of %s, which has %%lld elements", f, name);
        nls_kfail(l, w, fmt, (long long)bad, (long long)n);
    }
    if (idx % per != 0) {
        snprintf(fmt, sizeof fmt, "%s() needs each row of the piece to start on 16 bytes, which element %%lld of %s "
                 "does not (its rows are %%lld elements apart)", f, name);
        nls_kfail(l, w, fmt, (long long)idx, (long long)ld);
    }
}

static inline uint32_t nls_kcode(const void *p, int esz, int64_t i) {
    return esz == 2 ? ((const uint16_t *)p)[i] : ((const uint8_t *)p)[i];
}

/* frag_a: rows row .. row + 15 and K values from column col; lanes 0-15 load the first half of each row, 16-31 the
   second. */
static void nls_kfrag_load_a(nls_kt *T, nls_kfrag_a *fa, const void *p, int esz, int64_t n, int64_t row, int64_t col,
                             int64_t ld, nls_kdecf dec, const char *name, long l, const char *w) {
    int64_t per = 16 / esz, k = 2 * per;
    for (int64_t lane = 0; lane < 32; lane++) {
        int64_t r = lane & 15, h = lane >> 4;
        int64_t idx = nls_kfrag_at(row, r, ld, (int64_t)((uint64_t)col + (uint64_t)(h * per)));
        nls_kfrag_row(idx, per, n, ld, "frag_a", name, l, w);
        for (int64_t j = 0; j < per; j++) fa->v[r * k + h * per + j] = dec(T, (int32_t)nls_kcode(p, esz, idx + j));
    }
}

/* frag_b: b row-major, rows (k) row .. row + 15 and the 8 columns from col; f16 and bf16 only. */
static void nls_kfrag_load_b(nls_kt *T, nls_kfrag_b *fb, const void *p, int esz, int64_t n, int64_t row, int64_t col,
                             int64_t ld, nls_kdecf dec, const char *name, long l, const char *w) {
    for (int64_t lane = 0; lane < 16; lane++) {
        int64_t idx = nls_kfrag_at(row, lane, ld, col);
        nls_kfrag_row(idx, 8, n, ld, "frag_b", name, l, w);
        for (int64_t j = 0; j < 8; j++) fb->v[lane * 8 + j] = dec(T, (int32_t)nls_kcode(p, esz, idx + j));
    }
    (void)esz;
}

/* frag_bt: b stored transposed, rows (n) row .. row + 7 holding K values each from column (k) col. */
static void nls_kfrag_load_bt(nls_kt *T, nls_kfrag_b *fb, const void *p, int esz, int64_t n, int64_t row, int64_t col,
                              int64_t ld, nls_kdecf dec, const char *name, long l, const char *w) {
    int64_t per = 16 / esz;
    for (int64_t lane = 0; lane < 16; lane++) {
        int64_t c = lane & 7, h = (lane >> 3) & 1;
        int64_t idx = nls_kfrag_at(row, c, ld, (int64_t)((uint64_t)col + (uint64_t)(h * per)));
        nls_kfrag_row(idx, per, n, ld, "frag_bt", name, l, w);
        for (int64_t j = 0; j < per; j++) fb->v[(h * per + j) * 8 + c] = dec(T, (int32_t)nls_kcode(p, esz, idx + j));
    }
}

static inline void nls_kfrag_zero(nls_kfrag_c *c) { for (int i = 0; i < 4; i++) c->v[i] = 0.0f; }

/* d = a @ b + c for this thread's four accumulators; k is 16, or 32 for FP8. */
static void nls_kfrag_mma(nls_kt *T, nls_kfrag_c *d, const nls_kfrag_a *a, const nls_kfrag_b *b, const nls_kfrag_c *c,
                          int64_t k) {
    int64_t lane = nls_klane(T), g = lane >> 2, t = lane & 3;
    float out[4];
    for (int i = 0; i < 4; i++) {
        int64_t r = g + (i >> 1) * 8, col = t * 2 + (i & 1);
        float acc = c->v[i];
        for (int64_t j = 0; j < k; j++) acc = fmaf(a->v[r * k + j], b->v[j * 8 + col], acc);
        out[i] = acc;
    }
    for (int i = 0; i < 4; i++) d->v[i] = out[i];
}

/* frag_store: this thread's four accumulators into elements (row + r) * ld + col + c of an array of n, f32 (esz 4) or
   rounded to f16, bf16 or FP8 with enc, each index checked as x[i] = v is. */
static void nls_kfrag_store(nls_kt *T, const nls_kfrag_c *c, void *p, int esz, int64_t n, int64_t row, int64_t col,
                            int64_t ld, nls_kencf enc, const char *name, long l, const char *w) {
    int64_t lane = nls_klane(T), g = lane >> 2, t = lane & 3;
    for (int i = 0; i < 4; i++) {
        int64_t idx = nls_kfrag_at(row, g + (i >> 1) * 8, ld, (int64_t)((uint64_t)col + (uint64_t)(t * 2 + (i & 1))));
        nls_kindex(idx, n, name, l, w);
        if (esz == 4) ((float *)p)[idx] = c->v[i];
        else if (esz == 2) ((uint16_t *)p)[idx] = (uint16_t)enc(T, c->v[i]);
        else ((uint8_t *)p)[idx] = (uint8_t)enc(T, c->v[i]);
    }
}

/* A kernel that uses tensor-core fragments runs whole warps: its blocks are a multiple of 32 threads. */
static void nls_kwarps(nls_klaunch *L) {
    int64_t threads = (int64_t)L->block[0] * L->block[1] * L->block[2];
    if (threads % 32 != 0) {
        nls_tfail(L->line, "kernel %s uses mma(), so each block is whole warps of 32 threads; %lld threads is not",
                  L->kname, (long long)threads);
    }
}

/* -- barriers -------------------------------------------------------------------------------------------------
   A block of a kernel that calls barrier() runs on the thread that launched it, each of its GPU threads on its own
   stack (nls_ctx.h). The launching thread runs them in rounds: each runs until it waits at a barrier or returns, then
   the next one runs; when all have had their turn the round ends and the next one starts. So every thread that is
   still running waits at the same barrier at the end of a round, and a thread that has returned counts as arrived.
   Switching costs a few nanoseconds; the system threads this replaced took about 9 s for 256 blocks of 256 threads. */
#ifndef _WIN32
#define NLS_KSTACK (256 * 1024)          /* each GPU thread's stack, as the system threads had; touched pages only */
enum { NLS_KF_FRESH, NLS_KF_WAITING, NLS_KF_DONE };
typedef struct nls_kfiber {
    nls_kt T;
    void *sp;
    int state;
#ifndef NLS_CTX_ASM
    ucontext_t uc;
#endif
#ifdef NLS_TSAN
    void *fiber;
#endif
} nls_kfiber;

struct nls_kblock {
    nls_kfiber *ts, *cur;
    char *stacks;                /* ts[i] runs on stacks + i * NLS_KSTACK, above a page with no access */
    nls_kfn fn;
    const unsigned long long *vals;
    int arrived;                 /* threads that have waited at the barrier this round */
    long site;                   /* the line the first of them waits at */
    const char *where;
    void *main_sp;               /* the launching thread's stack while a GPU thread runs */
#ifndef NLS_CTX_ASM
    ucontext_t main_uc;
#endif
#ifdef NLS_TSAN
    void *main_fiber;
#endif
#ifdef NLS_ASAN
    const void *main_bottom; size_t main_size;
#endif
};
static _Thread_local nls_kblock *nls_kblk;   /* the block the launching thread is running */

/* From the running GPU thread back to the launching thread; ended when the GPU thread has returned. */
static void nls_kyield(nls_kblock *b, int ended) {
    nls_kfiber *f = b->cur;
#ifdef NLS_ASAN
    void *fake = NULL;
    __sanitizer_start_switch_fiber(ended ? NULL : &fake, b->main_bottom, b->main_size);
#endif
#ifdef NLS_TSAN
    __tsan_switch_to_fiber(b->main_fiber, 0);
#endif
#ifdef NLS_CTX_ASM
    nls_ctx_switch(&f->sp, b->main_sp);
#else
    swapcontext(&f->uc, &b->main_uc);
#endif
    (void)ended; (void)f;
#ifdef NLS_ASAN
    __sanitizer_finish_switch_fiber(fake, NULL, NULL);
#endif
}

static void nls_kbarrier(nls_kt *T, long line) {
    nls_kblock *b = T->blk;
    if (b->arrived == 0) b->site = line;
    else if (b->site != line) {
        nls_kfail(line, b->where, "the threads of a block wait at different barrier() calls, lines %lld and %lld",
                  b->site % 10000000L, line % 10000000L);
    }
    b->arrived++;
    b->cur->state = NLS_KF_WAITING;
    nls_kyield(b, 0);
}

static void nls_kfiber_entry(void) {
    nls_kblock *b = nls_kblk;
#ifdef NLS_ASAN
    const void *ob; size_t os;
    __sanitizer_finish_switch_fiber(NULL, &ob, &os);
    if (!b->main_bottom) { b->main_bottom = ob; b->main_size = os; }
#endif
    nls_kfiber *f = b->cur;
    b->fn(&f->T, b->vals);
    f->state = NLS_KF_DONE;
    nls_kyield(b, 1);
    __builtin_unreachable();
}
#ifndef NLS_CTX_ASM
static void nls_kfiber_entry_uc(void) { nls_kfiber_entry(); }
#endif

/* From the launching thread to GPU thread f, until it waits at a barrier or returns. */
static void nls_kresume(nls_kblock *b, nls_kfiber *f) {
    b->cur = f;
#ifdef NLS_ASAN
    void *fake = NULL;
    __sanitizer_start_switch_fiber(&fake, b->stacks + (f - b->ts) * (size_t)NLS_KSTACK, NLS_KSTACK);
#endif
#ifdef NLS_TSAN
    __tsan_switch_to_fiber(f->fiber, 0);
#endif
#ifdef NLS_CTX_ASM
    nls_ctx_switch(&b->main_sp, f->sp);
#else
    swapcontext(&b->main_uc, &f->uc);
#endif
#ifdef NLS_ASAN
    __sanitizer_finish_switch_fiber(fake, NULL, NULL);
#endif
}

/* Runs one block: n GPU threads, all on their first instruction. */
static void nls_kblock_run(nls_kblock *b, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        nls_kfiber *f = &b->ts[i];
        char *bottom = b->stacks + i * (size_t)NLS_KSTACK;
        f->state = NLS_KF_FRESH;
#ifdef NLS_CTX_ASM
        f->sp = nls_ctx_new(bottom + NLS_KSTACK, nls_kfiber_entry);
#else
        getcontext(&f->uc);
        f->uc.uc_stack.ss_sp = bottom;
        f->uc.uc_stack.ss_size = NLS_KSTACK;
        f->uc.uc_link = NULL;
        makecontext(&f->uc, nls_kfiber_entry_uc, 0);
#endif
    }
    int64_t alive = n;
    while (alive > 0) {
        b->arrived = 0;
        for (int64_t i = 0; i < n; i++) {
            if (b->ts[i].state == NLS_KF_DONE) continue;
            nls_kresume(b, &b->ts[i]);
            if (b->ts[i].state == NLS_KF_DONE) alive--;
        }
    }
}
#else
static void nls_kbarrier(nls_kt *T, long line) { (void)T; (void)line; }
#endif

/* Run kernel fn on the CPU for the launch L: barriers says whether it calls barrier(), and shared[i] is the size in
   bytes of its i-th shared array. */
static void nls_kcpu_go(nls_klaunch *L, nls_kfn fn, int barriers, int nshared, const int64_t *shared) {
    nls_gpu_no_capture("running a kernel on CPU tensors (it runs at once, on the CPU)", L->line);
    void *sh[64];
    for (int i = 0; i < nshared; i++) sh[i] = nls_malloc((size_t)shared[i]);
    int64_t threads = (int64_t)L->block[0] * L->block[1] * L->block[2];
    if (barriers && threads > 1024) {
        nls_tfail(L->line, "kernel %s: a block of %lld threads is more than 1024, the most a kernel with barrier() "
                  "can run with on the CPU", L->kname, (long long)threads);
    }
    char where[200];
    snprintf(where, sizeof where, " (in kernel %s)", L->kname);
#ifndef _WIN32
    nls_kblock fb;
    memset(&fb, 0, sizeof fb);
#endif
    for (unsigned bz = 0; bz < L->grid[2]; bz++)
    for (unsigned by = 0; by < L->grid[1]; by++)
    for (unsigned bx = 0; bx < L->grid[0]; bx++) {
        for (int i = 0; i < nshared; i++) memset(sh[i], 0, (size_t)shared[i]);
        nls_kt T;
        T.bid[0] = bx; T.bid[1] = by; T.bid[2] = bz;
        for (int a = 0; a < 3; a++) { T.bdim[a] = L->block[a]; T.gdim[a] = L->grid[a]; }
        T.sh = sh;
        T.blk = NULL;
        if (!barriers) {
            for (unsigned tz = 0; tz < L->block[2]; tz++)
            for (unsigned ty = 0; ty < L->block[1]; ty++)
            for (unsigned tx = 0; tx < L->block[0]; tx++) {
                T.tid[0] = tx; T.tid[1] = ty; T.tid[2] = tz;
                fn(&T, L->vals);
            }
            continue;
        }
#ifdef _WIN32
        nls_tfail(L->line, "kernel %s calls barrier(), which runs on the CPU only on Linux and macOS for now", L->kname);
#else
        if (!fb.ts) {                      /* the stacks, made once per launch and used again for each block */
            fb.ts = (nls_kfiber *)calloc((size_t)threads, sizeof(nls_kfiber));
            size_t size = (size_t)threads * NLS_KSTACK;
            void *m = mmap(NULL, size, PROT_READ | PROT_WRITE, NLS_MAP_FLAGS, -1, 0);
            if (!fb.ts || m == MAP_FAILED) {
                nls_tfail(L->line, "kernel %s: no memory for the stacks of a block's %lld threads on the CPU", L->kname,
                          (long long)threads);
            }
            fb.stacks = (char *)m;
            long page = sysconf(_SC_PAGESIZE);
            for (int64_t i = 0; i < threads; i++) {   /* running off a stack stops the program, as on a system thread */
                mprotect(fb.stacks + i * (size_t)NLS_KSTACK, (size_t)page, PROT_NONE);
#ifdef NLS_TSAN
                fb.ts[i].fiber = __tsan_create_fiber(0);
#endif
            }
            fb.fn = fn; fb.vals = L->vals; fb.where = where;
#ifdef NLS_TSAN
            fb.main_fiber = __tsan_get_current_fiber();
#endif
        }
        int64_t n = 0;
        for (unsigned tz = 0; tz < L->block[2]; tz++)
        for (unsigned ty = 0; ty < L->block[1]; ty++)
        for (unsigned tx = 0; tx < L->block[0]; tx++) {
            fb.ts[n].T = T;
            fb.ts[n].T.tid[0] = tx; fb.ts[n].T.tid[1] = ty; fb.ts[n].T.tid[2] = tz;
            fb.ts[n].T.blk = &fb;
            n++;
        }
        nls_kblock *outer = nls_kblk;
        nls_kblk = &fb;
        nls_kblock_run(&fb, n);
        nls_kblk = outer;
#endif
    }
#ifndef _WIN32
    if (fb.ts) {
#ifdef NLS_TSAN
        for (int64_t i = 0; i < threads; i++) __tsan_destroy_fiber(fb.ts[i].fiber);
#endif
        munmap(fb.stacks, (size_t)threads * NLS_KSTACK);
        free(fb.ts);
    }
#endif
    for (int i = 0; i < nshared; i++) free(sh[i]);
}
