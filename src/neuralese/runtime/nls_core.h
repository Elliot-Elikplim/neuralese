#define _GNU_SOURCE 1
/* Neuralese core runtime. Pasted at the top of every compiled program (the output stays one C file).

   Memory: strings and lists are reference counted. Every owner holds one count; the value is freed the moment the
   last owner lets go (no garbage collector, no pauses). String literals are immortal (count -1).
   Safety: integer overflow, division by zero, list index out of range and bad conversions stop the program with
   "panic at line N" on stderr and exit code 101. */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <signal.h>
#include <sys/auxv.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

static int nls_argc; static char **nls_argv;
/* Run once when the program ends, by returning from main, exit() or a panic: the system runtime sets it to flush
   buffered files. Cleared before it runs, so a panic inside it does not run it again. */
static void (*nls_at_exit)(void);
static void nls_run_at_exit(void) { void (*f)(void) = nls_at_exit; nls_at_exit = NULL; if (f) f(); }

static void nls_panic(long line, const char *msg) {
    nls_run_at_exit();
    fflush(stdout);
    if (line >= 10000000L) fprintf(stderr, "panic at %s line %ld: %s\n", nls_files[line / 10000000L], line % 10000000L, msg);
    else fprintf(stderr, "panic at line %ld: %s\n", line, msg);
    fflush(stderr);
    _Exit(101);                                   /* stop now: no unwinding, the OS takes the memory back */
}

/* Running out of stack on the main stack or a thread's: the system stops it with SIGSEGV at the unmapped memory below
   the stack. The handler, on a stack of its own, says so and exits as a panic does, without a line, because no check
   runs per call. Any other SIGSEGV gets the system's default action, as without the handler. A thread sets the range
   of its guard pages (nls_thread.h); a task checks its stack itself (NLS_STACK_CHECK). Sanitized builds leave the
   signal to the sanitizer, and systems other than Linux do nothing here. */
#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define NLS_STACK_WATCH 1
#define NLS_SIGSTACK (32 * 1024)
static _Thread_local uintptr_t nls_guard_lo, nls_guard_hi;    /* a thread's guard pages; 0, 0 where not known */
static _Thread_local int nls_on_main;
static uintptr_t nls_main_top;                                /* the end of the main stack, 0 if not known */

static void nls_on_segv(int sig, siginfo_t *si, void *ctx) {
    (void)ctx;
    int saved = errno;
    uintptr_t at = (uintptr_t)si->si_addr, lo = nls_guard_lo, hi = nls_guard_hi;
    if (nls_on_main && nls_main_top) {                        /* the main stack grows down to the limit, no further */
        struct rlimit r;
        if (getrlimit(RLIMIT_STACK, &r) == 0 && r.rlim_cur < nls_main_top) {
            hi = nls_main_top - r.rlim_cur;
            lo = hi > (1 << 20) ? hi - (1 << 20) : 0;         /* a large frame can miss the first page below it */
        }
    }
    if (si->si_code > 0 && at >= lo && at < hi) {
        static const char msg[] = "panic: stack overflow: the recursion is too deep\n";
        if (write(2, msg, sizeof msg - 1) < 0) {}
        nls_run_at_exit();
        fflush(stdout);
        _Exit(101);
    }
    signal(sig, SIG_DFL);                                     /* the instruction runs again and stops the program */
    if (si->si_code <= 0) raise(sig);                         /* sent by kill: nothing runs again, so send it again */
    errno = saved;
}
static void nls_sigstack(void *p) {                           /* this thread's stack for the handler; NULL: none */
    stack_t s; memset(&s, 0, sizeof s);
    s.ss_sp = p; s.ss_size = NLS_SIGSTACK; s.ss_flags = p ? 0 : SS_DISABLE;
    sigaltstack(&s, NULL);
}
static void nls_stack_watch(void) {                           /* called once, by main */
    static char stack[NLS_SIGSTACK] __attribute__((aligned(16)));
    struct sigaction sa, old;
    if (sigaction(SIGSEGV, NULL, &old) != 0 || old.sa_handler != SIG_DFL) return;   /* somebody else handles it */
    const char *name = (const char *)getauxval(AT_EXECFN);    /* the last string on the stack, then 8 zero bytes */
    uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    if (name) nls_main_top = ((uintptr_t)name + strlen(name) + 1 + 8 + page - 1) / page * page;
    nls_on_main = 1;
    nls_sigstack(stack);
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = nls_on_segv;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &sa, NULL);
}
#else
static void nls_stack_watch(void) {}
#endif

static void *nls_malloc(size_t n) {                /* the C library's malloc, stopping the program when it fails */
    void *p = malloc(n ? n : 1);
    if (!p) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    return p;
}

/* -- objects: strings, map headers, closures ------------------------------------------------------------------
   These come from nls_alloc and go back through nls_free. Objects of up to 256 bytes, which is nearly all of them,
   come from per-thread free lists, one per 16-byte size class, refilled 64 KB at a time; taking or returning one is a
   few instructions with no locking. A block keeps an 8-byte header: its class in the low 8 bits and the number of the
   heap (thread) that made it above them. Larger objects (class 0) go to malloc.
   Threads: each running thread owns one heap. A block freed by the thread that made it goes straight back on that
   thread's free list. A block freed by another thread (a value received from a channel, a thread's result) is pushed
   onto its owner's remote list with one atomic exchange, and the owner takes the whole remote list back when one of
   its free lists runs dry, so memory flows back to the thread that allocates it instead of piling up in the thread
   that frees it. When a thread ends, its heap, free lists included, waits for the next thread to start. The heap
   numbers and remote lists are compiled in only for programs that use threads (NLS_THREADS); a program without
   threads gets the single-thread allocator, with no extra instruction.
   Memory in the free lists is reused but not returned to the operating system before the program ends.
   List headers use malloc instead: gcc then knows a header and its element array never overlap, and keeps a list's
   length and data pointer in registers in a loop that writes elements. Sanitized builds, and builds with
   -DNLS_NO_POOL, use malloc and free for everything, so the sanitizers see every object. */
static void *nls_big_alloc(size_t total) {   /* class 0; the usable size goes above the class (nls_alloc_size) */
    uint64_t *b = (uint64_t *)nls_malloc(total);
    b[0] = (uint64_t)(total - 8) << 8;
    return b + 1;
}
#if (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(NLS_NO_POOL)) && !defined(NLS_FORCE_POOL)
#define NLS_POOLED 0
static inline void *nls_alloc(size_t n) { return nls_big_alloc(n + 8); }
static inline void nls_free(void *p) { if (p) free((uint64_t *)p - 1); }
static void nls_heap_enter(void) {}
static void nls_heap_leave(void) {}
#else
#define NLS_POOLED 1
#define NLS_POOL_CLASSES 16
#define NLS_POOL_CHUNK 65536
#define NLS_MAX_HEAPS 65536
#ifndef NLS_ON_CHUNK
#define NLS_ON_CHUNK()                         /* a test counts the chunks taken from malloc here */
#endif
typedef struct nls_heap {
    void *remote;                              /* blocks freed by other threads, linked through their second word */
    void *saved[NLS_POOL_CLASSES + 1];         /* the free lists, kept here while no thread owns the heap */
    struct nls_heap *next_idle;
    uint64_t id;
} nls_heap;
static nls_heap nls_heap_main;                 /* heap 0: the main thread's */
static nls_heap *nls_heaps[NLS_MAX_HEAPS];   /* the others, by number (zero-filled, so it costs no file space) */
static inline nls_heap *nls_heap_of(uint64_t id) { return id ? nls_heaps[id] : &nls_heap_main; }
static nls_heap *nls_heaps_idle;               /* heaps of threads that have ended */
static uint64_t nls_heaps_made = 1;
static int nls_heaps_lock;
static _Thread_local void *nls_pool[NLS_POOL_CLASSES + 1];
static _Thread_local uint64_t nls_heap_tag;    /* this thread's heap number << 8 */

static void nls_heaps_acquire(void) { while (__atomic_exchange_n(&nls_heaps_lock, 1, __ATOMIC_ACQUIRE)) {} }
static void nls_heaps_unlock(void) { __atomic_store_n(&nls_heaps_lock, 0, __ATOMIC_RELEASE); }

/* A new thread takes a heap: one left by a thread that ended, else a fresh one. */
static void nls_heap_enter(void) {
    nls_heaps_acquire();
    nls_heap *h = nls_heaps_idle;
    if (h) nls_heaps_idle = h->next_idle;
    else if (nls_heaps_made < NLS_MAX_HEAPS) {
        h = (nls_heap *)calloc(1, sizeof(nls_heap));
        if (h) { h->id = nls_heaps_made; nls_heaps[nls_heaps_made++] = h; }
    }
    nls_heaps_unlock();
    if (!h) { fflush(stdout); fprintf(stderr, "out of memory: too many threads at once\n"); exit(102); }
    memcpy(nls_pool, h->saved, sizeof nls_pool);
    nls_heap_tag = h->id << 8;
}
/* A thread that ends leaves its free lists in its heap for the next thread. */
static void nls_heap_leave(void) {
    nls_heap *h = nls_heap_of(nls_heap_tag >> 8);
    memcpy(h->saved, nls_pool, sizeof nls_pool);
    nls_heaps_acquire();
    h->next_idle = nls_heaps_idle;
    nls_heaps_idle = h;
    nls_heaps_unlock();
}

/* Sort the blocks other threads gave back into this thread's free lists. */
static int nls_pool_reclaim(void) {
    nls_heap *h = nls_heap_of(nls_heap_tag >> 8);
    if (!__atomic_load_n(&h->remote, __ATOMIC_RELAXED)) return 0;
    uint64_t *b = (uint64_t *)__atomic_exchange_n(&h->remote, NULL, __ATOMIC_ACQUIRE);
    while (b) {
        uint64_t *next = (uint64_t *)b[1];
        unsigned c = (unsigned)(b[0] & 0xFF);
        *(void **)b = nls_pool[c];
        nls_pool[c] = b;
        b = next;
    }
    return 1;
}

static void *nls_pool_refill(unsigned c) {
#ifdef NLS_THREADS
    if (nls_pool_reclaim() && nls_pool[c]) {
        void *b = nls_pool[c];
        nls_pool[c] = *(void **)b;
        return b;
    }
#endif
    size_t sz = (size_t)c * 16;
    NLS_ON_CHUNK();
    char *chunk = (char *)nls_malloc(NLS_POOL_CHUNK);
    size_t n = NLS_POOL_CHUNK / sz;
    for (size_t i = 1; i + 1 < n; i++) *(void **)(chunk + i * sz) = chunk + (i + 1) * sz;
    *(void **)(chunk + (n - 1) * sz) = NULL;
    nls_pool[c] = n > 1 ? chunk + sz : NULL;
    return chunk;
}

static inline void *nls_alloc(size_t n) {
    size_t total = n + 8;
    uint64_t *b;
    if (total <= NLS_POOL_CLASSES * 16) {
        unsigned c = (unsigned)((total + 15) >> 4);
        b = (uint64_t *)nls_pool[c];
        if (b) nls_pool[c] = *(void **)b;
        else b = (uint64_t *)nls_pool_refill(c);
#ifdef NLS_THREADS
        b[0] = c | nls_heap_tag;
#else
        b[0] = c;
#endif
        return b + 1;
    }
    return nls_big_alloc(total);
}

static void nls_free_remote(uint64_t *b, uint64_t owner) {
    nls_heap *h = nls_heap_of(owner);
    void *old = __atomic_load_n(&h->remote, __ATOMIC_RELAXED);
    do b[1] = (uint64_t)old;
    while (!__atomic_compare_exchange_n(&h->remote, &old, b, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
}

static inline void nls_free(void *p) {
    if (!p) return;
    uint64_t *b = (uint64_t *)p - 1;
    uint64_t hd = b[0];
    unsigned c = (unsigned)(hd & 0xFF);
    if (c == 0) { free(b); return; }
#ifdef NLS_THREADS
    if ((hd & ~(uint64_t)0xFF) != nls_heap_tag) { nls_free_remote(b, hd >> 8); return; }
#endif
    *(void **)b = nls_pool[c];
    nls_pool[c] = b;
}
#endif

/* The bytes a block from nls_alloc can hold: its size class, or the size kept in the header of a large block. */
static inline size_t nls_alloc_size(void *p) {
    uint64_t hd = ((uint64_t *)p)[-1];
    unsigned c = (unsigned)(hd & 0xFF);
    return c ? (size_t)c * 16 - 8 : (size_t)(hd >> 8);
}
/* A block that holds at least n bytes, with the first used bytes of p, which is given up. A large block is grown with
   realloc, which can extend it where it is; a pooled one is copied into a new block. */
static void *nls_regrow(void *p, size_t used, size_t n) {
    uint64_t *b = (uint64_t *)p - 1;
    if ((b[0] & 0xFF) == 0) {
        uint64_t *q = (uint64_t *)realloc(b, n + 8);
        if (!q) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
        q[0] = (uint64_t)n << 8;
        return q + 1;
    }
    void *q = nls_alloc(n);
    memcpy(q, p, used);
    nls_free(p);
    return q;
}

/* -- integers: overflow is an error, not a silent wrap -------------------------------------------------------- */
static inline int64_t nls_add(int64_t a, int64_t b, long line) {
    int64_t r; if (__builtin_add_overflow(a, b, &r)) nls_panic(line, "integer overflow in +"); return r;
}
static inline int64_t nls_sub(int64_t a, int64_t b, long line) {
    int64_t r; if (__builtin_sub_overflow(a, b, &r)) nls_panic(line, "integer overflow in -"); return r;
}
static inline int64_t nls_mul(int64_t a, int64_t b, long line) {
    int64_t r; if (__builtin_mul_overflow(a, b, &r)) nls_panic(line, "integer overflow in *"); return r;
}
static inline int64_t nls_div(int64_t a, int64_t b, long line) {
    if (b == 0) nls_panic(line, "division by zero");
    if (a == INT64_MIN && b == -1) nls_panic(line, "integer overflow in /");
    return a / b;
}
static inline int64_t nls_mod(int64_t a, int64_t b, long line) {
    if (b == 0) nls_panic(line, "division by zero in %");
    if (b == -1) return 0;
    return a % b;
}
static inline int64_t nls_neg(int64_t a, long line) {
    if (a == INT64_MIN) nls_panic(line, "integer overflow in -");
    return -a;
}
/* Shifts: << and >>> move bits (no overflow error: bits that leave are dropped), >> copies the sign bit in from
   the left. The count must be 0 to 63. All three are free of branches on the value, so they take the same time
   whatever the bits are. */
static void nls_shift_panic(int64_t n, long line) {
    char msg[96];
    snprintf(msg, sizeof msg, "shift count %lld is out of range (0 to 63)", (long long)n);
    nls_panic(line, msg);
}
static inline int64_t nls_sar_c(int64_t a, int64_t n) {
    uint64_t s = (uint64_t)0 - ((uint64_t)a >> 63);
    return (int64_t)((((uint64_t)a ^ s) >> n) ^ s);
}
static inline int64_t nls_shl(int64_t a, int64_t n, long line) {
    if ((uint64_t)n > 63) nls_shift_panic(n, line);
    return (int64_t)((uint64_t)a << n);
}
static inline int64_t nls_sar(int64_t a, int64_t n, long line) {
    if ((uint64_t)n > 63) nls_shift_panic(n, line);
    return nls_sar_c(a, n);
}
static inline int64_t nls_shr(int64_t a, int64_t n, long line) {
    if ((uint64_t)n > 63) nls_shift_panic(n, line);
    return (int64_t)((uint64_t)a >> n);
}
/* std.bits: modular arithmetic and bit counts */
static inline int64_t nls_bits_wrapping_add(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t nls_bits_wrapping_sub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
static inline int64_t nls_bits_wrapping_mul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t nls_bits_popcount(int64_t x) { return __builtin_popcountll((unsigned long long)x); }
static inline int64_t nls_bits_leading_zeros(int64_t x) { return x ? __builtin_clzll((unsigned long long)x) : 64; }
static inline int64_t nls_bits_trailing_zeros(int64_t x) { return x ? __builtin_ctzll((unsigned long long)x) : 64; }
/* std.bits: the IEEE bits of a float, as f64 and rounded to the nearest f32 */
static inline int64_t nls_bits_f64(double x) { int64_t b; memcpy(&b, &x, 8); return b; }
static inline int64_t nls_bits_f32(double x) { float f = (float)x; uint32_t b; memcpy(&b, &f, 4); return (int64_t)b; }
static inline int64_t nls_iabs(int64_t a, long line) { return a < 0 ? nls_neg(a, line) : a; }
static inline int64_t nls_f2i(double x, long line) {
    if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0)) nls_panic(line, "float too large for int");
    return (int64_t)x;
}

/* -- strings -------------------------------------------------------------------------------------------------- */
typedef struct nls_str { long rc; long len; uint64_t hash; char data[]; } nls_str;   /* hash 0: not computed yet */

static nls_str *nls_str_make(const char *s, long len) {
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)len + 1);
    r->rc = 1; r->len = len; r->hash = 0;
    if (len) memcpy(r->data, s, (size_t)len);
    r->data[len] = 0;
    return r;
}
static inline nls_str *nls_str_retain(nls_str *s) { if (s && s->rc >= 0) s->rc++; return s; }
static inline void nls_str_release(nls_str *s) { if (s && s->rc >= 0 && --s->rc == 0) nls_free(s); }
static void nls_drop_str(void *p) { nls_str_release(*(nls_str **)p); }

static nls_str *nls_str_concat(nls_str *a, nls_str *b) {
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)(a->len + b->len) + 1);
    r->rc = 1; r->len = a->len + b->len; r->hash = 0;
    memcpy(r->data, a->data, (size_t)a->len);
    memcpy(r->data + a->len, b->data, (size_t)b->len);
    r->data[r->len] = 0;
    return r;
}
/* *p += t, for a str variable, field or element. When nobody else holds the string, t is written after it in its own
   block, which grows by half again when it is full, so a loop of appends takes linear time instead of copying the
   whole string each time. A string that is shared, or a literal, is copied as before, and the copy is the variable's
   own from then on. t may be *p itself. */
static void nls_str_append(nls_str **p, nls_str *t) {
    nls_str *s = *p;
    if (s->rc != 1) {
        *p = nls_str_concat(s, t);
        nls_str_release(s);
        return;
    }
    if (t->len == 0) return;
    long n = s->len + t->len;
    size_t need = sizeof(nls_str) + (size_t)n + 1;
    if (need > nls_alloc_size(s)) {
        int self = t == s;
        s = (nls_str *)nls_regrow(s, sizeof(nls_str) + (size_t)s->len, need + (need >> 1));
        if (self) t = s;
        *p = s;
    }
    memcpy(s->data + s->len, t->data, (size_t)t->len);
    s->len = n;
    s->data[n] = 0;
    s->hash = 0;
}
static inline int64_t nls_cmp_i(int64_t a, int64_t b) { return (a > b) - (a < b); }
static inline int64_t nls_cmp_f(double a, double b) { return (a > b) - (a < b); }

static int nls_str_cmp(nls_str *a, nls_str *b) {
    long n = a->len < b->len ? a->len : b->len;
    int c = memcmp(a->data, b->data, (size_t)n);
    if (c) return c;
    return (a->len > b->len) - (a->len < b->len);
}
static bool nls_str_eq(nls_str *a, nls_str *b) {
    return a == b || (a->len == b->len && memcmp(a->data, b->data, (size_t)a->len) == 0);
}

/* string builder */
typedef struct { char *p; long len, cap; } nls_sb;
static void nls_sb_add(nls_sb *b, const char *s, long n) {
    if (b->len + n + 1 > b->cap) {
        long c = b->cap ? b->cap : 32;
        while (c < b->len + n + 1) c *= 2;
        char *q = (char *)realloc(b->p, (size_t)c);
        if (!q) { fprintf(stderr, "out of memory\n"); exit(102); }
        b->p = q; b->cap = c;
    }
    memcpy(b->p + b->len, s, (size_t)n);
    b->len += n;
}
static void nls_sb_cstr(nls_sb *b, const char *s) { nls_sb_add(b, s, (long)strlen(s)); }
static void nls_sb_str(nls_sb *b, nls_str *s) { nls_sb_add(b, s->data, s->len); }
static void nls_sb_take(nls_sb *b, nls_str *s) { nls_sb_add(b, s->data, s->len); nls_str_release(s); }
static nls_str *nls_sb_done(nls_sb *b) { nls_str *r = nls_str_make(b->p ? b->p : "", b->len); free(b->p); return r; }

/* The decimal digits of x written backwards ending just before e (24 bytes are enough); returns where they start.
   Two digits at a time, without printf. */
static char *nls_int_text(int64_t x, char *e) {
    static const char pairs[] = "00010203040506070809101112131415161718192021222324252627282930313233343536373839"
                                "40414243444546474849505152535455565758596061626364656667686970717273747576777879"
                                "8081828384858687888990919293949596979899";
    char *p = e;
    uint64_t u = x < 0 ? 0 - (uint64_t)x : (uint64_t)x;
    while (u >= 100) { unsigned d = (unsigned)(u % 100) * 2; u /= 100; *--p = pairs[d + 1]; *--p = pairs[d]; }
    if (u >= 10) { unsigned d = (unsigned)u * 2; *--p = pairs[d + 1]; *--p = pairs[d]; } else *--p = (char)('0' + u);
    if (x < 0) *--p = '-';
    return p;
}
static nls_str *nls_str_from_int(int64_t x) {
    char buf[24]; char *e = buf + sizeof buf, *p = nls_int_text(x, e);
    return nls_str_make(p, e - p);
}
static nls_str *nls_str_from_bool(bool x) { return x ? nls_str_make("true", 4) : nls_str_make("false", 5); }

/* |x| as m / 10^k with the fewest decimals k, when m has at most 15 digits and |x| is in the fixed-notation range.
   m / 10^k is computed exactly (m < 2^53, 10^k exact, one correctly rounded division), so a match means the text reads
   back as x. Any decimal of 15 or fewer significant digits names one double (DBL_DIG), so the first k that matches gives
   the shortest such text: the same digits the general search finds, without snprintf or strtod. Returns the length
   written to out, or 0 when the general search is needed. */
static int nls_float_fixed(double x, char *out) {
    static const double p10[16] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
    double a = fabs(x);
    if (!(a >= 1e-4 && a < 1e15)) return 0;
    for (int k = 0; k < 16; k++) {
        double m = nearbyint(a * p10[k]);
        if (m >= 1e15) return 0;
        if (m / p10[k] != a) continue;
        char dig[24]; int nd = 0;
        uint64_t u = (uint64_t)m;
        do { dig[nd++] = (char)('0' + u % 10); u /= 10; } while (u);
        int o = 0;
        if (x < 0) out[o++] = '-';
        if (nd <= k) {  /* 0.000ddd */
            out[o++] = '0'; out[o++] = '.';
            for (int i = 0; i < k - nd; i++) out[o++] = '0';
            for (int i = nd - 1; i >= 0; i--) out[o++] = dig[i];
        } else {
            for (int i = nd - 1; i >= k; i--) out[o++] = dig[i];
            out[o++] = '.';
            if (k == 0) out[o++] = '0';
            for (int i = k - 1; i >= 0; i--) out[o++] = dig[i];
        }
        return o;
    }
    return 0;
}

/* Shortest text that reads back as the same finite double, written to out (64 bytes); returns its length. Fixed
   notation for exponents -4..15, else scientific. The text always has a '.' or an 'e'. */
static int nls_float_text(double x, char *out) {
    char e[40];
    int o = nls_float_fixed(x, out);
    if (o) return o;
    /* the fewest significant digits that read back as x; more digits always do too, so search by halves */
    int lo = 1, hi = 17;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        snprintf(e, sizeof e, "%.*e", mid - 1, x);
        if (strtod(e, NULL) == x) hi = mid; else lo = mid + 1;
    }
    snprintf(e, sizeof e, "%.*e", lo - 1, x);
    const char *s = e; int neg = 0;
    if (*s == '-') { neg = 1; s++; }
    char dig[24]; int nd = 0;
    for (; *s && *s != 'e'; s++) if (*s != '.') dig[nd++] = *s;
    int ex = atoi(s + 1);
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    o = 0;
    if (neg) out[o++] = '-';
    if (ex >= -4 && ex < 16) {
        if (ex >= 0) {
            for (int i = 0; i <= ex; i++) out[o++] = i < nd ? dig[i] : '0';
            out[o++] = '.';
            if (ex + 1 < nd) for (int i = ex + 1; i < nd; i++) out[o++] = dig[i];
            else out[o++] = '0';
        } else {
            out[o++] = '0'; out[o++] = '.';
            for (int i = 0; i < -ex - 1; i++) out[o++] = '0';
            for (int i = 0; i < nd; i++) out[o++] = dig[i];
        }
    } else {
        out[o++] = dig[0];
        if (nd > 1) { out[o++] = '.'; for (int i = 1; i < nd; i++) out[o++] = dig[i]; }
        o += snprintf(out + o, (size_t)(64 - o), "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    }
    return o;
}
static nls_str *nls_str_from_float(double x) {
    if (isnan(x)) return nls_str_make("nan", 3);
    if (isinf(x)) return x > 0 ? nls_str_make("inf", 3) : nls_str_make("-inf", 4);
    char out[64];
    return nls_str_make(out, nls_float_text(x, out));
}

static double nls_str_to_float(nls_str *s, long line) {
    char *end; const char *p = s->data;
    double v = strtod(p, &end);
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') end++;
    if (end == p || *end || (end - s->data) != s->len) {
        char msg[96]; snprintf(msg, sizeof msg, "cannot convert \"%.40s\" to float", s->data); nls_panic(line, msg);
    }
    return v;
}

static long nls_find(nls_str *s, nls_str *sub, long from) {
    if (sub->len == 0) return from;
    for (long i = from; i + sub->len <= s->len; i++)
        if (memcmp(s->data + i, sub->data, (size_t)sub->len) == 0) return i;
    return -1;
}
static bool nls_str_contains(nls_str *s, nls_str *sub) { return nls_find(s, sub, 0) >= 0; }
/* Primitives for the runtime code written in Neuralese (runtime/nls/): a byte of s, -1 outside it; the first sub in s
   at or after from, or -1; a panic at the caller's line with a str message. */
static inline int64_t nls_byte_at(nls_str *s, int64_t i) {
    if (i < 0 || i >= s->len) return -1;
    return (unsigned char)s->data[i];
}
static inline int64_t nls_find_from(nls_str *s, nls_str *sub, int64_t from) {
    if (from < 0) from = 0;
    if (from > s->len) return -1;
    return nls_find(s, sub, (long)from);
}
static void nls_panic_at(int64_t line, nls_str *msg) { nls_panic((long)line, msg->data); }
static nls_str *nls_str_slice(nls_str *s, int64_t a, int64_t b, long line) {    /* bytes a..b, like Go */
    if (a < 0 || b < a || b > s->len) {
        char msg[96]; snprintf(msg, sizeof msg, "slice %lld..%lld out of range for a str of %ld bytes",
                               (long long)a, (long long)b, s->len);
        nls_panic(line, msg);
    }
    return nls_str_make(s->data + a, (long)(b - a));
}
static bool nls_str_starts(nls_str *s, nls_str *p) {
    return p->len <= s->len && memcmp(s->data, p->data, (size_t)p->len) == 0;
}
static bool nls_str_ends(nls_str *s, nls_str *p) {
    return p->len <= s->len && memcmp(s->data + s->len - p->len, p->data, (size_t)p->len) == 0;
}
static nls_str *nls_str_case(nls_str *s, int up) {
    nls_str *r = nls_str_make(s->data, s->len);
    for (long i = 0; i < r->len; i++) {
        char c = r->data[i];
        if (up && c >= 'a' && c <= 'z') r->data[i] = (char)(c - 32);
        if (!up && c >= 'A' && c <= 'Z') r->data[i] = (char)(c + 32);
    }
    return r;
}
static nls_str *nls_input(void) {
    nls_sb b = {0};
    int c;
    while ((c = getchar()) != EOF && c != '\n') { char ch = (char)c; nls_sb_add(&b, &ch, 1); }
    if (b.len && b.p[b.len - 1] == '\r') b.len--;
    return nls_sb_done(&b);
}

/* -- lists: one implementation for every element type (elements are stored by value, esz bytes each) ---------- */
typedef struct nls_list { long rc, len, cap, esz; void (*drop)(void *); char *data; } nls_list;

static nls_list *nls_list_new(long esz, void (*drop)(void *)) {
    nls_list *l = (nls_list *)nls_alloc(sizeof(nls_list));
    l->rc = 1; l->len = 0; l->cap = 0; l->esz = esz; l->drop = drop; l->data = NULL;
    return l;
}
static inline nls_list *nls_list_retain(nls_list *l) { if (l) l->rc++; return l; }
static void nls_list_clear(nls_list *l) {
    if (l->drop) for (long i = 0; i < l->len; i++) l->drop(l->data + i * l->esz);
    l->len = 0;
}
static void nls_list_release(nls_list *l) {
    if (l && --l->rc == 0) { nls_list_clear(l); free(l->data); nls_free(l); }
}
static void nls_drop_list(void *p) { nls_list_release(*(nls_list **)p); }
static void nls_list_push(nls_list *l, const void *elem) {           /* takes over the element's count */
    if (l->len == l->cap) {
        long c = l->cap ? l->cap * 2 : 4;
        char *q = (char *)realloc(l->data, (size_t)(c * l->esz));
        if (!q) { fprintf(stderr, "out of memory\n"); exit(102); }
        l->data = q; l->cap = c;
    }
    memcpy(l->data + l->len * l->esz, elem, (size_t)l->esz);
    l->len++;
}
static inline void *nls_list_at(nls_list *l, int64_t i, long line) {
    if (i < 0 || i >= l->len) {
        char msg[96]; snprintf(msg, sizeof msg, "index %lld out of range for a list of %ld", (long long)i, l->len);
        nls_panic(line, msg);
    }
    return l->data + i * l->esz;
}
/* The same with the element size the compiler knows, so the copy and the address arithmetic are constants and do not
   depend on reading l->esz, which the C compiler cannot always prove unchanged. */
static inline void nls_list_push_t(nls_list *l, const void *elem, long esz) {
    if (l->len == l->cap) {
        long c = l->cap ? l->cap * 2 : 4;
        char *q = (char *)realloc(l->data, (size_t)(c * esz));
        if (!q) { fprintf(stderr, "out of memory\n"); exit(102); }
        l->data = q; l->cap = c;
    }
    memcpy(l->data + l->len * esz, elem, (size_t)esz);
    l->len++;
}
static inline void *nls_list_at_t(nls_list *l, int64_t i, long line, long esz) {
    if (i < 0 || i >= l->len) {
        char msg[96]; snprintf(msg, sizeof msg, "index %lld out of range for a list of %ld", (long long)i, l->len);
        nls_panic(line, msg);
    }
    return l->data + i * esz;
}
static void nls_list_pop(nls_list *l, void *out, long line) {     /* gives the caller the element's count */
    if (l->len == 0) nls_panic(line, "pop from an empty list");
    l->len--;
    memcpy(out, l->data + l->len * l->esz, (size_t)l->esz);
}
static nls_list *nls_str_bytes(nls_str *s) {
    nls_list *l = nls_list_new(sizeof(int64_t), NULL);
    for (long i = 0; i < s->len; i++) { int64_t b = (unsigned char)s->data[i]; nls_list_push(l, &b); }
    return l;
}
/* -- bytes: a growable buffer of 8-bit values, counted and shared like a list ------------------------------------
   One contiguous allocation of raw bytes (not one int64 per element), so it can be handed to read(2), write(2) and
   later to crypto code without copying. Elements read back as int 0..255; storing anything else is an error. */
typedef struct nls_bytes { long rc, len, cap; unsigned char *data; } nls_bytes;

static nls_bytes *nls_bytes_new(long cap) {
    nls_bytes *b = (nls_bytes *)nls_malloc(sizeof(nls_bytes));
    b->rc = 1; b->len = 0; b->cap = cap > 0 ? cap : 0;
    b->data = b->cap ? (unsigned char *)nls_malloc((size_t)b->cap) : NULL;
    return b;
}
static nls_bytes *nls_bytes_make(const void *p, long n) {
    nls_bytes *b = nls_bytes_new(n);
    if (n) memcpy(b->data, p, (size_t)n);
    b->len = n;
    return b;
}
static inline nls_bytes *nls_bytes_retain(nls_bytes *b) { if (b) b->rc++; return b; }
static inline void nls_bytes_release(nls_bytes *b) { if (b && --b->rc == 0) { free(b->data); free(b); } }
static void nls_drop_bytes(void *p) { nls_bytes_release(*(nls_bytes **)p); }

static void nls_bytes_grow(nls_bytes *b, long extra) {
    if (extra > LONG_MAX - b->len) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    long need = b->len + extra;
    if (need <= b->cap) return;
    long c = b->cap ? b->cap : 16;
    while (c < need) c = c > LONG_MAX / 2 ? need : c * 2;
    unsigned char *q = (unsigned char *)realloc(b->data, (size_t)c);
    if (!q) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    b->data = q; b->cap = c;
}
static inline void nls_bytes_reserve(nls_bytes *b, long extra) {   /* room for extra more bytes */
    if (extra < 0 || extra > b->cap - b->len) nls_bytes_grow(b, extra);
}
static void nls_bytes_index_err(nls_bytes *b, int64_t i, long line) {
    char msg[96]; snprintf(msg, sizeof msg, "index %lld out of range for bytes of length %ld", (long long)i, b->len);
    nls_panic(line, msg);
}
static void nls_bytes_value_err(int64_t v, long line) {
    char msg[96]; snprintf(msg, sizeof msg, "%lld does not fit in a byte (0 to 255)", (long long)v);
    nls_panic(line, msg);
}
static inline int64_t nls_bytes_at(nls_bytes *b, int64_t i, long line) {
    if (i < 0 || i >= b->len) nls_bytes_index_err(b, i, line);
    return b->data[i];
}
static inline void nls_bytes_set(nls_bytes *b, int64_t i, int64_t v, long line) {
    if (i < 0 || i >= b->len) nls_bytes_index_err(b, i, line);
    if (v < 0 || v > 255) nls_bytes_value_err(v, line);
    b->data[i] = (unsigned char)v;
}
static inline void nls_bytes_push(nls_bytes *b, int64_t v, long line) {
    if (v < 0 || v > 255) nls_bytes_value_err(v, line);
    if (b->len == b->cap) nls_bytes_reserve(b, 1);
    b->data[b->len++] = (unsigned char)v;
}
static int64_t nls_bytes_pop(nls_bytes *b, long line) {
    if (b->len == 0) nls_panic(line, "pop from empty bytes");
    return b->data[--b->len];
}
static nls_bytes *nls_bytes_zeros(int64_t n, long line) {
    if (n < 0) { char msg[64]; snprintf(msg, sizeof msg, "bytes.zeros(%lld): the length is negative", (long long)n); nls_panic(line, msg); }
    nls_bytes *b = nls_bytes_new((long)n);
    if (n) memset(b->data, 0, (size_t)n);
    b->len = (long)n;
    return b;
}
static nls_bytes *nls_bytes_with_capacity(int64_t n, long line) {
    if (n < 0) { char msg[72]; snprintf(msg, sizeof msg, "bytes.with_capacity(%lld): the capacity is negative", (long long)n); nls_panic(line, msg); }
    return nls_bytes_new((long)n);
}
static nls_bytes *nls_bytes_from_str(nls_str *s) { return nls_bytes_make(s->data, s->len); }
static nls_bytes *nls_bytes_from_list(nls_list *l, long line) {    /* [int] to bytes: every element 0..255 */
    nls_bytes *b = nls_bytes_new(l->len);
    for (long i = 0; i < l->len; i++) {
        int64_t v = *(int64_t *)(l->data + i * l->esz);
        if (v < 0 || v > 255) { nls_bytes_release(b); nls_bytes_value_err(v, line); }
        b->data[i] = (unsigned char)v;
    }
    b->len = l->len;
    return b;
}
static nls_list *nls_bytes_to_list(nls_bytes *b) {
    nls_list *l = nls_list_new(sizeof(int64_t), NULL);
    if (b->len) {
        l->data = (char *)nls_malloc((size_t)b->len * sizeof(int64_t)); l->cap = b->len;
        for (long i = 0; i < b->len; i++) ((int64_t *)l->data)[i] = b->data[i];
        l->len = b->len;
    }
    return l;
}
static void nls_bytes_range_check(nls_bytes *b, int64_t a, int64_t c, const char *what, long line) {
    if (a < 0 || c < a || c > b->len) {
        char msg[112]; snprintf(msg, sizeof msg, "%s %lld..%lld out of range for bytes of length %ld", what,
                                (long long)a, (long long)c, b->len);
        nls_panic(line, msg);
    }
}
static nls_bytes *nls_bytes_slice(nls_bytes *b, int64_t a, int64_t c, long line) {   /* a copy of a..c */
    nls_bytes_range_check(b, a, c, "slice", line);
    return nls_bytes_make(b->data + a, (long)(c - a));
}
static void nls_bytes_extend_raw(nls_bytes *b, const void *p, long n) {   /* p must not point into b */
    if (!n) return;
    nls_bytes_reserve(b, n);
    memcpy(b->data + b->len, p, (size_t)n);
    b->len += n;
}
static void nls_bytes_extend(nls_bytes *b, nls_bytes *o) {
    long n = o->len;
    if (o == b) { nls_bytes_reserve(b, n); memcpy(b->data + n, b->data, (size_t)n); b->len += n; return; }
    nls_bytes_extend_raw(b, o->data, n);
}
static void nls_bytes_extend_str(nls_bytes *b, nls_str *s) { nls_bytes_extend_raw(b, s->data, s->len); }
static inline bool nls_bytes_eq(nls_bytes *a, nls_bytes *b) {
    return a == b || (a->len == b->len && (a->len == 0 || memcmp(a->data, b->data, (size_t)a->len) == 0));
}
static int64_t nls_bytes_cmp(nls_bytes *a, nls_bytes *b) {
    long n = a->len < b->len ? a->len : b->len;
    int c = n ? memcmp(a->data, b->data, (size_t)n) : 0;
    if (c) return c < 0 ? -1 : 1;
    return (a->len > b->len) - (a->len < b->len);
}
/* Equality whose time depends only on the lengths, not on where the contents first differ (for comparing MACs and
   other secrets). The lengths are not treated as secret. */
static bool nls_bytes_ct_eq(nls_bytes *a, nls_bytes *b) {
    if (a->len != b->len) return false;
    volatile unsigned char d = 0;
    for (long i = 0; i < a->len; i++) d |= (unsigned char)(a->data[i] ^ b->data[i]);
    return d == 0;
}
static long nls_bytes_find(nls_bytes *b, nls_bytes *sub) {
    if (sub->len == 0) return 0;
    if (sub->len > b->len) return -1;
    void *p = memmem(b->data, (size_t)b->len, sub->data, (size_t)sub->len);
    return p ? (long)((unsigned char *)p - b->data) : -1;
}
static long nls_bytes_find_byte(nls_bytes *b, int64_t v) {
    if (v < 0 || v > 255 || b->len == 0) return -1;
    void *p = memchr(b->data, (int)v, (size_t)b->len);
    return p ? (long)((unsigned char *)p - b->data) : -1;
}
static bool nls_bytes_starts(nls_bytes *b, nls_bytes *p) {
    return p->len <= b->len && (p->len == 0 || memcmp(b->data, p->data, (size_t)p->len) == 0);
}
static bool nls_bytes_ends(nls_bytes *b, nls_bytes *p) {
    return p->len <= b->len && (p->len == 0 || memcmp(b->data + b->len - p->len, p->data, (size_t)p->len) == 0);
}
static nls_str *nls_bytes_hex(nls_bytes *b) {
    static const char hx[] = "0123456789abcdef";
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)b->len * 2 + 1);
    r->rc = 1; r->len = b->len * 2; r->hash = 0;
    for (long i = 0; i < b->len; i++) { r->data[2 * i] = hx[b->data[i] >> 4]; r->data[2 * i + 1] = hx[b->data[i] & 15]; }
    r->data[r->len] = 0;
    return r;
}
static int nls_hexval(unsigned char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}
static nls_bytes *nls_bytes_from_hex(nls_str *s) {                 /* NULL when s is not an even run of hex digits */
    if (s->len % 2) return NULL;
    nls_bytes *b = nls_bytes_new(s->len / 2);
    for (long i = 0; i < s->len; i += 2) {
        int hi = nls_hexval((unsigned char)s->data[i]), lo = nls_hexval((unsigned char)s->data[i + 1]);
        if (hi < 0 || lo < 0) { nls_bytes_release(b); return NULL; }
        b->data[i / 2] = (unsigned char)(hi << 4 | lo);
    }
    b->len = s->len / 2;
    return b;
}
static bool nls_utf8_valid(const unsigned char *p, long n) {       /* RFC 3629: no overlongs, surrogates or > U+10FFFF */
    long i = 0;
    while (i < n) {
        unsigned char c = p[i];
        if (c < 0x80) { i++; continue; }
        long k; uint32_t cp, min;
        if ((c & 0xE0) == 0xC0) { k = 1; cp = c & 0x1F; min = 0x80; }
        else if ((c & 0xF0) == 0xE0) { k = 2; cp = c & 0x0F; min = 0x800; }
        else if ((c & 0xF8) == 0xF0) { k = 3; cp = c & 0x07; min = 0x10000; }
        else return false;
        for (long j = 1; j <= k; j++) {
            if (i + j >= n || (p[i + j] & 0xC0) != 0x80) return false;
            cp = cp << 6 | (p[i + j] & 0x3F);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += k + 1;
    }
    return true;
}
static nls_str *nls_bytes_to_str(nls_bytes *b) {                   /* NULL when b is not valid UTF-8 */
    if (!nls_utf8_valid(b->data, b->len)) return NULL;
    return nls_str_make(b->len ? (const char *)b->data : "", b->len);
}
static inline int64_t nls_str_hash_get(nls_str *s) { return (int64_t)s->hash; }   /* the kept hash, 0 if none */
static inline void nls_str_hash_put(nls_str *s, int64_t h) { s->hash = (uint64_t)h; }
static nls_str *nls_str_blank(int64_t n) {                       /* a new str of n bytes for nls_str_put to fill */
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)n + 1);
    r->rc = 1; r->len = (long)n; r->hash = 0; r->data[n] = 0;
    return r;
}
static inline void nls_str_put(nls_str *s, int64_t i, int64_t b) { s->data[i] = (char)b; }   /* unchecked */
static nls_str *nls_bytes_text(nls_bytes *b, int64_t a, int64_t c) {   /* bytes a..c as a str, unchecked */
    return nls_str_make(c > a ? (const char *)b->data + a : "", (long)(c - a));
}
static void nls_bytes_add(nls_bytes *b, nls_str *s, int64_t a, int64_t c) {   /* append bytes a..c of s */
    nls_bytes_extend_raw(b, s->data + a, (long)(c - a));
}
static void nls_bytes_fill(nls_bytes *b, int64_t v, long line) {
    if (v < 0 || v > 255) nls_bytes_value_err(v, line);
    if (b->len) memset(b->data, (int)v, (size_t)b->len);
}
static void nls_bytes_resize(nls_bytes *b, int64_t n, long line) { /* new bytes are zero */
    if (n < 0) { char msg[64]; snprintf(msg, sizeof msg, "resize(%lld): the length is negative", (long long)n); nls_panic(line, msg); }
    if (n > b->len) { nls_bytes_reserve(b, (long)n - b->len); memset(b->data + b->len, 0, (size_t)(n - b->len)); }
    b->len = (long)n;
}
static void nls_bytes_copy_from(nls_bytes *b, int64_t at, nls_bytes *src, long line) {   /* overwrite at..at+len */
    if (at < 0 || at > b->len || src->len > b->len - at) {
        char msg[128]; snprintf(msg, sizeof msg, "copy_from: %ld bytes at %lld do not fit in bytes of length %ld",
                                src->len, (long long)at, b->len);
        nls_panic(line, msg);
    }
    if (src->len) memmove(b->data + at, src->data, (size_t)src->len);
}
static void nls_bytes_remove_front(nls_bytes *b, int64_t n, long line) {
    nls_bytes_range_check(b, 0, n, "remove_front", line);
    if (n && n < b->len) memmove(b->data, b->data + n, (size_t)(b->len - n));
    b->len -= (long)n;
}
static void nls_bytes_field_err(nls_bytes *b, int64_t at, int64_t n, long line) {
    char msg[128]; snprintf(msg, sizeof msg, "%lld bytes at %lld do not fit in bytes of length %ld", (long long)n,
                            (long long)at, b->len);
    nls_panic(line, msg);
}
static void nls_bytes_width_check(int64_t n, long line) {
    if (n < 1 || n > 8) { char msg[80]; snprintf(msg, sizeof msg, "an integer field is 1 to 8 bytes wide, not %lld", (long long)n); nls_panic(line, msg); }
}
/* Unsigned integers of n bytes (1 to 8), big- or little-endian. An 8-byte field holds all 64 bits, so a value with the
   top bit set reads back as a negative int (the same bits). */
static int64_t nls_bytes_uint(nls_bytes *b, int64_t at, int64_t n, int big, long line) {
    nls_bytes_width_check(n, line);
    if (at < 0 || at > b->len || n > b->len - at) nls_bytes_field_err(b, at, n, line);
    uint64_t v = 0;
    for (int64_t k = 0; k < n; k++) v |= (uint64_t)b->data[at + k] << (8 * (big ? n - 1 - k : k));
    return (int64_t)v;
}
static void nls_bytes_uint_value_check(int64_t n, int64_t v, long line) {
    if (n < 8 && (v < 0 || (uint64_t)v >> (8 * n))) {
        char msg[96]; snprintf(msg, sizeof msg, "%lld does not fit in %lld unsigned bytes", (long long)v, (long long)n);
        nls_panic(line, msg);
    }
}
static void nls_bytes_put_uint(nls_bytes *b, int64_t at, int64_t n, int64_t v, int big, long line) {
    nls_bytes_width_check(n, line);
    nls_bytes_uint_value_check(n, v, line);
    if (at < 0 || at > b->len || n > b->len - at) nls_bytes_field_err(b, at, n, line);
    for (int64_t k = 0; k < n; k++) b->data[at + k] = (unsigned char)((uint64_t)v >> (8 * (big ? n - 1 - k : k)));
}
static void nls_bytes_push_uint(nls_bytes *b, int64_t n, int64_t v, int big, long line) {
    nls_bytes_width_check(n, line);
    nls_bytes_uint_value_check(n, v, line);
    nls_bytes_reserve(b, (long)n);
    long at = b->len;
    b->len += (long)n;
    for (int64_t k = 0; k < n; k++) b->data[at + k] = (unsigned char)((uint64_t)v >> (8 * (big ? n - 1 - k : k)));
}

/* -- function values: a code pointer and the values a closure captured, counted like everything else ------ */
typedef struct nls_fn {
    long rc; void *code; void (*drop)(struct nls_fn *);
#ifdef NLS_THREADS
    struct nls_fn *(*copy)(void *cx, struct nls_fn *);   /* a deep copy for another thread (nls_thread.h) */
#endif
} nls_fn;                                                 /* captures follow */
static inline nls_fn *nls_fn_retain(nls_fn *f) { if (f->rc >= 0) f->rc++; return f; }   /* rc -1: static */
static inline void nls_fn_release(nls_fn *f) {
    if (f && f->rc >= 0 && --f->rc == 0) { if (f->drop) f->drop(f); nls_free(f); }
}
static void nls_drop_fn(void *p) { nls_fn_release(*(nls_fn **)p); }

/* -- maps: hash table keyed by int, bool or str, kept in insertion order -------------------------------------- */
typedef union { int64_t i; nls_str *s; } nls_key;
struct nls_map_iter;
typedef struct nls_map {
    long rc, len, n, cap;          /* len live entries; n entry slots used (live or removed); cap entry capacity */
    int kstr;                      /* keys are strings */
    long vsz; void (*vdrop)(void *);
    nls_key *keys; char *vals; unsigned char *live;
    int64_t *slots; long scap;     /* open addressing: 0 empty, -1 removed, else (hash tag << 40) | (entry + 1) */
    struct nls_map_iter *iters;    /* for loops running over this map */
} nls_map;

/* for k in m: the loop walks the entries in place, so it allocates nothing. It still goes over the keys the map had
   when the loop started (the language promises a snapshot, so the body may add or remove keys): the first change
   that adds, removes or moves entries while loops run copies the keys those loops have not reached yet into a list,
   and they finish from that list. A change of a value under an existing key moves nothing and copies nothing. */
typedef struct nls_map_iter {
    struct nls_map_iter *next;     /* other loops over the same map */
    nls_map *m;
    long cur, end;                 /* entry being visited; entries at or after end were added after the start */
    nls_key *snap; long snap_n, snap_at;   /* the keys still to visit, once copied (str keys hold a count) */
} nls_map_iter;
static void nls_map_iter_begin(nls_map_iter *t, nls_map *m) {
    t->m = m; t->cur = -1; t->end = m->n; t->snap = NULL; t->snap_n = t->snap_at = 0;
    t->next = m->iters; m->iters = t;
}
static void nls_map_iters_detach(nls_map *m) {     /* before the entries change: loops copy what is left to visit */
    for (nls_map_iter *t = m->iters; t; t = t->next) {
        if (t->snap) continue;
        long n = 0;
        for (long e = t->cur + 1; e < t->end; e++) n += m->live[e];
        t->snap = (nls_key *)nls_malloc(sizeof(nls_key) * (size_t)(n ? n : 1));
        for (long e = t->cur + 1; e < t->end; e++) if (m->live[e]) {
            t->snap[t->snap_n] = m->keys[e];
            if (m->kstr) nls_str_retain(m->keys[e].s);
            t->snap_n++;
        }
    }
}
static inline bool nls_map_iter_next(nls_map_iter *t, nls_key *k) {   /* the next key, borrowed */
    if (t->snap) {
        if (t->snap_at >= t->snap_n) return false;
        *k = t->snap[t->snap_at++];
        return true;
    }
    nls_map *m = t->m;
    long e = t->cur + 1;
    while (e < t->end && !m->live[e]) e++;
    t->cur = e;
    if (e >= t->end) return false;
    *k = m->keys[e];
    return true;
}
static void nls_map_iter_done(nls_map_iter *t) {
    nls_map *m = t->m;
    for (nls_map_iter **p = &m->iters; *p; p = &(*p)->next) if (*p == t) { *p = t->next; break; }
    if (t->snap) {
        if (m->kstr) for (long i = 0; i < t->snap_n; i++) nls_str_release(t->snap[i].s);
        free(t->snap);
    }
}

/* Accessors for the map code in nls/str.nls (decision 0019): one field or element each, unchecked. */
static inline int64_t nls_map_scap(nls_map *m) { return m->scap; }
static inline int64_t nls_map_slot_get(nls_map *m, int64_t h) { return m->slots[h]; }
static inline void nls_map_slot_set(nls_map *m, int64_t h, int64_t v) { m->slots[h] = v; }
static inline int64_t nls_map_key_int(nls_map *m, int64_t e) { return m->keys[e].i; }
static inline bool nls_map_key_is(nls_map *m, int64_t e, nls_str *k) {          /* entry e's key equals k */
    nls_str *a = m->keys[e].s;
    return a == k || (a->len == k->len && memcmp(a->data, k->data, (size_t)k->len) == 0);
}
static nls_map *nls_map_new(int kstr, long vsz, void (*vdrop)(void *)) {
    nls_map *m = (nls_map *)nls_alloc(sizeof(nls_map));
    memset(m, 0, sizeof *m);
    m->rc = 1; m->kstr = kstr; m->vsz = vsz; m->vdrop = vdrop;
    return m;
}
static inline nls_map *nls_map_retain(nls_map *m) { if (m) m->rc++; return m; }
#define NLS_SLOT_E(v) ((long)((v) & 0xFFFFFFFFFFLL) - 1)              /* entry index held by a slot */
static int64_t nls_str_hash(nls_str *s);                       /* both hashes are in nls/str.nls */
static int64_t nls_int_hash(int64_t k);
static inline uint64_t nls_hash(nls_map *m, nls_key k) {
    return (uint64_t)(m->kstr ? nls_str_hash(k.s) : nls_int_hash(k.i));
}
static int64_t nls_map_slot_str(nls_map *m, nls_str *k);         /* probing is in nls/str.nls */
static int64_t nls_map_slot_int(nls_map *m, int64_t k);
static void nls_map_place_at(nls_map *m, int64_t hv, int64_t e);
static inline long nls_map_slot(nls_map *m, nls_key k) {         /* slot position holding k, or -1 */
    return (long)(m->kstr ? nls_map_slot_str(m, k.s) : nls_map_slot_int(m, k.i));
}
static inline long nls_map_find(nls_map *m, nls_key k) { long s = nls_map_slot(m, k); return s < 0 ? -1 : NLS_SLOT_E(m->slots[s]); }
static void nls_map_place(nls_map *m, long e) { nls_map_place_at(m, (int64_t)nls_hash(m, m->keys[e]), e); }
/* drop removed entries, resize, re-index. The slots, keys, values and live flags share one block from malloc:
   slots first (so freeing m->slots frees it all), then keys, values and live flags. */
static void nls_map_rebuild(nls_map *m, long cap) {
    long w = 0;
    if (cap == m->cap) {                                          /* same size: squeeze out removed entries */
        for (long r = 0; r < m->n; r++) if (m->live[r]) {
            if (w != r) { m->keys[w] = m->keys[r]; memcpy(m->vals + w * m->vsz, m->vals + r * m->vsz, (size_t)m->vsz); }
            m->live[w++] = 1;
        }
        for (long i = w; i < m->cap; i++) m->live[i] = 0;
    } else {
        size_t vbytes = ((size_t)(m->vsz * cap) + 7) & ~(size_t)7;
        size_t scap = (size_t)cap * 2;
        char *b = (char *)nls_malloc(scap * sizeof(int64_t) + (size_t)cap * sizeof(nls_key) + vbytes + (size_t)cap);
        nls_key *keys = (nls_key *)(b + scap * sizeof(int64_t));
        char *vals = (char *)(keys + cap);
        unsigned char *live = (unsigned char *)(vals + vbytes);
        for (long r = 0; r < m->n; r++) if (m->live[r]) {
            keys[w] = m->keys[r];
            memcpy(vals + w * m->vsz, m->vals + r * m->vsz, (size_t)m->vsz);
            live[w++] = 1;
        }
        memset(live + w, 0, (size_t)(cap - w));
        free(m->slots);
        m->slots = (int64_t *)b; m->keys = keys; m->vals = vals; m->live = live;
        m->cap = cap; m->scap = (long)scap;
    }
    m->n = w;
    memset(m->slots, 0, sizeof(int64_t) * (size_t)m->scap);
    for (long e = 0; e < m->n; e++) nls_map_place(m, e);
}
static void nls_map_set(nls_map *m, nls_key k, const void *val) {  /* borrows k, takes over the value's count */
    long e = nls_map_find(m, k);
    if (e >= 0) {
        if (m->vdrop) m->vdrop(m->vals + e * m->vsz);
        memcpy(m->vals + e * m->vsz, val, (size_t)m->vsz);
        return;
    }
    if (m->iters) nls_map_iters_detach(m);
    if (m->n >= m->cap) nls_map_rebuild(m, m->len < m->n / 2 ? m->cap : (m->cap ? m->cap * 2 : 8));
    e = m->n++;
    m->keys[e] = k;
    if (m->kstr) nls_str_retain(k.s);
    memcpy(m->vals + e * m->vsz, val, (size_t)m->vsz);
    m->live[e] = 1;
    m->len++;
    nls_map_place(m, e);
}
static void *nls_map_at(nls_map *m, nls_key k, long line) {
    long e = nls_map_find(m, k);
    if (e < 0) {
        char msg[96];
        if (m->kstr) snprintf(msg, sizeof msg, "key \"%.40s\" is not in the map", k.s->data);
        else snprintf(msg, sizeof msg, "key %lld is not in the map", (long long)k.i);
        nls_panic(line, msg);
    }
    return m->vals + e * m->vsz;
}
static bool nls_map_remove(nls_map *m, nls_key k) {
    long s = nls_map_slot(m, k);
    if (s < 0) return false;
    if (m->iters) nls_map_iters_detach(m);
    long e = NLS_SLOT_E(m->slots[s]);
    if (m->kstr) nls_str_release(m->keys[e].s);
    if (m->vdrop) m->vdrop(m->vals + e * m->vsz);
    m->live[e] = 0;
    m->slots[s] = -1;
    m->len--;
    return true;
}
static void nls_map_clear(nls_map *m) {
    if (m->iters) nls_map_iters_detach(m);
    for (long e = 0; e < m->n; e++) if (m->live[e]) {
        if (m->kstr) nls_str_release(m->keys[e].s);
        if (m->vdrop) m->vdrop(m->vals + e * m->vsz);
    }
    m->n = m->len = 0;
    if (m->scap) memset(m->slots, 0, sizeof(int64_t) * (size_t)m->scap);
    for (long i = 0; i < m->cap; i++) m->live[i] = 0;
}
static void nls_map_release(nls_map *m) {
    if (m && --m->rc == 0) {
        nls_map_clear(m);
        free(m->slots); nls_free(m);
    }
}
static void nls_drop_map(void *p) { nls_map_release(*(nls_map **)p); }
/* keys as a new list: kind 0 int, 1 str, 2 bool */
static nls_list *nls_map_keys(nls_map *m, int kind) {
    nls_list *l = nls_list_new(kind == 1 ? (long)sizeof(nls_str *) : kind == 2 ? (long)sizeof(bool) : (long)sizeof(int64_t),
                               kind == 1 ? nls_drop_str : NULL);
    for (long e = 0; e < m->n; e++) if (m->live[e]) {
        if (kind == 1) { nls_str *s = nls_str_retain(m->keys[e].s); nls_list_push(l, &s); }
        else if (kind == 2) { bool b = m->keys[e].i != 0; nls_list_push(l, &b); }
        else nls_list_push(l, &m->keys[e].i);
    }
    return l;
}
static nls_list *nls_map_values(nls_map *m, void (*dup)(void *)) {
    nls_list *l = nls_list_new(m->vsz, m->vdrop);
    for (long e = 0; e < m->n; e++) if (m->live[e]) {
        nls_list_push(l, m->vals + e * m->vsz);
        if (dup) dup(l->data + (l->len - 1) * l->esz);
    }
    return l;
}

/* -- generated from src/neuralese/runtime/nls/str.nls by `nlsc rt`; edit the Neuralese and run `make regen` -- */
static nls_str *nls_rt_str_repr_Mstr_int(nls_map *m);
static nls_str *nls_rt_str_repr_Lstr(nls_list *l);
static bool nls_rt_str_f_space(int64_t u_c);
static nls_str * nls_str_trim(nls_str * u_s);
static nls_list * nls_str_split(nls_str * u_s, nls_str * u_sep, int64_t u_line);
static int64_t nls_utf8_len(int64_t u_c);
static nls_list * nls_str_chars(nls_str * u_s);
static int64_t nls_ord(nls_str * u_s, int64_t u_line);
static nls_str * nls_rt_str_f_escape(int64_t u_c);
static nls_str * nls_str_quote(nls_str * u_s);
static int64_t nls_rt_str_f_hex__digit(int64_t u_d);
static nls_str * nls_bytes_repr(nls_bytes * u_b);
static nls_str * nls_str_replace(nls_str * u_s, nls_str * u_old, nls_str * u_to, int64_t u_line);
static int64_t nls_str_hash(nls_str * u_s);
static int64_t nls_int_hash(int64_t u_k);
static bool nls_rt_str_f_lead__space(int64_t u_c);
static bool nls_rt_str_f_trail__space(int64_t u_c);
static int64_t nls_str_to_int(nls_str * u_s, int64_t u_line);
static nls_str * nls_chr(int64_t u_c, int64_t u_line);
static int64_t nls_rt_str_f_slot__tag(int64_t u_hv);
static int64_t nls_map_slot_str(nls_map * u_m, nls_str * u_k);
static int64_t nls_map_slot_int(nls_map * u_m, int64_t u_k);
static void nls_map_place_at(nls_map * u_m, int64_t u_hv, int64_t u_e);
static struct { long rc; long len; uint64_t hash; char data[30]; } nls_rt_str_nls_lit0 = {-1, 29, 10358931303448845983ULL, "split: the separator is empty"};
static struct { long rc; long len; uint64_t hash; char data[20]; } nls_rt_str_nls_lit1 = {-1, 19, 9126431630335515503ULL, "ord of an empty str"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_str_nls_lit2 = {-1, 2, 574717522311725225ULL, "\134\042"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_str_nls_lit3 = {-1, 2, 15482016552441741403ULL, "\134\134"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_str_nls_lit4 = {-1, 2, 5720396776464730729ULL, "\134n"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_str_nls_lit5 = {-1, 2, 16507074677917725475ULL, "\134t"};
static struct { long rc; long len; uint64_t hash; char data[1]; } nls_rt_str_nls_lit6 = {-1, 0, 17840977924497992933ULL, ""};
static struct { long rc; long len; uint64_t hash; char data[2]; } nls_rt_str_nls_lit7 = {-1, 1, 1168430596781854687ULL, "\042"};
static struct { long rc; long len; uint64_t hash; char data[38]; } nls_rt_str_nls_lit8 = {-1, 37, 8458348304582562631ULL, "replace: the text to replace is empty"};
static struct { long rc; long len; uint64_t hash; char data[17]; } nls_rt_str_nls_lit9 = {-1, 16, 6363917123565153481ULL, "cannot convert \042"};
static struct { long rc; long len; uint64_t hash; char data[9]; } nls_rt_str_nls_lit10 = {-1, 8, 2191198378531297339ULL, "\042 to int"};
static struct { long rc; long len; uint64_t hash; char data[5]; } nls_rt_str_nls_lit11 = {-1, 4, 16355118055851142305ULL, "chr("};
static struct { long rc; long len; uint64_t hash; char data[29]; } nls_rt_str_nls_lit12 = {-1, 28, 13254324622033112529ULL, ") is not a Unicode character"};
static nls_str *nls_rt_str_repr_Lstr(nls_list *l) { nls_sb b = {0}; nls_sb_cstr(&b, "["); for (long i = 0; i < l->len; i++) { if (i) nls_sb_cstr(&b, ", "); nls_sb_take(&b, nls_str_quote((*(nls_str * *)(l->data + i * l->esz)))); } nls_sb_cstr(&b, "]"); return nls_sb_done(&b); }
static nls_str *nls_rt_str_repr_Mstr_int(nls_map *m) { nls_sb b = {0}; nls_sb_cstr(&b, "{"); int first = 1; for (long e = 0; e < m->n; e++) { if (!m->live[e]) continue; if (!first) nls_sb_cstr(&b, ", "); first = 0; nls_sb_take(&b, nls_str_quote(m->keys[e].s)); nls_sb_cstr(&b, ": "); nls_sb_take(&b, nls_str_from_int((*(int64_t *)(m->vals + e * m->vsz)))); } nls_sb_cstr(&b, "}"); return nls_sb_done(&b); }
static bool nls_rt_str_f_space(int64_t u_c) {
    bool b1 = (u_c == INT64_C(32));
    if (!b1) {
        b1 = (u_c == INT64_C(9));
    }
    bool b2 = b1;
    if (!b2) {
        b2 = (u_c == INT64_C(10));
    }
    bool b3 = b2;
    if (!b3) {
        b3 = (u_c == INT64_C(13));
    }
    bool ret4 = b3;
    return ret4;
}
static nls_str * nls_str_trim(nls_str * u_s) {
    int64_t u_a = INT64_C(0);
    int64_t u_b = ((int64_t)u_s->len);
    for (;;) {
        bool b5 = (u_a < u_b);
        if (b5) {
            int64_t t6 = nls_byte_at(u_s, u_a);
            bool t7 = nls_rt_str_f_space(t6);
            b5 = t7;
        }
        bool c8 = b5;
        if (!c8) break;
        int64_t v9 = INT64_C(1);
        int64_t *p10 = &u_a;
        *p10 = nls_add(*p10, v9, 31);
    }
    for (;;) {
        bool b11 = (u_b > u_a);
        if (b11) {
            int64_t t12 = nls_byte_at(u_s, nls_sub(u_b, INT64_C(1), 32));
            bool t13 = nls_rt_str_f_space(t12);
            b11 = t13;
        }
        bool c14 = b11;
        if (!c14) break;
        int64_t v15 = INT64_C(1);
        int64_t *p16 = &u_b;
        *p16 = nls_sub(*p16, v15, 32);
    }
    nls_str * t17 = nls_str_slice(u_s, u_a, u_b, 33);
    nls_str * ret18 = t17;
    return ret18;
}
static nls_list * nls_str_split(nls_str * u_s, nls_str * u_sep, int64_t u_line) {
    nls_list * t19 = nls_list_new(sizeof(nls_str *), nls_drop_str);
    nls_list * u_out = t19;
    bool c20 = (((int64_t)u_sep->len) == INT64_C(0));
    if (c20) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_str_nls_lit0));
        nls_list * ret21 = nls_list_retain(u_out);
        nls_list_release(u_out);
        return ret21;
    }
    int64_t u_i = INT64_C(0);
    for (;;) {
        bool c22 = true;
        if (!c22) break;
        int64_t t23 = nls_find_from(u_s, u_sep, u_i);
        int64_t u_j = t23;
        bool c24 = (u_j < INT64_C(0));
        if (c24) {
            break;
        }
        nls_str * t25 = nls_str_slice(u_s, u_i, u_j, 47);
        { nls_str * e26 = t25; nls_list_push_t(u_out, &e26, sizeof(nls_str *)); }
        int64_t v27 = nls_add(u_j, ((int64_t)u_sep->len), 48);
        int64_t *p28 = &u_i;
        *p28 = v27;
    }
    nls_str * t29 = nls_str_slice(u_s, u_i, ((int64_t)u_s->len), 50);
    { nls_str * e30 = t29; nls_list_push_t(u_out, &e30, sizeof(nls_str *)); }
    nls_list * ret31 = nls_list_retain(u_out);
    nls_list_release(u_out);
    return ret31;
    nls_list_release(u_out);
}
static int64_t nls_utf8_len(int64_t u_c) {
    bool c32 = (u_c < INT64_C(128));
    if (c32) {
        int64_t ret33 = INT64_C(1);
        return ret33;
    }
    bool c34 = (nls_sar_c(u_c, 5) == INT64_C(6));
    if (c34) {
        int64_t ret35 = INT64_C(2);
        return ret35;
    }
    bool c36 = (nls_sar_c(u_c, 4) == INT64_C(14));
    if (c36) {
        int64_t ret37 = INT64_C(3);
        return ret37;
    }
    bool c38 = (nls_sar_c(u_c, 3) == INT64_C(30));
    if (c38) {
        int64_t ret39 = INT64_C(4);
        return ret39;
    }
    int64_t ret40 = INT64_C(1);
    return ret40;
}
static nls_list * nls_str_chars(nls_str * u_s) {
    nls_list * t41 = nls_list_new(sizeof(nls_str *), nls_drop_str);
    nls_list * u_out = t41;
    int64_t u_n = ((int64_t)u_s->len);
    int64_t u_i = INT64_C(0);
    for (;;) {
        bool c42 = (u_i < u_n);
        if (!c42) break;
        int64_t t43 = nls_byte_at(u_s, u_i);
        int64_t t44 = nls_utf8_len(t43);
        int64_t u_k = t44;
        bool c45 = (nls_add(u_i, u_k, 70) > u_n);
        if (c45) {
            int64_t v46 = nls_sub(u_n, u_i, 70);
            int64_t *p47 = &u_k;
            *p47 = v46;
        }
        nls_str * t48 = nls_str_slice(u_s, u_i, nls_add(u_i, u_k, 71), 71);
        { nls_str * e49 = t48; nls_list_push_t(u_out, &e49, sizeof(nls_str *)); }
        int64_t *p50 = &u_i;
        *p50 = nls_add(*p50, u_k, 72);
    }
    nls_list * ret51 = nls_list_retain(u_out);
    nls_list_release(u_out);
    return ret51;
    nls_list_release(u_out);
}
static int64_t nls_ord(nls_str * u_s, int64_t u_line) {
    bool c52 = (((int64_t)u_s->len) == INT64_C(0));
    if (c52) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_str_nls_lit1));
        int64_t ret53 = INT64_C(0);
        return ret53;
    }
    int64_t t54 = nls_byte_at(u_s, INT64_C(0));
    int64_t u_c0 = t54;
    int64_t t55 = nls_utf8_len(u_c0);
    int64_t u_n = t55;
    bool c56 = (u_n > ((int64_t)u_s->len));
    if (c56) {
        int64_t v57 = INT64_C(1);
        int64_t *p58 = &u_n;
        *p58 = v57;
    }
    bool c59 = (u_n == INT64_C(1));
    if (c59) {
        int64_t ret60 = u_c0;
        return ret60;
    }
    int64_t t61 = nls_byte_at(u_s, INT64_C(1));
    int64_t u_c1 = (t61 & INT64_C(63));
    bool c62 = (u_n == INT64_C(2));
    if (c62) {
        int64_t ret63 = (((int64_t)((uint64_t)((u_c0 & INT64_C(31))) << 6)) | u_c1);
        return ret63;
    }
    int64_t t64 = nls_byte_at(u_s, INT64_C(2));
    int64_t u_c2 = (t64 & INT64_C(63));
    bool c65 = (u_n == INT64_C(3));
    if (c65) {
        int64_t ret66 = ((((int64_t)((uint64_t)((u_c0 & INT64_C(15))) << 12)) | ((int64_t)((uint64_t)(u_c1) << 6))) | u_c2);
        return ret66;
    }
    int64_t t67 = nls_byte_at(u_s, INT64_C(3));
    int64_t ret68 = (((((int64_t)((uint64_t)((u_c0 & INT64_C(7))) << 18)) | ((int64_t)((uint64_t)(u_c1) << 12))) | ((int64_t)((uint64_t)(u_c2) << 6))) | (t67 & INT64_C(63)));
    return ret68;
}
static nls_str * nls_rt_str_f_escape(int64_t u_c) {
    bool c69 = (u_c == INT64_C(34));
    if (c69) {
        nls_str * ret70 = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit2));
        return ret70;
    }
    bool c71 = (u_c == INT64_C(92));
    if (c71) {
        nls_str * ret72 = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit3));
        return ret72;
    }
    bool c73 = (u_c == INT64_C(10));
    if (c73) {
        nls_str * ret74 = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit4));
        return ret74;
    }
    bool c75 = (u_c == INT64_C(9));
    if (c75) {
        nls_str * ret76 = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit5));
        return ret76;
    }
    nls_str * ret77 = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit6));
    return ret77;
}
static nls_str * nls_str_quote(nls_str * u_s) {
    nls_str * u_out = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit7));
    int64_t u_n = ((int64_t)u_s->len);
    int64_t u_a = INT64_C(0);
    int64_t hi78 = u_n;
    for (int64_t u_i = INT64_C(0); u_i < hi78; u_i++) {
        int64_t t79 = nls_byte_at(u_s, u_i);
        int64_t u_c = t79;
        bool b80 = (u_c == INT64_C(34));
        if (!b80) {
            b80 = (u_c == INT64_C(92));
        }
        bool b81 = b80;
        if (!b81) {
            b81 = (u_c == INT64_C(10));
        }
        bool b82 = b81;
        if (!b82) {
            b82 = (u_c == INT64_C(9));
        }
        bool c83 = b82;
        if (c83) {
            bool c84 = (u_i > u_a);
            if (c84) {
                nls_str * t85 = nls_str_slice(u_s, u_a, u_i, 111);
                nls_str **p86 = &u_out;
                nls_str_append(p86, t85);
                nls_str_release(t85);
            }
            nls_str * t87 = nls_rt_str_f_escape(u_c);
            nls_str **p88 = &u_out;
            nls_str_append(p88, t87);
            nls_str_release(t87);
            int64_t v89 = nls_add(u_i, INT64_C(1), 113);
            int64_t *p90 = &u_a;
            *p90 = v89;
        }
    }
    nls_str * t91 = nls_str_slice(u_s, u_a, u_n, 116);
    nls_str **p92 = &u_out;
    nls_str_append(p92, t91);
    nls_str_release(t91);
    nls_str *v93 = ((nls_str *)&nls_rt_str_nls_lit7);
    nls_str **p94 = &u_out;
    nls_str_append(p94, v93);
    nls_str * ret95 = nls_str_retain(u_out);
    nls_str_release(u_out);
    return ret95;
    nls_str_release(u_out);
}
static int64_t nls_rt_str_f_hex__digit(int64_t u_d) {
    bool c96 = (u_d < INT64_C(10));
    if (c96) {
        int64_t ret97 = nls_add(INT64_C(48), u_d, 123);
        return ret97;
    }
    int64_t ret98 = nls_add(INT64_C(87), u_d, 124);
    return ret98;
}
static nls_str * nls_bytes_repr(nls_bytes * u_b) {
    int64_t u_n = ((int64_t)u_b->len);
    nls_bytes * t99 = nls_bytes_with_capacity(nls_add(u_n, INT64_C(3), 131), 131);
    nls_bytes * u_out = t99;
    nls_bytes_push(u_out, INT64_C(98), 132);
    nls_bytes_push(u_out, INT64_C(34), 133);
    int64_t hi100 = u_n;
    for (int64_t u_i = INT64_C(0); u_i < hi100; u_i++) {
        int64_t t101 = nls_bytes_at(u_b, u_i, 135);
        int64_t u_c = t101;
        bool b102 = (u_c >= INT64_C(32));
        if (b102) {
            b102 = (u_c < INT64_C(127));
        }
        bool b103 = b102;
        if (b103) {
            b103 = (u_c != INT64_C(34));
        }
        bool b104 = b103;
        if (b104) {
            b104 = (u_c != INT64_C(92));
        }
        bool c105 = b104;
        if (c105) {
            nls_bytes_push(u_out, u_c, 137);
        } else {
            nls_bytes_push(u_out, INT64_C(92), 139);
            bool b106 = (u_c == INT64_C(34));
            if (!b106) {
                b106 = (u_c == INT64_C(92));
            }
            bool c107 = b106;
            if (c107) {
                nls_bytes_push(u_out, u_c, 141);
            } else {
                bool c108 = (u_c == INT64_C(10));
                if (c108) {
                    nls_bytes_push(u_out, INT64_C(110), 143);
                } else {
                    bool c109 = (u_c == INT64_C(9));
                    if (c109) {
                        nls_bytes_push(u_out, INT64_C(116), 145);
                    } else {
                        bool c110 = (u_c == INT64_C(13));
                        if (c110) {
                            nls_bytes_push(u_out, INT64_C(114), 147);
                        } else {
                            nls_bytes_push(u_out, INT64_C(120), 149);
                            int64_t t111 = nls_rt_str_f_hex__digit(nls_sar_c(u_c, 4));
                            nls_bytes_push(u_out, t111, 150);
                            int64_t t112 = nls_rt_str_f_hex__digit((u_c & INT64_C(15)));
                            nls_bytes_push(u_out, t112, 151);
                        }
                    }
                }
            }
        }
    }
    nls_bytes_push(u_out, INT64_C(34), 155);
    nls_str * t113 = nls_bytes_text(u_out, INT64_C(0), ((int64_t)u_out->len));
    nls_str * ret114 = t113;
    nls_bytes_release(u_out);
    return ret114;
    nls_bytes_release(u_out);
}
static nls_str * nls_str_replace(nls_str * u_s, nls_str * u_old, nls_str * u_to, int64_t u_line) {
    bool c115 = (((int64_t)u_old->len) == INT64_C(0));
    if (c115) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_str_nls_lit8));
        nls_str * ret116 = nls_str_retain(u_s);
        return ret116;
    }
    int64_t t117 = nls_find_from(u_s, u_old, INT64_C(0));
    int64_t u_j = t117;
    bool c118 = (u_j < INT64_C(0));
    if (c118) {
        nls_str * ret119 = nls_str_retain(u_s);
        return ret119;
    }
    nls_bytes * t120 = nls_bytes_with_capacity(nls_add(((int64_t)u_s->len), ((int64_t)u_to->len), 167), 167);
    nls_bytes * u_out = t120;
    int64_t u_i = INT64_C(0);
    for (;;) {
        bool c121 = (u_j >= INT64_C(0));
        if (!c121) break;
        nls_bytes_add(u_out, u_s, u_i, u_j);
        nls_bytes_extend_str(u_out, u_to);
        int64_t v122 = nls_add(u_j, ((int64_t)u_old->len), 172);
        int64_t *p123 = &u_i;
        *p123 = v122;
        int64_t t124 = nls_find_from(u_s, u_old, u_i);
        int64_t *p125 = &u_j;
        *p125 = t124;
    }
    nls_bytes_add(u_out, u_s, u_i, ((int64_t)u_s->len));
    nls_str * t126 = nls_bytes_text(u_out, INT64_C(0), ((int64_t)u_out->len));
    nls_str * ret127 = t126;
    nls_bytes_release(u_out);
    return ret127;
    nls_bytes_release(u_out);
}
static int64_t nls_str_hash(nls_str * u_s) {
    int64_t t128 = nls_str_hash_get(u_s);
    int64_t u_kept = t128;
    bool c129 = (u_kept != INT64_C(0));
    if (c129) {
        int64_t ret130 = u_kept;
        return ret130;
    }
    int64_t u_h = INT64_C(1469598103934665603);
    int64_t hi131 = ((int64_t)u_s->len);
    for (int64_t u_i = INT64_C(0); u_i < hi131; u_i++) {
        int64_t t132 = nls_byte_at(u_s, u_i);
        int64_t t133 = nls_bits_wrapping_mul((u_h ^ t132), INT64_C(1099511628211));
        int64_t *p134 = &u_h;
        *p134 = t133;
    }
    int64_t v135 = (u_h ^ ((int64_t)((uint64_t)(u_h) >> 29)));
    int64_t *p136 = &u_h;
    *p136 = v135;
    int64_t t137 = nls_bits_wrapping_mul(u_h, INT64_C(-4658895280553007687));
    int64_t *p138 = &u_h;
    *p138 = t137;
    int64_t v139 = ((u_h ^ ((int64_t)((uint64_t)(u_h) >> 32))) | INT64_C(1));
    int64_t *p140 = &u_h;
    *p140 = v139;
    nls_str_hash_put(u_s, u_h);
    int64_t ret141 = u_h;
    return ret141;
}
static int64_t nls_int_hash(int64_t u_k) {
    int64_t t142 = nls_bits_wrapping_add(u_k, INT64_C(-7046029254386353131));
    int64_t u_z = t142;
    int64_t t143 = nls_bits_wrapping_mul((u_z ^ ((int64_t)((uint64_t)(u_z) >> 30))), INT64_C(-4658895280553007687));
    int64_t *p144 = &u_z;
    *p144 = t143;
    int64_t t145 = nls_bits_wrapping_mul((u_z ^ ((int64_t)((uint64_t)(u_z) >> 27))), INT64_C(-7723592293110705685));
    int64_t *p146 = &u_z;
    *p146 = t145;
    int64_t ret147 = (u_z ^ ((int64_t)((uint64_t)(u_z) >> 31)));
    return ret147;
}
static bool nls_rt_str_f_lead__space(int64_t u_c) {
    bool b148 = (u_c == INT64_C(32));
    if (!b148) {
        bool b149 = (u_c >= INT64_C(9));
        if (b149) {
            b149 = (u_c <= INT64_C(13));
        }
        b148 = b149;
    }
    bool ret150 = b148;
    return ret150;
}
static bool nls_rt_str_f_trail__space(int64_t u_c) {
    bool b151 = (u_c == INT64_C(32));
    if (!b151) {
        b151 = (u_c == INT64_C(9));
    }
    bool b152 = b151;
    if (!b152) {
        b152 = (u_c == INT64_C(10));
    }
    bool b153 = b152;
    if (!b153) {
        b153 = (u_c == INT64_C(13));
    }
    bool ret154 = b153;
    return ret154;
}
static int64_t nls_str_to_int(nls_str * u_s, int64_t u_line) {
    int64_t u_n = ((int64_t)u_s->len);
    int64_t u_i = INT64_C(0);
    for (;;) {
        int64_t t155 = nls_byte_at(u_s, u_i);
        bool t156 = nls_rt_str_f_lead__space(t155);
        bool c157 = t156;
        if (!c157) break;
        int64_t v158 = INT64_C(1);
        int64_t *p159 = &u_i;
        *p159 = nls_add(*p159, v158, 210);
    }
    int64_t t160 = nls_byte_at(u_s, u_i);
    int64_t u_sign = t160;
    bool b161 = (u_sign == INT64_C(45));
    if (!b161) {
        b161 = (u_sign == INT64_C(43));
    }
    bool c162 = b161;
    if (c162) {
        int64_t v163 = INT64_C(1);
        int64_t *p164 = &u_i;
        *p164 = nls_add(*p164, v163, 212);
    }
    int64_t u_start = u_i;
    int64_t u_v = INT64_C(0);
    bool u_over = false;
    for (;;) {
        bool c165 = (u_i < u_n);
        if (!c165) break;
        int64_t t166 = nls_byte_at(u_s, u_i);
        int64_t u_d = nls_sub(t166, INT64_C(48), 217);
        bool b167 = (u_d < INT64_C(0));
        if (!b167) {
            b167 = (u_d > INT64_C(9));
        }
        bool c168 = b167;
        if (c168) {
            break;
        }
        bool b169 = (u_v < INT64_C(-922337203685477580));
        if (!b169) {
            bool b170 = (u_v == INT64_C(-922337203685477580));
            if (b170) {
                b170 = (u_d > INT64_C(8));
            }
            b169 = b170;
        }
        bool c171 = b169;
        if (c171) {
            bool *p172 = &u_over;
            *p172 = true;
        } else {
            int64_t v173 = nls_sub(nls_mul(u_v, INT64_C(10), 219), u_d, 219);
            int64_t *p174 = &u_v;
            *p174 = v173;
        }
        int64_t v175 = INT64_C(1);
        int64_t *p176 = &u_i;
        *p176 = nls_add(*p176, v175, 220);
    }
    int64_t u_digits = nls_sub(u_i, u_start, 222);
    for (;;) {
        int64_t t177 = nls_byte_at(u_s, u_i);
        bool t178 = nls_rt_str_f_trail__space(t177);
        bool c179 = t178;
        if (!c179) break;
        int64_t v180 = INT64_C(1);
        int64_t *p181 = &u_i;
        *p181 = nls_add(*p181, v180, 223);
    }
    bool b182 = (u_digits == INT64_C(0));
    if (!b182) {
        b182 = (u_i != u_n);
    }
    bool b183 = b182;
    if (!b183) {
        b183 = u_over;
    }
    bool b184 = b183;
    if (!b184) {
        bool b185 = (u_sign != INT64_C(45));
        if (b185) {
            b185 = (u_v == nls_sub(INT64_C(-9223372036854775807), INT64_C(1), 224));
        }
        b184 = b185;
    }
    bool c186 = b184;
    if (c186) {
        int64_t u_k = u_n;
        bool c187 = (u_k > INT64_C(40));
        if (c187) {
            int64_t v188 = INT64_C(40);
            int64_t *p189 = &u_k;
            *p189 = v188;
        }
        nls_str * t190 = nls_str_slice(u_s, INT64_C(0), u_k, 227);
        nls_str * t191 = nls_str_concat(((nls_str *)&nls_rt_str_nls_lit9), t190);
        nls_str * t192 = nls_str_concat(t191, ((nls_str *)&nls_rt_str_nls_lit10));
        nls_panic_at(u_line, t192);
        nls_str_release(t192);
        nls_str_release(t191);
        nls_str_release(t190);
        int64_t ret193 = INT64_C(0);
        return ret193;
    }
    bool c194 = (u_sign == INT64_C(45));
    if (c194) {
        int64_t ret195 = u_v;
        return ret195;
    }
    int64_t ret196 = nls_neg(u_v, 231);
    return ret196;
}
static nls_str * nls_chr(int64_t u_c, int64_t u_line) {
    bool b197 = (u_c < INT64_C(0));
    if (!b197) {
        b197 = (u_c > INT64_C(1114111));
    }
    bool b198 = b197;
    if (!b198) {
        bool b199 = (u_c >= INT64_C(55296));
        if (b199) {
            b199 = (u_c <= INT64_C(57343));
        }
        b198 = b199;
    }
    bool c200 = b198;
    if (c200) {
        nls_str * t201 = nls_str_from_int(u_c);
        nls_str * t202 = nls_str_concat(((nls_str *)&nls_rt_str_nls_lit11), t201);
        nls_str * t203 = nls_str_concat(t202, ((nls_str *)&nls_rt_str_nls_lit12));
        nls_panic_at(u_line, t203);
        nls_str_release(t203);
        nls_str_release(t202);
        nls_str_release(t201);
        nls_str * ret204 = nls_str_retain(((nls_str *)&nls_rt_str_nls_lit6));
        return ret204;
    }
    bool c205 = (u_c < INT64_C(128));
    if (c205) {
        nls_str * t206 = nls_str_blank(INT64_C(1));
        nls_str * u_r = t206;
        nls_str_put(u_r, INT64_C(0), u_c);
        nls_str * ret207 = nls_str_retain(u_r);
        nls_str_release(u_r);
        return ret207;
        nls_str_release(u_r);
    }
    bool c208 = (u_c < INT64_C(2048));
    if (c208) {
        nls_str * t209 = nls_str_blank(INT64_C(2));
        nls_str * u_r = t209;
        nls_str_put(u_r, INT64_C(0), (INT64_C(192) | nls_sar_c(u_c, 6)));
        nls_str_put(u_r, INT64_C(1), (INT64_C(128) | (u_c & INT64_C(63))));
        nls_str * ret210 = nls_str_retain(u_r);
        nls_str_release(u_r);
        return ret210;
        nls_str_release(u_r);
    }
    bool c211 = (u_c < INT64_C(65536));
    if (c211) {
        nls_str * t212 = nls_str_blank(INT64_C(3));
        nls_str * u_r = t212;
        nls_str_put(u_r, INT64_C(0), (INT64_C(224) | nls_sar_c(u_c, 12)));
        nls_str_put(u_r, INT64_C(1), (INT64_C(128) | (nls_sar_c(u_c, 6) & INT64_C(63))));
        nls_str_put(u_r, INT64_C(2), (INT64_C(128) | (u_c & INT64_C(63))));
        nls_str * ret213 = nls_str_retain(u_r);
        nls_str_release(u_r);
        return ret213;
        nls_str_release(u_r);
    }
    nls_str * t214 = nls_str_blank(INT64_C(4));
    nls_str * u_r = t214;
    nls_str_put(u_r, INT64_C(0), (INT64_C(240) | nls_sar_c(u_c, 18)));
    nls_str_put(u_r, INT64_C(1), (INT64_C(128) | (nls_sar_c(u_c, 12) & INT64_C(63))));
    nls_str_put(u_r, INT64_C(2), (INT64_C(128) | (nls_sar_c(u_c, 6) & INT64_C(63))));
    nls_str_put(u_r, INT64_C(3), (INT64_C(128) | (u_c & INT64_C(63))));
    nls_str * ret215 = nls_str_retain(u_r);
    nls_str_release(u_r);
    return ret215;
    nls_str_release(u_r);
}
static int64_t nls_rt_str_f_slot__tag(int64_t u_hv) {
    int64_t ret216 = ((int64_t)((uint64_t)((((int64_t)((uint64_t)(u_hv) >> 40)) & INT64_C(8388607))) << 40));
    return ret216;
}
static int64_t nls_map_slot_str(nls_map * u_m, nls_str * u_k) {
    int64_t t217 = nls_map_scap(u_m);
    int64_t u_mask = nls_sub(t217, INT64_C(1), 275);
    bool c218 = (u_mask < INT64_C(0));
    if (c218) {
        int64_t ret219 = INT64_C(-1);
        return ret219;
    }
    int64_t t220 = nls_str_hash(u_k);
    int64_t u_hv = t220;
    int64_t t221 = nls_rt_str_f_slot__tag(u_hv);
    int64_t u_tag = t221;
    int64_t u_h = (u_hv & u_mask);
    for (;;) {
        bool c222 = true;
        if (!c222) break;
        int64_t t223 = nls_map_slot_get(u_m, u_h);
        int64_t u_v = t223;
        bool c224 = (u_v == INT64_C(0));
        if (c224) {
            int64_t ret225 = INT64_C(-1);
            return ret225;
        }
        bool b226 = (u_v > INT64_C(0));
        if (b226) {
            b226 = ((u_v & INT64_C(-1099511627776)) == u_tag);
        }
        bool b227 = b226;
        if (b227) {
            bool t228 = nls_map_key_is(u_m, nls_sub((u_v & INT64_C(1099511627775)), INT64_C(1), 283), u_k);
            b227 = t228;
        }
        bool c229 = b227;
        if (c229) {
            int64_t ret230 = u_h;
            return ret230;
        }
        int64_t v231 = (nls_add(u_h, INT64_C(1), 284) & u_mask);
        int64_t *p232 = &u_h;
        *p232 = v231;
    }
    int64_t ret233 = INT64_C(-1);
    return ret233;
}
static int64_t nls_map_slot_int(nls_map * u_m, int64_t u_k) {
    int64_t t234 = nls_map_scap(u_m);
    int64_t u_mask = nls_sub(t234, INT64_C(1), 291);
    bool c235 = (u_mask < INT64_C(0));
    if (c235) {
        int64_t ret236 = INT64_C(-1);
        return ret236;
    }
    int64_t t237 = nls_int_hash(u_k);
    int64_t u_hv = t237;
    int64_t t238 = nls_rt_str_f_slot__tag(u_hv);
    int64_t u_tag = t238;
    int64_t u_h = (u_hv & u_mask);
    for (;;) {
        bool c239 = true;
        if (!c239) break;
        int64_t t240 = nls_map_slot_get(u_m, u_h);
        int64_t u_v = t240;
        bool c241 = (u_v == INT64_C(0));
        if (c241) {
            int64_t ret242 = INT64_C(-1);
            return ret242;
        }
        bool b243 = (u_v > INT64_C(0));
        if (b243) {
            b243 = ((u_v & INT64_C(-1099511627776)) == u_tag);
        }
        bool b244 = b243;
        if (b244) {
            int64_t t245 = nls_map_key_int(u_m, nls_sub((u_v & INT64_C(1099511627775)), INT64_C(1), 299));
            b244 = (t245 == u_k);
        }
        bool c246 = b244;
        if (c246) {
            int64_t ret247 = u_h;
            return ret247;
        }
        int64_t v248 = (nls_add(u_h, INT64_C(1), 300) & u_mask);
        int64_t *p249 = &u_h;
        *p249 = v248;
    }
    int64_t ret250 = INT64_C(-1);
    return ret250;
}
static void nls_map_place_at(nls_map * u_m, int64_t u_hv, int64_t u_e) {
    int64_t t251 = nls_map_scap(u_m);
    int64_t u_mask = nls_sub(t251, INT64_C(1), 307);
    int64_t u_h = (u_hv & u_mask);
    for (;;) {
        int64_t t252 = nls_map_slot_get(u_m, u_h);
        bool c253 = (t252 > INT64_C(0));
        if (!c253) break;
        int64_t v254 = (nls_add(u_h, INT64_C(1), 309) & u_mask);
        int64_t *p255 = &u_h;
        *p255 = v254;
    }
    int64_t t256 = nls_rt_str_f_slot__tag(u_hv);
    nls_map_slot_set(u_m, u_h, (t256 | nls_add(u_e, INT64_C(1), 310)));
}
/* -- end of generated code -- */
