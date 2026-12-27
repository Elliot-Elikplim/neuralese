/* Neuralese tasks: added to a program that calls task() or uses a Task (decision 0009).

   A task is a function running on its own small stack. Each thread that starts tasks has a scheduler: a queue of
   tasks ready to run and a heap of tasks sleeping until a time. Only one task of a thread runs at a time, and it is
   put aside only where it waits (.await, os.sleep_ms), so tasks of one thread share lists, maps and closures the way
   functions of one thread do, with no copies and no atomic counts. A task never moves to another thread.

   The thread's own stack is a task too (sched->main): when it waits, other tasks run, and when its function returns,
   it waits until the thread's other tasks have ended.

   Switching saves the registers a C function must preserve and moves the stack pointer (nls_ctx_switch below). Each
   task stack is NLS_TASK_STACK bytes of address space from mmap; the system gives it memory only for the pages the
   task touches. Running off the end is caught by a check at the start of every function (NLS_STACK_CHECK) and stops
   the program with a message. Stacks of ended tasks are kept for reuse (see nls_sched_bury). */
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#ifdef __linux__
#include <sys/epoll.h>
#include <sys/resource.h>
#include <sys/eventfd.h>
#else
#include <poll.h>
#endif
#ifndef NLS_THREADS
static _Thread_local int nls_locks_held;           /* no Mutex without threads: always 0 */
#endif
#ifndef NLS_WAITQ_DEFINED
#define NLS_WAITQ_DEFINED 1
typedef struct nls_waiter { struct nls_waiter *next; struct nls_task *task; struct nls_sched *s; } nls_waiter;
typedef struct { nls_waiter *head, *tail; } nls_waitq;
#endif

#define NLS_TASK_STACK (256 * 1024)
#define NLS_TASK_KEEP 256
#define NLS_TASK_BATCH 64
/* -- shared with kernels ------------------------------------------------------------------------------------------
   From here to the matching #endif is also written before nls_kcpu.h, which runs the threads of a kernel that calls
   barrier() on the CPU with the same switches (compiler/cgen.nls, ctx_part); the guard keeps one copy in a program that
   has both. */
#ifndef NLS_CTX_H
#define NLS_CTX_H 1
#if defined(MAP_NORESERVE) && defined(MAP_STACK)
#define NLS_MAP_FLAGS (MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_STACK)
#else
#define NLS_MAP_FLAGS (MAP_PRIVATE | MAP_ANONYMOUS)
#endif

#if defined(__SANITIZE_ADDRESS__)
#define NLS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define NLS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_THREAD__)
#define NLS_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define NLS_TSAN 1
#endif
#endif
#ifdef NLS_ASAN
void __sanitizer_start_switch_fiber(void **fake_stack_save, const void *bottom, size_t size);
void __sanitizer_finish_switch_fiber(void *fake_stack_save, const void **bottom_old, size_t *size_old);
#endif
#ifdef NLS_TSAN
void *__tsan_get_current_fiber(void);
void *__tsan_create_fiber(unsigned flags);
void __tsan_destroy_fiber(void *fiber);
void __tsan_switch_to_fiber(void *fiber, unsigned flags);
#endif

/* -- switching stacks ------------------------------------------------------------------------------------------------
   nls_ctx_switch(&from_sp, to_sp) pushes the callee-saved registers on the current stack, stores the stack pointer in
   from_sp, loads to_sp and pops the registers saved there. A new stack is prepared (nls_ctx_new) to look as if it had
   been switched away from just before calling entry, a function that never returns. */
#if defined(__x86_64__)
#define NLS_CTX_ASM 1
void nls_ctx_switch(void **from, void *to);
__asm__(
    ".text\n"
    ".p2align 4\n"
    "nls_ctx_switch:\n"
    "    pushq %rbp\n"
    "    pushq %rbx\n"
    "    pushq %r12\n"
    "    pushq %r13\n"
    "    pushq %r14\n"
    "    pushq %r15\n"
    "    subq $8, %rsp\n"
    "    stmxcsr (%rsp)\n"
    "    fnstcw 4(%rsp)\n"
    "    movq %rsp, (%rdi)\n"
    "    movq %rsi, %rsp\n"
    "    ldmxcsr (%rsp)\n"
    "    fldcw 4(%rsp)\n"
    "    addq $8, %rsp\n"
    "    popq %r15\n"
    "    popq %r14\n"
    "    popq %r13\n"
    "    popq %r12\n"
    "    popq %rbx\n"
    "    popq %rbp\n"
    "    ret\n");
static void *nls_ctx_new(char *top, void (*entry)(void)) {
    uint64_t *sp = (uint64_t *)((uintptr_t)top & ~(uintptr_t)15);
    *--sp = 0;                                     /* where entry would return to: it never returns */
    *--sp = (uint64_t)(uintptr_t)entry;            /* popped by ret */
    for (int i = 0; i < 6; i++) *--sp = 0;         /* rbp rbx r12 r13 r14 r15 */
    uint32_t mx; uint16_t cw;
    __asm__ volatile("stmxcsr %0" : "=m"(mx));
    __asm__ volatile("fnstcw %0" : "=m"(cw));
    *--sp = (uint64_t)mx | ((uint64_t)cw << 32);   /* the floating-point modes of the thread starting the task */
    return sp;
}
#elif defined(__aarch64__)
#define NLS_CTX_ASM 1
void nls_ctx_switch(void **from, void *to);
__asm__(
    ".text\n"
    ".p2align 4\n"
    "nls_ctx_switch:\n"
    "    sub sp, sp, #176\n"
    "    stp x19, x20, [sp, #0]\n"
    "    stp x21, x22, [sp, #16]\n"
    "    stp x23, x24, [sp, #32]\n"
    "    stp x25, x26, [sp, #48]\n"
    "    stp x27, x28, [sp, #64]\n"
    "    stp x29, x30, [sp, #80]\n"
    "    stp d8, d9, [sp, #96]\n"
    "    stp d10, d11, [sp, #112]\n"
    "    stp d12, d13, [sp, #128]\n"
    "    stp d14, d15, [sp, #144]\n"
    "    mrs x9, fpcr\n"
    "    str x9, [sp, #160]\n"
    "    mov x9, sp\n"
    "    str x9, [x0]\n"
    "    mov sp, x1\n"
    "    ldr x9, [sp, #160]\n"
    "    msr fpcr, x9\n"
    "    ldp x19, x20, [sp, #0]\n"
    "    ldp x21, x22, [sp, #16]\n"
    "    ldp x23, x24, [sp, #32]\n"
    "    ldp x25, x26, [sp, #48]\n"
    "    ldp x27, x28, [sp, #64]\n"
    "    ldp x29, x30, [sp, #80]\n"
    "    ldp d8, d9, [sp, #96]\n"
    "    ldp d10, d11, [sp, #112]\n"
    "    ldp d12, d13, [sp, #128]\n"
    "    ldp d14, d15, [sp, #144]\n"
    "    add sp, sp, #176\n"
    "    ret\n");
static void *nls_ctx_new(char *top, void (*entry)(void)) {
    uint64_t *sp = (uint64_t *)(((uintptr_t)top & ~(uintptr_t)15) - 176);
    memset(sp, 0, 176);
    sp[11] = (uint64_t)(uintptr_t)entry;           /* x30: where ret goes */
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    sp[20] = fpcr;
    return sp;
}
#else
#include <ucontext.h>                              /* other processors: slower (a system call per switch), same behaviour */
#endif
#endif /* NLS_CTX_H */

/* -- tasks and the scheduler ---------------------------------------------------------------------------------------- */
enum { NLS_T_READY, NLS_T_RUNNING, NLS_T_WAITING, NLS_T_DONE };
typedef struct nls_task {
    long rc;                                       /* not atomic: a task and its handles stay on one thread */
    struct nls_sched *s;
    int state, awaited;
    nls_fn *f;
    void (*body)(struct nls_task *);               /* calls f and stores its result */
    void (*rdrop)(void *);                         /* releases a result nobody awaited */
    char *result;
    void *sp;                                      /* saved stack pointer while not running */
    char *stack;                                   /* the mapping; NULL for the thread's own stack */
    struct nls_task *next;                         /* in the ready queue */
    struct nls_task *rnext;                        /* in the scheduler's list of tasks woken by other threads */
    struct nls_task *waiter;                       /* the task in .await on this one */
    uint64_t wait_id;                              /* changes each time the task is woken: older timers are void */
    int fd_wait;                                   /* waiting on socket fd_wait - 1 in the scheduler's epoll set */
    int timed_out;                                 /* the last wait ended by its timer */
    int timer_set;                                 /* the current wait has a timer in the heap */
    long line;                                     /* where it waits, for the deadlock message */
    int fresh;                                     /* started and not run yet: no stack until it first runs */
#ifndef NLS_CTX_ASM
    ucontext_t uc;
#endif
#ifdef NLS_TSAN
    void *fiber;
#endif
} nls_task;

/* A timer: wake task t at `at` (monotonic ns) if it is still in the wait it was set for (wait_id == id). A timer
   whose wait ended another way stays in the heap until its time and is then dropped; it holds a count on the task. */
typedef struct nls_timer { int64_t at; struct nls_task *t; uint64_t id; } nls_timer;

/* Sockets are added to a scheduler's epoll set once, edge-triggered for reading and writing, the first time a task
   waits on them; the table says which task waits. nls_fd_gen counts closes of each descriptor (nls_io_close), so a
   registration made for a socket that has since been closed is not taken for one that reuses its number. */
typedef struct nls_fdent { struct nls_task *rd, *wr; uint32_t gen, reg; } nls_fdent;
static uint32_t *nls_fd_gen;
static long nls_fd_max;                            /* descriptors below this use the table; others block the thread */

typedef struct nls_sched {
    nls_task main;                                 /* the thread's own stack */
    nls_task *cur;
    nls_task *rq_head, *rq_tail;
    struct nls_timer *timers; long ntimers, timers_cap;   /* a binary heap on `at` */
    long fdwaits;                                  /* tasks waiting on sockets (also counted in parked) */
    long ltimers;                                  /* timers whose wait is still on (the rest are void) */
    struct nls_fdent *fdt;                         /* by socket: registered in pfd, and the tasks waiting on it */
    unsigned tick;                                 /* picks since the sockets were last looked at */
    long live;                                     /* tasks started and not ended */
    int draining;                                  /* main has returned and waits for live to reach 0 */
    char *warm; long nwarm;                        /* stacks of ended tasks, linked through their first word */
    char *cold;                                    /* more of them, with their memory given back to the system */
    char *fresh; int nfresh;                       /* stacks mapped in one go and not used yet */
    char **batches; long nbatches;                 /* every mapping, unmapped when the thread ends */
    char *dead;                                    /* the stack of the task that just ended, freed by the next one */
    nls_task *dead_task;
    long parked;                                   /* tasks waiting on a channel or thread: another thread may wake them */
    nls_task *remote;                              /* tasks woken by other threads, newest first (pushed atomically) */
    int idle;                                      /* the thread is about to sleep or sleeps: wakers must poke wfd */
    long refs;                                     /* atomic: the thread, plus each other thread in the middle of a wake */
    int wfd, pfd;                                  /* eventfd (or a pipe's write end) and the epoll set (or read end) */
#ifdef NLS_ASAN
    const void *main_bottom; size_t main_size;
#endif
} nls_sched;

static _Thread_local nls_sched *nls_sched_cur;

static void nls_task_free(nls_task *t) {
    if (t->state == NLS_T_DONE && !t->awaited && t->rdrop) t->rdrop(t->result);
    free(t->result);
    free(t);
}
static inline nls_task *nls_task_retain(nls_task *t) { t->rc++; return t; }
static void nls_task_release(nls_task *t) { if (t && --t->rc == 0) nls_task_free(t); }
static void nls_drop_task(void *p) { nls_task_release(*(nls_task **)p); }
static _Thread_local long nls_send_line;        /* the spawn, send or Mutex call copying a value for another thread */
static nls_task *nls_task_send(nls_task *t) {
    (void)t;
    nls_panic(nls_send_line, "a Task cannot go to another thread: it runs on the thread that started it, so await it there");
    return NULL;
}

/* Every function of a program with tasks starts by checking that the stack has room (NLS_STACK_CHECK): the stack
   pointer must stay above nls_stack_limit, which is the bottom of the running task's stack plus NLS_STACK_MARGIN for
   the C library and the runtime. On a thread's own stack the limit is 0, and the operating system's guard page does
   the job (nls_on_segv says what happened). A guard page per task would split the process's memory map at every task, and Linux allows about 65,000
   pieces (vm.max_map_count), so a program could not hold more than about 32,000 tasks; a check per call has no such
   limit. */
#define NLS_STACK_MARGIN (64 * 1024)
static _Thread_local char *nls_stack_limit;
static void nls_task_overflow(long line) {
    nls_panic(line, "stack overflow in a task (each task has 256 KiB of stack): deep recursion belongs on a thread "
                    "or on the main stack");
}
#if defined(__x86_64__)
#define NLS_SP(v) __asm__ volatile("movq %%rsp, %0" : "=r"(v))
#elif defined(__aarch64__)
#define NLS_SP(v) __asm__ volatile("mov %0, sp" : "=r"(v))
#else
#define NLS_SP(v) do { char nls_probe_; v = &nls_probe_; } while (0)
#endif
#define NLS_STACK_CHECK(line) do { char *nls_sp_; NLS_SP(nls_sp_); \
    if (__builtin_expect(nls_sp_ < nls_stack_limit, 0)) nls_task_overflow(line); } while (0)

static nls_sched *nls_sched_get(void) {
    nls_sched *s = nls_sched_cur;
    if (s) return s;
    s = (nls_sched *)calloc(1, sizeof(nls_sched));
    if (!s) { fprintf(stderr, "out of memory\n"); exit(102); }
    s->main.state = NLS_T_RUNNING;
    s->main.rc = 1;
    s->main.s = s;
    s->cur = &s->main;
    s->refs = 1;
    s->wfd = s->pfd = -1;
#ifdef NLS_TSAN
    s->main.fiber = __tsan_get_current_fiber();
#endif
    nls_sched_cur = s;
    return s;
}

static inline int64_t nls_mono_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static void nls_rq_push(nls_sched *s, nls_task *t) {
    t->state = NLS_T_READY;
    t->next = NULL;
    if (s->rq_tail) s->rq_tail->next = t; else s->rq_head = t;
    s->rq_tail = t;
}
static nls_task *nls_rq_pop(nls_sched *s) {
    nls_task *t = s->rq_head;
    if (t) { s->rq_head = t->next; if (!s->rq_head) s->rq_tail = NULL; }
    return t;
}
static void nls_timer_push(nls_sched *s, nls_task *t, int64_t at) {
    if (s->ntimers == s->timers_cap) {
        s->timers_cap = s->timers_cap ? s->timers_cap * 2 : 16;
        s->timers = (nls_timer *)realloc(s->timers, (size_t)s->timers_cap * sizeof(nls_timer));
        if (!s->timers) { fprintf(stderr, "out of memory\n"); exit(102); }
    }
    nls_timer e = {at, nls_task_retain(t), t->wait_id};
    t->timer_set = 1; s->ltimers++;
    long i = s->ntimers++;
    while (i > 0 && s->timers[(i - 1) / 2].at > at) { s->timers[i] = s->timers[(i - 1) / 2]; i = (i - 1) / 2; }
    s->timers[i] = e;
}
static nls_timer nls_timer_pop(nls_sched *s) {
    nls_timer top = s->timers[0], last = s->timers[--s->ntimers];
    long i = 0, n = s->ntimers;
    for (;;) {
        long c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && s->timers[c + 1].at < s->timers[c].at) c++;
        if (s->timers[c].at >= last.at) break;
        s->timers[i] = s->timers[c]; i = c;
    }
    if (n) s->timers[i] = last;
    return top;
}

static void nls_task_entry(void);

/* Keeps the stack of the task that ended while switching to the one now running. A stack is never unmapped on
   its own: that would split the mapping it came from, and the pieces count against vm.max_map_count. When more than
   2 * NLS_TASK_KEEP stacks are kept, the memory of all but NLS_TASK_KEEP goes back to the system (the address range
   stays reserved for reuse): they are sorted by address so that neighbours go back in one call. */
static int nls_addr_cmp(const void *a, const void *b) {
    uintptr_t x = (uintptr_t)*(char *const *)a, y = (uintptr_t)*(char *const *)b;
    return x < y ? -1 : x > y;
}
static void nls_sched_trim(nls_sched *s) {
    long n = s->nwarm - NLS_TASK_KEEP;
    char *v[2 * NLS_TASK_KEEP];
    for (long i = 0; i < n; i++) { v[i] = s->warm; s->warm = *(char **)s->warm; }
    s->nwarm -= n;
    qsort(v, (size_t)n, sizeof v[0], nls_addr_cmp);
    for (long i = 0; i < n;) {
        long j = i + 1;
        while (j < n && v[j] == v[j - 1] + NLS_TASK_STACK) j++;
        madvise(v[i], (size_t)NLS_TASK_STACK * (size_t)(j - i), MADV_DONTNEED);
        for (long k = i; k < j; k++) { *(char **)v[k] = s->cold; s->cold = v[k]; }
        i = j;
    }
}
static void nls_sched_bury(nls_sched *s) {
    char *st = s->dead;
    *(char **)st = s->warm; s->warm = st;
    if (++s->nwarm > 2 * NLS_TASK_KEEP) nls_sched_trim(s);
    s->dead = NULL;
#ifdef NLS_TSAN
    __tsan_destroy_fiber(s->dead_task->fiber);
#endif
    nls_task_release(s->dead_task);
    s->dead_task = NULL;
}

/* Moves from the running task to `to`. When `from` has ended (`ended`), its stack is handed to the next task to free,
   and ASan and TSan are told that this stack will not be resumed. */
static void nls_task_stack(nls_sched *s, nls_task *t, long line);
static void nls_switch(nls_sched *s, nls_task *from, nls_task *to, int ended) {
    if (to->fresh) nls_task_stack(s, to, to->line);
    s->cur = to;
    nls_stack_limit = to->stack ? to->stack + NLS_STACK_MARGIN : NULL;
    to->state = NLS_T_RUNNING;
#ifdef NLS_ASAN
    void *fake = NULL;
    const void *bottom = to->stack ? to->stack : s->main_bottom;
    size_t size = to->stack ? NLS_TASK_STACK : s->main_size;
    __sanitizer_start_switch_fiber(ended ? NULL : &fake, bottom, size);
#endif
#ifdef NLS_TSAN
    __tsan_switch_to_fiber(to->fiber, 0);
#endif
#ifdef NLS_CTX_ASM
    nls_ctx_switch(&from->sp, to->sp);
#else
    swapcontext(&from->uc, &to->uc);
#endif
    (void)ended;
#ifdef NLS_ASAN
    __sanitizer_finish_switch_fiber(fake, NULL, NULL);
#endif
    if (s->dead) nls_sched_bury(s);
}

/* -- waking from other threads ------------------------------------------------------------------------------------- */
/* A task waiting on a channel or a thread is counted in `parked`. Whoever wakes it on another thread pushes it onto
   `remote` with compare-and-swap, then pokes the scheduler's eventfd if the scheduler said it was going to sleep
   (`idle`); the scheduler sets `idle` and looks at `remote` once more before it sleeps, both in one sequentially
   consistent order, so one of the two always sees the other. The waker holds a count on the scheduler (`refs`) while
   it does this, because once the task is on `remote` its thread may run it, end and free the scheduler. */
static void nls_sched_free(nls_sched *s) {
    if (__atomic_sub_fetch(&s->refs, 1, __ATOMIC_ACQ_REL)) return;
    if (s->wfd >= 0) close(s->wfd);
    if (s->pfd >= 0 && s->pfd != s->wfd) close(s->pfd);
    free(s->fdt);
    free(s);
}
static void nls_sched_poke(nls_sched *s) {
    uint64_t one = 1;
    while (write(s->wfd, &one, sizeof one) < 0 && errno == EINTR) {}
}
static void nls_sched_fds(nls_sched *s) {
#ifdef __linux__
    s->wfd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    s->pfd = epoll_create1(EPOLL_CLOEXEC);
    if (s->wfd < 0 || s->pfd < 0) { fprintf(stderr, "cannot create the task scheduler's eventfd: %s\n", strerror(errno)); exit(102); }
    struct epoll_event ev = {.events = EPOLLIN, .data = {.u64 = UINT64_MAX}};
    epoll_ctl(s->pfd, EPOLL_CTL_ADD, s->wfd, &ev);
    if (!__atomic_load_n(&nls_fd_gen, __ATOMIC_ACQUIRE)) {   /* once per process, by the first scheduler here */
        struct rlimit rl;
        long n = getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY ? (long)rl.rlim_cur : 65536;
        if (n > (1L << 20)) n = 1L << 20;
        uint32_t *g = (uint32_t *)calloc((size_t)n, sizeof(uint32_t)), *none = NULL;
        if (!g) { fprintf(stderr, "out of memory\n"); exit(102); }
        if (__atomic_compare_exchange_n(&nls_fd_gen, &none, g, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            __atomic_store_n(&nls_fd_max, n, __ATOMIC_RELEASE);
        else free(g);
    }
    while (!__atomic_load_n(&nls_fd_max, __ATOMIC_ACQUIRE)) {}
#else
    int p[2];
    if (pipe(p)) { fprintf(stderr, "cannot create the task scheduler's pipe: %s\n", strerror(errno)); exit(102); }
    fcntl(p[0], F_SETFL, O_NONBLOCK); fcntl(p[1], F_SETFL, O_NONBLOCK);
    s->pfd = p[0]; s->wfd = p[1];
#endif
}
/* Wakes the task waiting through w; called with the lock of the queue w was on. */
static void nls_waiter_wake(nls_waiter *w) {
    nls_task *t = w->task;
    nls_sched *s = w->s;
    if (s == nls_sched_cur) {                       /* this thread: straight onto the ready queue */
        s->parked--;
        nls_rq_push(s, t);
        return;
    }
    __atomic_add_fetch(&s->refs, 1, __ATOMIC_RELAXED);
    nls_task *top = __atomic_load_n(&s->remote, __ATOMIC_RELAXED);
    do t->rnext = top;
    while (!__atomic_compare_exchange_n(&s->remote, &top, t, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    if (__atomic_load_n(&s->idle, __ATOMIC_SEQ_CST)) nls_sched_poke(s);
    nls_sched_free(s);
}
static int nls_waitq_wake_one(nls_waitq *q) {
    nls_waiter *w = q->head;
    if (!w) return 0;
    q->head = w->next;
    if (!q->head) q->tail = NULL;
    nls_waiter_wake(w);
    return 1;
}
static void nls_waitq_wake_all(nls_waitq *q) { while (nls_waitq_wake_one(q)) {} }
/* Moves the tasks other threads woke onto the ready queue, oldest first. */
static void nls_sched_take_remote(nls_sched *s) {
    nls_task *t = __atomic_exchange_n(&s->remote, NULL, __ATOMIC_ACQUIRE), *rev = NULL;
    while (t) { nls_task *n = t->rnext; t->rnext = rev; rev = t; t = n; }
    for (; rev; rev = rev->rnext) { s->parked--; nls_rq_push(s, rev); }
}
/* A task waiting on a socket became ready (its epoll event) or its timer fired: back to the ready queue. */
static void nls_fd_ready(nls_sched *s, nls_task *t) {
    if (!t->fd_wait) return;                        /* its timer woke it first */
    nls_fdent *e = &s->fdt[t->fd_wait - 1];
    if (e->rd == t) e->rd = NULL;
    if (e->wr == t) e->wr = NULL;
    t->fd_wait = 0; t->wait_id++;
    s->fdwaits--; s->parked--;
    if (t->timer_set) { t->timer_set = 0; s->ltimers--; }
    nls_rq_push(s, t);
}
/* Looks at the epoll set for up to ms milliseconds (-1: no limit) and readies the tasks whose sockets are ready. */
static void nls_sched_poll(nls_sched *s, int ms) {
#ifdef __linux__
    struct epoll_event ev[64];
    int n = epoll_wait(s->pfd, ev, 64, ms);
    for (int i = 0; i < n; i++) {
        uint64_t fd = ev[i].data.u64;
        if (fd == UINT64_MAX) continue;             /* the eventfd: woken from another thread */
        nls_fdent *e = &s->fdt[fd];
        uint32_t m = ev[i].events;
        if (e->rd && (m & (EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR))) nls_fd_ready(s, e->rd);
        if (e->wr && (m & (EPOLLOUT | EPOLLHUP | EPOLLERR))) nls_fd_ready(s, e->wr);
    }
#else
    struct pollfd p = {.fd = s->pfd, .events = POLLIN};
    poll(&p, 1, ms);
#endif
}
/* Sleeps the thread until another thread wakes one of its tasks, a socket a task waits on is ready, or `until`
   (monotonic ns, 0 for no limit) passes. */
static void nls_sched_idle(nls_sched *s, int64_t until) {
    __atomic_store_n(&s->idle, 1, __ATOMIC_SEQ_CST);
    if (!__atomic_load_n(&s->remote, __ATOMIC_SEQ_CST)) {
        int ms = -1;
        if (until) {
            int64_t d = until - nls_mono_ns();
            ms = d <= 0 ? 0 : d > 2000000000LL * 1000000 ? 2000000000 : (int)((d + 999999) / 1000000);
        }
        nls_sched_poll(s, ms);
    }
    __atomic_store_n(&s->idle, 0, __ATOMIC_SEQ_CST);
    char buf[64];
#ifdef __linux__
    int rfd = s->wfd;                               /* the eventfd itself */
#else
    int rfd = s->pfd;                               /* the pipe's read end */
#endif
    while (read(rfd, buf, sizeof buf) > 0) {}
}

/* The next task to run. With nothing ready, the earliest sleeper is woken, sleeping the thread until its time, or a
   task that another thread wakes, whichever comes first. With no sleepers and no task that another thread could wake,
   every task on the thread waits for another one: a deadlock. */
static nls_task *nls_sched_next(nls_sched *s, long line) {
    for (;;) {
        if (s->parked && __atomic_load_n(&s->remote, __ATOMIC_RELAXED)) nls_sched_take_remote(s);
        if (s->fdwaits && s->rq_head && (++s->tick & 63) == 0) nls_sched_poll(s, 0);   /* sockets get a turn */
        nls_task *t = nls_rq_pop(s);
        if (t) return t;
        while (s->ntimers && s->timers[0].t->wait_id != s->timers[0].id) nls_task_release(nls_timer_pop(s).t);
        if (!s->ltimers && !s->parked) nls_panic(line, "deadlock: every task on this thread is waiting for another task");
        int64_t now = nls_mono_ns(), at = s->ntimers ? s->timers[0].at : 0;
        if (s->parked) {
            nls_sched_idle(s, at);
            now = nls_mono_ns();
        } else if (at > now) {
            struct timespec d = {(time_t)((at - now) / 1000000000), (long)((at - now) % 1000000000)};
            while (nanosleep(&d, &d) != 0 && errno == EINTR) {}
            now = nls_mono_ns();
        }
        while (s->ntimers && s->timers[0].at <= now) {
            nls_timer e = nls_timer_pop(s);
            if (e.t->wait_id == e.id && e.t->state == NLS_T_WAITING) {
                e.t->timed_out = 1;
                if (e.t->fd_wait) nls_fd_ready(s, e.t);
                else { e.t->wait_id++; e.t->timer_set = 0; s->ltimers--; nls_rq_push(s, e.t); }
            }
            nls_task_release(e.t);
        }
    }
}

/* -- waiting on a channel or a thread --------------------------------------------------------------------------- */
static int nls_task_parkable(void) {
    nls_sched *s = nls_sched_cur;
    if (!s || nls_locks_held || (s->live == 0 && s->cur == &s->main)) return 0;
    return s->rq_head ? 1 : 2;
}
/* Puts the running task on q (whose lock is held); nls_task_park, after the lock is let go, waits until woken. */
static void nls_task_park_prep(nls_waitq *q, nls_waiter *w) {
    nls_sched *s = nls_sched_cur;
    if (s->wfd < 0) nls_sched_fds(s);
    w->next = NULL; w->task = s->cur; w->s = s;
    if (q->tail) q->tail->next = w; else q->head = w;
    q->tail = w;
    s->parked++;
    s->cur->state = NLS_T_WAITING;
}
static void nls_sched_wait(nls_sched *s, long line);
static void nls_task_park(long line) { nls_sched_wait(nls_sched_cur, line); }

/* The running task waits: others run until something makes it ready again. */
static void nls_sched_wait(nls_sched *s, long line) {
    nls_task *me = s->cur;
    if (me->state == NLS_T_RUNNING) me->state = NLS_T_WAITING;
    me->line = line;
    nls_task *t = nls_sched_next(s, line);
    if (t == me) { me->state = NLS_T_RUNNING; return; }
    nls_switch(s, me, t, 0);
}

static void nls_task_entry(void) {
    nls_sched *s = nls_sched_cur;
    nls_task *t = s->cur;
#ifdef NLS_ASAN
    const void *ob; size_t os;
    __sanitizer_finish_switch_fiber(NULL, &ob, &os);
    if (!s->main_bottom) { s->main_bottom = ob; s->main_size = os; }   /* the first switch always leaves main */
#endif
    if (s->dead) nls_sched_bury(s);
    t->body(t);
    nls_fn_release(t->f);
    t->f = NULL;
    t->state = NLS_T_DONE;
    if (t->waiter) { nls_rq_push(s, t->waiter); t->waiter = NULL; }
    if (--s->live == 0 && s->draining) nls_rq_push(s, &s->main);
    s->dead = t->stack;
    s->dead_task = t;                              /* the task's own count, dropped once off its stack */
    nls_switch(s, t, nls_sched_next(s, t->line), 1);
    __builtin_unreachable();
}

#ifndef NLS_CTX_ASM
static void nls_task_entry_uc(void) { nls_task_entry(); }
#endif

/* Gives a task that has not run yet its stack, with a first frame that enters nls_task_entry. */
static void nls_task_stack(nls_sched *s, nls_task *t, long line) {
    if (s->warm) { t->stack = s->warm; s->warm = *(char **)t->stack; s->nwarm--; }
    else if (s->cold) { t->stack = s->cold; s->cold = *(char **)t->stack; }
    else {
        if (!s->nfresh) {                          /* one mapping for NLS_TASK_BATCH stacks: fewer system calls */
            void *m = mmap(NULL, (size_t)NLS_TASK_STACK * NLS_TASK_BATCH, PROT_READ | PROT_WRITE, NLS_MAP_FLAGS, -1, 0);
            if (m == MAP_FAILED) {
                char msg[160];
                snprintf(msg, sizeof msg, "cannot start a task: no memory for its stack (%s)", strerror(errno));
                nls_panic(line, msg);
            }
            s->fresh = (char *)m; s->nfresh = NLS_TASK_BATCH;
            if ((s->nbatches & (s->nbatches - 1)) == 0) {
                s->batches = (char **)realloc(s->batches, (size_t)(s->nbatches ? s->nbatches * 2 : 1) * sizeof(char *));
                if (!s->batches) { fprintf(stderr, "out of memory\n"); exit(102); }
            }
            s->batches[s->nbatches++] = (char *)m;
        }
        t->stack = s->fresh;
        s->fresh += NLS_TASK_STACK; s->nfresh--;
    }
#ifdef NLS_CTX_ASM
    t->sp = nls_ctx_new(t->stack + NLS_TASK_STACK, nls_task_entry);
#else
    getcontext(&t->uc);
    t->uc.uc_stack.ss_sp = t->stack;
    t->uc.uc_stack.ss_size = NLS_TASK_STACK;
    t->uc.uc_link = NULL;
    makecontext(&t->uc, nls_task_entry_uc, 0);
#endif
    t->fresh = 0;
}

/* Takes over f. The handle returned and the task itself each hold one count. The task runs the next time the
   current one waits; it gets its stack only then, so tasks that are started in bulk and not yet run cost no stack. */
static nls_task *nls_task_start(nls_fn *f, void (*body)(nls_task *), size_t rsz, void (*rdrop)(void *), long line) {
    nls_sched *s = nls_sched_get();
    nls_task *t = (nls_task *)calloc(1, sizeof(nls_task));
    if (!t) { fprintf(stderr, "out of memory\n"); exit(102); }
    t->rc = 2; t->s = s; t->f = f; t->body = body; t->rdrop = rdrop; t->line = line; t->fresh = 1;
    t->result = (char *)malloc(rsz ? rsz : 1);
    if (!t->result) { fprintf(stderr, "out of memory\n"); exit(102); }
#ifdef NLS_TSAN
    t->fiber = __tsan_create_fiber(0);
#endif
    s->live++;
    nls_rq_push(s, t);
    return t;
}

/* Waits for the task to end and moves its result to out (NULL for a task that returns nothing). */
static void nls_task_await(nls_task *t, void *out, size_t rsz, long line) {
    nls_sched *s = nls_sched_cur;
    if (t->s != s) nls_panic(line, "await on a task from another thread");
    if (t == s->cur) nls_panic(line, "a task cannot await itself");
    if (t->awaited) nls_panic(line, "await on a task that was already awaited");
    if (t->state != NLS_T_DONE && nls_locks_held)
        nls_panic(line, "a task cannot await another task while it holds a Mutex (inside with or update): the other "
                        "task runs on this thread and could need the same lock");
    t->awaited = 1;
    if (t->state != NLS_T_DONE) {
        t->waiter = s->cur;
        nls_sched_wait(s, line);
    }
    if (out) memcpy(out, t->result, rsz);
}
static bool nls_task_is_done(nls_task *t) { return t->state == NLS_T_DONE; }

/* os.sleep_ms inside a thread that has tasks: the task sleeps and the others run. 0 or less lets the others that
   are ready run first. Returns false when the thread has no tasks, so the caller sleeps the whole thread. */
static bool nls_task_sleep(int64_t ms) {
    nls_sched *s = nls_sched_cur;
    if (!s || nls_locks_held || (s->live == 0 && s->cur == &s->main)) return false;
    nls_task *me = s->cur;
    if (ms <= 0) {
        if (!s->rq_head) return true;
        nls_rq_push(s, me);
        nls_sched_wait(s, 0);
        return true;
    }
    me->state = NLS_T_WAITING;
    nls_timer_push(s, me, nls_mono_ns() + ms * 1000000);
    nls_sched_wait(s, 0);
    return true;
}

/* Inside a task: waits until fd can be read (write = 0) or written, letting the thread's other tasks run, for at most
   timeout_ms (less than 0: no limit). Call it only after the read or write returned EAGAIN: readiness is reported on
   edges. 1 when ready (or possibly ready: the caller tries again), 0 when the time ran out, -1 when the caller must
   wait by itself (no task to switch to, a Mutex held, or a descriptor that epoll or the table does not take). One
   task at a time waits to read a given socket on a thread, and one to write it. */
static int nls_task_wait_fd(int fd, int write, int64_t timeout_ms) {
#ifdef __linux__
    if (!nls_task_parkable()) return -1;
    nls_sched *s = nls_sched_cur;
    if (s->wfd < 0) nls_sched_fds(s);
    long max = __atomic_load_n(&nls_fd_max, __ATOMIC_ACQUIRE);
    if (fd < 0 || fd >= max) return -1;
    if (!s->fdt) {
        s->fdt = (nls_fdent *)calloc((size_t)max, sizeof(nls_fdent));
        if (!s->fdt) { fprintf(stderr, "out of memory\n"); exit(102); }
    }
    nls_fdent *e = &s->fdt[fd];
    uint32_t g = __atomic_load_n(&__atomic_load_n(&nls_fd_gen, __ATOMIC_ACQUIRE)[fd], __ATOMIC_ACQUIRE);
    if (!e->reg || e->gen != g) {
        struct epoll_event ev = {.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP | EPOLLET, .data = {.u64 = (uint64_t)fd}};
        if (epoll_ctl(s->pfd, EPOLL_CTL_ADD, fd, &ev) != 0 && (errno != EEXIST || epoll_ctl(s->pfd, EPOLL_CTL_MOD, fd, &ev) != 0))
            return -1;
        e->reg = 1; e->gen = g; e->rd = e->wr = NULL;
    }
    nls_task *me = s->cur;
    if (write ? e->wr : e->rd) nls_panic(me->line, "two tasks on one thread wait on the same socket");
    if (write) e->wr = me; else e->rd = me;
    me->fd_wait = fd + 1; me->timed_out = 0;
    s->parked++; s->fdwaits++;
    me->state = NLS_T_WAITING;
    if (timeout_ms >= 0) nls_timer_push(s, me, nls_mono_ns() + timeout_ms * 1000000);
    nls_sched_wait(s, 0);
    return me->timed_out ? 0 : 1;
#else
    (void)fd; (void)write; (void)timeout_ms;
    return -1;
#endif
}
/* Before a descriptor is closed (nls_io_close): registrations of it in any thread's epoll set no longer count. */
static void nls_fd_closing(int fd) {
    uint32_t *g = __atomic_load_n(&nls_fd_gen, __ATOMIC_ACQUIRE);
    if (g && fd >= 0 && fd < __atomic_load_n(&nls_fd_max, __ATOMIC_ACQUIRE)) __atomic_add_fetch(&g[fd], 1, __ATOMIC_RELEASE);
}

/* At the end of main and of a thread's function: run the thread's remaining tasks to their end. */
static void nls_tasks_drain(void) {
    nls_sched *s = nls_sched_cur;
    if (!s) return;
    if (s->live > 0) {
        s->draining = 1;
        nls_sched_wait(s, 0);
        s->draining = 0;
    }
    for (long i = 0; i < s->ntimers; i++) nls_task_release(s->timers[i].t);   /* timers of waits that ended */
    for (long i = 0; i < s->nbatches; i++) munmap(s->batches[i], (size_t)NLS_TASK_STACK * NLS_TASK_BATCH);
    free(s->batches);
    free(s->timers);
    nls_sched_cur = NULL;
    nls_sched_free(s);
}
