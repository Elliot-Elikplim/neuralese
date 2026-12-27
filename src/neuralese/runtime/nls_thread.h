/* Neuralese threads: added to a program that uses spawn or a Thread, Channel, Mutex or Atomic.

   Threads share no counted value. Everything else in the runtime counts references without atomic instructions, which
   is only correct while each string, list, map and closure belongs to one thread. So a value that crosses from one
   thread to another is copied: the closure given to spawn (with everything it captured), a value sent on a channel,
   a value put into or read out of a Mutex. The copy keeps the shape of the original: a list reached twice is copied
   once and reached twice in the copy, and cycles stay cycles (nls_sendcx remembers what it has copied, for objects
   that have more than one owner). A thread's result needs no copy: when join hands it over, the thread has ended and
   nothing else refers to it.
   The handles Thread, Channel, Mutex and Atomic are the shared objects. Their counts change with atomic instructions
   and every operation on them takes a lock or is a single atomic instruction, so they can be copied into any number
   of threads. */
#include <pthread.h>
#include <sched.h>
#ifdef NLS_TASKS
/* Tasks that wait on a channel or a thread: a waiter on the task's own stack is queued under the object's lock, and
   whoever makes the task able to go on (on any thread) takes it off the queue and hands the task back to its
   scheduler (nls_task.h). */
#ifndef NLS_WAITQ_DEFINED
#define NLS_WAITQ_DEFINED 1
typedef struct nls_waiter { struct nls_waiter *next; struct nls_task *task; struct nls_sched *s; } nls_waiter;
typedef struct { nls_waiter *head, *tail; } nls_waitq;
#endif
static void nls_tasks_drain(void);
static int nls_task_parkable(void);
static void nls_task_park_prep(nls_waitq *q, nls_waiter *w);
static void nls_task_park(long line);
static int nls_waitq_wake_one(nls_waitq *q);
static void nls_waitq_wake_all(nls_waitq *q);
/* Mutex locks this thread holds: a task holding one must not let another task of the thread run (it could take the
   same lock), so while one is held, waiting holds up the whole thread, as it does without tasks. */
static _Thread_local int nls_locks_held;
#endif

/* -- copying a value for another thread -------------------------------------------------------------------------- */
typedef struct { const void *src; void *dst; } nls_memo;
typedef struct nls_sendcx { nls_memo *m; long n, cap; } nls_sendcx;   /* zero-initialised; nls_cx_done frees it */

static void *nls_cx_find(nls_sendcx *cx, const void *src) {
    if (!cx->cap) return NULL;
    uintptr_t h = ((uintptr_t)src >> 4) * 0x9e3779b97f4a7c15ULL;
    for (long i = (long)(h & (uintptr_t)(cx->cap - 1));; i = (i + 1) & (cx->cap - 1)) {
        if (cx->m[i].src == src) return cx->m[i].dst;
        if (!cx->m[i].src) return NULL;
    }
}
static void nls_cx_put(nls_sendcx *cx, const void *src, void *dst) {
    if (2 * (cx->n + 1) > cx->cap) {
        long cap = cx->cap ? cx->cap * 2 : 16;
        nls_memo *old = cx->m, *m = (nls_memo *)calloc((size_t)cap, sizeof(nls_memo));
        if (!m) { fprintf(stderr, "out of memory\n"); exit(102); }
        long oldcap = cx->cap;
        cx->m = m; cx->cap = cap; cx->n = 0;
        for (long i = 0; i < oldcap; i++) if (old[i].src) nls_cx_put(cx, old[i].src, old[i].dst);
        free(old);
    }
    uintptr_t h = ((uintptr_t)src >> 4) * 0x9e3779b97f4a7c15ULL;
    long i = (long)(h & (uintptr_t)(cx->cap - 1));
    while (cx->m[i].src) i = (i + 1) & (cx->cap - 1);
    cx->m[i].src = src; cx->m[i].dst = dst; cx->n++;
}
static void nls_cx_done(nls_sendcx *cx) { free(cx->m); }

static nls_str *nls_str_send(nls_sendcx *cx, nls_str *s) {      /* strings never change: no memo needed */
    (void)cx;
    if (s->rc < 0) return s;                                       /* a literal: shared, never freed */
    nls_str *r = nls_str_make(s->data, s->len);
    r->hash = s->hash;
    return r;
}
static nls_bytes *nls_bytes_send(nls_sendcx *cx, nls_bytes *b) {  /* bytes can change: shared ones stay shared */
    if (b->rc > 1) { nls_bytes *d = (nls_bytes *)nls_cx_find(cx, b); if (d) { d->rc++; return d; } }
    nls_bytes *n = nls_bytes_make(b->data, b->len);
    if (b->rc > 1) nls_cx_put(cx, b, n);
    return n;
}
static nls_fn *nls_fn_send(nls_sendcx *cx, nls_fn *f) {
    if (f->rc < 0) return f;                                       /* captures nothing: one static value */
    if (f->rc > 1) { nls_fn *d = (nls_fn *)nls_cx_find(cx, f); if (d) { d->rc++; return d; } }
    return f->copy(cx, f);
}
/* The start of a list copy: the copy already in this send, retained, or a new empty list with room for every element
   (remembered first when the original has other owners, so a cycle back to it finds the copy). */
static nls_list *nls_list_send_begin(nls_sendcx *cx, nls_list *l, int *done) {
    if (l->rc > 1) {
        nls_list *d = (nls_list *)nls_cx_find(cx, l);
        if (d) { d->rc++; *done = 1; return d; }
    }
    nls_list *n = nls_list_new(l->esz, l->drop);
    if (l->rc > 1) nls_cx_put(cx, l, n);
    if (l->len) {
        n->data = (char *)malloc((size_t)(l->len * l->esz));
        if (!n->data) { fprintf(stderr, "out of memory\n"); exit(102); }
        n->cap = l->len;
    }
    *done = 0;
    return n;
}
static nls_map *nls_map_send_begin(nls_sendcx *cx, nls_map *m, int *done) {
    if (m->rc > 1) {
        nls_map *d = (nls_map *)nls_cx_find(cx, m);
        if (d) { d->rc++; *done = 1; return d; }
    }
    nls_map *n = nls_map_new(m->kstr, m->vsz, m->vdrop);
    if (m->rc > 1) nls_cx_put(cx, m, n);
    *done = 0;
    return n;
}

/* -- shared handles: counted with atomic instructions -------------------------------------------------------------- */
static inline void nls_shared_inc(long *rc) { __atomic_fetch_add(rc, 1, __ATOMIC_RELAXED); }
static inline int nls_shared_dec(long *rc) {                       /* true when this was the last owner */
    return __atomic_fetch_sub(rc, 1, __ATOMIC_ACQ_REL) == 1;   /* acquire: the owner that frees sees every write */
}
static void nls_lock_init(pthread_mutex_t *mu) {
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_ERRORCHECK);       /* locking a mutex twice is reported, not a hang */
    pthread_mutex_init(mu, &a);
    pthread_mutexattr_destroy(&a);
}
static void nls_cond_init(pthread_cond_t *cv) {
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_cond_init(cv, &a);
    pthread_condattr_destroy(&a);
}

/* -- threads ---------------------------------------------------------------------------------------------------- */
typedef struct nls_thread {
    long rc;
    pthread_mutex_t mu; pthread_cond_t cv;
    int done, joined;
    nls_fn *f;                                    /* the thread's own copy of the closure */
    void (*body)(struct nls_thread *);            /* calls f and stores its result */
    void (*rdrop)(void *);                        /* releases a result nobody joined */
    char *result;
#ifdef NLS_TASKS
    nls_waitq wq;                                 /* tasks in thread.await */
#endif
} nls_thread;

static void nls_thread_release(nls_thread *t) {
    if (!t || !nls_shared_dec(&t->rc)) return;
    if (t->done && !t->joined && t->rdrop) t->rdrop(t->result);
    free(t->result);
    pthread_mutex_destroy(&t->mu); pthread_cond_destroy(&t->cv);
    free(t);
}
static inline nls_thread *nls_thread_retain(nls_thread *t) { nls_shared_inc(&t->rc); return t; }
static void nls_drop_thread(void *p) { nls_thread_release(*(nls_thread **)p); }

static void *nls_thread_main(void *arg) {
    nls_thread *t = (nls_thread *)arg;
#ifdef NLS_STACK_WATCH
    char sigstack[NLS_SIGSTACK] __attribute__((aligned(16)));   /* at the far end from the guard pages */
    pthread_attr_t a;
    if (pthread_getattr_np(pthread_self(), &a) == 0) {
        void *low; size_t size, guard;
        if (pthread_attr_getstack(&a, &low, &size) == 0 && pthread_attr_getguardsize(&a, &guard) == 0) {
            nls_guard_hi = (uintptr_t)low;
            nls_guard_lo = nls_guard_hi - guard;
        }
        pthread_attr_destroy(&a);
    }
    nls_sigstack(sigstack);
#endif
    nls_heap_enter();
    t->body(t);
#ifdef NLS_TASKS
    nls_tasks_drain();                            /* the thread's own tasks run to their end first */
#endif
    nls_fn_release(t->f);
    t->f = NULL;
    pthread_mutex_lock(&t->mu);
    t->done = 1;
    pthread_cond_broadcast(&t->cv);
#ifdef NLS_TASKS
    nls_waitq_wake_all(&t->wq);
#endif
    pthread_mutex_unlock(&t->mu);
    nls_thread_release(t);                        /* may free the result: still on this thread's heap */
    nls_heap_leave();
#ifdef NLS_STACK_WATCH
    nls_sigstack(NULL);
#endif
    return NULL;
}
/* Takes over f (already copied for the thread). The handle returned and the running thread each hold one count. */
static nls_thread *nls_thread_start(nls_fn *f, void (*body)(nls_thread *), size_t rsz, void (*rdrop)(void *), long line) {
    nls_thread *t = (nls_thread *)calloc(1, sizeof(nls_thread));
    if (!t) { fprintf(stderr, "out of memory\n"); exit(102); }
    t->rc = 2; t->f = f; t->body = body; t->rdrop = rdrop;
    t->result = (char *)malloc(rsz ? rsz : 1);
    if (!t->result) { fprintf(stderr, "out of memory\n"); exit(102); }
    pthread_mutex_init(&t->mu, NULL);
    nls_cond_init(&t->cv);
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    pthread_t id;
    int err = pthread_create(&id, &a, nls_thread_main, t);
    pthread_attr_destroy(&a);
    if (err) {
        char msg[128]; snprintf(msg, sizeof msg, "cannot start a thread: %s", strerror(err));
        nls_panic(line, msg);
    }
    return t;
}
/* Waits for the thread to end and moves its result to out (NULL for a thread that returns nothing). join holds up
   the whole thread; await (task = 1) lets this thread's other tasks run meanwhile. */
static void nls_thread_wait(nls_thread *t, void *out, size_t rsz, int task, long line) {
    pthread_mutex_lock(&t->mu);
#ifdef NLS_TASKS
    if (task && nls_task_parkable())
        while (!t->done) {
            nls_waiter w;
            nls_task_park_prep(&t->wq, &w);
            pthread_mutex_unlock(&t->mu);
            nls_task_park(line);
            pthread_mutex_lock(&t->mu);
        }
#endif
    (void)task;
    while (!t->done) pthread_cond_wait(&t->cv, &t->mu);
    int again = t->joined;
    t->joined = 1;
    pthread_mutex_unlock(&t->mu);
    if (again) nls_panic(line, task ? "await on a thread that was already awaited or joined"
                                    : "join on a thread that was already joined or awaited");
    if (out) memcpy(out, t->result, rsz);
}
static void nls_thread_join(nls_thread *t, void *out, size_t rsz, long line) { nls_thread_wait(t, out, rsz, 0, line); }
static void nls_thread_await(nls_thread *t, void *out, size_t rsz, long line) { nls_thread_wait(t, out, rsz, 1, line); }
static bool nls_thread_is_done(nls_thread *t) {
    pthread_mutex_lock(&t->mu);
    bool d = t->done;
    pthread_mutex_unlock(&t->mu);
    return d;
}

/* -- channels: a queue between threads, unbounded or holding at most `bound` values ---------------------------------- */
/* A bounded channel is a ring of `bound` slots that senders and receivers claim with compare-and-swap, without a lock
   (D. Vyukov's bounded queue, with the lap scheme of crossbeam so the capacity need not be a power of two): each slot
   has a stamp saying whether it is free for the sender of this lap or full for the receiver of this lap. Senders move
   `tail` and receivers move `head`, each on its own cache line, so a sender and a receiver touch the same memory only
   in the slot they pass between them.
   An unbounded channel is a ring under a lock that doubles when full.
   A thread that finds a channel full (or empty) waits a little without sleeping, because sleeping and being woken
   costs two system calls; then it sleeps on a condition variable. A sender (receiver) wakes a sleeping receiver
   (sender) only when one has said it sleeps: the sleeper counts itself and checks once more under `mu` before
   sleeping, and the other side checks the count after its own step, both with sequentially consistent ordering, so
   one of the two always sees the other. */
typedef struct nls_chan {
    long rc;
    long esz, bound, stride;               /* stride: bytes per slot of a bounded channel (stamp + value) */
    char *buf;
    void (*drop)(void *);
    pthread_mutex_t mu; pthread_cond_t can_recv, can_send;
    int closed, recv_sleepers, send_sleepers;
    long cap, len, rhead;                  /* unbounded: ring of len values starting at rhead, cap slots */
    unsigned long one_lap;                 /* bounded: smallest power of two above bound */
#ifdef NLS_TASKS
    nls_waitq recv_q, send_q;              /* tasks waiting to receive (send), counted in recv_sleepers (send_sleepers) */
#endif
    _Alignas(64) unsigned long head;       /* bounded: next slot to receive from (index | lap) */
    _Alignas(64) unsigned long tail;       /* bounded: next slot to send to */
    _Alignas(64) char end[];
} nls_chan;

static inline void nls_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
/* The k-th wait: spinning, longer each time up to 64 pauses; from round NLS_BACKOFF_ROUNDS on, giving up the processor
   (only a sender or receiver caught between claiming a slot and stamping it waits that long: the others go to sleep
   after NLS_BACKOFF_ROUNDS rounds). Yielding earlier made a value handed between two threads several times slower. */
#define NLS_BACKOFF_ROUNDS 10
static void nls_backoff(int k) {
    if (k >= NLS_BACKOFF_ROUNDS) { sched_yield(); return; }
    for (int i = 0; i < (1 << (k < 6 ? k : 6)); i++) nls_cpu_relax();
}

static inline unsigned long *nls_stamp(nls_chan *c, unsigned long i) { return (unsigned long *)(c->buf + i * c->stride); }
static inline void *nls_slot(nls_chan *c, unsigned long i) { return c->buf + i * c->stride + sizeof(unsigned long); }

static nls_chan *nls_chan_new(long esz, void (*drop)(void *), int64_t bound, long line) {
    if (bound < 0) nls_panic(line, "a channel's capacity must be at least 1");
    nls_chan *c = (nls_chan *)aligned_alloc(64, sizeof(nls_chan));
    if (!c) { fprintf(stderr, "out of memory\n"); exit(102); }
    memset(c, 0, sizeof(nls_chan));
    c->rc = 1; c->esz = esz; c->drop = drop; c->bound = (long)bound;
    if (bound) {
        c->stride = (long)((sizeof(unsigned long) + (size_t)esz + 15) & ~(size_t)15);
        c->buf = (char *)malloc((size_t)(bound * c->stride));
        if (!c->buf) { fprintf(stderr, "out of memory\n"); exit(102); }
        unsigned long lap = 1;
        while (lap <= (unsigned long)bound) lap <<= 1;
        c->one_lap = lap;
        for (unsigned long i = 0; i < (unsigned long)bound; i++) *nls_stamp(c, i) = i;
    }
    pthread_mutex_init(&c->mu, NULL);
    nls_cond_init(&c->can_recv); nls_cond_init(&c->can_send);
    return c;
}

/* Bounded, without waiting: 1 sent (or received), 0 full (or empty). */
static int nls_chan_try_push(nls_chan *c, const void *v) {
    unsigned long lapmask = ~(c->one_lap - 1), tail = __atomic_load_n(&c->tail, __ATOMIC_RELAXED);
    for (int k = 0;; k++) {
        unsigned long ix = tail & (c->one_lap - 1), lap = tail & lapmask;
        unsigned long next = ix + 1 < (unsigned long)c->bound ? tail + 1 : lap + c->one_lap;
        unsigned long *st = nls_stamp(c, ix), stamp = __atomic_load_n(st, __ATOMIC_ACQUIRE);
        if (stamp == tail) {
            if (__atomic_compare_exchange_n(&c->tail, &tail, next, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {
                memcpy(nls_slot(c, ix), v, (size_t)c->esz);
                __atomic_store_n(st, tail + 1, __ATOMIC_RELEASE);
                return 1;
            }
            for (int i = 0; i < (1 << (k < 6 ? k : 6)); i++) nls_cpu_relax();   /* lost to another sender */
        } else if (stamp + c->one_lap == tail + 1) {          /* this slot still holds last lap's value */
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (__atomic_load_n(&c->head, __ATOMIC_RELAXED) + c->one_lap == tail) return 0;
            tail = __atomic_load_n(&c->tail, __ATOMIC_RELAXED);
        } else {                                              /* another sender is between claim and stamp */
            nls_backoff(k);
            tail = __atomic_load_n(&c->tail, __ATOMIC_RELAXED);
        }
    }
}
static int nls_chan_try_pop(nls_chan *c, void *out) {
    unsigned long lapmask = ~(c->one_lap - 1), head = __atomic_load_n(&c->head, __ATOMIC_RELAXED);
    for (int k = 0;; k++) {
        unsigned long ix = head & (c->one_lap - 1), lap = head & lapmask;
        unsigned long *st = nls_stamp(c, ix), stamp = __atomic_load_n(st, __ATOMIC_ACQUIRE);
        if (stamp == head + 1) {
            unsigned long next = ix + 1 < (unsigned long)c->bound ? head + 1 : lap + c->one_lap;
            if (__atomic_compare_exchange_n(&c->head, &head, next, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {
                memcpy(out, nls_slot(c, ix), (size_t)c->esz);
                __atomic_store_n(st, head + c->one_lap, __ATOMIC_RELEASE);
                return 1;
            }
            for (int i = 0; i < (1 << (k < 6 ? k : 6)); i++) nls_cpu_relax();   /* lost to another receiver */
        } else if (stamp == head) {                           /* not sent yet this lap */
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (__atomic_load_n(&c->tail, __ATOMIC_RELAXED) == head) return 0;
            head = __atomic_load_n(&c->head, __ATOMIC_RELAXED);
        } else {
            nls_backoff(k);
            head = __atomic_load_n(&c->head, __ATOMIC_RELAXED);
        }
    }
}
/* Whether a bounded channel is full (empty), from head and tail; a send (receive) under way counts as done. These and
   the sleeper counts are read and written in one sequentially consistent order with the claims in try_push and
   try_pop, so a thread about to sleep and a thread that has just made its step cannot both miss each other. */
static inline int nls_chan_full(nls_chan *c) {
    unsigned long tail = __atomic_load_n(&c->tail, __ATOMIC_SEQ_CST);
    return __atomic_load_n(&c->head, __ATOMIC_SEQ_CST) + c->one_lap == tail;
}
static inline int nls_chan_empty(nls_chan *c) {
    unsigned long head = __atomic_load_n(&c->head, __ATOMIC_SEQ_CST);
    return __atomic_load_n(&c->tail, __ATOMIC_SEQ_CST) == head;
}
static inline int nls_chan_shut(nls_chan *c) { return __atomic_load_n(&c->closed, __ATOMIC_SEQ_CST); }
/* After a send (receive), whose claim of tail (head) was a sequentially consistent compare-and-swap: wake a sleeper. */
/* After a step on a bounded channel: wakes one waiting task, or else one sleeping thread, on the other side. */
#ifdef NLS_TASKS
#define NLS_WAKE_ONE(q, cv) do { if (!nls_waitq_wake_one(q)) pthread_cond_signal(cv); } while (0)
#define NLS_WAKE_ALL(q, cv) do { nls_waitq_wake_all(q); pthread_cond_broadcast(cv); } while (0)
#else
#define NLS_WAKE_ONE(q, cv) pthread_cond_signal(cv)
#define NLS_WAKE_ALL(q, cv) pthread_cond_broadcast(cv)
#endif
#define nls_chan_wake(c, sleepers, q, cv) do { \
    if (__atomic_load_n(sleepers, __ATOMIC_SEQ_CST)) { \
        pthread_mutex_lock(&(c)->mu); NLS_WAKE_ONE(q, cv); pthread_mutex_unlock(&(c)->mu); } } while (0)

/* Whether the running code may wait as a task: 0 no (a thread without tasks, or a Mutex held), 1 yes, 2 yes and no
   other task of this thread is ready, so a short spin first may save waking up through the scheduler. */
#ifdef NLS_TASKS
#define NLS_PARKABLE() nls_task_parkable()
#else
#define NLS_PARKABLE() 0
#endif

static inline nls_chan *nls_chan_retain(nls_chan *c) { nls_shared_inc(&c->rc); return c; }
static void nls_chan_release(nls_chan *c) {
    if (!c || !nls_shared_dec(&c->rc)) return;
    if (c->bound) {
        if (c->drop) {
            char *tmp = (char *)malloc((size_t)c->esz);
            while (tmp && nls_chan_try_pop(c, tmp)) c->drop(tmp);
            free(tmp);
        }
    } else if (c->drop) {
        for (long i = 0; i < c->len; i++) c->drop(c->buf + ((c->rhead + i) % c->cap) * c->esz);
    }
    free(c->buf);
    pthread_mutex_destroy(&c->mu); pthread_cond_destroy(&c->can_recv); pthread_cond_destroy(&c->can_send);
    free(c);
}
static void nls_drop_chan(void *p) { nls_chan_release(*(nls_chan **)p); }

static void nls_chan_closed_send(nls_chan *c, void *v, long line) {
    if (c->drop) c->drop(v);
    nls_panic(line, "send on a closed channel");
}
/* A task waits on queue q of channel c (with c->mu held, its count in *sleepers already taken) until woken; the lock
   is held again on return. */
#ifdef NLS_TASKS
static void nls_chan_park(nls_chan *c, nls_waitq *q, long line) {
    nls_waiter w;
    nls_task_park_prep(q, &w);
    pthread_mutex_unlock(&c->mu);
    nls_task_park(line);
    pthread_mutex_lock(&c->mu);
}
#define NLS_CHAN_PARK(c, q, line) nls_chan_park(c, q, line)
#else
#define NLS_CHAN_PARK(c, q, line) ((void)0)
#endif

/* Takes over the value (already copied by the sender). Inside a task, a full channel makes the task wait and lets the
   thread's other tasks run; otherwise the thread waits. */
static void nls_chan_send(nls_chan *c, void *v, long line) {
    if (nls_chan_shut(c)) nls_chan_closed_send(c, v, line);
    if (c->bound) {
        int park = -1;                            /* worked out once the channel is first found full */
        for (int k = 0;; k++) {
            if (nls_chan_try_push(c, v)) { nls_chan_wake(c, &c->recv_sleepers, &c->recv_q, &c->can_recv); return; }
            if (nls_chan_shut(c)) nls_chan_closed_send(c, v, line);
            if (park < 0) park = NLS_PARKABLE();
            if (park != 1 && k < NLS_BACKOFF_ROUNDS) { nls_backoff(k); continue; }
            pthread_mutex_lock(&c->mu);
            __atomic_fetch_add(&c->send_sleepers, 1, __ATOMIC_SEQ_CST);   /* counted, then look again */
            if (nls_chan_full(c) && !nls_chan_shut(c)) {
                if (park) NLS_CHAN_PARK(c, &c->send_q, line);
                else pthread_cond_wait(&c->can_send, &c->mu);
            }
            __atomic_fetch_sub(&c->send_sleepers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&c->mu);
            k = 0; park = -1;
        }
    }
    pthread_mutex_lock(&c->mu);
    if (c->closed) { pthread_mutex_unlock(&c->mu); nls_chan_closed_send(c, v, line); }
    if (c->len == c->cap) {                       /* grow, unrolling the ring so it starts at 0 */
        long cap = c->cap ? c->cap * 2 : 16;
        char *nb = (char *)malloc((size_t)(cap * c->esz));
        if (!nb) { fprintf(stderr, "out of memory\n"); exit(102); }
        for (long i = 0; i < c->len; i++)
            memcpy(nb + i * c->esz, c->buf + ((c->rhead + i) % c->cap) * c->esz, (size_t)c->esz);
        free(c->buf);
        c->buf = nb; c->cap = cap; c->rhead = 0;
    }
    long tail = c->rhead + c->len;
    if (tail >= c->cap) tail -= c->cap;
    memcpy(c->buf + tail * c->esz, v, (size_t)c->esz);
    __atomic_store_n(&c->len, c->len + 1, __ATOMIC_RELAXED);
    if (c->recv_sleepers) NLS_WAKE_ONE(&c->recv_q, &c->can_recv);
    pthread_mutex_unlock(&c->mu);
}
/* The next value, moved to out; false once the channel is closed and empty (wait = 0: false when empty now). Waits
   as a task or as a thread, like send. */
static bool nls_chan_recv(nls_chan *c, void *out, int wait) {
    if (c->bound) {
        int park = -1;
        for (int k = 0;; k++) {
            if (nls_chan_try_pop(c, out)) { nls_chan_wake(c, &c->send_sleepers, &c->send_q, &c->can_send); return true; }
            if (!wait) return false;
            if (nls_chan_shut(c)) {                   /* closed: anything sent before the close is still received */
                if (nls_chan_try_pop(c, out)) return true;
                return false;
            }
            if (park < 0) park = NLS_PARKABLE();
            if (park != 1 && k < NLS_BACKOFF_ROUNDS) { nls_backoff(k); continue; }
            pthread_mutex_lock(&c->mu);
            __atomic_fetch_add(&c->recv_sleepers, 1, __ATOMIC_SEQ_CST);
            if (nls_chan_empty(c) && !nls_chan_shut(c)) {
                if (park) NLS_CHAN_PARK(c, &c->recv_q, 0);
                else pthread_cond_wait(&c->can_recv, &c->mu);
            }
            __atomic_fetch_sub(&c->recv_sleepers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&c->mu);
            k = 0; park = -1;
        }
    }
    int park = wait ? NLS_PARKABLE() : 0;
    if (wait && park != 1)
        for (int k = 0; k < NLS_BACKOFF_ROUNDS && __atomic_load_n(&c->len, __ATOMIC_RELAXED) == 0 && !nls_chan_shut(c); k++)
            nls_backoff(k);
    pthread_mutex_lock(&c->mu);
    while (wait && c->len == 0 && !c->closed) {
        c->recv_sleepers++;
        if (park) NLS_CHAN_PARK(c, &c->recv_q, 0);
        else pthread_cond_wait(&c->can_recv, &c->mu);
        c->recv_sleepers--;
    }
    if (c->len == 0) { pthread_mutex_unlock(&c->mu); return false; }
    memcpy(out, c->buf + c->rhead * c->esz, (size_t)c->esz);
    if (++c->rhead == c->cap) c->rhead = 0;
    __atomic_store_n(&c->len, c->len - 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&c->mu);
    return true;
}
static void nls_chan_close(nls_chan *c) {
    pthread_mutex_lock(&c->mu);
    __atomic_store_n(&c->closed, 1, __ATOMIC_SEQ_CST);
    NLS_WAKE_ALL(&c->recv_q, &c->can_recv);
    NLS_WAKE_ALL(&c->send_q, &c->can_send);
    pthread_mutex_unlock(&c->mu);
}
static int64_t nls_chan_len(nls_chan *c) {
    if (!c->bound) {
        pthread_mutex_lock(&c->mu);
        long n = c->len;
        pthread_mutex_unlock(&c->mu);
        return n;
    }
    for (;;) {                                    /* head and tail read at one moment: tail unchanged around head */
        unsigned long tail = __atomic_load_n(&c->tail, __ATOMIC_SEQ_CST);
        unsigned long head = __atomic_load_n(&c->head, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&c->tail, __ATOMIC_SEQ_CST) != tail) continue;
        unsigned long hix = head & (c->one_lap - 1), tix = tail & (c->one_lap - 1);
        if (hix < tix) return (int64_t)(tix - hix);
        if (hix > tix) return (int64_t)((unsigned long)c->bound - hix + tix);
        return tail == head ? 0 : c->bound;
    }
}
static bool nls_chan_is_closed(nls_chan *c) { return nls_chan_shut(c); }

/* -- Mutex<T>: one value, reached only while its lock is held ----------------------------------------------------- */
typedef struct nls_mutex {
    long rc;
    pthread_mutex_t mu;
    void (*drop)(void *);
    _Alignas(16) char val[];
} nls_mutex;

static nls_mutex *nls_mutex_new(long esz, void (*drop)(void *), const void *v) {   /* takes over v */
    nls_mutex *m = (nls_mutex *)calloc(1, sizeof(nls_mutex) + (size_t)esz);
    if (!m) { fprintf(stderr, "out of memory\n"); exit(102); }
    m->rc = 1; m->drop = drop;
    nls_lock_init(&m->mu);
    memcpy(m->val, v, (size_t)esz);
    return m;
}
static inline nls_mutex *nls_mutex_retain(nls_mutex *m) { nls_shared_inc(&m->rc); return m; }
static void nls_mutex_release(nls_mutex *m) {
    if (!m || !nls_shared_dec(&m->rc)) return;
    if (m->drop) m->drop(m->val);
    pthread_mutex_destroy(&m->mu);
    free(m);
}
static void nls_drop_mutex(void *p) { nls_mutex_release(*(nls_mutex **)p); }
static void nls_mutex_lock(nls_mutex *m, long line) {
    int err = pthread_mutex_lock(&m->mu);
    if (err == EDEADLK) nls_panic(line, "this thread already holds this Mutex (a with or update inside another on the same Mutex)");
    if (err) nls_panic(line, "cannot lock the Mutex");
#ifdef NLS_TASKS
    nls_locks_held++;
#endif
}
static void nls_mutex_unlock(nls_mutex *m) {
#ifdef NLS_TASKS
    nls_locks_held--;
#endif
    pthread_mutex_unlock(&m->mu);
}

/* -- Atomic: one int changed with single atomic instructions; overflow is an error, as everywhere -------------- */
typedef struct nls_atomic { long rc; int64_t v; } nls_atomic;

static nls_atomic *nls_atomic_new(int64_t v) {
    nls_atomic *a = (nls_atomic *)malloc(sizeof(nls_atomic));
    if (!a) { fprintf(stderr, "out of memory\n"); exit(102); }
    a->rc = 1; a->v = v;
    return a;
}
static inline nls_atomic *nls_atomic_retain(nls_atomic *a) { nls_shared_inc(&a->rc); return a; }
static void nls_atomic_release(nls_atomic *a) { if (a && nls_shared_dec(&a->rc)) free(a); }
static void nls_drop_atomic(void *p) { nls_atomic_release(*(nls_atomic **)p); }
static inline int64_t nls_atomic_get(nls_atomic *a) { return __atomic_load_n(&a->v, __ATOMIC_SEQ_CST); }
static inline void nls_atomic_set(nls_atomic *a, int64_t v) { __atomic_store_n(&a->v, v, __ATOMIC_SEQ_CST); }
static inline int64_t nls_atomic_swap(nls_atomic *a, int64_t v) { return __atomic_exchange_n(&a->v, v, __ATOMIC_SEQ_CST); }
static inline int64_t nls_atomic_add(nls_atomic *a, int64_t d, long line) {      /* the new value */
    int64_t old = __atomic_load_n(&a->v, __ATOMIC_RELAXED), r;
    do {
        if (__builtin_add_overflow(old, d, &r)) nls_panic(line, "integer overflow in Atomic.add");
    } while (!__atomic_compare_exchange_n(&a->v, &old, r, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    return r;
}
static inline bool nls_atomic_cas(nls_atomic *a, int64_t expect, int64_t v) {
    return __atomic_compare_exchange_n(&a->v, &expect, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

