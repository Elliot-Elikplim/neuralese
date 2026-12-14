/* Stress test for the small-object allocator under threads (built by test_alloc_threads.py with -DNLS_THREADS).
   Producers allocate strings and hand them to consumers through a locked queue; consumers check and free them, so
   nearly every free is a remote free into another thread's heap. Prints: blocks passed, heaps made, chunks before and
   after the long run (memory has to flow back to the producers, not pile up in the consumers). */
#define NLS_THREADS 1
static long chunks;                         /* 64 KB chunks taken from malloc */
#define NLS_ON_CHUNK() __atomic_fetch_add(&chunks, 1, __ATOMIC_RELAXED)
static const char *nls_files[] = {"t"};
#include "nls_core.h"
#include <pthread.h>

#define QCAP 4096
static void *q[QCAP];
static long qh, qn, done_producers;
static pthread_mutex_t qm = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t qcv = PTHREAD_COND_INITIALIZER, qspace = PTHREAD_COND_INITIALIZER;
static long passed, bad;
static long rounds_per_producer;

static void put(void *p) {
    pthread_mutex_lock(&qm);
    while (qn == QCAP) pthread_cond_wait(&qspace, &qm);
    q[(qh + qn++) % QCAP] = p;
    pthread_cond_signal(&qcv);
    pthread_mutex_unlock(&qm);
}
static void *take(int nprod) {
    pthread_mutex_lock(&qm);
    while (qn == 0 && done_producers < nprod) pthread_cond_wait(&qcv, &qm);
    void *p = NULL;
    if (qn) { p = q[qh]; qh = (qh + 1) % QCAP; qn--; pthread_cond_signal(&qspace); }
    pthread_mutex_unlock(&qm);
    return p;
}
static int nprod_g;
static void *producer(void *arg) {
    long id = (long)arg;
    nls_heap_enter();
    for (long i = 0; i < rounds_per_producer; i++) {
        char buf[64];
        int n = snprintf(buf, sizeof buf, "p%ld-%ld-%s", id, i, i % 3 ? "x" : "a longer string to use another class");
        put(nls_str_make(buf, n));
        /* some local churn as well */
        nls_str *t = nls_str_make(buf, n);
        nls_str_release(t);
    }
    nls_heap_leave();
    pthread_mutex_lock(&qm);
    done_producers++;
    pthread_cond_broadcast(&qcv);
    pthread_mutex_unlock(&qm);
    return NULL;
}
static void *consumer(void *arg) {
    (void)arg;
    nls_heap_enter();
    long mine = 0, wrong = 0;
    nls_str *s;
    while ((s = (nls_str *)take(nprod_g))) {
        if (s->len < 4 || s->data[0] != 'p' || s->rc != 1) wrong++;
        nls_str_release(s);
        mine++;
    }
    nls_heap_leave();
    __atomic_fetch_add(&passed, mine, __ATOMIC_RELAXED);
    __atomic_fetch_add(&bad, wrong, __ATOMIC_RELAXED);
    return NULL;
}
static long run(int nprod, int ncons, long rounds) {
    pthread_t t[64];
    nprod_g = nprod; done_producers = 0; rounds_per_producer = rounds;
    for (int i = 0; i < nprod; i++) pthread_create(&t[i], NULL, producer, (void *)(long)i);
    for (int i = 0; i < ncons; i++) pthread_create(&t[nprod + i], NULL, consumer, NULL);
    for (int i = 0; i < nprod + ncons; i++) pthread_join(t[i], NULL);
    return passed;
}
int main(int argc, char **argv) {
    int nprod = atoi(argv[1]), ncons = atoi(argv[2]);
    long rounds = atol(argv[3]);
    run(nprod, ncons, rounds);
    long c1 = __atomic_load_n(&chunks, __ATOMIC_RELAXED);
    for (int r = 0; r < 9; r++) run(nprod, ncons, rounds);
    long c2 = __atomic_load_n(&chunks, __ATOMIC_RELAXED);
    printf("%ld %ld %llu %ld %ld\n", passed, bad, (unsigned long long)nls_heaps_made, c1, c2);
    return 0;
}
