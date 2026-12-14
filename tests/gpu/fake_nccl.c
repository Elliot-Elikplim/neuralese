/* A stand-in for NCCL (libnccl.so.2), for testing the GPU path of std.dist on a machine without GPUs: tests/dist
   builds it as libnccl.so.2 next to the fake driver (fake_cuda.c), whose device memory is host memory, so this
   library can read and write "device" buffers directly. Ranks are processes on this machine that meet in a shared
   memory file named by the id ncclGetUniqueId makes.
   Implemented: ncclGetVersion, ncclGetUniqueId, ncclCommInitRank, ncclCommDestroy, ncclGroupStart and ncclGroupEnd
   around ncclSend and ncclRecv, and ncclAllReduce (sum, max, min on int32, int64, float16, float32, float64,
   bfloat16, combined in rank order, the half types in float). FAKE_NCCL_LOG=1 prints each call to stderr. Not a
   model of NCCL's speed or its asynchrony: every call completes before it returns, after the work already sent to
   its stream is done (the fake driver's cuStreamSynchronize). So a call while a graph records fails with
   ncclUnhandledCudaError (1): NCCL inside a graph is not modelled here. */
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define SLOT ((size_t)64 << 20)          /* bytes each rank can send in one call */
#define MAXR 64

typedef struct { char internal[128]; } ncclUniqueId;
typedef struct {
    int64_t count, gen, joined;
} hdr;
typedef struct {
    int rank, world;
    hdr *h;
    unsigned char *base;
} comm_t;
typedef struct { int send, peer; void *buf; size_t bytes; } op_t;

static int in_group, nops;
static op_t ops[2 * MAXR + 8];
static comm_t *group_comm;

static void lg(const char *fmt, int a, long long b, int c) {
    if (getenv("FAKE_NCCL_LOG")) { fprintf(stderr, fmt, a, b, c); fputc('\n', stderr); }
}

static void barrier(comm_t *c) {
    int64_t gen = __atomic_load_n(&c->h->gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&c->h->count, 1, __ATOMIC_ACQ_REL) == c->world) {
        __atomic_store_n(&c->h->count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&c->h->gen, gen + 1, __ATOMIC_RELEASE);
        return;
    }
    while (__atomic_load_n(&c->h->gen, __ATOMIC_ACQUIRE) == gen) sched_yield();
}
static unsigned char *slot(comm_t *c, int r) { return c->base + 4096 + (size_t)r * SLOT; }

int ncclGetVersion(int *v) { *v = 22105; return 0; }
const char *ncclGetErrorString(int r) { return r == 5 ? "invalid usage (fake NCCL)" : "unhandled error (fake NCCL)"; }

int ncclGetUniqueId(ncclUniqueId *id) {
    memset(id, 0, sizeof *id);
    snprintf(id->internal, sizeof id->internal, "/dev/shm/fake-nccl-%d-%ld", (int)getpid(), (long)random());
    lg("nccl id%d%lld%d", 0, 0, 0);
    return 0;
}

int ncclCommInitRank(void **comm, int world, ncclUniqueId id, int rank) {
    if (world < 1 || world > MAXR || rank < 0 || rank >= world) return 5;
    int fd = open(id.internal, O_RDWR | O_CREAT, 0600);
    if (fd < 0) return 2;
    size_t size = 4096 + (size_t)world * SLOT;
    if (ftruncate(fd, (off_t)size) != 0) { close(fd); return 2; }
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 2;
    comm_t *c = calloc(1, sizeof *c);
    c->rank = rank; c->world = world; c->h = (hdr *)p; c->base = (unsigned char *)p;
    __atomic_add_fetch(&c->h->joined, 1, __ATOMIC_ACQ_REL);
    while (__atomic_load_n(&c->h->joined, __ATOMIC_ACQUIRE) < world) sched_yield();
    barrier(c);
    if (rank == 0) unlink(id.internal);                   /* every rank has it mapped now */
    *comm = c;
    lg("nccl init rank %d of %lld%d", rank, world, 0);
    return 0;
}

int ncclCommDestroy(void *comm) { (void)comm; return 0; }

int ncclGroupStart(void) { in_group++; return 0; }

/* Finish the work sent to stream before acting on it, as NCCL's kernels would wait for it. */
static int after(void *stream) {
    static int (*sync)(void *);
    static int tried;
    if (!tried) {
        tried = 1;
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (lib) *(void **)&sync = dlsym(lib, "cuStreamSynchronize");
    }
    if (stream && getenv("FAKE_NCCL_LOG")) fprintf(stderr, "nccl on stream %d\n", *(int *)stream);   /* fake_cuda.c's number */
    return sync && sync(stream) ? 1 : 0;
}

static int queue(int send, const void *buf, size_t count, int dtype, int peer, void *comm) {
    if (!in_group || dtype != 1) return 5;              /* std.dist sends bytes, always inside a group */
    comm_t *c = comm;
    if (group_comm && group_comm != c) return 5;
    group_comm = c;
    if (peer < 0 || peer >= c->world || count * (size_t)c->world > SLOT) return 5;
    ops[nops++] = (op_t){send, peer, (void *)buf, count};
    return 0;
}
int ncclSend(const void *buf, size_t count, int dtype, int peer, void *comm, void *stream) {
    if (after(stream)) return 1;
    return queue(1, buf, count, dtype, peer, comm);
}
int ncclRecv(void *buf, size_t count, int dtype, int peer, void *comm, void *stream) {
    if (after(stream)) return 1;
    return queue(0, buf, count, dtype, peer, comm);
}

int ncclGroupEnd(void) {
    if (in_group <= 0) return 5;
    if (--in_group > 0 || !group_comm) return 0;
    comm_t *c = group_comm;
    size_t piece = SLOT / (size_t)c->world;
    long long sent = 0;
    for (int i = 0; i < nops; i++) {                      /* what goes to peer p waits in my slot's piece p */
        if (!ops[i].send) continue;
        unsigned char *dst = slot(c, c->rank) + (size_t)ops[i].peer * piece;
        uint64_t n = ops[i].bytes;
        memcpy(dst, &n, 8);
        memcpy(dst + 8, ops[i].buf, ops[i].bytes);
        sent += (long long)n;
    }
    barrier(c);
    int bad = 0;
    for (int i = 0; i < nops; i++) {
        if (ops[i].send) continue;
        unsigned char *src = slot(c, ops[i].peer) + (size_t)c->rank * piece;
        uint64_t n;
        memcpy(&n, src, 8);
        if (n != ops[i].bytes) bad = 1;
        else memcpy(ops[i].buf, src + 8, ops[i].bytes);
    }
    barrier(c);
    lg("nccl send/recv rank %d bytes %lld ops %d", c->rank, sent, nops);
    nops = 0;
    group_comm = NULL;
    return bad ? 5 : 0;
}

static float from_bits(int dtype, uint16_t b) {
    if (dtype == 9) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}
static uint16_t to_bits(int dtype, float f) {
    if (dtype == 9) {
        uint32_t u;
        memcpy(&u, &f, 4);
        if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);
        u += 0x7fff + ((u >> 16) & 1);                       /* round to nearest, ties to even */
        return (uint16_t)(u >> 16);
    }
    _Float16 h = (_Float16)f;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
static double pick(int op, double a, double b) {
    if (op == 0) return a + b;
    if (a != a || b != b) return a != a ? a : b;
    return op == 2 ? (a > b ? a : b) : (a < b ? a : b);
}

int ncclAllReduce(const void *send, void *recv, size_t count, int dtype, int op, void *comm, void *stream) {
    if (after(stream)) return 1;
    comm_t *c = comm;
    static const int size[] = {1, 1, 4, 4, 8, 8, 2, 4, 8, 2};
    if (dtype < 0 || dtype > 9 || (op != 0 && op != 2 && op != 3) || count * (size_t)size[dtype] > SLOT) return 5;
    size_t bytes = count * (size_t)size[dtype];
    memcpy(slot(c, c->rank), send, bytes);
    barrier(c);
    for (size_t i = 0; i < count; i++) {
        switch (dtype) {
        case 2: { int64_t a = ((int32_t *)slot(c, 0))[i];
                  for (int r = 1; r < c->world; r++) { int64_t b = ((int32_t *)slot(c, r))[i]; a = op == 0 ? (int32_t)(uint32_t)(a + b) : op == 2 ? (a > b ? a : b) : (a < b ? a : b); }
                  ((int32_t *)recv)[i] = (int32_t)a; break; }
        case 4: { int64_t a = ((int64_t *)slot(c, 0))[i];
                  for (int r = 1; r < c->world; r++) { int64_t b = ((int64_t *)slot(c, r))[i]; a = op == 0 ? (int64_t)((uint64_t)a + (uint64_t)b) : op == 2 ? (a > b ? a : b) : (a < b ? a : b); }
                  ((int64_t *)recv)[i] = a; break; }
        case 7: { float a = ((float *)slot(c, 0))[i];
                  for (int r = 1; r < c->world; r++) a = (float)pick(op, a, ((float *)slot(c, r))[i]);
                  ((float *)recv)[i] = a; break; }
        case 8: { double a = ((double *)slot(c, 0))[i];
                  for (int r = 1; r < c->world; r++) a = pick(op, a, ((double *)slot(c, r))[i]);
                  ((double *)recv)[i] = a; break; }
        case 6: case 9: { float a = from_bits(dtype, ((uint16_t *)slot(c, 0))[i]);
                  for (int r = 1; r < c->world; r++) a = (float)pick(op, a, from_bits(dtype, ((uint16_t *)slot(c, r))[i]));
                  ((uint16_t *)recv)[i] = to_bits(dtype, a); break; }
        default: return 5;
        }
    }
    barrier(c);
    lg("nccl allreduce rank %d count %lld op %d", c->rank, (long long)count, op);
    return 0;
}
