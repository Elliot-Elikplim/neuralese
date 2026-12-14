/* -- collectives across processes (docs/decisions/0013-collectives.md) ------------------------------------------
   Pasted into a program that imports std.dist, after nls_tensor.h and, when the program uses a GPU, after nls_gpu.h.

   A group is the processes of one run, started together by `neuralese launch` (or by hand with the same variables):
   NLS_RANK (0 to NLS_WORLD - 1), NLS_WORLD, NLS_LOCAL_RANK (the rank on this machine, which picks its GPU) and
   NLS_DIST_ID (a name for the run). Without NLS_WORLD a program is a group of one, and every collective is a copy.

   On one machine the ranks meet in shared memory: a control block (/dev/shm/nls-dist-ID) with the barrier and what
   each rank is doing, and one data block per rank (/dev/shm/nls-dist-ID-RANK) that grows to the largest piece it has
   sent. With NLS_DIST_ADDR (rank 0's host:port) the ranks meet over TCP instead, on one machine or several: rank 0
   listens, every rank greets it, and the ranks then open one connection to each other rank; the checks, the barrier
   and the data go over those connections, and nothing is written to /dev/shm.

   CPU tensors go through a transport (NLS_DIST_TRANSPORT: shm, or tcp or a plugin with NLS_DIST_ADDR). GPU tensors go GPU to GPU
   on one machine (p2p), through the CPU transport (staged), or to the device's own library behind nls_gpu.h (nccl);
   NLS_DIST_GPU picks one, and this file only knows the names nls_gpu_*. Large messages move in pieces of
   NLS_DIST_CHUNK bytes.

   Every collective checks first that all ranks called the same one with the same shape and element type, and stops
   the program with both calls named when they did not: without the check, a mismatch would hang or mix up data. A
   rank that ends while others wait for it, and a wait longer than NLS_DIST_TIMEOUT seconds (default 600), stop the
   waiting ranks with the reason.

   Results are new tensors on the device of the input. On the CPU, all_reduce combines the ranks' values in rank order
   (rank 0's value with rank 1's, that with rank 2's...), so every rank gets the same bits, run after run. */
#define NLS_DIST_RUNTIME 1
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define NLS_DIST_MAX 1024                         /* ranks in one group on one machine */
enum { NLS_DIST_A2A = 1, NLS_DIST_AR = 2, NLS_DIST_BAR = 3, NLS_DIST_SHARE = 4, NLS_DIST_GATHER = 5, NLS_DIST_PICK = 6 };
enum { NLS_DIST_SUM = 0, NLS_DIST_MAXOP = 1, NLS_DIST_MINOP = 2 };
static const char *const nls_dist_opname[] = {"", "all_to_all", "all_reduce", "barrier", "the GPU library's start", "all_gather_str",
                                              "choosing the GPU transport"};
static const char *const nls_dist_redname[] = {"sum", "max", "min"};

/* What one rank is doing, written before it enters a collective and compared by every rank. */
typedef struct {
    int64_t seq, op, red, dtype, dev, ndim, shape[NLS_TMAX];
} nls_dist_call;

/* The control block, all zero when created. */
typedef struct {
    int64_t world, joined, left;          /* left: ranks that have ended (the last one removes the files) */
    int64_t bar_count, bar_gen;
    int64_t pid[NLS_DIST_MAX];
    int64_t ended[NLS_DIST_MAX];           /* 1 when a rank ends, 2 when std.dist stopped it; set before its parent reaps it */
    int64_t cap[NLS_DIST_MAX];             /* each rank's data block size */
    nls_dist_call call[2][NLS_DIST_MAX];    /* by collective number: odd and even, as a fast rank may write the next
                                              while a slow one still reads this one */
    int64_t share_len;
    unsigned char share[512];              /* rank 0's bytes for nls_dist_share (the GPU library's id) */
    int64_t gpu_can[NLS_DIST_MAX];          /* choosing the GPU transport: 1 + what each rank can use */
    int64_t gpu_gen[NLS_DIST_MAX];          /* p2p: how often each rank's shared GPU buffer has been replaced */
    unsigned char gpu_handle[NLS_DIST_MAX][64];   /* p2p: the handle that opens it */
    int64_t chunk;                          /* NLS_DIST_CHUNK, the same for every rank */
} nls_dist_ctl;

static struct {
    int tried, on, rank, world, local, stopping;
    size_t chunk;                          /* the most bytes a transfer moves at once (see the transports) */
    int net;                               /* over TCP (NLS_DIST_ADDR) rather than this machine's shared memory */
    int fd[NLS_DIST_MAX];                  /* over TCP: the connection to each rank */
    char id[96], err[320];
    double timeout;
    int64_t seq;
    nls_dist_ctl *ctl;
    unsigned char *data[NLS_DIST_MAX];     /* each rank's data block, mapped here; data[rank] is this rank's own */
    size_t mapped[NLS_DIST_MAX];
} nls_dist;

static void nls_dist_stop(const char *fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
static void nls_dist_stop(const char *fmt, ...) {
    char msg[640];
    va_list ap;
    va_start(ap, fmt);
    int n = snprintf(msg, sizeof msg, "rank %d of %d: ", nls_dist.rank, nls_dist.world);
    vsnprintf(msg + n, sizeof msg - (size_t)n, fmt, ap);
    va_end(ap);
    nls_dist.stopping = 1;
    nls_run_at_exit();
    fflush(stdout);
    fprintf(stderr, "panic: %s\n", msg);
    fflush(stderr);
    _Exit(101);
}

static double nls_dist_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void nls_dist_path(char *out, size_t n, int rank) {
    if (rank < 0) snprintf(out, n, "/dev/shm/nls-dist-%s", nls_dist.id);
    else snprintf(out, n, "/dev/shm/nls-dist-%s-%d", nls_dist.id, rank);
}

/* Map a shared file of at least `bytes`, growing it when told to (only its owner grows a data block). NULL with
   nls_dist.err set when it cannot. */
static void *nls_dist_map(const char *path, size_t bytes, int grow) {
    int fd = open(path, O_RDWR | (grow ? O_CREAT : 0), 0600);
    if (fd < 0) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "cannot open %s: %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (grow && (size_t)st.st_size < bytes && ftruncate(fd, (off_t)bytes) != 0)) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "cannot size %s to %zu bytes: %s", path, bytes, strerror(errno));
        close(fd);
        return NULL;
    }
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "cannot map %s: %s", path, strerror(errno));
        return NULL;
    }
    return p;
}

/* Whether rank r's process is still there. */
static int nls_dist_alive(int r) {
    if (__atomic_load_n(&nls_dist.ctl->ended[r], __ATOMIC_ACQUIRE)) return 0;
    int64_t pid = __atomic_load_n(&nls_dist.ctl->pid[r], __ATOMIC_ACQUIRE);
    if (pid <= 0) return 1;                        /* not joined yet: the timeout covers it */
    return !(kill((pid_t)pid, 0) != 0 && errno == ESRCH);
}

/* Waiting: spin a little, then yield, then sleep. nls_dist_pause says when 50 ms have passed since the last look;
   the caller then reads what it waits for once more and, if it still has to wait, calls nls_dist_look, which stops
   the program when a rank has ended or the wait is past the timeout. (A rank that has just let the others go may end
   at once, so a rank that has ended is only a problem while the wait goes on.) */
typedef struct { long spins; double start, next; } nls_dist_waiter;
static int nls_dist_pause(nls_dist_waiter *w) {
    w->spins++;
    if (w->spins < 64) return 0;
    if (w->spins < 2048) { sched_yield(); return 0; }
    struct timespec ts = {0, 20000};
    nanosleep(&ts, NULL);
    double now = nls_dist_now();
    if (w->start == 0) { w->start = now; w->next = now + 0.05; return 0; }
    if (now < w->next) return 0;
    w->next = now + 0.05;
    return 1;
}
static void nls_dist_look(nls_dist_waiter *w, const char *what) {
    /* Name the rank that ended first: one that std.dist stopped (ended 2) only ended because another one had. */
    int dead = -1;
    for (int r = 0; r < nls_dist.world; r++) {
        if (r == nls_dist.rank || nls_dist_alive(r)) continue;
        if (__atomic_load_n(&nls_dist.ctl->ended[r], __ATOMIC_ACQUIRE) != 2) { dead = r; break; }
        if (dead < 0) dead = r;
    }
    if (dead >= 0) nls_dist_stop("rank %d ended while this rank waited for it in %s", dead, what);
    if (nls_dist_now() - w->start > nls_dist.timeout)
        nls_dist_stop("waited %g s for the other ranks in %s (NLS_DIST_TIMEOUT); a rank may be stuck or may have "
                      "skipped this call", nls_dist.timeout, what);
}
#define NLS_DIST_WAIT(cond, what)                                                         \
    do {                                                                                  \
        nls_dist_waiter w_ = {0, 0, 0};                                                   \
        while (!(cond))                                                                   \
            if (nls_dist_pause(&w_) && !(cond)) nls_dist_look(&w_, (what));               \
    } while (0)

/* Every rank reaches this point before any leaves it. */
static void nls_dist_net_barrier(const char *what);
static void nls_dist_net_close(void);
static void nls_dist_barrier_in(const char *what) {
    if (nls_dist.net) { nls_dist_net_barrier(what); return; }
    nls_dist_ctl *c = nls_dist.ctl;
    int64_t gen = __atomic_load_n(&c->bar_gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&c->bar_count, 1, __ATOMIC_ACQ_REL) == nls_dist.world) {
        __atomic_store_n(&c->bar_count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&c->bar_gen, gen + 1, __ATOMIC_RELEASE);
        return;
    }
    NLS_DIST_WAIT(__atomic_load_n(&c->bar_gen, __ATOMIC_ACQUIRE) != gen, what);
}

static void nls_dist_at_exit(void) {
    if (!nls_dist.on || nls_dist.world < 2) return;
    if (nls_dist.net) { nls_dist_net_close(); return; }  /* the others see the connections close */
    __atomic_store_n(&nls_dist.ctl->ended[nls_dist.rank], nls_dist.stopping ? 2 : 1, __ATOMIC_RELEASE);
    char path[200];
    /* A rank that std.dist stopped keeps its data file: the others may still be about to map it in the call that
       went wrong, and should find their own error there rather than a missing file. The last rank to leave removes
       every file (the launcher removes what ranks it killed leave). */
    if (!nls_dist.stopping) {
        nls_dist_path(path, sizeof path, nls_dist.rank);
        unlink(path);                              /* peers that mapped it keep their mapping */
    }
    if (__atomic_add_fetch(&nls_dist.ctl->left, 1, __ATOMIC_ACQ_REL) == nls_dist.world) {
        for (int r = 0; r < nls_dist.world; r++) { nls_dist_path(path, sizeof path, r); unlink(path); }
        nls_dist_path(path, sizeof path, -1);
        unlink(path);
    }
}
static void (*nls_dist_prev_exit)(void);
static void nls_dist_exit_hook(void) {
    nls_dist_at_exit();
    if (nls_dist_prev_exit) nls_dist_prev_exit();
}

static int nls_dist_env_int(const char *name, int dflt, int *out) {
    const char *v = getenv(name);
    if (!v || !*v) { *out = dflt; return 1; }
    char *end;
    long x = strtol(v, &end, 10);
    if (*end || x < 0 || x > 1 << 30) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "%s is %s, not a whole number", name, v);
        return 0;
    }
    *out = (int)x;
    return 1;
}

/* -- the group over TCP ----------------------------------------------------------------------------------------------
   With NLS_DIST_ADDR (rank 0's host:port), the ranks may be on different machines and the group talks over TCP: rank 0
   listens there, every other rank connects to it and says who it is, rank 0 checks that they agree (NLS_WORLD,
   NLS_DIST_CHUNK, NLS_DIST_ID) and tells each rank where the others listen, and every pair of ranks then has its own
   connection. The checks, barriers and collectives that use the control block on one machine go over these
   connections instead: rank 0 gathers what each rank is about to do and sends every rank the whole list, so each
   rank compares the calls as on one machine. A rank whose connection closes while another waits for it is reported
   the same way as a rank that ended on one machine. */
#define NLS_DIST_MAGIC 0x4e4c5344u                 /* "NLSD" */
typedef struct {
    uint32_t magic, rank, world, port;
    uint64_t chunk;
    char id[72];
    struct sockaddr_storage at;                     /* where this rank listens (its port in `port`) */
} nls_dist_hello;
typedef struct {
    int32_t ok;
    char why[284];
} nls_dist_welcome;

static void nls_dist_net_close(void) {
    for (int r = 0; r < nls_dist.world; r++)
        if (nls_dist.fd[r] > 0) { close(nls_dist.fd[r]); nls_dist.fd[r] = -1; }
}

/* Blocking sends and receives of whole buffers, for joining (the timeout covers the whole join). 0 on failure, with
   nls_dist.err set. */
static int nls_dist_net_wait(int fd, short ev, double until, const char *what) {
    for (;;) {
        double left = until - nls_dist_now();
        if (left <= 0) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "waited %g s %s (NLS_DIST_TIMEOUT)", nls_dist.timeout, what);
            return 0;
        }
        struct pollfd p = {fd, ev, 0};
        int k = poll(&p, 1, left > 1 ? 1000 : (int)(left * 1000) + 1);
        if (k > 0) return 1;
        if (k < 0 && errno != EINTR) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "%s: %s", what, strerror(errno));
            return 0;
        }
    }
}
static int nls_dist_net_xfer(int fd, void *buf, size_t n, int out, double until, const char *what) {
    unsigned char *p = (unsigned char *)buf;
    while (n) {
        if (!nls_dist_net_wait(fd, out ? POLLOUT : POLLIN, until, what)) return 0;
        ssize_t k = out ? send(fd, p, n, MSG_NOSIGNAL) : recv(fd, p, n, 0);
        if (k < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (k <= 0) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "%s: %s", what, k == 0 ? "the other side closed the connection"
                                                                           : strerror(errno));
            return 0;
        }
        p += k;
        n -= (size_t)k;
    }
    return 1;
}

static void nls_dist_net_tune(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
}

/* A listening socket on `host`:`port` (any address when host is NULL, a free port when port is 0). -1 on failure. */
static int nls_dist_net_listen(const char *host, const char *port, int family, int backlog) {
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = family;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    int e = getaddrinfo(host, port, &hints, &ai);
    if (e) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "cannot listen on %s:%s: %s", host ? host : "*", port,
                 gai_strerror(e));
        return -1;
    }
    int fd = socket(ai->ai_family, SOCK_STREAM, 0), one = 1;
    if (fd >= 0) setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (fd < 0 || bind(fd, ai->ai_addr, ai->ai_addrlen) != 0 || listen(fd, backlog) != 0) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "cannot listen on %s:%s: %s", host ? host : "*", port,
                 strerror(errno));
        if (fd >= 0) close(fd);
        freeaddrinfo(ai);
        return -1;
    }
    freeaddrinfo(ai);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
    return fd;
}

/* Connect to `sa`, trying again until `until` while nobody listens there yet. -1 on failure. */
static int nls_dist_net_connect(const struct sockaddr *sa, socklen_t len, double until, const char *what) {
    for (;;) {
        int fd = socket(sa->sa_family, SOCK_STREAM, 0);
        if (fd < 0) break;
        if (connect(fd, sa, len) == 0) return fd;
        int e = errno;
        close(fd);
        if (e != ECONNREFUSED && e != ENETUNREACH && e != EHOSTUNREACH && e != ETIMEDOUT && e != EINTR) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "cannot connect to %s: %s", what, strerror(e));
            return -1;
        }
        if (nls_dist_now() > until) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "nothing answered at %s for %g s (NLS_DIST_TIMEOUT): %s",
                     what, nls_dist.timeout, strerror(e));
            return -1;
        }
        struct timespec ts = {0, 50000000};
        nanosleep(&ts, NULL);
    }
    snprintf(nls_dist.err, sizeof nls_dist.err, "cannot connect to %s: %s", what, strerror(errno));
    return -1;
}
static int nls_dist_net_accept(int lfd, double until, const char *what) {
    for (;;) {
        if (!nls_dist_net_wait(lfd, POLLIN, until, what)) return -1;
        int fd = accept(lfd, NULL, NULL);
        if (fd >= 0) {
            fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
            return fd;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR && errno != ECONNABORTED) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "%s: %s", what, strerror(errno));
            return -1;
        }
    }
}

static int nls_dist_net_join(const char *addr) {
    int n = nls_dist.world, me = nls_dist.rank;
    double until = nls_dist_now() + nls_dist.timeout;
    for (int r = 0; r < n; r++) nls_dist.fd[r] = -1;
    /* host:port, or [v6 host]:port */
    char host[256], port[16];
    const char *colon = strrchr(addr, ':');
    size_t hl = colon ? (size_t)(colon - addr) : 0;
    if (!colon || !colon[1] || hl == 0 || hl >= sizeof host || strlen(colon + 1) >= sizeof port) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "NLS_DIST_ADDR is %s; it is rank 0's host:port, such as "
                 "10.0.0.1:29500", addr);
        return 0;
    }
    memcpy(host, addr, hl);
    host[hl] = 0;
    if (host[0] == '[' && host[hl - 1] == ']') { memmove(host, host + 1, hl - 2); host[hl - 2] = 0; }
    snprintf(port, sizeof port, "%s", colon + 1);
    const char *id = getenv("NLS_DIST_ID");
    nls_dist_hello *all = (nls_dist_hello *)calloc((size_t)n, sizeof(nls_dist_hello));
    if (!all) { snprintf(nls_dist.err, sizeof nls_dist.err, "out of memory joining the group"); return 0; }
    nls_dist_welcome w;
    memset(&w, 0, sizeof w);
    int ok = 0;
    if (me == 0) {
        int lfd = nls_dist_net_listen(host, port, AF_UNSPEC, n);
        if (lfd < 0) goto done;
        all[0].magic = NLS_DIST_MAGIC;
        w.ok = 1;
        int turned[NLS_DIST_MAX], nturned = 0;      /* connections whose greeting cannot be taken: told why, closed */
        for (int got = 1; got < n;) {
            int fd = nls_dist_net_accept(lfd, until, "for the other ranks to join");
            if (fd < 0) break;
            nls_dist_hello h;
            if (!nls_dist_net_xfer(fd, &h, sizeof h, 0, until, "reading a rank's greeting")) { close(fd); break; }
            h.id[sizeof h.id - 1] = 0;
            if (h.magic != NLS_DIST_MAGIC) { close(fd); continue; }     /* not one of ours */
            got++;
            int r = (int)h.rank;
            char why[sizeof w.why] = "";
            if (h.world != (uint32_t)n)
                snprintf(why, sizeof why, "rank %d was started with NLS_WORLD %u, rank 0 with %d", r, h.world, n);
            else if (r <= 0 || r >= n || nls_dist.fd[r] >= 0)
                snprintf(why, sizeof why, "two processes were started as rank %d", r);
            else if (h.chunk != nls_dist.chunk)
                snprintf(why, sizeof why, "rank %d was started with NLS_DIST_CHUNK %llu, rank 0 with %zu; every rank "
                         "must use the same", r, (unsigned long long)h.chunk, nls_dist.chunk);
            else if (strcmp(h.id, id ? id : "") != 0)
                snprintf(why, sizeof why, "rank %d was started with NLS_DIST_ID %s, rank 0 with %s", r, h.id,
                         id ? id : "");
            if (why[0] && w.ok) { w.ok = 0; memcpy(w.why, why, sizeof w.why); }
            if (!why[0]) { nls_dist.fd[r] = fd; all[r] = h; }
            else turned[nturned++] = fd;
        }
        close(lfd);
        if (nls_dist.err[0]) {                      /* a rank never came: the others hear it as a closed connection */
            for (int i = 0; i < nturned; i++) close(turned[i]);
            goto done;
        }
        for (int r = 1; r < n; r++) {
            if (nls_dist.fd[r] < 0) continue;
            if (!nls_dist_net_xfer(nls_dist.fd[r], &w, sizeof w, 1, until, "welcoming a rank") ||
                (w.ok && !nls_dist_net_xfer(nls_dist.fd[r], all, (size_t)n * sizeof *all, 1, until,
                                            "sending where the ranks listen")))
                break;
        }
        for (int i = 0; i < nturned; i++) {
            nls_dist_net_xfer(turned[i], &w, sizeof w, 1, until, "turning a rank away");
            close(turned[i]);
        }
        if (nls_dist.err[0]) goto done;
        if (!w.ok) { snprintf(nls_dist.err, sizeof nls_dist.err, "%s", w.why); goto done; }
    } else {
        struct addrinfo hints, *ai = NULL;
        memset(&hints, 0, sizeof hints);
        hints.ai_socktype = SOCK_STREAM;
        int e = getaddrinfo(host, port, &hints, &ai);
        if (e) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "cannot find NLS_DIST_ADDR %s: %s", addr, gai_strerror(e));
            goto done;
        }
        char what[300];
        snprintf(what, sizeof what, "rank 0 at %s", addr);
        int fd0 = nls_dist_net_connect(ai->ai_addr, ai->ai_addrlen, until, what);
        int family = ai->ai_family;
        freeaddrinfo(ai);
        if (fd0 < 0) goto done;
        nls_dist.fd[0] = fd0;
        /* Listen where rank 0 sees this machine: the address of this end of the connection, on a free port. */
        nls_dist_hello h;
        memset(&h, 0, sizeof h);
        socklen_t sl = sizeof h.at;
        getsockname(fd0, (struct sockaddr *)&h.at, &sl);
        char me_host[INET6_ADDRSTRLEN];
        void *ip = family == AF_INET6 ? (void *)&((struct sockaddr_in6 *)&h.at)->sin6_addr
                                      : (void *)&((struct sockaddr_in *)&h.at)->sin_addr;
        inet_ntop(family, ip, me_host, sizeof me_host);
        int lfd = nls_dist_net_listen(me_host, "0", family, n);
        if (lfd < 0) goto done;
        sl = sizeof h.at;
        getsockname(lfd, (struct sockaddr *)&h.at, &sl);
        h.magic = NLS_DIST_MAGIC; h.rank = (uint32_t)me; h.world = (uint32_t)n; h.chunk = nls_dist.chunk;
        snprintf(h.id, sizeof h.id, "%s", id ? id : "");
        if (!nls_dist_net_xfer(fd0, &h, sizeof h, 1, until, "greeting rank 0") ||
            !nls_dist_net_xfer(fd0, &w, sizeof w, 0, until, "waiting for rank 0 to welcome this rank")) {
            close(lfd);
            goto done;
        }
        w.why[sizeof w.why - 1] = 0;
        if (!w.ok) { snprintf(nls_dist.err, sizeof nls_dist.err, "%s", w.why); close(lfd); goto done; }
        if (!nls_dist_net_xfer(fd0, all, (size_t)n * sizeof *all, 0, until, "reading where the ranks listen")) {
            close(lfd);
            goto done;
        }
        /* Every pair gets one connection: this rank connects to ranks 1 to me - 1 and takes the rest's. */
        for (int r = 1; r < me; r++) {
            snprintf(what, sizeof what, "rank %d", r);
            socklen_t al = all[r].at.ss_family == AF_INET6 ? sizeof(struct sockaddr_in6) : sizeof(struct sockaddr_in);
            int fd = nls_dist_net_connect((struct sockaddr *)&all[r].at, al, until, what);
            uint32_t who = (uint32_t)me;
            if (fd < 0 || !nls_dist_net_xfer(fd, &who, 4, 1, until, what)) { if (fd >= 0) close(fd); close(lfd); goto done; }
            nls_dist.fd[r] = fd;
        }
        for (int k = me + 1; k < n; k++) {
            int fd = nls_dist_net_accept(lfd, until, "for the other ranks to connect");
            uint32_t who = 0;
            if (fd < 0 || !nls_dist_net_xfer(fd, &who, 4, 0, until, "reading which rank connected") ||
                who <= (uint32_t)me || who >= (uint32_t)n || nls_dist.fd[who] >= 0) {
                if (fd >= 0) close(fd);
                if (!nls_dist.err[0]) snprintf(nls_dist.err, sizeof nls_dist.err, "a connection said it was rank %u", who);
                close(lfd);
                goto done;
            }
            nls_dist.fd[who] = fd;
        }
        close(lfd);
    }
    for (int r = 0; r < n; r++) if (r != me) nls_dist_net_tune(nls_dist.fd[r]);
    ok = 1;
done:
    free(all);
    if (!ok) nls_dist_net_close();
    return ok;
}

/* Sends and receives that run together, each to or from one rank, until all are done. A closed connection or a wait
   past the timeout stops the program, saying what it waited in. */
typedef struct { int peer; unsigned char *p; size_t n; } nls_dist_io;
static void nls_dist_net_run(nls_dist_io *io, int nio, int nsend, const char *what) {
    /* io[0 .. nsend) are sends, the rest receives; at most one send and one receive per rank. */
    struct pollfd pf[2 * NLS_DIST_MAX];
    int which[2 * NLS_DIST_MAX];
    double last = nls_dist_now();
    for (;;) {
        int np = 0;
        for (int i = 0; i < nio; i++) {
            if (!io[i].n) continue;
            pf[np].fd = nls_dist.fd[io[i].peer];
            pf[np].events = i < nsend ? POLLOUT : POLLIN;
            pf[np].revents = 0;
            which[np++] = i;
        }
        if (!np) return;
        int k = poll(pf, (nfds_t)np, 50);
        if (k < 0 && errno != EINTR) nls_dist_stop("waiting in %s: %s", what, strerror(errno));
        int moved = 0;
        for (int q = 0; q < np && k > 0; q++) {
            if (!pf[q].revents) continue;
            nls_dist_io *x = &io[which[q]];
            int out = which[q] < nsend;
            ssize_t m = out ? send(pf[q].fd, x->p, x->n, MSG_NOSIGNAL) : recv(pf[q].fd, x->p, x->n, 0);
            if (m < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            if (m <= 0) nls_dist_stop("rank %d ended while this rank waited for it in %s", x->peer, what);
            x->p += m;
            x->n -= (size_t)m;
            moved = 1;
        }
        double now = nls_dist_now();
        if (moved) last = now;
        else if (now - last > nls_dist.timeout)
            nls_dist_stop("waited %g s for the other ranks in %s (NLS_DIST_TIMEOUT); a rank may be stuck or may have "
                          "skipped this call", nls_dist.timeout, what);
    }
}

/* Every rank's n bytes, in rank order, into all (world * n bytes), through rank 0. */
static void nls_dist_net_gather(const void *mine, size_t n, void *all, const char *what) {
    int w = nls_dist.world, me = nls_dist.rank;
    unsigned char *a = (unsigned char *)all;
    memcpy(a + (size_t)me * n, mine, n);
    nls_dist_io io[2 * NLS_DIST_MAX];
    if (me == 0) {
        int k = 0;
        for (int r = 1; r < w; r++) io[k++] = (nls_dist_io){r, a + (size_t)r * n, n};
        nls_dist_net_run(io, k, 0, what);
        k = 0;
        for (int r = 1; r < w; r++) io[k++] = (nls_dist_io){r, a, (size_t)w * n};
        nls_dist_net_run(io, k, k, what);
    } else {
        io[0] = (nls_dist_io){0, (unsigned char *)(uintptr_t)mine, n};
        nls_dist_net_run(io, 1, 1, what);
        io[0] = (nls_dist_io){0, a, (size_t)w * n};
        nls_dist_net_run(io, 1, 0, what);
    }
}
static void nls_dist_net_barrier(const char *what) {
    unsigned char one = 1, all[NLS_DIST_MAX];
    nls_dist_net_gather(&one, 1, all, what);
}
/* Rank 0's n bytes to every rank. */
static void nls_dist_net_bcast(void *buf, size_t n, const char *what) {
    nls_dist_io io[NLS_DIST_MAX];
    int k = 0;
    if (nls_dist.rank == 0) {
        for (int r = 1; r < nls_dist.world; r++) io[k++] = (nls_dist_io){r, (unsigned char *)buf, n};
        nls_dist_net_run(io, k, k, what);
    } else {
        io[0] = (nls_dist_io){0, (unsigned char *)buf, n};
        nls_dist_net_run(io, 1, 0, what);
    }
}


/* Join the group once. 1 when this process is in a group (of one, without NLS_WORLD). */
static int nls_dist_join(void) {
    if (nls_dist.tried) return nls_dist.on;
    nls_dist.tried = 1;
    int world, rank, local;
    if (!nls_dist_env_int("NLS_WORLD", 1, &world) || !nls_dist_env_int("NLS_RANK", 0, &rank) ||
        !nls_dist_env_int("NLS_LOCAL_RANK", rank, &local))
        return 0;
    if (world < 1 || world > NLS_DIST_MAX) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "NLS_WORLD is %d; a group on one machine has 1 to %d ranks",
                 world, NLS_DIST_MAX);
        return 0;
    }
    if (rank >= world) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "NLS_RANK is %d, but NLS_WORLD is %d", rank, world);
        return 0;
    }
    nls_dist.world = world; nls_dist.rank = rank; nls_dist.local = local;
    const char *t = getenv("NLS_DIST_TIMEOUT");
    nls_dist.timeout = t && atof(t) > 0 ? atof(t) : 600;
    int chunk;
    if (!nls_dist_env_int("NLS_DIST_CHUNK", 4 << 20, &chunk)) return 0;
    if (chunk < 256) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "NLS_DIST_CHUNK is %d; it is a number of bytes, at least 256", chunk);
        return 0;
    }
    nls_dist.chunk = (size_t)chunk & ~(size_t)63;     /* whole elements of every type, and aligned for copies */
    if (world == 1) { nls_dist.on = 1; return 1; }
    const char *addr = getenv("NLS_DIST_ADDR");
    if (addr && *addr) {
        if (!nls_dist_net_join(addr)) return 0;
        nls_dist.net = 1;
        nls_dist.on = 1;
        fflush(stdout);
        setvbuf(stdout, NULL, _IOLBF, 0);
        return 1;
    }
    const char *id = getenv("NLS_DIST_ID");
    if (!id || !*id) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "NLS_WORLD is %d but NLS_DIST_ID is not set; start the ranks with "
                 "`neuralese launch`", world);
        return 0;
    }
    for (const char *p = id; *p; p++) {
        if (!((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') || *p == '-' ||
              *p == '_') || p - id > 64) {
            snprintf(nls_dist.err, sizeof nls_dist.err, "NLS_DIST_ID may hold up to 64 letters, digits, - and _");
            return 0;
        }
    }
    snprintf(nls_dist.id, sizeof nls_dist.id, "%s", id);
    char path[200];
    nls_dist_path(path, sizeof path, -1);
    nls_dist.ctl = (nls_dist_ctl *)nls_dist_map(path, sizeof(nls_dist_ctl), 1);
    if (!nls_dist.ctl) return 0;
    nls_dist_ctl *c = nls_dist.ctl;
    int64_t zero = 0;
    if (!__atomic_compare_exchange_n(&c->world, &zero, (int64_t)world, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) &&
        zero != world) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "this rank was started with NLS_WORLD %d, another with %lld",
                 world, (long long)zero);
        return 0;
    }
    if (__atomic_load_n(&c->pid[rank], __ATOMIC_ACQUIRE) != 0) {
        snprintf(nls_dist.err, sizeof nls_dist.err, "two processes were started as rank %d of run %s", rank, id);
        return 0;
    }
    __atomic_store_n(&c->pid[rank], (int64_t)getpid(), __ATOMIC_RELEASE);
    nls_dist.on = 1;
    nls_dist_prev_exit = nls_at_exit;
    nls_at_exit = nls_dist_exit_hook;
    __atomic_add_fetch(&c->joined, 1, __ATOMIC_ACQ_REL);
    int64_t first = 0;                             /* the first rank's chunk size; one that differs stops here */
    __atomic_compare_exchange_n(&c->chunk, &first, (int64_t)nls_dist.chunk, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    NLS_DIST_WAIT(__atomic_load_n(&c->joined, __ATOMIC_ACQUIRE) >= world, "starting the group");
    if (first && first != (int64_t)nls_dist.chunk)
        nls_dist_stop("this rank was started with NLS_DIST_CHUNK %zu, another with %lld; every rank must use the same",
                      nls_dist.chunk, (long long)first);
    fflush(stdout);
    setvbuf(stdout, NULL, _IOLBF, 0);              /* whole lines, so a rank stopped by the launcher loses none */
    return 1;
}

static void nls_dist_need(void) {
    if (!nls_dist_join()) nls_dist_stop("cannot join the group: %s", nls_dist.err);
}

/* This rank's data block, at least `bytes` long. */
static unsigned char *nls_dist_mine(size_t bytes) {
    int r = nls_dist.rank;
    if (nls_dist.mapped[r] >= bytes && nls_dist.data[r]) return nls_dist.data[r];
    size_t cap = nls_dist.mapped[r] ? nls_dist.mapped[r] : 4096;
    while (cap < bytes) cap *= 2;
    if (nls_dist.data[r]) munmap(nls_dist.data[r], nls_dist.mapped[r]);
    char path[200];
    nls_dist_path(path, sizeof path, r);
    nls_dist.data[r] = (unsigned char *)nls_dist_map(path, cap, 1);
    if (!nls_dist.data[r]) nls_dist_stop("cannot make room to send %zu bytes: %s", bytes, nls_dist.err);
    nls_dist.mapped[r] = cap;
    __atomic_store_n(&nls_dist.ctl->cap[r], (int64_t)cap, __ATOMIC_RELEASE);
    return nls_dist.data[r];
}
/* Rank r's data block as mapped here, remapped when it has grown since. */
static unsigned char *nls_dist_peer(int r) {
    size_t cap = (size_t)__atomic_load_n(&nls_dist.ctl->cap[r], __ATOMIC_ACQUIRE);
    if (nls_dist.data[r] && nls_dist.mapped[r] >= cap) return nls_dist.data[r];
    if (nls_dist.data[r]) munmap(nls_dist.data[r], nls_dist.mapped[r]);
    char path[200];
    nls_dist_path(path, sizeof path, r);
    nls_dist.data[r] = (unsigned char *)nls_dist_map(path, cap, 0);
    if (!nls_dist.data[r]) nls_dist_stop("cannot read rank %d's data: %s", r, nls_dist.err);
    nls_dist.mapped[r] = cap;
    return nls_dist.data[r];
}

static void nls_dist_describe(char *out, size_t n, const nls_dist_call *k) {
    int w = snprintf(out, n, "%s", nls_dist_opname[k->op]);
    if (k->op == NLS_DIST_AR) w += snprintf(out + w, n - (size_t)w, " (%s)", nls_dist_redname[k->red]);
    if (k->op == NLS_DIST_A2A || k->op == NLS_DIST_AR) {
        w += snprintf(out + w, n - (size_t)w, " of a Tensor<%s>[", nls_dtype_name[k->dtype]);
        for (int i = 0; i < k->ndim; i++) w += snprintf(out + w, n - (size_t)w, "%s%lld", i ? ", " : "", (long long)k->shape[i]);
        w += snprintf(out + w, n - (size_t)w, "] on %s", k->dev == NLS_DEV_CPU ? "the CPU" : "a GPU");
    }
}

/* Say what this rank is about to do, wait for the others, and stop if any of them is doing something else. */
static void nls_dist_enter(int op, int red, const nls_tensor *t) {
    nls_dist_call k;
    memset(&k, 0, sizeof k);
    k.seq = ++nls_dist.seq; k.op = op; k.red = red;
    if (t) {
        k.dtype = t->dtype; k.dev = t->dev; k.ndim = t->ndim;
        for (int i = 0; i < t->ndim; i++) k.shape[i] = t->shape[i];
    }
    char what[200];
    nls_dist_describe(what, sizeof what, &k);
    nls_dist_call *calls;
    if (nls_dist.net) {                            /* every rank's call, from rank 0 */
        static nls_dist_call all[NLS_DIST_MAX];
        nls_dist_net_gather(&k, sizeof k, all, what);
        calls = all;
    } else {
        calls = nls_dist.ctl->call[k.seq & 1];
        calls[nls_dist.rank] = k;
        nls_dist_barrier_in(what);
    }
    for (int r = 0; r < nls_dist.world; r++) {
        nls_dist_call o = calls[r];
        if (memcmp(&o, &k, sizeof k) != 0) {
            char theirs[200];
            nls_dist_describe(theirs, sizeof theirs, &o);
            if (o.seq != k.seq)
                nls_dist_stop("rank %d is at collective %lld (%s), this rank at collective %lld (%s); every rank must "
                              "make the same collective calls in the same order", r, (long long)o.seq, theirs,
                              (long long)k.seq, what);
            nls_dist_stop("this rank called %s, rank %d called %s; every rank must pass the same shape and element "
                          "type", what, r, theirs);
        }
    }
}

/* Rank 0's n bytes to every rank (the GPU library's id, before it can start). */
static void nls_dist_share(void *buf, size_t n) {
    if (n > sizeof nls_dist.ctl->share) nls_dist_stop("cannot share %zu bytes; the limit is %zu", n, sizeof nls_dist.ctl->share);
    if (nls_dist.world == 1) return;
    if (nls_dist.net) {
        nls_dist_enter(NLS_DIST_SHARE, 0, NULL);
        nls_dist_net_bcast(buf, n, "sharing the GPU library's id");
        return;
    }
    if (nls_dist.rank == 0) { memcpy(nls_dist.ctl->share, buf, n); nls_dist.ctl->share_len = (int64_t)n; }
    nls_dist_enter(NLS_DIST_SHARE, 0, NULL);
    if (nls_dist.rank != 0) memcpy(buf, nls_dist.ctl->share, n);
    nls_dist_barrier_in("sharing the GPU library's id");
}

/* -- the group ---------------------------------------------------------------------------------------------------- */
nls_str *nls_dist_start(void) {
    if (nls_dist_join()) return nls_empty();
    return nls_str_make(nls_dist.err, (long)strlen(nls_dist.err));
}
int64_t nls_dist_rank(void) { nls_dist_need(); return nls_dist.rank; }
int64_t nls_dist_world(void) { nls_dist_need(); return nls_dist.world; }
int64_t nls_dist_local_rank(void) { nls_dist_need(); return nls_dist.local; }
void nls_dist_barrier(void) {
    nls_dist_need();
    if (nls_dist.world == 1) return;
#ifdef NLS_GPU_RUNTIME
    nls_gpu_sync();                                /* work already sent to a GPU is part of what comes before */
#endif
    nls_dist_enter(NLS_DIST_BAR, 0, NULL);
}

/* Every rank's text, in rank order (a checkpoint's checksums, a rank's status). */
nls_list *nls_dist_gather_str(nls_str *s) {
    nls_dist_need();
    nls_list *l = nls_list_new(sizeof(nls_str *), nls_drop_str);
    if (nls_dist.world == 1) {
        nls_str *c = nls_str_make(s->data, s->len);
        nls_list_push(l, &c);
        return l;
    }
    if (nls_dist.net) {                            /* the lengths, then every text through rank 0 */
        nls_dist_enter(NLS_DIST_GATHER, 0, NULL);
        int64_t len = s->len, lens[NLS_DIST_MAX];
        nls_dist_net_gather(&len, 8, lens, "all_gather_str");
        size_t total = 0, at[NLS_DIST_MAX];
        for (int r = 0; r < nls_dist.world; r++) { at[r] = total; total += (size_t)lens[r]; }
        unsigned char *all = (unsigned char *)nls_malloc(total + 1);
        memcpy(all + at[nls_dist.rank], s->data, (size_t)s->len);
        nls_dist_io io[NLS_DIST_MAX];
        int k = 0;
        if (nls_dist.rank == 0) {
            for (int r = 1; r < nls_dist.world; r++) io[k++] = (nls_dist_io){r, all + at[r], (size_t)lens[r]};
            nls_dist_net_run(io, k, 0, "all_gather_str");
        } else {
            io[0] = (nls_dist_io){0, all + at[nls_dist.rank], (size_t)s->len};
            nls_dist_net_run(io, 1, 1, "all_gather_str");
        }
        nls_dist_net_bcast(all, total, "all_gather_str");
        for (int r = 0; r < nls_dist.world; r++) {
            nls_str *c = nls_str_make((const char *)all + at[r], (long)lens[r]);
            nls_list_push(l, &c);
        }
        free(all);
        return l;
    }
    unsigned char *mine = nls_dist_mine((size_t)s->len + 8);
    int64_t len = s->len;
    memcpy(mine, &len, 8);
    memcpy(mine + 8, s->data, (size_t)s->len);
    nls_dist_enter(NLS_DIST_GATHER, 0, NULL);
    for (int r = 0; r < nls_dist.world; r++) {
        unsigned char *p = nls_dist_peer(r);
        memcpy(&len, p, 8);
        nls_str *c = nls_str_make((const char *)p + 8, (long)len);
        nls_list_push(l, &c);
    }
    nls_dist_barrier_in("all_gather_str (reading)");
    return l;
}

/* -- transports ------------------------------------------------------------------------------------------------------
   A transport moves the bytes of one collective. The group itself (who is in it, the check that every rank makes the
   same call, the barrier) belongs to std.dist, so a new transport only has to move data. Each transport's enter()
   is told the call before any data moves, which is where the shared-memory one runs that check.
   For CPU tensors: "shm" (shared memory, one machine), "tcp" (the group's TCP connections, any machines) and
   plugins, shared libraries built against nls_dist_plugin.h (any machines). For GPU tensors, below.
   `entered`: the ranks have already met for this call (the staged GPU transport), so the transport does not check it
   again. */
typedef struct nls_dist_transport {
    const char *name;
    /* out block j = rank j's block for this rank; in and out hold `total` bytes in n equal blocks */
    void (*a2a)(const nls_tensor *t, const void *in, void *out, size_t total, int entered);
    /* out = every rank's in, combined element by element in rank order */
    void (*ar)(const nls_tensor *t, const void *in, void *out, int64_t numel, int dtype, int red, int entered);
} nls_dist_transport;

static void nls_dist_reduce_into(int dtype, int red, unsigned char *dst, unsigned char *const *src, int64_t count);

/* Large messages move in pieces of at most NLS_DIST_CHUNK bytes (4 MiB by default), so a rank's data block holds two
   pieces rather than the whole message: while the ranks read piece k from one half, they write piece k + 1 into the
   other, and one barrier per piece keeps them in step. A message of one piece moves as before. Every rank works out the
   same layout from the call, the group size and the chunk size, which all ranks agree on when they join. */

/* all_to_all: each block (total / n bytes) in pieces of p bytes; a half of the data block holds piece k of every
   block this rank sends, block j's at j * p. */
typedef struct { size_t block, p, half; int64_t pieces; } nls_dist_a2a_plan;
static nls_dist_a2a_plan nls_dist_a2a_layout(size_t total, int n) {
    nls_dist_a2a_plan L;
    L.block = total / (size_t)n;
    L.p = L.block < nls_dist.chunk ? L.block : nls_dist.chunk;
    L.pieces = L.p ? (int64_t)((L.block + L.p - 1) / L.p) : 0;
    L.half = (size_t)n * L.p;
    return L;
}
static size_t nls_dist_a2a_len(const nls_dist_a2a_plan *L, int64_t k) {
    size_t at = (size_t)k * L->p;
    return L->block - at < L->p ? L->block - at : L->p;
}

/* all_reduce: rank j combines elements [numel * j / n, numel * (j + 1) / n), its share, in pieces of p elements. A half
   of the data block holds piece k of every rank's share from this rank (rank j's at j * p) and then this rank's
   combined piece (at n * p). */
typedef struct { int64_t p, pieces; size_t esz, half; } nls_dist_ar_plan;
static nls_dist_ar_plan nls_dist_ar_layout(int64_t numel, int dtype, int n) {
    nls_dist_ar_plan L;
    int64_t most = 0;
    for (int j = 0; j < n; j++) {
        int64_t c = numel * (j + 1) / n - numel * j / n;
        if (c > most) most = c;
    }
    L.esz = (size_t)nls_dtype_size[dtype];
    int64_t per = (int64_t)(nls_dist.chunk / L.esz);
    L.p = most < per ? most : per;
    L.pieces = L.p ? (most + L.p - 1) / L.p : 0;
    L.half = (size_t)(n + 1) * (size_t)L.p * L.esz;
    return L;
}
/* Where piece k of rank j's share starts (in elements) and how many elements it has. */
static int64_t nls_dist_ar_piece(const nls_dist_ar_plan *L, int64_t numel, int n, int j, int64_t k, int64_t *count) {
    int64_t lo = numel * j / n, hi = numel * (j + 1) / n, at = lo + k * L->p;
    *count = at >= hi ? 0 : (hi - at < L->p ? hi - at : L->p);
    return at;
}

/* entered: the ranks have already met for this call (the GPU transports' path), so piece 0 needs only a barrier. */
static void nls_dist_shm_a2a_in(const nls_tensor *t, const void *in, void *out, size_t total, int entered) {
    int n = nls_dist.world, r = nls_dist.rank;
    nls_dist_a2a_plan L = nls_dist_a2a_layout(total, n);
    unsigned char *mine = nls_dist_mine(L.pieces > 1 ? 2 * L.half : L.half);
    const unsigned char *src = (const unsigned char *)in;
    unsigned char *o = (unsigned char *)out;
    for (int64_t k = 0; k < L.pieces; k++) {
        size_t len = nls_dist_a2a_len(&L, k), at = (size_t)k * L.p, half = (size_t)(k & 1) * L.half;
        for (int j = 0; j < n; j++) memcpy(mine + half + (size_t)j * L.p, src + (size_t)j * L.block + at, len);
        if (k == 0 && !entered) nls_dist_enter(NLS_DIST_A2A, 0, t);
        else nls_dist_barrier_in("all_to_all (a piece)");  /* the others have read the piece before last here */
        for (int j = 0; j < n; j++) memcpy(o + (size_t)j * L.block + at, nls_dist_peer(j) + half + (size_t)r * L.p, len);
    }
    nls_dist_barrier_in("all_to_all (reading)");        /* nobody writes its block again before all have read it */
}

static void nls_dist_shm_ar_in(const nls_tensor *t, const void *in, void *out, int64_t numel, int dtype, int red,
                               int entered) {
    int n = nls_dist.world, r = nls_dist.rank;
    nls_dist_ar_plan L = nls_dist_ar_layout(numel, dtype, n);
    unsigned char *mine = nls_dist_mine(L.pieces > 1 ? 2 * L.half : L.half);
    const unsigned char *src = (const unsigned char *)in;
    unsigned char *o = (unsigned char *)out;
    for (int64_t k = 0; k < L.pieces; k++) {
        size_t half = (size_t)(k & 1) * L.half, stride = (size_t)L.p * L.esz;
        int64_t cnt;
        for (int j = 0; j < n; j++) {
            int64_t at = nls_dist_ar_piece(&L, numel, n, j, k, &cnt);
            memcpy(mine + half + (size_t)j * stride, src + (size_t)at * L.esz, (size_t)cnt * L.esz);
        }
        if (k == 0 && !entered) nls_dist_enter(NLS_DIST_AR, red, t);
        else nls_dist_barrier_in("all_reduce (a piece)");
        /* This rank's piece: every rank's values combined in rank order, written after its own. */
        nls_dist_ar_piece(&L, numel, n, r, k, &cnt);
        unsigned char *from[NLS_DIST_MAX];
        for (int j = 0; j < n; j++) from[j] = nls_dist_peer(j) + half + (size_t)r * stride;
        nls_dist_reduce_into(dtype, red, mine + half + (size_t)n * stride, from, cnt);
        nls_dist_barrier_in("all_reduce (combining)");
        for (int j = 0; j < n; j++) {
            int64_t at = nls_dist_ar_piece(&L, numel, n, j, k, &cnt);
            memcpy(o + (size_t)at * L.esz, nls_dist_peer(j) + half + (size_t)n * stride, (size_t)cnt * L.esz);
        }
    }
    nls_dist_barrier_in("all_reduce (reading)");
}
/* -- tcp: the CPU transport over the group's connections -------------------------------------------------------------
   all_to_all: in step s (1 to n - 1) this rank sends its block for rank r + s and receives rank r - s's block, both at
   once, straight from the input and into the result. all_reduce keeps the rank order of the other transports: each rank
   is sent every rank's values for its share of the elements (in pieces of NLS_DIST_CHUNK bytes, which bounds the
   memory), combines them in rank order, and the shares then go to every rank as in all_to_all. Each rank sends and
   receives (n - 1) / n of the tensor in each half, as a ring does, but a ring would combine in a different order for
   every share. A plugin can run the same steps with its own exchange (nls_dist_plugin.h). */
typedef void (*nls_dist_pair_fn)(int to, const unsigned char *sp, size_t sn, int from, unsigned char *rp, size_t rn,
                                 const char *what);
static void nls_dist_tcp_pair(int to, const unsigned char *sp, size_t sn, int from, unsigned char *rp, size_t rn,
                              const char *what) {
    nls_dist_io io[2] = {{to, (unsigned char *)(uintptr_t)sp, sn}, {from, rp, rn}};
    nls_dist_net_run(io, 2, 1, what);
}
static void nls_dist_pw_a2a(nls_dist_pair_fn pair, const void *in, void *out, size_t total) {
    int n = nls_dist.world, r = nls_dist.rank;
    size_t block = total / (size_t)n;
    const unsigned char *src = (const unsigned char *)in;
    unsigned char *o = (unsigned char *)out;
    memcpy(o + (size_t)r * block, src + (size_t)r * block, block);
    for (int s = 1; s < n; s++) {
        int to = (r + s) % n, from = (r - s + n) % n;
        pair(to, src + (size_t)to * block, block, from, o + (size_t)from * block, block, "all_to_all");
    }
}
static void nls_dist_pw_ar(nls_dist_pair_fn pair, const void *in, void *out, int64_t numel, int dtype, int red) {
    int n = nls_dist.world, r = nls_dist.rank;
    nls_dist_ar_plan L = nls_dist_ar_layout(numel, dtype, n);
    size_t stride = (size_t)L.p * L.esz;
    const unsigned char *src = (const unsigned char *)in;
    unsigned char *o = (unsigned char *)out;
    unsigned char *got = (unsigned char *)nls_malloc((size_t)n * stride + 1);
    for (int64_t k = 0; k < L.pieces; k++) {
        int64_t cnt, mine_at = nls_dist_ar_piece(&L, numel, n, r, k, &cnt);
        for (int s = 1; s < n; s++) {
            int to = (r + s) % n, from = (r - s + n) % n;
            int64_t c_to, at_to = nls_dist_ar_piece(&L, numel, n, to, k, &c_to);
            pair(to, src + (size_t)at_to * L.esz, (size_t)c_to * L.esz, from, got + (size_t)from * stride,
                 (size_t)cnt * L.esz, "all_reduce (combining)");
        }
        unsigned char *from[NLS_DIST_MAX];
        for (int j = 0; j < n; j++) from[j] = j == r ? (unsigned char *)(uintptr_t)(src + (size_t)mine_at * L.esz)
                                                    : got + (size_t)j * stride;
        nls_dist_reduce_into(dtype, red, o + (size_t)mine_at * L.esz, from, cnt);
    }
    free(got);
    int64_t lo = numel * r / n, hi = numel * (r + 1) / n;
    for (int s = 1; s < n; s++) {
        int to = (r + s) % n, from = (r - s + n) % n;
        int64_t flo = numel * from / n, fhi = numel * (from + 1) / n;
        pair(to, o + (size_t)lo * L.esz, (size_t)(hi - lo) * L.esz, from, o + (size_t)flo * L.esz,
             (size_t)(fhi - flo) * L.esz, "all_reduce (gathering)");
    }
}
static void nls_dist_tcp_a2a(const nls_tensor *t, const void *in, void *out, size_t total, int entered) {
    if (!entered) nls_dist_enter(NLS_DIST_A2A, 0, t);
    nls_dist_pw_a2a(nls_dist_tcp_pair, in, out, total);
}
static void nls_dist_tcp_ar(const nls_tensor *t, const void *in, void *out, int64_t numel, int dtype, int red,
                            int entered) {
    if (!entered) nls_dist_enter(NLS_DIST_AR, red, t);
    nls_dist_pw_ar(nls_dist_tcp_pair, in, out, numel, dtype, red);
}

/* -- plugins: transports outside Neuralese (nls_dist_plugin.h) -----------------------------------------------------
   Any name in NLS_DIST_TRANSPORT other than shm and tcp is a plugin: NLS_DIST_PLUGIN (a path) when set, or else
   libnls_dist_NAME.so, opened with dlopen when the first collective runs. std.dist gives it the host table below and
   calls its all_to_all and all_reduce after the call check. A plugin needs NLS_DIST_ADDR: it sets itself up over the
   group's TCP connections. */
#ifdef NLS_DIST_PLUGIN_H   /* pasted before this file; an older compiler pastes only this file */
#include <dlfcn.h>
static void nls_dist_plug_stop(const char *msg) { nls_dist_stop("%s", msg); }
static void nls_dist_plug_swap(const void *const *send, void *const *recv, size_t n, const char *what) {
    int w = nls_dist.world, me = nls_dist.rank, k = 0;
    nls_dist_io *io = (nls_dist_io *)nls_malloc(sizeof(nls_dist_io) * 2 * (size_t)w + 1);
    for (int j = 0; j < w; j++)
        if (j != me) io[k++] = (nls_dist_io){j, (unsigned char *)(uintptr_t)send[j], n};
    int ns = k;
    for (int j = 0; j < w; j++)
        if (j != me) io[k++] = (nls_dist_io){j, (unsigned char *)recv[j], n};
    nls_dist_net_run(io, k, ns, what);
    free(io);
}
/* Is rank j's TCP connection closed? */
static int nls_dist_plug_gone(int j) {
    if (!nls_dist.net || j < 0 || j >= nls_dist.world || j == nls_dist.rank) return 0;
    char b;
    ssize_t m = recv(nls_dist.fd[j], &b, 1, MSG_PEEK | MSG_DONTWAIT);
    return m == 0 || (m < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}
static size_t nls_dist_plug_esize(int dtype) {
    return dtype >= 0 && dtype <= NLS_I4 ? (size_t)nls_dtype_size[dtype] : 0;
}
static void nls_dist_plug_pw_a2a(nls_dist_plugin_pair pair, const void *in, void *out, size_t total) {
    nls_dist_pw_a2a(pair, in, out, total);
}
static void nls_dist_plug_pw_ar(nls_dist_plugin_pair pair, const void *in, void *out, int64_t numel, int dtype,
                                int red) {
    nls_dist_pw_ar(pair, in, out, numel, dtype, red);
}
static const nls_dist_plugin *nls_dist_plug;
static const nls_dist_plugin *nls_dist_plugin_load(const char *name) {
    static nls_dist_host host;
    char lib[512];
    const char *path = getenv("NLS_DIST_PLUGIN");
    if (!path || !*path) {
        snprintf(lib, sizeof lib, "libnls_dist_%s.so", name);
        path = lib;
    }
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h)
        nls_dist_stop("NLS_DIST_TRANSPORT is %s, which is not built in (shm, tcp), so it is a plugin, but %s could not "
                      "be opened: %s", name, path, dlerror());
    nls_dist_plugin_open_fn open_fn;
    *(void **)&open_fn = dlsym(h, NLS_DIST_PLUGIN_SYMBOL);
    if (!open_fn) nls_dist_stop("%s is not a std.dist transport: it has no %s", path, NLS_DIST_PLUGIN_SYMBOL);
    host = (nls_dist_host){NLS_DIST_PLUGIN_VERSION, nls_dist.rank, nls_dist.world, nls_dist.net, nls_dist.chunk,
                           nls_dist.timeout, nls_dist_plug_stop, nls_dist_net_gather, nls_dist_plug_swap,
                           nls_dist_plug_gone, nls_dist_now, nls_dist_plug_esize, nls_dist_reduce_into,
                           nls_dist_plug_pw_a2a, nls_dist_plug_pw_ar};
    const nls_dist_plugin *p = open_fn(&host);
    if (!p) nls_dist_stop("the %s transport (%s) did not start", name, path);
    if (p->version != NLS_DIST_PLUGIN_VERSION || !p->all_to_all || !p->all_reduce)
        nls_dist_stop("the %s transport (%s) was built for std.dist's plugin version %d; this program has version %d",
                      name, path, p->version, NLS_DIST_PLUGIN_VERSION);
    return p;
}
static void nls_dist_plug_a2a(const nls_tensor *t, const void *in, void *out, size_t total, int entered) {
    if (!entered) nls_dist_enter(NLS_DIST_A2A, 0, t);
    nls_dist_plug->all_to_all(in, out, total);
}
static void nls_dist_plug_ar(const nls_tensor *t, const void *in, void *out, int64_t numel, int dtype, int red,
                             int entered) {
    if (!entered) nls_dist_enter(NLS_DIST_AR, red, t);
    nls_dist_plug->all_reduce(in, out, numel, dtype, red);
}
#endif

static const nls_dist_transport nls_dist_shm = {"shm", nls_dist_shm_a2a_in, nls_dist_shm_ar_in};
static const nls_dist_transport nls_dist_tcp = {"tcp", nls_dist_tcp_a2a, nls_dist_tcp_ar};
#ifdef NLS_DIST_PLUGIN_H
static nls_dist_transport nls_dist_plug_tr = {"plugin", nls_dist_plug_a2a, nls_dist_plug_ar};
#endif

/* The transport for CPU tensors: NLS_DIST_TRANSPORT, or when unset shm on one machine and tcp with NLS_DIST_ADDR. Any
   other name is a plugin. */
static const nls_dist_transport *nls_dist_cpu(void) {
    static const nls_dist_transport *tr;
    if (tr) return tr;
    const char *v = getenv("NLS_DIST_TRANSPORT");
    if (!v || !*v) v = nls_dist.net ? "tcp" : "shm";
    if (strcmp(v, "shm") == 0) {
        if (nls_dist.net)
            nls_dist_stop("NLS_DIST_TRANSPORT is shm, which works on one machine; with NLS_DIST_ADDR the ranks talk "
                          "over TCP (leave NLS_DIST_TRANSPORT unset or make it tcp)");
        tr = &nls_dist_shm;
    } else if (strcmp(v, "tcp") == 0) {
        if (!nls_dist.net)
            nls_dist_stop("NLS_DIST_TRANSPORT is tcp, which needs NLS_DIST_ADDR (rank 0's host:port, the same for "
                          "every rank)");
        tr = &nls_dist_tcp;
    } else {
        if (!nls_dist.net)
            nls_dist_stop("NLS_DIST_TRANSPORT is %s, a plugin, which needs NLS_DIST_ADDR (rank 0's host:port, the same "
                          "for every rank): plugins set themselves up over TCP", v);
#ifdef NLS_DIST_PLUGIN_H
        nls_dist_plug = nls_dist_plugin_load(v);
        nls_dist_plug_tr.name = nls_dist_plug->name;
        tr = &nls_dist_plug_tr;
#else
        nls_dist_stop("NLS_DIST_TRANSPORT is %s, a plugin, but this program was built without nls_dist_plugin.h", v);
#endif
    }
    return tr;
}

#ifdef NLS_GPU_RUNTIME
/* GPU transports work on whole tensors, as they enqueue on the device. Each gets the tensor after std.dist has checked
   the call (unless NLS_DIST_NOCHECK) and returns a new tensor on the same GPU.
     p2p     ours: each rank shares one GPU buffer with the others (nls_gpu_share_*), and data goes GPU to GPU, over
             NVLink or PCIe peer to peer when the GPUs allow it (the driver picks). all_to_all writes each block
             straight into the rank it is for; all_reduce has each rank combine its share of the elements from every
             rank, in rank order on its own GPU (std.gpu's reduce kernels), then gathers the shares. f16 and bf16
             all_reduce go through the CPU, as in staged, until std.gpu has kernels for them.
     staged  ours: through the CPU and std.dist's shared memory; works wherever the GPUs work, and gives the same
             bits as the CPU. The fallback where GPUs cannot share memory (WSL, Windows).
     nccl    NVIDIA's NCCL, opened at run time (nls_gpu.h).
   NLS_DIST_GPU picks one; unset or "auto" takes nccl when it is found, then p2p when every rank's GPU can share
   memory, then staged. Every rank uses the same one. */
typedef struct nls_dist_gpu_transport {
    const char *name;
    nls_tensor *(*a2a)(nls_tensor *t, int rank, int world, int local, void (*share)(void *, size_t));
    nls_tensor *(*ar)(nls_tensor *t, int red, int rank, int world, int local, void (*share)(void *, size_t));
    const char *(*library)(void);
} nls_dist_gpu_transport;

static void nls_dist_gpu_check(const nls_tensor *t) {
    if (t->dev_index == nls_dist.local) return;
    char msg[240];                                  /* in the same words as the NCCL transport */
    snprintf(msg, sizeof msg, "rank %d gave a collective a tensor on cuda:%d; a rank uses the GPU of its local rank, "
             "cuda:%d", nls_dist.rank, t->dev_index, nls_dist.local);
    nls_gpu_stop(0, msg);
}
static nls_tensor *nls_dist_gpu_copy(nls_tensor *t) {
    nls_tensor *out = nls_gpu_new(t->dtype, t->ndim, t->shape, t->dev_index, 0);
    nls_gpu_copy(t->dev_index, out->st->data, t->st->data, nls_tbytes(t));
    return out;
}

/* -- staged -- */
/* The tensor comes to host memory, goes through the shared-memory transport (in pieces, as there), and goes back. */
static nls_tensor *nls_dist_stage(nls_tensor *t, int op, int red) {
    nls_dist_gpu_check(t);
    size_t total = nls_tbytes(t);
    if (nls_dist.world == 1 || total == 0) return nls_dist_gpu_copy(t);
    int dev = t->dev_index;
    unsigned char *in = (unsigned char *)nls_malloc(total), *out = (unsigned char *)nls_malloc(total);
    nls_gpu_to_host(dev, in, t->st->data, total);
    if (op == NLS_DIST_A2A) nls_dist_cpu()->a2a(t, in, out, total, 1);
    else nls_dist_cpu()->ar(t, in, out, t->numel, t->dtype, red, 1);
    nls_tensor *res = nls_gpu_new(t->dtype, t->ndim, t->shape, dev, 0);
    nls_gpu_from_host(dev, res->st->data, out, total);
    free(in);
    free(out);
    return res;
}
static nls_tensor *nls_dist_staged_a2a(nls_tensor *t, int rank, int world, int local, void (*share)(void *, size_t)) {
    (void)rank; (void)world; (void)local; (void)share;
    return nls_dist_stage(t, NLS_DIST_A2A, 0);
}
static nls_tensor *nls_dist_staged_ar(nls_tensor *t, int red, int rank, int world, int local,
                                      void (*share)(void *, size_t)) {
    (void)rank; (void)world; (void)local; (void)share;
    return nls_dist_stage(t, NLS_DIST_AR, red);
}
static const char *nls_dist_staged_library(void) { return "std.dist staged (through the CPU)"; }

/* -- p2p -- */
static struct {
    void *buf;                                      /* this rank's shared buffer: [what it sends][what it gets] */
    size_t cap;
    int64_t gen;
    void *peer[NLS_DIST_MAX];                       /* each rank's buffer, opened here */
    int64_t peer_gen[NLS_DIST_MAX];
    void *tmp;                                      /* all_reduce: one share from one rank, on this GPU */
    size_t tmp_cap;
} nls_dist_p2p;

/* Make this rank's shared buffer at least `bytes` (before the barrier that lets others use it). */
static void nls_dist_p2p_room(int dev, size_t bytes) {
    if (nls_dist_p2p.cap >= bytes && nls_dist_p2p.buf) return;
    size_t cap = nls_dist_p2p.cap ? nls_dist_p2p.cap : 1 << 20;
    while (cap < bytes) cap *= 2;
    if (nls_dist_p2p.buf) nls_gpu_share_free(dev, nls_dist_p2p.buf);
    nls_gpu_handle h;
    nls_dist_p2p.buf = nls_gpu_share_alloc(dev, cap, &h);
    nls_dist_p2p.cap = cap;
    int r = nls_dist.rank;
    memcpy(nls_dist.ctl->gpu_handle[r], h.b, sizeof h.b);
    __atomic_store_n(&nls_dist.ctl->gpu_gen[r], ++nls_dist_p2p.gen, __ATOMIC_RELEASE);
}
/* Rank j's shared buffer (after that barrier), opened again when it has been replaced. */
static unsigned char *nls_dist_p2p_peer(int dev, int j) {
    if (j == nls_dist.rank) return (unsigned char *)nls_dist_p2p.buf;
    int64_t gen = __atomic_load_n(&nls_dist.ctl->gpu_gen[j], __ATOMIC_ACQUIRE);
    if (nls_dist_p2p.peer_gen[j] != gen) {
        if (nls_dist_p2p.peer[j]) nls_gpu_share_close(dev, nls_dist_p2p.peer[j]);
        nls_gpu_handle h;
        memcpy(h.b, nls_dist.ctl->gpu_handle[j], sizeof h.b);
        nls_dist_p2p.peer[j] = nls_gpu_share_open(dev, &h, j);
        nls_dist_p2p.peer_gen[j] = gen;
    }
    return (unsigned char *)nls_dist_p2p.peer[j];
}

/* Both move large messages in pieces, as the shared-memory transport does (the same layouts), with the shared buffer
   holding two pieces: copies into one half go on while the others still read the other half. */
static nls_tensor *nls_dist_p2p_a2a(nls_tensor *t, int rank, int world, int local, void (*share)(void *, size_t)) {
    (void)local; (void)share;
    nls_dist_gpu_check(t);
    size_t total = nls_tbytes(t);
    if (world == 1 || total == 0) return nls_dist_gpu_copy(t);
    int dev = t->dev_index, n = world;
    nls_dist_a2a_plan L = nls_dist_a2a_layout(total, n);
    nls_gpu_wait(dev, 0);                           /* the kernels that wrote t, before others see it */
    nls_dist_p2p_room(dev, L.pieces > 1 ? 2 * L.half : L.half);
    const unsigned char *src = (const unsigned char *)t->st->data;
    nls_tensor *out = nls_gpu_new(t->dtype, t->ndim, t->shape, dev, 0);
    unsigned char *o = (unsigned char *)out->st->data;
    for (int64_t k = 0; k < L.pieces; k++) {
        size_t len = nls_dist_a2a_len(&L, k), at = (size_t)k * L.p, half = (size_t)(k & 1) * L.half;
        /* After this barrier every rank has read the piece before last from the half written now, and every rank's
           buffer handle is current. */
        nls_dist_barrier_in(k == 0 ? "all_to_all (sharing GPU buffers)" : "all_to_all (a piece)");
        for (int i = 1; i <= n; i++) {              /* starting with the next rank, so ranks do not all write to one */
            int j = (rank + i) % n;
            nls_gpu_copy(dev, nls_dist_p2p_peer(dev, j) + half + (size_t)rank * L.p, src + (size_t)j * L.block + at,
                         len);
        }
        nls_gpu_wait(dev, 0);
        nls_dist_barrier_in("all_to_all (sending)");
        for (int j = 0; j < n; j++)                 /* waited for at the next piece's barrier, or below */
            nls_gpu_copy(dev, o + (size_t)j * L.block + at, (unsigned char *)nls_dist_p2p.buf + half + (size_t)j * L.p,
                         len);
    }
    nls_gpu_wait(dev, 0);                           /* before another rank may write here again */
    return out;
}

static nls_tensor *nls_dist_p2p_ar(nls_tensor *t, int red, int rank, int world, int local,
                                   void (*share)(void *, size_t)) {
    nls_dist_gpu_check(t);
    size_t total = nls_tbytes(t);
    if (world == 1 || total == 0) return nls_dist_gpu_copy(t);
    if (t->dtype != NLS_F32 && t->dtype != NLS_F64 && t->dtype != NLS_I32 && t->dtype != NLS_I64)
        return nls_dist_staged_ar(t, red, rank, world, local, share);
    int dev = t->dev_index, n = world;
    int64_t numel = t->numel;
    nls_dist_ar_plan L = nls_dist_ar_layout(numel, t->dtype, n);
    size_t stride = (size_t)L.p * L.esz;
    nls_gpu_wait(dev, 0);
    nls_dist_p2p_room(dev, L.pieces > 1 ? 2 * L.half : L.half);
    if (nls_dist_p2p.tmp_cap < stride) {            /* one piece from one rank, on this GPU */
        if (nls_dist_p2p.tmp) nls_gpu_share_free(dev, nls_dist_p2p.tmp);
        nls_gpu_handle unused;
        nls_dist_p2p.tmp = nls_gpu_share_alloc(dev, stride, &unused);
        nls_dist_p2p.tmp_cap = stride;
    }
    const unsigned char *src = (const unsigned char *)t->st->data;
    unsigned char *mine = (unsigned char *)nls_dist_p2p.buf;
    nls_tensor *out = nls_gpu_new(t->dtype, t->ndim, t->shape, dev, 0);
    unsigned char *o = (unsigned char *)out->st->data;
    for (int64_t k = 0; k < L.pieces; k++) {
        size_t half = (size_t)(k & 1) * L.half;
        int64_t cnt;
        /* This half was last read two pieces ago, before the barrier of the piece before. */
        for (int j = 0; j < n; j++) {
            int64_t at = nls_dist_ar_piece(&L, numel, n, j, k, &cnt);
            nls_gpu_copy(dev, mine + half + (size_t)j * stride, src + (size_t)at * L.esz, (size_t)cnt * L.esz);
        }
        nls_gpu_wait(dev, 0);
        nls_dist_barrier_in(k == 0 ? "all_reduce (sharing GPU buffers)" : "all_reduce (a piece)");
        /* This rank's piece: rank 0's values, then each other rank's combined in, in rank order. */
        nls_dist_ar_piece(&L, numel, n, rank, k, &cnt);
        unsigned char *acc = mine + half + (size_t)n * stride;
        size_t off = half + (size_t)rank * stride, bytes = (size_t)cnt * L.esz;
        if (cnt > 0) {
            nls_gpu_copy(dev, acc, nls_dist_p2p_peer(dev, 0) + off, bytes);
            for (int j = 1; j < n; j++) {
                nls_gpu_copy(dev, nls_dist_p2p.tmp, nls_dist_p2p_peer(dev, j) + off, bytes);
                nls_gpu_reduce(dev, t->dtype, acc, nls_dist_p2p.tmp, cnt, red);
            }
        }
        nls_gpu_wait(dev, 0);                       /* stops here if an integer sum overflowed */
        nls_dist_barrier_in("all_reduce (combining)");
        for (int i = 0; i < n; i++) {
            int j = (rank + i) % n;
            int64_t at = nls_dist_ar_piece(&L, numel, n, j, k, &cnt);
            nls_gpu_copy(dev, o + (size_t)at * L.esz, nls_dist_p2p_peer(dev, j) + half + (size_t)n * stride,
                         (size_t)cnt * L.esz);
        }
    }
    nls_gpu_wait(dev, 0);
    nls_dist_barrier_in("all_reduce (reading)");   /* before anyone writes its buffer again */
    return out;
}
static const char *nls_dist_p2p_library(void) { return "std.dist p2p (GPU to GPU)"; }

static const nls_dist_gpu_transport nls_dist_nccl = {"nccl", nls_gpu_coll_a2a, nls_gpu_coll_ar, nls_gpu_coll_library};
static const nls_dist_gpu_transport nls_dist_p2p_tr = {"p2p", nls_dist_p2p_a2a, nls_dist_p2p_ar, nls_dist_p2p_library};
static const nls_dist_gpu_transport nls_dist_staged = {"staged", nls_dist_staged_a2a, nls_dist_staged_ar,
                                                       nls_dist_staged_library};

/* The transport for GPU tensors (see above), chosen the first time it is needed. With more than one rank, every rank
   says what it can use and all take the best that every rank can. */
static const nls_dist_gpu_transport *nls_dist_gpu_tr;
static const nls_dist_gpu_transport *nls_dist_gpu(void) {
    if (nls_dist_gpu_tr) return nls_dist_gpu_tr;
    const char *v = getenv("NLS_DIST_GPU");
    if (v && *v && strcmp(v, "auto") != 0) {
        if (strcmp(v, "nccl") == 0) nls_dist_gpu_tr = &nls_dist_nccl;
        else if (strcmp(v, "p2p") == 0) nls_dist_gpu_tr = &nls_dist_p2p_tr;
        else if (strcmp(v, "staged") == 0) nls_dist_gpu_tr = &nls_dist_staged;
        else nls_dist_stop("NLS_DIST_GPU is %s; the GPU transports are auto, p2p, staged and nccl", v);
        if (nls_dist_gpu_tr == &nls_dist_p2p_tr && nls_dist.world > 1 && nls_dist.net)
            nls_dist_stop("NLS_DIST_GPU is p2p, which shares GPU memory on one machine; with NLS_DIST_ADDR use staged "
                          "or nccl");
        if (nls_dist_gpu_tr == &nls_dist_p2p_tr && nls_dist.world > 1) {
            const char *why = nls_gpu_share_why(nls_dist.local);
            if (why) nls_dist_stop("NLS_DIST_GPU is p2p, but %s; use staged", why);
        }
        return nls_dist_gpu_tr;
    }
    /* 2: NCCL, 1: GPU memory can be shared, 0: neither */
    int can = 0;
    if (nls_dist.world > 1 && nls_gpu_load() && nls_nccl_load()) can = 2;
    else if (nls_dist.world > 1 && !nls_dist.net && !nls_gpu_share_why(nls_dist.local)) can = 1;
    if (nls_dist.world > 1 && nls_dist.net) {
        nls_dist_enter(NLS_DIST_PICK, 0, NULL);
        int64_t mine = can, all[NLS_DIST_MAX];
        nls_dist_net_gather(&mine, 8, all, "choosing the GPU transport");
        for (int r = 0; r < nls_dist.world; r++) if (all[r] < can) can = (int)all[r];
    } else if (nls_dist.world > 1) {
        __atomic_store_n(&nls_dist.ctl->gpu_can[nls_dist.rank], 1 + can, __ATOMIC_RELEASE);
        nls_dist_enter(NLS_DIST_PICK, 0, NULL);
        for (int r = 0; r < nls_dist.world; r++) {
            int c = (int)__atomic_load_n(&nls_dist.ctl->gpu_can[r], __ATOMIC_ACQUIRE) - 1;
            if (c < can) can = c;
        }
        nls_dist_barrier_in("choosing the GPU transport");
    }
    nls_dist_gpu_tr = can == 2 ? &nls_dist_nccl : can == 1 ? &nls_dist_p2p_tr : &nls_dist_staged;
    return nls_dist_gpu_tr;
}
#endif

/* -- all_to_all ------------------------------------------------------------------------------------------------------ */
static nls_tensor *nls_dist_a2a(nls_tensor *t, int dtype) {
    nls_dist_need();
    if (t->dtype != dtype) nls_dist_stop("all_to_all was given a Tensor<%s> as a Tensor<%s>", nls_dtype_name[t->dtype], nls_dtype_name[dtype]);
    int n = nls_dist.world;
    if (t->ndim == 0) nls_dist_stop("all_to_all splits axis 0 of the tensor into %d blocks; this tensor has no axes", n);
    if (t->shape[0] % n != 0)
        nls_dist_stop("all_to_all splits axis 0 into %d equal blocks, one per rank, but it has %lld rows",
                      n, (long long)t->shape[0]);
    if (nls_dtype_size[dtype] == 0) nls_dist_stop("all_to_all does not take packed 4-bit tensors yet");
    if (t->dev != NLS_DEV_CPU) {
#ifdef NLS_GPU_RUNTIME
        if (n > 1 && !getenv("NLS_DIST_NOCHECK")) nls_dist_enter(NLS_DIST_A2A, 0, t);
        else nls_dist.seq++;
        return nls_dist_gpu()->a2a(t, nls_dist.rank, n, nls_dist.local, nls_dist_share);
#else
        nls_dist_stop("all_to_all was given a tensor on a GPU in a program without the GPU runtime");
#endif
    }
    nls_tensor *c = nls_t_contiguous(t, 0);
    nls_tensor *out = nls_t_new(dtype, t->ndim, t->shape, 0, 0);
    size_t total = (size_t)t->numel * (size_t)nls_dtype_size[dtype];
    if (n == 1 || total == 0) {
        memcpy(nls_tdata(out), nls_tdata(c), total);
        if (n > 1) nls_dist_enter(NLS_DIST_A2A, 0, t);   /* still in step with the others */
    } else {
        nls_dist_cpu()->a2a(t, nls_tdata(c), nls_tdata(out), total, 0);
    }
    nls_t_release(c);
    return out;
}
nls_tensor *nls_dist_a2a_f32(nls_tensor *t) { return nls_dist_a2a(t, NLS_F32); }
nls_tensor *nls_dist_a2a_f64(nls_tensor *t) { return nls_dist_a2a(t, NLS_F64); }
nls_tensor *nls_dist_a2a_i32(nls_tensor *t) { return nls_dist_a2a(t, NLS_I32); }
nls_tensor *nls_dist_a2a_i64(nls_tensor *t) { return nls_dist_a2a(t, NLS_I64); }
nls_tensor *nls_dist_a2a_f16(nls_tensor *t) { return nls_dist_a2a(t, NLS_F16); }
nls_tensor *nls_dist_a2a_bf16(nls_tensor *t) { return nls_dist_a2a(t, NLS_BF16); }
nls_tensor *nls_dist_a2a_f8e4m3(nls_tensor *t) { return nls_dist_a2a(t, NLS_F8E4M3); }
nls_tensor *nls_dist_a2a_f8e5m2(nls_tensor *t) { return nls_dist_a2a(t, NLS_F8E5M2); }
nls_tensor *nls_dist_a2a_i8(nls_tensor *t) { return nls_dist_a2a(t, NLS_I8); }
nls_tensor *nls_dist_a2a_u8(nls_tensor *t) { return nls_dist_a2a(t, NLS_U8); }

/* -- all_reduce ------------------------------------------------------------------------------------------------------ */
static inline double nls_dist_fred(int red, double a, double b) {
    if (a != a || b != b) return a != a ? a : b;  /* NaN wins, as in max() and min() on tensors */
    if (red == NLS_DIST_SUM) return a + b;
    if (red == NLS_DIST_MAXOP) return a > b ? a : b;
    return a < b ? a : b;
}
static inline float nls_dist_fred32(int red, float a, float b) {
    if (a != a || b != b) return a != a ? a : b;
    if (red == NLS_DIST_SUM) return a + b;
    if (red == NLS_DIST_MAXOP) return a > b ? a : b;
    return a < b ? a : b;
}
static inline int64_t nls_dist_ired(int red, int64_t a, int64_t b, int64_t lo, int64_t hi, int dtype) {
    if (red == NLS_DIST_MAXOP) return a > b ? a : b;
    if (red == NLS_DIST_MINOP) return a < b ? a : b;
    int64_t s;
    if (__builtin_add_overflow(a, b, &s) || s < lo || s > hi)
        nls_dist_stop("integer overflow in all_reduce (sum) of a Tensor<%s>", nls_dtype_name[dtype]);
    return s;
}

/* Combine elements [lo, hi) of every rank's block into this rank's block, in rank order. */
/* dst[i] = src[0][i] red src[1][i] red ..., in rank order, for count elements. */
static void nls_dist_reduce_into(int dtype, int red, unsigned char *dst, unsigned char *const *src, int64_t count) {
    int n = nls_dist.world;
    unsigned char *mine = dst;
    for (int64_t i = 0; i < count; i++) {
        switch (dtype) {
        case NLS_F32: {
            float a = ((float *)src[0])[i];
            for (int r = 1; r < n; r++) a = nls_dist_fred32(red, a, ((float *)src[r])[i]);
            ((float *)mine)[i] = a;
            break;
        }
        case NLS_F64: {
            double a = ((double *)src[0])[i];
            for (int r = 1; r < n; r++) a = nls_dist_fred(red, a, ((double *)src[r])[i]);
            ((double *)mine)[i] = a;
            break;
        }
        case NLS_I32: {
            int64_t a = ((int32_t *)src[0])[i];
            for (int r = 1; r < n; r++) a = nls_dist_ired(red, a, ((int32_t *)src[r])[i], INT32_MIN, INT32_MAX, dtype);
            ((int32_t *)mine)[i] = (int32_t)a;
            break;
        }
        case NLS_I64: {
            int64_t a = ((int64_t *)src[0])[i];
            for (int r = 1; r < n; r++) a = nls_dist_ired(red, a, ((int64_t *)src[r])[i], INT64_MIN, INT64_MAX, dtype);
            ((int64_t *)mine)[i] = a;
            break;
        }
        default: {                                 /* f16, bf16: worked out in f32, rounded once */
            float a = nls_tdec(dtype, ((uint16_t *)src[0])[i]);
            for (int r = 1; r < n; r++) a = nls_dist_fred32(red, a, nls_tdec(dtype, ((uint16_t *)src[r])[i]));
            int bad = 0;
            ((uint16_t *)mine)[i] = (uint16_t)nls_tenc_f(dtype, a, &bad);
            break;
        }
        }
    }
}

static nls_tensor *nls_dist_ar(nls_tensor *t, int64_t red, int dtype) {
    nls_dist_need();
    if (t->dtype != dtype) nls_dist_stop("all_reduce was given a Tensor<%s> as a Tensor<%s>", nls_dtype_name[t->dtype], nls_dtype_name[dtype]);
    if (red < 0 || red > NLS_DIST_MINOP) nls_dist_stop("all_reduce: unknown operation %lld", (long long)red);
    int n = nls_dist.world;
    if (t->dev != NLS_DEV_CPU) {
#ifdef NLS_GPU_RUNTIME
        if (n > 1 && !getenv("NLS_DIST_NOCHECK")) nls_dist_enter(NLS_DIST_AR, (int)red, t);
        else nls_dist.seq++;
        return nls_dist_gpu()->ar(t, (int)red, nls_dist.rank, n, nls_dist.local, nls_dist_share);
#else
        nls_dist_stop("all_reduce was given a tensor on a GPU in a program without the GPU runtime");
#endif
    }
    nls_tensor *c = nls_t_contiguous(t, 0);
    nls_tensor *out = nls_t_new(dtype, t->ndim, t->shape, 0, 0);
    size_t total = (size_t)t->numel * (size_t)nls_dtype_size[dtype];
    if (n == 1 || total == 0) {
        memcpy(nls_tdata(out), nls_tdata(c), total);
        if (n > 1) nls_dist_enter(NLS_DIST_AR, (int)red, t);
    } else {
        nls_dist_cpu()->ar(t, nls_tdata(c), nls_tdata(out), t->numel, dtype, (int)red, 0);
    }
    nls_t_release(c);
    return out;
}
nls_tensor *nls_dist_ar_f32(nls_tensor *t, int64_t red) { return nls_dist_ar(t, red, NLS_F32); }
nls_tensor *nls_dist_ar_f64(nls_tensor *t, int64_t red) { return nls_dist_ar(t, red, NLS_F64); }
nls_tensor *nls_dist_ar_i32(nls_tensor *t, int64_t red) { return nls_dist_ar(t, red, NLS_I32); }
nls_tensor *nls_dist_ar_i64(nls_tensor *t, int64_t red) { return nls_dist_ar(t, red, NLS_I64); }
nls_tensor *nls_dist_ar_f16(nls_tensor *t, int64_t red) { return nls_dist_ar(t, red, NLS_F16); }
nls_tensor *nls_dist_ar_bf16(nls_tensor *t, int64_t red) { return nls_dist_ar(t, red, NLS_BF16); }

/* The library behind GPU collectives on this machine: "" when the program has no GPU runtime. */
nls_str *nls_dist_gpu_library(void) {
#ifdef NLS_GPU_RUNTIME
    /* Before the first GPU collective the ranks have not chosen yet, and choosing takes all of them: say what this
       rank would bring (NCCL's version, or why it is not there). */
    const char *s = nls_dist_gpu_tr ? nls_dist_gpu_tr->library() : nls_gpu_coll_library();
    return nls_str_make(s, (long)strlen(s));
#else
    return nls_empty();
#endif
}
