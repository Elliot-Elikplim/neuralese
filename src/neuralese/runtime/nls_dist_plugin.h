/* nls_dist_plugin.h: transports for std.dist that live outside Neuralese (docs/decisions/0013-collectives.md).

   std.dist owns the group: who is in it, the check that every rank makes the same call, the barrier, the control
   connections over TCP. A transport only moves the bytes of a collective. Neuralese has shm (shared memory, one
   machine) and tcp built in; any other name in NLS_DIST_TRANSPORT is a plugin, a shared library that std.dist opens
   when the first collective runs:

     NLS_DIST_PLUGIN, a path, when it is set, or else libnls_dist_NAME.so found the usual way (LD_LIBRARY_PATH, the
     system's library directories).

   The library exports one function, nls_dist_plugin_open, which std.dist calls once per process with the host table
   below and which returns the transport's table, or NULL after calling host->stop with the reason. A plugin is
   written against this header only: it does not include the rest of the runtime.

   Every rank must name the same transport. The collectives are called on every rank in the same order, after the
   call check, with CPU memory (GPU tensors reach a plugin through the staged GPU transport, which copies them to the
   host). Results must be the same bits on every rank; the built-in transports combine all_reduce in rank order, so
   a plugin that does too gives the same results as they do. */
#ifndef NLS_DIST_PLUGIN_H
#define NLS_DIST_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#define NLS_DIST_PLUGIN_VERSION 1

/* Element types (the dtype of all_reduce), as std.dist's tensors number them. */
enum {
    NLS_DIST_PLUGIN_F32 = 0, NLS_DIST_PLUGIN_F64 = 1, NLS_DIST_PLUGIN_I32 = 2, NLS_DIST_PLUGIN_I64 = 3
    /* f16, bf16 and the narrow types follow; elem_size gives any type's size in bytes */
};
/* Reductions (the red of all_reduce). */
enum { NLS_DIST_PLUGIN_SUM = 0, NLS_DIST_PLUGIN_MAX = 1, NLS_DIST_PLUGIN_MIN = 2 };

/* Send sn bytes to rank `to` and receive rn bytes from rank `from`, both at once. */
typedef void (*nls_dist_plugin_pair)(int to, const unsigned char *sp, size_t sn, int from, unsigned char *rp,
                                     size_t rn, const char *what);

/* What std.dist gives a plugin. Fields are fixed for a version; later versions only add fields at the end. */
typedef struct nls_dist_host {
    int version;                  /* NLS_DIST_PLUGIN_VERSION of the runtime */
    int rank, world;              /* this rank and the group's size */
    int net;                      /* 1 when the ranks have TCP connections (NLS_DIST_ADDR) */
    size_t chunk;                 /* NLS_DIST_CHUNK, the same on every rank */
    double timeout;               /* NLS_DIST_TIMEOUT in seconds */
    /* Stop every rank of the group with this message, as std.dist's own errors do. Does not return. */
    void (*stop)(const char *msg);
    /* Every rank's n bytes, in rank order, into all (world * n bytes), over the control connections. Every rank calls
       it together. Needs net. */
    void (*gather)(const void *mine, size_t n, void *all, const char *what);
    /* Swap n bytes with every other rank at once: send[j] goes to rank j and recv[j] comes from it (entries for this
       rank are ignored). Every rank calls it together. Needs net. For setting up connections, not for data. */
    void (*swap)(const void *const *send, void *const *recv, size_t n, const char *what);
    /* 1 when rank j's control connection has closed (it ended), so a plugin waiting on its own links can say so. */
    int (*gone)(int j);
    double (*now)(void);          /* seconds, monotonic */
    size_t (*elem_size)(int dtype);
    /* dst = src[0] op src[1] op ... op src[world - 1], element by element in rank order, with std.dist's rules (f16
       and bf16 combined in f32 and rounded once, NaN wins max and min, an integer sum that overflows stops). */
    void (*reduce)(int dtype, int red, unsigned char *dst, unsigned char *const *src, int64_t count);
    /* The pairwise algorithms of the tcp transport, run over a plugin's own pair function: all_to_all in world - 1
       steps, and all_reduce as a rank-ordered reduce-scatter and all-gather in pieces of chunk bytes. */
    void (*pairwise_all_to_all)(nls_dist_plugin_pair pair, const void *in, void *out, size_t total);
    void (*pairwise_all_reduce)(nls_dist_plugin_pair pair, const void *in, void *out, int64_t numel, int dtype,
                                int red);
} nls_dist_host;

/* What a plugin gives std.dist. */
typedef struct nls_dist_plugin {
    int version;                  /* NLS_DIST_PLUGIN_VERSION the plugin was built with */
    const char *name;
    /* out block j = rank j's block for this rank; in and out hold `total` bytes in world equal blocks. */
    void (*all_to_all)(const void *in, void *out, size_t total);
    /* out = every rank's in, combined element by element. */
    void (*all_reduce)(const void *in, void *out, int64_t numel, int dtype, int red);
} nls_dist_plugin;

typedef const nls_dist_plugin *(*nls_dist_plugin_open_fn)(const nls_dist_host *host);
#define NLS_DIST_PLUGIN_SYMBOL "nls_dist_plugin_open"

#endif
