/* A std.dist transport plugin for tests/cases/collectives/plugin.nlt (src/neuralese/runtime/nls_dist_plugin.h): every collective gathers each
   rank's whole input over the group's control connections and picks out or combines what this rank gets. Slow, and
   simple enough to be plainly right, so the tests check the interface and not an algorithm.
   PLUGIN_REFUSE=1 makes it refuse to start and PLUGIN_VERSION=N makes it claim interface version N. */
#include <stdlib.h>
#include <string.h>

#include "nls_dist_plugin.h"

static const nls_dist_host *H;

static void a2a(const void *in, void *out, size_t total) {
    int n = H->world, r = H->rank;
    size_t b = total / (size_t)n;
    unsigned char *all = (unsigned char *)malloc(total * (size_t)n + 1);
    H->gather(in, total, all, "all_to_all (gather plugin)");
    for (int j = 0; j < n; j++) memcpy((unsigned char *)out + (size_t)j * b, all + (size_t)j * total + (size_t)r * b, b);
    free(all);
}

static void ar(const void *in, void *out, int64_t numel, int dtype, int red) {
    int n = H->world;
    size_t bytes = (size_t)numel * H->elem_size(dtype);
    unsigned char *all = (unsigned char *)malloc(bytes * (size_t)n + 1);
    unsigned char **src = (unsigned char **)malloc(sizeof *src * (size_t)n);
    H->gather(in, bytes, all, "all_reduce (gather plugin)");
    for (int j = 0; j < n; j++) src[j] = all + (size_t)j * bytes;
    H->reduce(dtype, red, (unsigned char *)out, src, numel);
    free(src);
    free(all);
}

static nls_dist_plugin plugin = {NLS_DIST_PLUGIN_VERSION, "gather", a2a, ar};

const nls_dist_plugin *nls_dist_plugin_open(const nls_dist_host *host) {
    H = host;
    if (getenv("PLUGIN_REFUSE")) host->stop("the gather transport was told not to start (PLUGIN_REFUSE)");
    if (getenv("PLUGIN_VERSION")) plugin.version = atoi(getenv("PLUGIN_VERSION"));
    return &plugin;
}
