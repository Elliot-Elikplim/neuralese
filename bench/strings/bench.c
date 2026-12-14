/* The same work as bench.nls in C: one buffer grown by doubling with realloc, each piece written with snprintf. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 100000;
    double best = 1e18;
    long size = 0;
    for (int run = 0; run < 3; run++) {
        double t0 = now_ms();
        char *s = NULL;
        long len = 0, cap = 0;
        char piece[64];
        for (long i = 0; i < n; i++) {
            int k = snprintf(piece, sizeof piece, "item %ld\n", i);
            if (len + k + 1 > cap) {
                cap = cap ? cap * 2 : 64;
                while (len + k + 1 > cap) cap *= 2;
                s = realloc(s, (size_t)cap);
                if (!s) return 1;
            }
            memcpy(s + len, piece, (size_t)k);
            len += k;
            s[len] = 0;
        }
        double t = now_ms() - t0;
        if (t < best) best = t;
        size = len;
        free(s);
    }
    printf("append_c %f\nsize %ld\n", best, size);
    return 0;
}
