/* The same work as bench.nls in C stdio: fputs per line, getline, getline keeping every line, and a 64 KiB
   fread/fwrite copy. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(int argc, char **argv) {
    const char *dir = argv[1];
    long n = atol(argv[2]);
    char p[4096], q[4096], buf[128];
    snprintf(p, sizeof p, "%s/lines.txt", dir);
    snprintf(q, sizeof q, "%s/copy.txt", dir);
    double best_w = 1e18, best_r = 1e18, best_c = 1e18, best_k = 1e18;
    long check = 0;
    static char chunk[65536];
    for (int run = 0; run < 5; run++) {
        double t0 = now_ms();
        FILE *f = fopen(p, "w");
        for (long i = 0; i < n; i++) { snprintf(buf, sizeof buf, "line %ld of the benchmark text\n", i); fputs(buf, f); }
        fclose(f);
        double t = now_ms() - t0; if (t < best_w) best_w = t;
        t0 = now_ms();
        f = fopen(p, "r");
        char *line = NULL; size_t cap = 0; ssize_t len; long total = 0;
        while ((len = getline(&line, &cap, f)) > 0) { if (line[len - 1] == '\n') len--; total += len; }
        free(line); fclose(f);
        t = now_ms() - t0; if (t < best_r) best_r = t;
        check = total;
        /* every line kept: getline, then a malloc'd copy of each line in a growing array, all freed at the end */
        t0 = now_ms();
        f = fopen(p, "r");
        line = NULL; cap = 0; total = 0;
        long nk = 0, capk = 1024;
        char **kept = malloc((size_t)capk * sizeof *kept);
        while ((len = getline(&line, &cap, f)) > 0) {
            if (line[len - 1] == '\n') len--;
            if (nk == capk) { capk *= 2; kept = realloc(kept, (size_t)capk * sizeof *kept); }
            kept[nk] = malloc((size_t)len + 1); memcpy(kept[nk], line, (size_t)len); kept[nk][len] = 0; nk++;
        }
        free(line); fclose(f);
        for (long i = 0; i < nk; i++) { total += (long)strlen(kept[i]); free(kept[i]); }
        free(kept);
        t = now_ms() - t0; if (t < best_k) best_k = t;
        if (total != check) printf("mismatch\n");
        t0 = now_ms();
        FILE *a = fopen(p, "rb"), *b = fopen(q, "wb");
        size_t k;
        while ((k = fread(chunk, 1, sizeof chunk, a)) > 0) fwrite(chunk, 1, k, b);
        fclose(a); fclose(b);
        t = now_ms() - t0; if (t < best_c) best_c = t;
    }
    printf("write_c %f\nread_c %f\nkeep_c %f\ncopy_c %f\nchars %ld\n", best_w, best_r, best_k, best_c, check);
    return 0;
}
