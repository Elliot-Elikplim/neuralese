/* Neuralese system runtime: files, the operating system, sockets. Added to a program that declares extern
   functions (the standard library's std.fs, std.os, std.http do). Linux and other POSIX systems; the event loop
   uses epoll on Linux.

   Calling convention for extern functions: arguments are borrowed, results are owned (a new count). A call that
   fails returns an empty value and leaves a message for nls_sys_error(), which returns it and clears it; the
   standard library turns that into a Result. */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/epoll.h>
#include <sys/prctl.h>
#endif

static _Thread_local char nls_err_msg[512];     /* errors and statuses are per thread */
static _Thread_local int nls_err_on;
static _Thread_local int64_t nls_io_st;              /* last nls_io_read: 0 data, 1 would block, 2 closed, 3 error */
static _Thread_local int64_t nls_run_status;

static void nls_fail(const char *what, const char *detail) {
    snprintf(nls_err_msg, sizeof nls_err_msg, "%s%s%s", what, detail ? ": " : "", detail ? detail : "");
    nls_err_on = 1;
}
static void nls_fail_errno(const char *what) { nls_fail(what, strerror(errno)); }
static nls_str *nls_empty(void) { return nls_str_make("", 0); }

/* a NUL-terminated copy of a Neuralese string, for the C library (strings may hold zero bytes) */
static char *nls_cstr(nls_str *s) {
    char *c = (char *)nls_malloc((size_t)s->len + 1);   /* freed with free() by the callers below */
    memcpy(c, s->data, (size_t)s->len); c[s->len] = 0;
    return c;
}

nls_str *nls_sys_error(void) {
    if (!nls_err_on) return nls_empty();
    nls_err_on = 0;
    return nls_str_make(nls_err_msg, (long)strlen(nls_err_msg));
}

/* -- bytes -------------------------------------------------------------------------------------------------- */
nls_str *nls_str_join(nls_list *parts, nls_str *sep) {   /* one allocation for the whole result */
    long n = 0;
    nls_str **ps = (nls_str **)parts->data;
    for (long i = 0; i < parts->len; i++) n += ps[i]->len;
    if (parts->len > 1) n += sep->len * (parts->len - 1);
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)n + 1);
    r->rc = 1; r->len = n; r->hash = 0;
    char *w = r->data;
    for (long i = 0; i < parts->len; i++) {
        if (i && sep->len) { memcpy(w, sep->data, (size_t)sep->len); w += sep->len; }
        long k = ps[i]->len; const char *src = ps[i]->data;
        if (k <= 16) { for (long j = 0; j < k; j++) w[j] = src[j]; }   /* short pieces: no call to memcpy */
        else memcpy(w, src, (size_t)k);
        w += k;
    }
    *w = 0;
    return r;
}
/* Index of the first " or \\ or control byte at or after i, looking at 8 bytes at a time while none is there. */
static inline long nls_json_plain(const unsigned char *d, long i, long n) {
    const uint64_t ones = 0x0101010101010101ULL, highs = 0x8080808080808080ULL;
    while (i + 8 <= n) {
        uint64_t x, q, b;
        memcpy(&x, d + i, 8);
        q = x ^ (ones * '"');
        b = x ^ (ones * '\\');
        if ((((q - ones) & ~q) | ((b - ones) & ~b) | ((x - ones * 0x20) & ~x)) & highs) break;
        i += 8;
    }
    while (i < n && d[i] >= 0x20 && d[i] != '"' && d[i] != '\\') i++;
    return i;
}
int64_t nls_json_scan(nls_str *s, int64_t i) {    /* index of the first " or \\ or control byte at or after i */
    return nls_json_plain((const unsigned char *)s->data, (long)i, s->len);
}
int64_t nls_json_ws(nls_str *s, int64_t i) {      /* index of the first byte at or after i that is not JSON space */
    const unsigned char *d = (const unsigned char *)s->data;
    while (i < s->len && (d[i] == ' ' || d[i] == '\n' || d[i] == '\r' || d[i] == '\t')) i++;
    return i;
}
int64_t nls_json_int(nls_str *s, int64_t a, int64_t b) {   /* the int written in s[a..b], already checked to fit */
    const unsigned char *d = (const unsigned char *)s->data;
    int neg = d[a] == '-';
    uint64_t v = 0;
    for (int64_t p = a + neg; p < b; p++) v = v * 10 + (uint64_t)(d[p] - '0');
    return neg ? (int64_t)(0 - v) : (int64_t)v;
}
double nls_json_float(nls_str *s, int64_t a, int64_t b) { /* the number written in s[a..b], already checked */
    static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                                 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const unsigned char *d = (const unsigned char *)s->data;
    int64_t p = a;
    int neg = d[p] == '-';
    if (neg) p++;
    uint64_t m = 0;
    int nd = 0, frac = 0, exact = 1;
    for (; p < b && d[p] >= '0' && d[p] <= '9'; p++) { if (nd < 19) { m = m * 10 + (uint64_t)(d[p] - '0'); if (m) nd++; } else exact = 0; }
    if (p < b && d[p] == '.') {
        for (p++; p < b && d[p] >= '0' && d[p] <= '9'; p++) {
            if (nd < 19) { m = m * 10 + (uint64_t)(d[p] - '0'); if (m) nd++; frac++; } else exact = 0;
        }
    }
    int64_t e = 0;
    if (p < b) {                                      /* e or E */
        int eneg = 0;
        p++;
        if (d[p] == '+' || d[p] == '-') { eneg = d[p] == '-'; p++; }
        for (; p < b; p++) { if (e < 100000) e = e * 10 + (d[p] - '0'); }
        if (eneg) e = -e;
    }
    e -= frac;
    /* m and 10^|e| are both exact doubles here, so one multiply or divide rounds correctly */
    if (exact && m < (1ULL << 53) && e >= -22 && e <= 22) {
        double v = (double)m;
        v = e < 0 ? v / p10[-e] : v * p10[e];
        return neg ? -v : v;
    }
    char buf[128];
    long n = (long)(b - a);
    char *t = n < (long)sizeof buf ? buf : (char *)nls_malloc((size_t)n + 1);
    memcpy(t, s->data + a, (size_t)n); t[n] = 0;
    double v = strtod(t, NULL);
    if (t != buf) free(t);
    return v;
}
/* s[a..b] as a str, through a small cache of recent keys: a key seen before comes back as the same str, already
   hashed, instead of a new copy. The cache is a list of 256 strs that the reader owns. */
nls_str *nls_json_key(nls_list *cache, nls_str *s, int64_t a, int64_t b) {
    long n = (long)(b - a);
    const char *d = s->data + a;
    if (!cache || n > 32 || cache->len < 256) return nls_str_make(d, n);
    uint64_t h = (uint64_t)n * 0x9e3779b97f4a7c15ULL, w = 0;    /* the slot: from the length and up to 16 bytes */
    if (n >= 8) { memcpy(&w, d, 8); h ^= w; memcpy(&w, d + n - 8, 8); h = (h ^ w) * 0xbf58476d1ce4e5b9ULL; }
    else { memcpy(&w, d, (size_t)n); h = (h ^ w) * 0xbf58476d1ce4e5b9ULL; }
    nls_str **slot = (nls_str **)(cache->data + (long)(h >> 56) * cache->esz);
    nls_str *k = *slot;
    if (k->len == n) {
        long i = 0;
        while (i < n && k->data[i] == d[i]) i++;
        if (i == n) return nls_str_retain(k);
    }
    nls_str *r = nls_str_make(d, n);
    nls_str_hash(r);
    nls_str_release(k);
    *slot = r;
    return nls_str_retain(r);
}
nls_str *nls_json_quote(nls_str *s) {                    /* s as a JSON string literal, quotes included */
    static const char hex[] = "0123456789abcdef";
    long n = 2, i = 0;
    while (i < s->len && (unsigned char)s->data[i] >= 0x20 && s->data[i] != '"' && s->data[i] != '\\') i++;
    if (i == s->len) {                                   /* nothing to escape, the usual case: one copy */
        nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)s->len + 3);
        r->rc = 1; r->len = s->len + 2; r->hash = 0;
        r->data[0] = '"'; memcpy(r->data + 1, s->data, (size_t)s->len); r->data[s->len + 1] = '"'; r->data[s->len + 2] = 0;
        return r;
    }
    for (i = 0; i < s->len; i++) {
        unsigned char c = (unsigned char)s->data[i];
        n += (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f') ? 2 : c < 0x20 ? 6 : 1;
    }
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)n + 1);
    r->rc = 1; r->len = n; r->hash = 0;
    char *w = r->data;
    *w++ = '"';
    for (i = 0; i < s->len; i++) {
        unsigned char c = (unsigned char)s->data[i];
        switch (c) {
        case '"': *w++ = '\\'; *w++ = '"'; break;
        case '\\': *w++ = '\\'; *w++ = '\\'; break;
        case '\n': *w++ = '\\'; *w++ = 'n'; break;
        case '\r': *w++ = '\\'; *w++ = 'r'; break;
        case '\t': *w++ = '\\'; *w++ = 't'; break;
        case '\b': *w++ = '\\'; *w++ = 'b'; break;
        case '\f': *w++ = '\\'; *w++ = 'f'; break;
        default:
            if (c < 0x20) { *w++ = '\\'; *w++ = 'u'; *w++ = '0'; *w++ = '0'; *w++ = hex[c >> 4]; *w++ = hex[c & 15]; }
            else *w++ = (char)c;
        }
    }
    *w++ = '"'; *w = 0;
    return r;
}
/* JSON written straight into a bytes buffer (std.json's writer): no string is made per value. */
void nls_json_put_str(nls_bytes *b, nls_str *s) {        /* s as a JSON string literal, quotes included */
    static const char hex[] = "0123456789abcdef";
    const unsigned char *d = (const unsigned char *)s->data;
    long n = s->len, i = 0;
    nls_bytes_reserve(b, n + 2);
    unsigned char *w = b->data + b->len;
    *w++ = '"';
    if (n <= 32) {                                   /* short, the usual case: copy while checking */
        for (; i < n; i++) {
            unsigned char c = d[i];
            if (c < 0x20 || c == '"' || c == '\\') break;
            w[i] = c;
        }
        w += i;
        if (i == n) { *w++ = '"'; b->len = (long)(w - b->data); return; }
    }
    for (;;) {
        long from = i;
        i = nls_json_plain(d, i, n);
        memcpy(w, d + from, (size_t)(i - from)); w += i - from;
        if (i == n) break;
        unsigned char c = d[i++];
        long at = (long)(w - b->data);
        b->len = at;
        nls_bytes_reserve(b, 6 + (n - i) + 1);                /* the escape, the rest unescaped, the closing quote */
        w = b->data + at;
        *w++ = '\\';
        switch (c) {
        case '"': *w++ = '"'; break;
        case '\\': *w++ = '\\'; break;
        case '\n': *w++ = 'n'; break;
        case '\r': *w++ = 'r'; break;
        case '\t': *w++ = 't'; break;
        case '\b': *w++ = 'b'; break;
        case '\f': *w++ = 'f'; break;
        default: *w++ = 'u'; *w++ = '0'; *w++ = '0'; *w++ = (unsigned char)hex[c >> 4]; *w++ = (unsigned char)hex[c & 15];
        }
    }
    *w++ = '"';
    b->len = (long)(w - b->data);
}
void nls_json_put_int(nls_bytes *b, int64_t x) {
    char buf[24]; char *e = buf + sizeof buf, *p = nls_int_text(x, e);
    nls_bytes_extend_raw(b, p, (long)(e - p));
}
void nls_json_put_float(nls_bytes *b, double x) {        /* JSON has no NaN or infinity: null, as JavaScript writes */
    if (!isfinite(x)) { nls_bytes_extend_raw(b, "null", 4); return; }
    char out[64];
    nls_bytes_extend_raw(b, out, nls_float_text(x, out));
}
void nls_json_put_raw(nls_bytes *b, nls_str *s) { nls_bytes_extend_raw(b, s->data, s->len); }
/* The buffer's contents as a str, without checking UTF-8: the writer only adds valid str text and ASCII. */
nls_str *nls_json_text(nls_bytes *b) { return nls_str_make((const char *)b->data, b->len); }

nls_str *nls_str_from_bytes(nls_list *b) {
    nls_str *r = (nls_str *)nls_alloc(sizeof(nls_str) + (size_t)b->len + 1);
    r->rc = 1; r->len = b->len; r->hash = 0;
    for (long i = 0; i < b->len; i++) r->data[i] = (char)(*(int64_t *)(b->data + i * b->esz) & 255);
    r->data[r->len] = 0;
    return r;
}

/* -- files -------------------------------------------------------------------------------------------------- */
nls_str *nls_fs_read(nls_str *path) {
    char *p = nls_cstr(path);
    FILE *f = fopen(p, "rb");
    if (!f) { nls_fail_errno(p); free(p); return nls_empty(); }
    nls_sb b = {0}; char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) nls_sb_add(&b, buf, (long)n);
    if (ferror(f)) { nls_fail_errno(p); fclose(f); free(b.p); free(p); return nls_empty(); }
    fclose(f); free(p);
    return nls_sb_done(&b);
}
#define NLS_LINES_BUF 65536
/* A line for nls_fs_read_lines: the bytes without any "\r". */
static void nls_push_line(nls_list *l, const char *p, long n) {
    nls_str *line = nls_str_make(p, n);
    if (memchr(p, '\r', (size_t)n)) {
        long w = 0;
        for (long k = 0; k < n; k++) if (p[k] != '\r') line->data[w++] = p[k];
        line->len = w; line->data[w] = 0;
    }
    nls_list_push(l, &line);
}
/* The file's lines for std.fs.read_lines, read 64 KiB at a time: each line without its "\n" and with every "\r" in
   it removed, and no empty last line after a final "\n". Only a line that crosses two reads is copied twice. */
nls_list *nls_fs_read_lines(nls_str *path) {
    nls_list *l = nls_list_new(sizeof(nls_str *), nls_drop_str);
    char *p = nls_cstr(path);
    int fd;
    do fd = open(p, O_RDONLY | O_CLOEXEC); while (fd < 0 && errno == EINTR);
    if (fd < 0) { nls_fail_errno(p); free(p); return l; }
    char *buf = (char *)nls_malloc(NLS_LINES_BUF);
    nls_sb part = {0};                         /* the start of a line that the last read cut off */
    for (;;) {
        ssize_t r = read(fd, buf, NLS_LINES_BUF);
        if (r == 0) break;
        if (r < 0) {
            if (errno == EINTR) continue;
            nls_fail_errno(p); close(fd); free(buf); free(part.p); free(p); return l;
        }
        long i = 0;
        char *nl;
        while ((nl = (char *)memchr(buf + i, '\n', (size_t)(r - i))) != NULL) {
            long e = (long)(nl - buf);
            if (part.len) {
                nls_sb_add(&part, buf + i, e - i);
                nls_push_line(l, part.p, part.len);
                part.len = 0;
            } else {
                nls_push_line(l, buf + i, e - i);
            }
            i = e + 1;
        }
        if (i < r) nls_sb_add(&part, buf + i, (long)r - i);
    }
    if (part.len) nls_push_line(l, part.p, part.len);
    close(fd); free(buf); free(part.p); free(p);
    return l;
}
int64_t nls_fs_write(nls_str *path, nls_str *data, bool append) {
    char *p = nls_cstr(path);
    FILE *f = fopen(p, append ? "ab" : "wb");
    if (!f) { nls_fail_errno(p); free(p); return -1; }
    size_t n = fwrite(data->data, 1, (size_t)data->len, f);
    if (n != (size_t)data->len || fclose(f) != 0) { nls_fail_errno(p); free(p); return -1; }
    free(p);
    return (int64_t)n;
}
bool nls_fs_exists(nls_str *path) { char *p = nls_cstr(path); struct stat st; bool r = stat(p, &st) == 0; free(p); return r; }
bool nls_fs_is_dir(nls_str *path) {
    char *p = nls_cstr(path); struct stat st; bool r = stat(p, &st) == 0 && S_ISDIR(st.st_mode); free(p); return r;
}
bool nls_fs_is_file(nls_str *path) {
    char *p = nls_cstr(path); struct stat st; bool r = stat(p, &st) == 0 && S_ISREG(st.st_mode); free(p); return r;
}
int64_t nls_fs_size(nls_str *path) {
    char *p = nls_cstr(path); struct stat st;
    if (stat(p, &st) != 0) { nls_fail_errno(p); free(p); return -1; }
    free(p); return (int64_t)st.st_size;
}
static int nls_cmp_names(const void *a, const void *b) { return nls_str_cmp(*(nls_str **)a, *(nls_str **)b); }
nls_list *nls_fs_list(nls_str *path) {                 /* names in a directory, sorted, without . and .. */
    nls_list *l = nls_list_new(sizeof(nls_str *), nls_drop_str);
    char *p = nls_cstr(path);
    DIR *d = opendir(p);
    if (!d) { nls_fail_errno(p); free(p); return l; }
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        nls_str *s = nls_str_make(e->d_name, (long)strlen(e->d_name)); nls_list_push(l, &s);
    }
    closedir(d); free(p);
    qsort(l->data, (size_t)l->len, sizeof(nls_str *), nls_cmp_names);
    return l;
}
int64_t nls_fs_mkdir(nls_str *path) {                  /* with the parents; an existing directory is fine */
    char *p = nls_cstr(path);
    for (char *q = p + 1; *q; q++) if (*q == '/') { *q = 0; mkdir(p, 0777); *q = '/'; }
    if (mkdir(p, 0777) != 0 && errno != EEXIST) { nls_fail_errno(p); free(p); return -1; }
    free(p); return 0;
}
int64_t nls_fs_remove(nls_str *path) {                 /* a file or an empty directory */
    char *p = nls_cstr(path);
    if (remove(p) != 0) { nls_fail_errno(p); free(p); return -1; }
    free(p); return 0;
}
int64_t nls_fs_rename(nls_str *from, nls_str *to) {
    char *a = nls_cstr(from), *b = nls_cstr(to);
    int r = rename(a, b);
    if (r != 0) nls_fail_errno(a);
    free(a); free(b); return r == 0 ? 0 : -1;
}
int64_t nls_fs_touch(nls_str *path) {                  /* sets an existing file's times to now */
    char *p = nls_cstr(path);
    if (utimensat(AT_FDCWD, p, NULL, 0) != 0) { nls_fail_errno(p); free(p); return -1; }
    free(p); return 0;
}

/* -- the operating system ----------------------------------------------------------------------------------- */
nls_list *nls_os_args(void) {
    nls_list *l = nls_list_new(sizeof(nls_str *), nls_drop_str);
    for (int i = 0; i < nls_argc; i++) { nls_str *s = nls_str_make(nls_argv[i], (long)strlen(nls_argv[i])); nls_list_push(l, &s); }
    return l;
}
bool nls_os_has_env(nls_str *name) { char *n = nls_cstr(name); bool r = getenv(n) != NULL; free(n); return r; }
nls_str *nls_os_env(nls_str *name) {
    char *n = nls_cstr(name); const char *v = getenv(n); free(n);
    return v ? nls_str_make(v, (long)strlen(v)) : nls_empty();
}
bool nls_os_set_env(nls_str *name, nls_str *value) {
    char *n = nls_cstr(name), *v = nls_cstr(value); bool r = setenv(n, v, 1) == 0; free(n); free(v); return r;
}
int64_t nls_os_time_ms(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000; }
int64_t nls_os_clock_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec; }
#ifdef NLS_TASKS
static bool nls_task_sleep(int64_t ms);
#endif
void nls_os_sleep_ms(int64_t ms) {
#ifdef NLS_TASKS
    if (nls_task_sleep(ms)) return;               /* with tasks on this thread: only the calling task sleeps */
#endif
    if (ms <= 0) return;
    struct timespec t = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000};
    while (nanosleep(&t, &t) != 0 && errno == EINTR) {}
}
int64_t nls_os_cpus(void) {                       /* the processors this process may run on (taskset, containers) */
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) { int n = CPU_COUNT(&set); if (n > 0) return n; }
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? n : 1;
}
int64_t nls_os_pid(void) { return (int64_t)getpid(); }
nls_str *nls_os_cwd(void) {                            /* the working directory; "" when it cannot be read */
    char buf[4096];
    if (!getcwd(buf, sizeof buf)) return nls_empty();
    return nls_str_make(buf, (long)strlen(buf));
}
nls_str *nls_os_run(nls_str *cmd) {                    /* a shell command's standard output; the exit code is kept */
    char *c = nls_cstr(cmd);
    fflush(stdout);
    FILE *f = popen(c, "r");
    if (!f) { nls_fail_errno(c); free(c); nls_run_status = -1; return nls_empty(); }
    nls_sb b = {0}; char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) nls_sb_add(&b, buf, (long)n);
    int st = pclose(f);
    nls_run_status = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    free(c);
    return nls_sb_done(&b);
}
int64_t nls_os_run_status(void) { return nls_run_status; }
int64_t nls_os_call(nls_str *cmd) {                     /* a shell command on this process's input and output */
    char *c = nls_cstr(cmd);
    fflush(stdout); fflush(stderr);
    int st = system(c);
    if (st == -1) { nls_fail_errno(c); free(c); return -1; }
    free(c);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}
/* Run a program without a shell and wait for it (std.os.exec): argv[0] is found on PATH as execvp does, env holds
   extra "NAME=value" entries and dir, when not "", is the working directory it starts in. With capture, input is
   written to its standard input, and its standard output and standard error are collected, in the order written,
   and returned; without, it shares this program's standard input, output and error. The exit code (128 + the signal
   when a signal ended it, 127 when it could not be started) is kept for nls_os_run_status. */
nls_str *nls_os_exec(nls_list *argv, nls_list *env, nls_str *dir, nls_str *input, bool capture) {
    nls_run_status = -1;
    if (argv->len == 0) { nls_fail("exec", "no program given"); return nls_empty(); }
    char **av = (char **)calloc((size_t)argv->len + 1, sizeof(char *));
    char **ev = (char **)calloc((size_t)env->len + 1, sizeof(char *));
    for (long i = 0; i < argv->len; i++) av[i] = nls_cstr(((nls_str **)argv->data)[i]);
    for (long i = 0; i < env->len; i++) ev[i] = nls_cstr(((nls_str **)env->data)[i]);
    char *d = nls_cstr(dir);
    int in[2] = {-1, -1}, out[2] = {-1, -1};
    nls_sb b = {0};
    pid_t pid = -1;
    if (capture && (pipe(in) != 0 || pipe(out) != 0)) { nls_fail_errno("pipe"); goto done; }
    fflush(stdout); fflush(stderr);
    pid = fork();
    if (pid == 0) {
        if (capture) {
            dup2(in[0], 0); dup2(out[1], 1); dup2(out[1], 2);
            close(in[0]); close(in[1]); close(out[0]); close(out[1]);
        }
        for (long i = 0; i < env->len; i++) putenv(ev[i]);
        if (d[0] && chdir(d) != 0) { fprintf(stderr, "cannot enter %s: %s\n", d, strerror(errno)); _exit(127); }
        execvp(av[0], av);
        fprintf(stderr, "cannot start %s: %s\n", av[0], strerror(errno));
        _exit(127);
    }
    if (pid < 0) { nls_fail_errno("fork"); goto done; }
    if (capture) {
        close(in[0]); in[0] = -1;
        close(out[1]); out[1] = -1;
        long sent = 0;
        if (input->len == 0) { close(in[1]); in[1] = -1; }
        else fcntl(in[1], F_SETFL, fcntl(in[1], F_GETFL) | O_NONBLOCK);
        void (*old)(int) = signal(SIGPIPE, SIG_IGN);
        char buf[65536];
        while (out[0] >= 0) {
            struct pollfd p[2] = {{out[0], POLLIN, 0}, {in[1], POLLOUT, 0}};
            if (poll(p, in[1] >= 0 ? 2 : 1, -1) < 0) { if (errno == EINTR) continue; break; }
            if (in[1] >= 0 && (p[1].revents & (POLLOUT | POLLERR | POLLHUP))) {
                ssize_t n = write(in[1], input->data + sent, (size_t)(input->len - sent));
                if (n > 0) sent += n;
                if ((n < 0 && errno != EAGAIN && errno != EINTR) || sent >= input->len) { close(in[1]); in[1] = -1; }
            }
            if (p[0].revents & (POLLIN | POLLERR | POLLHUP)) {
                ssize_t n = read(out[0], buf, sizeof buf);
                if (n > 0) nls_sb_add(&b, buf, (long)n);
                else if (n == 0 || (errno != EINTR && errno != EAGAIN)) { close(out[0]); out[0] = -1; }
            }
        }
        signal(SIGPIPE, old);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    nls_run_status = WIFEXITED(st) ? WEXITSTATUS(st) : WIFSIGNALED(st) ? 128 + WTERMSIG(st) : -1;
done:
    for (int k = 0; k < 2; k++) {
        if (in[k] >= 0) close(in[k]);
        if (out[k] >= 0) close(out[k]);
    }
    for (long i = 0; i < argv->len; i++) free(av[i]);
    for (long i = 0; i < env->len; i++) free(ev[i]);
    free(av); free(ev); free(d);
    if (pid <= 0) { free(b.p); return nls_empty(); }
    return nls_sb_done(&b);
}
/* The operating system the program runs on, as std.os.platform names it. */
nls_str *nls_os_platform(void) {
#if defined(_WIN32)
    const char *p = "windows";
#elif defined(__APPLE__)
    const char *p = "macos";
#elif defined(__linux__)
    const char *p = "linux";
#elif defined(__FreeBSD__)
    const char *p = "freebsd";
#else
    const char *p = "unix";
#endif
    return nls_str_make(p, (long)strlen(p));
}
/* n worker processes in all: returns 0 in the caller and 1..n-1 in the children (which stop when it stops) */
int64_t nls_os_fork_workers(int64_t n) {
    fflush(stdout); fflush(stderr);
    for (int64_t i = 1; i < n; i++) {
        pid_t pid = fork();
        if (pid == 0) {
#ifdef __linux__
            prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
            return i;
        }
        if (pid < 0) { nls_fail_errno("fork"); return 0; }
    }
    return 0;
}

/* Start a program with extra environment entries ("NAME=value"); returns its process id, or -1 (see nls_sys_error).
   The program is found on PATH as execvp does. It is sent SIGTERM if the starting process ends first (Linux). */
int64_t nls_os_spawn(nls_list *argv, nls_list *env) {
    if (argv->len == 0) { nls_fail("spawn", "no program given"); return -1; }
    char **av = (char **)calloc((size_t)argv->len + 1, sizeof(char *));
    char **ev = (char **)calloc((size_t)env->len + 1, sizeof(char *));
    for (long i = 0; i < argv->len; i++) av[i] = nls_cstr(((nls_str **)argv->data)[i]);
    for (long i = 0; i < env->len; i++) ev[i] = nls_cstr(((nls_str **)env->data)[i]);
    fflush(stdout); fflush(stderr);
    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid == 0) {
#ifdef __linux__
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent) _exit(143);              /* the starter ended before the line above ran */
#endif
        for (long i = 0; i < env->len; i++) putenv(ev[i]);
        execvp(av[0], av);
        fprintf(stderr, "cannot start %s: %s\n", av[0], strerror(errno));
        _exit(127);
    }
    int err = errno;
    for (long i = 0; i < argv->len; i++) free(av[i]);
    for (long i = 0; i < env->len; i++) free(ev[i]);
    free(av); free(ev);
    if (pid < 0) { errno = err; nls_fail_errno("fork"); return -1; }
    return (int64_t)pid;
}
/* Wait up to timeout_ms for any child to end: [pid, exit code] (128 + the signal when a signal ended it),
   [] when none ended in time, [-1, 0] when there are no children. */
nls_list *nls_os_wait_any(int64_t timeout_ms) {
    nls_list *l = nls_list_new(sizeof(int64_t), NULL);
    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        int st = 0;
        pid_t p = waitpid(-1, &st, WNOHANG);
        if (p > 0) {
            int64_t r[2] = {(int64_t)p, WIFEXITED(st) ? WEXITSTATUS(st) : WIFSIGNALED(st) ? 128 + WTERMSIG(st) : 1};
            nls_list_push(l, &r[0]); nls_list_push(l, &r[1]);
            return l;
        }
        if (p < 0 && errno == EINTR) continue;
        if (p < 0) { int64_t r[2] = {-1, 0}; nls_list_push(l, &r[0]); nls_list_push(l, &r[1]); return l; }
        struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
        int64_t ms = (int64_t)(t.tv_sec - t0.tv_sec) * 1000 + (t.tv_nsec - t0.tv_nsec) / 1000000;
        if (ms >= timeout_ms) return l;
        struct timespec nap = {0, 5000000};
        nanosleep(&nap, NULL);
    }
}
/* Send a signal to a process; false when it could not be sent (for example, the process has ended). */
bool nls_os_kill(int64_t pid, int64_t sig) { return kill((pid_t)pid, (int)sig) == 0; }

static int nls_nonblock_fd(int fd) { int fl = fcntl(fd, F_GETFL, 0); return fcntl(fd, F_SETFL, fl | O_NONBLOCK); }

/* -- stopping and supervising servers (std.http) ------------------------------------------------------------
   nls_os_on_stop: after the first call, SIGTERM and SIGINT write a byte to a pipe instead of ending the process; the
   result is the pipe's read end, which a task reads to learn that the process should stop. */
static int nls_stop_pipe[2] = {-1, -1};
static void nls_stop_handler(int sig) {
    (void)sig;
    int e = errno;
    char c = 1;
    if (nls_stop_pipe[1] >= 0) { ssize_t w = write(nls_stop_pipe[1], &c, 1); (void)w; }
    errno = e;
}
int64_t nls_os_on_stop(void) {
    if (nls_stop_pipe[0] >= 0) return nls_stop_pipe[0];
    if (pipe(nls_stop_pipe) != 0) { nls_fail_errno("pipe"); return -1; }
    for (int i = 0; i < 2; i++) { nls_nonblock_fd(nls_stop_pipe[i]); fcntl(nls_stop_pipe[i], F_SETFD, FD_CLOEXEC); }
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = nls_stop_handler; sigemptyset(&sa.sa_mask); sa.sa_flags = SA_RESTART;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    return nls_stop_pipe[0];
}

/* The current time as HTTP writes it (Sun, 06 Nov 1994 08:49:37 GMT), worked out at most once a second per thread. */
nls_str *nls_os_http_date(void) {
    static _Thread_local time_t last = -1;
    static _Thread_local char buf[40];
    static _Thread_local size_t n;
    time_t now = time(NULL);
    if (now != last) {
        struct tm g;
        gmtime_r(&now, &g);
        n = strftime(buf, sizeof buf, "%a, %d %b %Y %H:%M:%S GMT", &g);
        last = now;
    }
    return nls_str_make(buf, (long)n);
}

/* Standard output and error written a line at a time, so a log read through a pipe (a container's) is current. */
/* Whole lines to stdout and stderr, for logs read through a pipe (a container's log collector). It may be called
   after the program has printed: each stream is flushed and given a buffer of its own, which resets the stream's
   pointers so that line buffering takes effect at once (setvbuf with no buffer only marks a stream that has already
   been written to, and glibc then keeps holding whole blocks). Later calls do nothing. */
static char nls_line_out[8192], nls_line_err[8192];
void nls_os_line_buffered(void) {
    static int done;
    if (done) return;
    done = 1;
    fflush(stdout);
    setvbuf(stdout, nls_line_out, _IOLBF, sizeof nls_line_out);
    fflush(stderr);
    setvbuf(stderr, nls_line_err, _IOLBF, sizeof nls_line_err);
}

/* nls_os_supervise: n worker processes that each return from this call with their number (0 to n-1), while the
   starting process stays here and never returns. It starts a worker again when one ends on its own (a crash), waiting
   a second first when that worker has ended five times within ten seconds. A worker that exits with code 3 has
   failed to start (the port is taken, for example): every worker is stopped and the process exits with 1. On
   SIGTERM or SIGINT it sends SIGTERM to every worker, waits up to grace_ms for them to finish, stops the rest with
   SIGKILL and exits with 0. Workers get SIGTERM if the supervisor dies (Linux). */
static int64_t nls_mono_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}
int64_t nls_os_supervise(int64_t n, int64_t grace_ms) {
    if (n < 1) n = 1;
    if (n > 1024) n = 1024;
    signal(SIGPIPE, SIG_IGN);
    sigset_t want, old;
    sigemptyset(&want);
    sigaddset(&want, SIGTERM); sigaddset(&want, SIGINT); sigaddset(&want, SIGCHLD);
    sigprocmask(SIG_BLOCK, &want, &old);
    pid_t *kids = (pid_t *)calloc((size_t)n, sizeof(pid_t));
    int64_t *crash_at = (int64_t *)calloc((size_t)n * 5, sizeof(int64_t));   /* the last five crash times per worker */
    int64_t *start_after = (int64_t *)calloc((size_t)n, sizeof(int64_t));
    if (!kids || !crash_at || !start_after) { fprintf(stderr, "out of memory\n"); exit(102); }
    pid_t me = getpid();
    int stopping = 0, failed = 0;
    int64_t stop_at = 0;
    for (;;) {
        int64_t now = nls_mono_ms();
        if (!stopping) {
            for (int64_t i = 0; i < n; i++) {
                if (kids[i] != 0 || now < start_after[i]) continue;
                fflush(stdout); fflush(stderr);
                pid_t pid = fork();
                if (pid == 0) {
#ifdef __linux__
                    prctl(PR_SET_PDEATHSIG, SIGTERM);
                    if (getppid() != me) _exit(143);
#endif
                    signal(SIGTERM, SIG_DFL); signal(SIGINT, SIG_DFL); signal(SIGCHLD, SIG_DFL);
                    sigprocmask(SIG_SETMASK, &old, NULL);
                    free(kids); free(crash_at); free(start_after);
                    return i;
                }
                if (pid < 0) { fprintf(stderr, "server: cannot start worker %lld: %s\n", (long long)i, strerror(errno)); start_after[i] = now + 1000; continue; }
                kids[i] = pid;
            }
        }
        int live = 0;
        for (int64_t i = 0; i < n; i++) live += kids[i] != 0;
        if (stopping && live == 0) break;
        if (stopping && now >= stop_at) {
            for (int64_t i = 0; i < n; i++) if (kids[i]) kill(kids[i], SIGKILL);
            stop_at = now + 60000;                      /* only reaping is left */
        }
        struct timespec wait = {0, 200000000};
        siginfo_t info;
        int sig = sigtimedwait(&want, &info, &wait);
        if ((sig == SIGTERM || sig == SIGINT) && !stopping) {
            stopping = 1;
            stop_at = nls_mono_ms() + (grace_ms > 0 ? grace_ms : 0) + 2000;
            for (int64_t i = 0; i < n; i++) if (kids[i]) kill(kids[i], SIGTERM);
        }
        for (;;) {
            int st = 0;
            pid_t p = waitpid(-1, &st, WNOHANG);
            if (p <= 0) break;
            for (int64_t i = 0; i < n; i++) {
                if (kids[i] != p) continue;
                kids[i] = 0;
                if (stopping) break;
                if (WIFEXITED(st) && WEXITSTATUS(st) == 3) {
                    failed = 1; stopping = 1; stop_at = nls_mono_ms() + 2000;
                    for (int64_t j = 0; j < n; j++) if (kids[j]) kill(kids[j], SIGTERM);
                    break;
                }
                int64_t t = nls_mono_ms();
                int64_t *c = crash_at + i * 5;
                memmove(c, c + 1, 4 * sizeof(int64_t));
                c[4] = t;
                if (WIFSIGNALED(st))
                    fprintf(stderr, "server: worker %lld ended by signal %d; starting it again\n", (long long)i, WTERMSIG(st));
                else
                    fprintf(stderr, "server: worker %lld exited with %d; starting it again\n", (long long)i, WEXITSTATUS(st));
                if (c[0] != 0 && t - c[0] < 10000) start_after[i] = t + 1000;
                break;
            }
        }
    }
    fflush(stdout); fflush(stderr);
    _exit(failed ? 1 : 0);
}

/* -- sockets ------------------------------------------------------------------------------------------------ */
static int nls_nonblock(int fd) { int fl = fcntl(fd, F_GETFL, 0); return fcntl(fd, F_SETFL, fl | O_NONBLOCK); }

int64_t nls_io_listen(int64_t port, bool share) {     /* a non-blocking TCP listener on all interfaces */
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET6, SOCK_STREAM, 0);
    int v6 = fd >= 0;
    if (!v6) fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { nls_fail_errno("socket"); return -1; }
    int one = 1, zero = 0;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#ifdef SO_REUSEPORT
    if (share) setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof one);
#endif
    int r;
    if (v6) {
        setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &zero, sizeof zero);
        struct sockaddr_in6 a; memset(&a, 0, sizeof a);
        a.sin6_family = AF_INET6; a.sin6_port = htons((uint16_t)port); a.sin6_addr = in6addr_any;
        r = bind(fd, (struct sockaddr *)&a, sizeof a);
    } else {
        struct sockaddr_in a; memset(&a, 0, sizeof a);
        a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); a.sin_addr.s_addr = htonl(INADDR_ANY);
        r = bind(fd, (struct sockaddr *)&a, sizeof a);
    }
    if (r != 0) {
        char what[48]; snprintf(what, sizeof what, "port %lld", (long long)port);
        nls_fail_errno(what); close(fd); return -1;
    }
    if (listen(fd, 4096) != 0) { nls_fail_errno("listen"); close(fd); return -1; }
    nls_nonblock(fd);
    return fd;
}
int64_t nls_io_accept(int64_t lfd) {                  /* a new connection (non-blocking), or -1 when none waits */
    for (;;) {
        int fd = accept((int)lfd, NULL, NULL);
        if (fd >= 0) {
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            nls_nonblock(fd);
            return fd;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != ECONNABORTED) nls_fail_errno("accept");
        return -1;
    }
}
nls_str *nls_io_read(int64_t fd) {                    /* what has arrived (up to 64 KiB); see nls_io_state */
    char buf[65536];
    for (;;) {
        ssize_t n = read((int)fd, buf, sizeof buf);
        if (n > 0) { nls_io_st = 0; return nls_str_make(buf, (long)n); }
        if (n == 0) { nls_io_st = 2; return nls_empty(); }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) { nls_io_st = 1; return nls_empty(); }
        nls_io_st = 3; nls_fail_errno("read"); return nls_empty();
    }
}
int64_t nls_io_state(void) { return nls_io_st; }
int64_t nls_io_write(int64_t fd, nls_str *s, int64_t from) {   /* bytes written from s[from..]; 0 if it would block */
    if (from >= s->len) return 0;
    for (;;) {
        ssize_t n = send((int)fd, s->data + from, (size_t)(s->len - from), MSG_NOSIGNAL);
        if (n >= 0) return n;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        nls_fail_errno("write"); return -1;
    }
}
#ifdef NLS_TASKS
static void nls_fd_closing(int fd);
#endif
void nls_io_close(int64_t fd) {
    if (fd < 0) return;
#ifdef NLS_TASKS
    nls_fd_closing((int)fd);                       /* before close: the number may be reused at once */
#endif
    close((int)fd);
}

int64_t nls_io_connect(nls_str *host, int64_t port, int64_t timeout_ms) {   /* a blocking connection */
    signal(SIGPIPE, SIG_IGN);
    char *h = nls_cstr(host), ps[16];
    snprintf(ps, sizeof ps, "%lld", (long long)port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof hints); hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    int g = getaddrinfo(h, ps, &hints, &res);
    if (g != 0) { nls_fail(h, gai_strerror(g)); free(h); return -1; }
    int fd = -1;
    for (struct addrinfo *a = res; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = {(time_t)(timeout_ms / 1000), (long)(timeout_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    if (fd < 0) nls_fail_errno(h);
    freeaddrinfo(res); free(h);
    return fd;
}
void nls_io_nodelay(int64_t fd) {                     /* send small writes at once (no Nagle delay) */
    int one = 1;
    setsockopt((int)fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
}
nls_str *nls_io_recv(int64_t fd) {                    /* blocking read: data, or "" at the end (state 2) or on error */
    char buf[65536];
    for (;;) {
        ssize_t n = recv((int)fd, buf, sizeof buf, 0);
        if (n > 0) { nls_io_st = 0; return nls_str_make(buf, (long)n); }
        if (n == 0) { nls_io_st = 2; return nls_empty(); }
        if (errno == EINTR) continue;
        nls_io_st = 3;
        nls_fail(errno == EAGAIN || errno == EWOULDBLOCK ? "timed out" : "read", errno == EAGAIN ? NULL : strerror(errno));
        return nls_empty();
    }
}
nls_bytes *nls_io_recv_bytes(int64_t fd) {          /* nls_io_recv for binary data: bytes, or empty at the end or on error */
    unsigned char buf[65536];
    for (;;) {
        ssize_t n = recv((int)fd, buf, sizeof buf, 0);
        if (n > 0) { nls_io_st = 0; return nls_bytes_make(buf, (long)n); }
        if (n == 0) { nls_io_st = 2; return nls_bytes_new(0); }
        if (errno == EINTR) continue;
        nls_io_st = 3;
        nls_fail(errno == EAGAIN || errno == EWOULDBLOCK ? "timed out" : "read", errno == EAGAIN ? NULL : strerror(errno));
        return nls_bytes_new(0);
    }
}
int64_t nls_io_send_bytes(int64_t fd, nls_bytes *b) {   /* all of b, blocking; -1 on error */
    long off = 0;
    while (off < b->len) {
        ssize_t n = send((int)fd, b->data + off, (size_t)(b->len - off), MSG_NOSIGNAL);
        if (n < 0) { if (errno == EINTR) continue; nls_fail_errno("write"); return -1; }
        off += n;
    }
    return off;
}
int64_t nls_io_send_all(int64_t fd, nls_str *s) {
    long off = 0;
    while (off < s->len) {
        ssize_t n = send((int)fd, s->data + off, (size_t)(s->len - off), MSG_NOSIGNAL);
        if (n < 0) { if (errno == EINTR) continue; nls_fail_errno("write"); return -1; }
        off += n;
    }
    return off;
}

/* -- std.net: sockets that wait as tasks ----------------------------------------------------------------------
   Every socket here is non-blocking. When a call has to wait (no connection yet, nothing to read, the send buffer
   full), a task waits in its thread's scheduler and the thread's other tasks run; outside a task the thread waits
   in poll(). Name lookup (getaddrinfo) still blocks the thread. */
#ifdef NLS_TASKS
static int nls_task_wait_fd(int fd, int write, int64_t timeout_ms);
#endif
static int nls_wait_fd(int fd, int write, int64_t timeout_ms) {   /* 1 ready, 0 the time ran out */
#ifdef NLS_TASKS
    int r = nls_task_wait_fd(fd, write, timeout_ms);
    if (r >= 0) return r;
#endif
    struct pollfd p = {.fd = fd, .events = (short)(write ? POLLOUT : POLLIN)};
    int64_t until = timeout_ms < 0 ? 0 : nls_os_clock_ns() + timeout_ms * 1000000;
    for (;;) {
        int ms = -1;
        if (until) { int64_t d = until - nls_os_clock_ns(); ms = d <= 0 ? 0 : (int)((d + 999999) / 1000000); }
        int n = poll(&p, 1, ms);
        if (n >= 0) return n > 0;
        if (errno != EINTR) return 1;             /* let the next call report the error */
    }
}
static _Thread_local char nls_net_buf[65536];    /* no task switch between read() and the copy, so one per thread */

int64_t nls_net_accept(int64_t lfd) {            /* the next connection, waiting for one; -1 on error */
    for (;;) {
#ifdef __linux__
        int c = accept4((int)lfd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
#else
        int c = accept((int)lfd, NULL, NULL);
        if (c >= 0) nls_nonblock(c);
#endif
        if (c >= 0) {
            int one = 1;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            return c;
        }
        if (errno == EINTR || errno == ECONNABORTED) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) { nls_wait_fd((int)lfd, 0, -1); continue; }
        nls_fail_errno("accept");
        return -1;
    }
}
/* The same with a limit: -2 (and no error) when no connection came within timeout_ms. */
int64_t nls_net_accept_within(int64_t lfd, int64_t timeout_ms) {
    for (;;) {
#ifdef __linux__
        int c = accept4((int)lfd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
#else
        int c = accept((int)lfd, NULL, NULL);
        if (c >= 0) nls_nonblock(c);
#endif
        if (c >= 0) {
            int one = 1;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            return c;
        }
        if (errno == EINTR || errno == ECONNABORTED) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (nls_wait_fd((int)lfd, 0, timeout_ms)) continue;
            return -2;
        }
        nls_fail_errno("accept");
        return -1;
    }
}
/* The address of the other end of a connection ("203.0.113.9", "2001:db8::1"), or "" when it is not known. */
nls_str *nls_net_peer(int64_t fd) {
    struct sockaddr_storage a; socklen_t len = sizeof a;
    char buf[INET6_ADDRSTRLEN + 1] = {0};
    if (getpeername((int)fd, (struct sockaddr *)&a, &len) != 0) return nls_empty();
    if (a.ss_family == AF_INET) inet_ntop(AF_INET, &((struct sockaddr_in *)&a)->sin_addr, buf, sizeof buf);
    else if (a.ss_family == AF_INET6) {
        struct in6_addr *x = &((struct sockaddr_in6 *)&a)->sin6_addr;
        if (IN6_IS_ADDR_V4MAPPED(x)) inet_ntop(AF_INET, &x->s6_addr[12], buf, sizeof buf);
        else inet_ntop(AF_INET6, x, buf, sizeof buf);
    }
    return nls_str_make(buf, (long)strlen(buf));
}
int64_t nls_net_connect(nls_str *host, int64_t port, int64_t timeout_ms) {   /* -1 on error or when the time runs out */
    signal(SIGPIPE, SIG_IGN);
    char *h = nls_cstr(host), ps[16];
    snprintf(ps, sizeof ps, "%lld", (long long)port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof hints); hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    int g = getaddrinfo(h, ps, &hints, &res);
    if (g != 0) { nls_fail(h, gai_strerror(g)); free(h); return -1; }
    int fd = -1, err = 0;
    for (struct addrinfo *a = res; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) { err = errno; continue; }
        nls_nonblock(fd);
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
        if (errno == EINPROGRESS) {
            if (nls_wait_fd(fd, 1, timeout_ms) == 0) err = ETIMEDOUT;
            else {
                socklen_t len = sizeof err;
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0) err = errno;
                if (err == 0) break;
            }
        } else err = errno;
        nls_io_close(fd);                          /* not close(): a task waited on this number, and the next */
        fd = -1;                                   /* attempt may get it again (decision 0037) */
    }
    if (fd < 0) nls_fail(h, err == ETIMEDOUT ? "timed out" : strerror(err ? err : ECONNREFUSED));
    freeaddrinfo(res); free(h);
    return fd;
}
/* What has arrived (up to 64 KiB), waiting up to timeout_ms (less than 0: no limit) for something. At the end of
   the stream: "" with state 2. On an error or when the time runs out: "" with state 3 and the error set. */
nls_str *nls_net_read(int64_t fd, int64_t timeout_ms) {
    for (;;) {
        ssize_t n = read((int)fd, nls_net_buf, sizeof nls_net_buf);
        if (n > 0) { nls_io_st = 0; return nls_str_make(nls_net_buf, (long)n); }
        if (n == 0) { nls_io_st = 2; return nls_empty(); }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (nls_wait_fd((int)fd, 0, timeout_ms)) continue;
            nls_io_st = 3; nls_fail("read", "timed out"); return nls_empty();
        }
        nls_io_st = 3; nls_fail_errno("read"); return nls_empty();
    }
}
int64_t nls_net_write(int64_t fd, nls_str *s, int64_t timeout_ms) {   /* all of s: its length, or -1 */
    long off = 0;
    while (off < s->len) {
        ssize_t n = send((int)fd, s->data + off, (size_t)(s->len - off), MSG_NOSIGNAL);
        if (n >= 0) { off += n; continue; }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (nls_wait_fd((int)fd, 1, timeout_ms)) continue;
            nls_fail("write", "timed out"); return -1;
        }
        nls_fail_errno("write"); return -1;
    }
    return off;
}
/* Whether s can be sent in an HTTP header: as a name (is_name), one or more token characters (RFC 9110 5.6.2);
   as a value, no CR, LF or NUL. */
bool nls_http_header_ok(nls_str *s, bool is_name) {
    const unsigned char *p = (const unsigned char *)s->data;
    if (is_name) {
        if (s->len == 0) return false;
        for (long i = 0; i < s->len; i++) {
            unsigned char c = p[i];
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  (c && strchr("!#$%&'*+-.^_`|~", c)))) return false;
        }
        return true;
    }
    for (long i = 0; i < s->len; i++) if (p[i] == '\r' || p[i] == '\n' || p[i] == 0) return false;
    return true;
}
/* nls_net_read and nls_net_write for bytes (TLS records). */
nls_bytes *nls_net_read_bytes(int64_t fd, int64_t timeout_ms) {
    for (;;) {
        ssize_t n = read((int)fd, nls_net_buf, sizeof nls_net_buf);
        if (n > 0) { nls_io_st = 0; return nls_bytes_make((unsigned char *)nls_net_buf, (long)n); }
        if (n == 0) { nls_io_st = 2; return nls_bytes_new(0); }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (nls_wait_fd((int)fd, 0, timeout_ms)) continue;
            nls_io_st = 3; nls_fail("read", "timed out"); return nls_bytes_new(0);
        }
        nls_io_st = 3; nls_fail_errno("read"); return nls_bytes_new(0);
    }
}
int64_t nls_net_write_bytes(int64_t fd, nls_bytes *b, int64_t timeout_ms) {
    long off = 0;
    while (off < b->len) {
        ssize_t n = send((int)fd, b->data + off, (size_t)(b->len - off), MSG_NOSIGNAL);
        if (n >= 0) { off += n; continue; }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (nls_wait_fd((int)fd, 1, timeout_ms)) continue;
            nls_fail("write", "timed out"); return -1;
        }
        nls_fail_errno("write"); return -1;
    }
    return off;
}
/* The bytes as a str, unchanged (std.http keeps raw HTTP bytes in str). */
nls_str *nls_bytes_raw_str(nls_bytes *b) { return nls_str_make((const char *)b->data, b->len); }
int64_t nls_net_port(int64_t fd) {               /* the local port of a socket (for a listener on port 0) */
    struct sockaddr_storage a; socklen_t len = sizeof a;
    if (getsockname((int)fd, (struct sockaddr *)&a, &len) != 0) { nls_fail_errno("getsockname"); return -1; }
    if (a.ss_family == AF_INET) return ntohs(((struct sockaddr_in *)&a)->sin_port);
    if (a.ss_family == AF_INET6) return ntohs(((struct sockaddr_in6 *)&a)->sin6_port);
    return -1;
}

/* -- readiness (epoll) -------------------------------------------------------------------------------------- */
#ifdef __linux__
int64_t nls_io_poller(void) {
    int ep = epoll_create1(EPOLL_CLOEXEC);
    if (ep < 0) nls_fail_errno("epoll");
    return ep;
}
void nls_io_watch(int64_t ep, int64_t fd, bool want_write) {   /* readable (and writable, if asked) */
    struct epoll_event ev; memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN | EPOLLRDHUP | (want_write ? EPOLLOUT : 0);
    ev.data.fd = (int)fd;
    if (epoll_ctl((int)ep, EPOLL_CTL_MOD, (int)fd, &ev) != 0 && errno == ENOENT)
        epoll_ctl((int)ep, EPOLL_CTL_ADD, (int)fd, &ev);
}
void nls_io_unwatch(int64_t ep, int64_t fd) { epoll_ctl((int)ep, EPOLL_CTL_DEL, (int)fd, NULL); }
/* ready sockets, each as fd * 4 + 1 (readable or closed) + 2 (writable) */
nls_list *nls_io_wait(int64_t ep, int64_t timeout_ms) {
    struct epoll_event evs[512];
    nls_list *l = nls_list_new(sizeof(int64_t), NULL);
    int n;
    do n = epoll_wait((int)ep, evs, 512, (int)timeout_ms); while (n < 0 && errno == EINTR);
    for (int i = 0; i < n; i++) {
        int64_t v = (int64_t)evs[i].data.fd * 4;
        if (evs[i].events & (EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR)) v += 1;
        if (evs[i].events & EPOLLOUT) v += 2;
        nls_list_push(l, &v);
    }
    return l;
}
#endif

/* -- buffered files (std.io) ---------------------------------------------------------------------------------------
   A file is a handle into a table of open files: (generation << 16) | slot. A slot gets a new generation each time it
   is reused, so a handle kept after close() finds a different generation and is refused ("file is closed") instead of
   reaching another file. Slots 0, 1 and 2 are standard input, output and error. Standard output and error go through
   the C library's stdout and stderr, so they keep their order with print(); every other file has its own 64 KiB
   buffer over read(2) and write(2). Files open for writing are flushed when the program ends, by returning from main,
   exit() or a panic.

   The table is safe to open and close from several threads; one file is meant to be used by one thread at a time. */
#define NLS_FILE_BUF 65536
#define NLS_FILE_CHUNK 64
#define NLS_FILE_CHUNKS 1024                 /* up to 65536 open files */
enum { NLS_F_FREE, NLS_F_READ, NLS_F_WRITE, NLS_F_STDIO };
typedef struct nls_file {
    int64_t gen;
    int kind, fd, eof;
    FILE *stdio;                             /* NLS_F_STDIO: stdout or stderr */
    unsigned char *buf;
    long pos, len;                           /* reading: unread data is buf[pos..len]; writing: buf[0..len] waits */
} nls_file;
static nls_file *nls_file_chunks[NLS_FILE_CHUNKS];
static long nls_file_top;                    /* slots ever handed out */
static long nls_file_free_head = -1;         /* closed slots, linked through pos */
static int nls_file_lock_word;
static _Thread_local int64_t nls_file_st;    /* last read on this thread: 0 data, 2 end of file, 3 error */

static void nls_file_lock(void) { while (__atomic_exchange_n(&nls_file_lock_word, 1, __ATOMIC_ACQUIRE)) { } }
static void nls_file_unlock(void) { __atomic_store_n(&nls_file_lock_word, 0, __ATOMIC_RELEASE); }

static nls_file *nls_file_slot(long i) {
    nls_file *c = __atomic_load_n(&nls_file_chunks[i / NLS_FILE_CHUNK], __ATOMIC_ACQUIRE);
    return c ? &c[i % NLS_FILE_CHUNK] : NULL;
}
static void nls_file_flush_all(void);
static void (*nls_file_prev_exit)(void);    /* what was to run at exit before (std.dist's hook, say): runs after */
static void nls_file_exit_hook(void) {
    nls_file_flush_all();
    if (nls_file_prev_exit) nls_file_prev_exit();
}
static void nls_file_init(void) {            /* under the lock: the first chunk, with the three standard slots */
    nls_file *c = (nls_file *)calloc(NLS_FILE_CHUNK, sizeof(nls_file));
    if (!c) { fprintf(stderr, "out of memory\n"); exit(102); }
    c[0].kind = NLS_F_READ; c[0].fd = 0;
    c[1].kind = NLS_F_STDIO; c[1].fd = 1; c[1].stdio = stdout;
    c[2].kind = NLS_F_STDIO; c[2].fd = 2; c[2].stdio = stderr;
    nls_file_top = 3;
    __atomic_store_n(&nls_file_chunks[0], c, __ATOMIC_RELEASE);
    nls_file_prev_exit = nls_at_exit;
    nls_at_exit = nls_file_exit_hook;
}
static nls_file *nls_file_get(int64_t h, int want) {     /* want: NLS_F_READ, NLS_F_WRITE (or stdio), or 0 for any */
    if (!__atomic_load_n(&nls_file_chunks[0], __ATOMIC_ACQUIRE)) { nls_file_lock(); if (!nls_file_chunks[0]) nls_file_init(); nls_file_unlock(); }
    long i = (long)(h & 0xFFFF);
    nls_file *f = h < 0 || i >= NLS_FILE_CHUNK * NLS_FILE_CHUNKS ? NULL : nls_file_slot(i);
    if (!f || f->kind == NLS_F_FREE || f->gen != (h >> 16)) { nls_fail("file is closed", NULL); return NULL; }
    if (want == NLS_F_READ && f->kind != NLS_F_READ) { nls_fail("file is not open for reading", NULL); return NULL; }
    if (want == NLS_F_WRITE && f->kind == NLS_F_READ) { nls_fail("file is not open for writing", NULL); return NULL; }
    return f;
}

int64_t nls_file_open(nls_str *path, int64_t mode) {    /* mode 0 read, 1 write (create, truncate), 2 append */
    char *p = nls_cstr(path);
    int flags = mode == 0 ? O_RDONLY : mode == 1 ? O_WRONLY | O_CREAT | O_TRUNC : O_WRONLY | O_CREAT | O_APPEND;
    int fd;
    do fd = open(p, flags | O_CLOEXEC, 0644); while (fd < 0 && errno == EINTR);
    if (fd < 0) { nls_fail_errno(p); free(p); return -1; }
    struct stat st;
    if (mode == 0 && fstat(fd, &st) == 0 && S_ISDIR(st.st_mode)) { close(fd); nls_fail(p, strerror(EISDIR)); free(p); return -1; }
    free(p);
    unsigned char *buf = (unsigned char *)malloc(NLS_FILE_BUF);
    if (!buf) { fprintf(stderr, "out of memory\n"); exit(102); }
    nls_file_lock();
    if (!nls_file_chunks[0]) nls_file_init();
    long i;
    if (nls_file_free_head >= 0) { i = nls_file_free_head; nls_file_free_head = nls_file_slot(i)->pos; }
    else if (nls_file_top < NLS_FILE_CHUNK * NLS_FILE_CHUNKS) {
        i = nls_file_top++;
        if (!nls_file_chunks[i / NLS_FILE_CHUNK]) {
            nls_file *c = (nls_file *)calloc(NLS_FILE_CHUNK, sizeof(nls_file));
            if (!c) { fprintf(stderr, "out of memory\n"); exit(102); }
            __atomic_store_n(&nls_file_chunks[i / NLS_FILE_CHUNK], c, __ATOMIC_RELEASE);
        }
    } else {
        nls_file_unlock(); close(fd); free(buf); nls_fail("open", "too many open files"); return -1;
    }
    nls_file *f = nls_file_slot(i);
    int64_t gen = f->gen;
    f->kind = mode == 0 ? NLS_F_READ : NLS_F_WRITE; f->fd = fd; f->eof = 0; f->stdio = NULL;
    f->buf = buf; f->pos = 0; f->len = 0;
    nls_file_unlock();
    return gen << 16 | i;
}

static int nls_file_write_raw(int fd, const unsigned char *p, long n) {   /* all of it, or -1 with the error set */
    while (n > 0) {
        ssize_t w = write(fd, p, (size_t)n);
        if (w < 0) { if (errno == EINTR) continue; nls_fail_errno("write"); return -1; }
        p += w; n -= w;
    }
    return 0;
}
static int nls_file_drain(nls_file *f) {      /* write out what waits in a write buffer */
    if (f->kind == NLS_F_STDIO) {
        if (fflush(f->stdio) != 0) { nls_fail_errno("write"); return -1; }
        return 0;
    }
    if (f->kind != NLS_F_WRITE || f->len == 0) return 0;
    long n = f->len;
    f->len = 0;                               /* dropped even on an error, so the error is reported once */
    return nls_file_write_raw(f->fd, f->buf, n);
}
static void nls_file_flush_all(void) {
    for (long i = 0; i < nls_file_top; i++) {
        nls_file *f = nls_file_slot(i);
        if (f && f->kind == NLS_F_WRITE) nls_file_drain(f);
    }
    nls_err_on = 0;                           /* nobody is left to see an error now */
}

static int64_t nls_file_put(nls_file *f, const unsigned char *p, long n) {
    if (f->kind == NLS_F_STDIO) {
        if (n && fwrite(p, 1, (size_t)n, f->stdio) != (size_t)n) { nls_fail_errno("write"); return -1; }
        return n;
    }
    if (f->len + n <= NLS_FILE_BUF) { memcpy(f->buf + f->len, p, (size_t)n); f->len += n; return n; }
    if (nls_file_drain(f) < 0) return -1;
    if (n >= NLS_FILE_BUF) return nls_file_write_raw(f->fd, p, n) < 0 ? -1 : n;   /* too big to buffer: send it */
    memcpy(f->buf, p, (size_t)n); f->len = n;
    return n;
}
int64_t nls_file_write(int64_t h, nls_bytes *b) {
    nls_file *f = nls_file_get(h, NLS_F_WRITE);
    return f ? nls_file_put(f, b->data, b->len) : -1;
}
int64_t nls_file_write_str(int64_t h, nls_str *s) {
    nls_file *f = nls_file_get(h, NLS_F_WRITE);
    return f ? nls_file_put(f, (const unsigned char *)s->data, s->len) : -1;
}
int64_t nls_file_flush(int64_t h) {
    nls_file *f = nls_file_get(h, 0);
    if (!f) return -1;
    return nls_file_drain(f) < 0 ? -1 : 0;
}

static long nls_file_fill(nls_file *f) {      /* more data into an empty read buffer: bytes read, 0 at the end, -1 */
    f->pos = f->len = 0;
    if (f->eof) return 0;
    for (;;) {
        ssize_t n = read(f->fd, f->buf, NLS_FILE_BUF);
        if (n > 0) { f->len = n; return n; }
        if (n == 0) { f->eof = 1; return 0; }
        if (errno == EINTR) continue;
        nls_fail_errno("read"); return -1;
    }
}
static nls_file *nls_file_reader(int64_t h) {
    nls_file *f = nls_file_get(h, NLS_F_READ);
    if (f && !f->buf) {                       /* standard input gets its buffer when first read */
        f->buf = (unsigned char *)malloc(NLS_FILE_BUF);
        if (!f->buf) { fprintf(stderr, "out of memory\n"); exit(102); }
    }
    return f;
}
/* Up to n bytes: what the buffer holds, or one read when it is empty. Fewer than n is not the end; empty is. */
nls_bytes *nls_file_read(int64_t h, int64_t n) {
    nls_file *f = nls_file_reader(h);
    nls_file_st = 3;
    if (!f) return nls_bytes_new(0);
    if (n < 0) { nls_fail("read", "the count is negative"); return nls_bytes_new(0); }
    if (n == 0) { nls_file_st = 0; return nls_bytes_new(0); }
    if (f->pos == f->len) {
        if (n >= NLS_FILE_BUF && !f->eof) {   /* a large read goes straight into the result */
            nls_bytes *b = nls_bytes_new((long)n);
            for (;;) {
                ssize_t r = read(f->fd, b->data, (size_t)n);
                if (r > 0) { b->len = (long)r; nls_file_st = 0; return b; }
                if (r == 0) { f->eof = 1; nls_file_st = 2; return b; }
                if (errno == EINTR) continue;
                nls_fail_errno("read"); return b;
            }
        }
        long r = nls_file_fill(f);
        if (r <= 0) { nls_file_st = r == 0 ? 2 : 3; return nls_bytes_new(0); }
    }
    long k = f->len - f->pos < n ? f->len - f->pos : (long)n;
    nls_bytes *b = nls_bytes_make(f->buf + f->pos, k);
    f->pos += k;
    nls_file_st = 0;
    return b;
}
/* Exactly n bytes, or fewer only at the end of the file. */
nls_bytes *nls_file_read_full(int64_t h, int64_t n) {
    nls_file *f = nls_file_reader(h);
    nls_file_st = 3;
    if (!f) return nls_bytes_new(0);
    if (n < 0) { nls_fail("read", "the count is negative"); return nls_bytes_new(0); }
    nls_bytes *b = nls_bytes_new(n < NLS_FILE_BUF ? (long)n : NLS_FILE_BUF);
    while (b->len < n) {
        if (f->pos == f->len) {
            long r = nls_file_fill(f);
            if (r < 0) return b;
            if (r == 0) break;
        }
        long k = f->len - f->pos < n - b->len ? f->len - f->pos : (long)(n - b->len);
        nls_bytes_extend_raw(b, f->buf + f->pos, k);
        f->pos += k;
    }
    nls_file_st = b->len < n ? 2 : 0;
    return b;
}
/* Everything left in the file. */
nls_bytes *nls_file_read_all(int64_t h) {
    nls_file *f = nls_file_reader(h);
    nls_file_st = 3;
    if (!f) return nls_bytes_new(0);
    nls_bytes *b = nls_bytes_make(f->buf + f->pos, f->len - f->pos);
    f->pos = f->len = 0;
    struct stat st;                            /* a regular file: room for the rest in one allocation */
    if (fstat(f->fd, &st) == 0 && S_ISREG(st.st_mode)) {
        off_t at = lseek(f->fd, 0, SEEK_CUR);
        if (at >= 0 && st.st_size > at) nls_bytes_reserve(b, (long)(st.st_size - at) + 1);
    }
    while (!f->eof) {
        if (b->cap - b->len < 4096) nls_bytes_reserve(b, b->cap > NLS_FILE_BUF ? b->cap : NLS_FILE_BUF);
        ssize_t r = read(f->fd, b->data + b->len, (size_t)(b->cap - b->len));
        if (r > 0) b->len += (long)r;
        else if (r == 0) f->eof = 1;
        else if (errno != EINTR) { nls_fail_errno("read"); return b; }
    }
    nls_file_st = 0;
    return b;
}
/* The next line without its "\n" (or "\r\n"); at the end of the file, "" with state 2. A last line with no "\n" is
   still a line. */
nls_str *nls_file_read_line(int64_t h) {
    nls_file *f = nls_file_reader(h);
    nls_file_st = 3;
    if (!f) return nls_empty();
    if (f->pos == f->len) {
        long r = nls_file_fill(f);
        if (r <= 0) { nls_file_st = r == 0 ? 2 : 3; return nls_empty(); }
    }
    unsigned char *nl = (unsigned char *)memchr(f->buf + f->pos, '\n', (size_t)(f->len - f->pos));
    if (nl) {                                  /* the common case: the whole line is in the buffer */
        long n = (long)(nl - (f->buf + f->pos));
        nls_str *s = nls_str_make((const char *)f->buf + f->pos, n > 0 && nl[-1] == '\r' ? n - 1 : n);
        f->pos += n + 1;
        nls_file_st = 0;
        return s;
    }
    nls_sb sb = {0};
    for (;;) {
        nls_sb_add(&sb, (const char *)f->buf + f->pos, f->len - f->pos);
        long r = nls_file_fill(f);
        if (r < 0) { free(sb.p); return nls_empty(); }
        if (r == 0) break;
        nl = (unsigned char *)memchr(f->buf, '\n', (size_t)f->len);
        if (nl) {
            long n = (long)(nl - f->buf);
            nls_sb_add(&sb, (const char *)f->buf, n);
            f->pos = n + 1;
            break;
        }
    }
    if (sb.len && sb.p[sb.len - 1] == '\r') sb.len--;
    nls_file_st = 0;
    return nls_sb_done(&sb);
}
int64_t nls_file_state(void) { return nls_file_st; }

/* Move to byte pos (from the start; whence 1 from the current position, 2 from the end); the new position. A writer
   is flushed first and a reader drops what it had read ahead. */
int64_t nls_file_seek(int64_t h, int64_t pos, int64_t whence) {
    nls_file *f = nls_file_get(h, 0);
    if (!f) return -1;
    if (f->kind == NLS_F_STDIO) { nls_fail("seek", "standard output and error cannot seek"); return -1; }
    if (f->kind == NLS_F_WRITE && nls_file_drain(f) < 0) return -1;
    off_t r;
    if (f->kind == NLS_F_READ && whence == 1) pos -= f->len - f->pos;      /* the file is ahead of the reader */
    r = lseek(f->fd, (off_t)pos, whence == 0 ? SEEK_SET : whence == 1 ? SEEK_CUR : SEEK_END);
    if (r < 0) { nls_fail_errno("seek"); return -1; }
    if (f->kind == NLS_F_READ) { f->pos = f->len = 0; f->eof = 0; }
    return (int64_t)r;
}
/* Flush and close. The standard files are flushed but stay open. */
int64_t nls_file_close(int64_t h) {
    nls_file *f = nls_file_get(h, 0);
    if (!f) return -1;
    if ((h & 0xFFFF) < 3) return nls_file_drain(f) < 0 ? -1 : 0;
    int bad = nls_file_drain(f) < 0;
    if (close(f->fd) != 0 && !bad) { nls_fail_errno("close"); bad = 1; }
    free(f->buf);
    nls_file_lock();
    f->kind = NLS_F_FREE; f->buf = NULL; f->fd = -1;
    f->gen = (f->gen + 1) & 0x7FFFFFFFFFFFLL;
    f->pos = nls_file_free_head; nls_file_free_head = (long)(h & 0xFFFF);
    nls_file_unlock();
    return bad ? -1 : 0;
}
