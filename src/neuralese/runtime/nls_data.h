/* -- data loading (docs/decisions/0010-data-loading.md) -------------------------------------------------------
   Pasted into a program that uses std.data, after nls_sys.h and nls_tensor.h.

   A table is a list of typed columns split into parts. A table read from CSV, or made by group/cast/select, has one
   part held in memory. A table opened from .nld files has one part per file (shard); a part's columns are either
   pointers into a read-only mapping of the file (mode 0, mmap) or offsets in the file read with pread (mode 1).
   Tables are reached through integer handles, like std.io files.

   Element types share the tensor runtime's codes (f32 0, f64 1, i32 2, i64 3); str is 16. A str column is an
   array of rows + 1 offsets (int64) into one buffer of characters, as in Arrow.

   Worker threads here never call into the language runtime (no nls_malloc, no strings or lists): they parse or copy
   into plain malloc'd buffers, and only the calling thread makes language values. */
#define NLS_DATA_RUNTIME 1
#include <pthread.h>
#include <sys/mman.h>

enum { NLS_DT_F32 = 0, NLS_DT_F64 = 1, NLS_DT_I32 = 2, NLS_DT_I64 = 3, NLS_DT_STR = 16 };
#define NLS_DT_MAXDIM 7            /* per row; a batch adds the row axis, which makes the tensor limit of 8 */
#define NLS_DT_ALIGN 4096
static const char NLS_DT_MAGIC[8] = {'N', 'L', 'D', 'A', 'T', 'A', 0, 1};

static int nls_dt_size(int d) { return d == NLS_DT_F32 || d == NLS_DT_I32 ? 4 : d == NLS_DT_STR ? 0 : 8; }
static const char *nls_dt_name(int d) {
    switch (d) { case NLS_DT_F32: return "f32"; case NLS_DT_F64: return "f64"; case NLS_DT_I32: return "i32";
                 case NLS_DT_I64: return "i64"; case NLS_DT_STR: return "str"; }
    return "?";
}
static int nls_dt_code(const char *s, long n) {
    static const char *names[] = {"f32", "f64", "i32", "i64", "str"};
    static const int codes[] = {NLS_DT_F32, NLS_DT_F64, NLS_DT_I32, NLS_DT_I64, NLS_DT_STR};
    for (int i = 0; i < 5; i++) if (n == 3 && !memcmp(s, names[i], 3)) return codes[i];
    return -1;
}
#define NLS_DT_ISFLOAT(d) ((d) == NLS_DT_F32 || (d) == NLS_DT_F64)
#define NLS_DT_ISINT(d) ((d) == NLS_DT_I32 || (d) == NLS_DT_I64)

typedef struct {
    char *name;
    int dtype, ndim;
    int64_t shape[NLS_DT_MAXDIM];
    int64_t row_elems;            /* product of the shape; 1 for a scalar column */
    int64_t row_bytes;            /* row_elems * element size; 0 for str */
} nls_dcol;

typedef struct {
    int64_t rows;
    int mode;                     /* 0 memory or mmap (data pointers valid), 1 pread (file offsets valid) */
    int owns;                     /* data and offs were malloc'd here */
    char **data;                  /* per column */
    int64_t **offs;               /* per column, str only */
    int64_t *data_off, *data_len, *offs_off;   /* per column, in the file (opened parts) */
    void *map; size_t map_len;
    int fd;
} nls_dpart;

typedef struct {
    int ncols;
    nls_dcol *cols;
    int nparts;
    nls_dpart *parts;
    int64_t *start;               /* first global row of each part, plus the total at [nparts] */
    int64_t rows;
    int holders;                  /* loaders using the table; it is freed when closed and none is left */
    int closed;
} nls_dtab;

/* -- handles ------------------------------------------------------------------------------------------------- */
static pthread_mutex_t nls_dt_lock = PTHREAD_MUTEX_INITIALIZER;
static nls_dtab **nls_dt_tabs;
static int64_t nls_dt_ntabs, nls_dt_cap;

static int64_t nls_dt_register(nls_dtab *t) {
    pthread_mutex_lock(&nls_dt_lock);
    int64_t h = -1;
    for (int64_t i = 0; i < nls_dt_ntabs; i++) if (!nls_dt_tabs[i]) { h = i; break; }
    if (h < 0) {
        if (nls_dt_ntabs == nls_dt_cap) {
            nls_dt_cap = nls_dt_cap ? nls_dt_cap * 2 : 16;
            nls_dt_tabs = (nls_dtab **)realloc(nls_dt_tabs, (size_t)nls_dt_cap * sizeof *nls_dt_tabs);
            if (!nls_dt_tabs) { fprintf(stderr, "out of memory\n"); exit(102); }
        }
        h = nls_dt_ntabs++;
    }
    nls_dt_tabs[h] = t;
    pthread_mutex_unlock(&nls_dt_lock);
    return h + 1;
}
static nls_dtab *nls_dt_get(int64_t h) {
    nls_dtab *t = NULL;
    pthread_mutex_lock(&nls_dt_lock);
    if (h >= 1 && h <= nls_dt_ntabs) t = nls_dt_tabs[h - 1];
    pthread_mutex_unlock(&nls_dt_lock);
    if (!t) nls_fail("table is closed", NULL);
    return t;
}

static void *nls_dt_alloc(size_t n) {          /* for buffers workers may fill: the C library's, never the pool's */
    void *p = malloc(n ? n : 1);
    if (!p) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    return p;
}
static void *nls_dt_calloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    return p;
}

static void nls_dpart_init(nls_dpart *p, int ncols) {
    memset(p, 0, sizeof *p);
    p->fd = -1;
    p->data = (char **)nls_dt_calloc((size_t)ncols, sizeof(char *));
    p->offs = (int64_t **)nls_dt_calloc((size_t)ncols, sizeof(int64_t *));
}
static void nls_dpart_free(nls_dpart *p, int ncols) {
    if (p->owns) for (int c = 0; c < ncols; c++) { free(p->data[c]); free(p->offs[c]); }
    free(p->data); free(p->offs);
    free(p->data_off); free(p->data_len); free(p->offs_off);
    if (p->map) munmap(p->map, p->map_len);
    if (p->fd >= 0) close(p->fd);
}
static void nls_dtab_free(nls_dtab *t) {
    if (!t) return;
    for (int i = 0; i < t->nparts; i++) nls_dpart_free(&t->parts[i], t->ncols);
    for (int c = 0; c < t->ncols; c++) free(t->cols[c].name);
    free(t->cols); free(t->parts); free(t->start); free(t);
}
static void nls_dtab_index(nls_dtab *t) {      /* starting rows of the parts */
    free(t->start);
    t->start = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)(t->nparts + 1));
    int64_t r = 0;
    for (int i = 0; i < t->nparts; i++) { t->start[i] = r; r += t->parts[i].rows; }
    t->start[t->nparts] = r;
    t->rows = r;
}
static nls_dtab *nls_dtab_new(int ncols, const nls_dcol *cols, int nparts) {
    nls_dtab *t = (nls_dtab *)nls_dt_calloc(1, sizeof *t);
    t->ncols = ncols;
    t->cols = (nls_dcol *)nls_dt_calloc((size_t)ncols, sizeof(nls_dcol));
    for (int c = 0; c < ncols; c++) { t->cols[c] = cols[c]; t->cols[c].name = strdup(cols[c].name); }
    t->nparts = nparts;
    t->parts = (nls_dpart *)nls_dt_calloc((size_t)nparts, sizeof(nls_dpart));
    for (int i = 0; i < nparts; i++) nls_dpart_init(&t->parts[i], ncols);
    return t;
}
static void nls_dcol_set_shape(nls_dcol *c, int ndim, const int64_t *shape) {
    c->ndim = ndim;
    c->row_elems = 1;
    for (int i = 0; i < ndim; i++) { c->shape[i] = shape[i]; c->row_elems *= shape[i]; }
    c->row_bytes = c->row_elems * nls_dt_size(c->dtype);
}

/* -- reading rows of a part ---------------------------------------------------------------------------------- */
static int nls_dt_pread_all(int fd, void *dst, size_t n, int64_t off) {
    char *d = (char *)dst;
    while (n) {
        ssize_t k = pread(fd, d, n, (off_t)off);
        if (k < 0) { if (errno == EINTR) continue; nls_fail_errno("read"); return -1; }
        if (k == 0) { nls_fail("read", "the file is shorter than its header says"); return -1; }
        d += k; n -= (size_t)k; off += k;
    }
    return 0;
}
/* rows [r0, r0 + n) of fixed-size column c of part p, copied to dst */
static int nls_dpart_copy_rows(nls_dpart *p, const nls_dcol *col, int c, int64_t r0, int64_t n, void *dst) {
    size_t bytes = (size_t)(n * col->row_bytes);
    if (bytes == 0) return 0;
    if (p->mode == 0) { memcpy(dst, p->data[c] + r0 * col->row_bytes, bytes); return 0; }
    return nls_dt_pread_all(p->fd, dst, bytes, p->data_off[c] + r0 * col->row_bytes);
}
/* the bounds of row r of str column c: checked here on every read, so a damaged offsets array is an error, not a
   read outside the file */
static int nls_dpart_str_span(nls_dpart *p, int c, int64_t r, int64_t *a, int64_t *b) {
    int64_t o[2];
    if (p->mode == 0) { o[0] = p->offs[c][r]; o[1] = p->offs[c][r + 1]; }
    else if (nls_dt_pread_all(p->fd, o, sizeof o, p->offs_off[c] + r * 8)) return -1;
    int64_t limit = p->data_len ? p->data_len[c] : INT64_MAX;
    if (o[0] < 0 || o[1] < o[0] || o[1] > limit) { nls_fail("damaged file", "string offsets out of range"); return -1; }
    *a = o[0]; *b = o[1];
    return 0;
}
static int nls_dpart_str_bytes(nls_dpart *p, int c, int64_t a, int64_t b, char *dst) {
    if (b == a) return 0;
    if (p->mode == 0) { memcpy(dst, p->data[c] + a, (size_t)(b - a)); return 0; }
    return nls_dt_pread_all(p->fd, dst, (size_t)(b - a), p->data_off[c] + a);
}
static int nls_dt_find_part(const nls_dtab *t, int64_t row) {    /* the part holding global row `row` */
    int lo = 0, hi = t->nparts - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (t->start[mid] <= row) lo = mid; else hi = mid - 1;
    }
    return lo;
}

/* -- numbers in text ----------------------------------------------------------------------------------------- */
static int nls_dt_parse_i64(const char *p, const char *e, int64_t *out) {
    while (p < e && (*p == ' ' || *p == '\t')) p++;
    while (e > p && (e[-1] == ' ' || e[-1] == '\t')) e--;
    if (p == e) return 0;
    int neg = 0;
    if (*p == '-' || *p == '+') { neg = *p == '-'; p++; }
    if (p == e) return 0;
    uint64_t v = 0;
    for (; p < e; p++) {
        unsigned d = (unsigned)(*p - '0');
        if (d > 9) return 0;
        if (v > (UINT64_MAX - d) / 10) return 0;
        v = v * 10 + d;
    }
    if (neg) { if (v > (uint64_t)INT64_MAX + 1) return 0; *out = (int64_t)(0 - v); }
    else { if (v > (uint64_t)INT64_MAX) return 0; *out = (int64_t)v; }
    return 1;
}
static const double nls_dt_p10[23] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                                      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
/* A decimal number rounded to the nearest double, as strtod does. The fast path is exact: a mantissa below 2^53 and
   a power of ten up to 22 are both exact doubles, so one multiplication or division rounds once. Everything else
   goes to strtod. Hexadecimal is refused (strtod would take it, float() in the language does not need to). */
static int nls_dt_parse_f64(const char *p, const char *e, double *out) {
    while (p < e && (*p == ' ' || *p == '\t')) p++;
    while (e > p && (e[-1] == ' ' || e[-1] == '\t')) e--;
    if (p == e) return 0;
    const char *s = p;
    int neg = 0;
    if (*p == '-' || *p == '+') { neg = *p == '-'; p++; }
    uint64_t m = 0;
    int digits = 0, any = 0;
    int64_t exp10 = 0;
    while (p < e && *p == '0') { p++; any = 1; }
    for (; p < e && (unsigned)(*p - '0') <= 9; p++) {
        any = 1;
        if (digits < 19) { m = m * 10 + (uint64_t)(*p - '0'); digits++; } else { digits++; exp10++; }
    }
    if (p < e && *p == '.') {
        p++;
        if (m == 0) while (p < e && *p == '0') { p++; any = 1; exp10--; }
        for (; p < e && (unsigned)(*p - '0') <= 9; p++) {
            any = 1;
            if (digits < 19) { m = m * 10 + (uint64_t)(*p - '0'); digits++; exp10--; } else digits++;
        }
    }
    if (!any) goto slow;
    if (p < e && (*p == 'e' || *p == 'E')) {
        p++;
        int eneg = 0;
        if (p < e && (*p == '-' || *p == '+')) { eneg = *p == '-'; p++; }
        if (p == e || (unsigned)(*p - '0') > 9) return 0;
        int64_t x = 0;
        for (; p < e && (unsigned)(*p - '0') <= 9; p++) if (x < 100000) x = x * 10 + (*p - '0');
        exp10 += eneg ? -x : x;
    }
    if (p != e) return 0;
    if (digits <= 19 && m <= (UINT64_C(1) << 53) && exp10 >= -22 && exp10 <= 22) {
        double v = (double)m;
        v = exp10 < 0 ? v / nls_dt_p10[-exp10] : v * nls_dt_p10[exp10];
        *out = neg ? -v : v;
        return 1;
    }
slow:;
    /* nan, inf, infinity, long mantissas, big exponents */
    for (const char *q = s; q < e; q++) if (*q == 'x' || *q == 'X' || *q == '(') return 0;
    size_t n = (size_t)(e - s);
    char small[96], *buf = n < sizeof small ? small : (char *)nls_dt_alloc(n + 1);
    memcpy(buf, s, n); buf[n] = 0;
    char *end;
    double v = strtod(buf, &end);
    int ok = end == buf + n && n > 0;
    if (buf != small) free(buf);
    if (ok) *out = v;
    return ok;
}

/* -- CSV ----------------------------------------------------------------------------------------------------- */
enum { NLS_K_NONE = 0, NLS_K_INT = 1, NLS_K_FLOAT = 2, NLS_K_STR = 3 };

typedef struct {
    int kind;                       /* what every value seen so far fits */
    int need_str;                   /* a value that is not a number: parse the piece again with kind str */
    int64_t *v;                     /* int64 or double bits, one per row (numbers) */
    char *sb; int64_t slen, scap;   /* characters (str) */
    int64_t *so;                    /* row + 1 offsets (str) */
    int64_t empty_line;             /* first line (in the piece) with an empty number, or -1 */
} nls_ccol;

typedef struct {
    const char *p, *end;
    int ncols, sep;
    const int *floor;               /* per column: the least kind to parse as (schema or a second pass) */
    const int *fixed;               /* per column: 1 when the schema gives the type (no promotion) */
    nls_ccol *cols;
    int64_t rows, cap, lines;       /* lines: '\n' seen, so the line of a row is lines + 1 at its start */
    char err[300]; int64_t err_line; int err_col;  /* err_col -1: the error is about the whole line */
    char *tmp; int64_t tmpcap;
} nls_cpiece;

static void nls_cp_grow(nls_cpiece *pc) {
    int64_t c = pc->cap ? pc->cap * 2 : 4096;
    for (int i = 0; i < pc->ncols; i++) {
        nls_ccol *k = &pc->cols[i];
        if (pc->floor[i] == NLS_K_STR) {
            int first = k->so == NULL;
            k->so = (int64_t *)realloc(k->so, sizeof(int64_t) * (size_t)(c + 1));
            if (!k->so) { fprintf(stderr, "out of memory\n"); exit(102); }
            if (first) k->so[0] = 0;
        } else {
            k->v = (int64_t *)realloc(k->v, sizeof(int64_t) * (size_t)c);
            if (!k->v) { fprintf(stderr, "out of memory\n"); exit(102); }
        }
    }
    pc->cap = c;
}
static void nls_cp_str(nls_ccol *k, const char *s, int64_t n) {
    if (n == 0) return;
    if (k->slen + n > k->scap) {
        int64_t c = k->scap ? k->scap * 2 : 65536;
        while (c < k->slen + n) c *= 2;
        k->sb = (char *)realloc(k->sb, (size_t)c);
        if (!k->sb) { fprintf(stderr, "out of memory\n"); exit(102); }
        k->scap = c;
    }
    memcpy(k->sb + k->slen, s, (size_t)n);
    k->slen += n;
}
static void nls_cp_value(nls_cpiece *pc, int c, const char *s, int64_t n, int64_t line) {
    nls_ccol *k = &pc->cols[c];
    int64_t row = pc->rows;
    if (pc->floor[c] == NLS_K_STR) { nls_cp_str(k, s, n); k->so[row + 1] = k->slen; return; }
    if (k->need_str) return;
    int64_t iv; double fv;
    const char *e = s + n;
    const char *q = s;
    while (q < e && (*q == ' ' || *q == '\t')) q++;
    if (q == e) {                                  /* empty: a missing number */
        k->v[row] = 0;
        if (k->empty_line < 0) k->empty_line = line;
        return;
    }
    if (k->kind <= NLS_K_INT && nls_dt_parse_i64(s, e, &iv)) {
        k->kind = NLS_K_INT; k->v[row] = iv; return;
    }
    if (nls_dt_parse_f64(s, e, &fv)) {
        if (k->kind == NLS_K_INT || (k->kind == NLS_K_NONE && row > 0)) {
            if (pc->fixed[c] && pc->floor[c] == NLS_K_INT) goto bad;
            for (int64_t r = 0; r < row; r++) { double d = (double)k->v[r]; memcpy(&k->v[r], &d, 8); }
        } else if (pc->fixed[c] && pc->floor[c] == NLS_K_INT) goto bad;
        k->kind = NLS_K_FLOAT;
        memcpy(&k->v[row], &fv, 8);
        return;
    }
bad:
    if (pc->fixed[c]) {
        if (!pc->err[0]) {
            snprintf(pc->err, sizeof pc->err, "\"%.*s\" is not %s", (int)(n > 40 ? 40 : n), s,
                     pc->floor[c] == NLS_K_INT ? "an integer" : "a number");
            pc->err_line = line; pc->err_col = c;     /* the caller adds the column's name */
        }
        return;
    }
    k->need_str = 1;
}
/* Parse lines [p, end) into the piece's columns. Returns 0, or -1 with pc->err set. */
static int nls_cp_parse(nls_cpiece *pc) {
    const char *p = pc->p, *end = pc->end;
    const int sep = pc->sep;
    while (p < end) {
        if (*p == '\n') { pc->lines++; p++; continue; }               /* blank line */
        if (*p == '\r' && p + 1 < end && p[1] == '\n') { pc->lines++; p += 2; continue; }
        if (pc->rows == pc->cap) nls_cp_grow(pc);
        int64_t line = pc->lines + 1;
        int c = 0;
        for (;;) {
            const char *s, *fe;
            int64_t n;
            if (p < end && *p == '"') {
                const char *q = ++p;
                int64_t m = 0;
                for (;;) {
                    if (q >= end) { snprintf(pc->err, sizeof pc->err, "a quoted field is not closed"); pc->err_line = line; pc->err_col = -1; return -1; }
                    if (*q == '"') {
                        if (q + 1 < end && q[1] == '"') {
                            if (m + 1 > pc->tmpcap) { pc->tmpcap = (m + 1) * 2 + 64; pc->tmp = (char *)realloc(pc->tmp, (size_t)pc->tmpcap); }
                            pc->tmp[m++] = '"'; q += 2; continue;
                        }
                        break;
                    }
                    if (*q == '\n') pc->lines++;
                    if (m + 1 > pc->tmpcap) { pc->tmpcap = (m + 1) * 2 + 64; pc->tmp = (char *)realloc(pc->tmp, (size_t)pc->tmpcap); }
                    pc->tmp[m++] = *q++;
                }
                p = q + 1;
                if (p < end && *p != sep && *p != '\n' && !(*p == '\r' && p + 1 < end && p[1] == '\n')) {
                    snprintf(pc->err, sizeof pc->err, "text after a closing quote");
                    pc->err_line = line; pc->err_col = -1;
                    return -1;
                }
                s = pc->tmp; n = m;
            } else {
                s = p;
                while (p < end && *p != sep && *p != '\n') p++;
                fe = p;
                if (fe > s && fe[-1] == '\r' && (p >= end || *p == '\n')) fe--;
                n = fe - s;
            }
            if (c < pc->ncols) nls_cp_value(pc, c, s, n, line);
            if (pc->err[0]) return -1;
            c++;
            if (p < end && *p == sep) { p++; continue; }
            break;
        }
        if (p < end) { if (*p == '\r') p++; pc->lines++; p++; }      /* the '\n' */
        if (c != pc->ncols) {
            snprintf(pc->err, sizeof pc->err, "has %d fields, the header has %d", c, pc->ncols);
            pc->err_line = line; pc->err_col = -1;
            return -1;
        }
        pc->rows++;
    }
    return 0;
}
static void *nls_cp_run(void *arg) { nls_cp_parse((nls_cpiece *)arg); return NULL; }

static void nls_cp_reset(nls_cpiece *pc) {
    for (int i = 0; i < pc->ncols; i++) {
        nls_ccol *k = &pc->cols[i];
        free(k->v); free(k->sb); free(k->so);
        memset(k, 0, sizeof *k);
        k->empty_line = -1;
    }
    pc->rows = pc->cap = pc->lines = 0;
    pc->err[0] = 0;
}
static void nls_cp_free(nls_cpiece *pc) { nls_cp_reset(pc); free(pc->cols); free(pc->tmp); }

/* Split the header line into names */
static int nls_csv_header(const char *p, const char *end, int sep, nls_dcol **cols_out, const char **body) {
    int n = 0, cap = 16;
    nls_dcol *cols = (nls_dcol *)nls_dt_calloc((size_t)cap, sizeof(nls_dcol));
    const char *q = p;
    char *buf = NULL; size_t blen = 0, bcap = 0;
    for (;;) {
        blen = 0;
        if (q < end && *q == '"') {
            q++;
            for (;;) {
                if (q >= end) { nls_fail("CSV header", "a quoted field is not closed"); goto fail; }
                if (*q == '"') { if (q + 1 < end && q[1] == '"') q++; else break; }
                if (blen + 1 >= bcap) { bcap = bcap * 2 + 64; buf = (char *)realloc(buf, bcap); }
                buf[blen++] = *q++;
            }
            q++;
        } else {
            const char *s = q;
            while (q < end && *q != sep && *q != '\n') q++;
            const char *fe = q;
            if (fe > s && fe[-1] == '\r') fe--;
            if (blen + (size_t)(fe - s) + 1 >= bcap) { bcap = bcap * 2 + (size_t)(fe - s) + 64; buf = (char *)realloc(buf, bcap); }
            memcpy(buf, s, (size_t)(fe - s)); blen = (size_t)(fe - s);
        }
        if (n == cap) { cap *= 2; cols = (nls_dcol *)realloc(cols, sizeof(nls_dcol) * (size_t)cap); }
        memset(&cols[n], 0, sizeof cols[n]);
        cols[n].name = (char *)nls_dt_alloc(blen + 1);
        if (blen) memcpy(cols[n].name, buf, blen);
        cols[n].name[blen] = 0;
        n++;
        if (n > 100000) { nls_fail("CSV header", "more than 100000 columns"); goto fail; }
        if (q < end && *q == sep) { q++; continue; }
        if (q < end && *q == '\r') q++;
        if (q < end && *q == '\n') q++;
        break;
    }
    free(buf);
    *cols_out = cols; *body = q;
    return n;
fail:
    free(buf);
    for (int i = 0; i < n; i++) free(cols[i].name);
    free(cols);
    return -1;
}

static int nls_dt_threads(void) {          /* NEURALESE_DATA_THREADS overrides, for measuring */
    const char *env = getenv("NEURALESE_DATA_THREADS");
    if (env && atoi(env) > 0) return atoi(env) > 64 ? 64 : atoi(env);
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    return (int)n;
}

/* Map a whole file for reading; the length is in *len. A empty file gives a non-NULL pointer and length 0. */
static char *nls_dt_map_file(const char *path, size_t *len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { nls_fail_errno(path); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0) { nls_fail_errno(path); close(fd); return NULL; }
    if (S_ISDIR(st.st_mode)) { nls_fail(path, "is a directory"); close(fd); return NULL; }
    *len = (size_t)st.st_size;
    if (*len == 0) { close(fd); return (char *)""; }
    void *m = mmap(NULL, *len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { nls_fail_errno(path); return NULL; }
    return (char *)m;
}

/* Read a CSV file into a table with one part in memory. types: per column "", "i64", "i32", "f64", "f32", "str". */
static nls_dtab *nls_csv_read(const char *path, int sep, nls_list *types) {
    size_t len;
    char *m = nls_dt_map_file(path, &len);
    if (!m) return NULL;
    char *base = m;
    size_t base_len = len;
    const char *end = m + len, *body;
    if (len >= 3 && (unsigned char)m[0] == 0xEF && (unsigned char)m[1] == 0xBB && (unsigned char)m[2] == 0xBF) m += 3, len -= 3;
    nls_dtab *t = NULL;
    nls_dcol *cols = NULL;
    int ncols = len ? nls_csv_header(m, end, sep, &cols, &body) : -1;
    if (ncols < 0) { if (!len) nls_fail(path, "the file is empty, so it has no header"); goto unmap; }
    int *floor = (int *)nls_dt_calloc((size_t)ncols, sizeof(int)), *fixed = (int *)nls_dt_calloc((size_t)ncols, sizeof(int));
    int *want = (int *)nls_dt_calloc((size_t)ncols, sizeof(int));
    for (int c = 0; c < ncols; c++) { floor[c] = NLS_K_NONE; want[c] = -1; }
    if (types && types->len) {
        if (types->len != ncols) {
            char msg[120]; snprintf(msg, sizeof msg, "%ld types given for %d columns", types->len, ncols);
            nls_fail(path, msg); goto cleanup;
        }
        for (int c = 0; c < ncols; c++) {
            nls_str *s = ((nls_str **)types->data)[c];
            if (s->len == 0) continue;
            int d = nls_dt_code(s->data, s->len);
            if (d < 0) {
                char msg[160]; snprintf(msg, sizeof msg, "unknown type \"%.20s\" for column \"%.60s\" (use i64, i32, f64, f32 or str)", s->data, cols[c].name);
                nls_fail(path, msg); goto cleanup;
            }
            want[c] = d; fixed[c] = 1;
            floor[c] = d == NLS_DT_STR ? NLS_K_STR : NLS_DT_ISINT(d) ? NLS_K_INT : NLS_K_FLOAT;
        }
    }
    {
        /* pieces: split at line ends outside quotes */
        int np = len - (size_t)(body - m) > (1u << 20) ? nls_dt_threads() * 2 : 1;
        const char **cut = (const char **)nls_dt_alloc(sizeof(char *) * (size_t)(np + 1));
        cut[0] = body; cut[np] = end;
        const char *q = body;
        int64_t quotes = 0;
        size_t span = (size_t)(end - body) / (size_t)np;
        for (int i = 1; i < np; i++) {
            const char *target = body + span * (size_t)i;
            if (target < cut[i - 1]) target = cut[i - 1];
            while (q < target) {                         /* quotes before the target, at the speed of memchr */
                const char *h = (const char *)memchr(q, '"', (size_t)(target - q));
                if (!h) { q = target; break; }
                quotes++; q = h + 1;
            }
            const char *r = q;
            int odd = (int)(quotes & 1);
            while (r < end && !(*r == '\n' && !odd)) { if (*r == '"') { odd ^= 1; quotes++; } r++; }
            if (r < end) r++;
            q = r;
            cut[i] = r;
        }
        nls_cpiece *pcs = (nls_cpiece *)nls_dt_calloc((size_t)np, sizeof(nls_cpiece));
        for (int i = 0; i < np; i++) {
            pcs[i].p = cut[i]; pcs[i].end = cut[i + 1]; pcs[i].ncols = ncols; pcs[i].sep = sep;
            pcs[i].floor = floor; pcs[i].fixed = fixed;
            pcs[i].cols = (nls_ccol *)nls_dt_calloc((size_t)ncols, sizeof(nls_ccol));
            for (int c = 0; c < ncols; c++) pcs[i].cols[c].empty_line = -1;
        }
        free(cut);
        pthread_t *th = (pthread_t *)nls_dt_alloc(sizeof(pthread_t) * (size_t)np);
#define NLS_CP_ALL()                                                                                      \
        do {                                                                                                 \
            if (np == 1) nls_cp_parse(&pcs[0]);                                                              \
            else {                                                                                           \
                for (int i = 0; i < np; i++) if (pthread_create(&th[i], NULL, nls_cp_run, &pcs[i])) nls_cp_parse(&pcs[i]), th[i] = 0; \
                for (int i = 0; i < np; i++) if (th[i]) pthread_join(th[i], NULL);                           \
            }                                                                                                \
        } while (0)
        NLS_CP_ALL();
        int failed = 0;
        int64_t line0 = 1;                              /* the header is line 1 */
        for (int i = 0; i < np && !failed; i++) {
            if (pcs[i].err[0]) {
                int64_t l = pcs[i].err_line + line0; int c = pcs[i].err_col;
                char msg[512];
                if (c < 0) snprintf(msg, sizeof msg, "line %lld %s", (long long)l, pcs[i].err);
                else snprintf(msg, sizeof msg, "line %lld, column \"%.60s\": %s", (long long)l, cols[c].name, pcs[i].err);
                nls_fail(path, msg);
                failed = 1;
            }
            line0 += pcs[i].lines;
        }
        if (!failed) {
            /* kinds over the whole file; pieces that met text in a number column parse again as str */
            int *kind = (int *)nls_dt_calloc((size_t)ncols, sizeof(int)), again = 0;
            for (int c = 0; c < ncols; c++) {
                int k = floor[c] == NLS_K_STR ? NLS_K_STR : NLS_K_NONE;
                for (int i = 0; i < np; i++) {
                    if (pcs[i].cols[c].need_str) k = NLS_K_STR;
                    else if (pcs[i].cols[c].kind > k) k = pcs[i].cols[c].kind;
                }
                if (k == NLS_K_NONE) k = fixed[c] ? floor[c] : NLS_K_STR;    /* only empty values */
                if (k == NLS_K_STR && floor[c] != NLS_K_STR) { floor[c] = NLS_K_STR; again = 1; }
                kind[c] = k;
            }
            if (again) {
                for (int i = 0; i < np; i++) nls_cp_reset(&pcs[i]);
                NLS_CP_ALL();
            }
#undef NLS_CP_ALL
            /* missing numbers are errors */
            line0 = 1;
            for (int i = 0; i < np && !failed; i++) {
                for (int c = 0; c < ncols && !failed; c++)
                    if (kind[c] != NLS_K_STR && pcs[i].cols[c].empty_line >= 0) {
                        char msg[300];
                        snprintf(msg, sizeof msg, "line %lld, column \"%.60s\": a number is missing",
                                 (long long)(pcs[i].cols[c].empty_line + line0), cols[c].name);
                        nls_fail(path, msg); failed = 1;
                    }
                line0 += pcs[i].lines;
            }
            if (!failed) {
                int64_t rows = 0;
                for (int i = 0; i < np; i++) rows += pcs[i].rows;
                for (int c = 0; c < ncols; c++) {
                    cols[c].dtype = want[c] >= 0 ? want[c] : kind[c] == NLS_K_INT ? NLS_DT_I64 : kind[c] == NLS_K_FLOAT ? NLS_DT_F64 : NLS_DT_STR;
                    nls_dcol_set_shape(&cols[c], 0, NULL);
                }
                t = nls_dtab_new(ncols, cols, 1);
                nls_dpart *pt = &t->parts[0];
                pt->rows = rows; pt->owns = 1;
                for (int c = 0; c < ncols && !failed; c++) {
                    int d = cols[c].dtype;
                    if (d == NLS_DT_STR) {
                        int64_t chars = 0;
                        for (int i = 0; i < np; i++) chars += pcs[i].cols[c].slen;
                        int64_t *o = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)(rows + 1));
                        char *b = (char *)nls_dt_alloc((size_t)chars);
                        int64_t r = 0, at = 0;
                        o[0] = 0;
                        for (int i = 0; i < np; i++) {
                            nls_ccol *k = &pcs[i].cols[c];
                            for (int64_t j = 0; j < pcs[i].rows; j++) o[++r] = at + k->so[j + 1];
                            if (k->slen) memcpy(b + at, k->sb, (size_t)k->slen);
                            at += k->slen;
                        }
                        pt->offs[c] = o; pt->data[c] = b;
                    } else {
                        char *b = (char *)nls_dt_alloc((size_t)(rows * nls_dt_size(d)));
                        int64_t r = 0;
                        for (int i = 0; i < np && !failed; i++) {
                            nls_ccol *k = &pcs[i].cols[c];
                            int src_float = k->kind == NLS_K_FLOAT;
                            for (int64_t j = 0; j < pcs[i].rows; j++, r++) {
                                int64_t iv = k->v[j]; double fv;
                                if (src_float) memcpy(&fv, &k->v[j], 8); else fv = (double)iv;
                                switch (d) {
                                case NLS_DT_I64: ((int64_t *)b)[r] = iv; break;
                                case NLS_DT_F64: ((double *)b)[r] = fv; break;
                                case NLS_DT_F32: ((float *)b)[r] = (float)fv; break;
                                case NLS_DT_I32:
                                    if (iv < INT32_MIN || iv > INT32_MAX) {
                                        char msg[200]; snprintf(msg, sizeof msg, "column \"%.60s\": %lld does not fit in i32", cols[c].name, (long long)iv);
                                        nls_fail(path, msg); failed = 1; j = pcs[i].rows; break;
                                    }
                                    ((int32_t *)b)[r] = (int32_t)iv; break;
                                }
                            }
                        }
                        pt->data[c] = b;
                    }
                }
                nls_dtab_index(t);
                if (failed) { nls_dtab_free(t); t = NULL; }
            }
            free(kind);
        }
        for (int i = 0; i < np; i++) nls_cp_free(&pcs[i]);
        free(pcs); free(th);
    }
cleanup:
    free(floor); free(fixed); free(want);
    for (int c = 0; c < ncols; c++) free(cols[c].name);
    free(cols);
unmap:
    if (base_len) munmap(base, base_len);
    return t;
}

/* -- .nld files ---------------------------------------------------------------------------------------------- */
/* header (little-endian): magic[8] | u32 version | u32 ncols | u64 rows | u64 header_len | u64 checksum |
   per column: u16 name_len, name, u8 dtype, u8 ndim, u16 0, i64 shape[ndim], u64 data_off, u64 data_len,
   u64 offs_off (0 for fixed-size columns). checksum: FNV-1a 64 of the header with the checksum field as zeros. */
#define NLS_NLD_VERSION 1
static uint64_t nls_fnv(const unsigned char *p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= UINT64_C(0x100000001b3); }
    return h;
}
static uint64_t nls_nld_checksum(const unsigned char *h, size_t n) {
    static const unsigned char zero[8];
    uint64_t x = nls_fnv(h, 32, UINT64_C(0xcbf29ce484222325));
    x = nls_fnv(zero, 8, x);
    return nls_fnv(h + 40, n - 40, x);
}
typedef struct { unsigned char *p; size_t n, cap; } nls_dbuf;
static void nls_db_put(nls_dbuf *b, const void *x, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2 + 256; b->p = (unsigned char *)realloc(b->p, b->cap); if (!b->p) exit(102); }
    memcpy(b->p + b->n, x, n); b->n += n;
}
static void nls_db_u64(nls_dbuf *b, uint64_t v) { nls_db_put(b, &v, 8); }
static int64_t nls_align(int64_t x) { return (x + NLS_DT_ALIGN - 1) & ~(int64_t)(NLS_DT_ALIGN - 1); }

static int nls_dt_write_zeros(FILE *f, int64_t n) {
    static const char z[NLS_DT_ALIGN];
    while (n > 0) { size_t k = n > NLS_DT_ALIGN ? NLS_DT_ALIGN : (size_t)n; if (fwrite(z, 1, k, f) != k) return -1; n -= (int64_t)k; }
    return 0;
}
/* the characters of global rows [r0, r1) of str column c: total length, and optionally written to f */
static int64_t nls_dt_str_chars(nls_dtab *t, int c, int64_t r0, int64_t r1, FILE *f, int64_t **offs_out) {
    int64_t total = 0;
    int64_t *o = offs_out ? (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)(r1 - r0 + 1)) : NULL;
    if (o) o[0] = 0;
    int64_t k = 0;
    for (int i = 0; i < t->nparts && r0 < r1; i++) {
        nls_dpart *p = &t->parts[i];
        int64_t a = r0 - t->start[i], b = r1 - t->start[i];
        if (b <= 0 || a >= p->rows) continue;
        if (a < 0) a = 0;
        if (b > p->rows) b = p->rows;
        int64_t first, last, x, y;
        if (nls_dpart_str_span(p, c, a, &first, &y) || nls_dpart_str_span(p, c, b - 1, &x, &last)) { free(o); return -1; }
        if (o) for (int64_t r = a; r < b; r++) {
            if (nls_dpart_str_span(p, c, r, &x, &y)) { free(o); return -1; }
            o[k + 1] = o[k] + (y - x); k++;
        }
        if (f && last > first) {
            if (p->mode == 0) { if (fwrite(p->data[c] + first, 1, (size_t)(last - first), f) != (size_t)(last - first)) goto werr; }
            else {
                char *buf = (char *)nls_dt_alloc(1 << 20);
                for (int64_t at = first; at < last;) {
                    int64_t n = last - at < (1 << 20) ? last - at : (1 << 20);
                    if (nls_dpart_str_bytes(p, c, at, at + n, buf)) { free(buf); free(o); return -1; }
                    if (fwrite(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); goto werr; }
                    at += n;
                }
                free(buf);
            }
        }
        total += last - first;
    }
    if (offs_out) *offs_out = o;
    return total;
werr:
    nls_fail_errno("write");
    free(o);
    return -1;
}
static int nls_dt_write_fixed(nls_dtab *t, int c, int64_t r0, int64_t r1, FILE *f) {
    const nls_dcol *col = &t->cols[c];
    char *buf = NULL;
    for (int i = 0; i < t->nparts; i++) {
        nls_dpart *p = &t->parts[i];
        int64_t a = r0 - t->start[i], b = r1 - t->start[i];
        if (b <= 0 || a >= p->rows) continue;
        if (a < 0) a = 0;
        if (b > p->rows) b = p->rows;
        if (p->mode == 0) {
            size_t n = (size_t)((b - a) * col->row_bytes);
            if (n && fwrite(p->data[c] + a * col->row_bytes, 1, n, f) != n) { nls_fail_errno("write"); return -1; }
        } else {
            int64_t step = col->row_bytes ? (1 << 22) / col->row_bytes + 1 : 1;
            if (!buf) buf = (char *)nls_dt_alloc((size_t)(step * col->row_bytes));
            for (int64_t r = a; r < b; r += step) {
                int64_t n = b - r < step ? b - r : step;
                if (nls_dpart_copy_rows(p, col, c, r, n, buf)) { free(buf); return -1; }
                if (fwrite(buf, 1, (size_t)(n * col->row_bytes), f) != (size_t)(n * col->row_bytes)) { free(buf); nls_fail_errno("write"); return -1; }
            }
        }
    }
    free(buf);
    return 0;
}
/* write global rows [r0, r1) as one .nld file, through a temporary name */
static int nls_dt_write_range(nls_dtab *t, const char *path, int64_t r0, int64_t r1) {
    int64_t rows = r1 - r0;
    int nc = t->ncols;
    int64_t *chars = (int64_t *)nls_dt_calloc((size_t)nc, sizeof(int64_t));
    for (int c = 0; c < nc; c++)
        if (t->cols[c].dtype == NLS_DT_STR && (chars[c] = nls_dt_str_chars(t, c, r0, r1, NULL, NULL)) < 0) { free(chars); return -1; }
    /* the header, with offsets filled once its length is known */
    nls_dbuf h = {0};
    size_t hlen = 40;
    for (int c = 0; c < nc; c++) hlen += 2 + strlen(t->cols[c].name) + 4 + 8 * (size_t)t->cols[c].ndim + 24;
    int64_t at = nls_align((int64_t)hlen);
    nls_db_put(&h, NLS_DT_MAGIC, 8);
    uint32_t u = NLS_NLD_VERSION; nls_db_put(&h, &u, 4);
    u = (uint32_t)nc; nls_db_put(&h, &u, 4);
    nls_db_u64(&h, (uint64_t)rows); nls_db_u64(&h, hlen); nls_db_u64(&h, 0);
    int64_t *doff = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)nc), *ooff = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)nc);
    for (int c = 0; c < nc; c++) {
        const nls_dcol *col = &t->cols[c];
        uint16_t nl = (uint16_t)strlen(col->name);
        nls_db_put(&h, &nl, 2); nls_db_put(&h, col->name, nl);
        unsigned char d[4] = {(unsigned char)col->dtype, (unsigned char)col->ndim, 0, 0};
        nls_db_put(&h, d, 4);
        for (int i = 0; i < col->ndim; i++) nls_db_u64(&h, (uint64_t)col->shape[i]);
        int64_t dlen;
        if (col->dtype == NLS_DT_STR) { ooff[c] = at; at = nls_align(at + (rows + 1) * 8); dlen = chars[c]; }
        else { ooff[c] = 0; dlen = rows * col->row_bytes; }
        doff[c] = at;
        nls_db_u64(&h, (uint64_t)at); nls_db_u64(&h, (uint64_t)dlen); nls_db_u64(&h, (uint64_t)ooff[c]);
        at = nls_align(at + dlen);
    }
    uint64_t sum = nls_nld_checksum(h.p, h.n);
    memcpy(h.p + 32, &sum, 8);
    size_t pl = strlen(path);
    char *tmp = (char *)nls_dt_alloc(pl + 16);
    snprintf(tmp, pl + 16, "%s.tmp%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    int rc = -1;
    if (!f) { nls_fail_errno(tmp); goto out; }
    setvbuf(f, NULL, _IOFBF, 1 << 20);
    int64_t pos = (int64_t)h.n;
    if (fwrite(h.p, 1, h.n, f) != h.n) goto werr;
    for (int c = 0; c < nc; c++) {
        const nls_dcol *col = &t->cols[c];
        if (col->dtype == NLS_DT_STR) {
            if (nls_dt_write_zeros(f, ooff[c] - pos)) goto werr;
            int64_t *o = NULL;
            if (nls_dt_str_chars(t, c, r0, r1, NULL, &o) < 0) goto fail;
            if (fwrite(o, 8, (size_t)(rows + 1), f) != (size_t)(rows + 1)) { free(o); goto werr; }
            free(o);
            pos = ooff[c] + (rows + 1) * 8;
            if (nls_dt_write_zeros(f, doff[c] - pos)) goto werr;
            if (nls_dt_str_chars(t, c, r0, r1, f, NULL) < 0) goto fail;
            pos = doff[c] + chars[c];
        } else {
            if (nls_dt_write_zeros(f, doff[c] - pos)) goto werr;
            if (nls_dt_write_fixed(t, c, r0, r1, f)) goto fail;
            pos = doff[c] + rows * col->row_bytes;
        }
    }
    if (nls_dt_write_zeros(f, nls_align(pos) - pos)) goto werr;
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) goto werr;
    if (fclose(f) != 0) { f = NULL; goto werr; }
    f = NULL;
    if (rename(tmp, path) != 0) { nls_fail_errno(path); goto fail; }
    rc = 0;
    goto out;
werr:
    nls_fail_errno(tmp);
fail:
    if (f) fclose(f);
    remove(tmp);
out:
    free(tmp); free(h.p); free(doff); free(ooff); free(chars);
    return rc;
}

/* read and check the header of one .nld file into part p (columns into *cols when cols_out, else compared) */
static int nls_nld_open_part(const char *path, int mode, nls_dpart *p, int *ncols_io, nls_dcol **cols_io) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { nls_fail_errno(path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { nls_fail_errno(path); close(fd); return -1; }
    int64_t size = st.st_size;
    unsigned char fixed[40];
    char msg[300];
    nls_dcol *cols = NULL;
    int ncols = 0;
    unsigned char *h = NULL;
    void *map = NULL;
    memset(fixed, 0, sizeof fixed);
    if (size < 8 || pread(fd, fixed, size < 40 ? (size_t)size : 40, 0) < 8 || memcmp(fixed, NLS_DT_MAGIC, 8)) { nls_fail(path, "not a .nld file"); goto bad; }
    if (size < 40) { nls_fail(path, "not a .nld file (too short)"); goto bad; }
    uint32_t ver, nc; uint64_t rows, hlen, sum;
    memcpy(&ver, fixed + 8, 4); memcpy(&nc, fixed + 12, 4); memcpy(&rows, fixed + 16, 8);
    memcpy(&hlen, fixed + 24, 8); memcpy(&sum, fixed + 32, 8);
    if (ver != NLS_NLD_VERSION) { snprintf(msg, sizeof msg, ".nld version %u; this program reads version %d", ver, NLS_NLD_VERSION); nls_fail(path, msg); goto bad; }
    if (hlen < 40 || hlen > (uint64_t)size || hlen > (64u << 20) || nc == 0 || nc > 100000 || rows > (UINT64_C(1) << 50)) { nls_fail(path, "damaged .nld header"); goto bad; }
    h = (unsigned char *)nls_dt_alloc((size_t)hlen);
    if (nls_dt_pread_all(fd, h, (size_t)hlen, 0)) goto bad;
    if (nls_nld_checksum(h, (size_t)hlen) != sum) { nls_fail(path, "damaged .nld header (checksum)"); goto bad; }
    ncols = (int)nc;
    cols = (nls_dcol *)nls_dt_calloc((size_t)ncols, sizeof(nls_dcol));
    p->data = (char **)nls_dt_calloc((size_t)ncols, sizeof(char *));
    p->offs = (int64_t **)nls_dt_calloc((size_t)ncols, sizeof(int64_t *));
    p->rows = (int64_t)rows;
    p->mode = mode;
    p->data_off = (int64_t *)nls_dt_calloc((size_t)ncols, 8);
    p->data_len = (int64_t *)nls_dt_calloc((size_t)ncols, 8);
    p->offs_off = (int64_t *)nls_dt_calloc((size_t)ncols, 8);
    size_t q = 40;
#define NEED(n) do { if (q + (n) > hlen) { nls_fail(path, "damaged .nld header"); goto bad; } } while (0)
    for (int c = 0; c < ncols; c++) {
        uint16_t nl; NEED(2); memcpy(&nl, h + q, 2); q += 2;
        NEED(nl); cols[c].name = (char *)nls_dt_alloc((size_t)nl + 1); memcpy(cols[c].name, h + q, nl); cols[c].name[nl] = 0; q += nl;
        NEED(4); cols[c].dtype = h[q]; int nd = h[q + 1]; q += 4;
        if (nls_dt_size(cols[c].dtype) == 0 && cols[c].dtype != NLS_DT_STR) { nls_fail(path, "unknown element type in .nld header"); goto bad; }
        if (nd > NLS_DT_MAXDIM || (cols[c].dtype == NLS_DT_STR && nd)) { nls_fail(path, "damaged .nld header (shape)"); goto bad; }
        int64_t sh[NLS_DT_MAXDIM], prod = 1;
        for (int i = 0; i < nd; i++) {
            NEED(8); memcpy(&sh[i], h + q, 8); q += 8;
            if (sh[i] < 0 || __builtin_mul_overflow(prod, sh[i], &prod) || prod > (INT64_C(1) << 40)) { nls_fail(path, "damaged .nld header (shape)"); goto bad; }
        }
        nls_dcol_set_shape(&cols[c], nd, sh);
        uint64_t doff, dlen, ooff;
        NEED(24); memcpy(&doff, h + q, 8); memcpy(&dlen, h + q + 8, 8); memcpy(&ooff, h + q + 16, 8); q += 24;
        uint64_t want;
        if (doff > (uint64_t)size || dlen > (uint64_t)size - doff || (doff & 63)) goto range;
        if (cols[c].dtype == NLS_DT_STR) {
            if (ooff > (uint64_t)size || (ooff & 7) || (rows + 1) * 8 > (uint64_t)size - ooff) goto range;
        } else {
            if (__builtin_mul_overflow(rows, (uint64_t)cols[c].row_bytes, &want) || want != dlen) goto range;
        }
        p->data_off[c] = (int64_t)doff; p->data_len[c] = (int64_t)dlen; p->offs_off[c] = (int64_t)ooff;
        continue;
    range:
        snprintf(msg, sizeof msg, "damaged .nld file: column \"%.60s\" does not fit in the file", cols[c].name);
        nls_fail(path, msg); goto bad;
    }
#undef NEED
    if (mode == 0 && size > 0) {
        map = mmap(NULL, (size_t)size, PROT_READ, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) { map = NULL; nls_fail_errno(path); goto bad; }
        p->map = map; p->map_len = (size_t)size;
        for (int c = 0; c < ncols; c++) {
            p->data[c] = (char *)map + p->data_off[c];
            if (cols[c].dtype == NLS_DT_STR) p->offs[c] = (int64_t *)((char *)map + p->offs_off[c]);
        }
        close(fd);
        fd = -1;
    }
    p->fd = fd;
    free(h);
    if (*cols_io == NULL) { *cols_io = cols; *ncols_io = ncols; return 0; }
    /* a later shard: same columns */
    int same = ncols == *ncols_io;
    for (int c = 0; same && c < ncols; c++) {
        const nls_dcol *a = &cols[c], *b = &(*cols_io)[c];
        same = !strcmp(a->name, b->name) && a->dtype == b->dtype && a->ndim == b->ndim &&
               !memcmp(a->shape, b->shape, sizeof(int64_t) * (size_t)a->ndim);
    }
    for (int c = 0; c < ncols; c++) free(cols[c].name);
    free(cols);
    if (!same) { nls_fail(path, "this shard's columns differ from the first shard's"); return -1; }
    return 0;
bad:
    if (cols) for (int c = 0; c < ncols; c++) free(cols[c].name);
    free(cols); free(h);
    if (fd >= 0) close(fd);
    p->fd = -1;
    if (p->map) { munmap(p->map, p->map_len); p->map = NULL; }
    return -1;
}

/* the shard files listed in dir/dataset.json, in order: the "file" values, nothing else is needed */
static char **nls_dt_manifest(const char *dir, int *n_out) {
    size_t dl = strlen(dir);
    char *mp = (char *)nls_dt_alloc(dl + 16);
    snprintf(mp, dl + 16, "%s/dataset.json", dir);
    size_t len;
    char *m = nls_dt_map_file(mp, &len);
    free(mp);
    if (!m) return NULL;
    int n = 0, cap = 16;
    char **files = (char **)nls_dt_alloc(sizeof(char *) * (size_t)cap);
    const char *p = m, *end = m + len;
    while (p < end) {
        const char *k = memchr(p, '"', (size_t)(end - p));
        if (!k) break;
        if ((size_t)(end - k) > 6 && !memcmp(k, "\"file\"", 6)) {
            const char *v = k + 6;
            while (v < end && (*v == ' ' || *v == ':' || *v == '\t' || *v == '\n' || *v == '\r')) v++;
            if (v >= end || *v != '"') break;
            const char *e = memchr(v + 1, '"', (size_t)(end - v - 1));
            if (!e) break;
            size_t fl = (size_t)(e - v - 1);
            if (!fl || memchr(v + 1, '/', fl) || memchr(v + 1, '\\', fl) || (fl >= 2 && v[1] == '.' && v[2] == '.')) {
                nls_fail("dataset.json", "a shard name must be a plain file name in the same directory");
                goto bad;
            }
            if (n == cap) { cap *= 2; files = (char **)realloc(files, sizeof(char *) * (size_t)cap); }
            files[n] = (char *)nls_dt_alloc(dl + fl + 2);
            snprintf(files[n], dl + fl + 2, "%s/%.*s", dir, (int)fl, v + 1);
            n++;
            p = e + 1;
        } else {
            const char *e = memchr(k + 1, '"', (size_t)(end - k - 1));
            p = e ? e + 1 : end;
        }
    }
    if (len) munmap(m, len);
    if (n == 0) { nls_fail("dataset.json", "no shards listed"); free(files); return NULL; }
    *n_out = n;
    return files;
bad:
    for (int i = 0; i < n; i++) free(files[i]);
    free(files);
    if (len) munmap(m, len);
    return NULL;
}

static nls_dtab *nls_dt_open(const char *path, int mode) {
    struct stat st;
    if (stat(path, &st) != 0) { nls_fail_errno(path); return NULL; }
    char **files; int nf;
    if (S_ISDIR(st.st_mode)) { files = nls_dt_manifest(path, &nf); if (!files) return NULL; }
    else { nf = 1; files = (char **)nls_dt_alloc(sizeof(char *)); files[0] = strdup(path); }
    nls_dtab *t = (nls_dtab *)nls_dt_calloc(1, sizeof *t);
    t->parts = (nls_dpart *)nls_dt_calloc((size_t)nf, sizeof(nls_dpart));
    int ok = 1;
    for (int i = 0; i < nf && ok; i++) {
        nls_dpart *p = &t->parts[i];
        p->fd = -1;
        t->nparts = i + 1;
        if (nls_nld_open_part(files[i], mode, p, &t->ncols, &t->cols)) ok = 0;
    }
    for (int i = 0; i < nf; i++) free(files[i]);
    free(files);
    if (!ok) { nls_dtab_free(t); return NULL; }
    nls_dtab_index(t);
    return t;
}

/* -- table operations ---------------------------------------------------------------------------------------- */
/* element e (flat, over rows) of numeric column c as double / int64 */
static nls_dtab *nls_dt_materialize(nls_dtab *t, int nkeep, const int *keep, const nls_dcol *newcols) {
    /* a new in-memory table whose columns are copies of t's columns `keep` (fixed-size or str) */
    nls_dtab *n = nls_dtab_new(nkeep, newcols, 1);
    nls_dpart *np = &n->parts[0];
    np->rows = t->rows; np->owns = 1;
    for (int j = 0; j < nkeep; j++) {
        int c = keep[j];
        if (t->cols[c].dtype == NLS_DT_STR) {
            int64_t *o = NULL;
            int64_t chars = nls_dt_str_chars(t, c, 0, t->rows, NULL, &o);
            if (chars < 0) { nls_dtab_free(n); return NULL; }
            char *b = (char *)nls_dt_alloc((size_t)chars);
            int64_t at = 0;
            for (int i = 0; i < t->nparts; i++) {
                nls_dpart *p = &t->parts[i];
                if (!p->rows) continue;
                int64_t a, x, y, z;
                if (nls_dpart_str_span(p, c, 0, &a, &x) || nls_dpart_str_span(p, c, p->rows - 1, &y, &z) ||
                    nls_dpart_str_bytes(p, c, a, z, b + at)) { free(o); free(b); nls_dtab_free(n); return NULL; }
                at += z - a;
            }
            np->offs[j] = o; np->data[j] = b;
        } else {
            const nls_dcol *col = &t->cols[c];
            char *b = (char *)nls_dt_alloc((size_t)(t->rows * col->row_bytes));
            for (int i = 0; i < t->nparts; i++)
                if (t->parts[i].rows && nls_dpart_copy_rows(&t->parts[i], col, c, 0, t->parts[i].rows, b + t->start[i] * col->row_bytes)) {
                    free(b); nls_dtab_free(n); return NULL;
                }
            np->data[j] = b;
        }
    }
    nls_dtab_index(n);
    return n;
}
static int nls_dt_convert(const char *src, int sd, char *dst, int dd, int64_t n, const char *name) {
    for (int64_t i = 0; i < n; i++) {
        double f = 0; int64_t v = 0;
        switch (sd) {
        case NLS_DT_F32: f = ((const float *)src)[i]; break;
        case NLS_DT_F64: f = ((const double *)src)[i]; break;
        case NLS_DT_I32: v = ((const int32_t *)src)[i]; f = (double)v; break;
        case NLS_DT_I64: v = ((const int64_t *)src)[i]; f = (double)v; break;
        }
        switch (dd) {
        case NLS_DT_F32: ((float *)dst)[i] = (float)f; break;
        case NLS_DT_F64: ((double *)dst)[i] = f; break;
        case NLS_DT_I64: ((int64_t *)dst)[i] = v; break;
        case NLS_DT_I32:
            if (v < INT32_MIN || v > INT32_MAX) {
                char msg[200]; snprintf(msg, sizeof msg, "column \"%.60s\": %lld does not fit in i32", name, (long long)v);
                nls_fail(msg, NULL); return -1;
            }
            ((int32_t *)dst)[i] = (int32_t)v; break;
        }
    }
    return 0;
}
static int nls_dt_check_cast(const nls_dcol *col, int to) {
    char msg[200];
    if (col->dtype == NLS_DT_STR || to == NLS_DT_STR) {
        snprintf(msg, sizeof msg, "column \"%.60s\" is %s; only number columns convert, to number types", col->name, nls_dt_name(col->dtype));
        nls_fail(msg, NULL); return -1;
    }
    if (NLS_DT_ISFLOAT(col->dtype) && NLS_DT_ISINT(to)) {
        snprintf(msg, sizeof msg, "column \"%.60s\" is %s; a float column does not convert to %s", col->name, nls_dt_name(col->dtype), nls_dt_name(to));
        nls_fail(msg, NULL); return -1;
    }
    return 0;
}

/* -- externs: tables ----------------------------------------------------------------------------------------- */
static char *nls_dt_cname(nls_str *s) { return nls_cstr(s); }

int64_t nls_data_read_csv(nls_str *path, int64_t sep, nls_list *types) {
    if (sep <= 0 || sep > 127 || sep == '"' || sep == '\n' || sep == '\r') { nls_fail("CSV", "the separator must be one ASCII character other than a quote or a line end"); return 0; }
    char *p = nls_dt_cname(path);
    nls_dtab *t = nls_csv_read(p, (int)sep, types);
    free(p);
    return t ? nls_dt_register(t) : 0;
}
int64_t nls_data_open(nls_str *path, int64_t mode) {
    char *p = nls_dt_cname(path);
    nls_dtab *t = nls_dt_open(p, mode ? 1 : 0);
    free(p);
    return t ? nls_dt_register(t) : 0;
}
void nls_data_close(int64_t h) {
    pthread_mutex_lock(&nls_dt_lock);
    nls_dtab *t = NULL;
    if (h >= 1 && h <= nls_dt_ntabs) { t = nls_dt_tabs[h - 1]; nls_dt_tabs[h - 1] = NULL; }
    if (t && t->holders > 0) { t->closed = 1; t = NULL; }    /* the last loader frees it */
    pthread_mutex_unlock(&nls_dt_lock);
    nls_dtab_free(t);
}
int64_t nls_data_rows(int64_t h) { nls_dtab *t = nls_dt_get(h); return t ? t->rows : 0; }
int64_t nls_data_parts(int64_t h) { nls_dtab *t = nls_dt_get(h); return t ? t->nparts : 0; }
nls_list *nls_data_columns(int64_t h) {
    nls_list *l = nls_list_new(sizeof(nls_str *), nls_drop_str);
    nls_dtab *t = nls_dt_get(h);
    if (t) for (int c = 0; c < t->ncols; c++) { nls_str *s = nls_str_make(t->cols[c].name, (long)strlen(t->cols[c].name)); nls_list_push(l, &s); }
    return l;
}
static int nls_dt_col(nls_dtab *t, nls_str *name) {
    for (int c = 0; c < t->ncols; c++) if ((long)strlen(t->cols[c].name) == name->len && !memcmp(t->cols[c].name, name->data, (size_t)name->len)) return c;
    char msg[200]; snprintf(msg, sizeof msg, "no column named \"%.60s\"", name->data);
    nls_fail(msg, NULL);
    return -1;
}
int64_t nls_data_col(int64_t h, nls_str *name) {
    nls_dtab *t = nls_dt_get(h);
    return t ? nls_dt_col(t, name) : -1;
}
nls_str *nls_data_dtype(int64_t h, int64_t c) {
    nls_dtab *t = nls_dt_get(h);
    if (!t || c < 0 || c >= t->ncols) return nls_empty();
    const char *n = nls_dt_name(t->cols[c].dtype);
    return nls_str_make(n, 3);
}
nls_list *nls_data_shape(int64_t h, int64_t c) {
    nls_list *l = nls_list_new(sizeof(int64_t), NULL);
    nls_dtab *t = nls_dt_get(h);
    if (t && c >= 0 && c < t->ncols) for (int i = 0; i < t->cols[c].ndim; i++) nls_list_push(l, &t->cols[c].shape[i]);
    return l;
}
/* a column as a list: kind 0 ints, 1 floats, 2 strs. Rows [r0, r1). */
static int nls_dt_kind_ok(const nls_dcol *col, int kind) {
    int ok = kind == 0 ? NLS_DT_ISINT(col->dtype) : kind == 1 ? NLS_DT_ISFLOAT(col->dtype) : col->dtype == NLS_DT_STR;
    if (!ok) {
        static const char *want[] = {"ints", "floats", "strs"};
        char msg[200];
        snprintf(msg, sizeof msg, "column \"%.60s\" is %s; %s() needs %s", col->name, nls_dt_name(col->dtype), want[kind],
                 kind == 0 ? "i64 or i32" : kind == 1 ? "f64 or f32" : "str");
        nls_fail(msg, NULL);
    }
    return ok;
}
static nls_list *nls_dt_values(int64_t h, int64_t c, int64_t r0, int64_t r1, int kind) {
    nls_list *l = nls_list_new(kind == 2 ? (long)sizeof(nls_str *) : 8, kind == 2 ? nls_drop_str : NULL);
    nls_dtab *t = nls_dt_get(h);
    if (!t) return l;
    if (c < 0 || c >= t->ncols) { nls_fail("no such column", NULL); return l; }
    if (r0 < 0 || r1 > t->rows || r0 > r1) {
        char msg[160]; snprintf(msg, sizeof msg, "rows %lld to %lld are out of range for a table of %lld rows", (long long)r0, (long long)r1, (long long)t->rows);
        nls_fail(msg, NULL); return l;
    }
    const nls_dcol *col = &t->cols[c];
    if (!nls_dt_kind_ok(col, kind)) return l;
    if (kind == 2) {
        char *buf = NULL; int64_t bcap = 0;
        for (int64_t r = r0; r < r1; r++) {
            int i = nls_dt_find_part(t, r);
            nls_dpart *p = &t->parts[i];
            int64_t a, b;
            if (nls_dpart_str_span(p, (int)c, r - t->start[i], &a, &b)) return l;
            if (b - a > bcap) { bcap = (b - a) * 2; free(buf); buf = (char *)nls_dt_alloc((size_t)bcap); }
            if (nls_dpart_str_bytes(p, (int)c, a, b, buf)) { free(buf); return l; }
            nls_str *s = nls_str_make(buf ? buf : "", (long)(b - a));
            nls_list_push(l, &s);
        }
        free(buf);
        return l;
    }
    int64_t n = (r1 - r0) * col->row_elems;
    l->data = (char *)realloc(l->data, (size_t)(n ? n : 1) * 8);
    if (!l->data) exit(102);
    l->cap = n ? n : 1;
    char *raw = (char *)nls_dt_alloc((size_t)((r1 - r0) * col->row_bytes));
    for (int i = 0; i < t->nparts; i++) {
        int64_t a = r0 - t->start[i], b = r1 - t->start[i];
        if (b <= 0 || a >= t->parts[i].rows) continue;
        if (a < 0) a = 0;
        if (b > t->parts[i].rows) b = t->parts[i].rows;
        if (nls_dpart_copy_rows(&t->parts[i], col, (int)c, a, b - a, raw + (t->start[i] + a - r0) * col->row_bytes)) { free(raw); return l; }
    }
    nls_dt_convert(raw, col->dtype, l->data, kind == 0 ? NLS_DT_I64 : NLS_DT_F64, n, col->name);
    free(raw);
    l->len = n;
    return l;
}
nls_list *nls_data_ints(int64_t h, int64_t c, int64_t r0, int64_t r1) { return nls_dt_values(h, c, r0, r1, 0); }
nls_list *nls_data_floats(int64_t h, int64_t c, int64_t r0, int64_t r1) { return nls_dt_values(h, c, r0, r1, 1); }
nls_list *nls_data_strs(int64_t h, int64_t c, int64_t r0, int64_t r1) { return nls_dt_values(h, c, r0, r1, 2); }

int64_t nls_data_write(int64_t h, nls_str *path) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return -1;
    char *p = nls_dt_cname(path);
    int rc = nls_dt_write_range(t, p, 0, t->rows);
    free(p);
    return rc ? -1 : t->rows;
}
int64_t nls_data_write_shards(int64_t h, nls_str *dir, int64_t rows_per) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return -1;
    if (rows_per < 1) { nls_fail("rows per shard must be at least 1", NULL); return -1; }
    char *d = nls_dt_cname(dir);
    if (mkdir(d, 0777) != 0 && errno != EEXIST) { nls_fail_errno(d); free(d); return -1; }
    int64_t n = t->rows ? (t->rows + rows_per - 1) / rows_per : 1;
    size_t dl = strlen(d);
    char *f = (char *)nls_dt_alloc(dl + 64);
    nls_dbuf js = {0};
    char line[160];
    int len = snprintf(line, sizeof line, "{\"format\": \"nld\", \"version\": %d, \"rows\": %lld, \"shards\": [\n", NLS_NLD_VERSION, (long long)t->rows);
    nls_db_put(&js, line, (size_t)len);
    int64_t rc = n;
    for (int64_t i = 0; i < n; i++) {
        int64_t r0 = i * rows_per, r1 = r0 + rows_per < t->rows ? r0 + rows_per : t->rows;
        snprintf(f, dl + 64, "%s/part-%05lld.nld", d, (long long)i);
        if (nls_dt_write_range(t, f, r0, r1)) { rc = -1; break; }
        len = snprintf(line, sizeof line, "  {\"file\": \"part-%05lld.nld\", \"rows\": %lld}%s\n", (long long)i, (long long)(r1 - r0), i + 1 < n ? "," : "");
        nls_db_put(&js, line, (size_t)len);
    }
    if (rc > 0) {
        nls_db_put(&js, "]}\n", 3);
        snprintf(f, dl + 64, "%s/dataset.json.tmp", d);
        FILE *o = fopen(f, "wb");
        if (!o || fwrite(js.p, 1, js.n, o) != js.n || fclose(o) != 0) { nls_fail_errno(f); rc = -1; }
        else {
            char *g = (char *)nls_dt_alloc(dl + 64);
            snprintf(g, dl + 64, "%s/dataset.json", d);
            if (rename(f, g) != 0) { nls_fail_errno(g); rc = -1; }
            free(g);
        }
    }
    free(js.p); free(f); free(d);
    return rc;
}
int64_t nls_data_select(int64_t h, nls_list *idx) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return 0;
    int n = (int)idx->len;
    int *keep = (int *)nls_dt_alloc(sizeof(int) * (size_t)(n ? n : 1));
    nls_dcol *cols = (nls_dcol *)nls_dt_calloc((size_t)(n ? n : 1), sizeof(nls_dcol));
    for (int j = 0; j < n; j++) { keep[j] = (int)((int64_t *)idx->data)[j]; cols[j] = t->cols[keep[j]]; }
    nls_dtab *r = nls_dt_materialize(t, n, keep, cols);
    free(keep); free(cols);
    return r ? nls_dt_register(r) : 0;
}
int64_t nls_data_cast(int64_t h, int64_t c, nls_str *dtype) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return 0;
    int to = nls_dt_code(dtype->data, dtype->len);
    if (to < 0) { nls_fail("unknown type (use i64, i32, f64 or f32)", NULL); return 0; }
    if (nls_dt_check_cast(&t->cols[c], to)) return 0;
    int *keep = (int *)nls_dt_alloc(sizeof(int) * (size_t)t->ncols);
    for (int j = 0; j < t->ncols; j++) keep[j] = j;
    nls_dtab *r = nls_dt_materialize(t, t->ncols, keep, t->cols);
    free(keep);
    if (!r) return 0;
    nls_dcol *col = &r->cols[c];
    int from = col->dtype;
    int64_t n = r->rows * col->row_elems;
    char *b = (char *)nls_dt_alloc((size_t)(n * nls_dt_size(to)));
    if (nls_dt_convert(r->parts[0].data[c], from, b, to, n, col->name)) { free(b); nls_dtab_free(r); return 0; }
    free(r->parts[0].data[c]);
    r->parts[0].data[c] = b;
    col->dtype = to;
    nls_dcol_set_shape(col, col->ndim, col->shape);
    return nls_dt_register(r);
}
/* columns idx (numbers) become one column `name` of type dtype, shaped [sum of their elements per row], placed
   where the first of them was */
int64_t nls_data_group(int64_t h, nls_list *idx, nls_str *name, nls_str *dtype) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return 0;
    int to = nls_dt_code(dtype->data, dtype->len);
    if (to < 0 || to == NLS_DT_STR) { nls_fail("unknown type (use i64, i32, f64 or f32)", NULL); return 0; }
    int n = (int)idx->len;
    if (n < 1) { nls_fail("group needs at least one column", NULL); return 0; }
    const int64_t *g = (const int64_t *)idx->data;
    char *in = (char *)nls_dt_calloc((size_t)t->ncols, 1);
    int64_t width = 0;
    for (int j = 0; j < n; j++) {
        if (in[g[j]]) { nls_fail("a column is named twice", NULL); free(in); return 0; }
        in[g[j]] = 1;
        if (nls_dt_check_cast(&t->cols[g[j]], to)) { free(in); return 0; }
        width += t->cols[g[j]].row_elems;
    }
    for (int c = 0; c < t->ncols; c++)
        if (!in[c] && (long)strlen(t->cols[c].name) == name->len && !memcmp(t->cols[c].name, name->data, (size_t)name->len)) {
            nls_fail("another column already has that name", NULL); free(in); return 0;
        }
    int nn = t->ncols - n + 1, k = 0, *keep = (int *)nls_dt_alloc(sizeof(int) * (size_t)nn);
    nls_dcol *cols = (nls_dcol *)nls_dt_calloc((size_t)nn, sizeof(nls_dcol));
    int at = -1;
    for (int c = 0; c < t->ncols; c++) {
        if (c == g[0]) { at = k; keep[k] = c; cols[k] = t->cols[c]; k++; }
        else if (!in[c]) { keep[k] = c; cols[k] = t->cols[c]; k++; }
    }
    /* copy the other columns; the grouped column starts as a copy of the first and is replaced */
    nls_dtab *r = nls_dt_materialize(t, nn, keep, cols);
    free(keep); free(cols);
    if (!r) { free(in); return 0; }
    char *cn = (char *)nls_dt_alloc((size_t)name->len + 1);
    memcpy(cn, name->data, (size_t)name->len); cn[name->len] = 0;
    free(r->cols[at].name);
    r->cols[at].name = cn;
    r->cols[at].dtype = to;
    int64_t sh[1] = {width};
    nls_dcol_set_shape(&r->cols[at], 1, sh);
    int64_t rows = t->rows, es = nls_dt_size(to);
    char *out = (char *)nls_dt_alloc((size_t)(rows * width * es));
    int64_t off = 0;
    int failed = 0;
    for (int j = 0; j < n && !failed; j++) {
        const nls_dcol *col = &t->cols[g[j]];
        char *raw = (char *)nls_dt_alloc((size_t)(rows * col->row_bytes));
        for (int i = 0; i < t->nparts; i++)
            if (t->parts[i].rows && nls_dpart_copy_rows(&t->parts[i], col, (int)g[j], 0, t->parts[i].rows, raw + t->start[i] * col->row_bytes)) { failed = 1; break; }
        char *conv = failed ? NULL : (char *)nls_dt_alloc((size_t)(col->row_elems * es));
        for (int64_t r0 = 0; r0 < rows && !failed; r0++) {
            if (nls_dt_convert(raw + r0 * col->row_bytes, col->dtype, conv, to, col->row_elems, col->name)) { failed = 1; break; }
            memcpy(out + (r0 * width + off) * es, conv, (size_t)(col->row_elems * es));
        }
        free(conv); free(raw);
        off += col->row_elems;
    }
    free(in);
    if (failed) { free(out); nls_dtab_free(r); return 0; }
    free(r->parts[0].data[at]);
    r->parts[0].data[at] = out;
    return nls_dt_register(r);
}

/* -- columns as tensors -------------------------------------------------------------------------------------- */
/* Rows of number columns are gathered into plain buffers: rows first..first+n of `order` (global row numbers), or
   of the table itself when order is NULL. Runs of consecutive rows in one part are copied in one piece (one memcpy
   from a mapping, or one pread). Safe on worker threads: errors go to this thread's nls_err_msg. */
static int nls_dl_gather(nls_dtab *t, int ncols, const int *cols, const int64_t *order, int64_t first, int64_t n,
                         char **bufs) {
    for (int ci = 0; ci < ncols; ci++) {
        const nls_dcol *col = &t->cols[cols[ci]];
        int64_t rb = col->row_bytes, k = 0;
        int p = 0;
        while (k < n) {
            int64_t g = order ? order[first + k] : first + k;
            if (!(g >= t->start[p] && g < t->start[p + 1])) p = nls_dt_find_part(t, g);
            int64_t end = t->start[p + 1], run = 1;
            if (order) while (k + run < n && order[first + k + run] == g + run && g + run < end) run++;
            else run = (n - k < end - g) ? n - k : end - g;
            if (nls_dpart_copy_rows(&t->parts[p], col, cols[ci], g - t->start[p], run, bufs[ci] + k * rb)) return -1;
            k += run;
        }
    }
    return 0;
}
static char *nls_dl_buffer(int64_t bytes) {    /* tensor storage: 64-byte aligned, freed with free() */
    size_t n = ((size_t)bytes + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, n ? n : 64);
    if (!p) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    return (char *)p;
}
/* A tensor that takes ownership of buf: shaped [rows, the column's shape per row]. Built on the calling thread. */
static nls_tensor *nls_dl_tensor(const nls_dcol *col, int64_t rows, char *buf) {
    int64_t shape[NLS_TMAX];
    shape[0] = rows;
    for (int i = 0; i < col->ndim; i++) shape[i + 1] = col->shape[i];
    nls_tensor *t = (nls_tensor *)nls_malloc(sizeof *t);
    memset(t, 0, sizeof *t);
    t->rc = 1; t->dtype = col->dtype; t->dev = NLS_DEV_CPU; t->ndim = col->ndim + 1; t->numel = rows * col->row_elems;
    for (int i = 0; i < t->ndim; i++) t->shape[i] = shape[i];
    nls_tset_contig(t);
    nls_tstore *st = (nls_tstore *)nls_malloc(sizeof *st);
    st->rc = 1; st->dev = NLS_DEV_CPU; st->dev_index = 0; st->bytes = (size_t)(rows * col->row_bytes); st->data = buf;
    t->st = st;
    return t;
}
static nls_tensor *nls_dl_empty(int dtype) {   /* returned alongside an error */
    int64_t z = 0;
    return nls_t_new(dtype, 1, &z, 1, 0);
}
static const char *const nls_dl_method[] = {"f32", "f64", "i32", "i64"};
static int nls_dl_check_type(const nls_dcol *col, int want) {
    if (col->dtype == want) return 0;
    char msg[300];
    if (col->dtype == NLS_DT_STR) snprintf(msg, sizeof msg, "column \"%s\" is str, which does not make a tensor", col->name);
    else snprintf(msg, sizeof msg, "column \"%s\" is %s; take it with .%s(\"%s\")", col->name, nls_dt_name(col->dtype),
                  nls_dl_method[col->dtype], col->name);
    nls_fail(msg, NULL);
    return -1;
}
/* a whole column as one tensor (copied from the file) */
static nls_tensor *nls_dl_column(int64_t h, int64_t c, int want) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return nls_dl_empty(want);
    const nls_dcol *col = &t->cols[c];
    if (nls_dl_check_type(col, want)) return nls_dl_empty(want);
    char *buf = nls_dl_buffer(t->rows * col->row_bytes);
    int ci = (int)c;
    if (nls_dl_gather(t, 1, &ci, NULL, 0, t->rows, &buf)) { free(buf); return nls_dl_empty(want); }
    return nls_dl_tensor(col, t->rows, buf);
}
nls_tensor *nls_data_tensor_f32(int64_t h, int64_t c) { return nls_dl_column(h, c, NLS_DT_F32); }
nls_tensor *nls_data_tensor_f64(int64_t h, int64_t c) { return nls_dl_column(h, c, NLS_DT_F64); }
nls_tensor *nls_data_tensor_i32(int64_t h, int64_t c) { return nls_dl_column(h, c, NLS_DT_I32); }
nls_tensor *nls_data_tensor_i64(int64_t h, int64_t c) { return nls_dl_column(h, c, NLS_DT_I64); }

/* -- the order of rows in an epoch --------------------------------------------------------------------------- */
/* A counter-based generator: value k of stream `key` is splitmix64 of key + k. The order depends only on the seed,
   the epoch and the table, never on threads or timing. */
static inline uint64_t nls_dl_mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
typedef struct { uint64_t key, k; } nls_dl_rng;
static inline uint64_t nls_dl_next(nls_dl_rng *r) { return nls_dl_mix(r->key + 0x9E3779B97F4A7C15ULL * ++r->k); }
static inline uint64_t nls_dl_below(nls_dl_rng *r, uint64_t n) {    /* uniform in [0, n), Lemire's method */
    __uint128_t m = (__uint128_t)nls_dl_next(r) * n;
    uint64_t lo = (uint64_t)m;
    if (lo < n) {
        uint64_t floor = (0 - n) % n;
        while (lo < floor) { m = (__uint128_t)nls_dl_next(r) * n; lo = (uint64_t)m; }
    }
    return (uint64_t)(m >> 64);
}
static void nls_dl_shuffle(int64_t *a, int64_t n, nls_dl_rng *r) {     /* Fisher-Yates */
    for (int64_t i = n - 1; i > 0; i--) {
        int64_t j = (int64_t)nls_dl_below(r, (uint64_t)i + 1);
        int64_t x = a[i]; a[i] = a[j]; a[j] = x;
    }
}
static uint64_t nls_dl_key(uint64_t seed, uint64_t epoch, uint64_t stream) {
    return nls_dl_mix(nls_dl_mix(nls_dl_mix(seed) ^ epoch) ^ stream);
}
/* every row once. group = 0: one permutation of all rows. group = g: the parts in a shuffled order, taken g at a time,
   rows shuffled within each group, so an epoch reads g parts at a time instead of pages from everywhere. */
static int64_t *nls_dl_order(const nls_dtab *t, uint64_t seed, uint64_t epoch, int64_t group, int64_t **parts_out,
                             int64_t **gstart_out, int64_t *ngroups) {
    int64_t *o = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)(t->rows ? t->rows : 1));
    if (group <= 0) {
        for (int64_t i = 0; i < t->rows; i++) o[i] = i;
        nls_dl_rng r = {nls_dl_key(seed, epoch, 0), 0};
        nls_dl_shuffle(o, t->rows, &r);
        return o;
    }
    int64_t *parts = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)t->nparts);
    for (int i = 0; i < t->nparts; i++) parts[i] = i;
    nls_dl_rng pr = {nls_dl_key(seed, epoch, 1), 0};
    nls_dl_shuffle(parts, t->nparts, &pr);
    int64_t k = 0;
    *ngroups = (t->nparts + group - 1) / group;
    int64_t *gs = (int64_t *)nls_dt_alloc(sizeof(int64_t) * (size_t)(*ngroups ? *ngroups : 1));
    for (int64_t g0 = 0, gi = 0; g0 < t->nparts; g0 += group, gi++) {
        int64_t from = k;
        gs[gi] = k;
        for (int64_t j = g0; j < g0 + group && j < t->nparts; j++)
            for (int64_t r = t->start[parts[j]]; r < t->start[parts[j] + 1]; r++) o[k++] = r;
        nls_dl_rng r = {nls_dl_key(seed, epoch, 2 + (uint64_t)gi), 0};
        nls_dl_shuffle(o + from, k - from, &r);
    }
    *parts_out = parts;
    *gstart_out = gs;
    return o;
}

/* -- the loader ---------------------------------------------------------------------------------------------- */
/* Worker threads gather batches ahead of the loop into a ring of `prefetch` slots. Batch b goes in slot b % prefetch;
   a worker takes the next batch number only when it is less than taken + prefetch, so it never lands on a slot whose
   batch has not been taken. loader.batch(i) for the next batch in order waits for its slot; any other batch is
   gathered on the calling thread. The batch handed out holds its buffers until the next loader.batch() or start(),
   so tensors made from it are views of buffers that then belong to the tensors. */
typedef struct { int64_t batch, rows; int state; char **buf; char err[300]; } nls_dslot;    /* state 0 free, 1 busy, 2 ready */
typedef struct {
    nls_dtab *t;
    int ncols, *cols;
    int64_t bs, nbatches, group;
    int shuffle, drop_last, nworkers, prefetch;
    uint64_t seed;
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int64_t *order;
    int64_t gen, next, taken;
    int started, busy, stop;
    nls_dslot *slots;
    int64_t *gparts, *gstart, ngroups, ahead;   /* shard_shuffle: shard order, first position of each group */
    pthread_t rd;                   /* reads parts in order ahead of a shuffled epoch, to fill the page cache */
    int rd_on, rd_stop, *rq, rq_head, rq_n, rq_cap;
    int64_t rd_gen;
    pthread_mutex_t rmu;
    pthread_cond_t rcv;
    int64_t cur, cur_rows;          /* the batch handed out, -1 for none */
    char **cur_buf;
    nls_tensor **cur_t;
} nls_dloader;

static pthread_mutex_t nls_dl_lock = PTHREAD_MUTEX_INITIALIZER;
static nls_dloader **nls_dl_tab;
static int64_t nls_dl_n, nls_dl_cap;
static nls_dloader *nls_dl_get(int64_t h) {
    nls_dloader *l = NULL;
    pthread_mutex_lock(&nls_dl_lock);
    if (h >= 1 && h <= nls_dl_n) l = nls_dl_tab[h - 1];
    pthread_mutex_unlock(&nls_dl_lock);
    if (!l) nls_fail("loader is closed", NULL);
    return l;
}
static int64_t nls_dl_batch_rows(const nls_dloader *l, int64_t b) {
    int64_t left = l->t->rows - b * l->bs;
    return left < l->bs ? left : l->bs;
}
static char **nls_dl_buffers(const nls_dloader *l, int64_t rows) {
    char **b = (char **)nls_dt_calloc((size_t)l->ncols, sizeof(char *));
    for (int c = 0; c < l->ncols; c++) b[c] = nls_dl_buffer(rows * l->t->cols[l->cols[c]].row_bytes);
    return b;
}
static void nls_dl_free_buffers(const nls_dloader *l, char **b) {
    if (!b) return;
    for (int c = 0; c < l->ncols; c++) free(b[c]);
    free(b);
}
static int nls_dl_fill(nls_dloader *l, int64_t b, char **bufs) {
    return nls_dl_gather(l->t, l->ncols, l->cols, l->order, b * l->bs, nls_dl_batch_rows(l, b), bufs);
}
static void *nls_dl_worker(void *arg) {
    nls_dloader *l = (nls_dloader *)arg;
    pthread_mutex_lock(&l->mu);
    while (!l->stop) {
        if (!l->started || l->next >= l->nbatches || l->next >= l->taken + l->prefetch) {
            pthread_cond_wait(&l->cv, &l->mu);
            continue;
        }
        int64_t b = l->next++, gen = l->gen;
        nls_dslot *s = &l->slots[b % l->prefetch];
        s->state = 1; s->batch = b;
        l->busy++;
        pthread_mutex_unlock(&l->mu);
        int64_t rows = nls_dl_batch_rows(l, b);
        char **bufs = nls_dl_buffers(l, rows);
        nls_err_msg[0] = 0;
        int bad = nls_dl_fill(l, b, bufs);
        pthread_mutex_lock(&l->mu);
        l->busy--;
        if (gen != l->gen) nls_dl_free_buffers(l, bufs);        /* the epoch was restarted meanwhile */
        else {
            s->buf = bufs; s->rows = rows; s->state = 2;
            snprintf(s->err, sizeof s->err, "%s", bad ? nls_err_msg : "");
        }
        pthread_cond_broadcast(&l->cv);
    }
    pthread_mutex_unlock(&l->mu);
    return NULL;
}
static void nls_dl_drop_current(nls_dloader *l) {
    if (l->cur < 0) return;
    for (int c = 0; c < l->ncols; c++) {
        if (l->cur_t[c]) nls_t_release(l->cur_t[c]);
        else free(l->cur_buf[c]);
        l->cur_t[c] = NULL;
    }
    free(l->cur_buf);
    l->cur_buf = NULL;
    l->cur = -1;
}
/* -- hints to the kernel ------------------------------------------------------------------------------------- */
static int64_t nls_dl_mem_available(void) {    /* bytes the kernel could give without swapping, from /proc/meminfo */
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    long long kb = 0;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    fclose(f);
    return (int64_t)kb * 1024;
}
/* Reading ahead. madvise(MADV_WILLNEED) and posix_fadvise(POSIX_FADV_WILLNEED) were measured to fill less than 1%
   of a 520 MB file here (the kernel caps them at its read-ahead window), so a reader thread reads the parts instead:
   in order, in 4 MB pieces, with pread or by touching each page of the mapping, which is what the page cache is
   fastest at. A new epoch or close() stops a read in progress. */
static void nls_dl_read_part(nls_dloader *l, int p, int64_t gen, char *scratch) {
    nls_dpart *pt = &l->t->parts[p];
    if (!pt->data_len) return;
    const int64_t piece = 4 << 20;
    for (int c = 0; c < l->ncols; c++) {
        int k = l->cols[c];
        for (int64_t at = 0; at < pt->data_len[k]; at += piece) {
            if (__atomic_load_n(&l->rd_gen, __ATOMIC_RELAXED) != gen || __atomic_load_n(&l->rd_stop, __ATOMIC_RELAXED)) return;
            int64_t n = pt->data_len[k] - at < piece ? pt->data_len[k] - at : piece;
            if (pt->map) {
                const volatile char *a = (const volatile char *)pt->map + pt->data_off[k] + at;
                char sink = 0;
                for (int64_t i = 0; i < n; i += 4096) sink ^= a[i];
                (void)sink;
            } else if (pt->fd >= 0) {
                if (pread(pt->fd, scratch, (size_t)n, (off_t)(pt->data_off[k] + at)) <= 0) return;
            }
        }
    }
}
static void *nls_dl_reader(void *arg) {
    nls_dloader *l = (nls_dloader *)arg;
    char *scratch = (char *)nls_dt_alloc(4 << 20);
    pthread_mutex_lock(&l->rmu);
    while (!l->rd_stop) {
        if (l->rq_head == l->rq_n) { pthread_cond_wait(&l->rcv, &l->rmu); continue; }
        int p = l->rq[l->rq_head++];
        int64_t gen = l->rd_gen;
        pthread_mutex_unlock(&l->rmu);
        nls_dl_read_part(l, p, gen, scratch);
        pthread_mutex_lock(&l->rmu);
    }
    pthread_mutex_unlock(&l->rmu);
    free(scratch);
    return NULL;
}
static void nls_dl_willneed(nls_dloader *l, int p) {
    const char *env = getenv("NEURALESE_DATA_READAHEAD");      /* 0 turns the reader off, for measuring */
    if (env && !strcmp(env, "0")) return;
    pthread_mutex_lock(&l->rmu);
    if (l->rq_n == l->rq_cap) {
        l->rq_cap = l->rq_cap ? 2 * l->rq_cap : 16;
        l->rq = (int *)realloc(l->rq, sizeof(int) * (size_t)l->rq_cap);
        if (!l->rq) { fprintf(stderr, "out of memory\n"); exit(102); }
    }
    l->rq[l->rq_n++] = p;
    if (!l->rd_on) { l->rd_on = 1; pthread_create(&l->rd, NULL, nls_dl_reader, l); }
    pthread_cond_signal(&l->rcv);
    pthread_mutex_unlock(&l->rmu);
}
static void nls_dl_reader_reset(nls_dloader *l, int stop) {   /* a new epoch, or close */
    pthread_mutex_lock(&l->rmu);
    __atomic_add_fetch(&l->rd_gen, 1, __ATOMIC_RELAXED);
    l->rq_head = l->rq_n = 0;
    if (stop) __atomic_store_n(&l->rd_stop, 1, __ATOMIC_RELAXED);
    pthread_cond_signal(&l->rcv);
    pthread_mutex_unlock(&l->rmu);
    if (stop && l->rd_on) pthread_join(l->rd, NULL);
}
static int64_t nls_dl_part_bytes(const nls_dloader *l, int p) {
    int64_t n = 0;
    for (int c = 0; c < l->ncols; c++) n += l->t->parts[p].rows * l->t->cols[l->cols[c]].row_bytes;
    return n;
}
/* At the start of an epoch, for opened files:
   - in order: read ahead in large pieces (MADV_SEQUENTIAL, POSIX_FADV_SEQUENTIAL);
   - shuffled, when the loader's columns fit in half the available memory: read them all in order on the reader
     thread, so the epoch's random reads find them cached;
   - shuffled, larger than that: leave the kernel's normal read-ahead on (it measured faster than MADV_RANDOM);
   - shard_shuffle: each group of files is read ahead as the epoch reaches the group before it (nls_dl_ahead). */
static void nls_dl_advise(nls_dloader *l) {
    int64_t total = 0;
    for (int i = 0; i < l->t->nparts; i++) total += nls_dl_part_bytes(l, i);
    int fits = total <= nls_dl_mem_available() / 2;
    for (int i = 0; i < l->t->nparts; i++) {
        nls_dpart *p = &l->t->parts[i];
        if (!p->data_len) continue;
        for (int c = 0; c < l->ncols; c++) {
            int k = l->cols[c];
            if (!p->data_len[k]) continue;
            if (p->map) {
                char *a = (char *)p->map + p->data_off[k];
                madvise(a, (size_t)p->data_len[k], l->shuffle ? MADV_NORMAL : MADV_SEQUENTIAL);
            } else if (p->fd >= 0) {
                posix_fadvise(p->fd, p->data_off[k], p->data_len[k], l->shuffle ? POSIX_FADV_NORMAL : POSIX_FADV_SEQUENTIAL);
            }
        }
    }
    l->ahead = -1;
    if (l->shuffle && l->group == 0 && fits) for (int i = 0; i < l->t->nparts; i++) nls_dl_willneed(l, i);
}
/* shard_shuffle: when batch i starts in group g, read ahead groups g and g + 1 (each once per epoch), if a group
   fits in a quarter of the available memory. */
static void nls_dl_ahead(nls_dloader *l, int64_t i) {
    if (!l->shuffle || l->group <= 0 || !l->gstart) return;
    int64_t pos = i * l->bs, g = 0;
    while (g + 1 < l->ngroups && l->gstart[g + 1] <= pos) g++;
    for (int64_t k = g; k <= g + 1 && k < l->ngroups; k++) {
        if (k <= l->ahead) continue;
        int64_t bytes = 0;
        for (int64_t j = k * l->group; j < (k + 1) * l->group && j < l->t->nparts; j++) bytes += nls_dl_part_bytes(l, (int)l->gparts[j]);
        if (bytes <= nls_dl_mem_available() / 4)
            for (int64_t j = k * l->group; j < (k + 1) * l->group && j < l->t->nparts; j++) nls_dl_willneed(l, (int)l->gparts[j]);
        l->ahead = k;
    }
}

int64_t nls_data_loader(int64_t h, int64_t bs, bool shuffle, int64_t seed, int64_t workers, int64_t prefetch,
                        bool drop_last, int64_t group, nls_list *names) {
    nls_dtab *t = nls_dt_get(h);
    if (!t) return 0;
    if (bs < 1) { nls_fail("the batch size must be at least 1", NULL); return 0; }
    if (workers < 0) workers = nls_dt_threads();
    if (workers > 64) { nls_fail("at most 64 workers", NULL); return 0; }
    if (prefetch < 0) prefetch = workers ? 2 * workers : 1;
    if (prefetch < 1) { nls_fail("prefetch must be at least 1", NULL); return 0; }
    if (group < 0) { nls_fail("shard_shuffle must be 0 or more", NULL); return 0; }
    if (group > 0 && !shuffle) { nls_fail("shard_shuffle needs shuffle: true", NULL); return 0; }
    int n = (int)names->len;
    int *cols = (int *)nls_dt_alloc(sizeof(int) * (size_t)(n ? n : t->ncols));
    int nc = 0;
    if (n == 0) {
        for (int c = 0; c < t->ncols; c++) if (t->cols[c].dtype != NLS_DT_STR) cols[nc++] = c;
        if (nc == 0) { free(cols); nls_fail("the table has no number columns", NULL); return 0; }
    } else {
        for (int j = 0; j < n; j++) {
            nls_str *name = ((nls_str **)names->data)[j];
            int c = nls_dt_col(t, name);
            if (c < 0) { free(cols); return 0; }
            if (t->cols[c].dtype == NLS_DT_STR) {
                char msg[300];
                snprintf(msg, sizeof msg, "column \"%s\" is str; a loader takes number columns", t->cols[c].name);
                free(cols); nls_fail(msg, NULL); return 0;
            }
            for (int k = 0; k < nc; k++)
                if (cols[k] == c) { free(cols); nls_fail("a column is named twice", NULL); return 0; }
            cols[nc++] = c;
        }
    }
    nls_dloader *l = (nls_dloader *)nls_dt_calloc(1, sizeof *l);
    l->t = t; l->ncols = nc; l->cols = cols; l->bs = bs;
    l->nbatches = drop_last ? t->rows / bs : (t->rows + bs - 1) / bs;
    l->group = group; l->shuffle = shuffle; l->drop_last = drop_last; l->seed = (uint64_t)seed;
    l->nworkers = (int)workers; l->prefetch = (int)prefetch;
    l->slots = (nls_dslot *)nls_dt_calloc((size_t)prefetch, sizeof(nls_dslot));
    l->cur = -1;
    l->cur_t = (nls_tensor **)nls_dt_calloc((size_t)nc, sizeof(nls_tensor *));
    pthread_mutex_init(&l->mu, NULL);
    pthread_cond_init(&l->cv, NULL);
    pthread_mutex_init(&l->rmu, NULL);
    pthread_cond_init(&l->rcv, NULL);
    pthread_mutex_lock(&nls_dt_lock);
    t->holders++;
    pthread_mutex_unlock(&nls_dt_lock);
    l->th = (pthread_t *)nls_dt_calloc((size_t)(workers ? workers : 1), sizeof(pthread_t));
    for (int i = 0; i < workers; i++) pthread_create(&l->th[i], NULL, nls_dl_worker, l);
    pthread_mutex_lock(&nls_dl_lock);
    int64_t id = -1;
    for (int64_t i = 0; i < nls_dl_n; i++) if (!nls_dl_tab[i]) { id = i; break; }
    if (id < 0) {
        if (nls_dl_n == nls_dl_cap) {
            nls_dl_cap = nls_dl_cap ? nls_dl_cap * 2 : 8;
            nls_dl_tab = (nls_dloader **)realloc(nls_dl_tab, (size_t)nls_dl_cap * sizeof *nls_dl_tab);
            if (!nls_dl_tab) { fprintf(stderr, "out of memory\n"); exit(102); }
        }
        id = nls_dl_n++;
    }
    nls_dl_tab[id] = l;
    pthread_mutex_unlock(&nls_dl_lock);
    return id + 1;
}
int64_t nls_data_loader_batches(int64_t lh) { nls_dloader *l = nls_dl_get(lh); return l ? l->nbatches : 0; }
int64_t nls_data_loader_start(int64_t lh, int64_t epoch) {
    nls_dloader *l = nls_dl_get(lh);
    if (!l) return -1;
    nls_dl_drop_current(l);
    pthread_mutex_lock(&l->mu);
    l->gen++; l->started = 0;
    while (l->busy > 0) pthread_cond_wait(&l->cv, &l->mu);
    for (int i = 0; i < l->prefetch; i++) {
        if (l->slots[i].state == 2) nls_dl_free_buffers(l, l->slots[i].buf);
        l->slots[i].buf = NULL; l->slots[i].state = 0;
    }
    pthread_mutex_unlock(&l->mu);
    nls_dl_reader_reset(l, 0);
    free(l->order); free(l->gparts); free(l->gstart);
    l->gparts = l->gstart = NULL; l->ngroups = 0;
    l->order = l->shuffle ? nls_dl_order(l->t, l->seed, (uint64_t)epoch, l->group, &l->gparts, &l->gstart, &l->ngroups) : NULL;
    nls_dl_advise(l);
    nls_dl_ahead(l, 0);
    pthread_mutex_lock(&l->mu);
    l->next = 0; l->taken = 0; l->started = 1;
    pthread_cond_broadcast(&l->cv);
    pthread_mutex_unlock(&l->mu);
    return 0;
}
/* batch i becomes the one handed out; i on success, -1 with an error */
int64_t nls_data_loader_batch(int64_t lh, int64_t i) {
    nls_dloader *l = nls_dl_get(lh);
    if (!l) return -1;
    if (!l->started) { nls_fail("start(epoch) comes before the first batch", NULL); return -1; }
    if (i < 0 || i >= l->nbatches) {
        char msg[120];
        snprintf(msg, sizeof msg, "batch %lld is out of range (%lld batches)", (long long)i, (long long)l->nbatches);
        nls_fail(msg, NULL);
        return -1;
    }
    nls_dl_drop_current(l);
    nls_dl_ahead(l, i + l->prefetch);
    char **bufs = NULL;
    int64_t rows = nls_dl_batch_rows(l, i);
    if (l->nworkers > 0 && i == l->taken) {
        pthread_mutex_lock(&l->mu);
        nls_dslot *s = &l->slots[i % l->prefetch];
        while (!(s->state == 2 && s->batch == i)) pthread_cond_wait(&l->cv, &l->mu);
        char err[sizeof s->err];
        memcpy(err, s->err, sizeof err);      /* the slot is a worker's again once taken moves on */
        bufs = s->buf; s->buf = NULL; s->state = 0;
        l->taken++;
        pthread_cond_broadcast(&l->cv);
        pthread_mutex_unlock(&l->mu);
        if (err[0]) { nls_dl_free_buffers(l, bufs); nls_fail(err, NULL); return -1; }
    } else {
        bufs = nls_dl_buffers(l, rows);
        if (nls_dl_fill(l, i, bufs)) { nls_dl_free_buffers(l, bufs); return -1; }
        if (i == l->taken) l->taken++;
    }
    l->cur = i; l->cur_rows = rows; l->cur_buf = bufs;
    return i;
}
int64_t nls_data_batch_rows(int64_t lh, int64_t i) {
    nls_dloader *l = nls_dl_get(lh);
    return l ? nls_dl_batch_rows(l, i) : 0;
}
static nls_tensor *nls_dl_take(int64_t lh, int64_t i, nls_str *name, int want) {
    nls_dloader *l = nls_dl_get(lh);
    if (!l) return nls_dl_empty(want);
    if (l->cur != i) {
        char msg[200];
        snprintf(msg, sizeof msg, "batch %lld is no longer held: take a batch's columns before the next batch() or start()",
                 (long long)i);
        nls_fail(msg, NULL);
        return nls_dl_empty(want);
    }
    int c = nls_dt_col(l->t, name);
    if (c < 0) return nls_dl_empty(want);
    int k = -1;
    for (int j = 0; j < l->ncols; j++) if (l->cols[j] == c) k = j;
    if (k < 0) {
        char msg[300];
        snprintf(msg, sizeof msg, "column \"%s\" is not one of the loader's columns", l->t->cols[c].name);
        nls_fail(msg, NULL);
        return nls_dl_empty(want);
    }
    if (nls_dl_check_type(&l->t->cols[c], want)) return nls_dl_empty(want);
    if (!l->cur_t[k]) { l->cur_t[k] = nls_dl_tensor(&l->t->cols[c], l->cur_rows, l->cur_buf[k]); l->cur_buf[k] = NULL; }
    return nls_t_retain(l->cur_t[k]);
}
nls_tensor *nls_data_batch_f32(int64_t lh, int64_t i, nls_str *name) { return nls_dl_take(lh, i, name, NLS_DT_F32); }
nls_tensor *nls_data_batch_f64(int64_t lh, int64_t i, nls_str *name) { return nls_dl_take(lh, i, name, NLS_DT_F64); }
nls_tensor *nls_data_batch_i32(int64_t lh, int64_t i, nls_str *name) { return nls_dl_take(lh, i, name, NLS_DT_I32); }
nls_tensor *nls_data_batch_i64(int64_t lh, int64_t i, nls_str *name) { return nls_dl_take(lh, i, name, NLS_DT_I64); }
void nls_data_loader_close(int64_t lh) {
    pthread_mutex_lock(&nls_dl_lock);
    nls_dloader *l = NULL;
    if (lh >= 1 && lh <= nls_dl_n) { l = nls_dl_tab[lh - 1]; nls_dl_tab[lh - 1] = NULL; }
    pthread_mutex_unlock(&nls_dl_lock);
    if (!l) return;
    pthread_mutex_lock(&l->mu);
    l->stop = 1;
    pthread_cond_broadcast(&l->cv);
    pthread_mutex_unlock(&l->mu);
    for (int i = 0; i < l->nworkers; i++) pthread_join(l->th[i], NULL);
    nls_dl_reader_reset(l, 1);
    pthread_mutex_destroy(&l->rmu);
    pthread_cond_destroy(&l->rcv);
    free(l->rq);
    nls_dl_drop_current(l);
    for (int i = 0; i < l->prefetch; i++) if (l->slots[i].state == 2) nls_dl_free_buffers(l, l->slots[i].buf);
    pthread_mutex_destroy(&l->mu);
    pthread_cond_destroy(&l->cv);
    nls_dtab *t = l->t;
    pthread_mutex_lock(&nls_dt_lock);
    int last = --t->holders == 0 && t->closed;
    pthread_mutex_unlock(&nls_dt_lock);
    if (last) nls_dtab_free(t);
    free(l->order); free(l->gparts); free(l->gstart); free(l->cols); free(l->slots); free(l->cur_t); free(l->th); free(l);
}
