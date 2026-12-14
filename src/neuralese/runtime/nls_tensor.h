/* -- tensors (docs/decisions/0008-tensors.md) ----------------------------------------------------------------
   Pasted into a program that uses Tensor<D>, after nls_core.h.

   A storage is one 64-byte aligned block of memory on one device, counted. A tensor is a counted view of a storage:
   an offset, a shape and strides, all counted in elements. Views (reshape, transpose, slice, expand...) make a new
   header over the same storage and copy nothing. Element types: f32, f64, i32, i64, and the low precision types
   f16, bf16, f8e4m3, f8e5m2, f4e2m1, i8, u8, i4 (see below). Storage is on the CPU, or on a GPU when the program
   uses one (nls_gpu.h, docs/decisions/0012-gpu.md): then data holds the device address, and the operations here,
   which run on the CPU, stop the program when given such a tensor (NLS_TCPU) instead of reading it.

   Elementwise operations go through one iterator: operand shapes are broadcast, axes that are contiguous in every
   operand are merged, and a row kernel runs over the innermost axis with a fast path for unit strides and for a
   repeated (stride 0) operand. Integer arithmetic is checked like the language's int: overflow and division by zero
   stop the program with the line. */
#define NLS_TENSOR_RUNTIME 1
enum {
    NLS_F32 = 0, NLS_F64 = 1, NLS_I32 = 2, NLS_I64 = 3,
    NLS_F16 = 4, NLS_BF16 = 5, NLS_F8E4M3 = 6, NLS_F8E5M2 = 7, NLS_F4E2M1 = 8, NLS_I8 = 9, NLS_U8 = 10, NLS_I4 = 11
};
enum { NLS_DEV_CPU = 0, NLS_DEV_CUDA = 1 };
#define NLS_TMAX 8
static const char *const nls_dtype_name[] = {"f32", "f64", "i32", "i64", "f16", "bf16", "f8e4m3", "f8e5m2", "f4e2m1", "i8", "u8", "i4"};
static const int nls_dtype_bits[] = {32, 64, 32, 64, 16, 16, 8, 8, 4, 8, 8, 4};
static const int nls_dtype_size[] = {4, 8, 4, 8, 2, 2, 1, 1, 0, 1, 1, 0};   /* 0: packed, read with nls_tcode */
static const bool nls_dtype_float[] = {1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0};
#define NLS_ISFLOAT(d) (nls_dtype_float[d])
#define NLS_LOWP(d) ((d) >= NLS_F16)

typedef struct nls_tstore { long rc; int dev, dev_index; size_t bytes; void *data; } nls_tstore;
typedef struct nls_tensor {
    long rc;
    int dtype, dev, dev_index, ndim;
    int64_t offset, numel;              /* offset of element 0 in the storage, in elements; numel = product of shape */
    int64_t shape[NLS_TMAX], strides[NLS_TMAX];
    nls_tstore *st;
} nls_tensor;

static void nls_tfail(long line, const char *fmt, ...) __attribute__((format(printf, 2, 3), noreturn));
#include <stdarg.h>
static void nls_tfail(long line, const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    nls_panic(line, msg);
    __builtin_unreachable();
}

/* A tensor on a GPU given to an operation that runs on the CPU. what is the runtime's name for the operation. */
static void nls_tgpu_fail(const nls_tensor *t, const char *what, long line) __attribute__((noreturn));
static void nls_tgpu_fail(const nls_tensor *t, const char *what, long line) {
    char name[48];
    size_t n = strlen(what);
    if (n > 2 && (strcmp(what + n - 2, "_f") == 0 || strcmp(what + n - 2, "_i") == 0)) n -= 2;
    if (n > 5 && strncmp(what + n - 5, "_axis", 5) == 0) n -= 5;
    if (n >= sizeof name) n = sizeof name - 1;
    memcpy(name, what, n); name[n] = 0;
    const char *op = name;
    if (!strcmp(name, "at") || !strcmp(name, "set")) op = "indexing";
    else if (!strcmp(name, "binop") || !strcmp(name, "inplace")) op = "arithmetic";
    if (op == name) {
        nls_tfail(line, "this tensor is on cuda:%d, and .%s() runs on the CPU for now; copy the tensor back with "
                  ".to(\"cpu\") first", t->dev_index, op);
    }
    nls_tfail(line, "this tensor is on cuda:%d, and tensor %s runs on the CPU for now; copy the tensor back with "
              ".to(\"cpu\") first", t->dev_index, op);
}
#define NLS_TCPU(t, what, line) do { if ((t)->dev != NLS_DEV_CPU) nls_tgpu_fail((t), (what), (line)); } while (0)
/* Set by nls_gpu.h: free a GPU storage's memory, copy a GPU storage into a new one (sending to a thread), and
   multiply two GPU tensors. */
static void (*nls_tfree_dev)(nls_tstore *s);
static nls_tstore *(*nls_tdup_dev)(nls_tstore *s);
static struct nls_tensor *(*nls_tmatmul_dev)(struct nls_tensor *a, struct nls_tensor *b, long line);

static nls_str *nls_tshape_text(const nls_tensor *t) {     /* [2, 3] */
    nls_sb b = {0};
    nls_sb_cstr(&b, "[");
    for (int i = 0; i < t->ndim; i++) {
        if (i) nls_sb_cstr(&b, ", ");
        nls_sb_take(&b, nls_str_from_int(t->shape[i]));
    }
    nls_sb_cstr(&b, "]");
    return nls_sb_done(&b);
}
/* the shape as C text for an error message; a small ring of buffers so two can appear in one message */
static const char *nls_tshp(const nls_tensor *t) {
    static char ring[4][160]; static int k;
    char *o = ring[k++ & 3];
    nls_str *s = nls_tshape_text(t);
    snprintf(o, 160, "%s", s->data);
    nls_str_release(s);
    return o;
}

/* -- storage and headers ------------------------------------------------------------------------------------- */
static nls_tstore *nls_tstore_new(size_t bytes, int zero) {
    size_t n = (bytes + 63) & ~(size_t)63;
    if (n == 0) n = 64;
    void *p = aligned_alloc(64, n);
    if (!p) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    if (zero) memset(p, 0, n);
    nls_tstore *s = (nls_tstore *)nls_malloc(sizeof *s);
    s->rc = 1; s->dev = NLS_DEV_CPU; s->dev_index = 0; s->bytes = bytes; s->data = p;
    return s;
}
static inline nls_tensor *nls_t_retain(nls_tensor *t) { if (t) t->rc++; return t; }
static inline void nls_t_release(nls_tensor *t) {
    if (t && --t->rc == 0) {
        if (--t->st->rc == 0) {
            if (t->st->dev != NLS_DEV_CPU) nls_tfree_dev(t->st); else free(t->st->data);
            free(t->st);
        }
        free(t);
    }
}
static void nls_drop_tensor(void *p) { nls_t_release(*(nls_tensor **)p); }
#ifdef NLS_THREADS
/* A tensor's copy for another thread: its storage is copied whole (once per send, so views of one storage stay views
   of one storage in the copy) and the header keeps its shape, strides and offset. Counts are not atomic, so threads
   never share a tensor. */
static nls_tensor *nls_t_send(nls_sendcx *cx, nls_tensor *t) {
    if (t->rc > 1) { nls_tensor *d = (nls_tensor *)nls_cx_find(cx, t); if (d) { d->rc++; return d; } }
    nls_tstore *st = t->st->rc > 1 ? (nls_tstore *)nls_cx_find(cx, t->st) : NULL;
    if (st) st->rc++;
    else if (t->st->dev != NLS_DEV_CPU) {
        st = nls_tdup_dev(t->st);
        if (t->st->rc > 1) nls_cx_put(cx, t->st, st);
    } else {
        st = nls_tstore_new(t->st->bytes, 0);
        memcpy(st->data, t->st->data, t->st->bytes);
        if (t->st->rc > 1) nls_cx_put(cx, t->st, st);
    }
    nls_tensor *n = (nls_tensor *)nls_malloc(sizeof *n);
    *n = *t;
    n->rc = 1; n->st = st;
    if (t->rc > 1) nls_cx_put(cx, t, n);
    return n;
}
#endif
static inline char *nls_tdata(const nls_tensor *t) { return (char *)t->st->data + t->offset * nls_dtype_size[t->dtype]; }

static void nls_tset_contig(nls_tensor *t) {
    int64_t s = 1;
    for (int i = t->ndim - 1; i >= 0; i--) { t->strides[i] = s; s *= t->shape[i] ? t->shape[i] : 1; }
}
static int64_t nls_tcount(int ndim, const int64_t *shape, int dtype, long line) {
    int64_t n = 1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0) nls_tfail(line, "tensor size %lld is negative", (long long)shape[i]);
        if (__builtin_mul_overflow(n, shape[i], &n) || n > (INT64_C(1) << 59) / nls_dtype_bits[dtype])
            nls_tfail(line, "tensor is too big");
    }
    return n;
}
/* a new contiguous tensor of its own storage */
static nls_tensor *nls_t_new(int dtype, int ndim, const int64_t *shape, int zero, long line) {
    int64_t n = nls_tcount(ndim, shape, dtype, line);
    nls_tensor *t = (nls_tensor *)nls_malloc(sizeof *t);
    memset(t, 0, sizeof *t);
    t->rc = 1; t->dtype = dtype; t->dev = NLS_DEV_CPU; t->ndim = ndim; t->numel = n;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    nls_tset_contig(t);
    t->st = nls_tstore_new(((size_t)n * (size_t)nls_dtype_bits[dtype] + 7) / 8, zero);
    return t;
}
/* a new header over the same storage; the caller sets shape, strides, offset and numel */
static nls_tensor *nls_tview(const nls_tensor *src) {
    nls_tensor *t = (nls_tensor *)nls_malloc(sizeof *t);
    *t = *src;
    t->rc = 1;
    t->st->rc++;
    return t;
}
static bool nls_tcontig(const nls_tensor *t) {
    int64_t s = 1;
    for (int i = t->ndim - 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->strides[i] != s) return false;
        s *= t->shape[i];
    }
    return true;
}
static int nls_taxis(const nls_tensor *t, int64_t axis, int extra, long line) {   /* axis -1 is the last one */
    int64_t n = t->ndim + extra;
    if (axis < -n || axis >= n)
        nls_tfail(line, "axis %lld is out of range for a tensor with %lld axes", (long long)axis, (long long)n);
    return (int)(axis < 0 ? axis + n : axis);
}
/* Accessors for the views in nls/tensor.nls (decision 0019): one field each, unchecked, for tensors of any type. */
static inline void nls_tv_cpu(nls_tensor *t, nls_str *what, int64_t line) { NLS_TCPU(t, what->data, (long)line); }
static inline nls_tensor *nls_tv_view(nls_tensor *t) { return nls_tview(t); }
static inline int64_t nls_tv_axis(nls_tensor *t, int64_t axis, int64_t extra, int64_t line) {
    return nls_taxis(t, axis, (int)extra, (long)line);
}
static inline int64_t nls_tv_ndim(nls_tensor *t) { return t->ndim; }
static inline int64_t nls_tv_numel(nls_tensor *t) { return t->numel; }
static inline int64_t nls_tv_offset(nls_tensor *t) { return t->offset; }
static inline int64_t nls_tv_shape(nls_tensor *t, int64_t i) { return t->shape[i]; }
static inline int64_t nls_tv_stride(nls_tensor *t, int64_t i) { return t->strides[i]; }
static inline void nls_tv_set_ndim(nls_tensor *t, int64_t n) { t->ndim = (int)n; }
static inline void nls_tv_set_numel(nls_tensor *t, int64_t n) { t->numel = n; }
static inline void nls_tv_set_offset(nls_tensor *t, int64_t n) { t->offset = n; }
static inline void nls_tv_set_axis(nls_tensor *t, int64_t i, int64_t size, int64_t stride) {
    t->shape[i] = size; t->strides[i] = stride;
}
static inline nls_str *nls_tv_shape_text(nls_tensor *t) { return nls_tshape_text(t); }
static inline int64_t nls_tv_count(nls_tensor *t, nls_list *shape, int64_t line) {    /* elements of shape */
    return nls_tcount((int)shape->len, (const int64_t *)shape->data, t->dtype, (long)line);
}
/* a [int] shape argument into out; returns the number of axes */
static int nls_tshape_arg(nls_list *l, int64_t *out, long line) {
    if (l->len > NLS_TMAX) nls_tfail(line, "a tensor has at most %d axes, this shape has %ld", NLS_TMAX, l->len);
    for (long i = 0; i < l->len; i++) {
        out[i] = ((int64_t *)l->data)[i];
        if (out[i] < 0) nls_tfail(line, "tensor size %lld is negative", (long long)out[i]);
    }
    return (int)l->len;
}
static nls_list *nls_tints(const int64_t *v, int n) {
    nls_list *l = nls_list_new(sizeof(int64_t), NULL);
    for (int i = 0; i < n; i++) nls_list_push_t(l, &v[i], sizeof(int64_t));
    return l;
}

/* -- reading and writing one element ---------------------------------------------------------------------- */
static inline double nls_tget_f(const char *p, int dt) {
    switch (dt) {
    case NLS_F32: return *(const float *)p;
    case NLS_F64: return *(const double *)p;
    case NLS_I32: return *(const int32_t *)p;
    default: return (double)*(const int64_t *)p;
    }
}
static inline int64_t nls_tget_i(const char *p, int dt) {
    return dt == NLS_I32 ? *(const int32_t *)p : *(const int64_t *)p;
}
static void nls_tput_i(char *p, int dt, int64_t v, long line) {
    if (dt == NLS_I32) {
        if (v != (int32_t)v) nls_tfail(line, "%lld does not fit in an i32", (long long)v);
        *(int32_t *)p = (int32_t)v;
    } else *(int64_t *)p = v;
}
static int64_t nls_toff(const nls_tensor *t, const int64_t *ix, int n, long line) {   /* storage element offset */
    if (n != t->ndim) nls_tfail(line, "a tensor of shape %s needs %d indexes, got %d", nls_tshp(t), t->ndim, n);
    int64_t off = 0;
    for (int i = 0; i < n; i++) {
        if (ix[i] < 0 || ix[i] >= t->shape[i])
            nls_tfail(line, "index %lld is out of range for axis %d of size %lld", (long long)ix[i], i,
                      (long long)t->shape[i]);
        off += ix[i] * t->strides[i];
    }
    return t->offset + off;
}
static char *nls_tat(const nls_tensor *t, const int64_t *ix, int n, long line) {
    return (char *)t->st->data + nls_toff(t, ix, n, line) * nls_dtype_size[t->dtype];
}
/* -- low precision element types ----------------------------------------------------------------------------
   f16, bf16, f8e4m3, f8e5m2, f4e2m1, i8, u8 and i4 are kept in their own width (4-bit types two to a byte, the
   element at the even position in the lower half) and computed in a wider type: f32 for the floats, i64 for the
   integers. An operation reads its operands widened (nls_tup), runs the f32 or i64 kernel and rounds the result
   once (nls_tdown). Conversions round to nearest, ties to even. Out of range: f16, bf16 and f8e5m2 go to
   infinity; f8e4m3 has no infinity and goes to NaN; f4e2m1 has neither and saturates at +-6, and NaN into f4e2m1
   stops the program. Integer results that do not fit stop the program. These match ml_dtypes. */
typedef struct { int ebits, mbits, bias, kind; } nls_tfmt;   /* kind 0: IEEE (inf, NaN); 1: NaN only; 2: neither */
static const nls_tfmt nls_tfmts[] = {
    [NLS_F16] = {5, 10, 15, 0}, [NLS_BF16] = {8, 7, 127, 0}, [NLS_F8E4M3] = {4, 3, 7, 1},
    [NLS_F8E5M2] = {5, 2, 15, 0}, [NLS_F4E2M1] = {2, 1, 1, 2},
};
static inline int nls_tcomp(int d) { return nls_dtype_float[d] ? NLS_F32 : NLS_I64; }   /* compute type */
static inline int nls_tmake(int d) { return nls_dtype_float[d] ? NLS_F64 : NLS_I64; }   /* making type */

/* the code (raw bits) of storage element k */
static inline uint32_t nls_tcode(const nls_tensor *t, int64_t k) {
    const uint8_t *p = (const uint8_t *)t->st->data;
    switch (nls_dtype_bits[t->dtype]) {
    case 16: return ((const uint16_t *)p)[k];
    case 8: return p[k];
    default: return (p[k >> 1] >> ((k & 1) * 4)) & 15u;
    }
}
static inline void nls_tsetcode(nls_tensor *t, int64_t k, uint32_t c) {
    uint8_t *p = (uint8_t *)t->st->data;
    switch (nls_dtype_bits[t->dtype]) {
    case 16: ((uint16_t *)p)[k] = (uint16_t)c; break;
    case 8: p[k] = (uint8_t)c; break;
    default: { int sh = (int)(k & 1) * 4; p[k >> 1] = (uint8_t)((p[k >> 1] & ~(15u << sh)) | ((c & 15u) << sh)); }
    }
}
static inline float nls_tbits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t nls_tf_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* code -> value, exactly (every one of these formats fits in f32) */
static inline float nls_tdec(int d, uint32_t c) {
    if (d == NLS_BF16) return nls_tbits_f(c << 16);
    const nls_tfmt *f = &nls_tfmts[d];
    uint32_t sign = (c >> (f->ebits + f->mbits)) & 1u, e = (c >> f->mbits) & ((1u << f->ebits) - 1), m = c & ((1u << f->mbits) - 1);
    uint32_t emask = (1u << f->ebits) - 1;
    float v;
    if (f->kind == 0 && e == emask) v = m ? NAN : INFINITY;
    else if (f->kind == 1 && e == emask && m == (1u << f->mbits) - 1) v = NAN;
    else if (e == 0) v = (float)m * nls_tbits_f((uint32_t)(127 + 1 - f->bias - f->mbits) << 23);
    else v = nls_tbits_f(((e + 127 - (uint32_t)f->bias) << 23) | (m << (23 - f->mbits)));
    return sign ? -v : v;
}
static inline int64_t nls_tdec_i(int d, uint32_t c) {
    return d == NLS_I8 ? (int8_t)c : d == NLS_U8 ? (int64_t)c : ((int32_t)(c << 28)) >> 28;
}
/* value -> code, one rounding from a double. *bad is set for NaN into f4e2m1. */
static uint32_t nls_tenc_d(int d, double x, int *bad) {
    const nls_tfmt *f = &nls_tfmts[d];
    int top = f->ebits + f->mbits;
    uint32_t sign = signbit(x) ? 1u << top : 0, emask = (1u << f->ebits) - 1, mtop = 1u << f->mbits;
    uint32_t nan = f->kind == 0 ? (emask << f->mbits) | (mtop >> 1) : (emask << f->mbits) | (mtop - 1);
    if (x != x) { if (f->kind == 2) { *bad = 1; return 0; } return sign | nan; }
    int emaxf = f->kind == 0 ? (int)emask - 1 : (int)emask;
    uint32_t mmax = f->kind == 1 ? mtop - 2 : mtop - 1;
    uint32_t maxc = ((uint32_t)emaxf << f->mbits) | mmax;
    double maxv = ldexp(1.0 + (double)mmax / mtop, emaxf - f->bias), a = fabs(x);
    if (isinf(a)) return sign | (f->kind == 0 ? emask << f->mbits : f->kind == 1 ? nan : maxc);
    if (a == 0) return sign;
    int e, emin = 1 - f->bias;
    frexp(a, &e);
    int ue = e - 1 < emin ? emin : e - 1;
    double r = nearbyint(ldexp(a, f->mbits - ue));                 /* a in units of the last place, rounded */
    double v = ldexp(r, ue - f->mbits);
    if (v > maxv) return sign | (f->kind == 0 ? emask << f->mbits : f->kind == 1 ? nan : maxc);
    if (v == 0) return sign;
    frexp(v, &e);
    if (e - 1 < emin) return sign | (uint32_t)ldexp(v, f->mbits - emin);          /* subnormal */
    return sign | ((uint32_t)(e - 1 + f->bias) << f->mbits) | ((uint32_t)ldexp(v, f->mbits - (e - 1)) - mtop);
}
/* value -> code from an f32: the same rounding, faster for f16 and bf16 */
static inline uint32_t nls_tenc_f(int d, float x, int *bad) {
    if (d == NLS_BF16) {
        uint32_t u = nls_tf_bits(x);
        if (x != x) return (u >> 16) | 0x40u;
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    }
#ifdef __FLT16_MAX__
    if (d == NLS_F16) { _Float16 h = (_Float16)x; uint16_t c; memcpy(&c, &h, 2); return c; }
#endif
    return nls_tenc_d(d, (double)x, bad);
}
/* an int64 rounded (ties to even) to its top `keep` significant bits, so that converting it to double is exact */
static double nls_tround_i64(int64_t v, int keep) {
    uint64_t a = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    int len = a ? 64 - __builtin_clzll(a) : 0, s = len - keep;
    if (s > 0) {
        uint64_t q = a >> s, rem = a & ((UINT64_C(1) << s) - 1), half = UINT64_C(1) << (s - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        double r = ldexp((double)q, s);
        return v < 0 ? -r : r;
    }
    return (double)v;
}
static const int64_t nls_tint_lo[] = {[NLS_I8] = -128, [NLS_U8] = 0, [NLS_I4] = -8};
static const int64_t nls_tint_hi[] = {[NLS_I8] = 127, [NLS_U8] = 255, [NLS_I4] = 7};

/* src broadcast to dst's shape, walked together: kd and ks are storage element offsets */
#define NLS_TWALK2(DST, SRC, KD, KS, BODY)                                                                     \
    do {                                                                                                        \
        const nls_tensor *wd_ = (DST), *ws_ = (SRC);                                                            \
        int nd_ = wd_->ndim, lead_ = nd_ - ws_->ndim;                                                          \
        int64_t ss_[NLS_TMAX], ix_[NLS_TMAX] = {0}, KD = wd_->offset, KS = ws_->offset;                        \
        for (int i_ = 0; i_ < nd_; i_++) {                                                                      \
            int j_ = i_ - lead_;                                                                                \
            ss_[i_] = (j_ < 0 || ws_->shape[j_] == 1) ? 0 : ws_->strides[j_];                                   \
        }                                                                                                       \
        for (int64_t n_ = 0; n_ < wd_->numel; n_++) {                                                           \
            BODY;                                                                                               \
            for (int a_ = nd_ - 1; a_ >= 0; a_--) {                                                             \
                KD += wd_->strides[a_]; KS += ss_[a_];                                                          \
                if (++ix_[a_] < wd_->shape[a_]) break;                                                          \
                KD -= wd_->strides[a_] * wd_->shape[a_]; KS -= ss_[a_] * wd_->shape[a_]; ix_[a_] = 0;           \
            }                                                                                                   \
        }                                                                                                       \
    } while (0)

/* a low precision tensor widened into a new contiguous f32 or i64 tensor */
static nls_tensor *nls_tup(nls_tensor *t, long line) {
    int d = t->dtype;
    nls_tensor *o = nls_t_new(nls_tcomp(d), t->ndim, t->shape, 0, line);
    if (nls_dtype_float[d]) { float *q = (float *)o->st->data; NLS_TWALK2(o, t, kd, ks, q[kd] = nls_tdec(d, nls_tcode(t, ks))); }
    else { int64_t *q = (int64_t *)o->st->data; NLS_TWALK2(o, t, kd, ks, q[kd] = nls_tdec_i(d, nls_tcode(t, ks))); }
    return o;
}
static nls_tensor *nls_tup_any(nls_tensor *t, long line) { return NLS_LOWP(t->dtype) ? nls_tup(t, line) : nls_t_retain(t); }
/* dst (low precision) = src (f32, f64, i32 or i64) broadcast to dst's shape, each value rounded once. A float into
   an integer type is truncated toward zero. */
static void nls_tdown_into(nls_tensor *dst, const nls_tensor *src, long line) {
    int d = dst->dtype, sd = src->dtype, bad = 0;
    const char *sp = (const char *)src->st->data;
    if (nls_dtype_float[d]) {
        int keep = nls_tfmts[d].mbits + 1;
        switch (sd) {
        case NLS_F32: NLS_TWALK2(dst, src, kd, ks, nls_tsetcode(dst, kd, nls_tenc_f(d, ((const float *)sp)[ks], &bad))); break;
        case NLS_F64: NLS_TWALK2(dst, src, kd, ks, nls_tsetcode(dst, kd, nls_tenc_d(d, ((const double *)sp)[ks], &bad))); break;
        case NLS_I32: NLS_TWALK2(dst, src, kd, ks, nls_tsetcode(dst, kd, nls_tenc_d(d, ((const int32_t *)sp)[ks], &bad))); break;
        default: NLS_TWALK2(dst, src, kd, ks, nls_tsetcode(dst, kd, nls_tenc_d(d, nls_tround_i64(((const int64_t *)sp)[ks], keep), &bad))); break;
        }
        if (bad) nls_tfail(line, "NaN has no %s value", nls_dtype_name[d]);
        return;
    }
    int64_t lo = nls_tint_lo[d], hi = nls_tint_hi[d];
    switch (sd) {
    case NLS_F32: case NLS_F64:
        NLS_TWALK2(dst, src, kd, ks, {
            double x = sd == NLS_F32 ? ((const float *)sp)[ks] : ((const double *)sp)[ks];
            if (!(x > (double)lo - 1 && x < (double)hi + 1)) { bad = 1; break; }
            nls_tsetcode(dst, kd, (uint32_t)(int64_t)x);
        });
        break;
    default:
        NLS_TWALK2(dst, src, kd, ks, {
            int64_t x = sd == NLS_I32 ? ((const int32_t *)sp)[ks] : ((const int64_t *)sp)[ks];
            if (x < lo || x > hi) { bad = 1; break; }
            nls_tsetcode(dst, kd, (uint32_t)x);
        });
    }
    if (bad) nls_tfail(line, "a value does not fit in %s (or is not a number)", nls_dtype_name[d]);
}
/* src rounded into a new tensor of low precision type d; takes src */
static nls_tensor *nls_tdown(nls_tensor *src, int d, long line) {
    nls_tensor *o = nls_t_new(d, src->ndim, src->shape, 0, line);
    nls_tdown_into(o, src, line);
    nls_t_release(src);
    return o;
}
/* dst = src, both of the same low precision type, src broadcast: the codes are copied as they are */
static void nls_tcopy_codes(nls_tensor *dst, const nls_tensor *src) {
    NLS_TWALK2(dst, src, kd, ks, nls_tsetcode(dst, kd, nls_tcode(src, ks)));
}
static nls_tensor *nls_tclone_low(nls_tensor *t, long line) {
    nls_tensor *o = nls_t_new(t->dtype, t->ndim, t->shape, 0, line);
    nls_tcopy_codes(o, t);
    return o;
}
/* whole numbers as they are (448, not 450), anything else in the fewest digits that convert back to the same code */
static nls_str *nls_str_from_low(int d, double x) {
    if (x != x || isinf(x) || (x == trunc(x) && fabs(x) < 16777216.0)) return nls_str_from_float(x);
    int bad = 0;
    uint32_t want = nls_tenc_d(d, x, &bad);
    char e[40];
    for (int p = 1; p <= 9; p++) {
        snprintf(e, sizeof e, "%.*e", p - 1, x);
        double y = strtod(e, NULL);
        if (nls_tenc_d(d, y, &bad) == want) return nls_str_from_float(y);
    }
    return nls_str_from_float(x);
}

static double nls_t_at_f(nls_tensor *t, const int64_t *ix, int n, long line) { NLS_TCPU(t, "at_f", line);
    if (NLS_LOWP(t->dtype)) return nls_tdec(t->dtype, nls_tcode(t, nls_toff(t, ix, n, line)));
    return nls_tget_f(nls_tat(t, ix, n, line), t->dtype);
}
static int64_t nls_t_at_i(nls_tensor *t, const int64_t *ix, int n, long line) { NLS_TCPU(t, "at_i", line);
    if (NLS_LOWP(t->dtype)) return nls_tdec_i(t->dtype, nls_tcode(t, nls_toff(t, ix, n, line)));
    return nls_tget_i(nls_tat(t, ix, n, line), t->dtype);
}
static void nls_tlow_put_f(nls_tensor *t, int64_t k, double v, long line) {
    int bad = 0;
    uint32_t c = nls_tenc_d(t->dtype, v, &bad);
    if (bad) nls_tfail(line, "NaN has no %s value", nls_dtype_name[t->dtype]);
    nls_tsetcode(t, k, c);
}
static void nls_tlow_put_i(nls_tensor *t, int64_t k, int64_t v, long line) {
    if (v < nls_tint_lo[t->dtype] || v > nls_tint_hi[t->dtype]) nls_tfail(line, "%lld does not fit in an %s", (long long)v, nls_dtype_name[t->dtype]);
    nls_tsetcode(t, k, (uint32_t)v);
}
static void nls_t_set_f(nls_tensor *t, const int64_t *ix, int n, double v, long line) { NLS_TCPU(t, "set_f", line);
    if (NLS_LOWP(t->dtype)) { nls_tlow_put_f(t, nls_toff(t, ix, n, line), v, line); return; }
    char *p = nls_tat(t, ix, n, line);
    if (t->dtype == NLS_F32) *(float *)p = (float)v; else *(double *)p = v;
}
static void nls_t_set_i(nls_tensor *t, const int64_t *ix, int n, int64_t v, long line) { NLS_TCPU(t, "set_i", line);
    if (NLS_LOWP(t->dtype)) { nls_tlow_put_i(t, nls_toff(t, ix, n, line), v, line); return; }
    nls_tput_i(nls_tat(t, ix, n, line), t->dtype, v, line);
}
static void nls_tone(nls_tensor *t, long line) {
    if (t->numel != 1) nls_tfail(line, "item needs a tensor of one element, this one has shape %s", nls_tshp(t));
}
static double nls_t_item_f(nls_tensor *t, long line) { NLS_TCPU(t, "item_f", line);
    nls_tone(t, line);
    return NLS_LOWP(t->dtype) ? nls_tdec(t->dtype, nls_tcode(t, t->offset)) : nls_tget_f(nls_tdata(t), t->dtype);
}
static int64_t nls_t_item_i(nls_tensor *t, long line) { NLS_TCPU(t, "item_i", line);
    nls_tone(t, line);
    return NLS_LOWP(t->dtype) ? nls_tdec_i(t->dtype, nls_tcode(t, t->offset)) : nls_tget_i(nls_tdata(t), t->dtype);
}

/* -- the elementwise iterator ------------------------------------------------------------------------------
   Up to three operands over one output shape. st[k][i] is operand k's stride on axis i (0 where it is broadcast).
   After nls_titer_merge the axes are as few as possible and the last one is the innermost. */
typedef struct {
    int nd, nops;
    int64_t shape[NLS_TMAX];
    int64_t st[3][NLS_TMAX];
    char *p[3];
} nls_titer;
typedef void (*nls_trow)(void *ctx, int64_t n, char **p, const int64_t *s, int64_t base);

static void nls_titer_merge(nls_titer *it) {
    int nd = 0;
    int64_t sh[NLS_TMAX], st[3][NLS_TMAX];
    for (int i = 0; i < it->nd; i++) {               /* drop axes of size 1 */
        if (it->shape[i] == 1) continue;
        sh[nd] = it->shape[i];
        for (int k = 0; k < it->nops; k++) st[k][nd] = it->st[k][i];
        nd++;
    }
    int out = 0;
    for (int i = 0; i < nd; i++) {                    /* merge an axis into the previous one where every operand allows */
        if (out > 0) {
            bool ok = true;
            for (int k = 0; k < it->nops; k++) ok = ok && it->st[k][out - 1] == st[k][i] * sh[i];
            if (ok) {
                it->shape[out - 1] *= sh[i];
                for (int k = 0; k < it->nops; k++) it->st[k][out - 1] = st[k][i];
                continue;
            }
        }
        it->shape[out] = sh[i];
        for (int k = 0; k < it->nops; k++) it->st[k][out] = st[k][i];
        out++;
    }
    if (out == 0) { it->shape[0] = 1; for (int k = 0; k < it->nops; k++) it->st[k][0] = 0; out = 1; }
    it->nd = out;
}
/* operand k is tensor x, broadcast to the iterator's shape (already checked compatible) */
static void nls_titer_operand(nls_titer *it, int k, const nls_tensor *x) {
    int lead = it->nd - x->ndim;
    for (int i = 0; i < it->nd; i++) {
        int j = i - lead;
        it->st[k][i] = (j < 0 || x->shape[j] == 1) ? 0 : x->strides[j];
    }
    it->p[k] = nls_tdata(x);
}
/* run rows covering output elements [start, end) in row-major order; start and end need not fall on row edges */
static void nls_titer_range(const nls_titer *it, nls_trow row, void *ctx, int64_t start, int64_t end, const int *esz) {
    int nd = it->nd;
    int64_t inner = it->shape[nd - 1], idx[NLS_TMAX];
    int64_t rem = start;
    for (int i = nd - 1; i >= 0; i--) { idx[i] = rem % it->shape[i]; rem /= it->shape[i]; }
    int64_t s[3];
    for (int k = 0; k < it->nops; k++) s[k] = it->st[k][nd - 1];
    int64_t pos = start;
    while (pos < end) {
        char *p[3];
        for (int k = 0; k < it->nops; k++) {
            int64_t off = 0;
            for (int i = 0; i < nd; i++) off += idx[i] * it->st[k][i];
            p[k] = it->p[k] + off * esz[k];
        }
        int64_t n = inner - idx[nd - 1];
        if (n > end - pos) n = end - pos;
        row(ctx, n, p, s, pos);
        pos += n;
        idx[nd - 1] += n;
        for (int i = nd - 1; i > 0 && idx[i] >= it->shape[i]; i--) { idx[i] = 0; idx[i - 1]++; }
    }
}
static int64_t nls_titer_total(const nls_titer *it) {
    int64_t n = 1;
    for (int i = 0; i < it->nd; i++) n *= it->shape[i];
    return n;
}
static void nls_titer_run(const nls_titer *it, nls_trow row, void *ctx, const int *esz) {
    int64_t n = nls_titer_total(it);
    if (n > 0) nls_titer_range(it, row, ctx, 0, n, esz);
}
/* the broadcast of two shapes into out; returns its number of axes */
static int nls_tbroadcast(const nls_tensor *a, const nls_tensor *b, int64_t *out, const char *what, long line) {
    int nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    for (int i = 0; i < nd; i++) {
        int ia = i - (nd - a->ndim), ib = i - (nd - b->ndim);
        int64_t x = ia >= 0 ? a->shape[ia] : 1, y = ib >= 0 ? b->shape[ib] : 1;
        if (x != y && x != 1 && y != 1)
            nls_tfail(line, "cannot %s tensors of shapes %s and %s", what, nls_tshp(a), nls_tshp(b));
        out[i] = x == 1 ? y : x;
    }
    return nd;
}

/* -- binary operations ----------------------------------------------------------------------------------- */
enum { NLS_OP_ADD, NLS_OP_SUB, NLS_OP_MUL, NLS_OP_DIV, NLS_OP_MAX, NLS_OP_MIN };
static const char *const nls_op_name[] = {"+", "-", "*", "/", "maximum", "minimum"};
typedef struct { int op, ovf, zero; } nls_tbin_ctx;

/* the four stride cases of a row of out = f(x, y); STMT reads x and y and sets r */
#define NLS_L3(T, STMT)                                                                                         \
    do {                                                                                                        \
        T *o = (T *)p[0]; const T *a = (const T *)p[1]; const T *b = (const T *)p[2];                           \
        int64_t so = s[0], sa = s[1], sb = s[2];                                                                \
        if (so == 1 && sa == 1 && sb == 1) {                                                                    \
            for (int64_t i = 0; i < n; i++) { T x = a[i], y = b[i], r; STMT; o[i] = r; }                        \
        } else if (so == 1 && sa == 1 && sb == 0) {                                                             \
            T y = b[0];                                                                                         \
            for (int64_t i = 0; i < n; i++) { T x = a[i], r; STMT; o[i] = r; }                                  \
        } else if (so == 1 && sa == 0 && sb == 1) {                                                             \
            T x = a[0];                                                                                         \
            for (int64_t i = 0; i < n; i++) { T y = b[i], r; STMT; o[i] = r; }                                  \
        } else {                                                                                                \
            for (int64_t i = 0; i < n; i++) { T x = a[i * sa], y = b[i * sb], r; STMT; o[i * so] = r; }         \
        }                                                                                                       \
    } while (0)

#define NLS_BIN_FLOAT(NAME, T)                                                                                  \
    static void NAME(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {                          \
        (void)base;                                                                                             \
        switch (((nls_tbin_ctx *)cx)->op) {                                                                     \
        case NLS_OP_ADD: NLS_L3(T, r = x + y); break;                                                           \
        case NLS_OP_SUB: NLS_L3(T, r = x - y); break;                                                           \
        case NLS_OP_MUL: NLS_L3(T, r = x * y); break;                                                           \
        case NLS_OP_DIV: NLS_L3(T, r = x / y); break;                                                           \
        case NLS_OP_MAX: NLS_L3(T, r = (x > y || x != x) ? x : y); break;                                       \
        default: NLS_L3(T, r = (x < y || x != x) ? x : y); break;                                               \
        }                                                                                                       \
    }
NLS_BIN_FLOAT(nls_tbin_f32, float)
NLS_BIN_FLOAT(nls_tbin_f64, double)

static void nls_tbin_i32(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {
    (void)base;
    nls_tbin_ctx *c = (nls_tbin_ctx *)cx;
    int ovf = 0, zero = 0;
    switch (c->op) {   /* in 64 bits, then checked against the 32-bit range: no branch in the loop */
    case NLS_OP_ADD: NLS_L3(int32_t, { int64_t w = (int64_t)x + y; ovf |= w != (int32_t)w; r = (int32_t)w; }); break;
    case NLS_OP_SUB: NLS_L3(int32_t, { int64_t w = (int64_t)x - y; ovf |= w != (int32_t)w; r = (int32_t)w; }); break;
    case NLS_OP_MUL: NLS_L3(int32_t, { int64_t w = (int64_t)x * y; ovf |= w != (int32_t)w; r = (int32_t)w; }); break;
    case NLS_OP_DIV:
        NLS_L3(int32_t, {
            if (y == 0) { zero = 1; r = 0; }
            else if (x == INT32_MIN && y == -1) { ovf = 1; r = 0; }
            else r = x / y;
        });
        break;
    case NLS_OP_MAX: NLS_L3(int32_t, r = x > y ? x : y); break;
    default: NLS_L3(int32_t, r = x < y ? x : y); break;
    }
    c->ovf |= ovf; c->zero |= zero;
}
static void nls_tbin_i64(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {
    (void)base;
    nls_tbin_ctx *c = (nls_tbin_ctx *)cx;
    int ovf = 0, zero = 0;
    switch (c->op) {
    case NLS_OP_ADD: NLS_L3(int64_t, ovf |= __builtin_add_overflow(x, y, &r)); break;
    case NLS_OP_SUB: NLS_L3(int64_t, ovf |= __builtin_sub_overflow(x, y, &r)); break;
    case NLS_OP_MUL: NLS_L3(int64_t, ovf |= __builtin_mul_overflow(x, y, &r)); break;
    case NLS_OP_DIV:
        NLS_L3(int64_t, {
            if (y == 0) { zero = 1; r = 0; }
            else if (x == INT64_MIN && y == -1) { ovf = 1; r = 0; }
            else r = x / y;
        });
        break;
    case NLS_OP_MAX: NLS_L3(int64_t, r = x > y ? x : y); break;
    default: NLS_L3(int64_t, r = x < y ? x : y); break;
    }
    c->ovf |= ovf; c->zero |= zero;
}
static const nls_trow nls_tbin_rows[] = {nls_tbin_f32, nls_tbin_f64, nls_tbin_i32, nls_tbin_i64};

static bool nls_toverlap(const nls_tensor *a, const nls_tensor *b) { return a->st == b->st; }
static nls_tensor *nls_t_clone(nls_tensor *t, long line);

/* out (already shaped) = a op b, with a and b broadcast to out */
static void nls_tbin_into(int op, nls_tensor *out, nls_tensor *a, nls_tensor *b, long line) {
    if (a->dtype != b->dtype || a->dtype != out->dtype)
        nls_tfail(line, "tensor element types differ: %s and %s", nls_dtype_name[a->dtype], nls_dtype_name[b->dtype]);
    nls_titer it = {.nd = out->ndim, .nops = 3};
    for (int i = 0; i < out->ndim; i++) it.shape[i] = out->shape[i];
    nls_titer_operand(&it, 0, out);
    nls_titer_operand(&it, 1, a);
    nls_titer_operand(&it, 2, b);
    nls_titer_merge(&it);
    int e = nls_dtype_size[out->dtype], esz[3] = {e, e, e};
    nls_tbin_ctx c = {op, 0, 0};
    nls_titer_run(&it, nls_tbin_rows[out->dtype], &c, esz);
    if (c.zero) nls_panic(line, "division by zero in a tensor");
    if (c.ovf) nls_tfail(line, "integer overflow in tensor %s", nls_op_name[op]);
}
static nls_tensor *nls_t_binop(int op, nls_tensor *a, nls_tensor *b, long line) { NLS_TCPU(a, "binop", line); NLS_TCPU(b, "binop", line);
    if (NLS_LOWP(a->dtype)) {
        if (a->dtype != b->dtype)
            nls_tfail(line, "tensor element types differ: %s and %s", nls_dtype_name[a->dtype], nls_dtype_name[b->dtype]);
        nls_tensor *ua = nls_tup(a, line), *ub = nls_tup(b, line), *r = nls_t_binop(op, ua, ub, line);
        nls_t_release(ua); nls_t_release(ub);
        return nls_tdown(r, a->dtype, line);
    }
    int64_t shape[NLS_TMAX];
    int nd = nls_tbroadcast(a, b, shape, op <= NLS_OP_DIV ? (const char *[]){"add", "subtract", "multiply", "divide"}[op] : "compare", line);
    nls_tensor *out = nls_t_new(a->dtype, nd, shape, 0, line);
    nls_tbin_into(op, out, a, b, line);
    return out;
}
/* self op= other, other broadcast to self's shape */
static void nls_t_inplace(int op, nls_tensor *self, nls_tensor *other, long line) { NLS_TCPU(self, "inplace", line); NLS_TCPU(other, "inplace", line);
    int64_t shape[NLS_TMAX];
    int nd = nls_tbroadcast(self, other, shape, "update", line);
    bool same = nd == self->ndim;
    for (int i = 0; same && i < nd; i++) same = shape[i] == self->shape[i];
    if (!same)
        nls_tfail(line, "a tensor of shape %s cannot be updated in place with one of shape %s", nls_tshp(self), nls_tshp(other));
    if (NLS_LOWP(self->dtype)) {   /* the result is a new tensor, so other may be a view of self */
        nls_tensor *r = nls_t_binop(op, self, other, line);
        nls_tcopy_codes(self, r);
        nls_t_release(r);
        return;
    }
    if (nls_toverlap(self, other) && other != self) {   /* other may be a view of self: read a copy */
        nls_tensor *c = nls_t_clone(other, line);
        nls_tbin_into(op, self, self, c, line);
        nls_t_release(c);
    } else nls_tbin_into(op, self, self, other, line);
}
/* a 0-axis tensor holding one number, for a number mixed with a tensor */
static nls_tensor *nls_t_scalar_f(double v, int dtype) {
    nls_tensor *t = nls_t_new(dtype, 0, NULL, 0, 0);
    if (NLS_LOWP(dtype)) { nls_tlow_put_f(t, 0, v, 0); return t; }
    if (dtype == NLS_F32) *(float *)nls_tdata(t) = (float)v; else *(double *)nls_tdata(t) = v;
    return t;
}
static nls_tensor *nls_t_scalar_i(int64_t v, int dtype, long line) {
    nls_tensor *t = nls_t_new(dtype, 0, NULL, 0, line);
    if (NLS_LOWP(dtype)) { nls_tlow_put_i(t, 0, v, line); return t; }
    nls_tput_i(nls_tdata(t), dtype, v, line);
    return t;
}

/* -- unary operations and copies ---------------------------------------------------------------------------- */
enum {
    NLS_U_COPY, NLS_U_NEG, NLS_U_ABS, NLS_U_RELU, NLS_U_EXP, NLS_U_LOG, NLS_U_SQRT, NLS_U_TANH, NLS_U_SIGMOID,
    NLS_U_SIN, NLS_U_COS, NLS_U_POW, NLS_U_CLAMP
};
typedef struct { int op, ovf; double a, b; int64_t ia, ib; } nls_tun_ctx;

#define NLS_L2(TO, TI, STMT)                                                                                    \
    do {                                                                                                        \
        TO *o = (TO *)p[0]; const TI *a = (const TI *)p[1];                                                     \
        int64_t so = s[0], sa = s[1];                                                                           \
        if (so == 1 && sa == 1) { for (int64_t i = 0; i < n; i++) { TI x = a[i]; TO r; STMT; o[i] = r; } }      \
        else if (so == 1 && sa == 0) { TI x = a[0]; TO r; STMT; for (int64_t i = 0; i < n; i++) o[i] = r; }     \
        else { for (int64_t i = 0; i < n; i++) { TI x = a[i * sa]; TO r; STMT; o[i * so] = r; } }               \
    } while (0)

#define NLS_UN_FLOAT(NAME, T, SFX)                                                                              \
    static void NAME(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {                          \
        (void)base;                                                                                             \
        nls_tun_ctx *c = (nls_tun_ctx *)cx;                                                                     \
        T pa = (T)c->a, pb = (T)c->b;                                                                           \
        switch (c->op) {                                                                                        \
        case NLS_U_COPY: NLS_L2(T, T, r = x); break;                                                            \
        case NLS_U_NEG: NLS_L2(T, T, r = -x); break;                                                            \
        case NLS_U_ABS: NLS_L2(T, T, r = fabs##SFX(x)); break;                                                  \
        case NLS_U_RELU: NLS_L2(T, T, r = x > 0 ? x : (x != x ? x : 0)); break;                                 \
        case NLS_U_EXP: NLS_L2(T, T, r = exp##SFX(x)); break;                                                   \
        case NLS_U_LOG: NLS_L2(T, T, r = log##SFX(x)); break;                                                   \
        case NLS_U_SQRT: NLS_L2(T, T, r = sqrt##SFX(x)); break;                                                 \
        case NLS_U_TANH: NLS_L2(T, T, r = tanh##SFX(x)); break;                                                 \
        case NLS_U_SIGMOID: NLS_L2(T, T, r = (T)1 / ((T)1 + exp##SFX(-x))); break;                              \
        case NLS_U_SIN: NLS_L2(T, T, r = sin##SFX(x)); break;                                                   \
        case NLS_U_COS: NLS_L2(T, T, r = cos##SFX(x)); break;                                                   \
        case NLS_U_POW: NLS_L2(T, T, r = pow##SFX(x, pa)); break;                                               \
        default: NLS_L2(T, T, r = x != x ? x : x < pa ? pa : x > pb ? pb : x); break;                           \
        }                                                                                                       \
    }
NLS_UN_FLOAT(nls_tun_f32, float, f)
NLS_UN_FLOAT(nls_tun_f64, double, )

#define NLS_UN_INT(NAME, T, MIN)                                                                                \
    static void NAME(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {                          \
        (void)base;                                                                                             \
        nls_tun_ctx *c = (nls_tun_ctx *)cx;                                                                     \
        T pa = (T)c->ia, pb = (T)c->ib;                                                                         \
        int ovf = 0;                                                                                            \
        switch (c->op) {                                                                                        \
        case NLS_U_COPY: NLS_L2(T, T, r = x); break;                                                            \
        case NLS_U_NEG: NLS_L2(T, T, { ovf |= x == MIN; r = x == MIN ? x : -x; }); break;                       \
        case NLS_U_ABS: NLS_L2(T, T, { ovf |= x == MIN; r = x < 0 && x != MIN ? -x : x; }); break;              \
        case NLS_U_RELU: NLS_L2(T, T, r = x > 0 ? x : 0); break;                                                \
        default: NLS_L2(T, T, r = x < pa ? pa : x > pb ? pb : x); break;                                        \
        }                                                                                                       \
        c->ovf |= ovf;                                                                                          \
    }
NLS_UN_INT(nls_tun_i32, int32_t, INT32_MIN)
NLS_UN_INT(nls_tun_i64, int64_t, INT64_MIN)
static const nls_trow nls_tun_rows[] = {nls_tun_f32, nls_tun_f64, nls_tun_i32, nls_tun_i64};

/* out = op(x), x broadcast to out's shape, same element type */
static void nls_tun_into(nls_tensor *out, nls_tensor *x, nls_tun_ctx *c, long line) {
    nls_titer it = {.nd = out->ndim, .nops = 2};
    for (int i = 0; i < out->ndim; i++) it.shape[i] = out->shape[i];
    nls_titer_operand(&it, 0, out);
    nls_titer_operand(&it, 1, x);
    nls_titer_merge(&it);
    int e = nls_dtype_size[out->dtype], esz[3] = {e, e, 0};
    nls_titer_run(&it, nls_tun_rows[out->dtype], c, esz);
    if (c->ovf) nls_tfail(line, "integer overflow in a tensor");
}
static nls_tensor *nls_tunary(nls_tensor *x, int op, double a, double b, int64_t ia, int64_t ib, long line) {
    if (NLS_LOWP(x->dtype)) {
        nls_tensor *u = nls_tup(x, line), *r = nls_tunary(u, op, a, b, ia, ib, line);
        nls_t_release(u);
        return nls_tdown(r, x->dtype, line);
    }
    nls_tensor *out = nls_t_new(x->dtype, x->ndim, x->shape, 0, line);
    nls_tun_ctx c = {op, 0, a, b, ia, ib};
    nls_tun_into(out, x, &c, line);
    return out;
}
static nls_tensor *nls_t_clone(nls_tensor *t, long line) { NLS_TCPU(t, "clone", line);
    return NLS_LOWP(t->dtype) ? nls_tclone_low(t, line) : nls_tunary(t, NLS_U_COPY, 0, 0, 0, 0, line);
}
static nls_tensor *nls_t_contiguous(nls_tensor *t, long line) { NLS_TCPU(t, "contiguous", line); return nls_tcontig(t) ? nls_t_retain(t) : nls_t_clone(t, line); }
static nls_tensor *nls_t_neg(nls_tensor *t, long line) { NLS_TCPU(t, "neg", line); return nls_tunary(t, NLS_U_NEG, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_abs(nls_tensor *t, long line) { NLS_TCPU(t, "abs", line); return nls_tunary(t, NLS_U_ABS, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_relu(nls_tensor *t, long line) { NLS_TCPU(t, "relu", line); return nls_tunary(t, NLS_U_RELU, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_exp(nls_tensor *t, long line) { NLS_TCPU(t, "exp", line); return nls_tunary(t, NLS_U_EXP, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_log(nls_tensor *t, long line) { NLS_TCPU(t, "log", line); return nls_tunary(t, NLS_U_LOG, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_sqrt(nls_tensor *t, long line) { NLS_TCPU(t, "sqrt", line); return nls_tunary(t, NLS_U_SQRT, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_tanh(nls_tensor *t, long line) { NLS_TCPU(t, "tanh", line); return nls_tunary(t, NLS_U_TANH, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_sigmoid(nls_tensor *t, long line) { NLS_TCPU(t, "sigmoid", line); return nls_tunary(t, NLS_U_SIGMOID, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_sin(nls_tensor *t, long line) { NLS_TCPU(t, "sin", line); return nls_tunary(t, NLS_U_SIN, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_cos(nls_tensor *t, long line) { NLS_TCPU(t, "cos", line); return nls_tunary(t, NLS_U_COS, 0, 0, 0, 0, line); }
static nls_tensor *nls_t_pow(nls_tensor *t, double e, long line) { NLS_TCPU(t, "pow", line); return nls_tunary(t, NLS_U_POW, e, 0, 0, 0, line); }
static nls_tensor *nls_t_clamp_f(nls_tensor *t, double lo, double hi, long line) { NLS_TCPU(t, "clamp_f", line);
    if (lo > hi) nls_tfail(line, "clamp needs lo <= hi");
    return nls_tunary(t, NLS_U_CLAMP, lo, hi, 0, 0, line);
}
static nls_tensor *nls_t_clamp_i(nls_tensor *t, int64_t lo, int64_t hi, long line) { NLS_TCPU(t, "clamp_i", line);
    if (lo > hi) nls_tfail(line, "clamp needs lo <= hi");
    if (t->dtype == NLS_I32 && (lo != (int32_t)lo || hi != (int32_t)hi)) nls_tfail(line, "clamp bounds do not fit in an i32");
    return nls_tunary(t, NLS_U_CLAMP, 0, 0, lo, hi, line);
}
/* broadcast src into self */
static void nls_t_copy_(nls_tensor *self, nls_tensor *src, long line) { NLS_TCPU(self, "copy_", line); NLS_TCPU(src, "copy_", line);
    int64_t shape[NLS_TMAX];
    int nd = nls_tbroadcast(self, src, shape, "copy between", line);
    bool same = nd == self->ndim;
    for (int i = 0; same && i < nd; i++) same = shape[i] == self->shape[i];
    if (!same) nls_tfail(line, "cannot copy a tensor of shape %s into one of shape %s", nls_tshp(src), nls_tshp(self));
    if (NLS_LOWP(self->dtype)) {
        nls_tensor *k = nls_toverlap(self, src) && src != self ? nls_t_clone(src, line) : nls_t_retain(src);
        nls_tcopy_codes(self, k);
        nls_t_release(k);
        return;
    }
    nls_tun_ctx c = {NLS_U_COPY, 0, 0, 0, 0, 0};
    if (nls_toverlap(self, src) && src != self) {
        nls_tensor *k = nls_t_clone(src, line);
        nls_tun_into(self, k, &c, line);
        nls_t_release(k);
    } else nls_tun_into(self, src, &c, line);
}
static void nls_t_fill_f(nls_tensor *self, double v, long line) { NLS_TCPU(self, "fill_f", line);
    nls_tensor *s = nls_t_scalar_f(v, self->dtype);
    if (NLS_LOWP(self->dtype)) { nls_tcopy_codes(self, s); nls_t_release(s); return; }
    nls_tun_ctx c = {NLS_U_COPY, 0, 0, 0, 0, 0};
    nls_tun_into(self, s, &c, line);
    nls_t_release(s);
}
static void nls_t_fill_i(nls_tensor *self, int64_t v, long line) { NLS_TCPU(self, "fill_i", line);
    nls_tensor *s = nls_t_scalar_i(v, self->dtype, line);
    if (NLS_LOWP(self->dtype)) { nls_tcopy_codes(self, s); nls_t_release(s); return; }
    nls_tun_ctx c = {NLS_U_COPY, 0, 0, 0, 0, 0};
    nls_tun_into(self, s, &c, line);
    nls_t_release(s);
}

/* conversions between element types: a float into an integer type is truncated toward zero and must fit */
typedef struct { int bad; } nls_tcast_ctx;
#define NLS_CAST_ROW(NAME, TO, TI, STMT)                                                                        \
    static void NAME(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {                          \
        (void)base;                                                                                             \
        int bad = 0;                                                                                            \
        NLS_L2(TO, TI, STMT);                                                                                   \
        ((nls_tcast_ctx *)cx)->bad |= bad;                                                                      \
    }
NLS_CAST_ROW(nls_tc_f32_f64, float, double, r = (float)x)
NLS_CAST_ROW(nls_tc_f32_i32, float, int32_t, r = (float)x)
NLS_CAST_ROW(nls_tc_f32_i64, float, int64_t, r = (float)x)
NLS_CAST_ROW(nls_tc_f64_f32, double, float, r = x)
NLS_CAST_ROW(nls_tc_f64_i32, double, int32_t, r = x)
NLS_CAST_ROW(nls_tc_f64_i64, double, int64_t, r = (double)x)
NLS_CAST_ROW(nls_tc_i32_f32, int32_t, float, { bad |= !(x > -2147483649.0f && x < 2147483648.0f); r = bad ? 0 : (int32_t)x; })
NLS_CAST_ROW(nls_tc_i32_f64, int32_t, double, { bad |= !(x > -2147483649.0 && x < 2147483648.0); r = bad ? 0 : (int32_t)x; })
NLS_CAST_ROW(nls_tc_i32_i64, int32_t, int64_t, { bad |= x != (int32_t)x; r = (int32_t)x; })
NLS_CAST_ROW(nls_tc_i64_f32, int64_t, float, { bad |= !(x >= -9223372036854775808.0f && x < 9223372036854775808.0f); r = bad ? 0 : (int64_t)x; })
NLS_CAST_ROW(nls_tc_i64_f64, int64_t, double, { bad |= !(x >= -9223372036854775808.0 && x < 9223372036854775808.0); r = bad ? 0 : (int64_t)x; })
NLS_CAST_ROW(nls_tc_i64_i32, int64_t, int32_t, r = x)
static const nls_trow nls_tcast_rows[4][4] = {
    {NULL, nls_tc_f32_f64, nls_tc_f32_i32, nls_tc_f32_i64},
    {nls_tc_f64_f32, NULL, nls_tc_f64_i32, nls_tc_f64_i64},
    {nls_tc_i32_f32, nls_tc_i32_f64, NULL, nls_tc_i32_i64},
    {nls_tc_i64_f32, nls_tc_i64_f64, nls_tc_i64_i32, NULL},
};
static nls_tensor *nls_t_cast(nls_tensor *t, int dtype, long line) {
    if (t->dtype == dtype) return nls_t_retain(t);
    NLS_TCPU(t, "cast", line);
    if (NLS_LOWP(t->dtype) || NLS_LOWP(dtype)) {
        nls_tensor *u = nls_tup_any(t, line), *r;
        if (NLS_LOWP(dtype)) { r = nls_t_new(dtype, t->ndim, t->shape, 0, line); nls_tdown_into(r, u, line); }
        else r = nls_t_cast(u, dtype, line);
        nls_t_release(u);
        return r;
    }
    nls_tensor *out = nls_t_new(dtype, t->ndim, t->shape, 0, line);
    nls_titer it = {.nd = t->ndim, .nops = 2};
    for (int i = 0; i < t->ndim; i++) it.shape[i] = t->shape[i];
    nls_titer_operand(&it, 0, out);
    nls_titer_operand(&it, 1, t);
    nls_titer_merge(&it);
    int esz[3] = {nls_dtype_size[dtype], nls_dtype_size[t->dtype], 0};
    nls_tcast_ctx c = {0};
    nls_titer_run(&it, nls_tcast_rows[dtype][t->dtype], &c, esz);
    if (c.bad) {
        nls_t_release(out);
        nls_tfail(line, "a value does not fit in %s (or is not a number)", nls_dtype_name[dtype]);
    }
    return out;
}

/* -- making tensors ------------------------------------------------------------------------------------------- */
static void nls_tstore_f(nls_tensor *t, int64_t i, double v) {   /* element i of a contiguous float tensor */
    if (t->dtype == NLS_F32) ((float *)nls_tdata(t))[i] = (float)v; else ((double *)nls_tdata(t))[i] = v;
}
/* full, zeros, ones, arange, linspace and eye are in nls/tensor.nls; these are their accessors (decision 0019). */
static inline nls_tensor *nls_tv_new_shape(int64_t dt, nls_list *shape, bool zero, int64_t line) {
    int64_t sh[NLS_TMAX];
    int nd = nls_tshape_arg(shape, sh, (long)line);
    return nls_t_new((int)dt, nd, sh, zero, (long)line);
}
static inline nls_tensor *nls_tv_new_line(int64_t dt, int64_t n, int64_t line) {   /* n elements on one axis */
    return nls_t_new((int)dt, 1, &n, 0, (long)line);
}
static inline nls_tensor *nls_tv_new_square(int64_t dt, int64_t n, int64_t line) {   /* n by n of zeros */
    int64_t sh[2] = {n, n};
    return nls_t_new((int)dt, 2, sh, 1, (long)line);
}
static inline bool nls_tv_low_type(int64_t dt) { return NLS_LOWP(dt); }
static inline bool nls_tv_plus_zero(double v) { return v == 0.0 && !signbit(v); }
static inline int64_t nls_tv_make_type(int64_t dt) { return nls_tmake((int)dt); }
static inline void nls_tv_fill_f(nls_tensor *t, double v, int64_t line) { nls_t_fill_f(t, v, (long)line); }
static inline void nls_tv_fill_i(nls_tensor *t, int64_t v, int64_t line) { nls_t_fill_i(t, v, (long)line); }
static inline void nls_tv_store_f(nls_tensor *t, int64_t i, double v) { nls_tstore_f(t, i, v); }
static inline void nls_tv_store_i(nls_tensor *t, int64_t i, int64_t v, int64_t line) {
    nls_tput_i(nls_tdata(t) + i * nls_dtype_size[t->dtype], t->dtype, v, (long)line);
}
/* the number of elements of an integer arange with a step that is not 0: its span can need 65 bits */
static int64_t nls_tv_arange_count_i(int64_t start, int64_t end, int64_t step, int64_t line) {
    if (!((step > 0 && end > start) || (step < 0 && end < start))) return 0;
    __int128 span = (__int128)end - start;
    __int128 k = (span + step + (step > 0 ? -1 : 1)) / step;
    if (k > (INT64_C(1) << 40)) nls_tfail((long)line, "arange would make too many elements");
    return (int64_t)k;
}
static nls_tensor *nls_t_full_f(nls_list *shape, double v, int64_t dtype, int64_t line);
static nls_tensor *nls_t_full_i(nls_list *shape, int64_t v, int64_t dtype, int64_t line);
static nls_tensor *nls_t_arange_f(double start, double end, double step, int64_t dtype, int64_t line);
static nls_tensor *nls_t_arange_i(int64_t start, int64_t end, int64_t step, int64_t dtype, int64_t line);
static nls_tensor *nls_t_linspace(double a, double b, int64_t n, int64_t dtype, int64_t line);
static nls_tensor *nls_t_eye(int64_t n, int64_t dtype, int64_t line);
/* xoshiro256** seeded through splitmix64: the same seed gives the same numbers on every machine */
typedef struct { uint64_t s[4]; } nls_trng;
static uint64_t nls_splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void nls_trng_seed(nls_trng *r, int64_t seed) {
    uint64_t x = (uint64_t)seed;
    for (int i = 0; i < 4; i++) r->s[i] = nls_splitmix(&x);
}
static inline uint64_t nls_rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t nls_trng_next(nls_trng *r) {
    uint64_t *s = r->s, res = nls_rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = nls_rotl(s[3], 45);
    return res;
}
static double nls_trng_unit(nls_trng *r) { return (double)(nls_trng_next(r) >> 11) * 0x1.0p-53; }   /* [0, 1) */
static nls_tensor *nls_t_rand(nls_list *shape, int64_t seed, int dtype, long line) {
    int64_t sh[NLS_TMAX];
    int nd = nls_tshape_arg(shape, sh, line);
    nls_tensor *t = nls_t_new(dtype, nd, sh, 0, line);
    nls_trng r;
    nls_trng_seed(&r, seed);
    if (NLS_LOWP(dtype)) {   /* k / 2^b with b the significant bits every value in [0, 1) of the format can hold */
        int b = dtype == NLS_F4E2M1 ? 1 : nls_tfmts[dtype].mbits + 1;
        for (int64_t i = 0; i < t->numel; i++) nls_tlow_put_f(t, i, ldexp((double)(nls_trng_next(&r) >> (64 - b)), -b), line);
        return t;
    }
    for (int64_t i = 0; i < t->numel; i++) {
        if (dtype == NLS_F32) ((float *)nls_tdata(t))[i] = (float)(nls_trng_next(&r) >> 40) * 0x1.0p-24f;
        else ((double *)nls_tdata(t))[i] = nls_trng_unit(&r);
    }
    return t;
}
static nls_tensor *nls_t_randn(nls_list *shape, int64_t seed, int dtype, long line) {   /* Box-Muller */
    if (NLS_LOWP(dtype)) return nls_tdown(nls_t_randn(shape, seed, NLS_F64, line), dtype, line);
    int64_t sh[NLS_TMAX];
    int nd = nls_tshape_arg(shape, sh, line);
    nls_tensor *t = nls_t_new(dtype, nd, sh, 0, line);
    nls_trng r;
    nls_trng_seed(&r, seed);
    for (int64_t i = 0; i < t->numel; i += 2) {
        double u1 = 1.0 - nls_trng_unit(&r), u2 = nls_trng_unit(&r);
        double m = sqrt(-2.0 * log(u1)), a = 6.283185307179586 * u2;
        nls_tstore_f(t, i, m * cos(a));
        if (i + 1 < t->numel) nls_tstore_f(t, i + 1, m * sin(a));
    }
    return t;
}
/* from nested lists: depth levels of [..], the innermost holding ints or floats */
static void nls_tlist_shape(nls_list *l, int depth, int64_t *sh, long line) {
    for (int d = 0; d < depth; d++) {
        sh[d] = l->len;
        if (d + 1 < depth) {
            if (l->len == 0) { for (int e = d + 1; e < depth; e++) sh[e] = 0; return; }
            l = *(nls_list **)l->data;
        }
    }
    (void)line;
}
static void nls_tlist_fill(nls_list *l, int depth, int d, const int64_t *sh, int leaf_float, nls_tensor *t, int64_t *at, long line) {
    if (l->len != sh[d]) nls_tfail(line, "Tensor.from needs rows of equal length: found %ld and %lld", l->len, (long long)sh[d]);
    if (d + 1 < depth) {
        for (long i = 0; i < l->len; i++) nls_tlist_fill(((nls_list **)l->data)[i], depth, d + 1, sh, leaf_float, t, at, line);
        return;
    }
    char *base = nls_tdata(t);
    int es = nls_dtype_size[t->dtype];
    for (long i = 0; i < l->len; i++, (*at)++) {
        char *p = base + *at * es;
        if (leaf_float) {
            double v = ((double *)l->data)[i];
            if (t->dtype == NLS_F32) *(float *)p = (float)v; else *(double *)p = v;
        } else {
            int64_t v = ((int64_t *)l->data)[i];
            if (t->dtype == NLS_F32) *(float *)p = (float)v;
            else if (t->dtype == NLS_F64) *(double *)p = (double)v;
            else nls_tput_i(p, t->dtype, v, line);
        }
    }
}
static nls_tensor *nls_t_from_list(nls_list *l, int depth, int leaf_float, int dtype, long line) {
    if (NLS_LOWP(dtype)) return nls_tdown(nls_t_from_list(l, depth, leaf_float, nls_tmake(dtype), line), dtype, line);
    if (depth > NLS_TMAX) nls_tfail(line, "a tensor has at most %d axes", NLS_TMAX);
    int64_t sh[NLS_TMAX];
    nls_tlist_shape(l, depth, sh, line);
    nls_tensor *t = nls_t_new(dtype, depth, sh, 0, line);
    int64_t at = 0;
    if (t->numel > 0 || depth == 1) nls_tlist_fill(l, depth, 0, sh, leaf_float, t, &at, line);
    return t;
}

/* -- facts -------------------------------------------------------------------------------------------------- */
static bool nls_t_is_contiguous(nls_tensor *t, long line) { (void)line; return nls_tcontig(t); }
/* The rest are in nls/tensor.nls. */

/* -- views ------------------------------------------------------------------------------------------------ */
static nls_tensor *nls_t_clone(nls_tensor *t, long line);
static inline nls_tensor *nls_tv_clone(nls_tensor *t, int64_t line) { return nls_t_clone(t, (long)line); }
/* The views are in nls/tensor.nls. */
static nls_tensor *nls_t_reshape(nls_tensor *t, nls_list *shape, int64_t line);
static nls_tensor *nls_t_view(nls_tensor *t, nls_list *shape, int64_t line);
static nls_tensor *nls_t_flatten(nls_tensor *t, int64_t line);
static nls_tensor *nls_t_permute(nls_tensor *t, nls_list *axes, int64_t line);
static nls_tensor *nls_t_transpose(nls_tensor *t, int64_t a, int64_t b, int64_t line);
static nls_tensor *nls_t_t(nls_tensor *t, int64_t line);
static nls_tensor *nls_t_slice(nls_tensor *t, int64_t axis, int64_t start, int64_t end, int64_t line);
static nls_tensor *nls_t_select(nls_tensor *t, int64_t axis, int64_t i, int64_t line);
static nls_tensor *nls_t_unsqueeze(nls_tensor *t, int64_t axis, int64_t line);
static nls_tensor *nls_t_squeeze(nls_tensor *t, int64_t axis, int64_t line);
static nls_tensor *nls_t_expand(nls_tensor *t, nls_list *shape, int64_t line);

/* -- reductions ------------------------------------------------------------------------------------------------ */
enum { NLS_R_SUM, NLS_R_MAX, NLS_R_MIN, NLS_R_ARGMAX };
/* sum of n floats at stride s, added in double across 16 lanes: exact to well under one float32 rounding for any
   length, and the conversion vectorizes, so a long sum still runs at memory speed */
static double nls_tsum_f32(const float *p, int64_t n, int64_t s) {
    double acc[16] = {0}, total = 0;
    int64_t i = 0;
    if (s == 1) for (; i + 16 <= n; i += 16) for (int k = 0; k < 16; k++) acc[k] += (double)p[i + k];
    for (; i < n; i++) total += p[i * s];
    for (int k = 0; k < 16; k++) total += acc[k];
    return total;
}
static double nls_tsum_f64(const double *p, int64_t n, int64_t s) {
    double acc[8] = {0}, total = 0;
    int64_t i = 0;
    if (s == 1) for (; i + 8 <= n; i += 8) for (int k = 0; k < 8; k++) acc[k] += p[i + k];
    for (; i < n; i++) total += p[i * s];
    for (int k = 0; k < 8; k++) total += acc[k];
    return total;
}
typedef struct { int dt, op, ovf, nan; double f; int64_t i; int64_t at; bool any; } nls_tred_ctx;
static void nls_tred_row(void *cx, int64_t n, char **p, const int64_t *s, int64_t base) {
    nls_tred_ctx *c = (nls_tred_ctx *)cx;
    int es = nls_dtype_size[c->dt];
    if (c->op == NLS_R_SUM) {
        if (c->dt == NLS_F32) c->f += nls_tsum_f32((const float *)p[0], n, s[0]);
        else if (c->dt == NLS_F64) c->f += nls_tsum_f64((const double *)p[0], n, s[0]);
        else {
            int64_t acc = c->i;
            for (int64_t i = 0; i < n; i++) c->ovf |= __builtin_add_overflow(acc, nls_tget_i(p[0] + i * s[0] * es, c->dt), &acc);
            c->i = acc;
        }
        return;
    }
    for (int64_t i = 0; i < n; i++) {   /* max, min, argmax: NaN wins and stays, like NumPy */
        const char *q = p[0] + i * s[0] * es;
        bool better;
        if (NLS_ISFLOAT(c->dt)) {
            double v = nls_tget_f(q, c->dt);
            if (c->nan) break;
            if (v != v) { c->nan = 1; c->f = v; c->at = base + i; c->any = true; break; }
            better = !c->any || (c->op == NLS_R_MIN ? v < c->f : v > c->f);
            if (better) { c->f = v; c->at = base + i; }
        } else {
            int64_t v = nls_tget_i(q, c->dt);
            better = !c->any || (c->op == NLS_R_MIN ? v < c->i : v > c->i);
            if (better) { c->i = v; c->at = base + i; }
        }
        c->any = true;
    }
}
static nls_tred_ctx nls_treduce_all(nls_tensor *t, int op, long line) {
    if (NLS_LOWP(t->dtype)) {
        nls_tensor *u = nls_tup(t, line);
        nls_tred_ctx c = nls_treduce_all(u, op, line);
        nls_t_release(u);
        return c;
    }
    nls_tred_ctx c = {t->dtype, op, 0, 0, 0, 0, 0, false};
    if (op != NLS_R_SUM && t->numel == 0) nls_tfail(line, "%s of an empty tensor", op == NLS_R_MAX ? "max" : op == NLS_R_MIN ? "min" : "argmax");
    nls_titer it = {.nd = t->ndim, .nops = 1};
    for (int i = 0; i < t->ndim; i++) it.shape[i] = t->shape[i];
    nls_titer_operand(&it, 0, t);
    if (op == NLS_R_SUM) nls_titer_merge(&it);   /* argmax needs row-major positions: keep the axes as they are */
    else if (it.nd == 0) { it.nd = 1; it.shape[0] = 1; it.st[0][0] = 0; }
    int esz[3] = {nls_dtype_size[t->dtype], 0, 0};
    nls_titer_run(&it, nls_tred_row, &c, esz);
    if (c.ovf) nls_panic(line, "integer overflow in tensor sum");
    return c;
}
static double nls_t_sum_f(nls_tensor *t, long line) { NLS_TCPU(t, "sum_f", line); return nls_treduce_all(t, NLS_R_SUM, line).f; }
static int64_t nls_t_sum_i(nls_tensor *t, long line) { NLS_TCPU(t, "sum_i", line); return nls_treduce_all(t, NLS_R_SUM, line).i; }
/* max, min, argmax and mean over every element are in nls/tensor.nls. */

/* Accessors for the reductions along one axis in nls/tensor.nls (decision 0019); the rest is there. */
/* a new tensor of element type dt with t's axes but axis a, holding zeros when zero */
static inline nls_tensor *nls_tv_new_without(nls_tensor *t, int64_t a, int64_t dt, bool zero, int64_t line) {
    int64_t sh[NLS_TMAX];
    int nd = 0;
    for (int i = 0; i < t->ndim; i++) if (i != a) sh[nd++] = t->shape[i];
    return nls_t_new((int)dt, nd, sh, zero, (long)line);
}
/* element e of out = the reduction (op) of the n elements of t that start at position off from t's offset and step
   along axis a */
static inline void nls_tv_reduce_into(nls_tensor *t, nls_tensor *out, int64_t e, int64_t off, int64_t n, int64_t a,
                                      int64_t op, int64_t line) {
    nls_tred_ctx c = {t->dtype, (int)op, 0, 0, 0, 0, 0, false};
    char *p[3] = {nls_tdata(t) + off * nls_dtype_size[t->dtype], NULL, NULL};
    int64_t s[3] = {t->strides[a], 0, 0};
    nls_tred_row(&c, n, p, s, 0);
    if (c.ovf) nls_panic((long)line, "integer overflow in tensor sum");
    char *q = nls_tdata(out) + e * nls_dtype_size[out->dtype];
    if (op == NLS_R_ARGMAX) *(int64_t *)q = c.at;
    else if (t->dtype == NLS_F32) *(float *)q = (float)c.f;
    else if (t->dtype == NLS_F64) *(double *)q = c.f;
    else nls_tput_i(q, t->dtype, c.i, (long)line);
}
/* out = a op b (an NLS_OP_ code), with a and b broadcast to out */
static inline void nls_tv_combine(int64_t op, nls_tensor *out, nls_tensor *a, nls_tensor *b, int64_t line) {
    nls_tbin_into((int)op, out, a, b, (long)line);
}
/* out = x, broadcast to out */
static inline void nls_tv_copy_into(nls_tensor *out, nls_tensor *x, int64_t line) {
    nls_tun_ctx c = {NLS_U_COPY, 0, 0, 0, 0, 0};
    nls_tun_into(out, x, &c, (long)line);
}
/* t rounded into a new tensor of low precision type dt (nls_tdown, which takes t: the Neuralese keeps its own) */
static inline nls_tensor *nls_tv_down(nls_tensor *t, int64_t dt, int64_t line) {
    return nls_tdown(nls_t_retain(t), (int)dt, (long)line);
}
static inline nls_tensor *nls_tv_scalar(double v, int64_t dt) { return nls_t_scalar_f(v, (int)dt); }
static inline nls_tensor *nls_tv_binop(int64_t op, nls_tensor *a, nls_tensor *b, int64_t line) {
    return nls_t_binop((int)op, a, b, (long)line);
}
static nls_tensor *nls_t_sum_axis(nls_tensor *t, int64_t axis, bool keep, int64_t line);
static nls_tensor *nls_t_max_axis(nls_tensor *t, int64_t axis, bool keep, int64_t line);
static nls_tensor *nls_t_min_axis(nls_tensor *t, int64_t axis, bool keep, int64_t line);
static nls_tensor *nls_t_argmax_axis(nls_tensor *t, int64_t axis, bool keep, int64_t line);
static nls_tensor *nls_t_mean_axis(nls_tensor *t, int64_t axis, bool keep, int64_t line);

/* -- scans: out[..., k, ...] combines every element up to k along one axis ----------------------------------------
   The result is a new contiguous tensor. When the axis is the last one each row is one running loop; otherwise
   whole slices are combined with the elementwise kernels, which reads memory in order and vectorizes. */
#define NLS_SCAN_ROW(T, STMT)                                                                                   \
    do {                                                                                                        \
        T *q = (T *)row;                                                                                        \
        for (int64_t k = 1; k < n; k++) { T x = q[k - 1], y = q[k], r; STMT; q[k] = r; }                       \
    } while (0)
static void nls_tscan_row(char *row, int64_t n, int dt, int op, int *ovf) {
    int bad = 0;
    switch (dt * 8 + op) {
    case NLS_F32 * 8 + NLS_OP_ADD: NLS_SCAN_ROW(float, r = x + y); break;
    case NLS_F32 * 8 + NLS_OP_MUL: NLS_SCAN_ROW(float, r = x * y); break;
    case NLS_F32 * 8 + NLS_OP_MAX: NLS_SCAN_ROW(float, r = (x > y || x != x) ? x : y); break;
    case NLS_F32 * 8 + NLS_OP_MIN: NLS_SCAN_ROW(float, r = (x < y || x != x) ? x : y); break;
    case NLS_F64 * 8 + NLS_OP_ADD: NLS_SCAN_ROW(double, r = x + y); break;
    case NLS_F64 * 8 + NLS_OP_MUL: NLS_SCAN_ROW(double, r = x * y); break;
    case NLS_F64 * 8 + NLS_OP_MAX: NLS_SCAN_ROW(double, r = (x > y || x != x) ? x : y); break;
    case NLS_F64 * 8 + NLS_OP_MIN: NLS_SCAN_ROW(double, r = (x < y || x != x) ? x : y); break;
    case NLS_I32 * 8 + NLS_OP_ADD: NLS_SCAN_ROW(int32_t, { int64_t w = (int64_t)x + y; bad |= w != (int32_t)w; r = (int32_t)w; }); break;
    case NLS_I32 * 8 + NLS_OP_MUL: NLS_SCAN_ROW(int32_t, { int64_t w = (int64_t)x * y; bad |= w != (int32_t)w; r = (int32_t)w; }); break;
    case NLS_I32 * 8 + NLS_OP_MAX: NLS_SCAN_ROW(int32_t, r = x > y ? x : y); break;
    case NLS_I32 * 8 + NLS_OP_MIN: NLS_SCAN_ROW(int32_t, r = x < y ? x : y); break;
    case NLS_I64 * 8 + NLS_OP_ADD: NLS_SCAN_ROW(int64_t, bad |= __builtin_add_overflow(x, y, &r)); break;
    case NLS_I64 * 8 + NLS_OP_MUL: NLS_SCAN_ROW(int64_t, bad |= __builtin_mul_overflow(x, y, &r)); break;
    case NLS_I64 * 8 + NLS_OP_MAX: NLS_SCAN_ROW(int64_t, r = x > y ? x : y); break;
    default: NLS_SCAN_ROW(int64_t, r = x < y ? x : y); break;
    }
    *ovf |= bad;
}
/* the row of n elements at position at of t (contiguous) scanned in place with op; true when an integer overflowed */
static inline bool nls_tv_scan_row(nls_tensor *t, int64_t at, int64_t n, int64_t op) {
    int ovf = 0;
    nls_tscan_row(nls_tdata(t) + at * nls_dtype_size[t->dtype], n, t->dtype, (int)op, &ovf);
    return ovf != 0;
}
/* The scans are in nls/tensor.nls. */
static nls_tensor *nls_t_cumsum(nls_tensor *t, int64_t axis, int64_t line);
static nls_tensor *nls_t_cumprod(nls_tensor *t, int64_t axis, int64_t line);
static nls_tensor *nls_t_cummax(nls_tensor *t, int64_t axis, int64_t line);
static nls_tensor *nls_t_cummin(nls_tensor *t, int64_t axis, int64_t line);

/* -- comparing and lists --------------------------------------------------------------------------------- */
/* equal and allclose are in nls/tensor.nls; these are their accessors (decision 0019). */
static inline nls_tensor *nls_tv_contig(nls_tensor *t, int64_t line) { return nls_t_contiguous(t, (long)line); }
static inline bool nls_tv_low(nls_tensor *t) { return NLS_LOWP(t->dtype); }
static inline bool nls_tv_float(nls_tensor *t) { return NLS_ISFLOAT(t->dtype); }
static inline double nls_tv_flat_f(nls_tensor *t, int64_t i) { return nls_tget_f(nls_tdata(t) + i * nls_dtype_size[t->dtype], t->dtype); }
static inline int64_t nls_tv_flat_i(nls_tensor *t, int64_t i) { return nls_tget_i(nls_tdata(t) + i * nls_dtype_size[t->dtype], t->dtype); }
static nls_tensor *nls_tv_spread(nls_tensor *t, nls_tensor *other, int64_t line) {
    int64_t sh[NLS_TMAX];
    int nd = nls_tbroadcast(t, other, sh, "compare", (long)line);
    nls_tensor *out = nls_t_new(t->dtype, nd, sh, 0, (long)line);
    nls_tun_ctx c = {NLS_U_COPY, 0, 0, 0, 0, 0};
    nls_tun_into(out, t, &c, (long)line);
    return out;
}
static nls_list *nls_t_to_list(nls_tensor *t, long line) { NLS_TCPU(t, "to_list", line);
    if (NLS_LOWP(t->dtype)) {
        nls_tensor *u = nls_tup(t, line);
        nls_list *l = nls_t_to_list(u, line);
        nls_t_release(u);
        return l;
    }
    nls_tensor *c = nls_t_contiguous(t, line);
    int fl = NLS_ISFLOAT(t->dtype);
    nls_list *l = nls_list_new(fl ? sizeof(double) : sizeof(int64_t), NULL);
    int es = nls_dtype_size[t->dtype];
    for (int64_t i = 0; i < t->numel; i++) {
        if (fl) { double v = nls_tget_f(nls_tdata(c) + i * es, t->dtype); nls_list_push_t(l, &v, sizeof v); }
        else { int64_t v = nls_tget_i(nls_tdata(c) + i * es, t->dtype); nls_list_push_t(l, &v, sizeof v); }
    }
    nls_t_release(c);
    return l;
}

/* -- raw bytes: the elements in order, each in its own width and in little-endian byte order (NumPy's tobytes() and
   frombuffer()); packed 4-bit types have no whole byte per element, so they are refused ------------------------ */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the tensor runtime's to_bytes and from_bytes assume a little-endian machine"
#endif
static void nls_tbytes_packed(int dtype, const char *what, long line) {
    if (nls_dtype_size[dtype] == 0)
        nls_tfail(line, "%s does not take Tensor<%s>, which packs two elements in a byte; convert it with .i8() or "
                  ".f8e4m3() first", what, nls_dtype_name[dtype]);
}
static nls_bytes *nls_t_to_bytes(nls_tensor *t, long line) { NLS_TCPU(t, "to_bytes", line);
    nls_tbytes_packed(t->dtype, ".to_bytes()", line);
    nls_tensor *c = nls_t_contiguous(t, line);
    nls_bytes *b = nls_bytes_make(nls_tdata(c), (long)(c->numel * nls_dtype_size[c->dtype]));
    nls_t_release(c);
    return b;
}
static nls_tensor *nls_t_from_bytes(nls_bytes *b, nls_list *shape, int dtype, long line) {
    nls_tbytes_packed(dtype, "Tensor.from_bytes()", line);
    int64_t sh[NLS_TMAX];
    int nd = nls_tshape_arg(shape, sh, line);
    nls_tensor *t = nls_t_new(dtype, nd, sh, 0, line);
    int64_t need = t->numel * nls_dtype_size[dtype];
    if (b->len != need) {
        int64_t n = t->numel;
        nls_t_release(t);
        nls_tfail(line, "Tensor.from_bytes() needs %lld bytes for %lld elements of %s, got %ld", (long long)need,
                  (long long)n, nls_dtype_name[dtype], b->len);
    }
    if (need) memcpy(nls_tdata(t), b->data, (size_t)need);
    return t;
}

/* -- printing: Tensor<f32>[2, 3] [[1, 2, 3], [4, 5, 6]]; axes longer than 6 show their first and last 3 when the
   tensor has more than 1000 elements, like NumPy ------------------------------------------------------------- */
static nls_str *nls_str_from_f32(float x) {   /* the fewest digits that read back as the same float32 */
    if (x != x || isinf(x)) return nls_str_from_float((double)x);
    char e[40];
    for (int p = 1; p <= 9; p++) {
        snprintf(e, sizeof e, "%.*e", p - 1, (double)x);
        if (strtof(e, NULL) == x) return nls_str_from_float(strtod(e, NULL));
    }
    return nls_str_from_float((double)x);
}
/* Accessors for printing and the facts in nls/tensor.nls (decision 0019); the rest is there. */
static inline int64_t nls_tv_dtype(nls_tensor *t) { return t->dtype; }
static inline int64_t nls_tv_gpu(nls_tensor *t) { return t->dev == NLS_DEV_CPU ? -1 : t->dev_index; }
static inline nls_tensor *nls_tv_up(nls_tensor *t) { return nls_tup_any(t, 0); }
static inline nls_str *nls_tv_item_text(nls_tensor *t, int64_t at, int64_t shown) {
    int dt = t->dtype;
    const char *p = (const char *)t->st->data + at * nls_dtype_size[dt];
    if (dt == NLS_F32 && NLS_LOWP(shown)) return nls_str_from_low((int)shown, *(const float *)p);
    if (dt == NLS_F32) return nls_str_from_f32(*(const float *)p);
    if (dt == NLS_F64) return nls_str_from_float(*(const double *)p);
    return nls_str_from_int(nls_tget_i(p, dt));
}

/* -- worker threads -------------------------------------------------------------------------------------------
   A pool owned by the tensor runtime, started the first time an operation is big enough to split. NLS_TENSOR_THREADS
   sets its size (default: the number of CPUs online); the caller's thread is one of them. One split operation runs
   at a time: an operation that finds the pool busy (another thread's, or one inside a split part) runs on its
   caller's thread. Work is split into contiguous ranges of [0, total), so each part's share is fixed.
   Between operations a worker waits a few tens of microseconds by spinning before it sleeps, so a run of
   operations does not pay for waking threads each time. Every worker answers every dispatch (those without a part
   at once), so no worker can still be reading one dispatch when the next is written. */
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#define NLS_TPAUSE() __builtin_ia32_pause()
#else
#define NLS_TPAUSE() atomic_signal_fence(memory_order_seq_cst)
#endif
#define NLS_TSPIN 4000
typedef void (*nls_tjob)(void *ctx, int64_t lo, int64_t hi);
#define NLS_TPOOL_MAX 256
static struct {
    pthread_mutex_t busy, m;
    pthread_cond_t go, done;
    int n;                                   /* worker threads started; -1 before the first split operation */
    _Atomic long gen;                        /* counts dispatches: a worker answers each one it has not seen */
    _Atomic int left;                        /* workers yet to answer this dispatch */
    int parts;
    nls_tjob job;
    void *ctx;
    int64_t total;
} nls_tpool = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, -1, 0, 0, 0, 0, 0, 0};
static int64_t nls_tpart(int64_t total, int parts, int k) {   /* where part k starts */
    return total / parts * k + (k < total % parts ? k : total % parts);
}
static void *nls_tworker(void *arg) {
    int me = (int)(intptr_t)arg;
    long seen = 0;
    for (;;) {
        long g = atomic_load_explicit(&nls_tpool.gen, memory_order_acquire);
        for (int i = 0; g == seen && i < NLS_TSPIN; i++) {
            NLS_TPAUSE();
            g = atomic_load_explicit(&nls_tpool.gen, memory_order_acquire);
        }
        if (g == seen) {
            pthread_mutex_lock(&nls_tpool.m);
            while ((g = atomic_load_explicit(&nls_tpool.gen, memory_order_acquire)) == seen)
                pthread_cond_wait(&nls_tpool.go, &nls_tpool.m);
            pthread_mutex_unlock(&nls_tpool.m);
        }
        seen = g;
        if (me < nls_tpool.parts) {
            int parts = nls_tpool.parts;
            nls_tpool.job(nls_tpool.ctx, nls_tpart(nls_tpool.total, parts, me), nls_tpart(nls_tpool.total, parts, me + 1));
        }
        if (atomic_fetch_sub_explicit(&nls_tpool.left, 1, memory_order_acq_rel) == 1) {
            pthread_mutex_lock(&nls_tpool.m);
            pthread_cond_signal(&nls_tpool.done);
            pthread_mutex_unlock(&nls_tpool.m);
        }
    }
    return NULL;
}
static int nls_tpool_want(void) {
    const char *e = getenv("NLS_TENSOR_THREADS");
    long n = e && *e ? strtol(e, NULL, 10) : sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : n > NLS_TPOOL_MAX ? NLS_TPOOL_MAX : (int)n;
}
/* job over [0, total), in up to total / grain parts */
static void nls_tparallel(int64_t total, int64_t grain, nls_tjob job, void *ctx) {
    int64_t most = grain > 1 ? total / grain : total;
    if (most < 2 || pthread_mutex_trylock(&nls_tpool.busy) != 0) {
        if (total > 0) job(ctx, 0, total);
        return;
    }
    if (nls_tpool.n < 0) {                   /* first use: start the workers (only the holder of busy gets here) */
        int want = nls_tpool_want() - 1, started = 0;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        for (int i = 1; i <= want; i++) {
            pthread_t th;
            if (pthread_create(&th, &at, nls_tworker, (void *)(intptr_t)i) != 0) break;
            started++;
        }
        pthread_attr_destroy(&at);
        nls_tpool.n = started;
    }
    int parts = nls_tpool.n + 1;
    if (parts > most) parts = (int)most;
    if (parts < 2) {
        pthread_mutex_unlock(&nls_tpool.busy);
        job(ctx, 0, total);
        return;
    }
    nls_tpool.job = job; nls_tpool.ctx = ctx; nls_tpool.total = total; nls_tpool.parts = parts;
    atomic_store_explicit(&nls_tpool.left, nls_tpool.n, memory_order_relaxed);
    pthread_mutex_lock(&nls_tpool.m);
    atomic_fetch_add_explicit(&nls_tpool.gen, 1, memory_order_release);
    pthread_cond_broadcast(&nls_tpool.go);
    pthread_mutex_unlock(&nls_tpool.m);
    job(ctx, 0, nls_tpart(total, parts, 1));
    for (int i = 0; atomic_load_explicit(&nls_tpool.left, memory_order_acquire) > 0 && i < NLS_TSPIN; i++) NLS_TPAUSE();
    if (atomic_load_explicit(&nls_tpool.left, memory_order_acquire) > 0) {
        pthread_mutex_lock(&nls_tpool.m);
        while (atomic_load_explicit(&nls_tpool.left, memory_order_acquire) > 0) pthread_cond_wait(&nls_tpool.done, &nls_tpool.m);
        pthread_mutex_unlock(&nls_tpool.m);
    }
    pthread_mutex_unlock(&nls_tpool.busy);
}

/* -- matrix products ------------------------------------------------------------------------------------------
   C = A @ B for f32 and f64: both operands are packed per KC slice of K (A in MR-tall strips, B in NR-wide strips,
   zero padded, read through any strides so views need no copy), and an MR x NR block of C stays in registers across
   the k loop. Kernels for AVX-512 and for AVX2 with FMA are compiled into every x86-64 program and picked at run
   time from the CPU; elsewhere, and on older x86-64, a kernel written with the compiler's vector extensions runs.
   Low precision floats are widened to f32 and the result rounded once; integers accumulate in 64 bits, checked. */
#define NLS_KC(esz) ((esz) == 8 ? 192 : 384)   /* the K slice: a strip of A (MR x KC) stays in L1 */
#define NLS_UNROLL _Pragma("GCC unroll 16")   /* keep each accumulator in a register */
typedef void (*nls_skern)(long kc, const float *ap, const float *bp, float *c, long ldc, long mr, long nr, int first);
typedef void (*nls_dkern)(long kc, const double *ap, const double *bp, double *c, long ldc, long mr, long nr, int first);

/* the edge of C: a tile computed whole, then the part inside C stored or added */
#define NLS_TILE_OUT(T, tile, MR, NR) \
    for (long r = 0; r < mr; r++) for (long j = 0; j < nr; j++) c[r * ldc + j] = first ? tile[r][j] : c[r * ldc + j] + tile[r][j]

/* portable kernels: GCC and Clang vector extensions (SSE2, NEON, ...) */
typedef float nls_v4f __attribute__((vector_size(16)));
typedef double nls_v2d __attribute__((vector_size(16)));
#define NLS_VMR 6
#define NLS_VNRF 8
#define NLS_VNRD 4
static void nls_skern_vec(long kc, const float *ap, const float *bp, float *c, long ldc, long mr, long nr, int first) {
    nls_v4f acc[NLS_VMR][2];
    memset(acc, 0, sizeof acc);
    for (long k = 0; k < kc; k++) {
        nls_v4f b0, b1;
        memcpy(&b0, bp + k * NLS_VNRF, 16); memcpy(&b1, bp + k * NLS_VNRF + 4, 16);
        NLS_UNROLL
        for (int r = 0; r < NLS_VMR; r++) {
            float a = ap[k * NLS_VMR + r];
            acc[r][0] += a * b0; acc[r][1] += a * b1;
        }
    }
    float tile[NLS_VMR][NLS_VNRF];
    memcpy(tile, acc, sizeof tile);
    NLS_TILE_OUT(float, tile, NLS_VMR, NLS_VNRF);
}
static void nls_dkern_vec(long kc, const double *ap, const double *bp, double *c, long ldc, long mr, long nr, int first) {
    nls_v2d acc[NLS_VMR][2];
    memset(acc, 0, sizeof acc);
    for (long k = 0; k < kc; k++) {
        nls_v2d b0, b1;
        memcpy(&b0, bp + k * NLS_VNRD, 16); memcpy(&b1, bp + k * NLS_VNRD + 2, 16);
        NLS_UNROLL
        for (int r = 0; r < NLS_VMR; r++) {
            double a = ap[k * NLS_VMR + r];
            acc[r][0] += a * b0; acc[r][1] += a * b1;
        }
    }
    double tile[NLS_VMR][NLS_VNRD];
    memcpy(tile, acc, sizeof tile);
    NLS_TILE_OUT(double, tile, NLS_VMR, NLS_VNRD);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(NLS_NO_SIMD)
#include <immintrin.h>
#define NLS_X86 1
/* AVX2 + FMA: 6 rows x 16 floats (12 accumulators), 6 rows x 8 doubles */
__attribute__((target("avx2,fma")))
static void nls_skern_avx2(long kc, const float *ap, const float *bp, float *c, long ldc, long mr, long nr, int first) {
    __m256 acc[6][2];
    NLS_UNROLL
    for (int r = 0; r < 6; r++) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
    for (long k = 0; k < kc; k++) {
        __m256 b0 = _mm256_load_ps(bp + k * 16), b1 = _mm256_load_ps(bp + k * 16 + 8);
        NLS_UNROLL
        for (int r = 0; r < 6; r++) {
            __m256 a = _mm256_broadcast_ss(ap + k * 6 + r);
            acc[r][0] = _mm256_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    if (mr == 6 && nr == 16) {
        NLS_UNROLL
        for (int r = 0; r < 6; r++) {
            float *cr = c + r * ldc;
            if (first) { _mm256_storeu_ps(cr, acc[r][0]); _mm256_storeu_ps(cr + 8, acc[r][1]); }
            else { _mm256_storeu_ps(cr, _mm256_add_ps(_mm256_loadu_ps(cr), acc[r][0]));
                   _mm256_storeu_ps(cr + 8, _mm256_add_ps(_mm256_loadu_ps(cr + 8), acc[r][1])); }
        }
        return;
    }
    float tile[6][16] __attribute__((aligned(32)));
    NLS_UNROLL
    for (int r = 0; r < 6; r++) { _mm256_store_ps(tile[r], acc[r][0]); _mm256_store_ps(tile[r] + 8, acc[r][1]); }
    NLS_TILE_OUT(float, tile, 6, 16);
}
__attribute__((target("avx2,fma")))
static void nls_dkern_avx2(long kc, const double *ap, const double *bp, double *c, long ldc, long mr, long nr, int first) {
    __m256d acc[6][2];
    NLS_UNROLL
    for (int r = 0; r < 6; r++) acc[r][0] = acc[r][1] = _mm256_setzero_pd();
    for (long k = 0; k < kc; k++) {
        __m256d b0 = _mm256_load_pd(bp + k * 8), b1 = _mm256_load_pd(bp + k * 8 + 4);
        NLS_UNROLL
        for (int r = 0; r < 6; r++) {
            __m256d a = _mm256_broadcast_sd(ap + k * 6 + r);
            acc[r][0] = _mm256_fmadd_pd(a, b0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_pd(a, b1, acc[r][1]);
        }
    }
    double tile[6][8] __attribute__((aligned(32)));
    NLS_UNROLL
    for (int r = 0; r < 6; r++) { _mm256_store_pd(tile[r], acc[r][0]); _mm256_store_pd(tile[r] + 4, acc[r][1]); }
    if (mr == 6 && nr == 8 && first) {
        NLS_UNROLL
        for (int r = 0; r < 6; r++) memcpy(c + r * ldc, tile[r], sizeof tile[r]);
        return;
    }
    NLS_TILE_OUT(double, tile, 6, 8);
}
/* AVX-512: 14 rows x 32 floats (28 accumulators), 14 rows x 16 doubles */
__attribute__((target("avx512f")))
static void nls_skern_avx512(long kc, const float *ap, const float *bp, float *c, long ldc, long mr, long nr, int first) {
    __m512 acc[14][2];
    NLS_UNROLL
    for (int r = 0; r < 14; r++) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
    for (long k = 0; k < kc; k++) {
        __m512 b0 = _mm512_load_ps(bp + k * 32), b1 = _mm512_load_ps(bp + k * 32 + 16);
        NLS_UNROLL
        for (int r = 0; r < 14; r++) {
            __m512 a = _mm512_set1_ps(ap[k * 14 + r]);
            acc[r][0] = _mm512_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    if (mr == 14 && nr == 32) {
        NLS_UNROLL
        for (int r = 0; r < 14; r++) {
            float *cr = c + r * ldc;
            if (first) { _mm512_storeu_ps(cr, acc[r][0]); _mm512_storeu_ps(cr + 16, acc[r][1]); }
            else { _mm512_storeu_ps(cr, _mm512_add_ps(_mm512_loadu_ps(cr), acc[r][0]));
                   _mm512_storeu_ps(cr + 16, _mm512_add_ps(_mm512_loadu_ps(cr + 16), acc[r][1])); }
        }
        return;
    }
    float tile[14][32] __attribute__((aligned(64)));
    NLS_UNROLL
    for (int r = 0; r < 14; r++) { _mm512_store_ps(tile[r], acc[r][0]); _mm512_store_ps(tile[r] + 16, acc[r][1]); }
    NLS_TILE_OUT(float, tile, 14, 32);
}
__attribute__((target("avx512f")))
static void nls_dkern_avx512(long kc, const double *ap, const double *bp, double *c, long ldc, long mr, long nr, int first) {
    __m512d acc[14][2];
    NLS_UNROLL
    for (int r = 0; r < 14; r++) acc[r][0] = acc[r][1] = _mm512_setzero_pd();
    for (long k = 0; k < kc; k++) {
        __m512d b0 = _mm512_load_pd(bp + k * 16), b1 = _mm512_load_pd(bp + k * 16 + 8);
        NLS_UNROLL
        for (int r = 0; r < 14; r++) {
            __m512d a = _mm512_set1_pd(ap[k * 14 + r]);
            acc[r][0] = _mm512_fmadd_pd(a, b0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_pd(a, b1, acc[r][1]);
        }
    }
    if (mr == 14 && nr == 16) {
        NLS_UNROLL
        for (int r = 0; r < 14; r++) {
            double *cr = c + r * ldc;
            if (first) { _mm512_storeu_pd(cr, acc[r][0]); _mm512_storeu_pd(cr + 8, acc[r][1]); }
            else { _mm512_storeu_pd(cr, _mm512_add_pd(_mm512_loadu_pd(cr), acc[r][0]));
                   _mm512_storeu_pd(cr + 8, _mm512_add_pd(_mm512_loadu_pd(cr + 8), acc[r][1])); }
        }
        return;
    }
    double tile[14][16] __attribute__((aligned(64)));
    NLS_UNROLL
    for (int r = 0; r < 14; r++) { _mm512_store_pd(tile[r], acc[r][0]); _mm512_store_pd(tile[r] + 8, acc[r][1]); }
    NLS_TILE_OUT(double, tile, 14, 16);
}
#endif

/* the kernels this CPU runs, chosen once */
static struct { int mr, nr; nls_skern f; } nls_sk;
static struct { int mr, nr; nls_dkern f; } nls_dk;
static const char *nls_tsimd = "portable";
static pthread_once_t nls_tk_once = PTHREAD_ONCE_INIT;
static void nls_tk_pick(void) {
    nls_sk.mr = NLS_VMR; nls_sk.nr = NLS_VNRF; nls_sk.f = nls_skern_vec;
    nls_dk.mr = NLS_VMR; nls_dk.nr = NLS_VNRD; nls_dk.f = nls_dkern_vec;
    const char *want = getenv("NLS_TENSOR_SIMD");    /* "portable" or "avx2" picks a lower level, for testing */
#ifdef NLS_X86
    __builtin_cpu_init();
    int portable = want && !strcmp(want, "portable");
    if (!portable && __builtin_cpu_supports("avx512f") && !(want && !strcmp(want, "avx2"))) {
        nls_sk.mr = 14; nls_sk.nr = 32; nls_sk.f = nls_skern_avx512;
        nls_dk.mr = 14; nls_dk.nr = 16; nls_dk.f = nls_dkern_avx512;
        nls_tsimd = "avx512";
    } else if (!portable && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        nls_sk.mr = 6; nls_sk.nr = 16; nls_sk.f = nls_skern_avx2;
        nls_dk.mr = 6; nls_dk.nr = 8; nls_dk.f = nls_dkern_avx2;
        nls_tsimd = "avx2";
    }
#else
    (void)want;
#endif
}

/* one product, C[M, N] (row stride ldc) = A[M, K] (strides sa0, sa1) @ B[K, N] (strides sb0, sb1), in elements */
typedef struct {
    long M, N, K;
    const char *A, *B;
    char *C;
    int64_t sa0, sa1, sb0, sb1, ldc;
    int esz, mr, nr;
    void *kern;
    char *apk, *bpk;                         /* packed A (one block of strips) and packed B (one KC slice) */
    long k0, kc, q0, nq, np;                 /* the slice of K, the strips of A in this block, the strips of B */
    long ks;                                 /* the longest slice: a packed strip's length */
} nls_tgemm;
static void *nls_talign(size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
    if (!p) { fflush(stdout); fprintf(stderr, "out of memory\n"); exit(102); }
    return p;
}
/* packing buffers kept by each thread between products (slot 0: packed B, 1: packed A), so
   small and repeated products do not allocate and touch new pages each time; a buffer over 16 MB is not kept */
#define NLS_TBUF_KEEP ((size_t)16 << 20)
typedef struct { char *p; size_t n; int busy; } nls_tbufslot;
static _Thread_local nls_tbufslot nls_tbufs[2];
/* a thread's kept buffers are freed when it ends */
static pthread_key_t nls_tbuf_key;
static pthread_once_t nls_tbuf_once = PTHREAD_ONCE_INIT;
static void nls_tbuf_free(void *v) {
    nls_tbufslot *b = (nls_tbufslot *)v;
    for (int i = 0; i < 2; i++) { free(b[i].p); b[i].p = NULL; b[i].n = 0; }
}
static void nls_tbuf_init(void) { pthread_key_create(&nls_tbuf_key, nls_tbuf_free); }
static char *nls_tbuf(int slot, size_t bytes) {
    if (bytes > NLS_TBUF_KEEP || nls_tbufs[slot].busy) return (char *)nls_talign(bytes);
    if (nls_tbufs[slot].n < bytes) {
        if (!nls_tbufs[0].p && !nls_tbufs[1].p) {
            pthread_once(&nls_tbuf_once, nls_tbuf_init);
            pthread_setspecific(nls_tbuf_key, nls_tbufs);
        }
        free(nls_tbufs[slot].p);
        nls_tbufs[slot].p = (char *)nls_talign(bytes);
        nls_tbufs[slot].n = bytes;
    }
    nls_tbufs[slot].busy = 1;
    return nls_tbufs[slot].p;
}
static void nls_tbuf_done(int slot, char *p) {
    if (p == nls_tbufs[slot].p) nls_tbufs[slot].busy = 0;
    else free(p);
}
#define NLS_PACK_B(T)                                                                                            \
    static void nls_tpackb_##T(void *cx, int64_t lo, int64_t hi) {                                           \
        nls_tgemm *g = (nls_tgemm *)cx;                                                                          \
        const T *B = (const T *)g->B; T *bp = (T *)g->bpk;                                                       \
        for (int64_t p = lo; p < hi; p++) {                                                                      \
            T *o = bp + p * g->ks * g->nr;                                                                      \
            long j0 = p * g->nr, w = g->N - j0 < g->nr ? g->N - j0 : g->nr;                                       \
            for (long k = 0; k < g->kc; k++, o += g->nr) {                                                       \
                const T *src = B + (g->k0 + k) * g->sb0 + j0 * g->sb1;                                           \
                if (g->sb1 == 1) memcpy(o, src, sizeof(T) * w);                                                  \
                else for (long j = 0; j < w; j++) o[j] = src[j * g->sb1];                                        \
                for (long j = w; j < g->nr; j++) o[j] = 0;                                                       \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    static void nls_tpacka_##T(void *cx, int64_t lo, int64_t hi) {                                           \
        nls_tgemm *g = (nls_tgemm *)cx;                                                                          \
        const T *A = (const T *)g->A; T *ap = (T *)g->apk;                                                       \
        for (int64_t q = lo; q < hi; q++) {                                                                      \
            T *o = ap + q * g->ks * g->mr;                                                                      \
            long i0 = (g->q0 + q) * g->mr, h = g->M - i0 < g->mr ? g->M - i0 : g->mr;                             \
            if (h == 14 && g->mr == 14 && g->sa1 == 1) {   /* a whole strip of rows: read 14 rows, write in order */ \
                const T *src = A + i0 * g->sa0 + g->k0;                                                          \
                int64_t s0 = g->sa0;                                                                             \
                for (long k = 0; k < g->kc; k++, o += 14) {                                                     \
                    const T *x = src + k;                                                                        \
                    o[0] = x[0]; o[1] = x[s0]; o[2] = x[2 * s0]; o[3] = x[3 * s0]; o[4] = x[4 * s0];             \
                    o[5] = x[5 * s0]; o[6] = x[6 * s0]; o[7] = x[7 * s0]; o[8] = x[8 * s0]; o[9] = x[9 * s0];    \
                    o[10] = x[10 * s0]; o[11] = x[11 * s0]; o[12] = x[12 * s0]; o[13] = x[13 * s0];              \
                }                                                                                                \
                continue;                                                                                        \
            }                                                                                                    \
            for (long r = 0; r < g->mr; r++) {                                                                   \
                if (r >= h) { for (long k = 0; k < g->kc; k++) o[k * g->mr + r] = 0; continue; }                 \
                const T *src = A + (i0 + r) * g->sa0 + g->k0 * g->sa1;                                           \
                if (g->sa1 == 1) for (long k = 0; k < g->kc; k++) o[k * g->mr + r] = src[k];                    \
                else for (long k = 0; k < g->kc; k++) o[k * g->mr + r] = src[k * g->sa1];                       \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    static void nls_ttiles_##T(void *cx, int64_t lo, int64_t hi) {                                           \
        nls_tgemm *g = (nls_tgemm *)cx;                                                                          \
        void (*kern)(long, const T *, const T *, T *, long, long, long, int) =                                   \
            (void (*)(long, const T *, const T *, T *, long, long, long, int))g->kern;                           \
        for (int64_t t = lo; t < hi; t++) {                                                                      \
            long q = t / g->np, p = t % g->np, i0 = (g->q0 + q) * g->mr, j0 = p * g->nr;                          \
            long mr = g->M - i0 < g->mr ? g->M - i0 : g->mr, nr = g->N - j0 < g->nr ? g->N - j0 : g->nr;          \
            kern(g->kc, (const T *)g->apk + q * g->ks * g->mr, (const T *)g->bpk + p * g->ks * g->nr,          \
                 (T *)g->C + i0 * g->ldc + j0, g->ldc, mr, nr, g->k0 == 0);                                      \
        }                                                                                                        \
    }
NLS_PACK_B(float)
NLS_PACK_B(double)

/* -- matrix-vector products --------------------------------------------------------------------------------------
   When M or N is 1 every element of the matrix is used once, so the product is limited by memory and packing would
   only add a copy. Two forms over contiguous rows of the matrix, split across the pool: dots (out[i] = X[i, :] . v,
   in 2 x lanes partial sums) and axpys (out[:] += v[k] * X[k, :] for k in order, the order the packed kernels add
   in). X is a, b or a transpose of either, whichever has contiguous rows; other strides take the packed path. */
typedef struct {
    const char *X, *v;
    char *out;
    int64_t xs, vs, os;                      /* X's row stride, v's and out's strides, in elements */
    long K;                                  /* dots: the length of a row; axpys: the number of rows of X */
    long n;                                  /* the length of out */
} nls_tgv;
#define NLS_GV_FNS(NAME, T, V, L, LOAD, STORE, ZERO, MADD, SMADD, ATTR)                                       \
    ATTR static T nls_thsum_##NAME(V x) {                                                                    \
        T t[L], s = 0;                                                                                           \
        STORE(t, x);                                                                                             \
        for (int l = 0; l < L; l++) s += t[l];                                                                   \
        return s;                                                                                                \
    }                                                                                                            \
    ATTR static void nls_tdots_##NAME(void *cx, int64_t lo, int64_t hi) {                                    \
        nls_tgv *g = (nls_tgv *)cx;                                                                              \
        const T *v = (const T *)g->v;                                                                            \
        long K = g->K, K2 = K / (2 * L) * (2 * L);                                                               \
        int64_t i = lo;                                                                                          \
        for (; i + 4 <= hi; i += 4) {                                                                            \
            const T *x[4];                                                                                       \
            V a[4][2];                                                                                           \
            for (int r = 0; r < 4; r++) { x[r] = (const T *)g->X + (i + r) * g->xs; a[r][0] = a[r][1] = ZERO; } \
            for (long k = 0; k < K2; k += 2 * L) {                                                               \
                V w0 = LOAD(v + k), w1 = LOAD(v + k + L);                                                        \
                for (int r = 0; r < 4; r++) {                                                                    \
                    a[r][0] = MADD(LOAD(x[r] + k), w0, a[r][0]);                                                 \
                    a[r][1] = MADD(LOAD(x[r] + k + L), w1, a[r][1]);                                             \
                }                                                                                                \
            }                                                                                                    \
            for (int r = 0; r < 4; r++) {                                                                        \
                T s = nls_thsum_##NAME(a[r][0]) + nls_thsum_##NAME(a[r][1]);                                     \
                for (long k = K2; k < K; k++) s = SMADD(x[r][k], v[k], s);                                       \
                ((T *)g->out)[(i + r) * g->os] = s;                                                              \
            }                                                                                                    \
        }                                                                                                        \
        for (; i < hi; i++) {                                                                                    \
            const T *x = (const T *)g->X + i * g->xs;                                                            \
            V a0 = ZERO, a1 = ZERO;                                                                              \
            for (long k = 0; k < K2; k += 2 * L) {                                                               \
                a0 = MADD(LOAD(x + k), LOAD(v + k), a0);                                                         \
                a1 = MADD(LOAD(x + k + L), LOAD(v + k + L), a1);                                                 \
            }                                                                                                    \
            T s = nls_thsum_##NAME(a0) + nls_thsum_##NAME(a1);                                                   \
            for (long k = K2; k < K; k++) s = SMADD(x[k], v[k], s);                                              \
            ((T *)g->out)[i * g->os] = s;                                                                        \
        }                                                                                                        \
    }                                                                                                            \
    /* columns [64 lo, 64 hi) of out (contiguous; the last group may be short), in blocks that stay in L1 */      \
    ATTR static void nls_taxpys_##NAME(void *cx, int64_t lo, int64_t hi) {                                   \
        nls_tgv *g = (nls_tgv *)cx;                                                                              \
        const T *v = (const T *)g->v;                                                                            \
        lo *= 64; hi = hi * 64 < g->n ? hi * 64 : g->n;                                                          \
        for (int64_t j0 = lo; j0 < hi; j0 += 1024) {                                                             \
            long w = hi - j0 < 1024 ? hi - j0 : 1024, w1 = w / L * L;                                            \
            T *c = (T *)g->out + j0;                                                                             \
            const T *X = (const T *)g->X + j0;                                                                   \
            for (long j = 0; j < w; j++) c[j] = 0;                                                               \
            long k = 0;                                                                                          \
            for (; k + 4 <= g->K; k += 4) {                                                                      \
                const T *x0 = X + k * g->xs, *x1 = x0 + g->xs, *x2 = x1 + g->xs, *x3 = x2 + g->xs;               \
                T s0 = v[k * g->vs], s1 = v[(k + 1) * g->vs], s2 = v[(k + 2) * g->vs], s3 = v[(k + 3) * g->vs];  \
                V b0 = ZERO + s0, b1 = ZERO + s1, b2 = ZERO + s2, b3 = ZERO + s3;                                \
                long j = 0;                                                                                      \
                for (; j < w1; j += L) {                                                                         \
                    V y = LOAD(c + j);                                                                           \
                    y = MADD(b0, LOAD(x0 + j), y);                                                               \
                    y = MADD(b1, LOAD(x1 + j), y);                                                               \
                    y = MADD(b2, LOAD(x2 + j), y);                                                               \
                    y = MADD(b3, LOAD(x3 + j), y);                                                               \
                    STORE(c + j, y);                                                                             \
                }                                                                                                \
                for (; j < w; j++)                                                                               \
                    c[j] = SMADD(s3, x3[j], SMADD(s2, x2[j], SMADD(s1, x1[j], SMADD(s0, x0[j], c[j]))));         \
            }                                                                                                    \
            for (; k < g->K; k++) {                                                                              \
                const T *x0 = X + k * g->xs;                                                                     \
                T s0 = v[k * g->vs];                                                                             \
                for (long j = 0; j < w; j++) c[j] = SMADD(s0, x0[j], c[j]);                                      \
            }                                                                                                    \
        }                                                                                                        \
    }
typedef float nls_v4fu __attribute__((vector_size(16), aligned(4)));
typedef double nls_v2du __attribute__((vector_size(16), aligned(8)));
#define NLS_GV_LOADF(p) (*(const nls_v4fu *)(p))
#define NLS_GV_LOADD(p) (*(const nls_v2du *)(p))
#define NLS_GV_STOREF(p, x) (*(nls_v4fu *)(p) = (x))
#define NLS_GV_STORED(p, x) (*(nls_v2du *)(p) = (x))
#define NLS_GV_MADD(a, b, c) ((c) + (a) * (b))
NLS_GV_FNS(float, float, nls_v4fu, 4, NLS_GV_LOADF, NLS_GV_STOREF, (nls_v4fu){0}, NLS_GV_MADD, NLS_GV_MADD, )
NLS_GV_FNS(double, double, nls_v2du, 2, NLS_GV_LOADD, NLS_GV_STORED, (nls_v2du){0}, NLS_GV_MADD, NLS_GV_MADD, )
#ifdef NLS_X86
/* AVX2 with FMA, and AVX-512: each product added with one rounding, as the packed kernels do */
typedef float nls_v8fu __attribute__((vector_size(32), aligned(4)));
typedef double nls_v4du __attribute__((vector_size(32), aligned(8)));
#define NLS_GV_LOADF8(p) (*(const nls_v8fu *)(p))
#define NLS_GV_LOADD4(p) (*(const nls_v4du *)(p))
#define NLS_GV_STOREF8(p, x) (*(nls_v8fu *)(p) = (x))
#define NLS_GV_STORED4(p, x) (*(nls_v4du *)(p) = (x))
#define NLS_GV_FMAF8(a, b, c) ((nls_v8fu)_mm256_fmadd_ps((__m256)(a), (__m256)(b), (__m256)(c)))
#define NLS_GV_FMAD4(a, b, c) ((nls_v4du)_mm256_fmadd_pd((__m256d)(a), (__m256d)(b), (__m256d)(c)))
NLS_GV_FNS(float_avx2, float, nls_v8fu, 8, NLS_GV_LOADF8, NLS_GV_STOREF8, (nls_v8fu){0}, NLS_GV_FMAF8, __builtin_fmaf,
           __attribute__((target("avx2,fma"))))
NLS_GV_FNS(double_avx2, double, nls_v4du, 4, NLS_GV_LOADD4, NLS_GV_STORED4, (nls_v4du){0}, NLS_GV_FMAD4, __builtin_fma,
           __attribute__((target("avx2,fma"))))
typedef float nls_v16fu __attribute__((vector_size(64), aligned(4)));
typedef double nls_v8du __attribute__((vector_size(64), aligned(8)));
#define NLS_GV_LOADF16(p) (*(const nls_v16fu *)(p))
#define NLS_GV_LOADD8(p) (*(const nls_v8du *)(p))
#define NLS_GV_STOREF16(p, x) (*(nls_v16fu *)(p) = (x))
#define NLS_GV_STORED8(p, x) (*(nls_v8du *)(p) = (x))
#define NLS_GV_FMAF16(a, b, c) ((nls_v16fu)_mm512_fmadd_ps((__m512)(a), (__m512)(b), (__m512)(c)))
#define NLS_GV_FMAD8(a, b, c) ((nls_v8du)_mm512_fmadd_pd((__m512d)(a), (__m512d)(b), (__m512d)(c)))
NLS_GV_FNS(float_avx512, float, nls_v16fu, 16, NLS_GV_LOADF16, NLS_GV_STOREF16, (nls_v16fu){0}, NLS_GV_FMAF16, __builtin_fmaf,
           __attribute__((target("avx512f,fma"))))
NLS_GV_FNS(double_avx512, double, nls_v8du, 8, NLS_GV_LOADD8, NLS_GV_STORED8, (nls_v8du){0}, NLS_GV_FMAD8, __builtin_fma,
           __attribute__((target("avx512f,fma"))))
#endif
/* g's product by dots or axpys when M or N is 1 and the strides allow it; 0 when they do not */
static int nls_tgemv(nls_tgemm *g, int par) {
    long M = g->M, N = g->N, K = g->K;
    if ((M != 1 && N != 1) || K == 0) return 0;
    int f32 = g->esz == 4;
    nls_tgv v = {0};
    int dots;
    long rows;
    if (M == 1 && N == 1) { dots = 1; rows = 1; }
    else if (M == 1) {                       /* c[j] = a . B[:, j] */
        rows = N;
        if (g->sb1 == 1) { dots = 0; v.X = g->B; v.xs = g->sb0; v.v = g->A; v.vs = g->sa1; }
        else if (g->sb0 == 1) { dots = 1; v.X = g->B; v.xs = g->sb1; v.v = g->A; v.vs = g->sa1; }
        else return 0;
    } else {                                 /* c[i] = A[i, :] . b */
        rows = M;
        if (g->sa1 == 1) { dots = 1; v.X = g->A; v.xs = g->sa0; v.v = g->B; v.vs = g->sb0; }
        else if (g->sa0 == 1) { dots = 0; v.X = g->A; v.xs = g->sa1; v.v = g->B; v.vs = g->sb0; }
        else return 0;
    }
    if (M == 1 && N == 1) {
        if (g->sa1 == 1) { v.X = g->A; v.v = g->B; v.vs = g->sb0; }
        else if (g->sb0 == 1) { v.X = g->B; v.v = g->A; v.vs = g->sa1; }
        else return 0;
    }
    v.out = g->C;
    v.os = M == 1 ? 1 : g->ldc;
    v.K = K;
    char *copy = NULL;
    if (dots && v.vs != 1) {                 /* the vector made contiguous */
        copy = (char *)nls_talign((size_t)K * g->esz);
        for (long k = 0; k < K; k++) memcpy(copy + k * g->esz, v.v + k * v.vs * g->esz, (size_t)g->esz);
        v.v = copy; v.vs = 1;
    }
    nls_tjob job;
#ifdef NLS_X86
    if (!strcmp(nls_tsimd, "avx512"))
        job = dots ? (f32 ? nls_tdots_float_avx512 : nls_tdots_double_avx512) : (f32 ? nls_taxpys_float_avx512 : nls_taxpys_double_avx512);
    else if (strcmp(nls_tsimd, "portable") != 0)
        job = dots ? (f32 ? nls_tdots_float_avx2 : nls_tdots_double_avx2) : (f32 ? nls_taxpys_float_avx2 : nls_taxpys_double_avx2);
    else
#endif
        job = dots ? (f32 ? nls_tdots_float : nls_tdots_double) : (f32 ? nls_taxpys_float : nls_taxpys_double);
    /* parts of at least about 64K multiply-adds; axpys in whole groups of 64 columns, so only the last part has a
       short tail */
    int64_t grain = 65536 / K + 1, units = rows;
    v.n = rows;
    if (!dots) { grain = (grain + 63) / 64; units = (rows + 63) / 64; }
    if (par) nls_tparallel(units, grain, job, &v);
    else job(&v, 0, units);
    free(copy);
    return 1;
}

#define NLS_GEMM_SPLIT (INT64_C(1) << 21)    /* products with at least this many multiply-adds use the pool */
/* one product by the calling thread. For each slice of K: A is packed once per block of rows (up to about 4 MB, so a
   strip read again comes from a near cache), then B a block of columns at a time (about 1 MB, which stays in this
   core's L2 cache) while every strip of A in the block runs across it, so each strip of A sits in L1 */
#define NLS_TABLOCK ((size_t)4 << 20)
static void nls_tgemm_one(nls_tgemm *g) {
    int f32 = g->esz == 4;
    nls_tjob packb = f32 ? nls_tpackb_float : nls_tpackb_double, packa = f32 ? nls_tpacka_float : nls_tpacka_double;
    nls_tjob tiles = f32 ? nls_ttiles_float : nls_ttiles_double;
    long M = g->M, N = g->N, K = g->K, KC = NLS_KC(g->esz);
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (long i = 0; i < M; i++) memset(g->C + i * g->ldc * g->esz, 0, (size_t)N * g->esz);
        return;
    }
    long mp = (M + g->mr - 1) / g->mr, np = (N + g->nr - 1) / g->nr;
    long nc = (long)((1L << 20) / (KC * g->esz) / g->nr), block = (long)(NLS_TABLOCK / ((size_t)g->mr * KC * g->esz));
    if (nc < 1) nc = 1;
    if (nc > np) nc = np;
    if (block < 1) block = 1;
    if (block > mp) block = mp;
    g->ks = K < KC ? K : KC;
    g->bpk = (char *)nls_tbuf(0, (size_t)nc * g->nr * g->ks * g->esz);
    g->apk = (char *)nls_tbuf(1, (size_t)block * g->mr * g->ks * g->esz);
    for (long k0 = 0; k0 < K; k0 += KC) {
        g->k0 = k0; g->kc = K - k0 < KC ? K - k0 : KC;
        for (long q0 = 0; q0 < mp; q0 += block) {
            g->q0 = q0; g->nq = mp - q0 < block ? mp - q0 : block;
            packa(g, 0, g->nq);
            for (long p0 = 0; p0 < np; p0 += nc) {
                nls_tgemm h = *g;
                h.np = np - p0 < nc ? np - p0 : nc;
                h.N = N - p0 * g->nr < h.np * g->nr ? N - p0 * g->nr : h.np * g->nr;
                h.B += p0 * g->nr * g->sb1 * g->esz;
                h.C += p0 * g->nr * g->esz;
                packb(&h, 0, h.np);
                tiles(&h, 0, h.nq * h.np);
            }
        }
    }
    nls_tbuf_done(1, g->apk);
    nls_tbuf_done(0, g->bpk);
}
/* a split product: C cut into pr x pc blocks of whole tiles, each computed by one part alone, with its own packing */
typedef struct { const nls_tgemm *g; long pc, rs, cs; } nls_tsplit;
static void nls_tsplit_part(void *cx, int64_t lo, int64_t hi) {
    const nls_tsplit *s = (const nls_tsplit *)cx;
    const nls_tgemm *g = s->g;
    for (int64_t t = lo; t < hi; t++) {
        long i0 = t / s->pc * s->rs * g->mr, j0 = t % s->pc * s->cs * g->nr;
        if (i0 >= g->M || j0 >= g->N) continue;
        nls_tgemm h = *g;
        h.M = g->M - i0 < s->rs * g->mr ? g->M - i0 : s->rs * g->mr;
        h.N = g->N - j0 < s->cs * g->nr ? g->N - j0 : s->cs * g->nr;
        h.A += i0 * g->sa0 * g->esz;
        h.B += j0 * g->sb1 * g->esz;
        h.C += (i0 * g->ldc + j0) * g->esz;
        nls_tgemm_one(&h);
    }
}
/* the pool's threads each take one block of C: the split chosen so the busiest part does the least, counting its
   multiply-adds and its packing (a packed element costed as NLS_TPACKCOST multiply-adds). Parts repack what they
   share, but none waits on another, so a product is one dispatch to the pool */
#define NLS_TPACKCOST 8
static void nls_tgemm_split(nls_tgemm *g) {
    long mp = (g->M + g->mr - 1) / g->mr, np = (g->N + g->nr - 1) / g->nr, P = nls_tpool_want();
    double best = -1;
    long pr = 1;
    nls_tsplit s = {g, 1, mp, np};
    for (long r = 1; r <= P && r <= mp; r++) {
        long c = P / r < np ? P / r : np, rs = (mp + r - 1) / r, cs = (np + c - 1) / c;
        double rows = (double)(rs * g->mr < g->M ? rs * g->mr : g->M), cols = (double)(cs * g->nr < g->N ? cs * g->nr : g->N);
        double cost = (double)rs * g->mr * cs * g->nr * g->K + NLS_TPACKCOST * (rows + cols) * g->K;
        if (best < 0 || cost < best) { best = cost; pr = r; s.pc = c; s.rs = rs; s.cs = cs; }
    }
    nls_tparallel(pr * s.pc, 1, nls_tsplit_part, &s);
}
/* matrix-vector products use the pool from this many multiply-adds: limited by memory, they gain from every core's
   cache well before a packed product does */
#define NLS_GEMV_SPLIT (INT64_C(1) << 17)
static void nls_tgemm_run(nls_tgemm *g, int par) {
    if (nls_tgemv(g, par || (int64_t)g->M * g->N * g->K >= NLS_GEMV_SPLIT)) return;
    if (par) nls_tgemm_split(g);
    else nls_tgemm_one(g);
}

/* integer products: 64-bit sums; when the largest values could overflow, every product and sum is checked */
typedef struct {
    long M, N, K, nb;                       /* nb: batches */
    const nls_tensor *a, *b;
    nls_tensor *c;
    const int64_t *aoff, *boff;             /* each batch's first element in A and B */
    int64_t sa0, sa1, sb0, sb1;
    int checked, i32;
    long line;
} nls_timm;
static inline int64_t nls_tgeti(const char *base, int dt, int64_t k) {
    return dt == NLS_I32 ? ((const int32_t *)base)[k] : ((const int64_t *)base)[k];
}
static void nls_timm_rows(void *cx, int64_t lo, int64_t hi) {
    nls_timm *m = (nls_timm *)cx;
    const char *A = (const char *)m->a->st->data, *B = (const char *)m->b->st->data;
    int dt = m->a->dtype;
    int64_t *acc = (int64_t *)nls_malloc(sizeof(int64_t) * (size_t)(m->N ? m->N : 1));
    for (int64_t row = lo; row < hi; row++) {
        int64_t bi = row / m->M, i = row % m->M;
        memset(acc, 0, sizeof(int64_t) * (size_t)m->N);
        for (long k = 0; k < m->K; k++) {
            int64_t x = nls_tgeti(A, dt, m->aoff[bi] + i * m->sa0 + k * m->sa1);
            if (x == 0) continue;
            int64_t bk = m->boff[bi] + k * m->sb0;
            if (!m->checked) for (long j = 0; j < m->N; j++) acc[j] += x * nls_tgeti(B, dt, bk + j * m->sb1);
            else for (long j = 0; j < m->N; j++) {
                int64_t pr;
                if (__builtin_mul_overflow(x, nls_tgeti(B, dt, bk + j * m->sb1), &pr) || __builtin_add_overflow(acc[j], pr, &acc[j]))
                    nls_tfail(m->line, "integer overflow in matrix product");
            }
        }
        char *out = (char *)nls_tdata(m->c) + (size_t)row * m->N * nls_dtype_size[m->c->dtype];
        for (long j = 0; j < m->N; j++) {
            if (m->i32) {
                if (acc[j] < INT32_MIN || acc[j] > INT32_MAX) nls_tfail(m->line, "integer overflow in matrix product");
                ((int32_t *)out)[j] = (int32_t)acc[j];
            } else ((int64_t *)out)[j] = acc[j];
        }
    }
    free(acc);
}
static uint64_t nls_tmaxabs(const nls_tensor *t) {
    uint64_t m = 0;
    const char *base = (const char *)t->st->data;
    int64_t ix[NLS_TMAX] = {0};
    for (int64_t n = 0; n < t->numel; n++) {
        int64_t off = t->offset;
        for (int i = 0; i < t->ndim; i++) off += ix[i] * t->strides[i];
        int64_t v = nls_tgeti(base, t->dtype, off);
        uint64_t u = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
        if (u > m) m = u;
        for (int i = t->ndim - 1; i >= 0 && ++ix[i] == t->shape[i]; i--) ix[i] = 0;
    }
    return m;
}

/* batched products: f32 and f64 batches that are each small are split across the pool by batch */
typedef struct { nls_tgemm proto; const int64_t *aoff, *boff; int64_t cstride; } nls_tbatch;
static void nls_tbatch_run(void *cx, int64_t lo, int64_t hi) {
    nls_tbatch *b = (nls_tbatch *)cx;
    for (int64_t i = lo; i < hi; i++) {
        nls_tgemm g = b->proto;
        g.A += b->aoff[i] * g.esz; g.B += b->boff[i] * g.esz; g.C += i * b->cstride * g.esz;
        nls_tgemm_run(&g, 0);
    }
}

/* a @ b with NumPy's rules: the last two axes are matrices, the axes before them are batches and broadcast, and a
   1-D operand is a row (on the left) or a column (on the right) whose axis is dropped from the result */
static nls_tensor *nls_t_matmul(nls_tensor *a, nls_tensor *b, long line) {
    if (a->dev != NLS_DEV_CPU && b->dev != NLS_DEV_CPU && nls_tmatmul_dev) return nls_tmatmul_dev(a, b, line);
    NLS_TCPU(a, "matmul", line); NLS_TCPU(b, "matmul", line);
    if (a->dtype != b->dtype)
        nls_tfail(line, "cannot multiply a Tensor<%s> by a Tensor<%s>", nls_dtype_name[a->dtype], nls_dtype_name[b->dtype]);
    if (a->ndim == 0 || b->ndim == 0)
        nls_tfail(line, "a matrix product needs tensors with at least one axis, not shapes %s and %s", nls_tshp(a), nls_tshp(b));
    int d = a->dtype;
    if (NLS_LOWP(d)) {
        nls_tensor *ua = nls_tup(a, line), *ub = nls_tup(b, line);
        nls_tensor *r = nls_t_matmul(ua, ub, line);
        nls_t_release(ua); nls_t_release(ub);
        return nls_tdown(r, d, line);
    }
    int va = a->ndim == 1, vb = b->ndim == 1;
    long M = va ? 1 : a->shape[a->ndim - 2], K = a->shape[a->ndim - 1];
    long Kb = vb ? b->shape[0] : b->shape[b->ndim - 2], N = vb ? 1 : b->shape[b->ndim - 1];
    if (K != Kb)
        nls_tfail(line, "cannot multiply shapes %s and %s: the left side has %ld columns and the right side %ld rows",
                  nls_tshp(a), nls_tshp(b), K, Kb);
    int64_t sa0 = va ? 0 : a->strides[a->ndim - 2], sa1 = a->strides[a->ndim - 1];
    int64_t sb0 = vb ? b->strides[0] : b->strides[b->ndim - 2], sb1 = vb ? 0 : b->strides[b->ndim - 1];
    /* batch axes, lined up from the right */
    int na = va ? 0 : a->ndim - 2, nb = vb ? 0 : b->ndim - 2, nd = na > nb ? na : nb;
    int64_t bshape[NLS_TMAX], bsa[NLS_TMAX], bsb[NLS_TMAX];
    for (int i = 0; i < nd; i++) {
        int ia = i - (nd - na), ib = i - (nd - nb);
        int64_t x = ia >= 0 ? a->shape[ia] : 1, y = ib >= 0 ? b->shape[ib] : 1;
        if (x != y && x != 1 && y != 1)
            nls_tfail(line, "cannot multiply shapes %s and %s: their batch axes do not broadcast", nls_tshp(a), nls_tshp(b));
        bshape[i] = x == 1 ? y : x;
        bsa[i] = ia >= 0 && x != 1 ? a->strides[ia] : 0;
        bsb[i] = ib >= 0 && y != 1 ? b->strides[ib] : 0;
    }
    int64_t oshape[NLS_TMAX];
    int ond = 0;
    for (int i = 0; i < nd; i++) oshape[ond++] = bshape[i];
    if (!va) oshape[ond++] = M;
    if (!vb) oshape[ond++] = N;
    nls_tensor *c = nls_t_new(d, ond, oshape, 0, line);
    int64_t nbatch = 1;
    for (int i = 0; i < nd; i++) nbatch *= bshape[i];
    if (nbatch == 0 || M == 0 || N == 0) return c;
    int64_t *aoff = (int64_t *)nls_malloc(sizeof(int64_t) * (size_t)nbatch * 2), *boff = aoff + nbatch;
    int64_t ix[NLS_TMAX] = {0};
    for (int64_t n = 0; n < nbatch; n++) {
        int64_t oa = a->offset, ob = b->offset;
        for (int i = 0; i < nd; i++) { oa += ix[i] * bsa[i]; ob += ix[i] * bsb[i]; }
        aoff[n] = oa; boff[n] = ob;
        for (int i = nd - 1; i >= 0 && ++ix[i] == bshape[i]; i--) ix[i] = 0;
    }
    /* multiply-adds in all, saturating: decides whether to split the work */
    double work = (double)nbatch * M * N * K;
    if (d == NLS_F32 || d == NLS_F64) {
        pthread_once(&nls_tk_once, nls_tk_pick);
        nls_tgemm g = {0};
        g.M = M; g.N = N; g.K = K; g.sa0 = sa0; g.sa1 = sa1; g.sb0 = sb0; g.sb1 = sb1; g.ldc = N;
        g.esz = nls_dtype_size[d];
        g.A = (const char *)a->st->data; g.B = (const char *)b->st->data; g.C = nls_tdata(c);
        if (d == NLS_F32) { g.mr = nls_sk.mr; g.nr = nls_sk.nr; g.kern = (void *)nls_sk.f; }
        else { g.mr = nls_dk.mr; g.nr = nls_dk.nr; g.kern = (void *)nls_dk.f; }
        double each = (double)M * N * K;
        if (nbatch == 1 || each >= NLS_GEMM_SPLIT) {
            for (int64_t n = 0; n < nbatch; n++) {
                nls_tgemm h = g;
                h.A += aoff[n] * g.esz; h.B += boff[n] * g.esz; h.C += n * M * N * g.esz;
                nls_tgemm_run(&h, each >= NLS_GEMM_SPLIT);
            }
        } else {
            nls_tbatch bt = {g, aoff, boff, M * N};
            int64_t grain = work >= NLS_GEMM_SPLIT ? (int64_t)(NLS_GEMM_SPLIT / 4 / (each > 1 ? each : 1)) + 1 : nbatch;
            nls_tparallel(nbatch, grain, nls_tbatch_run, &bt);
        }
    } else {
        nls_timm m = {M, N, K, nbatch, a, b, c, aoff, boff, sa0, sa1, sb0, sb1, 0, d == NLS_I32, line};
        uint64_t ma = nls_tmaxabs(a), mb = nls_tmaxabs(b);
        m.checked = (double)ma * (double)mb * (double)K >= 9.0e18;
        int64_t rows = nbatch * M, per = (int64_t)N * K;
        int64_t grain = (NLS_GEMM_SPLIT / 8) / (per > 0 ? per : 1) + 1;
        nls_tparallel(rows, grain, nls_timm_rows, &m);
    }
    free(aoff);
    return c;
}

/* -- generated from src/neuralese/runtime/nls/tensor.nls by `nlsc rt`; edit the Neuralese and run `make regen` -- */
static nls_str *nls_rt_tensor_repr_Lint(nls_list *l);
static int64_t nls_rt_tensor_f_max__axes(void);
static int64_t nls_rt_tensor_f_op__add(void);
static int64_t nls_rt_tensor_f_op__mul(void);
static int64_t nls_rt_tensor_f_op__div(void);
static int64_t nls_rt_tensor_f_op__max(void);
static int64_t nls_rt_tensor_f_op__min(void);
static int64_t nls_rt_tensor_f_r__sum(void);
static int64_t nls_rt_tensor_f_r__max(void);
static int64_t nls_rt_tensor_f_r__min(void);
static int64_t nls_rt_tensor_f_r__argmax(void);
static void nls_rt_tensor_f_bad__slice(int64_t u_start, int64_t u_end, int64_t u_a, int64_t u_size, int64_t u_line);
static void nls_rt_tensor_f_bad__index(int64_t u_i, int64_t u_a, int64_t u_size, int64_t u_line);
static nls_tensor * nls_t_permute(nls_tensor * u_t, nls_list * u_axes, int64_t u_line);
static nls_tensor * nls_t_transpose(nls_tensor * u_t, int64_t u_a0, int64_t u_b0, int64_t u_line);
static nls_tensor * nls_t_t(nls_tensor * u_t, int64_t u_line);
static nls_tensor * nls_t_slice(nls_tensor * u_t, int64_t u_ax, int64_t u_start, int64_t u_end, int64_t u_line);
static nls_tensor * nls_t_select(nls_tensor * u_t, int64_t u_ax, int64_t u_i, int64_t u_line);
static nls_tensor * nls_t_unsqueeze(nls_tensor * u_t, int64_t u_ax, int64_t u_line);
static nls_tensor * nls_t_squeeze(nls_tensor * u_t, int64_t u_ax, int64_t u_line);
static nls_tensor * nls_t_expand(nls_tensor * u_t, nls_list * u_shape, int64_t u_line);
static int64_t nls_rt_tensor_f_times(int64_t u_a, int64_t u_b);
static nls_tensor * nls_rt_tensor_f_view__shape(nls_tensor * u_t, nls_list * u_shape, bool u_copy_ok, nls_str * u_what, int64_t u_line);
static void nls_rt_tensor_f_too__many__axes(nls_list * u_shape, int64_t u_line);
static nls_tensor * nls_t_reshape(nls_tensor * u_t, nls_list * u_shape, int64_t u_line);
static nls_tensor * nls_t_view(nls_tensor * u_t, nls_list * u_shape, int64_t u_line);
static nls_tensor * nls_t_flatten(nls_tensor * u_t, int64_t u_line);
static nls_tensor * nls_t_full_f(nls_list * u_shape, double u_v, int64_t u_dtype, int64_t u_line);
static nls_tensor * nls_t_full_i(nls_list * u_shape, int64_t u_v, int64_t u_dtype, int64_t u_line);
static nls_tensor * nls_t_arange_f(double u_start, double u_end, double u_step, int64_t u_dtype, int64_t u_line);
static nls_tensor * nls_t_arange_i(int64_t u_start, int64_t u_end, int64_t u_step, int64_t u_dtype, int64_t u_line);
static nls_tensor * nls_t_linspace(double u_a, double u_b, int64_t u_n, int64_t u_dtype, int64_t u_line);
static nls_tensor * nls_t_eye(int64_t u_n, int64_t u_dtype, int64_t u_line);
static int64_t nls_t_ndim(nls_tensor * u_t, int64_t u_line);
static int64_t nls_t_numel(nls_tensor * u_t, int64_t u_line);
static int64_t nls_t_len(nls_tensor * u_t, int64_t u_line);
static nls_list * nls_t_shape(nls_tensor * u_t, int64_t u_line);
static nls_list * nls_t_strides(nls_tensor * u_t, int64_t u_line);
static nls_str * nls_rt_tensor_f_dtype__name(int64_t u_d);
static nls_str * nls_t_dtype(nls_tensor * u_t, int64_t u_line);
static nls_str * nls_t_device(nls_tensor * u_t, int64_t u_line);
static bool nls_rt_tensor_f_same__shape(nls_tensor * u_a, nls_tensor * u_b);
static bool nls_t_equal(nls_tensor * u_a, nls_tensor * u_b, int64_t u_line);
static bool nls_t_allclose(nls_tensor * u_a, nls_tensor * u_b, double u_rtol, double u_atol, int64_t u_line);
static void nls_rt_tensor_f_empty__reduce(nls_str * u_what, int64_t u_line);
static int64_t nls_rt_tensor_f_place(nls_tensor * u_t, int64_t u_at);
static int64_t nls_rt_tensor_f_extreme__at(nls_tensor * u_t, bool u_smallest, int64_t u_line);
static double nls_rt_tensor_f_extreme__f(nls_tensor * u_t, bool u_smallest, nls_str * u_what, int64_t u_line);
static int64_t nls_rt_tensor_f_extreme__i(nls_tensor * u_t, bool u_smallest, nls_str * u_what, int64_t u_line);
static double nls_t_max_f(nls_tensor * u_t, int64_t u_line);
static int64_t nls_t_max_i(nls_tensor * u_t, int64_t u_line);
static double nls_t_min_f(nls_tensor * u_t, int64_t u_line);
static int64_t nls_t_min_i(nls_tensor * u_t, int64_t u_line);
static int64_t nls_t_argmax(nls_tensor * u_t, int64_t u_line);
static double nls_t_mean_f(nls_tensor * u_t, int64_t u_line);
static nls_str * nls_rt_tensor_f_reduce__name(int64_t u_op);
static int64_t nls_rt_tensor_f_place__without(nls_tensor * u_t, int64_t u_a, int64_t u_e);
static nls_tensor * nls_rt_tensor_f_reduce__axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_op, int64_t u_line);
static nls_tensor * nls_t_sum_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line);
static nls_tensor * nls_t_max_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line);
static nls_tensor * nls_t_min_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line);
static nls_tensor * nls_t_argmax_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line);
static nls_tensor * nls_t_mean_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line);
static nls_tensor * nls_rt_tensor_f_scan(nls_tensor * u_t, int64_t u_axis, int64_t u_op, int64_t u_line);
static nls_tensor * nls_t_cumsum(nls_tensor * u_t, int64_t u_axis, int64_t u_line);
static nls_tensor * nls_t_cumprod(nls_tensor * u_t, int64_t u_axis, int64_t u_line);
static nls_tensor * nls_t_cummax(nls_tensor * u_t, int64_t u_axis, int64_t u_line);
static nls_tensor * nls_t_cummin(nls_tensor * u_t, int64_t u_axis, int64_t u_line);
static void nls_rt_tensor_f_add(nls_bytes * u_b, nls_str * u_s);
static void nls_rt_tensor_f_repr__at(nls_bytes * u_b, nls_tensor * u_u, int64_t u_d, int64_t u_at, bool u_summarize, int64_t u_shown);
static nls_str * nls_t_repr(nls_tensor * u_t);
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit0 = {-1, 6, 5980916084592421519ULL, "slice "};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_tensor_nls_lit1 = {-1, 2, 17393029215916603519ULL, ".."};
static struct { long rc; long len; uint64_t hash; char data[27]; } nls_rt_tensor_nls_lit2 = {-1, 26, 3917063071529770537ULL, " is out of range for axis "};
static struct { long rc; long len; uint64_t hash; char data[10]; } nls_rt_tensor_nls_lit3 = {-1, 9, 12580136462142241547ULL, " of size "};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit4 = {-1, 6, 5373664701398202621ULL, "index "};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit5 = {-1, 7, 13981005098405218445ULL, "permute"};
static struct { long rc; long len; uint64_t hash; char data[15]; } nls_rt_tensor_nls_lit6 = {-1, 14, 13353790472815270613ULL, "permute needs "};
static struct { long rc; long len; uint64_t hash; char data[12]; } nls_rt_tensor_nls_lit7 = {-1, 11, 2803761677725337195ULL, " axes, got "};
static struct { long rc; long len; uint64_t hash; char data[20]; } nls_rt_tensor_nls_lit8 = {-1, 19, 7662466079225405057ULL, "permute names axis "};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit9 = {-1, 6, 7657472166034590883ULL, " twice"};
static struct { long rc; long len; uint64_t hash; char data[10]; } nls_rt_tensor_nls_lit10 = {-1, 9, 2676692205029175401ULL, "transpose"};
static struct { long rc; long len; uint64_t hash; char data[2]; } nls_rt_tensor_nls_lit11 = {-1, 1, 2333096773077089473ULL, "t"};
static struct { long rc; long len; uint64_t hash; char data[43]; } nls_rt_tensor_nls_lit12 = {-1, 42, 14239315376141556073ULL, "t() needs at most 2 axes, this tensor has "};
static struct { long rc; long len; uint64_t hash; char data[27]; } nls_rt_tensor_nls_lit13 = {-1, 26, 16229502042273516025ULL, "; use transpose or permute"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit14 = {-1, 5, 9915691019894662677ULL, "slice"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit15 = {-1, 6, 5221523298839692203ULL, "select"};
static struct { long rc; long len; uint64_t hash; char data[10]; } nls_rt_tensor_nls_lit16 = {-1, 9, 13779379039621611549ULL, "unsqueeze"};
static struct { long rc; long len; uint64_t hash; char data[22]; } nls_rt_tensor_nls_lit17 = {-1, 21, 10897770545891308075ULL, "a tensor has at most "};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit18 = {-1, 5, 16035124786434796727ULL, " axes"};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit19 = {-1, 7, 11801124852839632585ULL, "squeeze"};
static struct { long rc; long len; uint64_t hash; char data[20]; } nls_rt_tensor_nls_lit20 = {-1, 19, 16646861080292568191ULL, "squeeze needs axis "};
static struct { long rc; long len; uint64_t hash; char data[25]; } nls_rt_tensor_nls_lit21 = {-1, 24, 8243606864212175179ULL, " to have size 1, it has "};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit22 = {-1, 6, 14536232131330557557ULL, "expand"};
static struct { long rc; long len; uint64_t hash; char data[23]; } nls_rt_tensor_nls_lit23 = {-1, 22, 1770126905395043943ULL, " axes, this shape has "};
static struct { long rc; long len; uint64_t hash; char data[13]; } nls_rt_tensor_nls_lit24 = {-1, 12, 3128587448776206797ULL, "tensor size "};
static struct { long rc; long len; uint64_t hash; char data[13]; } nls_rt_tensor_nls_lit25 = {-1, 12, 2753869207362906587ULL, " is negative"};
static struct { long rc; long len; uint64_t hash; char data[34]; } nls_rt_tensor_nls_lit26 = {-1, 33, 17210213004024769551ULL, "expand cannot remove axes: shape "};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit27 = {-1, 5, 4788801480224276395ULL, " has "};
static struct { long rc; long len; uint64_t hash; char data[17]; } nls_rt_tensor_nls_lit28 = {-1, 16, 267533194884335221ULL, ", the new shape "};
static struct { long rc; long len; uint64_t hash; char data[33]; } nls_rt_tensor_nls_lit29 = {-1, 32, 9886405468058893221ULL, "cannot expand a tensor of shape "};
static struct { long rc; long len; uint64_t hash; char data[15]; } nls_rt_tensor_nls_lit30 = {-1, 14, 16744645129594337251ULL, " to this shape"};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit31 = {-1, 7, 6176506474972765295ULL, ": size "};
static struct { long rc; long len; uint64_t hash; char data[14]; } nls_rt_tensor_nls_lit32 = {-1, 13, 3126013556861890035ULL, ": cannot fit "};
static struct { long rc; long len; uint64_t hash; char data[26]; } nls_rt_tensor_nls_lit33 = {-1, 25, 5233520020011358511ULL, " elements into this shape"};
static struct { long rc; long len; uint64_t hash; char data[21]; } nls_rt_tensor_nls_lit34 = {-1, 20, 15073359878528057511ULL, ": a tensor of shape "};
static struct { long rc; long len; uint64_t hash; char data[30]; } nls_rt_tensor_nls_lit35 = {-1, 29, 14094527561903143359ULL, " elements, the new shape has "};
static struct { long rc; long len; uint64_t hash; char data[60]; } nls_rt_tensor_nls_lit36 = {-1, 59, 1427455032871537887ULL, "view needs a contiguous tensor; use reshape or contiguous()"};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit37 = {-1, 7, 7200686422525640097ULL, "reshape"};
static struct { long rc; long len; uint64_t hash; char data[5]; } nls_rt_tensor_nls_lit38 = {-1, 4, 394427080183069641ULL, "view"};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit39 = {-1, 7, 9484483583411007993ULL, "flatten"};
static struct { long rc; long len; uint64_t hash; char data[34]; } nls_rt_tensor_nls_lit40 = {-1, 33, 14524685249653332999ULL, "arange needs a step that is not 0"};
static struct { long rc; long len; uint64_t hash; char data[36]; } nls_rt_tensor_nls_lit41 = {-1, 35, 10360927129132810119ULL, "arange would make too many elements"};
static struct { long rc; long len; uint64_t hash; char data[44]; } nls_rt_tensor_nls_lit42 = {-1, 43, 1814086395114789061ULL, "linspace needs a count that is not negative"};
static struct { long rc; long len; uint64_t hash; char data[29]; } nls_rt_tensor_nls_lit43 = {-1, 28, 18034017503619135073ULL, "len of a tensor with no axes"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit44 = {-1, 3, 16006666493170725861ULL, "f32"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit45 = {-1, 3, 12316237144983116113ULL, "f64"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit46 = {-1, 3, 3602669027403595363ULL, "i32"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit47 = {-1, 3, 8509569382147996225ULL, "i64"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit48 = {-1, 3, 9168183118667372741ULL, "f16"};
static struct { long rc; long len; uint64_t hash; char data[5]; } nls_rt_tensor_nls_lit49 = {-1, 4, 4065162473162376323ULL, "bf16"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit50 = {-1, 6, 17897168709845390591ULL, "f8e4m3"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit51 = {-1, 6, 5398705967217390197ULL, "f8e5m2"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit52 = {-1, 6, 3179436387919362619ULL, "f4e2m1"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_tensor_nls_lit53 = {-1, 2, 11116723873883447043ULL, "i8"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_tensor_nls_lit54 = {-1, 2, 17102627367566180787ULL, "u8"};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_tensor_nls_lit55 = {-1, 2, 6800550139895125579ULL, "i4"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit56 = {-1, 3, 13485829597238906351ULL, "cpu"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit57 = {-1, 5, 4342668203416610591ULL, "cuda:"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit58 = {-1, 5, 12019419425482703075ULL, "equal"};
static struct { long rc; long len; uint64_t hash; char data[9]; } nls_rt_tensor_nls_lit59 = {-1, 8, 17482000159099777797ULL, "allclose"};
static struct { long rc; long len; uint64_t hash; char data[20]; } nls_rt_tensor_nls_lit60 = {-1, 19, 7740087600706919163ULL, " of an empty tensor"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit61 = {-1, 5, 1155616911946913271ULL, "max_f"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit62 = {-1, 3, 1564919102625325593ULL, "max"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit63 = {-1, 5, 3402567522567046809ULL, "max_i"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit64 = {-1, 5, 15752190366142535911ULL, "min_f"};
static struct { long rc; long len; uint64_t hash; char data[4]; } nls_rt_tensor_nls_lit65 = {-1, 3, 8232292952050437077ULL, "min"};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit66 = {-1, 5, 9377101913226361805ULL, "min_i"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit67 = {-1, 6, 479026899919021943ULL, "argmax"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit68 = {-1, 6, 16423139793726418881ULL, "mean_f"};
static struct { long rc; long len; uint64_t hash; char data[24]; } nls_rt_tensor_nls_lit69 = {-1, 23, 16335742468047722863ULL, " over an axis of size 0"};
static struct { long rc; long len; uint64_t hash; char data[9]; } nls_rt_tensor_nls_lit70 = {-1, 8, 11775420150662064847ULL, "sum_axis"};
static struct { long rc; long len; uint64_t hash; char data[9]; } nls_rt_tensor_nls_lit71 = {-1, 8, 2265977022713788199ULL, "max_axis"};
static struct { long rc; long len; uint64_t hash; char data[9]; } nls_rt_tensor_nls_lit72 = {-1, 8, 177783115276832753ULL, "min_axis"};
static struct { long rc; long len; uint64_t hash; char data[12]; } nls_rt_tensor_nls_lit73 = {-1, 11, 15771910157210979743ULL, "argmax_axis"};
static struct { long rc; long len; uint64_t hash; char data[10]; } nls_rt_tensor_nls_lit74 = {-1, 9, 5723881220917844305ULL, "mean_axis"};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit75 = {-1, 7, 12476699557198649719ULL, "cumprod"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit76 = {-1, 6, 4788790256290168955ULL, "cumsum"};
static struct { long rc; long len; uint64_t hash; char data[28]; } nls_rt_tensor_nls_lit77 = {-1, 27, 1702573703189462865ULL, "integer overflow in tensor "};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit78 = {-1, 6, 14025488381105167795ULL, "cummax"};
static struct { long rc; long len; uint64_t hash; char data[7]; } nls_rt_tensor_nls_lit79 = {-1, 6, 13429314768567817415ULL, "cummin"};
static struct { long rc; long len; uint64_t hash; char data[2]; } nls_rt_tensor_nls_lit80 = {-1, 1, 18169037389552317359ULL, "["};
static struct { long rc; long len; uint64_t hash; char data[6]; } nls_rt_tensor_nls_lit81 = {-1, 5, 18045643166808490679ULL, ", ..."};
static struct { long rc; long len; uint64_t hash; char data[3]; } nls_rt_tensor_nls_lit82 = {-1, 2, 13274083849117669879ULL, ", "};
static struct { long rc; long len; uint64_t hash; char data[2]; } nls_rt_tensor_nls_lit83 = {-1, 1, 8896320159206529949ULL, "]"};
static struct { long rc; long len; uint64_t hash; char data[8]; } nls_rt_tensor_nls_lit84 = {-1, 7, 532017515628180449ULL, "Tensor<"};
static struct { long rc; long len; uint64_t hash; char data[2]; } nls_rt_tensor_nls_lit85 = {-1, 1, 2258689520021814595ULL, ">"};
static struct { long rc; long len; uint64_t hash; char data[2]; } nls_rt_tensor_nls_lit86 = {-1, 1, 7686984892553655811ULL, " "};
static nls_str *nls_rt_tensor_repr_Lint(nls_list *l) { nls_sb b = {0}; nls_sb_cstr(&b, "["); for (long i = 0; i < l->len; i++) { if (i) nls_sb_cstr(&b, ", "); nls_sb_take(&b, nls_str_from_int((*(int64_t *)(l->data + i * l->esz)))); } nls_sb_cstr(&b, "]"); return nls_sb_done(&b); }
static int64_t nls_rt_tensor_f_max__axes(void) {
    int64_t ret1 = INT64_C(8);
    return ret1;
}
static int64_t nls_rt_tensor_f_op__add(void) {
    int64_t ret2 = INT64_C(0);
    return ret2;
}
static int64_t nls_rt_tensor_f_op__mul(void) {
    int64_t ret3 = INT64_C(2);
    return ret3;
}
static int64_t nls_rt_tensor_f_op__div(void) {
    int64_t ret4 = INT64_C(3);
    return ret4;
}
static int64_t nls_rt_tensor_f_op__max(void) {
    int64_t ret5 = INT64_C(4);
    return ret5;
}
static int64_t nls_rt_tensor_f_op__min(void) {
    int64_t ret6 = INT64_C(5);
    return ret6;
}
static int64_t nls_rt_tensor_f_r__sum(void) {
    int64_t ret7 = INT64_C(0);
    return ret7;
}
static int64_t nls_rt_tensor_f_r__max(void) {
    int64_t ret8 = INT64_C(1);
    return ret8;
}
static int64_t nls_rt_tensor_f_r__min(void) {
    int64_t ret9 = INT64_C(2);
    return ret9;
}
static int64_t nls_rt_tensor_f_r__argmax(void) {
    int64_t ret10 = INT64_C(3);
    return ret10;
}
static void nls_rt_tensor_f_bad__slice(int64_t u_start, int64_t u_end, int64_t u_a, int64_t u_size, int64_t u_line) {
    nls_str * t11 = nls_str_from_int(u_start);
    nls_str * t12 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit0), t11);
    nls_str * t13 = nls_str_concat(t12, ((nls_str *)&nls_rt_tensor_nls_lit1));
    nls_str * t14 = nls_str_from_int(u_end);
    nls_str * t15 = nls_str_concat(t13, t14);
    nls_str * t16 = nls_str_concat(t15, ((nls_str *)&nls_rt_tensor_nls_lit2));
    nls_str * t17 = nls_str_from_int(u_a);
    nls_str * t18 = nls_str_concat(t16, t17);
    nls_str * t19 = nls_str_concat(t18, ((nls_str *)&nls_rt_tensor_nls_lit3));
    nls_str * t20 = nls_str_from_int(u_size);
    nls_str * t21 = nls_str_concat(t19, t20);
    nls_panic_at(u_line, t21);
    nls_str_release(t21);
    nls_str_release(t20);
    nls_str_release(t19);
    nls_str_release(t18);
    nls_str_release(t17);
    nls_str_release(t16);
    nls_str_release(t15);
    nls_str_release(t14);
    nls_str_release(t13);
    nls_str_release(t12);
    nls_str_release(t11);
}
static void nls_rt_tensor_f_bad__index(int64_t u_i, int64_t u_a, int64_t u_size, int64_t u_line) {
    nls_str * t22 = nls_str_from_int(u_i);
    nls_str * t23 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit4), t22);
    nls_str * t24 = nls_str_concat(t23, ((nls_str *)&nls_rt_tensor_nls_lit2));
    nls_str * t25 = nls_str_from_int(u_a);
    nls_str * t26 = nls_str_concat(t24, t25);
    nls_str * t27 = nls_str_concat(t26, ((nls_str *)&nls_rt_tensor_nls_lit3));
    nls_str * t28 = nls_str_from_int(u_size);
    nls_str * t29 = nls_str_concat(t27, t28);
    nls_panic_at(u_line, t29);
    nls_str_release(t29);
    nls_str_release(t28);
    nls_str_release(t27);
    nls_str_release(t26);
    nls_str_release(t25);
    nls_str_release(t24);
    nls_str_release(t23);
    nls_str_release(t22);
}
static nls_tensor * nls_t_permute(nls_tensor * u_t, nls_list * u_axes, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit5), u_line);
    int64_t t30 = nls_tv_ndim(u_t);
    int64_t u_n = t30;
    bool c31 = (((int64_t)u_axes->len) != u_n);
    if (c31) {
        nls_str * t32 = nls_str_from_int(u_n);
        nls_str * t33 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit6), t32);
        nls_str * t34 = nls_str_concat(t33, ((nls_str *)&nls_rt_tensor_nls_lit7));
        nls_str * t35 = nls_str_from_int(((int64_t)u_axes->len));
        nls_str * t36 = nls_str_concat(t34, t35);
        nls_panic_at(u_line, t36);
        nls_str_release(t36);
        nls_str_release(t35);
        nls_str_release(t34);
        nls_str_release(t33);
        nls_str_release(t32);
    }
    nls_tensor * t37 = nls_tv_view(u_t);
    nls_tensor * u_v = t37;
    int64_t u_seen = INT64_C(0);
    int64_t hi38 = u_n;
    for (int64_t u_i = INT64_C(0); u_i < hi38; u_i++) {
        int64_t t39 = (*(int64_t *)nls_list_at_t(u_axes, u_i, 111, sizeof(int64_t)));
        int64_t t40 = nls_tv_axis(u_t, t39, INT64_C(0), u_line);
        int64_t u_a = t40;
        bool c41 = ((nls_sar(u_seen, u_a, 112) & INT64_C(1)) == INT64_C(1));
        if (c41) {
            nls_str * t42 = nls_str_from_int(u_a);
            nls_str * t43 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit8), t42);
            nls_str * t44 = nls_str_concat(t43, ((nls_str *)&nls_rt_tensor_nls_lit9));
            nls_panic_at(u_line, t44);
            nls_str_release(t44);
            nls_str_release(t43);
            nls_str_release(t42);
        }
        int64_t v45 = (u_seen | nls_shl(INT64_C(1), u_a, 113));
        int64_t *p46 = &u_seen;
        *p46 = v45;
        int64_t t47 = nls_tv_shape(u_t, u_a);
        int64_t t48 = nls_tv_stride(u_t, u_a);
        nls_tv_set_axis(u_v, u_i, t47, t48);
    }
    nls_tensor * ret49 = nls_t_retain(u_v);
    nls_t_release(u_v);
    return ret49;
    nls_t_release(u_v);
}
static nls_tensor * nls_t_transpose(nls_tensor * u_t, int64_t u_a0, int64_t u_b0, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit10), u_line);
    int64_t t50 = nls_tv_axis(u_t, u_a0, INT64_C(0), u_line);
    int64_t u_a = t50;
    int64_t t51 = nls_tv_axis(u_t, u_b0, INT64_C(0), u_line);
    int64_t u_b = t51;
    nls_tensor * t52 = nls_tv_view(u_t);
    nls_tensor * u_v = t52;
    int64_t t53 = nls_tv_shape(u_t, u_b);
    int64_t t54 = nls_tv_stride(u_t, u_b);
    nls_tv_set_axis(u_v, u_a, t53, t54);
    int64_t t55 = nls_tv_shape(u_t, u_a);
    int64_t t56 = nls_tv_stride(u_t, u_a);
    nls_tv_set_axis(u_v, u_b, t55, t56);
    nls_tensor * ret57 = nls_t_retain(u_v);
    nls_t_release(u_v);
    return ret57;
    nls_t_release(u_v);
}
static nls_tensor * nls_t_t(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit11), u_line);
    int64_t t58 = nls_tv_ndim(u_t);
    int64_t u_n = t58;
    bool c59 = (u_n > INT64_C(2));
    if (c59) {
        nls_str * t60 = nls_str_from_int(u_n);
        nls_str * t61 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit12), t60);
        nls_str * t62 = nls_str_concat(t61, ((nls_str *)&nls_rt_tensor_nls_lit13));
        nls_panic_at(u_line, t62);
        nls_str_release(t62);
        nls_str_release(t61);
        nls_str_release(t60);
    }
    bool c63 = (u_n < INT64_C(2));
    if (c63) {
        nls_tensor * ret64 = nls_t_retain(u_t);
        return ret64;
    }
    nls_tensor * t65 = nls_t_transpose(u_t, INT64_C(0), INT64_C(1), u_line);
    nls_tensor * ret66 = t65;
    return ret66;
}
static nls_tensor * nls_t_slice(nls_tensor * u_t, int64_t u_ax, int64_t u_start, int64_t u_end, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit14), u_line);
    int64_t t67 = nls_tv_axis(u_t, u_ax, INT64_C(0), u_line);
    int64_t u_a = t67;
    int64_t t68 = nls_tv_shape(u_t, u_a);
    int64_t u_size = t68;
    bool b69 = (u_start < INT64_C(0));
    if (!b69) {
        b69 = (u_end < u_start);
    }
    bool b70 = b69;
    if (!b70) {
        b70 = (u_end > u_size);
    }
    bool c71 = b70;
    if (c71) {
        nls_rt_tensor_f_bad__slice(u_start, u_end, u_a, u_size, u_line);
    }
    nls_tensor * t72 = nls_tv_view(u_t);
    nls_tensor * u_v = t72;
    int64_t t73 = nls_tv_offset(u_t);
    int64_t t74 = nls_tv_stride(u_t, u_a);
    nls_tv_set_offset(u_v, nls_add(t73, nls_mul(u_start, t74, 148), 148));
    int64_t t75 = nls_tv_stride(u_t, u_a);
    nls_tv_set_axis(u_v, u_a, nls_sub(u_end, u_start, 149), t75);
    bool c76 = (u_size == INT64_C(0));
    if (c76) {
        nls_tv_set_numel(u_v, INT64_C(0));
    } else {
        int64_t t77 = nls_tv_numel(u_t);
        nls_tv_set_numel(u_v, nls_mul(nls_div(t77, u_size, 153), nls_sub(u_end, u_start, 153), 153));
    }
    nls_tensor * ret78 = nls_t_retain(u_v);
    nls_t_release(u_v);
    return ret78;
    nls_t_release(u_v);
}
static nls_tensor * nls_t_select(nls_tensor * u_t, int64_t u_ax, int64_t u_i, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit15), u_line);
    int64_t t79 = nls_tv_axis(u_t, u_ax, INT64_C(0), u_line);
    int64_t u_a = t79;
    int64_t t80 = nls_tv_shape(u_t, u_a);
    int64_t u_size = t80;
    bool b81 = (u_i < INT64_C(0));
    if (!b81) {
        b81 = (u_i >= u_size);
    }
    bool c82 = b81;
    if (c82) {
        nls_rt_tensor_f_bad__index(u_i, u_a, u_size, u_line);
    }
    int64_t t83 = nls_tv_ndim(u_t);
    int64_t u_n = t83;
    nls_tensor * t84 = nls_tv_view(u_t);
    nls_tensor * u_v = t84;
    int64_t t85 = nls_tv_offset(u_t);
    int64_t t86 = nls_tv_stride(u_t, u_a);
    nls_tv_set_offset(u_v, nls_add(t85, nls_mul(u_i, t86, 166), 166));
    int64_t hi87 = nls_sub(u_n, INT64_C(1), 167);
    for (int64_t u_k = u_a; u_k < hi87; u_k++) {
        int64_t t88 = nls_tv_shape(u_t, nls_add(u_k, INT64_C(1), 167));
        int64_t t89 = nls_tv_stride(u_t, nls_add(u_k, INT64_C(1), 167));
        nls_tv_set_axis(u_v, u_k, t88, t89);
    }
    nls_tv_set_ndim(u_v, nls_sub(u_n, INT64_C(1), 168));
    int64_t t90 = nls_tv_numel(u_t);
    nls_tv_set_numel(u_v, nls_div(t90, u_size, 169));
    nls_tensor * ret91 = nls_t_retain(u_v);
    nls_t_release(u_v);
    return ret91;
    nls_t_release(u_v);
}
static nls_tensor * nls_t_unsqueeze(nls_tensor * u_t, int64_t u_ax, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit16), u_line);
    int64_t t92 = nls_tv_ndim(u_t);
    int64_t u_n = t92;
    int64_t t93 = nls_rt_tensor_f_max__axes();
    bool c94 = (u_n >= t93);
    if (c94) {
        int64_t t95 = nls_rt_tensor_f_max__axes();
        nls_str * t96 = nls_str_from_int(t95);
        nls_str * t97 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit17), t96);
        nls_str * t98 = nls_str_concat(t97, ((nls_str *)&nls_rt_tensor_nls_lit18));
        nls_panic_at(u_line, t98);
        nls_str_release(t98);
        nls_str_release(t97);
        nls_str_release(t96);
    }
    int64_t t99 = nls_tv_axis(u_t, u_ax, INT64_C(1), u_line);
    int64_t u_a = t99;
    nls_tensor * t100 = nls_tv_view(u_t);
    nls_tensor * u_v = t100;
    int64_t u_k = u_n;
    for (;;) {
        bool c101 = (u_k > u_a);
        if (!c101) break;
        int64_t t102 = nls_tv_shape(u_t, nls_sub(u_k, INT64_C(1), 182));
        int64_t t103 = nls_tv_stride(u_t, nls_sub(u_k, INT64_C(1), 182));
        nls_tv_set_axis(u_v, u_k, t102, t103);
        int64_t v104 = INT64_C(1);
        int64_t *p105 = &u_k;
        *p105 = nls_sub(*p105, v104, 183);
    }
    bool c106 = (u_a < u_n);
    if (c106) {
        int64_t t107 = nls_tv_stride(u_t, u_a);
        int64_t t108 = nls_tv_shape(u_t, u_a);
        nls_tv_set_axis(u_v, u_a, INT64_C(1), nls_mul(t107, t108, 186));
    } else {
        nls_tv_set_axis(u_v, u_a, INT64_C(1), INT64_C(1));
    }
    nls_tv_set_ndim(u_v, nls_add(u_n, INT64_C(1), 190));
    nls_tensor * ret109 = nls_t_retain(u_v);
    nls_t_release(u_v);
    return ret109;
    nls_t_release(u_v);
}
static nls_tensor * nls_t_squeeze(nls_tensor * u_t, int64_t u_ax, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit19), u_line);
    int64_t t110 = nls_tv_axis(u_t, u_ax, INT64_C(0), u_line);
    int64_t u_a = t110;
    int64_t t111 = nls_tv_shape(u_t, u_a);
    int64_t u_size = t111;
    bool c112 = (u_size != INT64_C(1));
    if (c112) {
        nls_str * t113 = nls_str_from_int(u_a);
        nls_str * t114 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit20), t113);
        nls_str * t115 = nls_str_concat(t114, ((nls_str *)&nls_rt_tensor_nls_lit21));
        nls_str * t116 = nls_str_from_int(u_size);
        nls_str * t117 = nls_str_concat(t115, t116);
        nls_panic_at(u_line, t117);
        nls_str_release(t117);
        nls_str_release(t116);
        nls_str_release(t115);
        nls_str_release(t114);
        nls_str_release(t113);
    }
    nls_tensor * t118 = nls_t_select(u_t, u_a, INT64_C(0), u_line);
    nls_tensor * ret119 = t118;
    return ret119;
}
static nls_tensor * nls_t_expand(nls_tensor * u_t, nls_list * u_shape, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit22), u_line);
    int64_t u_nd = ((int64_t)u_shape->len);
    int64_t t120 = nls_rt_tensor_f_max__axes();
    bool c121 = (u_nd > t120);
    if (c121) {
        int64_t t122 = nls_rt_tensor_f_max__axes();
        nls_str * t123 = nls_str_from_int(t122);
        nls_str * t124 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit17), t123);
        nls_str * t125 = nls_str_concat(t124, ((nls_str *)&nls_rt_tensor_nls_lit23));
        nls_str * t126 = nls_str_from_int(u_nd);
        nls_str * t127 = nls_str_concat(t125, t126);
        nls_panic_at(u_line, t127);
        nls_str_release(t127);
        nls_str_release(t126);
        nls_str_release(t125);
        nls_str_release(t124);
        nls_str_release(t123);
    }
    nls_list *it128 = nls_list_retain(u_shape);
    for (long k129 = 0; k129 < it128->len; k129++) {
        int64_t u_x = (*(int64_t *)(it128->data + k129 * (long)sizeof(int64_t)));
        bool c130 = (u_x < INT64_C(0));
        if (c130) {
            nls_str * t131 = nls_str_from_int(u_x);
            nls_str * t132 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit24), t131);
            nls_str * t133 = nls_str_concat(t132, ((nls_str *)&nls_rt_tensor_nls_lit25));
            nls_panic_at(u_line, t133);
            nls_str_release(t133);
            nls_str_release(t132);
            nls_str_release(t131);
        }
    }
    nls_list_release(it128);
    int64_t t134 = nls_tv_ndim(u_t);
    int64_t u_n = t134;
    bool c135 = (u_nd < u_n);
    if (c135) {
        nls_str * t136 = nls_tv_shape_text(u_t);
        nls_str * t137 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit26), t136);
        nls_str * t138 = nls_str_concat(t137, ((nls_str *)&nls_rt_tensor_nls_lit27));
        nls_str * t139 = nls_str_from_int(u_n);
        nls_str * t140 = nls_str_concat(t138, t139);
        nls_str * t141 = nls_str_concat(t140, ((nls_str *)&nls_rt_tensor_nls_lit28));
        nls_str * t142 = nls_str_from_int(u_nd);
        nls_str * t143 = nls_str_concat(t141, t142);
        nls_panic_at(u_line, t143);
        nls_str_release(t143);
        nls_str_release(t142);
        nls_str_release(t141);
        nls_str_release(t140);
        nls_str_release(t139);
        nls_str_release(t138);
        nls_str_release(t137);
        nls_str_release(t136);
    }
    nls_tensor * t144 = nls_tv_view(u_t);
    nls_tensor * u_v = t144;
    int64_t u_lead = nls_sub(u_nd, u_n, 219);
    int64_t hi145 = u_nd;
    for (int64_t u_i = INT64_C(0); u_i < hi145; u_i++) {
        int64_t u_j = nls_sub(u_i, u_lead, 221);
        bool b146 = (u_j >= INT64_C(0));
        if (b146) {
            int64_t t147 = nls_tv_shape(u_t, u_j);
            b146 = (t147 != INT64_C(1));
        }
        bool b148 = b146;
        if (b148) {
            int64_t t149 = nls_tv_shape(u_t, u_j);
            int64_t t150 = (*(int64_t *)nls_list_at_t(u_shape, u_i, 222, sizeof(int64_t)));
            b148 = (t149 != t150);
        }
        bool c151 = b148;
        if (c151) {
            nls_str * t152 = nls_tv_shape_text(u_t);
            nls_str * t153 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit29), t152);
            nls_str * t154 = nls_str_concat(t153, ((nls_str *)&nls_rt_tensor_nls_lit30));
            nls_panic_at(u_line, t154);
            nls_str_release(t154);
            nls_str_release(t153);
            nls_str_release(t152);
        }
        bool b155 = (u_j < INT64_C(0));
        if (!b155) {
            int64_t t156 = nls_tv_shape(u_t, u_j);
            b155 = (t156 == INT64_C(1));
        }
        bool c157 = b155;
        if (c157) {
            int64_t t158 = (*(int64_t *)nls_list_at_t(u_shape, u_i, 226, sizeof(int64_t)));
            nls_tv_set_axis(u_v, u_i, t158, INT64_C(0));
        } else {
            int64_t t159 = (*(int64_t *)nls_list_at_t(u_shape, u_i, 228, sizeof(int64_t)));
            int64_t t160 = nls_tv_stride(u_t, u_j);
            nls_tv_set_axis(u_v, u_i, t159, t160);
        }
    }
    nls_tv_set_ndim(u_v, u_nd);
    int64_t t161 = nls_tv_count(u_t, u_shape, u_line);
    nls_tv_set_numel(u_v, t161);
    nls_tensor * ret162 = nls_t_retain(u_v);
    nls_t_release(u_v);
    return ret162;
    nls_t_release(u_v);
}
static int64_t nls_rt_tensor_f_times(int64_t u_a, int64_t u_b) {
    bool b163 = (u_b != INT64_C(0));
    if (b163) {
        b163 = (u_a > nls_div(INT64_C(9223372036854775807), u_b, 240));
    }
    bool c164 = b163;
    if (c164) {
        int64_t ret165 = INT64_C(9223372036854775807);
        return ret165;
    }
    int64_t ret166 = nls_mul(u_a, u_b, 241);
    return ret166;
}
static nls_tensor * nls_rt_tensor_f_view__shape(nls_tensor * u_t, nls_list * u_shape, bool u_copy_ok, nls_str * u_what, int64_t u_line) {
    int64_t t167 = nls_tv_numel(u_t);
    int64_t u_numel = t167;
    int64_t u_nd = ((int64_t)u_shape->len);
    int64_t u_known = INT64_C(1);
    bool u_zero = false;
    int64_t u_neg = INT64_C(-1);
    int64_t hi168 = u_nd;
    for (int64_t u_i = INT64_C(0); u_i < hi168; u_i++) {
        int64_t t169 = (*(int64_t *)nls_list_at_t(u_shape, u_i, 253, sizeof(int64_t)));
        int64_t u_x = t169;
        bool b170 = (u_x == INT64_C(-1));
        if (b170) {
            b170 = (u_neg < INT64_C(0));
        }
        bool c171 = b170;
        if (c171) {
            int64_t *p172 = &u_neg;
            *p172 = u_i;
        } else {
            bool c173 = (u_x < INT64_C(0));
            if (c173) {
                nls_str * t174 = nls_str_concat(u_what, ((nls_str *)&nls_rt_tensor_nls_lit31));
                nls_str * t175 = nls_str_from_int(u_x);
                nls_str * t176 = nls_str_concat(t174, t175);
                nls_str * t177 = nls_str_concat(t176, ((nls_str *)&nls_rt_tensor_nls_lit25));
                nls_panic_at(u_line, t177);
                nls_str_release(t177);
                nls_str_release(t176);
                nls_str_release(t175);
                nls_str_release(t174);
            }
            bool c178 = (u_x == INT64_C(0));
            if (c178) {
                bool *p179 = &u_zero;
                *p179 = true;
            }
            int64_t t180 = nls_rt_tensor_f_times(u_known, u_x);
            int64_t *p181 = &u_known;
            *p181 = t180;
        }
    }
    bool c182 = u_zero;
    if (c182) {
        int64_t v183 = INT64_C(0);
        int64_t *p184 = &u_known;
        *p184 = v183;
    }
    int64_t u_fill = INT64_C(0);
    bool c185 = (u_neg >= INT64_C(0));
    if (c185) {
        bool b186 = (u_known == INT64_C(0));
        if (!b186) {
            b186 = (nls_mod(u_numel, u_known, 265) != INT64_C(0));
        }
        bool c187 = b186;
        if (c187) {
            nls_str * t188 = nls_str_concat(u_what, ((nls_str *)&nls_rt_tensor_nls_lit32));
            nls_str * t189 = nls_str_from_int(u_numel);
            nls_str * t190 = nls_str_concat(t188, t189);
            nls_str * t191 = nls_str_concat(t190, ((nls_str *)&nls_rt_tensor_nls_lit33));
            nls_panic_at(u_line, t191);
            nls_str_release(t191);
            nls_str_release(t190);
            nls_str_release(t189);
            nls_str_release(t188);
        }
        int64_t v192 = nls_div(u_numel, u_known, 268);
        int64_t *p193 = &u_fill;
        *p193 = v192;
        int64_t v194 = nls_mul(u_known, u_fill, 269);
        int64_t *p195 = &u_known;
        *p195 = v194;
    }
    bool c196 = (u_known != u_numel);
    if (c196) {
        nls_str * t197 = nls_str_concat(u_what, ((nls_str *)&nls_rt_tensor_nls_lit34));
        nls_str * t198 = nls_tv_shape_text(u_t);
        nls_str * t199 = nls_str_concat(t197, t198);
        nls_str * t200 = nls_str_concat(t199, ((nls_str *)&nls_rt_tensor_nls_lit27));
        nls_str * t201 = nls_str_from_int(u_numel);
        nls_str * t202 = nls_str_concat(t200, t201);
        nls_str * t203 = nls_str_concat(t202, ((nls_str *)&nls_rt_tensor_nls_lit35));
        nls_str * t204 = nls_str_from_int(u_known);
        nls_str * t205 = nls_str_concat(t203, t204);
        nls_panic_at(u_line, t205);
        nls_str_release(t205);
        nls_str_release(t204);
        nls_str_release(t203);
        nls_str_release(t202);
        nls_str_release(t201);
        nls_str_release(t200);
        nls_str_release(t199);
        nls_str_release(t198);
        nls_str_release(t197);
    }
    nls_tensor * u_src = nls_t_retain(u_t);
    bool t206 = nls_t_is_contiguous(u_t, u_line);
    bool c207 = (!t206);
    if (c207) {
        bool c208 = (!u_copy_ok);
        if (c208) {
            nls_panic_at(u_line, ((nls_str *)&nls_rt_tensor_nls_lit36));
        }
        nls_tensor * t209 = nls_tv_clone(u_t, u_line);
        nls_tensor * v210 = t209;
        nls_tensor * *p211 = &u_src;
        nls_tensor * nv212 = v210;
        nls_t_release(*p211);
        *p211 = nv212;
    }
    nls_tensor * t213 = nls_tv_view(u_src);
    nls_tensor * u_v = t213;
    nls_tv_set_ndim(u_v, u_nd);
    int64_t u_step = INT64_C(1);
    int64_t u_i = nls_sub(u_nd, INT64_C(1), 283);
    for (;;) {
        bool c214 = (u_i >= INT64_C(0));
        if (!c214) break;
        int64_t u_x = u_fill;
        bool c215 = (u_i != u_neg);
        if (c215) {
            int64_t t216 = (*(int64_t *)nls_list_at_t(u_shape, u_i, 286, sizeof(int64_t)));
            int64_t *p217 = &u_x;
            *p217 = t216;
        }
        nls_tv_set_axis(u_v, u_i, u_x, u_step);
        bool c218 = (u_x != INT64_C(0));
        if (c218) {
            int64_t t219 = nls_rt_tensor_f_times(u_step, u_x);
            int64_t *p220 = &u_step;
            *p220 = t219;
        }
        int64_t v221 = INT64_C(1);
        int64_t *p222 = &u_i;
        *p222 = nls_sub(*p222, v221, 289);
    }
    nls_tensor * ret223 = nls_t_retain(u_v);
    nls_t_release(u_v);
    nls_t_release(u_src);
    return ret223;
    nls_t_release(u_v);
    nls_t_release(u_src);
}
static void nls_rt_tensor_f_too__many__axes(nls_list * u_shape, int64_t u_line) {
    int64_t t224 = nls_rt_tensor_f_max__axes();
    bool c225 = (((int64_t)u_shape->len) > t224);
    if (c225) {
        int64_t t226 = nls_rt_tensor_f_max__axes();
        nls_str * t227 = nls_str_from_int(t226);
        nls_str * t228 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit17), t227);
        nls_str * t229 = nls_str_concat(t228, ((nls_str *)&nls_rt_tensor_nls_lit18));
        nls_panic_at(u_line, t229);
        nls_str_release(t229);
        nls_str_release(t228);
        nls_str_release(t227);
    }
}
static nls_tensor * nls_t_reshape(nls_tensor * u_t, nls_list * u_shape, int64_t u_line) {
    nls_rt_tensor_f_too__many__axes(u_shape, u_line);
    nls_tensor * t230 = nls_rt_tensor_f_view__shape(u_t, u_shape, true, ((nls_str *)&nls_rt_tensor_nls_lit37), u_line);
    nls_tensor * ret231 = t230;
    return ret231;
}
static nls_tensor * nls_t_view(nls_tensor * u_t, nls_list * u_shape, int64_t u_line) {
    nls_rt_tensor_f_too__many__axes(u_shape, u_line);
    nls_tensor * t232 = nls_rt_tensor_f_view__shape(u_t, u_shape, false, ((nls_str *)&nls_rt_tensor_nls_lit38), u_line);
    nls_tensor * ret233 = t232;
    return ret233;
}
static nls_tensor * nls_t_flatten(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit39), u_line);
    nls_tensor * u_src = nls_t_retain(u_t);
    bool t234 = nls_t_is_contiguous(u_t, u_line);
    bool c235 = (!t234);
    if (c235) {
        nls_tensor * t236 = nls_tv_clone(u_t, u_line);
        nls_tensor * v237 = t236;
        nls_tensor * *p238 = &u_src;
        nls_tensor * nv239 = v237;
        nls_t_release(*p238);
        *p238 = nv239;
    }
    nls_tensor * t240 = nls_tv_view(u_src);
    nls_tensor * u_v = t240;
    nls_tv_set_ndim(u_v, INT64_C(1));
    int64_t t241 = nls_tv_numel(u_t);
    nls_tv_set_axis(u_v, INT64_C(0), t241, INT64_C(1));
    nls_tensor * ret242 = nls_t_retain(u_v);
    nls_t_release(u_v);
    nls_t_release(u_src);
    return ret242;
    nls_t_release(u_v);
    nls_t_release(u_src);
}
static nls_tensor * nls_t_full_f(nls_list * u_shape, double u_v, int64_t u_dtype, int64_t u_line) {
    bool t243 = nls_tv_plus_zero(u_v);
    bool u_zero = t243;
    nls_tensor * t244 = nls_tv_new_shape(u_dtype, u_shape, u_zero, u_line);
    nls_tensor * u_t = t244;
    bool c245 = (!u_zero);
    if (c245) {
        nls_tv_fill_f(u_t, u_v, u_line);
    }
    nls_tensor * ret246 = nls_t_retain(u_t);
    nls_t_release(u_t);
    return ret246;
    nls_t_release(u_t);
}
static nls_tensor * nls_t_full_i(nls_list * u_shape, int64_t u_v, int64_t u_dtype, int64_t u_line) {
    nls_tensor * t247 = nls_tv_new_shape(u_dtype, u_shape, (u_v == INT64_C(0)), u_line);
    nls_tensor * u_t = t247;
    bool c248 = (u_v != INT64_C(0));
    if (c248) {
        nls_tv_fill_i(u_t, u_v, u_line);
    }
    nls_tensor * ret249 = nls_t_retain(u_t);
    nls_t_release(u_t);
    return ret249;
    nls_t_release(u_t);
}
static nls_tensor * nls_t_arange_f(double u_start, double u_end, double u_step, int64_t u_dtype, int64_t u_line) {
    bool t250 = nls_tv_low_type(u_dtype);
    bool c251 = t250;
    if (c251) {
        int64_t t252 = nls_tv_make_type(u_dtype);
        nls_tensor * t253 = nls_t_arange_f(u_start, u_end, u_step, t252, u_line);
        nls_tensor * t254 = nls_tv_down(t253, u_dtype, u_line);
        nls_tensor * ret255 = t254;
        nls_t_release(t253);
        return ret255;
    }
    bool b256 = (u_step == 0.0);
    if (!b256) {
        b256 = (u_step != u_step);
    }
    bool b257 = b256;
    if (!b257) {
        b257 = (u_start != u_start);
    }
    bool b258 = b257;
    if (!b258) {
        b258 = (u_end != u_end);
    }
    bool c259 = b258;
    if (c259) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_tensor_nls_lit40));
    }
    double u_cnt = ceil(((u_end - u_start) / u_step));
    bool c260 = (u_cnt < 0.0);
    if (c260) {
        double *p261 = &u_cnt;
        *p261 = 0.0;
    }
    bool c262 = (u_cnt > ((double)((int64_t)((uint64_t)(INT64_C(1)) << 40))));
    if (c262) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_tensor_nls_lit41));
    }
    int64_t u_n = ((int64_t)((uint64_t)(INT64_C(1)) << 63));
    bool c263 = (u_cnt == u_cnt);
    if (c263) {
        int64_t t264 = nls_f2i(u_cnt, 349);
        int64_t *p265 = &u_n;
        *p265 = t264;
    }
    nls_tensor * t266 = nls_tv_new_line(u_dtype, u_n, u_line);
    nls_tensor * u_t = t266;
    int64_t hi267 = u_n;
    for (int64_t u_i = INT64_C(0); u_i < hi267; u_i++) {
        nls_tv_store_f(u_t, u_i, (u_start + (((double)u_i) * u_step)));
    }
    nls_tensor * ret268 = nls_t_retain(u_t);
    nls_t_release(u_t);
    return ret268;
    nls_t_release(u_t);
}
static nls_tensor * nls_t_arange_i(int64_t u_start, int64_t u_end, int64_t u_step, int64_t u_dtype, int64_t u_line) {
    bool t269 = nls_tv_low_type(u_dtype);
    bool c270 = t269;
    if (c270) {
        int64_t t271 = nls_tv_make_type(u_dtype);
        nls_tensor * t272 = nls_t_arange_i(u_start, u_end, u_step, t271, u_line);
        nls_tensor * t273 = nls_tv_down(t272, u_dtype, u_line);
        nls_tensor * ret274 = t273;
        nls_t_release(t272);
        return ret274;
    }
    bool c275 = (u_step == INT64_C(0));
    if (c275) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_tensor_nls_lit40));
    }
    int64_t t276 = nls_tv_arange_count_i(u_start, u_end, u_step, u_line);
    int64_t u_n = t276;
    nls_tensor * t277 = nls_tv_new_line(u_dtype, u_n, u_line);
    nls_tensor * u_t = t277;
    bool c278 = (u_n > INT64_C(0));
    if (c278) {
        int64_t u_x = u_start;
        nls_tv_store_i(u_t, INT64_C(0), u_x, u_line);
        int64_t hi279 = u_n;
        for (int64_t u_i = INT64_C(1); u_i < hi279; u_i++) {
            int64_t *p280 = &u_x;
            *p280 = nls_add(*p280, u_step, 366);
            nls_tv_store_i(u_t, u_i, u_x, u_line);
        }
    }
    nls_tensor * ret281 = nls_t_retain(u_t);
    nls_t_release(u_t);
    return ret281;
    nls_t_release(u_t);
}
static nls_tensor * nls_t_linspace(double u_a, double u_b, int64_t u_n, int64_t u_dtype, int64_t u_line) {
    bool t282 = nls_tv_low_type(u_dtype);
    bool c283 = t282;
    if (c283) {
        int64_t t284 = nls_tv_make_type(u_dtype);
        nls_tensor * t285 = nls_t_linspace(u_a, u_b, u_n, t284, u_line);
        nls_tensor * t286 = nls_tv_down(t285, u_dtype, u_line);
        nls_tensor * ret287 = t286;
        nls_t_release(t285);
        return ret287;
    }
    bool c288 = (u_n < INT64_C(0));
    if (c288) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_tensor_nls_lit42));
    }
    nls_tensor * t289 = nls_tv_new_line(u_dtype, u_n, u_line);
    nls_tensor * u_t = t289;
    bool c290 = (u_n > INT64_C(1));
    if (c290) {
        double u_step = ((u_b - u_a) / ((double)nls_sub(u_n, INT64_C(1), 381)));
        int64_t hi291 = nls_sub(u_n, INT64_C(1), 382);
        for (int64_t u_i = INT64_C(0); u_i < hi291; u_i++) {
            nls_tv_store_f(u_t, u_i, (u_a + (((double)u_i) * u_step)));
        }
        nls_tv_store_f(u_t, nls_sub(u_n, INT64_C(1), 383), u_b);
    } else {
        bool c292 = (u_n == INT64_C(1));
        if (c292) {
            nls_tv_store_f(u_t, INT64_C(0), (u_a + 0.0));
        }
    }
    nls_tensor * ret293 = nls_t_retain(u_t);
    nls_t_release(u_t);
    return ret293;
    nls_t_release(u_t);
}
static nls_tensor * nls_t_eye(int64_t u_n, int64_t u_dtype, int64_t u_line) {
    bool t294 = nls_tv_low_type(u_dtype);
    bool c295 = t294;
    if (c295) {
        int64_t t296 = nls_tv_make_type(u_dtype);
        nls_tensor * t297 = nls_t_eye(u_n, t296, u_line);
        nls_tensor * t298 = nls_tv_down(t297, u_dtype, u_line);
        nls_tensor * ret299 = t298;
        nls_t_release(t297);
        return ret299;
    }
    nls_tensor * t300 = nls_tv_new_square(u_dtype, u_n, u_line);
    nls_tensor * u_t = t300;
    bool t301 = nls_tv_float(u_t);
    bool c302 = t301;
    if (c302) {
        int64_t hi303 = u_n;
        for (int64_t u_i = INT64_C(0); u_i < hi303; u_i++) {
            nls_tv_store_f(u_t, nls_add(nls_mul(u_i, u_n, 395), u_i, 395), 1.0);
        }
    } else {
        int64_t hi304 = u_n;
        for (int64_t u_i = INT64_C(0); u_i < hi304; u_i++) {
            nls_tv_store_i(u_t, nls_add(nls_mul(u_i, u_n, 397), u_i, 397), INT64_C(1), u_line);
        }
    }
    nls_tensor * ret305 = nls_t_retain(u_t);
    nls_t_release(u_t);
    return ret305;
    nls_t_release(u_t);
}
static int64_t nls_t_ndim(nls_tensor * u_t, int64_t u_line) {
    int64_t t306 = nls_tv_ndim(u_t);
    int64_t ret307 = t306;
    return ret307;
}
static int64_t nls_t_numel(nls_tensor * u_t, int64_t u_line) {
    int64_t t308 = nls_tv_numel(u_t);
    int64_t ret309 = t308;
    return ret309;
}
static int64_t nls_t_len(nls_tensor * u_t, int64_t u_line) {
    int64_t t310 = nls_tv_ndim(u_t);
    bool c311 = (t310 == INT64_C(0));
    if (c311) {
        nls_panic_at(u_line, ((nls_str *)&nls_rt_tensor_nls_lit43));
    }
    int64_t t312 = nls_tv_shape(u_t, INT64_C(0));
    int64_t ret313 = t312;
    return ret313;
}
static nls_list * nls_t_shape(nls_tensor * u_t, int64_t u_line) {
    nls_list * t314 = nls_list_new(sizeof(int64_t), NULL);
    nls_list * u_out = t314;
    int64_t t315 = nls_tv_ndim(u_t);
    int64_t hi316 = t315;
    for (int64_t u_i = INT64_C(0); u_i < hi316; u_i++) {
        int64_t t317 = nls_tv_shape(u_t, u_i);
        { int64_t e318 = t317; nls_list_push_t(u_out, &e318, sizeof(int64_t)); }
    }
    nls_list * ret319 = nls_list_retain(u_out);
    nls_list_release(u_out);
    return ret319;
    nls_list_release(u_out);
}
static nls_list * nls_t_strides(nls_tensor * u_t, int64_t u_line) {
    nls_list * t320 = nls_list_new(sizeof(int64_t), NULL);
    nls_list * u_out = t320;
    int64_t t321 = nls_tv_ndim(u_t);
    int64_t hi322 = t321;
    for (int64_t u_i = INT64_C(0); u_i < hi322; u_i++) {
        int64_t t323 = nls_tv_stride(u_t, u_i);
        { int64_t e324 = t323; nls_list_push_t(u_out, &e324, sizeof(int64_t)); }
    }
    nls_list * ret325 = nls_list_retain(u_out);
    nls_list_release(u_out);
    return ret325;
    nls_list_release(u_out);
}
static nls_str * nls_rt_tensor_f_dtype__name(int64_t u_d) {
    bool c326 = (u_d == INT64_C(0));
    if (c326) {
        nls_str * ret327 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit44));
        return ret327;
    }
    bool c328 = (u_d == INT64_C(1));
    if (c328) {
        nls_str * ret329 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit45));
        return ret329;
    }
    bool c330 = (u_d == INT64_C(2));
    if (c330) {
        nls_str * ret331 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit46));
        return ret331;
    }
    bool c332 = (u_d == INT64_C(3));
    if (c332) {
        nls_str * ret333 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit47));
        return ret333;
    }
    bool c334 = (u_d == INT64_C(4));
    if (c334) {
        nls_str * ret335 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit48));
        return ret335;
    }
    bool c336 = (u_d == INT64_C(5));
    if (c336) {
        nls_str * ret337 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit49));
        return ret337;
    }
    bool c338 = (u_d == INT64_C(6));
    if (c338) {
        nls_str * ret339 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit50));
        return ret339;
    }
    bool c340 = (u_d == INT64_C(7));
    if (c340) {
        nls_str * ret341 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit51));
        return ret341;
    }
    bool c342 = (u_d == INT64_C(8));
    if (c342) {
        nls_str * ret343 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit52));
        return ret343;
    }
    bool c344 = (u_d == INT64_C(9));
    if (c344) {
        nls_str * ret345 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit53));
        return ret345;
    }
    bool c346 = (u_d == INT64_C(10));
    if (c346) {
        nls_str * ret347 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit54));
        return ret347;
    }
    nls_str * ret348 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit55));
    return ret348;
}
static nls_str * nls_t_dtype(nls_tensor * u_t, int64_t u_line) {
    int64_t t349 = nls_tv_dtype(u_t);
    nls_str * t350 = nls_rt_tensor_f_dtype__name(t349);
    nls_str * ret351 = t350;
    return ret351;
}
static nls_str * nls_t_device(nls_tensor * u_t, int64_t u_line) {
    int64_t t352 = nls_tv_gpu(u_t);
    int64_t u_g = t352;
    bool c353 = (u_g < INT64_C(0));
    if (c353) {
        nls_str * ret354 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit56));
        return ret354;
    }
    nls_str * t355 = nls_str_from_int(u_g);
    nls_str * t356 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit57), t355);
    nls_str * ret357 = t356;
    nls_str_release(t355);
    return ret357;
}
static bool nls_rt_tensor_f_same__shape(nls_tensor * u_a, nls_tensor * u_b) {
    int64_t t358 = nls_tv_ndim(u_a);
    int64_t u_n = t358;
    int64_t t359 = nls_tv_ndim(u_b);
    bool c360 = (u_n != t359);
    if (c360) {
        bool ret361 = false;
        return ret361;
    }
    int64_t hi362 = u_n;
    for (int64_t u_i = INT64_C(0); u_i < hi362; u_i++) {
        int64_t t363 = nls_tv_shape(u_a, u_i);
        int64_t t364 = nls_tv_shape(u_b, u_i);
        bool c365 = (t363 != t364);
        if (c365) {
            bool ret366 = false;
            return ret366;
        }
    }
    bool ret367 = true;
    return ret367;
}
static bool nls_t_equal(nls_tensor * u_a, nls_tensor * u_b, int64_t u_line) {
    nls_tv_cpu(u_a, ((nls_str *)&nls_rt_tensor_nls_lit58), u_line);
    nls_tv_cpu(u_b, ((nls_str *)&nls_rt_tensor_nls_lit58), u_line);
    bool t368 = nls_rt_tensor_f_same__shape(u_a, u_b);
    bool c369 = (!t368);
    if (c369) {
        bool ret370 = false;
        return ret370;
    }
    bool t371 = nls_tv_low(u_a);
    bool c372 = t371;
    if (c372) {
        nls_tensor * t373 = nls_tv_up(u_a);
        nls_tensor * t374 = nls_tv_up(u_b);
        bool t375 = nls_t_equal(t373, t374, u_line);
        bool ret376 = t375;
        nls_t_release(t374);
        nls_t_release(t373);
        return ret376;
    }
    nls_tensor * t377 = nls_tv_contig(u_a, u_line);
    nls_tensor * u_x = t377;
    nls_tensor * t378 = nls_tv_contig(u_b, u_line);
    nls_tensor * u_y = t378;
    int64_t t379 = nls_tv_numel(u_a);
    int64_t u_n = t379;
    bool t380 = nls_tv_float(u_a);
    bool c381 = t380;
    if (c381) {
        int64_t hi382 = u_n;
        for (int64_t u_i = INT64_C(0); u_i < hi382; u_i++) {
            double t383 = nls_tv_flat_f(u_x, u_i);
            double t384 = nls_tv_flat_f(u_y, u_i);
            bool c385 = (t383 != t384);
            if (c385) {
                bool ret386 = false;
                nls_t_release(u_y);
                nls_t_release(u_x);
                return ret386;
            }
        }
    } else {
        int64_t hi387 = u_n;
        for (int64_t u_i = INT64_C(0); u_i < hi387; u_i++) {
            int64_t t388 = nls_tv_flat_i(u_x, u_i);
            int64_t t389 = nls_tv_flat_i(u_y, u_i);
            bool c390 = (t388 != t389);
            if (c390) {
                bool ret391 = false;
                nls_t_release(u_y);
                nls_t_release(u_x);
                return ret391;
            }
        }
    }
    bool ret392 = true;
    nls_t_release(u_y);
    nls_t_release(u_x);
    return ret392;
    nls_t_release(u_y);
    nls_t_release(u_x);
}
static bool nls_t_allclose(nls_tensor * u_a, nls_tensor * u_b, double u_rtol, double u_atol, int64_t u_line) {
    nls_tv_cpu(u_a, ((nls_str *)&nls_rt_tensor_nls_lit59), u_line);
    nls_tv_cpu(u_b, ((nls_str *)&nls_rt_tensor_nls_lit59), u_line);
    bool t393 = nls_tv_low(u_a);
    bool c394 = t393;
    if (c394) {
        nls_tensor * t395 = nls_tv_up(u_a);
        nls_tensor * t396 = nls_tv_up(u_b);
        bool t397 = nls_t_allclose(t395, t396, u_rtol, u_atol, u_line);
        bool ret398 = t397;
        nls_t_release(t396);
        nls_t_release(t395);
        return ret398;
    }
    nls_tensor * t399 = nls_tv_spread(u_a, u_b, u_line);
    nls_tensor * u_x = t399;
    nls_tensor * t400 = nls_tv_spread(u_b, u_a, u_line);
    nls_tensor * u_y = t400;
    int64_t t401 = nls_tv_numel(u_x);
    int64_t hi402 = t401;
    for (int64_t u_i = INT64_C(0); u_i < hi402; u_i++) {
        double t403 = nls_tv_flat_f(u_x, u_i);
        double u_p = t403;
        double t404 = nls_tv_flat_f(u_y, u_i);
        double u_q = t404;
        bool b405 = (fabs((u_p - u_q)) <= (u_atol + (u_rtol * fabs(u_q))));
        if (!b405) {
            b405 = (u_p == u_q);
        }
        bool c406 = (!b405);
        if (c406) {
            bool ret407 = false;
            nls_t_release(u_y);
            nls_t_release(u_x);
            return ret407;
        }
    }
    bool ret408 = true;
    nls_t_release(u_y);
    nls_t_release(u_x);
    return ret408;
    nls_t_release(u_y);
    nls_t_release(u_x);
}
static void nls_rt_tensor_f_empty__reduce(nls_str * u_what, int64_t u_line) {
    nls_str * t409 = nls_str_concat(u_what, ((nls_str *)&nls_rt_tensor_nls_lit60));
    nls_panic_at(u_line, t409);
    nls_str_release(t409);
}
static int64_t nls_rt_tensor_f_place(nls_tensor * u_t, int64_t u_at) {
    int64_t u_pos = INT64_C(0);
    int64_t u_rest = u_at;
    int64_t t410 = nls_tv_ndim(u_t);
    int64_t u_a = nls_sub(t410, INT64_C(1), 504);
    for (;;) {
        bool c411 = (u_a >= INT64_C(0));
        if (!c411) break;
        int64_t t412 = nls_tv_shape(u_t, u_a);
        int64_t u_n = t412;
        int64_t t413 = nls_tv_stride(u_t, u_a);
        int64_t v414 = nls_mul(nls_mod(u_rest, u_n, 507), t413, 507);
        int64_t *p415 = &u_pos;
        *p415 = nls_add(*p415, v414, 507);
        int64_t v416 = nls_div(u_rest, u_n, 508);
        int64_t *p417 = &u_rest;
        *p417 = v416;
        int64_t v418 = INT64_C(1);
        int64_t *p419 = &u_a;
        *p419 = nls_sub(*p419, v418, 509);
    }
    int64_t ret420 = u_pos;
    return ret420;
}
static int64_t nls_rt_tensor_f_extreme__at(nls_tensor * u_t, bool u_smallest, int64_t u_line) {
    int64_t t421 = nls_tv_ndim(u_t);
    int64_t u_nd = t421;
    int64_t t422 = nls_tv_numel(u_t);
    int64_t u_total = t422;
    int64_t u_len = u_total;
    int64_t u_step = INT64_C(1);
    bool b423 = (u_nd > INT64_C(0));
    if (b423) {
        bool t424 = nls_t_is_contiguous(u_t, u_line);
        b423 = (!t424);
    }
    bool c425 = b423;
    if (c425) {
        int64_t t426 = nls_tv_shape(u_t, nls_sub(u_nd, INT64_C(1), 523));
        int64_t *p427 = &u_len;
        *p427 = t426;
        int64_t t428 = nls_tv_stride(u_t, nls_sub(u_nd, INT64_C(1), 524));
        int64_t *p429 = &u_step;
        *p429 = t428;
    }
    nls_list * t430 = nls_list_new(sizeof(int64_t), NULL);
    nls_list * u_idx = t430;
    int64_t hi431 = u_nd;
    for (int64_t u_i = INT64_C(0); u_i < hi431; u_i++) {
        { int64_t e432 = INT64_C(0); nls_list_push_t(u_idx, &e432, sizeof(int64_t)); }
    }
    bool t433 = nls_tv_float(u_t);
    bool u_fl = t433;
    double u_bf = 0.0;
    int64_t u_bi = INT64_C(0);
    bool c434 = u_fl;
    if (c434) {
        double t435 = nls_tv_flat_f(u_t, INT64_C(0));
        double *p436 = &u_bf;
        *p436 = t435;
        bool c437 = (u_bf != u_bf);
        if (c437) {
            int64_t ret438 = INT64_C(0);
            nls_list_release(u_idx);
            return ret438;
        }
    } else {
        int64_t t439 = nls_tv_flat_i(u_t, INT64_C(0));
        int64_t *p440 = &u_bi;
        *p440 = t439;
    }
    int64_t u_at = INT64_C(0);
    int64_t u_base = INT64_C(0);
    int64_t u_r = INT64_C(0);
    for (;;) {
        bool c441 = (u_r < u_total);
        if (!c441) break;
        bool b442 = u_fl;
        if (b442) {
            b442 = u_smallest;
        }
        bool c443 = b442;
        if (c443) {
            int64_t hi444 = u_len;
            for (int64_t u_k = INT64_C(0); u_k < hi444; u_k++) {
                double t445 = nls_tv_flat_f(u_t, nls_add(u_base, nls_mul(u_k, u_step, 543), 543));
                double u_v = t445;
                bool c446 = (u_v != u_v);
                if (c446) {
                    int64_t ret447 = nls_add(u_r, u_k, 544);
                    nls_list_release(u_idx);
                    return ret447;
                }
                bool c448 = (u_v < u_bf);
                if (c448) {
                    double *p449 = &u_bf;
                    *p449 = u_v;
                    int64_t v450 = nls_add(u_r, u_k, 545);
                    int64_t *p451 = &u_at;
                    *p451 = v450;
                }
            }
        } else {
            bool c452 = u_fl;
            if (c452) {
                int64_t hi453 = u_len;
                for (int64_t u_k = INT64_C(0); u_k < hi453; u_k++) {
                    double t454 = nls_tv_flat_f(u_t, nls_add(u_base, nls_mul(u_k, u_step, 549), 549));
                    double u_v = t454;
                    bool c455 = (u_v != u_v);
                    if (c455) {
                        int64_t ret456 = nls_add(u_r, u_k, 550);
                        nls_list_release(u_idx);
                        return ret456;
                    }
                    bool c457 = (u_v > u_bf);
                    if (c457) {
                        double *p458 = &u_bf;
                        *p458 = u_v;
                        int64_t v459 = nls_add(u_r, u_k, 551);
                        int64_t *p460 = &u_at;
                        *p460 = v459;
                    }
                }
            } else {
                bool c461 = u_smallest;
                if (c461) {
                    int64_t hi462 = u_len;
                    for (int64_t u_k = INT64_C(0); u_k < hi462; u_k++) {
                        int64_t t463 = nls_tv_flat_i(u_t, nls_add(u_base, nls_mul(u_k, u_step, 555), 555));
                        int64_t u_v = t463;
                        bool c464 = (u_v < u_bi);
                        if (c464) {
                            int64_t *p465 = &u_bi;
                            *p465 = u_v;
                            int64_t v466 = nls_add(u_r, u_k, 556);
                            int64_t *p467 = &u_at;
                            *p467 = v466;
                        }
                    }
                } else {
                    int64_t hi468 = u_len;
                    for (int64_t u_k = INT64_C(0); u_k < hi468; u_k++) {
                        int64_t t469 = nls_tv_flat_i(u_t, nls_add(u_base, nls_mul(u_k, u_step, 560), 560));
                        int64_t u_v = t469;
                        bool c470 = (u_v > u_bi);
                        if (c470) {
                            int64_t *p471 = &u_bi;
                            *p471 = u_v;
                            int64_t v472 = nls_add(u_r, u_k, 561);
                            int64_t *p473 = &u_at;
                            *p473 = v472;
                        }
                    }
                }
            }
        }
        int64_t *p474 = &u_r;
        *p474 = nls_add(*p474, u_len, 564);
        int64_t u_a = nls_sub(u_nd, INT64_C(2), 565);
        for (;;) {
            bool c475 = (u_a >= INT64_C(0));
            if (!c475) break;
            int64_t t476 = (*(int64_t *)nls_list_at_t(u_idx, u_a, 567, sizeof(int64_t)));
            int64_t v477 = nls_add(t476, INT64_C(1), 567);
            int64_t *p478 = &(*(int64_t *)nls_list_at_t(u_idx, u_a, 567, sizeof(int64_t)));
            *p478 = v477;
            int64_t t479 = nls_tv_stride(u_t, u_a);
            int64_t *p480 = &u_base;
            *p480 = nls_add(*p480, t479, 568);
            int64_t t481 = (*(int64_t *)nls_list_at_t(u_idx, u_a, 569, sizeof(int64_t)));
            int64_t t482 = nls_tv_shape(u_t, u_a);
            bool c483 = (t481 < t482);
            if (c483) {
                break;
            }
            int64_t t484 = (*(int64_t *)nls_list_at_t(u_idx, u_a, 570, sizeof(int64_t)));
            int64_t t485 = nls_tv_stride(u_t, u_a);
            int64_t v486 = nls_mul(t484, t485, 570);
            int64_t *p487 = &u_base;
            *p487 = nls_sub(*p487, v486, 570);
            int64_t v488 = INT64_C(0);
            int64_t *p489 = &(*(int64_t *)nls_list_at_t(u_idx, u_a, 571, sizeof(int64_t)));
            *p489 = v488;
            int64_t v490 = INT64_C(1);
            int64_t *p491 = &u_a;
            *p491 = nls_sub(*p491, v490, 572);
        }
    }
    int64_t ret492 = u_at;
    nls_list_release(u_idx);
    return ret492;
    nls_list_release(u_idx);
}
static double nls_rt_tensor_f_extreme__f(nls_tensor * u_t, bool u_smallest, nls_str * u_what, int64_t u_line) {
    bool t493 = nls_tv_low(u_t);
    bool c494 = t493;
    if (c494) {
        nls_tensor * t495 = nls_tv_up(u_t);
        double t496 = nls_rt_tensor_f_extreme__f(t495, u_smallest, u_what, u_line);
        double ret497 = t496;
        nls_t_release(t495);
        return ret497;
    }
    int64_t t498 = nls_tv_numel(u_t);
    bool c499 = (t498 == INT64_C(0));
    if (c499) {
        nls_rt_tensor_f_empty__reduce(u_what, u_line);
    }
    int64_t t500 = nls_rt_tensor_f_extreme__at(u_t, u_smallest, u_line);
    int64_t t501 = nls_rt_tensor_f_place(u_t, t500);
    double t502 = nls_tv_flat_f(u_t, t501);
    double ret503 = t502;
    return ret503;
}
static int64_t nls_rt_tensor_f_extreme__i(nls_tensor * u_t, bool u_smallest, nls_str * u_what, int64_t u_line) {
    bool t504 = nls_tv_low(u_t);
    bool c505 = t504;
    if (c505) {
        nls_tensor * t506 = nls_tv_up(u_t);
        int64_t t507 = nls_rt_tensor_f_extreme__i(t506, u_smallest, u_what, u_line);
        int64_t ret508 = t507;
        nls_t_release(t506);
        return ret508;
    }
    int64_t t509 = nls_tv_numel(u_t);
    bool c510 = (t509 == INT64_C(0));
    if (c510) {
        nls_rt_tensor_f_empty__reduce(u_what, u_line);
    }
    int64_t t511 = nls_rt_tensor_f_extreme__at(u_t, u_smallest, u_line);
    int64_t t512 = nls_rt_tensor_f_place(u_t, t511);
    int64_t t513 = nls_tv_flat_i(u_t, t512);
    int64_t ret514 = t513;
    return ret514;
}
static double nls_t_max_f(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit61), u_line);
    double t515 = nls_rt_tensor_f_extreme__f(u_t, false, ((nls_str *)&nls_rt_tensor_nls_lit62), u_line);
    double ret516 = t515;
    return ret516;
}
static int64_t nls_t_max_i(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit63), u_line);
    int64_t t517 = nls_rt_tensor_f_extreme__i(u_t, false, ((nls_str *)&nls_rt_tensor_nls_lit62), u_line);
    int64_t ret518 = t517;
    return ret518;
}
static double nls_t_min_f(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit64), u_line);
    double t519 = nls_rt_tensor_f_extreme__f(u_t, true, ((nls_str *)&nls_rt_tensor_nls_lit65), u_line);
    double ret520 = t519;
    return ret520;
}
static int64_t nls_t_min_i(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit66), u_line);
    int64_t t521 = nls_rt_tensor_f_extreme__i(u_t, true, ((nls_str *)&nls_rt_tensor_nls_lit65), u_line);
    int64_t ret522 = t521;
    return ret522;
}
static int64_t nls_t_argmax(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit67), u_line);
    bool t523 = nls_tv_low(u_t);
    bool c524 = t523;
    if (c524) {
        nls_tensor * t525 = nls_tv_up(u_t);
        int64_t t526 = nls_t_argmax(t525, u_line);
        int64_t ret527 = t526;
        nls_t_release(t525);
        return ret527;
    }
    int64_t t528 = nls_tv_numel(u_t);
    bool c529 = (t528 == INT64_C(0));
    if (c529) {
        nls_rt_tensor_f_empty__reduce(((nls_str *)&nls_rt_tensor_nls_lit67), u_line);
    }
    int64_t t530 = nls_rt_tensor_f_extreme__at(u_t, false, u_line);
    int64_t ret531 = t530;
    return ret531;
}
static double nls_t_mean_f(nls_tensor * u_t, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit68), u_line);
    int64_t t532 = nls_tv_numel(u_t);
    int64_t u_n = t532;
    bool c533 = (u_n == INT64_C(0));
    if (c533) {
        double u_z = 0.0;
        double ret534 = (u_z / u_z);
        return ret534;
    }
    double t535 = nls_t_sum_f(u_t, u_line);
    double ret536 = (t535 / ((double)u_n));
    return ret536;
}
static nls_str * nls_rt_tensor_f_reduce__name(int64_t u_op) {
    int64_t t537 = nls_rt_tensor_f_r__max();
    bool c538 = (u_op == t537);
    if (c538) {
        nls_str * ret539 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit62));
        return ret539;
    }
    int64_t t540 = nls_rt_tensor_f_r__min();
    bool c541 = (u_op == t540);
    if (c541) {
        nls_str * ret542 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit65));
        return ret542;
    }
    nls_str * ret543 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit67));
    return ret543;
}
static int64_t nls_rt_tensor_f_place__without(nls_tensor * u_t, int64_t u_a, int64_t u_e) {
    int64_t u_pos = INT64_C(0);
    int64_t u_rest = u_e;
    int64_t t544 = nls_tv_ndim(u_t);
    int64_t u_i = nls_sub(t544, INT64_C(1), 642);
    for (;;) {
        bool c545 = (u_i >= INT64_C(0));
        if (!c545) break;
        bool c546 = (u_i != u_a);
        if (c546) {
            int64_t t547 = nls_tv_shape(u_t, u_i);
            int64_t u_n = t547;
            int64_t t548 = nls_tv_stride(u_t, u_i);
            int64_t v549 = nls_mul(nls_mod(u_rest, u_n, 646), t548, 646);
            int64_t *p550 = &u_pos;
            *p550 = nls_add(*p550, v549, 646);
            int64_t v551 = nls_div(u_rest, u_n, 647);
            int64_t *p552 = &u_rest;
            *p552 = v551;
        }
        int64_t v553 = INT64_C(1);
        int64_t *p554 = &u_i;
        *p554 = nls_sub(*p554, v553, 649);
    }
    int64_t ret555 = u_pos;
    return ret555;
}
static nls_tensor * nls_rt_tensor_f_reduce__axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_op, int64_t u_line) {
    bool t556 = nls_tv_low(u_t);
    bool c557 = t556;
    if (c557) {
        nls_tensor * t558 = nls_tv_up(u_t);
        nls_tensor * t559 = nls_rt_tensor_f_reduce__axis(t558, u_axis, u_keep, u_op, u_line);
        nls_tensor * u_r = t559;
        nls_t_release(t558);
        int64_t t560 = nls_rt_tensor_f_r__argmax();
        bool c561 = (u_op == t560);
        if (c561) {
            nls_tensor * ret562 = nls_t_retain(u_r);
            nls_t_release(u_r);
            return ret562;
        }
        int64_t t563 = nls_tv_dtype(u_t);
        nls_tensor * t564 = nls_tv_down(u_r, t563, u_line);
        nls_tensor * ret565 = t564;
        nls_t_release(u_r);
        return ret565;
        nls_t_release(u_r);
    }
    int64_t t566 = nls_tv_axis(u_t, u_axis, INT64_C(0), u_line);
    int64_t u_a = t566;
    int64_t t567 = nls_tv_shape(u_t, u_a);
    int64_t u_n = t567;
    int64_t t568 = nls_rt_tensor_f_r__sum();
    bool b569 = (u_op != t568);
    if (b569) {
        b569 = (u_n == INT64_C(0));
    }
    bool c570 = b569;
    if (c570) {
        nls_str * t571 = nls_rt_tensor_f_reduce__name(u_op);
        nls_str * t572 = nls_str_concat(t571, ((nls_str *)&nls_rt_tensor_nls_lit69));
        nls_panic_at(u_line, t572);
        nls_str_release(t572);
        nls_str_release(t571);
    }
    int64_t t573 = nls_tv_dtype(u_t);
    int64_t u_dt = t573;
    int64_t t574 = nls_rt_tensor_f_r__argmax();
    bool c575 = (u_op == t574);
    if (c575) {
        int64_t v576 = INT64_C(3);
        int64_t *p577 = &u_dt;
        *p577 = v576;
    }
    int64_t t578 = nls_rt_tensor_f_r__sum();
    nls_tensor * t579 = nls_tv_new_without(u_t, u_a, u_dt, (u_op == t578), u_line);
    nls_tensor * u_out = t579;
    int64_t t580 = nls_tv_ndim(u_t);
    int64_t u_nd = t580;
    int64_t t581 = nls_tv_stride(u_t, u_a);
    bool b582 = (t581 == INT64_C(1));
    if (!b582) {
        b582 = (u_n == INT64_C(1));
    }
    bool u_inner = b582;
    int64_t hi583 = u_nd;
    for (int64_t u_i = INT64_C(0); u_i < hi583; u_i++) {
        bool b584 = (u_i != u_a);
        if (b584) {
            int64_t t585 = nls_tv_stride(u_t, u_i);
            b584 = (t585 == INT64_C(1));
        }
        bool b586 = b584;
        if (b586) {
            int64_t t587 = nls_tv_shape(u_t, u_i);
            b586 = (t587 > INT64_C(1));
        }
        bool c588 = b586;
        if (c588) {
            bool *p589 = &u_inner;
            *p589 = false;
        }
    }
    int64_t t590 = nls_rt_tensor_f_r__argmax();
    bool b591 = (u_op != t590);
    if (b591) {
        b591 = (!u_inner);
    }
    bool b592 = b591;
    if (b592) {
        b592 = (u_n > INT64_C(0));
    }
    bool c593 = b592;
    if (c593) {
        int64_t t594 = nls_rt_tensor_f_op__add();
        int64_t u_with = t594;
        int64_t t595 = nls_rt_tensor_f_r__sum();
        bool c596 = (u_op == t595);
        if (c596) {
            nls_tensor * t597 = nls_t_select(u_t, u_a, INT64_C(0), u_line);
            nls_tv_combine(u_with, u_out, u_out, t597, u_line);
            nls_t_release(t597);
        } else {
            nls_tensor * t598 = nls_t_select(u_t, u_a, INT64_C(0), u_line);
            nls_tv_copy_into(u_out, t598, u_line);
            nls_t_release(t598);
            int64_t t599 = nls_rt_tensor_f_op__max();
            int64_t *p600 = &u_with;
            *p600 = t599;
            int64_t t601 = nls_rt_tensor_f_r__min();
            bool c602 = (u_op == t601);
            if (c602) {
                int64_t t603 = nls_rt_tensor_f_op__min();
                int64_t *p604 = &u_with;
                *p604 = t603;
            }
        }
        int64_t hi605 = u_n;
        for (int64_t u_k = INT64_C(1); u_k < hi605; u_k++) {
            nls_tensor * t606 = nls_t_select(u_t, u_a, u_k, u_line);
            nls_tv_combine(u_with, u_out, u_out, t606, u_line);
            nls_t_release(t606);
        }
    } else {
        bool c607 = (u_n > INT64_C(0));
        if (c607) {
            int64_t t608 = nls_tv_numel(u_out);
            int64_t hi609 = t608;
            for (int64_t u_e = INT64_C(0); u_e < hi609; u_e++) {
                int64_t t610 = nls_rt_tensor_f_place__without(u_t, u_a, u_e);
                nls_tv_reduce_into(u_t, u_out, u_e, t610, u_n, u_a, u_op, u_line);
            }
        }
    }
    bool c611 = u_keep;
    if (c611) {
        nls_tensor * t612 = nls_t_unsqueeze(u_out, u_a, u_line);
        nls_tensor * ret613 = t612;
        nls_t_release(u_out);
        return ret613;
    }
    nls_tensor * ret614 = nls_t_retain(u_out);
    nls_t_release(u_out);
    return ret614;
    nls_t_release(u_out);
}
static nls_tensor * nls_t_sum_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit70), u_line);
    int64_t t615 = nls_rt_tensor_f_r__sum();
    nls_tensor * t616 = nls_rt_tensor_f_reduce__axis(u_t, u_axis, u_keep, t615, u_line);
    nls_tensor * ret617 = t616;
    return ret617;
}
static nls_tensor * nls_t_max_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit71), u_line);
    int64_t t618 = nls_rt_tensor_f_r__max();
    nls_tensor * t619 = nls_rt_tensor_f_reduce__axis(u_t, u_axis, u_keep, t618, u_line);
    nls_tensor * ret620 = t619;
    return ret620;
}
static nls_tensor * nls_t_min_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit72), u_line);
    int64_t t621 = nls_rt_tensor_f_r__min();
    nls_tensor * t622 = nls_rt_tensor_f_reduce__axis(u_t, u_axis, u_keep, t621, u_line);
    nls_tensor * ret623 = t622;
    return ret623;
}
static nls_tensor * nls_t_argmax_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit73), u_line);
    int64_t t624 = nls_rt_tensor_f_r__argmax();
    nls_tensor * t625 = nls_rt_tensor_f_reduce__axis(u_t, u_axis, u_keep, t624, u_line);
    nls_tensor * ret626 = t625;
    return ret626;
}
static nls_tensor * nls_t_mean_axis(nls_tensor * u_t, int64_t u_axis, bool u_keep, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit74), u_line);
    bool t627 = nls_tv_low(u_t);
    bool c628 = t627;
    if (c628) {
        nls_tensor * t629 = nls_tv_up(u_t);
        nls_tensor * t630 = nls_t_mean_axis(t629, u_axis, u_keep, u_line);
        int64_t t631 = nls_tv_dtype(u_t);
        nls_tensor * t632 = nls_tv_down(t630, t631, u_line);
        nls_tensor * ret633 = t632;
        nls_t_release(t630);
        nls_t_release(t629);
        return ret633;
    }
    int64_t t634 = nls_tv_axis(u_t, u_axis, INT64_C(0), u_line);
    int64_t u_a = t634;
    int64_t t635 = nls_rt_tensor_f_r__sum();
    nls_tensor * t636 = nls_rt_tensor_f_reduce__axis(u_t, u_axis, u_keep, t635, u_line);
    nls_tensor * u_s = t636;
    int64_t t637 = nls_rt_tensor_f_op__div();
    int64_t t638 = nls_tv_shape(u_t, u_a);
    int64_t t639 = nls_tv_dtype(u_t);
    nls_tensor * t640 = nls_tv_scalar(((double)t638), t639);
    nls_tensor * t641 = nls_tv_binop(t637, u_s, t640, u_line);
    nls_tensor * ret642 = t641;
    nls_t_release(t640);
    nls_t_release(u_s);
    return ret642;
    nls_t_release(u_s);
}
static nls_tensor * nls_rt_tensor_f_scan(nls_tensor * u_t, int64_t u_axis, int64_t u_op, int64_t u_line) {
    bool t643 = nls_tv_low(u_t);
    bool c644 = t643;
    if (c644) {
        nls_tensor * t645 = nls_tv_up(u_t);
        nls_tensor * t646 = nls_rt_tensor_f_scan(t645, u_axis, u_op, u_line);
        int64_t t647 = nls_tv_dtype(u_t);
        nls_tensor * t648 = nls_tv_down(t646, t647, u_line);
        nls_tensor * ret649 = t648;
        nls_t_release(t646);
        nls_t_release(t645);
        return ret649;
    }
    int64_t t650 = nls_tv_axis(u_t, u_axis, INT64_C(0), u_line);
    int64_t u_a = t650;
    nls_tensor * t651 = nls_tv_clone(u_t, u_line);
    nls_tensor * u_out = t651;
    int64_t t652 = nls_tv_shape(u_out, u_a);
    int64_t u_n = t652;
    int64_t t653 = nls_tv_numel(u_out);
    bool b654 = (t653 == INT64_C(0));
    if (!b654) {
        b654 = (u_n < INT64_C(2));
    }
    bool c655 = b654;
    if (c655) {
        nls_tensor * ret656 = nls_t_retain(u_out);
        nls_t_release(u_out);
        return ret656;
    }
    int64_t t657 = nls_tv_ndim(u_out);
    bool c658 = (u_a == nls_sub(t657, INT64_C(1), 728));
    if (c658) {
        bool u_bad = false;
        int64_t t659 = nls_tv_numel(u_out);
        int64_t hi660 = nls_div(t659, u_n, 730);
        for (int64_t u_r = INT64_C(0); u_r < hi660; u_r++) {
            bool t661 = nls_tv_scan_row(u_out, nls_mul(u_r, u_n, 731), u_n, u_op);
            bool c662 = t661;
            if (c662) {
                bool *p663 = &u_bad;
                *p663 = true;
            }
        }
        bool c664 = u_bad;
        if (c664) {
            nls_str * u_name = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit75));
            int64_t t665 = nls_rt_tensor_f_op__add();
            bool c666 = (u_op == t665);
            if (c666) {
                nls_str * v667 = nls_str_retain(((nls_str *)&nls_rt_tensor_nls_lit76));
                nls_str * *p668 = &u_name;
                nls_str * nv669 = v667;
                nls_str_release(*p668);
                *p668 = nv669;
            }
            nls_str * t670 = nls_str_concat(((nls_str *)&nls_rt_tensor_nls_lit77), u_name);
            nls_panic_at(u_line, t670);
            nls_str_release(t670);
            nls_str_release(u_name);
        }
        nls_tensor * ret671 = nls_t_retain(u_out);
        nls_t_release(u_out);
        return ret671;
    }
    nls_tensor * t672 = nls_t_select(u_out, u_a, INT64_C(0), u_line);
    nls_tensor * u_prev = t672;
    int64_t hi673 = u_n;
    for (int64_t u_k = INT64_C(1); u_k < hi673; u_k++) {
        nls_tensor * t674 = nls_t_select(u_out, u_a, u_k, u_line);
        nls_tensor * u_cur = t674;
        nls_tv_combine(u_op, u_cur, u_cur, u_prev, u_line);
        nls_tensor * v675 = nls_t_retain(u_cur);
        nls_tensor * *p676 = &u_prev;
        nls_tensor * nv677 = v675;
        nls_t_release(*p676);
        *p676 = nv677;
        nls_t_release(u_cur);
    }
    nls_tensor * ret678 = nls_t_retain(u_out);
    nls_t_release(u_prev);
    nls_t_release(u_out);
    return ret678;
    nls_t_release(u_prev);
    nls_t_release(u_out);
}
static nls_tensor * nls_t_cumsum(nls_tensor * u_t, int64_t u_axis, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit76), u_line);
    int64_t t679 = nls_rt_tensor_f_op__add();
    nls_tensor * t680 = nls_rt_tensor_f_scan(u_t, u_axis, t679, u_line);
    nls_tensor * ret681 = t680;
    return ret681;
}
static nls_tensor * nls_t_cumprod(nls_tensor * u_t, int64_t u_axis, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit75), u_line);
    int64_t t682 = nls_rt_tensor_f_op__mul();
    nls_tensor * t683 = nls_rt_tensor_f_scan(u_t, u_axis, t682, u_line);
    nls_tensor * ret684 = t683;
    return ret684;
}
static nls_tensor * nls_t_cummax(nls_tensor * u_t, int64_t u_axis, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit78), u_line);
    int64_t t685 = nls_rt_tensor_f_op__max();
    nls_tensor * t686 = nls_rt_tensor_f_scan(u_t, u_axis, t685, u_line);
    nls_tensor * ret687 = t686;
    return ret687;
}
static nls_tensor * nls_t_cummin(nls_tensor * u_t, int64_t u_axis, int64_t u_line) {
    nls_tv_cpu(u_t, ((nls_str *)&nls_rt_tensor_nls_lit79), u_line);
    int64_t t688 = nls_rt_tensor_f_op__min();
    nls_tensor * t689 = nls_rt_tensor_f_scan(u_t, u_axis, t688, u_line);
    nls_tensor * ret690 = t689;
    return ret690;
}
static void nls_rt_tensor_f_add(nls_bytes * u_b, nls_str * u_s) {
    nls_bytes_add(u_b, u_s, INT64_C(0), ((int64_t)u_s->len));
}
static void nls_rt_tensor_f_repr__at(nls_bytes * u_b, nls_tensor * u_u, int64_t u_d, int64_t u_at, bool u_summarize, int64_t u_shown) {
    int64_t t691 = nls_tv_ndim(u_u);
    bool c692 = (u_d == t691);
    if (c692) {
        nls_str * t693 = nls_tv_item_text(u_u, u_at, u_shown);
        nls_rt_tensor_f_add(u_b, t693);
        nls_str_release(t693);
        return;
    }
    nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit80));
    int64_t t694 = nls_tv_shape(u_u, u_d);
    int64_t u_n = t694;
    int64_t t695 = nls_tv_stride(u_u, u_d);
    int64_t u_step = t695;
    int64_t u_i = INT64_C(0);
    for (;;) {
        bool c696 = (u_i < u_n);
        if (!c696) break;
        bool b697 = u_summarize;
        if (b697) {
            b697 = (u_n > INT64_C(6));
        }
        bool b698 = b697;
        if (b698) {
            b698 = (u_i == INT64_C(3));
        }
        bool c699 = b698;
        if (c699) {
            nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit81));
            int64_t v700 = nls_sub(u_n, INT64_C(3), 787);
            int64_t *p701 = &u_i;
            *p701 = v700;
        }
        bool c702 = (u_i > INT64_C(0));
        if (c702) {
            nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit82));
        }
        nls_rt_tensor_f_repr__at(u_b, u_u, nls_add(u_d, INT64_C(1), 790), nls_add(u_at, nls_mul(u_i, u_step, 790), 790), u_summarize, u_shown);
        int64_t v703 = INT64_C(1);
        int64_t *p704 = &u_i;
        *p704 = nls_add(*p704, v703, 791);
    }
    nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit83));
}
static nls_str * nls_t_repr(nls_tensor * u_t) {
    nls_bytes * t705 = nls_bytes_with_capacity(INT64_C(64), 797);
    nls_bytes * u_b = t705;
    int64_t t706 = nls_tv_dtype(u_t);
    int64_t u_d = t706;
    nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit84));
    nls_str * t707 = nls_rt_tensor_f_dtype__name(u_d);
    nls_rt_tensor_f_add(u_b, t707);
    nls_str_release(t707);
    nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit85));
    nls_str * t708 = nls_tv_shape_text(u_t);
    nls_rt_tensor_f_add(u_b, t708);
    nls_str_release(t708);
    nls_rt_tensor_f_add(u_b, ((nls_str *)&nls_rt_tensor_nls_lit86));
    int64_t t709 = nls_tv_gpu(u_t);
    bool c710 = (t709 >= INT64_C(0));
    if (c710) {
        nls_str * t711 = nls_t_device(u_t, INT64_C(0));
        nls_rt_tensor_f_add(u_b, t711);
        nls_str_release(t711);
        nls_str * t712 = nls_bytes_text(u_b, INT64_C(0), ((int64_t)u_b->len));
        nls_str * ret713 = t712;
        nls_bytes_release(u_b);
        return ret713;
    }
    nls_tensor * t714 = nls_tv_up(u_t);
    nls_tensor * u_u = t714;
    int64_t t715 = nls_tv_offset(u_u);
    int64_t t716 = nls_tv_numel(u_t);
    nls_rt_tensor_f_repr__at(u_b, u_u, INT64_C(0), t715, (t716 > INT64_C(1000)), u_d);
    nls_str * t717 = nls_bytes_text(u_b, INT64_C(0), ((int64_t)u_b->len));
    nls_str * ret718 = t717;
    nls_t_release(u_u);
    nls_bytes_release(u_b);
    return ret718;
    nls_t_release(u_u);
    nls_bytes_release(u_b);
}
/* -- end of generated code -- */
