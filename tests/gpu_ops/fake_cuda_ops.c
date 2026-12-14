/* The stand-in driver for the tests in tests/gpu_ops: tests/gpu/fake_cuda.c, included unchanged (tests/gpu is kept
   for the tests run on a real GPU), plus what these tests need on top of it:
     FAKE_CUDA_CC=86                                      compute capability 8.6 (12.0 when unset)
     nlsk_std_Dgpu_Dmatmul__f16, bf16, f8e4m3, f8e5m2     std.gpu's tensor-core products: f32 sums, rounded once */
#define cuDeviceGetAttribute base_cuDeviceGetAttribute
#define cuLaunchKernel base_cuLaunchKernel
#include "../gpu/fake_cuda.c"
#undef cuDeviceGetAttribute
#undef cuLaunchKernel

/* FAKE_CUDA_CC=86 makes the device compute capability 8.6 (12.0 when unset), for the tensor-core capability check. */
R cuDeviceGetAttribute(int *v, int a, int d) {
    const char *c = getenv("FAKE_CUDA_CC");
    if (c && (a == 75 || a == 76)) {
        *v = a == 75 ? atoi(c) / 10 : atoi(c) % 10;
        return 0;
    }
    return base_cuDeviceGetAttribute(v, a, d);
}

/* The narrow float types, as runtime/nls_tensor.h codes them (round to nearest, ties to even; f8e4m3 has no
   infinity and goes to NaN): {exponent bits, mantissa bits, bias, kind 0 IEEE or 1 NaN only}. */
static const int nfmt[4][4] = {{5, 10, 15, 0}, {8, 7, 127, 0}, {4, 3, 7, 1}, {5, 2, 15, 0}};
static float ndec(const int *f, unsigned c) {
    unsigned sign = (c >> (f[0] + f[1])) & 1u, e = (c >> f[1]) & ((1u << f[0]) - 1), m = c & ((1u << f[1]) - 1);
    unsigned emask = (1u << f[0]) - 1;
    float v;
    if (f[3] == 0 && e == emask) v = m ? NAN : INFINITY;
    else if (f[3] == 1 && e == emask && m == (1u << f[1]) - 1) v = NAN;
    else v = (float)ldexp(e == 0 ? (double)m : (double)((1u << f[1]) | m), (e == 0 ? 1 : (int)e) - f[2] - f[1]);
    return sign ? -v : v;
}
static unsigned nenc(const int *f, double x) {
    unsigned top = (unsigned)(f[0] + f[1]), sign = signbit(x) ? 1u << top : 0, emask = (1u << f[0]) - 1;
    unsigned mtop = 1u << f[1], nan = f[3] == 0 ? (emask << f[1]) | (mtop >> 1) : (emask << f[1]) | (mtop - 1);
    if (x != x) return sign | nan;
    int emaxf = f[3] == 0 ? (int)emask - 1 : (int)emask;
    unsigned mmax = f[3] == 1 ? mtop - 2 : mtop - 1;
    double maxv = ldexp(1.0 + (double)mmax / mtop, emaxf - f[2]), a = fabs(x);
    unsigned over = sign | (f[3] == 0 ? emask << f[1] : nan);
    if (isinf(a)) return over;
    if (a == 0) return sign;
    int e, emin = 1 - f[2];
    frexp(a, &e);
    int ue = e - 1 < emin ? emin : e - 1;
    double v = ldexp(nearbyint(ldexp(a, f[1] - ue)), ue - f[1]);
    if (v > maxv) return over;
    if (v == 0) return sign;
    frexp(v, &e);
    if (e - 1 < emin) return sign | (unsigned)ldexp(v, f[1] - emin);
    return sign | ((unsigned)(e - 1 + f[2]) << f[1]) | ((unsigned)ldexp(v, f[1] - (e - 1)) - mtop);
}
/* std.gpu's tensor-core matrix products (decision 0031): f32 sums of the products in k order, each element of c
   rounded once to the type. cuLaunchKernel refuses another block shape than the runtime's 128 x 1 x 1. */
static void narrow_matmul(int ty, void **p, unsigned gx, unsigned gy, unsigned gz) {
    const int *f = nfmt[ty];
    int w = f[0] + f[1] + 1 == 16 ? 2 : 1;
    const unsigned char *a = (const unsigned char *)(uintptr_t)*(unsigned long long *)p[0];
    const unsigned char *b = (const unsigned char *)(uintptr_t)*(unsigned long long *)p[2];
    unsigned char *c = (unsigned char *)(uintptr_t)*(unsigned long long *)p[4];
    long long m = *(long long *)p[6], n = *(long long *)p[7], k = *(long long *)p[8];
    long long sa = *(long long *)p[9], sb = *(long long *)p[10], batch = *(long long *)p[11];
    if (!gx || !gy || !gz) return;
#define NAT(q, i) (w == 2 ? ((const unsigned short *)(q))[i] : (q)[i])
    for (long long z = 0; z < batch; z++)
        for (long long i = 0; i < m; i++)
            for (long long j = 0; j < n; j++) {
                float acc = 0;
                for (long long l = 0; l < k; l++)
                    acc = fmaf(ndec(f, NAT(a, z * sa + i * k + l)), ndec(f, NAT(b, z * sb + l * n + j)), acc);
                unsigned code = nenc(f, acc);
                long long at = (z * m + i) * n + j;
                if (w == 2) ((unsigned short *)c)[at] = (unsigned short)code;
                else c[at] = (unsigned char)code;
            }
#undef NAT
}
static int narrow_type(const char *name) {
    static const char *const ts[] = {"f16", "bf16", "f8e4m3", "f8e5m2"};
    if (strncmp(name, "nlsk_std_Dgpu_Dmatmul__", 23) != 0) return -1;
    for (int i = 0; i < 4; i++) if (strcmp(name + 23, ts[i]) == 0) return i;
    return -1;
}

/* A launch of one of them, run in order on its stream like any kernel (recorded by a graph, replayed as it was). */
typedef struct { int ty; unsigned g[3]; unsigned long long pv[12]; } narrow_launch;
static void narrow_run(void *arg) {
    narrow_launch *L = (narrow_launch *)arg;
    void *p[12];
    for (int i = 0; i < 12; i++) p[i] = &L->pv[i];
    launched++;
    check_live(L->pv[0]); check_live(L->pv[2]); check_live(L->pv[4]);
    if (sticky) return;
    narrow_matmul(L->ty, p, L->g[0], L->g[1], L->g[2]);
}

R cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh,
                 void *st, void **p, void **ex) {
    const char *name = (const char *)f;
    int ty = narrow_type(name);
    if (ty < 0) return base_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, st, p, ex);
    if (bx != 128 || by != 1 || bz != 1) return 1;     /* CUDA_ERROR_INVALID_VALUE: not the block shape it is written for */
    fstream *s = (fstream *)st;
    if (getenv("FAKE_CUDA_LOG")) {
        fprintf(stderr, "launch %s grid %u %u %u block %u %u %u stream %d%s\n", name, gx, gy, gz, bx, by, bz,
                s ? s->id : 0, s && s->capturing ? " (recorded)" : "");
    }
    narrow_launch L;
    memset(&L, 0, sizeof L);
    L.ty = ty; L.g[0] = gx; L.g[1] = gy; L.g[2] = gz;
    for (int i = 0; i < 12; i++) memcpy(&L.pv[i], p[i], 8);   /* the runtime keeps each value in 8 bytes */
    op x;
    memset(&x, 0, sizeof x);
    x.kind = OP_HOST; x.fn = narrow_run; x.arg = malloc(sizeof L); memcpy(x.arg, &L, sizeof L);
    return submit(st, x);
}
