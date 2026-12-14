/* A stand-in for NVIDIA's libcublas, used with fake_cuda.c to test how Neuralese calls cuBLAS on machines without
   a GPU. The fake driver keeps "device memory" in host memory, so the products here are plain loops over it. Only the
   column-major, no-transpose calls the runtime makes are done; anything else returns CUBLAS_STATUS_NOT_SUPPORTED.
   Set FAKE_CUBLAS_FAIL to make every product fail with CUBLAS_STATUS_EXECUTION_FAILED.

   A product goes on the handle's stream (cublasSetStream_v2) as a piece of work of the fake driver, so it is queued,
   recorded into a graph or done at once just as a kernel would be (fake_cuda_host_op in fake_cuda.c). */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int handles;
static void *stream;                                   /* one stream for every handle: the runtime sets it each time */

int cublasSetStream_v2(void *h, void *s) {
    (void)h;
    stream = s;
    return 0;
}

typedef int (*host_op_fn)(void *, void (*)(void *), const void *, size_t);
static host_op_fn host_op(void) {
    static int tried;
    static host_op_fn f;
    if (!tried) {
        tried = 1;
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (lib) f = (host_op_fn)dlsym(lib, "fake_cuda_host_op");
    }
    return f;
}

int cublasCreate_v2(void **h) {
    *h = &handles;
    handles++;
    if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "cublasCreate %d\n", handles);
    return 0;
}

#define GEMM(NAME, T)                                                                                               \
    typedef struct { int m, n, k, lda, ldb, ldc, batch; long long sa, sb, sc; T alpha, beta; const T *A, *B; T *C; }  \
        NAME##_args;                                                                                                \
    static void NAME##_run(void *p) {                                                                               \
        NAME##_args *a = (NAME##_args *)p;                                                                          \
        int m = a->m, n = a->n, k = a->k, lda = a->lda, ldb = a->ldb, ldc = a->ldc, batch = a->batch;               \
        long long sa = a->sa, sb = a->sb, sc = a->sc;                                                               \
        const T *alpha = &a->alpha, *beta = &a->beta, *A = a->A, *B = a->B;                                         \
        T *C = a->C;                                                                                                \
        for (int b = 0; b < batch; b++)                                                                             \
            for (int j = 0; j < n; j++)                                                                             \
                for (int i = 0; i < m; i++) {                                                                       \
                    T s = 0;                                                                                        \
                    for (int l = 0; l < k; l++) s += A[b * sa + i + (long long)l * lda] * B[b * sb + l + (long long)j * ldb]; \
                    T *c = &C[b * sc + i + (long long)j * ldc];                                                     \
                    *c = *alpha * s + (*beta == 0 ? 0 : *beta * *c);                                                \
                }                                                                                                   \
    }                                                                                                               \
    int NAME(void *h, int ta, int tb, int m, int n, int k, const T *alpha, const T *A, int lda, long long sa,       \
             const T *B, int ldb, long long sb, const T *beta, T *C, int ldc, long long sc, int batch) {            \
        (void)h;                                                                                                    \
        if (ta != 0 || tb != 0) return 15;                                                                          \
        if (getenv("FAKE_CUBLAS_FAIL")) return 13;                                                                  \
        if (getenv("FAKE_CUDA_LOG"))                                                                                \
            fprintf(stderr, #NAME " m=%d n=%d k=%d lda=%d ldb=%d ldc=%d batch=%d\n", m, n, k, lda, ldb, ldc, batch); \
        NAME##_args a = {m, n, k, lda, ldb, ldc, batch, sa, sb, sc, *alpha, *beta, A, B, C};                        \
        host_op_fn f = host_op();                                                                                   \
        if (!f) { NAME##_run(&a); return 0; }                                                                       \
        return f(stream, NAME##_run, &a, sizeof a) ? 13 : 0;                                                        \
    }

GEMM(cublasSgemmStridedBatched, float)
GEMM(cublasDgemmStridedBatched, double)

int cublasSgemm_v2(void *h, int ta, int tb, int m, int n, int k, const float *alpha, const float *A, int lda,
                   const float *B, int ldb, const float *beta, float *C, int ldc) {
    return cublasSgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1);
}
int cublasDgemm_v2(void *h, int ta, int tb, int m, int n, int k, const double *alpha, const double *A, int lda,
                   const double *B, int ldb, const double *beta, double *C, int ldc) {
    return cublasDgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1);
}
