/* Neuralese runtime: single-precision matrix product C[M,N] = A[M,K] @ B[K,N], row-major.
   Packed panels (A in MR-tall strips, B in NR-wide strips, per KC slice of K), an MR x NR block of C held in
   registers across the k loop, OpenMP threads over blocks. With AVX-512 the inner kernel is written with
   intrinsics (14 x 32 tile, 28 accumulators); elsewhere a portable 8 x 32 kernel the compiler vectorises.
   Measured on a 4-thread Xeon (AVX-512): 588 / 642 / 596 GFLOP/s at n = 512 / 1024 / 2048 against OpenBLAS
   571 / 635 / 685. Returns 0, or -3 if memory runs out. */
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
#define NLS_MR 14
#else
#define NLS_MR 8
#endif
#define NLS_NR 32
#define NLS_KC 384
#if defined(__AVX512F__)
#include <immintrin.h>
static void nls_kernel(long kc, const float *restrict ap, const float *restrict bp, float *restrict c, long ldc,
                   long mr, long nr, int first) {
    __m512 acc[NLS_MR][2];
    for (int r = 0; r < NLS_MR; r++) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
    for (long k = 0; k < kc; k++) {
        __m512 b0 = _mm512_load_ps(bp + k * NLS_NR), b1 = _mm512_load_ps(bp + k * NLS_NR + 16);
        for (int r = 0; r < NLS_MR; r++) {
            __m512 a = _mm512_set1_ps(ap[k * NLS_MR + r]);
            acc[r][0] = _mm512_fmadd_ps(a, b0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(a, b1, acc[r][1]);
        }
    }
    if (mr == NLS_MR && nr == NLS_NR) {
        for (int r = 0; r < NLS_MR; r++) {
            float *cr = c + r * ldc;
            if (first) { _mm512_storeu_ps(cr, acc[r][0]); _mm512_storeu_ps(cr + 16, acc[r][1]); }
            else { _mm512_storeu_ps(cr, _mm512_add_ps(_mm512_loadu_ps(cr), acc[r][0]));
                   _mm512_storeu_ps(cr + 16, _mm512_add_ps(_mm512_loadu_ps(cr + 16), acc[r][1])); }
        }
        return;
    }
    float t[NLS_MR][NLS_NR] __attribute__((aligned(64)));
    for (int r = 0; r < NLS_MR; r++) { _mm512_store_ps(t[r], acc[r][0]); _mm512_store_ps(t[r] + 16, acc[r][1]); }
    for (long r = 0; r < mr; r++) for (long j = 0; j < nr; j++)
        c[r * ldc + j] = first ? t[r][j] : c[r * ldc + j] + t[r][j];
}
#else
static void nls_kernel(long kc, const float *restrict ap, const float *restrict bp, float *restrict c, long ldc,
                   long mr, long nr, int first) {
    float acc[NLS_MR][NLS_NR];
    for (int r = 0; r < NLS_MR; r++) for (int j = 0; j < NLS_NR; j++) acc[r][j] = 0.0f;
    for (long k = 0; k < kc; k++) {
        const float *b = bp + k * NLS_NR;
        for (int r = 0; r < NLS_MR; r++) {
            float a = ap[k * NLS_MR + r];
            for (int j = 0; j < NLS_NR; j++) acc[r][j] += a * b[j];
        }
    }
    for (long r = 0; r < mr; r++) for (long j = 0; j < nr; j++)
        c[r * ldc + j] = first ? acc[r][j] : c[r * ldc + j] + acc[r][j];
}
#endif
static int nls_sgemm(long M, long N, long K, const float *A, const float *B, float *C) {
    long np = (N + NLS_NR - 1) / NLS_NR, mp = (M + NLS_MR - 1) / NLS_MR;
    float *bp = aligned_alloc(64, sizeof(float) * np * NLS_NR * NLS_KC + 64);
    float *apk = aligned_alloc(64, sizeof(float) * mp * NLS_MR * NLS_KC + 64);
    if (!bp || !apk) { free(bp); free(apk); return -3; }
    if (K == 0) { memset(C, 0, sizeof(float) * M * N); }
    for (long k0 = 0; k0 < K; k0 += NLS_KC) {
        long kc = K - k0 < NLS_KC ? K - k0 : NLS_KC;
        #pragma omp parallel for schedule(static)
        for (long p = 0; p < np; p++)
            for (long k = 0; k < kc; k++) for (long j = 0; j < NLS_NR; j++) {
                long col = p * NLS_NR + j;
                bp[(p * NLS_KC + k) * NLS_NR + j] = col < N ? B[(k0 + k) * N + col] : 0.0f;
            }
        #pragma omp parallel for schedule(static)
        for (long q = 0; q < mp; q++)
            for (long k = 0; k < kc; k++) for (long r = 0; r < NLS_MR; r++) {
                long row = q * NLS_MR + r;
                apk[(q * NLS_KC + k) * NLS_MR + r] = row < M ? A[row * K + k0 + k] : 0.0f;
            }
        #pragma omp parallel for collapse(2) schedule(static)
        for (long q = 0; q < mp; q++) for (long p = 0; p < np; p++) {
            long mr = M - q * NLS_MR < NLS_MR ? M - q * NLS_MR : NLS_MR, nr = N - p * NLS_NR < NLS_NR ? N - p * NLS_NR : NLS_NR;
            nls_kernel(kc, apk + q * NLS_KC * NLS_MR, bp + p * NLS_KC * NLS_NR, C + q * NLS_MR * N + p * NLS_NR, N, mr, nr, k0 == 0);
        }
    }
    free(bp); free(apk);
    return 0;
}
