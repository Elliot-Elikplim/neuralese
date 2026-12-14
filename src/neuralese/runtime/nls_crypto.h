/* Neuralese cryptography runtime: added to a program that declares an extern function whose name starts with
   nls_crypto_ (the standard library's std.crypto does). Same calling convention as nls_sys.h: arguments borrowed,
   results owned.

   Everything here works on secret data in time that depends only on lengths, never on the bytes themselves: no
   branches or table lookups on secret values. Each primitive is checked against published test vectors in
   tests/std/test_crypto.py. */
#ifdef __linux__
#include <sys/random.h>
#include <pthread.h>
#endif

/* -- operating system randomness ------------------------------------------------------------------------------- */
static void nls_crypto_fill_random(unsigned char *p, long n) {
    while (n > 0) {
#ifdef __linux__
        ssize_t r = getrandom(p, (size_t)(n > 33554431 ? 33554431 : n), 0);
#else
        ssize_t r = getentropy(p, (size_t)(n > 256 ? 256 : n)) == 0 ? (n > 256 ? 256 : n) : -1;
#endif
        if (r < 0) {
            if (errno == EINTR) continue;
            /* No source of randomness: nothing that needs it can go on safely. */
            fprintf(stderr, "the operating system gave no random bytes: %s\n", strerror(errno));
            nls_run_at_exit(); fflush(stdout); _Exit(102);
        }
        p += r; n -= r;
    }
}
nls_bytes *nls_crypto_random(int64_t n) {
    nls_bytes *b = nls_bytes_new(n > 0 ? (long)n : 0);
    if (n > 0) { nls_crypto_fill_random(b->data, (long)n); b->len = (long)n; }
    return b;
}

/* -- Keccak-f[1600], SHA-3 and SHAKE (FIPS 202) ------------------------------------------------------------------ */
static const uint64_t nls_keccak_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};
static const int nls_keccak_rot[25] = {0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14};
#define NLS_ROL64(x, n) ((n) ? ((x) << (n)) | ((x) >> (64 - (n))) : (x))

static void nls_keccak_f1600(uint64_t s[25]) {
    uint64_t c[5], d[5], b[25];
    for (int round = 0; round < 24; round++) {
        for (int x = 0; x < 5; x++) c[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
        for (int x = 0; x < 5; x++) d[x] = c[(x + 4) % 5] ^ NLS_ROL64(c[(x + 1) % 5], 1);
        for (int i = 0; i < 25; i++) s[i] ^= d[i % 5];
        for (int x = 0; x < 5; x++)             /* rho and pi: lane (x, y) moves to (y, 2x + 3y) */
            for (int y = 0; y < 5; y++) b[y + 5 * ((2 * x + 3 * y) % 5)] = NLS_ROL64(s[x + 5 * y], nls_keccak_rot[x + 5 * y]);
        for (int y = 0; y < 25; y += 5)          /* chi */
            for (int x = 0; x < 5; x++) s[y + x] = b[y + x] ^ (~b[y + (x + 1) % 5] & b[y + (x + 2) % 5]);
        s[0] ^= nls_keccak_rc[round];            /* iota */
    }
}

/* A sponge: absorb any number of times, then squeeze any number of times. rate is in bytes; pad is 0x06 for SHA-3
   and 0x1f for SHAKE. */
typedef struct { uint64_t s[25]; int rate, at, squeezing; unsigned char pad; } nls_keccak;
static void nls_keccak_init(nls_keccak *k, int rate, unsigned char pad) {
    memset(k, 0, sizeof *k); k->rate = rate; k->pad = pad;
}
static void nls_keccak_xor_byte(nls_keccak *k, int i, unsigned char v) { k->s[i / 8] ^= (uint64_t)v << (8 * (i % 8)); }
static unsigned char nls_keccak_get_byte(nls_keccak *k, int i) { return (unsigned char)(k->s[i / 8] >> (8 * (i % 8))); }
static void nls_keccak_absorb(nls_keccak *k, const unsigned char *p, long n) {
    while (n > 0) {
        if (k->at == 0 && n >= k->rate) {        /* whole blocks straight from the input */
            for (int i = 0; i < k->rate / 8; i++) {
                uint64_t w = 0;
                for (int j = 7; j >= 0; j--) w = w << 8 | p[8 * i + j];
                k->s[i] ^= w;
            }
            nls_keccak_f1600(k->s);
            p += k->rate; n -= k->rate;
            continue;
        }
        nls_keccak_xor_byte(k, k->at++, *p++); n--;
        if (k->at == k->rate) { nls_keccak_f1600(k->s); k->at = 0; }
    }
}
static void nls_keccak_squeeze(nls_keccak *k, unsigned char *out, long n) {
    if (!k->squeezing) {
        nls_keccak_xor_byte(k, k->at, k->pad);
        nls_keccak_xor_byte(k, k->rate - 1, 0x80);
        nls_keccak_f1600(k->s);
        k->at = 0; k->squeezing = 1;
    }
    while (n > 0) {
        if (k->at == k->rate) { nls_keccak_f1600(k->s); k->at = 0; }
        *out++ = nls_keccak_get_byte(k, k->at++); n--;
    }
}
static void nls_sha3(const unsigned char *p, long n, int bits, unsigned char *out) {
    nls_keccak k;
    nls_keccak_init(&k, 200 - bits / 4, 0x06);
    nls_keccak_absorb(&k, p, n);
    nls_keccak_squeeze(&k, out, bits / 8);
}
static void nls_shake(const unsigned char *p, long n, int strength, unsigned char *out, long outlen) {
    nls_keccak k;
    nls_keccak_init(&k, 200 - strength / 4, 0x1f);
    nls_keccak_absorb(&k, p, n);
    nls_keccak_squeeze(&k, out, outlen);
}

/* bits: 224, 256, 384 or 512 (checked by std.crypto) */
nls_bytes *nls_crypto_sha3(nls_bytes *data, int64_t bits) {
    nls_bytes *b = nls_bytes_new((long)(bits / 8));
    nls_sha3(data->data, data->len, (int)bits, b->data);
    b->len = (long)(bits / 8);
    return b;
}
/* strength: 128 or 256; n >= 0 (checked by std.crypto) */
nls_bytes *nls_crypto_shake(nls_bytes *data, int64_t strength, int64_t n) {
    nls_bytes *b = nls_bytes_new((long)n);
    nls_shake(data->data, data->len, (int)strength, b->data, (long)n);
    b->len = (long)n;
    return b;
}

/* -- X25519 (RFC 7748) ------------------------------------------------------------------------------------------
   Field elements mod p = 2^255 - 19 in five 51-bit limbs; products in 128 bits. The Montgomery ladder runs the same
   steps for every scalar and swaps with masks, never with branches on secret bits. */
typedef uint64_t nls_fe[5];
typedef unsigned __int128 nls_u128;
#define NLS_FE_MASK 0x7FFFFFFFFFFFFULL

static uint64_t nls_load64_le(const unsigned char *p) {
    uint64_t w = 0;
    for (int i = 7; i >= 0; i--) w = w << 8 | p[i];
    return w;
}
static void nls_store64_le(unsigned char *p, uint64_t w) { for (int i = 0; i < 8; i++) { p[i] = (unsigned char)w; w >>= 8; } }

static void nls_fe_frombytes(nls_fe h, const unsigned char s[32]) {   /* the top bit is ignored, as RFC 7748 says */
    h[0] = nls_load64_le(s) & NLS_FE_MASK;
    h[1] = (nls_load64_le(s + 6) >> 3) & NLS_FE_MASK;
    h[2] = (nls_load64_le(s + 12) >> 6) & NLS_FE_MASK;
    h[3] = (nls_load64_le(s + 19) >> 1) & NLS_FE_MASK;
    h[4] = (nls_load64_le(s + 24) >> 12) & NLS_FE_MASK;
}
static void nls_fe_carry(nls_fe h) {           /* limbs back under 2^51 plus a little */
    h[1] += h[0] >> 51; h[0] &= NLS_FE_MASK;
    h[2] += h[1] >> 51; h[1] &= NLS_FE_MASK;
    h[3] += h[2] >> 51; h[2] &= NLS_FE_MASK;
    h[4] += h[3] >> 51; h[3] &= NLS_FE_MASK;
    h[0] += 19 * (h[4] >> 51); h[4] &= NLS_FE_MASK;
}
static void nls_fe_tobytes(unsigned char s[32], const nls_fe f) {    /* fully reduced, little-endian */
    nls_fe t = {f[0], f[1], f[2], f[3], f[4]};
    nls_fe_carry(t); nls_fe_carry(t);
    uint64_t q = (t[0] + 19) >> 51;            /* q = 1 exactly when t >= p */
    q = (t[1] + q) >> 51; q = (t[2] + q) >> 51; q = (t[3] + q) >> 51; q = (t[4] + q) >> 51;
    t[0] += 19 * q;
    t[1] += t[0] >> 51; t[0] &= NLS_FE_MASK;
    t[2] += t[1] >> 51; t[1] &= NLS_FE_MASK;
    t[3] += t[2] >> 51; t[2] &= NLS_FE_MASK;
    t[4] += t[3] >> 51; t[3] &= NLS_FE_MASK;
    t[4] &= NLS_FE_MASK;                       /* drops the 2^255 that subtracting p leaves */
    nls_store64_le(s, t[0] | t[1] << 51);
    nls_store64_le(s + 8, t[1] >> 13 | t[2] << 38);
    nls_store64_le(s + 16, t[2] >> 26 | t[3] << 25);
    nls_store64_le(s + 24, t[3] >> 39 | t[4] << 12);
}
static void nls_fe_add(nls_fe h, const nls_fe a, const nls_fe b) {
    for (int i = 0; i < 5; i++) h[i] = a[i] + b[i];
    nls_fe_carry(h);
}
static void nls_fe_sub(nls_fe h, const nls_fe a, const nls_fe b) {    /* a + 4p - b, so no limb goes negative */
    h[0] = a[0] + 0x1FFFFFFFFFFFB4ULL - b[0];
    for (int i = 1; i < 5; i++) h[i] = a[i] + 0x1FFFFFFFFFFFFCULL - b[i];
    nls_fe_carry(h);
}
static void nls_fe_reduce128(nls_fe h, nls_u128 r0, nls_u128 r1, nls_u128 r2, nls_u128 r3, nls_u128 r4) {
    r1 += r0 >> 51; r2 += r1 >> 51; r3 += r2 >> 51; r4 += r3 >> 51;
    nls_u128 c = r4 >> 51;
    nls_u128 l0 = (r0 & NLS_FE_MASK) + c * 19;
    h[0] = (uint64_t)l0 & NLS_FE_MASK;
    h[1] = (uint64_t)(r1 & NLS_FE_MASK) + (uint64_t)(l0 >> 51);
    h[2] = (uint64_t)(r2 & NLS_FE_MASK);
    h[3] = (uint64_t)(r3 & NLS_FE_MASK);
    h[4] = (uint64_t)(r4 & NLS_FE_MASK);
}
static void nls_fe_mul(nls_fe h, const nls_fe a, const nls_fe b) {
    uint64_t b1 = 19 * b[1], b2 = 19 * b[2], b3 = 19 * b[3], b4 = 19 * b[4];
    nls_u128 r0 = (nls_u128)a[0] * b[0] + (nls_u128)a[1] * b4 + (nls_u128)a[2] * b3 + (nls_u128)a[3] * b2 + (nls_u128)a[4] * b1;
    nls_u128 r1 = (nls_u128)a[0] * b[1] + (nls_u128)a[1] * b[0] + (nls_u128)a[2] * b4 + (nls_u128)a[3] * b3 + (nls_u128)a[4] * b2;
    nls_u128 r2 = (nls_u128)a[0] * b[2] + (nls_u128)a[1] * b[1] + (nls_u128)a[2] * b[0] + (nls_u128)a[3] * b4 + (nls_u128)a[4] * b3;
    nls_u128 r3 = (nls_u128)a[0] * b[3] + (nls_u128)a[1] * b[2] + (nls_u128)a[2] * b[1] + (nls_u128)a[3] * b[0] + (nls_u128)a[4] * b4;
    nls_u128 r4 = (nls_u128)a[0] * b[4] + (nls_u128)a[1] * b[3] + (nls_u128)a[2] * b[2] + (nls_u128)a[3] * b[1] + (nls_u128)a[4] * b[0];
    nls_fe_reduce128(h, r0, r1, r2, r3, r4);
}
static void nls_fe_sq(nls_fe h, const nls_fe a) { nls_fe_mul(h, a, a); }
static void nls_fe_mul_small(nls_fe h, const nls_fe a, uint64_t k) {
    nls_fe_reduce128(h, (nls_u128)a[0] * k, (nls_u128)a[1] * k, (nls_u128)a[2] * k, (nls_u128)a[3] * k, (nls_u128)a[4] * k);
}
static void nls_fe_cswap(nls_fe a, nls_fe b, uint64_t swap) {        /* swap is 0 or 1 */
    uint64_t m = 0 - swap;
    for (int i = 0; i < 5; i++) { uint64_t x = m & (a[i] ^ b[i]); a[i] ^= x; b[i] ^= x; }
}
static void nls_fe_invert(nls_fe out, const nls_fe z) {              /* z^(p-2); the exponent is public */
    nls_fe r = {1, 0, 0, 0, 0}, sq = {z[0], z[1], z[2], z[3], z[4]};
    /* p - 2 = 2^255 - 21: bits 0..254 are all 1 except bits 2 and 4 */
    for (int i = 0; i < 255; i++) {
        if (i != 2 && i != 4) nls_fe_mul(r, r, sq);
        nls_fe_sq(sq, sq);
    }
    memcpy(out, r, sizeof r);
}
static void nls_x25519(unsigned char out[32], const unsigned char scalar[32], const unsigned char point[32]) {
    unsigned char k[32];
    memcpy(k, scalar, 32);
    k[0] &= 248; k[31] &= 127; k[31] |= 64;
    nls_fe x1, x2 = {1, 0, 0, 0, 0}, z2 = {0}, x3, z3 = {1, 0, 0, 0, 0}, a, aa, b, bb, e, c, d, da, cb, t;
    nls_fe_frombytes(x1, point);
    memcpy(x3, x1, sizeof x1);
    uint64_t swap = 0;
    for (int pos = 254; pos >= 0; pos--) {
        uint64_t bit = (k[pos / 8] >> (pos & 7)) & 1;
        swap ^= bit;
        nls_fe_cswap(x2, x3, swap); nls_fe_cswap(z2, z3, swap);
        swap = bit;
        nls_fe_add(a, x2, z2); nls_fe_sq(aa, a);
        nls_fe_sub(b, x2, z2); nls_fe_sq(bb, b);
        nls_fe_sub(e, aa, bb);
        nls_fe_add(c, x3, z3); nls_fe_sub(d, x3, z3);
        nls_fe_mul(da, d, a); nls_fe_mul(cb, c, b);
        nls_fe_add(t, da, cb); nls_fe_sq(x3, t);
        nls_fe_sub(t, da, cb); nls_fe_sq(t, t); nls_fe_mul(z3, x1, t);
        nls_fe_mul(x2, aa, bb);
        nls_fe_mul_small(t, e, 121665); nls_fe_add(t, aa, t); nls_fe_mul(z2, e, t);
    }
    nls_fe_cswap(x2, x3, swap); nls_fe_cswap(z2, z3, swap);
    nls_fe_invert(z2, z2);
    nls_fe_mul(x2, x2, z2);
    nls_fe_tobytes(out, x2);
    memset(k, 0, sizeof k);
}
/* scalar and point are 32 bytes each (checked by std.crypto); the shared value or public key, 32 bytes */
nls_bytes *nls_crypto_x25519(nls_bytes *scalar, nls_bytes *point) {
    nls_bytes *b = nls_bytes_new(32);
    nls_x25519(b->data, scalar->data, point->data);
    b->len = 32;
    return b;
}

/* -- ML-KEM (FIPS 203) ------------------------------------------------------------------------------------------
   Module-lattice key encapsulation, written from the algorithms in FIPS 203 (August 2024), numbered as there.
   Polynomials have 256 coefficients mod q = 3329, kept in [0, q). Products are reduced by a Barrett step and a
   masked subtraction, so arithmetic on secret coefficients has no branches and no division instructions.
   Parameter sets by k: 2 (ML-KEM-512), 3 (ML-KEM-768), 4 (ML-KEM-1024); std.crypto offers ML-KEM-768. */
#define NLS_Q 3329
#define NLS_KMAX 4
typedef struct { uint16_t c[256]; } nls_poly;
typedef struct { int k, eta1, eta2, du, dv; } nls_mlkem_params;

static const uint16_t nls_mlkem_zetas[128] = {
    1, 1729, 2580, 3289, 2642, 630, 1897, 848, 1062, 1919, 193, 797, 2786, 3260, 569, 1746,
    296, 2447, 1339, 1476, 3046, 56, 2240, 1333, 1426, 2094, 535, 2882, 2393, 2879, 1974, 821,
    289, 331, 3253, 1756, 1197, 2304, 2277, 2055, 650, 1977, 2513, 632, 2865, 33, 1320, 1915,
    2319, 1435, 807, 452, 1438, 2868, 1534, 2402, 2647, 2617, 1481, 648, 2474, 3110, 1227, 910,
    17, 2761, 583, 2649, 1637, 723, 2288, 1100, 1409, 2662, 3281, 233, 756, 2156, 3015, 3050,
    1703, 1651, 2789, 1789, 1847, 952, 1461, 2687, 939, 2308, 2437, 2388, 733, 2337, 268, 641,
    1584, 2298, 2037, 3220, 375, 2549, 2090, 1645, 1063, 319, 2773, 757, 2099, 561, 2466, 2594,
    2804, 1092, 403, 1026, 1143, 2150, 2775, 886, 1722, 1212, 1874, 1029, 2110, 2935, 885, 2154,
};
static const uint16_t nls_mlkem_gammas[128] = {
    17, 3312, 2761, 568, 583, 2746, 2649, 680, 1637, 1692, 723, 2606, 2288, 1041, 1100, 2229,
    1409, 1920, 2662, 667, 3281, 48, 233, 3096, 756, 2573, 2156, 1173, 3015, 314, 3050, 279,
    1703, 1626, 1651, 1678, 2789, 540, 1789, 1540, 1847, 1482, 952, 2377, 1461, 1868, 2687, 642,
    939, 2390, 2308, 1021, 2437, 892, 2388, 941, 733, 2596, 2337, 992, 268, 3061, 641, 2688,
    1584, 1745, 2298, 1031, 2037, 1292, 3220, 109, 375, 2954, 2549, 780, 2090, 1239, 1645, 1684,
    1063, 2266, 319, 3010, 2773, 556, 757, 2572, 2099, 1230, 561, 2768, 2466, 863, 2594, 735,
    2804, 525, 1092, 2237, 403, 2926, 1026, 2303, 1143, 2186, 2150, 1179, 2775, 554, 886, 2443,
    1722, 1607, 1212, 2117, 1874, 1455, 1029, 2300, 2110, 1219, 2935, 394, 885, 2444, 2154, 1175,
};


static nls_mlkem_params nls_mlkem_params_for(int k) {
    nls_mlkem_params p = {k, k == 2 ? 3 : 2, 2, k == 4 ? 11 : 10, k == 4 ? 5 : 4};
    return p;
}
static uint16_t nls_q_csub(int32_t r) { r -= NLS_Q; r += (r >> 31) & NLS_Q; return (uint16_t)r; }  /* r in [0, 2q) */
static uint16_t nls_q_reduce(uint32_t x) {           /* x < 2^24 (a product of two coefficients) */
    uint32_t t = (uint32_t)(((uint64_t)x * 1290167) >> 32);
    return nls_q_csub((int32_t)(x - t * NLS_Q));
}
static uint16_t nls_q_add(uint16_t a, uint16_t b) { return nls_q_csub((int32_t)a + b); }
static uint16_t nls_q_sub(uint16_t a, uint16_t b) { return nls_q_csub((int32_t)a - b + NLS_Q); }
static uint16_t nls_q_mul(uint16_t a, uint16_t b) { return nls_q_reduce((uint32_t)a * b); }

static void nls_ntt(nls_poly *f) {                  /* Algorithm 9 */
    int i = 1;
    for (int len = 128; len >= 2; len /= 2)
        for (int start = 0; start < 256; start += 2 * len) {
            uint16_t zeta = nls_mlkem_zetas[i++];
            for (int j = start; j < start + len; j++) {
                uint16_t t = nls_q_mul(zeta, f->c[j + len]);
                f->c[j + len] = nls_q_sub(f->c[j], t);
                f->c[j] = nls_q_add(f->c[j], t);
            }
        }
}
static void nls_ntt_inv(nls_poly *f) {              /* Algorithm 10 */
    int i = 127;
    for (int len = 2; len <= 128; len *= 2)
        for (int start = 0; start < 256; start += 2 * len) {
            uint16_t zeta = nls_mlkem_zetas[i--];
            for (int j = start; j < start + len; j++) {
                uint16_t t = f->c[j];
                f->c[j] = nls_q_add(t, f->c[j + len]);
                f->c[j + len] = nls_q_mul(zeta, nls_q_sub(f->c[j + len], t));
            }
        }
    for (int j = 0; j < 256; j++) f->c[j] = nls_q_mul(f->c[j], 3303);   /* 128^-1 mod q */
}
static void nls_poly_mul_acc(nls_poly *h, const nls_poly *f, const nls_poly *g) {   /* h += f * g, Algorithms 11, 12 */
    for (int i = 0; i < 128; i++) {
        uint16_t a0 = f->c[2 * i], a1 = f->c[2 * i + 1], b0 = g->c[2 * i], b1 = g->c[2 * i + 1];
        uint16_t c0 = nls_q_add(nls_q_mul(a0, b0), nls_q_mul(nls_q_mul(a1, b1), nls_mlkem_gammas[i]));
        uint16_t c1 = nls_q_add(nls_q_mul(a0, b1), nls_q_mul(a1, b0));
        h->c[2 * i] = nls_q_add(h->c[2 * i], c0);
        h->c[2 * i + 1] = nls_q_add(h->c[2 * i + 1], c1);
    }
}
static void nls_poly_add(nls_poly *h, const nls_poly *f) { for (int i = 0; i < 256; i++) h->c[i] = nls_q_add(h->c[i], f->c[i]); }

/* Algorithms 5 and 6: d bits per coefficient, little-endian bit order */
static void nls_byte_encode(unsigned char *out, const nls_poly *f, int d) {
    memset(out, 0, (size_t)(32 * d));
    int bit = 0;
    for (int i = 0; i < 256; i++)
        for (int j = 0; j < d; j++, bit++) out[bit >> 3] |= (unsigned char)(((f->c[i] >> j) & 1) << (bit & 7));
}
static void nls_byte_decode(nls_poly *f, const unsigned char *in, int d) {   /* for d = 12 the value may be >= q */
    int bit = 0;
    for (int i = 0; i < 256; i++) {
        uint32_t v = 0;
        for (int j = 0; j < d; j++, bit++) v |= (uint32_t)((in[bit >> 3] >> (bit & 7)) & 1) << j;
        f->c[i] = (uint16_t)v;
    }
}
static uint16_t nls_compress(uint16_t x, int d) {   /* round(2^d x / q) mod 2^d, as floor((2^(d+1) x + q) / 2q) */
    uint64_t v = ((uint64_t)x << (d + 1)) + NLS_Q;
    return (uint16_t)(((v * 2580335) >> 34) & ((1u << d) - 1));       /* exact division by 6658 for v < 2^24 */
}
static uint16_t nls_decompress(uint16_t y, int d) { return (uint16_t)(((uint32_t)y * NLS_Q + (1u << (d - 1))) >> d); }

static void nls_sample_ntt(nls_poly *a, const unsigned char rho[32], int j, int i) {   /* Algorithm 7 (public data) */
    unsigned char seed[34], buf[168];
    memcpy(seed, rho, 32); seed[32] = (unsigned char)j; seed[33] = (unsigned char)i;
    nls_keccak x;
    nls_keccak_init(&x, 168, 0x1f);
    nls_keccak_absorb(&x, seed, 34);
    int n = 0;
    while (n < 256) {
        nls_keccak_squeeze(&x, buf, 168);
        for (int p = 0; p + 3 <= 168 && n < 256; p += 3) {
            uint16_t d1 = (uint16_t)(buf[p] | (buf[p + 1] & 15) << 8), d2 = (uint16_t)(buf[p + 1] >> 4 | buf[p + 2] << 4);
            if (d1 < NLS_Q) a->c[n++] = d1;
            if (d2 < NLS_Q && n < 256) a->c[n++] = d2;
        }
    }
}
static void nls_sample_cbd(nls_poly *f, const unsigned char s[32], unsigned char b, int eta) {   /* PRF and Algorithm 8 */
    unsigned char in[33], buf[192];
    memcpy(in, s, 32); in[32] = b;
    nls_shake(in, 33, 256, buf, 64 * eta);
    for (int i = 0; i < 256; i++) {
        int x = 0, y = 0;
        for (int j = 0; j < eta; j++) {
            int bx = 2 * i * eta + j, by = 2 * i * eta + eta + j;
            x += (buf[bx >> 3] >> (bx & 7)) & 1;
            y += (buf[by >> 3] >> (by & 7)) & 1;
        }
        f->c[i] = nls_q_csub(x - y + NLS_Q);
    }
    memset(buf, 0, sizeof buf);
}

/* Algorithm 13: ek is 384k + 32 bytes, dk 384k */
static void nls_kpke_keygen(const nls_mlkem_params *p, const unsigned char d[32], unsigned char *ek, unsigned char *dk) {
    unsigned char in[33], g[64];
    memcpy(in, d, 32); in[32] = (unsigned char)p->k;
    nls_sha3(in, 33, 512, g);
    const unsigned char *rho = g, *sigma = g + 32;
    nls_poly s[NLS_KMAX], e[NLS_KMAX], a;
    unsigned char n = 0;
    for (int i = 0; i < p->k; i++) nls_sample_cbd(&s[i], sigma, n++, p->eta1);
    for (int i = 0; i < p->k; i++) nls_sample_cbd(&e[i], sigma, n++, p->eta1);
    for (int i = 0; i < p->k; i++) { nls_ntt(&s[i]); nls_ntt(&e[i]); }
    for (int i = 0; i < p->k; i++) {
        nls_poly t = e[i];
        for (int j = 0; j < p->k; j++) { nls_sample_ntt(&a, rho, j, i); nls_poly_mul_acc(&t, &a, &s[j]); }
        nls_byte_encode(ek + 384 * i, &t, 12);
        nls_byte_encode(dk + 384 * i, &s[i], 12);
    }
    memcpy(ek + 384 * p->k, rho, 32);
    memset(s, 0, sizeof s); memset(e, 0, sizeof e); memset(g, 0, sizeof g); memset(in, 0, sizeof in);
}
/* Algorithm 14: c is 32 (du k + dv) bytes */
static void nls_kpke_encrypt(const nls_mlkem_params *p, const unsigned char *ek, const unsigned char m[32],
                             const unsigned char r[32], unsigned char *c) {
    nls_poly t[NLS_KMAX], y[NLS_KMAX], a, u, v, e;
    const unsigned char *rho = ek + 384 * p->k;
    for (int i = 0; i < p->k; i++) nls_byte_decode(&t[i], ek + 384 * i, 12);
    unsigned char n = 0;
    for (int i = 0; i < p->k; i++) { nls_sample_cbd(&y[i], r, n++, p->eta1); }
    for (int i = 0; i < p->k; i++) nls_ntt(&y[i]);
    for (int i = 0; i < p->k; i++) {                /* u[i] = NTT^-1(sum_j A[j][i] y[j]) + e1[i] */
        memset(&u, 0, sizeof u);
        for (int j = 0; j < p->k; j++) { nls_sample_ntt(&a, rho, i, j); nls_poly_mul_acc(&u, &a, &y[j]); }
        nls_ntt_inv(&u);
        nls_sample_cbd(&e, r, (unsigned char)(n + i), p->eta2);
        nls_poly_add(&u, &e);
        for (int x = 0; x < 256; x++) u.c[x] = nls_compress(u.c[x], p->du);
        nls_byte_encode(c + 32 * p->du * i, &u, p->du);
    }
    n = (unsigned char)(n + p->k);
    memset(&v, 0, sizeof v);
    for (int j = 0; j < p->k; j++) nls_poly_mul_acc(&v, &t[j], &y[j]);
    nls_ntt_inv(&v);
    nls_sample_cbd(&e, r, n, p->eta2);
    nls_poly_add(&v, &e);
    nls_poly mu;
    for (int x = 0; x < 256; x++) mu.c[x] = nls_decompress((uint16_t)((m[x >> 3] >> (x & 7)) & 1), 1);
    nls_poly_add(&v, &mu);
    for (int x = 0; x < 256; x++) v.c[x] = nls_compress(v.c[x], p->dv);
    nls_byte_encode(c + 32 * p->du * p->k, &v, p->dv);
    memset(y, 0, sizeof y); memset(&e, 0, sizeof e); memset(&mu, 0, sizeof mu);
}
/* Algorithm 15 */
static void nls_kpke_decrypt(const nls_mlkem_params *p, const unsigned char *dk, const unsigned char *c, unsigned char m[32]) {
    nls_poly u, v, s, w;
    memset(&w, 0, sizeof w);
    for (int i = 0; i < p->k; i++) {
        nls_byte_decode(&u, c + 32 * p->du * i, p->du);
        for (int x = 0; x < 256; x++) u.c[x] = nls_decompress(u.c[x], p->du);
        nls_ntt(&u);
        nls_byte_decode(&s, dk + 384 * i, 12);
        nls_poly_mul_acc(&w, &s, &u);
    }
    nls_ntt_inv(&w);
    nls_byte_decode(&v, c + 32 * p->du * p->k, p->dv);
    for (int x = 0; x < 256; x++) v.c[x] = nls_q_sub(nls_decompress(v.c[x], p->dv), w.c[x]);
    memset(m, 0, 32);
    for (int x = 0; x < 256; x++) m[x >> 3] |= (unsigned char)(nls_compress(v.c[x], 1) << (x & 7));
    memset(&s, 0, sizeof s); memset(&w, 0, sizeof w); memset(&v, 0, sizeof v);
}
static long nls_mlkem_ek_len(int k) { return 384L * k + 32; }
static long nls_mlkem_dk_len(int k) { return 768L * k + 96; }
static long nls_mlkem_ct_len(int k) { nls_mlkem_params p = nls_mlkem_params_for(k); return 32L * (p.du * k + p.dv); }

/* Algorithm 16: dk = dk_pke || ek || H(ek) || z */
static void nls_mlkem_keygen(int k, const unsigned char d[32], const unsigned char z[32], unsigned char *ek, unsigned char *dk) {
    nls_mlkem_params p = nls_mlkem_params_for(k);
    nls_kpke_keygen(&p, d, ek, dk);
    long el = nls_mlkem_ek_len(k);
    memcpy(dk + 384 * k, ek, (size_t)el);
    nls_sha3(ek, el, 256, dk + 384 * k + el);
    memcpy(dk + 384 * k + el + 32, z, 32);
}
/* Section 7.2: the encapsulation key's coefficients must all be below q */
static int nls_mlkem_ek_ok(int k, const unsigned char *ek) {
    nls_poly t;
    unsigned char back[384];
    for (int i = 0; i < k; i++) {
        nls_byte_decode(&t, ek + 384 * i, 12);
        for (int x = 0; x < 256; x++) t.c[x] = (uint16_t)(t.c[x] % NLS_Q);   /* public data */
        nls_byte_encode(back, &t, 12);
        if (memcmp(back, ek + 384 * i, 384) != 0) return 0;
    }
    return 1;
}
/* Section 7.3: the hash stored in dk must match its ek (public check; dk is the caller's own key) */
static int nls_mlkem_dk_ok(int k, const unsigned char *dk) {
    unsigned char h[32];
    long el = nls_mlkem_ek_len(k);
    nls_sha3(dk + 384 * k, el, 256, h);
    return memcmp(h, dk + 384 * k + el, 32) == 0;
}
/* Algorithm 17: c is written to c, the shared key to key */
static void nls_mlkem_encaps(int k, const unsigned char *ek, const unsigned char m[32], unsigned char *c, unsigned char key[32]) {
    nls_mlkem_params p = nls_mlkem_params_for(k);
    unsigned char in[64], g[64];
    memcpy(in, m, 32);
    nls_sha3(ek, nls_mlkem_ek_len(k), 256, in + 32);
    nls_sha3(in, 64, 512, g);
    memcpy(key, g, 32);
    nls_kpke_encrypt(&p, ek, m, g + 32, c);
    memset(in, 0, sizeof in); memset(g, 0, sizeof g);
}
/* Algorithm 18, with implicit rejection: a ciphertext that does not re-encrypt to itself yields J(z || c) */
static void nls_mlkem_decaps(int k, const unsigned char *dk, const unsigned char *c, unsigned char key[32]) {
    nls_mlkem_params p = nls_mlkem_params_for(k);
    long el = nls_mlkem_ek_len(k), cl = nls_mlkem_ct_len(k);
    const unsigned char *ek = dk + 384 * k, *h = dk + 384 * k + el, *z = dk + 384 * k + el + 32;
    unsigned char in[64], g[64], reject[32], c2[1568];
    nls_kpke_decrypt(&p, dk, c, in);
    memcpy(in + 32, h, 32);
    nls_sha3(in, 64, 512, g);
    nls_keccak j;
    nls_keccak_init(&j, 136, 0x1f);
    nls_keccak_absorb(&j, z, 32);
    nls_keccak_absorb(&j, c, cl);
    nls_keccak_squeeze(&j, reject, 32);
    nls_kpke_encrypt(&p, ek, in, g + 32, c2);
    unsigned char diff = 0;
    for (long i = 0; i < cl; i++) diff |= c[i] ^ c2[i];
    unsigned char keep = (unsigned char)(((uint32_t)diff - 1) >> 8);   /* 0xff if equal, 0 if not */
    for (int i = 0; i < 32; i++) key[i] = (unsigned char)((g[i] & keep) | (reject[i] & ~keep));
    memset(in, 0, sizeof in); memset(g, 0, sizeof g); memset(reject, 0, sizeof reject); memset(c2, 0, sizeof c2);
}

/* std.crypto entry points for ML-KEM-768. Sizes are checked by std.crypto; key checks fail with an error. */
nls_bytes *nls_crypto_mlkem768_keygen(nls_bytes *d, nls_bytes *z) {   /* dk; ek is inside it */
    unsigned char ek[1184];
    nls_bytes *dk = nls_bytes_new(2400);
    nls_mlkem_keygen(3, d->data, z->data, ek, dk->data);
    dk->len = 2400;
    return dk;
}
nls_bytes *nls_crypto_mlkem768_encaps(nls_bytes *ek, nls_bytes *m) {   /* c || key */
    if (!nls_mlkem_ek_ok(3, ek->data)) { nls_fail("ML-KEM-768 encapsulation key is not valid", "a coefficient is not below q"); return nls_bytes_new(0); }
    nls_bytes *out = nls_bytes_new(1088 + 32);
    nls_mlkem_encaps(3, ek->data, m->data, out->data, out->data + 1088);
    out->len = 1088 + 32;
    return out;
}
nls_bytes *nls_crypto_mlkem768_decaps(nls_bytes *dk, nls_bytes *c) {
    if (!nls_mlkem_dk_ok(3, dk->data)) { nls_fail("ML-KEM-768 decapsulation key is not valid", "its hash of the encapsulation key does not match"); return nls_bytes_new(0); }
    nls_bytes *key = nls_bytes_new(32);
    nls_mlkem_decaps(3, dk->data, c->data, key->data);
    key->len = 32;
    return key;
}
int64_t nls_crypto_mlkem768_ek_ok(nls_bytes *ek) { return nls_mlkem_ek_ok(3, ek->data); }
int64_t nls_crypto_mlkem768_dk_ok(nls_bytes *dk) { return nls_mlkem_dk_ok(3, dk->data); }

/* -- SHA-256, SHA-384 and SHA-512 (FIPS 180-4) ------------------------------------------------------------------
   Plain rotations, additions and Boolean functions on 32- or 64-bit words: nothing depends on the data but its
   length. */
static const uint32_t nls_sha256_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static const uint64_t nls_sha512_k[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL,
    0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL, 0x12835b0145706fbeULL,
    0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL, 0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL,
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL, 0x983e5152ee66dfabULL,
    0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL,
    0x53380d139d95b3dfULL, 0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL,
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL, 0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL,
    0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL,
    0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL, 0xca273eceea26619cULL,
    0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL,
    0x113f9804bef90daeULL, 0x1b710b35131c471bULL, 0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL,
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};
#define NLS_ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define NLS_ROR64(x, n) (((x) >> (n)) | ((x) << (64 - (n))))
static void nls_sha256_block(uint32_t h[8], const unsigned char *p) {
    uint32_t w[64], a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = NLS_ROR32(w[i - 15], 7) ^ NLS_ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = NLS_ROR32(w[i - 2], 17) ^ NLS_ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = k + (NLS_ROR32(e, 6) ^ NLS_ROR32(e, 11) ^ NLS_ROR32(e, 25)) + ((e & f) ^ (~e & g)) + nls_sha256_k[i] + w[i];
        uint32_t t2 = (NLS_ROR32(a, 2) ^ NLS_ROR32(a, 13) ^ NLS_ROR32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}
static void nls_sha512_block(uint64_t h[8], const unsigned char *p) {
    uint64_t w[80], a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 16; i++) { w[i] = 0; for (int j = 0; j < 8; j++) w[i] = w[i] << 8 | p[8 * i + j]; }
    for (int i = 16; i < 80; i++) {
        uint64_t s0 = NLS_ROR64(w[i - 15], 1) ^ NLS_ROR64(w[i - 15], 8) ^ (w[i - 15] >> 7);
        uint64_t s1 = NLS_ROR64(w[i - 2], 19) ^ NLS_ROR64(w[i - 2], 61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    for (int i = 0; i < 80; i++) {
        uint64_t t1 = k + (NLS_ROR64(e, 14) ^ NLS_ROR64(e, 18) ^ NLS_ROR64(e, 41)) + ((e & f) ^ (~e & g)) + nls_sha512_k[i] + w[i];
        uint64_t t2 = (NLS_ROR64(a, 28) ^ NLS_ROR64(a, 34) ^ NLS_ROR64(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
        k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}
/* SHA-256 of p[0..n) into out (32 bytes) */
static void nls_sha256(const unsigned char *p, long n, unsigned char *out) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char last[128];
    long full = n / 64 * 64, rest = n - full;
    for (long i = 0; i < full; i += 64) nls_sha256_block(h, p + i);
    memset(last, 0, sizeof last);
    if (rest) memcpy(last, p + full, (size_t)rest);
    last[rest] = 0x80;
    long tail = rest < 56 ? 64 : 128;
    uint64_t bits = (uint64_t)n * 8;
    for (int i = 0; i < 8; i++) last[tail - 1 - i] = (unsigned char)(bits >> (8 * i));
    for (long i = 0; i < tail; i += 64) nls_sha256_block(h, last + i);
    for (int i = 0; i < 8; i++) { out[4 * i] = (unsigned char)(h[i] >> 24); out[4 * i + 1] = (unsigned char)(h[i] >> 16); out[4 * i + 2] = (unsigned char)(h[i] >> 8); out[4 * i + 3] = (unsigned char)h[i]; }
    memset(last, 0, sizeof last);
}
/* SHA-384 (outlen 48) or SHA-512 (outlen 64) of p[0..n) */
static void nls_sha512_family(const unsigned char *p, long n, unsigned char *out, int outlen) {
    static const uint64_t iv512[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                                      0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
    static const uint64_t iv384[8] = {0xcbbb9d5dc1059ed8ULL, 0x629a292a367cd507ULL, 0x9159015a3070dd17ULL, 0x152fecd8f70e5939ULL,
                                      0x67332667ffc00b31ULL, 0x8eb44a8768581511ULL, 0xdb0c2e0d64f98fa7ULL, 0x47b5481dbefa4fa4ULL};
    uint64_t h[8];
    memcpy(h, outlen == 48 ? iv384 : iv512, sizeof h);
    unsigned char last[256];
    long full = n / 128 * 128, rest = n - full;
    for (long i = 0; i < full; i += 128) nls_sha512_block(h, p + i);
    memset(last, 0, sizeof last);
    if (rest) memcpy(last, p + full, (size_t)rest);
    last[rest] = 0x80;
    long tail = rest < 112 ? 128 : 256;
    uint64_t bits = (uint64_t)n * 8;   /* the top 64 bits of the 128-bit length stay zero */
    for (int i = 0; i < 8; i++) last[tail - 1 - i] = (unsigned char)(bits >> (8 * i));
    for (long i = 0; i < tail; i += 128) nls_sha512_block(h, last + i);
    for (int i = 0; i < outlen; i++) out[i] = (unsigned char)(h[i / 8] >> (56 - 8 * (i % 8)));
    memset(last, 0, sizeof last);
}
/* bits: 256, 384 or 512 (checked by std.crypto) */
nls_bytes *nls_crypto_sha2(nls_bytes *data, int64_t bits) {
    nls_bytes *b = nls_bytes_new((long)(bits / 8));
    if (bits == 256) nls_sha256(data->data, data->len, b->data);
    else nls_sha512_family(data->data, data->len, b->data, (int)(bits / 8));
    b->len = (long)(bits / 8);
    return b;
}

/* -- ChaCha20 and Poly1305 (RFC 8439) ---------------------------------------------------------------------------- */
static uint32_t nls_le32(const unsigned char *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static void nls_put_le32(unsigned char *p, uint32_t v) { p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8); p[2] = (unsigned char)(v >> 16); p[3] = (unsigned char)(v >> 24); }
#define NLS_QR(a, b, c, d) \
    a += b; d ^= a; d = (d << 16) | (d >> 16); c += d; b ^= c; b = (b << 12) | (b >> 20); \
    a += b; d ^= a; d = (d << 8) | (d >> 24); c += d; b ^= c; b = (b << 7) | (b >> 25);
static void nls_chacha20_block(const unsigned char key[32], uint32_t counter, const unsigned char nonce[12], unsigned char out[64]) {
    uint32_t s[16], x[16];
    s[0] = 0x61707865; s[1] = 0x3320646e; s[2] = 0x79622d32; s[3] = 0x6b206574;
    for (int i = 0; i < 8; i++) s[4 + i] = nls_le32(key + 4 * i);
    s[12] = counter;
    for (int i = 0; i < 3; i++) s[13 + i] = nls_le32(nonce + 4 * i);
    memcpy(x, s, sizeof x);
    for (int i = 0; i < 10; i++) {
        NLS_QR(x[0], x[4], x[8], x[12]) NLS_QR(x[1], x[5], x[9], x[13]) NLS_QR(x[2], x[6], x[10], x[14]) NLS_QR(x[3], x[7], x[11], x[15])
        NLS_QR(x[0], x[5], x[10], x[15]) NLS_QR(x[1], x[6], x[11], x[12]) NLS_QR(x[2], x[7], x[8], x[13]) NLS_QR(x[3], x[4], x[9], x[14])
    }
    for (int i = 0; i < 16; i++) nls_put_le32(out + 4 * i, x[i] + s[i]);
    memset(x, 0, sizeof x); memset(s, 0, sizeof s);
}
/* out = in XOR the key stream from block `counter` on; n may be any length */
static void nls_chacha20_xor(const unsigned char key[32], uint32_t counter, const unsigned char nonce[12],
                             const unsigned char *in, unsigned char *out, long n) {
    unsigned char ks[64];
    for (long i = 0; i < n; i += 64, counter++) {
        nls_chacha20_block(key, counter, nonce, ks);
        long m = n - i < 64 ? n - i : 64;
        for (long j = 0; j < m; j++) out[i + j] = in[i + j] ^ ks[j];
    }
    memset(ks, 0, sizeof ks);
}

/* Poly1305 with five 26-bit limbs; products fit in 64 bits. */
typedef struct { uint32_t r[5], h[5], pad[4]; } nls_poly1305;
static void nls_poly1305_init(nls_poly1305 *p, const unsigned char key[32]) {
    p->r[0] = nls_le32(key) & 0x3ffffff;
    p->r[1] = (nls_le32(key + 3) >> 2) & 0x3ffff03;
    p->r[2] = (nls_le32(key + 6) >> 4) & 0x3ffc0ff;
    p->r[3] = (nls_le32(key + 9) >> 6) & 0x3f03fff;
    p->r[4] = (nls_le32(key + 12) >> 8) & 0x00fffff;
    for (int i = 0; i < 5; i++) p->h[i] = 0;
    for (int i = 0; i < 4; i++) p->pad[i] = nls_le32(key + 16 + 4 * i);
}
static void nls_poly1305_block(nls_poly1305 *p, const unsigned char m[16], uint32_t hibit) {
    uint32_t r0 = p->r[0], r1 = p->r[1], r2 = p->r[2], r3 = p->r[3], r4 = p->r[4];
    uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0 = p->h[0] + (nls_le32(m) & 0x3ffffff), h1 = p->h[1] + ((nls_le32(m + 3) >> 2) & 0x3ffffff),
             h2 = p->h[2] + ((nls_le32(m + 6) >> 4) & 0x3ffffff), h3 = p->h[3] + ((nls_le32(m + 9) >> 6) & 0x3ffffff),
             h4 = p->h[4] + ((nls_le32(m + 12) >> 8) | hibit);
    uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
    uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
    uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
    uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
    uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;
    uint64_t c;
    c = d0 >> 26; h0 = (uint32_t)d0 & 0x3ffffff; d1 += c;
    c = d1 >> 26; h1 = (uint32_t)d1 & 0x3ffffff; d2 += c;
    c = d2 >> 26; h2 = (uint32_t)d2 & 0x3ffffff; d3 += c;
    c = d3 >> 26; h3 = (uint32_t)d3 & 0x3ffffff; d4 += c;
    c = d4 >> 26; h4 = (uint32_t)d4 & 0x3ffffff;
    h0 += (uint32_t)c * 5; c = h0 >> 26; h0 &= 0x3ffffff; h1 += (uint32_t)c;
    p->h[0] = h0; p->h[1] = h1; p->h[2] = h2; p->h[3] = h3; p->h[4] = h4;
}
/* absorbs n bytes; a partial final block is padded with zeros, as the AEAD construction pads each part to 16 */
static void nls_poly1305_update_padded(nls_poly1305 *p, const unsigned char *m, long n) {
    unsigned char last[16];
    long full = n / 16 * 16;
    for (long i = 0; i < full; i += 16) nls_poly1305_block(p, m + i, 1u << 24);
    if (n > full) {
        memset(last, 0, 16);
        memcpy(last, m + full, (size_t)(n - full));
        nls_poly1305_block(p, last, 1u << 24);
    }
}
static void nls_poly1305_finish(nls_poly1305 *p, unsigned char tag[16]) {
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4], c;
    c = h1 >> 26; h1 &= 0x3ffffff; h2 += c;
    c = h2 >> 26; h2 &= 0x3ffffff; h3 += c;
    c = h3 >> 26; h3 &= 0x3ffffff; h4 += c;
    c = h4 >> 26; h4 &= 0x3ffffff; h0 += c * 5;
    c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    /* g = h + 5 - 2^130; keep g if it did not go negative */
    uint32_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3ffffff;
    uint32_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffff;
    uint32_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffff;
    uint32_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffff;
    uint32_t g4 = h4 + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1;   /* all ones if g4 did not borrow */
    h0 = (h0 & ~mask) | (g0 & mask); h1 = (h1 & ~mask) | (g1 & mask); h2 = (h2 & ~mask) | (g2 & mask);
    h3 = (h3 & ~mask) | (g3 & mask); h4 = (h4 & ~mask) | (g4 & mask);
    uint64_t f;
    f = (uint64_t)(h0 | h1 << 26) + p->pad[0]; nls_put_le32(tag, (uint32_t)f);
    f = (uint64_t)((h1 >> 6) | (h2 << 20)) + p->pad[1] + (f >> 32); nls_put_le32(tag + 4, (uint32_t)f);
    f = (uint64_t)((h2 >> 12) | (h3 << 14)) + p->pad[2] + (f >> 32); nls_put_le32(tag + 8, (uint32_t)f);
    f = (uint64_t)((h3 >> 18) | (h4 << 8)) + p->pad[3] + (f >> 32); nls_put_le32(tag + 12, (uint32_t)f);
    memset(p, 0, sizeof *p);
}
static void nls_chacha_poly_tag(const unsigned char key[32], const unsigned char nonce[12], const unsigned char *aad, long alen,
                                const unsigned char *ct, long clen, unsigned char tag[16]) {
    unsigned char block[64], lens[16];
    nls_chacha20_block(key, 0, nonce, block);
    nls_poly1305 p;
    nls_poly1305_init(&p, block);
    nls_poly1305_update_padded(&p, aad, alen);
    nls_poly1305_update_padded(&p, ct, clen);
    for (int i = 0; i < 8; i++) { lens[i] = (unsigned char)((uint64_t)alen >> (8 * i)); lens[8 + i] = (unsigned char)((uint64_t)clen >> (8 * i)); }
    nls_poly1305_block(&p, lens, 1u << 24);
    nls_poly1305_finish(&p, tag);
    memset(block, 0, sizeof block);
}

/* -- AES (FIPS 197) ---------------------------------------------------------------------------------------------
   The S-box is computed, not looked up: the inverse in GF(2^8) is x^254, worked out on eight bytes at once in a
   64-bit word, then the affine map. No table is indexed by a secret byte. On x86-64 processors with AES-NI the
   rounds run on the AES instructions instead (selected once at run time; NEURALESE_CRYPTO_PORTABLE=1 forces the
   portable code, for testing). */
static uint64_t nls_gf_mul8(uint64_t a, uint64_t b) {   /* eight GF(2^8) products, one per byte */
    uint64_t r = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t bit = (b >> i) & 0x0101010101010101ULL;
        r ^= a & (bit * 0xff);
        uint64_t hi = (a >> 7) & 0x0101010101010101ULL;
        a = ((a & 0x7f7f7f7f7f7f7f7fULL) << 1) ^ (hi * 0x1b);
    }
    return r;
}
static uint64_t nls_rotl8x8(uint64_t x, int k) {        /* each byte rotated left by k */
    uint64_t lo = 0x0101010101010101ULL * (0xffu >> (8 - k)), hi = 0x0101010101010101ULL * ((0xffu << k) & 0xff);
    return ((x << k) & hi) | ((x >> (8 - k)) & lo);
}
static uint64_t nls_aes_sbox8(uint64_t x) {
    uint64_t x2 = nls_gf_mul8(x, x), x3 = nls_gf_mul8(x2, x), x6 = nls_gf_mul8(x3, x3), x12 = nls_gf_mul8(x6, x6);
    uint64_t x15 = nls_gf_mul8(x12, x3), x30 = nls_gf_mul8(x15, x15), x60 = nls_gf_mul8(x30, x30);
    uint64_t x120 = nls_gf_mul8(x60, x60), x240 = nls_gf_mul8(x120, x120), x252 = nls_gf_mul8(x240, x12);
    uint64_t inv = nls_gf_mul8(x252, x2);
    return inv ^ nls_rotl8x8(inv, 1) ^ nls_rotl8x8(inv, 2) ^ nls_rotl8x8(inv, 3) ^ nls_rotl8x8(inv, 4) ^ 0x6363636363636363ULL;
}
static void nls_aes_subbytes(unsigned char s[16]) {
    uint64_t a = 0, b = 0;
    for (int i = 0; i < 8; i++) { a |= (uint64_t)s[i] << (8 * i); b |= (uint64_t)s[8 + i] << (8 * i); }
    a = nls_aes_sbox8(a); b = nls_aes_sbox8(b);
    for (int i = 0; i < 8; i++) { s[i] = (unsigned char)(a >> (8 * i)); s[8 + i] = (unsigned char)(b >> (8 * i)); }
}
typedef struct { int rounds; unsigned char rk[15][16]; } nls_aes;
static void nls_aes_init(nls_aes *a, const unsigned char *key, int keylen) {   /* keylen 16 or 32 */
    int nk = keylen / 4, total = 4 * ((a->rounds = nk + 6) + 1);
    unsigned char w[60][4];
    unsigned char rcon = 1;
    for (int i = 0; i < nk; i++) memcpy(w[i], key + 4 * i, 4);
    for (int i = nk; i < total; i++) {
        unsigned char t[4];
        memcpy(t, w[i - 1], 4);
        if (i % nk == 0 || (nk > 6 && i % nk == 4)) {
            if (i % nk == 0) { unsigned char x = t[0]; t[0] = t[1]; t[1] = t[2]; t[2] = t[3]; t[3] = x; }
            uint64_t v = (uint64_t)t[0] | (uint64_t)t[1] << 8 | (uint64_t)t[2] << 16 | (uint64_t)t[3] << 24;
            v = nls_aes_sbox8(v);
            for (int j = 0; j < 4; j++) t[j] = (unsigned char)(v >> (8 * j));
            if (i % nk == 0) { t[0] ^= rcon; rcon = (unsigned char)((rcon << 1) ^ ((rcon >> 7) * 0x1b)); }
        }
        for (int j = 0; j < 4; j++) w[i][j] = w[i - nk][j] ^ t[j];
    }
    for (int r = 0; r <= a->rounds; r++) memcpy(a->rk[r], w[4 * r], 16);
    memset(w, 0, sizeof w);
}
static unsigned char nls_xtime(unsigned char x) { return (unsigned char)((x << 1) ^ ((x >> 7) * 0x1b)); }
static void nls_aes_encrypt_portable(const nls_aes *a, const unsigned char in[16], unsigned char out[16]) {
    unsigned char s[16], t[16];
    for (int i = 0; i < 16; i++) s[i] = in[i] ^ a->rk[0][i];
    for (int r = 1; r <= a->rounds; r++) {
        nls_aes_subbytes(s);
        for (int c = 0; c < 4; c++) for (int row = 0; row < 4; row++) t[4 * c + row] = s[4 * ((c + row) % 4) + row];   /* ShiftRows */
        if (r < a->rounds) {
            for (int c = 0; c < 4; c++) {   /* MixColumns */
                unsigned char *col = t + 4 * c, a0 = col[0], a1 = col[1], a2 = col[2], a3 = col[3], all = a0 ^ a1 ^ a2 ^ a3;
                s[4 * c] = a0 ^ all ^ nls_xtime(a0 ^ a1);
                s[4 * c + 1] = a1 ^ all ^ nls_xtime(a1 ^ a2);
                s[4 * c + 2] = a2 ^ all ^ nls_xtime(a2 ^ a3);
                s[4 * c + 3] = a3 ^ all ^ nls_xtime(a3 ^ a0);
            }
        } else memcpy(s, t, 16);
        for (int i = 0; i < 16; i++) s[i] ^= a->rk[r][i];
    }
    memcpy(out, s, 16);
    memset(s, 0, sizeof s); memset(t, 0, sizeof t);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define NLS_HAVE_AESNI 1
__attribute__((target("aes,sse4.1"))) static void nls_aes_ctr_aesni(const nls_aes *a, unsigned char ctr[16], const unsigned char *in, unsigned char *out, long n) {
    __m128i rk[15];
    for (int r = 0; r <= a->rounds; r++) rk[r] = _mm_loadu_si128((const __m128i *)a->rk[r]);
    uint32_t c = (uint32_t)ctr[12] << 24 | (uint32_t)ctr[13] << 16 | (uint32_t)ctr[14] << 8 | ctr[15];
    unsigned char ks[16];
    for (long i = 0; i < n; i += 16) {
        ctr[12] = (unsigned char)(c >> 24); ctr[13] = (unsigned char)(c >> 16); ctr[14] = (unsigned char)(c >> 8); ctr[15] = (unsigned char)c;
        c++;
        __m128i x = _mm_xor_si128(_mm_loadu_si128((const __m128i *)ctr), rk[0]);
        for (int r = 1; r < a->rounds; r++) x = _mm_aesenc_si128(x, rk[r]);
        x = _mm_aesenclast_si128(x, rk[a->rounds]);
        _mm_storeu_si128((__m128i *)ks, x);
        long m = n - i < 16 ? n - i : 16;
        for (long j = 0; j < m; j++) out[i + j] = in[i + j] ^ ks[j];
    }
    ctr[12] = (unsigned char)(c >> 24); ctr[13] = (unsigned char)(c >> 16); ctr[14] = (unsigned char)(c >> 8); ctr[15] = (unsigned char)c;
    memset(ks, 0, sizeof ks);
}
/* GF(2^128) product for GHASH with PCLMULQDQ, on byte-reversed values (Intel's carry-less multiplication paper). */
__attribute__((target("pclmul,sse4.1"))) static __m128i nls_gfmul_clmul(__m128i a, __m128i b) {
    __m128i t3 = _mm_clmulepi64_si128(a, b, 0x00), t4 = _mm_clmulepi64_si128(a, b, 0x10);
    __m128i t5 = _mm_clmulepi64_si128(a, b, 0x01), t6 = _mm_clmulepi64_si128(a, b, 0x11);
    t4 = _mm_xor_si128(t4, t5);
    t5 = _mm_slli_si128(t4, 8); t4 = _mm_srli_si128(t4, 8);
    t3 = _mm_xor_si128(t3, t5); t6 = _mm_xor_si128(t6, t4);
    __m128i t7 = _mm_srli_epi32(t3, 31), t8 = _mm_srli_epi32(t6, 31);
    t3 = _mm_slli_epi32(t3, 1); t6 = _mm_slli_epi32(t6, 1);
    __m128i t9 = _mm_srli_si128(t7, 12);
    t8 = _mm_slli_si128(t8, 4); t7 = _mm_slli_si128(t7, 4);
    t3 = _mm_or_si128(t3, t7); t6 = _mm_or_si128(t6, t8); t6 = _mm_or_si128(t6, t9);
    t7 = _mm_slli_epi32(t3, 31); t8 = _mm_slli_epi32(t3, 30); t9 = _mm_slli_epi32(t3, 25);
    t7 = _mm_xor_si128(t7, t8); t7 = _mm_xor_si128(t7, t9);
    t8 = _mm_srli_si128(t7, 4); t7 = _mm_slli_si128(t7, 12);
    t3 = _mm_xor_si128(t3, t7);
    __m128i t2 = _mm_srli_epi32(t3, 1); t4 = _mm_srli_epi32(t3, 2); t5 = _mm_srli_epi32(t3, 7);
    t2 = _mm_xor_si128(t2, t4); t2 = _mm_xor_si128(t2, t5); t2 = _mm_xor_si128(t2, t8);
    t3 = _mm_xor_si128(t3, t2);
    return _mm_xor_si128(t6, t3);
}
__attribute__((target("pclmul,sse4.1,ssse3"))) static void nls_ghash_clmul(const unsigned char h[16], unsigned char y[16], const unsigned char *p, long n) {
    const __m128i rev = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i hh = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)h), rev);
    __m128i acc = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)y), rev);
    unsigned char last[16];
    for (long i = 0; i < n; i += 16) {
        const unsigned char *blk = p + i;
        if (n - i < 16) { memset(last, 0, 16); memcpy(last, p + i, (size_t)(n - i)); blk = last; }
        acc = _mm_xor_si128(acc, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)blk), rev));
        acc = nls_gfmul_clmul(acc, hh);
    }
    _mm_storeu_si128((__m128i *)y, _mm_shuffle_epi8(acc, rev));
}
static int nls_aesni_ok(void) {
    static int ok = -1;
    if (ok < 0) {
        const char *e = getenv("NEURALESE_CRYPTO_PORTABLE");
        __builtin_cpu_init();
        ok = !(e && e[0] == '1') && __builtin_cpu_supports("aes") && __builtin_cpu_supports("pclmul") &&
             __builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("ssse3");
    }
    return ok;
}
#else
static int nls_aesni_ok(void) { return 0; }
#endif
/* 1 when AES-GCM runs on the CPU's AES and carry-less multiply instructions, 0 on the portable path */
int64_t nls_crypto_aes_hw(void) { return nls_aesni_ok(); }

/* AES-CTR with the 32-bit counter in the last four bytes of ctr, which is advanced past the blocks used */
static void nls_aes_ctr(const nls_aes *a, unsigned char ctr[16], const unsigned char *in, unsigned char *out, long n) {
#ifdef NLS_HAVE_AESNI
    if (nls_aesni_ok()) { nls_aes_ctr_aesni(a, ctr, in, out, n); return; }
#endif
    unsigned char ks[16];
    for (long i = 0; i < n; i += 16) {
        nls_aes_encrypt_portable(a, ctr, ks);
        for (int j = 15; j >= 12; j--) if (++ctr[j]) break;   /* the counter is public */
        long m = n - i < 16 ? n - i : 16;
        for (long j = 0; j < m; j++) out[i + j] = in[i + j] ^ ks[j];
    }
    memset(ks, 0, sizeof ks);
}
/* GHASH: y = (y XOR block) * h for each 16-byte block of p (the last one padded with zeros). The portable product
   goes through all 128 bits of one operand with masks, never branching on them. */
static void nls_ghash(const unsigned char h[16], unsigned char y[16], const unsigned char *p, long n) {
    if (n == 0) return;
#ifdef NLS_HAVE_AESNI
    if (nls_aesni_ok()) { nls_ghash_clmul(h, y, p, n); return; }
#endif
    uint64_t hh = 0, hl = 0;
    for (int i = 0; i < 8; i++) { hh = hh << 8 | h[i]; hl = hl << 8 | h[8 + i]; }
    unsigned char last[16];
    for (long i = 0; i < n; i += 16) {
        const unsigned char *blk = p + i;
        if (n - i < 16) { memset(last, 0, 16); memcpy(last, p + i, (size_t)(n - i)); blk = last; }
        uint64_t xh = 0, xl = 0, zh = 0, zl = 0, vh = hh, vl = hl;
        for (int j = 0; j < 8; j++) { xh = xh << 8 | (uint64_t)(y[j] ^ blk[j]); xl = xl << 8 | (uint64_t)(y[8 + j] ^ blk[8 + j]); }
        for (int j = 0; j < 128; j++) {
            uint64_t bit = j < 64 ? (xh >> (63 - j)) & 1 : (xl >> (127 - j)) & 1;   /* j is public */
            uint64_t m = (uint64_t)0 - bit;
            zh ^= vh & m; zl ^= vl & m;
            uint64_t lsb = (uint64_t)0 - (vl & 1);
            vl = (vl >> 1) | (vh << 63);
            vh = (vh >> 1) ^ (0xe100000000000000ULL & lsb);
        }
        for (int j = 0; j < 8; j++) { y[j] = (unsigned char)(zh >> (56 - 8 * j)); y[8 + j] = (unsigned char)(zl >> (56 - 8 * j)); }
    }
}
/* AES-GCM with a 12-byte nonce (NIST SP 800-38D): tag over aad and ct */
static void nls_gcm_tag(const nls_aes *a, const unsigned char nonce[12], const unsigned char *aad, long alen,
                        const unsigned char *ct, long clen, unsigned char tag[16]) {
    unsigned char h[16] = {0}, y[16] = {0}, j0[16], lens[16], ej0[16];
    nls_aes_encrypt_portable(a, h, h);
    memcpy(j0, nonce, 12); j0[12] = 0; j0[13] = 0; j0[14] = 0; j0[15] = 1;
    nls_ghash(h, y, aad, alen);
    nls_ghash(h, y, ct, clen);
    for (int i = 0; i < 8; i++) { lens[i] = (unsigned char)(((uint64_t)alen * 8) >> (56 - 8 * i)); lens[8 + i] = (unsigned char)(((uint64_t)clen * 8) >> (56 - 8 * i)); }
    nls_ghash(h, y, lens, 16);
    nls_aes_encrypt_portable(a, j0, ej0);
    for (int i = 0; i < 16; i++) tag[i] = y[i] ^ ej0[i];
    memset(h, 0, sizeof h); memset(y, 0, sizeof y); memset(ej0, 0, sizeof ej0);
}

/* AEAD entry point for std.crypto. alg: 1 AES-128-GCM, 2 AES-256-GCM, 3 ChaCha20-Poly1305. Key and nonce sizes are
   checked by std.crypto. Sealing returns ciphertext || 16-byte tag; opening checks the tag in constant time and
   returns the plaintext, or fails (empty result and an error message) without releasing any of it. */
nls_bytes *nls_crypto_aead(int64_t alg, nls_bytes *key, nls_bytes *nonce, nls_bytes *aad, nls_bytes *in, int64_t open) {
    static const unsigned char none[1] = {0};
    const unsigned char *ad = aad->len ? aad->data : none, *src = in->len ? in->data : none;
    long n = open ? in->len - 16 : in->len;
    if (n < 0) { nls_fail("cannot open", "the input is shorter than the 16-byte tag"); return nls_bytes_new(0); }
    nls_bytes *out = nls_bytes_new(open ? (n ? n : 1) : n + 16);
    unsigned char tag[16];
    if (alg == 3) {
        if (open) nls_chacha_poly_tag(key->data, nonce->data, ad, aad->len, src, n, tag);
        nls_chacha20_xor(key->data, 1, nonce->data, src, out->data, n);
        if (!open) nls_chacha_poly_tag(key->data, nonce->data, ad, aad->len, out->data, n, tag);
    } else {
        nls_aes a;
        unsigned char ctr[16];
        nls_aes_init(&a, key->data, alg == 1 ? 16 : 32);
        if (open) nls_gcm_tag(&a, nonce->data, ad, aad->len, src, n, tag);
        memcpy(ctr, nonce->data, 12); ctr[12] = 0; ctr[13] = 0; ctr[14] = 0; ctr[15] = 2;
        nls_aes_ctr(&a, ctr, src, out->data, n);
        if (!open) nls_gcm_tag(&a, nonce->data, ad, aad->len, out->data, n, tag);
        memset(&a, 0, sizeof a);
    }
    if (open) {
        unsigned char diff = 0;
        for (int i = 0; i < 16; i++) diff |= tag[i] ^ src[n + i];
        if (diff) {
            memset(out->data, 0, (size_t)(n ? n : 1));
            nls_fail("cannot open", "the authentication tag does not match");
            out->len = 0;
            return out;
        }
        out->len = n;
    } else {
        memcpy(out->data + n, tag, 16);
        out->len = n + 16;
    }
    return out;
}

/* -- signature checks: RSA, ECDSA P-256 and P-384, Ed25519 -----------------------------------------------------
   Verification only. Every input is public (keys, messages, signatures), so unlike the rest of this file this code
   may branch on its data. Numbers are little-endian arrays of 64-bit limbs, up to 4096 bits, multiplied in
   Montgomery form (CIOS) modulo an odd m. Padding checks for RSA live in std.crypto, in Neuralese. */
#define NLS_BN_MAX 64
typedef struct { int n; uint64_t minv; uint64_t m[NLS_BN_MAX], one[NLS_BN_MAX], r2[NLS_BN_MAX]; } nls_modulus;
typedef uint64_t nls_bn[NLS_BN_MAX];

static int nls_bn_cmp(const uint64_t *a, const uint64_t *b, int n) {
    for (int i = n - 1; i >= 0; i--) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
static int nls_bn_zero(const uint64_t *a, int n) {
    for (int i = 0; i < n; i++) if (a[i]) return 0;
    return 1;
}
static uint64_t nls_bn_add(uint64_t *r, const uint64_t *a, const uint64_t *b, int n) {
    uint64_t c = 0;
    for (int i = 0; i < n; i++) {
        unsigned __int128 x = (unsigned __int128)a[i] + b[i] + c;
        r[i] = (uint64_t)x;
        c = (uint64_t)(x >> 64);
    }
    return c;
}
static uint64_t nls_bn_sub(uint64_t *r, const uint64_t *a, const uint64_t *b, int n) {
    uint64_t borrow = 0;
    for (int i = 0; i < n; i++) {
        unsigned __int128 x = (unsigned __int128)a[i] - b[i] - borrow;
        r[i] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    return borrow;
}
static int nls_bn_bits(const uint64_t *a, int n) {
    for (int i = n - 1; i >= 0; i--) if (a[i]) return i * 64 + 64 - __builtin_clzll(a[i]);
    return 0;
}
static int nls_bn_bit(const uint64_t *a, int i) { return (int)((a[i / 64] >> (i % 64)) & 1); }
/* big-endian bytes into n limbs; 0 if the value needs more than n limbs */
static int nls_bn_from_be(uint64_t *r, int n, const unsigned char *p, long len) {
    memset(r, 0, (size_t)n * 8);
    for (long i = 0; i < len; i++) {
        long bit = (len - 1 - i) * 8;
        if (p[i] == 0) continue;
        if (bit / 64 >= n) return 0;
        r[bit / 64] |= (uint64_t)p[i] << (bit % 64);
    }
    return 1;
}
static void nls_bn_to_be(unsigned char *p, long len, const uint64_t *a, int n) {
    for (long i = 0; i < len; i++) {
        long bit = (len - 1 - i) * 8;
        p[i] = bit / 64 < n ? (unsigned char)(a[bit / 64] >> (bit % 64)) : 0;
    }
}
static void nls_bn_from_le(uint64_t *r, int n, const unsigned char *p, long len) {
    memset(r, 0, (size_t)n * 8);
    for (long i = 0; i < len && i / 8 < n; i++) r[i / 8] |= (uint64_t)p[i] << (8 * (i % 8));
}
static void nls_bn_to_le(unsigned char *p, long len, const uint64_t *a) {
    for (long i = 0; i < len; i++) p[i] = (unsigned char)(a[i / 8] >> (8 * (i % 8)));
}
static void nls_bn_from_hex(uint64_t *r, int n, const char *h) {
    unsigned char b[NLS_BN_MAX * 8];
    long len = (long)strlen(h) / 2;
    for (long i = 0; i < len; i++) {
        unsigned v = 0;
        for (int j = 0; j < 2; j++) {
            char c = h[2 * i + j];
            v = v * 16 + (unsigned)(c <= '9' ? c - '0' : c - 'a' + 10);
        }
        b[i] = (unsigned char)v;
    }
    nls_bn_from_be(r, n, b, len);
}

/* m odd and above 1, n limbs */
static void nls_mod_init(nls_modulus *M, const uint64_t *m, int n) {
    M->n = n;
    memcpy(M->m, m, (size_t)n * 8);
    uint64_t inv = m[0];                     /* right in 3 bits; each step doubles that */
    for (int i = 0; i < 5; i++) inv *= 2 - m[0] * inv;
    M->minv = (uint64_t)0 - inv;
    nls_bn x = {1};
    for (int i = 0; i < 128 * n; i++) {      /* x = 2^i mod m: R mod m after 64n steps, R^2 mod m after 128n */
        uint64_t c = nls_bn_add(x, x, x, n);
        if (c || nls_bn_cmp(x, m, n) >= 0) nls_bn_sub(x, x, m, n);
        if (i == 64 * n - 1) memcpy(M->one, x, (size_t)n * 8);
    }
    memcpy(M->r2, x, (size_t)n * 8);
}
/* The body takes n as an argument so the 4- and 6-limb copies below (P-256, P-384, Ed25519) are unrolled by the
   compiler; about 3 times faster than the loop with n read at run time. */
static inline __attribute__((always_inline)) void nls_mont_mul_n(const nls_modulus *M, uint64_t *r, const uint64_t *a,
                                                                 const uint64_t *b, const int n) {
    uint64_t t[NLS_BN_MAX + 2], d[NLS_BN_MAX];
#pragma GCC unroll 8
    for (int j = 0; j < n + 2; j++) t[j] = 0;
#pragma GCC unroll 8
    for (int i = 0; i < n; i++) {
        uint64_t c = 0;
        unsigned __int128 x;
#pragma GCC unroll 8
        for (int j = 0; j < n; j++) {
            x = (unsigned __int128)a[j] * b[i] + t[j] + c;
            t[j] = (uint64_t)x;
            c = (uint64_t)(x >> 64);
        }
        x = (unsigned __int128)t[n] + c;
        t[n] = (uint64_t)x;
        t[n + 1] = (uint64_t)(x >> 64);
        uint64_t q = t[0] * M->minv;
        x = (unsigned __int128)q * M->m[0] + t[0];
        c = (uint64_t)(x >> 64);
#pragma GCC unroll 8
        for (int j = 1; j < n; j++) {
            x = (unsigned __int128)q * M->m[j] + t[j] + c;
            t[j - 1] = (uint64_t)x;
            c = (uint64_t)(x >> 64);
        }
        x = (unsigned __int128)t[n] + c;
        t[n - 1] = (uint64_t)x;
        t[n] = t[n + 1] + (uint64_t)(x >> 64);
    }
    /* t < 2m: subtract m and keep the difference unless it went below zero */
    uint64_t borrow = 0;
#pragma GCC unroll 8
    for (int j = 0; j < n; j++) {
        unsigned __int128 x = (unsigned __int128)t[j] - M->m[j] - borrow;
        d[j] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    uint64_t keep_t = (uint64_t)0 - (borrow & (t[n] == 0));   /* all ones when t < m */
#pragma GCC unroll 8
    for (int j = 0; j < n; j++) r[j] = (t[j] & keep_t) | (d[j] & ~keep_t);
}
static void nls_mont_mul4(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *b) { nls_mont_mul_n(M, r, a, b, 4); }
static void nls_mont_mul6(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *b) { nls_mont_mul_n(M, r, a, b, 6); }
static void nls_mont_mul_any(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *b) { nls_mont_mul_n(M, r, a, b, M->n); }
static void nls_mont_mul(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *b) {
    if (M->n == 4) nls_mont_mul4(M, r, a, b);
    else if (M->n == 6) nls_mont_mul6(M, r, a, b);
    else nls_mont_mul_any(M, r, a, b);
}
/* a + b and a - b mod m for a, b below m; unrolled for 4 and 6 limbs like the multiply */
static inline __attribute__((always_inline)) void nls_mod_add_n(const nls_modulus *M, uint64_t *r, const uint64_t *a,
                                                                const uint64_t *b, const int n) {
    uint64_t carry = 0;
#pragma GCC unroll 8
    for (int j = 0; j < n; j++) {
        unsigned __int128 x = (unsigned __int128)a[j] + b[j] + carry;
        r[j] = (uint64_t)x;
        carry = (uint64_t)(x >> 64);
    }
    int ge = 1;                                              /* r >= m, comparing from the top */
#pragma GCC unroll 8
    for (int j = n - 1; j >= 0; j--) {
        if (r[j] != M->m[j]) { ge = r[j] > M->m[j]; break; }
    }
    if (carry || ge) {
        uint64_t borrow = 0;
#pragma GCC unroll 8
        for (int j = 0; j < n; j++) {
            unsigned __int128 x = (unsigned __int128)r[j] - M->m[j] - borrow;
            r[j] = (uint64_t)x;
            borrow = (uint64_t)(x >> 64) & 1;
        }
    }
}
static inline __attribute__((always_inline)) void nls_mod_sub_n(const nls_modulus *M, uint64_t *r, const uint64_t *a,
                                                                const uint64_t *b, const int n) {
    uint64_t borrow = 0;
#pragma GCC unroll 8
    for (int j = 0; j < n; j++) {
        unsigned __int128 x = (unsigned __int128)a[j] - b[j] - borrow;
        r[j] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    if (borrow) {                                            /* add m back when a < b */
        uint64_t carry = 0;
#pragma GCC unroll 8
        for (int j = 0; j < n; j++) {
            unsigned __int128 x = (unsigned __int128)r[j] + M->m[j] + carry;
            r[j] = (uint64_t)x;
            carry = (uint64_t)(x >> 64);
        }
    }
}
static void nls_mod_add(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *b) {
    if (M->n == 4) nls_mod_add_n(M, r, a, b, 4);
    else if (M->n == 6) nls_mod_add_n(M, r, a, b, 6);
    else nls_mod_add_n(M, r, a, b, M->n);
}
static void nls_mod_sub(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *b) {
    if (M->n == 4) nls_mod_sub_n(M, r, a, b, 4);
    else if (M->n == 6) nls_mod_sub_n(M, r, a, b, 6);
    else nls_mod_sub_n(M, r, a, b, M->n);
}
static void nls_to_mont(const nls_modulus *M, uint64_t *r, const uint64_t *a) { nls_mont_mul(M, r, a, M->r2); }
static void nls_from_mont(const nls_modulus *M, uint64_t *r, const uint64_t *a) {
    nls_bn one = {1};
    nls_mont_mul(M, r, a, one);
}
/* r = a^e for a in Montgomery form and a plain exponent e of en limbs; 4-bit windows (public exponents only) */
static void nls_mod_pow(const nls_modulus *M, uint64_t *r, const uint64_t *a, const uint64_t *e, int en) {
    int n = M->n, top = nls_bn_bits(e, en);
    nls_bn acc;
    memcpy(acc, M->one, (size_t)n * 8);
    if (top <= 32) {                                        /* small exponents such as 65537: square and multiply */
        for (int i = top - 1; i >= 0; i--) {
            nls_mont_mul(M, acc, acc, acc);
            if (nls_bn_bit(e, i)) nls_mont_mul(M, acc, acc, a);
        }
        memcpy(r, acc, (size_t)n * 8);
        return;
    }
    static __thread nls_bn tab[16];                         /* a^0 .. a^15; thread-local to keep 8 KB off the stack */
    memcpy(tab[0], M->one, (size_t)n * 8);
    memcpy(tab[1], a, (size_t)n * 8);
    for (int k = 2; k < 16; k++) nls_mont_mul(M, tab[k], tab[k - 1], a);
    for (int i = (top + 3) / 4 * 4 - 4; i >= 0; i -= 4) {
        for (int k = 0; k < 4; k++) nls_mont_mul(M, acc, acc, acc);
        int w = (int)((e[i / 64] >> (i % 64)) & 15);
        if (w) nls_mont_mul(M, acc, acc, tab[w]);
    }
    memcpy(r, acc, (size_t)n * 8);
}
static void nls_mod_inv(const nls_modulus *M, uint64_t *r, const uint64_t *a) {   /* m prime: a^(m-2) */
    nls_bn e, two = {2};
    nls_bn_sub(e, M->m, two, M->n);
    nls_mod_pow(M, r, a, e, M->n);
}

/* RSA: s^e mod n, as k bytes where k is the length of n; empty if n or s is unusable */
nls_bytes *nls_crypto_rsa_public(nls_bytes *nb, nls_bytes *eb, nls_bytes *sb) {
    nls_bytes *out = nls_bytes_new(nb->len > 0 ? nb->len : 1);
    nls_modulus M;
    nls_bn n, e, s;
    long k = nb->len;
    while (k > 0 && nb->data[nb->len - k] == 0) k--;
    if (k < 64 || k > NLS_BN_MAX * 8 || eb->len > NLS_BN_MAX * 8) return out;
    int limbs = (int)((k + 7) / 8);
    nls_bn_from_be(n, limbs, nb->data, nb->len);
    if (!(n[0] & 1) || !nls_bn_from_be(e, NLS_BN_MAX, eb->data, eb->len) || nls_bn_zero(e, NLS_BN_MAX)) return out;
    if (!nls_bn_from_be(s, limbs, sb->data, sb->len) || nls_bn_cmp(s, n, limbs) >= 0) return out;
    nls_mod_init(&M, n, limbs);
    nls_to_mont(&M, s, s);
    nls_mod_pow(&M, s, s, e, NLS_BN_MAX);
    nls_from_mont(&M, s, s);
    nls_bn_to_be(out->data, k, s, limbs);
    out->len = k;
    return out;
}

/* -- ECDSA over P-256 and P-384 (FIPS 186-5, SEC 1), Jacobian coordinates with a = -3 -- */
typedef struct { nls_modulus p, q; nls_bn b, gx, gy; int bytes; } nls_curve;
#define NLS_EC_MAX 6                                 /* limbs in a P-384 coordinate */
typedef struct { uint64_t x[NLS_EC_MAX], y[NLS_EC_MAX], z[NLS_EC_MAX]; } nls_jpt;   /* Montgomery form; z = 0 is infinity */

static void nls_curve_init(nls_curve *C, int bits) {
    nls_bn t;
    int n = bits / 64;
    C->bytes = bits / 8;
    if (bits == 256) {
        nls_bn_from_hex(t, n, "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff");
        nls_mod_init(&C->p, t, n);
        nls_bn_from_hex(t, n, "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
        nls_mod_init(&C->q, t, n);
        nls_bn_from_hex(C->b, n, "5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b");
        nls_bn_from_hex(C->gx, n, "6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296");
        nls_bn_from_hex(C->gy, n, "4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5");
    } else {
        nls_bn_from_hex(t, n, "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff");
        nls_mod_init(&C->p, t, n);
        nls_bn_from_hex(t, n, "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973");
        nls_mod_init(&C->q, t, n);
        nls_bn_from_hex(C->b, n, "b3312fa7e23ee7e4988e056be3f82d19181d9c6efe8141120314088f5013875ac656398d8a2ed19d2a85c8edd3ec2aef");
        nls_bn_from_hex(C->gx, n, "aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7");
        nls_bn_from_hex(C->gy, n, "3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f");
    }
    nls_to_mont(&C->p, C->b, C->b);
    nls_to_mont(&C->p, C->gx, C->gx);
    nls_to_mont(&C->p, C->gy, C->gy);
}
static int nls_on_curve(const nls_curve *C, const uint64_t *x, const uint64_t *y) {   /* y^2 = x^3 - 3x + b */
    const nls_modulus *P = &C->p;
    nls_bn l, r, t;
    nls_mont_mul(P, l, y, y);
    nls_mont_mul(P, r, x, x);
    nls_mont_mul(P, r, r, x);
    nls_mod_add(P, t, x, x);
    nls_mod_add(P, t, t, x);
    nls_mod_sub(P, r, r, t);
    nls_mod_add(P, r, r, C->b);
    return nls_bn_cmp(l, r, P->n) == 0;
}
static void nls_jdbl(const nls_modulus *P, nls_jpt *o, const nls_jpt *a) {
    if (nls_bn_zero(a->z, P->n)) { *o = *a; return; }
    nls_bn delta, gamma, beta, alpha, t, u;
    nls_mont_mul(P, delta, a->z, a->z);
    nls_mont_mul(P, gamma, a->y, a->y);
    nls_mont_mul(P, beta, a->x, gamma);
    nls_mod_sub(P, t, a->x, delta);
    nls_mod_add(P, u, a->x, delta);
    nls_mont_mul(P, alpha, t, u);
    nls_mod_add(P, t, alpha, alpha);
    nls_mod_add(P, alpha, alpha, t);                       /* 3 (x - delta)(x + delta) */
    nls_jpt r;
    nls_mod_add(P, t, a->y, a->z);
    nls_mont_mul(P, t, t, t);
    nls_mod_sub(P, t, t, gamma);
    nls_mod_sub(P, r.z, t, delta);
    nls_mod_add(P, beta, beta, beta);
    nls_mod_add(P, beta, beta, beta);                      /* 4 beta */
    nls_mont_mul(P, r.x, alpha, alpha);
    nls_mod_sub(P, r.x, r.x, beta);
    nls_mod_sub(P, r.x, r.x, beta);
    nls_mod_sub(P, t, beta, r.x);
    nls_mont_mul(P, r.y, alpha, t);
    nls_mont_mul(P, u, gamma, gamma);
    nls_mod_add(P, u, u, u);
    nls_mod_add(P, u, u, u);
    nls_mod_add(P, u, u, u);                               /* 8 gamma^2 */
    nls_mod_sub(P, r.y, r.y, u);
    *o = r;
}
static void nls_jadd(const nls_modulus *P, nls_jpt *o, const nls_jpt *a, const nls_jpt *b) {
    int n = P->n;
    if (nls_bn_zero(a->z, n)) { *o = *b; return; }
    if (nls_bn_zero(b->z, n)) { *o = *a; return; }
    nls_bn z1z1, z2z2, u1, u2, s1, s2, h, i, j, rr, v, t;
    nls_mont_mul(P, z1z1, a->z, a->z);
    nls_mont_mul(P, z2z2, b->z, b->z);
    nls_mont_mul(P, u1, a->x, z2z2);
    nls_mont_mul(P, u2, b->x, z1z1);
    nls_mont_mul(P, s1, a->y, b->z);
    nls_mont_mul(P, s1, s1, z2z2);
    nls_mont_mul(P, s2, b->y, a->z);
    nls_mont_mul(P, s2, s2, z1z1);
    nls_mod_sub(P, h, u2, u1);
    nls_mod_sub(P, rr, s2, s1);
    if (nls_bn_zero(h, n)) {
        if (nls_bn_zero(rr, n)) { nls_jdbl(P, o, a); return; }
        memset(o, 0, sizeof *o);
        return;
    }
    nls_jpt r;
    nls_mod_add(P, i, h, h);
    nls_mont_mul(P, i, i, i);
    nls_mont_mul(P, j, h, i);
    nls_mod_add(P, rr, rr, rr);
    nls_mont_mul(P, v, u1, i);
    nls_mont_mul(P, r.x, rr, rr);
    nls_mod_sub(P, r.x, r.x, j);
    nls_mod_sub(P, r.x, r.x, v);
    nls_mod_sub(P, r.x, r.x, v);
    nls_mod_sub(P, t, v, r.x);
    nls_mont_mul(P, r.y, rr, t);
    nls_mont_mul(P, t, s1, j);
    nls_mod_add(P, t, t, t);
    nls_mod_sub(P, r.y, r.y, t);
    nls_mod_add(P, t, a->z, b->z);
    nls_mont_mul(P, t, t, t);
    nls_mod_sub(P, t, t, z1z1);
    nls_mod_sub(P, t, t, z2z2);
    nls_mont_mul(P, r.z, t, h);
    *o = r;
}
/* width-5 NAF of k (n limbs, below 2^(64n)): digits in {0, +-1, +-3, .., +-15}, lowest first; returns the count.
   For public scalars only (the branches depend on k). */
static int nls_wnaf(signed char *d, const uint64_t *k, int n) {
    uint64_t t[NLS_EC_MAX + 1];
    memcpy(t, k, (size_t)n * 8);
    t[n] = 0;
    int len = 0;
    while (!nls_bn_zero(t, n + 1)) {
        int digit = 0;
        if (t[0] & 1) {
            digit = (int)(t[0] & 31);
            if (digit > 16) digit -= 32;                       /* then t - digit is divisible by 32 */
            if (digit > 0) {
                uint64_t borrow = (uint64_t)digit;
                for (int i = 0; i <= n && borrow; i++) { uint64_t o = t[i]; t[i] -= borrow; borrow = o < borrow; }
            } else {
                uint64_t carry = (uint64_t)(-digit);
                for (int i = 0; i <= n && carry; i++) { t[i] += carry; carry = t[i] < carry; }
            }
        }
        d[len++] = (signed char)digit;
        for (int i = 0; i < n; i++) t[i] = (t[i] >> 1) | (t[i + 1] << 63);
        t[n] >>= 1;
    }
    return len;
}
/* curve 256 or 384; pub is 04 || x || y; hash any length (its leftmost bits are used); r and s big-endian */
int64_t nls_crypto_ecdsa_verify(int64_t bits, nls_bytes *pub, nls_bytes *hash, nls_bytes *rb, nls_bytes *sb) {
    if (bits != 256 && bits != 384) return 0;
    nls_curve C;
    nls_curve_init(&C, (int)bits);
    int n = C.p.n, nb = C.bytes;
    const nls_modulus *Q = &C.q, *P = &C.p;
    if (pub->len != 1 + 2 * nb || pub->data[0] != 4) return 0;
    nls_jpt q, g, acc;
    nls_bn_from_be(q.x, n, pub->data + 1, nb);
    nls_bn_from_be(q.y, n, pub->data + 1 + nb, nb);
    if (nls_bn_cmp(q.x, P->m, n) >= 0 || nls_bn_cmp(q.y, P->m, n) >= 0) return 0;
    nls_to_mont(P, q.x, q.x);
    nls_to_mont(P, q.y, q.y);
    if (!nls_on_curve(&C, q.x, q.y)) return 0;
    memcpy(q.z, P->one, (size_t)n * 8);
    memcpy(g.x, C.gx, sizeof g.x);
    memcpy(g.y, C.gy, sizeof g.y);
    memcpy(g.z, P->one, (size_t)n * 8);
    nls_bn r, s, e, w, u1, u2;
    if (!nls_bn_from_be(r, n, rb->data, rb->len) || !nls_bn_from_be(s, n, sb->data, sb->len)) return 0;
    if (nls_bn_zero(r, n) || nls_bn_zero(s, n) || nls_bn_cmp(r, Q->m, n) >= 0 || nls_bn_cmp(s, Q->m, n) >= 0) return 0;
    nls_bn_from_be(e, n, hash->data, hash->len < nb ? hash->len : nb);
    if (nls_bn_cmp(e, Q->m, n) >= 0) nls_bn_sub(e, e, Q->m, n);
    nls_to_mont(Q, s, s);
    nls_mod_inv(Q, w, s);
    nls_to_mont(Q, e, e);
    nls_mont_mul(Q, u1, e, w);
    nls_from_mont(Q, u1, u1);
    nls_bn rm;
    nls_to_mont(Q, rm, r);
    nls_mont_mul(Q, u2, rm, w);
    nls_from_mont(Q, u2, u2);
    /* u1 G + u2 Q with interleaved width-5 NAFs: odd multiples 1G, 3G, .., 15G and the same for Q, then one
       doubling per bit and an addition for each nonzero digit (about 1 in 6 bits per scalar). */
    nls_jpt tg[8], tq[8], g2, q2;
    tg[0] = g;
    tq[0] = q;
    nls_jdbl(P, &g2, &g);
    nls_jdbl(P, &q2, &q);
    for (int k = 1; k < 8; k++) {
        nls_jadd(P, &tg[k], &tg[k - 1], &g2);
        nls_jadd(P, &tq[k], &tq[k - 1], &q2);
    }
    signed char d1[NLS_EC_MAX * 64 + 1], d2[NLS_EC_MAX * 64 + 1];
    int l1 = nls_wnaf(d1, u1, n), l2 = nls_wnaf(d2, u2, n), top = l1 > l2 ? l1 : l2;
    memset(&acc, 0, sizeof acc);
    for (int i = top - 1; i >= 0; i--) {
        nls_jdbl(P, &acc, &acc);
        int a1 = i < l1 ? d1[i] : 0, a2 = i < l2 ? d2[i] : 0;
        if (a1 > 0) nls_jadd(P, &acc, &acc, &tg[a1 / 2]);
        else if (a1 < 0) { nls_jpt t = tg[-a1 / 2]; nls_mod_sub(P, t.y, P->m, t.y); nls_jadd(P, &acc, &acc, &t); }
        if (a2 > 0) nls_jadd(P, &acc, &acc, &tq[a2 / 2]);
        else if (a2 < 0) { nls_jpt t = tq[-a2 / 2]; nls_mod_sub(P, t.y, P->m, t.y); nls_jadd(P, &acc, &acc, &t); }
    }
    if (nls_bn_zero(acc.z, n)) return 0;
    /* x(acc) = X / Z^2, and x mod q == r means X == r Z^2, or X == (r + q) Z^2 when r + q < p: no inversion */
    nls_bn z2, rz, cand;
    nls_mont_mul(P, z2, acc.z, acc.z);
    nls_to_mont(P, cand, r);
    nls_mont_mul(P, rz, cand, z2);
    if (nls_bn_cmp(rz, acc.x, n) == 0) return 1;
    if (nls_bn_add(cand, r, Q->m, n) || nls_bn_cmp(cand, P->m, n) >= 0) return 0;
    nls_to_mont(P, cand, cand);
    nls_mont_mul(P, rz, cand, z2);
    return nls_bn_cmp(rz, acc.x, n) == 0;
}

/* -- Ed25519 verification (RFC 8032 section 5.1.7), extended coordinates on -x^2 + y^2 = 1 + d x^2 y^2 --
   Cofactorless, like Go and BoringSSL: [S]B - [k]A is encoded and compared with R byte for byte, S must be below
   L, and A must decode. */
typedef struct { nls_modulus p, l; nls_bn d2, sqrtm1, d; } nls_ed;
typedef struct { nls_bn x, y, z, t; } nls_ept;

static void nls_ed_add(const nls_ed *E, nls_ept *o, const nls_ept *a, const nls_ept *b) {
    const nls_modulus *P = &E->p;
    nls_bn A, B, C, D, t, u;
    nls_mod_sub(P, t, a->y, a->x);
    nls_mod_sub(P, u, b->y, b->x);
    nls_mont_mul(P, A, t, u);
    nls_mod_add(P, t, a->y, a->x);
    nls_mod_add(P, u, b->y, b->x);
    nls_mont_mul(P, B, t, u);
    nls_mont_mul(P, C, a->t, E->d2);
    nls_mont_mul(P, C, C, b->t);
    nls_mont_mul(P, D, a->z, b->z);
    nls_mod_add(P, D, D, D);
    nls_bn e, f, g, h;
    nls_mod_sub(P, e, B, A);
    nls_mod_sub(P, f, D, C);
    nls_mod_add(P, g, D, C);
    nls_mod_add(P, h, B, A);
    nls_mont_mul(P, o->x, e, f);
    nls_mont_mul(P, o->y, g, h);
    nls_mont_mul(P, o->t, e, h);
    nls_mont_mul(P, o->z, f, g);
}
/* 32 bytes into a point; 0 if it is not one (RFC 8032 section 5.1.3) */
static int nls_ed_decode(const nls_ed *E, nls_ept *o, const unsigned char s[32]) {
    const nls_modulus *P = &E->p;
    unsigned char b[32];
    memcpy(b, s, 32);
    int sign = b[31] >> 7;
    b[31] &= 0x7f;
    nls_bn y, u, v, v3, x, t, e;
    nls_bn_from_le(y, 4, b, 32);
    if (nls_bn_cmp(y, P->m, 4) >= 0) return 0;
    nls_to_mont(P, y, y);
    nls_mont_mul(P, u, y, y);
    nls_mont_mul(P, v, u, E->d);
    nls_mod_sub(P, u, u, P->one);                          /* u = y^2 - 1 */
    nls_mod_add(P, v, v, P->one);                          /* v = d y^2 + 1 */
    nls_mont_mul(P, v3, v, v);
    nls_mont_mul(P, v3, v3, v);
    nls_mont_mul(P, t, v3, v3);
    nls_mont_mul(P, t, t, v);
    nls_mont_mul(P, t, t, u);                              /* u v^7 */
    nls_bn five = {5};
    nls_bn_sub(e, P->m, five, 4);
    for (int i = 0; i < 3; i++) {                          /* (p - 5) / 8 */
        for (int j = 0; j < 4; j++) e[j] = (e[j] >> 1) | (j < 3 ? e[j + 1] << 63 : 0);
    }
    nls_mod_pow(P, t, t, e, 4);
    nls_mont_mul(P, x, u, v3);
    nls_mont_mul(P, x, x, t);                              /* x = u v^3 (u v^7)^((p-5)/8) */
    nls_bn vx2, nu;
    nls_mont_mul(P, vx2, x, x);
    nls_mont_mul(P, vx2, vx2, v);
    nls_bn zero = {0};
    nls_mod_sub(P, nu, zero, u);
    if (nls_bn_cmp(vx2, u, 4) != 0) {
        if (nls_bn_cmp(vx2, nu, 4) != 0) return 0;
        nls_mont_mul(P, x, x, E->sqrtm1);
    }
    nls_bn xp;
    nls_from_mont(P, xp, x);
    if (nls_bn_zero(xp, 4) && sign) return 0;
    if ((int)(xp[0] & 1) != sign) nls_mod_sub(P, x, zero, x);
    memcpy(o->x, x, sizeof o->x);
    memcpy(o->y, y, sizeof o->y);
    memcpy(o->z, P->one, sizeof o->z);
    nls_mont_mul(P, o->t, x, y);
    return 1;
}
static void nls_ed_encode(const nls_ed *E, unsigned char s[32], const nls_ept *a) {
    const nls_modulus *P = &E->p;
    nls_bn zi, x, y;
    nls_mod_inv(P, zi, a->z);
    nls_mont_mul(P, x, a->x, zi);
    nls_mont_mul(P, y, a->y, zi);
    nls_from_mont(P, x, x);
    nls_from_mont(P, y, y);
    nls_bn_to_le(s, 32, y);
    s[31] |= (unsigned char)((x[0] & 1) << 7);
}
static void nls_ed_init(nls_ed *E) {
    nls_bn t;
    nls_bn_from_hex(t, 4, "7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffed");
    nls_mod_init(&E->p, t, 4);
    nls_bn_from_hex(t, 4, "1000000000000000000000000000000014def9dea2f79cd65812631a5cf5d3ed");
    nls_mod_init(&E->l, t, 4);
    const nls_modulus *P = &E->p;
    nls_bn a = {121665}, b = {121666}, zero = {0};
    nls_to_mont(P, a, a);
    nls_to_mont(P, b, b);
    nls_mod_inv(P, b, b);
    nls_mont_mul(P, E->d, a, b);
    nls_mod_sub(P, E->d, zero, E->d);                      /* d = -121665 / 121666 */
    nls_mod_add(P, E->d2, E->d, E->d);
    nls_bn two = {2}, e, one = {1};
    nls_bn_sub(e, P->m, one, 4);
    for (int j = 0; j < 4; j++) e[j] = (e[j] >> 2) | (j < 3 ? e[j + 1] << 62 : 0);   /* (p - 1) / 4 */
    nls_to_mont(P, two, two);
    nls_mod_pow(P, E->sqrtm1, two, e, 4);
}
int64_t nls_crypto_ed25519_verify(nls_bytes *pub, nls_bytes *msg, nls_bytes *sig) {
    if (pub->len != 32 || sig->len != 64) return 0;
    nls_ed E;
    nls_ed_init(&E);
    static const unsigned char base[32] = {
        0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66};
    nls_ept A, B, BA, acc;
    nls_bn S, k, lo, hi;
    if (!nls_ed_decode(&E, &A, pub->data) || !nls_ed_decode(&E, &B, base)) return 0;
    nls_bn_from_le(S, 4, sig->data + 32, 32);
    if (nls_bn_cmp(S, E.l.m, 4) >= 0) return 0;
    long len = 64 + msg->len;
    unsigned char *buf = nls_malloc((size_t)len), h[64];
    memcpy(buf, sig->data, 32);
    memcpy(buf + 32, pub->data, 32);
    if (msg->len) memcpy(buf + 64, msg->data, (size_t)msg->len);
    nls_sha512_family(buf, len, h, 64);
    free(buf);
    nls_bn_from_le(lo, 4, h, 32);                          /* k = SHA-512(R || A || M) mod L */
    nls_bn_from_le(hi, 4, h + 32, 32);
    while (nls_bn_cmp(lo, E.l.m, 4) >= 0) nls_bn_sub(lo, lo, E.l.m, 4);
    while (nls_bn_cmp(hi, E.l.m, 4) >= 0) nls_bn_sub(hi, hi, E.l.m, 4);
    nls_to_mont(&E.l, hi, hi);                             /* hi * 2^256 mod L, since R = 2^256 */
    nls_mod_add(&E.l, k, hi, lo);
    nls_bn zero = {0};
    nls_mod_sub(&E.p, A.x, zero, A.x);                     /* -A */
    nls_mod_sub(&E.p, A.t, zero, A.t);
    nls_ed_add(&E, &BA, &B, &A);
    memset(&acc, 0, sizeof acc);
    memcpy(acc.y, E.p.one, sizeof acc.y);
    memcpy(acc.z, E.p.one, sizeof acc.z);
    for (int i = 252; i >= 0; i--) {
        nls_ed_add(&E, &acc, &acc, &acc);
        int b1 = nls_bn_bit(S, i), b2 = nls_bn_bit(k, i);
        if (b1 && b2) nls_ed_add(&E, &acc, &acc, &BA);
        else if (b1) nls_ed_add(&E, &acc, &acc, &B);
        else if (b2) nls_ed_add(&E, &acc, &acc, &A);
    }
    unsigned char r[32];
    nls_ed_encode(&E, r, &acc);
    return memcmp(r, sig->data, 32) == 0;
}

/* -- P-256 private-key operations: public key from private key, ECDSA signing ------------------------------------
   These touch the private key and the nonce, so unlike the verification code above they are constant time: field
   and scalar arithmetic with no branches on values, the complete addition formulas of Renes, Costello and Batina
   (2016, algorithm 4 for a = -3), which have no special cases, a fixed 4-bit window with every table entry read on
   each lookup, and inversions by Fermat's little theorem (the exponents are public constants). */
typedef struct { uint64_t m[4], minv, r2[4], one[4]; } nls_ct4;
typedef struct { uint64_t x[4], y[4], z[4]; } nls_ct_pt;   /* projective, Montgomery form; (0 : 1 : 0) is infinity */
static nls_ct4 nls_p256_p, nls_p256_q;
static uint64_t nls_p256_b[4], nls_p256_gx[4], nls_p256_gy[4];

static void nls_ct4_mul(const nls_ct4 *M, uint64_t *r, const uint64_t *a, const uint64_t *b) {
    uint64_t t[6] = {0}, d[4];
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        uint64_t c = 0;
        unsigned __int128 x;
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            x = (unsigned __int128)a[j] * b[i] + t[j] + c;
            t[j] = (uint64_t)x;
            c = (uint64_t)(x >> 64);
        }
        x = (unsigned __int128)t[4] + c;
        t[4] = (uint64_t)x;
        t[5] = (uint64_t)(x >> 64);
        uint64_t q = t[0] * M->minv;
        x = (unsigned __int128)q * M->m[0] + t[0];
        c = (uint64_t)(x >> 64);
#pragma GCC unroll 4
        for (int j = 1; j < 4; j++) {
            x = (unsigned __int128)q * M->m[j] + t[j] + c;
            t[j - 1] = (uint64_t)x;
            c = (uint64_t)(x >> 64);
        }
        x = (unsigned __int128)t[4] + c;
        t[3] = (uint64_t)x;
        t[4] = t[5] + (uint64_t)(x >> 64);
    }
    uint64_t borrow = 0;
    for (int j = 0; j < 4; j++) {
        unsigned __int128 x = (unsigned __int128)t[j] - M->m[j] - borrow;
        d[j] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    /* t < 2m: keep t when t < m, that is when the subtraction borrowed and t has no fifth limb */
    uint64_t keep = (uint64_t)0 - (borrow & (uint64_t)((t[4] | (0 - t[4])) >> 63 ^ 1));
    for (int j = 0; j < 4; j++) r[j] = (t[j] & keep) | (d[j] & ~keep);
}
static void nls_ct4_add(const nls_ct4 *M, uint64_t *r, const uint64_t *a, const uint64_t *b) {
    uint64_t s[4], d[4], carry = 0, borrow = 0;
    for (int j = 0; j < 4; j++) {
        unsigned __int128 x = (unsigned __int128)a[j] + b[j] + carry;
        s[j] = (uint64_t)x;
        carry = (uint64_t)(x >> 64);
    }
    for (int j = 0; j < 4; j++) {
        unsigned __int128 x = (unsigned __int128)s[j] - M->m[j] - borrow;
        d[j] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    uint64_t keep = (uint64_t)0 - (borrow & (carry ^ 1));   /* the sum was below m */
    for (int j = 0; j < 4; j++) r[j] = (s[j] & keep) | (d[j] & ~keep);
}
static void nls_ct4_sub(const nls_ct4 *M, uint64_t *r, const uint64_t *a, const uint64_t *b) {
    uint64_t d[4], borrow = 0, carry = 0;
    for (int j = 0; j < 4; j++) {
        unsigned __int128 x = (unsigned __int128)a[j] - b[j] - borrow;
        d[j] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    uint64_t mask = (uint64_t)0 - borrow;
    for (int j = 0; j < 4; j++) {
        unsigned __int128 x = (unsigned __int128)d[j] + (M->m[j] & mask) + carry;
        r[j] = (uint64_t)x;
        carry = (uint64_t)(x >> 64);
    }
}
/* r = a^(m-2) = 1/a (0 for 0); m is public, so the branches here depend only on it */
static void nls_ct4_inv(const nls_ct4 *M, uint64_t *r, const uint64_t *a) {
    uint64_t e[4], acc[4], borrow = 2;
    for (int j = 0; j < 4; j++) { e[j] = M->m[j] - borrow; borrow = M->m[j] < borrow; }
    memcpy(acc, M->one, 32);
    for (int i = 255; i >= 0; i--) {
        nls_ct4_mul(M, acc, acc, acc);
        if ((e[i / 64] >> (i % 64)) & 1) nls_ct4_mul(M, acc, acc, a);
    }
    memcpy(r, acc, 32);
}
static uint64_t nls_ct4_is_zero(const uint64_t *a) {      /* all ones if a == 0 */
    uint64_t t = a[0] | a[1] | a[2] | a[3];
    return ((t | (0 - t)) >> 63) - 1;
}
static void nls_ct4_from_be(uint64_t *r, const unsigned char *p) {
    for (int j = 0; j < 4; j++) {
        uint64_t v = 0;
        for (int k = 0; k < 8; k++) v = v << 8 | p[(3 - j) * 8 + k];
        r[j] = v;
    }
}
static void nls_ct4_to_be(unsigned char *p, const uint64_t *a) {
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 8; k++) p[(3 - j) * 8 + k] = (unsigned char)(a[j] >> (56 - 8 * k));
}
static void nls_ct4_init(nls_ct4 *M, const char *hex) {      /* constants from public values; not timing-sensitive */
    nls_modulus g;
    nls_bn m;
    nls_bn_from_hex(m, 4, hex);
    nls_mod_init(&g, m, 4);
    memcpy(M->m, g.m, 32);
    memcpy(M->r2, g.r2, 32);
    memcpy(M->one, g.one, 32);
    M->minv = g.minv;
}
static nls_ct_pt nls_p256_comb[64][16];   /* comb[i][j] = j 16^i G; entry 0 is the point at infinity */
static void nls_ct_padd(nls_ct_pt *o, const nls_ct_pt *a, const nls_ct_pt *b);
static void nls_p256_setup(void) {      /* public constants and multiples of G; not timing-sensitive */
    nls_ct4_init(&nls_p256_p, "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff");
    nls_ct4_init(&nls_p256_q, "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
    nls_bn t;
    nls_bn_from_hex(t, 4, "5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b");
    nls_ct4_mul(&nls_p256_p, nls_p256_b, t, nls_p256_p.r2);
    nls_bn_from_hex(t, 4, "6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296");
    nls_ct4_mul(&nls_p256_p, nls_p256_gx, t, nls_p256_p.r2);
    nls_bn_from_hex(t, 4, "4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5");
    nls_ct4_mul(&nls_p256_p, nls_p256_gy, t, nls_p256_p.r2);
    nls_ct_pt base;
    memcpy(base.x, nls_p256_gx, 32);
    memcpy(base.y, nls_p256_gy, 32);
    memcpy(base.z, nls_p256_p.one, 32);
    for (int i = 0; i < 64; i++) {
        memset(&nls_p256_comb[i][0], 0, sizeof(nls_ct_pt));
        memcpy(nls_p256_comb[i][0].y, nls_p256_p.one, 32);
        nls_p256_comb[i][1] = base;
        for (int j = 2; j < 16; j++) nls_ct_padd(&nls_p256_comb[i][j], &nls_p256_comb[i][j - 1], &base);
        nls_ct_padd(&base, &nls_p256_comb[i][15], &base);
    }
}
static void nls_p256_init(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, nls_p256_setup);
}
/* o = a + b, complete for every pair of points including a == b and infinity (RCB 2016, algorithm 4) */
static void nls_ct_padd(nls_ct_pt *o, const nls_ct_pt *a, const nls_ct_pt *b) {
    const nls_ct4 *P = &nls_p256_p;
    const uint64_t *B = nls_p256_b;
    uint64_t t0[4], t1[4], t2[4], t3[4], t4[4], X3[4], Y3[4], Z3[4];
    nls_ct4_mul(P, t0, a->x, b->x);
    nls_ct4_mul(P, t1, a->y, b->y);
    nls_ct4_mul(P, t2, a->z, b->z);
    nls_ct4_add(P, t3, a->x, a->y);
    nls_ct4_add(P, t4, b->x, b->y);
    nls_ct4_mul(P, t3, t3, t4);
    nls_ct4_add(P, t4, t0, t1);
    nls_ct4_sub(P, t3, t3, t4);
    nls_ct4_add(P, t4, a->y, a->z);
    nls_ct4_add(P, X3, b->y, b->z);
    nls_ct4_mul(P, t4, t4, X3);
    nls_ct4_add(P, X3, t1, t2);
    nls_ct4_sub(P, t4, t4, X3);
    nls_ct4_add(P, X3, a->x, a->z);
    nls_ct4_add(P, Y3, b->x, b->z);
    nls_ct4_mul(P, X3, X3, Y3);
    nls_ct4_add(P, Y3, t0, t2);
    nls_ct4_sub(P, Y3, X3, Y3);
    nls_ct4_mul(P, Z3, B, t2);
    nls_ct4_sub(P, X3, Y3, Z3);
    nls_ct4_add(P, Z3, X3, X3);
    nls_ct4_add(P, X3, X3, Z3);
    nls_ct4_sub(P, Z3, t1, X3);
    nls_ct4_add(P, X3, t1, X3);
    nls_ct4_mul(P, Y3, B, Y3);
    nls_ct4_add(P, t1, t2, t2);
    nls_ct4_add(P, t2, t1, t2);
    nls_ct4_sub(P, Y3, Y3, t2);
    nls_ct4_sub(P, Y3, Y3, t0);
    nls_ct4_add(P, t1, Y3, Y3);
    nls_ct4_add(P, Y3, t1, Y3);
    nls_ct4_add(P, t1, t0, t0);
    nls_ct4_add(P, t0, t1, t0);
    nls_ct4_sub(P, t0, t0, t2);
    nls_ct4_mul(P, t1, t4, Y3);
    nls_ct4_mul(P, t2, t0, Y3);
    nls_ct4_mul(P, Y3, X3, Z3);
    nls_ct4_add(P, Y3, Y3, t2);
    nls_ct4_mul(P, X3, t3, X3);
    nls_ct4_sub(P, X3, X3, t1);
    nls_ct4_mul(P, Z3, t4, Z3);
    nls_ct4_mul(P, t1, t3, t0);
    nls_ct4_add(P, Z3, Z3, t1);
    memcpy(o->x, X3, 32); memcpy(o->y, Y3, 32); memcpy(o->z, Z3, 32);
}
/* o = k G for a 32-byte big-endian scalar k: one addition per 4-bit digit from the precomputed comb, and every
   entry of the digit's row read on every lookup, so neither the time nor the memory touched depends on k */
static void nls_ct_base_mul(nls_ct_pt *o, const unsigned char *k) {
    nls_ct_pt acc, sel;
    acc = nls_p256_comb[0][0];
    for (int i = 0; i < 64; i++) {
        unsigned w = (k[31 - i / 2] >> (i % 2 ? 4 : 0)) & 15;
        memset(&sel, 0, sizeof sel);
        for (unsigned j = 0; j < 16; j++) {
            uint64_t diff = (uint64_t)(j ^ w);
            uint64_t m = ((diff | (0 - diff)) >> 63) - 1;   /* all ones when j == w */
            const nls_ct_pt *e = &nls_p256_comb[i][j];
            for (int l = 0; l < 4; l++) {
                sel.x[l] |= e->x[l] & m;
                sel.y[l] |= e->y[l] & m;
                sel.z[l] |= e->z[l] & m;
            }
        }
        nls_ct_padd(&acc, &acc, &sel);
    }
    *o = acc;
}
/* affine x and y (plain, not Montgomery) of a point that is not infinity */
static void nls_ct_affine(uint64_t *x, uint64_t *y, const nls_ct_pt *a) {
    const nls_ct4 *P = &nls_p256_p;
    uint64_t zi[4], one[4] = {1, 0, 0, 0};
    nls_ct4_inv(P, zi, a->z);
    nls_ct4_mul(P, x, a->x, zi);
    nls_ct4_mul(P, y, a->y, zi);
    nls_ct4_mul(P, x, x, one);
    nls_ct4_mul(P, y, y, one);
}
/* r < 2^256 to r mod q when r < 2q */
static void nls_ct4_reduce_once(const nls_ct4 *M, uint64_t *r) {
    uint64_t d[4], borrow = 0;
    for (int j = 0; j < 4; j++) {
        unsigned __int128 x = (unsigned __int128)r[j] - M->m[j] - borrow;
        d[j] = (uint64_t)x;
        borrow = (uint64_t)(x >> 64) & 1;
    }
    uint64_t keep = (uint64_t)0 - borrow;
    for (int j = 0; j < 4; j++) r[j] = (r[j] & keep) | (d[j] & ~keep);
}
/* 04 || x || y for the private scalar d (32 bytes big-endian, 1 <= d < q); empty if d is out of range */
nls_bytes *nls_crypto_p256_public(nls_bytes *db) {
    nls_bytes *out = nls_bytes_new(65);
    if (db->len != 32) return out;
    nls_p256_init();
    uint64_t d[4], x[4], y[4], c[4];
    nls_ct4_from_be(d, db->data);
    memcpy(c, d, 32);
    nls_ct4_reduce_once(&nls_p256_q, c);
    if (nls_bn_zero(d, 4) || memcmp(c, d, 32) != 0) return out;   /* range check on the key, not on its bits */
    nls_ct_pt p;
    nls_ct_base_mul(&p, db->data);
    nls_ct_affine(x, y, &p);
    out->data[0] = 4;
    nls_ct4_to_be(out->data + 1, x);
    nls_ct4_to_be(out->data + 33, y);
    out->len = 65;
    return out;
}
/* ECDH (SEC 1, as TLS uses it for secp256r1): the 32-byte x coordinate of d P, for the private scalar d (32 bytes
   big-endian, 1 <= d < q) and the peer's uncompressed point P (04 || x || y). Empty if d is out of range or P is not
   a point on the curve; the curve has cofactor 1, so every point on it other than infinity is a safe input. The
   checks on P look only at public data. The multiplication is constant time: a fixed 4-bit window over a table of
   0 P to 15 P, every entry read on each lookup, and the complete addition formulas for doubling as well. */
nls_bytes *nls_crypto_p256_ecdh(nls_bytes *db, nls_bytes *pb) {
    nls_bytes *out = nls_bytes_new(32);
    if (db->len != 32 || pb->len != 65 || pb->data[0] != 4) return out;
    nls_p256_init();
    const nls_ct4 *P = &nls_p256_p;
    uint64_t d[4], c[4], x[4], y[4];
    nls_ct4_from_be(d, db->data);
    memcpy(c, d, 32);
    nls_ct4_reduce_once(&nls_p256_q, c);
    if (nls_ct4_is_zero(d) | (uint64_t)(memcmp(c, d, 32) != 0)) return out;
    nls_ct4_from_be(x, pb->data + 1);
    nls_ct4_from_be(y, pb->data + 33);
    memcpy(c, x, 32);
    nls_ct4_reduce_once(P, c);
    if (memcmp(c, x, 32) != 0) return out;                  /* x >= p */
    memcpy(c, y, 32);
    nls_ct4_reduce_once(P, c);
    if (memcmp(c, y, 32) != 0) return out;                  /* y >= p */
    uint64_t xm[4], ym[4], lhs[4], rhs[4];
    nls_ct4_mul(P, xm, x, P->r2);
    nls_ct4_mul(P, ym, y, P->r2);
    nls_ct4_mul(P, lhs, ym, ym);                            /* y^2 */
    nls_ct4_mul(P, rhs, xm, xm);
    nls_ct4_mul(P, rhs, rhs, xm);
    nls_ct4_sub(P, rhs, rhs, xm);
    nls_ct4_sub(P, rhs, rhs, xm);
    nls_ct4_sub(P, rhs, rhs, xm);
    nls_ct4_add(P, rhs, rhs, nls_p256_b);                   /* x^3 - 3x + b */
    if (memcmp(lhs, rhs, 32) != 0) return out;              /* not on the curve */
    nls_ct_pt table[16], acc, sel;
    memset(&table[0], 0, sizeof(nls_ct_pt));
    memcpy(table[0].y, P->one, 32);
    memcpy(table[1].x, xm, 32);
    memcpy(table[1].y, ym, 32);
    memcpy(table[1].z, P->one, 32);
    for (int j = 2; j < 16; j++) nls_ct_padd(&table[j], &table[j - 1], &table[1]);
    acc = table[0];
    for (int i = 63; i >= 0; i--) {
        for (int k = 0; k < 4; k++) nls_ct_padd(&acc, &acc, &acc);
        unsigned w = (db->data[31 - i / 2] >> (i % 2 ? 4 : 0)) & 15;
        memset(&sel, 0, sizeof sel);
        for (unsigned j = 0; j < 16; j++) {
            uint64_t diff = (uint64_t)(j ^ w);
            uint64_t m = ((diff | (0 - diff)) >> 63) - 1;   /* all ones when j == w */
            for (int l = 0; l < 4; l++) {
                sel.x[l] |= table[j].x[l] & m;
                sel.y[l] |= table[j].y[l] & m;
                sel.z[l] |= table[j].z[l] & m;
            }
        }
        nls_ct_padd(&acc, &acc, &sel);
    }
    memset(d, 0, 32);
    if (nls_ct4_is_zero(acc.z)) return out;                 /* infinity: cannot happen for 1 <= d < q */
    nls_ct_affine(x, y, &acc);
    nls_ct4_to_be(out->data, x);
    out->len = 32;
    memset(table, 0, sizeof table);
    memset(&acc, 0, sizeof acc);
    return out;
}
/* ECDSA signature r || s (64 bytes) with private scalar d and nonce k (32 bytes each, both in [1, q)) over the
   leftmost 256 bits of digest; empty if an input is out of range or r or s comes out 0 (try another k) */
nls_bytes *nls_crypto_p256_sign(nls_bytes *db, nls_bytes *kb, nls_bytes *digest) {
    nls_bytes *out = nls_bytes_new(64);
    if (db->len != 32 || kb->len != 32 || digest->len < 1) return out;
    nls_p256_init();
    const nls_ct4 *Q = &nls_p256_q;
    uint64_t d[4], k[4], c[4], e[4] = {0}, x[4], y[4];
    nls_ct4_from_be(d, db->data);
    nls_ct4_from_be(k, kb->data);
    memcpy(c, d, 32);
    nls_ct4_reduce_once(Q, c);
    uint64_t bad = nls_ct4_is_zero(d) | (uint64_t)(memcmp(c, d, 32) != 0);
    memcpy(c, k, 32);
    nls_ct4_reduce_once(Q, c);
    bad |= nls_ct4_is_zero(k) | (uint64_t)(memcmp(c, k, 32) != 0);
    if (bad) return out;
    unsigned char eb[32] = {0};
    long n = digest->len < 32 ? digest->len : 32;
    memcpy(eb + 32 - n, digest->data, (size_t)n);
    nls_ct4_from_be(e, eb);
    nls_ct4_reduce_once(Q, e);
    nls_ct_pt R;
    nls_ct_base_mul(&R, kb->data);
    nls_ct_affine(x, y, &R);
    nls_ct4_reduce_once(Q, x);                          /* r = x mod q (x < p < 2q) */
    uint64_t rm[4], dm[4], km[4], em[4], s[4], one[4] = {1, 0, 0, 0};
    nls_ct4_mul(Q, rm, x, Q->r2);
    nls_ct4_mul(Q, dm, d, Q->r2);
    nls_ct4_mul(Q, km, k, Q->r2);
    nls_ct4_mul(Q, em, e, Q->r2);
    nls_ct4_mul(Q, s, rm, dm);                          /* r d */
    nls_ct4_add(Q, s, s, em);                           /* e + r d */
    nls_ct4_inv(Q, km, km);                             /* 1 / k */
    nls_ct4_mul(Q, s, s, km);
    nls_ct4_mul(Q, s, s, one);
    if (nls_ct4_is_zero(x) | nls_ct4_is_zero(s)) return out;   /* public outcome, probability 2^-255 */
    nls_ct4_to_be(out->data, x);
    nls_ct4_to_be(out->data + 32, s);
    out->len = 64;
    memset(d, 0, 32); memset(k, 0, 32);
    return out;
}
