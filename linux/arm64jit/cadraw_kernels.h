// CoreAnimation's software renderer (CA::OGL::SW in QuartzCore) spends its time in a handful of per-pixel loops.
// These are the same loops as host code: a scalar form that follows the arm64 instructions one for one (the
// reference, checked against the real arm64 code run natively on an arm64 Mac), and an AVX2 + FMA form of each that
// must give the same pixels. "Same" means bit-identical for every input, special floats included: a fused
// multiply-add only where the arm64 code has one, the arm64 float-to-integer rules (NaN gives 0, saturating), the
// 32-bit wraparound of the integer blends.
//
// The known-answer tests at the end drive any implementation with fixed pseudo-random input and hash its output. The
// expected hashes were produced by the real arm64 functions (iOS 27.2 24B8117 simulator QuartzCore); an x86 build
// that does not reproduce them must not be used.
//
// Build rule: -ffp-contract=off (a compiler that fuses a multiply and an add on its own breaks the equality).
#ifndef CADRAW_KERNELS_H
#define CADRAW_KERNELS_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define CADRAW_INLINE static inline __attribute__((always_inline))

// arm64 FCVTZU Wd, Sn: toward zero, NaN and negatives give 0, 2^32 and above give 0xffffffff
CADRAW_INLINE uint32_t cadraw_fcvtzu32(float f) {
    if (!(f > 0.0f)) return 0;
    if (f >= 4294967296.0f) return 0xffffffffu;
    return (uint32_t)f;
}
// fcmp a, #1.0; fcsel a, 1.0, a, gt; fcmp a, #0.0; fcsel a, +0.0, a, mi (a NaN passes through both)
CADRAW_INLINE float cadraw_clamp01(float a) {
    if (a > 1.0f) a = 1.0f;
    if (a < 0.0f) a = 0.0f;
    return a;
}
// true when the two ranges share bytes without starting at the same address: the one layout where working on
// several pixels at a time could differ from the arm64 code's pixel-by-pixel order
CADRAW_INLINE int cadraw_shifted_overlap(const void *a, size_t na, const void *b, size_t nb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x != y && x < y + nb && y < x + na;
}

// ---- CA::OGL::SW::tex_mix(unsigned* dst, const unsigned* a, const unsigned* b, const unsigned* mask, unsigned long n)
// dst = a + (b - a) * (alpha(mask) + 1) / 256 per channel, two channels per 32-bit multiply
CADRAW_INLINE uint32_t cadraw_mix1(uint32_t A, uint32_t B, uint32_t maskword) {
    const uint32_t t = (maskword >> 24) + 1;
    const uint32_t a_rb = A & 0xff00ff, a_ag = (A >> 8) & 0xff00ff;
    const uint32_t d_rb = (B & 0xff00ff) - a_rb, d_ag = ((B >> 8) & 0xff00ff) - a_ag;
    return ((a_rb + ((t * d_rb) >> 8)) & 0xff00ff) | ((d_ag * t + (a_ag << 8)) & 0xff00ff00u);
}

// ---- CA::OGL::SW::tex_color_matrix_4x4_bias(unsigned* dst, const unsigned* src, unsigned long n, const float* m)
// m[20]: rows are the input channel (R, G, B, A, bias), columns the output (R, G, B, A). Per pixel: alpha 0 gives 0;
// otherwise un-premultiply, 16 fused multiply-adds, colours times the unclamped output alpha, clamp, * 255 + 0.5
// fused, truncate.
CADRAW_INLINE uint32_t cadraw_cm1(uint32_t p, const float *m) {
    const uint32_t A = p >> 24;
    if (A == 0) return 0;
    const float fa = (float)A;
    const float a = fa * 0x1.010102p-8f;  // the code's own 1/255 (0x3b808081)
    const float ia = 1.0f / fa;
    const float r = ia * (float)((p >> 16) & 0xff), g = ia * (float)((p >> 8) & 0xff), b = ia * (float)(p & 0xff);
    float o0 = fmaf(m[0], r, m[16]), o1 = fmaf(m[1], r, m[17]);
    o0 = fmaf(m[4], g, o0); o1 = fmaf(m[5], g, o1);
    float o2 = fmaf(m[2], r, m[18]), o3 = fmaf(m[3], r, m[19]);
    o2 = fmaf(m[6], g, o2); o3 = fmaf(m[7], g, o3);
    o2 = fmaf(m[10], b, o2); o3 = fmaf(m[11], b, o3);
    o2 = fmaf(m[14], a, o2); o3 = fmaf(m[15], a, o3);
    const float bb = cadraw_clamp01(o2 * o3), aa = cadraw_clamp01(o3);
    const uint32_t Ao = cadraw_fcvtzu32(fmaf(aa, 255.0f, 0.5f));
    o0 = fmaf(m[8], b, o0); o1 = fmaf(m[9], b, o1);
    o0 = fmaf(m[12], a, o0); o1 = fmaf(m[13], a, o1);
    const uint32_t i0 = cadraw_fcvtzu32(fmaf(255.0f, cadraw_clamp01(o0 * o3), 0.5f));
    const uint32_t i1 = cadraw_fcvtzu32(fmaf(255.0f, cadraw_clamp01(o1 * o3), 0.5f));
    const uint32_t Bo = cadraw_fcvtzu32(fmaf(bb, 255.0f, 0.5f));
    return ((i0 << 16) | (Ao << 24)) | ((i1 << 8) | Bo);
}

typedef void (*cadraw_mix_fn)(uint32_t *, const uint32_t *, const uint32_t *, const uint32_t *, size_t);
typedef void (*cadraw_cm_fn)(uint32_t *, const uint32_t *, size_t, const float *);

#if defined(__x86_64__)
#include <immintrin.h>
#define CADRAW_FMA __attribute__((target("fma")))
#define CADRAW_AVX2 __attribute__((target("avx2,fma")))
#else
#define CADRAW_FMA
#endif

// The reference forms. On x86-64 they need FMA for fmaf to be one instruction (without it libm's exact fmaf is used).
CADRAW_FMA static void cadraw_tex_mix_scalar(uint32_t *dst, const uint32_t *a, const uint32_t *b, const uint32_t *mask, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = cadraw_mix1(a[i], b[i], mask[i]);
}
CADRAW_FMA static void cadraw_tex_color_matrix_scalar(uint32_t *dst, const uint32_t *src, size_t n, const float *m) {
    for (size_t i = 0; i < n; i++) dst[i] = cadraw_cm1(src[i], m);
}

#if defined(__x86_64__)
CADRAW_AVX2 static void cadraw_tex_mix_avx2(uint32_t *dst, const uint32_t *a, const uint32_t *b, const uint32_t *mask, size_t n) {
    size_t i = 0;
    if (!cadraw_shifted_overlap(dst, n * 4, a, n * 4) && !cadraw_shifted_overlap(dst, n * 4, b, n * 4) &&
        !cadraw_shifted_overlap(dst, n * 4, mask, n * 4)) {
        const __m256i k = _mm256_set1_epi32(0x00ff00ff), hi = _mm256_set1_epi32((int)0xff00ff00u), one = _mm256_set1_epi32(1);
        for (; i + 8 <= n; i += 8) {
            const __m256i A = _mm256_loadu_si256((const __m256i *)(a + i)), B = _mm256_loadu_si256((const __m256i *)(b + i));
            const __m256i t = _mm256_add_epi32(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(mask + i)), 24), one);
            const __m256i a_rb = _mm256_and_si256(A, k), a_ag = _mm256_and_si256(_mm256_srli_epi32(A, 8), k);
            const __m256i d_rb = _mm256_sub_epi32(_mm256_and_si256(B, k), a_rb);
            const __m256i d_ag = _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(B, 8), k), a_ag);
            const __m256i rb = _mm256_and_si256(_mm256_add_epi32(a_rb, _mm256_srli_epi32(_mm256_mullo_epi32(t, d_rb), 8)), k);
            const __m256i ag = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(d_ag, t), _mm256_slli_epi32(a_ag, 8)), hi);
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_or_si256(rb, ag));
        }
    }
    for (; i < n; i++) dst[i] = cadraw_mix1(a[i], b[i], mask[i]);
}

// x in [0, 1], -0 or NaN -> trunc(x * 255 + 0.5) as arm64 FCVTZU gives it (NaN -> 0)
CADRAW_AVX2 CADRAW_INLINE __m256i cadraw_unit_to_byte_avx2(__m256 x) {
    const __m256 v = _mm256_fmadd_ps(x, _mm256_set1_ps(255.0f), _mm256_set1_ps(0.5f));
    return _mm256_cvttps_epi32(_mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q)));
}
CADRAW_AVX2 CADRAW_INLINE __m256 cadraw_clamp01_avx2(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    x = _mm256_blendv_ps(x, one, _mm256_cmp_ps(x, one, _CMP_GT_OQ));
    return _mm256_blendv_ps(x, _mm256_setzero_ps(), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ));
}
CADRAW_AVX2 static void cadraw_tex_color_matrix_avx2(uint32_t *dst, const uint32_t *src, size_t n, const float *m) {
    size_t i = 0;
    // the arm64 code reads the matrix again for every pixel: keep that order if the output could change it
    if (!cadraw_shifted_overlap(dst, n * 4, src, n * 4) && !cadraw_shifted_overlap(dst, n * 4, m, 80) && (const void *)dst != (const void *)m) {
        __m256 M[20];
        for (int j = 0; j < 20; j++) M[j] = _mm256_set1_ps(m[j]);
        const __m256 one = _mm256_set1_ps(1.0f), k = _mm256_set1_ps(0x1.010102p-8f);
        const __m256i ff = _mm256_set1_epi32(0xff);
        for (; i + 8 <= n; i += 8) {
            const __m256i p = _mm256_loadu_si256((const __m256i *)(src + i)), A = _mm256_srli_epi32(p, 24);
            const __m256i zero_alpha = _mm256_cmpeq_epi32(A, _mm256_setzero_si256());
            const __m256 fa = _mm256_cvtepi32_ps(A);
            const __m256 a = _mm256_mul_ps(fa, k);
            // a pixel with alpha 0 is not computed by the arm64 code: divide by 1 there, the result is dropped below
            const __m256 ia = _mm256_div_ps(one, _mm256_blendv_ps(fa, one, _mm256_castsi256_ps(zero_alpha)));
            const __m256 r = _mm256_mul_ps(ia, _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 16), ff)));
            const __m256 g = _mm256_mul_ps(ia, _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 8), ff)));
            const __m256 b = _mm256_mul_ps(ia, _mm256_cvtepi32_ps(_mm256_and_si256(p, ff)));
            __m256 o0 = _mm256_fmadd_ps(M[0], r, M[16]), o1 = _mm256_fmadd_ps(M[1], r, M[17]);
            o0 = _mm256_fmadd_ps(M[4], g, o0); o1 = _mm256_fmadd_ps(M[5], g, o1);
            __m256 o2 = _mm256_fmadd_ps(M[2], r, M[18]), o3 = _mm256_fmadd_ps(M[3], r, M[19]);
            o2 = _mm256_fmadd_ps(M[6], g, o2); o3 = _mm256_fmadd_ps(M[7], g, o3);
            o2 = _mm256_fmadd_ps(M[10], b, o2); o3 = _mm256_fmadd_ps(M[11], b, o3);
            o2 = _mm256_fmadd_ps(M[14], a, o2); o3 = _mm256_fmadd_ps(M[15], a, o3);
            o0 = _mm256_fmadd_ps(M[8], b, o0); o1 = _mm256_fmadd_ps(M[9], b, o1);
            o0 = _mm256_fmadd_ps(M[12], a, o0); o1 = _mm256_fmadd_ps(M[13], a, o1);
            const __m256i Bo = cadraw_unit_to_byte_avx2(cadraw_clamp01_avx2(_mm256_mul_ps(o2, o3)));
            const __m256i Ao = cadraw_unit_to_byte_avx2(cadraw_clamp01_avx2(o3));
            const __m256i i0 = cadraw_unit_to_byte_avx2(cadraw_clamp01_avx2(_mm256_mul_ps(o0, o3)));
            const __m256i i1 = cadraw_unit_to_byte_avx2(cadraw_clamp01_avx2(_mm256_mul_ps(o1, o3)));
            const __m256i px = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(i0, 16), _mm256_slli_epi32(Ao, 24)),
                                               _mm256_or_si256(_mm256_slli_epi32(i1, 8), Bo));
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_andnot_si256(zero_alpha, px));
        }
    }
    for (; i < n; i++) dst[i] = cadraw_cm1(src[i], m);
}
#endif  // __x86_64__

// ---- known-answer tests -------------------------------------------------------------------------------------------
CADRAW_INLINE uint64_t cadraw_rng(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
CADRAW_INLINE uint64_t cadraw_fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
// premultiplied pixels with the edge alphas over-represented; one in four is arbitrary bits
static uint32_t cadraw_kat_pixel(uint64_t *s) {
    const uint64_t r = cadraw_rng(s);
    if ((r & 3) == 0) return (uint32_t)(r >> 16);
    uint32_t a;
    switch ((r >> 2) % 8) { case 0: a = 0; break; case 1: a = 255; break; case 2: a = 1; break; default: a = (uint32_t)(r >> 8) & 0xff; }
    const uint32_t c0 = a ? (uint32_t)(r >> 16) % (a + 1) : 0, c1 = a ? (uint32_t)(r >> 28) % (a + 1) : 0, c2 = a ? (uint32_t)(r >> 40) % (a + 1) : 0;
    return a << 24 | c0 << 16 | c1 << 8 | c2;
}
// matrix entries: multiples of 1/2048 in [-2, 2] (the same bits on every host), now and then a special value
static float cadraw_kat_float(uint64_t *s, int specials) {
    static const uint32_t bits[] = {0x7fc00000u, 0xffc00000u, 0x7f800000u, 0xff800000u, 0x80000000u, 0x00000001u,
                                    0x7f7fffffu, 0xff7fffffu, 0x7fa00000u, 0x4f800000u, 0xcf000000u, 0x00800000u, 0x3f800001u};
    const uint64_t r = cadraw_rng(s);
    float f;
    if (specials && (r & 31) == 0) { const uint32_t b = bits[(r >> 8) % (sizeof bits / sizeof bits[0])]; memcpy(&f, &b, 4); return f; }
    return (float)((int32_t)((r >> 16) % 8193) - 4096) / 2048.0f;
}
#define CADRAW_KAT_MAX 512
static uint64_t cadraw_kat_mix(cadraw_mix_fn f) {
    static uint32_t a[CADRAW_KAT_MAX], b[CADRAW_KAT_MAX], mask[CADRAW_KAT_MAX], dst[CADRAW_KAT_MAX];
    uint64_t s = 0x243f6a8885a308d3ull, h = 0xcbf29ce484222325ull;
    for (int round = 0; round < 24; round++) {
        const size_t n = round == 0 ? 0 : round == 1 ? 1 : 257 + (size_t)(round * 37) % 251;
        for (size_t i = 0; i < n; i++) { a[i] = cadraw_kat_pixel(&s); b[i] = cadraw_kat_pixel(&s); mask[i] = (uint32_t)cadraw_rng(&s); dst[i] = 0xdeadbeefu; }
        uint32_t *out = round % 4 == 2 ? a : round % 4 == 3 ? b : dst;  // in place over a, over b, or apart
        f(out, a, b, mask, n);
        h = cadraw_fnv(h, out, n * 4);
    }
    return h;
}
static uint64_t cadraw_kat_color_matrix(cadraw_cm_fn f) {
    static uint32_t src[CADRAW_KAT_MAX], dst[CADRAW_KAT_MAX];
    uint64_t s = 0x13198a2e03707344ull, h = 0xcbf29ce484222325ull;
    for (int round = 0; round < 48; round++) {
        float m[20];
        for (int j = 0; j < 20; j++) m[j] = cadraw_kat_float(&s, round >= 24);
        if (round < 4) for (int j = 0; j < 20; j++) m[j] = (j < 16 && j % 5 == 0) ? 1.0f : 0.0f;  // identity, no bias
        const size_t n = round == 0 ? 0 : round == 1 ? 1 : 257 + (size_t)(round * 37) % 251;
        for (size_t i = 0; i < n; i++) { src[i] = cadraw_kat_pixel(&s); dst[i] = 0xdeadbeefu; }
        uint32_t *out = round % 3 == 2 ? src : dst;  // in place or apart
        f(out, src, n, m);
        h = cadraw_fnv(h, out, n * 4);
    }
    return h;
}
#endif
