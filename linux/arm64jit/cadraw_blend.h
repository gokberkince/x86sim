// Two blends of the software renderer as host code, with their known-answer tests: vImage's premultiplied
// source-over kernel (what CA::OGL::SW's source-over blend calls for every span) and the "minimum" blend mode.
// The models (cadraw_model_blend.h) were compared with the real arm64 code of every runtime at hand.
#ifndef CADRAW_BLEND_H
#define CADRAW_BLEND_H
#include "cadraw_kernels.h"
#include "cadraw_model_blend.h"

typedef long (*cadraw_vblend_fn)(const blend_vImage_Buffer *top, const blend_vImage_Buffer *bottom, const blend_vImage_Buffer *dest, uint32_t flags);
typedef void (*cadraw_min_fn)(uint32_t *dst, const uint32_t *a, const uint32_t *b, unsigned long n, const uint32_t *unused);

#if defined(__x86_64__)
// One row. The arm64 code does eight pixels a step and the rest one by one, with two ways of rounding that give the
// same value for every input; eight a step here too, so that a row blended in place sees what the arm64 code sees.
CADRAW_AVX2 static void cadraw_vblend_row_avx2(uint8_t *dp, const uint8_t *tp, const uint8_t *bp, unsigned long w) {
    const __m256i zero = _mm256_setzero_si256(), c128 = _mm256_set1_epi16(128), c257 = _mm256_set1_epi16(257);
    const __m256i alpha = _mm256_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    unsigned long x = 0;
    for (; x + 8 <= w; x += 8) {
        const __m256i t = _mm256_loadu_si256((const __m256i *)(tp + 4 * x)), b = _mm256_loadu_si256((const __m256i *)(bp + 4 * x));
        const __m256i at = _mm256_shuffle_epi8(t, alpha);
        const __m256i lo = _mm256_mulhi_epu16(_mm256_add_epi16(_mm256_mullo_epi16(_mm256_unpacklo_epi8(b, zero), _mm256_unpacklo_epi8(at, zero)), c128), c257);
        const __m256i hi = _mm256_mulhi_epu16(_mm256_add_epi16(_mm256_mullo_epi16(_mm256_unpackhi_epi8(b, zero), _mm256_unpackhi_epi8(at, zero)), c128), c257);
        _mm256_storeu_si256((__m256i *)(dp + 4 * x), _mm256_adds_epu8(t, _mm256_sub_epi8(b, _mm256_packus_epi16(lo, hi))));
    }
    for (; x < w; x++) {
        uint32_t t, b, o;
        memcpy(&t, tp + 4 * x, 4); memcpy(&b, bp + 4 * x, 4);
        o = blend_vimage_S(t, b); memcpy(dp + 4 * x, &o, 4);
    }
}
CADRAW_AVX2 static long cadraw_vblend_avx2(const blend_vImage_Buffer *top, const blend_vImage_Buffer *bottom, const blend_vImage_Buffer *dest, uint32_t flags) {
    (void)flags;
    const uint8_t *tp = (const uint8_t *)top->data, *bp = (const uint8_t *)bottom->data;
    uint8_t *dp = (uint8_t *)dest->data;
    for (unsigned long y = 0; y < dest->height; y++) {
        cadraw_vblend_row_avx2(dp, tp, bp, dest->width);
        if (y + 1 == dest->height) break;
        tp += top->rowBytes; bp += bottom->rowBytes; dp += dest->rowBytes;
    }
    return 0;
}
CADRAW_AVX2 static void cadraw_min_avx2(uint32_t *dst, const uint32_t *a, const uint32_t *b, unsigned long n, const uint32_t *unused) {
    unsigned long i = 0;
    if (!cadraw_shifted_overlap(dst, n * 4, a, n * 4) && !cadraw_shifted_overlap(dst, n * 4, b, n * 4))
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_min_epu8(_mm256_loadu_si256((const __m256i *)(a + i)), _mm256_loadu_si256((const __m256i *)(b + i))));
    blend_Mode_Min_false_blend(dst + i, a + i, b + i, n - i, unused);
}
#endif

// ---- known-answer tests: seed 0 is the self-test, other seeds give other input of the same kind ----------------
#define CADRAW_BLEND_KAT_W 300
static uint64_t cadraw_kat_vblend(cadraw_vblend_fn f, uint64_t seed) {
    enum { ROW = CADRAW_BLEND_KAT_W * 4 + 24, ROWS = 3 };
    static uint8_t top[ROW * ROWS + 64], bottom[ROW * ROWS + 64], dest[ROW * ROWS + 64];
    uint64_t s = 0x082efa98ec4e6c89ull + seed * 0x100000001b3ull, h = 0xcbf29ce484222325ull;
    for (int round = 0; round < 40; round++) {
        for (size_t i = 0; i < sizeof top; i += 4) { uint32_t t = cadraw_kat_pixel(&s), b = cadraw_kat_pixel(&s), d = 0xdeadbeefu; memcpy(top + i, &t, 4); memcpy(bottom + i, &b, 4); memcpy(dest + i, &d, 4); }
        const unsigned long w = round == 0 ? 0 : round == 1 ? 1 : (unsigned long)(cadraw_rng(&s) % (CADRAW_BLEND_KAT_W + 1));
        const unsigned long rows = round % 5 == 4 ? 1 + (unsigned long)(cadraw_rng(&s) % ROWS) : 1;
        const size_t rb = w * 4 + 4 * (size_t)(cadraw_rng(&s) % 7);   // rows may be longer than their pixels
        const int layout = round % 4;                                  // apart, over the top, over the bottom, apart
        blend_vImage_Buffer T = {top, rows, w, rb}, B = {bottom, rows, w, rb}, D = {layout == 1 ? top : layout == 2 ? bottom : dest, rows, w, rb};
        const long r = f(&T, &B, &D, (uint32_t)cadraw_rng(&s));
        h = cadraw_fnv(h, &r, sizeof r);
        h = cadraw_fnv(h, top, sizeof top); h = cadraw_fnv(h, bottom, sizeof bottom); h = cadraw_fnv(h, dest, sizeof dest);
    }
    return h;
}
static uint64_t cadraw_kat_min(cadraw_min_fn f, uint64_t seed) {
    static uint32_t a[CADRAW_KAT_MAX + 8], b[CADRAW_KAT_MAX + 8], dst[CADRAW_KAT_MAX + 8];
    uint64_t s = 0x452821e638d01377ull + seed * 0x100000001b3ull, h = 0xcbf29ce484222325ull;
    for (int round = 0; round < 40; round++) {
        const size_t n = round == 0 ? 0 : round == 1 ? 1 : (size_t)(cadraw_rng(&s) % (CADRAW_KAT_MAX + 1));
        for (size_t i = 0; i < CADRAW_KAT_MAX + 8; i++) { a[i] = cadraw_kat_pixel(&s); b[i] = cadraw_kat_pixel(&s); dst[i] = 0xdeadbeefu; }
        uint32_t *out = round % 4 == 2 ? a : round % 4 == 3 ? b : dst;  // in place over a, over b, or apart
        f(out, a, b, n, (const uint32_t *)(uintptr_t)cadraw_rng(&s));
        h = cadraw_fnv(h, a, sizeof a); h = cadraw_fnv(h, b, sizeof b); h = cadraw_fnv(h, dst, sizeof dst);
    }
    return h;
}
#endif
