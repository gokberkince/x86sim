// The host forms behind cadraw_host.h. This file is compiled with -mavx2 -mfma -ffp-contract=off: nothing in it may
// run on a CPU without AVX2 and FMA, and no multiply and add may be fused that the source does not fuse.
#include "cadraw_host.h"
#include "cadraw_samplers.h"
#include "cadraw_blend.h"

// What the real arm64 functions gave for the test input (kat_real.c, kat_real_samplers.c on an arm64 Mac, with the
// code of the iOS 27.2 24B8117 simulator QuartzCore; the two blends with the iOS 27.0 code, kat_real_blend.c).
static const uint64_t kExpected[CADRAW_FN_COUNT] = {
    0x001aa53f9c58babaull, 0x31b46c90e0cd226eull, 0x6f3a813bc6ee9485ull, 0x7daa099b4e0b54d2ull, 0xf064ff8e8a93cbf0ull,
    0x50bf412c80407460ull, 0xdd6aa4f3beee73baull, 0xafd2ea8db1be52e8ull, 0xeb6849e43a65a226ull, 0xb0ba071f2db8707bull,
    0x2320d4b100395ef9ull, 0xdb916966aa870bd9ull, 0x27a89378726e326bull, 0x96b2dd5d773ff351ull,
    0x912a9218fa4b3244ull, 0xfae86734b14e6e31ull, 0x2cf8805362db6b94ull, 0xdf3311981231eb26ull,
};
_Static_assert(CADRAW_FN_SAMPLERS == CADRAW_SAMPLERS, "cadraw_host.h and cadraw_samplers.h list the samplers alike");

static const char *const kSpanNames[] = {"tex_mix", "tex_color_matrix_4x4_bias", "vImage premultiplied blend kernel", "Blend::Mode<Min>::blend"};
const char *cadraw_host_name(int fn) { return fn < CADRAW_FN_SAMPLERS ? cadraw_samplers[fn].name : kSpanNames[fn - CADRAW_FN_SAMPLERS]; }
void cadraw_host_tex_mix(uint32_t *dst, const uint32_t *a, const uint32_t *b, const uint32_t *mask, size_t n) { cadraw_tex_mix_avx2(dst, a, b, mask, n); }
void cadraw_host_tex_color_matrix(uint32_t *dst, const uint32_t *src, size_t n, const float *m) { cadraw_tex_color_matrix_avx2(dst, src, n, m); }
void cadraw_host_sampler(int fn, const void *sd, uint32_t n, uint32_t *out) { cadraw_samplers[fn].host(sd, n, out, 0); }
int cadraw_host_sampler_declines(int fn, const void *sd) { return cadraw_sampler_calls_out(fn, sd); }
void cadraw_host_vblend_row(uint8_t *dst, const uint8_t *top, const uint8_t *bottom, size_t n) { cadraw_vblend_row_avx2(dst, top, bottom, n); }
void cadraw_host_blend_min(uint32_t *dst, const uint32_t *a, const uint32_t *b, size_t n) { cadraw_min_avx2(dst, a, b, n, 0); }
static void *host_form(int fn) {
    switch (fn) {
    case CADRAW_FN_TEX_MIX: return (void *)cadraw_tex_mix_avx2;
    case CADRAW_FN_TEX_COLOR_MATRIX: return (void *)cadraw_tex_color_matrix_avx2;
    case CADRAW_FN_VBLEND: return (void *)cadraw_vblend_avx2;
    case CADRAW_FN_BLEND_MIN: return (void *)cadraw_min_avx2;
    default: return (void *)cadraw_samplers[fn].host;
    }
}
uint64_t cadraw_host_kat(int fn, void *function, uint64_t seed) {
    if (fn < CADRAW_FN_SAMPLERS) return cadraw_kat_sampler(fn, (cadraw_sampler_fn)function, seed, 40);
    if (fn == CADRAW_FN_VBLEND) return cadraw_kat_vblend((cadraw_vblend_fn)function, seed);
    if (fn == CADRAW_FN_BLEND_MIN) return cadraw_kat_min((cadraw_min_fn)function, seed);
    if (seed) return 0;   // tex_mix and the colour matrix have one test each
    return fn == CADRAW_FN_TEX_MIX ? cadraw_kat_mix((cadraw_mix_fn)function) : cadraw_kat_color_matrix((cadraw_cm_fn)function);
}
int cadraw_host_selftest(int fn) { return cadraw_host_kat(fn, host_form(fn), 0) == kExpected[fn]; }
