// The host forms of CoreAnimation software-renderer functions, as cadraw.cpp sees them. Everything behind these
// functions is compiled for AVX2 and FMA (cadraw_kernels.c): call them only on a CPU that has both.
#ifndef CADRAW_HOST_H
#define CADRAW_HOST_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// The order of cadraw_samplers.h's table, then the span functions.
enum {
    CADRAW_FN_IMAGE_FFFF, CADRAW_FN_IMAGE_TFFF, CADRAW_FN_IMAGE_FTFF, CADRAW_FN_IMAGE_TTFF, CADRAW_FN_IMAGE_TTTF,
    CADRAW_FN_IMAGE_FFFT, CADRAW_FN_IMAGE_TFFT, CADRAW_FN_IMAGE_FTFT, CADRAW_FN_IMAGE_TTFT, CADRAW_FN_IMAGE_TTTT,
    CADRAW_FN_CIRCLE_FF, CADRAW_FN_CIRCLE_TF, CADRAW_FN_CIRCLE_FT, CADRAW_FN_CIRCLE_TT,
    CADRAW_FN_TEX_MIX, CADRAW_FN_TEX_COLOR_MATRIX, CADRAW_FN_VBLEND, CADRAW_FN_BLEND_MIN, CADRAW_FN_COUNT
};
#define CADRAW_FN_SAMPLERS CADRAW_FN_TEX_MIX   // ids below this are samplers: f(sd, n, out, unused)
const char *cadraw_host_name(int fn);
// 1: the host form reproduces, for a fixed input, the pixels the real arm64 function gave.
int cadraw_host_selftest(int fn);
// The hash a function gives for the test input (seed 0: the self-test's), for tests that run the renderer's own code.
uint64_t cadraw_host_kat(int fn, void *function, uint64_t seed);
void cadraw_host_tex_mix(uint32_t *dst, const uint32_t *a, const uint32_t *b, const uint32_t *mask, size_t n);
void cadraw_host_tex_color_matrix(uint32_t *dst, const uint32_t *src, size_t n, const float *m);
void cadraw_host_sampler(int fn, const void *sd, uint32_t n, uint32_t *out);
// One row of vImage's premultiplied source-over kernel: dst = top over bottom, n pixels of four bytes.
void cadraw_host_vblend_row(uint8_t *dst, const uint8_t *top, const uint8_t *bottom, size_t n);
void cadraw_host_blend_min(uint32_t *dst, const uint32_t *a, const uint32_t *b, size_t n);
// A span this sampler leaves to the renderer's own code (its coordinate function calls into libm).
int cadraw_host_sampler_declines(int fn, const void *sd);
#ifdef __cplusplus
}
#endif
#endif
