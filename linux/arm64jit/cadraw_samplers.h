// The sampler functions of CoreAnimation's software renderer as host code, and their known-answer tests.
//
// A sampler fills one row of a texture unit: void f(const SamplerData* sd, unsigned n, unsigned* out, unsigned unused).
// The models (cadraw_model_*.h) follow the arm64 code of each sampler instruction for instruction and were compared
// with the real code run natively on arm64. Here they get one table, and each a test that drives it with fixed
// pseudo-random input and hashes the pixels; the expected hashes are those of the real arm64 functions.
//
// The test input stays inside what the renderer itself passes: a sampler without clamping is only given spans whose
// samples lie inside the texture (it reads wherever its coordinates point).
#ifndef CADRAW_SAMPLERS_H
#define CADRAW_SAMPLERS_H
#include "cadraw_kernels.h"
#include "cadraw_model_spans.h"
#include "cadraw_model_image.h"
#include "cadraw_model_general.h"
#include "cadraw_model_circle.h"

typedef void (*cadraw_sampler_fn)(const void *sd, uint32_t n, uint32_t *out, uint32_t unused);
static void cadraw_circle_sampler_tt(const void *sd, uint32_t n, uint32_t *out, uint32_t unused) { (void)unused; model_circle_sampler_tt(sd, n, out); }

enum {
    CADRAW_IMAGE_FFFF, CADRAW_IMAGE_TFFF, CADRAW_IMAGE_FTFF, CADRAW_IMAGE_TTFF, CADRAW_IMAGE_TTTF,
    CADRAW_IMAGE_FFFT, CADRAW_IMAGE_TFFT, CADRAW_IMAGE_FTFT, CADRAW_IMAGE_TTFT, CADRAW_IMAGE_TTTT,
    CADRAW_CIRCLE_FF, CADRAW_CIRCLE_TF, CADRAW_CIRCLE_FT, CADRAW_CIRCLE_TT, CADRAW_SAMPLERS
};
// vstep: the row changes along the span. clamp: coordinates are clamped to the texture. general: a perspective divide
// and a coordinate function per pixel (the one that calls atan2f, mode 2, is left to the renderer's own code).
struct cadraw_sampler_info { const char *name; cadraw_sampler_fn host; int circle, vstep, clamp, general; };
static const struct cadraw_sampler_info cadraw_samplers[CADRAW_SAMPLERS] = {
    {"image_sampler<ARGB8, 0,0,0,0>", model_image_sampler_argb8_ffff, 0, 0, 0, 0},
    {"image_sampler<ARGB8, 1,0,0,0>", model_image_sampler_argb8_tfff, 0, 1, 0, 0},
    {"image_sampler<ARGB8, 0,1,0,0>", model_image_sampler_argb8_ftff, 0, 0, 1, 0},
    {"image_sampler<ARGB8, 1,1,0,0>", model_image_sampler_argb8_ttff, 0, 1, 1, 0},
    {"image_sampler<ARGB8, 1,1,1,0>", model_image_sampler_argb8_tttf, 0, 1, 1, 1},
    {"image_sampler<ARGB8, 0,0,0,1>", model_image_sampler_argb8_ffft_swar, 0, 0, 0, 0},
    {"image_sampler<ARGB8, 1,0,0,1>", model_image_sampler_argb8_tfft_swar, 0, 1, 0, 0},
    {"image_sampler<ARGB8, 0,1,0,1>", model_image_sampler_argb8_ftft_swar, 0, 0, 1, 0},
    {"image_sampler<ARGB8, 1,1,0,1>", model_image_sampler_argb8_ttft_swar, 0, 1, 1, 0},
    {"image_sampler<ARGB8, 1,1,1,1>", model_image_sampler_argb8_tttt, 0, 1, 1, 1},
    {"circle_sampler<0,0>", model_circle_sampler_ff, 1, 0, 0, 0},
    {"circle_sampler<1,0>", model_circle_sampler_tf, 1, 0, 0, 0},
    {"circle_sampler<0,1>", model_circle_sampler_ft, 1, 0, 0, 0},
    {"circle_sampler<1,1>", cadraw_circle_sampler_tt, 1, 0, 0, 0},
};
// A span a general image sampler cannot do as host code: its coordinate function calls into libm.
CADRAW_INLINE int cadraw_sampler_calls_out(int which, const void *sd) {
    return cadraw_samplers[which].general && ((const uint8_t *)sd)[0x30] == 2;
}

// ---- known-answer tests -------------------------------------------------------------------------------------------
#define CADRAW_KAT_W 37
#define CADRAW_KAT_H 29
#define CADRAW_KAT_MARGIN 4
#define CADRAW_KAT_ROW ((CADRAW_KAT_W + 2 * CADRAW_KAT_MARGIN) * 4 + 4)
#define CADRAW_KAT_SPAN 220
struct cadraw_kat_arena {
    uint8_t texture[(CADRAW_KAT_H + 2 * CADRAW_KAT_MARGIN) * CADRAW_KAT_ROW + 16];
    uint8_t T[0x40], sd[0x80];
    float P[16], dP[16], E[16], dE[16];
    uint32_t out[CADRAW_KAT_SPAN + 8];
    uint32_t last_n;   // the length of the span the last test round drew: the arena still describes that span
};
static struct cadraw_kat_arena cadraw_kat_a;
CADRAW_INLINE void cadraw_put32(uint8_t *p, size_t off, uint32_t v) { memcpy(p + off, &v, 4); }
CADRAW_INLINE void cadraw_put64(uint8_t *p, size_t off, uint64_t v) { memcpy(p + off, &v, 8); }
CADRAW_INLINE void cadraw_putf(uint8_t *p, size_t off, float v) { memcpy(p + off, &v, 4); }
CADRAW_INLINE int32_t cadraw_kat_range(uint64_t *s, int32_t lo, int32_t hi) { return lo + (int32_t)(cadraw_rng(s) % (uint64_t)(hi - lo + 1)); }
// k / 2^bits for an integer k in [lo, hi]: the same float on every host
CADRAW_INLINE float cadraw_kat_ratio(uint64_t *s, int32_t lo, int32_t hi, int bits) { return (float)cadraw_kat_range(s, lo, hi) / (float)(1 << bits); }

// One test of `rounds` spans. seed 0 and 40 rounds is the known-answer test; other seeds give other input of the same kind.
static uint64_t cadraw_kat_sampler(int which, cadraw_sampler_fn f, uint64_t seed, int rounds) {
    struct cadraw_kat_arena *const arena = &cadraw_kat_a;
#define a (*arena)
    const struct cadraw_sampler_info *info = &cadraw_samplers[which];
    const int32_t W = CADRAW_KAT_W, H = CADRAW_KAT_H;
    uint64_t s = (0xa4093822299f31d0ull ^ ((uint64_t)(which + 1) * 0x9e3779b97f4a7c15ull)) + seed * 0x100000001b3ull, h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof a.texture; i++) a.texture[i] = (uint8_t)(cadraw_rng(&s) >> 24);
    for (int round = 0; round < rounds; round++) {
        for (size_t i = 0; i < sizeof a.sd; i++) a.sd[i] = (uint8_t)(cadraw_rng(&s) >> 32);   // what no sampler reads is noise
        for (size_t i = 0; i < sizeof a.T; i++) a.T[i] = (uint8_t)(cadraw_rng(&s) >> 32);
        for (int i = 0; i < 16; i++) { a.P[i] = cadraw_kat_ratio(&s, -4096, 4096, 10); a.dP[i] = cadraw_kat_ratio(&s, -256, 256, 12); a.E[i] = cadraw_kat_ratio(&s, -256, 256, 12); a.dE[i] = cadraw_kat_ratio(&s, -64, 64, 16); }
        cadraw_put64(a.T, 0x00, (uint64_t)(uintptr_t)(a.texture + CADRAW_KAT_MARGIN * CADRAW_KAT_ROW + CADRAW_KAT_MARGIN * 4));
        cadraw_put64(a.T, 0x10, CADRAW_KAT_ROW);
        cadraw_put32(a.T, 0x18, (uint32_t)W); cadraw_put32(a.T, 0x1c, (uint32_t)H);
        cadraw_put32(a.T, 0x20, (uint32_t)((W << 16) - 1)); cadraw_put32(a.T, 0x24, (uint32_t)((H << 16) - 1));
        cadraw_put64(a.sd, 0x00, (uint64_t)(uintptr_t)a.T);
        cadraw_put64(a.sd, 0x10, (uint64_t)(uintptr_t)a.P); cadraw_put64(a.sd, 0x18, (uint64_t)(uintptr_t)a.dP);
        cadraw_put64(a.sd, 0x20, (uint64_t)(uintptr_t)a.E); cadraw_put64(a.sd, 0x28, (uint64_t)(uintptr_t)a.dE);
        const uint32_t n = round == 0 ? 0 : round == 1 ? 1 : 2 + (uint32_t)(cadraw_rng(&s) % (CADRAW_KAT_SPAN - 1));
        const int special = round % 10 == 9;   // now and then a special float where a float is read
        if (info->circle) {
            const uint32_t unit = (uint32_t)(cadraw_rng(&s) % 4);
            cadraw_put32(a.sd, 0x08, unit);
            a.sd[0x30] = (uint8_t)(round % 3 == 0 ? 5 : cadraw_rng(&s) % 5);
            const float s1 = cadraw_kat_ratio(&s, -1536, 1536, 10), t1 = cadraw_kat_ratio(&s, -1536, 1536, 10);
            a.P[8 + 2 * unit] = cadraw_kat_ratio(&s, -1536, 1536, 10); a.P[9 + 2 * unit] = cadraw_kat_ratio(&s, -1536, 1536, 10);
            a.dP[8 + 2 * unit] = (s1 - a.P[8 + 2 * unit]) / (float)(n + 1); a.dP[9 + 2 * unit] = (t1 - a.P[9 + 2 * unit]) / (float)(n + 1);
            a.E[8 + 2 * unit] = cadraw_kat_ratio(&s, -64, 64, 12); a.E[9 + 2 * unit] = cadraw_kat_ratio(&s, -64, 64, 12);
            a.dE[8 + 2 * unit] = cadraw_kat_ratio(&s, -16, 16, 16); a.dE[9 + 2 * unit] = cadraw_kat_ratio(&s, -16, 16, 16);
            a.P[3] = cadraw_kat_ratio(&s, 512, 2048, 10); a.dP[3] = (cadraw_kat_ratio(&s, 512, 2048, 10) - a.P[3]) / (float)(n + 1);
            cadraw_putf(a.sd, 0x54, cadraw_kat_ratio(&s, -16, 0, 4)); cadraw_putf(a.sd, 0x58, cadraw_kat_ratio(&s, -16, 0, 4));
            cadraw_putf(a.sd, 0x5c, cadraw_kat_ratio(&s, 0, 16, 4)); cadraw_putf(a.sd, 0x60, cadraw_kat_ratio(&s, 0, 16, 4));
            if (special) {
                float *slot[6] = {&a.P[8 + 2 * unit], &a.dP[9 + 2 * unit], &a.E[8 + 2 * unit], &a.P[3], &a.dP[3], &a.dE[9 + 2 * unit]};
                *slot[cadraw_rng(&s) % 6] = cadraw_kat_float(&s, 1);
                cadraw_putf(a.sd, 0x54 + 4 * (size_t)(cadraw_rng(&s) % 4), cadraw_kat_float(&s, 1));
            }
        } else {
            int32_t u, du, v, dv;
            if (info->general) {
                // w = q / 1024, the texel coordinate times w in 16.16 as the renderer keeps it
                const int32_t q0 = special ? cadraw_kat_range(&s, -64, 64) : cadraw_kat_range(&s, 512, 2048), q1 = cadraw_kat_range(&s, 512, 2048);
                a.P[3] = (float)q0 / 1024.0f; a.dP[3] = ((float)q1 / 1024.0f - a.P[3]) / (float)(n + 1);
                const int64_t x0 = cadraw_kat_range(&s, -(4 << 16), (W + 4) << 16), x1 = cadraw_kat_range(&s, -(4 << 16), (W + 4) << 16);
                const int64_t y0 = cadraw_kat_range(&s, -(4 << 16), (H + 4) << 16), y1 = cadraw_kat_range(&s, -(4 << 16), (H + 4) << 16);
                u = (int32_t)(x0 * q0 / 1024); v = (int32_t)(y0 * q0 / 1024);
                du = (int32_t)((x1 * q1 / 1024 - x0 * q0 / 1024) / (int64_t)(n + 1)); dv = (int32_t)((y1 * q1 / 1024 - y0 * q0 / 1024) / (int64_t)(n + 1));
                static const uint8_t modes[8] = {0, 1, 3, 5, 0, 4, 1, 3};
                a.sd[0x30] = modes[round % 8];
                cadraw_putf(a.T, 0x28, (float)cadraw_kat_range(&s, 1, 6) / (float)(W << 16)); cadraw_putf(a.T, 0x2c, (float)cadraw_kat_range(&s, 1, 6) / (float)(H << 16));
                cadraw_putf(a.sd, 0x54, cadraw_kat_ratio(&s, 0, 8, 4)); cadraw_putf(a.sd, 0x58, cadraw_kat_ratio(&s, 0, 8, 4));
                cadraw_putf(a.sd, 0x5c, cadraw_kat_ratio(&s, 4, 16, 4)); cadraw_putf(a.sd, 0x60, cadraw_kat_ratio(&s, 4, 16, 4));
                if (special) {
                    cadraw_putf(a.T, 0x28 + 4 * (size_t)(cadraw_rng(&s) % 2), cadraw_kat_float(&s, 1));
                    cadraw_putf(a.sd, 0x54 + 4 * (size_t)(cadraw_rng(&s) % 4), cadraw_kat_float(&s, 1));
                    if (cadraw_rng(&s) % 2) a.dP[3] = cadraw_kat_float(&s, 1);
                }
            } else if (info->clamp) {
                if (round % 8 == 7) { u = (int32_t)cadraw_rng(&s); du = (int32_t)cadraw_rng(&s); v = (int32_t)cadraw_rng(&s); dv = (int32_t)cadraw_rng(&s); }
                else {
                    u = cadraw_kat_range(&s, -(8 << 16), (W + 8) << 16); du = cadraw_kat_range(&s, -(5 << 15), 5 << 15);
                    v = cadraw_kat_range(&s, -(8 << 16), (H + 8) << 16); dv = cadraw_kat_range(&s, -(5 << 15), 5 << 15);
                }
            } else {
                // every sample inside the texture, half a texel from its edge and more: both ends of the span are
                const int32_t u1 = cadraw_kat_range(&s, 1 << 16, (W - 2) << 16), v1 = cadraw_kat_range(&s, 1 << 16, (H - 2) << 16);
                u = cadraw_kat_range(&s, 1 << 16, (W - 2) << 16); v = cadraw_kat_range(&s, 1 << 16, (H - 2) << 16);
                du = n > 1 ? (u1 - u) / (int32_t)(n - 1) : 0;
                dv = info->vstep && n > 1 ? (v1 - v) / (int32_t)(n - 1) : (int32_t)cadraw_rng(&s);
            }
            cadraw_put32(a.sd, 0x34, (uint32_t)u); cadraw_put32(a.sd, 0x38, (uint32_t)du);
            cadraw_put32(a.sd, 0x3c, (uint32_t)v); cadraw_put32(a.sd, 0x40, (uint32_t)dv);
        }
        for (size_t i = 0; i < CADRAW_KAT_SPAN + 8; i++) a.out[i] = 0xdeadbeefu;
        a.last_n = n;
        f(a.sd, n, a.out, (uint32_t)cadraw_rng(&s));
        h = cadraw_fnv(h, a.out, sizeof a.out);   // the words after the span too: nothing may be written there
    }
#undef a
    return h;
}
#endif
