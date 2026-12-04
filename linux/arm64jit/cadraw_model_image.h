/* Exact C models of the eight simpler CoreAnimation software-renderer image samplers
 * for ARGB8_Host textures (iOS 27.2 build 24B8117 simulator QuartzCore, arm64), written from their
 * disassembly.
 *
 *   void CA::OGL::SW::image_sampler<Format::ARGB8_Host, unsigned int, B0, B1, false, B3>
 *            (const SamplerData* sd, unsigned n, unsigned* out, unsigned arg3)          x0 = sd, w1 = n, x2 = out, w3
 *
 *   B0 (1st bool)  the span also steps in v: v is read whole and dv is added per pixel.  false: one row for the span.
 *   B1 (2nd bool)  clamp: every coordinate is clamped against the Texture's limits (the only variants that read them).
 *   B2 (3rd bool)  not in this family.  true (files 14 and 19) is the per-pixel perspective divide with the coordinate
 *                  function: those read the mode byte sd+0x30 and floats, and call out of the function.
 *   B3 (4th bool)  bilinear: 2x2 texels around (u - 0.5, v - 0.5), 8-bit weights.  false: nearest (floor).
 *
 * What these functions do NOT use: no float is read or computed, no mode byte, no literal pool, no call out of the
 * function, arg3 (w3) is never read (two of them use the register as a scratch).  So nothing here depends on
 * -ffp-contract or on libm, and there is no path that has to be left to the original code.
 *
 * Fields read (all loads happen once, before the pixel loop; with n == 0 nothing is read at all):
 *   SamplerData  +0x00  const Texture*            the texture
 *                +0x34  int32   u    16.16 fixed  texel-space x at the span's first pixel (pixel centre: x.5)
 *                +0x38  int32   du   16.16        step per output pixel
 *                +0x3c  int32   v    16.16        texel-space y          (model ffff reads only its top half, +0x3e)
 *                +0x40  int32   dv   16.16        step per output pixel   (read only when B0)
 *   Texture      +0x00  uint8*  base              address of texel (row 0, column 0)
 *                +0x10  int64   rowbytes          64-bit; row r starts at base + rowbytes * r (mod 2^64)
 *                +0x20  int32   max_u 16.16       largest u the clamp lets through   (read only when B1)
 *                +0x24  int32   max_v 16.16       largest v the clamp lets through   (read only when B1)
 *                       (the iOS 27.0 SWContext::draw_elements stores (width << 16) - 1 and (height << 16) - 1 there)
 * A texel is one 32-bit little-endian word 0xAARRGGBB at  row address + 4 * column; it may be unaligned.
 *
 * Exactness: all arithmetic is 32-bit wrapping on the coordinates and 64-bit wrapping on the addresses, exactly as
 * the arm64 code does it.  The models assume a little-endian host with 64-bit pointers.  No signed overflow, no shift
 * of a negative value, no conversion of an out-of-range value to a signed type; every load and store that may be
 * unaligned goes through memcpy; a model reads exactly the texels and the struct bytes the real code reads, in the
 * same order relative to the store of each pixel (all texels of a pixel are loaded, then that pixel is stored).
 * Every function here was compared against the real arm64 code bytes run natively.
 */
#ifndef SAMPLER_IMAGE_MODELS_H
#define SAMPLER_IMAGE_MODELS_H
#include <stdint.h>
#include <string.h>

/* ---- loads and stores -------------------------------------------------------------------------------------------- */
static inline uint32_t im_ld32(const void* p, uint64_t off) { uint32_t v; memcpy(&v, (const unsigned char*)p + off, 4); return v; }
static inline uint64_t im_ld64(const void* p, uint64_t off) { uint64_t v; memcpy(&v, (const unsigned char*)p + off, 8); return v; }
static inline const void* im_texture(const void* sd) { return (const void*)(uintptr_t)im_ld64(sd, 0); }   /* ldr x, [x0] */
static inline uint32_t im_texel(uint64_t addr) { uint32_t v; memcpy(&v, (const void*)(uintptr_t)addr, 4); return v; }
static inline void im_store(uint32_t* out, uint32_t px) { memcpy(out, &px, 4); }                          /* str w, [x2], #4 */

/* ---- integer helpers (all fully defined C) ----------------------------------------------------------------------- */
/* the same 32 bits as a signed number (w registers compared with the signed conditions lt / gt) */
static inline int32_t im_i32(uint32_t x) { int32_t r; memcpy(&r, &x, 4); return r; }
/* the low 16 bits of x as a signed number: sbfx #16, #16 of a coordinate is im_sx16(c >> 16) = floor(c / 65536) */
static inline int64_t im_sx16(uint32_t x) { return (int64_t)((x & 0xffffu) ^ 0x8000u) - 0x8000; }
/* sbfx x, x, #16, #16 ; madd x, rowbytes, x, base        row address for a SIGNED 16-bit row index */
static inline uint64_t im_row_s(uint64_t base, uint64_t rowbytes, uint32_t c) { return rowbytes * (uint64_t)im_sx16(c >> 16) + base; }
/* lsr w, w, #16 ; madd x, rowbytes, x, base              row address for an UNSIGNED 16-bit row index (clamped upper row) */
static inline uint64_t im_row_u(uint64_t base, uint64_t rowbytes, uint32_t c) { return rowbytes * (uint64_t)(c >> 16) + base; }
/* sbfx x, x, #14, #18 ; and x, x, #~3                    byte offset of a SIGNED 16-bit column: 4 * floor(c / 65536) */
static inline uint64_t im_col_s(uint32_t c) { return (uint64_t)(im_sx16(c >> 16) * 4); }
/* lsr w, w, #14 ; and x, x, #0x3fffc                     byte offset of an UNSIGNED 16-bit column: 4 * (c >> 16) */
static inline uint64_t im_col_u(uint32_t c) { return (uint64_t)(c >> 16) * 4; }

/* nearest clamp:  bic w, c, c, asr #31 ; cmp w, max ; csel w, w, max, lt        min(max(c, 0), max), signed.
 * If max is negative the result is max (negative): the code then indexes before the texture. */
static inline uint32_t im_clamp_nearest(uint32_t c, uint32_t max) {
    int32_t x = im_i32(c);
    if (x < 0) x = 0;
    if (!(x < im_i32(max))) x = im_i32(max);
    return (uint32_t)x;
}
/* bilinear clamp, lower sample (column / row 0 and both weights come from it):
 *   cmp c, #0x8000 ; csel c, 0x8000, gt ; sub #0x8000 ; cmp w, max ; csel w, w, max, lt
 *   = min(max(c, 0x8000) - 0x8000, max), signed */
static inline uint32_t im_clamp_lo(uint32_t c, uint32_t max) {
    int32_t x = im_i32(c);
    if (!(x > 0x8000)) x = 0x8000;
    x -= 0x8000;                                           /* x >= 0x8000 here: no overflow */
    if (!(x < im_i32(max))) x = im_i32(max);
    return (uint32_t)x;
}
/* bilinear clamp, upper sample (column / row 1):
 *   sub lim, max, #0x8000 (wraps) ; cmp c, lim ; csel lt ; cmn w, #0x8000 ; csel w, w, -0x8000, gt ; add w, w, #0x8000
 *   = max(min(c, max - 0x8000), -0x8000) + 0x8000.   The result is used as an UNSIGNED number (lsr), 0 .. 0x80007fff. */
static inline uint32_t im_clamp_hi(uint32_t c, uint32_t max) {
    const int32_t lim = im_i32(max - 0x8000u);
    int32_t x = im_i32(c);
    if (!(x < lim)) x = lim;
    if (!(x > -0x8000)) x = -0x8000;
    return (uint32_t)x + 0x8000u;
}
/* lsr w, c, #1 ; and w, w, #0x7f80        bits 15..8 of the coordinate as a Q15 weight 0 .. 0x7f80 (= W * 128, W 0..255) */
static inline uint32_t im_weight(uint32_t c) { return (c >> 1) & 0x7f80u; }

/* ---- the bilinear kernel ----------------------------------------------------------------------------------------- */
/* value of a 16-bit lane as a signed number */
static inline int32_t im_s16(uint32_t x) { return (int32_t)((x & 0xffffu) ^ 0x8000u) - 0x8000; }
/* SQRDMULH on one 16-bit lane: sat16((2*a*b + 0x8000) >> 16), a and b signed 16-bit values.
 * Saturation happens only for a == b == -32768; in these samplers b is a weight 0 .. 0x7f80, so it never does. */
static inline int32_t im_sqrdmulh16(int32_t a, int32_t b) {
    if (a == -32768 && b == -32768) return 32767;
    const int32_t p = 2 * a * b + 0x8000;                              /* |2ab| <= 2^31 - 2^17: fits */
    return (int32_t)((((uint32_t)p) ^ 0x80000000u) >> 16) - 0x8000;    /* floor(p / 65536) */
}
/* The literal lane arithmetic of the arm64 code.  p00, p01 = row 0 at column 0, 1; p10, p11 = row 1; wx, wy = im_weight().
 *   usubl.8h  d  = (row 1 bytes) - (row 0 bytes)          8 lanes: the two pixels of the row pair
 *   sqrdmulh  d  = sqrdmulh(d, wy)
 *   uaddw.8h  h  = d + (row 0 bytes)                      16-bit wrap; lanes 0..3 = left column, 4..7 = right column
 *   ext #8 ; sub.4h      e = h[right] - h[left]           16-bit wrap
 *   sqrdmulh.4h          e = sqrdmulh(e, wx)
 *   add.4h ; uzp1.8b     out byte = low byte of (h[left] + e)
 * For byte inputs every intermediate stays in 0..255 (the rounded product lies between 0 and the difference), so the
 * wraps and the low-byte truncation never change a value; they are written out anyway. */
static inline uint32_t im_bilerp_lanes(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t wx, uint32_t wy) {
    uint32_t px = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const uint32_t a00 = (p00 >> sh) & 0xff, a01 = (p01 >> sh) & 0xff, a10 = (p10 >> sh) & 0xff, a11 = (p11 >> sh) & 0xff;
        const uint32_t l = (a00 + (uint32_t)im_sqrdmulh16(im_s16(a10 - a00), im_s16(wy))) & 0xffffu;
        const uint32_t r = (a01 + (uint32_t)im_sqrdmulh16(im_s16(a11 - a01), im_s16(wy))) & 0xffffu;
        const uint32_t o = (l + (uint32_t)im_sqrdmulh16(im_s16(r - l), im_s16(wx))) & 0xffu;
        px |= o << sh;
    }
    return px;
}
/* The same function in closed form, four channels at once in a 64-bit word.  With W = weight >> 7 (0..255) and bytes
 * a, b:  a + sqrdmulh(b - a, W << 7) = a + floor(((b - a) * W + 128) / 256) = (a * (256 - W) + b * W + 128) >> 8,
 * which has no negative intermediate and at most 65408 per 16-bit lane.  Checked against im_bilerp_lanes and against
 * the real code for every (a, b, W) by the check program; the *_swar models below use it. */
static inline uint64_t im_spread(uint32_t p) { return ((uint64_t)p | ((uint64_t)p << 24)) & 0x00ff00ff00ff00ffull; }
static inline uint64_t im_lerp4(uint64_t a, uint64_t b, uint32_t W) {
    return ((a * (256u - W) + b * W + 0x0080008000800080ull) >> 8) & 0x00ff00ff00ff00ffull;
}
static inline uint32_t im_bilerp_swar(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t wx, uint32_t wy) {
    const uint32_t Wx = wx >> 7, Wy = wy >> 7;
    const uint64_t l = im_lerp4(im_spread(p00), im_spread(p10), Wy);
    const uint64_t r = im_lerp4(im_spread(p01), im_spread(p11), Wy);
    const uint64_t o = im_lerp4(l, r, Wx);
    return (uint32_t)o | (uint32_t)(o >> 24);
}

/* ==================================================================================================================
 * file 10   image_sampler<ARGB8_Host, unsigned, false, false, false, false>     27.2 0x1c38bfdac, 15 instructions
 * nearest, one row, no clamp.
 *   row = floor(v / 65536) (signed 16 bits, from the two bytes at sd+0x3e only), fixed for the span
 *   per pixel:  out = texel(row, floor(u / 65536)) ;  u += du
 * Reads: sd +0x00 (8), +0x34 u, +0x38 du, +0x3e int16 (top half of v);  Texture +0x00 base, +0x10 rowbytes.
 */
static inline void model_image_sampler_argb8_ffff(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;                                                    /* cbz w1 */
    uint16_t vh; memcpy(&vh, (const unsigned char*)sd + 0x3e, 2);          /* ldrsh x10, [x0, #0x3e] */
    uint32_t u = im_ld32(sd, 0x34); const uint32_t du = im_ld32(sd, 0x38); /* ldp w9, w8, [x0, #0x34] */
    const void* T = im_texture(sd);
    const uint64_t rowbytes = im_ld64(T, 0x10), base = im_ld64(T, 0);
    const uint64_t row = rowbytes * (uint64_t)im_sx16(vh) + base;          /* madd x10, x12, x10, x11 */
    do {
        const uint32_t px = im_texel(row + im_col_s(u));                   /* sbfx #14,#18 ; and ~3 ; ldr w11, [x10, x11] */
        u += du;
        im_store(out++, px);
    } while (--n);
}

/* file 11   image_sampler<ARGB8_Host, unsigned, true, false, false, false>      27.2 0x1c38bfde8, 17 instructions
 * nearest, stepping in u and v, no clamp.
 *   per pixel:  out = texel(floor(v / 65536), floor(u / 65536)) ;  u += du ; v += dv
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v, +0x40 dv;  Texture +0x00 base, +0x10 rowbytes.
 */
static inline void model_image_sampler_argb8_tfff(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;
    const void* T = im_texture(sd);
    const uint64_t base = im_ld64(T, 0), rowbytes = im_ld64(T, 0x10);
    uint32_t v = im_ld32(sd, 0x3c); const uint32_t dv = im_ld32(sd, 0x40); /* ldp w11, w10, [x0, #0x3c] */
    uint32_t u = im_ld32(sd, 0x34); const uint32_t du = im_ld32(sd, 0x38); /* ldp w13, w12, [x0, #0x34] */
    do {
        const uint32_t px = im_texel(im_row_s(base, rowbytes, v) + im_col_s(u));
        u += du; v += dv;
        im_store(out++, px);
    } while (--n);
}

/* file 12   image_sampler<ARGB8_Host, unsigned, false, true, false, false>      27.2 0x1c38bfe2c, 23 instructions
 * nearest, one row, clamp.
 *   row = floor(min(max(v, 0), max_v) / 65536), fixed for the span
 *   per pixel:  out = texel(row, floor(min(max(u, 0), max_u) / 65536)) ;  u += du       (u itself is not clamped)
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v;  Texture +0x00 base, +0x10 rowbytes, +0x20 max_u, +0x24 max_v.
 */
static inline void model_image_sampler_argb8_ftff(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;
    const void* T = im_texture(sd);
    const uint32_t du = im_ld32(sd, 0x38), v = im_ld32(sd, 0x3c);          /* ldp w8, w12, [x0, #0x38] */
    uint32_t u = im_ld32(sd, 0x34);
    const uint32_t max_u = im_ld32(T, 0x20), max_v = im_ld32(T, 0x24);     /* ldp w10, w13, [x11, #0x20] */
    const uint64_t rowbytes = im_ld64(T, 0x10), base = im_ld64(T, 0);
    const uint64_t row = im_row_s(base, rowbytes, im_clamp_nearest(v, max_v));
    do {
        const uint32_t px = im_texel(row + im_col_s(im_clamp_nearest(u, max_u)));
        u += du;
        im_store(out++, px);
    } while (--n);
}

/* file 13   image_sampler<ARGB8_Host, unsigned, true, true, false, false>       27.2 0x1c38bfe88, 24 instructions
 * nearest, stepping in u and v, clamp.
 *   per pixel:  out = texel(floor(min(max(v, 0), max_v) / 65536), floor(min(max(u, 0), max_u) / 65536)) ; u += du ; v += dv
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v, +0x40 dv;  Texture +0x00, +0x10, +0x20 max_u, +0x24 max_v.
 */
static inline void model_image_sampler_argb8_ttff(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;
    const void* T = im_texture(sd);
    const uint64_t base = im_ld64(T, 0), rowbytes = im_ld64(T, 0x10);
    const uint32_t max_u = im_ld32(T, 0x20), max_v = im_ld32(T, 0x24);     /* ldp w10, w11, [x11, #0x20] */
    uint32_t v = im_ld32(sd, 0x3c); const uint32_t dv = im_ld32(sd, 0x40); /* ldp w13, w12, [x0, #0x3c] */
    uint32_t u = im_ld32(sd, 0x34); const uint32_t du = im_ld32(sd, 0x38); /* ldp w15, w14, [x0, #0x34] */
    do {
        const uint32_t uc = im_clamp_nearest(u, max_u), vc = im_clamp_nearest(v, max_v);
        const uint32_t px = im_texel(im_row_s(base, rowbytes, vc) + im_col_s(uc));
        u += du; v += dv;
        im_store(out++, px);
    } while (--n);
}

/* ==================================================================================================================
 * The four bilinear samplers share one shape; KERNEL is im_bilerp_lanes (reference) or im_bilerp_swar (closed form).
 * Load order per pixel as in the code: (row0, col0), (row0, col1), (row1, col0), (row1, col1), then the store.
 *
 * file 15   image_sampler<ARGB8_Host, unsigned, false, false, false, true>      27.2 0x1c38c0134, 43 instructions
 * bilinear, one row pair, no clamp.
 *   row0 = floor((v - 0x8000) / 65536), row1 = floor((v + 0x8000) / 65536)   (each a signed 16-bit number, 32-bit wrap)
 *   wy = bits 15..8 of (v - 0x8000);  u' = u - 0x8000
 *   per pixel:  col0 = floor(u' / 65536), col1 = floor((u' + 0x10000) / 65536), wx = bits 15..8 of u'
 *               out = lerp(lerp(t(row0,col0), t(row1,col0), wy), lerp(t(row0,col1), t(row1,col1), wy), wx) ;  u' += du
 *   All four texels are always loaded, also when a weight is 0.
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v;  Texture +0x00 base, +0x10 rowbytes.
 */
#define IM_DEFINE_FFFT(NAME, KERNEL)                                                                                   \
static inline void NAME(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {                                    \
    (void)arg3;                                                                                                        \
    if (n == 0) return;                                                                                                \
    const uint32_t du = im_ld32(sd, 0x38), v = im_ld32(sd, 0x3c);          /* ldp w8, w9, [x0, #0x38] */               \
    uint32_t u = im_ld32(sd, 0x34);                                                                                    \
    const void* T = im_texture(sd);                                                                                    \
    const uint64_t rowbytes = im_ld64(T, 0x10), base = im_ld64(T, 0);                                                  \
    const uint64_t row0 = im_row_s(base, rowbytes, v - 0x8000u);           /* sub w14, w9, #0x8000 ; sbfx ; madd */    \
    const uint64_t row1 = im_row_s(base, rowbytes, v + 0x8000u);           /* add w13, w9, #0x8000 ; sbfx ; madd */    \
    const uint32_t wy = im_weight(v - 0x8000u);                                                                        \
    u -= 0x8000u;                                                          /* sub w11, w11, #0x8000 */                 \
    do {                                                                                                               \
        const uint64_t c0 = im_col_s(u), c1 = im_col_s(u + 0x10000u);                                                  \
        const uint32_t p00 = im_texel(row0 + c0), p01 = im_texel(row0 + c1);                                           \
        const uint32_t p10 = im_texel(row1 + c0), p11 = im_texel(row1 + c1);                                           \
        const uint32_t px = KERNEL(p00, p01, p10, p11, im_weight(u), wy);                                              \
        im_store(out++, px);                                                                                           \
        u += du;                                                                                                       \
    } while (--n);                                                                                                     \
}
IM_DEFINE_FFFT(model_image_sampler_argb8_ffft, im_bilerp_lanes)
IM_DEFINE_FFFT(model_image_sampler_argb8_ffft_swar, im_bilerp_swar)

/* file 16   image_sampler<ARGB8_Host, unsigned, true, false, false, true>       27.2 0x1c38c01e0, 44 instructions
 * bilinear, stepping in u and v, no clamp.
 *   u' = u - 0x8000, v' = v - 0x8000
 *   per pixel:  row0 = floor(v' / 65536), row1 = floor((v' + 0x10000) / 65536), wy = bits 15..8 of v'
 *               col0 = floor(u' / 65536), col1 = floor((u' + 0x10000) / 65536), wx = bits 15..8 of u'
 *               out = the same two-stage lerp ;  u' += du ; v' += dv
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v, +0x40 dv;  Texture +0x00 base, +0x10 rowbytes.
 */
#define IM_DEFINE_TFFT(NAME, KERNEL)                                                                                   \
static inline void NAME(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {                                    \
    (void)arg3;                                                                                                        \
    if (n == 0) return;                                                                                                \
    const void* T = im_texture(sd);                                                                                    \
    const uint64_t base = im_ld64(T, 0), rowbytes = im_ld64(T, 0x10);                                                  \
    uint32_t v = im_ld32(sd, 0x3c); const uint32_t dv = im_ld32(sd, 0x40); /* ldp w13, w10, [x0, #0x3c] */             \
    uint32_t u = im_ld32(sd, 0x34); const uint32_t du = im_ld32(sd, 0x38); /* ldp w12, w11, [x0, #0x34] */             \
    u -= 0x8000u; v -= 0x8000u;                                                                                        \
    do {                                                                                                               \
        const uint64_t row0 = im_row_s(base, rowbytes, v), row1 = im_row_s(base, rowbytes, v + 0x10000u);              \
        const uint64_t c0 = im_col_s(u), c1 = im_col_s(u + 0x10000u);                                                  \
        const uint32_t p00 = im_texel(row0 + c0), p01 = im_texel(row0 + c1);                                           \
        const uint32_t p10 = im_texel(row1 + c0), p11 = im_texel(row1 + c1);                                           \
        const uint32_t px = KERNEL(p00, p01, p10, p11, im_weight(u), im_weight(v));                                    \
        im_store(out++, px);                                                                                           \
        u += du; v += dv;                                                                                              \
    } while (--n);                                                                                                     \
}
IM_DEFINE_TFFT(model_image_sampler_argb8_tfft, im_bilerp_lanes)
IM_DEFINE_TFFT(model_image_sampler_argb8_tfft_swar, im_bilerp_swar)

/* file 17   image_sampler<ARGB8_Host, unsigned, false, true, false, true>       27.2 0x1c38c0290, 64 instructions
 * bilinear, one row pair, clamp.  For a coordinate c and its limit m (max_u or max_v):
 *   lo(c) = min(max(c, 0x8000) - 0x8000, m)                 lower sample: index floor(lo / 65536) SIGNED, weight bits 15..8 of lo
 *   hi(c) = max(min(c, m - 0x8000), -0x8000) + 0x8000       upper sample: index hi >> 16 UNSIGNED (0..65535)
 *   row0 / row1 / wy from lo(v) / hi(v) / lo(v), fixed for the span
 *   per pixel:  col0 / col1 / wx from lo(u) / hi(u) / lo(u) ;  out = the same two-stage lerp ;  u += du  (u is not clamped)
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v;  Texture +0x00 base, +0x10 rowbytes, +0x20 max_u, +0x24 max_v.
 */
#define IM_DEFINE_FTFT(NAME, KERNEL)                                                                                   \
static inline void NAME(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {                                    \
    (void)arg3;                                                                                                        \
    if (n == 0) return;                                                                                                \
    const void* T = im_texture(sd);                                                                                    \
    const uint32_t du = im_ld32(sd, 0x38), v = im_ld32(sd, 0x3c);          /* ldp w8, w14, [x0, #0x38] */              \
    uint32_t u = im_ld32(sd, 0x34);                                                                                    \
    const uint32_t max_u = im_ld32(T, 0x20), max_v = im_ld32(T, 0x24);     /* ldp w10, w15, [x11, #0x20] */            \
    const uint64_t rowbytes = im_ld64(T, 0x10), base = im_ld64(T, 0);                                                  \
    const uint32_t vlo = im_clamp_lo(v, max_v), vhi = im_clamp_hi(v, max_v);                                           \
    const uint64_t row0 = im_row_s(base, rowbytes, vlo);                   /* sbfx x14, x3, #16, #16 ; madd */         \
    const uint64_t row1 = im_row_u(base, rowbytes, vhi);                   /* lsr w15, w0, #16 ; madd */               \
    const uint32_t wy = im_weight(vlo);                                                                                \
    do {                                                                                                               \
        const uint32_t ulo = im_clamp_lo(u, max_u), uhi = im_clamp_hi(u, max_u);                                       \
        const uint64_t c0 = im_col_s(ulo), c1 = im_col_u(uhi);                                                         \
        const uint32_t p00 = im_texel(row0 + c0), p01 = im_texel(row0 + c1);                                           \
        const uint32_t p10 = im_texel(row1 + c0), p11 = im_texel(row1 + c1);                                           \
        const uint32_t px = KERNEL(p00, p01, p10, p11, im_weight(ulo), wy);                                            \
        u += du;                                                                                                       \
        im_store(out++, px);                                                                                           \
    } while (--n);                                                                                                     \
}
IM_DEFINE_FTFT(model_image_sampler_argb8_ftft, im_bilerp_lanes)
IM_DEFINE_FTFT(model_image_sampler_argb8_ftft_swar, im_bilerp_swar)

/* file 18   image_sampler<ARGB8_Host, unsigned, true, true, false, true>        27.2 0x1c38c0390, 69 instructions
 * bilinear, stepping in u and v, clamp.  lo() and hi() as for file 17, for u and for v on every pixel:
 *   per pixel:  row0 / row1 / wy from lo(v) / hi(v) / lo(v) ;  col0 / col1 / wx from lo(u) / hi(u) / lo(u)
 *               out = the same two-stage lerp ;  u += du ; v += dv
 * Reads: sd +0x00, +0x34 u, +0x38 du, +0x3c v, +0x40 dv;  Texture +0x00, +0x10, +0x20 max_u, +0x24 max_v.
 * (The real function saves x19..x22 in 32 bytes of stack; the others use no stack.)
 */
#define IM_DEFINE_TTFT(NAME, KERNEL)                                                                                   \
static inline void NAME(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {                                    \
    (void)arg3;                                                                                                        \
    if (n == 0) return;                                                                                                \
    const void* T = im_texture(sd);                                                                                    \
    const uint64_t base = im_ld64(T, 0), rowbytes = im_ld64(T, 0x10);                                                  \
    const uint32_t max_u = im_ld32(T, 0x20), max_v = im_ld32(T, 0x24);     /* ldp w10, w11, [x11, #0x20] */            \
    uint32_t v = im_ld32(sd, 0x3c); const uint32_t dv = im_ld32(sd, 0x40); /* ldp w13, w12, [x0, #0x3c] */             \
    uint32_t u = im_ld32(sd, 0x34); const uint32_t du = im_ld32(sd, 0x38); /* ldp w15, w14, [x0, #0x34] */             \
    do {                                                                                                               \
        const uint32_t ulo = im_clamp_lo(u, max_u), uhi = im_clamp_hi(u, max_u);                                       \
        const uint32_t vlo = im_clamp_lo(v, max_v), vhi = im_clamp_hi(v, max_v);                                       \
        const uint64_t row0 = im_row_s(base, rowbytes, vlo), row1 = im_row_u(base, rowbytes, vhi);                     \
        const uint64_t c0 = im_col_s(ulo), c1 = im_col_u(uhi);                                                         \
        const uint32_t p00 = im_texel(row0 + c0), p01 = im_texel(row0 + c1);                                           \
        const uint32_t p10 = im_texel(row1 + c0), p11 = im_texel(row1 + c1);                                           \
        const uint32_t px = KERNEL(p00, p01, p10, p11, im_weight(ulo), im_weight(vlo));                                \
        u += du; v += dv;                                                                                              \
        im_store(out++, px);                                                                                           \
    } while (--n);                                                                                                     \
}
IM_DEFINE_TTFT(model_image_sampler_argb8_ttft, im_bilerp_lanes)
IM_DEFINE_TTFT(model_image_sampler_argb8_ttft_swar, im_bilerp_swar)

#endif
