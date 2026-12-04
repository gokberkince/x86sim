/* Exact C models of the two "general" ARGB8 image samplers of the CoreAnimation
 * software renderer (iOS 27.2 build 24B8117 simulator QuartzCore, arm64), written from their
 * disassembly:
 *
 *   model_image_sampler_argb8_tttt   CA::OGL::SW::image_sampler<Format::ARGB8_Host, unsigned, true, true, true, true >
 *                                    27.2 address 0x1c38c04a4, 780 bytes: perspective + coordinate function + clamp,
 *                                    bilinear filter
 *   model_image_sampler_argb8_tttf   CA::OGL::SW::image_sampler<Format::ARGB8_Host, unsigned, true, true, true, false>
 *                                    27.2 address 0x1c38bfee8, 588 bytes: the same coordinates, nearest texel
 *
 * Both have the signature  void f(const SamplerData* sd, unsigned n, unsigned* out, unsigned arg3)  (x0, w1, x2, w3;
 * arg3 is never read) and write n pixels (0xAARRGGBB words, premultiplied) to out.
 *
 * Build rules for bit-exactness (any host):
 *   - compile with  -ffp-contract=off  and WITHOUT -ffast-math / -Ofast: fmaf() stands exactly where the arm64 code
 *     has fmadd / fmla, and nowhere else;
 *   - fmaf() must be a real fused multiply-add (x86-64: -mfma), floorf() a real round-toward-minus-infinity;
 *   - float -> int goes through stt_fcvtzs32 (arm64 FCVTZS saturates and turns NaN into 0; x86 cvttss2si does not);
 *   - the reciprocal square root ESTIMATE of the radial path is the arm64 FRSQRTE instruction: stt_frsqrte32 below is
 *     the Arm pseudocode FPRSqrtEstimate (8 result bits from a table), not 1/sqrtf and not x86 rsqrtss;
 *   - default floating-point environment: round to nearest, denormals NOT flushed to zero (arm64 FPCR = 0, i.e. RMode
 *     nearest, FZ = 0, AH = 0; x86 MXCSR without DAZ / FTZ).
 *
 * The external-call path: coordinate function 2 (conic gradient) calls atan2f through an import stub (bl at +0x10c in
 * the bilinear function, +0xf4 in the nearest one; the stub of the identical 27.0 code resolves to libsystem_m
 * _atan2f).  A libm result cannot be bit-exact by construction, so that single call is isolated in STT_ATAN2F: the
 * model is exact GIVEN the value the call returns, and a native replacement must leave spans with mode == 2 to the
 * original code (model_image_sampler_argb8_calls_out() tells which spans those are).
 *
 * Every function here was compared against the real arm64 code bytes run natively.
 */
#ifndef SAMPLER_TTTT_MODELS_H
#define SAMPLER_TTTT_MODELS_H
#include <math.h>
#include <stdint.h>
#include <string.h>

/* The helpers are forced inline where the compiler allows it, so the per-pixel code is one loop body even at -O1. */
#if defined(__GNUC__) || defined(__clang__)
#define STT_INLINE static inline __attribute__((always_inline))
#else
#define STT_INLINE static inline
#endif

/* The one call that leaves the function (mode byte == 2 only).  Host libm by default: NOT bit-exact against the
 * simulator's libsystem_m, see above.  The check program overrides it to record and compare the arguments. */
#ifndef STT_ATAN2F
#define STT_ATAN2F(y, x) atan2f((y), (x))
#endif

/* Literals the code loads (27.2 cache 0x1c3aa9390 and 0x1c3aa94e0) and builds with mov/movi. */
#define STT_RADIAL_EPS   0x1.4f8b58p-17f   /* 0x3727c5ac  1e-5f            fmaxnm floor of the squared radius        */
#define STT_CONIC_SCALE  (-0x1.45f306p+13f) /* 0xc622f983  -65536/(2 pi)    angle -> 16.16 fraction of a turn         */
#define STT_CONIC_BIAS   32768.0f          /* 0x47000000  movi.2s v1, #0x47, lsl #24                                 */
#define STT_2_M16        0x1p-16f          /* 0x37800000  v14                                                        */
#define STT_FRACT_MAX    0x1.fffffep-1f    /* 0x3f7fffff  v15: largest float below 1                                 */
#define STT_2_P16        65536.0f          /* 0x47800000  v12                                                        */

/* ---- loads: memcpy, the fields are read at whatever alignment the pointers have ---------------------------------- */
STT_INLINE uint32_t stt_ld_u32(const void* p, size_t off) { uint32_t v; memcpy(&v, (const uint8_t*)p + off, 4); return v; }
STT_INLINE uint64_t stt_ld_u64(const void* p, size_t off) { uint64_t v; memcpy(&v, (const uint8_t*)p + off, 8); return v; }
STT_INLINE float    stt_ld_f32(const void* p, size_t off) { float v;    memcpy(&v, (const uint8_t*)p + off, 4); return v; }
STT_INLINE const uint8_t* stt_ld_ptr(const void* p, size_t off) { const uint8_t* v; memcpy(&v, (const uint8_t*)p + off, sizeof v); return v; }
/* reinterpret 32 bits as signed (two's complement), without an implementation-defined conversion */
STT_INLINE int32_t  stt_s32(uint32_t v) { int32_t r; memcpy(&r, &v, 4); return r; }
/* texel load at a 64-bit address computed with wraparound, exactly like  ldr s0, [x12, x13] */
STT_INLINE uint32_t stt_texel(uint64_t addr) { uint32_t v; memcpy(&v, (const void*)(uintptr_t)addr, 4); return v; }

/* arm64 FCVTZS Wd, Sn (and each lane of fcvtzs.2s): toward zero, NaN -> 0, saturating to [INT32_MIN, INT32_MAX] */
STT_INLINE int32_t stt_fcvtzs32(float f) {
    if (f >= -2147483648.0f && f < 2147483648.0f) return (int32_t)f;   /* in range: the cast is defined              */
    if (f != f) return 0;                                              /* NaN                                         */
    return (f < 0.0f) ? INT32_MIN : INT32_MAX;                         /* saturate                                    */
}

/* arm64 FRSQRTE (single precision), the Arm pseudocode FPRSqrtEstimate / RecipSqrtEstimate with FPCR = 0.
 * stt_rsqrte_tab[a - 128] = RecipSqrtEstimate(a) - 256 for a = 128..511 (the check program recomputes the table from
 * the pseudocode loop and compares the function with the real instruction).  The samplers only ever pass a value
 * >= 1e-5f or +inf; the other cases (NaN, zero, negative, denormal) are here for completeness. */
static const uint8_t stt_rsqrte_tab[384] = {
    255, 253, 251, 249, 247, 245, 243, 242, 240, 238, 236, 234, 233, 231, 229, 228, 226, 224, 223, 221, 219, 218, 216, 215,
    213, 212, 210, 209, 207, 206, 204, 203, 201, 200, 198, 197, 196, 194, 193, 192, 190, 189, 188, 186, 185, 184, 183, 181,
    180, 179, 178, 176, 175, 174, 173, 172, 170, 169, 168, 167, 166, 165, 164, 163, 162, 160, 159, 158, 157, 156, 155, 154,
    153, 152, 151, 150, 149, 148, 147, 146, 145, 144, 143, 142, 141, 140, 140, 139, 138, 137, 136, 135, 134, 133, 132, 131,
    131, 130, 129, 128, 127, 126, 126, 125, 124, 123, 122, 121, 121, 120, 119, 118, 118, 117, 116, 115, 114, 114, 113, 112,
    111, 111, 110, 109, 109, 108, 107, 106, 105, 105, 104, 104, 103, 103, 101, 101, 100, 100,  99,  99,  97,  97,  96,  96,
     95,  95,  93,  93,  92,  92,  91,  91,  90,  90,  88,  88,  87,  87,  86,  86,  85,  85,  84,  84,  82,  82,  81,  81,
     80,  80,  79,  79,  78,  78,  77,  77,  76,  76,  75,  75,  74,  74,  72,  72,  71,  71,  70,  70,  69,  69,  68,  68,
     67,  67,  66,  66,  65,  65,  64,  64,  63,  63,  62,  62,  61,  61,  60,  60,  60,  60,  59,  59,  58,  58,  57,  57,
     56,  56,  55,  55,  54,  54,  53,  53,  52,  52,  51,  51,  51,  51,  50,  50,  49,  49,  48,  48,  47,  47,  46,  46,
     46,  46,  45,  45,  44,  44,  43,  43,  42,  42,  42,  42,  41,  41,  40,  40,  39,  39,  38,  38,  38,  38,  37,  37,
     36,  36,  35,  35,  35,  35,  34,  34,  33,  33,  33,  33,  32,  32,  31,  31,  30,  30,  30,  30,  29,  29,  28,  28,
     28,  28,  27,  27,  26,  26,  26,  26,  25,  25,  24,  24,  24,  24,  23,  23,  22,  22,  22,  22,  21,  21,  20,  20,
     20,  20,  19,  19,  19,  19,  18,  18,  17,  17,  17,  17,  16,  16,  16,  16,  15,  15,  14,  14,  14,  14,  13,  13,
     13,  13,  12,  12,  11,  11,  11,  11,  10,  10,  10,  10,   9,   9,   9,   9,   8,   8,   8,   8,   7,   7,   6,   6,
      6,   6,   5,   5,   5,   5,   4,   4,   4,   4,   3,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   0,   0,
};
STT_INLINE float stt_frsqrte32(float f) {
    uint32_t b, r; memcpy(&b, &f, 4);
    const uint32_t sign = b >> 31, mant = b & 0x7fffffu;
    int32_t exp = (int32_t)((b >> 23) & 0xff);
    if (exp == 0xff && mant) r = b | 0x00400000u;                      /* NaN: the operand, quieted                   */
    else if (exp == 0 && mant == 0) r = (sign << 31) | 0x7f800000u;    /* +-0 -> +-inf                                */
    else if (sign) r = 0x7fc00000u;                                    /* negative: default NaN                       */
    else if (exp == 0xff) r = 0;                                       /* +inf -> +0                                  */
    else {
        uint64_t fraction = (uint64_t)mant << 29;                      /* 52-bit fraction                             */
        if (exp == 0) {                                                /* denormal: normalize                         */
            while (!(fraction & (1ull << 51))) { fraction = (fraction << 1) & 0xfffffffffffffull; exp--; }
            fraction = (fraction << 1) & 0xfffffffffffffull;
        }
        const uint32_t scaled = ((uint32_t)exp & 1u) ? (0x80u | (uint32_t)(fraction >> 45))    /* '01' : fraction<51:45> */
                                                     : (0x100u | (uint32_t)(fraction >> 44));  /* '1'  : fraction<51:44> */
        const uint32_t result_exp = (uint32_t)((380 - exp) / 2);
        r = ((result_exp & 0xffu) << 23) | ((uint32_t)stt_rsqrte_tab[scaled - 128] << 15);
    }
    float o; memcpy(&o, &r, 4); return o;
}

/* sbfx Xd, Xn, #16, #16 : bits 16..31 of a 32-bit value as a signed 16-bit number (the texel row / column index) */
STT_INLINE int64_t stt_idx_s16(uint32_t fixed) {
    const uint32_t h = fixed >> 16;
    return (int64_t)h - (int64_t)((h & 0x8000u) << 1);
}

/* ------------------------------------------------------------------------------------------------------------------
 * The coordinate part, identical instruction for instruction in both functions (bilinear +0xb0..+0x1f8, nearest
 * +0xa0..+0x1cc).  Result: the 16.16 fixed-point texture coordinate (x, y) of one pixel BEFORE the clamp to the texture.
 *
 *   iw = 1 / w                                  fdiv            (w = P[3] at the pixel, stepped by dPdx[3])
 *   x  = fcvtzs(iw * (float)u)                  scvtf, fmul, fcvtzs     (u, v: 16.16 fixed point, signed)
 *   y  = fcvtzs(iw * (float)v)
 *   then by the mode byte (sd+0x30, CA::OGL::CoordFunction):
 *     1  radial   gx = T.kx * (float)x ; gy = T.ky * (float)y ; r2 = fma(gy, gy, gx*gx)
 *                 d  = r2 * frsqrte(max(r2, 1e-5))            (an ESTIMATE of sqrt(r2), 8 significant bits)
 *                 x  = fcvtzs(d * (float)T.width) ; y = fcvtzs(0.5 * (float)T.height)
 *     2  conic    d  = fma(atan2f(gy, gx), -65536/(2 pi), 32768)        EXTERNAL CALL, then as mode 1
 *     3  repeat   t  = (float)x * (2^-16 * T.kx) ; fr = min(t - floor(t), 0.99999994)
 *                 x  = fcvtzs(fma(sd.r0x, fr, sd.r1x) * (65536 * (float)T.width))     (same for y)
 *     5  clamp    c  = (float)x ; lo = sd.r0x * (float)T.max_x ; hi = sd.r1x * (float)T.max_x
 *                 if (c > hi) c = hi ; if (lo > c) c = lo ; x = fcvtzs(c)             (same for y)
 *     0, 4, 6..255: nothing more
 * Fields read here, PER PIXEL like the arm64 code (which reloads them in the loop):
 *   T+0x18 u32 width, T+0x1c u32 height (modes 1, 2, 3) ; T+0x20 i32 max_x, T+0x24 i32 max_y (mode 5)
 *   T+0x28 f32 kx, T+0x2c f32 ky (modes 1, 2, 3)        ; sd+0x54 f32 r0x, +0x58 r0y, +0x5c r1x, +0x60 r1y (modes 3, 5)
 * NaN handling: a NaN never reaches memory; every NaN ends in fcvtzs (-> 0) or in a compare (-> false), so NaN payloads
 * and signs (which differ between arm64 and x86) cannot change a pixel.  fmaxnm / fminnm get a quiet NaN at most (their
 * NaN operand is the result of an arithmetic instruction) and then return the other operand: the selects below.
 */
STT_INLINE void stt_coord(const uint8_t* sd, const uint8_t* T, uint32_t mode, float w, int32_t u, int32_t v,
                             int32_t* px, int32_t* py) {
    const float iw = 1.0f / w;                                         /* fdiv s0, s10, s9                            */
    const float fu = iw * (float)u;                                    /* scvtf s1, w21 ; fmul s1, s0, s1             */
    const float fv = iw * (float)v;                                    /* scvtf s2, w28 ; fmul s2, s0, s2             */
    int32_t x = stt_fcvtzs32(fu), y = stt_fcvtzs32(fv);                /* fcvtzs.2s v0 (= fcvtzs w9, s1 / w8, s2)     */
    if (mode == 1 || mode == 2) {
        const float kx = stt_ld_f32(T, 0x28), ky = stt_ld_f32(T, 0x2c);   /* ldp s1, s2, [x25, #0x28]                 */
        const float gx = kx * (float)x;                                /* scvtf s0, w9 ; fmul                         */
        const float gy = ky * (float)y;                                /* scvtf .., w8 ; fmul                         */
        float d;
        if (mode == 1) {
            const float r2 = fmaf(gy, gy, gx * gx);                    /* fmul s0, s0, s0 ; fmadd s0, s1, s1, s0      */
            const float m = (r2 > STT_RADIAL_EPS) ? r2 : STT_RADIAL_EPS;   /* fmaxnm s1, s0, s11 (NaN -> 1e-5)        */
            d = r2 * stt_frsqrte32(m);                                 /* frsqrte.2s v1, v1 ; fmul s0, s0, s1         */
        } else {
            const float a = STT_ATAN2F(gy, gx);                        /* bl stub (s0 = gy, s1 = gx): EXTERNAL        */
            d = fmaf(a, STT_CONIC_SCALE, STT_CONIC_BIAS);              /* fmadd s0, s0, s13, s1                       */
        }
        const float sx = (float)stt_ld_u32(T, 0x18), sy = (float)stt_ld_u32(T, 0x1c);   /* ldr d1, [x25, #0x18] ; ucvtf.2s */
        x = stt_fcvtzs32(d * sx);                                      /* v2 = { d, 0.5 } ; fmul.2s v0, v2, v1        */
        y = stt_fcvtzs32(0.5f * sy);                                   /* fcvtzs.2s                                   */
    } else if (mode == 3) {
        const float kx = STT_2_M16 * stt_ld_f32(T, 0x28), ky = STT_2_M16 * stt_ld_f32(T, 0x2c);   /* fmul.2s v1, v14, v1 */
        const float tx = (float)x * kx, ty = (float)y * ky;            /* scvtf.2s v0 ; fmul.2s v0, v0, v1            */
        float frx = tx - floorf(tx), fry = ty - floorf(ty);            /* frintm.2s ; fsub.2s                         */
        frx = (frx < STT_FRACT_MAX) ? frx : STT_FRACT_MAX;             /* fminnm.2s v0, v0, v15 (NaN -> 0.99999994)   */
        fry = (fry < STT_FRACT_MAX) ? fry : STT_FRACT_MAX;
        const float ax = fmaf(stt_ld_f32(sd, 0x54), frx, stt_ld_f32(sd, 0x5c));   /* fmla.2s v2, v1, v0               */
        const float ay = fmaf(stt_ld_f32(sd, 0x58), fry, stt_ld_f32(sd, 0x60));
        const float sx = STT_2_P16 * (float)stt_ld_u32(T, 0x18);       /* ucvtf.2s ; fmul.2s v0, v12, v0              */
        const float sy = STT_2_P16 * (float)stt_ld_u32(T, 0x1c);
        x = stt_fcvtzs32(ax * sx);                                     /* fmul.2s v0, v2, v0 ; fcvtzs.2s              */
        y = stt_fcvtzs32(ay * sy);
    } else if (mode == 5) {
        float cx = (float)x, cy = (float)y;                            /* scvtf.2s v0, v0                             */
        const float mx = (float)stt_s32(stt_ld_u32(T, 0x20)), my = (float)stt_s32(stt_ld_u32(T, 0x24));   /* ldr d2 ; scvtf.2s */
        const float lox = stt_ld_f32(sd, 0x54) * mx, loy = stt_ld_f32(sd, 0x58) * my;   /* fmul.2s v1, v1, v2         */
        const float hix = stt_ld_f32(sd, 0x5c) * mx, hiy = stt_ld_f32(sd, 0x60) * my;   /* fmul.2s v2, v3, v2         */
        if (cx > hix) cx = hix;                                        /* fcmgt.2s v3, v0, v2 ; bit.8b v0, v2, v3     */
        if (cy > hiy) cy = hiy;
        if (lox > cx) cx = lox;                                        /* fcmgt.2s v2, v1, v0 ; bit.8b v0, v1, v2     */
        if (loy > cy) cy = loy;
        x = stt_fcvtzs32(cx);                                          /* fcvtzs.2s                                   */
        y = stt_fcvtzs32(cy);
    }
    *px = x; *py = y;
}

/* 1 if a span with this SamplerData takes the external-call path (atan2f): leave it to the original code. */
static inline int model_image_sampler_argb8_calls_out(const void* sd) { return ((const uint8_t*)sd)[0x30] == 2; }

/* ------------------------------------------------------------------------------------------------------------------
 * The bilinear blend of four texels (bilinear function +0x28c..+0x2c0), per 8-bit channel:
 *     usubl.8h  v1, v1, v0        d  = lower texel - upper texel                 (two columns x four channels)
 *     sqrdmulh.8h v1, v1, v2      d  = (2*d*fy + 0x8000) >> 16                   fy = ty << 7, ty = bits 8..15 of y0
 *     uaddw.8h  v0, v1, v0        c  = upper texel + d                           left column in lanes 0..3, right in 4..7
 *     ext ; sub.4h                e  = right - left
 *     sqrdmulh.4h v1, v1, v2      e  = (2*e*fx + 0x8000) >> 16                   fx = tx << 7, tx = bits 8..15 of x0
 *     add.4h ; uzp1.8b            out = low byte of (left + e)
 * Because 2*f = t << 8, each step is exactly  a + floor(((b - a)*t + 128) / 256) = (a*(256 - t) + b*t + 128) >> 8
 * with t = 0..255: a rounded 8-bit lerp whose result always lies between a and b, so no 16-bit lane wraps or saturates
 * and the stored low byte is the value itself.  stt_bilerp is that closed form on four 16-bit lanes of a 64-bit word
 * (the form the models use); stt_bilerp_insn follows the instructions, 16-bit wraparound and saturation included.  The
 * check program compares the two over every (a, b, t) and both against the real code.
 * (Hint for x86, from the instruction definitions, not exercised by the check: sqrdmulh on 16-bit lanes is SSSE3
 * pmulhrsw for every operand pair except (-32768, -32768), which cannot occur here.)
 */
STT_INLINE uint64_t stt_spread(uint32_t p) {                        /* 0xAARRGGBB -> 0x00AA00GG00RR00BB            */
    return ((uint64_t)p | ((uint64_t)p << 24)) & 0x00ff00ff00ff00ffull;
}
STT_INLINE uint64_t stt_lerp4(uint64_t a, uint64_t b, uint64_t t) { /* per lane (a*(256-t) + b*t + 128) >> 8       */
    return ((a * (256u - t) + b * t + 0x0080008000800080ull) >> 8) & 0x00ff00ff00ff00ffull;   /* lane <= 65408: no carry */
}
STT_INLINE uint32_t stt_bilerp(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t tx, uint32_t ty) {
    const uint64_t l = stt_lerp4(stt_spread(p00), stt_spread(p10), ty);    /* left column, blended down               */
    const uint64_t r = stt_lerp4(stt_spread(p01), stt_spread(p11), ty);    /* right column                            */
    const uint64_t o = stt_lerp4(l, r, tx);
    return (uint32_t)o | (uint32_t)(o >> 24);
}
/* the same, instruction by instruction (reference; not used by the models) */
STT_INLINE int32_t stt_wrap16(int64_t v) {                          /* keep 16 bits, read them as signed           */
    const uint32_t u = (uint32_t)((uint64_t)v & 0xffffu);
    return (int32_t)u - (int32_t)((u & 0x8000u) << 1);
}
STT_INLINE int32_t stt_sqrdmulh16(int32_t a, int32_t b) {           /* a, b in [-32768, 32767]                     */
    const int64_t p = 2 * (int64_t)a * (int64_t)b + 0x8000;            /* |p| < 2^32                                  */
    const int64_t r = (int64_t)((uint64_t)(p + 0x100000000ll) >> 16) - 0x10000;   /* floor(p / 65536)                */
    return r > 32767 ? 32767 : r < -32768 ? -32768 : (int32_t)r;       /* saturates only for a = b = -32768           */
}
STT_INLINE uint32_t stt_bilerp_insn(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t tx, uint32_t ty) {
    const int32_t fx = (int32_t)(tx << 7), fy = (int32_t)(ty << 7);    /* (coordinate >> 1) & 0x7f80                  */
    uint32_t out = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const int32_t a = (int32_t)((p00 >> sh) & 0xff), b = (int32_t)((p01 >> sh) & 0xff);
        const int32_t c = (int32_t)((p10 >> sh) & 0xff), d = (int32_t)((p11 >> sh) & 0xff);
        const int32_t l = stt_wrap16((int64_t)stt_sqrdmulh16(c - a, fy) + a);      /* usubl ; sqrdmulh ; uaddw        */
        const int32_t r = stt_wrap16((int64_t)stt_sqrdmulh16(d - b, fy) + b);
        const int32_t e = stt_sqrdmulh16(stt_wrap16((int64_t)r - l), fx);          /* ext ; sub.4h ; sqrdmulh.4h      */
        out |= ((uint32_t)stt_wrap16((int64_t)l + e) & 0xffu) << sh;               /* add.4h ; uzp1.8b                */
    }
    return out;
}

/* ------------------------------------------------------------------------------------------------------------------
 * void CA::OGL::SW::image_sampler<Format::ARGB8_Host, unsigned, true, true, true, true>(sd, n, out, arg3)
 * 27.2 address 0x1c38c04a4, 195 instructions.
 *
 * Per pixel:
 *   (x, y) = stt_coord(...)                                   perspective divide + coordinate function, 16.16
 *   x0 = min(max(x, 0x8000) - 0x8000, max_x)                  left / top texel: coordinate - 0.5, clamped to [0, max]
 *   x1 = max(min(x, max_x - 0x8000), -0x8000) + 0x8000        right / bottom texel: coordinate + 0.5, clamped the same
 *   (y0, y1 the same with max_y)
 *   four texels  row(y0)[x0 >> 16], row(y0)[x1 >> 16], row(y1)[x0 >> 16], row(y1)[x1 >> 16]   (loaded in this order,
 *   all four always, whatever the weights) ; row(i) = base + rowbytes * i
 *   blend with the fractions of x0 and y0 (bits 8..15, see stt_bilerp), store, then  w += dw ; u += du ; v += dv
 *   (u, v with 32-bit wraparound).  Strictly one pixel after the other: pixel i is stored before pixel i+1 loads
 *   anything, so out[] may overlap the texture or the structures and the result is still defined (and modelled).
 * The indices of x0 / y0 are taken as SIGNED 16 bits, those of x1 / y1 as UNSIGNED 16 bits (only matters when max_x or
 * max_y is negative).
 *
 * SamplerData fields read (offset, type, meaning) -- once before the loop unless noted:
 *   +0x00 Texture* T            T+0x00 const uint8_t* base (row 0, column 0)   T+0x10 int64 rowbytes
 *                               T+0x20 int32 max_x, T+0x24 int32 max_y (16.16; largest coordinate that may be used)
 *   +0x10 const float* P        P[3]    (offset 0xc) w at the first pixel
 *   +0x18 const float* dPdx     dPdx[3] (offset 0xc) step of w per pixel
 *   +0x30 uint8 mode            CA::OGL::CoordFunction, see stt_coord
 *   +0x34 int32 u, +0x38 int32 du, +0x3c int32 v, +0x40 int32 dv     16.16 texel coordinates times w, and their steps
 *   per pixel, by mode: the fields listed at stt_coord
 * Nothing is read when n == 0 (cbz w1 comes first).
 */
static inline void model_image_sampler_argb8_tttt(const void* sdv, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;                                                /* cbz w1, ret                                 */
    const uint8_t* sd = (const uint8_t*)sdv;
    const uint8_t* T = stt_ld_ptr(sd, 0x00);                           /* ldr x25, [x0]                               */
    const uint64_t base = stt_ld_u64(T, 0x00);                         /* ldr x26, [x25]                              */
    const uint64_t rowbytes = stt_ld_u64(T, 0x10);                     /* ldr x17, [x25, #0x10]                       */
    const int32_t max_x = stt_s32(stt_ld_u32(T, 0x20)), max_y = stt_s32(stt_ld_u32(T, 0x24));   /* ldp w1, w27       */
    const uint8_t* P = stt_ld_ptr(sd, 0x10);                           /* ldp x9, x8, [x0, #0x10]                     */
    const uint8_t* dP = stt_ld_ptr(sd, 0x18);
    const float dw = stt_ld_f32(dP, 0xc);                              /* ldr s8, [x8, #0xc]                          */
    const uint32_t mode = sd[0x30];                                    /* ldrb w3, [x0, #0x30]                        */
    float w = stt_ld_f32(P, 0xc);                                      /* ldr s9, [x9, #0xc]                          */
    uint32_t v = stt_ld_u32(sd, 0x3c); const uint32_t dv = stt_ld_u32(sd, 0x40);   /* ldp w28, w4, [x0, #0x3c]       */
    uint32_t u = stt_ld_u32(sd, 0x34); const uint32_t du = stt_ld_u32(sd, 0x38);   /* ldp w21, w5, [x0, #0x34]       */
    const int32_t lim_x = stt_s32((uint32_t)max_x - 0x8000u);          /* sub w24, w1, #0x8, lsl #12                  */
    const int32_t lim_y = stt_s32((uint32_t)max_y - 0x8000u);          /* sub w7, w27, #0x8, lsl #12                  */
    do {
        int32_t x, y;
        stt_coord(sd, T, mode, w, stt_s32(u), stt_s32(v), &x, &y);
        int32_t x1 = (x < lim_x) ? x : lim_x;                          /* cmp w8, w24 ; csel lt                       */
        x1 = (x1 > -0x8000) ? x1 : -0x8000;                            /* cmn w9, #0x8, lsl #12 ; csel gt             */
        const uint32_t ux1 = (uint32_t)x1 + 0x8000u;                   /* add w9, w9, #0x8, lsl #12                   */
        int32_t x0 = ((x > 0x8000) ? x : 0x8000) - 0x8000;             /* cmp ; csel gt ; sub                         */
        x0 = (x0 < max_x) ? x0 : max_x;                                /* cmp w8, w1 ; csel lt                        */
        int32_t y1 = (y < lim_y) ? y : lim_y;
        y1 = (y1 > -0x8000) ? y1 : -0x8000;
        const uint32_t uy1 = (uint32_t)y1 + 0x8000u;
        int32_t y0 = ((y > 0x8000) ? y : 0x8000) - 0x8000;
        y0 = (y0 < max_y) ? y0 : max_y;
        const uint32_t ux0 = (uint32_t)x0, uy0 = (uint32_t)y0;
        const uint64_t row0 = base + rowbytes * (uint64_t)stt_idx_s16(uy0);   /* sbfx x12, x10, #16, #16 ; madd       */
        const uint64_t row1 = base + rowbytes * (uint64_t)(uy1 >> 16);        /* lsr w11, w11, #16 ; madd             */
        const uint64_t off0 = (uint64_t)(stt_idx_s16(ux0) * 4);        /* sbfx x13, x8, #14, #18 ; and #~3            */
        const uint64_t off1 = (uint64_t)(ux1 >> 16) * 4;               /* lsr w9, w9, #14 ; and x9, x9, #0x3fffc      */
        const uint32_t p00 = stt_texel(row0 + off0);                   /* ldr s0, [x12, x13]                          */
        const uint32_t p01 = stt_texel(row0 + off1);                   /* ld1.s { v0 }[1], [x14]                      */
        const uint32_t p10 = stt_texel(row1 + off0);                   /* ldr s1, [x11, x13]                          */
        const uint32_t p11 = stt_texel(row1 + off1);                   /* ld1.s { v1 }[1], [x9]                       */
        const uint32_t ty = (uy0 >> 8) & 0xffu;                        /* lsr w9, w10, #1 ; and w9, w9, #0x7f80 (= ty << 7) */
        const uint32_t tx = (ux0 >> 8) & 0xffu;                        /* lsr w8, w8, #1 ; and w8, w8, #0x7f80  (= tx << 7) */
        const uint32_t px = stt_bilerp(p00, p01, p10, p11, tx, ty);    /* usubl ... uzp1                              */
        w += dw;                                                       /* fadd s9, s9, s8                             */
        u += du; v += dv;                                              /* add w21, w21, w5 ; add w28, w28, w4         */
        *out++ = px;                                                   /* st1.s { v0 }[0], [x19], #4                  */
    } while (--n);                                                     /* sub w20, w20, #1 ; cbnz                     */
}

/* ------------------------------------------------------------------------------------------------------------------
 * void CA::OGL::SW::image_sampler<Format::ARGB8_Host, unsigned, true, true, true, false>(sd, n, out, arg3)
 * 27.2 address 0x1c38bfee8, 147 instructions.
 *
 * Per pixel:
 *   (x, y) = stt_coord(...)                                   the same coordinates as the bilinear function
 *   x = min(max(x, 0), max_x) ; y = min(max(y, 0), max_y)     NO half-texel offset: the texel is floor(coordinate)
 *   out = row(y >> 16)[x >> 16]                               one texel, indices as SIGNED 16 bits
 *   w += dw ; u += du ; v += dv
 * SamplerData fields read: exactly those of the bilinear function (same offsets, same per-pixel reloads).
 */
static inline void model_image_sampler_argb8_tttf(const void* sdv, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;                                                /* cbz w1, ret                                 */
    const uint8_t* sd = (const uint8_t*)sdv;
    const uint8_t* T = stt_ld_ptr(sd, 0x00);                           /* ldr x25, [x0]                               */
    const uint64_t base = stt_ld_u64(T, 0x00);                         /* ldr x24, [x25]                              */
    const uint64_t rowbytes = stt_ld_u64(T, 0x10);                     /* ldr x11, [x25, #0x10]                       */
    const int32_t max_x = stt_s32(stt_ld_u32(T, 0x20)), max_y = stt_s32(stt_ld_u32(T, 0x24));   /* ldp w26, w27      */
    const uint8_t* P = stt_ld_ptr(sd, 0x10);                           /* ldp x9, x8, [x0, #0x10]                     */
    const uint8_t* dP = stt_ld_ptr(sd, 0x18);
    const float dw = stt_ld_f32(dP, 0xc);                              /* ldr s8, [x8, #0xc]                          */
    const uint32_t mode = sd[0x30];                                    /* ldrb w15, [x0, #0x30]                       */
    float w = stt_ld_f32(P, 0xc);                                      /* ldr s9, [x9, #0xc]                          */
    uint32_t v = stt_ld_u32(sd, 0x3c); const uint32_t dv = stt_ld_u32(sd, 0x40);   /* ldp w23, w22, [x0, #0x3c]      */
    uint32_t u = stt_ld_u32(sd, 0x34); const uint32_t du = stt_ld_u32(sd, 0x38);   /* ldp w21, w17, [x0, #0x34]      */
    do {
        int32_t x, y;
        stt_coord(sd, T, mode, w, stt_s32(u), stt_s32(v), &x, &y);
        if (x < 0) x = 0;                                              /* bic w8, w8, w8, asr #31                     */
        x = (x < max_x) ? x : max_x;                                   /* cmp w8, w26 ; csel lt                       */
        if (y < 0) y = 0;                                              /* bic w9, w9, w9, asr #31                     */
        y = (y < max_y) ? y : max_y;                                   /* cmp w9, w27 ; csel lt                       */
        const uint64_t row = base + rowbytes * (uint64_t)stt_idx_s16((uint32_t)y);   /* sbfx x9, x9, #16, #16 ; madd  */
        const uint64_t off = (uint64_t)(stt_idx_s16((uint32_t)x) * 4); /* sbfx x8, x8, #14, #18 ; and #~3             */
        const uint32_t px = stt_texel(row + off);                      /* ldr w8, [x9, x8]                            */
        w += dw;                                                       /* fadd s9, s9, s8                             */
        u += du; v += dv;                                              /* add w21, w21, w17 ; add w23, w23, w22       */
        *out++ = px;                                                   /* str w8, [x19], #0x4                         */
    } while (--n);                                                     /* sub w20, w20, #1 ; cbnz                     */
}
#endif
