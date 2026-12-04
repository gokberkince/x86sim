/* Exact C models of CoreAnimation software-renderer span functions (iOS 27.2 simulator
 * QuartzCore, arm64) and of the vImage premultiplied blend kernel, written from the disassembly.
 *
 * Build rules for bit-exactness (any host):
 *   - compile with  -ffp-contract=off  and WITHOUT -ffast-math / -Ofast: the arm64 code fuses exactly the operations
 *     written here with fmaf() and no others;
 *   - fmaf() must be a real fused multiply-add (x86-64: -mfma, so it becomes vfmadd*ss; without FMA the libm software
 *     fmaf is exact too but slow);
 *   - float -> integer conversions go through the helpers below (arm64 FCVTZU / FCVTZS saturate and turn NaN into 0;
 *     x86 cvttss2si returns 0x80000000 instead).
 * Every function here was compared against the real arm64 code bytes run natively.
 *
 * Pixel format: 32-bit little-endian word 0xAARRGGBB ("ARGB8_Host" = BGRA in memory), premultiplied alpha.
 */
#ifndef SPAN_MODELS_H
#define SPAN_MODELS_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* arm64 FCVTZU Wd, Sn : round toward zero, NaN -> 0, negative -> 0, >= 2^32 -> 0xffffffff */
static inline uint32_t a64_fcvtzu32(float f) {
    if (!(f > 0.0f)) return 0;                 /* NaN, -0, negatives (anything in (-1,0) truncates to 0 as well) */
    if (f >= 4294967296.0f) return 0xffffffffu;
    return (uint32_t)f;
}
/* arm64 FCVTZS Wd, Sn : round toward zero, NaN -> 0, saturating to [INT32_MIN, INT32_MAX] */
static inline int32_t a64_fcvtzs32(float f) {
    if (f != f) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
/* fcmp a, #1.0 ; fcsel a, 1.0, a, gt ; fcmp a, #0.0 ; fcsel a, +0.0, a, mi      (a NaN passes through both) */
static inline float a64_clamp01(float a) {
    if (a > 1.0f) a = 1.0f;
    if (a < 0.0f) a = 0.0f;
    return a;
}

/* ------------------------------------------------------------------------------------------------------------------
 * CA::OGL::SW::tex_mix(unsigned int* dst, unsigned int const* a, unsigned int const* b, unsigned int const* mask,
 *                      unsigned long n)                                     x0=dst x1=a x2=b x3=mask x4=n
 * 27.2 address 0x1c38d7890, 24 instructions, 20 per pixel.  dst[i] = a[i] + (b[i]-a[i]) * (alpha(mask[i])+1) / 256
 * per channel, two channels per 32-bit multiply.  Pure 32-bit integer arithmetic: exact on any host.
 * Order per pixel: load a, load b, load mask byte 3, store dst (dst may alias a or b element-wise).
 */
static inline uint32_t model_mix1(uint32_t A, uint32_t B, uint32_t maskword) {
    const uint32_t t = (maskword >> 24) + 1;                       /* ldrb w11,[x3,#3] ; add w11,w11,#1 : 1..256 */
    const uint32_t a_rb = A & 0xff00ff, a_ag = (A >> 8) & 0xff00ff;
    const uint32_t b_rb = B & 0xff00ff, b_ag = (B >> 8) & 0xff00ff;
    const uint32_t d_rb = b_rb - a_rb, d_ag = b_ag - a_ag;         /* wrap mod 2^32, as the code does */
    const uint32_t rb = (a_rb + ((t * d_rb) >> 8)) & 0xff00ff;     /* add w11,w12,w13,lsr #8 ; and */
    const uint32_t ag = (d_ag * t + (a_ag << 8)) & 0xff00ff00u;    /* add w9,w10,w9,lsl #8 ; and #0xff00ff00 */
    return rb | ag;
}
static inline void model_tex_mix(uint32_t* dst, const uint32_t* a, const uint32_t* b, const uint32_t* mask, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = model_mix1(a[i], b[i], mask[i]);
}

/* ------------------------------------------------------------------------------------------------------------------
 * CA::OGL::SW::tex_color_matrix_4x4_bias(unsigned int* dst, unsigned int const* src, unsigned long n, float const* m)
 *                                                                           x0=dst x1=src x2=n x3=m
 * 27.2 address 0x1c38d7b84, 75 instructions.  m[20]: rows are the INPUT channel (R, G, B, A, bias), columns the OUTPUT
 * lane (0 -> bits 16..23, 1 -> bits 8..15, 2 -> bits 0..7, 3 -> alpha).  Scanline passes m = SWContext + 0xb0.
 * Literals: 1/255 = 0x3b808081 at 27.2 0x1c3aa9398, shift counts {16, 8} at 0x1c3aa7a18 (values read from the 27.0
 * cache, whose code is identical).
 * Per pixel: alpha == 0 -> 0.  Otherwise un-premultiply (one fdiv), 16 fused multiply-adds in the order below, multiply
 * the three colours by the UNCLAMPED output alpha, clamp each to [0,1] (upper bound first), * 255 + 0.5 fused,
 * truncate.  NaN anywhere in a channel -> that channel is 0.
 */
static inline uint32_t model_cm1(uint32_t p, const float* m) {
    const uint32_t A = p >> 24;
    if (A == 0) return 0;                                           /* cbnz w9 ; mov w8,#0 */
    const float k = 0x1.010102p-8f;                                 /* 0x3b808081 */
    const float fa = (float)A;                                      /* ucvtf s17, w9 */
    const float a = fa * k;                                         /* fmul s16, s17, s0 */
    const float ia = 1.0f / fa;                                     /* fdiv s17, s1, s17 */
    const float r = ia * (float)((p >> 16) & 0xff);                 /* s18 */
    const float g = ia * (float)((p >> 8) & 0xff);                  /* s19 */
    const float b = ia * (float)(p & 0xff);                         /* s17 */
    float o0 = fmaf(m[0], r, m[16]), o1 = fmaf(m[1], r, m[17]);     /* fmla v22, v20, v18[0] */
    o0 = fmaf(m[4], g, o0);          o1 = fmaf(m[5], g, o1);        /* fmla v22, v20', v19[0] */
    float o2 = fmaf(m[2], r, m[18]), o3 = fmaf(m[3], r, m[19]);     /* fmla v23, v21, v18[0] */
    o2 = fmaf(m[6], g, o2);          o3 = fmaf(m[7], g, o3);        /* fmla v23, v24, v19[0] */
    o2 = fmaf(m[10], b, o2);         o3 = fmaf(m[11], b, o3);       /* fmla v23, v19', v17[0] */
    o2 = fmaf(m[14], a, o2);         o3 = fmaf(m[15], a, o3);       /* fmla v23, v19'', v16[0] */
    const float bb = a64_clamp01(o2 * o3);                          /* fmul s19, s23, v23[1] ; 2x fcmp+fcsel */
    const float aa = a64_clamp01(o3);                               /* mov s21, v23[1] ; 2x fcmp+fcsel */
    const uint32_t Ao = a64_fcvtzu32(fmaf(aa, 255.0f, 0.5f));       /* fmadd s21, s21, s4, s5 ; fcvtzu w8 */
    o0 = fmaf(m[8], b, o0);          o1 = fmaf(m[9], b, o1);        /* fmla v22, v18', v17[0] */
    o0 = fmaf(m[12], a, o0);         o1 = fmaf(m[13], a, o1);       /* fmla v22, v20'', v16[0] */
    const float c0 = a64_clamp01(o0 * o3), c1 = a64_clamp01(o1 * o3); /* fmul.2s ; fcmgt+bit ; fcmlt #0 + bic */
    const uint32_t i0 = a64_fcvtzu32(fmaf(255.0f, c0, 0.5f));       /* movi 0.5 ; fmla v17, v3, v16 ; fcvtzu.2s */
    const uint32_t i1 = a64_fcvtzu32(fmaf(255.0f, c1, 0.5f));
    const uint32_t Bo = a64_fcvtzu32(fmaf(bb, 255.0f, 0.5f));       /* fmadd s16, s19, s4, s5 ; fcvtzu w10 */
    return ((i0 << 16) | (Ao << 24)) | ((i1 << 8) | Bo);            /* ushl {16,8} ; orr ; orr ; orr */
}
static inline void model_tex_color_matrix_4x4_bias(uint32_t* dst, const uint32_t* src, size_t n, const float* m) {
    for (size_t i = 0; i < n; i++) dst[i] = model_cm1(src[i], m);
}

/* ------------------------------------------------------------------------------------------------------------------
 * CA::OGL::SW::tex_vibrant_color_matrix(unsigned int* dst, unsigned int* bg, unsigned int const* mask,
 *                                       unsigned long n, float const* m)   x0=dst x1=bg x2=mask x3=n x4=m
 * 27.2 address 0x1c38d7cb0, 49 instructions, no loop of its own:
 *     tmp = alloca(4n rounded) ; bzero(tmp_base, 4n + 15)        <- libsystem_platform _platform_bzero
 *     tex_color_matrix_4x4_bias(tmp, bg, n, m) ; tex_mix(dst, bg, tmp, mask, n)
 * Scanline calls it (offset 0x210c) with dst = the combiner output buffer, bg = the destination pixels (the row itself
 * or its 32-bit copy), mask = texture unit 0's samples, n <= 256, m = SWContext + 0xb0.
 * Because tmp is private and fully written before it is read, the fused per-pixel form below is equivalent as long as
 * dst does not overlap bg at a HIGHER index (dst == bg element-wise is fine).
 */
static inline void model_tex_vibrant_color_matrix(uint32_t* dst, const uint32_t* bg, const uint32_t* mask, size_t n, const float* m) {
    for (size_t i = 0; i < n; i++) {
        const uint32_t p = bg[i];
        dst[i] = model_mix1(p, model_cm1(p, m), mask[i]);
    }
}
/* The literal two-pass form (what the arm64 code does, for callers that might alias dst with bg at other offsets). */
static inline void model_tex_vibrant_color_matrix_2pass(uint32_t* dst, const uint32_t* bg, const uint32_t* mask, size_t n, const float* m) {
    uint32_t tmp[256];
    while (n) {
        const size_t k = n < 256 ? n : 256;
        model_tex_color_matrix_4x4_bias(tmp, bg, k, m);
        model_tex_mix(dst, bg, tmp, mask, k);
        dst += k; bg += k; mask += k; n -= k;
    }
}

/* ------------------------------------------------------------------------------------------------------------------
 * void CA::OGL::SW::circle_sampler<true, true>(SamplerData const* sd, unsigned n, unsigned* out, unsigned)
 *                                                                           x0=sd w1=n x2=out (w3 unused)
 * 27.2 address 0x1c38be21c, 100 instructions.  SamplerData fields read (sample_texture fills them, 27.0 disassembly):
 *   +0x08 u32  texture unit u        +0x10 const float* P   (interpolants at the span's first pixel)
 *   +0x18 const float* dPdx          +0x20 const float* E   (the same interpolants' d/dy)     +0x28 const float* dEdx
 *   +0x30 u8   type (5: clamp)       +0x54 min_u  +0x58 min_v  +0x5c max_u  +0x60 max_v   (floats, used when type == 5)
 * In each float array: [3] = w (offset 0xc), [8+2u] = s, [9+2u] = t (offset 0x20 + 8u).
 * Literals (27.2 0x1c3aa94ec.., values read from the 27.0 cache, same code):
 */
#define CIRCLE_C0 (-0x1.93f822p+1f) /* 0xc049fc11 -3.15601 */
#define CIRCLE_C1 ( 0x1.da23c0p-1f) /* 0x3f6d11e0  0.926054 */
#define CIRCLE_C2 ( 0x1.d21380p+1f) /* 0x406909c0  3.64122 */
#define CIRCLE_C3 (-0x1.449d9ep+0f) /* 0xbfa24ecf -1.26803 */
#define CIRCLE_C4 (-0x1.12f9cap-2f) /* 0xbe897ce5 -0.268531 */
static inline float model_ldf(const void* p, size_t off) { float f; memcpy(&f, (const char*)p + off, 4); return f; }
static inline void model_circle_sampler_tt(const void* sd, uint32_t n, uint32_t* out) {
    if (n == 0) return;
    uint32_t unit2; memcpy(&unit2, (const char*)sd + 0x08, 4); unit2 <<= 1;
    const float *P, *dP, *E, *dE;
    memcpy(&P, (const char*)sd + 0x10, 8); memcpy(&dP, (const char*)sd + 0x18, 8);
    memcpy(&E, (const char*)sd + 0x20, 8); memcpy(&dE, (const char*)sd + 0x28, 8);
    const size_t o = 0x20 + (size_t)unit2 * 4;
    const float ds = model_ldf(dP, o), dt = model_ldf(dP, o + 4);      /* s0, s1 */
    const float des = model_ldf(dE, o), det = model_ldf(dE, o + 4);    /* s2, s3 */
    const float dw = model_ldf(dP, 0xc);                               /* s4 */
    float w = model_ldf(P, 0xc);                                       /* s5 */
    float es = model_ldf(E, o), et = model_ldf(E, o + 4);              /* s7, s6 */
    float s = model_ldf(P, o), t = model_ldf(P, o + 4);                /* s17, s16 */
    const uint8_t type = *((const uint8_t*)sd + 0x30);
    do {
        const float iw = 1.0f / w;                                     /* fdiv s22, s18, s5 */
        float u = s * iw, v = t * iw;                                  /* s21, s20 */
        if (type == 5) {
            const float max_u = model_ldf(sd, 0x5c), max_v = model_ldf(sd, 0x60);
            const float min_u = model_ldf(sd, 0x54), min_v = model_ldf(sd, 0x58);
            if (max_u < u) u = max_u;                                  /* fcmp s23,s21 ; fcsel mi */
            if (min_u > u) u = min_u;                                  /* fcmp s23,s21 ; fcsel gt */
            if (max_v < v) v = max_v;
            if (min_v > v) v = min_v;
        }
        const float fu = fabsf(es * iw) + fabsf(iw * ds);              /* fadd s23, s24, s23 */
        const float fv = fabsf(iw * dt) + fabsf(et * iw);              /* fadd s22, s24, s22 */
        const float fw = (fu > fv) ? fu : fv;                          /* fcmp s23,s22 ; fcsel s22,s23,s22,gt */
        const float r2 = fmaf(u, u, v * v);                            /* fmul s23,s20,s20 ; fmadd s23,s21,s21,s23 */
        uint32_t px;
        if (r2 < 1.0f - fw) {                                          /* fsub ; fcmp ; b.pl (NaN goes to the else) */
            px = 0xffffffffu;
        } else {
            const float av = fabsf(v), au = fabsf(u);
            const float r = sqrtf(r2);
            const float hi = fmaxf(au, av), lo = fminf(au, av);        /* fmaxnm / fminnm on non-negative values */
            float q = lo / hi;
            if (q > 1.0f) q = 1.0f;
            float p = fmaf(q, CIRCLE_C1, CIRCLE_C0);
            p = fmaf(p, q, CIRCLE_C2);
            p = fmaf(p, q, CIRCLE_C3);
            p = fmaf(p, q, CIRCLE_C4);
            float d = fmaf(q * q, p, 1.0f);
            d = 1.0f / d;
            float c = fmaf(fw, 0.5f, -r);                              /* fnmsub s21, s22, s19, s23 = fw*0.5 - r */
            c = c + d;
            c = c * 255.0f;
            c = c / fw;
            c = c + 0.5f;
            int32_t iv = a64_fcvtzs32(c);
            if (iv < 0) iv = 0;                                        /* bic w17, w17, w17, asr #31 */
            if (iv > 255) iv = 255;                                    /* cmp #0xff ; csel lt */
            px = (uint32_t)iv * 0x01010101u;
        }
        w += dw; s += ds; t += dt; es += des;
        *out++ = px;
        et += det;
    } while (--n);
}

/* ------------------------------------------------------------------------------------------------------------------
 * vImage  vAlpha_Blend_Premultiplied_BGRA_8888_CV_vec(const vImage_Buffer* top, const vImage_Buffer* bottom,
 *                                                     const vImage_Buffer* dest, vImage_Flags)
 * This is the kernel vImagePremultipliedAlphaBlend_BGRA8888 tail-calls (27.2 0x241354fb4; the lab dumped only the
 * dispatcher, the kernel below is modelled from the iOS 27.0 copy at 0x1d5a03740, 944 bytes: UNVERIFIED for 27.2).
 * Per row of dest: pixels [0, width & ~7) take the 8-pixel NEON form V, the rest take form S (4-pixel NEON and the
 * scalar tail compute the same S).  V and S are both "top + bottom*(255-At)/255 rounded", but round differently:
 *   V: per byte  sat8( top + ( bottom - (((bottom*At + 128) * 257) >> 16) ) )          (all four bytes incl. alpha)
 *   S: per byte  min(255, (((255 - At)*bottom + 255*top) * 257 + 0x8080) >> 16)
 * CA's Blend::Mode<Sover,true>::blend calls it per span chunk with height 1, width n <= 256, kvImageDoNotTile.
 */
typedef struct { void* data; unsigned long height, width; size_t rowBytes; } model_vImage_Buffer;
static inline uint32_t model_vblend_V(uint32_t top, uint32_t bot) {
    const uint32_t At = top >> 24; uint32_t out = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const uint32_t t = (top >> sh) & 0xff, b = (bot >> sh) & 0xff;
        const uint32_t x = (((b * At + 128) & 0xffff) * 257) >> 16;    /* mla.8h ; umull by 0x0101 ; uzp2 */
        uint32_t r = t + ((b - x) & 0xff);                             /* sub.16b ; uqadd.16b */
        if (r > 255) r = 255;
        out |= r << sh;
    }
    return out;
}
static inline uint32_t model_vblend_S(uint32_t top, uint32_t bot) {
    const uint32_t At = top >> 24, k = At ^ 0xff; uint32_t out = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const uint32_t t = (top >> sh) & 0xff, b = (bot >> sh) & 0xff;
        uint32_t r = ((k * b + 255 * t) * 257 + 0x8080) >> 16;
        if (r > 255) r = 255;
        out |= r << sh;
    }
    return out;
}
static inline long model_vAlpha_Blend_Premultiplied_BGRA_8888(const model_vImage_Buffer* top, const model_vImage_Buffer* bottom, const model_vImage_Buffer* dest) {
    const unsigned long h = dest->height, w = dest->width;
    for (unsigned long y = 0; y < h; y++) {
        const uint8_t* tp = (const uint8_t*)top->data + y * top->rowBytes;
        const uint8_t* bp = (const uint8_t*)bottom->data + y * bottom->rowBytes;
        uint8_t* dp = (uint8_t*)dest->data + y * dest->rowBytes;
        unsigned long x = 0;
        for (; x + 8 <= w; x += 8) {                                   /* loads both 32-byte groups before the store */
            uint32_t t[8], b[8], o[8];
            memcpy(t, tp + 4 * x, 32); memcpy(b, bp + 4 * x, 32);
            for (int i = 0; i < 8; i++) o[i] = model_vblend_V(t[i], b[i]);
            memcpy(dp + 4 * x, o, 32);
        }
        for (; x < w; x++) {
            uint32_t t, b, o; memcpy(&t, tp + 4 * x, 4); memcpy(&b, bp + 4 * x, 4);
            o = model_vblend_S(t, b); memcpy(dp + 4 * x, &o, 4);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------------------------------
 * Helpers of tex_vibrant_dark / tex_vibrant_light (modelled from the iOS 27.0 copies; 27.2 code not dumped).
 * CA::OGL::SW::tex_multiply_color(unsigned int* dst, unsigned int const* src, unsigned int color, unsigned long n)
 */
static inline uint32_t model_mulcolor1(uint32_t p, uint32_t color) {
    const uint32_t c8 = color >> 8;
    const uint32_t kg = ((color >> 8) & 0xff) + 1, kb = (color & 0xff) + 1;
    const uint32_t ka = (c8 & 0xff0000) + 0x10000, kr = (c8 & 0xff00) + 0x100;
    const uint32_t A = p >> 24, R = (p >> 16) & 0xff, G = (p >> 8) & 0xff, B = p & 0xff;
    const uint32_t g = (G * kg) & 0x1ff00, b = B * kb;
    uint32_t a = ka * A;
    const uint32_t r = (kr * R) & 0x1ff0000;
    a = (a & 0xff000000u) | ((b >> 8) & 0x00ffffffu);                  /* bfxil w13, w12, #8, #24 */
    return a | r | g;
}
static inline void model_tex_multiply_color(uint32_t* dst, const uint32_t* src, uint32_t color, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = model_mulcolor1(src[i], color);
}
/* the "x * k >> 8 on four channels at once" idiom:  orr x,x,x,lsl #24 ; and #0x00ff00ff00ff00ff ; mul ; lsr #8 ; and ;
 * lsr #24 ; orr (32-bit) */
static inline uint32_t model_mul4(uint32_t p, uint64_t k) {
    uint64_t x = ((uint64_t)p | ((uint64_t)p << 24)) & 0x00ff00ff00ff00ffull;
    x = ((x * k) >> 8) & 0x00ff00ff00ff00ffull;
    return (uint32_t)(x >> 24) | (uint32_t)x;
}
static inline uint32_t model_luma(uint32_t d) {                         /* 0x36 R + 0xb7 G + 0x13 B */
    return ((d >> 16) & 0xff) * 0x36 + ((d >> 8) & 0xff) * 0xb7 + (d & 0xff) * 0x13;
}
/* CA::OGL::SW::Blend::LightenSover::f(unsigned int& d, unsigned int s, unsigned int const*) */
static inline uint32_t model_LightenSover_f(uint32_t d, uint32_t s) {
    uint32_t l = model_luma(d);
    uint32_t k = (0xff - (l >> 8)) * (0x100 - (l >> 8));
    uint32_t q = k >> 8; k = q * q + (k >> 8); k = (k >> 8) + 1;
    const uint32_t a = model_mul4(s, k);
    const uint32_t ia = ((~a) >> 24) + 1;
    return model_mul4(d, ia) + a;
}
/* CA::OGL::SW::Blend::DarkenSover::f(unsigned int& d, unsigned int s, unsigned int const*) */
static inline uint32_t model_DarkenSover_f(uint32_t d, uint32_t s) {
    uint32_t l = model_luma(d);
    uint32_t q = l >> 8; uint32_t k = q * q + (l >> 8);
    q = k >> 8; k = q * q + (k >> 8); k = (k >> 8) + 1;
    const uint32_t a = model_mul4(s, k);
    const uint32_t ia = ((~a) >> 24) + 1;
    return model_mul4(d, ia) + a;
}
/* CA::OGL::SW::Blend::SeparableMode<ColorDodge>::f(unsigned int& d, unsigned int s, unsigned int const*)   (27.0 copy) */
static inline uint32_t model_dodge_ch(uint32_t Sa, uint32_t Sc, uint32_t Dc, uint32_t sa2) {
    if (Sa <= Sc) return Sa;                                           /* subs ; b.ls */
    uint32_t x = Dc * (sa2 >> 8) + Dc;                                 /* madd */
    x = (((x >> 8) << 8) - (x >> 8)) & 0xffff;                         /* 255 * (x >> 8) */
    x /= (Sa - Sc);                                                    /* udiv */
    return Sa < x ? Sa : x;
}
static inline uint32_t model_ColorDodge_f(uint32_t d, uint32_t s) {
    const uint32_t Sa = s >> 24, Sr = (s >> 16) & 0xff, Sg = (s >> 8) & 0xff, Sb = s & 0xff;
    const uint32_t Da = d >> 24, Dr = (d >> 16) & 0xff, Dg = (d >> 8) & 0xff, Db = d & 0xff;
    const uint32_t sa1 = Sa + 1, ida = Da ^ 0xff, isa = Sa ^ 0xff;
    const uint32_t t12 = (Da * sa1) >> 8;
    const uint32_t t16 = t12 + ((ida * sa1) >> 8);
    uint32_t pr = (ida * Sr + ida) >> 8, pg = (ida * Sg + ida) >> 8, pb = (ida * Sb + ida) >> 8;
    if (Da == 0xff) pr = pg = pb = 0;
    const uint32_t a0 = (Da == 0xff) ? t12 : t16;
    uint32_t A = a0 + ((isa * Da + isa) >> 8);
    uint32_t qr = pr + ((isa * Dr + isa) >> 8), qg = pg + ((isa * Dg + isa) >> 8), qb = pb + ((isa * Db + isa) >> 8);
    if (Sa == 0xff) { qr = pr; qg = pg; qb = pb; A = a0; }
    const uint32_t sa2 = sa1 * Sa;
    uint32_t R = model_dodge_ch(Sa, Sr, Dr, sa2) + qr, G = model_dodge_ch(Sa, Sg, Dg, sa2) + qg, B = model_dodge_ch(Sa, Sb, Db, sa2) + qb;
    if (R > A) R = A;                                                  /* cmp ; csel lo (unsigned) */
    if (G > A) G = A;
    if (B > A) B = A;
    return (R << 16) | (A << 24) | (G << 8) | B;
}
/* CA::OGL::SW::Blend::SeparableMode<ColorBurn>::f(unsigned int& d, unsigned int s, unsigned int const*)   (27.0 copy) */
static inline uint32_t model_burn_ch(uint32_t Sa, uint32_t Sc, uint32_t Da, uint32_t Dc, uint32_t q, uint32_t t11, uint32_t sa2) {
    if (Sc == 0) return q;                                             /* cbz */
    const int32_t num = (int32_t)(((Da - Dc) << 8) - (Da - Dc));       /* 255 * (Da - Dc), may be negative */
    uint32_t x = (uint32_t)(num / (int32_t)Sc);                        /* sdiv */
    x = (sa2 >> 8) * x + (sa2 >> 8);
    (void)Sa;
    return (q + t11) - (uint32_t)((int32_t)x >> 8);                    /* sub w17, w17, w3, asr #8 */
}
static inline uint32_t model_ColorBurn_f(uint32_t d, uint32_t s) {
    const uint32_t Sa = s >> 24, Sr = (s >> 16) & 0xff, Sg = (s >> 8) & 0xff, Sb = s & 0xff;
    const uint32_t Da = d >> 24, Dr = (d >> 16) & 0xff, Dg = (d >> 8) & 0xff, Db = d & 0xff;
    const uint32_t sa1 = Sa + 1, ida = Da ^ 0xff, isa = Sa ^ 0xff;
    const uint32_t t11 = (Da * sa1) >> 8;
    const uint32_t t16 = t11 + ((ida * sa1) >> 8);
    uint32_t pr = (ida * Sr + ida) >> 8, pg = (ida * Sg + ida) >> 8, pb = (ida * Sb + ida) >> 8;
    if (Da == 0xff) pr = pg = pb = 0;
    const uint32_t a0 = (Da == 0xff) ? t11 : t16;
    uint32_t A = a0 + ((isa * Da + isa) >> 8);
    uint32_t qr = pr + ((isa * Dr + isa) >> 8), qg = pg + ((isa * Dg + isa) >> 8), qb = pb + ((isa * Db + isa) >> 8);
    if (Sa == 0xff) { qr = pr; qg = pg; qb = pb; A = a0; }
    const uint32_t sa2 = sa1 * Sa;
    int32_t R = (int32_t)model_burn_ch(Sa, Sr, Da, Dr, qr, t11, sa2);
    int32_t G = (int32_t)model_burn_ch(Sa, Sg, Da, Dg, qg, t11, sa2);
    int32_t B = (int32_t)model_burn_ch(Sa, Sb, Da, Db, qb, t11, sa2);
    if (R >= (int32_t)A) R = (int32_t)A;                               /* cmp ; csel lt (signed) ; bic x, x, x asr 31 */
    if (G >= (int32_t)A) G = (int32_t)A;
    if (B >= (int32_t)A) B = (int32_t)A;
    if (R < 0) R = 0;
    if (G < 0) G = 0;
    if (B < 0) B = 0;
    return ((uint32_t)R << 16) | (A << 24) | ((uint32_t)G << 8) | (uint32_t)B;
}

/* ------------------------------------------------------------------------------------------------------------------
 * CA::OGL::SW::tex_vibrant_dark / tex_vibrant_light(unsigned int* dst, unsigned int* bg, unsigned int const* mask,
 *                                                   unsigned long n, float const* p)   x0=dst x1=bg x2=mask x3=n x4=p
 * 27.2 addresses 0x1c38d7d74 / 0x1c38d7f98, 137 instructions each.  p[0..3] and p[4..7] are two RGBA colours
 * (packed with *255 + 0.5 fused, truncated, NOT clamped: each field is OR-ed in after its shift), p[8] chooses the
 * order.  Per pixel two out-of-line calls (bl) into the Blend::...::f helpers, through a stack temporary.
 */
static inline uint32_t model_pack_color(const float* p) {
    const uint32_t a = a64_fcvtzu32(fmaf(p[3], 255.0f, 0.5f)), r = a64_fcvtzu32(fmaf(p[0], 255.0f, 0.5f));
    const uint32_t g = a64_fcvtzu32(fmaf(p[1], 255.0f, 0.5f)) << 8, b = a64_fcvtzu32(fmaf(p[2], 255.0f, 0.5f));
    return ((g | (r << 16)) | b) | (a << 24);
}
static inline void model_tex_vibrant_dl(uint32_t* dst, const uint32_t* bg, const uint32_t* mask, size_t n, const float* p, int light) {
    const uint32_t c1 = model_pack_color(p), c2 = model_pack_color(p + 4);
    const int first_c2 = !(p[8] == 0.0f);                              /* fcmp s8, #0.0 ; b.eq  (NaN: c2 first) */
    uint32_t tmp[256];                                                 /* scanline passes n <= 256 */
    if (n == 0) return;
    for (int pass = 0; pass < 2; pass++) {
        const int use_c2 = (pass == 0) == first_c2;
        model_tex_multiply_color(tmp, mask, use_c2 ? c2 : c1, n);
        const uint32_t* in = pass == 0 ? bg : dst;
        for (size_t i = 0; i < n; i++) {
            const uint32_t d = in[i];
            dst[i] = use_c2 ? (light ? model_DarkenSover_f(d, tmp[i]) : model_LightenSover_f(d, tmp[i]))
                            : (light ? model_ColorBurn_f(d, tmp[i]) : model_ColorDodge_f(d, tmp[i]));
        }
    }
}
#endif
