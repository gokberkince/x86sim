/* Exact C models of three CoreAnimation software-renderer samplers
 *     CA::OGL::SW::circle_sampler<false,false>   27.2 0x1c38bde44, 292 bytes   ->  model_circle_sampler_ff
 *     CA::OGL::SW::circle_sampler<true, false>   27.2 0x1c38bdf68, 324 bytes   ->  model_circle_sampler_tf
 *     CA::OGL::SW::circle_sampler<false,true>    27.2 0x1c38be0ac, 368 bytes   ->  model_circle_sampler_ft
 * (iOS 27.2 build 24B8117 simulator QuartzCore, arm64), written from their disassembly.  The fourth
 * variant <true,true> is model_circle_sampler_tt in cadraw_model_spans.h.  Every helper here carries the prefix
 * circ_ / CIRC_ so that this header and cadraw_model_spans.h can be included together.
 *
 * Signature of the real code:  void f(const SamplerData* sd, unsigned n, unsigned* out, unsigned arg3)   x0 w1 x2 w3
 * It writes n pixels to out; each pixel is a coverage value k in 0..255 replicated into the four bytes
 * (k * 0x01010101, so 0xffffffff inside the shape and 0 outside).  No texture memory is read, nothing is called
 * (no bl, no stack): the three functions are leaf loops over float registers.  w3 is not read.
 *
 * SamplerData fields read (the same for all variants):
 *   +0x08 u32          unit       texture unit; the code uses (unit << 1) as a 32-bit value, zero-extended
 *   +0x10 const float* P          vertex (interpolants) at the span's first pixel          (Poly::Vertex const*)
 *   +0x18 const float* dP         its step per pixel along the span (d/dx)
 *   +0x20 const float* E          its derivative across spans (d/dy) at the first pixel
 *   +0x28 const float* dE         the step of E per pixel along the span
 *   +0x30 u8           type       coordinate function; only the value 5 matters: clamp (u, v) to the rectangle
 *   +0x54 float min_u  +0x58 float min_v  +0x5c float max_u  +0x60 float max_v     read only when type == 5,
 *                                                                                 and then again for every pixel
 * In each vertex:  byte offset 0x20 + 8*unit = s, +4 = t (the unit's texture coordinates; the exact byte offset is
 * 0x20 + 4 * (uint32_t)(unit << 1));  byte offset 0x0c = w, read ONLY by the <true,*> variants and only from P and
 * dP.  When n == 0 nothing at all is read.  out[] must be aligned for uint32_t (the models store through the
 * pointer type); everything that is read may be unaligned.
 *
 * Template flags, as the code shows them:
 *   first  (perspective): true  -> u = s * (1/w), v = t * (1/w) with one fdiv per pixel, w stepped by dP.w; the
 *                                  footprint terms are scaled by 1/w too.     false -> u = s, v = t.
 *   second (shape):       false -> the edge is the unit circle r = 1, and r2 > 1 + fw returns 0 early.
 *                         true  -> the edge is r = 1 / (1 + q*q*poly(q)), q = min(|u|,|v|) / max(|u|,|v|)
 *                                  (1 on the axes, about 1.143 on the diagonals), and there is no early 0.
 *
 * Build rules for bit-exactness (any host):
 *   - compile with -ffp-contract=off and without -ffast-math / -Ofast.  fmaf() below stands exactly where the arm64
 *     code has fmadd / fnmsub and nowhere else;
 *   - fmaf() must be a real fused multiply-add (x86-64: -mfma; the libm software fmaf is exact too, but slow);
 *   - sqrtf() and float division must be the IEEE correctly rounded ones (arm64 fsqrt/fdiv, x86-64 sqrtss/divss);
 *   - FLT_EVAL_METHOD 0 (no x87), round-to-nearest, no flush-to-zero / denormals-are-zero in the calling thread;
 *   - float -> int never sees a value outside the int range (see circ_cover; arm64 FCVTZS saturates and turns NaN
 *     into 0, x86 cvttss2si does not).
 * No NaN payload or NaN sign reaches a pixel: every NaN ends in a compare or in the conversion, so the different
 * default NaNs of arm64 and x86 do not matter.
 * Compared against the real code bytes run natively on arm64 (0 mismatches).
 */
#ifndef SAMPLER_CIRCLE_MODELS_H
#define SAMPLER_CIRCLE_MODELS_H
#include <math.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(void*) == 8, "SamplerData holds 64-bit pointers at +0x10..+0x2f");
_Static_assert(sizeof(float) == 4, "IEEE binary32 float expected");

/* Literals of circle_sampler<false,true>: ldr s, [adrp page + 0x4ec..0x4fc] = 27.2 cache 0x1c3aa94ec..0x1c3aa94fc
 * (the five literals the code loads). */
#define CIRC_C0 (-0x1.93f822p+1f) /* 0xc049fc11  -3.15601   @0x1c3aa94ec */
#define CIRC_C1 ( 0x1.da23c0p-1f) /* 0x3f6d11e0   0.926054  @0x1c3aa94f0 */
#define CIRC_C2 ( 0x1.d21380p+1f) /* 0x406909c0   3.64122   @0x1c3aa94f4 */
#define CIRC_C3 (-0x1.449d9ep+0f) /* 0xbfa24ecf  -1.26803   @0x1c3aa94f8 */
#define CIRC_C4 (-0x1.12f9cap-2f) /* 0xbe897ce5  -0.268531  @0x1c3aa94fc */

/* unaligned-safe loads */
static inline float circ_ldf(const void* p, size_t off) { float f; memcpy(&f, (const unsigned char*)p + off, 4); return f; }
static inline const unsigned char* circ_ldptr(const void* sd, size_t off) {
    const unsigned char* p; memcpy(&p, (const unsigned char*)sd + off, sizeof p); return p;
}
/* ldr w8,[x0,#8] ; lsl w8,w8,#1 ; add x,x,w8,uxtw #2 ; ldp s,s,[x,#0x20] : byte offset of the unit's (s, t) pair.
 * The doubling wraps at 32 bits, the result is zero-extended before it is scaled by 4. */
static inline size_t circ_st_offset(const void* sd) {
    uint32_t unit; memcpy(&unit, (const unsigned char*)sd + 0x08, 4);
    const uint32_t unit2 = unit << 1;
    return (size_t)0x20 + (size_t)unit2 * 4;
}

/* arm64 FCVTZS Wd, Sn : round toward zero, NaN -> 0, saturating to [INT32_MIN, INT32_MAX]   (-DCIRC_LITERAL only) */
static inline int32_t circ_fcvtzs32(float f) {
    if (f != f) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}

/* arm64 FMAXNM / FMINNM Sd, Sn, Sm (IEEE 754-2008 maxNum / minNum): one quiet NaN loses against a number, two NaNs
 * or any signalling NaN give a NaN, and -0 < +0.  The NaN that comes back is a quiet NaN whose payload is not
 * modelled.  Used by model_circle_sampler_ft only when built with -DCIRC_LITERAL (the default build uses a
 * two-select form that gives the same pixels); compared against the two instructions by the check either way. */
static inline uint32_t circ_bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static inline float circ_qnan(void) { const uint32_t b = 0x7fc00000u; float f; memcpy(&f, &b, 4); return f; }
static inline int circ_is_snan(float f) {
    const uint32_t b = circ_bits(f);
    return (b & 0x7fc00000u) == 0x7f800000u && (b & 0x003fffffu) != 0;
}
static inline float circ_fmaxnm(float a, float b) {
    if (circ_is_snan(a) || circ_is_snan(b)) return circ_qnan();
    if (a != a) return (b != b) ? circ_qnan() : b;
    if (b != b) return a;
    if (a == b) return (circ_bits(a) >> 31) ? b : a;       /* equal, or zeros of either sign: prefer +0 */
    return a > b ? a : b;
}
static inline float circ_fminnm(float a, float b) {
    if (circ_is_snan(a) || circ_is_snan(b)) return circ_qnan();
    if (a != a) return (b != b) ? circ_qnan() : b;
    if (b != b) return a;
    if (a == b) return (circ_bits(a) >> 31) ? a : b;       /* prefer -0 */
    return a < b ? a : b;
}

/* type == 5: clamp (u, v) to the rectangle in SamplerData.  The four floats are loaded again for every pixel, as in
 * the code (the two ldp sit inside the loop), so a caller that changes them between pixels - or lets out[] overlap
 * them - is followed.  fcmp a,b ; fcsel a,b,mi  /  fcsel a,b,gt : an unordered compare keeps the coordinate, the
 * upper bound is applied first, so min > max ends on min. */
static inline void circ_clamp(const void* sd, float* u, float* v) {
    const float max_u = circ_ldf(sd, 0x5c), max_v = circ_ldf(sd, 0x60);    /* ldp s, s, [x0, #0x5c] */
    const float min_u = circ_ldf(sd, 0x54), min_v = circ_ldf(sd, 0x58);    /* ldp s, s, [x0, #0x54] */
    if (max_u < *u) *u = max_u;                                            /* fcmp max_u, u ; fcsel mi */
    if (min_u > *u) *u = min_u;                                            /* fcmp min_u, u ; fcsel gt */
    if (max_v < *v) *v = max_v;
    if (min_v > *v) *v = min_v;
}

/* The common tail: c is the distance from the pixel to the far side of the edge band, in (u, v) units.
 * fmul #255 ; fdiv fw ; fadd #0.5 ; fcvtzs ; bic w,w,w,asr #31 ; cmp #0xff ; csel lt ; mul #0x01010101
 * Two forms of the last steps, both compared against the real code (the check builds either one):
 *   -DCIRC_LITERAL : the instructions as they are, convert (saturating) and then clamp the integer to 0..255;
 *   default        : clamp the float to [0, 255] first and convert then.  The same value for every float:
 *                    truncation is monotonic and maps 0 to 0 and 255 to 255, so clamping before or after it agrees
 *                    for every number including the infinities and everything FCVTZS saturates; a NaN fails
 *                    "c > 0" and becomes 0, which is what FCVTZS makes of it.  This form has no branch and never
 *                    converts a value outside the int range (x86 cvttss2si is safe on it). */
static inline uint32_t circ_cover(float c, float fw) {
    c = c * 255.0f;
    c = c / fw;
    c = c + 0.5f;
#ifdef CIRC_LITERAL
    int32_t iv = circ_fcvtzs32(c);                         /* fcvtzs w, s */
    if (iv < 0) iv = 0;                                    /* bic w, w, w, asr #31 */
    if (iv > 255) iv = 255;                                /* cmp w, #0xff ; csel w, w, #0xff, lt */
    return (uint32_t)iv * 0x01010101u;
#else
    c = (c > 0.0f) ? c : 0.0f;                             /* NaN, -0 and negatives -> +0 */
    c = (c < 255.0f) ? c : 255.0f;
    return (uint32_t)(int32_t)c * 0x01010101u;
#endif
}

/* ------------------------------------------------------------------------------------------------------------------
 * circle_sampler<false,false>   (02, 73 instructions)
 * Per pixel:  (u, v) = (s, t), clamped to the rectangle when type == 5
 *             fw = max(|E.s| + |dP.s|, |E.t| + |dP.t|)            footprint of one pixel in (u, v), "gt" select
 *             r2 = u*u + v*v                                      u*u rounded, then fused with v*v
 *             r2 <  1 - fw  -> 0xffffffff
 *             r2 >  1 + fw  -> 0
 *             otherwise     -> k = clamp(trunc(((fw*0.5 + 1) - sqrt(r2)) * 255 / fw + 0.5), 0, 255), k * 0x01010101
 *             then s += dP.s, t += dP.t, E.s += dE.s, E.t += dE.t   (running sums, in single precision)
 * Reads: sd +0x08 +0x10..+0x30 (+0x54..+0x63 when type == 5); P, dP, E, dE each at 0x20 + 8*unit, 8 bytes.
 */
static inline void model_circle_sampler_ff(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;                                                /* cbz w1 */
    const size_t o = circ_st_offset(sd);
    const unsigned char* const P = circ_ldptr(sd, 0x10), * const dP = circ_ldptr(sd, 0x18);
    const unsigned char* const E = circ_ldptr(sd, 0x20), * const dE = circ_ldptr(sd, 0x28);
    const float ds = circ_ldf(dP, o), dt = circ_ldf(dP, o + 4);        /* s0, s1 */
    const float des = circ_ldf(dE, o), det = circ_ldf(dE, o + 4);      /* s2, s3 */
    float es = circ_ldf(E, o), et = circ_ldf(E, o + 4);                /* s5, s4 */
    float s = circ_ldf(P, o), t = circ_ldf(P, o + 4);                  /* s7, s6 */
    const float ads = fabsf(ds), adt = fabsf(dt);                      /* s16, s17 */
    const uint8_t type = *((const unsigned char*)sd + 0x30);           /* ldrb w8, [x0, #0x30] */
    do {
        float u = s, v = t;                                            /* mov v21, v7 ; mov v22, v6 */
        if (type == 5) circ_clamp(sd, &u, &v);
        const float fu = fabsf(es) + ads;                              /* fabs s23,s5 ; fadd s23,s23,s16 */
        const float fv = fabsf(et) + adt;                              /* fabs s24,s4 ; fadd s24,s24,s17 */
        const float fw = (fu > fv) ? fu : fv;                          /* fcmp s23,s24 ; fcsel s23,s23,s24,gt */
        const float uu = u * u;                                        /* fmul s21,s21,s21 */
        const float r2 = fmaf(v, v, uu);                               /* fmadd s21,s22,s22,s21 */
        const float inner = 1.0f - fw;                                 /* fsub s22,s18,s23 */
        uint32_t px;
        if (r2 < inner) {                                              /* fcmp ; b.pl skips (NaN is not inside) */
            px = 0xffffffffu;
        } else {
            const float outer = fw + 1.0f;                             /* fadd s22,s23,s18 */
            if (r2 > outer) {                                          /* fcmp ; b.le computes (NaN computes) */
                px = 0;
            } else {
                const float r = sqrtf(r2);                             /* fsqrt s21,s21 */
                const float h = fmaf(fw, 0.5f, 1.0f);                  /* fmadd s22,s23,s19,s18 */
                px = circ_cover(h - r, fw);                            /* fsub s21,s22,s21 ; tail */
            }
        }
        s = s + ds; t = t + dt; es = es + des; et = et + det;          /* fadd s7 / s6 / s5 / s4 */
        *out++ = px;                                                   /* str w11, [x2], #4 */
    } while (--n);
}

/* ------------------------------------------------------------------------------------------------------------------
 * circle_sampler<true,false>   (03, 81 instructions)
 * Per pixel:  iw = 1 / w ; (u, v) = (s*iw, t*iw), clamped to the rectangle when type == 5
 *             fw = max(|E.s*iw| + |iw*dP.s|, |iw*dP.t| + |E.t*iw|)
 *             r2 = v*v + u*u                                      v*v rounded, then fused with u*u (the other
 *                                                                 way round than in <false,*>)
 *             the same three cases as <false,false>
 *             then w += dP.w, s += dP.s, t += dP.t, E.s += dE.s, E.t += dE.t
 * Reads: as <false,false>, plus P and dP at byte offset 0x0c (w and its step).  E and dE are not read at 0x0c.
 */
static inline void model_circle_sampler_tf(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;                                                /* cbz w1 */
    const size_t o = circ_st_offset(sd);
    const unsigned char* const P = circ_ldptr(sd, 0x10), * const dP = circ_ldptr(sd, 0x18);
    const unsigned char* const E = circ_ldptr(sd, 0x20), * const dE = circ_ldptr(sd, 0x28);
    const float ds = circ_ldf(dP, o), dt = circ_ldf(dP, o + 4);        /* s0, s1 */
    const float des = circ_ldf(dE, o), det = circ_ldf(dE, o + 4);      /* s2, s3 */
    const float dw = circ_ldf(dP, 0xc);                                /* s4 */
    float w = circ_ldf(P, 0xc);                                        /* s5 */
    float es = circ_ldf(E, o), et = circ_ldf(E, o + 4);                /* s7, s6 */
    float s = circ_ldf(P, o), t = circ_ldf(P, o + 4);                  /* s17, s16 */
    const uint8_t type = *((const unsigned char*)sd + 0x30);
    do {
        const float iw = 1.0f / w;                                     /* fdiv s22,s18,s5 */
        float u = s * iw, v = t * iw;                                  /* fmul s21,s17,s22 ; fmul s20,s16,s22 */
        if (type == 5) circ_clamp(sd, &u, &v);
        const float a0 = iw * ds;                                      /* fmul s23,s22,s0 */
        const float a1 = es * iw;                                      /* fmul s24,s7,s22 */
        const float a2 = iw * dt;                                      /* fmul s25,s22,s1 */
        const float a3 = et * iw;                                      /* fmul s22,s6,s22 */
        const float fu = fabsf(a1) + fabsf(a0);                        /* fadd s23,s24,s23 */
        const float fv = fabsf(a2) + fabsf(a3);                        /* fadd s22,s24,s22 */
        const float fw = (fu > fv) ? fu : fv;                          /* fcmp s23,s22 ; fcsel s22,s23,s22,gt */
        const float vv = v * v;                                        /* fmul s20,s20,s20 */
        const float r2 = fmaf(u, u, vv);                               /* fmadd s20,s21,s21,s20 */
        const float inner = 1.0f - fw;                                 /* fsub s21,s18,s22 */
        uint32_t px;
        if (r2 < inner) {
            px = 0xffffffffu;
        } else {
            const float outer = fw + 1.0f;                             /* fadd s21,s22,s18 */
            if (r2 > outer) {
                px = 0;
            } else {
                const float r = sqrtf(r2);                             /* fsqrt s20,s20 */
                const float h = fmaf(fw, 0.5f, 1.0f);                  /* fmadd s21,s22,s19,s18 */
                px = circ_cover(h - r, fw);
            }
        }
        w = w + dw; s = s + ds; t = t + dt; es = es + des;             /* fadd s5 / s17 / s16 / s7 */
        *out++ = px;                                                   /* str w12, [x2], #4 */
        et = et + det;                                                 /* fadd s6 */
    } while (--n);
}

/* ------------------------------------------------------------------------------------------------------------------
 * circle_sampler<false,true>   (04, 92 instructions)
 * Per pixel:  (u, v), fw and r2 exactly as <false,false>
 *             r2 < 1 - fw -> 0xffffffff
 *             otherwise   -> q  = min(|u|,|v|) / max(|u|,|v|)     (FMINNM / FMAXNM), q > 1 -> 1
 *                            p  = (((q*C1 + C0)*q + C2)*q + C3)*q + C4          four fused steps
 *                            d  = 1 / (q*q*p + 1)                 q*q rounded, then fused; the edge radius
 *                            k  = clamp(trunc(((fw*0.5 - sqrt(r2)) + d) * 255 / fw + 0.5), 0, 255), k * 0x01010101
 *             (no "outside" shortcut: far pixels reach 0 through the clamp; u == v == 0 with fw >= 1 gives
 *              q = 0/0 = NaN and therefore 0)
 * Reads: exactly what <false,false> reads.
 */
static inline void model_circle_sampler_ft(const void* sd, uint32_t n, uint32_t* out, uint32_t arg3) {
    (void)arg3;
    if (n == 0) return;                                                /* cbz w1 */
    const size_t o = circ_st_offset(sd);
    const unsigned char* const P = circ_ldptr(sd, 0x10), * const dP = circ_ldptr(sd, 0x18);
    const unsigned char* const E = circ_ldptr(sd, 0x20), * const dE = circ_ldptr(sd, 0x28);
    const float ds = circ_ldf(dP, o), dt = circ_ldf(dP, o + 4);        /* s0, s1 */
    const float des = circ_ldf(dE, o), det = circ_ldf(dE, o + 4);      /* s2, s3 */
    float es = circ_ldf(E, o), et = circ_ldf(E, o + 4);                /* s5, s4 */
    float s = circ_ldf(P, o), t = circ_ldf(P, o + 4);                  /* s7, s6 */
    const float ads = fabsf(ds), adt = fabsf(dt);                      /* s16, s17 */
    const uint8_t type = *((const unsigned char*)sd + 0x30);
    do {
        float u = s, v = t;                                            /* mov v23, v7 ; mov v25, v6 */
        if (type == 5) circ_clamp(sd, &u, &v);
        const float fu = fabsf(es) + ads;                              /* fabs s24,s5 ; fadd s24,s24,s16 */
        const float fv = fabsf(et) + adt;                              /* fabs s26,s4 ; fadd s26,s26,s17 */
        const float fw = (fu > fv) ? fu : fv;                          /* fcmp s24,s26 ; fcsel s24,s24,s26,gt */
        const float uu = u * u;                                        /* fmul s26,s23,s23 */
        const float r2 = fmaf(v, v, uu);                               /* fmadd s26,s25,s25,s26 */
        const float inner = 1.0f - fw;                                 /* fsub s27,s18,s24 */
        uint32_t px;
        if (r2 < inner) {                                              /* fcmp ; b.pl skips */
            px = 0xffffffffu;
        } else {
            const float av = fabsf(v), au = fabsf(u);                  /* fabs s25,s25 ; fabs s23,s23 */
            const float r = sqrtf(r2);                                 /* fsqrt s26,s26 */
#ifdef CIRC_LITERAL
            const float hi = circ_fmaxnm(au, av);                      /* fmaxnm s27,s23,s25 */
            const float lo = circ_fminnm(au, av);                      /* fminnm s23,s23,s25 */
#else
            /* The same for two numbers (au and av come out of fabs: there is no -0 to order).  When one of them
             * is a NaN the instructions return the other operand and this form may return the NaN, but then r2
             * and r are NaN already and the pixel is 0 whatever q and d are (NaN + d is NaN). */
            const float hi = (au > av) ? au : av;
            const float lo = (au > av) ? av : au;
#endif
            float q = lo / hi;                                         /* fdiv s23,s23,s27 */
            if (q > 1.0f) q = 1.0f;                                    /* fcmp s23,s18 ; fcsel s23,s18,s23,gt */
            float p = fmaf(q, CIRC_C1, CIRC_C0);                       /* fmadd s25,s23,s20,s19 */
            p = fmaf(p, q, CIRC_C2);                                   /* fmadd s25,s25,s23,s21 */
            p = fmaf(p, q, CIRC_C3);                                   /* fmadd s25,s25,s23,s27 */
            p = fmaf(p, q, CIRC_C4);                                   /* fmadd s25,s25,s23,s27 */
            const float qq = q * q;                                    /* fmul s23,s23,s23 */
            float d = fmaf(qq, p, 1.0f);                               /* fmadd s23,s23,s25,s18 */
            d = 1.0f / d;                                              /* fdiv s23,s18,s23 */
            const float e = fmaf(fw, 0.5f, -r);                        /* fnmsub s25,s24,s22,s26 = fw*0.5 - r */
            px = circ_cover(e + d, fw);                                /* fadd s23,s25,s23 ; tail */
        }
        s = s + ds; t = t + dt; es = es + des; et = et + det;          /* fadd s7 / s6 / s5 / s4 */
        *out++ = px;                                                   /* str w14, [x2], #4 */
    } while (--n);
}
#endif
