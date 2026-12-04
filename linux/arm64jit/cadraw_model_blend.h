/* Exact C models of two hot leaf functions of the iOS simulator CoreAnimation software renderer, written from their
 * arm64 code and compared with the real code bytes of every local simulator runtime run natively.
 *
 *   A. vImage  vAlpha_Blend_Premultiplied_BGRA_8888_CV_vec   (local symbol; the kernel that the exported
 *      vImagePremultipliedAlphaBlend_BGRA8888 tail-calls, or reaches through dispatch_apply_f + Do_...)
 *   B. QuartzCore  CA::OGL::SW::Blend::Mode<CA::OGL::SW::Blend::Min, false>::blend
 *
 * Pixel format: 32-bit little-endian words 0xAARRGGBB (BGRA in memory).  Neither function assumes premultiplied
 * input: every 32-bit pattern is accepted and the models reproduce the real output for all of them.
 * Self-contained: <stdint.h>, <stddef.h>, <string.h> (no floating point is involved).  C11, no UB: loads and
 * stores go through memcpy (rows may be unaligned when rowBytes is not a multiple of 4), all arithmetic is unsigned
 * and stays below 2^32.
 */
#ifndef CADRAW_MODEL_BLEND_H
#define CADRAW_MODEL_BLEND_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ------------------------------------------------------------------------------------------------------------------
 * A.  long vAlpha_Blend_Premultiplied_BGRA_8888_CV_vec(const vImage_Buffer *top    x0,
 *                                                     const vImage_Buffer *bottom x1,
 *                                                     const vImage_Buffer *dest   x2,
 *                                                     vImage_Flags flags          w3)   -> x0
 * vImage_Buffer (32 bytes): +0 void *data, +8 vImagePixelCount height, +16 vImagePixelCount width, +24 size_t rowBytes.
 * Reads: top->data, top->rowBytes, bottom->data, bottom->rowBytes, dest->data/height/width/rowBytes.  The top and
 * bottom height/width are NOT read (the exported function checks them).  flags (w3) is not read.
 * Writes: for each row y < dest->height, bytes [0, 4*dest->width) of dest->data + y*dest->rowBytes; nothing else.
 * Returns 0 (kvImageNoError) always, also for height 0 / width 0.  No calls, no stack use beyond saved x19..x24.
 *
 * Per row, pixels [0, width & ~7) go through an 8-pixel NEON form V, the rest through form S (a 4-pixel NEON loop,
 * used only when (dest - top) and (dest - bottom) as unsigned row-pointer differences are >= 16, and a scalar loop;
 * both compute S).  Per byte c of the 4 (B, G, R, A; At = top alpha byte, t/b = top/bottom byte):
 *   V: x = ((b*At + 128) * 257) >> 16 ;  out = min(255, t + ((b - x) & 0xff))        mla.8h; umull 0x0101; uqadd.16b
 *   S: out = min(255, (((255 - At)*b + 255*t) * 257 + 0x8080) >> 16)
 * V and S are computed differently but are the same function of (t, b, At): blend_vimage_V == blend_vimage_S for all
 * 2^24 byte inputs (checked exhaustively).  Both are kept here to mirror the code; a host version may use either.
 * Each 8-pixel group loads top and bottom completely before it stores, scalar and 4-pixel forms load each pixel before
 * storing it: exact aliasing (dest->data == top->data or == bottom->data with the same rowBytes) is reproduced.
 */
typedef struct { void *data; unsigned long height, width; size_t rowBytes; } blend_vImage_Buffer;

static inline uint32_t blend_vimage_V(uint32_t top, uint32_t bot) {
    const uint32_t At = top >> 24; uint32_t out = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const uint32_t t = (top >> sh) & 0xff, b = (bot >> sh) & 0xff;
        const uint32_t x = ((b * At + 128) * 257) >> 16;              /* b*At+128 <= 65153: fits the 16-bit lane */
        uint32_t r = t + ((b - x) & 0xff);                             /* sub.16b wraps per byte, uqadd.16b saturates */
        if (r > 255) r = 255;
        out |= r << sh;
    }
    return out;
}
static inline uint32_t blend_vimage_S(uint32_t top, uint32_t bot) {
    const uint32_t At = top >> 24, k = At ^ 0xff; uint32_t out = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const uint32_t t = (top >> sh) & 0xff, b = (bot >> sh) & 0xff;
        uint32_t r = ((k * b + 255 * t) * 257 + 0x8080) >> 16;         /* <= 0x1fd92ff: no 32-bit wrap */
        if (r > 255) r = 255;                                          /* cmp #0xff ; csel lo / umin */
        out |= r << sh;
    }
    return out;
}
static inline long blend_vAlpha_Blend_Premultiplied_BGRA_8888_CV_vec(const blend_vImage_Buffer *top,
                                                                     const blend_vImage_Buffer *bottom,
                                                                     const blend_vImage_Buffer *dest, uint32_t flags) {
    (void)flags;
    const unsigned long h = dest->height, w = dest->width;
    const uint8_t *tp = (const uint8_t *)top->data, *bp = (const uint8_t *)bottom->data;
    uint8_t *dp = (uint8_t *)dest->data;
    for (unsigned long y = 0; y < h; y++) {
        unsigned long x = 0;
        for (; x + 8 <= w; x += 8) {
            uint32_t t[8], b[8], o[8];
            memcpy(t, tp + 4 * x, 32); memcpy(b, bp + 4 * x, 32);
            for (int i = 0; i < 8; i++) o[i] = blend_vimage_V(t[i], b[i]);
            memcpy(dp + 4 * x, o, 32);
        }
        for (; x < w; x++) {
            uint32_t t, b, o;
            memcpy(&t, tp + 4 * x, 4); memcpy(&b, bp + 4 * x, 4);
            o = blend_vimage_S(t, b); memcpy(dp + 4 * x, &o, 4);
        }
        /* the real code advances the three row pointers by rowBytes after each row (64-bit adds); not after the last */
        if (y + 1 == h) break;
        tp += top->rowBytes; bp += bottom->rowBytes; dp += dest->rowBytes;
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------------------------------
 * B.  void CA::OGL::SW::Blend::Mode<CA::OGL::SW::Blend::Min, false>::blend(unsigned int *dst      x0,
 *                                                                          unsigned int const *a  x1,
 *                                                                          unsigned int const *b  x2,
 *                                                                          unsigned long n        x3,
 *                                                                          unsigned int const *m  x4)
 * Reads a[0..n) and b[0..n) (one word each per step, then stores dst[i]); m (x4) is not read.  Writes dst[0..n).
 * No return value, no calls, no stack.  Per pixel, per byte (A, R, G, B alike):  dst = min(a, b)  (unsigned).
 * 18.x builds do R and G with umin.2s after ushl by literal shifts {-16,-8} / {16,8}, A and B with cmp/csel; 26.4 /
 * 27.0 do all four with cmp/csel.  Same result.  No alignment requirement (ldr w / str w; the model uses memcpy).
 * dst == a or dst == b (exactly) is reproduced; partial overlap is not covered.
 */
static inline uint32_t blend_min_px(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int sh = 0; sh < 32; sh += 8) {
        const uint32_t x = (a >> sh) & 0xff, y = (b >> sh) & 0xff;
        out |= (y < x ? y : x) << sh;                                  /* cmp b_c, a_c ; csel b_c, a_c, lo */
    }
    return out;
}
static inline void blend_Mode_Min_false_blend(uint32_t *dst, const uint32_t *a, const uint32_t *b, unsigned long n,
                                              const uint32_t *m) {
    (void)m;
    for (unsigned long i = 0; i < n; i++) {
        uint32_t x, y, o;
        memcpy(&y, b + i, 4); memcpy(&x, a + i, 4);
        o = blend_min_px(x, y);
        memcpy(dst + i, &o, 4);
    }
}
#endif
