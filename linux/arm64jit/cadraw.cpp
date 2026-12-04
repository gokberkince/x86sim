// libarm64jit Speed 36: CoreAnimation's software renderer, its hottest per-pixel functions as host code.
//
// Without a GPU the render server (backboardd) draws every frame with QuartzCore's software renderer, CA::OGL::SW,
// and that renderer is guest code: scalar arm64 loops of 15 to 200 instructions a pixel, translated like everything
// else. A drag in Settings on a 3x phone spends over half of the render server's time in the image samplers and a
// tenth in the vibrancy colour matrix; one pass of that matrix over a 1206x2622 frame cost about 290 ms as translated
// code (92 ns a pixel) where the same arithmetic as AVX2 code costs 9 ms. The functions listed in cadraw_host.h are
// replaced by host code (cadraw_kernels.c and the models it includes) that gives bit-identical pixels.
//
// How a function is replaced: like astc.cpp and lzfse.cpp, its first instruction reads as "svc #n" (MemoryReadCode;
// guest memory is not written, the ahead-of-time builder translates the same word). The handler does the whole call
// and returns to the caller, or declines: then the replaced first instruction is emulated and the guest's own code
// runs. It declines when the host does not report AVX2 and FMA (a fused multiply-add is needed for the same bits),
// when a host form does not reproduce the answers the real arm64 function gave (a self-test on first use), for a
// span whose coordinate function calls into libm, and with X86SIM_A64_CADRAW=0.
//
// How a function is found: these are internal functions without exported names, at other addresses and often
// in another arrangement of instructions in every OS build. Each arrangement is described by its first instruction,
// its length and two hashes over all of its instruction words, with the parts that move between builds masked (the
// page of an adrp, the page offset of the load that uses it, calls out of the function); the table holds none of the
// code. The text of QuartzCore and of vImage is searched for them once, when the process first translates code there. An arrangement is taken only if it occurs exactly once and the literals it loads have the expected
// values. Only arrangements whose real code was run natively on arm64 against the host form, and gave the same
// pixels, are in the table (cadraw_patterns.inc names the runtimes); any other build keeps the guest's code.
//
// X86SIM_A64_CADRAW=verify (a debugging mode; use a translation cache directory of its own): the host form computes
// into a side buffer, the guest's code runs, and at the function's return the two are compared. Calls whose pixels
// differ are logged with the first differing pixel.
// X86SIM_A64_HOST_ASSUME=avx2: use the host forms on a host that executes AVX2 and FMA but does not report them
// (Rosetta in a Linux VM on Apple silicon).
#include "a64.h"
#include "cadraw_host.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>

namespace a64 {

namespace {
struct Literal { uint16_t adrp, use; uint8_t bytes; u64 value; };  // instruction indexes of the adrp and of the load, and the value
struct Mask { uint16_t index; u32 mask; };  // an instruction with a part that moves between builds: the bits that stay
#include "cadraw_patterns.inc"

// One arrangement of a function's code. It is described without the code itself: its first instruction (a cbz with no
// moving part), its length and two hashes over all of its instruction words after masking.
struct Fn {
    int id;  // CADRAW_FN_*: several arrangements of one function share it
    u32 first;
    size_t count;
    u64 hash_a, hash_b;
    const Mask *masks;
    size_t nmasks;
    const Literal *literals;
    size_t nliterals;
    const uint16_t *rets;
    size_t nrets;
    u64 entry = 0;  // 0: this arrangement is not in this runtime
    std::atomic<u64> native{0}, declined{0}, pixels{0}, verified{0}, mismatched{0};
};
#define CADRAW_FN(id, first, count, hash_a, hash_b, masks, nmasks, literals, nliterals, rets, nrets) \
    {CADRAW_FN_##id, first, count, hash_a, hash_b, masks, nmasks, literals, nliterals, rets, nrets},
Fn g_fns[] = {CADRAW_PATTERNS(CADRAW_FN)};
#undef CADRAW_FN
constexpr size_t kFns = sizeof g_fns / sizeof g_fns[0];

struct Range { u64 lo, hi; };
Range g_text[2];  // __TEXT of QuartzCore and of vImage in this runtime's cache
bool in_text(u64 a) { return a - g_text[0].lo < g_text[0].hi - g_text[0].lo || a - g_text[1].lo < g_text[1].hi - g_text[1].lo; }
std::once_flag g_scan_once, g_host_once;
std::atomic<bool> g_scanned{false};

int mode() {  // 0 off, 1 native, 2 verify
    static const int m = [] {
        const char *e = getenv("X86SIM_A64_CADRAW");
        if (!e) return 1;
        if (!strcmp(e, "verify")) return 2;
        return atoi(e) == 0 ? 0 : 1;
    }();
    return m;
}

// The first instruction of a function here is one of three kinds. When the handler declines a call it is emulated and
// the guest goes on at the next instruction, or where a cbz branched to.
bool is_cbz(u32 w) { return (w & 0x7e000000u) == 0x34000000u; }       // cbz / cbnz
bool is_ldr64(u32 w) { return (w & 0xffc00000u) == 0xf9400000u; }     // ldr xt, [xn, #imm]
bool is_stp_push(u32 w) { return (w & 0xffc003e0u) == 0xa98003e0u; }  // stp xt, xt2, [sp, #-imm]!
bool entry_supported(u32 w) { return is_cbz(w) || is_ldr64(w) || is_stp_push(w); }
void emulate_entry(GuestThread &t, u64 entry) {
    const u32 w = GuestThread::rd<u32>(entry);
    if (is_cbz(w)) {
        const u64 reg = (w & 31) == 31 ? 0 : t.x(w & 31);  // register 31 is the zero register here
        const u64 v = (w >> 31) ? reg : (reg & 0xffffffffull);
        const bool zero = v == 0, on_nonzero = (w >> 24) & 1;
        if (zero != on_nonzero) t.jit->SetPC(entry + (u64)((int64_t)((int32_t)(w << 8) >> 13) * 4));
        return;
    }
    if (is_ldr64(w)) {  // the base register 31 is the stack pointer, which is what x(31) gives
        const u64 v = GuestThread::rd<u64>(t.x((w >> 5) & 31) + ((w >> 10) & 0xfff) * 8);
        if ((w & 31) != 31) t.set_x(w & 31, v);
        return;
    }
    if (!is_stp_push(w)) die("cadraw: the translation of %#lx was made by a build with another table; its first instruction %08x cannot be continued here", (unsigned long)entry, w);
    const u64 sp = t.sp() + (u64)((int64_t)((int32_t)(w << 10) >> 25) * 8);  // the 7-bit offset, in 8-byte steps
    GuestThread::wr<u64>(sp, (w & 31) == 31 ? 0 : t.x(w & 31));
    GuestThread::wr<u64>(sp + 8, ((w >> 10) & 31) == 31 ? 0 : t.x((w >> 10) & 31));
    t.jit->SetSP(sp);
}

u64 literal_address(u64 entry, const Literal &l) {
    const u32 a = GuestThread::rd<u32>(entry + 4 * l.adrp), u = GuestThread::rd<u32>(entry + 4 * l.use);
    const int64_t pages = (int64_t)((int32_t)((((a >> 5) & 0x7ffff) << 2 | ((a >> 29) & 3)) << 11) >> 11);
    const u64 scale = (u & 0x04000000u) && (u & 0x00800000u) ? 16 : 1ull << (u >> 30);  // SIMD 128-bit, else by size field
    return ((entry + 4 * l.adrp) & ~0xfffull) + (u64)(pages << 12) + ((u >> 10) & 0xfff) * scale;
}

void scan() {
    timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    std::vector<u32> firsts;  // the distinct first instructions, sorted: most words of the text are none of them
    for (const Fn &f : g_fns) firsts.push_back(f.first);
    std::sort(firsts.begin(), firsts.end());
    firsts.erase(std::unique(firsts.begin(), firsts.end()), firsts.end());
    u64 hit[kFns]{};
    int hits[kFns]{};
    size_t words = 0;
    for (const Range &r : g_text) {
        const u32 *text = (const u32 *)r.lo;
        const size_t n = (r.hi - r.lo) / 4;
        words += n;
        for (size_t i = 0; i < n; i++) {
            const u32 w = text[i];
            if (!std::binary_search(firsts.begin(), firsts.end(), w)) continue;
            for (size_t k = 0; k < kFns; k++) {
                const Fn &f = g_fns[k];
                if (w != f.first || i + f.count > n) continue;
                u64 a = 0xcbf29ce484222325ull, b = 0x9e3779b97f4a7c15ull;  // as mkpatterns.py computes them
                for (size_t j = 0, m = 0; j < f.count; j++) {
                    u32 v = text[i + j];
                    if (m < f.nmasks && f.masks[m].index == j) v &= f.masks[m++].mask;
                    a = (a ^ v) * 0x100000001b3ull;
                    b = ((b << 23 | b >> 41) ^ v) * 0xff51afd7ed558ccdull;
                }
                if (a == f.hash_a && b == f.hash_b) { hit[k] = r.lo + 4 * i; hits[k]++; }
            }
        }
    }
    bool found[CADRAW_FN_COUNT]{};
    for (size_t k = 0; k < kFns; k++) {
        Fn &f = g_fns[k];
        if (!entry_supported(f.first)) { logf("cadraw: %s: first instruction %08x cannot be emulated; not replaced", cadraw_host_name(f.id), f.first); continue; }
        if (hits[k] != 1) {
            if (hits[k] > 1) logf("cadraw: %s: %d places match one arrangement; not replaced", cadraw_host_name(f.id), hits[k]);
            continue;
        }
        bool ok = true;
        for (size_t j = 0; j < f.nliterals && ok; j++) {
            const u64 at = literal_address(hit[k], f.literals[j]);
            u64 v = 0;
            memcpy(&v, (const void *)at, f.literals[j].bytes);
            if (v != f.literals[j].value) {
                logf("cadraw: %s at %#lx: literal at %#lx is %#lx, expected %#lx; not replaced", cadraw_host_name(f.id), (unsigned long)hit[k],
                     (unsigned long)at, (unsigned long)v, (unsigned long)f.literals[j].value);
                ok = false;
            }
        }
        if (ok && found[f.id]) { logf("cadraw: %s: two arrangements match; the second is not replaced", cadraw_host_name(f.id)); ok = false; }
        if (ok) { f.entry = hit[k]; found[f.id] = true; }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (getenv("X86SIM_A64_STATS")) {
        int n = 0;
        for (int id = 0; id < CADRAW_FN_COUNT; id++) {
            n += found[id];
            if (!found[id]) logf("cadraw: %s: no known arrangement of it in this runtime; its own code is used", cadraw_host_name(id));
        }
        logf("cadraw: %d of %d functions found; searched %zu words in %.1f ms", n, (int)CADRAW_FN_COUNT, words,
             (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
    }
    g_scanned.store(true, std::memory_order_release);
}

// ---- the host forms -----------------------------------------------------------------------------------------------
bool g_host_ok[CADRAW_FN_COUNT];  // false: no usable host form of that function

void choose_host_forms() {
    __builtin_cpu_init();
    bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (const char *e = getenv("X86SIM_A64_HOST_ASSUME"); e && strstr(e, "avx2")) avx2 = true;
    if (!avx2) { logf("cadraw: this CPU does not report AVX2 and FMA; the renderer's own code is used"); return; }
    int failed = 0;
    for (int id = 0; id < CADRAW_FN_COUNT; id++) {
        g_host_ok[id] = cadraw_host_selftest(id);
        if (!g_host_ok[id]) {
            failed++;
            logf("cadraw: the host form of %s does not reproduce the real function's pixels on this host; its own code is used", cadraw_host_name(id));
        }
    }
    if (getenv("X86SIM_A64_STATS")) logf("cadraw: host forms self-test: %d of %d passed", (int)CADRAW_FN_COUNT - failed, (int)CADRAW_FN_COUNT);
}

bool shifted_overlap(const void *a, size_t na, const void *b, size_t nb) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x != y && x < y + nb && y < x + na;
}
// How many pixels this call writes (where the count is differs by function).
u64 count_of(GuestThread &t, const Fn &f) {
    if (f.id < CADRAW_FN_SAMPLERS) return t.x(1) & 0xffffffffull;
    if (f.id == CADRAW_FN_TEX_MIX) return t.x(4);
    if (f.id == CADRAW_FN_BLEND_MIN) return t.x(3);
    if (f.id == CADRAW_FN_VBLEND) {  // x2: the destination vImage_Buffer {data, height, width, rowBytes}
        const u64 dest = t.x(2) & GuestThread::kTbi;
        return GuestThread::rd<u64>(dest + 8) == 1 ? GuestThread::rd<u64>(dest + 16) : 0;
    }
    return t.x(2);
}
// One call. `into`: where the pixels go instead of the call's own destination (verify). dst and n say what the
// function writes. False: the host form does not take this call.
struct Call { u32 *dst = nullptr; size_t n = 0; };
bool run(GuestThread &t, const Fn &f, u32 *into, Call &c) {
    constexpr u64 kTbi = GuestThread::kTbi;
    if (!g_host_ok[f.id]) return false;
    c.n = count_of(t, f);
    if (f.id < CADRAW_FN_SAMPLERS) {  // x0 SamplerData, w1 n, x2 out
        const void *sd = (const void *)(t.x(0) & kTbi);
        c.dst = (u32 *)(t.x(2) & kTbi);
        if (c.n == 0) return true;  // nothing is read then, as in the function itself
        if (cadraw_host_sampler_declines(f.id, sd)) return false;
        cadraw_host_sampler(f.id, sd, (u32)c.n, into ? into : c.dst);
        return true;
    }
    if (f.id == CADRAW_FN_TEX_MIX) {  // x0 dst, x1 a, x2 b, x3 mask, x4 n
        c.dst = (u32 *)(t.x(0) & kTbi);
        const u32 *a = (const u32 *)(t.x(1) & kTbi), *b = (const u32 *)(t.x(2) & kTbi), *mask = (const u32 *)(t.x(3) & kTbi);
        // verify: the same pixels as an in-place run unless an input overlaps the output at another offset
        if (into && (shifted_overlap(c.dst, c.n * 4, a, c.n * 4) || shifted_overlap(c.dst, c.n * 4, b, c.n * 4) ||
                     shifted_overlap(c.dst, c.n * 4, mask, c.n * 4))) return false;
        cadraw_host_tex_mix(into ? into : c.dst, a, b, mask, c.n);
        return true;
    }
    if (f.id == CADRAW_FN_BLEND_MIN) {  // x0 dst, x1 a, x2 b, x3 n
        c.dst = (u32 *)(t.x(0) & kTbi);
        const u32 *a = (const u32 *)(t.x(1) & kTbi), *b = (const u32 *)(t.x(2) & kTbi);
        if (shifted_overlap(c.dst, c.n * 4, a, c.n * 4) || shifted_overlap(c.dst, c.n * 4, b, c.n * 4)) return false;
        cadraw_host_blend_min(into ? into : c.dst, a, b, c.n);
        return true;
    }
    if (f.id == CADRAW_FN_VBLEND) {  // x0 top, x1 bottom, x2 dest: vImage_Buffer {data, height, width, rowBytes}
        const u64 top = t.x(0) & kTbi, bottom = t.x(1) & kTbi, dest = t.x(2) & kTbi;
        // One row, as CoreAnimation's source-over blend passes it; anything else stays with the kernel's own code.
        if (GuestThread::rd<u64>(dest + 8) != 1) return false;
        c.dst = (u32 *)(GuestThread::rd<u64>(dest) & kTbi);
        const uint8_t *tp = (const uint8_t *)(GuestThread::rd<u64>(top) & kTbi), *bp = (const uint8_t *)(GuestThread::rd<u64>(bottom) & kTbi);
        if (shifted_overlap(c.dst, c.n * 4, tp, c.n * 4) || shifted_overlap(c.dst, c.n * 4, bp, c.n * 4)) return false;
        cadraw_host_vblend_row((uint8_t *)(into ? into : c.dst), tp, bp, c.n);
        return true;
    }
    // tex_color_matrix_4x4_bias: x0 dst, x1 src, x2 n, x3 matrix (20 floats)
    c.dst = (u32 *)(t.x(0) & kTbi);
    const u32 *src = (const u32 *)(t.x(1) & kTbi);
    const float *m = (const float *)(t.x(3) & kTbi);
    if (into && (shifted_overlap(c.dst, c.n * 4, src, c.n * 4) || shifted_overlap(c.dst, c.n * 4, m, 80) || (const void *)c.dst == (const void *)m)) return false;
    cadraw_host_tex_color_matrix(into ? into : c.dst, src, c.n, m);
    return true;
}

struct Pending { Fn *fn = nullptr; Call call; std::vector<u32> want; };
thread_local Pending t_pending;

void verify_at_return(GuestThread &t) {
    Pending &p = t_pending;
    if (p.fn) {
        Fn &f = *p.fn;
        f.verified++;
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < p.call.n; i++)
            if (p.call.dst[i] != p.want[i] && !bad++) first = i;
        if (bad && f.mismatched++ < 20)
            logf("cadraw verify: %s: %zu of %zu pixels differ, first at %zu: renderer %08x host %08x", cadraw_host_name(f.id), bad, p.call.n,
                 first, p.call.dst[first], p.want[first]);
        const u64 v = f.verified.load();
        if ((v & (v - 1)) == 0 && v >= 1024)  // 1024, 2048, 4096, ...
            logf("cadraw verify: %s: %lu calls compared, %lu with differences", cadraw_host_name(f.id), (unsigned long)v, (unsigned long)f.mismatched.load());
        p.fn = nullptr;
    }
    t.jit->SetPC(t.x(30));
}
}  // namespace

void cadraw_prepare(const std::string &cache_path) {
    cache_exports(cache_path, "/System/Library/Frameworks/QuartzCore.framework/QuartzCore", nullptr, &g_text[0].lo, &g_text[0].hi, false);
    cache_exports(cache_path, "/System/Library/Frameworks/Accelerate.framework/Frameworks/vImage.framework/vImage", nullptr, &g_text[1].lo,
                  &g_text[1].hi, false);
}

std::optional<u32> cadraw_read_code(u64 a) {
    if (!in_text(a)) return std::nullopt;
    if (!g_scanned.load(std::memory_order_acquire)) std::call_once(g_scan_once, scan);
    for (size_t i = 0; i < kFns; i++) {
        const Fn &f = g_fns[i];
        if (!f.entry || a - f.entry >= f.count * 4) continue;
        if (a == f.entry) return 0xd4000001u | (kCaDrawSvc << 5);
        if (mode() == 2)
            for (size_t k = 0; k < f.nrets; k++)
                if (a == f.entry + 4 * f.rets[k]) return 0xd4000001u | (kCaDrawRetSvc << 5);
        return std::nullopt;
    }
    return std::nullopt;
}

// at: the address of the svc, which is the function's entry (or one of its returns in the verify mode). The function
// is looked up by that address, not by a number in the svc: a translation kept from another build of this table
// (a persistent cache, an ahead-of-time image) then still reaches the right function, or none.
void cadraw_step(GuestThread &t, u32 swi, u64 at) {
    if (swi == kCaDrawRetSvc) { verify_at_return(t); return; }
    if (!g_scanned.load(std::memory_order_acquire)) std::call_once(g_scan_once, scan);  // code loaded from an image is never read here
    Fn *found = nullptr;
    for (Fn &g : g_fns)
        if (g.entry == at) { found = &g; break; }
    if (!found) { emulate_entry(t, at); return; }  // replaced by the build that translated it, not by this one
    Fn &f = *found;
    const int m = mode();
    if (m) {
        std::call_once(g_host_once, choose_host_forms);
        Call c;
        if (m == 1) {
            if (run(t, f, nullptr, c)) {
                if (f.native++ == 0) logf("cadraw: %s runs as host code", cadraw_host_name(f.id));
                f.pixels += c.n;
                if (f.id == CADRAW_FN_VBLEND) t.set_x(0, 0);  // the kernel returns kvImageNoError, always
                t.jit->SetPC(t.x(30));
                return;
            }
        } else {
            Pending &p = t_pending;
            const u64 n = count_of(t, f);
            p.fn = nullptr;
            if (n < (1u << 24)) {
                p.want.resize(n);
                if (run(t, f, p.want.data(), c)) { p.fn = &f; p.call = c; }
            }
        }
    }
    f.declined++;
    emulate_entry(t, f.entry);
}

void cadraw_stats() {
    for (const Fn &f : g_fns)
        if (f.native.load() || f.declined.load() || f.verified.load())
            logf("cadraw: %s: %lu calls as host code (%lu pixels), %lu left to the renderer, %lu compared, %lu with differences", cadraw_host_name(f.id),
                 (unsigned long)f.native.load(), (unsigned long)f.pixels.load(), (unsigned long)f.declined.load(),
                 (unsigned long)f.verified.load(), (unsigned long)f.mismatched.load());
}

}  // namespace a64
