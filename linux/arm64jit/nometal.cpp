// libarm64jit Speed 37: a device without Metal answers MTLCreateSystemDefaultDevice with nil at once.
//
// With Metal off (X86SIM_METAL=0: nothing serves com.apple.metal.simulator) the function still loads the simulator's
// Metal driver, makes a connection, asks launchd twice for a service that does not exist, and then returns nil.
// CoreAnimation's render server has no Metal context then, so it calls the function again for every frame it draws:
// about a tenth of the render thread's CPU time while a list scrolls, and two failed lookups in launchd for each call.
//
// The function's entry reads as "svc #kNoMetalSvc" (MemoryReadCode, as lzfse.cpp: guest memory is not written). A
// device with Metal has the job that serves it among its job files (com.x86sim.metalhostd.plist, written by
// mksimdevice.py for each boot); there the replaced instruction is emulated and the function runs as before, every
// time. (X86SIM_METAL_IN_SIM does not tell: X86SIM_METAL=0 sets it too.) On a device without that job a call runs
// the real function until that has returned nil; from then on calls return nil without running it, and the real
// function gets another try at most every ten seconds.
// X86SIM_A64_NOMETAL=0: the function runs as before on every device (the switch is read when a call arrives, so
// translations made with either setting serve both).
#include "a64.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <unistd.h>

namespace a64 {

namespace {
u64 g_entry;                   // MTLCreateSystemDefaultDevice
std::atomic<u64> g_nil_at{0};  // when the real function last returned nil (CLOCK_MONOTONIC, ns); 0: it has not
std::atomic<u64> g_ran{0}, g_answered{0};
constexpr u64 kRetryNs = 10'000'000'000ull;

bool answering() {
    static const bool v = [] {
        const char *e = getenv("X86SIM_A64_NOMETAL");
        return !e || atoi(e) != 0;
    }();
    return v;
}

// Whether this process's device was booted without the Metal host job. The device directory is the parent of the
// shared resources directory (<device>/data, a path below Darling's /Volumes/SystemRoot, which is the Linux root).
// Anything unexpected reads as "has Metal": the function then stays as it is.
bool metal_off() {
    static const bool v = [] {
        static const char kRoot[] = "/Volumes/SystemRoot";
        const char *data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
        if (!data || strncmp(data, kRoot, sizeof kRoot - 1) != 0) return false;
        std::string jobs = data + sizeof kRoot - 1;
        while (jobs.size() > 1 && jobs.back() == '/') jobs.pop_back();
        const size_t cut = jobs.rfind('/');
        if (cut == std::string::npos || cut == 0) return false;
        jobs.resize(cut);
        jobs += "/LaunchDaemons";
        return access(jobs.c_str(), F_OK) == 0 && access((jobs + "/com.x86sim.metalhostd.plist").c_str(), F_OK) != 0;
    }();
    return v;
}

// sub sp, sp, #imm (64-bit, no shift): the function's first instruction in every runtime from iOS 18.1 to 27.0
bool is_sub_sp(u32 w) { return (w & 0xffc003ffu) == 0xd10003ffu; }

u64 now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (u64)ts.tv_sec * 1000000000ull + (u64)ts.tv_nsec;
}
}  // namespace

void nometal_prepare(const std::string &cache_path) {
    std::vector<u64> addrs;
    const auto names = cache_exports(cache_path, "/System/Library/Frameworks/Metal.framework/Metal", &addrs, nullptr, nullptr, false);
    for (size_t i = 0; i < names.size(); i++)
        if (names[i] == "_MTLCreateSystemDefaultDevice" && addrs[i] != ~0ull) g_entry = addrs[i];
}

std::optional<u32> nometal_read_code(u64 a) {
    if (!a || a != g_entry) return std::nullopt;
    if (!is_sub_sp(GuestThread::rd<u32>(a))) return std::nullopt;  // another prologue: the function stays as it is
    return 0xd4000001u | (kNoMetalSvc << 5);
}

// at: the address of the svc, the function's entry. The instruction it stands for is read from the guest's memory,
// so a translation kept from another build (a persistent cache, an ahead-of-time image) is continued correctly too.
void nometal_step(GuestThread &t, u64 at) {
    const u32 w = GuestThread::rd<u32>(at);
    if (!is_sub_sp(w)) die("nometal: the instruction %08x at %#lx is not the one that was replaced", w, (unsigned long)at);
    // The real function: on a device with Metal, with the switch off, and when the call comes from below (its return
    // address is then the exit stub of a native->guest call, GuestThread::call).
    if (!metal_off() || !answering() || t.x(30) == g_exit_stub) {
        t.jit->SetSP(t.sp() - ((w >> 10) & 0xfff));
        return;
    }
    const u64 nil_at = g_nil_at.load(std::memory_order_relaxed);
    if (nil_at && now_ns() - nil_at < kRetryNs) {
        g_answered.fetch_add(1, std::memory_order_relaxed);
        t.set_x(0, 0);
        t.jit->SetPC(t.x(30));
        return;
    }
    const u64 device = t.call(at, {});  // every register but x0 is as it was when this returns
    g_ran.fetch_add(1, std::memory_order_relaxed);
    if (device) g_nil_at.store(0, std::memory_order_relaxed);
    else if (!g_nil_at.exchange(now_ns(), std::memory_order_relaxed))
        logf("nometal: MTLCreateSystemDefaultDevice returned nil on a device without the Metal host job: calls get nil at once, the function runs again at most every 10 s");
    t.set_x(0, device);
    t.jit->SetPC(t.x(30));
}

void nometal_stats() {
    if (g_ran.load() || g_answered.load())
        logf("nometal: MTLCreateSystemDefaultDevice ran %lu times, %lu calls got nil at once", (unsigned long)g_ran.load(),
             (unsigned long)g_answered.load());
}

}  // namespace a64
