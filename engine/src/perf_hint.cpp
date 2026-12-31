// Android ADPF performance hint session around Engine::run (Options::perf_hint).
//
// After a few seconds idle the first steps of a run were up to 5x slower on a Tensor G4 phone
// (det_pre 9 -> 45 ms, realdev40 p50 270 -> 415-420 ms): the scheduler raises a thread's clock
// only as its load history grows, and a command-line process gets no touch boost. The
// Performance Hint API (API 33+) lets a process tell the system how long a unit of work should
// take; with a session around each run the cold p50 was 265-268 ms (20 Dec, runs/px/NOTES.md).
// The functions are looked up with dlsym so the engine still runs on API 28; where the API or
// the device's power HAL is missing the hint is a no-op.
#include "perf_hint.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

namespace quesel_ocr {

namespace {
std::mutex g_reg_m;
std::set<int32_t>& registry() {
    static std::set<int32_t> s;
    return s;
}

int32_t current_tid() {
#if defined(__ANDROID__)
    return static_cast<int32_t>(gettid());
#else
    return 0;
#endif
}
}  // namespace

void perf_register_thread() {
#if defined(__ANDROID__)
    std::lock_guard<std::mutex> lk(g_reg_m);
    registry().insert(current_tid());
#endif
}

void perf_unregister_thread() {
#if defined(__ANDROID__)
    std::lock_guard<std::mutex> lk(g_reg_m);
    registry().erase(current_tid());
#endif
}

#if defined(__ANDROID__)
namespace {
using GetManagerFn = void* (*)();
using CreateFn = void* (*)(void*, const int32_t*, size_t, int64_t);
using ReportFn = int (*)(void*, int64_t);
using SetThreadsFn = int (*)(void*, const int32_t*, size_t);
using NotifyFn = int (*)(void*, bool, bool, const char*);
using CloseFn = void (*)(void*);

struct Api {
    GetManagerFn get_manager = nullptr;
    CreateFn create = nullptr;
    ReportFn report = nullptr;
    ReportFn update_target = nullptr;
    SetThreadsFn set_threads = nullptr;
    NotifyFn notify_spike = nullptr;
    NotifyFn notify_increase = nullptr;
    CloseFn close = nullptr;
    bool ok = false;
};

const Api& api() {
    static const Api a = [] {
        Api r;
        void* h = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) return r;
        r.get_manager = reinterpret_cast<GetManagerFn>(dlsym(h, "APerformanceHint_getManager"));
        r.create = reinterpret_cast<CreateFn>(dlsym(h, "APerformanceHint_createSession"));
        r.report = reinterpret_cast<ReportFn>(dlsym(h, "APerformanceHint_reportActualWorkDuration"));
        r.update_target =
            reinterpret_cast<ReportFn>(dlsym(h, "APerformanceHint_updateTargetWorkDuration"));
        r.set_threads = reinterpret_cast<SetThreadsFn>(dlsym(h, "APerformanceHint_setThreads"));
        r.notify_spike = reinterpret_cast<NotifyFn>(dlsym(h, "APerformanceHint_notifyWorkloadSpike"));
        r.notify_increase =
            reinterpret_cast<NotifyFn>(dlsym(h, "APerformanceHint_notifyWorkloadIncrease"));
        r.close = reinterpret_cast<CloseFn>(dlsym(h, "APerformanceHint_closeSession"));
        r.ok = r.get_manager && r.create && r.report;
        return r;
    }();
    return a;
}

bool tid_alive(int32_t tid) {
    struct stat st;
    const std::string p = "/proc/self/task/" + std::to_string(tid);
    return stat(p.c_str(), &st) == 0;
}

// The calling thread's OpenMP team (the detector's ncnn threads), looked up once per thread.
const std::vector<int32_t>& omp_team(int n) {
    thread_local std::vector<int32_t> team;
    thread_local int team_n = 0;
    // The OpenMP runtime may have replaced threads that were idle for long.
    if (team_n == n && std::all_of(team.begin(), team.end(), tid_alive)) return team;
    team.clear();
    team_n = n;
#ifdef _OPENMP
    if (n > 1) {
        std::vector<int32_t> t(static_cast<size_t>(n), 0);
#pragma omp parallel num_threads(n)
        t[static_cast<size_t>(omp_get_thread_num())] = current_tid();
        for (int32_t x : t)
            if (x > 0) team.push_back(x);
    }
#endif
    return team;
}

std::vector<int32_t> engine_tids(int omp_threads) {
    std::set<int32_t> s;
    {
        std::lock_guard<std::mutex> lk(g_reg_m);
        s = registry();
    }
    s.insert(current_tid());
    for (int32_t t : omp_team(omp_threads)) s.insert(t);
    std::vector<int32_t> v;
    for (int32_t t : s)
        if (tid_alive(t)) v.push_back(t);
    return v;  // sorted (from the set)
}
}  // namespace
#endif

namespace {
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

PerfHint::~PerfHint() {
    if (tick_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(tick_m_);
            stop_ = true;
        }
        tick_cv_.notify_all();
        tick_thread_.join();
    }
#if defined(__ANDROID__)
    if (session_ && api().close) api().close(session_);
#endif
}

void PerfHint::tick_main() {
#if defined(__ANDROID__)
    std::unique_lock<std::mutex> lk(tick_m_);
    for (;;) {
        tick_cv_.wait(lk, [&] { return stop_ || running_; });
        if (stop_) return;
        while (running_ && !stop_) {
            tick_cv_.wait_for(lk, std::chrono::milliseconds(tick_ms_));
            if (!running_ || stop_) break;
            const int64_t t = now_ns();
            if (session_ && api().report) api().report(session_, std::max<int64_t>(1, t - last_report_ns_));
            last_report_ns_ = t;
        }
    }
#endif
}

std::string PerfHint::begin(int mode, int64_t target_ns, int omp_threads, int tick_ms) {
#if defined(__ANDROID__)
    if (mode <= 0 || unsupported_) return "";
    const Api& a = api();
    if (!a.ok) {
        unsupported_ = true;
        return "perf hint: API not available";
    }
    std::vector<int32_t> tids = engine_tids(omp_threads);
    std::unique_lock<std::mutex> session(tick_m_);  // the tick thread uses the session too
    if (!session_) {
        void* mgr = a.get_manager();
        if (!mgr) {
            unsupported_ = true;
            return "perf hint: no manager";
        }
        session_ = a.create(mgr, tids.data(), tids.size(), target_ns);
        if (!session_) {
            unsupported_ = true;  // the device's power HAL has no hint sessions
            return "perf hint: createSession failed";
        }
        if (std::getenv("QUESEL_OCR_DEBUG")) {
            std::string s;
            for (int32_t t : tids) s += " " + std::to_string(t);
            std::fprintf(stderr, "perf hint: session over %zu threads (omp team %d of %zu):%s\n", tids.size(), omp_threads, omp_team(omp_threads).size(), s.c_str());
        }
        tids_ = tids;
        target_ns_ = target_ns;
    } else {
        if (tids != tids_ && a.set_threads) {
            a.set_threads(session_, tids.data(), tids.size());
            tids_ = tids;
        }
        if (target_ns != target_ns_ && a.update_target) {
            a.update_target(session_, target_ns);
            target_ns_ = target_ns;
        }
    }
    if (mode >= 2) {
        if (a.notify_spike) a.notify_spike(session_, true, false, "ocr");
        else if (a.notify_increase) a.notify_increase(session_, true, false, "ocr");
    }
    if (tick_ms > 0) {
        tick_ms_ = tick_ms;
        last_report_ns_ = now_ns();
        running_ = true;
        if (!tick_thread_.joinable()) tick_thread_ = std::thread(&PerfHint::tick_main, this);
    }
    session.unlock();
    tick_cv_.notify_all();
    return "";
#else
    (void)tick_ms;
    (void)mode;
    (void)target_ns;
    (void)omp_threads;
    return "";
#endif
}

void PerfHint::end(int64_t actual_ns) {
#if defined(__ANDROID__)
    bool ticked = false;
    int64_t since = 0;
    {
        std::lock_guard<std::mutex> lk(tick_m_);
        if (running_) {
            ticked = true;
            running_ = false;
            since = now_ns() - last_report_ns_;
        }
    }
    tick_cv_.notify_all();
    // With ticks, report only the part of the run since the last tick.
    const int64_t d = ticked ? since : actual_ns;
    if (session_ && api().report) api().report(session_, d > 0 ? d : 1);
#else
    (void)actual_ns;
#endif
}

}  // namespace quesel_ocr
