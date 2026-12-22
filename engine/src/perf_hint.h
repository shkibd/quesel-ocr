// Android ADPF performance hint session around Engine::run (Options::perf_hint). No-op elsewhere.
#ifndef QUESEL_OCR_PERF_HINT_H
#define QUESEL_OCR_PERF_HINT_H

#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace quesel_ocr {

// Registry of the engine's persistent worker threads (recogniser pools, the classifier pool).
// Only these threads, the thread that calls Engine::run and its OpenMP team join the session,
// so the app's own threads (UI, render) are never boosted.
void perf_register_thread();
void perf_unregister_thread();
struct PerfThreadScope {
    PerfThreadScope() { perf_register_thread(); }
    ~PerfThreadScope() { perf_unregister_thread(); }
    PerfThreadScope(const PerfThreadScope&) = delete;
    PerfThreadScope& operator=(const PerfThreadScope&) = delete;
};

class PerfHint {
public:
    PerfHint() = default;
    ~PerfHint();
    PerfHint(const PerfHint&) = delete;
    PerfHint& operator=(const PerfHint&) = delete;
    // mode 1: session over the engine threads with target duration target_ns; end() reports
    // the actual duration. mode 2: also notifyWorkloadSpike (API 36+) at each begin.
    // omp_threads: size of the calling thread's OpenMP team (opts.threads), whose threads are
    // looked up once per calling thread. Returns "" or a reason the hint is unavailable (the run
    // goes on without it).
    // tick_ms > 0: while the run lasts, a helper thread reports the time since the last report
    // every tick_ms, so the session does not go stale in the middle of a long run (the Pixel
    // power HAL drops the boost after target x StaleTimeFactor without a report).
    std::string begin(int mode, int64_t target_ns, int omp_threads, int tick_ms = 0);
    void end(int64_t actual_ns);

private:
    void tick_main();
    void* session_ = nullptr;
    bool unsupported_ = false;     // createSession failed once: do not ask again
    std::thread tick_thread_;
    std::mutex tick_m_;
    std::condition_variable tick_cv_;
    bool running_ = false;
    bool stop_ = false;
    int tick_ms_ = 0;
    int64_t last_report_ns_ = 0;   // steady clock of the last report (ns)
    std::vector<int32_t> tids_;   // threads of the session, sorted
    int64_t target_ns_ = 0;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_PERF_HINT_H
