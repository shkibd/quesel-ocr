// First-launch CPU layout probe (probe_cpu_layout in quesel_ocr.h).
//
// Why: the per-device rule in apply_device_defaults() was fitted on a few phones. On a Tensor G4 phone
// (Tensor G4: 1x X4 + 3x A720 + 4x A520) the rule's layout was 20 % slower than pinning the
// recogniser workers and using one detector thread fewer, while on a Snapdragon 845 and 662 the
// same changes were 2-10 % slower (pinning: Snapdragon 845 p95 +19 %; 3 detector threads
// instead of 4: Snapdragon 845 +3 %, Snapdragon 662 +5 %). No static rule fits every chip we cannot test, so the
// app measures once and caches the answer.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

namespace {

int cpu_count() {
    int n = 0;
    for (; n < 256; ++n) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(n) + "/cpufreq/cpuinfo_max_freq");
        std::ifstream g("/sys/devices/system/cpu/cpu" + std::to_string(n) + "/cpu_capacity");
        if (!f && !g) break;
    }
    return n;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

}  // namespace

std::string probe_cpu_layout(Options* opts, const cv::Mat& page, int rounds,
                             ProbeResult* result, double min_gain) {
    if (!opts) return "probe_cpu_layout: null options";
    if (page.empty()) return "probe_cpu_layout: empty page";
    rounds = std::max(1, rounds);

    Options base = *opts;
    apply_device_defaults(&base);
    const int ncpu = std::max(1, cpu_count());

    std::vector<LayoutTiming> cand;
    auto add = [&](const std::string& name, int threads, int workers, bool big, bool pin) {
        threads = std::max(1, threads);
        workers = std::max(1, workers);
        for (const LayoutTiming& c : cand)
            if (c.threads == threads && c.rec_workers == workers && c.big_cores == big &&
                c.pin_workers == pin)
                return;
        LayoutTiming t;
        t.name = name;
        t.threads = threads;
        t.rec_workers = workers;
        t.big_cores = big;
        t.pin_workers = pin;
        cand.push_back(t);
    };
    add("default", base.threads, base.rec_workers, base.big_cores, base.pin_workers);
    add("pin", base.threads, base.rec_workers, base.big_cores, true);
    if (base.threads > 1)
        add("pin,threads-1", base.threads - 1, base.rec_workers, base.big_cores, true);
    // Tensor G4 (1 X4 + 3 A720 as the fast set): 2 detector threads beat 4 (det 55 vs 81-96 ms).
    if (base.threads >= 4)
        add("pin,threads/2", base.threads / 2, base.rec_workers, base.big_cores, true);
    if (base.big_cores && ncpu > base.rec_workers)
        add("all-cores", std::min(4, ncpu), ncpu, false, false);

    std::vector<std::vector<double>> times(cand.size());
    std::vector<size_t> order(cand.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) std::reverse(order.begin(), order.end());
        for (size_t idx : order) {
            Options o = base;
            o.threads = cand[idx].threads;
            o.rec_workers = cand[idx].rec_workers;
            o.big_cores = cand[idx].big_cores;
            o.pin_workers = cand[idx].pin_workers;
            Engine engine;
            std::string err = engine.init(o);
            if (!err.empty()) return "probe_cpu_layout: init (" + cand[idx].name + "): " + err;
            ImageResult r;
            err = engine.run(page, &r);  // warm-up: lazy reader loads, pools
            if (!err.empty()) return "probe_cpu_layout: run: " + err;
            for (int k = 0; k < rounds; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                err = engine.run(page, &r);
                const auto t1 = std::chrono::steady_clock::now();
                if (!err.empty()) return "probe_cpu_layout: run: " + err;
                times[idx].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
    }

    size_t best = 0;
    for (size_t i = 0; i < cand.size(); ++i) {
        cand[i].median_ms = median(times[i]);
        if (cand[i].median_ms < cand[best].median_ms) best = i;
    }
    if (best != 0 && cand[best].median_ms > cand[0].median_ms * (1.0 - min_gain)) best = 0;

    opts->threads = cand[best].threads;
    opts->rec_workers = cand[best].rec_workers;
    opts->big_cores = cand[best].big_cores;
    opts->pin_workers = cand[best].pin_workers;
    opts->fp16 = base.fp16;
    if (result) {
        result->layouts = cand;
        result->chosen = cand[best].name;
    }
    return "";
}

}  // namespace quesel_ocr
