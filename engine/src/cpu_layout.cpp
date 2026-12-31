#include "cpu_layout.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>

#include <cpu.h>

namespace quesel_ocr {

std::vector<long> cpu_capacities() {
    std::vector<long> caps;
    for (int i = 0; i < 256; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/";
        if (!std::filesystem::exists(base)) break;
        long cap = 0;
        std::ifstream f(base + "cpu_capacity");
        if (!(f >> cap) || cap <= 0) {
            std::ifstream g(base + "cpufreq/cpuinfo_max_freq");
            if (!(g >> cap) || cap <= 0) cap = 0;
        }
        caps.push_back(cap);
    }
    return caps;
}

std::vector<int> big_cores_of(const std::vector<long>& capacity) {
    std::vector<int> big;
    const long mx = capacity.empty() ? 0 : *std::max_element(capacity.begin(), capacity.end());
    if (mx <= 0) return big;
    for (size_t i = 0; i < capacity.size(); ++i)
        if (capacity[i] >= mx / 2) big.push_back(static_cast<int>(i));
    return big;
}

#if defined(__linux__)
namespace {
// Whether this thread's OpenMP team was last put on the big cores.
thread_local bool t_team_big = false;

const ncnn::CpuSet& big_set() {
    static const ncnn::CpuSet s = [] {
        const std::vector<int> big = big_cores_of(cpu_capacities());
        if (big.empty()) return ncnn::get_cpu_thread_affinity_mask(2);
        ncnn::CpuSet c;
        c.disable_all();
        for (int i : big) c.enable(i);
        return c;
    }();
    return s;
}
}  // namespace

ScopedCores::ScopedCores(bool big) {
    if (!big && !t_team_big) return;
    restore_ = sched_getaffinity(0, sizeof(old_), &old_) == 0;
    ncnn::set_cpu_thread_affinity(big ? big_set() : ncnn::get_cpu_thread_affinity_mask(0));
    t_team_big = big;
}

ScopedCores::~ScopedCores() {
    if (restore_) sched_setaffinity(0, sizeof(old_), &old_);
}
#else
ScopedCores::ScopedCores(bool) {}
ScopedCores::~ScopedCores() = default;
#endif

}  // namespace quesel_ocr
