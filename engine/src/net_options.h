#ifndef QUESEL_OCR_NET_OPTIONS_H
#define QUESEL_OCR_NET_OPTIONS_H

#include <cpu.h>
#include <net.h>

namespace quesel_ocr {

// ncnn::Option's constructor samples is_current_thread_running_on_a53_a55() on
// the thread that constructs the Net (Engine::init), so the kernel choice would
// otherwise depend on the core init() happened to run on.  Derive it from the
// CPU topology instead, at run time (no SoC-specific constants): an HMP
// big.LITTLE SoC has big cores and the nets run on them (all cores by default,
// the big cluster with --big-cores), so use the general kernels; only
// homogeneous little-core (A53/A55) SoCs use the A53/A55 optimised kernels.
// ncnn reports little==0 and big==total for both homogeneous little and
// homogeneous big SoCs; is_current_thread_running_on_a53_a55() ignores the
// current core when all cores are A53/A55 (returns 1) or none are (returns 0).
inline bool a53_a55_optimized_kernel_from_topology() {
    const int total = ncnn::get_cpu_count();
    const int big = ncnn::get_big_cpu_count();
    const int little = ncnn::get_little_cpu_count();
    if (little > 0 || big != total) return false;
    return ncnn::is_current_thread_running_on_a53_a55() != 0;
}

inline void apply_net_options(ncnn::Option& opt, int omp_blocktime) {
    if (omp_blocktime >= 0) opt.openmp_blocktime = omp_blocktime;
    opt.use_a53_a55_optimized_kernel = a53_a55_optimized_kernel_from_topology();
}

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_NET_OPTIONS_H
