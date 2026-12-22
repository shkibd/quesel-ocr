#ifndef QUESEL_OCR_NET_OPTIONS_H
#define QUESEL_OCR_NET_OPTIONS_H

#include <cstdlib>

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

// Experiment switches (environment, not options): QUESEL_OCR_NCNN_BF16=1 turns on bf16 storage
// (ncnn uses it only where fp16 storage is off or unsupported, e.g. CPUs without asimdhp),
// QUESEL_OCR_NCNN_BF16=2 the same for every net except the detector, =3 only for the text readers,
// QUESEL_OCR_NCNN_WINOGRAD=0 / QUESEL_OCR_NCNN_SGEMM=0 turn those convolution paths off.
inline int env_switch(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return -1;
    return v[0] != '0' ? 1 : 0;
}

enum class NetRole { kDetector, kReader, kClassifier };

inline void apply_net_options(ncnn::Option& opt, int omp_blocktime, NetRole role) {
    if (omp_blocktime >= 0) opt.openmp_blocktime = omp_blocktime;
    opt.use_a53_a55_optimized_kernel = a53_a55_optimized_kernel_from_topology();
    const char* bf = std::getenv("QUESEL_OCR_NCNN_BF16");
    if (bf && *bf)
        opt.use_bf16_storage = bf[0] == '1' || (bf[0] == '2' && role != NetRole::kDetector) ||
                               (bf[0] == '3' && role == NetRole::kReader);
    const int wino = env_switch("QUESEL_OCR_NCNN_WINOGRAD");
    if (wino >= 0) opt.use_winograd_convolution = wino != 0;
    const int sgemm = env_switch("QUESEL_OCR_NCNN_SGEMM");
    if (sgemm >= 0) opt.use_sgemm_convolution = sgemm != 0;
}

// Experiment switch: QUESEL_OCR_VK_FP32=1 runs Vulkan nets with fp32 storage and arithmetic (ncnn
// issue 7054: wrong output from fp16 on the Mali-G715 driver). QUESEL_OCR_VK_FP32=2 keeps fp16
// storage but uses fp32 arithmetic.
inline void apply_vulkan_precision(ncnn::Option& opt) {
    const char* v = std::getenv("QUESEL_OCR_VK_FP32");
    if (!v || !*v || v[0] == '0') return;
    opt.use_fp16_arithmetic = false;
    if (v[0] == '1') {
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_uniform = false;
    }
}

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_NET_OPTIONS_H
