#ifndef QUESEL_OCR_CPU_LAYOUT_H
#define QUESEL_OCR_CPU_LAYOUT_H

#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace quesel_ocr {

// Capacity of every core (cpu_capacity, else the highest clock, 0 = unknown).
std::vector<long> cpu_capacities();

// The big cores: at least half as fast as the fastest one. Empty = unknown.
// ncnn's own mask splits by the middle clock and holds a single core on chips with one
// very fast core and a slower middle cluster.
std::vector<int> big_cores_of(const std::vector<long>& capacity);

// While it lives, the calling thread and its OpenMP team run on the big cores. Threads
// started meanwhile inherit that. Afterwards the calling thread, which belongs to the
// app, has its old cores back. With big = false it only undoes an earlier choice for the
// same thread's team.
class ScopedCores {
public:
    explicit ScopedCores(bool big);
    ~ScopedCores();
    ScopedCores(const ScopedCores&) = delete;
    ScopedCores& operator=(const ScopedCores&) = delete;

private:
#if defined(__linux__)
    cpu_set_t old_;
#endif
    bool restore_ = false;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_CPU_LAYOUT_H
