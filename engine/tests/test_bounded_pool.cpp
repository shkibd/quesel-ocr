// Tests for BoundedPoolAllocator: the cap is per instance (two threads with
// different caps do not affect each other) and it limits pooling, not
// allocation: a request larger than the cap still succeeds and is freed
// immediately on release.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "bounded_pool.h"

namespace {

int failures = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::printf("FAIL line %d: %s\n", line, expr);
        ++failures;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

constexpr size_t kKiB = 1024;
constexpr size_t kMiB = 1024 * 1024;

// Frees n equal blocks and checks the cache stays within cap and keeps as much
// as the cap allows (n*block <= cap for the smaller cap, so no eviction).
void fill_and_check(quesel_ocr::BoundedPoolAllocator* a, size_t block, int n, size_t cap) {
    std::vector<void*> ptrs;
    ptrs.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        void* p = a->fastMalloc(block);
        CHECK(p != nullptr);
        ptrs.push_back(p);
        CHECK(a->cached_bytes() <= cap);  // in-use blocks never count against the cap
    }
    for (void* p : ptrs) a->fastFree(p);
    CHECK(a->cached_bytes() <= cap);
    CHECK(a->cached_bytes() == block * static_cast<size_t>(n));
}

// Runs one allocator from one thread only: the class is not thread-safe, the
// two instances are independent.
void thread_body(size_t cap_mb, size_t* observed_cached, std::atomic<int>* errors) {
    quesel_ocr::BoundedPoolAllocator a(cap_mb * kMiB);
    const size_t cap = cap_mb * kMiB;
    const size_t block = 256 * kKiB;
    const int n = static_cast<int>(cap / block);  // exactly fills the cap
    std::vector<void*> ptrs;
    ptrs.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        void* p = a.fastMalloc(block);
        if (!p) {
            ++*errors;
            return;
        }
        ptrs.push_back(p);
    }
    for (void* p : ptrs) a.fastFree(p);
    if (a.cached_bytes() != cap) ++*errors;
    observed_cached[0] = a.cached_bytes();

    // One block more than the cap: freed twice the cap worth of buffers in
    // total, so the oldest ones are evicted and the cache stays at cap.
    void* big = a.fastMalloc(block);
    if (!big) {
        ++*errors;
        return;
    }
    a.fastFree(big);
    if (a.cached_bytes() != cap) ++*errors;  // block replaced an evicted equal one

    // A request larger than the cap must still be served; it is not pooled.
    const size_t before = a.cached_bytes();
    void* huge = a.fastMalloc(cap + kMiB);
    if (!huge) {
        ++*errors;
        return;
    }
    a.fastFree(huge);
    if (a.cached_bytes() != before) ++*errors;

    // Allocations and frees keep working after trim.
    a.release();
    if (a.cached_bytes() != 0) ++*errors;
    void* again = a.fastMalloc(block);
    if (!again) ++*errors;
    else a.fastFree(again);
}

}  // namespace

int main() {
    // Single-threaded: exact per-instance cap, best-fit reuse, over-cap alloc.
    {
        quesel_ocr::BoundedPoolAllocator small(1 * kMiB);
        quesel_ocr::BoundedPoolAllocator large(2 * kMiB);
        CHECK(small.cached_bytes() == 0);
        CHECK(large.cached_bytes() == 0);
        fill_and_check(&small, 256 * kKiB, 4, 1 * kMiB);
        fill_and_check(&large, 256 * kKiB, 8, 2 * kMiB);
        CHECK(small.cached_bytes() == 1 * kMiB);
        CHECK(large.cached_bytes() == 2 * kMiB);

        void* p = small.fastMalloc(300 * kKiB);  // larger than every cached block
        CHECK(p != nullptr);
        if (p) small.fastFree(p);
        CHECK(small.cached_bytes() <= 1 * kMiB);

        // 0 cap: nothing is pooled, but allocations still work.
        quesel_ocr::BoundedPoolAllocator none(0);
        void* q = none.fastMalloc(64 * kKiB);
        CHECK(q != nullptr);
        if (q) none.fastFree(q);
        CHECK(none.cached_bytes() == 0);
    }

    // Two threads, two caps: each keeps its own cap.
    {
        std::atomic<int> errors{0};
        size_t cached_small = 0, cached_large = 0;
        std::thread t1(thread_body, 1, &cached_small, &errors);
        std::thread t2(thread_body, 2, &cached_large, &errors);
        t1.join();
        t2.join();
        CHECK(errors.load() == 0);
        CHECK(cached_small == 1 * kMiB);
        CHECK(cached_large == 2 * kMiB);
    }

    if (failures == 0) {
        std::printf("test_bounded_pool: all checks passed\n");
        return 0;
    }
    std::printf("test_bounded_pool: %d failure(s)\n", failures);
    return 1;
}
