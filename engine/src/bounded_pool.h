#ifndef QUESEL_OCR_BOUNDED_POOL_H
#define QUESEL_OCR_BOUNDED_POOL_H

#include <cstddef>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

#include <allocator.h>

namespace quesel_ocr {

// Bytes of freed buffers one allocator may keep, from Options::pool_cap_mb.
// QUESEL_OCR_POOL_CAP_MB overrides it (MiB per allocator, experiments).
inline size_t pool_cap_from_mb(int cap_mb) {
    const char* e = std::getenv("QUESEL_OCR_POOL_CAP_MB");
    if (e && *e) {
        const long mb = std::strtol(e, nullptr, 10);
        return static_cast<size_t>(mb < 0 ? 0 : mb) << 20;
    }
    return static_cast<size_t>(cap_mb < 0 ? 0 : cap_mb) << 20;
}

// Per-thread buffer pool for ncnn extractors with a cap on the bytes it keeps.
//
// ncnn::UnlockedPoolAllocator keeps every freed block for reuse and never
// gives memory back.  Line crops have many different widths, so each worker's
// pool grew with every new size it saw (the Snapdragon 845 reached 1.3-1.5 GB peak over a
// few hundred pages with 8 workers).  This pool reuses a cached block when the
// request is between `ratio` x and 1 x its size (same rule as ncnn with
// size_compare_ratio 0.5), and frees the oldest cached blocks once the cache
// exceeds `cap_bytes`.  Blocks in use never count against the cap: a request
// larger than the cap is allocated normally and freed immediately on release.
//
// The cap is per instance (from Options::pool_cap_mb), so two Engines with
// different caps do not affect each other.
//
// It derives from UnlockedPoolAllocator only so it can be passed where the
// engine expects one; the base class pool is never used.  Not thread-safe.
class BoundedPoolAllocator : public ncnn::UnlockedPoolAllocator {
public:
    // Live blocks are looked up with a linear scan of a reserved vector: the
    // scan is shorter than one heap allocation + hash on every ncnn
    // allocation/free.  A recogniser worker peaked at 6 live entries on dense
    // pages (documents_forms_receipts, realdev); 64 leaves room for larger
    // readers before the vector can ever grow in the steady state.
    static constexpr size_t kLiveReserve = 64;

    explicit BoundedPoolAllocator(size_t cap_bytes, float ratio = 0.5f)
        : cap_(cap_bytes), ratio_(ratio) {
        live_.reserve(kLiveReserve);
    }
    ~BoundedPoolAllocator() override { release(); }

    void* fastMalloc(size_t size) override {
        // Best fit among cached blocks that are not too large for the request.
        size_t best = free_.size();
        for (size_t i = 0; i < free_.size(); ++i) {
            const size_t bs = free_[i].first;
            if (bs >= size && static_cast<double>(size) >= ratio_ * static_cast<double>(bs) &&
                (best == free_.size() || bs < free_[best].first))
                best = i;
        }
        if (best != free_.size()) {
            auto blk = free_[best];
            free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(best));
            cached_ -= blk.first;
            live_.push_back({blk.second, blk.first});
            return blk.second;
        }
        void* p = ncnn::fastMalloc(size);
        if (p) live_.push_back({p, size});
        return p;
    }

    void fastFree(void* ptr) override {
        if (!ptr) return;
        size_t i = 0;
        while (i < live_.size() && live_[i].ptr != ptr) ++i;
        if (i == live_.size()) {  // not ours: should not happen
            ncnn::fastFree(ptr);
            return;
        }
        const size_t size = live_[i].size;
        live_[i] = live_.back();
        live_.pop_back();
        if (size > cap_) {
            ncnn::fastFree(ptr);
            return;
        }
        free_.emplace_back(size, ptr);
        cached_ += size;
        while (cached_ > cap_ && !free_.empty()) {
            cached_ -= free_.front().first;
            ncnn::fastFree(free_.front().second);
            free_.pop_front();
        }
    }

    // Frees every cached block (blocks in use stay valid).
    void release() {
        for (auto& b : free_) ncnn::fastFree(b.second);
        free_.clear();
        cached_ = 0;
    }

    size_t cached_bytes() const { return cached_; }

private:
    struct LiveBlock {
        void* ptr;
        size_t size;
    };

    size_t cap_;
    float ratio_;
    size_t cached_ = 0;
    std::deque<std::pair<size_t, void*>> free_;  // oldest first
    std::vector<LiveBlock> live_;
};

// Buffer pool of a detector net. ncnn's own pool (Option::use_local_pool_allocator, used when an
// extractor gets no allocator) never frees a block, and every image size leaves its own set:
// after a few photos the photo detector held 300 MB. This one reuses blocks freely during a run
// and shrink() then keeps at most `keep_bytes` of the most recently freed ones. Thread-safe.
class DetectorPool : public ncnn::Allocator {
public:
    ~DetectorPool() override { shrink(0); }

    void* fastMalloc(size_t size) override {
        std::lock_guard<std::mutex> lk(m_);
        size_t best = free_.size();
        for (size_t i = 0; i < free_.size(); ++i) {
            const size_t bs = free_[i].first;
            if (bs >= size && size >= bs / 2 && (best == free_.size() || bs < free_[best].first)) best = i;
        }
        std::pair<size_t, void*> blk(size, nullptr);
        if (best != free_.size()) {
            blk = free_[best];
            free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(best));
        } else {
            blk.second = ncnn::fastMalloc(size);
        }
        if (blk.second) live_.push_back(blk);
        return blk.second;
    }

    void fastFree(void* ptr) override {
        if (!ptr) return;
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i = live_.size(); i-- > 0;) {
            if (live_[i].second != ptr) continue;
            free_.push_back(live_[i]);
            live_.erase(live_.begin() + static_cast<std::ptrdiff_t>(i));
            return;
        }
        ncnn::fastFree(ptr);  // not ours: should not happen
    }

    void shrink(size_t keep_bytes) {
        std::lock_guard<std::mutex> lk(m_);
        size_t total = 0;
        for (const auto& b : free_) total += b.first;
        while (total > keep_bytes && !free_.empty()) {
            total -= free_.front().first;
            ncnn::fastFree(free_.front().second);
            free_.pop_front();
        }
    }

private:
    std::mutex m_;
    std::deque<std::pair<size_t, void*>> free_;  // oldest first
    std::vector<std::pair<size_t, void*>> live_;
};

// Frees the cached blocks of an engine allocator.  Every pool allocator the
// engine creates is a BoundedPoolAllocator (Android builds have no RTTI, so
// this is a static cast).
inline void release_pool(ncnn::UnlockedPoolAllocator* a) {
    if (a) static_cast<BoundedPoolAllocator*>(a)->release();
}

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_BOUNDED_POOL_H
