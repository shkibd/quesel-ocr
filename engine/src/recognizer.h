#ifndef QUESEL_OCR_RECOGNIZER_H
#define QUESEL_OCR_RECOGNIZER_H

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ctc_align.h"
#include "quesel_ocr/quesel_ocr.h"

namespace ncnn {
class UnlockedPoolAllocator;
}

namespace quesel_ocr {

struct RecSettings {
    int img_h = 48;
    int img_w_max = 320;
    // Horizontal stretch of the input (cfg rec_w_scale). Compact scripts such as Urdu
    // Nastaliq have more letters per line height than the reader has output steps.
    double w_scale = 1.0;
    int num_classes = 0;
    bool use_space = false;
    bool rtl = false;  // model emits visual left-to-right order; reverse to logical
    bool strip_ar_marks = false;  // drop Arabic harakat/tatweel (model hallucinates)
    std::string input_blob = "in0";
    std::string output_blob = "out0";
    std::vector<std::string> chars;
};

struct RecFrame {
    int cls = 0;        // argmax class index (0 = CTC blank)
    float prob = 0.f;   // argmax probability
    // Probability of the space class on this frame (0 when the reader has no
    // space class).  The Arabic/Sorani space corrector uses it: a space often
    // loses the argmax to blank or to a letter.
    float space_p = 0.f;
};

// One candidate class of a frame the reader is not sure of.
struct RecAlt {
    int frame = 0;
    float p = 0.f;
    std::string text;  // "" = CTC blank
};

struct RecOutcome {
    std::string text;
    float confidence = 0.f;   // mean top-1 probability over emitted characters
    // Minimum top-1 probability and minimum top-1 minus top-2 probability margin
    // over the CTC frames that emit a character (non-blank, not a repeat). 0 when
    // the reading has no characters. For Tesseract readers min_prob is the minimum
    // per-symbol confidence and min_margin falls back to confidence.
    float min_prob = 0.f;
    float min_margin = 0.f;
    // Same signals taken from each character span's peak frame (the frame
    // with the highest top-1 probability) instead of its first frame.
    float peak_min_prob = 0.f;
    float peak_min_margin = 0.f;
    bool ok = false;
    bool tesseract = false;
    int resized_width = 0;  // resized input width before padding
    int padded_width = 0;   // input width actually fed to the network
    int num_frames = 0;     // output frame count T
    double ms = 0.0;        // recognition time (preprocess + network), per crop
    std::vector<RecFrame> path;       // greedy CTC path (per output frame)
    std::vector<RecAlt> alts;         // candidates of the unsure frames, by frame, best first
    std::vector<CtcCharSpan> chars;   // emitted characters (with frame spans)
    // One entry per UTF-8 code point of `text`: index into `chars`, or -1 for a
    // space inserted by split_arabic_ltr.  Empty for readers that do not build
    // it (Tesseract); the Arabic space corrector then leaves the line alone.
    std::vector<int> text_span;
};

// Writes text and text_span from chars (visual left-to-right order). rtl: logical order for
// lines with right-to-left letters; strip_ar_marks: without harakat and tatweel.
void spell_text(bool rtl, bool strip_ar_marks, RecOutcome* outcome);

// Tesseract reader preprocessing options (TessOptions) are part of the public
// API in quesel_ocr/quesel_ocr.h; a reader directory with tess.txt uses them.
void set_tess_options(const TessOptions& opts);
const TessOptions& tess_options();

// Persistent worker pool: one ncnn::Extractor per thread, num_threads=1,
// shared net.
class RecPool {
public:
    RecPool();
    ~RecPool();
    RecPool(const RecPool&) = delete;
    RecPool& operator=(const RecPool&) = delete;

    // pin: pin each worker thread to one CPU, fastest CPUs first (by cpu_capacity or max
    // frequency), and let workers on slower CPUs take only the narrowest remaining crops
    // and only when the fast workers are all busy.
    bool init(const std::string& dir, int workers, bool fp16, bool vulkan,
              std::string* err, bool pin = false, int threads_per_worker = 1,
              int omp_blocktime = 0, size_t pool_cap_bytes = 0);

    // Runs recognition for every crop. Outcomes are returned in input order.
    bool run(const std::vector<cv::Mat>& crops, std::vector<RecOutcome>* outcomes,
             std::string* err);

    const RecSettings& settings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One shared scheduler for the whole engine: a fixed set of `workers` threads
// (pinned like RecPool when pin is set) run recognition jobs from every reader
// directory and per-line classifier tasks.  Nets and their settings are loaded
// once per reader directory and shared; extractors, pool allocators and
// Tesseract instances belong to the worker thread.
class RecScheduler {
public:
    using JobDone = std::function<void(const RecOutcome&, const std::string&, bool)>;
    using TaskFn = std::function<bool(ncnn::UnlockedPoolAllocator&,
                                      ncnn::UnlockedPoolAllocator&, std::string*)>;
    using TaskDone = std::function<void(const std::string&, bool)>;

    RecScheduler();
    ~RecScheduler();
    RecScheduler(const RecScheduler&) = delete;
    RecScheduler& operator=(const RecScheduler&) = delete;

    // Loads base_dir (the --rec reader) and starts the worker threads.
    bool init(const std::string& base_dir, int workers, bool fp16, bool vulkan,
              bool pin, int omp_blocktime, bool multi_thread_readers,
              size_t pool_cap_bytes, std::string* err);

    // Reader directories (Options::fp32_models) loaded in fp32 even with fp16 on.
    // Call before init().
    void set_fp32_models(const std::string& list);

    // Ensure a reader directory is loaded (thread-safe, shared by all workers).
    bool ensure_reader(const std::string& dir, int threads_per_worker, std::string* err);

    // While `cancelled` returns true, jobs end with the error "cancelled" instead of running. Set it
    // only while no job is active; an empty function = never.
    void set_cancel(std::function<bool()> cancelled);
    // For the lines submitted from now on: no empty part behind the line for readers without
    // attention layers (--rec-tight).
    void set_tight(bool on);

    // Submit one recognition job (crop width sets the longest-first order).
    // done(outcome, err, ok) is called on a worker thread before the job stops
    // counting as active.
    bool submit_reader(const std::string& dir, int threads_per_worker,
                       const cv::Mat& crop, JobDone done, std::string* err);

    // Submit a generic inference task (script/orientation classifier) on a
    // worker thread with that worker's allocators.
    bool submit_task(int width, TaskFn fn, TaskDone done);

    // Wait until no queued job, running job, or job callback is active.
    void wait_idle(const char* what = "");

    // Waits until idle, then frees every worker's cached ncnn pool-allocator
    // blocks (they are kept for reuse and otherwise grow with every new crop
    // size).  Loaded readers stay loaded.
    void trim();

    // Waits until idle, then unloads the least recently used readers until at most `keep`
    // besides the base reader are loaded; returns their directories. A reader loads again
    // when submit_reader() names it.
    std::vector<std::string> drop_readers(size_t keep);

    // Cumulative time spent loading reader models (used for the load stage).
    double load_ms() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_RECOGNIZER_H
