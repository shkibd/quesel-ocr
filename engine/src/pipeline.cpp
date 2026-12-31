#include "collapse_map.h"
#include "lang_route.h"
#include "perf_hint.h"
#include "ar_spelling.h"
#include "number_merge.h"
#include "reading_order.h"
#include "quesel_ocr/quesel_ocr.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <malloc.h>
#include <type_traits>
#include <functional>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <filesystem>
#include <fstream>
#include <thread>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <cstdint>
#include <string>
#include <vector>
#include <utility>

#include <allocator.h>
#include <cpu.h>
#include <net.h>
#if __has_include(<opencv2/imgcodecs.hpp>)
#include <opencv2/imgcodecs.hpp>
#define QUESEL_OCR_HAVE_IMWRITE 1
#endif
#include "cpu_layout.h"
#include "cv_compat.h"

#include "engine_impl.h"
#include "page_run.h"

#include "ctc_align.h"
#include "ar_crop.h"
#include "ar_lexicon.h"
#include "ar_space.h"
#include "missed_text.h"
#include "side_text.h"
#include "span_reread.h"
#include "line_text.h"
#include "screen_layout.h"
#include "line_crop.h"
#include "line_rules.h"
#include "word_space.h"
#include "curved.h"
#include "detector.h"
#include "lineseg.h"
#include "orient_cls.h"
#include "recognizer.h"
#include "restack.h"
#include "bounded_pool.h"
#include "script_cls.h"
#include "util.h"

namespace quesel_ocr {

namespace {

// Optional crop dumping for detector-crop training sets (--dump-crops in the
// CLI). The CLI sets the output directory once and the current image name
// before each non-warmup run; the pipeline then writes every line crop exactly
// as the script classifier receives it plus its detector quad.
std::string g_crop_dump_dir;
std::string g_crop_dump_image;

}  // namespace

void set_crop_dump_dir(const std::string& dir) { g_crop_dump_dir = dir; }
void set_crop_dump_image(const std::string& name) { g_crop_dump_image = name; }

namespace {

// --int8-models: swap a listed model directory for its sibling "<dir>_int8"
// when the CPU has ARMv8.2 dot-product instructions (or --int8-force 1) and
// that directory exists.  Applied to a copy of Options in Engine::init, so
// every later comparison and load sees the same directory.
bool int8_model_dirs_enabled(const Options& o) {
    if (o.int8_models.empty()) return false;
    return o.int8_force || ncnn::cpu_support_arm_asimddp() != 0;
}

std::string int8_model_dir(const Options& o, const std::string& dir) {
    if (!int8_model_dirs_enabled(o) || dir.empty() ||
        !model_in_list(o.int8_models, dir))
        return dir;
    std::string base = dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    const std::string cand = base + "_int8";
    std::error_code ec;
    if (std::filesystem::is_directory(cand, ec)) return cand;
    return dir;
}

void apply_int8_model_dirs(Options* o) {
    if (!int8_model_dirs_enabled(*o)) return;
    o->det_dir = int8_model_dir(*o, o->det_dir);
    o->det_photo_dir = int8_model_dir(*o, o->det_photo_dir);
    o->rec_dir = int8_model_dir(*o, o->rec_dir);
    for (auto& kv : o->script_rec_dirs) kv.second = int8_model_dir(*o, kv.second);
    for (auto& kv : o->lang_rec_dirs) kv.second = int8_model_dir(*o, kv.second);
    for (auto& kv : o->flat_rec_dirs) kv.second = int8_model_dir(*o, kv.second);
    o->rec_ckb_dir = int8_model_dir(*o, o->rec_ckb_dir);
    o->rec_arabic_ext_dir = int8_model_dir(*o, o->rec_arabic_ext_dir);
    o->latin_check_dir = int8_model_dir(*o, o->latin_check_dir);
    o->side_rec_dir = int8_model_dir(*o, o->side_rec_dir);
    o->rec_arabic_numbers_dir = int8_model_dir(*o, o->rec_arabic_numbers_dir);
    o->script_cls_dir = int8_model_dir(*o, o->script_cls_dir);
    o->script_cls_new_dir = int8_model_dir(*o, o->script_cls_new_dir);
    o->tta_orient_dir = int8_model_dir(*o, o->tta_orient_dir);
    o->cascade_rec_dir = int8_model_dir(*o, o->cascade_rec_dir);
    o->cascade_rec2_dir = int8_model_dir(*o, o->cascade_rec2_dir);
}

}  // namespace

bool Engine::Impl::not_kurdish(const std::vector<std::string>& texts) const {
    if (other_arabic_script_page(texts)) return true;
    if (opts.lang_route_dir.empty()) return false;
    const int lang = lang_route.pick(texts, {"ckb", "pes", "urd", "uig", "azb", "pus", "snd", "pnb"}, 2, 0.08);
    return lang >= 0 && lang_route.name(lang) != "ckb";
}

int Engine::Impl::arabic_ext_page(const std::vector<std::string>& texts, std::vector<float> confs) const {
    if (other_arabic_script_page(texts)) return 2;
    if (!opts.lang_route_dir.empty()) {
        const int lang = lang_route.pick(
            texts, {"ckb", "pes", "urd", "uig", "azb", "pus", "snd", "pnb"}, 2, 0.08);
        if (lang >= 0) {
            const std::string& n = lang_route.name(lang);
            return n == "pes" || n == "urd" || n == "uig" || n == "pus" || n == "snd" || n == "pnb" ? 2 : 0;
        }
    }
    return unsure(std::move(confs)) ? 1 : 0;
}

bool Engine::Impl::unsure(std::vector<float> confs) const {
    if (confs.empty()) return false;
    const auto mid = confs.begin() + static_cast<long>(confs.size() / 2);
    std::nth_element(confs.begin(), mid, confs.end());
    return *mid < opts.arabic_ext_below;
}

std::vector<size_t> Engine::Impl::longest_lines(const std::vector<std::string>& texts) {
    std::vector<size_t> order(texts.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return texts[a].size() > texts[b].size(); });
    if (order.size() > 3) order.resize(3);
    return order;
}

bool Engine::Impl::arabic_ext_wins(const std::vector<std::pair<float, float>>& c, bool kurdish,
                                   const std::vector<std::string>& texts) const {
    double d = 0.0, now = 0.0;
    for (const auto& p : c) {
        d += p.second - p.first;
        now += p.second;
    }
    if (std::getenv("QUESEL_OCR_DEBUG_ROUTE"))
        for (const auto& p : c) std::fprintf(stderr, "arabic-ext try %.3f -> %.3f\n", p.first, p.second);
    if (kurdish && !other_arabic_script_page(texts)) return false;
    // Real text of these languages reads at 0.85 and more; Latin handwriting and noise that went
    // to the Arabic reader by mistake at 0.3-0.6.
    if (!kurdish && now < opts.arabic_ext_min * static_cast<double>(c.size())) return false;
    return !c.empty() && d > (kurdish ? -0.10 : opts.arabic_ext_margin) * static_cast<double>(c.size());
}

bool Engine::Impl::lex_rule_applies(const std::vector<std::string>& texts, int sorani_lines) {
    if (sorani_lines > 0) return true;
    int words = 0;
    for (const std::string& t : texts) {
        int run = 0;
        for (size_t i = 0; i < t.size();) {
            run = is_arabic_letter_cp(next_cp(t, &i)) ? run + 1 : 0;
            words += run == 2 ? 1 : 0;
        }
    }
    return words <= 30;
}

WordSpaceParams Engine::Impl::word_params() const {
    WordSpaceParams p;
    p.bias = opts.word_space_bias;
    p.min_space = opts.word_space_min;
    p.margin = opts.word_space_margin;
    p.oov = opts.word_space_oov;
    p.fix_weight = opts.word_fix_weight;
    p.fix_margin = opts.word_fix_margin;
    return p;
}

bool Engine::Impl::sure_by_words(const RecOutcome& oc) const {
    return oc.ok && opts.word_sure > 0.0 && word_table.loaded() &&
           static_cast<double>(oc.peak_min_prob) >= opts.word_sure &&
           all_common_words(word_table, oc.text);
}

int Engine::Impl::page_language(const std::vector<std::string>& texts, ImageResult* res) const {
    std::vector<std::string> enabled;
    for (const auto& kv : opts.lang_rec_dirs) enabled.push_back(kv.first);
    const int lang =
        lang_route.pick(texts, enabled, opts.lang_min_words, opts.lang_min_share);
    if (lang >= 0) res->page_language = lang_route.name(lang);
    return lang;
}

const std::string& Engine::Impl::raw_reader_dir_for(const std::string& script) const {
    auto it = page_recs.find(script);
    if (it != page_recs.end() && !it->second.empty()) return it->second;
    return opts.rec_dir;
}

const std::string& Engine::Impl::reader_dir_for(const std::string& script) const {
    const std::string& dir = raw_reader_dir_for(script);
    if (dir != opts.rec_dir && optional_missing(dir)) return opts.rec_dir;
    return dir;
}

bool Engine::Impl::fp16_for(const std::string& dir) const {
    return opts.fp16 && !model_in_list(opts.fp32_models, dir);
}

std::string Engine::Impl::init(const Options& o_in) {
    Options o = o_in;
    apply_int8_model_dirs(&o);
    opts = o;
    sched.reset();
    has_det_photo = false;
    has_cls = false;
    has_orient = false;
    has_cls_new = false;
    tta_kinds.clear();
    // Load the optional space-corrector lexicons once per Engine.  A
    // lexicon that cannot be loaded is optional like a missing reader:
    // the corrector then runs without it (visual evidence only) and every
    // image lists the directory in ImageResult::missing_models.
    init_missing.clear();
    if (!o.ar_space_lex_dir.empty()) {
        std::string lerr;
        if (!ar_lex.load(o.ar_space_lex_dir, &lerr)) {
            init_missing.push_back(o.ar_space_lex_dir);
            opts.ar_space_lex_dir.clear();
        }
    }
    if (!o.ckb_space_lex_dir.empty()) {
        std::string lerr;
        if (!ckb_lex.load(o.ckb_space_lex_dir, &lerr)) {
            init_missing.push_back(o.ckb_space_lex_dir);
            opts.ckb_space_lex_dir.clear();
        }
    }
    // --ckb-route-lex compares against the --ar-space-lex table; without
    // it (or without --rec-ckb) the lexicon page rule is off.
    if (!o.ckb_route_lex_dir.empty() && !o.rec_ckb_dir.empty()) {
        std::string lerr;
        if (opts.ar_space_lex_dir.empty() ||
            !ckb_route_lex.load(o.ckb_route_lex_dir, &lerr)) {
            if (!ckb_route_lex.loaded()) init_missing.push_back(o.ckb_route_lex_dir);
            opts.ckb_route_lex_dir.clear();
        }
    } else {
        opts.ckb_route_lex_dir.clear();
    }
    if (!o.word_table_dir.empty()) {
        std::string lerr;
        if (!word_table.load(o.word_table_dir, &lerr)) {
            init_missing.push_back(o.word_table_dir);
            opts.word_table_dir.clear();
        }
    }
    if (!o.lang_route_dir.empty()) {
        std::string lerr;
        if (!lang_route.load(o.lang_route_dir, &lerr)) {
            init_missing.push_back(o.lang_route_dir);
            opts.lang_route_dir.clear();
        }
    }
    // A new init() retries every optional model (the app may have
    // downloaded it while the previous Engine was running).
    optional_ok.clear();
    preflight_optional_dir(o.det_photo_dir);
    preflight_optional_dir(o.script_cls_new_dir);
    preflight_optional_dir(o.tta_orient_dir);
    preflight_optional_dir(o.rec_ckb_dir);
    preflight_optional_dir(o.rec_arabic_ext_dir);
    preflight_optional_dir(o.latin_check_dir);
    preflight_optional_dir(o.side_rec_dir);
    preflight_optional_dir(o.rec_arabic_numbers_dir);
    for (const auto& kv : o.lang_rec_dirs) preflight_optional_dir(kv.second);
    for (const auto& kv : o.flat_rec_dirs) preflight_optional_dir(kv.second);
    preflight_optional_dir(o.cascade_rec_dir);
    preflight_optional_dir(o.cascade_rec2_dir);
    for (const auto& kv : o.script_rec_dirs) preflight_optional_dir(kv.second);
    for (const std::string& name : o.tta_variants) {
        TtaKind k;
        if (!parse_tta_kind(name, &k)) {
            return "unknown --tta-variants entry: " + name;
        }
        tta_kinds.push_back(k);
    }
    pool_cap = pool_cap_from_mb(o.pool_cap_mb);
    // --rec-omp-blocktime (-1 = --omp-blocktime) applies to reader nets
    // only; the detector and the classifiers keep o.omp_blocktime.
    reader_blocktime = o.rec_omp_blocktime >= 0 ? o.rec_omp_blocktime : o.omp_blocktime;
    // The threads started here keep these cores; the calling thread gets its own back.
    // Not ncnn::set_cpu_powersave: its mode holds for the whole process, the app included.
    const ScopedCores cores(o.big_cores);
    // OpenCV's own thread pool spins next to ncnn's OpenMP team and the recogniser workers
    // (measured on the Snapdragon 845: detector 131 ms alone vs 290-360 ms in the engine); keep OpenCV
    // single-threaded, the engine parallelises itself.
    cv::setNumThreads(1);
    std::string err;
    if (!det.init(o.det_dir, o.threads, fp16_for(o.det_dir), o.vulkan_det, o, &err)) {
        return "detector: " + err;
    }
    if (!o.det_photo_dir.empty()) {
        Options po = o;
        po.det_backend = "ncnn";
        // Optional: a missing/unloadable photo detector only means the
        // photo path keeps using --det.
        if (det_photo.init(o.det_photo_dir, o.threads, fp16_for(o.det_photo_dir), false, po, &err)) {
            has_det_photo = true;
        } else {
            mark_optional_missing(o.det_photo_dir);
        }
    }
    sched = std::make_unique<RecScheduler>();
    sched->set_fp32_models(o.fp32_models);
    if (!sched->init(o.rec_dir, o.rec_workers, o.fp16, o.vulkan_rec,
                     o.pin_workers, reader_blocktime,
                     o.cascade_threads > 1 &&
                         (!o.cascade_rec_dir.empty() || !o.cascade_rec2_dir.empty()),
                     pool_cap, &err)) {
        sched.reset();
        return "recogniser: " + err;
    }
    has_cls = !o.script_cls_dir.empty();
    if (!o.tta_orient_dir.empty() && !optional_missing(o.tta_orient_dir)) {
        if (orient.init(o.tta_orient_dir, fp16_for(o.tta_orient_dir), false, &err, o.omp_blocktime)) {
            has_orient = true;
        } else {
            // Optional: TTA runs without the orientation gate.
            mark_optional_missing(o.tta_orient_dir);
        }
    }
    if (has_cls) {
        if (!cls.init(o.script_cls_dir, fp16_for(o.script_cls_dir), false, &err, o.omp_blocktime)) {
            return "script classifier: " + err;
        }
        cls.set_window_aspect(o.cls_window_aspect);
        cls_new.set_window_aspect(o.cls_window_aspect);
        has_cls_new = !o.script_cls_new_dir.empty() &&
                      !optional_missing(o.script_cls_new_dir);
        if (has_cls_new &&
            !cls_new.init(o.script_cls_new_dir, fp16_for(o.script_cls_new_dir), false, &err, o.omp_blocktime)) {
            // Optional second classifier: run with the primary one only.
            mark_optional_missing(o.script_cls_new_dir);
            has_cls_new = false;
        }
        if (o.preload_readers) {
            for (const auto& kv : o.script_rec_dirs) {
                if (kv.second.empty() || kv.second == o.rec_dir) continue;
                if (!ensure_optional_reader(kv.second,
                                            sched_reader_threads(kv.second))) {
                    // Optional reader: it stays mapped but is remembered
                    // as missing and behaves as unmapped from now on.
                }
            }
        }
    }
    initialized = true;
    return std::string();
}

std::string Engine::Impl::run(const cv::Mat& bgr, const RunControl& control, ImageResult* result) {
    // Once stopped, a run stays stopped whatever the app's function says later.
    std::atomic<bool> stopped{false};
    RunControl c = control;
    if (control.cancelled)
        c.cancelled = [&] {
            if (!stopped.load(std::memory_order_relaxed) && control.cancelled()) stopped = true;
            return stopped.load(std::memory_order_relaxed);
        };
    ctl = &c;
    const ScopedCores cores(opts.big_cores);
    if (sched && c.cancelled) sched->set_cancel(c.cancelled);
    const std::string err = run_pages(bgr, result);
    if (sched && c.cancelled) sched->set_cancel(nullptr);
    ctl = nullptr;
    if (!stopped) return err;
    *result = ImageResult();
    return Engine::kCancelled;
}

bool Engine::Impl::cancelled() const { return ctl && ctl->cancelled && ctl->cancelled(); }

std::string Engine::Impl::run_pages(const cv::Mat& bgr, ImageResult* result) {
    std::string err = run_page(bgr, result);
    const double limit = opts.det_small_max_aspect;
    if (!err.empty() || bgr.empty() || limit <= opts.det_max_aspect || cancelled()) return err;
    const double aspect = static_cast<double>(std::max(bgr.cols, bgr.rows)) / std::min(bgr.cols, bgr.rows);
    if (aspect < opts.det_max_aspect || aspect >= opts.screenshot_aspect(bgr.cols, bgr.rows)) return err;
    const auto n = std::count_if(result->lines.begin(), result->lines.end(), [](const TextLine& l) {
        return dominant_script(l.text) == "myanmar";
    });
    if (n == 0 || 2 * static_cast<size_t>(n) < result->lines.size()) return err;
    auto set_limit = [this](double v) {
        opts.det_small_max_aspect = v;
        det.set_small_max_aspect(v);
        if (has_det_photo) det_photo.set_small_max_aspect(v);
    };
    const StageTimes first = result->stages;
    ImageResult again;
    set_limit(0.0);
    err = run_page(bgr, &again);
    set_limit(limit);
    if (!err.empty()) return std::string();  // the first reading stands
    StageTimes& s = again.stages;
    s.det_pre_ms += first.det_pre_ms;
    s.det_infer_ms += first.det_infer_ms;
    s.det_post_ms += first.det_post_ms;
    s.crop_ms += first.crop_ms;
    s.cls_ms += first.cls_ms;
    s.load_ms += first.load_ms;
    s.rec_ms += first.rec_ms;
    s.total_ms += first.total_ms;
    *result = std::move(again);
    return std::string();
}

void Engine::Impl::sort_lines(std::vector<TextLine>* lines) {
    std::vector<OrderBox> b;
    for (const TextLine& l : *lines) {
        OrderBox o{1e30f, 1e30f, -1e30f, -1e30f};
        for (const Point& p : l.points) {
            o.x0 = std::min(o.x0, p.x), o.y0 = std::min(o.y0, p.y);
            o.x1 = std::max(o.x1, p.x), o.y1 = std::max(o.y1, p.y);
        }
        const std::string script = dominant_script(l.text);
        o.rtl = script == "arabic" || script == "hebrew";
        o.vertical = o.y1 - o.y0 > 2.f * (o.x1 - o.x0) && l.chars.size() > 1;
        b.push_back(o);
    }
    std::vector<TextLine> sorted;
    for (size_t i : reading_order(b)) sorted.push_back(std::move((*lines)[i]));
    *lines = std::move(sorted);
}

std::string Engine::Impl::run_page(const cv::Mat& bgr, ImageResult* result) {
    if (!initialized) return "engine not initialised";
    if (bgr.empty() || bgr.type() != CV_8UC3) return "expected a non-empty CV_8UC3 image";

    PageRun page(*this, bgr);
    std::string err = page.detect_page();
    if (!err.empty()) return err;
    page.merge_arabic_boxes();
    page.make_crops();
    const std::string nerr = page.run();
    if (!nerr.empty()) return nerr;
    page.finish(result);
    return std::string();
}

std::string Engine::Impl::PageRun::run() {
    // A stopped run leaves at the next stage: its lines hold no readings to go on with.
    const auto stage = [&](auto&& f) -> std::string {
        if (cancelled()) return Engine::kCancelled;
        if constexpr (std::is_void_v<decltype(f())>) {
            f();
            return std::string();
        } else {
            return f();
        }
    };
    std::string err;
    if (!(err = stage([&] { return init_lines(); })).empty()) return err;
    create_line_states();
    init_page_state();
    if (!(err = stage([&] { decide_page(); })).empty()) return err;
    if (!(err = stage([&] { return kana_page(); })).empty()) return err;
    if (!(err = stage([&] { page_prior(); })).empty()) return err;
    if (!(err = stage([&] { apply_latin_word_evidence(); })).empty()) return err;
    pad_arabic_crops();
    init_chains();
    if (!(err = stage([&] { return route_lines(); })).empty()) return err;
    if (!(err = stage([&] { return ckb_page(); })).empty()) return err;
    if (!(err = stage([&] { arabic_numbers(); })).empty()) return err;
    if (!(err = stage([&] { language_route(); })).empty()) return err;
    if (!(err = stage([&] { rescue_rereads(); })).empty()) return err;
    if (!(err = stage([&] { page_statistics(); })).empty()) return err;
    if (!(err = stage([&] { side_text(); })).empty()) return err;
    if (!(err = stage([&] { degree_words(); })).empty()) return err;
    return stage([&] { build_lines(); });
}

Engine::Engine() : impl_(new Impl) {}

Engine::~Engine() = default;

std::string Engine::init(const Options& opts) {
    impl_->initialized = false;
    return impl_->init(opts);
}

std::string Engine::run(const cv::Mat& bgr, ImageResult* result) { return run(bgr, RunControl(), result); }

std::string Engine::run(const cv::Mat& bgr, const RunControl& control, ImageResult* result) {
    if (!result) return "no result to write to";
    // Options::perf_hint: ADPF session over the engine threads (perf_hint.h).
    const Options& po = impl_->opts;
    const auto perf_t0 = std::chrono::steady_clock::now();
    if (po.perf_hint > 0) {
        const std::string pe = impl_->perf_hint.begin(
            po.perf_hint, static_cast<int64_t>(po.perf_hint_target_ms) * 1000000LL, po.threads,
            po.perf_hint_tick_ms);
        if (!pe.empty() && !impl_->perf_hint_warned) {
            std::fprintf(stderr, "%s\n", pe.c_str());
            impl_->perf_hint_warned = true;
        }
    }
    std::string r = impl_->run(bgr, control, result);
    if (po.perf_hint > 0)
        impl_->perf_hint.end(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - perf_t0).count());
    if (impl_->sched && impl_->opts.max_readers > 0) {
        for (const std::string& d : impl_->sched->drop_readers(static_cast<size_t>(impl_->opts.max_readers))) {
            // Looked up again when a page needs it.
            std::lock_guard<std::mutex> lk(impl_->optional_m);
            impl_->optional_ok.erase(d);
        }
    }
    static const bool trim_each = [] {
        const char* e = std::getenv("QUESEL_OCR_TRIM_EACH");
        return e && *e && *e != '0';
    }();
    if (trim_each) trim();
    static const bool rss_log = [] {
        const char* e = std::getenv("QUESEL_OCR_RSS_LOG");
        return e && *e && *e != '0';
    }();
    if (rss_log) {
        std::ifstream st("/proc/self/status");
        std::string line, rss, hwm;
        while (std::getline(st, line)) {
            if (line.rfind("VmRSS:", 0) == 0) rss = line.substr(6);
            if (line.rfind("VmHWM:", 0) == 0) hwm = line.substr(6);
        }
        std::fprintf(stderr, "rss lines=%zu rss=%s hwm=%s\n",
                     result ? result->lines.size() : 0, rss.c_str(), hwm.c_str());
    }
    static const bool arspace_log = [] {
        const char* e = std::getenv("QUESEL_OCR_DEBUG_ARSPACE");
        return e && *e && *e != '0';
    }();
    if (arspace_log && result) {
        std::fprintf(stderr, "arspace ins=%d del=%d\n", result->ar_spaces_inserted,
                     result->ar_spaces_deleted);
    }
    return r;
}

void Engine::trim() {
    if (!impl_->initialized) return;
    impl_->det.trim();
    if (impl_->has_det_photo) impl_->det_photo.trim();
    if (impl_->sched) impl_->sched->trim();
#if defined(__GLIBC__)
    malloc_trim(0);
#elif defined(__ANDROID__) && defined(M_PURGE)
    mallopt(M_PURGE, 0);
#endif
}

std::string Engine::run_pixels(const uint8_t* data, int width, int height, int stride_bytes,
                               PixelFormat fmt, ImageResult* result) {
    return run_pixels(data, width, height, stride_bytes, fmt, RunControl(), result);
}

std::string Engine::run_pixels(const uint8_t* data, int width, int height, int stride_bytes,
                               PixelFormat fmt, const RunControl& control, ImageResult* result) {
    if (!result) return "run_pixels: null result";
    if (!data) return "run_pixels: null data";
    if (width <= 0 || height <= 0) return "run_pixels: empty image";
    const bool rgb = fmt == PixelFormat::RGB888 || fmt == PixelFormat::BGR888;
    const int channels = rgb ? 3 : 4;
    if (stride_bytes < width * channels)
        return "run_pixels: stride_bytes too small";

    const auto t0 = Clock::now();
    cv::Mat bgr;
    uint8_t* p = const_cast<uint8_t*>(data);
    switch (fmt) {
        case PixelFormat::RGBA8888: {
            const cv::Mat src(height, width, CV_8UC4, p, stride_bytes);
            cv::cvtColor(src, bgr, cv::COLOR_RGBA2BGR);
            break;
        }
        case PixelFormat::BGRA8888: {
            const cv::Mat src(height, width, CV_8UC4, p, stride_bytes);
            cv::cvtColor(src, bgr, cv::COLOR_BGRA2BGR);
            break;
        }
        case PixelFormat::RGB888: {
            const cv::Mat src(height, width, CV_8UC3, p, stride_bytes);
            cv::cvtColor(src, bgr, cv::COLOR_RGB2BGR);
            break;
        }
        case PixelFormat::BGR888:
            bgr = cv::Mat(height, width, CV_8UC3, p, stride_bytes).clone();
            break;
        default:
            return "run_pixels: unknown pixel format";
    }
    const double conv_ms = elapsed_ms(t0, Clock::now());
    const std::string err = run(bgr, control, result);
    if (!err.empty()) return err;
    result->stages.decode_ms += conv_ms;
    return std::string();
}

bool Engine::initialized() const { return impl_->initialized; }

}  // namespace quesel_ocr
