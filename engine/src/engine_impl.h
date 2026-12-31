// Declarations of Engine::Impl, the state behind the public Engine class: the
// loaded models, the options and the reader scheduler.  The page-level work is
// in page_run.h.
#ifndef QUESEL_OCR_ENGINE_IMPL_H
#define QUESEL_OCR_ENGINE_IMPL_H

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "quesel_ocr/quesel_ocr.h"

#include "ar_lexicon.h"
#include "detector.h"
#include "lang_route.h"
#include "line_crop.h"
#include "line_text.h"
#include "orient_cls.h"
#include "perf_hint.h"
#include "recognizer.h"
#include "script_cls.h"
#include "util.h"
#include "word_space.h"

namespace quesel_ocr {

struct Engine::Impl {
    struct PageRun;  // one page of reading (page_run.h)

    PerfHint perf_hint;  // Options::perf_hint session (perf_hint.h)
    bool perf_hint_warned = false;
    Options opts;
    Detector det;
    Detector det_photo;                  // --det-photo (non-screenshot images)
    bool has_det_photo = false;
    ScriptClassifier cls;
    bool has_cls = false;
    ArLexicon ar_lex;   // --ar-space-lex
    ArLexicon ckb_lex;  // --ckb-space-lex
    ArLexicon ckb_route_lex;  // --ckb-route-lex
    LangRoute lang_route;     // --lang-route
    WordTable word_table;     // --word-table
    std::vector<std::string> init_missing;  // optional files init() could not load
    OrientClassifier orient;
    bool has_orient = false;
    // Optional second classifier that only flags scripts the primary one has no class for.
    ScriptClassifier cls_new;
    bool has_cls_new = false;
    // Reads all lines: one queue for all readers.
    std::unique_ptr<RecScheduler> sched;
    std::vector<TtaKind> tta_kinds;
    // Per-instance allocator cap and reader OpenMP blocktime (resolved in
    // init(), passed to every pool allocator/reader net this Engine creates).
    size_t pool_cap = 0;
    int reader_blocktime = -1;
    bool initialized = false;
    // Optional model directories: true = loaded, false = found unusable
    // (missing directory/files or a failed load/Tesseract init).  Absent =
    // not tried yet.  An unusable optional directory is remembered for this
    // Engine: no retry until init() is called again.
    std::map<std::string, bool> optional_ok;
    std::set<std::string> optional_warned;
    // Line chains run on scheduler worker threads, so the optional-model
    // state is guarded (one load of a directory at a time).
    mutable std::mutex optional_m;

    bool optional_missing(const std::string& dir) const {
        std::lock_guard<std::mutex> lk(optional_m);
        auto it = optional_ok.find(dir);
        return it != optional_ok.end() && !it->second;
    }

    void mark_optional_missing(const std::string& dir) {
        if (dir.empty()) return;
        std::lock_guard<std::mutex> lk(optional_m);
        optional_ok[dir] = false;
        if (optional_warned.insert(dir).second) {
            std::fprintf(stderr, "quesel_ocr: optional model unavailable: %s\n", dir.c_str());
        }
    }

    // Cheap init-time check: a configured optional directory that does not
    // exist is marked missing immediately, so the first image already behaves
    // as if the option were not set.  Existing directories are loaded lazily
    // (or eagerly where the pipeline has always done so).
    void preflight_optional_dir(const std::string& dir) {
        if (dir.empty() || dir == opts.rec_dir) return;
        auto it = optional_ok.find(dir);
        if (it != optional_ok.end()) return;
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) mark_optional_missing(dir);
    }

    int sched_reader_threads(const std::string& dir) const {
        const bool cascade_pool = dir == opts.cascade_rec_dir ||
                                  dir == opts.cascade_rec2_dir;
        if (dir != opts.rec_dir && cascade_pool && opts.cascade_threads > 1)
            return opts.cascade_threads;
        return 1;
    }

    // Loads an optional reader directory at most once per Engine; on failure
    // remembers it as missing and returns false (the caller then behaves as if
    // the option were not set).  The base --rec reader is always available.
    bool ensure_optional_reader(const std::string& dir, int threads) {
        if (dir.empty() || dir == opts.rec_dir) return true;
        std::lock_guard<std::mutex> lk(optional_m);
        auto it = optional_ok.find(dir);
        if (it != optional_ok.end()) return it->second;
        std::string perr;
        const bool ok = sched && sched->ensure_reader(dir, std::max(1, threads), &perr);
        optional_ok[dir] = ok;
        if (!ok) {
            if (optional_warned.insert(dir).second) {
                std::fprintf(stderr, "quesel_ocr: optional model unavailable: %s\n",
                             dir.c_str());
            }
        }
        return ok;
    }

    // The page is Uyghur, Urdu, Pashto or Sindhi by its letters, or (--lang-route)
    // Persian, Urdu or Uyghur by its words, rather than Sorani.
    // The Sorani rules alone take Persian for Kurdish (shared words and letters).
    bool not_kurdish(const std::vector<std::string>& texts) const;

    // --rec-arabic-ext: 2 = the page is Persian, Urdu, Punjabi, Uyghur, Pashto or Sindhi by its words
    // (--lang-route) or letters: read it with that reader. 1 = unknown, but the Arabic reader is
    // unsure of it (it cannot read Nastaliq): try some lines. 0 = leave the page.
    int arabic_ext_page(const std::vector<std::string>& texts, std::vector<float> confs) const;
    bool unsure(std::vector<float> confs) const;
    // The three longest lines, to be tried first.
    static std::vector<size_t> longest_lines(const std::vector<std::string>& texts);
    // The tried lines (confidence before, after) decide for the page. A page taken for Kurdish is
    // about as sure in either reader: there the letters of the new reading decide.
    bool arabic_ext_wins(const std::vector<std::pair<float, float>>& c, bool kurdish,
                         const std::vector<std::string>& texts) const;

    // --ckb-route-lex compares the Sorani and the Arabic word table only, so text in another
    // language can look Kurdish. The Arabic reader reads Sorani's own letters in every longer
    // Kurdish text: without any, more than 30 words are not Kurdish.
    static bool lex_rule_applies(const std::vector<std::string>& texts, int sorani_lines);

    // Script readers of the current page: script_rec_dirs with --flat-rec applied.
    std::map<std::string, std::string> page_recs;

    WordSpaceParams word_params() const;

    // Every word of the reading is known (--word-sure): no second reading.
    bool sure_by_words(const RecOutcome& oc) const;

    // --lang-route: index of the page's language, or -1.
    int page_language(const std::vector<std::string>& texts, ImageResult* res) const;

    // The configured directory of a script, without the missing-model
    // fallback (used to know which optional model an image wanted).
    const std::string& raw_reader_dir_for(const std::string& script) const;

    // Reader routing: a known-missing optional reader behaves as unmapped and
    // the line keeps the base reading.
    const std::string& reader_dir_for(const std::string& script) const;

    // fp16 for one model directory: off for the names in --fp32-models.
    bool fp16_for(const std::string& dir) const;

    std::string init(const Options& o_in);

    // One picture. --small-max-aspect: a small wide picture that turns out to be a page in Myanmar
    // is read once more as a screenshot-like one, because its reader does worse with the larger
    // boxes found at the photo scale (docs/MODEL-CHANGES.md, "Small wide pictures").
    std::string run(const cv::Mat& bgr, const RunControl& control, ImageResult* result);

    const RunControl* ctl = nullptr;  // of the run in progress
    bool cancelled() const;

    std::string run_pages(const cv::Mat& bgr, ImageResult* result);

    // --reading-order: the finished lines, column by column.
    static void sort_lines(std::vector<TextLine>* lines);

    std::string run_page(const cv::Mat& bgr, ImageResult* result);
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_ENGINE_IMPL_H
