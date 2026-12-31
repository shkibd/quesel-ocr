// One page of reading: the detector boxes, the crops and the reader state, and
// one method per stage of the pipeline.  PageRun lives for one run_page() call;
// everything that outlives a stage is a member here, so lambdas that run on
// scheduler worker threads may use it until sched->wait_idle().
#ifndef QUESEL_OCR_PAGE_RUN_H
#define QUESEL_OCR_PAGE_RUN_H

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "engine_impl.h"

#include "ctc_align.h"
#include "curved.h"
#include "line_crop.h"
#include "line_rules.h"
#include "recognizer.h"
#include "span_reread.h"

namespace quesel_ocr {

struct Engine::Impl::PageRun {
    Impl& e;
    Options& opts = e.opts;
    RecScheduler* sched = e.sched.get();
    ScriptClassifier& cls = e.cls;
    ScriptClassifier& cls_new = e.cls_new;
    OrientClassifier& orient = e.orient;
    WordTable& word_table = e.word_table;
    ArLexicon& ar_lex = e.ar_lex;
    ArLexicon& ckb_lex = e.ckb_lex;
    ArLexicon& ckb_route_lex = e.ckb_route_lex;
    LangRoute& lang_route = e.lang_route;
    const bool has_cls = e.has_cls;
    const bool has_cls_new = e.has_cls_new;
    const bool has_orient = e.has_orient;
    const bool has_det_photo = e.has_det_photo;
    std::vector<TtaKind>& tta_kinds = e.tta_kinds;
    std::map<std::string, std::string>& page_recs = e.page_recs;

    const cv::Mat& bgr;
    ImageResult res;
    Clock::time_point t0;
    std::mutex missing_m;
    std::vector<std::pair<std::string, std::string>> flat_missing;

    std::vector<DetBox> boxes;
    std::vector<cv::Mat> crops;
    std::vector<std::array<double, 9>> crop_to_image;  // crop -> page pixels
    std::vector<cv::Mat> alt_crops;                    // the flat crop of a curved box
    std::vector<std::array<double, 9>> alt_to_image;
    std::vector<char> alt_valid;
    std::vector<char> valid;
    std::vector<size_t> jobs;  // boxes with a crop, in reading order
    std::vector<char> is_curved;
    std::vector<CurvedStrip> curved_strip;
    std::vector<std::array<double, 9>> curved_geom;
    const std::array<double, 9> identity9 = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    struct LatinFacts {
        std::vector<uint32_t> letters;
        std::string signs;       // digits and signs, without spaces
        int spaces = 0;
        bool other = false;      // a letter of another script
        int accents = 0;         // accented letters
        bool accent = false;
        bool odd_case = false;   // "iSTANBUL": a small letter before two capitals
        bool capitals = false;   // less than a quarter small letters
    };

    struct LineGeom {
        std::array<double, 9> m{};
        double h = 0.0;
        int w = 0;
        // Non-empty when the reading came from a restacked row: the
        // character cells map spans back to the upright column.
        std::vector<CtcCell> cells;
    };
    struct CandState {
        int cls_idx = -1;
        std::string dir;
        RecOutcome oc;
        bool need_job = false;
    };
    struct VarState {
        cv::Mat crop;
        std::array<double, 9> geom{};
        double geom_h = 0.0;
        int geom_w = 0;
        RecOutcome oc;
    };
    struct LineState {
        std::mutex m;
        RecOutcome by_box;
        std::string reader_dir;
        bool routed = false;
        LineGeom geom;
        int crop_origin = 0;  // 0 = crops[i], 1 = alt_crops[i], 2+k = variants[k]
        bool pre_pass = true;
        std::vector<CandState> cands;
        int cand_pending = 0;
        bool cascade_selected = false;
        int cascade_skip = 0;
        bool cascade_has1 = false;
        bool cascade_has2 = false;
        bool cascade_ok1 = false;  // reader loaded (configured dirs only)
        bool cascade_ok2 = false;
        int cascade_pending = 0;
        bool cascade_part = false;  // --cascade-span: only `cascade_cut` is read again
        FrameSpan cascade_cut;
        RecOutcome cascade_out1;
        RecOutcome cascade_out2;
        bool cascade_used = false;
        bool readers_agree = false;  // first and second reading have the same letters
        bool tta_selected = false;
        int tta_skip = 0;
        bool tta_reread = false;
        bool orient_skipped = false;
        float p180 = 1.0f;
        std::vector<VarState> variants;
        int tta_pending = 0;
        // Final reading came from a --tall-restack / --invert-reread
        // re-read; uses --rescue-min-conf and skips the revive rule.
        bool rescued = false;
        // The reading before the rescue came from the Arabic reader, so
        // --rescue-min-conf-arabic (not --rescue-min-conf) applies.
        bool rescue_weak_scale = false;
    };


    // ---- the page while it is read --------------------------------------
    // Everything a stage leaves for a later stage lives here, so a lambda that
    // runs on a worker thread may use it until sched->wait_idle().
    bool debug_cls = false;
    double load_start = 0.0;
    Clock::time_point rec_start{};
    Clock::time_point cls_start{};
    std::mutex err_m;
    std::string chain_err;
    // The first error of a worker thread wins; later ones would only hide it.
    void set_error(const std::string& e) {
        std::lock_guard<std::mutex> lk(err_m);
        if (chain_err.empty()) chain_err = e;
    }
    Clock::time_point cls_done_tp{};
    bool cls_had_any = false;

    std::vector<RecOutcome> base_by_box;
    std::vector<std::string> diag_cls, diag_top2;
    std::vector<float> diag_p1, diag_p2;
    std::vector<char> cascade_used, tta_reread_all;
    std::vector<ScriptPrediction> preds;
    std::vector<ScriptPrediction> p3;  // --script-cls-new, empty when not loaded
    std::vector<float> kana_whole;
    std::vector<std::string> classes;
    std::vector<int> new_map;
    int primary_classes = 0;
    int num_classes = 0;
    int kana_idx = -1;
    bool shared_prep = false;

    std::vector<std::unique_ptr<LineState>> ls;
    bool new_script_page = false;
    int new_page_class = -1;
    bool japanese_page = false;
    int kana_conf_count = 0;
    int nonbase_conf = 0;
    bool base_unreadable = false;
    bool base_page = true;
    std::vector<ScriptPrediction> final_preds;
    double post_ms = 0.0;
    double med_conf = 0.0;
    double cjk_frac = 0.0;
    int prior_idx = -1;
    bool prior_strong = false;
    std::vector<char> prior_rare;

    std::map<std::string, std::string> dir_class;
    std::string latin_dir, cjk_dir;
    std::string check_latin_dir;
    bool tta_enabled = false;
    bool orient_gate = false;
    bool script_checks = false;
    int check_latin = -1;
    int check_scripts[2] = {-1, -1};

    PageRun(Impl& impl, const cv::Mat& image);

    // The result lists the directories it wanted but could not load.
    void add_missing(const std::string& dir);
    // Optional reader dirs load at most once per Engine; on failure the caller
    // behaves as if the option were not set and the image records the dir.
    bool ensure_opt(const std::string& dir);
    int reader_threads(const std::string& dir) const { return e.sched_reader_threads(dir); }
    bool cancelled() const { return e.cancelled(); }

    // Script readers of the page (script_rec_dirs with --flat-rec applied).
    const std::string& raw_reader_dir_for(const std::string& script) const { return e.raw_reader_dir_for(script); }
    const std::string& reader_dir_for(const std::string& script) const { return e.reader_dir_for(script); }
    bool sure_by_words(const RecOutcome& oc) const { return e.sure_by_words(oc); }
    // A stopped run ends its jobs with an error too: that says nothing about the reader.
    void mark_optional_missing(const std::string& dir) {
        if (!cancelled()) e.mark_optional_missing(dir);
    }
    bool optional_missing(const std::string& dir) const { return e.optional_missing(dir); }
    WordSpaceParams word_params() const { return e.word_params(); }
    int page_language(const std::vector<std::string>& texts, ImageResult* r) const {
        return e.page_language(texts, r);
    }
    bool not_kurdish(const std::vector<std::string>& texts) const { return e.not_kurdish(texts); }
    bool unsure(std::vector<float> confs) const { return e.unsure(std::move(confs)); }
    int arabic_ext_page(const std::vector<std::string>& texts, std::vector<float> confs) const {
        return e.arabic_ext_page(texts, confs);
    }
    static std::vector<size_t> longest_lines(const std::vector<std::string>& texts) {
        return Impl::longest_lines(texts);
    }
    bool arabic_ext_wins(const std::vector<std::pair<float, float>>& c, bool kurdish,
                         const std::vector<std::string>& texts) const {
        return e.arabic_ext_wins(c, kurdish, texts);
    }
    static bool lex_rule_applies(const std::vector<std::string>& texts, int sorani_lines) {
        return Impl::lex_rule_applies(texts, sorani_lines);
    }

    // Detector input, page pass, photo pass, picture blocks, missed text,
    // joining and areas to skip.
    std::string detect_page();
    // --ar-merge-boxes: merge co-linear word boxes of an Arabic page.
    void merge_arabic_boxes();
    // One crop per box, curved strips included.
    void make_crops();
    // More than 60 % of the line's upright box lies in one of the areas the
    // app does not need.
    bool in_skip_area(const DetBox& b) const;

    // Everything from the first reading to the finished lines.
    std::string run();


    // ---- one method per stage, in the order run() calls them -------------
    std::string init_lines();
    void create_line_states();
    void init_page_state();
    void decide_page();
    std::string kana_page();
    void page_prior();
    void apply_latin_word_evidence();
    void pad_arabic_crops();
    void init_chains();
    std::string route_lines();
    void route_plain();
    void route_base_page();
    void route_classified();

    // Script of a line in the page context and its configured reader.
    int effective_class(int idx) const;
    const std::string& reader_dir_for_class(int idx) const;
    const std::string& raw_reader_dir_for_class(int idx) const;
    int script_index(const char* name) const;
    bool icon_like(size_t i) const;
    LatinFacts latin_facts(const std::string& t);
    bool check_prefers(size_t i, const RecOutcome& alt, int a, const RecOutcome& cur, int c);
    bool mixes_scripts(const std::string& text);
    bool latin_check_wanted(const LineState& st, const cv::Mat& crop);
    static bool accent_next_to_digit(const std::string& t);

    // The per-line chains: script check, cascade, TTA, dual crop.
    void finish_routing(size_t i);
    void start_route_by_text_stage(size_t i);
    void start_cyrillic_try(size_t i);
    void start_script_check_stage(size_t i);
    void start_cascade_stage(size_t i);
    void start_cascade_combine(size_t i);
    void start_latin_check_stage(size_t i);
    void start_tta_stage(size_t i);
    void start_tta_variants(size_t i, float p180);
    void start_tta_combine(size_t i);
    void start_dual_stage(size_t i);

    // After the chains.
    void read_again(const std::string& dir, const std::vector<size_t>& lines,
                    std::vector<RecOutcome>* outs, std::vector<char>* got);
    std::string ckb_page();
    void arabic_numbers();
    void language_route();
    void rescue_rereads();
    void page_statistics();
    void side_text();
    void degree_words();
    // The crop the reading of line i comes from (crop_origin).
    const cv::Mat* used_crop(size_t i) const;
    void build_lines();

    // Spelling fixes, reading order and the result of the page.
    void finish(ImageResult* result);
    void note_flat_missing(const std::vector<std::pair<std::string, std::string>>& ms);
    void fix_ar_spelling();
    void fix_look_alikes();
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_PAGE_RUN_H
