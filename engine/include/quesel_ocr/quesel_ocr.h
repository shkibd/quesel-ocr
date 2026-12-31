// quesel_ocr: PP-OCRv6 detector + recogniser on ncnn.
//
// The pipeline mirrors tools/ref/ppocr_ref.py (ONNX Runtime reference) step by
// step: BGR decode -> DetResizeForTest -> ImageNet normalisation -> DB
// post-processing (min-area rect, analytic unclip) -> perspective crop ->
// rec resize/pad/normalise -> CTC greedy decode.
#ifndef QUESEL_OCR_QUESEL_OCR_H
#define QUESEL_OCR_QUESEL_OCR_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace quesel_ocr {

struct Point {
    float x = 0.f;
    float y = 0.f;
};

struct Word {
    std::string text;
    std::array<Point, 4> points{};
    float confidence = 0.f;
};

struct Char {
    std::string text;  // one UTF-8 character
    std::array<Point, 4> points{};
};

struct TextLine {
    std::string text;
    std::array<Point, 4> points{};
    float confidence = 0.f;
    float det_confidence = 0.f;
    // Reader model directory that produced the final reading (debug: the CLI
    // writes it to the JSONL only when QUESEL_OCR_DEBUG_READER is set).
    std::string reader;
    // Per-line gate signals of the final reading (written to the JSONL only
    // with --line-debug 1).
    float min_prob = 0.f;
    float min_margin = 0.f;
    // From left to right on the picture, also in Arabic and Hebrew lines (`text` is in reading
    // order there, so the first word of `text` is the last one here).
    std::vector<Word> words;
    // As the reader wrote them: the spelling steps at the end of a page (look-alike letters, digits
    // of one series) change `text` and `words` only.
    std::vector<Char> chars;
};

struct StageTimes {
    double decode_ms = 0.0;    // filled by the caller (CLI), excluded from total
    double det_pre_ms = 0.0;
    double det_infer_ms = 0.0;
    double det_post_ms = 0.0;
    double crop_ms = 0.0;
    double cls_ms = 0.0;       // script classifier (0 when disabled)
    double load_ms = 0.0;      // lazy per-script reader loading (excluded from rec)
    double rec_ms = 0.0;
    double total_ms = 0.0;     // decode excluded
};

struct ImageResult {
    int width = 0;
    int height = 0;
    std::vector<TextLine> lines;
    StageTimes stages;
    int cascade_lines = 0;      // lines re-read by the cascade reader (0 when off)
    int cascade_skipped = 0;    // low-confidence lines skipped as hopeless (empty/small/symbol)
    int tta_lines = 0;          // lines re-read by test-time augmentation (0 when off)
    int tta_skipped = 0;        // low-confidence lines skipped as hopeless (empty/small/symbol)
    // Rescue re-read counters (--tall-restack / --invert-reread; 0 when off).
    // Not written to the JSONL; printed on stderr when QUESEL_OCR_DEBUG_REREAD is set.
    int restack_lines = 0;      // tall crops tried with a restacked row
    int restack_changed = 0;    // ... where the restacked reading won
    int invert_lines = 0;       // crops tried with a polarity variant
    int invert_changed = 0;     // ... where a polarity variant won
    // Curved-line counters (debug/reporting; not written to JSONL).
    int det_boxes = 0;
    int det_curved = 0;
    int curved_crops = 0;
    int curved_lines = 0;
    // --rec-ckb page decision counters (debug/reporting; not written to JSONL).
    int ckb_arabic_lines = 0;
    int ckb_sorani_lines = 0;
    double ckb_lex_llr = 0.0;  // --ckb-route-lex page score
    int ckb_lex_words = 0;
    int ckb_triggered = 0;
    int ckb_lines = 0;
    std::string page_language;  // --lang-route decision ("" = none)
    int lang_words = 0;         // words replaced by the --lang-rec reader
    // Arabic/Sorani space corrector edits on this image (--ar-space-fix).
    int ar_spaces_inserted = 0;
    int ar_spaces_deleted = 0;
    int word_spaces_inserted = 0;  // --word-table
    int words_fixed = 0;
    int side_lines = 0;    // lines read again from a straightened view (--side-text)
    int side_mirrors = 0;  // mirror images of a line dropped
    int skipped_lines = 0; // lines left out because of RunControl::skip_areas
    // Optional model directories this image wanted but could not use (missing
    // directory/files, load or Tesseract init failure).  The engine ran as if
    // the corresponding option were not set; an app can download these and
    // re-run the image with a new Engine / init().
    std::vector<std::string> missing_models;
};

struct Options {
    std::string det_dir;                 // det.ncnn.param/.bin + cfg.txt
    std::string det_photo_dir;           // optional: detector for images that are not
                                         // screenshot-like (aspect < det_max_aspect); ncnn only
    std::string rec_dir;                 // rec.ncnn.param/.bin + cfg.txt/dict.txt
    int threads = 4;                     // detector ncnn threads
    int rec_workers = 4;                 // recogniser worker threads (num_threads=1 each)
    // OpenMP busy-wait block time in milliseconds for every ncnn::Net; -1 keeps the
    // ncnn default (20).  0 made the multi-threaded detector 3x slower on the Snapdragon 845
    // (threads sleep after every layer); the single-threaded nets do not use it.
    int omp_blocktime = -1;
    // OpenMP block time for reader nets only (`--rec-omp-blocktime`); -1 uses
    // omp_blocktime.  Reader workers running a multi-threaded cascade reader
    // (--cascade-threads N) want a different spin setting from the detector;
    // the detector, classifiers and orientation net always use omp_blocktime.
    int rec_omp_blocktime = -1;
    bool fp16 = false;                   // ncnn fp16 storage/arithmetic/packed
    bool vulkan_det = false;             // Android build only (NCNN_VULKAN)
    bool vulkan_rec = false;             // Android build only (NCNN_VULKAN)
    bool big_cores = false;              // detector and calling thread on the big cores only
    int limit_side_len = 0;              // 0 = take from det cfg.txt
    std::string limit_type;              // empty = take from det cfg.txt
    // Multi-script mode (optional). script_cls_dir points at the ncnn script
    // classifier directory; script_rec_dirs maps classifier class name ->
    // recogniser model directory (classes without an entry fall back to
    // rec_dir). Script readers are loaded lazily on first use.
    std::string script_cls_dir;
    // Optional second classifier (e.g. the 27-class v3) used only for scripts the primary
    // classifier has no class for; its confident predictions (>= cls_new_thresh) override
    // the primary one on pages with evidence for that script.
    std::string script_cls_new_dir;
    double cls_new_thresh = 0.8;
    double cls_new_page_thresh = 0.7;  // page evidence for a new script (see pipeline)
    // Page-level script decisions need a share of the page's lines as well as
    // a count (the count minimum is 2 for a new script, 1 for the others; a
    // third of a tiny page still counts).  A share of 0 keeps the old
    // count-only rule.
    double cls_new_page_share = 0.05;   // --cls-new-page-share
    double cls_fastpath_share = 0.05;   // --cls-fastpath-share
    double cls_kana_page_share = 0.005;  // --cls-kana-page-share
    // Fast-path guard for the primary classifier's non-base scripts (hangul, cyrillic,
    // arabic, greek, thai, devanagari): a line of one of them with probability >= this
    // turns the page fast path off (0 = off; cls_fastpath_thresh covers new scripts).
    double cls_fastpath_old = 0.0;
    std::map<std::string, std::string> script_rec_dirs;
    // --flat-rec SCRIPT=DIR: the script's reader on page-like images, where at least
    // flat_rec_share of the pixels have one tone (web pages, app screens, scans).
    std::map<std::string, std::string> flat_rec_dirs;
    double flat_rec_share = 0.5;         // --flat-rec-share
    // Lines with top-1 script probability below this are read by the top-2
    // readers and the better result is kept.
    float cls_top2_thresh = 0.65f;
    // A page is treated as Japanese when any line is classified kana with
    // probability >= this threshold; kana and han lines then use --rec-kana.
    float cls_kana_page_thresh = 0.65f;
    // On a Japanese page, lines of other scripts get a kana-reader candidate only when
    // their top-1 script probability is below this (han/other_symbol lines always do).
    double kana_cand_below = 0.8;
    // A line's top-2 candidate reader is added only when some line of the page has that
    // script as its top-1 at >= cls_top2_thresh (a stray Arabic top-2 on a Japanese page
    // cost a third reader per line).
    bool top2_page_evidence = false;
    // A line whose top-1 script is kana below cls_top2_thresh, on a page that is not Japanese
    // and has no line classified kana at >= cls_top2_thresh, is read by its top-2 script's
    // reader instead of the kana reader (the v6 small reader, the slowest one). Latin UI
    // lines misclassified as kana cost 2.2-3.3 s per page on a Snapdragon 662.
    bool kana_top1_evidence = false;
    // A line whose base (v6 tiny) reading is non-blank with confidence >= this neither counts
    // as page evidence for a new-script class (script_cls_new) nor moves to one (0 = off).
    // The new-script classifier calls small Latin web text Malayalam/Georgian at 0.5-0.7;
    // the page then leaves the base fast path and every line goes to a v5 or Tesseract reader
    // (4.8 s on a Snapdragon 662 for a 19-line page the base reader read at 0.98).
    double new_script_base_veto = 0.0;
    // Page-level script prior: when confident long lines (width >= 2*height
    // and >= 64 px, top-1 script probability >= 0.8) of the page are
    // dominated by a non-base script S (share >= page_prior_share), every
    // uncertain line (top-1 probability < page_prior_below), every
    // other_symbol line and every short Latin line also gets S's reader as a
    // candidate; the existing confidence * script-share pick decides. A page
    // with such a dominant non-base script also never takes the base fast
    // path, unless the base reader already reads a confident S line with
    // confidence >= 0.8 (then the classifier evidence is ignored). Off by
    // default.
    bool page_prior = false;
    double page_prior_share = 0.5;
    double page_prior_below = 0.8;
    // With at least this many confident long S lines the base reader's confidence no
    // longer matters (it reads Cyrillic as Latin look-alikes, "METPO", at 0.9 and more),
    // and lines of scripts rare on the page get S's reader too. 0 = off.
    int page_prior_strong = 0;
    // Page fast path guard: if any line's top-1 class is a script the base
    // reader cannot read (anything other than latin / han / kana / other_symbol;
    // the legacy 9-class "han_kana" name is also accepted as base-readable) with
    // probability >= this threshold, the base fast path is disabled for that
    // page and every line is routed normally (so e.g. a garbage base reading
    // with high confidence on a new-script page cannot keep the page on the
    // base reader).  0 disables the check.
    float cls_fastpath_thresh = 0.65f;
    // Line-level routing gate: on a routed page, a line whose top-1 script is one the base
    // reader covers (latin, han_kana) keeps the base reading when its confidence is >= this
    // value, so only uncertain or other-script lines pay for a per-script reader (0 = off).
    double route_keep_conf = 0.9999;
    // Same for lines whose top-1 script is another one (the classifier is noisy on UI
    // fragments and icons; a confident base reading there is usually right) (0 = off).
    double route_keep_conf_other = 0.0;
    // Load every per-script reader at init instead of on first use (an app can init in the
    // background; otherwise the first page that needs a reader pays for loading it).
    bool preload_readers = false;
    // After routing, re-read a line with the per-script reader of the script its own
    // reading is dominated by when that reader differs from the one that produced it
    // (fixes lines the script classifier sent to the wrong reader). Base-reader lines
    // are left alone. Off by default.
    bool route_by_text = false;
    // Arabic-script orthographic variants: when the page uses Persian/Kurdish-only
    // letters (peh, tcheh, jeh, gaf, veh, oe, yeh-with-small-v, ae, lam/reh-with-v,
    // noon-with-v), also map Arabic YEH (U+064A) and ALEF MAKSURA (U+0649) to Farsi
    // YEH (U+06CC) and, on Kurdish pages, Arabic HEH (U+0647) to AE (U+06D5). General
    // code-point rule, no word list. Off by default (Arabic-script GT usually keeps
    // Arabic forms).
    bool arabic_variant_norm = false;
    // Arabic/Sorani space-only corrector (--ar-space-fix 0|1; off by default).
    // It may only insert or delete ASCII spaces between Arabic-script letters,
    // on lines read by the --rec-arabic / --rec-ckb readers.  `ins`/`del` are
    // visual log-odds thresholds; the w_* values weigh the CTC space-class
    // probability, the inter-peak frame gap and the crop's baseline ink.  With
    // --ar-space-lex / --ckb-space-lex a unigram+bigram Viterbi runs over the
    // space-stripped Arabic span and each disagreement with the reader costs
    // lex_margin.
    bool ar_space_fix = false;
    double ar_space_ins = 1.0;
    double ar_space_del = -1.0;
    double ar_space_w_ps = 3.0;
    double ar_space_w_gap = 0.6;
    double ar_space_w_ink = 1.0;
    double ar_space_w_gappx = 0.5;
    double ar_space_lex_margin = 1.0;
    double ar_space_lex_vis = 1.0;
    double ar_space_lex_uni = 0.35;
    double ar_space_lex_bi = 0.25;
    double ar_space_lex_oov = -14.0;
    double ar_space_lex_oov_len = 1.0;
    std::string ar_space_lex_dir;   // --ar-space-lex DIR (Arabic table)
    std::string ckb_space_lex_dir;  // --ckb-space-lex DIR (Sorani table)
    // Vertical/horizontal padding of the crop quads passed to the Arabic and
    // Sorani readers (--ar-crop-pad-y/x F, fraction of the box height; 0 = off),
    // clamped to half the gap to a neighbouring box.
    double ar_crop_pad_y = 0.0;
    double ar_crop_pad_x = 0.0;
    // Merge co-linear Arabic word boxes before reading (--ar-merge-boxes 0|1;
    // off by default) with the angle/overlap/height/gap guards.
    bool ar_merge_boxes = false;
    double ar_merge_angle = 8.0;
    double ar_merge_overlap = 0.6;
    double ar_merge_hmin = 0.7;
    double ar_merge_hmax = 1.4;
    double ar_merge_gap = 0.7;
    // Sorani Kurdish page re-reader (--rec-ckb DIR; empty = off). After all normal
    // re-reads, lines whose final reader is the --rec-arabic reader are counted:
    // if at least --ckb-min-lines of them (or >= 1 and at least a third of the
    // page's Arabic-reader lines) contain a Sorani-only letter (U+0695, U+06B5,
    // U+06CE, U+06C6, U+06D5), the page is Kurdish: every Arabic-reader line is
    // re-read by this reader and the Kurdish reading replaces the Arabic one
    // unless it is empty. Loaded lazily on the first triggered page.
    std::string rec_ckb_dir;
    int ckb_min_lines = 2;               // --ckb-min-lines
    // --ckb-route-lex DIR: Sorani word table (same format as --ckb-space-lex).
    // When set together with --ar-space-lex, a page whose Arabic-reader words
    // score higher under this table than under the Arabic table (sum of
    // log P_ckb(w) - log P_ar(w) over words known to either table, unknown side
    // scored --ckb-route-lex-oov) above --ckb-route-lex-margin also counts as
    // Kurdish for --rec-ckb. Empty = off (Sorani-letter rule only).
    std::string ckb_route_lex_dir;
    double ckb_route_lex_margin = 0.0;   // --ckb-route-lex-margin
    double ckb_route_lex_oov = -18.0;    // --ckb-route-lex-oov
    // Reader for the numbers of Arabic-script lines (--rec-arabic-numbers DIR). The Arabic
    // reader drops and repeats digits, Persian ones above all. A line with a number is read
    // again with this reader and its numbers are taken over; the words stay. Empty = off.
    std::string rec_arabic_numbers_dir;
    // Second Arabic-script reader (--rec-arabic-ext DIR) for Persian, Urdu (Nastaliq
    // too), Punjabi, Uyghur, Pashto and Sindhi. A page in one of them by its words (--lang-route) or letters is
    // read again with it. On other pages where the Arabic reader's median line confidence is
    // below --arabic-ext-below, the three longest lines are tried, and the page is read again if
    // their confidence rises by --arabic-ext-margin on average to at least
    // --arabic-ext-min. A line keeps its first reading
    // where the new one is --arabic-ext-keep less sure. Never on pages with Sorani
    // letters.
    std::string rec_arabic_ext_dir;
    float arabic_ext_below = 0.90f;
    float arabic_ext_margin = 0.20f;
    float arabic_ext_min = 0.70f;
    float arabic_ext_keep = 0.10f;
    // Eastern Arabic digits are written as printed; true writes them as 0-9 (--ascii-digits 1).
    bool ascii_digits = false;
    // Word table (--word-table DIR): corrects lines of the ncnn readers in Latin, Cyrillic and Greek
    // letters. Words of the table are never changed. An unknown run of letters is split where the
    // reader dropped a space ("MONDAYWHOBUYS"), or replaced by a word of the table that the reader
    // gave nearly the same probability ("wi1liams" -> "williams"). See src/word_space.h.
    std::string word_table_dir;
    double word_fix_weight = 0.5;   // weight of the word frequencies against the reader; 0 = spaces only
    // Cascade: a line of nothing but common words is not read again when its least sure character has
    // at least this probability (0 = off).
    double word_sure = 0.0;
    // A line that only the second reading lifts over min_conf is also kept, below
    // cascade_revive_conf, when both readings have the same letters apart from accents.
    bool revive_agree = false;
    // A line read turned (tta_variants) counts as passing the filters at once, without cascade_revive_conf, when
    // the turned reading has this confidence, is at least 0.15 surer than before and has four letters or digits.
    // 0 = off.
    double revive_turned = 0.0;
    // Capitals of Cyrillic and Greek look like Latin ones, and the base reader is sure of its
    // look-alikes ("HAWA").  A line of unknown words whose Cyrillic or Greek probability is at
    // least script_check is read by that script's reader too, and the words (--word-table) and
    // the script probabilities decide.  A line read as Cyrillic or Greek is held against the
    // base reading in the same way.  0 = off.
    double script_check = 0.0;
    double script_check_weight = 1.5;  // weight of the log ratio of the script probabilities
    // Latin lines of the base reader with a confidence under latin_check, and lines with accents or
    // unknown words under latin_check_accent, are read by a second Latin reader too.  With
    // the same letters its accents are taken, otherwise the words (--word-table) decide.  0 = off.
    double latin_check = 0.0;
    std::string latin_check_dir;  // the reader for this check (--latin-check-rec), default --rec-latin
    double latin_check_accent = 1.01;
    // Pages with more boxes than this check only lines of 4 letters or more with unknown words and a
    // confidence of 0.5 to latin_check (0 = every page alike). Saves time on screens.
    int latin_check_lines = 0;
    // Text seen from the side, thick letters, and words that stand on their own mirror image: a line with
    // a confidence under side_text is read again by side_rec_dir from a crop with upright sides that is 1.5 and
    // 2.2 times as wide as the text looks, and without the mirror image when the box holds one. An unsure line
    // that is the mirror image of the line above it is dropped. 0 = off.
    double side_text = 0.0;
    std::string side_rec_dir;
    double side_mirror = 0.5;       // correlation from which two halves are a word and its mirror image
    double side_min_height = 24.0;  // only boxes this high (image pixels)
    int side_lines = 6;             // at most so many lines of a page, the highest first
    // On a page that the base reader reads well, a line with a script it cannot read (probability
    // at least line_route) and a base confidence under line_route_keep goes to the reader of that
    // script; the reading with the higher confidence stays.  0 = off.
    double line_route = 0.0;
    double line_route_keep = 0.9;
    // Lines under min_conf are kept from this confidence on when at least 60 % of their characters
    // belong to words of the table and one of these has 5 letters or more. 0 = off.
    double min_conf_words = 0.6;
    double word_fix_margin = 2.4;   // log gain a replacement needs
    double word_space_bias = 6.0;
    double word_space_min = 0.002;
    double word_space_margin = 1.0;
    double word_space_oov = -15.0;
    // Page language rule (--lang-route DIR, --lang-rec LANG=DIR, repeatable):
    // languages whose letters the base reader cannot write or often gets wrong
    // (Vietnamese, Azerbaijani, Romanian, Turkish).
    // A page whose readings hold at least --lang-min-words typical words of one
    // of them, and at least --lang-min-share of its words of that script, is
    // read a second time by the language's reader; words holding a letter the
    // fast reader lacks replace the first reading.  Needs both options.
    std::string lang_route_dir;
    std::map<std::string, std::string> lang_rec_dirs;
    int lang_min_words = 3;
    double lang_min_share = 0.08;
    // Pin recogniser workers to CPUs, fastest first; workers on slower cores (big.LITTLE)
    // take only the narrowest remaining crops when every fast worker is busy.
    bool pin_workers = false;
    // Android performance hint (ADPF, API 33+; a no-op elsewhere or where the device has no
    // support): each Engine::run is a unit of work of an APerformanceHint session over the
    // engine's own threads (never the app's), with target duration perf_hint_target_ms and the
    // actual duration reported after the run. The system then raises the CPU clocks for the
    // engine at once instead of after it has been busy for a while. 0 = off, 1 = on,
    // 2 = also notifyWorkloadSpike (API 36+; on older Android the same as 1) at each run.
    // Tensor G4, realdev40 after 3 s idle, p50: off 498-501 ms, 1 285-297, 1 + heartbeat
    // 258-269, 2 + heartbeat 248-252 (20 Dec).
    int perf_hint = 2;
    // Target below any real run time, so the session always asks for more speed.
    int perf_hint_target_ms = 33;
    // Heartbeat: while a run lasts, report the time since the last report every this many ms
    // (0 = report only at the end). Without it the session can go stale in the middle of a
    // long run (Tensor power HAL: after target x StaleTimeFactor, 5 x 33 ms) and lose the boost.
    int perf_hint_tick_ms = 50;
    // Threads per cascade-reader worker (ncnn num_threads); the cascade pool then has
    // rec_workers / cascade_threads workers. Few lines are re-read, so per-line latency
    // matters more than throughput there.
    int cascade_threads = 1;
    // Also cascade lines that the Latin or CJK per-script reader read (default: base lines only).
    bool cascade_routed = false;
    // A line that fails the line filters before cascade/TTA re-reads and passes after
    // them is kept only if its final confidence reaches this value (0 = off).
    double cascade_revive_conf = 0.0;

    // Post-recognition line filters (off by default; parity uses none).
    double min_conf = 0.0;               // drop lines with confidence < min_conf (0 = off)
    double min_conf_short = 0.0;         // stricter threshold for <=2-character lines (0 = same)
    double min_conf_routed = 0.0;        // threshold for lines read by a routed per-script reader (0 = off)
    // The same for lines in Latin or Cyrillic letters or digits only, whose readers share the scale of the
    // base reader; 0.1 more for lines of one word. Known words keep a line. 0 = off.
    double min_conf_alphabet = 0.0;
    // Drop lines that are icons read as text: one letter over and over ("f f f f"), a lone small
    // Latin letter or sign, a lone Chinese letter on a page without Chinese.
    bool icon_text = false;
    // Neighbouring boxes on one line that runs at a slant are joined when the gap is under this share of
    // their height ("15" and "°C" under a chart). 0 = off.
    double join_tilted = 0.0;
    bool filter_symbols = false;         // drop lines made only of symbols/pictographs
    // Before cascade/TTA re-reads, skip low-confidence lines that cannot survive the
    // filters: empty readings, crops with a side shorter than reread_min_crop pixels
    // (0 = off), and single-symbol lines when --filter-symbols is on.
    int reread_min_crop = 7;             // --reread-min-crop
    // Empty readings and single-symbol lines (with --filter-symbols) are skipped
    // before cascade/TTA only when the detector score is below this (blank/icon
    // plus low det); 0 = never skip them, > 1 = always.
    double reread_skip_det = 0.5;        // --reread-skip-det
    double crop_margin = 0.0;            // expand recognition crop box by this fraction (0=off)

    // Cascade re-read of low-confidence lines. Lines whose final reading came
    // from the base --rec reader with confidence below cascade_below are read
    // again by the reader in cascade_rec_dir (empty = off, the default).
    // cascade_always=false keeps the higher-confidence reading ("max");
    // cascade_always=true always takes the cascade reading ("always").
    std::string cascade_rec_dir;
    double cascade_below = 0.9;
    // Signal used to select cascade re-reads: "mean" (confidence, default),
    // "minp" (minimum emitted-character top-1 probability), "margin"
    // (minimum top-1 minus top-2 probability), or the combinations "any"
    // (mean < cascade_below OR minp < cascade_minp_below OR margin <
    // cascade_margin_below) and "all" (every set condition holds; a threshold
    // <= 0 is unused). With "mean" cascade_below is used unchanged;
    // cascade_gate_below (< 0 = unset) overrides the threshold for the single
    // signal gates (mean/minp/margin).
    std::string cascade_gate = "mean";
    double cascade_gate_below = -1.0;
    double cascade_minp_below = 0.0;    // --cascade-minp-below (0 = unused)
    double cascade_margin_below = 0.0;  // --cascade-margin-below (0 = unused)
    // Frame of each CTC character span used by the minp/margin gate signals:
    // "first" (default, the first frame that emits the character, existing
    // behaviour) or "peak" (the span frame with the highest top-1 probability;
    // min_margin uses the top-1 minus top-2 probability at that frame).
    // Affects every cascade/TTA gate that selects on minp or margin.
    std::string gate_signal_frame = "first";
    bool cascade_always = false;
    // Optional second cascade reader, read concurrently with cascade_rec_dir on
    // the same low-confidence lines. The most confident of base / cascade /
    // cascade2 wins; cascade2 must beat the best of the others by more than
    // cascade2_margin (0 = just higher). Empty = off (the default).
    std::string cascade_rec2_dir;
    double cascade2_margin = 0.0;
    // With cascade2_revive=false (default), cascade2 may only replace the reading
    // of a line that already passes the post-recognition line filters (base /
    // first cascade reading); it cannot revive a line that would be filtered out.
    bool cascade2_revive = false;

    // Tall-crop restack re-read (--tall-restack 1; off by default).  A crop
    // whose pre-rotation height/width is at least tall_restack_min_aspect
    // (1.5, the crop_box rotation rule) and whose reading is below
    // tall_restack_below by the selected gate is cut into character cells at
    // ink valleys of the upright column and laid left to right on one row;
    // the row is read by the reader that produced the reading and by the
    // cascade readers when configured, and the most confident reading wins.
    // Cells without clear valleys fall back to near-square cells of the column
    // width.  Word/char boxes map each restacked character back to its cell.
    bool tall_restack = false;
    std::string tall_restack_gate = "mean";  // mean|minp|margin (like --cascade-gate)
    double tall_restack_below = 0.9;
    double tall_restack_min_aspect = 1.5;
    double tall_restack_valley = 0.30;    // row ink / mean ink below this is a valley
    double tall_restack_min_cell = 0.65;  // cell height / column width, lower bound
    double tall_restack_max_cell = 1.45;  // ... upper bound
    double tall_restack_target = 1.0;     // cell height / column width the DP aims at
    double tall_restack_gap = 0.08;       // gap between cells / column width
    double tall_restack_margin = 0.0;     // the row reading must beat the line by more

    // Polarity re-read (--invert-reread 1; off by default).  A crop below
    // invert_reread_below whose border is darker than its centre (light text
    // on a dark background) or whose median saturation is at least
    // invert_reread_sat is read again with the listed variants (invert, gray)
    // by the same reader; the most confident reading wins.
    bool invert_reread = false;
    std::string invert_reread_gate = "mean";  // mean|minp|margin
    double invert_reread_below = 0.9;
    double invert_reread_sat = 0.45;      // median HSV saturation that triggers
    double invert_reread_border = 0.03;   // centre-border luma gap (share of 255)
    double invert_reread_margin = 0.0;    // a variant must beat the line by more
    std::vector<std::string> invert_reread_variants = {"invert", "gray"};

    // Lines whose final reading came from a restack / polarity rescue re-read
    // use this threshold instead of --min-conf (0 = use the normal filters,
    // the default).  They are not subject to the cascade/TTA revive rule.
    // rescue_min_conf_arabic replaces it for lines whose reading before the
    // rescue came from the Arabic reader (0 = those lines use the normal
    // filters and the normal revive rule).
    double rescue_min_conf = 0.0;
    // The same threshold for rescued lines whose reading came from the Arabic
    // reader (--rec-arabic / --rec-ckb map): the v5 Arabic reader's confidence
    // scale is lower, and 0.9 dropped true Arabic lines on scene_arabic
    // (0.6617 -> 0.6549).  0 (default) = those lines use the normal filters.
    double rescue_min_conf_arabic = 0.0;

    // Test-time augmentation re-read of low-confidence lines. Lines whose
    // final confidence (after routing and cascade) is below tta_below are
    double tta_margin = 0.0;  // a variant replaces the reading only if its confidence is higher by more than this
    // re-read with each listed crop variant; the highest-confidence reading
    // is kept. tta_below=0 (default) or an empty variant list disables it.
    // Variants: stretch15, stretch20, invert, gray_norm, pad, rot180.
    double tta_below = 0.0;
    // Signal and threshold override for TTA line selection, same semantics as
    // cascade_gate/cascade_gate_below.
    std::string tta_gate = "mean";
    double tta_gate_below = -1.0;
    std::vector<std::string> tta_variants;
    // Text-line orientation classifier (PP-LCNet_x0_25/x1_0_textline_ori,
    // --tta-orient DIR; empty = off). With TTA enabled a line selected for the
    // rot180 variant is re-read rotated only when P(180) >= tta_orient_thresh.
    // tta_orient_all runs the classifier on every line before recognition and
    // reads lines with P(180) >= thresh rotated first (no confidence gate).
    std::string tta_orient_dir;
    double tta_orient_thresh = 0.9;
    bool tta_orient_all = false;

    // Detector input policy. When det_adaptive is false the classic
    // limit_type/limit_side_len rule is used unchanged.
    bool det_adaptive = false;
    int det_long_cap = 960;              // long-side cap for screenshot-like images
    int det_short_side = 0;              // upscale small photos so short side reaches this (0=off)
    int det_small_max_long = 1100;       // only upscale when original long side <= this
    double det_max_aspect = 1.6;         // aspect >= this counts as screenshot-like
    // Pictures with a long side of at most det_small_max_long are too small to be phone
    // screenshots: their limit is this aspect instead (0 = det_max_aspect for all).
    double det_small_max_aspect = 0.0;
    double screenshot_aspect(int w, int h) const {
        return std::max(w, h) <= det_small_max_long ? std::max(det_max_aspect, det_small_max_aspect)
                                                    : det_max_aspect;
    }
    // Photos (aspect below det_max_aspect): first detection pass at this share of
    // the policy scale (0 = one pass at full scale).  The full-scale pass follows
    // only when the first one finds small text: at least a quarter of its boxes
    // (and two of them) lower than det_photo_small_px detector pixels.
    // Scans and documents (at least this share of the pixels within 12 grey
    // levels of one level) keep the base detector at full scale.  0 = no check.
    double det_photo_max_flat = 0.0;     // --photo-max-flat
    double det_photo_first = 0.0;        // --photo-first-scale
    double det_photo_small_px = 14.0;    // --photo-small-px
    int det_photo_long_cap = 0;          // >0: long-side cap for non-screenshot large photos
    long long det_pixel_budget = 0;      // max detector input pixels (0 = off)
    // Portrait screenshot-like images: the detector input's width is at least this (never above
    // the original's), even when that takes the long side past det_long_cap (0 = off). A 20:9
    // phone screenshot capped at long side 960 is 432 px wide, too small for text in pictures.
    int det_screen_min_short = 0;
    double det_screen_min_aspect = 0.0;  // det_screen_min_short only from this aspect ratio up
    // det_screen_min_short only for pages with a uniform band of det_collapse_bands rows
    // (screenshots; camera photos have none).
    bool det_screen_min_needs_bands = false;
    // Landscape screenshot-like images (wider than tall) also get det_screen_min_short (their
    // height) when that height is at least det_screen_min_short (screen captures; smaller wide
    // images such as page crops keep the plain policy); with det_screen_min_needs_bands, a run of det_collapse_bands uniform rows or
    // columns counts as the band. No bands are cut on them.
    bool det_screen_landscape = false;
    // Portrait screenshot-like images: uniform horizontal bands (rows whose pixels all lie within det_collapse_tol of the row's
    // first pixel) at least this many rows tall are cut to det_collapse_keep rows before
    // detection, at the uncut page's scale, and the boxes are mapped back (0 = off). Letterboxed
    // images and blank space in screenshots then cost no detector time.
    int det_collapse_bands = 0;
    int det_collapse_keep = 16;
    int det_collapse_tol = 10;
    // Screenshots with a uniform band (see det_screen_min_needs_bands): picture blocks found by
    // cutting the page along uniform rows and columns, that the page pass sees at less than
    // 1/det_block_gain of the scale they would get as an image of their own (capped at
    // det_block_max_ratio), are detected again on their own and replace the page's boxes inside
    // them (a chat thumbnail, a picture in a landscape screen). At most two blocks, each at most
    // det_screen_blocks thousand detector pixels (0 = off).
    int det_screen_blocks = 0;
    // Second look at screenshot regions that look like text and have no box (tightly set or small
    // lines): strong brightness steps a 16 x 16 pixel cell needs to count as text.  0 = off.  Up to
    // three regions, at det_ink_ratio detector pixels per page pixel or less, so that they take
    // det_screen_blocks thousand detector pixels together.
    int det_screen_ink = 0;
    double det_ink_ratio = 2.0;
    // A region where the page pass gave no pixel at least this text probability is not looked at again
    // (--screen-ink-prob, 0 = every region).
    double det_ink_prob = 0.0;
    double det_block_max_ratio = 2.0;
    double det_block_gain = 1.4;
    // Detect picture blocks with the photo detector (det_photo_dir) when it is loaded; a
    // block where it finds fewer lines than the page pass did goes to the base detector.
    bool det_block_photo = false;
    // Script classifiers: lines wider than this many line heights are classified
    // on their middle part at full height; 0 = shrink the whole line to fit.
    double cls_window_aspect = 0.0;

    // Optional MNN detector backend ("ncnn" default, or "mnn"). With MNN,
    // preprocessing and DB post-processing stay in the engine and only the
    // network call uses det_mnn. If MNN init/probe fails the detector warns and
    // falls back to the ncnn CPU detector.
    std::string det_backend = "ncnn";
    std::string det_mnn;                 // .mnn model file
    std::string mnn_forward = "cpu";     // cpu|opencl|vulkan
    std::string mnn_precision = "low";   // low|normal|high
    std::string mnn_cache;               // OpenCL tuning cache file (optional)
    std::string mnn_tune = "fast";       // none|fast|normal|wide
    bool mnn_buckets = false;            // pad input up to fixed HxW buckets

    // DB post-processing overrides (<0 = take from det cfg.txt).
    double det_thresh = -1.0;
    double det_box_thresh = -1.0;
    double det_unclip_ratio = -1.0;
    // Edge icon / divider pruning (--prune-edges 0|1; default off).
    bool prune_edges = false;
    double prune_min_flat = 0.85;    // skip pruning on textured/photo backgrounds
    // Selective re-join of over-split fragments on the same row
    // (--rejoin-frags 0|1; default off).
    bool rejoin_frags = false;
    double rejoin_gap_cjk = 0.25;
    double rejoin_gap_latin = 0.45;
    double rejoin_gap_other = 0.50;
    double rejoin_height_diff = 0.22;
    double rejoin_ycenter = 0.35;
    double rejoin_de_fg = 16.0;
    double rejoin_de_bg = 5.0;
    double rejoin_sw = 1.30;
    double rejoin_space_frac = 0.25;
    // Post-recognition gap splitter (--split-gaps 0|1; default off): splits a
    // line into pieces at CTC character gaps verified by the crop's ink
    // projection, normalised by the line's core ink height.
    bool split_gaps = false;
    int split_min_frames = 2;
    int split_punct_frames = 5;
    double split_punct_adv = 0.55;  // extra gap (x H_ref) after punctuation glyphs
    double split_gap_cjk = 0.85;
    double split_gap_latin = 1.15;
    double split_gap_arabic = 1.25;
    double split_gap_indic = 1.30;
    double split_gap_thai = 1.35;
    double split_space_mult = 2.2;
    double split_space_cap = 1.8;
    double split_letter_med = 0.30;
    double split_letter_mult = 2.5;
    double split_max_pitch = 1.35;   // wide-tracked line guard (pitch / h_core)
    double split_wide_gap = 0.30;    // ... and median gap / h_core
    double split_min_flat = 0.90;    // skip gap splitting on textured backgrounds
    // Asymmetric unclip (--det-unclip-x F, default off = 0): long boxes keep
    // full vertical expansion but expand horizontally with ratio F, tapered
    // linearly from the normal unclip_ratio at aspect 1.5 to F at aspect
    // det_unclip_x_ar (default 4.5).
    double det_unclip_x = 0.0;
    double det_unclip_x_ar = 4.5;
    // 1D valley cutting on the probability map inside long near-horizontal
    // contours before unclip (--det-valley-cut 0|1; default off).
    bool det_valley_cut = false;
    double det_valley_depth = 0.58;      // valley probability must be < this
    double det_valley_prom = 0.20;       // prominence (min peak minus valley)
    double det_valley_min_w = 2.0;       // min width of both parts (map px)
    double det_valley_min_ar = 2.5;      // min aspect ratio of the contour
    double det_valley_max_angle = 15.0;  // max long-axis angle from horizontal (deg)
    double det_valley_box_thresh = 0.55; // min mean probability of each part
    // Curved text lines: keep a polygon for non-rectangular contours and
    // unwarp them into a flat strip before recognition (off by default).
    bool det_curved = false;
    double det_curved_ratio = 0.78;  // polygon area / minAreaRect area gate
    // For curved lines, read both the flat quad crop and the unwarped strip
    // with the same final reader and keep the higher-confidence reading.
    bool det_curved_dual = false;
    // --det-curved-bend B: only lines whose middle leaves the straight line between the ends by at
    // least B line heights are unwarped; the others keep their ordinary crop. 0 = every line.
    double det_curved_bend = 0.0;
    // --det-curved-rescue P: a long curved line that the detector drops because its upright box is
    // mostly background is kept when the mean probability inside its outline is at least P, and is
    // read unwarped. 0 = off. Works without det_curved; other boxes do not change.
    double det_curved_rescue = 0.0;
    // --det-digits N: up to N small shapes per picture that the detector found but dropped (too thin, or
    // too unsure) are read when they stand level with a text line or one under another in a column
    // (line numbers, list numbers, table cells). Kept only when read surely as one to three digits.
    // 0 = off.
    int det_digits = 0;
    // --cascade-span S: when the unsure words of a line cover at most the share S of it, the second
    // reader (--cascade-rec) reads only the stretch from the first to the last of them, not the
    // whole line. 0 = always the whole line.
    double cascade_span = 0.0;
    // --rec-tight 1: on screenshots, readers without attention layers (the base reader v6 tiny) get
    // the line without empty columns behind it; its width is rounded to 8 pixels instead.
    bool rec_tight = false;
    // --keep-rule S: a line whose chance to be right (all its signals together, keep_rule.h) is below S
    // times the average of its page is dropped as nonsense. Needs --word-table. 0 = off.
    double keep_rule = 0.0;
    // --reading-order 1: the lines are returned in reading order, column by column where the page has
    // columns of running text (reading_order.h). 0 = order of the detector: rows of 10 pixels.
    bool reading_order = false;
    // --line-debug 1: add the per-line min_prob/min_margin gate signals to the
    // JSONL line records (default output unchanged).
    bool line_debug = false;
    // --pool-cap-mb N: bytes (MiB) of freed ncnn buffers each recogniser /
    // classifier thread keeps for reuse (per pool; a thread has two).  ncnn's
    // own pool keeps everything and grew to 1.3 GB on the Snapdragon 845; 0 keeps nothing
    // (smallest, but 35% slower on phones).  Per Engine instance: every
    // allocator the instance creates uses this cap, so two Engines with
    // different caps do not affect each other.  QUESEL_OCR_POOL_CAP_MB overrides it
    // (process-wide, experiments).
    int pool_cap_mb = 8;
    // --max-readers N: line readers kept loaded between images besides --rec; the least recently
    // used ones are unloaded after an image and load again when a page needs them. Readers of
    // every script a user ever met added up to 1 GB. 0 = keep all.
    int max_readers = 8;

    // --fp32-models a,b: model directories (matched by their last path
    // component, e.g. "ocr-arabic") that run in fp32 even when fp16 is on.  For
    // models whose fp16 arithmetic on ARM changes the result (x86 hosts do not
    // use fp16 arithmetic, so this only shows on phones).  Empty: none.
    std::string fp32_models;

    // --int8-models a,b: model directories (matched by their last path
    // component, e.g. "v6_small_rec_fg") that are replaced by the sibling
    // "<dir>_int8" directory on CPUs with ARMv8.2 dot-product instructions
    // (ncnn::cpu_support_arm_asimddp()); when the _int8 directory does not
    // exist, the original directory is used unchanged.  --int8-force 1
    // applies the switch on any CPU (host tests).  Empty: off, so the default
    // output is identical to the float models.
    std::string int8_models;
    bool int8_force = false;

    double cascade_threshold() const {
        return cascade_gate_below >= 0.0 ? cascade_gate_below : cascade_below;
    }
    double tta_threshold() const {
        return tta_gate_below >= 0.0 ? tta_gate_below : tta_below;
    }
};

// Tesseract reader preprocessing options (used only by reader directories that
// contain tess.txt).  polarity: 0 = estimate from the crop, 1 = dark text on
// light background (no inversion), 2 = light text on dark background (invert).
struct TessOptions {
    int height = 32;    // crop is scaled to this pixel height before SetImage
    int border = 0;     // white border added on all sides, pixels (measured: 0 best)
    int polarity = 0;
    int psm = 7;        // Tesseract page segmentation mode: 7 single line, 13 raw line
};

// Applies engine flags to *opts and *tess exactly as quesel_ocr_cli does.  Flags
// that only concern the CLI (input images, output file, warmup, repeats,
// crop dumping, rec list, include-chars, benchmarking flags) are not handled:
// they are appended to *unknown together with their value, if they take one.
// Any other unknown flag is an error.  On success the global Tesseract options
// are set from *tess.  When *unknown is null, CLI-only flags are an error too
// (used by load_profile).  Returns "" on success or an error message (bad or
// missing value).
std::string parse_options(const std::vector<std::string>& args, Options* opts,
                          TessOptions* tess, std::vector<std::string>* unknown);

// Reads a profile text file: flags separated by whitespace or newlines, '#'
// starts a comment to end of line.  Values of flags that name a model
// directory or model file (--det, --det-photo, --det-mnn, --rec, --rec-<script>,
// --script-cls, --script-cls-new, --rec-ckb, --cascade-rec, --cascade-rec2,
// --tta-orient) that are relative paths are resolved against model_root.
// Unknown flags are an error.  Flags are applied on top of the current values
// of *opts/*tess, so later values win; the global Tesseract options are set
// from *tess on success.  Returns "" on success or an error message.
std::string load_profile(const std::string& profile_path, const std::string& model_root,
                         Options* opts, TessOptions* tess);

// Sets the per-device options (threads, rec_workers, big_cores, fp16) from the
// CPU layout in sysfs (cpu_capacity, else cpuinfo_max_freq).  Rule, measured on
// three phones with the fast and best profiles: when the slowest core has less
// than half the capacity of the fastest (Snapdragon 865: 351 vs 1024), read
// with one worker per big core on the big cores only (Snapdragon 865 p50 177 -> 111 ms);
// otherwise use every core (Snapdragon 845, no cpu_capacity, frequency ratio 0.63:
// 8 workers 190 ms vs 4 on big cores 225 ms; Snapdragon 662, 716 vs 1024:
// 783 vs 1041 ms).  Returns a one-line description of what it chose.
std::string apply_device_defaults(Options* opts);

// Result of probe_cpu_layout: the median time of every candidate layout tried.
struct LayoutTiming {
    std::string name;      // e.g. "default", "pin", "pin,threads-1", "all-cores"
    int threads = 0;
    int rec_workers = 0;
    bool big_cores = false;
    bool pin_workers = false;
    double median_ms = 0;  // median of the timed runs (both passes)
};
struct ProbeResult {
    std::vector<LayoutTiming> layouts;  // in the order tried; layouts[0] is the default
    std::string chosen;                 // name of the layout written to *opts
};

// First-launch self-probe for devices nobody measured.  Starts from
// apply_device_defaults(), then times the engine on `page` (an ordinary BGR
// screenshot, ideally one the app has just read) under a few CPU layouts that
// follow from the sysfs topology: the default, recogniser workers pinned to the
// fastest cores, one detector thread fewer, half the detector threads, and (on
// big.LITTLE) every core.
// Each layout gets its own Engine::init, one warm-up run and `rounds` timed
// runs; all layouts are tried twice, forward then in reverse order, so thermal
// drift does not favour one.  The fastest median is written to *opts (threads,
// rec_workers, big_cores, pin_workers) only if it beats the default by at least
// `min_gain` (fraction; 10 %: with the performance hint on, single-page medians of
// the Tensor G4 layouts were within 8 % and a 7.7 % "win" was 12 % slower on a
// real set); otherwise the default stays.  *opts must already hold
// the profile.  Cost: about 2 x layouts x (init + (1 + rounds) runs); cache the
// result per device and engine version.  Returns "" or an error message.
std::string probe_cpu_layout(Options* opts, const cv::Mat& page, int rounds,
                             ProbeResult* result, double min_gain = 0.10);

// Byte order of a raw image buffer.  RGBA8888 is Android
// Bitmap.Config.ARGB_8888 memory: bytes R,G,B,A.
enum class PixelFormat {
    RGBA8888,
    BGRA8888,
    RGB888,
    BGR888,
};

// What one run may leave out, and when it stops.
struct RunControl {
    struct Area {
        float x0 = 0.f, y0 = 0.f, x1 = 0.f, y1 = 0.f;  // image pixels
    };
    // Detected lines that lie mostly (more than 60 % of their box) inside one of these areas are not
    // read and not returned, for text the app knows already. Decisions about the whole page (its
    // language, for example) then rest on the other lines.
    std::vector<Area> skip_areas;
    // Asked between the stages and before each line, from several threads at once: true ends the run
    // soon with the error Engine::kCancelled. It must be quick and must not call the engine.
    std::function<bool()> cancelled;
};

class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Loads the required models (--det, --rec and, when set, --script-cls).
    // Optional model directories that cannot be loaded are reported once on
    // stderr and treated as if the option were not set (see ImageResult::
    // missing_models); init only fails for the required models or bad options.
    // Returns an empty string on success.
    std::string init(const Options& opts);

    // Runs one BGR image. On success returns an empty string and fills
    // *result (stage times included, decode_ms left at 0).
    std::string run(const cv::Mat& bgr, ImageResult* result);

    // The same with areas to skip and a way to stop. After "cancelled" the engine is ready for the
    // next picture and *result is empty.
    static constexpr const char* kCancelled = "cancelled";
    std::string run(const cv::Mat& bgr, const RunControl& control, ImageResult* result);

    // Runs one raw 8-bit image.  Converts data to the BGR cv::Mat that run()
    // takes (fmt gives the byte order, stride_bytes is the row stride); the
    // conversion time is added to result->stages.decode_ms.  Same result as
    // run() on the converted image.  On success returns "" and fills *result.
    std::string run_pixels(const uint8_t* data, int width, int height, int stride_bytes,
                           PixelFormat fmt, ImageResult* result);
    std::string run_pixels(const uint8_t* data, int width, int height, int stride_bytes,
                           PixelFormat fmt, const RunControl& control, ImageResult* result);

    bool initialized() const;

    // Frees memory cached for reuse between images (per-thread ncnn buffer
    // pools).  Loaded models stay loaded.  Call it when the app goes idle or
    // on a memory-pressure callback, never while run() is executing on
    // another thread.  Setting QUESEL_OCR_TRIM_EACH=1 calls it after every run().
    void trim();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_QUESEL_OCR_H
