// Rules that decide which lines are read again and which are kept.
#ifndef QUESEL_OCR_LINE_RULES_H
#define QUESEL_OCR_LINE_RULES_H

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "line_crop.h"
#include "quesel_ocr/quesel_ocr.h"
#include "recognizer.h"
#include "script_cls.h"

namespace quesel_ocr {

// --revive-turned: is the reading of a turned crop so much surer than that of the crop as it was found that
// the line was simply upside down? Then the filters look at it like at any first reading.
bool turned_line(const Options& o, const RecOutcome& turned, double before);

// Most of the shown lines came out in the script.
bool prior_probe_confirms(const std::vector<RecOutcome>& outs, const std::string& script);

// Page rule for --rec-ckb: at least min_lines Arabic-reader lines contain a
// Sorani-only letter, or at least one such line and at least a third of the
// page's Arabic-reader lines.
bool ckb_page_is_kurdish(int arabic_lines, int sorani_lines, int min_lines);

// True when a rescued line uses a rescue threshold.  `rescue_conf` is the
// line's own rescue threshold: < 0 = --rescue-min-conf, 0 = normal filters,
// > 0 = this value (the Arabic-reader rescue threshold).
bool rescue_threshold_active(const Options& o, bool rescued, double rescue_conf);

// --drop-icon-text: drops lines that are icons read as text: one letter over and over ("f f f f" for
// a row of stars), a lone small Latin letter, a lone sign, a lone Chinese or Japanese letter on a
// page that has hardly any others.
void drop_icon_text(std::vector<TextLine>* lines);

bool line_passes_filters(const Options& o, const std::string& text, float confidence,
                         bool routed, bool rescued = false,
                         double rescue_conf = -1.0);

// Kana evidence of a line cut to the classifier's window (--cls-window). The middle of a
// long Japanese line is often mostly kanji, and the classifier then calls it Han; the page
// was not recognised as Japanese and its lines went to a reader without kana. Such lines
// are classified a second time as a whole. `*kana_p` is the kana probability of that view
// when kana is its first class, else 0.
bool whole_line_kana(const ScriptClassifier& cls, const cv::Mat& crop,
                     const ScriptPrediction& pred, ncnn::UnlockedPoolAllocator* blob_alloc,
                     ncnn::UnlockedPoolAllocator* ws_alloc, float* kana_p, std::string* err);

// Kana probability of a line for the Japanese-page decision (0 when neither view says kana).
float kana_evidence(const ScriptPrediction& p, int kana_idx, float whole_line);

// A page-level script decision (new-script page, Japanese page, fast-path
// guard) needs both a minimum number of lines and, when share > 0, that many
// lines as a share of the page's line count.  A third of a tiny page still
// counts, as before.
bool page_evidence_sufficient(int n_conf, int lines, int min_count, double share);

enum class RereadSkip { None, Empty, Small, Symbol };

// Signal used to select lines for a re-read stage. "mean" is the existing mean
// top-1 confidence; "minp"/"margin" are the per-line minimum values stored in
// RecOutcome by the recogniser decode pass. minp/margin read either the first
// frame of each character span or its peak frame (Options::gate_signal_frame).
double gate_min_prob(const Options& o, const RecOutcome& oc);

double gate_min_margin(const Options& o, const RecOutcome& oc);

double reread_gate_signal(const Options& o, const RecOutcome& oc,
                          const std::string& gate);

// Cascade selection for the single-signal gates and the combined "any"/"all"
// gates. In the combined gates a threshold <= 0 is unused; "all" needs at
// least one active condition.
bool cascade_gate_selected(const Options& o, const RecOutcome& oc);

// Lines that cannot survive the post-recognition filters are not worth
// re-reading: empty readings, very small crops (icons/UI fragments), and
// single-symbol lines that --filter-symbols drops.
RereadSkip reread_skip_reason(const Options& o, const cv::Mat& crop, const RecOutcome& oc,
                              double det_score);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_LINE_RULES_H
