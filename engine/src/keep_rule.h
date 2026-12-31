// --keep-rule: which lines are nonsense? The fixed limits look at one number, the reader's confidence, and
// every reader counts differently. This rule weighs all signals of a line into the chance that its words are
// right and drops a line far below the average of its page.
#ifndef QUESEL_OCR_KEEP_RULE_H
#define QUESEL_OCR_KEEP_RULE_H

#include <cstddef>
#include <string>

namespace quesel_ocr {

struct KeepSignals {
    std::string text;
    double confidence = 0.0, base_confidence = 0.0;  // of the reading in use, of the base reader
    double p1 = 0.0, p2 = 0.0;                        // script classifier, first and second class
    double width = 0.0, height = 0.0;                 // upright box in pixels
    double det_score = 0.0;
    double min_prob = 0.0, peak_min_prob = 0.0, peak_min_margin = 0.0;
    double known = 0.0;       // word_evidence()
    size_t longest_known = 0;
    bool readers_agree = false;
    size_t page_lines = 1;    // lines of the page with a text
};

// Expected share of right words of the line, 0 to 1.
double keep_chance(const KeepSignals& s);

// Words of a text, at least 1 (weight of the line in the average of the page).
size_t keep_words(const std::string& text);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_KEEP_RULE_H
