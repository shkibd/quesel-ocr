#ifndef QUESEL_OCR_AR_SPACE_H
#define QUESEL_OCR_AR_SPACE_H

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ctc_align.h"
#include "recognizer.h"

namespace quesel_ocr {

class ArLexicon;

// Settings of the Arabic/Sorani space-only corrector.  All thresholds are in
// the same unit: the visual log-odds of a space at one character boundary.
struct ArSpaceParams {
    bool enabled = false;
    int kind = 0;  // 0 = Arabic, 1 = Sorani Kurdish
    double ins = 1.0;   // insert where the reader had no space when s > ins
    double del = -1.0;  // delete a reader space when s < del
    double w_ps = 3.0;      // CTC space-class probability weight
    double w_gap = 0.6;     // inter-peak frame gap weight
    double w_ink = 1.0;     // baseline ink weight (multiplied by the ink term)
    double w_gappx = 0.5;   // pixel gap weight
    // Viterbi lexicon terms (used when lex != nullptr).
    double lex_margin = 1.0;  // tau: cost of disagreeing with the reader
    double lex_vis = 1.0;     // lambda_vis on the visual boundary log-odds
    double lex_uni = 0.35;    // lambda_uni
    double lex_bi = 0.25;     // lambda_bi
    double lex_oov = -14.0;   // OOV word score (natural log)
    double lex_oov_len = 1.0; // extra OOV cost per character (len - 1)
    int max_word = 16;
    const ArLexicon* lex = nullptr;
};

struct ArSpaceStats {
    int inserted = 0;
    int deleted = 0;
};

// Space-only correction for a line read by a right-to-left Arabic-script
// reader.  It may only insert or delete ASCII spaces between Arabic-script
// letters; every other character is kept as read (removing all spaces from
// oc.text and *text gives the same string).  On success *text/*spans describe
// the corrected line (`spans` is in the reader's visual order, ready for
// ctc_align); returns true when at least one space changed.  When the line has
// no usable text->span map (Tesseract readers) or no Arabic-script letters it
// returns false and *text/*spans copy the input.
bool ar_correct_spaces(const ArSpaceParams& p, const cv::Mat& crop, const RecOutcome& oc,
                       std::string* text, std::vector<CtcCharSpan>* spans,
                       ArSpaceStats* stats);

// True for the Arabic-script letters that join the following letter (the
// dual-joining class).  Right-joining / non-joining letters (ا د ذ ر ز و,
// أ إ آ ٱ ؤ ة ء and Sorani ڕ ژ ۆ ە) return false.
bool arabic_dual_joining(uint32_t cp);

// Arabic-script letter test that excludes punctuation, marks and digits that
// the broad U+0600-06FF range also contains.
bool arabic_letter(uint32_t cp);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_AR_SPACE_H
