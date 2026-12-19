#ifndef QUESEL_OCR_LINESEG_H
#define QUESEL_OCR_LINESEG_H

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ctc_align.h"
#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

// Geometry of the line crop fed to the recogniser (see ctc_align).
struct SegGeom {
    std::array<double, 9> crop_to_image{};
    double crop_h = 0.0;
    double crop_w = 0.0;
    int resized_width = 0;
    int num_frames = 0;
    int padded_width = 0;
};

// One output piece of a post-recognition line: a contiguous span range (with
// leading/trailing space spans removed), its text and its image-space line box.
struct SegPiece {
    std::vector<CtcCharSpan> spans;
    std::string text;
    float confidence = 0.f;
    std::array<Point, 4> points{};
};

std::string concat_spans_text(const std::vector<CtcCharSpan>& spans);

// Post-recognition edge pruning and gap splitting (-split-gaps, --prune-edges).
// Returns the pieces of the line.  When nothing changed, *changed is false and
// the pipeline keeps the original line untouched.
std::vector<SegPiece> segment_line(const std::vector<CtcCharSpan>& spans,
                                   const cv::Mat& crop,
                                   const SegGeom& geom,
                                   const Options& opts,
                                   bool* changed);

// Step 5: selectively merge over-split fragments on the same row (R8 rank 3).
// `crops[i]` is the recognition crop of lines[i] (used for colours/stroke).
void rejoin_fragments(std::vector<TextLine>* lines,
                      const std::vector<const cv::Mat*>& crops,
                      const std::vector<int>& groups,
                      const cv::Mat& image,
                      const Options& opts);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_LINESEG_H
