#ifndef QUESEL_OCR_MISSED_TEXT_H
#define QUESEL_OCR_MISSED_TEXT_H

#include <vector>

#include <opencv2/core.hpp>

#include "detector.h"

namespace quesel_ocr {

// --screen-ink: regions of a page that look like text and lie outside every box.  The page is read
// at half size in cells of 8 x 8 (16 x 16 page pixels).  A cell looks like text when neighbouring
// pixels of its rows differ strongly at least min_edges times; cells that touch form a region.
struct InkRegion {
    cv::Rect r;     // page pixels, with a margin
    int cells = 0;  // text-like cells outside the boxes
};
std::vector<InkRegion> missed_ink(const cv::Mat& bgr, const std::vector<DetBox>& boxes, int min_edges);

// Does a tall box hold several lines of text that the detector joined?
bool joined_lines(const cv::Mat& bgr, const DetBox& b);

double box_height(const DetBox& b);                      // the shorter side
double box_overlap(const DetBox& a, const DetBox& b);  // share of a's upright box inside b's

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_MISSED_TEXT_H
