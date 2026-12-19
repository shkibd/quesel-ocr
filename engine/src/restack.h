#ifndef QUESEL_OCR_RESTACK_H
#define QUESEL_OCR_RESTACK_H

#include <array>
#include <vector>

#include <opencv2/core.hpp>

#include "ctc_align.h"

namespace quesel_ocr {

// --tall-restack: cut the upright column of a tall crop into character cells at
// ink valleys and lay the cells left to right on one row for the horizontal
// reader.  The DP chooses cell boundaries that sit on rows with little ink and
// keeps cell heights near the column width, so columns without clear valleys
// fall back to near-square cells.
struct RestackParams {
    double min_aspect = 1.5;     // pre-rotation height / width to try a restack
    double valley_frac = 0.30;   // row ink below this share of the mean ink is a valley
    double valley_weight = 1.0;  // cost of cutting through ink (0..1)
    double height_weight = 0.5;  // cost of a cell height differing from the column width
    double min_cell = 0.65;      // cell height / column width, lower bound
    double max_cell = 1.45;      // cell height / column width, upper bound
    double target = 1.0;         // cell height / column width the DP aims at
    double gap_frac = 0.08;      // gap between restacked cells / column width
    int gap_min = 2;             // minimum gap in pixels
    int max_row_width = 3200;    // recogniser input width cap (cells are scaled down)
};

struct RestackResult {
    cv::Mat row;                 // restacked horizontal row (BGR)
    std::vector<CtcCell> cells;  // each cell's row x range and image quad
    int n_cells = 0;
    bool ok = false;
};

// `rotated_crop` is the crop the pipeline feeds the reader (a tall column
// rotated 90 degrees CCW by crop_box); it is rotated back to upright before
// slicing.  `crop_to_image` maps the rotated crop's pixels to the image.
RestackResult make_tall_restack(const cv::Mat& rotated_crop,
                                const std::array<double, 9>& crop_to_image,
                                const RestackParams& params);

// Polarity analysis for --invert-reread: background luminance from the crop
// border against the centre, and the median HSV saturation.  dark_bg means the
// border is at least `border_diff` (of full scale) darker than the centre,
// i.e. the crop looks like light text on a dark background.
struct PolarityInfo {
    double border_luma = 0.0;
    double centre_luma = 0.0;
    double saturation = 0.0;
    bool dark_bg = false;
    bool saturated = false;
    bool ok = false;
};
PolarityInfo analyse_polarity(const cv::Mat& crop, double sat_thresh,
                              double border_diff);

cv::Mat make_inverted(const cv::Mat& crop);
cv::Mat make_gray_stretch(const cv::Mat& crop);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_RESTACK_H
