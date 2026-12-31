// Uniform bands, blocks and pictures of a screenshot.
#ifndef QUESEL_OCR_SCREEN_LAYOUT_H
#define QUESEL_OCR_SCREEN_LAYOUT_H

#include <vector>

#include <opencv2/core.hpp>

#include "detector.h"
#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

// --photo-max-flat: largest share of pixels (sampled on a 256-cell grid) whose
// grey levels lie within 12 of one level.
double flat_share(const cv::Mat& bgr);

// --det-collapse-bands: a row is uniform when every pixel is within tol of its first pixel in
// each channel.
std::vector<char> uniform_rows(const cv::Mat& bgr, int tol);

// --det-collapse-bands: each run of at least min_band uniform rows keeps keep rows (half at each end);
// the rest are dropped. *kept maps each row of *out to its row in bgr; it stays empty (and *out
// unset) when less than 10 % of the rows would go. *any_band: some run was long enough.
void collapse_uniform_bands(const cv::Mat& bgr, int min_band, int keep, int tol, cv::Mat* out,
                            std::vector<int>* kept, bool* any_band);

// --screen-landscape with --screen-min-bands: some run of at least min_band uniform rows.
bool has_uniform_run(const cv::Mat& bgr, int min_band, int tol);

// --screen-blocks: XY-cut of a screenshot along runs of uniform rows and columns.
// Row (or column) `at` of m, pixels from..to-1: all within tol of the first. Rows are checked
// 16 pixels at a time without branches inside a chunk (vectorised).
bool line_uniform(const cv::Mat& m, bool row, int at, int from, int to, int tol);

// Uniform flag of every column of r (rows r.y..r.y+r.height-1). Strips of 16 columns are
// checked top down without branches inside a strip (vectorised) until none of their columns is left.
std::vector<char> col_uniform(const cv::Mat& m, const cv::Rect& r, int tol);

// A thin outline (a card or quoted-post border, 1-6 px) around r with a uniform padding band
// of another colour inside it: returns the rect inside the outline. Only the middle 60 % of
// each side is read, so rounded corners do not matter. A picture with a flat edge of its own
// colour is not a frame: its edge colour continues inwards.
bool frame_inner(const cv::Mat& m, const cv::Rect& r, int tol, cv::Rect* inner);

void xy_cut(const cv::Mat& m, cv::Rect r, int tol, int gap, int depth, bool rows_first,
            std::vector<cv::Rect>* out);

// --screen-blocks: is block r (uniform margins already trimmed) a picture? Its most common
// colour (4-bit quantised, sampled) differs from the page colour just outside it (a framed
// picture, a chat thumbnail), or more than 45 % of its samples are far from that colour (a
// photo). A text paragraph on the page background is neither.
bool picture_block(const cv::Mat& m, const cv::Rect& r);

// Maps box points from the collapsed page back to the original rows (collapse_map.h).
void uncollapse_boxes(const std::vector<int>& kept, int keep, std::vector<DetBox>* boxes);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_SCREEN_LAYOUT_H
