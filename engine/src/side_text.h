#ifndef QUESEL_OCR_SIDE_TEXT_H
#define QUESEL_OCR_SIDE_TEXT_H

#include <array>
#include <vector>

#include <opencv2/core.hpp>

namespace quesel_ocr {

// Text seen from the side, thick letters and mirror images on a shiny floor (--side-text).
// The letters of a sign that is turned away from the camera stay upright in the picture while its
// lines rise or fall, and they are squeezed. The detector gives a turned rectangle, in which such
// letters lean.

// The box with upright sides around a detected outline: its upper and lower edges follow the
// outline. Corners clockwise from the top left, moved out by `distance`. False for lines that run
// more than 50 degrees up or down.
bool upright_box(const std::vector<cv::Point2f>& outline, double distance, std::array<cv::Point2f, 4>* box);

// Straight crop of such a box, `stretch` times as wide as it looks. crop_to_image as in crop_box.
cv::Mat side_crop(const cv::Mat& img, const std::array<cv::Point2f, 4>& box, double stretch,
                  std::array<double, 9>* crop_to_image);

// The line y = slope * x + y0 (image pixels) on which a word stands on its own mirror image.
struct MirrorLine {
    double slope = 0.0, y0 = 0.0;
    double score = 0.0;  // correlation of the part above with the part below, turned over
    double y(double x) const { return slope * x + y0; }
};
// Looks for it between the shares `from` and `to` of the box height, counted from the top.
MirrorLine mirror_line(const cv::Mat& bgr, const std::array<cv::Point2f, 4>& box, double from, double to);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_SIDE_TEXT_H
