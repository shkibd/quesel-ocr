#ifndef QUESEL_OCR_AR_CROP_H
#define QUESEL_OCR_AR_CROP_H

#include <array>
#include <vector>

#include <opencv2/core.hpp>

#include "detector.h"

namespace quesel_ocr {

// Expands one detector quad by pad_y * box height per vertical side and
// pad_x * box width per horizontal side, but never past half the gap to a
// neighbouring box (boxes whose projection overlaps on the perpendicular
// axis).  Points move along the image axes; image bounds clamp the result.
// `all` holds every detector quad of the page; boxes[idx] is skipped.
std::array<cv::Point2f, 4> ar_pad_quad(const std::array<cv::Point2f, 4>& box,
                                       const std::vector<std::array<cv::Point2f, 4>>& all,
                                       size_t idx, double pad_y, double pad_x,
                                       int img_w, int img_h);

// Merges co-linear near-horizontal detector boxes (--ar-merge-boxes): angle
// difference <= max_angle degrees, vertical overlap >= min_overlap of the
// smaller height, height ratio in [hmin, hmax], horizontal gap < max_gap x mean
// height.  Curved boxes are never merged.
std::vector<DetBox> ar_merge_det_boxes(const std::vector<DetBox>& boxes, double max_angle,
                                       double min_overlap, double hmin, double hmax,
                                       double max_gap);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_AR_CROP_H
