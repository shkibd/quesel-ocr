#ifndef QUESEL_OCR_CURVED_H
#define QUESEL_OCR_CURVED_H

#include <array>
#include <vector>

#include <opencv2/core.hpp>

#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

// Piecewise strip unwarping for a detected curved text line.
//
// The polygon is split into upper and lower boundaries, both resampled at
// matching arc-length points; each quad between consecutive point pairs is
// warped into a column of width w_i and height H of the flat strip, placed
// side by side.  `map` projects a point in crop pixel coordinates back into
// the original image through the per-segment homographies.
struct CurvedStrip {
    struct Segment {
        double x0 = 0.0;              // strip x offset
        int w = 0;                    // strip column width
        std::array<double, 9> m{};    // local strip coords -> image
    };

    bool active = false;
    bool rotated = false;             // 90 deg CCW rotation applied to the strip
    int strip_w = 0;                  // unrotated strip width (before rotation)
    int strip_h = 0;                  // strip height H
    int crop_w = 0;                   // final crop cols
    int crop_h = 0;                   // final crop rows
    std::vector<Segment> segs;

    // Crop pixel coordinates -> original image coordinates.
    Point map(double x, double y) const;
};

// Builds a flat perspective strip from `poly` (image coordinates).  Returns
// false (leaving *crop untouched) when the polygon cannot be unwarped cleanly;
// the caller then falls back to the ordinary quad crop. With min_bend > 0 also when the middle of
// the line stays within min_bend line heights of the straight line between its ends.
bool make_curved_strip(const cv::Mat& img, const std::vector<cv::Point2f>& poly,
                       const std::array<cv::Point2f, 4>& quad, double margin, double min_bend,
                       cv::Mat* crop, CurvedStrip* map);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_CURVED_H
