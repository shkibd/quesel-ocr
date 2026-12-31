#ifndef QUESEL_OCR_CV_COMPAT_H
#define QUESEL_OCR_CV_COMPAT_H

// OpenCV 4 (opencv-mobile) declares minAreaRect/boxPoints/getPerspectiveTransform
// in imgproc.hpp; OpenCV 5 moved them to opencv2/geometry.hpp.
#include <opencv2/core.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <opencv2/imgproc.hpp>

namespace quesel_ocr {

// cv::resize for 8-bit images.  OpenCV 4.13/4.14 on arm64 resizes 3-channel
// images with KleidiCV 26.03, which reads up to one row past the last source
// row (opencv issue 29794): a crash when the image ends at a page boundary.
// The image is copied into a buffer with spare rows unless its parent matrix
// already has rows below it.
inline void resize_u8(const cv::Mat& src, cv::Mat& dst, cv::Size size, int interpolation) {
    constexpr int kSpare = 2;
    if (src.type() != CV_8UC3 || src.empty() ||
        static_cast<size_t>(src.datalimit - src.data) >= (static_cast<size_t>(src.rows) + kSpare) * src.step) {
        cv::resize(src, dst, size, 0, 0, interpolation);
        return;
    }
    cv::Mat big(src.rows + kSpare, src.cols, src.type());
    cv::Mat view = big.rowRange(0, src.rows);
    src.copyTo(view);
    for (int k = 0; k < kSpare; ++k) src.row(src.rows - 1).copyTo(big.row(src.rows + k));
    cv::resize(view, dst, size, 0, 0, interpolation);
}

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_CV_COMPAT_H
