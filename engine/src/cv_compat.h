#ifndef QUESEL_OCR_CV_COMPAT_H
#define QUESEL_OCR_CV_COMPAT_H

// OpenCV 4 (opencv-mobile) declares minAreaRect/boxPoints/getPerspectiveTransform
// in imgproc.hpp; OpenCV 5 moved them to opencv2/geometry.hpp.
#include <opencv2/core.hpp>
#if __has_include(<opencv2/geometry.hpp>)
#include <opencv2/geometry.hpp>
#endif
#include <opencv2/imgproc.hpp>

#endif  // QUESEL_OCR_CV_COMPAT_H
