#ifndef QUESEL_OCR_DETECTOR_H
#define QUESEL_OCR_DETECTOR_H

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <net.h>
#include <opencv2/core.hpp>

#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

struct DetBox {
    std::array<cv::Point2f, 4> pts{};
    float score = 0.f;
    bool curved = false;                 // polygon unwarp candidate (--det-curved 1)
    std::vector<cv::Point2f> poly;       // unclipped polygon in image coordinates (when curved)
    int group = -1;                      // contour id (shared by valley-cut parts)
};

struct DetSettings {
    float thresh = 0.3f;        // DBPostProcess thresh
    float box_thresh = 0.6f;    // DBPostProcess box_thresh
    float unclip_ratio = 1.5f;  // DBPostProcess unclip_ratio
    float unclip_x = 0.f;       // horizontal ratio on long boxes (0 = off)
    double unclip_x_ar = 4.5;   // aspect ratio where unclip_x applies fully
    bool valley_cut = false;    // 1D valley cutting before unclip
    double valley_depth = 0.58;
    double valley_prom = 0.20;
    double valley_min_w = 2.0;
    double valley_min_ar = 2.5;
    double valley_max_angle = 15.0;
    double valley_box_thresh = 0.55;
    bool curved = false;        // keep polygon / mark curved lines (--det-curved)
    double curved_ratio = 0.78; // polygon area / minAreaRect area gate
    int max_candidates = 1000;
    int min_size = 3;
    int limit_side_len = 736;   // DetResizeForTest defaults (yml has null)
    std::string limit_type = "min";
    std::string input_blob = "in0";
    std::string output_blob = "out0";
    // Adaptive input policy (used instead of limit_side_len/limit_type).
    bool adaptive = false;
    int long_cap = 960;
    int short_side = 0;
    int small_max_long = 1100;
    double max_aspect = 1.6;
    int photo_long_cap = 0;
    long long pixel_budget = 0;
};

class Detector {
public:
    Detector();
    ~Detector();

    bool init(const std::string& dir, int threads, bool fp16, bool vulkan,
              const Options& opts, std::string* err);

    // Resize + normalise; fills the ncnn input and the resized dimensions.
    bool prepare(const cv::Mat& bgr, ncnn::Mat* input, int* pw, int* ph,
                 std::string* err) const;

    // Runs the detector net; *pred holds the probability map.
    bool infer(const ncnn::Mat& input, ncnn::Mat* pred, std::string* err);

    // DB post-processing, exactly as ppocr_ref.Detector._postprocess.
    bool postprocess(const ncnn::Mat& pred, int orig_w, int orig_h,
                     std::vector<DetBox>* boxes, std::string* err) const;

    const DetSettings& settings() const { return set_; }

private:
    ncnn::Net net_;
    DetSettings set_;
    int threads_ = 4;
    struct MnnDetector;
    std::unique_ptr<MnnDetector> mnn_;
    bool mnn_active_ = false;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_DETECTOR_H
