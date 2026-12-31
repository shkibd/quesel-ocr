#ifndef QUESEL_OCR_DETECTOR_H
#define QUESEL_OCR_DETECTOR_H

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <net.h>
#include <opencv2/core.hpp>

#include "bounded_pool.h"
#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

struct DetBox {
    std::array<cv::Point2f, 4> pts{};
    float score = 0.f;
    bool curved = false;                 // polygon unwarp candidate (--det-curved 1)
    std::vector<cv::Point2f> poly;       // unclipped polygon in image coordinates (when curved)
    bool digits = false;                 // small shape beside text (--det-digits): kept only as a number
    int group = -1;                      // contour id (shared by valley-cut parts)
    bool has_upright = false;
    std::array<cv::Point2f, 4> upright{};  // the box with upright sides (side_text.h)
};

// Joins neighbouring boxes on one line that runs at a slant when the gap between them is under
// `gap` times their height (--join-tilted). Level and upright lines are left alone.
void join_tilted_boxes(std::vector<DetBox>* boxes, double gap);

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
    double curved_rescue = 0.0; // min mean probability of the outline (--det-curved-rescue)
    bool upright = false;       // fill DetBox::upright (--side-text)
    int digits = 0;             // small shapes beside text to keep (--det-digits)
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
    double small_max_aspect = 0.0;  // limit for pictures up to small_max_long (0 = max_aspect)
    int photo_long_cap = 0;
    long long pixel_budget = 0;
    int screen_min_short = 0;  // screenshot-like: short side at least this (0 = off)
    double screen_min_aspect = 0.0;  // ... only from this aspect ratio up
    bool screen_landscape = false;   // ... also for landscape pages (minimum height)
};

class Detector {
public:
    Detector();
    ~Detector();

    bool init(const std::string& dir, int threads, bool fp16, bool vulkan,
              const Options& opts, std::string* err);

    // Resize + normalise; fills the ncnn input and the resized dimensions.
    // allow_min_short = false ignores screen_min_short (pages with no uniform bands).
    bool prepare(const cv::Mat& bgr, ncnn::Mat* input, int* pw, int* ph,
                 std::string* err, bool allow_min_short = true) const;
    // Same, at a given scale (sides rounded to multiples of 32) instead of the resize policy.
    bool prepare_scaled(const cv::Mat& bgr, double ratio, ncnn::Mat* input, int* pw, int* ph,
                        std::string* err) const;
    // The scale the resize policy would give bgr (output width / input width).
    // page = false: a block of a screenshot, for which small_max_aspect does not count
    double policy_ratio(const cv::Mat& bgr, bool allow_min_short = true, bool page = true) const;

    // Runs the detector net; *pred holds the probability map.
    bool infer(const ncnn::Mat& input, ncnn::Mat* pred, std::string* err);
    bool prepare_dims(const cv::Mat& bgr, int rw, int rh, ncnn::Mat* input, int* pw,
                      int* ph) const;

    // DB post-processing, exactly as ppocr_ref.Detector._postprocess.
    bool postprocess(const ncnn::Mat& pred, int orig_w, int orig_h,
                     std::vector<DetBox>* boxes, std::string* err) const;

    const DetSettings& settings() const { return set_; }
    void set_small_max_aspect(double v) { set_.small_max_aspect = v; }

    // Frees the buffers kept between runs.
    void trim() { pool_.shrink(0); }

private:
    DetectorPool pool_;  // before net_: outlives it
    size_t pool_keep_ = 0;
    bool own_pool_ = false;
    ncnn::Net net_;
    DetSettings set_;
    int threads_ = 4;
    struct MnnDetector;
    std::unique_ptr<MnnDetector> mnn_;
    bool mnn_active_ = false;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_DETECTOR_H
