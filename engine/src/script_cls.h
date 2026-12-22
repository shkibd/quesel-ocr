#ifndef QUESEL_OCR_SCRIPT_CLS_H
#define QUESEL_OCR_SCRIPT_CLS_H

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ncnn {
class Mat;
class UnlockedPoolAllocator;
}

namespace quesel_ocr {

struct ScriptPrediction {
    int top1 = 0;
    float p1 = 0.f;
    int top2 = -1;
    float p2 = 0.f;
    // Full class distribution (same order as ScriptClassifier::classes()).
    // Used by the pipeline for page-context smoothing.
    std::vector<float> probs;
};

// Small line-crop script classifier (grayscale 32x256, global pooling).
// Exported to ncnn with pnnx; model directory holds script_cls.ncnn.param/bin
// plus cfg.txt (cls_img_h, cls_img_w, cls_num_classes, cls_input_blob,
// cls_output_blob, cls_classes).
class ScriptClassifier {
public:
    ScriptClassifier();
    ~ScriptClassifier();
    ScriptClassifier(const ScriptClassifier&) = delete;
    ScriptClassifier& operator=(const ScriptClassifier&) = delete;

    bool init(const std::string& dir, bool fp16, bool vulkan, std::string* err,
              int omp_blocktime = 0);

    bool classify(const cv::Mat& bgr, ScriptPrediction* pred, std::string* err) const;

    // Split classify() into preprocessing (BGR -> grayscale 32x256 input) and
    // network evaluation so callers can share one prepared input between two
    // classifiers with the same input shape and attach per-thread allocators.
    // `whole_line` ignores the window (see set_window_aspect).
    bool prepare(const cv::Mat& bgr, ncnn::Mat* in, std::string* err,
                 bool whole_line = false) const;
    bool classify_prepared(const ncnn::Mat& in, ScriptPrediction* pred,
                           ncnn::UnlockedPoolAllocator* blob_alloc,
                           ncnn::UnlockedPoolAllocator* ws_alloc,
                           std::string* err) const;

    // Lines wider than `aspect` times their height are classified on their
    // middle part of that aspect instead of being shrunk to fit the input
    // width (a 911x48 line became 256x13). 0 = whole line.
    void set_window_aspect(double aspect);
    // True when prepare() cuts this line to its window.
    bool is_windowed(const cv::Mat& bgr) const;

    const std::vector<std::string>& classes() const;
    int img_h() const;
    int img_w() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Share of the line's characters that belong to the class's script (digits,
// punctuation and other non-letter symbols count as neutral). Used to choose
// between the two candidate readers on uncertain lines.
double script_share(const std::string& utf8_text, const std::string& cls);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_SCRIPT_CLS_H
