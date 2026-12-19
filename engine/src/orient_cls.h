#ifndef QUESEL_OCR_ORIENT_CLS_H
#define QUESEL_OCR_ORIENT_CLS_H

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ncnn {
class Mat;
class UnlockedPoolAllocator;
}

namespace quesel_ocr {

struct OrientPrediction {
    int top1 = 0;
    float p1 = 0.f;
    int top2 = -1;
    float p2 = 0.f;
    // Probability of the 180-degree class (0 when the model has no such class).
    float p180 = 0.f;
    // Full class distribution in cfg order.
    std::vector<float> probs;
};

// Text-line orientation classifier (PP-LCNet_x0_25/x1_0_textline_ori).  Input is
// the detector's line crop in BGR, stretched to cfg ori_img_w x ori_img_h and
// normalised with the mean/std from the model's inference.yml.  The model
// directory holds orient.ncnn.param/bin plus cfg.txt.
class OrientClassifier {
public:
    OrientClassifier();
    ~OrientClassifier();
    OrientClassifier(const OrientClassifier&) = delete;
    OrientClassifier& operator=(const OrientClassifier&) = delete;

    bool init(const std::string& dir, bool fp16, bool vulkan, std::string* err,
              int omp_blocktime = 0);

    // p180 is probed for a 180-degree reading of the crop as given.
    bool classify(const cv::Mat& bgr, OrientPrediction* pred, std::string* err) const;

    // Split classify() into preprocessing and network evaluation so callers can
    // run lines in parallel with per-thread allocators.
    bool prepare(const cv::Mat& bgr, ncnn::Mat* in, std::string* err) const;
    bool classify_prepared(const ncnn::Mat& in, OrientPrediction* pred,
                           ncnn::UnlockedPoolAllocator* blob_alloc,
                           ncnn::UnlockedPoolAllocator* ws_alloc,
                           std::string* err) const;

    const std::vector<std::string>& classes() const;
    int img_h() const;
    int img_w() const;
    int class_180() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_ORIENT_CLS_H
