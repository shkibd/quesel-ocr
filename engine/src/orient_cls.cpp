#include "orient_cls.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <sstream>

#include <allocator.h>
#include <net.h>

#include "config.h"
#include "cv_compat.h"
#include "net_options.h"
#include "util.h"

namespace quesel_ocr {

struct OrientClassifier::Impl {
    ncnn::Net net;
    int img_h = 80;
    int img_w = 160;
    int num_classes = 0;
    double scale = 1.0 / 255.0;
    std::vector<float> mean{0.485f, 0.456f, 0.406f};
    std::vector<float> stddev{0.229f, 0.224f, 0.225f};
    std::string input_blob = "in0";
    std::string output_blob = "out0";
    std::vector<std::string> classes;
    int idx180 = -1;
};

namespace {

std::string resolve_orient_file(const std::string& dir, const char* a, const char* b) {
    std::error_code ec;
    const std::string p = join_path(dir, a);
    if (std::filesystem::exists(p, ec)) return p;
    return join_path(dir, b);
}

std::vector<std::string> split_ws(const std::string& s) {
    std::istringstream iss(s);
    std::vector<std::string> out;
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

std::vector<float> parse_floats(const std::string& s, const std::vector<float>& def) {
    std::istringstream iss(s);
    std::vector<float> out;
    float v = 0.f;
    while (iss >> v) out.push_back(v);
    return out.empty() ? def : out;
}

}  // namespace

OrientClassifier::OrientClassifier() : impl_(new Impl) {}
OrientClassifier::~OrientClassifier() = default;

const std::vector<std::string>& OrientClassifier::classes() const {
    return impl_->classes;
}
int OrientClassifier::img_h() const { return impl_->img_h; }
int OrientClassifier::img_w() const { return impl_->img_w; }
int OrientClassifier::class_180() const { return impl_->idx180; }

bool OrientClassifier::init(const std::string& dir, bool fp16, bool vulkan,
                            std::string* err, int omp_blocktime) {
    Config cfg;
    if (!cfg.load(join_path(dir, "cfg.txt"), err)) return false;
    impl_->img_h = cfg.get_int("ori_img_h", 80);
    impl_->img_w = cfg.get_int("ori_img_w", 160);
    impl_->num_classes = cfg.get_int("ori_num_classes", 0);
    impl_->scale = cfg.get_double("ori_scale", 1.0 / 255.0);
    impl_->mean = parse_floats(cfg.get_str("ori_mean", ""),
                               {0.485f, 0.456f, 0.406f});
    impl_->stddev = parse_floats(cfg.get_str("ori_std", ""),
                                 {0.229f, 0.224f, 0.225f});
    impl_->input_blob = cfg.get_str("ori_input_blob", "in0");
    impl_->output_blob = cfg.get_str("ori_output_blob", "out0");
    impl_->classes = split_ws(cfg.get_str("ori_classes", ""));
    if (impl_->num_classes <= 0 || impl_->img_h <= 0 || impl_->img_w <= 0 ||
        impl_->mean.size() != 3 || impl_->stddev.size() != 3) {
        if (err) *err = "bad orientation classifier cfg in " + dir;
        return false;
    }
    if (static_cast<int>(impl_->classes.size()) != impl_->num_classes) {
        if (err) *err = "ori_num_classes does not match ori_classes list";
        return false;
    }
    impl_->idx180 = -1;
    for (int i = 0; i < impl_->num_classes; ++i) {
        if (impl_->classes[static_cast<size_t>(i)].rfind("180", 0) == 0) {
            impl_->idx180 = i;
            break;
        }
    }
    if (impl_->idx180 < 0 && impl_->num_classes == 2) impl_->idx180 = 1;

    impl_->net.opt.num_threads = 1;
    apply_net_options(impl_->net.opt, omp_blocktime, NetRole::kClassifier);
    impl_->net.opt.use_fp16_packed = fp16;
    impl_->net.opt.use_fp16_storage = fp16;
    impl_->net.opt.use_fp16_arithmetic = fp16;
#if NCNN_VULKAN
    impl_->net.opt.use_vulkan_compute = vulkan;
#else
    (void)vulkan;
#endif
    const std::string param =
        resolve_orient_file(dir, "orient.ncnn.param", "ori.ncnn.param");
    const std::string model =
        resolve_orient_file(dir, "orient.ncnn.bin", "ori.ncnn.bin");
    if (impl_->net.load_param(param.c_str()) != 0) {
        if (err) *err = "cannot load " + param;
        return false;
    }
    if (impl_->net.load_model(model.c_str()) != 0) {
        if (err) *err = "cannot load " + model;
        return false;
    }
    return true;
}

bool OrientClassifier::prepare(const cv::Mat& bgr, ncnn::Mat* in_out,
                               std::string* err) const {
    if (bgr.empty() || bgr.channels() != 3) {
        if (err) *err = "orientation classifier expects a BGR crop";
        return false;
    }
    const int H = impl_->img_h, W = impl_->img_w;
    cv::Mat resized;
    // PaddleOCR ResizeImage with size [W, H]: a direct stretch, no aspect kept.
    resize_u8(bgr, resized, cv::Size(W, H), cv::INTER_LINEAR);

    ncnn::Mat in(W, H, 3);
    for (int c = 0; c < 3; ++c) {
        float* dst = in.channel(c);
        const float sc = static_cast<float>(impl_->scale);
        const float mean = impl_->mean[static_cast<size_t>(c)];
        const float inv_std = 1.f / impl_->stddev[static_cast<size_t>(c)];
        for (int y = 0; y < H; ++y) {
            const uchar* row = resized.ptr<uchar>(y);
            for (int x = 0; x < W; ++x) {
                dst[y * W + x] = (row[x * 3 + c] * sc - mean) * inv_std;
            }
        }
    }
    *in_out = in;
    return true;
}

bool OrientClassifier::classify(const cv::Mat& bgr, OrientPrediction* pred,
                                std::string* err) const {
    ncnn::Mat in;
    if (!prepare(bgr, &in, err)) return false;
    return classify_prepared(in, pred, nullptr, nullptr, err);
}

bool OrientClassifier::classify_prepared(const ncnn::Mat& in, OrientPrediction* pred,
                                         ncnn::UnlockedPoolAllocator* blob_alloc,
                                         ncnn::UnlockedPoolAllocator* ws_alloc,
                                         std::string* err) const {
    ncnn::Extractor ex = impl_->net.create_extractor();
    if (blob_alloc) ex.set_blob_allocator(blob_alloc);
    if (ws_alloc) ex.set_workspace_allocator(ws_alloc);
    if (ex.input(impl_->input_blob.c_str(), in) != 0) {
        if (err) *err = "orientation input blob '" + impl_->input_blob + "' not found";
        return false;
    }
    ncnn::Mat feat;
    if (ex.extract(impl_->output_blob.c_str(), feat) != 0) {
        if (err) *err = "orientation output blob '" + impl_->output_blob + "' not found";
        return false;
    }
    const float* probs = nullptr;
    int n = 0;
    ncnn::Mat flat;
    if (feat.dims == 1) {
        probs = feat;
        n = feat.w;
    } else if (feat.dims == 2 && feat.h == 1) {
        probs = feat.row(0);
        n = feat.w;
    } else if (feat.dims == 2) {
        flat = feat.channel(0);
        probs = flat.row(0);
        n = flat.w;
    } else if (feat.dims == 3 && feat.c == 1) {
        flat = feat.channel(0);
        probs = flat.row(0);
        n = flat.w;
    } else {
        if (err) *err = "unexpected orientation classifier output shape";
        return false;
    }
    if (n < impl_->num_classes) {
        if (err) *err = "orientation classifier output has fewer classes than cfg";
        return false;
    }
    int top1 = 0, top2 = -1;
    float p1 = -1e30f, p2 = -1e30f;
    for (int i = 0; i < impl_->num_classes; ++i) {
        const float p = probs[i];
        if (p > p1) {
            p2 = p1;
            top2 = top1;
            p1 = p;
            top1 = i;
        } else if (p > p2) {
            p2 = p;
            top2 = i;
        }
    }
    pred->top1 = top1;
    pred->p1 = p1;
    pred->top2 = top2;
    pred->p2 = p2;
    pred->p180 = impl_->idx180 >= 0 ? probs[impl_->idx180] : 0.f;
    pred->probs.assign(probs, probs + impl_->num_classes);
    return true;
}

}  // namespace quesel_ocr
