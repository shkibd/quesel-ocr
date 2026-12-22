#include "script_cls.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <unordered_set>

#include <allocator.h>
#include <net.h>

#include "config.h"
#include "cv_compat.h"
#include "net_options.h"
#include "util.h"

namespace quesel_ocr {

struct ScriptClassifier::Impl {
    ncnn::Net net;
    int img_h = 32;
    int img_w = 256;
    int num_classes = 0;
    double window_aspect = 0.0;
    std::string input_blob = "in0";
    std::string output_blob = "out0";
    std::vector<std::string> classes;
};

namespace {

std::string resolve_cls_file(const std::string& dir, const char* a, const char* b) {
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

uint32_t decode_utf8(const std::string& s, size_t* i) {
    unsigned char c = static_cast<unsigned char>(s[*i]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
    if (*i + len > s.size()) { *i += 1; return 0xFFFD; }
    for (size_t k = 1; k < len; ++k) {
        cp = (cp << 6) | (static_cast<unsigned char>(s[*i + k]) & 0x3F);
    }
    *i += len;
    return cp;
}

enum class Script {
    None, Latin, Han, Kana, Hangul, Cyrillic, Arabic, Greek, Thai, Devanagari,
    Armenian, Bengali, Ethiopic, Georgian, Gujarati, Gurmukhi, Hebrew, Kannada,
    Khmer, Lao, Malayalam, Myanmar, Oriya, Sinhala, Tamil, Telugu, Tibetan
};

Script script_of(uint32_t cp) {
    if ((cp >= 0x0041 && cp <= 0x005A) || (cp >= 0x0061 && cp <= 0x007A) ||
        (cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF) ||
        (cp >= 0x2C60 && cp <= 0x2C7F) || (cp >= 0xA720 && cp <= 0xA7FF))
        return Script::Latin;
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
        (cp >= 0xFF66 && cp <= 0xFF9D))
        return Script::Kana;
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x20000 && cp <= 0x2EBEF) || (cp >= 0xF900 && cp <= 0xFAFF))
        return Script::Han;
    if ((cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) ||
        (cp >= 0x3130 && cp <= 0x318F) || (cp >= 0xA960 && cp <= 0xA97F) ||
        (cp >= 0xD7B0 && cp <= 0xD7FF))
        return Script::Hangul;
    if ((cp >= 0x0400 && cp <= 0x052F) || (cp >= 0x2DE0 && cp <= 0x2DFF) ||
        (cp >= 0xA640 && cp <= 0xA69F) || (cp >= 0x1C80 && cp <= 0x1C8F))
        return Script::Cyrillic;
    if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
        (cp >= 0x08A0 && cp <= 0x08FF) || (cp >= 0x0870 && cp <= 0x089F) ||
        (cp >= 0xFB50 && cp <= 0xFDFF) || (cp >= 0xFE70 && cp <= 0xFEFF))
        return Script::Arabic;
    if ((cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x1F00 && cp <= 0x1FFF))
        return Script::Greek;
    if (cp >= 0x0E00 && cp <= 0x0E7F) return Script::Thai;
    if ((cp >= 0x0900 && cp <= 0x097F) || (cp >= 0xA8E0 && cp <= 0xA8FF))
        return Script::Devanagari;
    // Tesseract-read scripts (must match gen_data.py / pipeline cp_script).
    if (cp >= 0x0530 && cp <= 0x058F) return Script::Armenian;
    if (cp >= 0x0980 && cp <= 0x09FF) return Script::Bengali;
    if ((cp >= 0x1200 && cp <= 0x139F) || (cp >= 0x2D80 && cp <= 0x2DDF) ||
        (cp >= 0xAB00 && cp <= 0xAB2F))
        return Script::Ethiopic;
    if ((cp >= 0x10A0 && cp <= 0x10FF) || (cp >= 0x1C90 && cp <= 0x1CBF) ||
        (cp >= 0x2D00 && cp <= 0x2D2F))
        return Script::Georgian;
    if (cp >= 0x0A80 && cp <= 0x0AFF) return Script::Gujarati;
    if (cp >= 0x0A00 && cp <= 0x0A7F) return Script::Gurmukhi;
    if ((cp >= 0x0590 && cp <= 0x05FF) || (cp >= 0xFB1D && cp <= 0xFB4F))
        return Script::Hebrew;
    if (cp >= 0x0C80 && cp <= 0x0CFF) return Script::Kannada;
    if ((cp >= 0x1780 && cp <= 0x17FF) || (cp >= 0x19E0 && cp <= 0x19FF))
        return Script::Khmer;
    if (cp >= 0x0E80 && cp <= 0x0EFF) return Script::Lao;
    if (cp >= 0x0D00 && cp <= 0x0D7F) return Script::Malayalam;
    if ((cp >= 0x1000 && cp <= 0x109F) || (cp >= 0xA9E0 && cp <= 0xA9FF) ||
        (cp >= 0xAA60 && cp <= 0xAA7F))
        return Script::Myanmar;
    if (cp >= 0x0B00 && cp <= 0x0B7F) return Script::Oriya;
    if (cp >= 0x0D80 && cp <= 0x0DFF) return Script::Sinhala;
    if (cp >= 0x0B80 && cp <= 0x0BFF) return Script::Tamil;
    if (cp >= 0x0C00 && cp <= 0x0C7F) return Script::Telugu;
    if (cp >= 0x0F00 && cp <= 0x0FFF) return Script::Tibetan;
    return Script::None;
}

Script script_of_class(const std::string& cls) {
    if (cls == "latin") return Script::Latin;
    if (cls == "han") return Script::Han;
    if (cls == "kana") return Script::Kana;
    if (cls == "han_kana") return Script::Han;  // legacy name, both matching below
    if (cls == "hangul") return Script::Hangul;
    if (cls == "cyrillic") return Script::Cyrillic;
    if (cls == "arabic") return Script::Arabic;
    if (cls == "greek") return Script::Greek;
    if (cls == "thai") return Script::Thai;
    if (cls == "devanagari") return Script::Devanagari;
    if (cls == "armenian") return Script::Armenian;
    if (cls == "bengali") return Script::Bengali;
    if (cls == "ethiopic") return Script::Ethiopic;
    if (cls == "georgian") return Script::Georgian;
    if (cls == "gujarati") return Script::Gujarati;
    if (cls == "gurmukhi") return Script::Gurmukhi;
    if (cls == "hebrew") return Script::Hebrew;
    if (cls == "kannada") return Script::Kannada;
    if (cls == "khmer") return Script::Khmer;
    if (cls == "lao") return Script::Lao;
    if (cls == "malayalam") return Script::Malayalam;
    if (cls == "myanmar") return Script::Myanmar;
    if (cls == "oriya") return Script::Oriya;
    if (cls == "sinhala") return Script::Sinhala;
    if (cls == "tamil") return Script::Tamil;
    if (cls == "telugu") return Script::Telugu;
    if (cls == "tibetan") return Script::Tibetan;
    return Script::None;
}

bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == 0x00A0 || cp == 0x3000 || cp == 0x200B || cp == 0x200C ||
           cp == 0x200D || cp == 0x200E || cp == 0x200F || cp == 0x202A ||
           cp == 0x202B || cp == 0x202C || cp == 0x2066 || cp == 0x2067 ||
           cp == 0x2068 || cp == 0x2069 || cp == 0xFEFF;
}

}  // namespace

ScriptClassifier::ScriptClassifier() : impl_(new Impl) {}
ScriptClassifier::~ScriptClassifier() = default;

const std::vector<std::string>& ScriptClassifier::classes() const {
    return impl_->classes;
}
void ScriptClassifier::set_window_aspect(double aspect) { impl_->window_aspect = aspect; }
bool ScriptClassifier::is_windowed(const cv::Mat& bgr) const {
    return impl_->window_aspect > 0.0 &&
           bgr.cols > std::max(1, static_cast<int>(std::lround(bgr.rows * impl_->window_aspect)));
}
int ScriptClassifier::img_h() const { return impl_->img_h; }
int ScriptClassifier::img_w() const { return impl_->img_w; }

bool ScriptClassifier::init(const std::string& dir, bool fp16, bool vulkan,
                            std::string* err, int omp_blocktime) {
    Config cfg;
    if (!cfg.load(join_path(dir, "cfg.txt"), err)) return false;
    impl_->img_h = cfg.get_int("cls_img_h", 32);
    impl_->img_w = cfg.get_int("cls_img_w", 256);
    impl_->num_classes = cfg.get_int("cls_num_classes", 0);
    impl_->input_blob = cfg.get_str("cls_input_blob", "in0");
    impl_->output_blob = cfg.get_str("cls_output_blob", "out0");
    impl_->classes = split_ws(cfg.get_str("cls_classes", ""));
    if (impl_->num_classes <= 0 || impl_->img_h <= 0 || impl_->img_w <= 0) {
        if (err) *err = "bad script classifier cfg in " + dir;
        return false;
    }
    if (static_cast<int>(impl_->classes.size()) != impl_->num_classes) {
        if (err) *err = "cls_num_classes does not match cls_classes list";
        return false;
    }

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
        resolve_cls_file(dir, "script_cls.ncnn.param", "cls.ncnn.param");
    const std::string model =
        resolve_cls_file(dir, "script_cls.ncnn.bin", "cls.ncnn.bin");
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

bool ScriptClassifier::prepare(const cv::Mat& full, ncnn::Mat* in_out,
                               std::string* err, bool whole_line) const {
    if (full.empty() || full.channels() != 3) {
        if (err) *err = "classifier expects a BGR crop";
        return false;
    }
    cv::Mat bgr = full;
    if (!whole_line && is_windowed(full)) {
        const int w = std::max(1, static_cast<int>(std::lround(full.rows * impl_->window_aspect)));
        bgr = full(cv::Rect((full.cols - w) / 2, 0, w, full.rows));
    }
    const int src_h = bgr.rows, src_w = bgr.cols;
    const int H = impl_->img_h, W = impl_->img_w;
    const double scale = std::min(static_cast<double>(H) / src_h,
                                  static_cast<double>(W) / src_w);
    int nh = static_cast<int>(std::nearbyint(src_h * scale));
    int nw = static_cast<int>(std::nearbyint(src_w * scale));
    nh = std::max(1, std::min(H, nh));
    nw = std::max(1, std::min(W, nw));

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::Mat resized;
    resize_u8(gray, resized, cv::Size(nw, nh), cv::INTER_LINEAR);

    ncnn::Mat in(W, H, 1);
    in.fill(0.f);
    float* dst = in.channel(0);
    const float lut_scale = 1.f / 127.5f;
    const int y0 = (H - nh) / 2;
    for (int y = 0; y < nh; ++y) {
        const uchar* src = resized.ptr<uchar>(y);
        float* row = dst + static_cast<size_t>(y0 + y) * W;
        for (int x = 0; x < nw; ++x) row[x] = src[x] * lut_scale - 1.f;
    }
    *in_out = in;
    return true;
}

bool ScriptClassifier::classify(const cv::Mat& bgr, ScriptPrediction* pred,
                                std::string* err) const {
    ncnn::Mat in;
    if (!prepare(bgr, &in, err)) return false;
    return classify_prepared(in, pred, nullptr, nullptr, err);
}

bool ScriptClassifier::classify_prepared(const ncnn::Mat& in, ScriptPrediction* pred,
                                         ncnn::UnlockedPoolAllocator* blob_alloc,
                                         ncnn::UnlockedPoolAllocator* ws_alloc,
                                         std::string* err) const {
    ncnn::Extractor ex = impl_->net.create_extractor();
    if (blob_alloc) ex.set_blob_allocator(blob_alloc);
    if (ws_alloc) ex.set_workspace_allocator(ws_alloc);
    if (ex.input(impl_->input_blob.c_str(), in) != 0) {
        if (err) *err = "classifier input blob '" + impl_->input_blob + "' not found";
        return false;
    }
    ncnn::Mat feat;
    if (ex.extract(impl_->output_blob.c_str(), feat) != 0) {
        if (err) *err = "classifier output blob '" + impl_->output_blob + "' not found";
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
        if (err) *err = "unexpected classifier output shape";
        return false;
    }
    if (n < impl_->num_classes) {
        if (err) *err = "classifier output has fewer classes than cfg";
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
    pred->probs.assign(probs, probs + impl_->num_classes);
    return true;
}

double script_share(const std::string& utf8_text, const std::string& cls) {
    const Script target = script_of_class(cls);
    const bool other = cls == "other_symbol";
    const bool legacy_han_kana = cls == "han_kana";
    int denom = 0, matched = 0;
    for (size_t i = 0; i < utf8_text.size();) {
        const uint32_t cp = decode_utf8(utf8_text, &i);
        if (cp == 0xFFFD || is_space_cp(cp)) continue;
        const Script sc = script_of(cp);
        ++denom;
        if (other) {
            if (sc == Script::None) ++matched;
        } else if (sc == Script::None) {
            // digits, punctuation, symbols, combining marks: neutral
            ++matched;
        } else if (legacy_han_kana) {
            if (sc == Script::Han || sc == Script::Kana) ++matched;
        } else if (target == Script::Kana) {
            // The Japanese reader's script covers kana and kanji.
            if (sc == Script::Kana || sc == Script::Han) ++matched;
        } else if (sc == target) {
            ++matched;
        }
    }
    if (denom == 0) return 0.0;
    return static_cast<double>(matched) / static_cast<double>(denom);
}

}  // namespace quesel_ocr
