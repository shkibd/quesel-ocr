#include "line_rules.h"

#include <algorithm>
#include <cmath>

#include <mat.h>

#include <cstring>
#include <map>

#include "cv_compat.h"
#include "line_text.h"
#include "util.h"
namespace quesel_ocr {

bool turned_line(const Options& o, const RecOutcome& turned, double before) {
    int n = 0;
    for (size_t p = 0; p < turned.text.size();) {
        const uint32_t cp = next_cp(turned.text, &p);
        n += cp >= '0' && cp <= '9';
    }
    return o.revive_turned > 0.0 && static_cast<double>(turned.confidence) >= o.revive_turned &&
           static_cast<double>(turned.confidence) >= before + 0.15 && n + letter_count(turned.text) >= 4;
}

bool prior_probe_confirms(const std::vector<RecOutcome>& outs, const std::string& script) {
    size_t n = 0;
    for (const RecOutcome& o : outs) n += o.ok && dominant_script(o.text) == script;
    return n > 0 && 2 * n > outs.size();
}

bool ckb_page_is_kurdish(int arabic_lines, int sorani_lines, int min_lines) {
    if (arabic_lines <= 0) return false;
    if (sorani_lines >= min_lines) return true;
    return sorani_lines >= 1 && 3 * sorani_lines >= arabic_lines;
}

bool rescue_threshold_active(const Options& o, bool rescued, double rescue_conf) {
    if (!rescued) return false;
    if (rescue_conf > 0.0) return true;
    return rescue_conf < 0.0 && o.rescue_min_conf > 0.0;
}

void drop_icon_text(std::vector<TextLine>* lines) {
    const auto cjk = [](uint32_t c) { return (c >= 0x3041 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF); };
    struct Facts { size_t signs = 0, cjk = 0, words = 0, letters = 0, most = 0; uint32_t only = 0; };
    std::vector<Facts> f(lines->size());
    size_t page_cjk = 0, page_signs = 0;
    for (size_t k = 0; k < f.size(); ++k) {
        std::map<uint32_t, size_t> count;
        bool space = true;
        for (const uint32_t c : decode_and_trim_utf8((*lines)[k].text)) {
            if (c == ' ') { space = true; continue; }
            f[k].words += space;
            space = false;
            f[k].only = c;
            ++f[k].signs;
            f[k].cjk += cjk(c);
            if (cp_script(c)[0] == '\0') continue;
            ++f[k].letters;
            f[k].most = std::max(f[k].most, ++count[c]);
        }
        page_cjk += f[k].cjk;
        page_signs += f[k].signs;
    }
    size_t out = 0;
    for (size_t k = 0; k < f.size(); ++k) {
        const Facts& x = f[k];
        bool icon = x.words >= 2 && x.letters >= 3 && 5 * x.most >= 4 * x.letters;
        if (x.signs == 1) {
            const uint32_t c = x.only;
            icon = (c >= 'a' && c <= 'z') ||
                   (cjk(c) && f.size() >= 4 && 20 * (page_cjk - 1) < page_signs - 1) ||
                   (c < 0x80 ? std::strchr("\"'()*,-./:;<=>[\\]^_`{|}~", static_cast<int>(c)) != nullptr
                             : (c >= 0x2010 && c <= 0x205E) || c == 0xB7 || c == 0xAB || c == 0xBB || (c >= 0x3001 && c <= 0x3003) || (c >= 0x3008 && c <= 0x301F));
        }
        if (icon) continue;
        if (out != k) (*lines)[out] = std::move((*lines)[k]);
        ++out;
    }
    lines->resize(out);
}

bool line_passes_filters(const Options& o, const std::string& text, float confidence,
                         bool routed, bool rescued,
                         double rescue_conf) {
    const std::vector<uint32_t> cps = decode_and_trim_utf8(text);
    // Thresholds are calibrated on the base reader. Lines read by a routed
    // per-script reader have a different confidence scale and use their own
    // threshold (min_conf_routed, 0 = keep all). A rescued line (--tall-restack
    // / --invert-reread) can use its own threshold instead (0 = normal).
    double th;
    if (rescue_threshold_active(o, rescued, rescue_conf)) {
        th = rescue_conf > 0.0 ? rescue_conf : o.rescue_min_conf;
    } else {
        th = routed ? o.min_conf_routed : o.min_conf;
        if (!routed && cps.size() <= 2 && o.min_conf_short > 0.0) th = o.min_conf_short;
    }
    if (th > 0.0 && !(static_cast<double>(confidence) >= th)) return false;
    if (o.filter_symbols && is_symbol_only_line(cps)) return false;
    return true;
}

bool whole_line_kana(const ScriptClassifier& cls, const cv::Mat& crop,
                     const ScriptPrediction& pred, ncnn::UnlockedPoolAllocator* blob_alloc,
                     ncnn::UnlockedPoolAllocator* ws_alloc, float* kana_p, std::string* err) {
    *kana_p = 0.f;
    const std::vector<std::string>& c = cls.classes();
    auto name = [&](int k) {
        return k >= 0 && k < static_cast<int>(c.size()) ? c[k] : std::string();
    };
    const std::string top = name(pred.top1);
    if ((top != "han" && top != "kana") || !cls.is_windowed(crop)) return true;
    ncnn::Mat in;
    ScriptPrediction whole;
    if (!cls.prepare(crop, &in, err, true) ||
        !cls.classify_prepared(in, &whole, blob_alloc, ws_alloc, err))
        return false;
    if (name(whole.top1) == "kana") *kana_p = whole.p1;
    return true;
}

float kana_evidence(const ScriptPrediction& p, int kana_idx, float whole_line) {
    return std::max(p.top1 == kana_idx ? p.p1 : 0.f, whole_line);
}

bool page_evidence_sufficient(int n_conf, int lines, int min_count, double share) {
    if (n_conf <= 0) return false;
    int need = min_count;
    if (share > 0.0) {
        const int share_need = static_cast<int>(
            std::ceil(share * static_cast<double>(std::max(1, lines))));
        if (share_need > need) need = share_need;
    }
    if (n_conf >= need) return true;
    return lines > 0 && 3 * n_conf >= lines;
}

double gate_min_prob(const Options& o, const RecOutcome& oc) {
    return o.gate_signal_frame == "peak" ? static_cast<double>(oc.peak_min_prob)
                                         : static_cast<double>(oc.min_prob);
}

double gate_min_margin(const Options& o, const RecOutcome& oc) {
    return o.gate_signal_frame == "peak" ? static_cast<double>(oc.peak_min_margin)
                                         : static_cast<double>(oc.min_margin);
}

double reread_gate_signal(const Options& o, const RecOutcome& oc,
                          const std::string& gate) {
    if (gate == "minp") return gate_min_prob(o, oc);
    if (gate == "margin") return gate_min_margin(o, oc);
    return static_cast<double>(oc.confidence);
}

bool cascade_gate_selected(const Options& o, const RecOutcome& oc) {
    bool selected = false;
    if (o.cascade_gate == "any" || o.cascade_gate == "all") {
        bool used = false, any = false, all = true;
        auto apply = [&](bool active, bool cond) {
            if (!active) return;
            used = true;
            any = any || cond;
            all = all && cond;
        };
        apply(o.cascade_below > 0.0,
              static_cast<double>(oc.confidence) < o.cascade_below);
        apply(o.cascade_minp_below > 0.0,
              gate_min_prob(o, oc) < o.cascade_minp_below);
        apply(o.cascade_margin_below > 0.0,
              gate_min_margin(o, oc) < o.cascade_margin_below);
        selected = o.cascade_gate == "any" ? any : (used && all);
    } else {
        selected = reread_gate_signal(o, oc, o.cascade_gate) < o.cascade_threshold();
    }
    // Debug distributions for gate sweeps (unset in normal runs).
    if (std::getenv("QUESEL_OCR_DEBUG_GATE")) {
        std::fprintf(stderr,
                     "gate conf=%.6f minp=%.6f margin=%.6f pminp=%.6f pmargin=%.6f "
                     "sel=%d text=%s\n",
                     static_cast<double>(oc.confidence),
                     static_cast<double>(oc.min_prob),
                     static_cast<double>(oc.min_margin),
                     static_cast<double>(oc.peak_min_prob),
                     static_cast<double>(oc.peak_min_margin),
                     selected ? 1 : 0, oc.text.c_str());
    }
    return selected;
}

RereadSkip reread_skip_reason(const Options& o, const cv::Mat& crop, const RecOutcome& oc,
                              double det_score) {
    if (!oc.ok) return RereadSkip::Empty;
    if (text_is_blank(oc.text) || !(oc.confidence > 0.0f)) {
        if (o.reread_skip_det > 0.0 && det_score < o.reread_skip_det)
            return RereadSkip::Empty;
        return RereadSkip::None;
    }
    if (o.reread_min_crop > 0 &&
        crop.cols < o.reread_min_crop && crop.rows < o.reread_min_crop)
        return RereadSkip::Small;
    if (o.filter_symbols) {
        const std::vector<uint32_t> cps = decode_and_trim_utf8(oc.text);
        if (cps.size() <= 1 && is_symbol_only_line(cps)) {
            if (o.reread_skip_det > 0.0 && det_score < o.reread_skip_det)
                return RereadSkip::Symbol;
        }
    }
    return RereadSkip::None;
}

}  // namespace quesel_ocr
