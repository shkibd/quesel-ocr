#include "lineseg.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace quesel_ocr {

namespace {

bool is_space_text(const std::string& s) {
    return s == " " || s == "\t" || s == "\n" || s == "\r";
}

void trim_space_spans(std::vector<CtcCharSpan>* spans) {
    size_t a = 0, b = spans->size();
    while (a < b && is_space_text((*spans)[a].text)) ++a;
    while (b > a && is_space_text((*spans)[b - 1].text)) --b;
    if (a > 0 || b < spans->size()) {
        std::vector<CtcCharSpan> out(spans->begin() + static_cast<long>(a),
                                     spans->begin() + static_cast<long>(b));
        spans->swap(out);
    }
}

std::string trim_ws_str(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r'))
        --b;
    return s.substr(a, b - a);
}

uint32_t first_cp(const std::string& s) {
    if (s.empty()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[0]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
    if (s.size() < len) return 0xFFFD;
    for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[k]) & 0x3F);
    return cp;
}

bool has_rtl_cp(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        if (i + len > s.size()) break;
        for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        if ((cp >= 0x0590 && cp <= 0x08FF) || (cp >= 0xFB1D && cp <= 0xFDFF) ||
            (cp >= 0xFE70 && cp <= 0xFEFF))
            return true;
        i += len;
    }
    return false;
}

bool is_cjk_fullwidth_punct(uint32_t cp) {
    switch (cp) {
        case 0xFF0C: case 0x3002: case 0x3001: case 0xFF1A: case 0xFF1B:
        case 0xFF01: case 0xFF1F: case 0xFF09: case 0xFF3D: case 0xFF5D:
        case 0x300B: case 0x300D: case 0x300F: case 0x3011:
        case 0x3009: case 0x3008: case 0x300A: case 0x300C:
        case 0x300E: case 0x3010: case 0x3005: case 0xFF0E:
        case 0x2019: case 0x201D:
            return true;
        default:
            return false;
    }
}

bool is_cjk_opening_punct(uint32_t cp) {
    switch (cp) {
        case 0xFF08: case 0x3010: case 0x300A: case 0x300C: case 0x300E:
        case 0x3008: case 0x3014: case 0xFF3B: case 0xFF5B: case 0x3006:
        case 0x3016: case 0x3018: case 0x301A: case 0x301D: case 0xFF5F:
        case 0x2018: case 0x201C: case '(': case '[': case '{':
            return true;
        default:
            return false;
    }
}

bool is_narrow_punct(uint32_t cp) {
    if (is_cjk_fullwidth_punct(cp)) return true;
    switch (cp) {
        case 0x00B7: case 0x2022: case 0x2027: case 0x25CF: case 0x25CB:
        case 0x25AA: case 0x25AB: case 0x25E6: case 0x30FB: case 0xFF65:
        case 0x2043: case 0x2212: case 0x2013: case 0x2014:
        case '!': case '"': case '#': case '$': case '%': case '&':
        case '\'': case '(': case ')': case '*': case '+': case ',':
        case '-': case '.': case '/': case ':': case ';': case '<':
        case '=': case '>': case '?': case '@': case '[': case ']':
        case '^': case '_': case '`': case '{': case '|': case '}':
        case '~':
            return true;
        default:
            return false;
    }
}

Point map_pt(const std::array<double, 9>& m, double x, double y) {
    const double w = m[6] * x + m[7] * y + m[8];
    const double iw = (std::abs(w) > 1e-12) ? (1.0 / w) : 1.0;
    Point p;
    p.x = static_cast<float>((m[0] * x + m[1] * y + m[2]) * iw);
    p.y = static_cast<float>((m[3] * x + m[4] * y + m[5]) * iw);
    return p;
}

std::array<Point, 4> crop_quad_image(const std::array<double, 9>& m, double x0, double x1,
                                     double h) {
    std::array<Point, 4> q;
    q[0] = map_pt(m, x0, 0.0);
    q[1] = map_pt(m, x1, 0.0);
    q[2] = map_pt(m, x1, h);
    q[3] = map_pt(m, x0, h);
    return q;
}

// Foreground mask + line ink measurements for one rectified line crop.
cv::Vec3b median_bgr(const std::vector<cv::Vec3b>& px);

struct CropInk {
    cv::Mat mask;                           // CV_8UC1, 255 = foreground (text/icon ink)
    std::vector<std::pair<int, int>> runs;  // ink column runs [lo, hi] (inclusive)
    int h_core = 0;
    int h = 0, w = 0;
    double bg_flat = 1.0;                   // fraction of background pixels near median bg
    double top_frac = 0.10, bot_frac = 0.10;
    bool runs_ready = false;
};

CropInk analyse_crop(const cv::Mat& crop, double top_frac, double bot_frac) {
    CropInk ci;
    if (crop.empty() || crop.rows < 1 || crop.cols < 1) return ci;
    ci.h = crop.rows;
    ci.w = crop.cols;
    ci.top_frac = top_frac;
    ci.bot_frac = bot_frac;
    cv::Mat gray;
    if (crop.channels() == 1) gray = crop;
    else if (crop.channels() == 4) cv::cvtColor(crop, gray, cv::COLOR_BGRA2GRAY);
    else cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    cv::Mat bin;
    cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    // The border class is the background.
    long long b0 = 0, b1 = 0;
    {
        const uchar* r0 = bin.ptr<uchar>(0);
        const uchar* rl = ci.h > 1 ? bin.ptr<uchar>(ci.h - 1) : nullptr;
        for (int x = 0; x < ci.w; ++x) {
            if (r0[x]) ++b1; else ++b0;
            if (ci.h > 1) { if (rl[x]) ++b1; else ++b0; }
        }
    }
    for (int y = 1; y + 1 < ci.h; ++y) {
        const uchar* r = bin.ptr<uchar>(y);
        if (r[0]) ++b1; else ++b0;
        if (ci.w > 1) { if (r[ci.w - 1]) ++b1; else ++b0; }
    }
    const int bg_val = (b1 >= b0) ? 255 : 0;
    ci.mask.create(ci.h, ci.w, CV_8UC1);
    long long fg_count = 0;
    std::vector<long long> row_counts(static_cast<size_t>(ci.h), 0);
    for (int y = 0; y < ci.h; ++y) {
        const uchar* s = bin.ptr<uchar>(y);
        uchar* d = ci.mask.ptr<uchar>(y);
        long long rc = 0;
        for (int x = 0; x < ci.w; ++x) {
            const bool fg = (s[x] != bg_val);
            d[x] = fg ? 255 : 0;
            if (fg) ++rc;
        }
        row_counts[static_cast<size_t>(y)] = rc;
        fg_count += rc;
    }
    if (fg_count == 0 || fg_count > static_cast<long long>(ci.h) * ci.w * 9 / 10) {
        // Degenerate Otsu split (uniform crop): use the minority class.
        long long n0 = 0, n1 = 0;
        for (int y = 0; y < ci.h; ++y) {
            const uchar* s = bin.ptr<uchar>(y);
            for (int x = 0; x < ci.w; ++x) (s[x] ? n1 : n0)++;
        }
        if (n0 != fg_count && n0 < static_cast<long long>(ci.h) * ci.w) {
            const int fg_val = (n0 < n1) ? 0 : 255;
            fg_count = 0;
            std::fill(row_counts.begin(), row_counts.end(), 0);
            for (int y = 0; y < ci.h; ++y) {
                const uchar* s = bin.ptr<uchar>(y);
                uchar* d = ci.mask.ptr<uchar>(y);
                long long rc = 0;
                for (int x = 0; x < ci.w; ++x) {
                    const bool fg = (s[x] == fg_val);
                    d[x] = fg ? 255 : 0;
                    if (fg) ++rc;
                }
                row_counts[static_cast<size_t>(y)] = rc;
                fg_count += rc;
            }
        }
    }
    // Core ink height: 10th-90th percentile of vertical ink span.
    if (fg_count > 0) {
        const long long lo_t = static_cast<long long>(std::llround(fg_count * 0.10));
        const long long hi_t = static_cast<long long>(std::llround(fg_count * 0.90));
        long long cum = 0;
        int y10 = 0, y90 = ci.h - 1;
        bool got10 = false;
        for (int y = 0; y < ci.h; ++y) {
            cum += row_counts[static_cast<size_t>(y)];
            if (!got10 && cum >= lo_t) { y10 = y; got10 = true; }
            if (cum >= hi_t) { y90 = y; break; }
        }
        ci.h_core = std::max(2, y90 - y10 + 1);
        if (ci.h_core > ci.h) ci.h_core = ci.h;
    } else {
        ci.h_core = std::max(2, static_cast<int>(ci.h * 0.6));
    }
    // Background flatness (colour uniformity); 1.0 on flat UI backgrounds,
    // low on photos/textured paper.
    {
        const int step = std::max(1, (ci.h * ci.w) / 8000);
        const long long N = static_cast<long long>(ci.h) * ci.w;
        std::vector<cv::Vec3b> bg;
        bg.reserve(static_cast<size_t>((N + step - 1) / step));
        unsigned int hB[256] = {0}, hG[256] = {0}, hR[256] = {0};
        const int ch = crop.channels();
        long long k = 0;
        int y = 0, x = 0;
        while (k < N) {
            if (!ci.mask.ptr<uchar>(y)[x]) {
                cv::Vec3b p;
                if (ch == 3) {
                    p = crop.ptr<cv::Vec3b>(y)[x];
                } else if (ch == 4) {
                    const cv::Vec4b q = crop.ptr<cv::Vec4b>(y)[x];
                    p = cv::Vec3b(q[0], q[1], q[2]);
                } else {
                    const uchar v = crop.ptr<uchar>(y)[x];
                    p = cv::Vec3b(v, v, v);
                }
                bg.push_back(p);
                ++hB[p[0]]; ++hG[p[1]]; ++hR[p[2]];
            }
            k += step;
            x += step;
            while (x >= ci.w) { x -= ci.w; ++y; }
        }
        if (!bg.empty()) {
            const size_t mid = bg.size() / 2;
            auto kth = [&](const unsigned int* hist) {
                size_t cum = 0;
                for (int v = 0; v < 256; ++v) {
                    cum += hist[v];
                    if (cum > mid) return v;
                }
                return 255;
            };
            const int medB = kth(hB), medG = kth(hG), medR = kth(hR);
            long long flat = 0;
            for (const cv::Vec3b& p : bg) {
                const int d = std::abs(static_cast<int>(p[0]) - medB) +
                              std::abs(static_cast<int>(p[1]) - medG) +
                              std::abs(static_cast<int>(p[2]) - medR);
                if (d <= 40) ++flat;
            }
            ci.bg_flat = static_cast<double>(flat) / static_cast<double>(bg.size());
        }
    }
    return ci;
}

void ensure_runs(CropInk* ci) {
    if (!ci || ci->runs_ready) return;
    ci->runs_ready = true;
    if (ci->mask.empty() || ci->h < 1 || ci->w < 1) return;
    const int h = ci->h, w = ci->w;
    int ylo = std::max(0, static_cast<int>(std::floor(h * ci->top_frac)));
    int yhi = std::min(h, static_cast<int>(std::ceil(h * (1.0 - ci->bot_frac))));
    if (yhi <= ylo) { ylo = 0; yhi = h; }
    std::vector<uchar> col(static_cast<size_t>(w), 0);
    uchar* cp = col.data();
    for (int y = ylo; y < yhi; ++y) {
        const uchar* m = ci->mask.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) cp[x] = static_cast<uchar>(cp[x] | m[x]);
    }
    bool in_run = false;
    int run_start = 0;
    for (int x = 0; x < w; ++x) {
        const bool ink = col[static_cast<size_t>(x)] != 0;
        if (ink && !in_run) { in_run = true; run_start = x; }
        else if (!ink && in_run) { in_run = false; ci->runs.emplace_back(run_start, x - 1); }
    }
    if (in_run) ci->runs.emplace_back(run_start, w - 1);
}

int nearest_run(const CropInk& ci, double xc) {
    if (ci.runs.empty()) return -1;
    int best = 0;
    double best_d = std::numeric_limits<double>::max();
    for (size_t i = 0; i < ci.runs.size(); ++i) {
        const double a = ci.runs[i].first, b = ci.runs[i].second;
        double d = 0.0;
        if (xc < a) d = a - xc;
        else if (xc > b) d = xc - b;
        if (d < best_d - 1e-9) { best_d = d; best = static_cast<int>(i); }
    }
    return best;
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int script_family_of_char(uint32_t cp) {
    // 0 latin, 1 cjk, 2 arabic, 3 indic, 4 thai
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) ||
        (cp >= 0x20000 && cp <= 0x2EBEF) || (cp >= 0xF900 && cp <= 0xFAFF))
        return 1;
    if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
        (cp >= 0x08A0 && cp <= 0x08FF) || (cp >= 0xFB50 && cp <= 0xFDFF) ||
        (cp >= 0xFE70 && cp <= 0xFEFF))
        return 2;
    if (cp >= 0x0E00 && cp <= 0x0E7F) return 4;
    if ((cp >= 0x0900 && cp <= 0x0DFF) || (cp >= 0x0F00 && cp <= 0x109F) ||
        (cp >= 0x1780 && cp <= 0x17FF))
        return 3;
    return 0;
}


bool is_pipe_or_bar_cp(uint32_t cp) {
    switch (cp) {
        case 0x007C:  // |
        case 0x00A6:  // ¦
        case 0x2223:  // ∣
        case 0x2502:  // │
        case 0x2503:  // ┃
        case 0x23D0:  // ⏐
        case 0x4E28:  // 丨
        case 0xFF5C:  // ｜
            return true;
        default:
            return false;
    }
}

cv::Vec3f lab_from_bgr8(const cv::Vec3b& bgr) {
    const float B = bgr[0] / 255.f, G = bgr[1] / 255.f, R = bgr[2] / 255.f;
    auto lin = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
    const float r = lin(R), g = lin(G), b = lin(B);
    float X = r * 0.4124564f + g * 0.3575761f + b * 0.1804375f;
    float Y = r * 0.2126729f + g * 0.7151522f + b * 0.0721750f;
    float Z = r * 0.0193339f + g * 0.1191920f + b * 0.9503041f;
    X /= 0.95047f; Z /= 1.08883f;
    auto f = [](float t) { return t > 0.008856f ? std::cbrt(t) : (7.787f * t + 16.f / 116.f); };
    const float fx = f(X), fy = f(Y), fz = f(Z);
    return cv::Vec3f(116.f * fy - 16.f, 500.f * (fx - fy), 200.f * (fy - fz));
}

float delta_e76(const cv::Vec3f& a, const cv::Vec3f& b) {
    const float dl = a[0] - b[0], da = a[1] - b[1], db = a[2] - b[2];
    return std::sqrt(dl * dl + da * da + db * db);
}

cv::Vec3f median_lab(const std::vector<cv::Vec3b>& px) {
    if (px.empty()) return cv::Vec3f(0.f, 0.f, 0.f);
    std::vector<float> L, A, B;
    L.reserve(px.size()); A.reserve(px.size()); B.reserve(px.size());
    for (const auto& p : px) {
        const cv::Vec3f l = lab_from_bgr8(p);
        L.push_back(l[0]); A.push_back(l[1]); B.push_back(l[2]);
    }
    const size_t n = L.size();
    std::nth_element(L.begin(), L.begin() + static_cast<long>(n / 2), L.end());
    std::nth_element(A.begin(), A.begin() + static_cast<long>(n / 2), A.end());
    std::nth_element(B.begin(), B.begin() + static_cast<long>(n / 2), B.end());
    return cv::Vec3f(L[n / 2], A[n / 2], B[n / 2]);
}

cv::Vec3b median_bgr(const std::vector<cv::Vec3b>& px) {
    if (px.empty()) return cv::Vec3b(0, 0, 0);
    std::vector<uchar> B, G, R;
    B.reserve(px.size()); G.reserve(px.size()); R.reserve(px.size());
    for (const auto& p : px) { B.push_back(p[0]); G.push_back(p[1]); R.push_back(p[2]); }
    const size_t n = B.size();
    std::nth_element(B.begin(), B.begin() + static_cast<long>(n / 2), B.end());
    std::nth_element(G.begin(), G.begin() + static_cast<long>(n / 2), G.end());
    std::nth_element(R.begin(), R.begin() + static_cast<long>(n / 2), R.end());
    return cv::Vec3b(B[n / 2], G[n / 2], R[n / 2]);
}

struct EdgeCtx {
    const cv::Mat* crop = nullptr;
    CropInk* ci = nullptr;
    double bg_flat = 1.0;
    cv::Mat bgr;
    bool bgr_ready = false;
    cv::Mat dist;          // distance transform of the foreground mask
    bool dist_ready = false;
    cv::Vec3b line_bg_bgr{0, 0, 0};
    bool line_bg_ready = false;
    cv::Vec3f line_bg_lab{0.f, 0.f, 0.f};
    bool line_bg_lab_ready = false;
    cv::Vec3f line_fg_lab{0.f, 0.f, 0.f};
    bool line_fg_lab_ready = false;
    double line_sw = 1.0;
    bool line_sw_ready = false;
};

const cv::Mat& ensure_bgr(EdgeCtx& ctx) {
    if (!ctx.bgr_ready) {
        const cv::Mat& crop = *ctx.crop;
        if (crop.channels() == 3) ctx.bgr = crop;
        else if (crop.channels() == 4) cv::cvtColor(crop, ctx.bgr, cv::COLOR_BGRA2BGR);
        else cv::cvtColor(crop, ctx.bgr, cv::COLOR_GRAY2BGR);
        ctx.bgr_ready = true;
    }
    return ctx.bgr;
}

void ensure_dist(EdgeCtx& ctx) {
    if (ctx.dist_ready) return;
    ctx.dist_ready = true;
    const CropInk& ci = *ctx.ci;
    if (!ci.mask.empty() && ci.mask.rows == ci.h && ci.mask.cols == ci.w) {
        cv::distanceTransform(ci.mask, ctx.dist, 2 /* DIST_L2 */, 3);
    }
}

void ensure_line_bg(EdgeCtx& ctx) {
    if (ctx.line_bg_ready) return;
    ctx.line_bg_ready = true;
    const CropInk& ci = *ctx.ci;
    if (ci.h < 1 || ci.w < 1 || ci.mask.empty()) {
        ctx.line_bg_bgr = cv::Vec3b(0, 0, 0);
        return;
    }
    const cv::Mat& bgr = ensure_bgr(ctx);
    const int step = std::max(1, (ci.h * ci.w) / 12000);
    const long long N = static_cast<long long>(ci.h) * ci.w;
    std::vector<cv::Vec3b> bg;
    bg.reserve(static_cast<size_t>((N + step - 1) / step));
    for (long long k = 0; k < N; k += step) {
        const int y = static_cast<int>(k / ci.w);
        const int x = static_cast<int>(k - static_cast<long long>(y) * ci.w);
        if (ci.mask.ptr<uchar>(y)[x]) continue;
        bg.push_back(bgr.ptr<cv::Vec3b>(y)[x]);
    }
    ctx.line_bg_bgr = median_bgr(bg);
}

void ensure_line_bg_lab(EdgeCtx& ctx) {
    if (ctx.line_bg_lab_ready) return;
    ctx.line_bg_lab_ready = true;
    ensure_line_bg(ctx);
    ctx.line_bg_lab = lab_from_bgr8(ctx.line_bg_bgr);
}

void ensure_line_fg_lab(EdgeCtx& ctx) {
    if (ctx.line_fg_lab_ready) return;
    ctx.line_fg_lab_ready = true;
    const CropInk& ci = *ctx.ci;
    if (ci.h < 1 || ci.w < 1 || ci.mask.empty()) {
        ctx.line_fg_lab = cv::Vec3f(0.f, 0.f, 0.f);
        return;
    }
    const cv::Mat& bgr = ensure_bgr(ctx);
    const int step = std::max(1, (ci.h * ci.w) / 12000);
    const long long N = static_cast<long long>(ci.h) * ci.w;
    std::vector<cv::Vec3b> fg;
    fg.reserve(static_cast<size_t>((N + step - 1) / step));
    for (long long k = 0; k < N; k += step) {
        const int y = static_cast<int>(k / ci.w);
        const int x = static_cast<int>(k - static_cast<long long>(y) * ci.w);
        if (!ci.mask.ptr<uchar>(y)[x]) continue;
        fg.push_back(bgr.ptr<cv::Vec3b>(y)[x]);
    }
    ctx.line_fg_lab = median_lab(fg);
}

void ensure_line_sw(EdgeCtx& ctx) {
    if (ctx.line_sw_ready) return;
    ctx.line_sw_ready = true;
    ensure_dist(ctx);
    const CropInk& ci = *ctx.ci;
    double dist_sum = 0.0;
    int dist_n = 0;
    if (!ctx.dist.empty() && ci.h > 0 && ci.w > 0) {
        const int step = std::max(1, (ci.h * ci.w) / 12000);
        const long long N = static_cast<long long>(ci.h) * ci.w;
        for (long long k = 0; k < N; k += step) {
            const int y = static_cast<int>(k / ci.w);
            const int x = static_cast<int>(k - static_cast<long long>(y) * ci.w);
            if (!ci.mask.ptr<uchar>(y)[x]) continue;
            dist_sum += 2.0 * ctx.dist.ptr<float>(y)[x];
            ++dist_n;
        }
    }
    ctx.line_sw = dist_n > 0 ? dist_sum / dist_n : 1.0;
    if (ctx.line_sw < 0.3) ctx.line_sw = 0.3;
}

struct EdgeFeatures {
    float p1 = 0.f;
    float p2 = 0.f;
    float height_over_crop = 0.f;
    float height_over_core = 0.f;
    float edge_w_scaled = 0.f;
    float gap_over_core = 0.f;
    float occupation = 0.f;
    float mean_sat = 0.f;
    int num_hues = 0;
    float dE_fg = 0.f;
    float dE_bg = 0.f;
    float sw_ratio = 1.f;
};

// Lazy edge-cell feature evaluation: geometry is always computed; colour and
// stroke-width features are filled only when a rule needs them.
struct EdgeCell {
    EdgeCtx* ctx = nullptr;
    int h = 0, w = 0;
    EdgeFeatures f;
    int b_lo = 0, b_hi = 0;
    int ex0 = 1000000000, ex1 = -1, ey0 = 1000000000, ey1 = -1;
    int e_x0 = 0, e_x1 = -1;
    bool have_fg = false;
    bool hsv_ready = false;
    bool de_fg_ready = false;
    bool de_bg_ready = false;
    bool sw_ready = false;

    std::pair<int, int> cell_bounds(int k, const std::vector<double>& centers) const {
        double x0 = 0.0, x1 = static_cast<double>(w);
        if (k > 0) x0 = 0.5 * (centers[static_cast<size_t>(k - 1)] + centers[static_cast<size_t>(k)]);
        if (k + 1 < static_cast<int>(centers.size()))
            x1 = 0.5 * (centers[static_cast<size_t>(k)] + centers[static_cast<size_t>(k + 1)]);
        int a = std::max(0, std::min(w - 1, static_cast<int>(std::floor(x0))));
        int b = std::max(0, std::min(w - 1, static_cast<int>(std::ceil(x1)) - 1));
        if (b < a) b = a;
        return std::make_pair(a, b);
    }

    void init(EdgeCtx& ctx_, const std::vector<CtcCharSpan>& work,
              const std::vector<size_t>& vis_idx, const std::vector<double>& centers,
              int k_edge, int k_nb) {
        ctx = &ctx_;
        const CropInk& ci = *ctx->ci;
        h = ci.h;
        w = ci.w;
        const CtcCharSpan& es = work[vis_idx[static_cast<size_t>(k_edge)]];
        f.p1 = es.peak_prob > 0.f ? es.peak_prob : es.prob;
        f.p2 = es.prob2;
        const auto b = cell_bounds(k_edge, centers);
        b_lo = b.first;
        b_hi = b.second;
        int x0 = 1000000000, x1 = -1, y0 = 1000000000, y1 = -1;
        for (int y = 0; y < h; ++y) {
            const uchar* m = ci.mask.ptr<uchar>(y);
            for (int x = b_lo; x <= b_hi; ++x) {
                if (m[x]) {
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
            }
        }
        if (x1 < x0) {  // no foreground in the cell: fall back to the nearest ink run
            ensure_runs(ctx->ci);
            const int ri = nearest_run(ci, centers[static_cast<size_t>(k_edge)]);
            if (ri >= 0) {
                x0 = ci.runs[static_cast<size_t>(ri)].first;
                x1 = ci.runs[static_cast<size_t>(ri)].second;
                for (int y = 0; y < h; ++y) {
                    const uchar* m = ci.mask.ptr<uchar>(y);
                    for (int x = x0; x <= x1; ++x) {
                        if (m[x]) {
                            if (y < y0) y0 = y;
                            if (y > y1) y1 = y;
                        }
                    }
                }
            }
        }
        ex0 = x0; ex1 = x1; ey0 = y0; ey1 = y1;
        have_fg = (ex1 >= ex0);
        const float ew = ex1 >= ex0 ? static_cast<float>(ex1 - ex0 + 1) : 0.f;
        const float eh = ey1 >= ey0 ? static_cast<float>(ey1 - ey0 + 1) : 0.f;
        f.height_over_crop = h > 0 ? eh / static_cast<float>(h) : 0.f;
        f.height_over_core = ci.h_core > 0 ? eh / static_cast<float>(ci.h_core) : 0.f;
        f.edge_w_scaled = h > 0 ? ew * 48.f / static_cast<float>(h) : 0.f;
        // Gap to the neighbour ink bbox (in crop x).
        const auto nb = cell_bounds(k_nb, centers);
        int nx0 = 1000000000, nx1 = -1;
        for (int y = 0; y < h; ++y) {
            const uchar* m = ci.mask.ptr<uchar>(y);
            for (int x = nb.first; x <= nb.second; ++x) {
                if (m[x]) {
                    if (x < nx0) nx0 = x;
                    if (x > nx1) nx1 = x;
                }
            }
        }
        if (nx1 < nx0) {
            ensure_runs(ctx->ci);
            const int ri = nearest_run(ci, centers[static_cast<size_t>(k_nb)]);
            if (ri >= 0) {
                nx0 = ci.runs[static_cast<size_t>(ri)].first;
                nx1 = ci.runs[static_cast<size_t>(ri)].second;
            }
        }
        float gap_px = 0.f;
        if (ex1 >= ex0 && nx1 >= nx0) {
            if (nx0 > ex0) gap_px = std::max(0.f, static_cast<float>(nx0 - ex1 - 1));
            else gap_px = std::max(0.f, static_cast<float>(ex0 - nx1 - 1));
        }
        f.gap_over_core = ci.h_core > 0 ? gap_px / static_cast<float>(ci.h_core) : 0.f;
        // Occupation ratio over the edge ink bbox.
        if (ex1 >= ex0 && ey1 >= ey0) {
            const long long area = static_cast<long long>(ex1 - ex0 + 1) * (ey1 - ey0 + 1);
            long long cnt = 0;
            for (int y = ey0; y <= ey1; ++y) {
                const uchar* m = ci.mask.ptr<uchar>(y);
                for (int x = ex0; x <= ex1; ++x)
                    if (m[x]) ++cnt;
            }
            f.occupation = area > 0 ? static_cast<float>(cnt) / static_cast<float>(area) : 0.f;
        }
        if (have_fg) {
            e_x0 = std::max(b_lo, ex0 - 1);
            e_x1 = std::min(b_hi, ex1 + 1);
        }
    }

    void ensure_hsv() {
        if (hsv_ready) return;
        hsv_ready = true;
        if (!have_fg) return;
        const CropInk& ci = *ctx->ci;
        const cv::Mat& bgr = ensure_bgr(*ctx);
        cv::Mat hsv;
        if (e_x0 <= e_x1) {
            cv::Mat roi = bgr.colRange(e_x0, e_x1 + 1);
            cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
        }
        int hue_bins[12] = {0};
        double sat_sum = 0.0;
        int chroma_n = 0;
        int n_fg = 0;
        for (int y = 0; y < h; ++y) {
            const uchar* m = ci.mask.ptr<uchar>(y);
            for (int x = e_x0; x <= e_x1; ++x) {
                if (!m[x]) continue;
                const cv::Vec3b hv = hsv.ptr<cv::Vec3b>(y)[x - e_x0];
                sat_sum += hv[1] / 255.0;
                ++n_fg;
                if (hv[1] >= 40 && hv[2] >= 40) {
                    const int bin = std::min(11, hv[0] / 15);
                    ++hue_bins[bin];
                    ++chroma_n;
                }
            }
        }
        if (n_fg > 0) f.mean_sat = static_cast<float>(sat_sum / n_fg);
        bool bin_ok[12] = {false};
        const int min_bin = std::max(2, chroma_n / 10);
        int ok_n = 0;
        if (chroma_n >= std::max(4, n_fg / 10)) {
            for (int b2 = 0; b2 < 12; ++b2) {
                bin_ok[b2] = hue_bins[b2] >= min_bin;
                if (bin_ok[b2]) ++ok_n;
            }
        }
        if (ok_n > 0) {
            int groups = 0;
            if (ok_n == 12) {
                groups = 1;
            } else {
                for (int b2 = 0; b2 < 12; ++b2)
                    if (bin_ok[b2] && !bin_ok[(b2 + 11) % 12]) ++groups;
            }
            f.num_hues = groups;
        }
    }

    void ensure_de_fg() {
        if (de_fg_ready) return;
        de_fg_ready = true;
        if (!have_fg) { f.dE_fg = 0.f; return; }
        ensure_line_fg_lab(*ctx);
        const CropInk& ci = *ctx->ci;
        const cv::Mat& bgr = ensure_bgr(*ctx);
        std::vector<cv::Vec3b> edge_fg;
        edge_fg.reserve(static_cast<size_t>(ex1 - ex0 + 1) * static_cast<size_t>(h));
        for (int y = 0; y < h; ++y) {
            const uchar* m = ci.mask.ptr<uchar>(y);
            const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
            for (int x = ex0; x <= ex1; ++x)
                if (m[x]) edge_fg.push_back(row[x]);
        }
        const cv::Vec3f edge_lab = median_lab(edge_fg);
        f.dE_fg = delta_e76(edge_lab, ctx->line_fg_lab);
    }

    void ensure_de_bg() {
        if (de_bg_ready) return;
        de_bg_ready = true;
        if (!have_fg) { f.dE_bg = 0.f; return; }
        ensure_line_bg_lab(*ctx);
        const cv::Mat& bgr = ensure_bgr(*ctx);
        std::vector<cv::Vec3b> cell_all;
        cell_all.reserve(static_cast<size_t>(b_hi - b_lo + 1) * static_cast<size_t>(h));
        for (int y = 0; y < h; ++y) {
            const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
            for (int x = b_lo; x <= b_hi; ++x) cell_all.push_back(row[x]);
        }
        const cv::Vec3b cell_bg = median_bgr(cell_all);
        f.dE_bg = delta_e76(lab_from_bgr8(cell_bg), ctx->line_bg_lab);
    }

    void ensure_sw() {
        if (sw_ready) return;
        sw_ready = true;
        if (!have_fg) { f.sw_ratio = 1.f; return; }
        ensure_dist(*ctx);
        ensure_line_sw(*ctx);
        if (!ctx->dist.empty()) {
            const CropInk& ci = *ctx->ci;
            double esum = 0.0;
            int en = 0;
            for (int y = 0; y < h; ++y) {
                const uchar* m = ci.mask.ptr<uchar>(y);
                const float* d = ctx->dist.ptr<float>(y);
                for (int x = e_x0; x <= e_x1; ++x) {
                    if (m[x]) {
                        esum += 2.0 * d[x];
                        ++en;
                    }
                }
            }
            const double esw = en > 0 ? esum / en : ctx->line_sw;
            f.sw_ratio = static_cast<float>(esw / ctx->line_sw);
        } else {
            f.sw_ratio = 1.f;
        }
    }

    void ensure_all() {
        ensure_hsv();
        ensure_de_fg();
        ensure_de_bg();
        ensure_sw();
    }
};

struct EdgeRuleFlags {
    bool tall = false;
    bool multi = false;
    bool filled = false;
    bool low = false;
    bool reject() const { return tall || multi || filled || low; }
};

EdgeRuleFlags evaluate_edge_rules(EdgeCell& cell, uint32_t cp, bool debug) {
    EdgeFeatures& f = cell.f;
    const float margin = f.p1 - f.p2;
    EdgeRuleFlags r;
    if (debug) {
        cell.ensure_all();
        r.tall = is_pipe_or_bar_cp(cp) &&
                 (f.height_over_crop > 0.88f || f.height_over_core > 1.25f) &&
                 f.edge_w_scaled <= 5.0f && f.gap_over_core >= 0.20f;
        r.multi = ((f.num_hues >= 2 && f.mean_sat > 0.25f && f.occupation > 0.45f) ||
                   (f.mean_sat > 0.40f && f.dE_fg > 30.0f &&
                    f.occupation > 0.60f && f.sw_ratio > 1.40f)) &&
                  f.gap_over_core >= 0.18f;
        r.filled = (f.occupation > 0.65f && f.sw_ratio > 1.65f &&
                    (f.dE_bg > 25.0f || f.p1 < 0.60f || f.gap_over_core >= 0.22f));
        r.low = (f.p1 < 0.45f && margin < 0.20f &&
                 f.gap_over_core >= 0.40f && f.occupation > 0.55f);
        return r;
    }
    r.tall = is_pipe_or_bar_cp(cp) &&
             (f.height_over_crop > 0.88f || f.height_over_core > 1.25f) &&
             f.edge_w_scaled <= 5.0f && f.gap_over_core >= 0.20f;
    r.low = (f.p1 < 0.45f && margin < 0.20f &&
             f.gap_over_core >= 0.40f && f.occupation > 0.55f);
    if (r.tall || r.low) return r;
    if (cell.have_fg && f.gap_over_core >= 0.18f && f.occupation > 0.45f) {
        cell.ensure_hsv();
        const bool first =
            (f.num_hues >= 2 && f.mean_sat > 0.25f && f.occupation > 0.45f);
        bool second = false;
        if (f.mean_sat > 0.40f && f.occupation > 0.60f) {
            cell.ensure_de_fg();
            cell.ensure_sw();
            second = (f.dE_fg > 30.0f && f.sw_ratio > 1.40f);
        }
        r.multi = (first || second) && f.gap_over_core >= 0.18f;
    }
    if (cell.have_fg && f.occupation > 0.65f) {
        cell.ensure_sw();
        if (f.sw_ratio > 1.65f) {
            bool badge_side;
            if (f.p1 < 0.60f || f.gap_over_core >= 0.22f) {
                badge_side = true;
            } else {
                cell.ensure_de_bg();
                badge_side = f.dE_bg > 25.0f;
            }
            r.filled = badge_side;
        }
    }
    return r;
}

}  // namespace

std::string concat_spans_text(const std::vector<CtcCharSpan>& spans) {
    std::string out;
    for (const auto& s : spans) out += s.text;
    return out;
}

std::vector<SegPiece> segment_line(const std::vector<CtcCharSpan>& spans,
                                   const cv::Mat& crop,
                                   const SegGeom& geom,
                                   const Options& opts,
                                   bool* changed) {
    std::vector<SegPiece> result;
    if (changed) *changed = false;
    if (spans.empty()) return result;

    // Only LTR lines whose decoded text is the direct concatenation of the
    // CTC spans are segmented; RTL readers reorder/rewrite the line text.
    std::string raw = concat_spans_text(spans);
    if (raw.find('\t') != std::string::npos) return result;
    if (has_rtl_cp(raw)) return result;

    std::vector<CtcCharSpan> work = spans;
    trim_space_spans(&work);
    if (work.empty()) return result;

    const bool can_geom = geom.num_frames > 0 && geom.resized_width > 0 &&
                          geom.crop_w > 0 && crop.cols > 0 && crop.rows > 0;
    if (!can_geom) return result;
    const int stride_w = geom.padded_width > 0 ? geom.padded_width : geom.resized_width;
    const double frame_px =
        (static_cast<double>(stride_w) / static_cast<double>(geom.num_frames)) *
        (geom.crop_w / static_cast<double>(geom.resized_width));
    auto frame_to_x = [&](double f) {
        const double x = f * frame_px;
        return std::min(geom.crop_w, std::max(0.0, x));
    };
    auto span_center = [&](const CtcCharSpan& sp) {
        const double mid = 0.5 * static_cast<double>(sp.first_frame + sp.last_frame + 1);
        const double f = sp.peak_frame > 0 ? static_cast<double>(sp.peak_frame) : mid;
        return frame_to_x(f);
    };
    auto visible_of = [&](const std::vector<CtcCharSpan>& wv, std::vector<size_t>* idx,
                          std::vector<uint32_t>* cps) {
        idx->clear(); cps->clear();
        for (size_t i = 0; i < wv.size(); ++i) {
            if (is_space_text(wv[i].text)) continue;
            idx->push_back(i);
            cps->push_back(first_cp(wv[i].text));
        }
    };
    const bool debug = std::getenv("QUESEL_OCR_DEBUG_SEG") != nullptr;
    const bool debug_prune = std::getenv("QUESEL_OCR_DEBUG_PRUNE") != nullptr;
    bool pruned = false;

    // Shared per-crop ink analysis: computed once, only when needed.
    CropInk shared_ci;
    bool shared_ci_ready = false;
    auto get_ci = [&]() -> CropInk& {
        if (!shared_ci_ready) {
            shared_ci = analyse_crop(crop, 0.10, 0.10);
            shared_ci_ready = true;
        }
        return shared_ci;
    };
    EdgeCtx edge_ctx;
    auto get_edge_ctx = [&]() -> EdgeCtx& {
        CropInk& ci_ref = get_ci();
        if (!edge_ctx.crop) {
            edge_ctx.crop = &crop;
            edge_ctx.ci = &ci_ref;
            edge_ctx.bg_flat = ci_ref.bg_flat;
        }
        return edge_ctx;
    };

    // ---- Step 4: edge icon / divider pruning (R8 section 4 rank 2) ----
    if (opts.prune_edges) {
        std::vector<size_t> vidx;
        std::vector<uint32_t> vcp;
        visible_of(work, &vidx, &vcp);
        // A single non-divider character can never be pruned (nor split).
        if (!vidx.empty() && !(vidx.size() == 1 && !is_pipe_or_bar_cp(vcp[0]))) {
            CropInk& ci_ref = get_ci();
            const bool prune_ok = ci_ref.bg_flat >= opts.prune_min_flat;
            if (prune_ok) {
                EdgeCtx& ctx = get_edge_ctx();
                std::vector<double> centers(vidx.size());
                for (size_t k = 0; k < vidx.size(); ++k)
                    centers[k] = span_center(work[vidx[k]]);
                // Standalone one-character vertical divider line.
                if (vidx.size() == 1) {
                    EdgeCell cell;
                    cell.init(ctx, work, vidx, centers, 0, 0);
                    const EdgeFeatures& f = cell.f;
                    if (is_pipe_or_bar_cp(vcp[0]) && f.dE_bg >= 0.f &&
                        f.height_over_crop > 0.88f && f.edge_w_scaled <= 5.0f) {
                        if (changed) *changed = true;
                        if (debug_prune)
                            std::fprintf(stderr,
                                         "prune DROP-LINE pipe cp=%04X h/c=%.2f w=%.1f text=%s\n",
                                         static_cast<unsigned>(vcp[0]),
                                         static_cast<double>(f.height_over_crop),
                                         static_cast<double>(f.edge_w_scaled),
                                         concat_spans_text(work).c_str());
                        return {};
                    }
                } else {
                    for (int side = 0; side < 2; ++side) {
                        for (int iter = 0; iter < 2; ++iter) {
                            vidx.clear(); vcp.clear();
                            visible_of(work, &vidx, &vcp);
                            if (vidx.size() < 2) break;
                            centers.assign(vidx.size(), 0.0);
                            for (size_t k = 0; k < vidx.size(); ++k)
                                centers[k] = span_center(work[vidx[k]]);
                            const int nvis = static_cast<int>(vidx.size());
                            const int ke = side == 0 ? 0 : nvis - 1;
                            const int kn = side == 0 ? 1 : nvis - 2;
                            const uint32_t cp = vcp[static_cast<size_t>(ke)];
                            EdgeCell cell;
                            EdgeRuleFlags rf;
                            cell.init(ctx, work, vidx, centers, ke, kn);
                            rf = evaluate_edge_rules(cell, cp, debug_prune);
                            const EdgeFeatures& f = cell.f;
                            const bool tall_divider = rf.tall;
                            const bool multicolor_icon = rf.multi;
                            const bool filled_badge = rf.filled;
                            const bool lowconf_edge = rf.low;
                            const bool reject = rf.reject();
                            if (debug_prune) {
                                std::fprintf(stderr,
                                             "prune side=%d it=%d cp=%04X text=%s p1=%.3f p2=%.3f "
                                             "h/c=%.2f h/core=%.2f w=%.1f gap/core=%.2f occ=%.2f "
                                             "sat=%.2f hues=%d dEfg=%.1f dEbg=%.1f sw=%.2f "
                                             "flat=%.2f rej=%d[%d%d%d%d]\n",
                                             side, iter, static_cast<unsigned>(cp),
                                             concat_spans_text(work).c_str(),
                                             static_cast<double>(f.p1), static_cast<double>(f.p2),
                                             static_cast<double>(f.height_over_crop),
                                             static_cast<double>(f.height_over_core),
                                             static_cast<double>(f.edge_w_scaled),
                                             static_cast<double>(f.gap_over_core),
                                             static_cast<double>(f.occupation),
                                             static_cast<double>(f.mean_sat), f.num_hues,
                                             static_cast<double>(f.dE_fg),
                                             static_cast<double>(f.dE_bg),
                                             static_cast<double>(f.sw_ratio),
                                             ctx.bg_flat,
                                             reject ? 1 : 0, tall_divider ? 1 : 0,
                                             multicolor_icon ? 1 : 0, filled_badge ? 1 : 0,
                                             lowconf_edge ? 1 : 0);
                            }
                            if (!reject) break;
                            work.erase(work.begin() + static_cast<long>(vidx[static_cast<size_t>(ke)]));
                            pruned = true;
                            if (changed) *changed = true;
                        }
                    }
                    trim_space_spans(&work);
                    if (work.empty()) return {};
                }
            }
        }
    }

    // ---- Step 3: CTC-guided, ink-verified gap splitting ----
    std::vector<size_t> cuts;
    std::vector<double> cut_x;
    std::vector<size_t> vidx;
    std::vector<uint32_t> vcp;
    visible_of(work, &vidx, &vcp);
    bool split_possible = opts.split_gaps && vidx.size() >= 2;
    if (split_possible) {
        // From the CTC spans alone: a cut needs a pair whose frame gap can pass
        // the frame thresholds; otherwise no mask/pixel work is needed.
        const int min_frames_early = std::max(1, opts.split_min_frames);
        const int punct_frames_early = std::max(1, opts.split_punct_frames);
        bool any_gap = false;
        for (int i = 0; i + 1 < static_cast<int>(vidx.size()); ++i) {
            const CtcCharSpan& left = work[vidx[static_cast<size_t>(i)]];
            const CtcCharSpan& right = work[vidx[static_cast<size_t>(i + 1)]];
            const int gap_frames = right.first_frame - left.last_frame;
            if (gap_frames < min_frames_early) continue;
            if (is_cjk_fullwidth_punct(vcp[static_cast<size_t>(i)]) &&
                gap_frames < punct_frames_early)
                continue;
            any_gap = true;
            break;
        }
        if (!any_gap && !debug) split_possible = false;
    }
    if (split_possible) {
        CropInk& ci = get_ci();
        const bool split_flat_ok =
            opts.split_min_flat <= 0.0 || ci.bg_flat >= opts.split_min_flat;
        if (!split_flat_ok && !debug) {
            // Textured background: no gap candidate can pass.
        } else {
        ensure_runs(&ci);
        const double h_core = static_cast<double>(std::max(1, ci.h_core));
        const int nvis = static_cast<int>(vidx.size());
        std::vector<double> centers(nvis, 0.0);
        std::vector<int> run_of(nvis, -1);
        for (int i = 0; i < nvis; ++i) {
            centers[i] = span_center(work[vidx[static_cast<size_t>(i)]]);
            run_of[i] = nearest_run(ci, centers[i]);
        }
        auto pair_gap = [&](int a, int b, double* gap_px, double* gap_center) {
            const int ra = run_of[a], rb = run_of[b];
            if (ra < 0 || rb < 0 || rb <= ra) {
                *gap_px = 0.0;
                *gap_center = 0.5 * (centers[a] + centers[b]);
                return;
            }
            double best_gap = 0.0, best_c = 0.5 * (centers[a] + centers[b]);
            for (int r = ra; r < rb; ++r) {
                const double g = static_cast<double>(ci.runs[r + 1].first - ci.runs[r].second - 1);
                if (g > best_gap) {
                    best_gap = g;
                    best_c = 0.5 * (ci.runs[r].second + 1 + ci.runs[r + 1].first);
                }
            }
            *gap_px = best_gap;
            *gap_center = best_c;
        };

        std::vector<double> gaps(nvis - 1, 0.0), gcenters(nvis - 1, 0.0);
        std::vector<char> has_space(nvis - 1, 0);
        for (int i = 0; i + 1 < nvis; ++i) {
            pair_gap(i, i + 1, &gaps[static_cast<size_t>(i)],
                     &gcenters[static_cast<size_t>(i)]);
            for (size_t k = vidx[static_cast<size_t>(i)] + 1;
                 k < vidx[static_cast<size_t>(i + 1)]; ++k) {
                if (is_space_text(work[k].text)) {
                    has_space[static_cast<size_t>(i)] = 1;
                    break;
                }
            }
        }

        int fam_count[5] = {0, 0, 0, 0, 0};
        for (uint32_t cp : vcp) ++fam_count[script_family_of_char(cp)];
        int family = 0;
        for (int f = 1; f < 5; ++f)
            if (fam_count[f] > fam_count[family]) family = f;

        std::vector<double> pitches;
        for (int i = 0; i + 1 < nvis; ++i)
            pitches.push_back(std::fabs(centers[i + 1] - centers[i]));
        const double med_pitch_all = median_vec(pitches);
        const double g_med_all = median_vec(gaps);
        const bool wide_tracked =
            opts.split_max_pitch > 0.0 && opts.split_wide_gap > 0.0 &&
            med_pitch_all > opts.split_max_pitch * h_core &&
            g_med_all > opts.split_wide_gap * h_core;

        std::vector<double> space_gaps;
        for (int i = 0; i + 1 < nvis; ++i)
            if (has_space[static_cast<size_t>(i)]) space_gaps.push_back(gaps[static_cast<size_t>(i)]);
        const double med_sp = space_gaps.size() >= 2 ? median_vec(space_gaps) : 0.0;

        double tbase_px = 0.0;
        double h_ref_px = h_core;
        if (family == 1) {
            h_ref_px = (med_pitch_all > 0.0) ? std::min(h_core, med_pitch_all) : h_core;
            tbase_px = opts.split_gap_cjk * h_ref_px;
        } else if (family == 2) {
            tbase_px = std::max(opts.split_gap_arabic * h_core, opts.split_space_mult * med_sp);
        } else if (family == 3) {
            tbase_px = std::max(opts.split_gap_indic * h_core, static_cast<double>(crop.rows));
        } else if (family == 4) {
            tbase_px = opts.split_gap_thai * static_cast<double>(crop.rows);
            h_ref_px = static_cast<double>(crop.rows);
        } else {
            tbase_px = std::max(opts.split_gap_latin * h_core, opts.split_space_mult * med_sp);
            if (opts.split_space_cap > 0.0 && med_sp > 0.0)
                tbase_px = std::min(tbase_px, opts.split_space_cap * h_core);
            h_ref_px = h_core;
        }

        if (nvis >= 6 && !wide_tracked) {
            if (g_med_all > opts.split_letter_med * h_core)
                tbase_px = std::max(tbase_px, opts.split_letter_mult * g_med_all);
        }

        const int min_frames = std::max(1, opts.split_min_frames);
        const int punct_frames = std::max(1, opts.split_punct_frames);
        for (int i = 0; i + 1 < nvis; ++i) {
            const CtcCharSpan& left = work[vidx[static_cast<size_t>(i)]];
            const CtcCharSpan& right = work[vidx[static_cast<size_t>(i + 1)]];
            const int gap_frames = right.first_frame - left.last_frame;
            const double gpx = gaps[static_cast<size_t>(i)];
            bool candidate = !wide_tracked && split_flat_ok;
            if (gap_frames < min_frames) candidate = false;
            const uint32_t lcp = vcp[static_cast<size_t>(i)];
            const uint32_t rcp = vcp[static_cast<size_t>(i + 1)];
            double thresh = tbase_px;
            if (is_cjk_fullwidth_punct(lcp) && gap_frames < punct_frames) candidate = false;
            if (is_narrow_punct(lcp) || is_cjk_opening_punct(rcp))
                thresh += opts.split_punct_adv * h_ref_px;
            if (candidate && gpx >= thresh) {
                cuts.push_back(vidx[static_cast<size_t>(i + 1)]);
                cut_x.push_back(gcenters[static_cast<size_t>(i)]);
            }
            if (debug) {
                std::fprintf(stderr,
                             "seg fam=%d hcore=%.1f href=%.1f tbase=%.1f medsp=%.1f "
                             "i=%d cp=%04X gap_frames=%d gap_px=%.1f gnorm=%.2f split=%d "
                             "L=[%d,%d,p%d,c%.1f] R=[%d,%d,p%d,c%.1f] fpx=%.2f\n",
                             family, h_core, h_ref_px, tbase_px, med_sp, i,
                             static_cast<unsigned>(lcp),
                             gap_frames, gpx, gpx / h_core,
                             (candidate && gpx >= thresh) ? 1 : 0,
                             left.first_frame, left.last_frame, left.peak_frame, centers[i],
                             right.first_frame, right.last_frame, right.peak_frame, centers[i + 1],
                             frame_px);
            }
        }
        if (debug) {
            std::fprintf(stderr,
                         "seg line text=%s | nvis=%d hcore=%.1f tbase=%.1f cuts=%zu "
                         "medpitch=%.1f gmed=%.1f wide=%d flat=%.2f\n",
                         concat_spans_text(work).c_str(), nvis, h_core, tbase_px,
                         cuts.size(), med_pitch_all, g_med_all, wide_tracked ? 1 : 0,
                         ci.bg_flat);
        }
        }
    }

    if (cuts.empty() && !pruned) return result;
    if (changed) *changed = true;

    // Base horizontal crop extent of the (possibly pruned) line.
    double base_x0 = 0.0, base_x1 = geom.crop_w;
    if (pruned) {
        std::vector<size_t> pv;
        std::vector<uint32_t> pc;
        visible_of(work, &pv, &pc);
        if (!pv.empty()) {
            std::vector<double> cs;
            for (size_t k : pv) cs.push_back(span_center(work[k]));
            double pitch = 4.0 * frame_px;
            if (cs.size() >= 2) {
                std::vector<double> ds;
                for (size_t k = 0; k + 1 < cs.size(); ++k) ds.push_back(std::fabs(cs[k + 1] - cs[k]));
                const double med = median_vec(ds);
                if (med > 0.5) pitch = med;
            }
            base_x0 = std::max(0.0, cs.front() - 0.5 * pitch);
            base_x1 = std::min(geom.crop_w, cs.back() + 0.5 * pitch);
            if (base_x1 <= base_x0) { base_x0 = 0.0; base_x1 = geom.crop_w; }
        }
    }

    if (cuts.empty()) {
        SegPiece piece;
        piece.spans = work;
        trim_space_spans(&piece.spans);
        piece.text = trim_ws_str(concat_spans_text(piece.spans));
        if (piece.text.empty()) return {};
        double psum = 0.0;
        int pn = 0;
        for (const auto& sp : piece.spans) { psum += sp.prob; ++pn; }
        piece.confidence = pn > 0 ? static_cast<float>(psum / pn) : 0.f;
        piece.points = crop_quad_image(geom.crop_to_image, base_x0, base_x1, geom.crop_h);
        result.push_back(std::move(piece));
        return result;
    }

    std::sort(cuts.begin(), cuts.end());
    std::vector<size_t> uc;
    std::vector<double> ux;
    for (size_t k = 0; k < cuts.size(); ++k) {
        if (uc.empty() || cuts[k] != uc.back()) {
            uc.push_back(cuts[k]);
            ux.push_back(cut_x[k]);
        }
    }
    size_t start = 0;
    for (size_t k = 0; k <= uc.size(); ++k) {
        const size_t end = k < uc.size() ? uc[k] : work.size();
        if (end <= start) { start = end; continue; }
        SegPiece piece;
        piece.spans.assign(work.begin() + static_cast<long>(start),
                           work.begin() + static_cast<long>(end));
        trim_space_spans(&piece.spans);
        if (!piece.spans.empty()) {
            piece.text = trim_ws_str(concat_spans_text(piece.spans));
            if (!piece.text.empty()) {
                double psum = 0.0;
                int pn = 0;
                for (const auto& sp : piece.spans) { psum += sp.prob; ++pn; }
                piece.confidence = pn > 0 ? static_cast<float>(psum / pn) : 0.f;
                const double x0 = k == 0 ? base_x0 : ux[k - 1];
                const double x1 = k == uc.size() ? base_x1 : ux[k];
                piece.points = crop_quad_image(geom.crop_to_image, x0, x1, geom.crop_h);
                result.push_back(std::move(piece));
            }
        }
        start = end;
    }
    if (result.empty()) return {};
    return result;
}
namespace {

int text_family(const std::string& text) {
    int counts[5] = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        uint32_t cp = c;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        if (i + len > text.size()) break;
        for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
        if (!(cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r')) ++counts[script_family_of_char(cp)];
        i += len;
    }
    int fam = 0;
    for (int f = 1; f < 5; ++f)
        if (counts[f] > counts[fam]) fam = f;
    return fam;
}

std::array<Point, 4> bbox_quad(const std::vector<const TextLine*>& ls) {
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (const TextLine* l : ls) {
        for (int j = 0; j < 4; ++j) {
            x0 = std::min(x0, static_cast<double>(l->points[j].x));
            y0 = std::min(y0, static_cast<double>(l->points[j].y));
            x1 = std::max(x1, static_cast<double>(l->points[j].x));
            y1 = std::max(y1, static_cast<double>(l->points[j].y));
        }
    }
    std::array<Point, 4> q;
    q[0] = Point{static_cast<float>(x0), static_cast<float>(y0)};
    q[1] = Point{static_cast<float>(x1), static_cast<float>(y0)};
    q[2] = Point{static_cast<float>(x1), static_cast<float>(y1)};
    q[3] = Point{static_cast<float>(x0), static_cast<float>(y1)};
    return q;
}

bool vertical_divider_between(const cv::Mat& image, double x_left, double x_right,
                              double y0d, double y1d) {
    if (image.empty() || image.type() != CV_8UC3) return false;
    int xl = static_cast<int>(std::ceil(x_left));
    int xr = static_cast<int>(std::floor(x_right));
    if (xr < xl) return false;
    xl = std::max(0, std::min(image.cols - 1, xl));
    xr = std::max(0, std::min(image.cols - 1, xr));
    int y0 = std::max(0, static_cast<int>(std::floor(y0d)));
    int y1 = std::min(image.rows - 1, static_cast<int>(std::ceil(y1d)));
    if (y1 <= y0 + 2 || xr < xl) return false;
    // Background estimate: median of sampled pixels in the gap region.
    std::vector<cv::Vec3b> bg;
    const int stepx = std::max(1, (xr - xl + 1) / 16);
    const int stepy = std::max(1, (y1 - y0 + 1) / 16);
    for (int x = xl; x <= xr; x += stepx)
        for (int y = y0; y <= y1; y += stepy)
            bg.push_back(image.at<cv::Vec3b>(y, x));
    if (bg.empty()) return false;
    const cv::Vec3b med = median_bgr(bg);
    const int rows = y1 - y0 + 1;
    for (int x = xl; x <= xr; ++x) {
        int fg = 0;
        for (int y = y0; y <= y1; ++y) {
            const cv::Vec3b p = image.at<cv::Vec3b>(y, x);
            const int d = std::abs(static_cast<int>(p[0]) - med[0]) +
                          std::abs(static_cast<int>(p[1]) - med[1]) +
                          std::abs(static_cast<int>(p[2]) - med[2]);
            if (d > 90) ++fg;
        }
        if (fg >= static_cast<int>(rows * 0.65)) return true;
    }
    return false;
}

}  // namespace

void rejoin_fragments(std::vector<TextLine>* lines,
                      const std::vector<const cv::Mat*>& crops,
                      const std::vector<int>& groups,
                      const cv::Mat& image,
                      const Options& opts) {
    if (!lines || lines->empty()) return;
    const size_t n = lines->size();
    struct LStats {
        double h_core = 0.0;
        cv::Vec3f fg{0.f, 0.f, 0.f};
        cv::Vec3f bg{0.f, 0.f, 0.f};
        double sw = 1.0;
    };
    struct CropInfo {
        bool ci_ready = false;
        CropInk ci;
        bool colors_ready = false;
        cv::Vec3f fg{0.f, 0.f, 0.f};
        cv::Vec3f bg{0.f, 0.f, 0.f};
        double sw = 1.0;
    };
    std::map<const cv::Mat*, CropInfo> cache;
    auto hcore_for = [&](const cv::Mat* crop) -> double {
        if (!crop || crop->empty()) return 0.0;
        auto it = cache.find(crop);
        if (it == cache.end()) {
            CropInfo info;
            info.ci = analyse_crop(*crop, 0.10, 0.10);
            info.ci_ready = true;
            it = cache.emplace(crop, std::move(info)).first;
        } else if (!it->second.ci_ready) {
            it->second.ci = analyse_crop(*crop, 0.10, 0.10);
            it->second.ci_ready = true;
        }
        return std::max(1, it->second.ci.h_core);
    };
    auto colors_for = [&](const cv::Mat* crop) -> CropInfo* {
        if (!crop || crop->empty()) return nullptr;
        auto it = cache.find(crop);
        if (it == cache.end()) {
            hcore_for(crop);
            it = cache.find(crop);
        }
        CropInfo& info = it->second;
        if (!info.colors_ready) {
            if (!info.ci_ready) {
                info.ci = analyse_crop(*crop, 0.10, 0.10);
                info.ci_ready = true;
            }
            EdgeCtx ctx;
            ctx.crop = crop;
            ctx.ci = &info.ci;
            ctx.bg_flat = info.ci.bg_flat;
            ensure_line_fg_lab(ctx);
            ensure_line_bg_lab(ctx);
            ensure_line_sw(ctx);
            info.fg = ctx.line_fg_lab;
            info.bg = ctx.line_bg_lab;
            info.sw = ctx.line_sw;
            info.colors_ready = true;
        }
        return &info;
    };
    struct Item {
        TextLine line;
        double x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // line-box extent (row/height)
        double cx0 = 0, cx1 = 0;                 // content extent (word/char boxes)
        double h = 0, cy = 0;
        LStats stats;
        bool colors_loaded = false;
        const cv::Mat* crop = nullptr;
        int group = -1;
        bool alive = true;
    };
    std::vector<Item> items(n);
    for (size_t i = 0; i < n; ++i) {
        items[i].line = (*lines)[i];
        items[i].crop = i < crops.size() ? crops[i] : nullptr;
        items[i].group = i < groups.size() ? groups[i] : -1;
        const TextLine& l = items[i].line;
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        for (int j = 0; j < 4; ++j) {
            x0 = std::min(x0, static_cast<double>(l.points[j].x));
            y0 = std::min(y0, static_cast<double>(l.points[j].y));
            x1 = std::max(x1, static_cast<double>(l.points[j].x));
            y1 = std::max(y1, static_cast<double>(l.points[j].y));
        }
        items[i].x0 = x0; items[i].y0 = y0; items[i].x1 = x1; items[i].y1 = y1;
        items[i].h = std::max(1.0, y1 - y0);
        items[i].cy = 0.5 * (y0 + y1);
        items[i].cx0 = x0; items[i].cx1 = x1;
        if (!l.words.empty()) {
            double wx0 = 1e30, wx1 = -1e30;
            for (const Word& w : l.words)
                for (const Point& p : w.points) {
                    wx0 = std::min(wx0, static_cast<double>(p.x));
                    wx1 = std::max(wx1, static_cast<double>(p.x));
                }
            if (wx1 > wx0) { items[i].cx0 = wx0; items[i].cx1 = wx1; }
        } else if (!l.chars.empty()) {
            double wx0 = 1e30, wx1 = -1e30;
            for (const Char& c : l.chars)
                for (const Point& p : c.points) {
                    wx0 = std::min(wx0, static_cast<double>(p.x));
                    wx1 = std::max(wx1, static_cast<double>(p.x));
                }
            if (wx1 > wx0) { items[i].cx0 = wx0; items[i].cx1 = wx1; }
        }
    }
    auto update_geom = [&](Item& it) {
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        for (const Point& p : it.line.points) {
            x0 = std::min(x0, static_cast<double>(p.x));
            y0 = std::min(y0, static_cast<double>(p.y));
            x1 = std::max(x1, static_cast<double>(p.x));
            y1 = std::max(y1, static_cast<double>(p.y));
        }
        it.x0 = x0; it.y0 = y0; it.x1 = x1; it.y1 = y1;
        it.h = std::max(1.0, y1 - y0);
        it.cy = 0.5 * (y0 + y1);
        it.cx0 = x0; it.cx1 = x1;
        if (!it.line.words.empty()) {
            double wx0 = 1e30, wx1 = -1e30;
            for (const Word& w : it.line.words)
                for (const Point& p : w.points) {
                    wx0 = std::min(wx0, static_cast<double>(p.x));
                    wx1 = std::max(wx1, static_cast<double>(p.x));
                }
            if (wx1 > wx0) { it.cx0 = wx0; it.cx1 = wx1; }
        }
    };
    const auto signs_of = [](const std::string& t) {
        return static_cast<size_t>(std::count_if(t.begin(), t.end(), [](char c) { return (c & 0xC0) != 0x80; }));
    };
    auto add_space_between = [&](const std::string& a, const std::string& b) {
        if (a.empty() || b.empty()) return false;
        return !(a.back() == ' ' || b.front() == ' ');
    };
    auto load_colors = [&](Item& it) {
        if (it.colors_loaded) return;
        it.colors_loaded = true;
        if (it.stats.h_core <= 0.0) return;
        CropInfo* info = colors_for(it.crop);
        if (!info) return;
        it.stats.fg = info->fg;
        it.stats.bg = info->bg;
        it.stats.sw = info->sw;
    };
    const bool debug = std::getenv("QUESEL_OCR_DEBUG_REJOIN") != nullptr;
    for (int pass = 0; pass < 200; ++pass) {
        bool any = false;
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (std::fabs(items[a].cy - items[b].cy) > 1e-9)
                return items[a].cy < items[b].cy;
            return items[a].x0 < items[b].x0;
        });
        // First find the leftmost mergeable pair on the same row.
        best_pair:
        for (size_t ai = 0; ai < n; ++ai) {
            const size_t ia = order[ai];
            if (!items[ia].alive) continue;
            int best = -1;
            double best_gap = 1e30;
            for (size_t bi = 0; bi < n; ++bi) {
                const size_t ib = order[bi];
                if (ib == ia || !items[ib].alive) continue;
                Item& A = items[ia];
                Item& B = items[ib];
                if (A.group < 0 || A.group != B.group) continue;
                if (B.cx0 < A.cx1 - 0.15 * std::min(A.h, B.h)) continue;
                const double hmax = std::max(A.h, B.h);
                const double hdiff = std::fabs(A.h - B.h) / hmax;
                if (hdiff >= opts.rejoin_height_diff) continue;
                const double havg = 0.5 * (A.h + B.h);
                if (std::fabs(A.cy - B.cy) >= opts.rejoin_ycenter * havg) continue;
                const double gap = B.cx0 - A.cx1;
                if (gap > std::max({opts.rejoin_gap_cjk, opts.rejoin_gap_latin,
                                    opts.rejoin_gap_other}) *
                               std::max(A.h, B.h)) continue;
                const int fam = std::max(text_family(A.line.text), text_family(B.line.text));
                double tjoin = opts.rejoin_gap_latin;
                if (fam == 1) tjoin = opts.rejoin_gap_cjk;
                else if (fam == 2 || fam == 3 || fam == 4) tjoin = opts.rejoin_gap_other;
                // Bound h_core before paying for mask analysis when a large gap
                // cannot pass even with the largest possible core height.
                {
                    const double ubA = A.stats.h_core > 0.0
                                           ? A.stats.h_core
                                           : (A.crop && !A.crop->empty()
                                                  ? std::max(2, A.crop->rows)
                                                  : 0.0);
                    const double ubB = B.stats.h_core > 0.0
                                           ? B.stats.h_core
                                           : (B.crop && !B.crop->empty()
                                                  ? std::max(2, B.crop->rows)
                                                  : 0.0);
                    if (tjoin >= 0.0 && gap > tjoin * 0.5 * (ubA + ubB)) continue;
                }
                if (A.stats.h_core <= 0.0) {
                    A.stats = LStats{};
                    A.colors_loaded = false;
                    A.stats.h_core = hcore_for(A.crop);
                }
                if (B.stats.h_core <= 0.0) {
                    B.stats = LStats{};
                    B.colors_loaded = false;
                    B.stats.h_core = hcore_for(B.crop);
                }
                const double hcore = 0.5 * (A.stats.h_core + B.stats.h_core);
                if (gap > tjoin * hcore) continue;
                load_colors(A);
                load_colors(B);
                if (delta_e76(A.stats.fg, B.stats.fg) >= opts.rejoin_de_fg) continue;
                if (delta_e76(A.stats.bg, B.stats.bg) >= opts.rejoin_de_bg) continue;
                const double swmax = std::max(A.stats.sw, B.stats.sw);
                const double swmin = std::min(A.stats.sw, B.stats.sw);
                if (swmin > 0.0 && swmax / swmin >= opts.rejoin_sw) continue;
                if (has_rtl_cp(A.line.text) || has_rtl_cp(B.line.text)) continue;
                if (gap > 1.0 &&
                    vertical_divider_between(image, A.cx1, B.cx0,
                                             std::max(A.y0, B.y0), std::min(A.y1, B.y1)))
                    continue;
                if (gap < best_gap - 1e-9) { best_gap = gap; best = static_cast<int>(ib); }
            }
            if (best < 0) continue;
            const size_t ib = static_cast<size_t>(best);
            Item& A = items[ia];
            Item& B = items[ib];
            const double gap = B.cx0 - A.cx1;
            const double havg = 0.5 * (A.h + B.h);
            const bool add_space = (gap > opts.rejoin_space_frac * havg) &&
                                   add_space_between(A.line.text, B.line.text);
            // Merge words: without a separating space, join the boundary words.
            // A line without word boxes counts as one word.
            for (Item* it : {&A, &B})
                if (it->line.words.empty() && !it->line.text.empty() && !(A.line.words.empty() && B.line.words.empty())) {
                    Word w;
                    w.text = it->line.text;
                    w.confidence = it->line.confidence;
                    for (int j = 0; j < 4; ++j) w.points[j] = it->line.points[j];
                    it->line.words.push_back(w);
                }
            if (!A.line.words.empty() && !B.line.words.empty()) {
                if (!add_space) {
                    Word& wa = A.line.words.back();
                    const Word& wb = B.line.words.front();
                    const double la = std::max<size_t>(1, signs_of(wa.text));
                    const double lb = std::max<size_t>(1, signs_of(wb.text));
                    wa.text += wb.text;
                    wa.confidence = static_cast<float>(
                        (wa.confidence * la + wb.confidence * lb) / (la + lb));
                    // union of the two word quads
                    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
                    for (const Point& p : wa.points) {
                        x0 = std::min(x0, static_cast<double>(p.x));
                        y0 = std::min(y0, static_cast<double>(p.y));
                        x1 = std::max(x1, static_cast<double>(p.x));
                        y1 = std::max(y1, static_cast<double>(p.y));
                    }
                    for (const Point& p : wb.points) {
                        x0 = std::min(x0, static_cast<double>(p.x));
                        y0 = std::min(y0, static_cast<double>(p.y));
                        x1 = std::max(x1, static_cast<double>(p.x));
                        y1 = std::max(y1, static_cast<double>(p.y));
                    }
                    wa.points[0] = Point{static_cast<float>(x0), static_cast<float>(y0)};
                    wa.points[1] = Point{static_cast<float>(x1), static_cast<float>(y0)};
                    wa.points[2] = Point{static_cast<float>(x1), static_cast<float>(y1)};
                    wa.points[3] = Point{static_cast<float>(x0), static_cast<float>(y1)};
                    for (size_t k = 1; k < B.line.words.size(); ++k)
                        A.line.words.push_back(B.line.words[k]);
                } else {
                    for (const Word& w : B.line.words) A.line.words.push_back(w);
                }
            }
            for (const Char& c : B.line.chars) A.line.chars.push_back(c);
            const size_t la = std::max<size_t>(1, signs_of(A.line.text));
            const size_t lb = std::max<size_t>(1, signs_of(B.line.text));
            A.line.confidence = static_cast<float>(
                (A.line.confidence * la + B.line.confidence * lb) / (la + lb));
            A.line.det_confidence = std::max(A.line.det_confidence, B.line.det_confidence);
            if (add_space) A.line.text += " ";
            A.line.text += B.line.text;
            std::vector<const TextLine*> two{&A.line, &B.line};
            const auto slope = [](const TextLine& l) {
                return std::fabs(l.points[1].y - l.points[0].y) / std::max(1.f, std::fabs(l.points[1].x - l.points[0].x));
            };
            if (std::min(slope(A.line), slope(B.line)) > 0.03f) {  // tilted: from A's left end to B's right end
                A.line.points[1] = B.line.points[1];
                A.line.points[2] = B.line.points[2];
            } else {
                A.line.points = bbox_quad(two);
            }
            A.stats.h_core = 0.5 * (A.stats.h_core + B.stats.h_core);
            A.stats.sw = 0.5 * (A.stats.sw + B.stats.sw);
            update_geom(A);
            B.alive = false;
            if (debug) {
                std::fprintf(stderr, "rejoin gap=%.1f h=%.1f hcore=%.1f space=%d text=%s\n",
                             gap, havg, A.stats.h_core, add_space ? 1 : 0,
                             A.line.text.c_str());
            }
            any = true;
            break;
        }
        if (!any) break;
    }
    std::vector<TextLine> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i)
        if (items[i].alive) out.push_back(std::move(items[i].line));
    *lines = std::move(out);
}

}  // namespace quesel_ocr
