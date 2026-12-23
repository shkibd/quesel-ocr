#include "curved.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "cv_compat.h"

namespace quesel_ocr {

namespace {

using P2 = cv::Point2f;

double dist2d(const P2& a, const P2& b) {
    const double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
    const double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
    return std::sqrt(dx * dx + dy * dy);
}

P2 normalize(const P2& p) {
    const double l = std::sqrt(static_cast<double>(p.x) * p.x +
                               static_cast<double>(p.y) * p.y);
    if (l < 1e-9) return P2(0.f, 0.f);
    return P2(static_cast<float>(p.x / l), static_cast<float>(p.y / l));
}

double shoelace(const P2* p, int n) {
    double a = 0.0;
    for (int i = 0; i < n; ++i) {
        const P2& u = p[i];
        const P2& v = p[(i + 1) % n];
        a += static_cast<double>(u.x) * v.y - static_cast<double>(v.x) * u.y;
    }
    return a;
}

// Intersections of the polygon boundary with the vertical line s = const in
// the rotated (s, t) frame; returns the top and bottom t values.
bool polygon_s_span(const std::vector<P2>& st, double s, double* t_top, double* t_bot) {
    std::vector<double> ts;
    ts.reserve(4);
    const int n = static_cast<int>(st.size());
    for (int i = 0; i < n; ++i) {
        const P2& a = st[static_cast<size_t>(i)];
        const P2& b = st[static_cast<size_t>((i + 1) % n)];
        const double da = static_cast<double>(a.x) - s;
        const double db = static_cast<double>(b.x) - s;
        if (std::fabs(da) < 1e-9 && std::fabs(db) < 1e-9) {
            ts.push_back(a.y);
            ts.push_back(b.y);
            continue;
        }
        if (da * db > 0.0) continue;
        const double dx = static_cast<double>(b.x) - a.x;
        if (std::fabs(dx) < 1e-12) continue;
        const double f = (s - a.x) / dx;
        if (f < -1e-6 || f > 1.0 + 1e-6) continue;
        ts.push_back(a.y + f * (b.y - a.y));
    }
    if (ts.size() < 2) return false;
    double lo = ts[0], hi = ts[0];
    for (double v : ts) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    *t_top = lo;
    *t_bot = hi;
    return hi > lo;
}

double interp_linear(const std::vector<double>& x, const std::vector<double>& y, double xq) {
    if (x.empty()) return 0.0;
    if (xq <= x.front()) return y.front();
    if (xq >= x.back()) return y.back();
    auto it = std::upper_bound(x.begin(), x.end(), xq);
    const size_t i = static_cast<size_t>(it - x.begin());
    if (i == 0) return y.front();
    if (i >= x.size()) return y.back();
    const double x0 = x[i - 1], x1 = x[i];
    const double f = (x1 - x0) > 1e-12 ? (xq - x0) / (x1 - x0) : 0.0;
    return y[i - 1] + f * (y[i] - y[i - 1]);
}

// The middle of a curved line as a cubic t(s), and the height of the line across it.
struct SmoothLine {
    double s0 = 0.0, half = 1.0;  // s = s0 + half * x
    double a[4] = {0.0, 0.0, 0.0, 0.0};
    double height = 0.0;
    double at(double s) const {
        const double x = (s - s0) / half;
        return a[0] + x * (a[1] + x * (a[2] + x * a[3]));
    }
    double slope(double s) const {
        const double x = (s - s0) / half;
        return (a[1] + x * (2.0 * a[2] + x * 3.0 * a[3])) / half;
    }
};

// False when the line is not such a curve (a wave, two lines in one outline).
bool fit_smooth_line(const std::vector<double>& s, const std::vector<double>& top,
                     const std::vector<double>& bottom, SmoothLine* line) {
    const int n = static_cast<int>(s.size());
    if (n < 16 || s.back() - s.front() < 4.0) return false;
    line->s0 = 0.5 * (s.front() + s.back());
    line->half = 0.5 * (s.back() - s.front());
    cv::Mat A(4, 4, CV_64F, cv::Scalar(0.0)), b(4, 1, CV_64F, cv::Scalar(0.0)), x;
    for (int i = 0; i < n; ++i) {
        const size_t k = static_cast<size_t>(i);
        const double q = (s[k] - line->s0) / line->half, m = 0.5 * (top[k] + bottom[k]);
        const double p[4] = {1.0, q, q * q, q * q * q};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) A.at<double>(r, c) += p[r] * p[c];
            b.at<double>(r, 0) += p[r] * m;
        }
    }
    if (!cv::solve(A, b, x, cv::DECOMP_CHOLESKY)) return false;
    for (int r = 0; r < 4; ++r) line->a[r] = x.at<double>(r, 0);
    std::vector<double> h;
    double err = 0.0;
    for (size_t k = 0; k < s.size(); ++k) {
        const double d = line->slope(s[k]), e = 0.5 * (top[k] + bottom[k]) - line->at(s[k]);
        if (std::fabs(d) > 1.2) return false;
        err += e * e;
        h.push_back((bottom[k] - top[k]) / std::sqrt(1.0 + d * d));
    }
    std::nth_element(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(h.size() / 2), h.end());
    line->height = h[h.size() / 2];
    return line->height > 2.0 && std::sqrt(err / n) < 0.15 * line->height;
}

bool matrix_to_array(const cv::Mat& m, std::array<double, 9>* out) {
    if (m.rows != 3 || m.cols != 3) return false;
    cv::Mat d;
    m.convertTo(d, CV_64F);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double v = d.at<double>(r, c);
            if (!std::isfinite(v)) return false;
            (*out)[static_cast<size_t>(r * 3 + c)] = v;
        }
    }
    return true;
}

}  // namespace

Point CurvedStrip::map(double x, double y) const {
    Point p;
    if (!active || segs.empty()) {
        p.x = static_cast<float>(x);
        p.y = static_cast<float>(y);
        return p;
    }
    double ox = x, oy = y;
    if (rotated) {
        // Rotated crop (x', y') -> pre-rotation strip (x, y) for a 90 deg CCW
        // rotation: old x = strip_w - y', old y = x'.
        ox = static_cast<double>(strip_w) - y;
        oy = x;
    }
    ox = std::max(0.0, std::min(ox, static_cast<double>(strip_w)));
    oy = std::max(0.0, std::min(oy, static_cast<double>(strip_h)));
    const Segment* s = &segs.back();
    for (size_t i = 0; i < segs.size(); ++i) {
        if (ox < segs[i].x0 + segs[i].w || i + 1 == segs.size()) {
            s = &segs[i];
            break;
        }
    }
    double lx = ox - s->x0;
    lx = std::max(0.0, std::min(lx, static_cast<double>(s->w)));
    const double ly = oy;
    const std::array<double, 9>& m = s->m;
    double w = m[6] * lx + m[7] * ly + m[8];
    if (std::fabs(w) < 1e-12) w = 1e-12;
    p.x = static_cast<float>((m[0] * lx + m[1] * ly + m[2]) / w);
    p.y = static_cast<float>((m[3] * lx + m[4] * ly + m[5]) / w);
    return p;
}

bool make_curved_strip(const cv::Mat& img, const std::vector<cv::Point2f>& poly,
                       const std::array<cv::Point2f, 4>& quad, double margin, double min_bend,
                       cv::Mat* crop, CurvedStrip* map) {
    if (!crop || !map || img.empty() || poly.size() < 4) return false;
    std::vector<P2> pts;
    pts.reserve(poly.size());
    for (const cv::Point2f& p : poly) {
        if (pts.empty() || dist2d(pts.back(), p) > 1e-3) pts.push_back(p);
    }
    if (pts.size() > 1 && dist2d(pts.front(), pts.back()) < 1e-3) pts.pop_back();
    if (pts.size() < 4) return false;

    if (margin > 0.0) {
        P2 c(0.f, 0.f);
        for (const P2& p : pts) {
            c.x += p.x;
            c.y += p.y;
        }
        c.x /= static_cast<float>(pts.size());
        c.y /= static_cast<float>(pts.size());
        const double f = 1.0 + margin;
        for (P2& p : pts) {
            p.x = c.x + static_cast<float>((p.x - c.x) * f);
            p.y = c.y + static_cast<float>((p.y - c.y) * f);
        }
    }

    // Crop dimensions and reading direction exactly as crop_box uses them.
    const double wf = std::max(dist2d(quad[0], quad[1]), dist2d(quad[2], quad[3]));
    const double hf = std::max(dist2d(quad[0], quad[3]), dist2d(quad[1], quad[2]));
    const int wi = std::max(static_cast<int>(wf), 1);
    const int hi = std::max(static_cast<int>(hf), 1);
    const bool tall = static_cast<double>(hi) / static_cast<double>(wi) >= 1.5;

    const P2 origin = quad[0];
    P2 u, v;
    if (!tall) {
        u = normalize(quad[1] - quad[0]);  // reading direction (left -> right)
        v = normalize(quad[3] - quad[0]);  // top -> bottom
    } else {
        u = normalize(quad[3] - quad[0]);  // vertical line: reading top -> bottom
        v = normalize(quad[0] - quad[1]);  // rotated top (right side) -> bottom (left)
    }
    if (std::fabs(u.x) + std::fabs(u.y) < 0.5 || std::fabs(v.x) + std::fabs(v.y) < 0.5)
        return false;

    // Express the polygon in the rotated (s, t) frame (arc lengths are invariant).
    const int n = static_cast<int>(pts.size());
    std::vector<P2> st(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double px = static_cast<double>(pts[static_cast<size_t>(i)].x) - origin.x;
        const double py = static_cast<double>(pts[static_cast<size_t>(i)].y) - origin.y;
        st[static_cast<size_t>(i)] =
            P2(static_cast<float>(px * u.x + py * u.y),
               static_cast<float>(px * v.x + py * v.y));
    }

    double s_min = st[0].x, s_max = st[0].x;
    for (int i = 1; i < n; ++i) {
        s_min = std::min(s_min, static_cast<double>(st[static_cast<size_t>(i)].x));
        s_max = std::max(s_max, static_cast<double>(st[static_cast<size_t>(i)].x));
    }
    const double span = s_max - s_min;
    if (!(span > 2.0)) return false;

    // Vertical scan-lines in the chord frame give the top and bottom boundary
    // envelopes top(s), bot(s); the strip height H already includes both the
    // unclip margin around the ink and the arc's sagitta.
    const int kProfile = 128;
    std::vector<double> ss, tops, bots, thick;
    ss.reserve(static_cast<size_t>(kProfile));
    tops.reserve(static_cast<size_t>(kProfile));
    bots.reserve(static_cast<size_t>(kProfile));
    thick.reserve(static_cast<size_t>(kProfile));
    for (int k = 0; k < kProfile; ++k) {
        const double s = s_min + span * (static_cast<double>(k) + 0.5) /
                                     static_cast<double>(kProfile);
        double tt = 0.0, tb = 0.0;
        if (!polygon_s_span(st, s, &tt, &tb)) continue;
        ss.push_back(s);
        tops.push_back(tt);
        bots.push_back(tb);
        thick.push_back(tb - tt);
    }
    if (ss.size() < 8) return false;
    std::vector<double> tsorted = thick;
    std::sort(tsorted.begin(), tsorted.end());
    const double med_thick = tsorted[tsorted.size() / 2];
    if (!(med_thick > 0.5)) return false;

    // Trim the tapered end wedges (where the polygon narrows below 40 % of the
    // line thickness); keep at least 1 % of the chord length at each end.
    const double min_trim = 0.01 * span;
    const double max_trim = 0.25 * span;
    double s0 = s_min + min_trim;
    double s1 = s_max - min_trim;
    const double th = 0.4 * med_thick;
    for (size_t i = 0; i < ss.size(); ++i) {
        if (thick[i] >= th) {
            s0 = std::max(s_min + min_trim, std::min(s_min + max_trim, ss[i]));
            break;
        }
    }
    for (size_t i = ss.size(); i-- > 0;) {
        if (thick[i] >= th) {
            s1 = std::min(s_max - min_trim, std::max(s_max - max_trim, ss[i]));
            break;
        }
    }
    if (!(s1 > s0 + 2.0)) return false;

    // Sample the boundary envelopes over the trimmed interval.
    const int kSamples = 128;
    std::vector<double> sv, tv, bv;
    sv.reserve(static_cast<size_t>(kSamples));
    tv.reserve(static_cast<size_t>(kSamples));
    bv.reserve(static_cast<size_t>(kSamples));
    for (int k = 0; k < kSamples; ++k) {
        const double s = s0 + (s1 - s0) * static_cast<double>(k) /
                                  static_cast<double>(kSamples - 1);
        double tt = 0.0, tb = 0.0;
        if (!polygon_s_span(st, s, &tt, &tb)) continue;
        sv.push_back(s);
        tv.push_back(tt);
        bv.push_back(tb);
    }
    if (sv.size() < 2) return false;

    // Parameterize the strip by arc length along the centreline (midpoint
    // between the boundaries), then place N pairs of matching top/bottom
    // points uniformly along it (N = 8..16 depending on line length).
    std::vector<double> cum(sv.size(), 0.0);
    for (size_t i = 1; i < sv.size(); ++i) {
        const double mid0 = 0.5 * (tv[i - 1] + bv[i - 1]);
        const double mid1 = 0.5 * (tv[i] + bv[i]);
        const double ds = sv[i] - sv[i - 1];
        const double dt = mid1 - mid0;
        cum[i] = cum[i - 1] + std::hypot(ds, dt);
    }
    const double total_len = cum.back();
    if (!(total_len > 2.0)) return false;
    // Provisional strip height for choosing N: mean local boundary height.
    double mean_h_est = 0.0;
    for (size_t i = 0; i < bv.size(); ++i) mean_h_est += bv[i] - tv[i];
    mean_h_est /= static_cast<double>(bv.size());
    if (!(mean_h_est > 0.5)) return false;
    int H = std::max(2, static_cast<int>(std::lround(mean_h_est)));
    const double denom = std::max(40.0, 0.5 * static_cast<double>(H));
    int N = static_cast<int>(std::lround(total_len / denom));
    N = std::max(8, std::min(16, N));

    std::vector<P2> top_st, bot_st;
    // One smooth curve through the middle of the line: the columns of the strip stand upright on
    // it, so letters do not lean, and the ends of the line are kept.
    SmoothLine curve;
    const bool fits = fit_smooth_line(sv, tv, bv, &curve);
    if (min_bend > 0.0) {
        const double c0 = curve.at(sv.front()), c1 = curve.at(sv.back());
        double bend = 0.0;
        for (double s : sv)
            bend = std::max(bend, std::fabs(curve.at(s) - c0 - (c1 - c0) * (s - sv.front()) / (sv.back() - sv.front())));
        if (!fits || bend < min_bend * curve.height) return false;
    }
    if (fits) {
        N = std::max(8, std::min(48, static_cast<int>(std::lround(total_len / curve.height))));
        const int fine = 256;
        std::vector<double> fs(static_cast<size_t>(fine)), fc(static_cast<size_t>(fine), 0.0);
        for (int k = 0; k < fine; ++k) {
            const size_t i = static_cast<size_t>(k);
            fs[i] = s_min + span * static_cast<double>(k) / static_cast<double>(fine - 1);
            if (k > 0) fc[i] = fc[i - 1] + std::hypot(fs[i] - fs[i - 1], curve.at(fs[i]) - curve.at(fs[i - 1]));
        }
        for (int k = 0; k < N; ++k) {
            const double sk = interp_linear(fc, fs, fc.back() * static_cast<double>(k) / static_cast<double>(N - 1));
            const double d = curve.slope(sk), c = curve.at(sk), l = std::sqrt(1.0 + d * d);
            const double nx = -d / l * 0.5 * curve.height, ny = 0.5 * curve.height / l;
            top_st.emplace_back(static_cast<float>(sk - nx), static_cast<float>(c - ny));
            bot_st.emplace_back(static_cast<float>(sk + nx), static_cast<float>(c + ny));
        }
    }
    const bool smooth = !top_st.empty();
    if (!smooth) {
        top_st.resize(static_cast<size_t>(N));
        bot_st.resize(static_cast<size_t>(N));
    }
    for (int k = 0; !smooth && k < N; ++k) {
        const double target = total_len * static_cast<double>(k) / static_cast<double>(N - 1);
        double s_at;
        if (target <= 0.0) s_at = sv.front();
        else if (target >= total_len) s_at = sv.back();
        else {
            auto it = std::lower_bound(cum.begin(), cum.end(), target);
            const size_t i = static_cast<size_t>(it - cum.begin());
            if (i == 0) s_at = sv.front();
            else {
                const double c0 = cum[i - 1], c1 = cum[i];
                const double f = (c1 - c0) > 1e-12 ? (target - c0) / (c1 - c0) : 0.0;
                s_at = sv[i - 1] + f * (sv[i] - sv[i - 1]);
            }
        }
        const double t_at = interp_linear(sv, tv, s_at);
        const double b_at = interp_linear(sv, bv, s_at);
        top_st[static_cast<size_t>(k)] = P2(static_cast<float>(s_at), static_cast<float>(t_at));
        bot_st[static_cast<size_t>(k)] = P2(static_cast<float>(s_at), static_cast<float>(b_at));
    }
    // Strip height: mean local height of the polygon, i.e. the mean distance
    // between matched top/bottom boundary points (not the quad crop height,
    // which includes the arc sagitta and stretches slanted caps).
    double mean_local_h = 0.0;
    for (int k = 0; k < N; ++k)
        mean_local_h += dist2d(top_st[static_cast<size_t>(k)], bot_st[static_cast<size_t>(k)]);
    mean_local_h /= static_cast<double>(N);
    if (!(mean_local_h > 0.5)) return false;
    H = std::max(2, static_cast<int>(std::lround(mean_local_h)));

    auto to_image = [&](const P2& q) {
        return P2(static_cast<float>(origin.x + q.x * u.x + q.y * v.x),
                  static_cast<float>(origin.y + q.x * u.y + q.y * v.y));
    };

    struct BuiltSeg {
        P2 img[4];  // top-left, top-right, bottom-right, bottom-left
        int w = 1;
        std::array<double, 9> m{};
    };
    std::vector<BuiltSeg> segs;
    segs.reserve(static_cast<size_t>(N - 1));
    int total_w = 0;
    for (int k = 0; k + 1 < N; ++k) {
        BuiltSeg seg;
        seg.img[0] = to_image(top_st[static_cast<size_t>(k)]);
        seg.img[1] = to_image(top_st[static_cast<size_t>(k + 1)]);
        seg.img[2] = to_image(bot_st[static_cast<size_t>(k + 1)]);
        seg.img[3] = to_image(bot_st[static_cast<size_t>(k)]);
        const double lt = dist2d(seg.img[0], seg.img[1]);
        const double lb = dist2d(seg.img[3], seg.img[2]);
        const double maxlen = std::max(lt, lb);
        if (!(maxlen > 0.5)) return false;
        seg.w = std::max(1, static_cast<int>(std::lround(maxlen)));
        // Reject folded/degenerate segment quads.
        const double area = std::fabs(shoelace(seg.img, 4));
        if (!(area > 0.25) || !std::isfinite(area)) return false;
        if (dist2d(seg.img[0], seg.img[3]) < 0.25 || dist2d(seg.img[1], seg.img[2]) < 0.25)
            return false;

        const P2 local[4] = {P2(0.f, 0.f), P2(static_cast<float>(seg.w), 0.f),
                             P2(static_cast<float>(seg.w), static_cast<float>(H)),
                             P2(0.f, static_cast<float>(H))};
        cv::Mat m_local_to_img = cv::getPerspectiveTransform(local, seg.img);
        if (!matrix_to_array(m_local_to_img, &seg.m)) return false;
        segs.push_back(seg);
        total_w += seg.w;
    }
    if (segs.empty() || total_w < 2) return false;

    cv::Mat strip(H, total_w, CV_8UC3);
    int x_off = 0;
    for (const BuiltSeg& seg : segs) {
        const P2 local[4] = {P2(0.f, 0.f), P2(static_cast<float>(seg.w), 0.f),
                             P2(static_cast<float>(seg.w), static_cast<float>(H)),
                             P2(0.f, static_cast<float>(H))};
        cv::Mat m_img_to_local = cv::getPerspectiveTransform(seg.img, local);
        cv::Mat tmp;
        cv::warpPerspective(img, tmp, m_img_to_local, cv::Size(seg.w, H),
                            cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        tmp.copyTo(strip(cv::Rect(x_off, 0, seg.w, H)));
        x_off += seg.w;
    }

    CurvedStrip out;
    out.active = true;
    out.strip_w = total_w;
    out.strip_h = H;
    out.segs.reserve(segs.size());
    int off = 0;
    for (const BuiltSeg& seg : segs) {
        CurvedStrip::Segment seg_out;
        seg_out.x0 = static_cast<double>(off);
        seg_out.w = seg.w;
        seg_out.m = seg.m;
        out.segs.push_back(seg_out);
        off += seg.w;
    }
    if (static_cast<double>(H) / static_cast<double>(total_w) >= 1.5) {
        cv::rotate(strip, strip, cv::ROTATE_90_COUNTERCLOCKWISE);
        out.rotated = true;
    }
    out.crop_w = strip.cols;
    out.crop_h = strip.rows;
    *crop = strip;
    *map = out;
    return true;
}

}  // namespace quesel_ocr
