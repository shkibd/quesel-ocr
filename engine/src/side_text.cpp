#include "side_text.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "cv_compat.h"
#include "util.h"

namespace quesel_ocr {

bool upright_box(const std::vector<cv::Point2f>& outline, double distance, std::array<cv::Point2f, 4>* box) {
    if (outline.size() < 3) return false;
    std::vector<cv::Point2f> hull;
    cv::convexHull(outline, hull);
    if (hull.size() < 3) return false;
    float x0 = hull[0].x, x1 = hull[0].x;
    for (const cv::Point2f& p : hull) {
        x0 = std::min(x0, p.x);
        x1 = std::max(x1, p.x);
    }
    if (x1 - x0 < 2.f) return false;
    // The upper and the lower edge of the hull at its middle: of all lines that do not cut the
    // hull, these leave the least area.
    const float xm = 0.5f * (x0 + x1);
    double y[2] = {0, 0}, s[2] = {0, 0};
    bool got[2] = {false, false};
    for (size_t i = 0; i < hull.size(); ++i) {
        cv::Point2f a = hull[i], b = hull[(i + 1) % hull.size()];
        if (a.x > b.x) std::swap(a, b);
        if (!(a.x <= xm && b.x >= xm) || b.x - a.x < 1e-3f) continue;
        const double sl = (b.y - a.y) / static_cast<double>(b.x - a.x);
        const double ym = a.y + sl * (xm - a.x);
        if (!got[0] || ym < y[0]) { y[0] = ym; s[0] = sl; got[0] = true; }
        if (!got[1] || ym > y[1]) { y[1] = ym; s[1] = sl; got[1] = true; }
    }
    if (!got[0] || y[1] - y[0] < 1.0) return false;
    if (std::fabs(0.5 * (s[0] + s[1])) > 1.19) return false;
    const double l = x0 - distance, r = x1 + distance;
    const double up = distance * std::sqrt(1.0 + s[0] * s[0]), down = distance * std::sqrt(1.0 + s[1] * s[1]);
    const auto top = [&](double x) { return y[0] + s[0] * (x - xm) - up; };
    const auto low = [&](double x) { return y[1] + s[1] * (x - xm) + down; };
    const double hl = low(l) - top(l), hr = low(r) - top(r);
    if (hl < 2.0 || hr < 2.0 || std::max(hl, hr) > 4.0 * std::min(hl, hr)) return false;
    const auto pt = [](double x, double yy) { return cv::Point2f(static_cast<float>(x), static_cast<float>(yy)); };
    *box = {pt(l, top(l)), pt(r, top(r)), pt(r, low(r)), pt(l, low(l))};
    return true;
}

cv::Mat side_crop(const cv::Mat& img, const std::array<cv::Point2f, 4>& b, double stretch,
                  std::array<double, 9>* crop_to_image) {
    const auto dist = [&](int p, int q) { return std::hypot(b[p].x - b[q].x, b[p].y - b[q].y); };
    double h = std::max(dist(0, 3), dist(1, 2));
    double w = 0.5 * (dist(0, 1) + dist(3, 2)) * stretch;
    // The readers take 48 rows: no need for more than twice that.
    const double f = std::min(1.0, 96.0 / std::max(h, 1.0));
    const int cw = std::max(2, static_cast<int>(std::lround(w * f))), ch = std::max(2, static_cast<int>(std::lround(h * f)));
    const cv::Point2f src[4] = {b[0], b[1], b[2], b[3]};
    const float fw = static_cast<float>(cw), fh = static_cast<float>(ch);
    const cv::Point2f dst[4] = {{0.f, 0.f}, {fw, 0.f}, {fw, fh}, {0.f, fh}};
    const cv::Mat m = cv::getPerspectiveTransform(src, dst);
    cv::Mat from = img, crop;
    cv::Mat m2 = m;
    // Shrinking a large word: average first, so that no thin stroke falls between the samples.
    if (f < 0.5) {
        float x0 = b[0].x, y0 = b[0].y, x1 = x0, y1 = y0;
        for (const cv::Point2f& p : b) {
            x0 = std::min(x0, p.x); x1 = std::max(x1, p.x);
            y0 = std::min(y0, p.y); y1 = std::max(y1, p.y);
        }
        cv::Rect r(static_cast<int>(x0) - 2, static_cast<int>(y0) - 2, static_cast<int>(x1 - x0) + 5, static_cast<int>(y1 - y0) + 5);
        r &= cv::Rect(0, 0, img.cols, img.rows);
        const int k = static_cast<int>(1.0 / f);
        if (r.width >= 4 * k && r.height >= 4 * k) {
            resize_u8(img(r), from, cv::Size(r.width / k, r.height / k), cv::INTER_AREA);
            const double kx = static_cast<double>(r.width) / from.cols, ky = static_cast<double>(r.height) / from.rows;
            cv::Point2f s2[4];
            for (int i = 0; i < 4; ++i)
                s2[i] = cv::Point2f(static_cast<float>((b[i].x - r.x) / kx), static_cast<float>((b[i].y - r.y) / ky));
            m2 = cv::getPerspectiveTransform(s2, dst);
        }
    }
    cv::warpPerspective(from, crop, m2, cv::Size(cw, ch), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    if (crop_to_image) {
        cv::Mat m64;
        m.convertTo(m64, CV_64F);
        const cv::Mat inv = m64.inv();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) (*crop_to_image)[static_cast<size_t>(3 * r + c)] = inv.at<double>(r, c);
    }
    return crop;
}

MirrorLine mirror_line(const cv::Mat& bgr, const std::array<cv::Point2f, 4>& b, double from, double to) {
    MirrorLine best;
    const double x0 = std::max(0.f, b[0].x), x1 = std::min(static_cast<float>(bgr.cols - 1), b[1].x);
    const double xm = 0.5 * (b[0].x + b[1].x);
    const double st = (b[1].y - b[0].y) / std::max(1.f, b[1].x - b[0].x);
    const double sb = (b[2].y - b[3].y) / std::max(1.f, b[2].x - b[3].x);
    const double top = 0.5 * (b[0].y + b[1].y), h = 0.5 * (b[2].y + b[3].y) - top;
    if (x1 - x0 < 16.0 || h < 12.0) return best;
    // The part of the picture that can hold the word and its image, 40 rows per box height.
    const double ytop = std::min(b[0].y, b[1].y), ylow = std::max(b[2].y, b[3].y) + (to > 0.75 ? 1.1 * h : 0.0);
    cv::Rect r(static_cast<int>(x0), static_cast<int>(ytop), static_cast<int>(x1 - x0), static_cast<int>(ylow - ytop));
    r &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (r.width < 16 || r.height < 12) return best;
    constexpr int R = 40;
    const double ky = R / h, kx = std::min(ky, 100.0 / r.width);
    const int W = std::max(8, static_cast<int>(r.width * kx)), H = std::max(8, static_cast<int>(r.height * ky));
    cv::Mat small, gray;
    resize_u8(bgr(r), small, cv::Size(W, H), cv::INTER_AREA);
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
    // Upright edges: turning a word over keeps them and their direction.
    cv::Mat g(W, H, CV_32F, cv::Scalar(0));  // one row per column of the picture
    for (int y = 0; y < H; ++y) {
        const uchar* p = gray.ptr<uchar>(y);
        for (int x = 1; x + 1 < W; ++x) g.at<float>(x, y) = static_cast<float>(p[x + 1]) - static_cast<float>(p[x - 1]);
    }
    std::vector<double> slopes;
    for (int k = -4; k <= 4; ++k) slopes.push_back(0.5 * (st + sb) + 0.03 * k);
    if (to > 0.75)
        for (int k = -2; k <= 4; ++k) slopes.push_back(sb + 0.03 * k * (sb < 0 ? -1 : 1));
    const int top_s = static_cast<int>((top - r.y) * ky);
    // All edges between the upper edge of the box and the end of the part looked at.
    double all = 1e-6;
    for (int x = 1; x + 1 < W; ++x) {
        const double px = r.x + x / kx;
        const double t0 = b[0].y + st * (px - b[0].x), t1 = b[3].y + sb * (px - b[3].x) + (to > 0.75 ? 1.1 * h : 0.0);
        const int y0 = std::max(0, static_cast<int>((t0 - r.y) * ky)), y1 = std::min(H, static_cast<int>((t1 - r.y) * ky));
        const float* q = g.ptr<float>(x);
        for (int y = y0; y < y1; ++y) all += static_cast<double>(q[y]) * q[y];
    }
    std::vector<float> cc(static_cast<size_t>(H)), n1(cc.size()), n2(cc.size());
    for (const double sl : slopes) {
        const double a = sl * ky / kx;                              // slope in the small picture
        const double shift0 = (xm - r.x) * kx;
        for (int c = static_cast<int>(top_s + R * from); c <= static_cast<int>(top_s + R * to); ++c) {
            const int D = std::min({c - top_s, H - 1 - c, R + 5});
            if (D < 11) continue;
            std::fill(cc.begin(), cc.begin() + D, 0.f);
            std::fill(n1.begin(), n1.begin() + D, 0.f);
            std::fill(n2.begin(), n2.begin() + D, 0.f);
            for (int x = 1; x + 1 < W; ++x) {
                const int m = static_cast<int>(std::lround(c + a * (x - shift0)));
                const int d1 = std::min({D, m + 1, H - m});
                const float* q = g.ptr<float>(x);
                for (int d = 2; d < d1; ++d) {
                    const float u = q[m - d], v = q[m + d];
                    cc[static_cast<size_t>(d)] += u * v;
                    n1[static_cast<size_t>(d)] += u * u;
                    n2[static_cast<size_t>(d)] += v * v;
                }
            }
            double num = 0.0, den = 1e-6, in = 0.0;
            for (int d = 2; d < D; ++d) {
                num += cc[static_cast<size_t>(d)];
                const double u = n1[static_cast<size_t>(d)], v = n2[static_cast<size_t>(d)];
                den += std::max(std::sqrt(u * v), 0.1 * u);  // an image may be faint, not missing
                in += u + v;
            }
            // Upright strokes are their own mirror image: what the two halves leave out counts against them.
            const double s = num / den * std::min(1.0, 1.05 * in / all);
            if (s > best.score) {
                best.score = s;
                best.slope = sl;
                best.y0 = r.y + c / ky - sl * xm;
            }
        }
    }
    return best;
}

}  // namespace quesel_ocr
