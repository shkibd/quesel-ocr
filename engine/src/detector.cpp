#include "detector.h"
#include "side_text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

#ifdef QUESEL_OCR_MNN
#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>
#include <MNN/Tensor.hpp>
#endif

#include "cv_compat.h"

#include "config.h"
#include "net_options.h"
#include "util.h"

namespace quesel_ocr {

namespace {

// PaddleOCR DetResizeForTest, including the round-to-32 step.
bool det_resize_shape(int h, int w, int limit_side_len, const std::string& limit_type,
                      int* out_h, int* out_w, std::string* err) {
    double ratio = 1.0;
    if (limit_type == "max") {
        if (std::max(h, w) > limit_side_len)
            ratio = static_cast<double>(limit_side_len) / std::max(h, w);
    } else if (limit_type == "min") {
        if (std::min(h, w) < limit_side_len)
            ratio = static_cast<double>(limit_side_len) / std::min(h, w);
    } else {
        if (err) *err = "bad limit_type '" + limit_type + "' (expected min|max)";
        return false;
    }
    int resize_h = static_cast<int>(h * ratio);
    int resize_w = static_cast<int>(w * ratio);
    // Python: int(round(resize_h / 32) * 32); round() is half-to-even.
    resize_h = std::max(static_cast<int>(std::nearbyint(resize_h / 32.0)) * 32, 32);
    resize_w = std::max(static_cast<int>(std::nearbyint(resize_w / 32.0)) * 32, 32);
    *out_h = resize_h;
    *out_w = resize_w;
    return true;
}

// Adaptive detector input policy: long-side cap for screenshot-like images,
// short-side upscale for small photos, optional larger cap for large photos,
// and a total pixel budget.
bool det_resize_shape_policy(int h, int w, const DetSettings& set, int* out_h, int* out_w,
                             bool allow_min_short = true, bool page = true) {
    const int mx = std::max(h, w);
    const int mn = std::min(h, w);
    const double aspect = mn > 0 ? static_cast<double>(mx) / static_cast<double>(mn) : 1.0;
    const bool screenshot_like = 
        aspect >= (page && mx <= set.small_max_long ? std::max(set.max_aspect, set.small_max_aspect) : set.max_aspect);
    double ratio = 1.0;
    if (!screenshot_like && set.short_side > 0 && mx <= set.small_max_long &&
        mn < set.short_side) {
        ratio = static_cast<double>(set.short_side) / static_cast<double>(mn);
    } else {
        int cap = set.long_cap;
        if (!screenshot_like && set.photo_long_cap > 0) cap = set.photo_long_cap;
        if (mx > cap) ratio = static_cast<double>(cap) / static_cast<double>(mx);
        if (allow_min_short && screenshot_like && (h > w || (set.screen_landscape && mn >= set.screen_min_short)) &&
            aspect >= set.screen_min_aspect &&
            set.screen_min_short > 0 && mn > 0 &&
            static_cast<double>(mn) * ratio < set.screen_min_short) {
            ratio = std::min(1.0, static_cast<double>(set.screen_min_short) / static_cast<double>(mn));
        }
    }
    double rw = static_cast<double>(w) * ratio;
    double rh = static_cast<double>(h) * ratio;
    if (set.pixel_budget > 0) {
        const double px = rw * rh;
        if (px > static_cast<double>(set.pixel_budget)) {
            const double f = std::sqrt(static_cast<double>(set.pixel_budget) / px);
            rw *= f;
            rh *= f;
        }
    }
    *out_h = std::max(static_cast<int>(std::nearbyint(rh / 32.0)) * 32, 32);
    *out_w = std::max(static_cast<int>(std::nearbyint(rw / 32.0)) * 32, 32);
    return true;
}

void order_min_area_box(const std::vector<cv::Point2f>& pts_in, cv::Point2f out[4],
                        float* sside) {
    // PaddleOCR get_mini_boxes: min-area rect reordered to tl, tr, br, bl.
    cv::RotatedRect rect = cv::minAreaRect(pts_in);
    cv::Point2f bp[4];
    rect.points(bp);  // same vertex order as cv2.boxPoints
    std::array<cv::Point2f, 4> p{bp[0], bp[1], bp[2], bp[3]};
    // Python sorted() is stable; std::stable_sort keeps the same tie order.
    std::stable_sort(p.begin(), p.end(),
                     [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });

    int i1, i4, i2, i3;
    if (p[1].y > p[0].y) {
        i1 = 0;
        i4 = 1;
    } else {
        i1 = 1;
        i4 = 0;
    }
    if (p[3].y > p[2].y) {
        i2 = 2;
        i3 = 3;
    } else {
        i2 = 3;
        i3 = 2;
    }
    out[0] = p[i1];
    out[1] = p[i2];
    out[2] = p[i3];
    out[3] = p[i4];
    *sside = std::min(rect.size.width, rect.size.height);
}

// Mean probability inside a contour of any shape.
float polygon_score(const float* bitmap, int w, int h, const std::vector<cv::Point>& poly) {
    const cv::Rect r = cv::boundingRect(poly) & cv::Rect(0, 0, w, h);
    if (r.empty()) return 0.f;
    cv::Mat mask = cv::Mat::zeros(r.height, r.width, CV_8UC1);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(1), 8, 0, cv::Point(-r.x, -r.y));
    double sum = 0.0, count = 0.0;
    for (int y = 0; y < r.height; ++y) {
        const uchar* mrow = mask.ptr<uchar>(y);
        const float* prow = bitmap + static_cast<size_t>(r.y + y) * static_cast<size_t>(w) + r.x;
        for (int x = 0; x < r.width; ++x)
            if (mrow[x]) sum += prow[x], count += 1.0;
    }
    return count > 0.0 ? static_cast<float>(sum / count) : 0.f;
}

// Mean probability inside the box (PaddleOCR box_score_fast).
float box_score_fast(const float* bitmap, int w, int h, const cv::Point2f box[4]) {
    float min_x = box[0].x, max_x = box[0].x, min_y = box[0].y, max_y = box[0].y;
    for (int i = 1; i < 4; ++i) {
        min_x = std::min(min_x, box[i].x);
        max_x = std::max(max_x, box[i].x);
        min_y = std::min(min_y, box[i].y);
        max_y = std::max(max_y, box[i].y);
    }
    // np.clip(np.floor(min), 0, size-1), then int().
    int xmin = static_cast<int>(std::floor(min_x));
    int xmax = static_cast<int>(std::ceil(max_x));
    int ymin = static_cast<int>(std::floor(min_y));
    int ymax = static_cast<int>(std::ceil(max_y));
    xmin = std::max(0, std::min(xmin, w - 1));
    xmax = std::max(0, std::min(xmax, w - 1));
    ymin = std::max(0, std::min(ymin, h - 1));
    ymax = std::max(0, std::min(ymax, h - 1));

    cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8UC1);
    std::vector<cv::Point> poly(4);
    for (int i = 0; i < 4; ++i) {
        // b[:, 0] -= xmin in float32, then .astype(np.int32) truncates.
        poly[i].x = static_cast<int>(box[i].x - static_cast<float>(xmin));
        poly[i].y = static_cast<int>(box[i].y - static_cast<float>(ymin));
    }
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(1));

    double sum = 0.0;
    double count = 0.0;
    for (int y = 0; y <= ymax - ymin; ++y) {
        const uchar* mrow = mask.ptr<uchar>(y);
        const float* prow = bitmap + static_cast<size_t>(ymin + y) * w + xmin;
        for (int x = 0; x <= xmax - xmin; ++x) {
            if (mrow[x]) {
                sum += prow[x];
                count += 1.0;
            }
        }
    }
    if (count == 0.0) return 0.f;
    return static_cast<float>(sum / count);
}

void poly_area_perimeter(const cv::Point2f box[4], double* area, double* perim) {
    double a = 0.0;
    double p = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        const double x0 = box[i].x, y0 = box[i].y;
        const double x1 = box[j].x, y1 = box[j].y;
        a += x0 * y1 - x1 * y0;
        p += std::hypot(x1 - x0, y1 - y0);
    }
    *area = std::fabs(a) / 2.0;
    *perim = p;
}

// Expand a rectangular quad by `distance` on every side (analytic unclip).
void unclip_rect(const cv::Point2f box[4], double distance, cv::Point2f out[4]) {
    cv::Point2f center(0.f, 0.f);
    for (int i = 0; i < 4; ++i) {
        center.x += box[i].x * 0.25f;
        center.y += box[i].y * 0.25f;
    }
    const cv::Point2f u(box[1].x - box[0].x, box[1].y - box[0].y);
    const cv::Point2f v(box[3].x - box[0].x, box[3].y - box[0].y);
    // np.linalg.norm on float32 data is float32.
    const float wu = std::sqrt(u.x * u.x + u.y * u.y);
    const float wv = std::sqrt(v.x * v.x + v.y * v.y);
    if (wu < 1e-6f || wv < 1e-6f) {
        for (int i = 0; i < 4; ++i) out[i] = box[i];
        return;
    }
    const float eux = u.x / wu;
    const float euy = u.y / wu;
    const float evx = v.x / wv;
    const float evy = v.y / wv;
    // Reference: hu/hv are Python floats (double), eu is float32; numpy
    // multiplies float32(eu) by float32(hu). Do the same.
    const float hu = static_cast<float>(static_cast<double>(wu) / 2.0 + distance);
    const float hv = static_cast<float>(static_cast<double>(wv) / 2.0 + distance);
    out[0] = cv::Point2f(center.x - eux * hu - evx * hv, center.y - euy * hu - evy * hv);
    out[1] = cv::Point2f(center.x + eux * hu - evx * hv, center.y + euy * hu - evy * hv);
    out[2] = cv::Point2f(center.x + eux * hu + evx * hv, center.y + euy * hu + evy * hv);
    out[3] = cv::Point2f(center.x - eux * hu + evx * hv, center.y - euy * hu + evy * hv);
}

// Asymmetric unclip: keep the full expansion on the short axis and taper the
// expansion along the long axis down to ratio_x for aspect >= ar_full.  The
// taper runs linearly from the normal ratio at aspect 1.5.
void unclip_rect_asym(const cv::Point2f box[4], double distance, double ratio,
                      double ratio_x, double ar_full, cv::Point2f out[4]) {
    cv::Point2f center(0.f, 0.f);
    for (int i = 0; i < 4; ++i) {
        center.x += box[i].x * 0.25f;
        center.y += box[i].y * 0.25f;
    }
    const cv::Point2f u(box[1].x - box[0].x, box[1].y - box[0].y);
    const cv::Point2f v(box[3].x - box[0].x, box[3].y - box[0].y);
    const float wu = std::sqrt(u.x * u.x + u.y * u.y);
    const float wv = std::sqrt(v.x * v.x + v.y * v.y);
    if (wu < 1e-6f || wv < 1e-6f) {
        for (int i = 0; i < 4; ++i) out[i] = box[i];
        return;
    }
    const float eux = u.x / wu;
    const float euy = u.y / wu;
    const float evx = v.x / wv;
    const float evy = v.y / wv;
    const double mn = std::min(static_cast<double>(wu), static_cast<double>(wv));
    const double mx = std::max(static_cast<double>(wu), static_cast<double>(wv));
    const double aspect = mn > 1e-6 ? mx / mn : 1.0;
    double rx = ratio;
    if (aspect > 1.5 && ar_full > 1.5 + 1e-6) {
        const double t = std::min(1.0, std::max(0.0, (aspect - 1.5) / (ar_full - 1.5)));
        rx = ratio + t * (ratio_x - ratio);
    }
    const double d_long = ratio > 1e-9 ? distance * (rx / ratio) : distance;
    const double d_short = distance;
    double du = distance, dv = distance;
    if (wu >= wv) {
        du = d_long;
        dv = d_short;
    } else {
        du = d_short;
        dv = d_long;
    }
    const float hu = static_cast<float>(static_cast<double>(wu) / 2.0 + du);
    const float hv = static_cast<float>(static_cast<double>(wv) / 2.0 + dv);
    out[0] = cv::Point2f(center.x - eux * hu - evx * hv, center.y - euy * hu - evy * hv);
    out[1] = cv::Point2f(center.x + eux * hu - evx * hv, center.y + euy * hu - evy * hv);
    out[2] = cv::Point2f(center.x + eux * hu + evx * hv, center.y + euy * hu + evy * hv);
    out[3] = cv::Point2f(center.x - eux * hu + evx * hv, center.y - euy * hu + evy * hv);
}

void poly_area_perimeter_vec(const std::vector<cv::Point2f>& poly, double* area,
                             double* perim) {
    double a = 0.0;
    double p = 0.0;
    const int n = static_cast<int>(poly.size());
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        const double x0 = poly[i].x, y0 = poly[i].y;
        const double x1 = poly[j].x, y1 = poly[j].y;
        a += x0 * y1 - x1 * y0;
        p += std::hypot(x1 - x0, y1 - y0);
    }
    *area = std::fabs(a) / 2.0;
    *perim = p;
}

double signed_area2_vec(const std::vector<cv::Point2f>& poly) {
    double a = 0.0;
    const int n = static_cast<int>(poly.size());
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        a += static_cast<double>(poly[i].x) * poly[j].y -
             static_cast<double>(poly[j].x) * poly[i].y;
    }
    return a;
}

// Miter-join polygon offset (the polygon analogue of unclip_rect).  The
// contour is offset outward by `distance`; sharp miters are clamped to 4d.
bool offset_polygon(const std::vector<cv::Point2f>& poly, double distance,
                    std::vector<cv::Point2f>* out) {
    const int n = static_cast<int>(poly.size());
    if (n < 3 || !(distance > 0.0)) return false;
    const double a2 = signed_area2_vec(poly);
    if (std::fabs(a2) < 1e-9) return false;
    const double sign = a2 > 0.0 ? 1.0 : -1.0;
    std::vector<double> tx(static_cast<size_t>(n)), ty(static_cast<size_t>(n));
    std::vector<double> nx(static_cast<size_t>(n)), ny(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int j = (i + 1) % n;
        const double dx = static_cast<double>(poly[j].x) - poly[i].x;
        const double dy = static_cast<double>(poly[j].y) - poly[i].y;
        const double len = std::hypot(dx, dy);
        if (len < 1e-6) return false;
        const double ux = dx / len, uy = dy / len;
        tx[static_cast<size_t>(i)] = ux;
        ty[static_cast<size_t>(i)] = uy;
        // Outward normal for a screen-coordinate clockwise-enough loop:
        // with the shoelace sign folded in, n = sign * (ty, -tx).
        nx[static_cast<size_t>(i)] = uy * sign;
        ny[static_cast<size_t>(i)] = -ux * sign;
    }
    out->resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int ip = (i - 1 + n) % n;
        const double cross = tx[static_cast<size_t>(ip)] * ty[static_cast<size_t>(i)] -
                             ty[static_cast<size_t>(ip)] * tx[static_cast<size_t>(i)];
        if (std::fabs(cross) < 1e-4) {
            (*out)[static_cast<size_t>(i)] =
                cv::Point2f(static_cast<float>(poly[i].x + nx[static_cast<size_t>(i)] * distance),
                            static_cast<float>(poly[i].y + ny[static_cast<size_t>(i)] * distance));
            continue;
        }
        const double ax =
            poly[static_cast<size_t>(ip)].x + nx[static_cast<size_t>(ip)] * distance;
        const double ay =
            poly[static_cast<size_t>(ip)].y + ny[static_cast<size_t>(ip)] * distance;
        const double bx = poly[static_cast<size_t>(i)].x + nx[static_cast<size_t>(i)] * distance;
        const double by = poly[static_cast<size_t>(i)].y + ny[static_cast<size_t>(i)] * distance;
        const double s = ((bx - ax) * ty[static_cast<size_t>(i)] -
                          (by - ay) * tx[static_cast<size_t>(i)]) /
                         cross;
        double qx = ax + s * tx[static_cast<size_t>(ip)];
        double qy = ay + s * ty[static_cast<size_t>(ip)];
        const double dx = qx - poly[static_cast<size_t>(i)].x;
        const double dy = qy - poly[static_cast<size_t>(i)].y;
        const double dlen = std::hypot(dx, dy);
        const double max_len = 4.0 * distance;
        if (dlen > max_len && dlen > 1e-9) {
            qx = poly[static_cast<size_t>(i)].x + dx / dlen * max_len;
            qy = poly[static_cast<size_t>(i)].y + dy / dlen * max_len;
        }
        (*out)[static_cast<size_t>(i)] =
            cv::Point2f(static_cast<float>(qx), static_cast<float>(qy));
    }
    const double out_a2 = signed_area2_vec(*out);
    if (sign * out_a2 <= 0.0) return false;
    return true;
}


// Clip a polygon by a vertical half-plane: keep_le keeps x <= xcut, else x >= xcut.
std::vector<cv::Point2f> clip_poly_x(const std::vector<cv::Point2f>& poly, double xcut,
                                     bool keep_le) {
    std::vector<cv::Point2f> out;
    const int n = static_cast<int>(poly.size());
    if (n < 3) return out;
    auto inside = [&](const cv::Point2f& p) {
        return keep_le ? (static_cast<double>(p.x) <= xcut)
                       : (static_cast<double>(p.x) >= xcut);
    };
    for (int i = 0; i < n; ++i) {
        const cv::Point2f& a = poly[static_cast<size_t>(i)];
        const cv::Point2f& b = poly[static_cast<size_t>((i + 1) % n)];
        const bool ia = inside(a), ib = inside(b);
        if (ia && ib) {
            out.push_back(b);
        } else if (ia && !ib) {
            const double dx = static_cast<double>(b.x) - a.x;
            if (std::fabs(dx) > 1e-12) {
                const double t = (xcut - static_cast<double>(a.x)) / dx;
                out.emplace_back(static_cast<float>(xcut),
                                 static_cast<float>(a.y + t * (b.y - a.y)));
            }
        } else if (!ia && ib) {
            const double dx = static_cast<double>(b.x) - a.x;
            if (std::fabs(dx) > 1e-12) {
                const double t = (xcut - static_cast<double>(a.x)) / dx;
                out.emplace_back(static_cast<float>(xcut),
                                 static_cast<float>(a.y + t * (b.y - a.y)));
            }
            out.push_back(b);
        }
    }
    return out;
}

// Column-max profile of the probability map inside a polygon (one value per
// map column from x0 to x1 inclusive).
std::vector<float> polygon_column_profile(const float* data, int pw, int ph,
                                          const std::vector<cv::Point2f>& poly,
                                          double xlo, double xhi, int* x0_out) {
    const int x0 = std::max(0, static_cast<int>(std::floor(xlo)));
    const int x1 = std::min(pw - 1, static_cast<int>(std::ceil(xhi)));
    if (x0_out) *x0_out = x0;
    if (x1 < x0 || poly.size() < 3) return {};
    const int n = static_cast<int>(poly.size());
    float pmin_y = poly[0].y, pmax_y = poly[0].y;
    for (const auto& p : poly) {
        pmin_y = std::min(pmin_y, p.y);
        pmax_y = std::max(pmax_y, p.y);
    }
    std::vector<float> prof(static_cast<size_t>(x1 - x0 + 1), 0.f);
    for (int x = x0; x <= x1; ++x) {
        const double xc = static_cast<double>(x);
        float miny = 1e30f, maxy = -1e30f;
        int hits = 0;
        for (int i = 0; i < n; ++i) {
            const cv::Point2f& a = poly[static_cast<size_t>(i)];
            const cv::Point2f& b = poly[static_cast<size_t>((i + 1) % n)];
            const double ax = a.x, bx = b.x;
            if ((ax <= xc && bx > xc) || (bx <= xc && ax > xc)) {
                const double t = (xc - ax) / (bx - ax);
                const float y = static_cast<float>(a.y + t * (b.y - a.y));
                miny = std::min(miny, y);
                maxy = std::max(maxy, y);
                ++hits;
            }
        }
        if (hits < 2) {
            miny = pmin_y;
            maxy = pmax_y;
        }
        int y0 = std::max(0, static_cast<int>(std::floor(miny)));
        int y1 = std::min(ph - 1, static_cast<int>(std::ceil(maxy)));
        if (y1 < y0) {
            y0 = std::max(0, std::min(ph - 1, static_cast<int>(std::floor(miny))));
            y1 = y0;
        }
        float best = 0.f;
        for (int y = y0; y <= y1; ++y) {
            const float v = data[static_cast<size_t>(y) * pw + x];
            if (v > best) best = v;
        }
        prof[static_cast<size_t>(x - x0)] = best;
    }
    return prof;
}

// Recursive valley split on a smoothed 1D profile.  Returns cut column
// indices in the original map x coordinates, sorted left to right.
void find_valley_cuts(int lo, int hi, const std::vector<float>& prof, int x0,
                      double depth, double prom, double min_w,
                      std::vector<int>* cuts) {
    if (hi - lo + 1 < 2) return;
    const int minw_i = std::max(1, static_cast<int>(std::ceil(min_w - 1e-9)));
    if (hi - lo + 1 < 2 * minw_i) return;
    auto at = [&](int col) { return prof[static_cast<size_t>(col - x0)]; };
    int best_j = -1;
    float best_val = 1e30f;
    for (int j = lo + minw_i - 1; j <= hi - minw_i; ++j) {
        if (j <= lo || j >= hi) continue;
        const float v = at(j);
        if (!(v < depth)) continue;
        if (!(v <= at(j - 1) && v <= at(j + 1))) continue;
        float lp = -1e30f, rp = -1e30f;
        for (int k = lo; k <= j; ++k) lp = std::max(lp, at(k));
        for (int k = j; k <= hi; ++k) rp = std::max(rp, at(k));
        const float prominence = std::min(lp, rp) - v;
        if (prominence < prom) continue;
        if (v < best_val) {
            best_val = v;
            best_j = j;
        }
    }
    if (best_j < 0) return;
    find_valley_cuts(lo, best_j, prof, x0, depth, prom, min_w, cuts);
    cuts->push_back(best_j);
    find_valley_cuts(best_j + 1, hi, prof, x0, depth, prom, min_w, cuts);
}

}  // namespace

#ifdef QUESEL_OCR_MNN
// MNN network runner. Preprocessing (resize/normalise) and DB post-processing
// stay in Detector; this only resizes the session, feeds the tensor and
// copies the probability map back. Detector::MnnDetector owns the interpreter.
struct Detector::MnnDetector {
    MNN::Interpreter* interp = nullptr;
    MNN::Session* session = nullptr;
    MNN::BackendConfig backend_config;
    std::string input_name;
    std::string output_name;
    std::string cache_file;
    bool buckets = false;
    int cur_w = -1;
    int cur_h = 0;
    bool cache_dirty = false;

    ~MnnDetector() {
        if (interp) {
            if (session) interp->releaseSession(session);
            MNN::Interpreter::destroy(interp);
        }
    }

    static const char* fwd_name(int t) {
        switch (t) {
            case MNN_FORWARD_CPU: return "cpu";
            case MNN_FORWARD_CPU_EXTENSION: return "cpu_extension";
            case MNN_FORWARD_OPENCL: return "opencl";
            case MNN_FORWARD_VULKAN: return "vulkan";
            default: return "other";
        }
    }

    bool init(const Options& opts, int threads, std::string* err) {
        MNNForwardType fwd = MNN_FORWARD_CPU;
        if (opts.mnn_forward == "cpu") fwd = MNN_FORWARD_CPU;
        else if (opts.mnn_forward == "opencl") fwd = MNN_FORWARD_OPENCL;
        else if (opts.mnn_forward == "vulkan") fwd = MNN_FORWARD_VULKAN;
        else {
            if (err) *err = "bad mnn_forward '" + opts.mnn_forward + "' (cpu|opencl|vulkan)";
            return false;
        }
        MNN::BackendConfig::PrecisionMode prec = MNN::BackendConfig::Precision_Low;
        if (opts.mnn_precision == "low") prec = MNN::BackendConfig::Precision_Low;
        else if (opts.mnn_precision == "normal") prec = MNN::BackendConfig::Precision_Normal;
        else if (opts.mnn_precision == "high") prec = MNN::BackendConfig::Precision_High;
        else {
            if (err) *err = "bad mnn_precision '" + opts.mnn_precision + "' (low|normal|high)";
            return false;
        }
        int tune_mode = MNN_GPU_TUNING_FAST;
        if (opts.mnn_tune == "none") tune_mode = MNN_GPU_TUNING_NONE;
        else if (opts.mnn_tune == "fast") tune_mode = MNN_GPU_TUNING_FAST;
        else if (opts.mnn_tune == "normal") tune_mode = MNN_GPU_TUNING_NORMAL;
        else if (opts.mnn_tune == "wide") tune_mode = MNN_GPU_TUNING_WIDE;
        else {
            if (err) *err = "bad mnn_tune '" + opts.mnn_tune + "' (none|fast|normal|wide)";
            return false;
        }
        if (opts.det_mnn.empty()) {
            if (err) *err = "empty --det-mnn model path";
            return false;
        }
        buckets = opts.mnn_buckets;
        cache_file = opts.mnn_cache;

        interp = MNN::Interpreter::createFromFile(opts.det_mnn.c_str());
        if (!interp) {
            if (err) *err = "cannot load MNN model " + opts.det_mnn;
            return false;
        }
        interp->setSessionMode(MNN::Interpreter::Session_Resize_Defer);
        if (!cache_file.empty()) {
            std::error_code ec;
            const std::filesystem::path cp(cache_file);
            if (cp.has_parent_path()) std::filesystem::create_directories(cp.parent_path(), ec);
            // Also called when the file is absent: MNN logs a load error but
            // keeps cacheFile as the destination for updateCacheFile().
            interp->setCacheFile(cache_file.c_str());
        }

        // Strict backend selection (like mnnbench without --fallback-cpu):
        // backupType = requested type, so an unavailable GPU does not silently
        // turn into CPU; createSession fails and the caller falls back to ncnn.
        MNN::ScheduleConfig config;
        config.type = fwd;
        if (fwd == MNN_FORWARD_CPU) config.numThread = threads > 0 ? threads : 1;
        else config.mode = tune_mode;
        config.backupType = fwd;
        backend_config.precision = prec;
        backend_config.memory = MNN::BackendConfig::Memory_Normal;
        backend_config.power = MNN::BackendConfig::Power_Normal;
        config.backendConfig = &backend_config;
        session = interp->createSession(config);
        if (!session) {
            if (err) *err = "MNN createSession failed (forward " + opts.mnn_forward + ")";
            return false;
        }
        auto in_map = interp->getSessionInputAll(session);
        if (in_map.empty() || !in_map.begin()->second) {
            if (err) *err = "MNN model has no input tensor";
            return false;
        }
        input_name = in_map.begin()->first;
        auto out_map = interp->getSessionOutputAll(session);
        if (out_map.empty()) {
            if (err) *err = "MNN model has no output tensor";
            return false;
        }
        auto it_named = out_map.find("fetch_name_0");
        if (it_named != out_map.end()) {
            output_name = it_named->first;
        } else {
            output_name = out_map.begin()->first;
        }

        int btypes[2] = {0, 0};
        interp->getSessionInfo(session, MNN::Interpreter::BACKENDS, btypes);
        const bool actual_ok =
            (fwd == MNN_FORWARD_CPU)
                ? (btypes[0] == MNN_FORWARD_CPU || btypes[0] == MNN_FORWARD_CPU_EXTENSION)
                : (btypes[0] == static_cast<int>(fwd));
        if (!actual_ok) {
            if (err) {
                *err = std::string("MNN session backend is ") + fwd_name(btypes[0]) +
                       ", requested " + fwd_name(static_cast<int>(fwd));
            }
            return false;
        }
        return true;
    }

    static bool choose_bucket(int h, int w, int* out_h, int* out_w) {
        static const int kSizes[] = {320, 480, 640, 736, 960, 1280};
        long long best_area = std::numeric_limits<long long>::max();
        int best_h = 0, best_w = 0;
        for (int bh : kSizes) {
            for (int bw : kSizes) {
                if (bh < h || bw < w) continue;
                const long long area = static_cast<long long>(bh) * bw;
                if (area < best_area || (area == best_area && (bh < best_h || (bh == best_h && bw < best_w)))) {
                    best_area = area;
                    best_h = bh;
                    best_w = bw;
                }
            }
        }
        if (best_area == std::numeric_limits<long long>::max()) return false;
        *out_h = best_h;
        *out_w = best_w;
        return true;
    }

    bool infer(const ncnn::Mat& input, ncnn::Mat* pred, std::string* err) {
        if (input.w <= 0 || input.h <= 0 || input.c < 3) {
            if (err) *err = "empty detector input";
            return false;
        }
        const int iw = input.w;
        const int ih = input.h;
        int shape_w = iw, shape_h = ih;
        if (buckets) {
            int bh = 0, bw = 0;
            if (choose_bucket(ih, iw, &bh, &bw)) {
                shape_h = bh;
                shape_w = bw;
            }
        }

        if (shape_w != cur_w || shape_h != cur_h) {
            MNN::Tensor* in_t = interp->getSessionInput(session, input_name.c_str());
            if (!in_t) {
                if (err) *err = "MNN input tensor missing";
                return false;
            }
            const auto dim_type = in_t->getDimensionType();
            std::vector<int> shape;
            if (dim_type == MNN::Tensor::TENSORFLOW) shape = {1, shape_h, shape_w, 3};
            else shape = {1, 3, shape_h, shape_w};
            interp->resizeTensor(in_t, shape);
            interp->resizeSession(session);
            int status = 0;
            interp->getSessionInfo(session, MNN::Interpreter::RESIZE_STATUS, &status);
            if (status != 0) {
                if (err) *err = "MNN resizeSession failed";
                return false;
            }
            cur_w = shape_w;
            cur_h = shape_h;
            cache_dirty = true;
        }

        MNN::Tensor* in_t = interp->getSessionInput(session, input_name.c_str());
        if (!in_t) {
            if (err) *err = "MNN input tensor missing";
            return false;
        }
        const auto in_dim_type = in_t->getDimensionType();
        MNN::Tensor in_host(in_t, in_dim_type);
        const size_t want_in = static_cast<size_t>(3) * shape_w * shape_h;
        if (in_host.elementSize() != static_cast<int>(want_in)) {
            if (err) *err = "MNN input elementSize " + std::to_string(in_host.elementSize()) +
                            " != " + std::to_string(want_in);
            return false;
        }
        float* dst = in_host.host<float>();
        if (!dst) {
            if (err) *err = "MNN input host pointer is null";
            return false;
        }
        std::fill(dst, dst + want_in, 0.0f);
        if (in_dim_type == MNN::Tensor::TENSORFLOW) {
            for (int c = 0; c < 3; ++c) {
                const float* src = input.channel(c);
                for (int y = 0; y < ih; ++y) {
                    const float* srow = src + static_cast<size_t>(y) * iw;
                    float* drow = dst + (static_cast<size_t>(y) * shape_w) * 3 + c;
                    for (int x = 0; x < iw; ++x) drow[static_cast<size_t>(x) * 3] = srow[x];
                }
            }
        } else {
            for (int c = 0; c < 3; ++c) {
                const float* src = input.channel(c);
                float* dch = dst + static_cast<size_t>(c) * shape_h * shape_w;
                for (int y = 0; y < ih; ++y) {
                    std::memcpy(dch + static_cast<size_t>(y) * shape_w,
                                src + static_cast<size_t>(y) * iw,
                                static_cast<size_t>(iw) * sizeof(float));
                }
            }
        }
        in_t->copyFromHostTensor(&in_host);

        MNN::Tensor* out_t = interp->getSessionOutput(session, output_name.c_str());
        if (!out_t) {
            if (err) *err = "MNN output tensor missing";
            return false;
        }
        const auto out_dim_type = out_t->getDimensionType();
        MNN::Tensor out_host(out_t, out_dim_type);
        const size_t want_out = static_cast<size_t>(shape_w) * shape_h;
        if (out_host.elementSize() != static_cast<int>(want_out)) {
            if (err) *err = "MNN output elementSize " + std::to_string(out_host.elementSize()) +
                            " != " + std::to_string(want_out);
            return false;
        }
        if (out_host.getType().code != halide_type_float || out_host.getType().bits != 32) {
            if (err) *err = "MNN output is not float32";
            return false;
        }
        if (interp->runSession(session) != MNN::NO_ERROR) {
            if (err) *err = "MNN runSession failed";
            return false;
        }
        out_t->copyToHostTensor(&out_host);
        const float* src = out_host.host<float>();
        if (!src) {
            if (err) *err = "MNN output host pointer is null";
            return false;
        }
        *pred = ncnn::Mat(iw, ih);
        float* dst_pred = pred->row(0);
        for (int y = 0; y < ih; ++y) {
            std::memcpy(dst_pred + static_cast<size_t>(y) * iw,
                        src + static_cast<size_t>(y) * shape_w,
                        static_cast<size_t>(iw) * sizeof(float));
        }
        if (cache_dirty) {
            if (!cache_file.empty()) interp->updateCacheFile(session);
            cache_dirty = false;
        }
        return true;
    }
};
#else
struct Detector::MnnDetector {};
#endif

Detector::Detector() = default;
Detector::~Detector() = default;

bool Detector::init(const std::string& dir, int threads, bool fp16, bool vulkan,
                    const Options& opts, std::string* err) {
    if (opts.det_backend != "ncnn" && opts.det_backend != "mnn") {
        if (err) *err = "bad det_backend '" + opts.det_backend + "' (ncnn|mnn)";
        return false;
    }
    Config cfg;
    if (!cfg.load(join_path(dir, "cfg.txt"), err)) {
        if (err) *err += " (run tools/export_cfg.py " + dir + ")";
        return false;
    }
    set_.input_blob = cfg.get_str("det_input_blob", "in0");
    set_.output_blob = cfg.get_str("det_output_blob", "out0");
    set_.thresh = static_cast<float>(cfg.get_double("det_thresh", 0.3));
    set_.box_thresh = static_cast<float>(cfg.get_double("det_box_thresh", 0.6));
    set_.unclip_ratio = static_cast<float>(cfg.get_double("det_unclip_ratio", 1.5));
    set_.unclip_x = static_cast<float>(opts.det_unclip_x);
    set_.unclip_x_ar = opts.det_unclip_x_ar;
    set_.valley_cut = opts.det_valley_cut;
    set_.valley_depth = opts.det_valley_depth;
    set_.valley_prom = opts.det_valley_prom;
    set_.valley_min_w = opts.det_valley_min_w;
    set_.valley_min_ar = opts.det_valley_min_ar;
    set_.valley_max_angle = opts.det_valley_max_angle;
    set_.valley_box_thresh = opts.det_valley_box_thresh;
    set_.max_candidates = cfg.get_int("det_max_candidates", 1000);
    set_.min_size = cfg.get_int("det_min_size", 3);
    set_.limit_side_len = cfg.get_int("det_limit_side_len", 736);
    set_.limit_type = cfg.get_str("det_limit_type", "min");
    if (opts.det_thresh >= 0.0) set_.thresh = static_cast<float>(opts.det_thresh);
    if (opts.det_box_thresh >= 0.0) set_.box_thresh = static_cast<float>(opts.det_box_thresh);
    if (opts.det_unclip_ratio >= 0.0)
        set_.unclip_ratio = static_cast<float>(opts.det_unclip_ratio);
    if (opts.limit_side_len > 0) set_.limit_side_len = opts.limit_side_len;
    if (!opts.limit_type.empty()) set_.limit_type = opts.limit_type;
    if (set_.limit_type != "min" && set_.limit_type != "max") {
        if (err) *err = "bad limit_type '" + set_.limit_type + "' (expected min|max)";
        return false;
    }
    set_.adaptive = opts.det_adaptive;
    set_.long_cap = opts.det_long_cap;
    set_.short_side = opts.det_short_side;
    set_.small_max_long = opts.det_small_max_long;
    set_.max_aspect = opts.det_max_aspect;
    set_.small_max_aspect = opts.det_small_max_aspect;
    set_.photo_long_cap = opts.det_photo_long_cap;
    set_.pixel_budget = opts.det_pixel_budget;
    set_.screen_min_short = opts.det_screen_min_short;
    set_.screen_min_aspect = opts.det_screen_min_aspect;
    set_.screen_landscape = opts.det_screen_landscape;
    set_.curved = opts.det_curved;
    set_.upright = opts.side_text > 0.0;
    set_.curved_ratio = opts.det_curved_ratio;
    set_.curved_rescue = opts.det_curved_rescue;
    set_.digits = opts.det_digits;

    threads_ = threads > 0 ? threads : 1;
    net_.opt.num_threads = threads_;
    apply_net_options(net_.opt, opts.omp_blocktime, NetRole::kDetector);
    net_.opt.use_fp16_packed = fp16;
    net_.opt.use_fp16_storage = fp16;
    net_.opt.use_fp16_arithmetic = fp16;
#if NCNN_VULKAN
    net_.opt.use_vulkan_compute = vulkan;
    if (vulkan) apply_vulkan_precision(net_.opt);
#else
    (void)vulkan;
#endif
    own_pool_ = !vulkan;
    if (own_pool_) net_.opt.use_local_pool_allocator = false;
    const char* keep = std::getenv("QUESEL_OCR_DET_POOL_MB");  // experiments
    pool_keep_ = static_cast<size_t>(keep && *keep ? std::max(0, std::atoi(keep)) : 64) << 20;

    std::error_code ec;
    std::string param = join_path(dir, "det.ncnn.param");
    if (!std::filesystem::exists(param, ec)) param = join_path(dir, "det.param");
    std::string model = join_path(dir, "det.ncnn.bin");
    if (!std::filesystem::exists(model, ec)) model = join_path(dir, "det.bin");
    if (net_.load_param(param.c_str()) != 0) {
        if (err) *err = "cannot load " + param;
        return false;
    }
    if (net_.load_model(model.c_str()) != 0) {
        if (err) *err = "cannot load " + model;
        return false;
    }

    if (opts.det_backend == "mnn") {
#ifdef QUESEL_OCR_MNN
        mnn_.reset(new MnnDetector());
        std::string merr;
        if (mnn_->init(opts, threads_, &merr)) {
            mnn_active_ = true;
            std::fprintf(stderr,
                         "quesel_ocr: detector backend=mnn model=%s forward=%s precision=%s tune=%s buckets=%d\n",
                         opts.det_mnn.c_str(), opts.mnn_forward.c_str(),
                         opts.mnn_precision.c_str(), opts.mnn_tune.c_str(), opts.mnn_buckets ? 1 : 0);
        } else {
            std::fprintf(stderr,
                         "quesel_ocr: warning: MNN detector init failed (%s); falling back to ncnn CPU detector\n",
                         merr.c_str());
            mnn_.reset();
        }
#else
        std::fprintf(stderr,
                     "quesel_ocr: warning: MNN detector backend not compiled in; falling back to ncnn CPU detector\n");
#endif
    }
    return true;
}

bool Detector::prepare(const cv::Mat& bgr, ncnn::Mat* input, int* pw, int* ph,
                       std::string* err, bool allow_min_short) const {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        if (err) *err = "detector expects a non-empty CV_8UC3 BGR image";
        return false;
    }
    int rh = 0, rw = 0;
    if (set_.adaptive) {
        det_resize_shape_policy(bgr.rows, bgr.cols, set_, &rh, &rw, allow_min_short);
    } else if (!det_resize_shape(bgr.rows, bgr.cols, set_.limit_side_len, set_.limit_type, &rh,
                                 &rw, err)) {
        return false;
    }
    return prepare_dims(bgr, rw, rh, input, pw, ph);
}

double Detector::policy_ratio(const cv::Mat& bgr, bool allow_min_short, bool page) const {
    int rh = 0, rw = 0;
    if (set_.adaptive) {
        det_resize_shape_policy(bgr.rows, bgr.cols, set_, &rh, &rw, allow_min_short, page);
    } else if (!det_resize_shape(bgr.rows, bgr.cols, set_.limit_side_len, set_.limit_type, &rh,
                                 &rw, nullptr)) {
        return 1.0;
    }
    return bgr.cols > 0 ? static_cast<double>(rw) / bgr.cols : 1.0;
}

bool Detector::prepare_scaled(const cv::Mat& bgr, double ratio, ncnn::Mat* input, int* pw,
                              int* ph, std::string* err) const {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        if (err) *err = "detector expects a non-empty CV_8UC3 BGR image";
        return false;
    }
    const int rh = std::max(static_cast<int>(std::nearbyint(bgr.rows * ratio / 32.0)) * 32, 32);
    const int rw = std::max(static_cast<int>(std::nearbyint(bgr.cols * ratio / 32.0)) * 32, 32);
    return prepare_dims(bgr, rw, rh, input, pw, ph);
}

bool Detector::prepare_dims(const cv::Mat& bgr, int rw, int rh, ncnn::Mat* input, int* pw,
                            int* ph) const {
    cv::Mat resized;
    resize_u8(bgr, resized, cv::Size(rw, rh), cv::INTER_LINEAR);

    // LUTs reproduce numpy float32 (pixel/255 - mean) / std.
    static const float kMean[3] = {0.485f, 0.456f, 0.406f};
    static const float kStd[3] = {0.229f, 0.224f, 0.225f};
    float lut[3][256];
    for (int c = 0; c < 3; ++c) {
        for (int v = 0; v < 256; ++v) {
            float x = static_cast<float>(v) / 255.0f;
            x = (x - kMean[c]) / kStd[c];
            lut[c][v] = x;
        }
    }
    ncnn::Mat in(rw, rh, 3);
    for (int c = 0; c < 3; ++c) {
        float* dst = in.channel(c);
        for (int y = 0; y < rh; ++y) {
            const uchar* src = resized.ptr<uchar>(y);
            float* drow = dst + static_cast<size_t>(y) * rw;
            for (int x = 0; x < rw; ++x) drow[x] = lut[c][src[x * 3 + c]];
        }
    }
    *input = in;
    *pw = rw;
    *ph = rh;
    return true;
}

bool Detector::infer(const ncnn::Mat& input, ncnn::Mat* pred, std::string* err) {
#ifdef QUESEL_OCR_MNN
    if (mnn_active_ && mnn_) {
        std::string merr;
        if (mnn_->infer(input, pred, &merr)) return true;
        std::fprintf(stderr,
                     "quesel_ocr: warning: MNN detector inference failed (%s); falling back to ncnn CPU detector\n",
                     merr.c_str());
        mnn_active_ = false;
    }
#endif
    bool ok = true;
    {
        ncnn::Extractor ex = net_.create_extractor();
        if (own_pool_) {
            ex.set_blob_allocator(&pool_);
            ex.set_workspace_allocator(&pool_);
        }
        ncnn::Mat out;
        if (ex.input(set_.input_blob.c_str(), input) != 0) {
            if (err) *err = "detector input blob '" + set_.input_blob + "' not found";
            ok = false;
        } else if (ex.extract(set_.output_blob.c_str(), out) != 0) {
            if (err) *err = "detector output blob '" + set_.output_blob + "' not found";
            ok = false;
        } else {
            *pred = own_pool_ ? out.clone() : out;  // the map must not hold a pool block
            if (pred->empty()) {
                if (err) *err = "detector: out of memory";
                ok = false;
            }
        }
    }
    if (own_pool_) pool_.shrink(pool_keep_);
    return ok;
}

// Small dropped shapes that belong to text (--det-digits): level with an accepted box at most 4 line
// heights away, or in a column of at least three (accepted or not) with the same height and left or
// right edge. *out: boxes as high as the text next to them, at most n, the nearest to text first.
static void digits_beside_text(const std::vector<cv::Rect2f>& small, const std::vector<cv::Rect2f>& kept, int n,
                               std::vector<cv::Rect2f>* out) {
    struct Hit { cv::Rect2f r; float d; };
    std::vector<Hit> hits;
    const auto mid = [](const cv::Rect2f& r) { return r.y + 0.5f * r.height; };
    for (const cv::Rect2f& s : small) {
        bool covered = false;
        float h = 0.f, cy = mid(s), best = 1e9f;
        for (const cv::Rect2f& k : kept) {
            const cv::Rect2f both = k & s;
            if (both.area() > 0.3f * s.area()) covered = true;
            // The map shows a letter at about 0.4 of the height of its unclipped line.
            if (s.height < 0.25f * k.height || s.height > 1.1f * k.height || k.height > 40.f) continue;
            if (std::fabs(mid(k) - mid(s)) > 0.25f * k.height) continue;
            const float gap = std::max(k.x - (s.x + s.width), s.x - (k.x + k.width));
            if (gap < 0.f || gap > 4.f * k.height || gap >= best) continue;
            best = gap;
            h = k.height;
            cy = mid(k);
        }
        if (covered) continue;
        if (h == 0.f) {
            // A column: the same edge, about the same height, neighbours at most 4 heights up or down.
            int up = 0, down = 0;
            float hk = 0.f;
            const auto look = [&](const cv::Rect2f& k, bool text) {
                const float ref = text ? k.height : 2.f * k.height, edge = 0.35f * ref;
                if (text ? (s.height < 0.25f * k.height || s.height > 1.1f * k.height || k.width > 2.5f * k.height)
                         : (s.height < 0.7f * k.height || s.height > 1.4f * k.height)) return;
                const float c1 = std::fabs(s.x + 0.5f * s.width - k.x - 0.5f * k.width);
                const float c2 = std::fabs(s.x + s.width - k.x - k.width);
                const float c0 = std::fabs(s.x - k.x);
                if (std::min({c0, c1, c2}) > edge) return;
                const float dy = mid(k) - mid(s);
                if (std::fabs(dy) < 0.6f * ref || std::fabs(dy) > 8.f * ref) return;
                (dy < 0 ? up : down)++;
                hk = std::max(hk, ref);
            };
            for (const cv::Rect2f& k : kept) look(k, true);
            for (const cv::Rect2f& k : small) look(k, false);
            if (up + down < 2 || hk == 0.f) continue;
            h = hk;
            best = 100.f;
        }
        const float w = std::max(s.width + 0.5f * h, 0.75f * h), cx = s.x + 0.5f * s.width;
        hits.push_back({cv::Rect2f(cx - 0.5f * w, cy - 0.5f * h, w, h), best});
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.d < b.d; });
    std::vector<cv::Rect2f> res;
    for (const Hit& t : hits) {
        if (static_cast<int>(res.size()) >= n) break;
        if (std::none_of(res.begin(), res.end(), [&](const cv::Rect2f& r) { return (r & t.r).area() > 0.3f * t.r.area(); })) res.push_back(t.r);
    }
    out->swap(res);
}

bool Detector::postprocess(const ncnn::Mat& pred, int orig_w, int orig_h,
                           std::vector<DetBox>* boxes, std::string* err) const {
    const float* data = nullptr;
    int pw = 0, ph = 0;
    if (pred.dims == 2) {
        pw = pred.w;
        ph = pred.h;
        data = pred.row(0);
    } else if (pred.dims == 3 && pred.c == 1) {
        ncnn::Mat plane = pred.channel(0);
        pw = plane.w;
        ph = plane.h;
        data = plane.row(0);
    } else if (pred.dims == 4 && pred.c == 1 && pred.d == 1) {
        ncnn::Mat plane = pred.channel(0).channel(0);
        pw = plane.w;
        ph = plane.h;
        data = plane.row(0);
    } else {
        if (err) *err = "unexpected detector output shape";
        return false;
    }
    if (pw <= 0 || ph <= 0) {
        if (err) *err = "empty detector output";
        return false;
    }

    cv::Mat bitmap(ph, pw, CV_8UC1);
    for (int y = 0; y < ph; ++y) {
        uchar* row = bitmap.ptr<uchar>(y);
        const float* prow = data + static_cast<size_t>(y) * pw;
        for (int x = 0; x < pw; ++x) row[x] = prow[x] > set_.thresh ? 255 : 0;
    }

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(bitmap, contours, hierarchy, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    struct Cand {
        std::array<cv::Point2f, 4> pts;
        float score;
        double key_y;
        float key_x;
        bool curved = false;
        bool digits = false;
        std::vector<cv::Point2f> poly;
        int group = -1;
        bool has_upright = false;
        std::array<cv::Point2f, 4> upright{};
    };
    std::vector<Cand> cands;
    std::vector<cv::Rect2f> kept;   // upright extents of the accepted boxes on the map
    std::vector<cv::Rect2f> small;  // --det-digits: dropped shapes that could be a digit
    const auto maybe_digit = [&](const std::vector<cv::Point>& c) {
        if (set_.digits <= 0) return;
        const cv::Rect b = cv::boundingRect(c);
        if (b.height >= 3 && b.height <= 24 && b.width <= 1.6 * b.height) small.push_back(cv::Rect2f(b));
    };
    struct Part {
        std::vector<cv::Point2f> cpts;
        cv::Point2f pts[4];
        float score = 0.f;
        int group = -1;
        bool rescue = false;  // only as a curved line
    };
    auto add_cand = [&](const Part& part) {
        const cv::Point2f* pts = part.pts;
        const float score = part.score;
        double area = 0.0, perim = 0.0;
        poly_area_perimeter(pts, &area, &perim);
        if (perim <= 1e-6) return;
        const double distance = area * set_.unclip_ratio / perim;
        cv::Point2f expanded[4];
        if (set_.unclip_x > 0.f && set_.unclip_ratio > 1e-6f) {
            unclip_rect_asym(pts, distance, set_.unclip_ratio, set_.unclip_x,
                             set_.unclip_x_ar, expanded);
        } else {
            unclip_rect(pts, distance, expanded);
        }
        cv::Point2f exp_pts[4];
        float sside2 = 0.f;
        std::vector<cv::Point2f> exp_vec{expanded[0], expanded[1], expanded[2], expanded[3]};
        order_min_area_box(exp_vec, exp_pts, &sside2);
        if (sside2 < static_cast<float>(set_.min_size + 2)) return;
        if (set_.digits > 0) {
            // Level boxes only: a slanted one says nothing about the lines next to it.
            const auto x = std::minmax({expanded[0].x, expanded[1].x, expanded[2].x, expanded[3].x});
            const auto y = std::minmax({expanded[0].y, expanded[1].y, expanded[2].y, expanded[3].y});
            const cv::Rect2f r(x.first, y.first, x.second - x.first, y.second - y.first);
            if (r.height <= 1.4f * sside2 || r.width <= 1.4f * r.height) kept.push_back(r);
        }

        Cand cand;
        for (int i = 0; i < 4; ++i) {
            // np.round (half to even) in float32, clipped to the image.
            float x = exp_pts[i].x / static_cast<float>(pw) * static_cast<float>(orig_w);
            float y = exp_pts[i].y / static_cast<float>(ph) * static_cast<float>(orig_h);
            x = std::nearbyintf(x);
            y = std::nearbyintf(y);
            x = std::min(std::max(x, 0.f), static_cast<float>(orig_w));
            y = std::min(std::max(y, 0.f), static_cast<float>(orig_h));
            cand.pts[i] = cv::Point2f(x, y);
        }
        cand.score = score;
        cand.curved = false;
        cand.group = part.group;
        if (set_.upright && upright_box(part.cpts, distance, &cand.upright)) {
            cand.has_upright = true;
            for (cv::Point2f& p : cand.upright) {
                p.x = p.x / static_cast<float>(pw) * static_cast<float>(orig_w);
                p.y = p.y / static_cast<float>(ph) * static_cast<float>(orig_h);
            }
        }
        const std::vector<cv::Point2f>& cpts = part.cpts;
        const double max_fill = part.rescue ? 0.78 : set_.curved_ratio;
        if ((set_.curved || part.rescue) && max_fill > 0.0 && cpts.size() > 4) {
            std::vector<cv::Point2f> approx;
            const double clen = cv::arcLength(cpts, true);
            double eps = 0.01 * clen;
            // A long thin line needs an outline that is fine for its height, not for its length.
            if (part.rescue) eps = std::min(eps, 0.2 * 2.0 * cv::contourArea(cpts) / std::max(1.0, clen));
            cv::approxPolyDP(cpts, approx, std::max(0.5, eps), true);
            if (approx.size() > 4) {
                double parea = 0.0, pperim = 0.0;
                poly_area_perimeter_vec(approx, &parea, &pperim);
                cv::RotatedRect rr0 = cv::minAreaRect(approx);
                const double rect_area0 = static_cast<double>(rr0.size.width) *
                                          static_cast<double>(rr0.size.height);
                if (pperim > 1e-6 && rect_area0 > 1e-6 &&
                    parea / rect_area0 < max_fill) {
                    const double distance = parea * set_.unclip_ratio / pperim;
                    std::vector<cv::Point2f> epoly;
                    if (offset_polygon(approx, distance, &epoly) && epoly.size() > 4) {
                        std::vector<cv::Point2f> imgpoly;
                        imgpoly.reserve(epoly.size());
                        for (const cv::Point2f& p : epoly) {
                            float x = p.x / static_cast<float>(pw) * static_cast<float>(orig_w);
                            float y = p.y / static_cast<float>(ph) * static_cast<float>(orig_h);
                            x = std::nearbyintf(x);
                            y = std::nearbyintf(y);
                            x = std::min(std::max(x, 0.f), static_cast<float>(orig_w));
                            y = std::min(std::max(y, 0.f), static_cast<float>(orig_h));
                            const cv::Point2f q(x, y);
                            if (imgpoly.empty() ||
                                std::hypot(q.x - imgpoly.back().x, q.y - imgpoly.back().y) > 0.5f)
                                imgpoly.push_back(q);
                        }
                        if (imgpoly.size() > 1 &&
                            std::hypot(imgpoly.front().x - imgpoly.back().x,
                                       imgpoly.front().y - imgpoly.back().y) <= 0.5f)
                            imgpoly.pop_back();
                        if (imgpoly.size() > 4) {
                            double farea = 0.0, fperim = 0.0;
                            poly_area_perimeter_vec(imgpoly, &farea, &fperim);
                            cv::RotatedRect rr = cv::minAreaRect(imgpoly);
                            const double rect_area = static_cast<double>(rr.size.width) *
                                                     static_cast<double>(rr.size.height);
                            const float sside_poly =
                                std::min(rr.size.width, rr.size.height);
                            if (farea > 1e-6 && rect_area > 1e-6 &&
                                farea / rect_area < max_fill &&
                                sside_poly >= static_cast<float>(set_.min_size + 2)) {
                                cand.curved = true;
                                cand.poly = std::move(imgpoly);
                            }
                        }
                    }
                }
            }
        }
        if (part.rescue && !cand.curved) return;
        float min_x = cand.pts[0].x;
        float min_y = cand.pts[0].y;
        for (int i = 1; i < 4; ++i) {
            min_x = std::min(min_x, cand.pts[i].x);
            min_y = std::min(min_y, cand.pts[i].y);
        }
        // Python round() on the float64 value, then tuple ordering.
        cand.key_y = std::nearbyint(static_cast<double>(min_y) / 10.0);
        cand.key_x = min_x;
        cands.push_back(cand);
    };

    const int n = std::min(static_cast<int>(contours.size()), set_.max_candidates);
    for (int ci = 0; ci < n; ++ci) {
        std::vector<cv::Point2f> cpts;
        cpts.reserve(contours[ci].size());
        for (const cv::Point& p : contours[ci]) cpts.emplace_back(static_cast<float>(p.x),
                                                                 static_cast<float>(p.y));
        cv::Point2f pts[4];
        float sside = 0.f;
        order_min_area_box(cpts, pts, &sside);
        if (sside < static_cast<float>(set_.min_size)) {
            maybe_digit(contours[ci]);
            continue;
        }
        const float score = box_score_fast(data, pw, ph, pts);
        if (score < set_.box_thresh) {
            // A long curved line fills only a part of its box: the mean of the box is low although
            // the detector is sure of the line. Judge the outline instead.
            maybe_digit(contours[ci]);
            if (set_.curved_rescue <= 0.0 || cpts.size() < 5) continue;
            const double area = cv::contourArea(cpts), len = cv::arcLength(cpts, true);
            if (area < 1.0 || len * len < 24.0 * area) continue;  // under 4 times as long as high
            const float ps = polygon_score(data, pw, ph, contours[ci]);
            if (ps < static_cast<float>(set_.curved_rescue)) continue;
            Part part;
            part.cpts = std::move(cpts);
            for (int i = 0; i < 4; ++i) part.pts[i] = pts[i];
            part.score = ps;
            part.group = ci;
            part.rescue = true;
            add_cand(part);
            continue;
        }

        std::vector<Part> parts;
        bool did_cut = false;
        if (set_.valley_cut && cpts.size() >= 3) {
            const float wu = std::hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
            const float wv = std::hypot(pts[3].x - pts[0].x, pts[3].y - pts[0].y);
            const float mn = std::min(wu, wv), mx = std::max(wu, wv);
            const double aspect = mn > 1e-6f ? static_cast<double>(mx) / mn : 0.0;
            double ang = 0.0;
            if (wu >= wv) {
                ang = std::atan2(static_cast<double>(pts[1].y - pts[0].y),
                                 static_cast<double>(pts[1].x - pts[0].x)) * 180.0 / 3.141592653589793;
            } else {
                ang = std::atan2(static_cast<double>(pts[3].y - pts[0].y),
                                 static_cast<double>(pts[3].x - pts[0].x)) * 180.0 / 3.141592653589793;
            }
            ang = std::fmod(std::fabs(ang), 180.0);
            if (ang > 90.0) ang = 180.0 - ang;
            if (aspect > set_.valley_min_ar && ang <= set_.valley_max_angle) {
                float min_px = 1e30f, max_px = -1e30f;
                for (const auto& p : cpts) {
                    min_px = std::min(min_px, p.x);
                    max_px = std::max(max_px, p.x);
                }
                int x0 = 0;
                std::vector<float> prof =
                    polygon_column_profile(data, pw, ph, cpts, min_px, max_px, &x0);
                if (prof.size() > 3) {
                    if (prof.size() > 12) {
                        std::vector<float> sm(prof.size());
                        for (size_t i = 0; i < prof.size(); ++i) {
                            const float a = prof[i > 0 ? i - 1 : i];
                            const float b = prof[i];
                            const float c = prof[i + 1 < prof.size() ? i + 1 : i];
                            sm[i] = 0.25f * a + 0.5f * b + 0.25f * c;
                        }
                        prof.swap(sm);
                    }
                    const int lo = x0;
                    const int hi = x0 + static_cast<int>(prof.size()) - 1;
                    std::vector<int> cuts;
                    find_valley_cuts(lo, hi, prof, x0, set_.valley_depth,
                                     set_.valley_prom, set_.valley_min_w, &cuts);
                    if (!cuts.empty()) {
                        const double min_score =
                            std::max(static_cast<double>(set_.box_thresh), set_.valley_box_thresh);
                        std::vector<Part> cand_parts;
                        bool ok = true;
                        int prev_cut = -1;
                        for (size_t k = 0; k <= cuts.size(); ++k) {
                            const int cut = k < cuts.size() ? cuts[k] : -1;
                            std::vector<cv::Point2f> poly = cpts;
                            if (prev_cut >= 0)
                                poly = clip_poly_x(poly, prev_cut + 0.5, false);
                            if (cut >= 0) poly = clip_poly_x(poly, cut + 0.5, true);
                            if (poly.size() < 3) {
                                ok = false;
                                break;
                            }
                            Part part;
                            part.cpts = std::move(poly);
                            part.group = ci;
                            float s2 = 0.f;
                            order_min_area_box(part.cpts, part.pts, &s2);
                            if (s2 < static_cast<float>(set_.min_size)) {
                                ok = false;
                                break;
                            }
                            part.score = box_score_fast(data, pw, ph, part.pts);
                            if (part.score < min_score) {
                                ok = false;
                                break;
                            }
                            cand_parts.push_back(std::move(part));
                            prev_cut = cut;
                        }
                        if (ok && cand_parts.size() > 1) {
                            parts = std::move(cand_parts);
                            did_cut = true;
                        }
                    }
                }
            }
        }
        if (!did_cut) {
            Part part;
            part.cpts = cpts;
            for (int i = 0; i < 4; ++i) part.pts[i] = pts[i];
            part.score = score;
            part.group = ci;
            parts.push_back(std::move(part));
        }
        for (const Part& part : parts) {
            // Re-check the unclipped contour thresholds for cut parts.
            if (did_cut) {
                const float sc = box_score_fast(data, pw, ph, part.pts);
                if (sc < set_.box_thresh) continue;
            }
            add_cand(part);
        }
    }

    if (!small.empty() && small.size() <= 400) digits_beside_text(small, kept, set_.digits, &small);
    else small.clear();
    for (const cv::Rect2f& r : small) {
        Cand cand;
        const float kx = static_cast<float>(orig_w) / static_cast<float>(pw), ky = static_cast<float>(orig_h) / static_cast<float>(ph);
        const float x0 = std::max(0.f, r.x * kx), x1 = std::min(static_cast<float>(orig_w), (r.x + r.width) * kx);
        const float y0 = std::max(0.f, r.y * ky), y1 = std::min(static_cast<float>(orig_h), (r.y + r.height) * ky);
        cand.pts = {cv::Point2f(x0, y0), cv::Point2f(x1, y0), cv::Point2f(x1, y1), cv::Point2f(x0, y1)};
        cand.score = 0.f;
        cand.digits = true;
        cand.key_y = std::nearbyint(static_cast<double>(y0) / 10.0);
        cand.key_x = x0;
        cands.push_back(cand);
    }

    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.key_y != b.key_y) return a.key_y < b.key_y;
        return a.key_x < b.key_x;
    });

    boxes->clear();
    boxes->reserve(cands.size());
    for (const Cand& cand : cands) {
        DetBox box;
        box.pts = cand.pts;
        box.score = cand.score;
        box.curved = cand.curved;
        box.digits = cand.digits;
        box.group = cand.group;
        box.has_upright = cand.has_upright;
        box.upright = cand.upright;
        if (cand.curved) box.poly = cand.poly;
        boxes->push_back(box);
    }
    return true;
}

void join_tilted_boxes(std::vector<DetBox>* boxes, double gap) {
    const auto len = [](cv::Point2f a) { return std::hypot(static_cast<double>(a.x), static_cast<double>(a.y)); };
    // Extent of a box along the direction u and across it.
    struct Span { double a0, a1, c0, c1; };
    const auto span = [](const DetBox& b, cv::Point2d u) {
        Span s{1e30, -1e30, 1e30, -1e30};
        for (const cv::Point2f& p : b.pts) {
            const double a = p.x * u.x + p.y * u.y, c = p.y * u.x - p.x * u.y;
            s = {std::min(s.a0, a), std::max(s.a1, a), std::min(s.c0, c), std::max(s.c1, c)};
        }
        return s;
    };
    for (bool again = true; again;) {
        again = false;
        for (size_t i = 0; i < boxes->size() && !again; ++i) {
            DetBox& b = (*boxes)[i];
            cv::Point2f e = b.pts[1] - b.pts[0], f = b.pts[3] - b.pts[0];
            if (len(f) > len(e)) std::swap(e, f);
            const double w = len(e), h = std::max(1.0, len(f));
            if (w < 1.2 * h) continue;  // too short to show a direction
            if (b.curved && w > 4.0 * h) continue;  // short boxes count as curved for their rough outline
            const double angle = std::fabs(std::atan2(std::fabs(e.y), std::fabs(e.x))) * 180.0 / CV_PI;
            if (angle < 15.0 || angle > 75.0) continue;
            const cv::Point2d u(e.x / w, e.y / w);
            const Span s = span(b, u);
            for (size_t j = 0; j < boxes->size(); ++j) {
                const DetBox& o = (*boxes)[j];
                if (j == i) continue;
                cv::Point2f oe = o.pts[1] - o.pts[0], of = o.pts[3] - o.pts[0];
                if (len(of) > len(oe)) std::swap(oe, of);
                const double ow = len(oe), oh = std::max(1.0, len(of));
                if (ow > w || (o.curved && ow > 4.0 * oh)) continue;  // the longer one gives the direction
                if (ow >= 1.8 * oh && std::fabs(oe.x * u.y - oe.y * u.x) > 0.17 * ow) continue;
                Span t = span(o, u);
                if (ow < 1.8 * oh) {
                    // A short box ("°C") often lies level: its reach along the line is about its longer side.
                    const double m = 0.5 * (t.a0 + t.a1);
                    t.a0 = m - 0.5 * ow;
                    t.a1 = m + 0.5 * ow;
                }
                if (oh < 0.7 * h || oh > 1.45 * h) continue;
                if (std::fabs(0.5 * (t.c0 + t.c1) - 0.5 * (s.c0 + s.c1)) > 0.3 * h) continue;
                const double g = std::max(t.a0 - s.a1, s.a0 - t.a1);
                if (g < -0.5 * std::min(h, oh) || g > gap * h) continue;
                const double a0 = std::min(s.a0, t.a0), a1 = std::max(s.a1, t.a1);
                const auto at = [&](double a, double c) {
                    return cv::Point2f(static_cast<float>(a * u.x - c * u.y), static_cast<float>(a * u.y + c * u.x));
                };
                const std::vector<cv::Point2f> all = {at(a0, s.c0), at(a1, s.c0), at(a1, s.c1), at(a0, s.c1)};
                cv::Point2f q[4];
                float side = 0.f;
                order_min_area_box(all, q, &side);
                std::copy(q, q + 4, b.pts.begin());
                b.score = std::min(b.score, o.score);
                b.poly.clear();
                b.curved = false;
                b.has_upright = b.has_upright && upright_box(all, 0.0, &b.upright);
                boxes->erase(boxes->begin() + static_cast<std::ptrdiff_t>(j));
                again = true;
                break;
            }
        }
    }
}

}  // namespace quesel_ocr
