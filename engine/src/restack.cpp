#include "restack.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "cv_compat.h"

namespace quesel_ocr {

namespace {

std::array<double, 9> mat_mul(const std::array<double, 9>& a,
                              const std::array<double, 9>& b) {
    std::array<double, 9> r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double v = 0.0;
            for (int k = 0; k < 3; ++k)
                v += a[static_cast<size_t>(i * 3 + k)] *
                     b[static_cast<size_t>(k * 3 + j)];
            r[static_cast<size_t>(i * 3 + j)] = v;
        }
    }
    return r;
}

Point map_point(const std::array<double, 9>& m, double x, double y) {
    const double w = m[6] * x + m[7] * y + m[8];
    const double iw = (std::abs(w) > 1e-12) ? (1.0 / w) : 1.0;
    Point p;
    p.x = static_cast<float>((m[0] * x + m[1] * y + m[2]) * iw);
    p.y = static_cast<float>((m[3] * x + m[4] * y + m[5]) * iw);
    return p;
}

// Histogram median of 256-bin values.
int hist_median(const std::array<int, 256>& hist, int total) {
    if (total <= 0) return 0;
    const int half = total / 2;
    int acc = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[static_cast<size_t>(v)];
        if (acc > half) return v;
    }
    return 255;
}

struct BorderStats {
    cv::Scalar color{0, 0, 0, 0};  // median BGR of the border ring
    int noise = 0;                 // median max-channel distance to `color`
};

void border_stats(const cv::Mat& bgr, BorderStats* out) {
    const int bw = std::clamp(std::min(bgr.cols, bgr.rows) / 25, 1, 4);
    std::array<int, 256> hb{}, hg{}, hr{}, hd{};
    int n = 0;
    for (int y = 0; y < bgr.rows; ++y) {
        const bool edge_y = y < bw || y >= bgr.rows - bw;
        const uchar* row = bgr.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            if (!edge_y && x >= bw && x < bgr.cols - bw) continue;
            const int b = row[x * 3 + 0];
            const int g = row[x * 3 + 1];
            const int r = row[x * 3 + 2];
            ++hb[static_cast<size_t>(b)];
            ++hg[static_cast<size_t>(g)];
            ++hr[static_cast<size_t>(r)];
            ++n;
        }
        if (edge_y) {
            // Whole row belongs to the ring; no need to walk the centre.
            continue;
        }
    }
    BorderStats st;
    if (n == 0) {
        *out = st;
        return;
    }
    const int mb = hist_median(hb, n);
    const int mg = hist_median(hg, n);
    const int mr = hist_median(hr, n);
    st.color = cv::Scalar(mb, mg, mr, 0);
    // Second pass for the distance median.
    for (int y = 0; y < bgr.rows; ++y) {
        const bool edge_y = y < bw || y >= bgr.rows - bw;
        const uchar* row = bgr.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            if (!edge_y && x >= bw && x < bgr.cols - bw) continue;
            const int d = std::max({std::abs(row[x * 3 + 0] - mb),
                                    std::abs(row[x * 3 + 1] - mg),
                                    std::abs(row[x * 3 + 2] - mr)});
            ++hd[static_cast<size_t>(std::min(255, d))];
        }
    }
    st.noise = hist_median(hd, n);
    *out = st;
}

// Per-row ink count of the upright column, relative to the border colour.
void ink_projection(const cv::Mat& bgr, std::vector<int>* projection) {
    BorderStats st;
    border_stats(bgr, &st);
    const int thresh = std::clamp(20 + 3 * st.noise, 25, 90);
    const int mb = static_cast<int>(st.color[0]);
    const int mg = static_cast<int>(st.color[1]);
    const int mr = static_cast<int>(st.color[2]);
    const int h = bgr.rows;
    const int w = bgr.cols;
    std::vector<int> raw(static_cast<size_t>(h), 0);
    for (int y = 0; y < h; ++y) {
        const uchar* row = bgr.ptr<uchar>(y);
        int n = 0;
        for (int x = 1; x < w - 1; ++x) {
            const int d = std::max({std::abs(row[x * 3 + 0] - mb),
                                    std::abs(row[x * 3 + 1] - mg),
                                    std::abs(row[x * 3 + 2] - mr)});
            if (d > thresh) ++n;
        }
        raw[static_cast<size_t>(y)] = n;
    }
    projection->assign(static_cast<size_t>(h), 0);
    for (int y = 0; y < h; ++y) {
        int sum = raw[static_cast<size_t>(y)];
        int cnt = 1;
        if (y > 0) {
            sum += raw[static_cast<size_t>(y - 1)];
            ++cnt;
        }
        if (y + 1 < h) {
            sum += raw[static_cast<size_t>(y + 1)];
            ++cnt;
        }
        (*projection)[static_cast<size_t>(y)] =
            static_cast<int>(std::lround(static_cast<double>(sum) / cnt));
    }
}

// Cell boundaries (rows) with a DP: every cell height stays in
// [min_cell*w, max_cell*w]; cutting through ink and cell heights differing from
// the column width cost, so cuts snap to valleys and fall back to near-square
// cells when the projection has no clear valleys.
bool choose_cells(const std::vector<int>& p, int w, const RestackParams& params,
                  std::vector<int>* cuts) {
    const int h = static_cast<int>(p.size());
    const int hmin = std::max(3, static_cast<int>(std::lround(params.min_cell * w)));
    const int hmax = std::max(hmin + 1, static_cast<int>(std::lround(params.max_cell * w)));
    if (h < 2 * hmin) return false;
    double ink_sum = 0.0;
    int ink_n = 0;
    for (int v : p) {
        if (v > 0) {
            ink_sum += v;
            ++ink_n;
        }
    }
    const double ink_ref = ink_n > 0 ? ink_sum / ink_n : static_cast<double>(w);
    const double valley_ref = std::max(1.0, params.valley_frac * ink_ref);
    std::vector<double> cut_cost(static_cast<size_t>(h) + 1, 0.0);
    for (int y = 1; y < h; ++y)
        cut_cost[static_cast<size_t>(y)] =
            std::clamp(static_cast<double>(p[static_cast<size_t>(y)]) / valley_ref, 0.0, 1.0);
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dp(static_cast<size_t>(h) + 1, inf);
    std::vector<int> from(static_cast<size_t>(h) + 1, -1);
    dp[0] = 0.0;
    for (int y = 1; y <= h; ++y) {
        const int lo = std::max(0, y - hmax);
        const int hi = y - hmin;
        for (int x = lo; x <= hi; ++x) {
            const double base = dp[static_cast<size_t>(x)];
            if (!std::isfinite(base)) continue;
            const double dev = static_cast<double>(y - x) / w - params.target;
            const double cost = base + params.valley_weight * cut_cost[static_cast<size_t>(y)] +
                                params.height_weight * dev * dev;
            if (cost < dp[static_cast<size_t>(y)]) {
                dp[static_cast<size_t>(y)] = cost;
                from[static_cast<size_t>(y)] = x;
            }
        }
    }
    if (!std::isfinite(dp[static_cast<size_t>(h)])) return false;
    std::vector<int> rev;
    int y = h;
    while (y > 0) {
        rev.push_back(y);
        y = from[static_cast<size_t>(y)];
        if (y < 0) return false;
    }
    std::reverse(rev.begin(), rev.end());
    cuts->assign(1, 0);
    cuts->insert(cuts->end(), rev.begin(), rev.end());
    return true;
}

void put_band(cv::Mat* row, const cv::Mat& upright, int y0, int y1, int x, int w,
              int off) {
    const int bh = y1 - y0;
    if (bh <= 0 || w <= 0 || off < 0 || off + bh > row->rows) return;
    cv::Mat dst = row->rowRange(off, off + bh).colRange(x, x + w);
    if (w == upright.cols) {
        upright.rowRange(y0, y1).copyTo(dst);
        return;
    }
    cv::Mat band = upright.rowRange(y0, y1);
    cv::Mat scaled;
    resize_u8(band, scaled, cv::Size(w, bh), cv::INTER_AREA);
    scaled.copyTo(dst);
}

}  // namespace

RestackResult make_tall_restack(const cv::Mat& rotated_crop,
                                const std::array<double, 9>& crop_to_image,
                                const RestackParams& params) {
    RestackResult out;
    if (rotated_crop.empty() || rotated_crop.type() != CV_8UC3) return out;
    if (rotated_crop.cols < 8 || rotated_crop.rows < 8) return out;

    // The pipeline rotated the upright column 90 degrees CCW; rotate it back.
    cv::Mat upright;
    cv::rotate(rotated_crop, upright, cv::ROTATE_90_CLOCKWISE);
    const int w = upright.cols;
    const int h = upright.rows;
    if (w < 6 || h < 8) return out;

    std::vector<int> proj;
    ink_projection(upright, &proj);
    long long ink = 0;
    for (int v : proj) ink += v;
    if (ink < 5) return out;

    std::vector<int> cuts;
    if (!choose_cells(proj, w, params, &cuts)) return out;
    const int n = static_cast<int>(cuts.size()) - 1;
    if (n < 2) return out;

    // Row canvas: cells keep their width, small gaps between them, background
    // from the column border so the reader sees a uniform canvas.
    const BorderStats st = [&] {
        BorderStats s;
        border_stats(upright, &s);
        return s;
    }();
    int row_h = 0;
    for (int k = 0; k < n; ++k)
        row_h = std::max(row_h, cuts[static_cast<size_t>(k + 1)] - cuts[static_cast<size_t>(k)]);
    const int gap = std::max(params.gap_min,
                             static_cast<int>(std::lround(params.gap_frac * w)));
    long long raw_w = static_cast<long long>(n) * w + static_cast<long long>(n - 1) * gap;
    const double scale =
        raw_w > params.max_row_width
            ? static_cast<double>(params.max_row_width) / static_cast<double>(raw_w)
            : 1.0;
    const int cell_w = std::max(1, static_cast<int>(std::lround(w * scale)));
    const int gap_px = std::max(1, static_cast<int>(std::lround(gap * scale)));
    const int row_w = n * cell_w + (n - 1) * gap_px;
    if (row_w < 2 || row_h < 2) return out;

    out.row = cv::Mat(row_h, row_w, CV_8UC3, st.color);
    out.cells.clear();
    out.cells.reserve(static_cast<size_t>(n));

    // Upright -> rotated crop: x_r = y_u, y_r = (rotated rows - 1) - x_u.
    const double hr = static_cast<double>(rotated_crop.rows);
    const std::array<double, 9> u2c = {0.0, 1.0, 0.0, -1.0, 0.0, hr - 1.0, 0.0, 0.0, 1.0};
    const std::array<double, 9> u2i = mat_mul(crop_to_image, u2c);

    for (int k = 0; k < n; ++k) {
        const int y0 = cuts[static_cast<size_t>(k)];
        const int y1 = cuts[static_cast<size_t>(k + 1)];
        const int x = k * (cell_w + gap_px);
        const int off = (row_h - (y1 - y0)) / 2;
        put_band(&out.row, upright, y0, y1, x, cell_w, off);
        CtcCell c;
        c.x0 = x;
        c.x1 = x + cell_w;
        c.quad[0] = map_point(u2i, 0.0, y0);
        c.quad[1] = map_point(u2i, static_cast<double>(w), y0);
        c.quad[2] = map_point(u2i, static_cast<double>(w), y1);
        c.quad[3] = map_point(u2i, 0.0, y1);
        out.cells.push_back(c);
    }
    out.n_cells = n;
    out.ok = true;
    return out;
}

PolarityInfo analyse_polarity(const cv::Mat& crop, double sat_thresh,
                              double border_diff) {
    PolarityInfo out;
    if (crop.empty() || crop.type() != CV_8UC3) return out;
    const int bw = std::clamp(std::min(crop.cols, crop.rows) / 25, 1, 4);
    cv::Mat gray;
    cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    double border_sum = 0.0, centre_sum = 0.0;
    long long border_n = 0, centre_n = 0;
    const int cx0 = crop.cols / 5, cx1 = crop.cols - crop.cols / 5;
    const int cy0 = crop.rows / 5, cy1 = crop.rows - crop.rows / 5;
    for (int y = 0; y < crop.rows; ++y) {
        const uchar* row = gray.ptr<uchar>(y);
        const bool edge_y = y < bw || y >= crop.rows - bw;
        for (int x = 0; x < crop.cols; ++x) {
            const bool border = edge_y || x < bw || x >= crop.cols - bw;
            if (border) {
                border_sum += row[x];
                ++border_n;
            }
            if (x >= cx0 && x < cx1 && y >= cy0 && y < cy1) {
                centre_sum += row[x];
                ++centre_n;
            }
        }
    }
    if (border_n == 0 || centre_n == 0) return out;
    out.border_luma = border_sum / static_cast<double>(border_n);
    out.centre_luma = centre_sum / static_cast<double>(centre_n);
    cv::Mat hsv;
    cv::cvtColor(crop, hsv, cv::COLOR_BGR2HSV);
    std::array<int, 256> hs{};
    for (int y = 0; y < hsv.rows; ++y) {
        const uchar* row = hsv.ptr<uchar>(y);
        for (int x = 0; x < hsv.cols; ++x) ++hs[row[x * 3 + 1]];
    }
    out.saturation = hist_median(hs, hsv.rows * hsv.cols) / 255.0;
    out.dark_bg = out.centre_luma - out.border_luma > border_diff * 255.0;
    out.saturated = out.saturation >= sat_thresh;
    out.ok = true;
    return out;
}

cv::Mat make_inverted(const cv::Mat& crop) {
    cv::Mat out;
    if (crop.empty()) return out;
    cv::bitwise_not(crop, out);
    return out;
}

cv::Mat make_gray_stretch(const cv::Mat& crop) {
    cv::Mat out;
    if (crop.empty() || crop.type() != CV_8UC3) return out;
    cv::Mat gray;
    cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    std::array<int, 256> hist{};
    for (int y = 0; y < gray.rows; ++y) {
        const uchar* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) ++hist[row[x]];
    }
    const int total = gray.rows * gray.cols;
    // 2nd and 98th percentile.
    int lo_v = 0, hi_v = 255, acc = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[static_cast<size_t>(v)];
        if (acc * 50 >= total) {
            lo_v = v;
            break;
        }
    }
    acc = 0;
    for (int v = 255; v >= 0; --v) {
        acc += hist[static_cast<size_t>(v)];
        if (acc * 50 >= total) {
            hi_v = v;
            break;
        }
    }
    if (hi_v - lo_v < 8) {
        cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
        return out;
    }
    cv::Mat lut(1, 256, CV_8U);
    for (int v = 0; v < 256; ++v) {
        const int s = (v - lo_v) * 255 / (hi_v - lo_v);
        lut.at<uchar>(0, v) = static_cast<uchar>(std::clamp(s, 0, 255));
    }
    cv::Mat stretched;
    cv::LUT(gray, lut, stretched);
    cv::cvtColor(stretched, out, cv::COLOR_GRAY2BGR);
    return out;
}

}  // namespace quesel_ocr
