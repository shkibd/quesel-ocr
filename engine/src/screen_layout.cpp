#include "screen_layout.h"

#include <algorithm>
#include <cmath>

#include "collapse_map.h"
#include "cv_compat.h"
#include "util.h"
namespace quesel_ocr {

double flat_share(const cv::Mat& bgr) {
    const int sy = std::max(1, bgr.rows / 256), sx = std::max(1, bgr.cols / 256);
    std::array<int, 256> h{};
    int n = 0;
    for (int y = 0; y < bgr.rows; y += sy) {
        const uchar* p = bgr.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; x += sx, ++n)
            ++h[static_cast<size_t>((29 * p[3 * x] + 150 * p[3 * x + 1] + 77 * p[3 * x + 2]) >> 8)];
    }
    int best = 0;
    for (int c = 0; c < 256; ++c) {
        int s = 0;
        for (int k = std::max(0, c - 12); k <= std::min(255, c + 12); ++k) s += h[static_cast<size_t>(k)];
        best = std::max(best, s);
    }
    return n ? static_cast<double>(best) / n : 0.0;
}

std::vector<char> uniform_rows(const cv::Mat& bgr, int tol) {
    const int h = bgr.rows, w = bgr.cols;
    std::vector<char> uni(static_cast<size_t>(h), 0);
    for (int y = 0; y < h; ++y) {
        const uchar* r = bgr.ptr<uchar>(y);
        const int b0 = r[0], g0 = r[1], r0 = r[2];
        bool u = true;
        for (int x = 1; x < w && u; ++x) {
            const uchar* q = r + 3 * x;
            u = std::abs(q[0] - b0) <= tol && std::abs(q[1] - g0) <= tol && std::abs(q[2] - r0) <= tol;
        }
        uni[static_cast<size_t>(y)] = u;
    }
    return uni;
}

void collapse_uniform_bands(const cv::Mat& bgr, int min_band, int keep, int tol, cv::Mat* out,
                            std::vector<int>* kept, bool* any_band) {
    kept->clear();
    *any_band = false;
    const int h = bgr.rows, w = bgr.cols;
    if (h < 2 || w < 1 || min_band <= keep) return;
    const std::vector<char> uni = uniform_rows(bgr, tol);
    std::vector<int> rows;
    rows.reserve(static_cast<size_t>(h));
    for (int y = 0; y < h;) {
        if (!uni[static_cast<size_t>(y)]) {
            rows.push_back(y++);
            continue;
        }
        int e = y;
        while (e < h && uni[static_cast<size_t>(e)]) ++e;
        const int len = e - y;
        if (len >= min_band) {
            *any_band = true;
            const int head = keep / 2, tail = keep - head;
            for (int k = 0; k < head; ++k) rows.push_back(y + k);
            for (int k = len - tail; k < len; ++k) rows.push_back(y + k);
        } else {
            for (int k = y; k < e; ++k) rows.push_back(k);
        }
        y = e;
    }
    if (static_cast<double>(rows.size()) > 0.9 * h) return;
    out->create(static_cast<int>(rows.size()), w, bgr.type());
    for (size_t i = 0; i < rows.size(); ++i)
        std::memcpy(out->ptr<uchar>(static_cast<int>(i)), bgr.ptr<uchar>(rows[i]),
                    static_cast<size_t>(w) * 3);
    *kept = std::move(rows);
}

bool has_uniform_run(const cv::Mat& bgr, int min_band, int tol) {
    int run = 0;
    for (char u : uniform_rows(bgr, tol)) {
        run = u ? run + 1 : 0;
        if (run >= min_band) return true;
    }
    return false;
}

bool line_uniform(const cv::Mat& m, bool row, int at, int from, int to, int tol) {
    if (to <= from) return true;
    const uchar* p0 = row ? m.ptr<uchar>(at) + 3 * from : m.ptr<uchar>(from) + 3 * at;
    const int b0 = p0[0], g0 = p0[1], r0 = p0[2];
    int i = from + 1;
    if (row) {
        uchar lo[48], hi[48];
        for (int k = 0; k < 48; ++k) {
            const int c = k % 3 == 0 ? b0 : k % 3 == 1 ? g0 : r0;
            lo[k] = static_cast<uchar>(std::max(0, c - tol));
            hi[k] = static_cast<uchar>(std::min(255, c + tol));
        }
        const uchar* q = p0 + 3;
        for (; i + 16 <= to; i += 16, q += 48) {
            int bad = 0;
            for (int k = 0; k < 48; ++k) bad |= (q[k] < lo[k]) | (q[k] > hi[k]);
            if (bad) return false;
        }
    }
    const size_t stride = row ? 3 : m.step[0];
    const uchar* q = p0 + stride * static_cast<size_t>(i - from - 1);
    for (; i < to; ++i) {
        q += stride;
        if (std::abs(q[0] - b0) > tol || std::abs(q[1] - g0) > tol || std::abs(q[2] - r0) > tol)
            return false;
    }
    return true;
}

std::vector<char> col_uniform(const cv::Mat& m, const cv::Rect& r, int tol) {
    std::vector<char> u(static_cast<size_t>(std::max(r.width, 0)), 1);
    if (r.height < 2 || u.empty()) return u;
    const uchar* p0 = m.ptr<uchar>(r.y) + 3 * r.x;
    const size_t w = u.size(), n = (w + 15) / 16;
    std::vector<uchar> lim(n * 144, 0);  // per strip: lowest and highest value allowed, columns that broke it
    std::vector<int> live(n);
    for (size_t s = 0; s < n; ++s) {
        live[s] = static_cast<int>(s);
        uchar* a = lim.data() + 144 * s;
        for (size_t k = 0; k < 48; ++k) {
            const size_t i = 48 * s + k;
            a[k] = i < 3 * w ? static_cast<uchar>(std::max(0, p0[i] - tol)) : 0;
            a[48 + k] = i < 3 * w ? static_cast<uchar>(std::min(255, p0[i] + tol)) : 255;
            a[96 + k] = i >= 3 * w;
        }
    }
    const size_t tail = 3 * w - 48 * (n - 1);
    for (int y = r.y + 1; y < r.y + r.height && !live.empty(); ++y) {
        const uchar* q = m.ptr<uchar>(y) + 3 * r.x;
        const bool check = (y - r.y) % 8 == 0;
        size_t kept = 0;
        for (const int s : live) {
            uchar tmp[48] = {0};
            const uchar* v = q + 48 * static_cast<size_t>(s);
            if (static_cast<size_t>(s) + 1 == n && tail < 48) {
                std::copy(v, v + tail, tmp);
                v = tmp;
            }
            uchar* a = lim.data() + 144 * static_cast<size_t>(s);
            uchar bad[48];
            for (int k = 0; k < 48; ++k) bad[k] = static_cast<uchar>(a[96 + k] | (v[k] < a[k]) | (v[k] > a[48 + k]));
            std::copy(bad, bad + 48, a + 96);
            if (!check) continue;
            int left = 0;
            for (int k = 0; k < 48; k += 3) left |= !(bad[k] | bad[k + 1] | bad[k + 2]);
            if (left) live[kept++] = s;
        }
        if (check) live.resize(kept);
    }
    for (size_t i = 0; i < w; ++i) {
        const uchar* b = lim.data() + 144 * (i / 16) + 96 + 3 * (i % 16);
        u[i] = !(b[0] | b[1] | b[2]);
    }
    return u;
}

bool frame_inner(const cv::Mat& m, const cv::Rect& r, int tol, cv::Rect* inner) {
    if (r.width < 96 || r.height < 96) return false;
    auto far = [](const uchar* a, const uchar* b) {
        return std::abs(a[0] - b[0]) > 24 || std::abs(a[1] - b[1]) > 24 || std::abs(a[2] - b[2]) > 24;
    };
    int t[4];  // top, bottom, left, right
    for (int side = 0; side < 4; ++side) {
        const bool row = side < 2;
        const int len = row ? r.width : r.height;
        const int from = (row ? r.x : r.y) + len / 5, to = (row ? r.x : r.y) + len * 4 / 5;
        auto at = [&](int d) {  // line d pixels in from this side
            return side == 0 ? r.y + d : side == 1 ? r.y + r.height - 1 - d : side == 2 ? r.x + d : r.x + r.width - 1 - d;
        };
        auto px = [&](int d) {
            return row ? m.ptr<uchar>(at(d)) + 3 * from : m.ptr<uchar>(from) + 3 * at(d);
        };
        t[side] = 0;
        if (!line_uniform(m, row, at(0), from, to, tol)) return false;
        const uchar* c = px(0);
        int k = 1;
        while (k <= 6 && line_uniform(m, row, at(k), from, to, tol) && !far(px(k), c)) ++k;
        if (k > 6) return false;  // edge colour continues: no thin outline
        for (int j = k; j < k + 8; ++j)
            if (!line_uniform(m, row, at(j), from, to, tol) || !far(px(j), c) || far(px(j), px(k))) return false;
        t[side] = k;
    }
    *inner = cv::Rect(r.x + t[2], r.y + t[0], r.width - t[2] - t[3], r.height - t[0] - t[1]);
    return true;
}

void xy_cut(const cv::Mat& m, cv::Rect r, int tol, int gap, int depth, bool rows_first,
            std::vector<cv::Rect>* out) {
    // trim uniform margins
    while (r.height > 0 && line_uniform(m, true, r.y, r.x, r.x + r.width, tol)) { ++r.y; --r.height; }
    while (r.height > 0 && line_uniform(m, true, r.y + r.height - 1, r.x, r.x + r.width, tol)) --r.height;
    if (r.width < 8 || r.height < 8) return;  // (also: nothing left, no row to read below)
    std::vector<char> cu = col_uniform(m, r, tol);
    int c0 = 0, c1 = r.width;
    while (c0 < c1 && cu[static_cast<size_t>(c0)]) ++c0;
    while (c1 > c0 && cu[static_cast<size_t>(c1 - 1)]) --c1;
    r.x += c0;
    r.width = c1 - c0;
    if (r.width < 8) return;
    cv::Rect in;
    if (depth > 0 && frame_inner(m, r, tol, &in)) {
        // Inside an outline: trim the padding, ignoring the M pixels at both ends of each line
        // (rounded corners), then cut the content as usual.
        const int M = std::min(48, std::min(in.width, in.height) / 4);
        while (in.height > 2 * M + 8 && line_uniform(m, true, in.y, in.x + M, in.x + in.width - M, tol)) { ++in.y; --in.height; }
        while (in.height > 2 * M + 8 && line_uniform(m, true, in.y + in.height - 1, in.x + M, in.x + in.width - M, tol)) --in.height;
        const std::vector<char> ci = col_uniform(m, cv::Rect(in.x, in.y + M, in.width, in.height - 2 * M), tol);
        int a = 0, b = in.width;
        while (b - a > 2 * M + 8 && ci[static_cast<size_t>(a)]) ++a;
        while (b - a > 2 * M + 8 && ci[static_cast<size_t>(b - 1)]) --b;
        in.x += a;
        in.width = b - a;
        xy_cut(m, in, tol, gap, depth - 1, rows_first, out);
        return;
    }
    if (depth > 0) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool rows = (pass == 0) == rows_first;
            const int n = rows ? r.height : r.width;
            std::vector<std::pair<int, int>> segs;
            int start = 0, run = 0;
            for (int i = 0; i < n; ++i) {
                const bool u = rows ? line_uniform(m, true, r.y + i, r.x, r.x + r.width, tol)
                                    : cu[static_cast<size_t>(c0 + i)] != 0;
                if (u) {
                    ++run;
                } else {
                    if (run >= gap && i - run > start) {
                        segs.push_back({start, i - run});
                        start = i;
                    }
                    run = 0;
                }
            }
            if (segs.empty()) continue;
            segs.push_back({start, n});
            for (const auto& s : segs) {
                cv::Rect sub = rows ? cv::Rect(r.x, r.y + s.first, r.width, s.second - s.first)
                                    : cv::Rect(r.x + s.first, r.y, s.second - s.first, r.height);
                xy_cut(m, sub, tol, gap, depth - 1, !rows, out);
            }
            return;
        }
    }
    out->push_back(r);
}

bool picture_block(const cv::Mat& m, const cv::Rect& r) {
    const int step = std::max(2, std::min(r.width, r.height) / 64);
    std::vector<int> hist(4096, 0);
    std::vector<cv::Vec3b> px;
    for (int y = r.y; y < r.y + r.height; y += step)
        for (int x = r.x; x < r.x + r.width; x += step) {
            const cv::Vec3b v = m.at<cv::Vec3b>(y, x);
            px.push_back(v);
            ++hist[(v[0] >> 4) << 8 | (v[1] >> 4) << 4 | (v[2] >> 4)];
        }
    if (px.empty()) return false;
    const int mode = static_cast<int>(std::max_element(hist.begin(), hist.end()) - hist.begin());
    const cv::Vec3b mc(static_cast<uchar>(((mode >> 8) << 4) + 8), static_cast<uchar>((((mode >> 4) & 15) << 4) + 8),
                       static_cast<uchar>(((mode & 15) << 4) + 8));
    auto far = [](const cv::Vec3b& a, const cv::Vec3b& b) {
        return std::abs(a[0] - b[0]) > 24 || std::abs(a[1] - b[1]) > 24 || std::abs(a[2] - b[2]) > 24;
    };
    const int cy = r.y + r.height / 2, cx = r.x + r.width / 2;
    cv::Vec3b out;
    if (r.x > 0) out = m.at<cv::Vec3b>(cy, r.x - 1);
    else if (r.y > 0) out = m.at<cv::Vec3b>(r.y - 1, cx);
    else if (r.x + r.width < m.cols) out = m.at<cv::Vec3b>(cy, r.x + r.width);
    else if (r.y + r.height < m.rows) out = m.at<cv::Vec3b>(r.y + r.height, cx);
    else return false;
    if (far(mc, out)) return true;
    size_t ink = 0;
    for (const cv::Vec3b& v : px) ink += far(v, mc) ? 1 : 0;
    return static_cast<double>(ink) >= 0.45 * static_cast<double>(px.size());
}

void uncollapse_boxes(const std::vector<int>& kept, int keep, std::vector<DetBox>* boxes) {
    if (kept.size() < 2) return;
    for (DetBox& b : *boxes) {
        float cy = 0.f;
        for (const cv::Point2f& p : b.pts) cy += 0.25f * p.y;
        for (cv::Point2f& p : b.pts) p.y = uncollapse_y(kept, keep, p.y, cy);
        for (cv::Point2f& p : b.poly) p.y = uncollapse_y(kept, keep, p.y, cy);
        for (cv::Point2f& p : b.upright) p.y = uncollapse_y(kept, keep, p.y, cy);
    }
}

}  // namespace quesel_ocr
