#include "missed_text.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace quesel_ocr {

double box_height(const DetBox& b) {
    return std::min(std::hypot(b.pts[0].x - b.pts[1].x, b.pts[0].y - b.pts[1].y),
                    std::hypot(b.pts[1].x - b.pts[2].x, b.pts[1].y - b.pts[2].y));
}

// One line as tall as the box changes between ink and ground about 4 to 8 times per box height
// along a row; k joined lines k times as often.
bool joined_lines(const cv::Mat& m, const DetBox& b) {
    if (box_height(b) <= 64.0) return false;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (const cv::Point2f& p : b.pts) {
        x0 = std::min(x0, p.x);
        y0 = std::min(y0, p.y);
        x1 = std::max(x1, p.x);
        y1 = std::max(y1, p.y);
    }
    const cv::Rect r = cv::Rect(static_cast<int>(x0), static_cast<int>(y0), static_cast<int>(x1 - x0),
                                static_cast<int>(y1 - y0)) & cv::Rect(0, 0, m.cols, m.rows);
    if (r.width < 32 || r.height < 32) return false;
    size_t steps = 0, rows = 0;
    for (int y = r.y; y < r.y + r.height; y += 4, ++rows) {
        const uchar* p = m.ptr<uchar>(y) + 3 * r.x + 1;
        int run = 0;  // sign of the last strong step
        for (int x = 2; x < r.width; x += 2) {
            const int d = p[3 * x] - p[3 * (x - 2)];
            const int g = d > 40 ? 1 : d < -40 ? -1 : 0;
            if (g && g != run) {
                ++steps;
                run = g;
            }
        }
    }
    return static_cast<double>(steps) / static_cast<double>(rows) > 16.0 * r.width / r.height;
}

std::vector<InkRegion> missed_ink(const cv::Mat& m, const std::vector<DetBox>& boxes, int min_edges) {
    const int w = m.cols / 2, h = m.rows / 2, cw = w / 8, ch = h / 8;
    std::vector<InkRegion> out;
    if (cw < 4 || ch < 4) return out;
    cv::Mat cover = cv::Mat::zeros(h, w, CV_8UC1);
    for (const DetBox& b : boxes) {
        if (joined_lines(m, b)) continue;
        std::vector<cv::Point> q;
        for (const cv::Point2f& p : b.pts)
            q.emplace_back(static_cast<int>(std::lround(p.x * 0.5f)), static_cast<int>(std::lround(p.y * 0.5f)));
        cv::fillConvexPoly(cover, q, cv::Scalar(255));
    }
    std::vector<int> edges(static_cast<size_t>(cw) * static_cast<size_t>(ch), 0);
    std::vector<uchar> g(static_cast<size_t>(w)), e(static_cast<size_t>(w));
    for (int y = 0; y < ch * 8; ++y) {
        const uchar* p = m.ptr<uchar>(2 * y);
        const uchar* c = cover.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) g[static_cast<size_t>(x)] = static_cast<uchar>((p[6 * x] + 2 * p[6 * x + 1] + p[6 * x + 2]) >> 2);
        for (int x = 0; x + 1 < w; ++x) {
            const int d = g[static_cast<size_t>(x)] - g[static_cast<size_t>(x) + 1];
            e[static_cast<size_t>(x)] = static_cast<uchar>((d > 40) | (d < -40)) & static_cast<uchar>(c[x] == 0);
        }
        int* row = edges.data() + static_cast<size_t>(y / 8) * static_cast<size_t>(cw);
        for (int k = 0; k < cw; ++k) {
            int n = 0;
            for (int x = 0; x < 8; ++x) n += e[static_cast<size_t>(8 * k + x)];
            row[k] += n;
        }
    }
    cv::Mat cells(ch, cw, CV_8UC1);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x)
            cells.at<uchar>(y, x) = edges[static_cast<size_t>(y) * static_cast<size_t>(cw) + static_cast<size_t>(x)] >= min_edges;
    std::vector<cv::Point> todo;
    for (int y0 = 0; y0 < ch; ++y0)
        for (int x0 = 0; x0 < cw; ++x0) {
            if (cells.at<uchar>(y0, x0) != 1) continue;
            int n = 0, xa = x0, xb = x0, ya = y0, yb = y0;
            cells.at<uchar>(y0, x0) = 2;
            todo.assign(1, cv::Point(x0, y0));
            while (!todo.empty()) {
                const cv::Point q = todo.back();
                todo.pop_back();
                ++n;
                xa = std::min(xa, q.x);
                xb = std::max(xb, q.x);
                ya = std::min(ya, q.y);
                yb = std::max(yb, q.y);
                for (int y = std::max(0, q.y - 1); y <= std::min(ch - 1, q.y + 1); ++y)
                    for (int x = std::max(0, q.x - 1); x <= std::min(cw - 1, q.x + 1); ++x)
                        if (cells.at<uchar>(y, x) == 1) {
                            cells.at<uchar>(y, x) = 2;
                            todo.emplace_back(x, y);
                        }
            }
            const int rw = xb - xa + 1, rh = yb - ya + 1;
            // Out: icons, faces, thin scraps, scattered cells.
            if (n < 20 || rw < 8 || 5 * n < (n < 60 ? 2 : 1) * rw * rh) continue;
            InkRegion t;
            t.cells = n;
            t.r = cv::Rect(16 * xa - 16, 16 * ya - 16, 16 * rw + 32, 16 * rh + 32) & cv::Rect(0, 0, m.cols, m.rows);
            out.push_back(t);
        }
    std::sort(out.begin(), out.end(), [](const InkRegion& p, const InkRegion& q) { return p.cells > q.cells; });
    return out;
}

double box_overlap(const DetBox& a, const DetBox& b) {
    auto rect = [](const DetBox& d) {
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (const cv::Point2f& p : d.pts) {
            x0 = std::min(x0, p.x);
            y0 = std::min(y0, p.y);
            x1 = std::max(x1, p.x);
            y1 = std::max(y1, p.y);
        }
        return cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
    };
    const cv::Rect2f p = rect(a), q = rect(b);
    return p.area() > 0.f ? static_cast<double>((p & q).area() / p.area()) : 0.0;
}

}  // namespace quesel_ocr
