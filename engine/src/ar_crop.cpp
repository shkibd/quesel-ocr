#include "ar_crop.h"

#include "util.h"

#include <algorithm>
#include <cmath>

namespace quesel_ocr {
namespace {

struct Rect {
    float x0 = 0.f, y0 = 0.f, x1 = 0.f, y1 = 0.f;
};

Rect rect_of(const std::array<cv::Point2f, 4>& q) {
    Rect r;
    r.x0 = r.y0 = 1e30f;
    r.x1 = r.y1 = -1e30f;
    for (const cv::Point2f& p : q) {
        r.x0 = std::min(r.x0, p.x);
        r.y0 = std::min(r.y0, p.y);
        r.x1 = std::max(r.x1, p.x);
        r.y1 = std::max(r.y1, p.y);
    }
    return r;
}

}  // namespace

std::array<cv::Point2f, 4> ar_pad_quad(const std::array<cv::Point2f, 4>& box,
                                       const std::vector<std::array<cv::Point2f, 4>>& all,
                                       size_t idx, double pad_y, double pad_x,
                                       int img_w, int img_h) {
    std::array<cv::Point2f, 4> out = box;
    if (pad_y <= 0.0 && pad_x <= 0.0) return out;
    const Rect r = rect_of(box);
    const float h = std::max(1.f, r.y1 - r.y0);
    const float w = std::max(1.f, r.x1 - r.x0);
    float gap_top = 1e30f, gap_bottom = 1e30f, gap_left = 1e30f, gap_right = 1e30f;
    for (size_t j = 0; j < all.size(); ++j) {
        if (j == idx) continue;
        const Rect q = rect_of(all[j]);
        // A neighbour only limits padding when it overlaps on the other axis.
        const bool x_overlap = std::min(r.x1, q.x1) > std::max(r.x0, q.x0);
        const bool y_overlap = std::min(r.y1, q.y1) > std::max(r.y0, q.y0);
        if (x_overlap) {
            if (q.y1 <= r.y0) gap_top = std::min(gap_top, r.y0 - q.y1);
            if (q.y0 >= r.y1) gap_bottom = std::min(gap_bottom, q.y0 - r.y1);
        }
        if (y_overlap) {
            if (q.x1 <= r.x0) gap_left = std::min(gap_left, r.x0 - q.x1);
            if (q.x0 >= r.x1) gap_right = std::min(gap_right, q.x0 - r.x1);
        }
    }
    const float dy_top = std::min(static_cast<float>(pad_y) * h,
                                  gap_top < 1e29f ? 0.5f * std::max(0.f, gap_top) : 1e30f);
    const float dy_bot = std::min(static_cast<float>(pad_y) * h,
                                  gap_bottom < 1e29f ? 0.5f * std::max(0.f, gap_bottom) : 1e30f);
    const float dx_left = std::min(static_cast<float>(pad_x) * w,
                                   gap_left < 1e29f ? 0.5f * std::max(0.f, gap_left) : 1e30f);
    const float dx_right = std::min(static_cast<float>(pad_x) * w,
                                    gap_right < 1e29f ? 0.5f * std::max(0.f, gap_right) : 1e30f);
    const float cx = 0.5f * (r.x0 + r.x1);
    const float cy = 0.5f * (r.y0 + r.y1);
    for (cv::Point2f& p : out) {
        if (p.y <= cy)
            p.y -= dy_top;
        else
            p.y += dy_bot;
        if (p.x <= cx)
            p.x -= dx_left;
        else
            p.x += dx_right;
        p.x = std::min(std::max(p.x, 0.f), static_cast<float>(std::max(0, img_w - 1)));
        p.y = std::min(std::max(p.y, 0.f), static_cast<float>(std::max(0, img_h - 1)));
    }
    return out;
}

namespace {

float quad_angle_deg(const std::array<cv::Point2f, 4>& q) {
    // Mean direction of the two long (top/bottom) edges.
    const cv::Point2f a = q[1] - q[0];
    const cv::Point2f b = q[2] - q[3];
    const float vx = a.x + b.x, vy = a.y + b.y;
    return std::atan2(vy, vx) * 180.f / static_cast<float>(M_PI);
}

}  // namespace

std::vector<DetBox> ar_merge_det_boxes(const std::vector<DetBox>& boxes, double max_angle,
                                       double min_overlap, double hmin, double hmax,
                                       double max_gap) {
    std::vector<DetBox> out = boxes;
    if (out.size() < 2) return out;
    std::vector<size_t> order(out.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return rect_of(out[a].pts).x0 < rect_of(out[b].pts).x0;
    });
    std::vector<char> used(out.size(), 0);
    std::vector<DetBox> merged;
    merged.reserve(out.size());
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const size_t i = order[oi];
        if (used[i]) continue;
        DetBox cur = out[i];
        if (cur.curved || !cur.poly.empty()) {
            used[i] = 1;
            merged.push_back(std::move(cur));
            continue;
        }
        used[i] = 1;
        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            const size_t j = order[oj];
            if (used[j]) continue;
            const DetBox& nxt = out[j];
            if (nxt.curved || !nxt.poly.empty()) continue;
            const Rect a = rect_of(cur.pts);
            const Rect b = rect_of(nxt.pts);
            const float ha = std::max(1.f, a.y1 - a.y0);
            const float hb = std::max(1.f, b.y1 - b.y0);
            const float ratio = ha / hb;
            if (ratio < hmin || ratio > hmax) continue;
            const float ov = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
            if (ov < min_overlap * std::min(ha, hb)) continue;
            const float ang =
                std::abs(quad_angle_deg(cur.pts) - quad_angle_deg(nxt.pts));
            if (std::min(ang, 180.f - ang) > max_angle) continue;
            // Horizontal gap between the current (left) box and the next.
            const float gap = std::max(0.f, b.x0 - a.x1);
            if (gap > max_gap * 0.5f * (ha + hb)) continue;
            // Merge into an axis-aligned union (still a valid perspective quad).
            DetBox m;
            const float x0 = std::min(a.x0, b.x0), x1 = std::max(a.x1, b.x1);
            const float y0 = std::min(a.y0, b.y0), y1 = std::max(a.y1, b.y1);
            m.pts = {cv::Point2f(x0, y0), cv::Point2f(x1, y0), cv::Point2f(x1, y1),
                     cv::Point2f(x0, y1)};
            // Tilted boxes: the smallest rectangle along their direction that holds both.
            const float la = cur.pts[1].x - cur.pts[0].x + cur.pts[2].x - cur.pts[3].x, lb = nxt.pts[1].x - nxt.pts[0].x + nxt.pts[2].x - nxt.pts[3].x;
            const float dir = (la * quad_angle_deg(cur.pts) + lb * quad_angle_deg(nxt.pts)) / std::max(1.f, la + lb);
            if (la > 0.f && lb > 0.f && std::fabs(dir) >= 1.f && std::fabs(dir) < 45.f) {
                const float t = dir * static_cast<float>(M_PI) / 180.f, c = std::cos(t), s = std::sin(t);
                float u0 = 1e30f, u1 = -1e30f, v0 = 1e30f, v1 = -1e30f;
                for (const std::array<cv::Point2f, 4>* q : {&static_cast<const DetBox&>(cur).pts, &nxt.pts})
                    for (const cv::Point2f& p : *q) {
                        const float u = c * p.x + s * p.y, v = c * p.y - s * p.x;
                        u0 = std::min(u0, u), u1 = std::max(u1, u), v0 = std::min(v0, v), v1 = std::max(v1, v);
                    }
                const auto at = [&](float u, float v) { return cv::Point2f(c * u - s * v, s * u + c * v); };
                m.pts = {at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)};
            }
            m.score = std::min(cur.score, nxt.score);
            m.curved = false;
            m.group = -1;
            cur = std::move(m);
            used[j] = 1;
        }
        merged.push_back(std::move(cur));
    }
    return merged;
}

}  // namespace quesel_ocr
