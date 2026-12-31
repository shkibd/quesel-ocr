// AR crop padding and merge of co-linear detector boxes.
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include <opencv2/core.hpp>

#include "ar_crop.h"

using namespace quesel_ocr;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static bool near(float a, float b) {
    return std::fabs(a - b) < 0.01f;
}

static std::array<cv::Point2f, 4> quad(float x0, float y0, float x1, float y1) {
    return {cv::Point2f(x0, y0), cv::Point2f(x1, y0), cv::Point2f(x1, y1), cv::Point2f(x0, y1)};
}

static std::array<cv::Point2f, 4> turned(float cx, float cy, float w, float h, double deg) {
    const double c = std::cos(deg * CV_PI / 180.0), s = std::sin(deg * CV_PI / 180.0);
    const double k[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    std::array<cv::Point2f, 4> q;
    for (int i = 0; i < 4; ++i)
        q[static_cast<size_t>(i)] = cv::Point2f(
            static_cast<float>(cx + 0.5 * (k[i][0] * w * c - k[i][1] * h * s)),
            static_cast<float>(cy + 0.5 * (k[i][0] * w * s + k[i][1] * h * c)));
    return q;
}

static DetBox det(const std::array<cv::Point2f, 4>& q) {
    DetBox b;
    b.pts = q;
    b.score = 0.9f;
    return b;
}

int main() {
    // Padding is pad_y times the height per vertical side and pad_x times the width
    // per horizontal side.
    {
        std::vector<std::array<cv::Point2f, 4>> none;
        const auto q = ar_pad_quad(quad(10, 20, 50, 40), none, 0, 0.5, 0.25, 200, 100);
        CHECK(near(q[0].x, 0) && near(q[0].y, 10));
        CHECK(near(q[1].x, 60) && near(q[1].y, 10));
        CHECK(near(q[2].x, 60) && near(q[2].y, 50));
        CHECK(near(q[3].x, 0) && near(q[3].y, 50));
    }
    // Padding stops at half the gap to a neighbour that overlaps on the other axis.
    {
        const std::vector<std::array<cv::Point2f, 4>> all = {quad(10, 50, 50, 70),
                                                             quad(10, 20, 50, 40)};
        const auto q = ar_pad_quad(all[0], all, 0, 1.0, 0.0, 200, 100);
        CHECK(near(q[0].y, 45) && near(q[1].y, 45));  // half of the 10 px gap, not 20
        CHECK(near(q[2].y, 90) && near(q[3].y, 90));
    }
    // A neighbour that does not overlap horizontally does not limit the vertical padding.
    {
        const std::vector<std::array<cv::Point2f, 4>> all = {quad(10, 50, 50, 70),
                                                             quad(100, 20, 140, 40)};
        const auto q = ar_pad_quad(all[0], all, 0, 1.0, 0.0, 200, 100);
        CHECK(near(q[0].y, 30) && near(q[1].y, 30));
    }
    // Image bounds clamp the result.
    {
        std::vector<std::array<cv::Point2f, 4>> none;
        const auto q = ar_pad_quad(quad(-5, -5, 5, 5), none, 0, 0.5, 0.5, 50, 50);
        for (const cv::Point2f& p : q) CHECK(p.x >= 0.f && p.x <= 49.f && p.y >= 0.f && p.y <= 49.f);
        CHECK(near(q[0].x, 0) && near(q[0].y, 0));
        CHECK(near(q[2].x, 10) && near(q[2].y, 10));
        const auto e = ar_pad_quad(quad(40, 40, 50, 50), none, 0, 0.5, 0.5, 50, 50);
        for (const cv::Point2f& p : e) CHECK(p.x <= 49.f && p.y <= 49.f);
        CHECK(near(e[2].x, 49) && near(e[2].y, 49));
    }

    // Two co-linear boxes on one row merge into one box that covers both.
    {
        std::vector<DetBox> boxes = {det(quad(0, 0, 40, 20)), det(quad(42, 0, 82, 20))};
        const std::vector<DetBox> m = ar_merge_det_boxes(boxes, 8.0, 0.6, 0.7, 1.4, 0.7);
        CHECK(m.size() == 1);
        if (m.size() == 1) {
            float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
            for (const cv::Point2f& p : m[0].pts) {
                x0 = std::min(x0, p.x);
                y0 = std::min(y0, p.y);
                x1 = std::max(x1, p.x);
                y1 = std::max(y1, p.y);
            }
            CHECK(x0 <= 0.f && y0 <= 0.f && x1 >= 82.f && y1 >= 20.f);
        }
    }
    // A gap above max_gap times the mean height keeps the boxes apart.
    {
        std::vector<DetBox> boxes = {det(quad(0, 0, 40, 20)), det(quad(100, 0, 140, 20))};
        CHECK(ar_merge_det_boxes(boxes, 8.0, 0.6, 0.7, 1.4, 0.7).size() == 2);
    }
    // A height ratio outside [hmin, hmax] keeps them apart.
    {
        std::vector<DetBox> boxes = {det(quad(0, 0, 40, 20)), det(quad(42, 0, 82, 34))};
        CHECK(ar_merge_det_boxes(boxes, 8.0, 0.6, 0.7, 1.4, 0.7).size() == 2);
    }
    // An angle difference above max_angle keeps them apart; a small one merges.
    {
        std::vector<DetBox> boxes = {det(quad(0, 0, 40, 20)), det(turned(62, 10, 40, 10, 20.0))};
        CHECK(ar_merge_det_boxes(boxes, 8.0, 0.6, 0.5, 1.6, 0.7).size() == 2);
        std::vector<DetBox> close = {det(quad(0, 0, 40, 20)), det(turned(62, 10, 40, 10, 5.0))};
        CHECK(ar_merge_det_boxes(close, 8.0, 0.6, 0.5, 1.6, 0.7).size() == 1);
    }
    // Curved boxes are never merged.
    {
        DetBox curved = det(quad(42, 0, 82, 20));
        curved.curved = true;
        std::vector<DetBox> boxes = {det(quad(0, 0, 40, 20)), curved};
        CHECK(ar_merge_det_boxes(boxes, 8.0, 0.6, 0.7, 1.4, 0.7).size() == 2);
    }

    if (!fails) std::printf("ar_crop ok\n");
    return fails ? 1 : 0;
}
