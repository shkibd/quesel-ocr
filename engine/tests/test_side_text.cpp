#include "side_text.h"
#include "detector.h"

#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

using namespace quesel_ocr;

static int failed = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAILED line %d: %s\n", __LINE__, #c); ++failed; } } while (0)

// A word with its baseline on y0 + slope * x, each column shifted (as a sign seen from the side).
static cv::Mat word(double slope, bool mirror) {
    cv::Mat flat(420, 600, CV_8UC3, cv::Scalar(40, 30, 30));
    cv::Mat up(120, 520, CV_8UC3, cv::Scalar(40, 30, 30));
    cv::putText(up, "GRANDPLAY", cv::Point(4, 112), cv::FONT_HERSHEY_SIMPLEX, 2.8, cv::Scalar(240, 240, 240), 9);
    up.copyTo(flat(cv::Rect(40, 80, 520, 120)));
    if (mirror) {
        cv::Mat down;
        cv::flip(up, down, 0);
        down = down * 0.5 + cv::Scalar(20, 15, 15);
        down.copyTo(flat(cv::Rect(40, 200, 520, 120)));
    }
    cv::Mat out(flat.size(), CV_8UC3, cv::Scalar(40, 30, 30));
    for (int x = 0; x < flat.cols; ++x) {
        const int d = static_cast<int>(std::lround(slope * (x - 300)));
        for (int y = 0; y < flat.rows; ++y)
            if (y - d >= 0 && y - d < flat.rows) out.at<cv::Vec3b>(y, x) = flat.at<cv::Vec3b>(y - d, x);
    }
    return out;
}

static std::array<cv::Point2f, 4> box(double slope, float y0, float y1) {
    const float a = static_cast<float>(slope * -260), b = static_cast<float>(slope * 260);
    return {cv::Point2f(40, y0 + a), cv::Point2f(560, y0 + b), cv::Point2f(560, y1 + b), cv::Point2f(40, y1 + a)};
}

int main() {
    // The box follows a slanted outline and keeps upright sides.
    std::array<cv::Point2f, 4> b;
    const std::vector<cv::Point2f> outline = {{10, 20}, {110, 40}, {110, 60}, {60, 50}, {10, 50}};
    CHECK(upright_box(outline, 0.0, &b));
    CHECK(b[0].x == b[3].x && b[1].x == b[2].x);
    CHECK(std::fabs(b[0].y - 20) < 0.1 && std::fabs(b[1].y - 40) < 0.1);
    for (const cv::Point2f& p : outline) {
        const double t = (p.x - b[0].x) / (b[1].x - b[0].x);
        CHECK(p.y >= b[0].y + t * (b[1].y - b[0].y) - 0.1 && p.y <= b[3].y + t * (b[2].y - b[3].y) + 0.1);
    }
    CHECK(upright_box(outline, 3.0, &b) && b[0].x == 7.f && b[1].x == 113.f);
    CHECK(!upright_box({{0, 0}, {4, 0}, {54, 100}, {50, 100}}, 1.0, &b));  // steeper than 50 degrees
    CHECK(!upright_box({{0, 0}, {5, 5}}, 1.0, &b));

    // The crop is wider by the stretch, and its geometry leads back to the corners.
    const cv::Mat im = word(0.3, true);
    const auto q = box(0.3, 80, 200);
    std::array<double, 9> m{};
    const cv::Mat c1 = side_crop(im, q, 1.0, nullptr), c2 = side_crop(im, q, 2.0, &m);
    CHECK(c1.rows <= 97 && c1.rows == c2.rows && std::abs(c2.cols - 2 * c1.cols) <= 1);
    const auto back = [&](double x, double y) {
        const double w = m[6] * x + m[7] * y + m[8];
        return cv::Point2d((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w);
    };
    const cv::Point2d e = back(c2.cols, c2.rows);
    CHECK(std::fabs(e.x - q[2].x) < 0.5 && std::fabs(e.y - q[2].y) < 0.5);

    // A box that holds a word and its mirror image, level and slanted.
    for (const double s : {0.0, 0.25}) {
        const MirrorLine ml = mirror_line(word(s, true), box(s, 80, 320), 0.35, 0.72);
        std::printf("slope %.2f: found %.3f at %.1f, score %.3f\n", s, ml.slope, ml.y(300), ml.score);
        CHECK(ml.score > 0.7);
        CHECK(std::fabs(ml.y(300)  - 200) < 8 && std::fabs(ml.slope - s) < 0.05);
        // The box holds the word alone and the image lies below it.
        { const double v = mirror_line(word(s, true), box(s, 80, 200), 0.75, 1.15).score; std::printf("%.3f\n", v); CHECK(v > 0.7); }
        { const double v = mirror_line(word(s, false), box(s, 80, 200), 0.75, 1.15).score; std::printf("%.3f\n", v); CHECK(v < 0.5); }
    }
    // The same word twice is no mirror image.
    cv::Mat two = word(0.0, false);
    two(cv::Rect(40, 80, 520, 120)).copyTo(two(cv::Rect(40, 210, 520, 120)));
    { const double v = mirror_line(two, box(0.0, 80, 330), 0.35, 0.72).score; std::printf("%.3f\n", v); CHECK(v < 0.6); }
    // "15" and "\u00B0C" at a slant are one box; the same two boxes on a level line stay two.
    const auto turned = [](double cx, double cy, double w, double h, double deg) {
        const double c = std::cos(deg * CV_PI / 180), n = std::sin(deg * CV_PI / 180);
        DetBox d;
        const double k[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
        for (int i = 0; i < 4; ++i)
            d.pts[static_cast<size_t>(i)] = cv::Point2f(static_cast<float>(cx + 0.5 * (k[i][0] * w * c - k[i][1] * h * n)),
                                                        static_cast<float>(cy + 0.5 * (k[i][0] * w * n + k[i][1] * h * c)));
        return d;
    };
    std::vector<DetBox> two_boxes = {turned(100, 100, 46, 26, -40), turned(127, 77, 30, 28, 0)};
    join_tilted_boxes(&two_boxes, 0.7);
    CHECK(two_boxes.size() == 1);
    two_boxes = {turned(100, 100, 46, 26, 0), turned(136, 100, 30, 28, 0)};
    join_tilted_boxes(&two_boxes, 0.7);
    CHECK(two_boxes.size() == 2);
    two_boxes = {turned(100, 100, 46, 26, -40), turned(160, 50, 30, 28, 0)};  // too far away
    join_tilted_boxes(&two_boxes, 0.7);
    CHECK(two_boxes.size() == 2);
    two_boxes = {turned(100, 100, 46, 26, -40), turned(118, 121, 46, 26, -40)};  // the next row
    join_tilted_boxes(&two_boxes, 0.7);
    CHECK(two_boxes.size() == 2);
    std::printf(failed ? "%d checks failed\n" : "all checks passed\n", failed);
    return failed != 0;
}
