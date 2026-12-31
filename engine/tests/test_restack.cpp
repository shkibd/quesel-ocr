// Tall-column restacking and polarity helpers.
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "restack.h"

using namespace quesel_ocr;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static const std::array<double, 9> kIdentity = {1, 0, 0, 0, 1, 0, 0, 0, 1};

// Five dark squares in an upright column, rotated 90 degrees CCW as the pipeline stores it.
static cv::Mat rotated_column() {
    cv::Mat up(200, 40, CV_8UC3, cv::Scalar(250, 250, 250));
    for (int k = 0; k < 5; ++k)
        cv::rectangle(up, cv::Rect(5, k * 40, 30, 30), cv::Scalar(20, 20, 20), -1);
    cv::Mat rot;
    cv::rotate(up, rot, cv::ROTATE_90_COUNTERCLOCKWISE);
    return rot;
}

static bool inside(Point p, double x0, double y0, double x1, double y1, double tol) {
    return p.x >= x0 - tol && p.x <= x1 + tol && p.y >= y0 - tol && p.y <= y1 + tol;
}

int main() {
    const cv::Mat rot = rotated_column();
    CHECK(rot.cols == 200 && rot.rows == 40);

    // Five separate squares become five cells laid out left to right.
    const RestackResult r = make_tall_restack(rot, kIdentity, RestackParams());
    CHECK(r.ok);
    CHECK(r.n_cells == 5);
    CHECK(r.cells.size() == 5);
    CHECK(!r.row.empty());
    CHECK(r.row.cols > 0 && r.row.rows > 0);
    for (size_t k = 0; k < r.cells.size(); ++k) {
        CHECK(r.cells[k].x0 >= 0.0 && r.cells[k].x1 <= r.row.cols);
        CHECK(r.cells[k].x0 < r.cells[k].x1);
        if (k + 1 < r.cells.size()) CHECK(r.cells[k].x1 <= r.cells[k + 1].x0);
        // The rows-1 edge mapping can put a corner 1 px outside; allow rounding.
        for (const Point& q : r.cells[k].quad)
            CHECK(inside(q, 0, 0, rot.cols, rot.rows, 1.5));
    }

    // The quads follow crop_to_image to the column's place in the page.
    {
        std::array<double, 9> m = {1, 0, 100, 0, 1, 200, 0, 0, 1};
        const RestackResult s = make_tall_restack(rot, m, RestackParams());
        CHECK(s.ok && s.n_cells == 5);
        for (const CtcCell& c : s.cells)
            for (const Point& q : c.quad)
                CHECK(inside(q, 100, 200, 100 + rot.cols, 200 + rot.rows, 1.5));
    }

    // A short crop cannot hold two cells.
    {
        cv::Mat square(40, 40, CV_8UC3, cv::Scalar(250, 250, 250));
        cv::rectangle(square, cv::Rect(5, 5, 30, 30), cv::Scalar(20, 20, 20), -1);
        CHECK(!make_tall_restack(square, kIdentity, RestackParams()).ok);
    }
    // One-pixel and empty crops do not crash.
    CHECK(!make_tall_restack(cv::Mat(1, 1, CV_8UC3, cv::Scalar(0, 0, 0)), kIdentity,
                             RestackParams()).ok);
    CHECK(!make_tall_restack(cv::Mat(), kIdentity, RestackParams()).ok);

    // Polarity: light text on a dark background and the reverse.
    {
        cv::Mat light_on_dark(40, 60, CV_8UC3, cv::Scalar(20, 20, 20));
        cv::rectangle(light_on_dark, cv::Rect(12, 8, 36, 24), cv::Scalar(230, 230, 230), -1);
        const PolarityInfo p = analyse_polarity(light_on_dark, 0.45, 0.03);
        CHECK(p.ok);
        CHECK(p.dark_bg);
        CHECK(p.border_luma < p.centre_luma);
    }
    {
        cv::Mat dark_on_light(40, 60, CV_8UC3, cv::Scalar(240, 240, 240));
        cv::rectangle(dark_on_light, cv::Rect(12, 8, 36, 24), cv::Scalar(20, 20, 20), -1);
        const PolarityInfo p = analyse_polarity(dark_on_light, 0.45, 0.03);
        CHECK(p.ok);
        CHECK(!p.dark_bg);
        CHECK(p.border_luma > p.centre_luma);
    }

    // Inverting twice is the identity.
    {
        cv::Mat src(20, 30, CV_8UC3, cv::Scalar(10, 100, 200));
        cv::rectangle(src, cv::Rect(4, 4, 10, 8), cv::Scalar(240, 30, 30), -1);
        const cv::Mat twice = make_inverted(make_inverted(src));
        CHECK(twice.size() == src.size());
        CHECK(cv::norm(src.reshape(1), twice.reshape(1), cv::NORM_INF) == 0.0);
    }

    // The gray stretch keeps the crop size.
    {
        cv::Mat src(20, 30, CV_8UC3, cv::Scalar(100, 100, 100));
        cv::rectangle(src, cv::Rect(5, 5, 12, 10), cv::Scalar(200, 200, 200), -1);
        const cv::Mat out = make_gray_stretch(src);
        CHECK(out.cols == src.cols && out.rows == src.rows);
        CHECK(out.type() == CV_8UC3);
    }

    if (!fails) std::printf("restack ok\n");
    return fails ? 1 : 0;
}
