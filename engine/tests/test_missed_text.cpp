// --screen-ink: text-like regions of a page that no detector box covers.
#include <cstdio>

#include <opencv2/imgproc.hpp>

#include "missed_text.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

using namespace quesel_ocr;

static DetBox box(float x, float y, float w, float h) {
    DetBox b;
    b.pts = {cv::Point2f(x, y), cv::Point2f(x + w, y), cv::Point2f(x + w, y + h), cv::Point2f(x, y + h)};
    return b;
}

// Lines of vertical strokes, 4 px wide every 10 px, 16 px high every 20 px.
static void block(cv::Mat* m, int x0, int y0, int w, int lines) {
    for (int l = 0; l < lines; ++l)
        for (int x = x0; x + 4 <= x0 + w; x += 10)
            cv::rectangle(*m, cv::Rect(x, y0 + 20 * l, 4, 16), cv::Scalar(255, 255, 255), -1);
}

int main() {
    cv::Mat page(1200, 800, CV_8UC3, cv::Scalar(20, 20, 20));
    CHECK(missed_ink(page, {}, 8).empty());
    block(&page, 100, 200, 400, 8);

    std::vector<InkRegion> r = missed_ink(page, {}, 8);
    CHECK(r.size() == 1);
    if (r.size() == 1) {
        CHECK((r[0].r & cv::Rect(100, 200, 394, 156)) == cv::Rect(100, 200, 394, 156));
        CHECK(r[0].r.width < 480 && r[0].r.height < 240);
    }

    // One box per line covers everything.
    std::vector<DetBox> lines;
    for (int l = 0; l < 8; ++l) lines.push_back(box(96.f, 198.f + 20.f * static_cast<float>(l), 404.f, 20.f));
    CHECK(missed_ink(page, lines, 8).empty());
    // One box over the eight lines does not count, one over a single tall line does.
    const DetBox all = box(96.f, 196.f, 404.f, 164.f);
    CHECK(joined_lines(page, all));
    CHECK(missed_ink(page, {all}, 8).size() == 1);
    cv::Mat big(400, 800, CV_8UC3, cv::Scalar(20, 20, 20));
    for (int x = 40; x < 700; x += 80) cv::rectangle(big, cv::Rect(x, 100, 30, 150), cv::Scalar(255, 255, 255), -1);
    CHECK(!joined_lines(big, box(30.f, 90.f, 680.f, 170.f)));
    CHECK(missed_ink(big, {}, 8).empty());

    // Too small to be a text block: an icon.
    cv::Mat icon(1200, 800, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::rectangle(icon, cv::Rect(300, 300, 48, 48), cv::Scalar(0, 0, 0), -1);
    CHECK(missed_ink(icon, {}, 8).empty());
    CHECK(missed_ink(cv::Mat(20, 20, CV_8UC3, cv::Scalar(0, 0, 0)), {}, 8).empty());

    CHECK(box_height(box(0, 0, 100, 20)) == 20.0);
    CHECK(box_overlap(box(0, 0, 100, 20), box(50, 0, 100, 20)) == 0.5);
    CHECK(box_overlap(box(0, 0, 0, 0), box(50, 0, 100, 20)) == 0.0);
    if (!fails) std::printf("missed text ok\n");
    return fails ? 1 : 0;
}
