// Post-recognition line segmentation: gap splitting and fragment rejoining.
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "lineseg.h"

using namespace quesel_ocr;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static CtcCharSpan span(const char* text, int first, int last, int peak) {
    CtcCharSpan s;
    s.text = text;
    s.first_frame = first;
    s.last_frame = last;
    s.peak_frame = peak;
    s.prob = 0.9f;
    s.peak_prob = 0.9f;
    return s;
}

static SegGeom geom_for(int w, int h, int frames) {
    SegGeom g;
    g.crop_w = w;
    g.crop_h = h;
    g.resized_width = w;
    g.num_frames = frames;
    g.padded_width = w;
    g.crop_to_image = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    return g;
}

static bool inside(Point p, double x0, double y0, double x1, double y1, double tol) {
    return p.x >= x0 - tol && p.x <= x1 + tol && p.y >= y0 - tol && p.y <= y1 + tol;
}

static std::array<Point, 4> box(float x0, float y0, float x1, float y1) {
    return {Point{x0, y0}, Point{x1, y0}, Point{x1, y1}, Point{x0, y1}};
}

static TextLine frag(const std::string& text, const std::array<Point, 4>& q, bool with_words) {
    TextLine l;
    l.text = text;
    l.confidence = 0.9f;
    l.points = q;
    if (with_words) {
        Word w;
        w.text = text;
        w.confidence = 0.9f;
        w.points = q;
        l.words.push_back(w);
    }
    return l;
}

int main() {
    // Span text is the plain concatenation.
    CHECK(concat_spans_text({}) == "");
    CHECK(concat_spans_text({span("a", 0, 1, 1), span("b", 2, 3, 2), span("c", 4, 5, 4)}) == "abc");

    // A crop with two groups of dark bars far apart.
    cv::Mat crop(40, 200, CV_8UC3, cv::Scalar(250, 250, 250));
    for (const int x : {5, 12, 20, 28, 35})
        cv::rectangle(crop, cv::Rect(x, 5, 4, 30), cv::Scalar(20, 20, 20), -1);
    for (const int x : {145, 155, 165, 175, 185})
        cv::rectangle(crop, cv::Rect(x, 5, 6, 30), cv::Scalar(20, 20, 20), -1);

    const std::vector<CtcCharSpan> two_groups = {span("A", 0, 2, 1), span("B", 3, 5, 4),
                                                 span("C", 14, 16, 15), span("D", 17, 19, 18)};
    Options o;
    o.split_gaps = true;

    {
        const SegGeom g = geom_for(200, 40, 20);
        bool changed = false;
        const std::vector<SegPiece> pieces = segment_line(two_groups, crop, g, o, &changed);
        CHECK(changed);
        CHECK(pieces.size() == 2);
        if (pieces.size() == 2) {
            CHECK(pieces[0].text == "AB" && pieces[1].text == "CD");
            CHECK(pieces[0].text + pieces[1].text == "ABCD");
            for (const SegPiece& p : pieces)
                for (const Point& q : p.points)
                    CHECK(inside(q, 0, 0, crop.cols, crop.rows, 0.01));
            // The cut lies in the empty gap between the two groups of bars.
            const float cut_a = pieces[0].points[1].x;
            const float cut_b = pieces[1].points[0].x;
            CHECK(cut_a > 41.f && cut_a < 145.f);
            CHECK(cut_b > 41.f && cut_b < 145.f);
        }
    }
    {
        // The same crop seen at an offset: points move with crop_to_image.
        SegGeom g = geom_for(200, 40, 20);
        g.crop_to_image[2] = 1000.0;
        g.crop_to_image[5] = 500.0;
        bool changed = false;
        const std::vector<SegPiece> pieces = segment_line(two_groups, crop, g, o, &changed);
        CHECK(changed);
        CHECK(pieces.size() == 2);
        for (const SegPiece& p : pieces)
            for (const Point& q : p.points)
                CHECK(inside(q, 1000, 500, 1000 + crop.cols, 500 + crop.rows, 0.01));
    }
    {
        // A normal word is not split and the line is left untouched.
        cv::Mat word(40, 200, CV_8UC3, cv::Scalar(250, 250, 250));
        for (int x = 5; x < 180; x += 9)
            cv::rectangle(word, cv::Rect(x, 5, 5, 30), cv::Scalar(20, 20, 20), -1);
        const std::vector<CtcCharSpan> spans = {span("A", 0, 2, 1), span("B", 4, 6, 5),
                                                span("C", 8, 10, 9), span("D", 12, 14, 13)};
        bool changed = true;
        const std::vector<SegPiece> pieces =
            segment_line(spans, word, geom_for(200, 40, 20), o, &changed);
        CHECK(pieces.empty());
        CHECK(!changed);
    }
    {
        bool changed = true;
        const std::vector<SegPiece> pieces =
            segment_line({}, crop, geom_for(200, 40, 20), o, &changed);
        CHECK(pieces.empty());
        CHECK(!changed);
    }

    // Two fragments on one row of a flat crop: high ink so the gap thresholds scale with it.
    cv::Mat line_crop(60, 70, CV_8UC3, cv::Scalar(250, 250, 250));
    cv::rectangle(line_crop, cv::Rect(5, 2, 60, 54), cv::Scalar(20, 20, 20), -1);
    const std::vector<const cv::Mat*> crops = {&line_crop, &line_crop};
    const std::vector<int> same_group = {0, 0};

    {
        // A gap wider than a quarter of the line height asks for a space.
        std::vector<TextLine> lines = {frag("ab", box(0, 0, 40, 60), true),
                                       frag("cd", box(57, 0, 97, 60), true)};
        rejoin_fragments(&lines, crops, same_group, cv::Mat(), Options());
        CHECK(lines.size() == 1);
        if (lines.size() == 1) {
            CHECK(lines[0].text == "ab cd");
            CHECK(lines[0].words.size() == 2);
            CHECK(lines[0].words.size() == 2 && lines[0].words[0].text == "ab" &&
                  lines[0].words[1].text == "cd");
        }
    }
    {
        // A small gap joins the fragments without a space and merges the boundary words.
        std::vector<TextLine> lines = {frag("ab", box(0, 0, 40, 60), true),
                                       frag("cd", box(42, 0, 82, 60), true)};
        rejoin_fragments(&lines, crops, same_group, cv::Mat(), Options());
        CHECK(lines.size() == 1);
        if (lines.size() == 1) {
            CHECK(lines[0].text == "abcd");
            CHECK(lines[0].words.size() == 1);
            CHECK(lines[0].words.size() == 1 && lines[0].words[0].text == "abcd");
        }
    }
    {
        // Word boxes survive when only one fragment has them.
        std::vector<TextLine> lines = {frag("ab", box(0, 0, 40, 60), true),
                                       frag("cd", box(57, 0, 97, 60), false)};
        rejoin_fragments(&lines, crops, same_group, cv::Mat(), Options());
        CHECK(lines.size() == 1);
        if (lines.size() == 1) {
            CHECK(lines[0].text == "ab cd");
            CHECK(lines[0].words.size() == 2);
        }
        std::vector<TextLine> other = {frag("ab", box(0, 0, 40, 60), false),
                                       frag("cd", box(57, 0, 97, 60), true)};
        rejoin_fragments(&other, crops, same_group, cv::Mat(), Options());
        CHECK(other.size() == 1);
        if (other.size() == 1) {
            CHECK(other[0].text == "ab cd");
            CHECK(other[0].words.size() == 2);
        }
    }
    {
        // Different groups and far fragments stay apart.
        std::vector<TextLine> lines = {frag("ab", box(0, 0, 40, 60), false),
                                       frag("cd", box(57, 0, 97, 60), false)};
        const std::vector<int> other_group = {0, 1};
        rejoin_fragments(&lines, crops, other_group, cv::Mat(), Options());
        CHECK(lines.size() == 2);
        std::vector<TextLine> far = {frag("ab", box(0, 0, 40, 60), false),
                                     frag("cd", box(80, 0, 120, 60), false)};
        rejoin_fragments(&far, crops, same_group, cv::Mat(), Options());
        CHECK(far.size() == 2);
    }
    {
        // A tilted line keeps a tilted outline after the merge.
        const std::array<Point, 4> qa = {Point{0, 0}, Point{40, 5}, Point{40, 65}, Point{0, 60}};
        const std::array<Point, 4> qb = {Point{57, 2}, Point{97, 7}, Point{97, 67}, Point{57, 62}};
        std::vector<TextLine> lines = {frag("ab", qa, false), frag("cd", qb, false)};
        rejoin_fragments(&lines, crops, same_group, cv::Mat(), Options());
        CHECK(lines.size() == 1);
        if (lines.size() == 1) {
            CHECK(lines[0].text == "ab cd");
            const float dx = lines[0].points[1].x - lines[0].points[0].x;
            const float dy = lines[0].points[1].y - lines[0].points[0].y;
            CHECK(dx > 0.f && std::fabs(dy / dx) > 0.03f);
        }
    }
    {
        std::vector<TextLine> none;
        rejoin_fragments(&none, {}, {}, cv::Mat(), Options());
        CHECK(none.empty());
    }

    if (!fails) std::printf("line segmentation ok\n");
    return fails ? 1 : 0;
}
