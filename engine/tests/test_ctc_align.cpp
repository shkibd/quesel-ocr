#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "ctc_align.h"

using quesel_ocr::Char;
using quesel_ocr::CtcAlignResult;
using quesel_ocr::CtcCharSpan;
using quesel_ocr::Word;

namespace {

int failures = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::printf("FAIL line %d: %s\n", line, expr);
        ++failures;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

bool near(double a, double b, double eps = 1e-3) {
    return std::abs(a - b) <= eps;
}

bool point_near(const quesel_ocr::Point& p, double x, double y,
                double eps = 1e-3) {
    return near(p.x, x, eps) && near(p.y, y, eps);
}

std::array<double, 9> translate(double tx, double ty) {
    return {1, 0, tx, 0, 1, ty, 0, 0, 1};
}

std::array<double, 9> rotate_translate(double deg, double tx, double ty) {
    const double r = deg * 3.14159265358979323846 / 180.0;
    const double c = std::cos(r), s = std::sin(r);
    return {c, -s, tx, s, c, ty, 0, 0, 1};
}

CtcCharSpan span(const char* text, int first, int last, float prob) {
    CtcCharSpan sp;
    sp.text = text;
    sp.first_frame = first;
    sp.last_frame = last;
    sp.prob = prob;
    return sp;
}

void test_empty_line() {
    CtcAlignResult r = quesel_ocr::ctc_align({}, 160, 20, translate(0, 0), 48.0, 0, 160);
    CHECK(r.chars.empty());
    CHECK(r.words.empty());
}

void test_single_character() {
    std::vector<CtcCharSpan> spans = {span("A", 10, 11, 0.8f)};
    CtcAlignResult r = quesel_ocr::ctc_align(spans, 160, 20, translate(10, 20), 48.0, 0, 160);
    CHECK(r.chars.size() == 1);
    CHECK(r.words.size() == 1);
    if (r.chars.size() == 1) {
        CHECK(r.chars[0].text == "A");
        const auto& q = r.chars[0].points;
        CHECK(point_near(q[0], 76 + 10, 0 + 20));
        CHECK(point_near(q[1], 100 + 10, 0 + 20));
        CHECK(point_near(q[2], 100 + 10, 48 + 20));
        CHECK(point_near(q[3], 76 + 10, 48 + 20));
    }
    if (r.words.size() == 1) {
        CHECK(r.words[0].text == "A");
        CHECK(near(r.words[0].confidence, 0.8, 1e-6));
        const auto& q = r.words[0].points;
        CHECK(point_near(q[0], 86, 20));
        CHECK(point_near(q[2], 110, 68));
    }
}

void test_repeated_chars_blanks() {
    // Frames 0..1 = 'a', frame 2 = blank, frames 3..4 = 'a'.
    std::vector<CtcCharSpan> spans = {span("a", 0, 1, 0.9f),
                                     span("a", 3, 4, 0.7f)};
    // resized_width 100, padded_width 100, T=10 => stride 10.
    CtcAlignResult r = quesel_ocr::ctc_align(spans, 100, 10, translate(0, 0), 40.0, 0, 100);
    CHECK(r.chars.size() == 2);
    if (r.chars.size() == 2) {
        // First: 0..20, extend right 5 into blank frame 2 => 25.
        CHECK(point_near(r.chars[0].points[0], 0, 0));
        CHECK(point_near(r.chars[0].points[1], 25, 0));
        // Second: 30..50, extend left 5 => 25 (touch), right 5 into blank 5 => 55.
        CHECK(point_near(r.chars[1].points[0], 25, 0));
        CHECK(point_near(r.chars[1].points[1], 55, 0));
    }
    CHECK(r.words.size() == 1);
    if (r.words.size() == 1) {
        CHECK(r.words[0].text == "aa");
        CHECK(near(r.words[0].confidence, 0.8, 1e-6));
        CHECK(point_near(r.words[0].points[0], 0, 0));
        CHECK(point_near(r.words[0].points[1], 55, 0));
    }
}

void test_rotated_quad() {
    const auto m = rotate_translate(30.0, 100.0, 50.0);
    const double r = 30.0 * 3.14159265358979323846 / 180.0;
    const double c = std::cos(r), s = std::sin(r);
    auto expected = [&](double x, double y, double& ox, double& oy) {
        ox = c * x - s * y + 100.0;
        oy = s * x + c * y + 50.0;
    };
    std::vector<CtcCharSpan> spans = {span("X", 2, 2, 0.95f)};
    CtcAlignResult res = quesel_ocr::ctc_align(spans, 80, 10, m, 20.0, 0, 80);
    CHECK(res.chars.size() == 1);
    CHECK(res.words.size() == 1);
    if (res.chars.size() == 1) {
        const auto& q = res.chars[0].points;
        double x, y;
        // stride = 8; frame 2 => 16..24, extend half to 12..28.
        expected(12, 0, x, y);
        CHECK(point_near(q[0], x, y));
        expected(28, 0, x, y);
        CHECK(point_near(q[1], x, y));
        expected(28, 20, x, y);
        CHECK(point_near(q[2], x, y));
        expected(12, 20, x, y);
        CHECK(point_near(q[3], x, y));
        const double dx = q[1].x - q[0].x;
        const double dy = q[1].y - q[0].y;
        CHECK(near(std::hypot(dx, dy), 16.0, 0.05));
    }
}

void test_padding_and_clamp() {
    // resized width 100, padded to 128, T=16 => network stride 8.
    std::vector<CtcCharSpan> spans = {span("P", 11, 12, 0.6f)};
    CtcAlignResult r = quesel_ocr::ctc_align(spans, 100, 16, translate(0, 0), 32.0, 0, 128);
    CHECK(r.chars.size() == 1);
    if (r.chars.size() == 1) {
        // 88..104, extend to 84..108, clamp x1 to resized width 100.
        CHECK(point_near(r.chars[0].points[0], 84, 0));
        CHECK(point_near(r.chars[0].points[1], 100, 0));
    }
    // With padded_width unset the stride falls back to resized_width / frames.
    std::vector<CtcCharSpan> one = {span("Q", 0, 0, 0.5f)};
    CtcAlignResult d = quesel_ocr::ctc_align(one, 100, 16, translate(0, 0), 32.0);
    CHECK(d.chars.size() == 1);
    if (d.chars.size() == 1) {
        const double stride = 100.0 / 16.0;
        CHECK(point_near(d.chars[0].points[0], 0, 0));
        CHECK(point_near(d.chars[0].points[1], stride + 0.5 * stride, 0));
        CHECK(point_near(d.chars[0].points[2], stride + 0.5 * stride, 32));
    }
}

void test_resized_to_crop_scale() {
    // Resized width 100 came from a crop 50 px wide: x=100 maps to crop x=50.
    std::vector<CtcCharSpan> spans = {span("S", 0, 9, 0.9f)};
    CtcAlignResult r = quesel_ocr::ctc_align(spans, 100, 10, translate(0, 0), 20.0, 50, 100);
    CHECK(r.chars.size() == 1);
    if (r.chars.size() == 1) {
        // Frame span 0..9 with boundary extensions both clamped: 0..100.
        CHECK(point_near(r.chars[0].points[0], 0, 0));
        CHECK(point_near(r.chars[0].points[1], 50, 0));
        CHECK(point_near(r.chars[0].points[2], 50, 20));
    }
}

void test_words_and_spaces() {
    // A(0) B(1) space(2) C(3), T=8, resized_width=80, stride=10.
    std::vector<CtcCharSpan> spans = {
        span("A", 0, 0, 0.9f), span("B", 1, 1, 0.7f),
        span(" ", 2, 2, 0.5f), span("C", 3, 3, 0.3f)};
    CtcAlignResult r = quesel_ocr::ctc_align(spans, 80, 8, translate(0, 0), 24.0, 0, 80);
    CHECK(r.chars.size() == 4);
    if (r.chars.size() == 4) {
        CHECK(r.chars[0].text == "A");
        CHECK(r.chars[1].text == "B");
        CHECK(r.chars[2].text == " ");
        CHECK(r.chars[3].text == "C");
    }
    CHECK(r.words.size() == 2);
    if (r.words.size() == 2) {
        CHECK(r.words[0].text == "AB");
        CHECK(near(r.words[0].confidence, 0.8, 1e-6));
        // A: frame 0 => 0..10; next frame is B (non-blank), so no extension
        // on the right.  B: 10..20; next frame space (non-blank), no ext.
        CHECK(point_near(r.words[0].points[0], 0, 0));
        CHECK(point_near(r.words[0].points[1], 20, 0));
        CHECK(r.words[1].text == "C");
        CHECK(near(r.words[1].confidence, 0.3, 1e-6));
        // C: 30..40; left prev space (non-blank), right frame 4 blank => 45.
        CHECK(point_near(r.words[1].points[0], 30, 0));
        CHECK(point_near(r.words[1].points[1], 45, 0));
    }
}

}  // namespace

int main() {
    test_empty_line();
    test_single_character();
    test_repeated_chars_blanks();
    test_rotated_quad();
    test_padding_and_clamp();
    test_resized_to_crop_scale();
    test_words_and_spaces();
    if (failures == 0) {
        std::printf("test_ctc_align: ALL PASS\n");
        return 0;
    }
    std::printf("test_ctc_align: %d FAILURE(S)\n", failures);
    return 1;
}
