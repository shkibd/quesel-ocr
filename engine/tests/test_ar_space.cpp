// Tests for the Arabic/Sorani space-only corrector: the character-preservation
// invariant, a known missing-space case and a known phantom-space case.

#include <cstdio>
#include <string>
#include <vector>

#include "ar_space.h"
#include "recognizer.h"

namespace {

int failures = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::printf("FAIL line %d: %s\n", line, expr);
        ++failures;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

std::string strip_spaces(const std::string& s) {
    std::string out;
    for (char c : s)
        if (c != ' ') out += c;
    return out;
}

quesel_ocr::CtcCharSpan span(const char* text, int first, int last, int peak) {
    quesel_ocr::CtcCharSpan s;
    s.text = text;
    s.first_frame = first;
    s.last_frame = last;
    s.peak_frame = peak;
    s.prob = 0.9f;
    s.peak_prob = 0.9f;
    return s;
}

quesel_ocr::RecOutcome outcome(const std::string& text, const std::vector<int>& map,
                          std::vector<quesel_ocr::CtcCharSpan> chars, int frames,
                          float space_p) {
    quesel_ocr::RecOutcome oc;
    oc.ok = true;
    oc.text = text;
    oc.text_span = map;
    oc.chars = std::move(chars);
    oc.num_frames = frames;
    oc.resized_width = 32;
    oc.padded_width = 32;
    oc.path.assign(static_cast<size_t>(frames), quesel_ocr::RecFrame{});
    for (auto& f : oc.path) f.space_p = space_p;
    return oc;
}

void test_dual_joining() {
    CHECK(!quesel_ocr::arabic_dual_joining(0x0627));  // ا
    CHECK(!quesel_ocr::arabic_dual_joining(0x062F));  // د
    CHECK(!quesel_ocr::arabic_dual_joining(0x0648));  // و
    CHECK(!quesel_ocr::arabic_dual_joining(0x0629));  // ة
    CHECK(!quesel_ocr::arabic_dual_joining(0x06D5));  // ە
    CHECK(quesel_ocr::arabic_dual_joining(0x0628));   // ب
    CHECK(quesel_ocr::arabic_dual_joining(0x0647));   // ه
}

void test_insert_missing_space() {
    // "اب" with a high space-class probability between the two peaks: the
    // corrector inserts one ASCII space and keeps every letter.
    std::vector<quesel_ocr::CtcCharSpan> chars = {span("ا", 0, 1, 0), span("ب", 5, 6, 6)};
    quesel_ocr::RecOutcome oc = outcome("اب", {0, 1}, std::move(chars), 8, 0.9f);
    quesel_ocr::ArSpaceParams p;
    p.enabled = true;
    p.ins = 0.5;
    p.del = -0.5;
    p.w_gap = 0.0;
    p.w_ink = 0.0;
    p.w_gappx = 0.0;
    std::string text;
    std::vector<quesel_ocr::CtcCharSpan> spans;
    quesel_ocr::ArSpaceStats stats;
    CHECK(quesel_ocr::ar_correct_spaces(p, cv::Mat(), oc, &text, &spans, &stats));
    CHECK(text == "ا ب");
    CHECK(stats.inserted == 1 && stats.deleted == 0);
    CHECK(spans.size() == 3);
    CHECK(spans[1].text == " ");
    CHECK(strip_spaces(text) == strip_spaces(oc.text));
}

void test_delete_phantom_space() {
    // "ا ب" with no space-class evidence: the corrector deletes the space.
    std::vector<quesel_ocr::CtcCharSpan> chars = {span("ا", 0, 1, 0), span(" ", 2, 3, 2),
                                             span("ب", 4, 5, 5)};
    quesel_ocr::RecOutcome oc = outcome("ا ب", {0, 1, 2}, std::move(chars), 8, 0.0f);
    quesel_ocr::ArSpaceParams p;
    p.enabled = true;
    p.ins = 0.5;
    p.del = -0.5;
    p.w_gap = 0.0;
    p.w_ink = 0.0;
    p.w_gappx = 0.0;
    std::string text;
    std::vector<quesel_ocr::CtcCharSpan> spans;
    quesel_ocr::ArSpaceStats stats;
    CHECK(quesel_ocr::ar_correct_spaces(p, cv::Mat(), oc, &text, &spans, &stats));
    CHECK(text == "اب");
    CHECK(stats.inserted == 0 && stats.deleted == 1);
    CHECK(spans.size() == 2);
    CHECK(strip_spaces(text) == strip_spaces(oc.text));
}

void test_disabled_and_no_map() {
    std::vector<quesel_ocr::CtcCharSpan> chars = {span("ا", 0, 1, 0), span("ب", 2, 3, 3)};
    quesel_ocr::RecOutcome oc = outcome("اب", {0, 1}, std::move(chars), 4, 0.9f);
    quesel_ocr::ArSpaceParams p;  // enabled = false
    std::string text;
    std::vector<quesel_ocr::CtcCharSpan> spans;
    CHECK(!quesel_ocr::ar_correct_spaces(p, cv::Mat(), oc, &text, &spans, nullptr));
    CHECK(text == oc.text && spans.size() == oc.chars.size());

    p.enabled = true;
    quesel_ocr::RecOutcome tess = oc;
    tess.text_span.clear();  // Tesseract-style outcome: no text -> span map
    CHECK(!quesel_ocr::ar_correct_spaces(p, cv::Mat(), tess, &text, &spans, nullptr));
}

}  // namespace

int main() {
    test_dual_joining();
    test_insert_missing_space();
    test_delete_phantom_space();
    test_disabled_and_no_map();
    if (failures == 0) {
        std::printf("test_ar_space: all checks passed\n");
        return 0;
    }
    std::printf("test_ar_space: %d failure(s)\n", failures);
    return 1;
}
