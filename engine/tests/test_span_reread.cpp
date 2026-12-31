// --cascade-span: which stretch of a line is read again, and how the new reading is put in.
#include <cstdio>
#include <string>

#include "span_reread.h"

using namespace quesel_ocr;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

// Two frames per character; "x" of `bad` get probability 0.5.
static RecOutcome line(const std::string& t, const std::string& bad) {
    RecOutcome r;
    r.ok = true;
    r.text = t;
    for (size_t i = 0; i < t.size(); ++i) {
        CtcCharSpan c;
        c.text = t.substr(i, 1);
        c.first_frame = c.last_frame = c.peak_frame = static_cast<int>(2 * i);
        c.prob = c.peak_prob = bad[i] == 'x' ? 0.5f : 0.99f;
        r.chars.push_back(c);
    }
    r.num_frames = static_cast<int>(2 * t.size()) + 2;
    r.padded_width = 8 * r.num_frames;
    r.resized_width = r.padded_width - 16;
    r.path.assign(static_cast<size_t>(r.num_frames), RecFrame{});
    return r;
}

int main() {
    const RecOutcome a = line("one twe three four", "      x           ");
    FrameSpan s;
    check(unsure_span(a, 0.5, &s), "one unsure word");
    check(s.char_from == 4 && s.char_to == 7, "its characters");
    check(s.from > 4 && s.from <= 8 && s.to > 12 && s.to <= 16, "cut in the spaces");
    check(!unsure_span(a, 0.1, &s), "too long a stretch");
    check(!unsure_span(line("one two", "       "), 0.9, &s), "nothing unsure");
    check(!unsure_span(line("oneword", "  x    "), 1.0, &s), "one word");
    check(unsure_span(a, 0.5, &s), "again");
    RecOutcome p = line("two", "   ");
    const RecOutcome r = with_span(a, s, p);
    check(r.text == "one two three four", r.text.c_str());
    check(r.confidence > a.confidence && r.min_prob > 0.9f, "surer");
    check(r.num_frames == a.num_frames && r.path.size() == a.path.size(), "frames of the line");
    int last = -1;
    bool rising = true;
    for (const CtcCharSpan& c : r.chars) {
        rising = rising && c.first_frame >= last;
        last = c.first_frame;
    }
    check(rising, "characters in order");
    const RecOutcome e = with_span(a, s, line("", ""));
    check(e.text.find("  ") == std::string::npos || e.text == "one  three four", "empty reading");
    std::printf(fails ? "%d failed\n" : "ok\n", fails);
    return fails != 0;
}
