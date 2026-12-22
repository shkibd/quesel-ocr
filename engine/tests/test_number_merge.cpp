// Numbers of a second reading put into an Arabic-script line (--rec-arabic-numbers).
#include <cstdio>

#include "number_merge.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// One character per position, in visual left-to-right order; "" leaves the position empty.
static quesel_ocr::RecOutcome line(const std::vector<std::string>& cs, int step = 2) {
    quesel_ocr::RecOutcome o;
    o.ok = true;
    for (size_t i = 0; i < cs.size(); ++i) {
        if (cs[i].empty()) continue;
        quesel_ocr::CtcCharSpan s;
        s.text = cs[i];
        s.first_frame = s.last_frame = s.peak_frame = static_cast<int>(static_cast<size_t>(step) * i);
        s.prob = s.peak_prob = 0.9f;
        o.chars.push_back(s);
    }
    o.num_frames = step * static_cast<int>(cs.size());
    o.resized_width = o.padded_width = 8 * o.num_frames;
    quesel_ocr::spell_text(true, true, &o);
    return o;
}

int main() {
    using quesel_ocr::merge_numbers;
    using quesel_ocr::RecOutcome;
    // Dropped and wrong digits, and a missing space, come from the second reading.
    const RecOutcome a = line({"۲", "۰", "۲", "", " ", "ر", "د", "", "۳", "۰"});
    CHECK(a.text == "۳۰در ۲۰۲");
    RecOutcome m;
    const RecOutcome b = line({"۲", "۰", "۲", "۶", " ", "ز", "د", " ", "۳", "۰"});
    CHECK(merge_numbers(a, b, &m) == 2);
    CHECK(m.text == "۳۰ در ۲۰۲۶");  // the letters stay the first reading's
    // The same with another number of output frames.
    CHECK(merge_numbers(a, line({"۲", "۰", "۲", "۶", " ", "ز", "د", " ", "۳", "۰"}, 3), &m) == 2);
    CHECK(m.text == "۳۰ در ۲۰۲۶");
    // A letter read for a digit.
    const RecOutcome c = line({"ة", "ع", "ا", "س", " ", "ع", " ", "ل", "ب", "ق"});
    CHECK(quesel_ocr::may_hold_number(c));
    CHECK(merge_numbers(c, line({"ة", "ع", "ا", "س", " ", "8", " ", "ل", "ب", "ق"}), &m) == 1);
    CHECK(m.text == "قبل 8 ساعة");
    // The same number keeps its own separator and takes the digit codes and the spaces.
    CHECK(merge_numbers(line({"٤", "٥", ".", "٩", "", "ل", "ب"}), line({"4", "5", ",", "9", " ", "ل", "ب"}), &m) == 1);
    CHECK(m.text == "بل 45.9");
    // Nothing to take: no digits in the second reading, or the same ones.
    CHECK(merge_numbers(a, line({"ز", "د", "", "", " ", "ر", "د", "", "س", "ب"}), &m) == 0);
    CHECK(merge_numbers(a, a, &m) == 0);
    CHECK(!quesel_ocr::may_hold_number(line({"ع", "ا", "س"})));
    if (!fails) std::printf("ok\n");
    return fails ? 1 : 0;
}
