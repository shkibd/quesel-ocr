// --keep-rule: words of the language are likelier right than signs and torn letters, and the statistics survive empty input.
#include <cmath>
#include <cstdio>

#include "keep_rule.h"

using namespace quesel_ocr;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    KeepSignals good;
    good.text = "Settings and privacy";
    good.confidence = good.base_confidence = 0.98;
    good.p1 = 0.9, good.p2 = 0.05;
    good.width = 420, good.height = 34;
    good.det_score = 0.85;
    good.min_prob = 0.8, good.peak_min_prob = 0.95, good.peak_min_margin = 0.9;
    good.known = 1.0, good.longest_known = 8;
    good.page_lines = 12;
    KeepSignals bad = good;
    bad.text = "~i";
    bad.confidence = bad.base_confidence = 0.52;
    bad.p1 = 0.3, bad.p2 = 0.25;
    bad.width = 30, bad.height = 28;
    bad.det_score = 0.5;
    bad.min_prob = 0.2, bad.peak_min_prob = 0.25, bad.peak_min_margin = 0.05;
    bad.known = 0.0, bad.longest_known = 0;
    CHECK(keep_chance(good) > 0.7);
    CHECK(keep_chance(bad) < 0.2);
    KeepSignals less = good;
    less.confidence = less.base_confidence = 0.6, less.peak_min_prob = 0.3, less.peak_min_margin = 0.1;
    CHECK(keep_chance(less) < keep_chance(good));
    KeepSignals none;
    CHECK(std::isfinite(keep_chance(none)));
    none.confidence = 1.0;
    CHECK(std::isfinite(keep_chance(none)));
    CHECK(keep_words("") == 1 && keep_words("one") == 1 && keep_words(" two  words ") == 2);
    std::printf(fails ? "%d failed\n" : "ok\n", fails);
    return fails != 0;
}
