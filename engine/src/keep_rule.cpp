#include "keep_rule.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>

#include "util.h"

namespace quesel_ocr {
namespace {

bool is_digit(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0x6F0 && c <= 0x6F9);
}
bool is_latin(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
bool is_upper(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 0xC0 && c <= 0xDE && c != 0xD7) || (c >= 0x391 && c <= 0x3A9) ||
           (c >= 0x400 && c <= 0x42F);
}
bool is_sign(uint32_t c) {
    if (c < 0x80) return !is_latin(c) && !is_digit(c);
    switch (c) {
        case 0xD7: case 0xF7: case 0x60C: case 0x61B: case 0x61F: case 0x6D4: case 0x964: case 0x965: return true;
        default: break;
    }
    return (c >= 0xA1 && c <= 0xBF) || (c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F) ||
           (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) ||
           (c >= 0xFF5B && c <= 0xFF65);
}

// Logistic regression on 122,807 lines of the development pictures read by three phones, weighted by words
// (runs/pad/keepsim.py --dump; same statistics in the same order).
constexpr double kWeight[] = {
    -12.047, -0.24356, 0.39332, -0.052099, 0.7877, 1.6292, 0.93683, 0.53397,
    0.41361, 0.021895, 0.11106, -0.079288, -0.38915, -0.22468, -0.025526, -1.2537,
    -2.2424, -0.089397, 0.2564, 0.1837, 2.1822, -0.37909, 4.2903, -0.96632,
    0.65425, -0.38759, 0.37193, 5.9535, 5.8932, 0.62837, -0.21592, 1.2938,
};

}  // namespace

double keep_chance(const KeepSignals& s) {
    double chars = 0, digits = 0, signs = 0, upper = 0, latin = 0, cjk = 0;
    for (size_t i = 0; i < s.text.size();) {
        const uint32_t c = utf8_next_cp(s.text, &i);
        if (c == ' ') continue;
        ++chars;
        digits += is_digit(c);
        signs += is_sign(c);
        upper += is_upper(c);
        latin += is_latin(c);
        cjk += c >= 0x3040 && c <= 0x9FFF;
    }
    const double m = std::max(1.0, chars);
    digits /= m, signs /= m, upper /= m, latin /= m, cjk /= m;
    const double letters = chars > 0 ? 1.0 - digits - signs : 0.0;
    const double q = std::clamp(s.confidence, 0.001, 0.999), lg = std::log(q / (1.0 - q)), lm = std::log(m);
    const double h = std::max(1.0, s.height), w = std::max(1.0, s.width);
    const double x[] = {1.0, lg, std::max(0.0, lg - 1.4), std::max(0.0, lg - 3.0), lm, letters, digits, s.p1, s.p2,
                        std::log(h), std::log(w / h / m), upper, m == 1.0 ? 1.0 : 0.0, m == 2.0 ? 1.0 : 0.0, lm * lg,
                        latin, cjk, letters * lg, cjk * lg, std::log(static_cast<double>(std::max<size_t>(1, s.page_lines))),
                        s.det_score, s.min_prob, s.peak_min_prob, s.peak_min_margin, s.known,
                        std::log1p(static_cast<double>(s.longest_known)), s.readers_agree ? 1.0 : 0.0, s.base_confidence,
                        s.confidence - s.base_confidence, s.longest_known >= 4 ? s.known : 0.0, s.peak_min_prob * lm,
                        s.known * latin};
    static_assert(std::size(x) == std::size(kWeight), "one weight per statistic");
    double z = 0.0;
    for (size_t i = 0; i < std::size(x); ++i) z += kWeight[i] * x[i];
    return 1.0 / (1.0 + std::exp(-z));
}

size_t keep_words(const std::string& text) {
    size_t n = 0;
    bool in = false;
    for (const char c : text) {
        if (c != ' ' && !in) ++n;
        in = c != ' ';
    }
    return std::max<size_t>(1, n);
}

}  // namespace quesel_ocr
