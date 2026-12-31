#include "number_merge.h"

#include <algorithm>
#include <string>
#include <vector>

#include "rtl_order.h"
#include "util.h"

namespace quesel_ocr {
namespace {

enum Kind { kSpace, kDigit, kLetter, kOther };

uint32_t cp_of(const std::string& s) {
    size_t i = 0;
    return s.empty() ? 0 : utf8_next_cp(s, &i);
}

Kind kind_of(uint32_t c) {
    if (c == ' ') return kSpace;
    if (is_digit_cp(c)) return kDigit;
    // Arabic comma, semicolon, question mark and marks count as punctuation.
    if (c == 0x60C || c == 0x61B || c == 0x61F || c == 0x640 || (c >= 0x64B && c <= 0x65F) || c == 0x6D4)
        return kOther;
    return is_rtl_cp(c) || is_latin_cp(c) ? kLetter : kOther;
}

struct Glyph {
    Kind kind;
    double first, last, peak;  // position along the crop, 0..1
    float prob;
};

std::vector<Glyph> chars_of(const RecOutcome& o) {
    std::vector<Glyph> v;
    // Output frames cover the padded input; only resized_width of it is the crop.
    const double k = o.num_frames > 0 && o.resized_width > 0
                         ? static_cast<double>(o.padded_width) / o.num_frames / o.resized_width : 0.0;
    for (const CtcCharSpan& s : o.chars)
        v.push_back({kind_of(cp_of(s.text)), k * s.first_frame, k * (s.last_frame + 1),
                     k * (s.peak_frame + 0.5), s.peak_prob});
    return v;
}

// '0'..'9' for a digit of any series.
char value(const std::string& s) {
    const uint32_t c = cp_of(s);
    return static_cast<char>('0' + (c < 0x80 ? c - '0' : c >= 0xFF10 ? c - 0xFF10 : c >= 0x6F0 ? c - 0x6F0 : c - 0x660));
}

}  // namespace

bool may_hold_number(const RecOutcome& line) {
    const std::vector<CtcCharSpan>& c = line.chars;
    // A stretch of about one line height without a character: the reader may have passed over a
    // number. px: input pixels per frame, the input is 48 px high.
    const double px = line.num_frames > 0 ? static_cast<double>(line.padded_width) / line.num_frames : 0.0;
    for (size_t i = 1; i < c.size(); ++i)
        if (px * (c[i].first_frame - c[i - 1].last_frame) >= 44.0) return true;
    if (!c.empty() && (px * c.front().first_frame >= 44.0 || line.resized_width - px * (c.back().last_frame + 1) >= 44.0)) return true;
    for (size_t i = 0; i < c.size(); ++i) {
        const uint32_t cp = cp_of(c[i].text);
        if (is_digit_cp(cp)) return true;
        if (cp == 0x639 && c.size() > 1 && (i == 0 || c[i - 1].text == " ") &&
            (i + 1 == c.size() || c[i + 1].text == " "))
            return true;
    }
    return false;
}

int merge_numbers(const RecOutcome& base, const RecOutcome& alt, RecOutcome* out) {
    const std::vector<Glyph> x = chars_of(base), y = chars_of(alt);
    if (x.empty() || y.empty() || x.back().last <= 0.0 || y.back().last <= 0.0) return 0;
    struct Stretch { double s, e; };
    std::vector<Stretch> d;
    for (const std::vector<Glyph>* v : {&x, &y})
        for (const Glyph& c : *v)
            if (c.kind == kDigit) d.push_back({c.first, c.last});
    if (d.empty()) return 0;
    std::sort(d.begin(), d.end(), [](const Stretch& a, const Stretch& b) { return a.s < b.s; });
    std::vector<Stretch> g;
    for (const Stretch& t : d) {
        bool apart = g.empty();
        if (!apart && t.s > g.back().e)
            for (const std::vector<Glyph>* v : {&x, &y})
                for (const Glyph& c : *v)
                    apart = apart || (c.kind == kLetter && c.peak > g.back().e && c.peak < t.s);
        if (apart) g.push_back(t);
        else g.back().e = std::max(g.back().e, t.e);
    }
    auto range = [](const std::vector<Glyph>& v, const Stretch& t, size_t* b, size_t* e) {
        *b = 0;
        while (*b < v.size() && v[*b].peak < t.s) ++*b;
        *e = *b;
        while (*e < v.size() && v[*e].peak <= t.e) ++*e;
        // The spaces on both sides belong to the number.
        while (*b > 0 && v[*b - 1].kind == kSpace) --*b;
        while (*e < v.size() && v[*e].kind == kSpace) ++*e;
    };
    const double to_base = base.num_frames > 0 && alt.num_frames > 0 && alt.resized_width > 0 && base.padded_width > 0
        ? (static_cast<double>(alt.padded_width) / alt.num_frames / alt.resized_width) *
          (static_cast<double>(base.num_frames) * base.resized_width / base.padded_width) : 1.0;
    // Without letters around it nothing confirms the crop of a number: the surer reading wins.
    bool letters = false;
    for (const Glyph& c : x) letters = letters || c.kind == kLetter;
    // Values of the digits in [b, e) and their mean probability.
    auto digits = [](const std::vector<Glyph>& v, const RecOutcome& o, size_t b, size_t e, std::string* val) {
        double p = 0.0;
        for (size_t k = b; k < e; ++k)
            if (v[k].kind == kDigit) { *val += value(o.chars[k].text); p += v[k].prob; }
        return val->empty() ? 0.0 : p / static_cast<double>(val->size());
    };
    std::vector<CtcCharSpan> chars;
    size_t pos = 0;
    int changed = 0;
    for (const Stretch& t : g) {
        size_t xb, xe, yb, ye;
        range(x, t, &xb, &xe);
        range(y, t, &yb, &ye);
        if (xb < pos) continue;
        std::string xv, yv;
        const double xp = digits(x, base, xb, xe, &xv), yp = digits(y, alt, yb, ye, &yv);
        bool alt_letter = false;
        for (size_t k = yb; k < ye; ++k) alt_letter = alt_letter || y[k].kind == kLetter;
        const bool same = xv == yv;
        // A number that base does not have at all must be surer.
        const bool take = !yv.empty() && !alt_letter && yp >= (xv.empty() ? 0.85 : 0.5) &&
                          (letters || same || yp > xp);
        if (!take) continue;
        // Spaces around the number: where either reading has one.
        std::vector<CtcCharSpan> piece;
        auto from_alt = [&](size_t k) {
            piece.push_back(alt.chars[k]);
            for (int* f : {&piece.back().first_frame, &piece.back().last_frame, &piece.back().peak_frame})
                *f = std::clamp(static_cast<int>(*f * to_base + 0.5), 0, std::max(0, base.num_frames - 1));
        };
        size_t xl = xb, xr = xe, yl = yb, yr = ye;  // without the spaces
        while (xl < xe && x[xl].kind == kSpace) ++xl;
        while (xr > xl && x[xr - 1].kind == kSpace) --xr;
        while (yl < ye && y[yl].kind == kSpace) ++yl;
        while (yr > yl && y[yr - 1].kind == kSpace) --yr;
        if (xl > xb) piece.push_back(base.chars[xb]);
        else if (yl > yb) from_alt(yb);
        if (same) {
            // The same number: only its digit codes are alt's, separators (45.90) stay base's.
            size_t q = yl;
            for (size_t k = xl; k < xr; ++k) {
                piece.push_back(base.chars[k]);
                if (x[k].kind != kDigit) continue;
                while (y[q].kind != kDigit) ++q;
                piece.back().text = alt.chars[q++].text;
            }
        } else {
            for (size_t k = yl; k < yr; ++k) from_alt(k);
        }
        if (xr < xe) piece.push_back(base.chars[xe - 1]);
        else if (yr < ye) from_alt(ye - 1);
        std::string was, is;
        for (size_t k = xb; k < xe; ++k) was += base.chars[k].text;
        for (const CtcCharSpan& c : piece) is += c.text;
        if (was == is) continue;
        chars.insert(chars.end(), base.chars.begin() + static_cast<long>(pos), base.chars.begin() + static_cast<long>(xb));
        chars.insert(chars.end(), piece.begin(), piece.end());
        pos = xe;
        ++changed;
    }
    if (!changed) return 0;
    chars.insert(chars.end(), base.chars.begin() + static_cast<long>(pos), base.chars.end());
    *out = base;
    out->chars = std::move(chars);
    spell_text(true, true, out);
    return changed;
}

}  // namespace quesel_ocr
