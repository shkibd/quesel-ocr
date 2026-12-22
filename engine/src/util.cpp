#include "util.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace quesel_ocr {

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    static const char* hex = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += hex[(c >> 4) & 0xF];
                    out += hex[c & 0xF];
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

static bool is_space_codepoint(uint32_t cp) {
    // Mirrors Python str.isspace() for the characters that can appear in OCR
    // output (ASCII whitespace plus the common Unicode space separators).
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D)) return true;
    if (cp >= 0x1C && cp <= 0x1F) return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F) return true;
    if (cp == 0x3000) return true;
    return false;
}

bool text_is_blank(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        size_t len = 1;
        if (c >= 0x80) {
            if ((c & 0xE0) == 0xC0) {
                len = 2;
                cp = c & 0x1F;
            } else if ((c & 0xF0) == 0xE0) {
                len = 3;
                cp = c & 0x0F;
            } else if ((c & 0xF8) == 0xF0) {
                len = 4;
                cp = c & 0x07;
            } else {
                return false;  // invalid UTF-8: treat as text
            }
            if (i + len > s.size()) return false;
            for (size_t k = 1; k < len; ++k) {
                const unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xC0) != 0x80) return false;
                cp = (cp << 6) | (cc & 0x3F);
            }
        }
        if (!is_space_codepoint(cp)) return false;
        i += len;
    }
    return true;
}

bool parse_int(const std::string& s, int* out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    *out = static_cast<int>(v);
    return true;
}

uint32_t utf8_next_cp(const std::string& s, size_t* i) {
    const unsigned char c = static_cast<unsigned char>(s[*i]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
    if (*i + len > s.size()) { *i += 1; return 0xFFFD; }
    for (size_t k = 1; k < len; ++k)
        cp = (cp << 6) | (static_cast<unsigned char>(s[*i + k]) & 0x3F);
    *i += len;
    return cp;
}

namespace {
bool is_number_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) ||
           (cp >= 0x06F0 && cp <= 0x06F9) || (cp >= 0xFF10 && cp <= 0xFF19);
}
}  // namespace

bool is_arabic_letter_cp(uint32_t cp) {
    if ((cp >= 0x0660 && cp <= 0x066C) || (cp >= 0x06F0 && cp <= 0x06F9) ||
        (cp >= 0x0600 && cp <= 0x060F))
        return false;
    return (cp >= 0x0610 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
           (cp >= 0x0870 && cp <= 0x08FF) || (cp >= 0xFB50 && cp <= 0xFDFF) ||
           (cp >= 0xFE70 && cp <= 0xFEFF);
}

int bidi_kind(uint32_t cp) {
    if (is_number_cp(cp)) return 2;
    if ((cp >= 0x05D0 && cp <= 0x05FF) || (cp >= 0x0591 && cp <= 0x05C7) ||
        (cp >= 0xFB1D && cp <= 0xFB4F) || is_arabic_letter_cp(cp))
        return 1;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
        (cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF) ||
        (cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x0400 && cp <= 0x052F))
        return 2;
    return 0;
}

namespace {
bool is_latin_letter_cp(uint32_t cp) { return bidi_kind(cp) == 2 && !is_number_cp(cp); }
// Logical order: Arabic letter then Latin letter or digit, or Latin letter then
// Arabic letter.  A digit followed by an Arabic letter stays one word: Kurdish
// and Persian attach suffixes to numbers ("1994دا", "1ی").
bool split_pair(uint32_t a, uint32_t b) {
    return (is_arabic_letter_cp(a) && bidi_kind(b) == 2) ||
           (is_latin_letter_cp(a) && is_arabic_letter_cp(b));
}
uint32_t first_cp(const std::string& s) {
    if (s.empty()) return 0;
    size_t i = 0;
    return utf8_next_cp(s, &i);
}
}  // namespace

bool arabic_ltr_boundary_visual(const std::string& left, const std::string& right) {
    // In a right-to-left line the logically next character is on the left.
    return split_pair(first_cp(right), first_cp(left));
}

bool arabic_ltr_split_pair(uint32_t a, uint32_t b) { return split_pair(a, b); }

bool clause_split(uint32_t prev, uint32_t mark, uint32_t next) {
    auto hangul = [](uint32_t c) { return c >= 0xAC00 && c <= 0xD7A3; };
    auto letter = [&](uint32_t c) {
        return hangul(c) || (bidi_kind(c) != 0 && !is_number_cp(c));
    };
    if (hangul(next) && (mark == ',' || mark == '.'))
        return hangul(prev) || is_number_cp(prev) || prev == ')' || prev == ']' || prev == '%' ||
               prev == '"' || prev == '\'' || prev == 0x201D || prev == 0x2019;
    return (mark == ',' || mark == ';' || mark == 0x060C || mark == 0x061B) && letter(prev) &&
           letter(next);
}

std::string split_arabic_ltr(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    uint32_t prev = 0;
    for (size_t i = 0; i < s.size();) {
        const size_t st = i;
        const uint32_t cp = utf8_next_cp(s, &i);
        if (prev && split_pair(prev, cp)) out += ' ';
        out.append(s, st, i - st);
        prev = cp;
    }
    return out;
}

std::vector<size_t> rtl_logical_word_order(const std::vector<std::string>& visual_words) {
    const size_t n = visual_words.size();
    // kind per word: 1 right-to-left (any RTL letter), 2 has a Latin letter,
    // 3 number only, 0 neutral.
    std::vector<int> kind(n, 0);
    for (size_t k = 0; k < n; ++k) {
        bool rtl = false, latin = false, num = false;
        for (size_t i = 0; i < visual_words[k].size();) {
            const uint32_t cp = utf8_next_cp(visual_words[k], &i);
            const int b = bidi_kind(cp);
            rtl |= b == 1;
            num |= b == 2 && is_number_cp(cp);
            latin |= b == 2 && !is_number_cp(cp);
        }
        kind[k] = rtl ? 1 : (latin ? 2 : (num ? 3 : 0));
    }
    // Same runs as rtl_logical_char_order (rtl_order.h), at word level: a
    // left-to-right run continues over neutral words to the next Latin/number
    // word only after a Latin word; runs keep their order, the rest reverses.
    std::vector<std::pair<size_t, size_t>> runs;
    size_t i = 0;
    while (i < n) {
        if (kind[i] != 2 && kind[i] != 3) { ++i; continue; }
        size_t last = i;
        bool latin = kind[i] == 2;
        for (size_t j = i + 1; j < n && kind[j] != 1; ++j) {
            if (kind[j] != 2 && kind[j] != 3) continue;
            if (!latin) break;
            last = j;
            latin |= kind[j] == 2;
        }
        runs.emplace_back(i, last);
        i = last + 1;
    }
    std::vector<size_t> order;
    order.reserve(n);
    size_t r = runs.size();
    size_t k = n;
    while (k > 0) {
        if (r > 0 && runs[r - 1].second == k - 1) {
            for (size_t q = runs[r - 1].first; q <= runs[r - 1].second; ++q) order.push_back(q);
            k = runs[r - 1].first;
            --r;
        } else {
            order.push_back(k - 1);
            --k;
        }
    }
    return order;
}

bool model_in_list(const std::string& list, const std::string& dir) {
    if (list.empty() || dir.empty()) return false;
    std::string d = dir;
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    const size_t s = d.rfind('/');
    const std::string base = s == std::string::npos ? d : d.substr(s + 1);
    size_t b = 0;
    while (b <= list.size()) {
        size_t e = list.find(',', b);
        if (e == std::string::npos) e = list.size();
        if (list.compare(b, e - b, base) == 0 && e > b) return true;
        b = e + 1;
    }
    return false;
}

}  // namespace quesel_ocr
