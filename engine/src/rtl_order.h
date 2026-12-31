// Visual to logical character order of right-to-left lines.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace quesel_ocr {

// Visual left-to-right (what PaddleOCR's Arabic reader emits) -> logical
// order, following the Unicode bidi rules for a right-to-left line.  Left-to-
// right runs (Latin words, numbers) keep their internal order; the line order
// of runs and right-to-left characters is reversed.  A run continues across
// neutral characters (spaces, punctuation) only after a Latin letter (bidi W7:
// numbers after a Latin word are left-to-right) or across a single number
// separator between digits ("45:90", "25.5"); numbers separated by spaces in
// Arabic text are separate runs, so "2011 1ی" keeps its order.  Number signs
// follow bidi W2/W5 (see below).
inline bool is_rtl_cp(uint32_t cp) {
    // Arabic-Indic digits, their number separators and per-mille signs
    // (U+0660-066C, U+06F0-06F9, U+0609-060A) are numbers (bidi AN/EN), not
    // right-to-left letters: they keep their order.
    if ((cp >= 0x0660 && cp <= 0x066C) || (cp >= 0x06F0 && cp <= 0x06F9) ||
        cp == 0x0609 || cp == 0x060A) return false;
    return (cp >= 0x0590 && cp <= 0x05FF) || (cp >= 0xFB1D && cp <= 0xFB4F) ||
           (cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
           (cp >= 0x08A0 && cp <= 0x08FF) || (cp >= 0x0870 && cp <= 0x089F) ||
           (cp >= 0xFB50 && cp <= 0xFDFF) || (cp >= 0xFE70 && cp <= 0xFEFF);
}
inline bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669) ||
           (cp >= 0x06F0 && cp <= 0x06F9) || (cp >= 0xFF10 && cp <= 0xFF19);
}
inline bool is_latin_cp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
           (cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF) ||
           (cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x0400 && cp <= 0x052F) ||
           // the other scripts written from left to right: Indic to Tibetan, Myanmar and Georgian,
           // Hangul, Ethiopic, Khmer, kana, Chinese characters
           (cp >= 0x0900 && cp <= 0x109F && cp != 0x0964 && cp != 0x0965) || (cp >= 0x10A0 && cp <= 0x139F) || (cp >= 0x1780 && cp <= 0x17FF) ||
           (cp >= 0x3041 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7A3);
}
inline bool is_ltr_strong(uint32_t cp) { return is_digit_cp(cp) || is_latin_cp(cp); }

// Number-attached signs (bidi ET next to a digit): %, Arabic percent and
// per-mille, currency, degree, plus, number sign.
inline bool is_number_sign(uint32_t cp) {
    return cp == '%' || cp == 0x066A || cp == 0x0609 || cp == 0x060A || cp == '$' ||
           cp == 0x20AC || cp == 0x00A3 || cp == 0x00B0 || cp == '+' || cp == '#';
}
// Single separators inside a number (bidi CS/ES between two digits).
inline bool is_number_sep(uint32_t cp) {
    return cp == '.' || cp == ',' || cp == ':' || cp == '/' || cp == '-' || cp == '+' ||
           cp == 0x066B || cp == 0x066C;
}

// The other bracket of a pair, or nullptr.
inline const char* mirrored_bracket(uint32_t cp) {
    switch (cp) {
        case '(': return ")";
        case ')': return "(";
        case '[': return "]";
        case ']': return "[";
        case '{': return "}";
        case '}': return "{";
        case '<': return ">";
        case '>': return "<";
        case 0x00AB: return "\u00BB";
        case 0x00BB: return "\u00AB";
        case 0x2039: return "\u203A";
        case 0x203A: return "\u2039";
        default: return nullptr;
    }
}
inline bool is_closing_bracket(uint32_t cp) {
    return cp == ')' || cp == ']' || cp == '}' || cp == '>' || cp == 0x00BB || cp == 0x203A;
}
// Marks that end a clause and are written against the word before them.
inline bool is_clause_mark(uint32_t cp) {
    return cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x06D4 || cp == '.' || cp == ',' ||
           cp == ':' || cp == '!';
}
inline bool is_rtl_letter_cp(uint32_t cp) {
    return is_rtl_cp(cp) && !is_clause_mark(cp) && cp != 0x066A;
}

// Logical order of the characters of a right-to-left line given in visual
// left-to-right order: result[m] is the visual index of logical character m. Brackets
// outside the left-to-right runs are drawn mirrored (bidi L4): (*mirrored)[i] is set for visual
// character i when its text is the other bracket of the pair (mirrored_bracket).
inline std::vector<size_t> rtl_logical_char_order(const std::vector<uint32_t>& cps,
                                                  std::vector<char>* mirrored = nullptr) {
    const size_t n = cps.size();
    // Left-to-right runs [first, last] in visual order.
    std::vector<std::pair<size_t, size_t>> runs;
    size_t i = 0;
    while (i < n) {
        if (!is_ltr_strong(cps[i])) {
            ++i;
            continue;
        }
        size_t last = i;
        bool latin = is_latin_cp(cps[i]);
        size_t j = i + 1;
        while (j < n && !is_rtl_cp(cps[j])) {
            if (is_ltr_strong(cps[j])) {
                const size_t gap = j - last - 1;
                const bool sep = gap == 1 && is_digit_cp(cps[last]) && is_digit_cp(cps[j]) &&
                                 is_number_sep(cps[last + 1]);
                if (gap > 0 && !latin && !sep) break;
                last = j;
                latin |= is_latin_cp(cps[j]);
            }
            ++j;
        }
        // Signs (%, $, ...) attach to a number only when it is a European number
        // (bidi W5): the first strong character before it in logical order (to
        // its right on screen) is Latin or the line start.  After an Arabic
        // letter the number is an Arabic number (W2) and the sign stays a
        // separate neutral: "خصم 50% اليوم" is shown as "اليوم %50 خصم".
        bool arabic_number = false;
        for (size_t q = last + 1; q < n; ++q) {
            if (is_rtl_cp(cps[q])) { arabic_number = true; break; }
            if (is_latin_cp(cps[q])) break;
        }
        size_t first = i;
        if (!arabic_number) {
            if (first > 0 && is_digit_cp(cps[first]) && is_number_sign(cps[first - 1]) &&
                (runs.empty() || runs.back().second < first - 1))
                --first;
            if (last + 1 < n && is_digit_cp(cps[last]) && is_number_sign(cps[last + 1])) ++last;
        }
        // "Foo (bar)": the bracket that closes one opened inside the run belongs to the run.
        if (latin && last + 1 < n && is_closing_bracket(cps[last + 1])) {
            int open = 0;
            for (size_t q = first; q <= last; ++q)
                open += is_closing_bracket(cps[q]) ? -1 : (mirrored_bracket(cps[q]) ? 1 : 0);
            if (open > 0) ++last;
        }
        runs.emplace_back(first, last);
        i = last + 1;
    }
    // Emit from right to left: runs as a whole (visual order), other characters one by one.
    std::vector<size_t> order;
    order.reserve(n);
    if (mirrored) mirrored->assign(n, 0);
    size_t r = runs.size();
    size_t k = n;
    while (k > 0) {
        if (r > 0 && runs[r - 1].second == k - 1) {
            for (size_t q = runs[r - 1].first; q <= runs[r - 1].second; ++q) order.push_back(q);
            k = runs[r - 1].first;
            --r;
        } else {
            order.push_back(k - 1);
            if (mirrored && mirrored_bracket(cps[k - 1])) (*mirrored)[k - 1] = 1;
            --k;
        }
    }
    return order;
}

}  // namespace quesel_ocr
