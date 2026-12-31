#ifndef QUESEL_OCR_UTIL_H
#define QUESEL_OCR_UTIL_H

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace quesel_ocr {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double median(std::vector<double> values);

std::string join_path(const std::string& dir, const std::string& name);

std::string json_escape(const std::string& s);

// True when Python's str.strip() would produce an empty string (i.e. the text
// consists only of Unicode whitespace).
bool text_is_blank(const std::string& s);

// Parses a decimal integer; returns false when the whole string is not a
// valid integer.
bool parse_int(const std::string& s, int* out);

// True when the last path component of `dir` is one of the comma-separated
// names in `list` (Options::fp32_models).
bool model_in_list(const std::string& list, const std::string& dir);

// Decodes one UTF-8 code point at *i and advances *i (U+FFFD on a cut sequence).
uint32_t utf8_next_cp(const std::string& s, size_t* i);

// Bidi kind of a code point for word splitting and word order:
// 1 = right-to-left letter (Hebrew, Arabic script; not Arabic-Indic digits),
// 2 = left-to-right strong (Latin, Greek, Cyrillic letters; any digits), 0 = other.
int bidi_kind(uint32_t cp);
bool is_arabic_letter_cp(uint32_t cp);

// Inserts a space (logical order) after an Arabic-script letter followed by a
// Latin letter or digit ("متر2" -> "متر 2") and between a Latin letter and a
// following Arabic letter; such pairs are separate words.  A digit followed by
// an Arabic letter stays joined (Kurdish/Persian number suffixes, "1994دا").
std::string split_arabic_ltr(const std::string& s);

// The pair predicate used by split_arabic_ltr (exposed for the annotated
// decoder that keeps a text -> CTC span map).
bool arabic_ltr_split_pair(uint32_t a, uint32_t b);

// A clause mark that belongs to the text before it is directly followed by the next word:
// "a,b" or "a;b" between letters, "a,b" or "a.b" before a Hangul syllable. A space goes between
// the mark and `next`. Not for Chinese and Japanese, which write no space there.
bool clause_split(uint32_t prev, uint32_t mark, uint32_t next);

// The same split for two adjacent characters (UTF-8) of a right-to-left line in
// visual left-to-right order, as CTC spans come out of the reader.
bool arabic_ltr_boundary_visual(const std::string& left, const std::string& right);

// Logical order of the words of a right-to-left line given in visual left-to-
// right order (same runs as the reader's visual-to-logical text reordering):
// result[m] is the visual index of logical word m.
std::vector<size_t> rtl_logical_word_order(const std::vector<std::string>& visual_words);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_UTIL_H
