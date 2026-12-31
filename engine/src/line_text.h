// Text of a line: scripts, letters, symbols, Arabic-script spelling, word texts.
#ifndef QUESEL_OCR_LINE_TEXT_H
#define QUESEL_OCR_LINE_TEXT_H

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ar_lexicon.h"
#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

// Word texts must follow the line text, which readers may post-process (right-to-left
// reordering, mark stripping, digit mapping). CTC spans are in visual order, so for lines
// with right-to-left characters the visual word boxes map to the logical words in bidi
// order (reversed, with Latin/number runs kept in order; rtl_logical_word_order).
bool has_rtl_char(const std::string& s);

void assign_word_texts(const std::string& line_text, const std::array<Point, 4>& line_pts,
                       float line_conf, std::vector<Word>* words);

uint32_t next_cp(const std::string& s, size_t* i);

// Class of one code point for routing: only letters vote.
const char* cp_script(uint32_t cp);

std::string no_spaces(std::string s);

// Levenshtein distance in letters, not bytes.
int edit_distance(const std::string& a, const std::string& b);

// Script that at least 60% of the letters belong to ("" when unclear).
std::string dominant_script(const std::string& s);

int letter_count(const std::string& s);

// `alt` has the letters of `text` and lacks only spaces beside separators (a dot between two parts,
// a dash, a bar, a star).
bool lost_only_sign_spaces(const std::string& alt, const std::string& text);

// A row of icons (a status bar) reads as one letter over and over: "fAfAfAfAfAOXNE8:00".
bool repeats_a_letter(const std::string& s);

// The same with the signs that round and triangular icons are read as ("fō之①ff@淘①").
bool icon_row(const std::string& s);

// A reader that cannot write a script gives blanks for its letters, with a high confidence for
// the digits and signs that are left ("+1 ()," for "UTC+1 (CET), лети").
bool loses_letters(const std::string& alt, const std::string& cur);

bool is_kurdish_ext_cp(uint32_t cp);

// Kurdish/Persian spelling normalisation: when a line uses letters outside the
// Arabic core alphabet, spell the ambiguous Arabic forms the way those
// orthographies do (yeh/alef maksura -> Farsi yeh, heh -> AE).
// Letters only Kurdish (Sorani/Kurmanji) uses, not Persian or Urdu.
bool is_kurdish_only_cp(uint32_t cp);

// Sorani-only letters that mark an Arabic-reader line as Kurdish for
// --rec-ckb: REH WITH SMALL V BELOW, LAM WITH SMALL V, YEH WITH SMALL V,
// OE, AE.
bool is_sorani_only_cp(uint32_t cp);

bool has_sorani_letter(const std::string& s);

// Letters of Uyghur, Urdu, Pashto and Sindhi that neither Sorani nor Arabic or Persian has. The
// Arabic reader writes them, so a page with several of them is not Kurdish.
bool is_other_arabic_script_cp(uint32_t c);

// The lines hold at least 3 such letters, and more of them than of the letters only Sorani has
// (Uyghur shares OE and AE with it).
bool other_arabic_script_page(const std::vector<std::string>& texts);

// HEH becomes AE on this page: it has Kurdish-only letters, and not just stray ones. A misread logo
// can have one on a Persian or Pashto page, and South Azerbaijani has OE. Such pages have many HEH
// and few of those letters; Kurdish has more of them than of HEH. Under 10 HEH one letter is enough.
bool kurdish_heh_page(const std::vector<std::string>& texts);

// --ckb-route-lex: log-likelihood ratio of a text under the Sorani and the
// Arabic word tables.  Words are maximal runs of U+0600..U+06FF code points of
// at least two code points; a word known to neither table is skipped, a word
// known to one table only scores `oov` on the other side.  Adds the ratio to
// *llr and the number of scored words to *words.
void ckb_route_llr(const std::string& s, const ArLexicon& ar, const ArLexicon& ckb,
                   float oov, double* llr, int* words);

// heh_to_ae: also spell HEH as AE (Kurdish only; Persian and Urdu keep HEH).
std::string normalise_arabic_variants(const std::string& s, bool force = false,
                                      bool heh_to_ae = true);

// Count Han/Kana characters and all non-space characters in a UTF-8 string.
void count_cjk_chars(const std::string& s, int* cjk, int* total);

bool is_space_cp(uint32_t cp);

std::vector<uint32_t> decode_and_trim_utf8(const std::string& s);

// Script ranges that the dev error analysis found as icon/pictograph
// misreads: arrows/math/technical/box-drawing/geometric/misc symbols
// (U+2190-U+2BFF), CJK radicals (U+2E80-U+2FDF), emoji/symbol blocks
// (U+1F000-U+1FAFF), private use areas, replacement/BOM characters.
bool is_symbol_cp(uint32_t cp);

bool is_ascii_symbol_cp(uint32_t cp);

bool is_symbol_only_line(const std::vector<uint32_t>& cps);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_LINE_TEXT_H
