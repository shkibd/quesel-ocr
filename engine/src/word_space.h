#ifndef QUESEL_OCR_WORD_SPACE_H
#define QUESEL_OCR_WORD_SPACE_H

#include <cstdint>
#include <string>
#include <vector>

#include "recognizer.h"

namespace quesel_ocr {

// Folded word frequencies of the Latin, Cyrillic and Greek script languages
// (models/word_table_v1/words.bin, built by tools/ws_lex_build.py, which also
// documents the file format).  Words are stored as 32-bit hashes.
class WordTable {
public:
    bool load(const std::string& dir, std::string* err);
    bool loaded() const { return !hashes_.empty(); }
    // Folded form of a letter (lower case, no accent), 0 when it is not a
    // letter of the three scripts.
    uint32_t fold(uint32_t cp) const;
    // Natural-log frequency of a folded word; false when it is not in the table.
    bool score(const std::string& folded, double* s) const;

private:
    std::vector<uint16_t> from_, to_;
    std::vector<uint32_t> hashes_;
    std::vector<int8_t> scores_;
    float scale_ = 8.f;
};

// Scores are natural logs of word frequencies.
struct WordSpaceParams {
    double bias = 6.0;              // added per inserted space to the log-odds of the space class
    double margin = 1.0;            // gain a split needs over the unsplit unknown word
    double min_space = 0.002;       // space probability below which no space is inserted
    double min_space_punct = 0.02;  // the same after punctuation, before a letter
    double min_space_digit = 0.05;  // the same between a letter and a digit
    double oov = -15.0;             // log frequency of an unknown word, minus 1 per letter
    // Replacing an unknown word by a known one: gain = log(P_reader(new) / P_reader(old)) / fix_weight
    // + the difference of the word scores.  0 = never.
    double fix_weight = 0.5;
    double fix_margin = 2.4;
};

// The ring of a degree sign read as a small o: "10 oC" and a lone "oC" become "10 °C" and "°C".
void degree_signs(RecOutcome* oc);

// Corrects the text of a CTC reader with a word table.  Known words are never changed.  An
// unknown run of letters is split where the reader dropped a space ("MONDAYWHOBUYS"), or
// replaced by a known word that the reader itself gave nearly the same probability
// ("wi1liams", "pronotion").  Dropped spaces after punctuation and between words and numbers
// are put back too.  Returns false (and leaves *out alone) when nothing changed.
bool correct_words(const WordTable& table, const WordSpaceParams& p, const RecOutcome& oc,
                   RecOutcome* out, int* spaces, int* fixed);

struct WordEvidence {
    double known = 0.0;      // share of the characters that belong to words of the table
    double plausible = 0.0;  // the same with digits, full stops and commas
    size_t longest = 0;      // letters of the longest known word
};
WordEvidence word_evidence(const WordTable& table, const std::string& text);

// At least 60 % of the characters belong to words of the table, and one of these words has 5
// letters or more.
bool known_word_line(const WordTable& table, const std::string& text);

// Natural log of the probability of the words of a line, `oov` minus 1 per letter for an unknown
// word.  Digits and signs do not count.  False when there is no letter of the three scripts.
bool word_line_score(const WordTable& table, const std::string& text, double oov, double* score);

// The text without the accents of its Latin letters ("Requíred" -> "Required"); other letters stay.
std::string without_accents(const WordTable& table, const std::string& text);

// Both texts have the same letters, at least 3, when case, accents, spaces and signs are ignored.
// Ħ matches H; Æ matches A, E or AE.
bool same_letters(const WordTable& table, const std::string& a, const std::string& b);

// Cyrillic and Greek letters that no Latin letter looks like ("Д", "и").
int foreign_only_letters(const std::string& text);
// Words that a Cyrillic or Greek reader wrote with look-alikes of Latin letters get one script:
// "Соруright" -> "Copyright", "Baсильев" -> "Васильев". A word of look-alikes alone ("ТНЕ РЕАК")
// stays when it is a known word. Otherwise it becomes Latin on a page without other Cyrillic or Greek
// (foreign_page false); elsewhere only when it is a known word in Latin letters. Every character stays one character.
std::string one_script_words(const WordTable& table, const std::string& text, bool foreign_page);

// `more` has the letters of `less` and between them accented letters that `less` left out
// ("MIÊNG" for "MING": a reader leaves out letters it does not know).
bool adds_accented_letters(const WordTable& table, const std::string& more, const std::string& less);

// The text is nothing but common words of the table, each followed by at most one of . , ! ?
bool all_common_words(const WordTable& table, const std::string& text);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_WORD_SPACE_H
