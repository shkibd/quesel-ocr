#ifndef QUESEL_OCR_LANG_ROUTE_H
#define QUESEL_OCR_LANG_ROUTE_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "recognizer.h"

namespace quesel_ocr {

// Page language rule for languages whose letters the base reader cannot write
// or often gets wrong (Vietnamese, Azerbaijani, Romanian, Turkish), and to keep
// Persian, Urdu and Uyghur pages away from the Sorani Kurdish reader.  The word
// table (models/lang_route_v1/table.txt, tools/lang_route_build.py) names the
// languages, the letters in question and words typical for each language.
class LangRoute {
public:
    enum Script { kLatin = 0, kCyrillic = 1, kArabic = 2 };

    bool load(const std::string& dir, std::string* err);
    bool loaded() const { return !langs_.empty(); }
    size_t size() const { return langs_.size(); }
    const std::string& name(int lang) const { return langs_[static_cast<size_t>(lang)].name; }

    // Language of a page from its line readings, or -1.  A language needs at
    // least min_words of its words and min_share of the page's words of its
    // script; the language with the most words wins.  Languages not in
    // `enabled` (by name) are ignored.
    int pick(const std::vector<std::string>& lines, const std::vector<std::string>& enabled,
             int min_words, double min_share) const;

    // Does the text hold a word (two letters or more) of the language's script?
    bool has_script_word(int lang, const std::string& text) const;

    // How far two readings are apart in letters, accents and spaces aside (0 = same, 1 = nothing in common).
    double distance(const std::string& a, const std::string& b) const;

    // Second reading `alt` of a line read as `base`: words are aligned, and a
    // word of `alt` replaces its counterpart when both agree after folding or
    // when it holds a letter the fast reader lacks and is similar enough.
    // Word boxes stay those of `base`.  Returns the number of replaced words
    // (0: *out is not written).
    int merge(int lang, const RecOutcome& base, const RecOutcome& alt, RecOutcome* out) const;

private:
    struct Lang {
        std::string name;
        Script script = kLatin;
        std::unordered_set<uint32_t> letters;
        std::unordered_set<std::string> words;
    };
    std::u32string fold(const std::u32string& w) const;
    std::vector<Lang> langs_;
    std::unordered_map<uint32_t, uint32_t> fold_;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_LANG_ROUTE_H
