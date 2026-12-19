#ifndef QUESEL_OCR_AR_LEXICON_H
#define QUESEL_OCR_AR_LEXICON_H

#include <cstdint>
#include <string>
#include <vector>

namespace quesel_ocr {

// Compact read-only word/bigram table for the Arabic-script space corrector.
//
// File format (models/lex_ar_v1/lex.bin, models/lex_ckb_v1/lex.bin), little
// endian, built by tools/ar33_lex_build.py:
//   char magic[8] = "OCRLX01\n"
//   u32 nwords, u32 nbigrams, f32 score_scale
//   u32 offsets[nwords + 1]        (byte offsets into the word blob)
//   char words_blob[offsets[nwords]]
//   i8  unigram_scores[nwords]     (log P(w) * score_scale)
//   u64 bigram_keys[nbigrams]      (sorted; (fnv32(w1) << 32) | fnv32(w2))
//   i8  bigram_scores[nbigrams]    (log P(w2 | w1) * score_scale)
class ArLexicon {
public:
    bool load(const std::string& dir, std::string* err);
    bool loaded() const { return !offsets_.empty(); }
    size_t words() const { return unigram_.size(); }
    size_t bigrams() const { return bkeys_.size(); }

    // Natural-log unigram score; `oov` when the word is not in the table.
    float word_score(const std::string& w, float oov) const;
    // Natural-log bigram score; `fallback` when the pair is not in the table.
    float bigram_score(const std::string& a, const std::string& b, float fallback) const;
    bool known(const std::string& w) const;

private:
    int find_word(const std::string& w) const;
    std::vector<uint32_t> offsets_;
    std::vector<char> blob_;
    std::vector<int8_t> unigram_;
    std::vector<uint64_t> bkeys_;
    std::vector<int8_t> bigram_;
    float scale_ = 2.0f;
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_AR_LEXICON_H
