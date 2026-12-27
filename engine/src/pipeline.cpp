#include "collapse_map.h"
#include "lang_route.h"
#include "perf_hint.h"
#include "ar_spelling.h"
#include "number_merge.h"
#include "quesel_ocr/quesel_ocr.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <malloc.h>
#include <functional>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <filesystem>
#include <fstream>
#include <thread>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <cstdint>
#include <string>
#include <vector>
#include <utility>

#include <allocator.h>
#include <cpu.h>
#include <net.h>
#if __has_include(<opencv2/imgcodecs.hpp>)
#include <opencv2/imgcodecs.hpp>
#define QUESEL_OCR_HAVE_IMWRITE 1
#endif
#include "cv_compat.h"

#include "ctc_align.h"
#include "ar_crop.h"
#include "ar_lexicon.h"
#include "ar_space.h"
#include "missed_text.h"
#include "side_text.h"
#include "word_space.h"
#include "curved.h"
#include "detector.h"
#include "lineseg.h"
#include "orient_cls.h"
#include "recognizer.h"
#include "restack.h"
#include "bounded_pool.h"
#include "script_cls.h"
#include "util.h"

namespace quesel_ocr {

namespace {

// Optional crop dumping for detector-crop training sets (--dump-crops in the
// CLI). The CLI sets the output directory once and the current image name
// before each non-warmup run; the pipeline then writes every line crop exactly
// as the script classifier receives it plus its detector quad.
std::string g_crop_dump_dir;
std::string g_crop_dump_image;

}  // namespace

void set_crop_dump_dir(const std::string& dir) { g_crop_dump_dir = dir; }
void set_crop_dump_image(const std::string& name) { g_crop_dump_image = name; }

namespace {

// Word texts must follow the line text, which readers may post-process (right-to-left
// reordering, mark stripping, digit mapping). CTC spans are in visual order, so for lines
// with right-to-left characters the visual word boxes map to the logical words in bidi
// order (reversed, with Latin/number runs kept in order; rtl_logical_word_order).
bool has_rtl_char(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        int n = 1;
        if (c >= 0xF0) { cp = c & 0x07; n = 4; }
        else if (c >= 0xE0) { cp = c & 0x0F; n = 3; }
        else if (c >= 0xC0) { cp = c & 0x1F; n = 2; }
        for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (s[i + k] & 0x3F);
        if ((cp >= 0x0590 && cp <= 0x08FF) || (cp >= 0xFB1D && cp <= 0xFDFF) ||
            (cp >= 0xFE70 && cp <= 0xFEFF)) return true;
        i += n;
    }
    return false;
}

void assign_word_texts(const std::string& line_text, const std::array<Point, 4>& line_pts,
                       float line_conf, std::vector<Word>* words) {
    std::vector<std::string> toks;
    std::string cur;
    for (char c : line_text) {
        if (c == ' ' || c == '\t') {
            if (!cur.empty()) toks.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) toks.push_back(cur);
    const bool rtl = has_rtl_char(line_text);
    if (toks.size() == words->size()) {
        const size_t n = toks.size();
        if (!rtl) {
            for (size_t k = 0; k < n; ++k) (*words)[k].text = toks[k];
            return;
        }
        std::vector<std::string> vis(n);
        for (size_t k = 0; k < n; ++k) vis[k] = (*words)[k].text;
        const std::vector<size_t> order = rtl_logical_word_order(vis);
        for (size_t m = 0; m < n; ++m) (*words)[order[m]].text = toks[m];
        return;
    }
    if (!rtl) return;  // left-to-right: span texts already equal the decoded text
    // Right-to-left with an unexpected word count: one word box for the whole line.
    Word w;
    w.text = line_text;
    w.points = line_pts;
    w.confidence = line_conf;
    words->assign(1, w);
}


// ---- Script of a text (for --route-by-text) and Arabic variant folding ----

uint32_t next_cp(const std::string& s, size_t* i) {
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

// Class of one code point for routing: only letters vote.
const char* cp_script(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
        (cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF))
        return "latin";
    if (cp >= 0x0370 && cp <= 0x03FF) return "greek";
    if (cp >= 0x0400 && cp <= 0x052F) return "cyrillic";
    if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
        (cp >= 0x08A0 && cp <= 0x08FF) || (cp >= 0xFB50 && cp <= 0xFDFF) ||
        (cp >= 0xFE70 && cp <= 0xFEFF))
        return "arabic";
    if (cp >= 0x0900 && cp <= 0x097F) return "devanagari";
    if (cp >= 0x0E00 && cp <= 0x0E7F) return "thai";
    if ((cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0xAC00 && cp <= 0xD7AF)) return "hangul";
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF))
        return "han_kana";
    // Tesseract-read scripts; class names match the --rec-<script> keys and
    // engine/src/script_cls.cpp.
    if (cp >= 0x0530 && cp <= 0x058F) return "armenian";
    if (cp >= 0x0980 && cp <= 0x09FF) return "bengali";
    if ((cp >= 0x1200 && cp <= 0x139F) || (cp >= 0x2D80 && cp <= 0x2DDF) ||
        (cp >= 0xAB00 && cp <= 0xAB2F))
        return "ethiopic";
    if ((cp >= 0x10A0 && cp <= 0x10FF) || (cp >= 0x1C90 && cp <= 0x1CBF) ||
        (cp >= 0x2D00 && cp <= 0x2D2F))
        return "georgian";
    if (cp >= 0x0A80 && cp <= 0x0AFF) return "gujarati";
    if (cp >= 0x0A00 && cp <= 0x0A7F) return "gurmukhi";
    if ((cp >= 0x0590 && cp <= 0x05FF) || (cp >= 0xFB1D && cp <= 0xFB4F))
        return "hebrew";
    if (cp >= 0x0C80 && cp <= 0x0CFF) return "kannada";
    if ((cp >= 0x1780 && cp <= 0x17FF) || (cp >= 0x19E0 && cp <= 0x19FF))
        return "khmer";
    if (cp >= 0x0E80 && cp <= 0x0EFF) return "lao";
    if (cp >= 0x0D00 && cp <= 0x0D7F) return "malayalam";
    if ((cp >= 0x1000 && cp <= 0x109F) || (cp >= 0xA9E0 && cp <= 0xA9FF) ||
        (cp >= 0xAA60 && cp <= 0xAA7F))
        return "myanmar";
    if (cp >= 0x0B00 && cp <= 0x0B7F) return "oriya";
    if (cp >= 0x0D80 && cp <= 0x0DFF) return "sinhala";
    if (cp >= 0x0B80 && cp <= 0x0BFF) return "tamil";
    if (cp >= 0x0C00 && cp <= 0x0C7F) return "telugu";
    if (cp >= 0x0F00 && cp <= 0x0FFF) return "tibetan";
    return "";
}

// Script that at least 60% of the letters belong to ("" when unclear).
std::string no_spaces(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    return s;
}

// Levenshtein distance in bytes.
int edit_distance(const std::string& a, const std::string& b) {
    std::vector<int> d(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) d[j] = static_cast<int>(j);
    for (size_t i = 1; i <= a.size(); ++i) {
        int diag = d[0];
        d[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j) {
            const int up = d[j];
            d[j] = std::min({up + 1, d[j - 1] + 1, diag + (a[i - 1] != b[j - 1])});
            diag = up;
        }
    }
    return d[b.size()];
}

std::string dominant_script(const std::string& s) {
    std::map<std::string, int> count;
    int total = 0;
    for (size_t i = 0; i < s.size();) {
        const char* cls = cp_script(next_cp(s, &i));
        if (cls[0] == '\0') continue;
        ++count[cls];
        ++total;
    }
    if (total == 0) return std::string();
    for (const auto& kv : count) {
        if (static_cast<double>(kv.second) >= 0.6 * static_cast<double>(total))
            return kv.first;
    }
    return std::string();
}

int letter_count(const std::string& s) {
    int n = 0;
    for (size_t i = 0; i < s.size();) {
        const uint32_t cp = next_cp(s, &i);
        // cp_script does not know the scripts that Tesseract reads.
        n += cp_script(cp)[0] != '\0' || (cp >= 0x0530 && cp < 0x2000) || (cp >= 0x2C00 && cp < 0x3000);
    }
    return n;
}

// --revive-turned: is the reading of a turned crop so much surer than that of the crop as it was found that
// the line was simply upside down? Then the filters look at it like at any first reading.
bool turned_line(const Options& o, const RecOutcome& turned, double before) {
    int n = 0;
    for (size_t p = 0; p < turned.text.size();) {
        const uint32_t cp = next_cp(turned.text, &p);
        n += cp >= '0' && cp <= '9';
    }
    return o.revive_turned > 0.0 && static_cast<double>(turned.confidence) >= o.revive_turned &&
           static_cast<double>(turned.confidence) >= before + 0.15 && n + letter_count(turned.text) >= 4;
}

// A row of icons (a status bar) reads as one letter over and over: "fAfAfAfAfAOXNE8:00".
bool repeats_a_letter(const std::string& s) {
    std::map<uint32_t, int> count;
    int n = 0, most = 0;
    for (size_t i = 0; i < s.size();) {
        const uint32_t cp = next_cp(s, &i);
        if (cp_script(cp)[0] == '\0') continue;
        ++n;
        most = std::max(most, ++count[cp]);
    }
    return n >= 6 && 20 * most >= 7 * n;
}

// The same with the signs that round and triangular icons are read as ("fō之①ff@淘①").
bool icon_row(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const uint32_t cp = next_cp(s, &i);
        if ((cp >= 0x2460 && cp <= 0x24FF) || (cp >= 0x25A0 && cp <= 0x25FF)) return true;
    }
    return repeats_a_letter(s);
}

// A reader that cannot write a script gives blanks for its letters, with a high confidence for
// the digits and signs that are left ("+1 ()," for "UTC+1 (CET), лети").
bool loses_letters(const std::string& alt, const std::string& cur) {
    const int n = letter_count(cur);
    return n >= 3 && 2 * letter_count(alt) < n;
}

// --page-prior-strong: the lines to show to the script's own reader before the page is taken for its script,
// at most 3 of the most confident ones, cut to 10 line heights.
std::vector<cv::Mat> prior_probe_crops(const std::vector<size_t>& jobs, const std::vector<cv::Mat>& crops,
                                       const std::vector<ScriptPrediction>& preds, int script) {
    std::vector<std::pair<float, size_t>> v;
    for (size_t i : jobs) {
        const cv::Mat& c = crops[i];
        if (preds[i].top1 == script && c.cols >= 64 && static_cast<long long>(c.cols) >= 2LL * c.rows)
            v.push_back({preds[i].p1, i});
    }
    std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    if (v.size() > 3) v.resize(3);
    std::vector<cv::Mat> out;
    for (const auto& e : v) {
        const cv::Mat& c = crops[e.second];
        const int maxw = std::max(1, 10 * c.rows);
        out.push_back(c.cols > maxw ? c(cv::Rect(0, 0, maxw, c.rows)) : c);
    }
    return out;
}

// Most of the shown lines came out in the script.
bool prior_probe_confirms(const std::vector<RecOutcome>& outs, const std::string& script) {
    size_t n = 0;
    for (const RecOutcome& o : outs) n += o.ok && dominant_script(o.text) == script;
    return n > 0 && 2 * n > outs.size();
}

bool is_kurdish_ext_cp(uint32_t cp) {
    switch (cp) {
        case 0x067E: case 0x0686: case 0x0698: case 0x06A4: case 0x06AF:
        case 0x06B5: case 0x06B6: case 0x06B7: case 0x06B8: case 0x06C6:
        case 0x06C7: case 0x06C8: case 0x06CE: case 0x06D0: case 0x06D5:
        case 0x0695: case 0x06AD:
            return true;
        default:
            return false;
    }
}

// Kurdish/Persian spelling normalisation: when a line uses letters outside the
// Arabic core alphabet, spell the ambiguous Arabic forms the way those
// orthographies do (yeh/alef maksura -> Farsi yeh, heh -> AE).
// Letters only Kurdish (Sorani/Kurmanji) uses, not Persian or Urdu.
bool is_kurdish_only_cp(uint32_t cp) {
    switch (cp) {
        case 0x06C6: case 0x06CE: case 0x06B5: case 0x06B6: case 0x06B7:
        case 0x06B8: case 0x06D5: case 0x0695: case 0x06A4:
            return true;
        default:
            return false;
    }
}

// Sorani-only letters that mark an Arabic-reader line as Kurdish for
// --rec-ckb: REH WITH SMALL V BELOW, LAM WITH SMALL V, YEH WITH SMALL V,
// OE, AE.
bool is_sorani_only_cp(uint32_t cp) {
    switch (cp) {
        case 0x0695: case 0x06B5: case 0x06CE: case 0x06C6: case 0x06D5:
            return true;
        default:
            return false;
    }
}

bool has_sorani_letter(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        if (is_sorani_only_cp(next_cp(s, &i))) return true;
    }
    return false;
}

// Letters of Uyghur, Urdu, Pashto and Sindhi that neither Sorani nor Arabic or Persian has. The
// Arabic reader writes them, so a page with several of them is not Kurdish.
bool is_other_arabic_script_cp(uint32_t c) {
    switch (c) {
        case 0x6AD: case 0x6C7: case 0x6C8: case 0x6CB: case 0x6D0:              // Uyghur
        case 0x679: case 0x688: case 0x691: case 0x6BA: case 0x6D2:              // Urdu
        case 0x67C: case 0x689: case 0x693: case 0x696: case 0x69A: case 0x6AB:  // Pashto
        case 0x6BC: case 0x67B: case 0x680: case 0x684: case 0x683: case 0x687:  // Sindhi
        case 0x67F: case 0x67A: case 0x68C: case 0x68F: case 0x68A: case 0x68D:
        case 0x699: case 0x6A6: case 0x6AA: case 0x6B3: case 0x6B1: case 0x6BB:
            return true;
        default: return false;
    }
}

// The lines hold at least 3 such letters, and more of them than of the letters only Sorani has
// (Uyghur shares OE and AE with it).
bool other_arabic_script_page(const std::vector<std::string>& texts) {
    int other = 0, sorani = 0;
    for (const std::string& t : texts)
        for (size_t i = 0; i < t.size();) {
            const uint32_t c = next_cp(t, &i);
            other += is_other_arabic_script_cp(c) ? 1 : 0;
            sorani += c == 0x695 || c == 0x6B5 || c == 0x6CE;
        }
    return other >= 3 && other > sorani;
}

// --photo-max-flat: largest share of pixels (sampled on a 256-cell grid) whose
// grey levels lie within 12 of one level.
double flat_share(const cv::Mat& bgr) {
    const int sy = std::max(1, bgr.rows / 256), sx = std::max(1, bgr.cols / 256);
    std::array<int, 256> h{};
    int n = 0;
    for (int y = 0; y < bgr.rows; y += sy) {
        const uchar* p = bgr.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; x += sx, ++n)
            ++h[static_cast<size_t>((29 * p[3 * x] + 150 * p[3 * x + 1] + 77 * p[3 * x + 2]) >> 8)];
    }
    int best = 0;
    for (int c = 0; c < 256; ++c) {
        int s = 0;
        for (int k = std::max(0, c - 12); k <= std::min(255, c + 12); ++k) s += h[static_cast<size_t>(k)];
        best = std::max(best, s);
    }
    return n ? static_cast<double>(best) / n : 0.0;
}

// Page rule for --rec-ckb: at least min_lines Arabic-reader lines contain a
// Sorani-only letter, or at least one such line and at least a third of the
// page's Arabic-reader lines.
bool ckb_page_is_kurdish(int arabic_lines, int sorani_lines, int min_lines) {
    if (arabic_lines <= 0) return false;
    if (sorani_lines >= min_lines) return true;
    return sorani_lines >= 1 && 3 * sorani_lines >= arabic_lines;
}

// --ckb-route-lex: log-likelihood ratio of a text under the Sorani and the
// Arabic word tables.  Words are maximal runs of U+0600..U+06FF code points of
// at least two code points; a word known to neither table is skipped, a word
// known to one table only scores `oov` on the other side.  Adds the ratio to
// *llr and the number of scored words to *words.
void ckb_route_llr(const std::string& s, const ArLexicon& ar, const ArLexicon& ckb,
                   float oov, double* llr, int* words) {
    constexpr float kMissing = 1.0f;  // log-probabilities are <= 0
    size_t i = 0;
    while (i < s.size()) {
        size_t start = i;
        uint32_t cp = next_cp(s, &i);
        if (cp < 0x0600 || cp > 0x06FF) continue;
        size_t end = i;
        int n = 1;
        while (end < s.size()) {
            size_t j = end;
            cp = next_cp(s, &j);
            if (cp < 0x0600 || cp > 0x06FF) break;
            end = j;
            ++n;
        }
        i = end;
        if (n < 2) continue;
        const std::string w = s.substr(start, end - start);
        const float a = ar.word_score(w, kMissing);
        const float k = ckb.word_score(w, kMissing);
        if (a == kMissing && k == kMissing) continue;
        *llr += static_cast<double>((k == kMissing ? oov : k) - (a == kMissing ? oov : a));
        ++*words;
    }
}

// heh_to_ae: also spell HEH as AE (Kurdish only; Persian and Urdu keep HEH).
std::string normalise_arabic_variants(const std::string& s, bool force = false,
                                      bool heh_to_ae = true) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < s.size();) cps.push_back(next_cp(s, &i));
    bool ext = false;
    for (uint32_t cp : cps) {
        if (is_kurdish_ext_cp(cp)) { ext = true; break; }
    }
    if (!ext && !force) return s;
    std::string out;
    out.reserve(s.size());
    for (uint32_t cp : cps) {
        if (cp == 0x064A || cp == 0x0649) cp = 0x06CC;
        else if (cp == 0x0647 && heh_to_ae) cp = 0x06D5;
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

// ---- Test-time augmentation (TTA) crop variants -------------------------

enum class TtaKind { Stretch15, Stretch20, Invert, GrayNorm, Pad, Rot180 };

bool parse_tta_kind(const std::string& name, TtaKind* kind) {
    if (name == "stretch15") *kind = TtaKind::Stretch15;
    else if (name == "stretch20") *kind = TtaKind::Stretch20;
    else if (name == "invert") *kind = TtaKind::Invert;
    else if (name == "gray_norm") *kind = TtaKind::GrayNorm;
    else if (name == "pad") *kind = TtaKind::Pad;
    else if (name == "rot180") *kind = TtaKind::Rot180;
    else return false;
    return true;
}

std::array<double, 9> mat_mul(const std::array<double, 9>& a,
                              const std::array<double, 9>& b) {
    std::array<double, 9> r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double v = 0.0;
            for (int k = 0; k < 3; ++k) v += a[static_cast<size_t>(i * 3 + k)] *
                                               b[static_cast<size_t>(k * 3 + j)];
            r[static_cast<size_t>(i * 3 + j)] = v;
        }
    }
    return r;
}

// Builds one TTA variant of `crop`.  `variant_to_crop` maps variant crop
// coordinates back to the coordinates of `crop`; `geom_h`/`geom_w` tell
// ctc_align how the variant pixels relate to the network input (for pad the
// horizontal frame scale uses the padded width while the vertical extent
// stays the original crop height).
bool make_tta_variant(const cv::Mat& crop, TtaKind kind, cv::Mat* out,
                      std::array<double, 9>* variant_to_crop,
                      double* geom_h, int* geom_w) {
    const int w = crop.cols;
    const int h = crop.rows;
    const std::array<double, 9> ident = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    *geom_h = static_cast<double>(h);
    *geom_w = w;
    switch (kind) {
        case TtaKind::Stretch15:
        case TtaKind::Stretch20: {
            const double factor = kind == TtaKind::Stretch15 ? 1.5 : 2.0;
            const int nw = std::max(1, static_cast<int>(
                                          std::lround(static_cast<double>(w) * factor)));
            if (nw == w) {
                crop.copyTo(*out);
                *variant_to_crop = ident;
                return true;
            }
            resize_u8(crop, *out, cv::Size(nw, h), cv::INTER_LINEAR);
            const double sx = static_cast<double>(w) / static_cast<double>(nw);
            *variant_to_crop = {sx, 0, 0, 0, 1, 0, 0, 0, 1};
            *geom_w = nw;
            return true;
        }
        case TtaKind::Invert:
            cv::bitwise_not(crop, *out);
            *variant_to_crop = ident;
            return true;
        case TtaKind::GrayNorm: {
            cv::Mat gray;
            cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
            double mn = 0.0, mx = 0.0;
            cv::minMaxLoc(gray, &mn, &mx);
            if (mx > mn) {
                const double a = 255.0 / (mx - mn);
                const double b = -mn * a;
                gray.convertTo(gray, CV_8U, a, b);
            }
            cv::cvtColor(gray, *out, cv::COLOR_GRAY2BGR);
            *variant_to_crop = ident;
            return true;
        }
        case TtaKind::Pad: {
            const int m = std::max(1, static_cast<int>(
                                          std::lround(0.15 * static_cast<double>(h))));
            // Border colour: per-channel median of the crop's border pixels.
            const int nb = 2 * w + 2 * std::max(0, h - 2);
            std::vector<uchar> vals[3];
            for (int c = 0; c < 3; ++c) vals[c].reserve(static_cast<size_t>(std::max(0, nb)));
            for (int x = 0; x < w; ++x) {
                const cv::Vec3b& top = crop.at<cv::Vec3b>(0, x);
                const cv::Vec3b& bot = crop.at<cv::Vec3b>(h - 1, x);
                for (int c = 0; c < 3; ++c) {
                    vals[c].push_back(top[c]);
                    vals[c].push_back(bot[c]);
                }
            }
            for (int y = 1; y + 1 < h; ++y) {
                const cv::Vec3b& left = crop.at<cv::Vec3b>(y, 0);
                const cv::Vec3b& right = crop.at<cv::Vec3b>(y, w - 1);
                for (int c = 0; c < 3; ++c) {
                    vals[c].push_back(left[c]);
                    vals[c].push_back(right[c]);
                }
            }
            uchar med[3] = {0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                if (!vals[c].empty()) {
                    const size_t mid = vals[c].size() / 2;
                    std::nth_element(vals[c].begin(), vals[c].begin() + mid, vals[c].end());
                    med[c] = vals[c][mid];
                }
            }
            cv::Mat padded(h + 2 * m, w + 2 * m, CV_8UC3,
                           cv::Scalar(med[0], med[1], med[2]));
            crop.copyTo(padded(cv::Rect(m, m, w, h)));
            *out = padded;
            // Variant x coordinates include the padding margin; map them back
            // to the original crop.  The vertical extent stays the original
            // crop height so word boxes cover the line box, not the margin.
            *variant_to_crop = {1, 0, -static_cast<double>(m), 0, 1, 0, 0, 0, 1};
            *geom_h = static_cast<double>(h);
            *geom_w = w + 2 * m;
            return true;
        }
        case TtaKind::Rot180: {
            cv::Mat flipped;
            cv::flip(crop, flipped, -1);
            *out = flipped;
            *variant_to_crop = {-1, 0, static_cast<double>(w), 0, -1,
                                static_cast<double>(h), 0, 0, 1};
            return true;
        }
    }
    return false;
}

// Small persistent worker pool for the line-list classifiers.  Each worker
// keeps its own unlocked pool allocators (ncnn nets are shared, extractors and
// allocators are per thread).  run() calls fn(index, worker, blob_alloc,
// ws_alloc, &err) for every index [0, n); the worker threads are reused across
// calls (script classifiers and the orientation classifier).
class ParallelExecutor {
public:
    using Fn = std::function<bool(size_t, int, ncnn::UnlockedPoolAllocator&,
                                  ncnn::UnlockedPoolAllocator&, std::string*)>;

    // mode: 0 serial on the calling thread, 1 persistent std::thread pool, 2 OpenMP
    // team (falls back to the pool when built without OpenMP).  The OpenMP team is
    // the one the detector just used, so its threads are still spinning (blocktime)
    // and start at once; a separate pool would compete with them for the cores.
    ParallelExecutor(int threads, int mode, size_t pool_cap_bytes)
        : n_(std::max(1, threads)), mode_(mode) {
#ifndef _OPENMP
        if (mode_ == 2) mode_ = 1;
#endif
        if (mode_ == 0) n_ = 1;
        blob_.reserve(static_cast<size_t>(n_));
        ws_.reserve(static_cast<size_t>(n_));
        for (int i = 0; i < n_; ++i) {
            blob_.push_back(std::make_unique<BoundedPoolAllocator>(pool_cap_bytes));
            ws_.push_back(std::make_unique<BoundedPoolAllocator>(pool_cap_bytes));
        }
        if (mode_ != 1) return;
        threads_.reserve(static_cast<size_t>(n_));
        for (int i = 0; i < n_; ++i)
            threads_.emplace_back(&ParallelExecutor::worker_main, this, i);
    }

    ~ParallelExecutor() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (std::thread& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    ParallelExecutor(const ParallelExecutor&) = delete;
    ParallelExecutor& operator=(const ParallelExecutor&) = delete;

    // Frees cached allocator blocks; only call between runs.
    void trim() {
        for (auto& a : blob_) release_pool(a.get());
        for (auto& a : ws_) release_pool(a.get());
    }

    bool run(size_t n, const Fn& fn, std::string* err) {
        if (n == 0) return true;
        if (mode_ == 0) {
            for (size_t i = 0; i < n; ++i) {
                std::string e;
                if (!fn(i, 0, *blob_[0], *ws_[0], &e)) {
                    if (err) *err = e;
                    return false;
                }
            }
            return true;
        }
#ifdef _OPENMP
        if (mode_ == 2) {
            first_error_.clear();
            const int nt = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_), n));
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
            for (long long i = 0; i < static_cast<long long>(n); ++i) {
                const int wid = omp_get_thread_num();
                std::string e;
                if (!fn(static_cast<size_t>(i), wid, *blob_[static_cast<size_t>(wid)],
                        *ws_[static_cast<size_t>(wid)], &e)) {
                    std::lock_guard<std::mutex> elk(err_m_);
                    if (first_error_.empty()) first_error_ = e;
                }
            }
            if (!first_error_.empty()) {
                if (err) *err = first_error_;
                return false;
            }
            return true;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = &fn;
            n_jobs_ = n;
            next_.store(0, std::memory_order_relaxed);
            pending_ = static_cast<size_t>(n_);
            first_error_.clear();
            ++generation_;
        }
        work_cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(m_);
            done_cv_.wait(lk, [&] { return pending_ == 0; });
            fn_ = nullptr;
            if (!first_error_.empty()) {
                if (err) *err = first_error_;
                return false;
            }
        }
        return true;
    }

private:
    void worker_main(int wid) {
        PerfThreadScope perf_scope;  // joins the Options::perf_hint session
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            work_cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            const Fn* fn = fn_;
            const size_t total = n_jobs_;
            lk.unlock();
            for (;;) {
                const size_t idx = next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                std::string err;
                const bool ok = (*fn)(idx, wid, *blob_[static_cast<size_t>(wid)],
                                      *ws_[static_cast<size_t>(wid)], &err);
                if (!ok) {
                    std::lock_guard<std::mutex> elk(err_m_);
                    if (first_error_.empty()) first_error_ = err;
                }
            }
            lk.lock();
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }

    int n_;
    int mode_ = 1;
    std::vector<std::unique_ptr<ncnn::UnlockedPoolAllocator>> blob_;
    std::vector<std::unique_ptr<ncnn::UnlockedPoolAllocator>> ws_;
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    uint64_t generation_ = 0;
    bool stop_ = false;
    size_t pending_ = 0;
    size_t n_jobs_ = 0;
    const Fn* fn_ = nullptr;
    std::atomic<size_t> next_{0};
    std::string first_error_;
    std::mutex err_m_;
};

}  // namespace

namespace {

// --det-collapse-bands: a row is uniform when every pixel is within tol of its first pixel in
// each channel.
std::vector<char> uniform_rows(const cv::Mat& bgr, int tol) {
    const int h = bgr.rows, w = bgr.cols;
    std::vector<char> uni(static_cast<size_t>(h), 0);
    for (int y = 0; y < h; ++y) {
        const uchar* r = bgr.ptr<uchar>(y);
        const int b0 = r[0], g0 = r[1], r0 = r[2];
        bool u = true;
        for (int x = 1; x < w && u; ++x) {
            const uchar* q = r + 3 * x;
            u = std::abs(q[0] - b0) <= tol && std::abs(q[1] - g0) <= tol && std::abs(q[2] - r0) <= tol;
        }
        uni[static_cast<size_t>(y)] = u;
    }
    return uni;
}

// --det-collapse-bands: each run of at least min_band uniform rows keeps keep rows (half at each end);
// the rest are dropped. *kept maps each row of *out to its row in bgr; it stays empty (and *out
// unset) when less than 10 % of the rows would go. *any_band: some run was long enough.
void collapse_uniform_bands(const cv::Mat& bgr, int min_band, int keep, int tol, cv::Mat* out,
                            std::vector<int>* kept, bool* any_band) {
    kept->clear();
    *any_band = false;
    const int h = bgr.rows, w = bgr.cols;
    if (h < 2 || w < 1 || min_band <= keep) return;
    const std::vector<char> uni = uniform_rows(bgr, tol);
    std::vector<int> rows;
    rows.reserve(static_cast<size_t>(h));
    for (int y = 0; y < h;) {
        if (!uni[static_cast<size_t>(y)]) {
            rows.push_back(y++);
            continue;
        }
        int e = y;
        while (e < h && uni[static_cast<size_t>(e)]) ++e;
        const int len = e - y;
        if (len >= min_band) {
            *any_band = true;
            const int head = keep / 2, tail = keep - head;
            for (int k = 0; k < head; ++k) rows.push_back(y + k);
            for (int k = len - tail; k < len; ++k) rows.push_back(y + k);
        } else {
            for (int k = y; k < e; ++k) rows.push_back(k);
        }
        y = e;
    }
    if (static_cast<double>(rows.size()) > 0.9 * h) return;
    out->create(static_cast<int>(rows.size()), w, bgr.type());
    for (size_t i = 0; i < rows.size(); ++i)
        std::memcpy(out->ptr<uchar>(static_cast<int>(i)), bgr.ptr<uchar>(rows[i]),
                    static_cast<size_t>(w) * 3);
    *kept = std::move(rows);
}

// --screen-landscape with --screen-min-bands: some run of at least min_band uniform rows.
bool has_uniform_run(const cv::Mat& bgr, int min_band, int tol) {
    int run = 0;
    for (char u : uniform_rows(bgr, tol)) {
        run = u ? run + 1 : 0;
        if (run >= min_band) return true;
    }
    return false;
}

// --screen-blocks: XY-cut of a screenshot along runs of uniform rows and columns.
// Row (or column) `at` of m, pixels from..to-1: all within tol of the first. Rows are checked
// 16 pixels at a time without branches inside a chunk (vectorised).
bool line_uniform(const cv::Mat& m, bool row, int at, int from, int to, int tol) {
    if (to <= from) return true;
    const uchar* p0 = row ? m.ptr<uchar>(at) + 3 * from : m.ptr<uchar>(from) + 3 * at;
    const int b0 = p0[0], g0 = p0[1], r0 = p0[2];
    int i = from + 1;
    if (row) {
        uchar lo[48], hi[48];
        for (int k = 0; k < 48; ++k) {
            const int c = k % 3 == 0 ? b0 : k % 3 == 1 ? g0 : r0;
            lo[k] = static_cast<uchar>(std::max(0, c - tol));
            hi[k] = static_cast<uchar>(std::min(255, c + tol));
        }
        const uchar* q = p0 + 3;
        for (; i + 16 <= to; i += 16, q += 48) {
            int bad = 0;
            for (int k = 0; k < 48; ++k) bad |= (q[k] < lo[k]) | (q[k] > hi[k]);
            if (bad) return false;
        }
    }
    const size_t stride = row ? 3 : m.step[0];
    const uchar* q = p0 + stride * static_cast<size_t>(i - from - 1);
    for (; i < to; ++i) {
        q += stride;
        if (std::abs(q[0] - b0) > tol || std::abs(q[1] - g0) > tol || std::abs(q[2] - r0) > tol)
            return false;
    }
    return true;
}

// Uniform flag of every column of r (rows r.y..r.y+r.height-1), in one row-major sweep.
std::vector<char> col_uniform(const cv::Mat& m, const cv::Rect& r, int tol) {
    std::vector<char> u(static_cast<size_t>(r.width), 1);
    int left = r.width;
    const uchar* p0 = m.ptr<uchar>(r.y) + 3 * r.x;
    for (int y = r.y + 1; y < r.y + r.height && left > 0; ++y) {
        const uchar* q = m.ptr<uchar>(y) + 3 * r.x;
        for (int i = 0; i < r.width; ++i) {
            if (!u[static_cast<size_t>(i)]) continue;
            const uchar* a = p0 + 3 * i;
            const uchar* b = q + 3 * i;
            if (std::abs(b[0] - a[0]) > tol || std::abs(b[1] - a[1]) > tol || std::abs(b[2] - a[2]) > tol) {
                u[static_cast<size_t>(i)] = 0;
                --left;
            }
        }
    }
    return u;
}

// A thin outline (a card or quoted-post border, 1-6 px) around r with a uniform padding band
// of another colour inside it: returns the rect inside the outline. Only the middle 60 % of
// each side is read, so rounded corners do not matter. A picture with a flat edge of its own
// colour is not a frame: its edge colour continues inwards.
bool frame_inner(const cv::Mat& m, const cv::Rect& r, int tol, cv::Rect* inner) {
    if (r.width < 96 || r.height < 96) return false;
    auto far = [](const uchar* a, const uchar* b) {
        return std::abs(a[0] - b[0]) > 24 || std::abs(a[1] - b[1]) > 24 || std::abs(a[2] - b[2]) > 24;
    };
    int t[4];  // top, bottom, left, right
    for (int side = 0; side < 4; ++side) {
        const bool row = side < 2;
        const int len = row ? r.width : r.height;
        const int from = (row ? r.x : r.y) + len / 5, to = (row ? r.x : r.y) + len * 4 / 5;
        auto at = [&](int d) {  // line d pixels in from this side
            return side == 0 ? r.y + d : side == 1 ? r.y + r.height - 1 - d : side == 2 ? r.x + d : r.x + r.width - 1 - d;
        };
        auto px = [&](int d) {
            return row ? m.ptr<uchar>(at(d)) + 3 * from : m.ptr<uchar>(from) + 3 * at(d);
        };
        t[side] = 0;
        if (!line_uniform(m, row, at(0), from, to, tol)) return false;
        const uchar* c = px(0);
        int k = 1;
        while (k <= 6 && line_uniform(m, row, at(k), from, to, tol) && !far(px(k), c)) ++k;
        if (k > 6) return false;  // edge colour continues: no thin outline
        for (int j = k; j < k + 8; ++j)
            if (!line_uniform(m, row, at(j), from, to, tol) || !far(px(j), c) || far(px(j), px(k))) return false;
        t[side] = k;
    }
    *inner = cv::Rect(r.x + t[2], r.y + t[0], r.width - t[2] - t[3], r.height - t[0] - t[1]);
    return true;
}

void xy_cut(const cv::Mat& m, cv::Rect r, int tol, int gap, int depth, bool rows_first,
            std::vector<cv::Rect>* out) {
    // trim uniform margins
    while (r.height > 0 && line_uniform(m, true, r.y, r.x, r.x + r.width, tol)) { ++r.y; --r.height; }
    while (r.height > 0 && line_uniform(m, true, r.y + r.height - 1, r.x, r.x + r.width, tol)) --r.height;
    if (r.width < 8 || r.height < 8) return;  // (also: nothing left, no row to read below)
    std::vector<char> cu = col_uniform(m, r, tol);
    int c0 = 0, c1 = r.width;
    while (c0 < c1 && cu[static_cast<size_t>(c0)]) ++c0;
    while (c1 > c0 && cu[static_cast<size_t>(c1 - 1)]) --c1;
    r.x += c0;
    r.width = c1 - c0;
    if (r.width < 8) return;
    cv::Rect in;
    if (depth > 0 && frame_inner(m, r, tol, &in)) {
        // Inside an outline: trim the padding, ignoring the M pixels at both ends of each line
        // (rounded corners), then cut the content as usual.
        const int M = std::min(48, std::min(in.width, in.height) / 4);
        while (in.height > 2 * M + 8 && line_uniform(m, true, in.y, in.x + M, in.x + in.width - M, tol)) { ++in.y; --in.height; }
        while (in.height > 2 * M + 8 && line_uniform(m, true, in.y + in.height - 1, in.x + M, in.x + in.width - M, tol)) --in.height;
        const std::vector<char> ci = col_uniform(m, cv::Rect(in.x, in.y + M, in.width, in.height - 2 * M), tol);
        int a = 0, b = in.width;
        while (b - a > 2 * M + 8 && ci[static_cast<size_t>(a)]) ++a;
        while (b - a > 2 * M + 8 && ci[static_cast<size_t>(b - 1)]) --b;
        in.x += a;
        in.width = b - a;
        xy_cut(m, in, tol, gap, depth - 1, rows_first, out);
        return;
    }
    if (depth > 0) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool rows = (pass == 0) == rows_first;
            const int n = rows ? r.height : r.width;
            std::vector<std::pair<int, int>> segs;
            int start = 0, run = 0;
            for (int i = 0; i < n; ++i) {
                const bool u = rows ? line_uniform(m, true, r.y + i, r.x, r.x + r.width, tol)
                                    : cu[static_cast<size_t>(c0 + i)] != 0;
                if (u) {
                    ++run;
                } else {
                    if (run >= gap && i - run > start) {
                        segs.push_back({start, i - run});
                        start = i;
                    }
                    run = 0;
                }
            }
            if (segs.empty()) continue;
            segs.push_back({start, n});
            for (const auto& s : segs) {
                cv::Rect sub = rows ? cv::Rect(r.x, r.y + s.first, r.width, s.second - s.first)
                                    : cv::Rect(r.x + s.first, r.y, s.second - s.first, r.height);
                xy_cut(m, sub, tol, gap, depth - 1, !rows, out);
            }
            return;
        }
    }
    out->push_back(r);
}

// --screen-blocks: is block r (uniform margins already trimmed) a picture? Its most common
// colour (4-bit quantised, sampled) differs from the page colour just outside it (a framed
// picture, a chat thumbnail), or more than 45 % of its samples are far from that colour (a
// photo). A text paragraph on the page background is neither.
bool picture_block(const cv::Mat& m, const cv::Rect& r) {
    const int step = std::max(2, std::min(r.width, r.height) / 64);
    std::vector<int> hist(4096, 0);
    std::vector<cv::Vec3b> px;
    for (int y = r.y; y < r.y + r.height; y += step)
        for (int x = r.x; x < r.x + r.width; x += step) {
            const cv::Vec3b v = m.at<cv::Vec3b>(y, x);
            px.push_back(v);
            ++hist[(v[0] >> 4) << 8 | (v[1] >> 4) << 4 | (v[2] >> 4)];
        }
    if (px.empty()) return false;
    const int mode = static_cast<int>(std::max_element(hist.begin(), hist.end()) - hist.begin());
    const cv::Vec3b mc(static_cast<uchar>(((mode >> 8) << 4) + 8), static_cast<uchar>((((mode >> 4) & 15) << 4) + 8),
                       static_cast<uchar>(((mode & 15) << 4) + 8));
    auto far = [](const cv::Vec3b& a, const cv::Vec3b& b) {
        return std::abs(a[0] - b[0]) > 24 || std::abs(a[1] - b[1]) > 24 || std::abs(a[2] - b[2]) > 24;
    };
    const int cy = r.y + r.height / 2, cx = r.x + r.width / 2;
    cv::Vec3b out;
    if (r.x > 0) out = m.at<cv::Vec3b>(cy, r.x - 1);
    else if (r.y > 0) out = m.at<cv::Vec3b>(r.y - 1, cx);
    else if (r.x + r.width < m.cols) out = m.at<cv::Vec3b>(cy, r.x + r.width);
    else if (r.y + r.height < m.rows) out = m.at<cv::Vec3b>(r.y + r.height, cx);
    else return false;
    if (far(mc, out)) return true;
    size_t ink = 0;
    for (const cv::Vec3b& v : px) ink += far(v, mc) ? 1 : 0;
    return static_cast<double>(ink) >= 0.45 * static_cast<double>(px.size());
}

// Maps box points from the collapsed page back to the original rows (collapse_map.h).
void uncollapse_boxes(const std::vector<int>& kept, int keep, std::vector<DetBox>* boxes) {
    if (kept.size() < 2) return;
    for (DetBox& b : *boxes) {
        float cy = 0.f;
        for (const cv::Point2f& p : b.pts) cy += 0.25f * p.y;
        for (cv::Point2f& p : b.pts) p.y = uncollapse_y(kept, keep, p.y, cy);
        for (cv::Point2f& p : b.poly) p.y = uncollapse_y(kept, keep, p.y, cy);
        for (cv::Point2f& p : b.upright) p.y = uncollapse_y(kept, keep, p.y, cy);
    }
}

// PaddleOCR get_rotate_crop_image: perspective crop, rotate 90 CCW when the
// crop is at least 1.5x taller than wide.
cv::Mat crop_box(const cv::Mat& img, const std::array<cv::Point2f, 4>& box_in,
                 std::array<double, 9>* crop_to_image = nullptr,
                 double margin = 0.0) {
    std::array<cv::Point2f, 4> box = box_in;
    if (margin > 0.0) {
        cv::Point2f center(0.f, 0.f);
        for (int i = 0; i < 4; ++i) {
            center.x += box[i].x * 0.25f;
            center.y += box[i].y * 0.25f;
        }
        const float f = static_cast<float>(1.0 + margin);
        for (int i = 0; i < 4; ++i) {
            box[i].x = center.x + (box[i].x - center.x) * f;
            box[i].y = center.y + (box[i].y - center.y) * f;
        }
    }
    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        const float dx = a.x - b.x;
        const float dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);  // float32, as np.linalg.norm
    };
    const float wf = std::max(dist(box[0], box[1]), dist(box[2], box[3]));
    const float hf = std::max(dist(box[0], box[3]), dist(box[1], box[2]));
    const int w = std::max(static_cast<int>(wf), 1);
    const int h = std::max(static_cast<int>(hf), 1);

    const cv::Point2f src[4] = {box[0], box[1], box[2], box[3]};
    const cv::Point2f dst[4] = {cv::Point2f(0.f, 0.f), cv::Point2f(static_cast<float>(w), 0.f),
                                cv::Point2f(static_cast<float>(w), static_cast<float>(h)),
                                cv::Point2f(0.f, static_cast<float>(h))};
    cv::Mat m = cv::getPerspectiveTransform(src, dst);
    cv::Mat crop;
    cv::warpPerspective(img, crop, m, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    bool rotated = false;
    if (static_cast<double>(crop.rows) / static_cast<double>(crop.cols) >= 1.5) {
        cv::rotate(crop, crop, cv::ROTATE_90_COUNTERCLOCKWISE);
        rotated = true;
    }
    if (crop_to_image) {
        cv::Mat m64;
        m.convertTo(m64, CV_64F);
        cv::Mat pre_to_img = m64.inv();  // pre-rotation crop -> image
        cv::Mat total = pre_to_img;
        if (rotated) {
            // Final rotated crop -> pre-rotation crop: old x = w - y',
            // old y = x' (90 deg counter-clockwise).
            cv::Mat rmat = cv::Mat::zeros(3, 3, CV_64F);
            rmat.at<double>(0, 1) = -1.0;
            rmat.at<double>(0, 2) = static_cast<double>(w);
            rmat.at<double>(1, 0) = 1.0;
            rmat.at<double>(2, 2) = 1.0;
            total = pre_to_img * rmat;
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                (*crop_to_image)[static_cast<size_t>(r * 3 + c)] =
                    total.at<double>(r, c);
            }
        }
    }
    return crop;
}

// Same side-length rule crop_box uses to decide the 90-degree rotation: true
// when the perspective crop is at least min_aspect taller than wide before the
// rotation (i.e. the reader received a rotated upright column).
bool box_is_tall(const std::array<cv::Point2f, 4>& box, double min_aspect) {
    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        const float dx = a.x - b.x;
        const float dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);
    };
    const float wf = std::max(dist(box[0], box[1]), dist(box[2], box[3]));
    const float hf = std::max(dist(box[0], box[3]), dist(box[1], box[2]));
    return wf > 0.f && static_cast<double>(hf) / static_cast<double>(wf) >= min_aspect;
}

// Write a binary PPM (no image codecs needed in the engine); used only by
// the QUESEL_OCR_DUMP_CURVED_DIR debug hook.
bool write_ppm(const std::string& path, const cv::Mat& m) {
    if (m.empty() || m.type() != CV_8UC3) return false;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << m.cols << " " << m.rows << "\n255\n";
    for (int y = 0; y < m.rows; ++y)
        f.write(reinterpret_cast<const char*>(m.ptr<uchar>(y)),
                static_cast<std::streamsize>(m.cols) * 3);
    return static_cast<bool>(f);
}

// Count Han/Kana characters and all non-space characters in a UTF-8 string.
void count_cjk_chars(const std::string& s, int* cjk, int* total) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        if (i + len > s.size()) len = 1;
        else {
            for (size_t k = 1; k < len; ++k)
                cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        }
        i += len;
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x00A0 ||
            cp == 0x3000)
            continue;
        ++(*total);
        if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
            (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
            (cp >= 0x20000 && cp <= 0x2EBEF) || (cp >= 0xF900 && cp <= 0xFAFF))
            ++(*cjk);
    }
}

bool is_space_cp(uint32_t cp) {
    return cp == 0x20 || (cp >= 0x09 && cp <= 0x0D) || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

std::vector<uint32_t> decode_and_trim_utf8(const std::string& s) {
    std::vector<uint32_t> cps;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t n = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            n = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            n = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            n = 4;
        } else {
            cp = c;  // treat malformed byte as itself (non-symbol)
        }
        cps.push_back(cp);
        i += n;
    }
    while (!cps.empty() && is_space_cp(cps.front())) cps.erase(cps.begin());
    while (!cps.empty() && is_space_cp(cps.back())) cps.pop_back();
    return cps;
}

// Script ranges that the dev error analysis found as icon/pictograph
// misreads: arrows/math/technical/box-drawing/geometric/misc symbols
// (U+2190-U+2BFF), CJK radicals (U+2E80-U+2FDF), emoji/symbol blocks
// (U+1F000-U+1FAFF), private use areas, replacement/BOM characters.
bool is_symbol_cp(uint32_t cp) {
    if (cp >= 0x2190 && cp <= 0x2BFF) return true;
    if (cp >= 0x2E80 && cp <= 0x2FDF) return true;
    if (cp >= 0xE000 && cp <= 0xF8FF) return true;
    if (cp >= 0xF0000 && cp <= 0xFFFFD) return true;
    if (cp >= 0x100000 && cp <= 0x10FFFD) return true;
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return true;
    if (cp == 0xFFFD || cp == 0xFEFF) return true;
    return false;
}

bool is_ascii_symbol_cp(uint32_t cp) {
    if (cp >= 128) return false;
    if (cp < 0x20 || cp == 0x7F) return false;
    return !std::isalnum(static_cast<unsigned char>(cp)) &&
           !std::isspace(static_cast<unsigned char>(cp));
}

bool is_symbol_only_line(const std::vector<uint32_t>& cps) {
    if (cps.empty()) return false;
    for (uint32_t cp : cps) {
        if (!(is_symbol_cp(cp) || is_ascii_symbol_cp(cp) || is_space_cp(cp))) return false;
    }
    return true;
}

// True when a rescued line uses a rescue threshold.  `rescue_conf` is the
// line's own rescue threshold: < 0 = --rescue-min-conf, 0 = normal filters,
// > 0 = this value (the Arabic-reader rescue threshold).
bool rescue_threshold_active(const Options& o, bool rescued, double rescue_conf) {
    if (!rescued) return false;
    if (rescue_conf > 0.0) return true;
    return rescue_conf < 0.0 && o.rescue_min_conf > 0.0;
}

bool line_passes_filters(const Options& o, const std::string& text, float confidence,
                         bool routed, bool rescued = false,
                         double rescue_conf = -1.0) {
    const std::vector<uint32_t> cps = decode_and_trim_utf8(text);
    // Thresholds are calibrated on the base reader. Lines read by a routed
    // per-script reader have a different confidence scale and use their own
    // threshold (min_conf_routed, 0 = keep all). A rescued line (--tall-restack
    // / --invert-reread) can use its own threshold instead (0 = normal).
    double th;
    if (rescue_threshold_active(o, rescued, rescue_conf)) {
        th = rescue_conf > 0.0 ? rescue_conf : o.rescue_min_conf;
    } else {
        th = routed ? o.min_conf_routed : o.min_conf;
        if (!routed && cps.size() <= 2 && o.min_conf_short > 0.0) th = o.min_conf_short;
    }
    if (th > 0.0 && !(static_cast<double>(confidence) >= th)) return false;
    if (o.filter_symbols && is_symbol_only_line(cps)) return false;
    return true;
}

// Kana evidence of a line cut to the classifier's window (--cls-window). The middle of a
// long Japanese line is often mostly kanji, and the classifier then calls it Han; the page
// was not recognised as Japanese and its lines went to a reader without kana. Such lines
// are classified a second time as a whole. `*kana_p` is the kana probability of that view
// when kana is its first class, else 0.
bool whole_line_kana(const ScriptClassifier& cls, const cv::Mat& crop,
                     const ScriptPrediction& pred, ncnn::UnlockedPoolAllocator* blob_alloc,
                     ncnn::UnlockedPoolAllocator* ws_alloc, float* kana_p, std::string* err) {
    *kana_p = 0.f;
    const std::vector<std::string>& c = cls.classes();
    auto name = [&](int k) {
        return k >= 0 && k < static_cast<int>(c.size()) ? c[k] : std::string();
    };
    const std::string top = name(pred.top1);
    if ((top != "han" && top != "kana") || !cls.is_windowed(crop)) return true;
    ncnn::Mat in;
    ScriptPrediction whole;
    if (!cls.prepare(crop, &in, err, true) ||
        !cls.classify_prepared(in, &whole, blob_alloc, ws_alloc, err))
        return false;
    if (name(whole.top1) == "kana") *kana_p = whole.p1;
    return true;
}

// Kana probability of a line for the Japanese-page decision (0 when neither view says kana).
float kana_evidence(const ScriptPrediction& p, int kana_idx, float whole_line) {
    return std::max(p.top1 == kana_idx ? p.p1 : 0.f, whole_line);
}

// A page-level script decision (new-script page, Japanese page, fast-path
// guard) needs both a minimum number of lines and, when share > 0, that many
// lines as a share of the page's line count.  A third of a tiny page still
// counts, as before.
bool page_evidence_sufficient(int n_conf, int lines, int min_count, double share) {
    if (n_conf <= 0) return false;
    int need = min_count;
    if (share > 0.0) {
        const int share_need = static_cast<int>(
            std::ceil(share * static_cast<double>(std::max(1, lines))));
        if (share_need > need) need = share_need;
    }
    if (n_conf >= need) return true;
    return lines > 0 && 3 * n_conf >= lines;
}

enum class RereadSkip { None, Empty, Small, Symbol };

// Signal used to select lines for a re-read stage. "mean" is the existing mean
// top-1 confidence; "minp"/"margin" are the per-line minimum values stored in
// RecOutcome by the recogniser decode pass. minp/margin read either the first
// frame of each character span or its peak frame (Options::gate_signal_frame).
double gate_min_prob(const Options& o, const RecOutcome& oc) {
    return o.gate_signal_frame == "peak" ? static_cast<double>(oc.peak_min_prob)
                                         : static_cast<double>(oc.min_prob);
}

double gate_min_margin(const Options& o, const RecOutcome& oc) {
    return o.gate_signal_frame == "peak" ? static_cast<double>(oc.peak_min_margin)
                                         : static_cast<double>(oc.min_margin);
}

double reread_gate_signal(const Options& o, const RecOutcome& oc,
                          const std::string& gate) {
    if (gate == "minp") return gate_min_prob(o, oc);
    if (gate == "margin") return gate_min_margin(o, oc);
    return static_cast<double>(oc.confidence);
}

// Cascade selection for the single-signal gates and the combined "any"/"all"
// gates. In the combined gates a threshold <= 0 is unused; "all" needs at
// least one active condition.
bool cascade_gate_selected(const Options& o, const RecOutcome& oc) {
    bool selected = false;
    if (o.cascade_gate == "any" || o.cascade_gate == "all") {
        bool used = false, any = false, all = true;
        auto apply = [&](bool active, bool cond) {
            if (!active) return;
            used = true;
            any = any || cond;
            all = all && cond;
        };
        apply(o.cascade_below > 0.0,
              static_cast<double>(oc.confidence) < o.cascade_below);
        apply(o.cascade_minp_below > 0.0,
              gate_min_prob(o, oc) < o.cascade_minp_below);
        apply(o.cascade_margin_below > 0.0,
              gate_min_margin(o, oc) < o.cascade_margin_below);
        selected = o.cascade_gate == "any" ? any : (used && all);
    } else {
        selected = reread_gate_signal(o, oc, o.cascade_gate) < o.cascade_threshold();
    }
    // Debug distributions for gate sweeps (unset in normal runs).
    if (std::getenv("QUESEL_OCR_DEBUG_GATE")) {
        std::fprintf(stderr,
                     "gate conf=%.6f minp=%.6f margin=%.6f pminp=%.6f pmargin=%.6f "
                     "sel=%d text=%s\n",
                     static_cast<double>(oc.confidence),
                     static_cast<double>(oc.min_prob),
                     static_cast<double>(oc.min_margin),
                     static_cast<double>(oc.peak_min_prob),
                     static_cast<double>(oc.peak_min_margin),
                     selected ? 1 : 0, oc.text.c_str());
    }
    return selected;
}

// Lines that cannot survive the post-recognition filters are not worth
// re-reading: empty readings, very small crops (icons/UI fragments), and
// single-symbol lines that --filter-symbols drops.
RereadSkip reread_skip_reason(const Options& o, const cv::Mat& crop, const RecOutcome& oc,
                              double det_score) {
    if (!oc.ok) return RereadSkip::Empty;
    if (text_is_blank(oc.text) || !(oc.confidence > 0.0f)) {
        if (o.reread_skip_det > 0.0 && det_score < o.reread_skip_det)
            return RereadSkip::Empty;
        return RereadSkip::None;
    }
    if (o.reread_min_crop > 0 &&
        crop.cols < o.reread_min_crop && crop.rows < o.reread_min_crop)
        return RereadSkip::Small;
    if (o.filter_symbols) {
        const std::vector<uint32_t> cps = decode_and_trim_utf8(oc.text);
        if (cps.size() <= 1 && is_symbol_only_line(cps)) {
            if (o.reread_skip_det > 0.0 && det_score < o.reread_skip_det)
                return RereadSkip::Symbol;
        }
    }
    return RereadSkip::None;
}

// --int8-models: swap a listed model directory for its sibling "<dir>_int8"
// when the CPU has ARMv8.2 dot-product instructions (or --int8-force 1) and
// that directory exists.  Applied to a copy of Options in Engine::init, so
// every later comparison and load sees the same directory.
bool int8_model_dirs_enabled(const Options& o) {
    if (o.int8_models.empty()) return false;
    return o.int8_force || ncnn::cpu_support_arm_asimddp() != 0;
}

std::string int8_model_dir(const Options& o, const std::string& dir) {
    if (!int8_model_dirs_enabled(o) || dir.empty() ||
        !model_in_list(o.int8_models, dir))
        return dir;
    std::string base = dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    const std::string cand = base + "_int8";
    std::error_code ec;
    if (std::filesystem::is_directory(cand, ec)) return cand;
    return dir;
}

void apply_int8_model_dirs(Options* o) {
    if (!int8_model_dirs_enabled(*o)) return;
    o->det_dir = int8_model_dir(*o, o->det_dir);
    o->det_photo_dir = int8_model_dir(*o, o->det_photo_dir);
    o->rec_dir = int8_model_dir(*o, o->rec_dir);
    for (auto& kv : o->script_rec_dirs) kv.second = int8_model_dir(*o, kv.second);
    for (auto& kv : o->lang_rec_dirs) kv.second = int8_model_dir(*o, kv.second);
    for (auto& kv : o->flat_rec_dirs) kv.second = int8_model_dir(*o, kv.second);
    o->rec_ckb_dir = int8_model_dir(*o, o->rec_ckb_dir);
    o->rec_arabic_ext_dir = int8_model_dir(*o, o->rec_arabic_ext_dir);
    o->latin_check_dir = int8_model_dir(*o, o->latin_check_dir);
    o->side_rec_dir = int8_model_dir(*o, o->side_rec_dir);
    o->rec_arabic_numbers_dir = int8_model_dir(*o, o->rec_arabic_numbers_dir);
    o->script_cls_dir = int8_model_dir(*o, o->script_cls_dir);
    o->script_cls_new_dir = int8_model_dir(*o, o->script_cls_new_dir);
    o->tta_orient_dir = int8_model_dir(*o, o->tta_orient_dir);
    o->cascade_rec_dir = int8_model_dir(*o, o->cascade_rec_dir);
    o->cascade_rec2_dir = int8_model_dir(*o, o->cascade_rec2_dir);
}

}  // namespace

struct Engine::Impl {
    PerfHint perf_hint;  // Options::perf_hint session (perf_hint.h)
    bool perf_hint_warned = false;
    Options opts;
    Detector det;
    Detector det_photo;                  // --det-photo (non-screenshot images)
    bool has_det_photo = false;
    RecPool rec;  // base runtime (v6 tiny), also fallback reader
    ScriptClassifier cls;
    bool has_cls = false;
    ArLexicon ar_lex;   // --ar-space-lex
    ArLexicon ckb_lex;  // --ckb-space-lex
    ArLexicon ckb_route_lex;  // --ckb-route-lex
    LangRoute lang_route;     // --lang-route
    WordTable word_table;     // --word-table
    std::vector<std::string> init_missing;  // optional files init() could not load
    OrientClassifier orient;
    bool has_orient = false;
    // Optional second classifier that only flags scripts the primary one has no class for.
    ScriptClassifier cls_new;
    bool has_cls_new = false;
    // Persistent pool for the parallel line-list classifiers (cls, cls_new, orient).
    std::unique_ptr<ParallelExecutor> cls_pool;
    // Shared scheduler for the default (non-legacy) pipeline.
    std::unique_ptr<RecScheduler> sched;
    // Lazy per-reader pools keyed by model directory (the base dir maps to rec).
    std::map<std::string, std::unique_ptr<RecPool>> pools;
    std::vector<TtaKind> tta_kinds;
    // Per-instance allocator cap and reader OpenMP blocktime (resolved in
    // init(), passed to every pool allocator/reader net this Engine creates).
    size_t pool_cap = 0;
    int reader_blocktime = -1;
    bool initialized = false;
    // Optional model directories: true = loaded, false = found unusable
    // (missing directory/files or a failed load/Tesseract init).  Absent =
    // not tried yet.  An unusable optional directory is remembered for this
    // Engine: no retry until init() is called again.
    std::map<std::string, bool> optional_ok;
    std::set<std::string> optional_warned;
    // Line chains run on scheduler worker threads, so the optional-model
    // state is guarded (one load of a directory at a time).
    mutable std::mutex optional_m;

    bool optional_missing(const std::string& dir) const {
        std::lock_guard<std::mutex> lk(optional_m);
        auto it = optional_ok.find(dir);
        return it != optional_ok.end() && !it->second;
    }

    void mark_optional_missing(const std::string& dir) {
        if (dir.empty()) return;
        std::lock_guard<std::mutex> lk(optional_m);
        optional_ok[dir] = false;
        if (optional_warned.insert(dir).second) {
            std::fprintf(stderr, "quesel_ocr: optional model unavailable: %s\n", dir.c_str());
        }
    }

    // Cheap init-time check: a configured optional directory that does not
    // exist is marked missing immediately, so the first image already behaves
    // as if the option were not set.  Existing directories are loaded lazily
    // (or eagerly where the pipeline has always done so).
    void preflight_optional_dir(const std::string& dir) {
        if (dir.empty() || dir == opts.rec_dir) return;
        auto it = optional_ok.find(dir);
        if (it != optional_ok.end()) return;
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) mark_optional_missing(dir);
    }

    int sched_reader_threads(const std::string& dir) const {
        const bool cascade_pool = dir == opts.cascade_rec_dir ||
                                  dir == opts.cascade_rec2_dir;
        if (dir != opts.rec_dir && cascade_pool && opts.cascade_threads > 1)
            return opts.cascade_threads;
        return 1;
    }

    RecPool* get_pool(const std::string& dir, std::string* err,
                      double* load_ms = nullptr) {
        if (dir == opts.rec_dir) return &rec;
        auto it = pools.find(dir);
        if (it != pools.end()) return it->second.get();
        auto pool = std::make_unique<RecPool>();
        std::string perr;
        const auto tl0 = Clock::now();
        const bool cascade_pool = dir == opts.cascade_rec_dir ||
                                  dir == opts.cascade_rec2_dir;
        const bool ok = pool->init(dir,
                                   cascade_pool && opts.cascade_threads > 1
                                       ? std::max(1, opts.rec_workers / opts.cascade_threads)
                                       : opts.rec_workers,
                                   fp16_for(dir), opts.vulkan_rec, &perr, opts.pin_workers,
                                   cascade_pool ? opts.cascade_threads : 1,
                                   reader_blocktime, pool_cap);
        if (load_ms) *load_ms += elapsed_ms(tl0, Clock::now());
        if (!ok) {
            if (err) *err = "recogniser " + dir + ": " + perr;
            return nullptr;
        }
        RecPool* ptr = pool.get();
        pools.emplace(dir, std::move(pool));
        return ptr;
    }

    // Loads an optional reader directory at most once per Engine; on failure
    // remembers it as missing and returns false (the caller then behaves as if
    // the option were not set).  The base --rec reader is always available.
    bool ensure_optional_reader(const std::string& dir, int threads) {
        if (dir.empty() || dir == opts.rec_dir) return true;
        std::lock_guard<std::mutex> lk(optional_m);
        auto it = optional_ok.find(dir);
        if (it != optional_ok.end()) return it->second;
        std::string perr;
        bool ok = false;
        if (sched) {
            ok = sched->ensure_reader(dir, std::max(1, threads), &perr);
        } else {
            RecPool* pool = get_pool(dir, &perr);
            ok = pool != nullptr;
        }
        optional_ok[dir] = ok;
        if (!ok) {
            if (optional_warned.insert(dir).second) {
                std::fprintf(stderr, "quesel_ocr: optional model unavailable: %s\n",
                             dir.c_str());
            }
        }
        return ok;
    }

    // The page is Uyghur, Urdu, Pashto or Sindhi by its letters, or (--lang-route)
    // Persian, Urdu or Uyghur by its words, rather than Sorani.
    // The Sorani rules alone take Persian for Kurdish (shared words and letters).
    bool not_kurdish(const std::vector<std::string>& texts) const {
        if (other_arabic_script_page(texts)) return true;
        if (opts.lang_route_dir.empty()) return false;
        const int lang = lang_route.pick(texts, {"ckb", "pes", "urd", "uig", "azb", "pus", "snd", "pnb"}, 2, 0.08);
        return lang >= 0 && lang_route.name(lang) != "ckb";
    }

    // --rec-arabic-ext: 2 = the page is Persian, Urdu, Punjabi, Uyghur, Pashto or Sindhi by its words
    // (--lang-route) or letters: read it with that reader. 1 = unknown, but the Arabic reader is
    // unsure of it (it cannot read Nastaliq): try some lines. 0 = leave the page.
    int arabic_ext_page(const std::vector<std::string>& texts, std::vector<float> confs) const {
        if (other_arabic_script_page(texts)) return 2;
        if (!opts.lang_route_dir.empty()) {
            const int lang = lang_route.pick(
                texts, {"ckb", "pes", "urd", "uig", "azb", "pus", "snd", "pnb"}, 2, 0.08);
            if (lang >= 0) {
                const std::string& n = lang_route.name(lang);
                return n == "pes" || n == "urd" || n == "uig" || n == "pus" || n == "snd" || n == "pnb" ? 2 : 0;
            }
        }
        return unsure(std::move(confs)) ? 1 : 0;
    }
    bool unsure(std::vector<float> confs) const {
        if (confs.empty()) return false;
        const auto mid = confs.begin() + static_cast<long>(confs.size() / 2);
        std::nth_element(confs.begin(), mid, confs.end());
        return *mid < opts.arabic_ext_below;
    }
    // The three longest lines, to be tried first.
    static std::vector<size_t> longest_lines(const std::vector<std::string>& texts) {
        std::vector<size_t> order(texts.size());
        for (size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return texts[a].size() > texts[b].size(); });
        if (order.size() > 3) order.resize(3);
        return order;
    }
    // The tried lines (confidence before, after) decide for the page. A page taken for Kurdish is
    // about as sure in either reader: there the letters of the new reading decide.
    bool arabic_ext_wins(const std::vector<std::pair<float, float>>& c, bool kurdish,
                         const std::vector<std::string>& texts) const {
        double d = 0.0, now = 0.0;
        for (const auto& p : c) {
            d += p.second - p.first;
            now += p.second;
        }
        if (std::getenv("QUESEL_OCR_DEBUG_ROUTE"))
            for (const auto& p : c) std::fprintf(stderr, "arabic-ext try %.3f -> %.3f\n", p.first, p.second);
        if (kurdish && !other_arabic_script_page(texts)) return false;
        // Real text of these languages reads at 0.85 and more; Latin handwriting and noise that went
        // to the Arabic reader by mistake at 0.3-0.6.
        if (!kurdish && now < opts.arabic_ext_min * static_cast<double>(c.size())) return false;
        return !c.empty() && d > (kurdish ? -0.10 : opts.arabic_ext_margin) * static_cast<double>(c.size());
    }

    // --ckb-route-lex compares the Sorani and the Arabic word table only, so text in another
    // language can look Kurdish. The Arabic reader reads Sorani's own letters in every longer
    // Kurdish text: without any, more than 30 words are not Kurdish.
    static bool lex_rule_applies(const std::vector<std::string>& texts, int sorani_lines) {
        if (sorani_lines > 0) return true;
        int words = 0;
        for (const std::string& t : texts) {
            int run = 0;
            for (size_t i = 0; i < t.size();) {
                run = is_arabic_letter_cp(next_cp(t, &i)) ? run + 1 : 0;
                words += run == 2 ? 1 : 0;
            }
        }
        return words <= 30;
    }

    // Script readers of the current page: script_rec_dirs with --flat-rec applied.
    std::map<std::string, std::string> page_recs;

    WordSpaceParams word_params() const {
        WordSpaceParams p;
        p.bias = opts.word_space_bias;
        p.min_space = opts.word_space_min;
        p.margin = opts.word_space_margin;
        p.oov = opts.word_space_oov;
        p.fix_weight = opts.word_fix_weight;
        p.fix_margin = opts.word_fix_margin;
        return p;
    }

    // Every word of the reading is known (--word-sure): no second reading.
    bool sure_by_words(const RecOutcome& oc) const {
        return oc.ok && opts.word_sure > 0.0 && word_table.loaded() &&
               static_cast<double>(oc.peak_min_prob) >= opts.word_sure &&
               all_common_words(word_table, oc.text);
    }

    // --lang-route: index of the page's language, or -1.
    int page_language(const std::vector<std::string>& texts, ImageResult* res) const {
        std::vector<std::string> enabled;
        for (const auto& kv : opts.lang_rec_dirs) enabled.push_back(kv.first);
        const int lang =
            lang_route.pick(texts, enabled, opts.lang_min_words, opts.lang_min_share);
        if (lang >= 0) res->page_language = lang_route.name(lang);
        return lang;
    }

    // The configured directory of a script, without the missing-model
    // fallback (used to know which optional model an image wanted).
    const std::string& raw_reader_dir_for(const std::string& script) const {
        auto it = page_recs.find(script);
        if (it != page_recs.end() && !it->second.empty()) return it->second;
        return opts.rec_dir;
    }

    // Reader routing: a known-missing optional reader behaves as unmapped and
    // the line keeps the base reading.
    const std::string& reader_dir_for(const std::string& script) const {
        const std::string& dir = raw_reader_dir_for(script);
        if (dir != opts.rec_dir && optional_missing(dir)) return opts.rec_dir;
        return dir;
    }

    // fp16 for one model directory: off for the names in --fp32-models.
    bool fp16_for(const std::string& dir) const {
        return opts.fp16 && !model_in_list(opts.fp32_models, dir);
    }

    std::string init(const Options& o_in) {
        Options o = o_in;
        apply_int8_model_dirs(&o);
        opts = o;
        cls_pool.reset();
        sched.reset();
        pools.clear();
        has_det_photo = false;
        has_cls = false;
        has_orient = false;
        has_cls_new = false;
        tta_kinds.clear();
        // Load the optional space-corrector lexicons once per Engine.  A
        // lexicon that cannot be loaded is optional like a missing reader:
        // the corrector then runs without it (visual evidence only) and every
        // image lists the directory in ImageResult::missing_models.
        init_missing.clear();
        if (!o.ar_space_lex_dir.empty()) {
            std::string lerr;
            if (!ar_lex.load(o.ar_space_lex_dir, &lerr)) {
                init_missing.push_back(o.ar_space_lex_dir);
                opts.ar_space_lex_dir.clear();
            }
        }
        if (!o.ckb_space_lex_dir.empty()) {
            std::string lerr;
            if (!ckb_lex.load(o.ckb_space_lex_dir, &lerr)) {
                init_missing.push_back(o.ckb_space_lex_dir);
                opts.ckb_space_lex_dir.clear();
            }
        }
        // --ckb-route-lex compares against the --ar-space-lex table; without
        // it (or without --rec-ckb) the lexicon page rule is off.
        if (!o.ckb_route_lex_dir.empty() && !o.rec_ckb_dir.empty()) {
            std::string lerr;
            if (opts.ar_space_lex_dir.empty() ||
                !ckb_route_lex.load(o.ckb_route_lex_dir, &lerr)) {
                if (!ckb_route_lex.loaded()) init_missing.push_back(o.ckb_route_lex_dir);
                opts.ckb_route_lex_dir.clear();
            }
        } else {
            opts.ckb_route_lex_dir.clear();
        }
        if (!o.word_table_dir.empty()) {
            std::string lerr;
            if (!word_table.load(o.word_table_dir, &lerr)) {
                init_missing.push_back(o.word_table_dir);
                opts.word_table_dir.clear();
            }
        }
        if (!o.lang_route_dir.empty()) {
            std::string lerr;
            if (!lang_route.load(o.lang_route_dir, &lerr)) {
                init_missing.push_back(o.lang_route_dir);
                opts.lang_route_dir.clear();
            }
        }
        // A new init() retries every optional model (the app may have
        // downloaded it while the previous Engine was running).
        optional_ok.clear();
        preflight_optional_dir(o.det_photo_dir);
        preflight_optional_dir(o.script_cls_new_dir);
        preflight_optional_dir(o.tta_orient_dir);
        preflight_optional_dir(o.rec_ckb_dir);
        preflight_optional_dir(o.rec_arabic_ext_dir);
        preflight_optional_dir(o.latin_check_dir);
        preflight_optional_dir(o.side_rec_dir);
        preflight_optional_dir(o.rec_arabic_numbers_dir);
        for (const auto& kv : o.lang_rec_dirs) preflight_optional_dir(kv.second);
        for (const auto& kv : o.flat_rec_dirs) preflight_optional_dir(kv.second);
        preflight_optional_dir(o.cascade_rec_dir);
        preflight_optional_dir(o.cascade_rec2_dir);
        for (const auto& kv : o.script_rec_dirs) preflight_optional_dir(kv.second);
        for (const std::string& name : o.tta_variants) {
            TtaKind k;
            if (!parse_tta_kind(name, &k)) {
                return "unknown --tta-variants entry: " + name;
            }
            tta_kinds.push_back(k);
        }
        pool_cap = pool_cap_from_mb(o.pool_cap_mb);
        // --rec-omp-blocktime (-1 = --omp-blocktime) applies to reader nets
        // only; the detector and the classifiers keep o.omp_blocktime.
        reader_blocktime = o.rec_omp_blocktime >= 0 ? o.rec_omp_blocktime : o.omp_blocktime;
        // 0 = all cores; 2 = big cores only (phone tuning knob).
        ncnn::set_cpu_powersave(o.big_cores ? 2 : 0);
        // OpenCV's own thread pool spins next to ncnn's OpenMP team and the recogniser workers
        // (measured on the Snapdragon 845: detector 131 ms alone vs 290-360 ms in the engine); keep OpenCV
        // single-threaded, the engine parallelises itself.
        cv::setNumThreads(1);
        std::string err;
        if (!det.init(o.det_dir, o.threads, fp16_for(o.det_dir), o.vulkan_det, o, &err)) {
            return "detector: " + err;
        }
        if (!o.det_photo_dir.empty()) {
            Options po = o;
            po.det_backend = "ncnn";
            // Optional: a missing/unloadable photo detector only means the
            // photo path keeps using --det.
            if (det_photo.init(o.det_photo_dir, o.threads, fp16_for(o.det_photo_dir), false, po, &err)) {
                has_det_photo = true;
            } else {
                mark_optional_missing(o.det_photo_dir);
            }
        }
        if (o.sched_legacy) {
            if (!rec.init(o.rec_dir, o.rec_workers, fp16_for(o.rec_dir), o.vulkan_rec, &err,
                          o.pin_workers, 1, reader_blocktime, pool_cap)) {
                return "recogniser: " + err;
            }
        } else {
            sched = std::make_unique<RecScheduler>();
            sched->set_fp32_models(o.fp32_models);
            if (!sched->init(o.rec_dir, o.rec_workers, o.fp16, o.vulkan_rec,
                             o.pin_workers, reader_blocktime,
                             o.cascade_threads > 1 &&
                                 (!o.cascade_rec_dir.empty() || !o.cascade_rec2_dir.empty()),
                             pool_cap, &err)) {
                sched.reset();
                return "recogniser: " + err;
            }
        }
        has_cls = !o.script_cls_dir.empty();
        if (!o.tta_orient_dir.empty() && !optional_missing(o.tta_orient_dir)) {
            if (orient.init(o.tta_orient_dir, fp16_for(o.tta_orient_dir), false, &err, o.omp_blocktime)) {
                has_orient = true;
            } else {
                // Optional: TTA runs without the orientation gate.
                mark_optional_missing(o.tta_orient_dir);
            }
        }
        if (has_cls) {
            if (!cls.init(o.script_cls_dir, fp16_for(o.script_cls_dir), false, &err, o.omp_blocktime)) {
                return "script classifier: " + err;
            }
            cls.set_window_aspect(o.cls_window_aspect);
            cls_new.set_window_aspect(o.cls_window_aspect);
            has_cls_new = !o.script_cls_new_dir.empty() &&
                          !optional_missing(o.script_cls_new_dir);
            if (has_cls_new &&
                !cls_new.init(o.script_cls_new_dir, fp16_for(o.script_cls_new_dir), false, &err, o.omp_blocktime)) {
                // Optional second classifier: run with the primary one only.
                mark_optional_missing(o.script_cls_new_dir);
                has_cls_new = false;
            }
            if (o.preload_readers) {
                for (const auto& kv : o.script_rec_dirs) {
                    if (kv.second.empty() || kv.second == o.rec_dir) continue;
                    if (!ensure_optional_reader(kv.second,
                                                sched_reader_threads(kv.second))) {
                        // Optional reader: it stays mapped but is remembered
                        // as missing and behaves as unmapped from now on.
                    }
                }
            }
        }
        if (o.sched_legacy && (has_cls || has_orient))
            cls_pool = std::make_unique<ParallelExecutor>(o.threads, o.cls_pool < 0 ? 0 : o.cls_pool,
                                                          pool_cap);
        initialized = true;
        return std::string();
    }

    // One picture. --small-max-aspect: a small wide picture that turns out to be a page in Myanmar
    // is read once more as a screenshot-like one, because its reader does worse with the larger
    // boxes found at the photo scale (docs/MODEL-CHANGES.md, "Small wide pictures").
    std::string run(const cv::Mat& bgr, ImageResult* result) {
        std::string err = run_page(bgr, result);
        const double limit = opts.det_small_max_aspect;
        if (!err.empty() || bgr.empty() || limit <= opts.det_max_aspect) return err;
        const double aspect = static_cast<double>(std::max(bgr.cols, bgr.rows)) / std::min(bgr.cols, bgr.rows);
        if (aspect < opts.det_max_aspect || aspect >= opts.screenshot_aspect(bgr.cols, bgr.rows)) return err;
        const auto n = std::count_if(result->lines.begin(), result->lines.end(), [](const TextLine& l) {
            return dominant_script(l.text) == "myanmar";
        });
        if (n == 0 || 2 * static_cast<size_t>(n) < result->lines.size()) return err;
        auto set_limit = [this](double v) {
            opts.det_small_max_aspect = v;
            det.set_small_max_aspect(v);
            if (has_det_photo) det_photo.set_small_max_aspect(v);
        };
        const StageTimes first = result->stages;
        ImageResult again;
        set_limit(0.0);
        err = run_page(bgr, &again);
        set_limit(limit);
        if (!err.empty()) return std::string();  // the first reading stands
        StageTimes& s = again.stages;
        s.det_pre_ms += first.det_pre_ms;
        s.det_infer_ms += first.det_infer_ms;
        s.det_post_ms += first.det_post_ms;
        s.crop_ms += first.crop_ms;
        s.cls_ms += first.cls_ms;
        s.load_ms += first.load_ms;
        s.rec_ms += first.rec_ms;
        s.total_ms += first.total_ms;
        *result = std::move(again);
        return std::string();
    }

    std::string run_page(const cv::Mat& bgr, ImageResult* result) {
        if (!initialized) return "engine not initialised";
        if (bgr.empty() || bgr.type() != CV_8UC3) return "expected a non-empty CV_8UC3 image";

        ImageResult res;
        res.width = bgr.cols;
        res.height = bgr.rows;
        const auto t0 = Clock::now();
        std::mutex missing_m;
        auto add_missing = [&res, &missing_m](const std::string& dir) {
            if (dir.empty()) return;
            std::lock_guard<std::mutex> lk(missing_m);
            if (std::find(res.missing_models.begin(), res.missing_models.end(), dir) ==
                res.missing_models.end())
                res.missing_models.push_back(dir);
        };
        for (const std::string& d : init_missing) add_missing(d);
        // A page reader (--flat-rec) that is not installed is wanted only by pages in its script.
        auto note_flat_missing = [&](const std::vector<std::pair<std::string, std::string>>& ms) {
            for (const auto& m : ms)
                for (const TextLine& l : res.lines)
                    if (dominant_script(l.text) == m.first) {
                        add_missing(m.second);
                        break;
                    }
        };
        // The Arabic reader mixes the letter and digit codes of Arabic, Persian and Uyghur
        // (ar_spelling.h).
        auto fix_ar_spelling = [&]() {
            std::vector<std::string> texts;
            for (const TextLine& l : res.lines) texts.push_back(l.text);
            // Kurdish pages use both kafs and both digit series: those stay as read.
            const bool ug = uyghur_page(texts), ku = !ug && (res.ckb_triggered == 1 || sorani_letters_page(texts));
            const bool fa = !ug && !ku && persian_letters_page(texts);
            std::string (*fix)(const std::string&) = ug ? uyghur_spelling : ku ? sorani_spelling : fa ? persian_spelling : nullptr;
            const uint32_t zero = opts.ascii_digits || stray_arabic_page(texts) ? '0' : ku ? 0 : fa ? 0x6F0 : 0x660;
            if (!fix && !zero) return;
            // A Persian page may have Arabic lines: those keep the Arabic letters and digits. Lines that
            // could be either follow the larger part.
            int page = 0;
            if (fa)
                for (const std::string& t : texts) page += arabic_line(t);
            int n_arabic = 0;
            if (fa)
                for (const std::string& t : texts) n_arabic += arabic_line(t) > 0;
            auto apply = [&](std::string* s, bool arabic) {
                if (arabic) *s = arabic_spelling(*s);
                else if (fix) *s = fix(*s);
                if (zero) *s = eastern_digits(*s, arabic && zero == 0x6F0 ? 0x660 : zero);
            };
            for (TextLine& l : res.lines) {
                const int own = n_arabic >= 3 ? arabic_line(l.text) : -1;
                const bool arabic = own > 0 || (own == 0 && page > 0);
                apply(&l.text, arabic);
                for (Word& w : l.words) apply(&w.text, arabic);
            }
        };
        // --script-check: one script per word where the readers mixed look-alike letters.
        auto fix_look_alikes = [&]() {
            if (opts.script_check <= 0.0 || !word_table.loaded()) return;
            int foreign = 0;
            for (const TextLine& l : res.lines) foreign += foreign_only_letters(l.text);
            for (TextLine& l : res.lines) {
                l.text = one_script_words(word_table, l.text, foreign >= 4);
                for (Word& w : l.words) w.text = one_script_words(word_table, w.text, foreign >= 4);
            }
        };
        // Optional reader dirs load at most once per Engine; on failure the
        // caller behaves as if the option were not set and the image records
        // the directory it wanted.
        auto ensure_opt = [&](const std::string& dir) -> bool {
            if (dir.empty() || dir == opts.rec_dir) return true;
            if (ensure_optional_reader(dir, sched_reader_threads(dir))) return true;
            add_missing(dir);
            return false;
        };

        page_recs = opts.script_rec_dirs;
        std::vector<std::pair<std::string, std::string>> flat_missing;
        if (!opts.flat_rec_dirs.empty() && flat_share(bgr) >= opts.flat_rec_share) {
            for (const auto& kv : opts.flat_rec_dirs) {
                if (!optional_missing(kv.second)) page_recs[kv.first] = kv.second;
                else flat_missing.push_back(kv);
            }
        }

        ncnn::Mat input;
        int pw = 0, ph = 0;
        std::string err;
        // --det-photo: images that are not screenshot-like (same aspect rule as the adaptive
        // resize policy) use the second detector.
        Detector* dp = &det;
        const int mx = std::max(bgr.cols, bgr.rows), mn = std::min(bgr.cols, bgr.rows);
        const double aspect = mn > 0 ? static_cast<double>(mx) / mn : 1.0;
        const double screen_aspect = opts.screenshot_aspect(bgr.cols, bgr.rows);
        const bool flat = opts.det_photo_max_flat > 0.0 && aspect < screen_aspect &&
                          flat_share(bgr) >= opts.det_photo_max_flat;
        if (flat) {
            // a scan: dense print, the base detector at full scale reads it better
        } else if (has_det_photo) {
            if (aspect < screen_aspect) dp = &det_photo;
        } else if (!opts.det_photo_dir.empty() && aspect < screen_aspect) {
            // The photo detector was configured but could not be loaded: this
            // image wanted it (the base detector handles it instead).
            add_missing(opts.det_photo_dir);
        }
        Detector& det = *dp;
        auto t1 = Clock::now();
        // --det-collapse-bands: detect on the page with its tall uniform bands cut short.
        std::vector<int> kept_rows;
        cv::Mat collapsed;
        bool any_band = false;
        if (opts.det_collapse_bands > 0 && bgr.rows > bgr.cols && aspect >= screen_aspect)
            collapse_uniform_bands(bgr, opts.det_collapse_bands, opts.det_collapse_keep,
                                   opts.det_collapse_tol, &collapsed, &kept_rows, &any_band);
        // --screen-landscape: landscape pages are not cut; a band of uniform rows or columns
        // (pillarboxed video, status bar) marks them as screenshots.
        if (opts.det_screen_landscape && opts.det_screen_min_needs_bands && opts.det_collapse_bands > 0 &&
            bgr.cols > bgr.rows && aspect >= screen_aspect) {
            any_band = has_uniform_run(bgr, opts.det_collapse_bands, opts.det_collapse_tol);
            if (!any_band) {
                cv::Mat t;
                cv::transpose(bgr, t);
                any_band = has_uniform_run(t, opts.det_collapse_bands, opts.det_collapse_tol);
            }
        }
        const cv::Mat& det_img = kept_rows.empty() ? bgr : collapsed;
        // The collapsed page is detected at the original page's scale: only time changes.
        // --screen-min-bands 1: the minimum detector width applies only to pages with a uniform
        // band of --det-collapse-bands rows (screenshots; camera photos have none).
        const bool min_short_ok = !opts.det_screen_min_needs_bands || any_band;
        const bool photo_first =
            opts.det_photo_first > 0.0 && opts.det_photo_first < 1.0 && aspect < screen_aspect && !flat;
        const double photo_r = photo_first ? det.policy_ratio(bgr) : 0.0;
        if (photo_first ? !det.prepare_scaled(bgr, photo_r * opts.det_photo_first, &input, &pw, &ph, &err)
            : kept_rows.empty()
                ? !det.prepare(bgr, &input, &pw, &ph, &err, min_short_ok)
                : !det.prepare_scaled(det_img, det.policy_ratio(bgr), &input, &pw, &ph, &err))
            return err;
        auto t2 = Clock::now();
        res.stages.det_pre_ms = elapsed_ms(t1, t2);

        ncnn::Mat pred;
        if (!det.infer(input, &pred, &err)) return err;
        auto t3 = Clock::now();
        res.stages.det_infer_ms = elapsed_ms(t2, t3);

        std::vector<DetBox> boxes;
        if (!det.postprocess(pred, det_img.cols, det_img.rows, &boxes, &err)) return err;
        if (photo_first) {
            size_t small = 0;
            for (const DetBox& b : boxes) {
                const auto side = [&](int p, int q) {
                    return std::hypot(b.pts[p].x - b.pts[q].x, b.pts[p].y - b.pts[q].y);
                };
                small += std::min(side(0, 1), side(1, 2)) * photo_r * opts.det_photo_first <
                         opts.det_photo_small_px;
            }
            if (std::getenv("QUESEL_OCR_DEBUG_PHOTO"))
                std::fprintf(stderr, "photo boxes=%zu small=%zu\n", boxes.size(), small);
            if (small >= 2 && 4 * small >= boxes.size()) {
                boxes.clear();
                if (!det.prepare(bgr, &input, &pw, &ph, &err, min_short_ok) ||
                    !det.infer(input, &pred, &err) ||
                    !det.postprocess(pred, bgr.cols, bgr.rows, &boxes, &err))
                    return err;
            }
        }
        if (!kept_rows.empty()) uncollapse_boxes(kept_rows, opts.det_collapse_keep, &boxes);
        // --screen-blocks: picture blocks the page pass saw too small are detected again alone.
        if (opts.det_screen_blocks > 0 && aspect >= screen_aspect && any_band) {
            const double page_r = det.policy_ratio(bgr, min_short_ok);
            std::vector<cv::Rect> blocks;
            // Full resolution: a cut on every second pixel moved block edges onto the picture
            // (its outside-colour test then failed) and lost faint rows.
            xy_cut(bgr, cv::Rect(0, 0, bgr.cols, bgr.rows), opts.det_collapse_tol, 16, 6, true, &blocks);
            struct Cand { cv::Rect r; double ratio; double gain; };
            std::vector<Cand> cands;
            const double page_area = static_cast<double>(bgr.cols) * bgr.rows;
            const double budget = 1000.0 * opts.det_screen_blocks;
            for (const cv::Rect& r : blocks) {
                if (r.width < 96 || r.height < 96 || r.area() > 0.9 * page_area) continue;
                if (!picture_block(bgr, r)) continue;
                double rb = std::min(opts.det_block_max_ratio, det.policy_ratio(bgr(r), false, false));
                const double px = static_cast<double>(r.area()) * rb * rb;
                if (px > budget) rb *= std::sqrt(budget / px);
                if (rb < opts.det_block_gain * page_r) continue;
                cands.push_back({r, rb, static_cast<double>(r.area()) * (rb - page_r)});
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
            if (cands.size() > 2) cands.resize(2);
            for (const Cand& c : cands) {
                cv::Mat crop = bgr(c.r).clone();
                ncnn::Mat bin, bpred;
                int bw = 0, bh = 0;
                std::vector<DetBox> bb;
                const cv::Rect in(c.r.x - 2, c.r.y - 2, c.r.width + 4, c.r.height + 4);
                auto inside = [&](const DetBox& b) {
                    cv::Point2f ctr(0.f, 0.f);
                    for (const cv::Point2f& q : b.pts) ctr += q * 0.25f;
                    return in.contains(cv::Point(static_cast<int>(ctr.x), static_cast<int>(ctr.y)));
                };
                auto detect = [&](Detector& d) {
                    bb.clear();
                    return d.prepare_scaled(crop, c.ratio, &bin, &bw, &bh, &err) && d.infer(bin, &bpred, &err) &&
                           d.postprocess(bpred, crop.cols, crop.rows, &bb, &err);
                };
                const bool photo_block = opts.det_block_photo && has_det_photo;
                if (!detect(photo_block ? det_photo : det)) return err;
                // The photo detector joins tightly set lines (cards of capitals): when it finds fewer
                // lines than the page pass did, the base detector reads the block.
                if (photo_block && bb.size() < static_cast<size_t>(std::count_if(boxes.begin(), boxes.end(), inside)) &&
                    !detect(det))
                    return err;
                boxes.erase(std::remove_if(boxes.begin(), boxes.end(), inside), boxes.end());
                const cv::Point2f off(static_cast<float>(c.r.x), static_cast<float>(c.r.y));
                const int gbase = 1 << 20;  // keep contour ids apart from the page pass's
                for (DetBox& b : bb) {
                    if (b.group >= 0) b.group += gbase * static_cast<int>(1 + (&c - cands.data()));
                    for (cv::Point2f& q : b.pts) q += off;
                    for (cv::Point2f& q : b.poly) q += off;
                    for (cv::Point2f& q : b.upright) q += off;
                    boxes.push_back(std::move(b));
                }
            }
        }
        // --screen-ink: text the passes above left without a box (tightly set or small lines).
        if (opts.det_screen_ink > 0 && aspect >= screen_aspect && any_band) {
            const double page_r = det.policy_ratio(bgr, min_short_ok);
            std::vector<InkRegion> regions = missed_ink(bgr, boxes, opts.det_screen_ink);
            if (regions.size() > 3) regions.resize(3);
            double area = 0.0;
            for (const InkRegion& t : regions) area += static_cast<double>(t.r.area());
            const double budget = 1000.0 * std::max(opts.det_screen_blocks, 1);
            const double rb = std::min(opts.det_ink_ratio, std::sqrt(budget / std::max(area, 1.0)));
            if (rb < 1.2 * page_r) regions.clear();
            for (size_t k = 0; k < regions.size(); ++k) {
                const cv::Rect r = regions[k].r;
                cv::Mat crop = bgr(r).clone();
                ncnn::Mat bin, bpred;
                int bw = 0, bh = 0;
                std::vector<DetBox> bb;
                if (!det.prepare_scaled(crop, rb, &bin, &bw, &bh, &err) || !det.infer(bin, &bpred, &err) ||
                    !det.postprocess(bpred, crop.cols, crop.rows, &bb, &err))
                    return err;
                if (std::getenv("QUESEL_OCR_DEBUG_INK"))
                    std::fprintf(stderr, "ink region %d,%d %dx%d cells=%d ratio=%.2f boxes=%zu\n", r.x, r.y,
                                 r.width, r.height, regions[k].cells, rb, bb.size());
                const cv::Point2f off(static_cast<float>(r.x), static_cast<float>(r.y));
                std::vector<char> joined(boxes.size(), 0);
                for (size_t i = 0; i < boxes.size(); ++i) joined[i] = joined_lines(bgr, boxes[i]);
                std::vector<DetBox> add;
                for (DetBox& b : bb) {
                    // Cut by the region's edge: a line next to the region.
                    if (std::any_of(b.pts.begin(), b.pts.end(), [&](const cv::Point2f& q) {
                            return (q.y < 2.f && r.y > 0) ||
                                   (q.y > static_cast<float>(r.height - 2) && r.y + r.height < bgr.rows);
                        }))
                        continue;
                    if (b.group >= 0) b.group += (1 << 20) * static_cast<int>(8 + k);
                    for (cv::Point2f& q : b.pts) q += off;
                    for (cv::Point2f& q : b.poly) q += off;
                    for (cv::Point2f& q : b.upright) q += off;
                    // A line that has a box already keeps it; a scrap of the new line goes.
                    bool known = false;
                    for (size_t i = 0; i < boxes.size() && !known; ++i)
                        known = !joined[i] && box_overlap(b, boxes[i]) > 0.4;
                    if (!known) add.push_back(std::move(b));
                }
                size_t kept = 0;
                for (size_t i = 0; i < boxes.size(); ++i) {
                    int inside = 0;
                    bool scrap = false;
                    for (const DetBox& b : add) {
                        scrap = scrap || box_overlap(boxes[i], b) > 0.6;
                        inside += box_overlap(b, boxes[i]) > 0.6;
                    }
                    if (scrap || (joined[i] && inside >= 2)) continue;
                    if (kept != i) boxes[kept] = std::move(boxes[i]);
                    ++kept;
                }
                boxes.resize(kept);
                std::move(add.begin(), add.end(), std::back_inserter(boxes));
            }
        }
        if (opts.join_tilted > 0.0) join_tilted_boxes(&boxes, opts.join_tilted);
        auto t4 = Clock::now();
        res.stages.det_post_ms = elapsed_ms(t3, t4);

        // --ar-merge-boxes: merge co-linear word boxes of an Arabic page before
        // reading.  The page gate runs the script classifier on up to three of
        // the largest boxes; a page that is not Arabic is left untouched.
        if (opts.ar_merge_boxes && has_cls && boxes.size() >= 2) {
            std::vector<size_t> by_area(boxes.size());
            for (size_t i = 0; i < by_area.size(); ++i) by_area[i] = i;
            const std::vector<std::string> classes = cls.classes();
            std::stable_sort(by_area.begin(), by_area.end(), [&](size_t a, size_t b) {
                auto area = [&](size_t k) {
                    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
                    for (const cv::Point2f& q : boxes[k].pts) {
                        x0 = std::min(x0, q.x);
                        y0 = std::min(y0, q.y);
                        x1 = std::max(x1, q.x);
                        y1 = std::max(y1, q.y);
                    }
                    return (x1 - x0) * (y1 - y0);
                };
                return area(a) > area(b);
            });
            bool page_arabic = false;
            const size_t probe = std::min<size_t>(3, by_area.size());
            for (size_t k = 0; k < probe && !page_arabic; ++k) {
                cv::Mat c = crop_box(bgr, boxes[by_area[k]].pts, nullptr, 0.0);
                if (c.rows < 2 || c.cols < 2) continue;
                ScriptPrediction p;
                std::string ce;
                if (!cls.classify(c, &p, &ce)) continue;
                if (p.top1 >= 0 && p.top1 < static_cast<int>(classes.size()) &&
                    classes[static_cast<size_t>(p.top1)] == "arabic" && p.p1 >= 0.35f)
                    page_arabic = true;
            }
            if (page_arabic) {
                boxes = ar_merge_det_boxes(boxes, opts.ar_merge_angle,
                                           opts.ar_merge_overlap, opts.ar_merge_hmin,
                                           opts.ar_merge_hmax, opts.ar_merge_gap);
            }
        }

        auto t5 = Clock::now();
        std::vector<cv::Mat> crops(boxes.size());
        std::vector<std::array<double, 9>> crop_to_image(boxes.size());
        std::vector<cv::Mat> alt_crops(boxes.size());          // dual flat crop
        std::vector<std::array<double, 9>> alt_to_image(boxes.size());
        std::vector<char> alt_valid(boxes.size(), 0);
        std::vector<char> valid(boxes.size(), 0);
        std::vector<size_t> jobs;
        jobs.reserve(boxes.size());
        std::vector<char> is_curved(boxes.size(), 0);
        std::vector<CurvedStrip> curved_strip(boxes.size());
        std::vector<std::array<double, 9>> curved_geom(boxes.size());
        const std::array<double, 9> identity9 = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const char* dump_curved_dir = std::getenv("QUESEL_OCR_DUMP_CURVED_DIR");
        static int dump_curved_index = 0;
        res.det_boxes = static_cast<int>(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].curved) ++res.det_curved;
            if (boxes[i].curved && !boxes[i].poly.empty()) {
                cv::Mat ccrop;
                CurvedStrip cmap;
                if (make_curved_strip(bgr, boxes[i].poly, boxes[i].pts, opts.crop_margin, opts.det_curved_bend,
                                      &ccrop, &cmap)) {
                    crops[i] = ccrop;
                    curved_strip[i] = cmap;
                    is_curved[i] = 1;
                    curved_geom[i] = identity9;
                    valid[i] = 1;
                    ++res.curved_crops;
                    jobs.push_back(i);
                    if (opts.det_curved_dual) {
                        cv::Mat flat = crop_box(bgr, boxes[i].pts, &alt_to_image[i],
                                                opts.crop_margin);
                        if (flat.rows >= 2 && flat.cols >= 2) {
                            alt_crops[i] = flat;
                            alt_valid[i] = 1;
                        }
                    }
                    if (dump_curved_dir && *dump_curved_dir) {
                        cv::Mat before = crop_box(bgr, boxes[i].pts, nullptr, opts.crop_margin);
                        char buf[512];
                        std::snprintf(buf, sizeof(buf), "%s/curved_%05d_before.ppm",
                                      dump_curved_dir, dump_curved_index);
                        write_ppm(buf, before);
                        std::snprintf(buf, sizeof(buf), "%s/curved_%05d_after.ppm",
                                      dump_curved_dir, dump_curved_index);
                        write_ppm(buf, crops[i]);
                        ++dump_curved_index;
                    }
                    continue;
                }
            }
            cv::Mat crop = crop_box(bgr, boxes[i].pts, &crop_to_image[i], opts.crop_margin);
            if (crop.rows < 2 || crop.cols < 2) continue;
            crops[i] = crop;
            valid[i] = 1;
            jobs.push_back(i);
        }
        auto t6 = Clock::now();
        res.stages.crop_ms = elapsed_ms(t5, t6);
        auto run_new = [&]() -> std::string {
            const auto load_start = sched->load_ms();
            const bool debug_cls = std::getenv("QUESEL_OCR_DEBUG_CLS") != nullptr;
            auto reader_threads = [&](const std::string& dir) -> int {
                const bool cascade_pool = dir == opts.cascade_rec_dir ||
                                          dir == opts.cascade_rec2_dir;
                if (dir != opts.rec_dir && cascade_pool && opts.cascade_threads > 1)
                    return opts.cascade_threads;
                return 1;
            };
            std::mutex err_m;
            std::string chain_err;
            auto set_error = [&](const std::string& e) {
                std::lock_guard<std::mutex> lk(err_m);
                if (chain_err.empty()) chain_err = e;
            };

            struct LineGeom {
                std::array<double, 9> m{};
                double h = 0.0;
                int w = 0;
                // Non-empty when the reading came from a restacked row: the
                // character cells map spans back to the upright column.
                std::vector<CtcCell> cells;
            };
            struct CandState {
                int cls_idx = -1;
                std::string dir;
                RecOutcome oc;
                bool need_job = false;
            };
            struct VarState {
                cv::Mat crop;
                std::array<double, 9> geom{};
                double geom_h = 0.0;
                int geom_w = 0;
                RecOutcome oc;
            };
            struct LineState {
                std::mutex m;
                RecOutcome by_box;
                std::string reader_dir;
                bool routed = false;
                LineGeom geom;
                int crop_origin = 0;  // 0 = crops[i], 1 = alt_crops[i], 2+k = variants[k]
                bool pre_pass = true;
                std::vector<CandState> cands;
                int cand_pending = 0;
                bool cascade_selected = false;
                int cascade_skip = 0;
                bool cascade_has1 = false;
                bool cascade_has2 = false;
                bool cascade_ok1 = false;  // reader loaded (configured dirs only)
                bool cascade_ok2 = false;
                int cascade_pending = 0;
                RecOutcome cascade_out1;
                RecOutcome cascade_out2;
                bool cascade_used = false;
                bool readers_agree = false;  // first and second reading have the same letters
                bool tta_selected = false;
                int tta_skip = 0;
                bool tta_reread = false;
                bool orient_skipped = false;
                float p180 = 1.0f;
                std::vector<VarState> variants;
                int tta_pending = 0;
                // Final reading came from a --tall-restack / --invert-reread
                // re-read; uses --rescue-min-conf and skips the revive rule.
                bool rescued = false;
                // The reading before the rescue came from the Arabic reader, so
                // --rescue-min-conf-arabic (not --rescue-min-conf) applies.
                bool rescue_weak_scale = false;
            };

            std::vector<RecOutcome> base_by_box(boxes.size());
            std::vector<std::string> diag_cls(boxes.size()), diag_top2(boxes.size());
            std::vector<float> diag_p1(boxes.size(), -1.f), diag_p2(boxes.size(), -1.f);
            std::vector<char> cascade_used(boxes.size(), 0), tta_reread_all(boxes.size(), 0);
            std::vector<ScriptPrediction> preds(boxes.size());
            std::vector<ScriptPrediction> p3(has_cls_new ? boxes.size() : 0);
            std::vector<float> kana_whole(boxes.size(), 0.f);  // see whole_line_kana
            std::vector<std::string> classes;
            std::vector<int> new_map;
            int primary_classes = 0;
            int num_classes = 0;
            int kana_idx = -1;
            const bool shared_prep =
                has_cls_new && cls.img_h() == cls_new.img_h() &&
                cls.img_w() == cls_new.img_w();
            if (has_cls) {
                classes = cls.classes();
                primary_classes = static_cast<int>(classes.size());
                if (has_cls_new) {
                    const std::vector<std::string>& c3 = cls_new.classes();
                    new_map.assign(c3.size(), -1);
                    for (size_t k = 0; k < c3.size(); ++k) {
                        if (c3[k] == "han_kana") continue;
                        if (std::find(classes.begin(), classes.end(), c3[k]) != classes.end())
                            continue;
                        classes.push_back(c3[k]);
                        new_map[k] = static_cast<int>(classes.size()) - 1;
                    }
                }
                num_classes = static_cast<int>(classes.size());
                for (int c = 0; c < num_classes; ++c) {
                    if (classes[c] == "kana") {
                        kana_idx = c;
                        break;
                    }
                }
            }

            const auto rec_start = Clock::now();
            const auto cls_start = Clock::now();
            std::mutex cls_done_m;
            Clock::time_point cls_done_tp = cls_start;
            const bool orient_all_pre = has_orient && opts.tta_orient_all;
            // tta-orient-all was configured but the classifier is unusable:
            // every line would have been classified.
            if (opts.tta_orient_all && !opts.tta_orient_dir.empty() && !has_orient &&
                !jobs.empty())
                add_missing(opts.tta_orient_dir);
            // The second classifier runs on every line when --script-cls is
            // active; a missing one is recorded on every image with lines.
            if (has_cls && !opts.script_cls_new_dir.empty() && !has_cls_new &&
                !jobs.empty())
                add_missing(opts.script_cls_new_dir);
            const bool cls_had_any = (has_cls || orient_all_pre) && !jobs.empty();
            auto mark_cls_done = [&]() {
                std::lock_guard<std::mutex> lk(cls_done_m);
                const auto now = Clock::now();
                if (now > cls_done_tp) cls_done_tp = now;
            };
            auto submit_initial = [&](size_t i) {
                if (has_cls) {
                    sched->submit_task(
                            crops[i].cols,
                            [&, i](ncnn::UnlockedPoolAllocator& blob_alloc,
                                   ncnn::UnlockedPoolAllocator& ws_alloc,
                                   std::string* terr) {
                                const size_t idx = i;
                                std::string e;
                                if (shared_prep) {
                                    ncnn::Mat in;
                                    if (!cls.prepare(crops[idx], &in, &e)) {
                                        *terr = "script classifier: " + e;
                                        return false;
                                    }
                                    if (!cls.classify_prepared(in, &preds[idx], &blob_alloc,
                                                               &ws_alloc, &e)) {
                                        *terr = "script classifier: " + e;
                                        return false;
                                    }
                                    if (!cls_new.classify_prepared(in, &p3[idx], &blob_alloc,
                                                                   &ws_alloc, &e)) {
                                        *terr = "new-script classifier: " + e;
                                        return false;
                                    }
                                } else {
                                    ncnn::Mat in;
                                    if (!cls.prepare(crops[idx], &in, &e)) {
                                        *terr = "script classifier: " + e;
                                        return false;
                                    }
                                    if (!cls.classify_prepared(in, &preds[idx], &blob_alloc,
                                                               &ws_alloc, &e)) {
                                        *terr = "script classifier: " + e;
                                        return false;
                                    }
                                    if (has_cls_new) {
                                        ncnn::Mat in3;
                                        if (!cls_new.prepare(crops[idx], &in3, &e)) {
                                            *terr = "new-script classifier: " + e;
                                            return false;
                                        }
                                        if (!cls_new.classify_prepared(in3, &p3[idx],
                                                                       &blob_alloc, &ws_alloc,
                                                                       &e)) {
                                            *terr = "new-script classifier: " + e;
                                            return false;
                                        }
                                    }
                                }
                                if (!whole_line_kana(cls, crops[idx], preds[idx], &blob_alloc,
                                                     &ws_alloc, &kana_whole[idx], &e)) {
                                    *terr = "script classifier: " + e;
                                    return false;
                                }
                                if (num_classes > primary_classes &&
                                    static_cast<int>(preds[idx].probs.size()) ==
                                        primary_classes)
                                    preds[idx].probs.resize(num_classes, 0.f);
                                return true;
                            },
                            [&](const std::string& terr, bool ok) {
                                mark_cls_done();
                                if (!ok) set_error(terr);
                            });
                }
                std::string se;
                if (!sched->submit_reader(
                        opts.rec_dir, 1, crops[i],
                        [&, i](const RecOutcome& oc, const std::string& jerr, bool ok) {
                            if (!ok) {
                                set_error("recogniser: " + jerr);
                                return;
                            }
                            base_by_box[i] = oc;
                        },
                        &se)) {
                    set_error("recogniser: " + se);
                }
            };

            if (!orient_all_pre) {
                for (size_t i : jobs) {
                    submit_initial(i);
                    std::lock_guard<std::mutex> lk(err_m);
                    if (!chain_err.empty()) break;
                }
            } else {
                const auto orient_start = Clock::now();
                std::vector<float> orient_p(boxes.size(), 0.f);
                std::atomic<int> n180{0};
                std::mutex orient_done_m;
                Clock::time_point orient_done_tp = orient_start;
                for (size_t k = 0; k < jobs.size(); ++k) {
                    const size_t i = jobs[k];
                    sched->submit_task(
                        crops[i].cols,
                        [&, i](ncnn::UnlockedPoolAllocator& blob_alloc,
                               ncnn::UnlockedPoolAllocator& ws_alloc,
                               std::string* terr) {
                            ncnn::Mat in;
                            OrientPrediction p;
                            std::string e;
                            if (!orient.prepare(crops[i], &in, &e) ||
                                !orient.classify_prepared(in, &p, &blob_alloc, &ws_alloc,
                                                          &e)) {
                                *terr = e;
                                return false;
                            }
                            orient_p[i] = p.p180;
                            return true;
                        },
                        [&, i](const std::string& terr, bool ok) {
                            if (!ok) {
                                set_error("orientation classifier: " + terr);
                                return;
                            }
                            mark_cls_done();
                            if (static_cast<double>(orient_p[i]) >= opts.tta_orient_thresh) {
                                const int w = crops[i].cols;
                                const int h = crops[i].rows;
                                cv::Mat rotated;
                                cv::flip(crops[i], rotated, -1);
                                crops[i] = rotated;
                                const std::array<double, 9> v2c = {
                                    -1, 0, static_cast<double>(w), 0, -1,
                                    static_cast<double>(h), 0, 0, 1};
                                if (is_curved[i]) curved_geom[i] = mat_mul(curved_geom[i], v2c);
                                else crop_to_image[i] = mat_mul(crop_to_image[i], v2c);
                                if (alt_valid[i]) {
                                    const int aw = alt_crops[i].cols;
                                    const int ah = alt_crops[i].rows;
                                    cv::Mat arot;
                                    cv::flip(alt_crops[i], arot, -1);
                                    alt_crops[i] = arot;
                                    const std::array<double, 9> av2c = {
                                        -1, 0, static_cast<double>(aw), 0, -1,
                                        static_cast<double>(ah), 0, 0, 1};
                                    alt_to_image[i] = mat_mul(alt_to_image[i], av2c);
                                }
                                n180.fetch_add(1, std::memory_order_relaxed);
                            }
                            submit_initial(i);
                            std::lock_guard<std::mutex> lk(orient_done_m);
                            const auto now = Clock::now();
                            if (now > orient_done_tp) orient_done_tp = now;
                        });
                }
                sched->wait_idle();
                if (std::getenv("QUESEL_OCR_DEBUG_ORIENT")) {
                    std::fprintf(stderr, "orient-all lines=%zu rotated=%d ms=%.2f\n",
                                 jobs.size(), n180.load(),
                                 elapsed_ms(orient_start, orient_done_tp));
                }
                {
                    std::lock_guard<std::mutex> lk(err_m);
                    if (!chain_err.empty()) return chain_err;
                }
            }
            sched->wait_idle();
            {
                std::lock_guard<std::mutex> lk(err_m);
                if (!chain_err.empty()) return chain_err;
            }

            std::vector<std::unique_ptr<LineState>> ls(boxes.size());
            for (size_t i : jobs) {
                ls[i] = std::make_unique<LineState>();
                ls[i]->reader_dir = opts.rec_dir;
                ls[i]->geom = {is_curved[i] ? curved_geom[i] : crop_to_image[i],
                               static_cast<double>(crops[i].rows), crops[i].cols};
            }

            bool new_script_page = false;
            int new_page_class = -1;  // the new script of a good part of the page's lines
            // Icons look like Burmese, Korean or kana letters to the classifier: with --line-route a crop
            // that is about as high as wide says nothing about the script on a page with more lines.
            auto icon_like = [&](size_t i) {
                return opts.line_route > 0.0 && jobs.size() > 3 && 2 * crops[i].cols < 3 * crops[i].rows;
            };
            bool japanese_page = false;
            int kana_conf_count = 0;
            int nonbase_conf = 0;
            bool base_unreadable = false;
            bool base_page = true;
            std::vector<ScriptPrediction> final_preds(boxes.size());
            double post_ms = 0.0;
            if (has_cls) {
                const auto post0 = Clock::now();
                // With --line-route a few foreign lines are read one by one: icons and single
                // lines do not decide how the whole page is read.
                // New scripts: page-level evidence over the new-script classifier.
                if (has_cls_new) {
                    // --new-script-base-veto: a line the base reader reads confidently is
                    // not new-script evidence and keeps its old class.
                    auto base_vetoes = [&](size_t i) {
                        if (opts.new_script_base_veto <= 0.0) return false;
                        const RecOutcome& b = base_by_box[i];
                        return b.ok && !text_is_blank(b.text) &&
                               static_cast<double>(b.confidence) >= opts.new_script_base_veto;
                    };
                    std::map<int, int> n_conf;
                    std::vector<std::pair<size_t, ScriptPrediction>> moved;
                    int n_new = 0;
                    for (size_t i : jobs) {
                        const int t = p3[i].top1;
                        if (base_vetoes(i)) continue;
                        if (icon_like(i)) continue;
                        if (t >= 0 && t < static_cast<int>(new_map.size()) && new_map[t] >= 0 &&
                            static_cast<double>(p3[i].p1) >=
                                std::max(opts.cls_new_thresh, opts.cls_new_page_thresh))
                            ++n_conf[new_map[t]];
                    }
                    if (debug_cls) {
                        for (const auto& kv : n_conf) {
                            if (kv.first < 0 || kv.first >= num_classes) continue;
                            std::fprintf(stderr,
                                         "cls new-script class=%s n=%d lines=%zu enough=%d\n",
                                         classes[kv.first].c_str(), kv.second, jobs.size(),
                                         page_evidence_sufficient(
                                             kv.second, static_cast<int>(jobs.size()), 2,
                                             opts.cls_new_page_share) ? 1 : 0);
                        }
                    }
                    for (size_t i : jobs) {
                        const int t = p3[i].top1;
                        if (t < 0 || t >= static_cast<int>(new_map.size()) || new_map[t] < 0)
                            continue;
                        if (!(static_cast<double>(p3[i].p1) >= opts.cls_new_thresh)) continue;
                        if (base_vetoes(i)) continue;
                        const int c = new_map[t];
                        const int n = n_conf[c];
                        if (!page_evidence_sufficient(n, static_cast<int>(jobs.size()), 2,
                                                      opts.cls_new_page_share))
                            continue;
                        moved.push_back({i, preds[i]});
                        ScriptPrediction q = preds[i];
                        q.probs.assign(num_classes, 0.f);
                        q.probs[c] = p3[i].p1;
                        q.top2 = preds[i].top1;
                        q.p2 = preds[i].p1 * (1.f - p3[i].p1);
                        if (q.top2 >= 0 && q.top2 < num_classes) q.probs[q.top2] = q.p2;
                        q.top1 = c;
                        q.p1 = p3[i].p1;
                        preds[i] = std::move(q);
                        ++n_new;
                    }
                    // A few such lines on a page the base reader reads well are left to --line-route.
                    new_script_page = n_new > 0 && (opts.line_route <= 0.0 || 5 * n_new >= static_cast<int>(jobs.size()));
                    if (new_script_page && opts.line_route > 0.0)
                        for (const auto& kv : n_conf)
                            if (kv.second >= 3 && 4 * kv.second >= static_cast<int>(jobs.size()) &&
                                (new_page_class < 0 || kv.second > n_conf[new_page_class]))
                                new_page_class = kv.first;
                    // Joined handwriting looks like Sinhala: the script's own reader has to be sure of its
                    // letters on the clearest lines, else every line keeps its old class.
                    if (new_page_class >= 0) {
                        const std::string pdir = reader_dir_for(classes[static_cast<size_t>(new_page_class)]);
                        const std::vector<cv::Mat> pc = prior_probe_crops(jobs, crops, preds, new_page_class);
                        std::vector<RecOutcome> pout(pc.size());
                        std::atomic<bool> pfail{pdir == opts.rec_dir || !ensure_opt(pdir)};
                        for (size_t k = 0; k < pc.size() && !pfail; ++k) {
                            std::string pe;
                            if (!sched->submit_reader(
                                    pdir, reader_threads(pdir), pc[k],
                                    [&, k](const RecOutcome& oc, const std::string&, bool ok) {
                                        if (ok) pout[k] = oc;
                                        else pfail = true;
                                    },
                                    &pe))
                                pfail = true;
                        }
                        sched->wait_idle();
                        double conf = 0.0;
                        for (const RecOutcome& o : pout) conf += o.ok ? static_cast<double>(o.confidence) : 0.0;
                        // Display fonts of the script read badly too; the classifier is surer of them than
                        // of handwriting.
                        double sure = 0.0;
                        for (const auto& m : moved) sure += static_cast<double>(preds[m.first].p1);
                        const double need =
                            2 * moved.size() >= jobs.size() && sure >= 0.9 * static_cast<double>(moved.size()) ? 0.2 : 0.5;
                        if (std::getenv("QUESEL_OCR_DEBUG_CLS")) {
                            std::fprintf(stderr, "cls new page %s: probes %zu mean conf %.3f, lines",
                                         classes[static_cast<size_t>(new_page_class)].c_str(), pout.size(),
                                         conf / std::max<double>(1.0, static_cast<double>(pout.size())));
                            for (const auto& m : moved) std::fprintf(stderr, " %.2f", static_cast<double>(preds[m.first].p1));
                            std::fprintf(stderr, " of %zu\n", jobs.size());
                        }
                        if (!pfail && !pc.empty() &&
                            (conf < need * static_cast<double>(pout.size()) ||
                             !prior_probe_confirms(pout, classes[static_cast<size_t>(new_page_class)]))) {
                            for (const auto& m : moved) preds[m.first] = m.second;
                            new_page_class = -1;
                            new_script_page = false;
                        }
                    }
                }
                // Page context smoothing.
                std::vector<double> page_mean(num_classes, 0.0);
                int page_n = 0;
                for (size_t i : jobs) {
                    const ScriptPrediction& p = preds[i];
                    if (static_cast<int>(p.probs.size()) != num_classes) continue;
                    const bool long_line =
                        static_cast<long long>(crops[i].cols) >=
                        3LL * static_cast<long long>(crops[i].rows);
                    if (!long_line || p.p1 < 0.85f) continue;
                    for (int c = 0; c < num_classes; ++c) page_mean[c] += p.probs[c];
                    ++page_n;
                }
                if (page_n > 0) {
                    for (double& v : page_mean) v /= page_n;
                }
                auto is_lcg_idx = [&](int idx) {
                    return idx >= 0 && idx < num_classes &&
                           (classes[idx] == "latin" || classes[idx] == "cyrillic" ||
                            classes[idx] == "greek");
                };
                for (size_t i : jobs) {
                    ScriptPrediction q = preds[i];
                    const bool short_line =
                        static_cast<long long>(crops[i].cols) <
                        3LL * static_cast<long long>(crops[i].rows);
                    if (short_line && page_n > 0 && is_lcg_idx(q.top1) && q.p1 < 0.85f &&
                        static_cast<int>(q.probs.size()) == num_classes) {
                        for (int c = 0; c < num_classes; ++c) {
                            q.probs[c] = 0.7f * q.probs[c] +
                                         0.3f * static_cast<float>(page_mean[c]);
                        }
                        q.top1 = 0;
                        q.p1 = -1e30f;
                        q.top2 = -1;
                        q.p2 = -1e30f;
                        for (int c = 0; c < num_classes; ++c) {
                            const float pr = q.probs[c];
                            if (pr > q.p1) {
                                q.p2 = q.p1;
                                q.top2 = q.top1;
                                q.p1 = pr;
                                q.top1 = c;
                            } else if (pr > q.p2) {
                                q.p2 = pr;
                                q.top2 = c;
                            }
                        }
                    }
                    final_preds[i] = std::move(q);
                }
                // Japanese page detection.
                if (kana_idx >= 0) {
                    for (size_t i : jobs) {
                        if (kana_evidence(final_preds[i], kana_idx, kana_whole[i]) >=
                            opts.cls_kana_page_thresh)
                            ++kana_conf_count;
                    }
                    japanese_page = page_evidence_sufficient(
                        kana_conf_count, static_cast<int>(jobs.size()), 1,
                        opts.cls_kana_page_share);
                }
                for (size_t i : jobs) {
                    const ScriptPrediction& p = final_preds[i];
                    if (p.top1 >= 0 && p.top1 < num_classes) diag_cls[i] = classes[p.top1];
                    if (p.top2 >= 0 && p.top2 < num_classes) diag_top2[i] = classes[p.top2];
                    diag_p1[i] = p.p1;
                    diag_p2[i] = p.p2;
                }
                if (debug_cls) {
                    for (size_t i : jobs) {
                        const ScriptPrediction& raw = preds[i];
                        const ScriptPrediction& p = final_preds[i];
                        std::fprintf(
                            stderr,
                            "cls box=%zu crop=%dx%d raw=%s %.3f final=%s %.3f %s %.3f%s\n",
                            i, crops[i].cols, crops[i].rows,
                            raw.top1 >= 0 && raw.top1 < num_classes
                                ? classes[raw.top1].c_str() : "?",
                            static_cast<double>(raw.p1),
                            p.top1 >= 0 && p.top1 < num_classes
                                ? classes[p.top1].c_str() : "?",
                            static_cast<double>(p.p1),
                            p.top2 >= 0 && p.top2 < num_classes
                                ? classes[p.top2].c_str() : "?",
                            static_cast<double>(p.p2),
                            japanese_page ? " [japanese]" : "");
                    }
                }
                post_ms = elapsed_ms(post0, Clock::now());

            }
            // Base reading statistics (cjk share and median confidence).
            int cjk_chars_all = 0, total_chars_all = 0;
            std::vector<double> base_confs_all;
            if (has_cls) {
                for (size_t i : jobs) {
                    const RecOutcome& oc = base_by_box[i];
                    if (oc.ok && !text_is_blank(oc.text)) {
                        base_confs_all.push_back(oc.confidence);
                        count_cjk_chars(oc.text, &cjk_chars_all, &total_chars_all);
                    }
                }
            }
            const double med_conf =
                base_confs_all.empty() ? 0.0 : median(base_confs_all);
            const double cjk_frac =
                total_chars_all > 0
                    ? static_cast<double>(cjk_chars_all) / total_chars_all
                    : 0.0;
            if (has_cls) {
                // Kana confirmation of a Japanese page.
                if (japanese_page) {
                    auto kit = page_recs.find("kana");
                    if (kit != page_recs.end() && !kit->second.empty() &&
                        ensure_opt(kit->second)) {
                        std::vector<std::pair<float, size_t>> kl;
                        for (size_t i : jobs) {
                            const float k = kana_evidence(final_preds[i], kana_idx, kana_whole[i]);
                            if (k >= opts.cls_kana_page_thresh && (cjk_frac >= 0.1 || !icon_like(i)))
                                kl.push_back({k, i});
                        }
                        std::sort(kl.begin(), kl.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first > b.first;
                                  });
                        if (kl.size() > 3) kl.resize(3);
                        std::vector<cv::Mat> kcrops;
                        std::vector<size_t> kboxes;
                        for (const auto& e : kl) {
                            const cv::Mat& c = crops[e.second];
                            const int maxw = std::max(1, 10 * c.rows);
                            kcrops.push_back(c.cols > maxw ? c(cv::Rect(0, 0, maxw, c.rows))
                                                           : c);
                            kboxes.push_back(e.second);
                        }
                        std::vector<RecOutcome> kout(kcrops.size());
                        const std::string kdir = kit->second;
                        std::atomic<bool> kfail{false};
                        for (size_t ki = 0; ki < kcrops.size(); ++ki) {
                            std::string ke;
                            if (!sched->submit_reader(
                                    kdir, reader_threads(kdir), kcrops[ki],
                                    [&, ki](const RecOutcome& oc, const std::string& jerr,
                                            bool ok) {
                                        if (!ok) {
                                            if (kdir != opts.rec_dir) {
                                                // Optional reader: treat the
                                                // page as if kana were unmapped.
                                                mark_optional_missing(kdir);
                                                add_missing(kdir);
                                                kfail = true;
                                                return;
                                            }
                                            set_error("recogniser " + kdir + ": " + jerr);
                                            return;
                                        }
                                        kout[ki] = oc;
                                    },
                                    &ke)) {
                                if (kdir != opts.rec_dir) {
                                    mark_optional_missing(kdir);
                                    add_missing(kdir);
                                    kfail = true;
                                    break;
                                }
                                set_error("recogniser " + kdir + ": " + ke);
                                break;
                            }
                        }
                        sched->wait_idle();
                        {
                            std::lock_guard<std::mutex> lk(err_m);
                            if (!chain_err.empty()) return chain_err;
                        }
                        bool has_kana = false;
                        // One kana letter on a page without Chinese characters is a sign or an icon.
                        const int need = opts.line_route > 0.0 && jobs.size() > 3 && cjk_frac < 0.1 ? 2 : 1;
                        for (const RecOutcome& oc : kout) {
                            if (!oc.ok) continue;
                            int kana = 0;
                            for (size_t q = 0; q < oc.text.size();) {
                                const uint32_t cp = next_cp(oc.text, &q);
                                kana += cp >= 0x3041 && cp <= 0x30FF && cp != 0x30FB;
                            }
                            if (kana >= need) has_kana = true;
                        }
                        if (!kfail.load() && !has_kana) japanese_page = false;
                    }
                }
            }
            int prior_idx = -1;
            // --page-prior-strong: classes with less than half of the
            // dominant script's lines; a line of one of them also gets S's reader.
            bool prior_strong = false;
            std::vector<char> prior_rare(static_cast<size_t>(std::max(0, num_classes)), 0);
            if (has_cls) {
                // Page-level script prior (see --page-prior): confident long lines
                // dominated by a non-base script give that reader as an extra candidate.
                if (opts.page_prior) {
                    std::vector<int> cnt(num_classes, 0);
                    int total = 0;
                    for (size_t i : jobs) {
                        const cv::Mat& c = crops[i];
                        if (static_cast<long long>(c.cols) < 2LL * c.rows || c.cols < 64)
                            continue;
                        const ScriptPrediction& p = final_preds[i];
                        if (p.top1 < 0 || p.top1 >= num_classes) continue;
                        if (static_cast<double>(p.p1) < 0.8) continue;
                        ++total;
                        ++cnt[p.top1];
                    }
                    if (total > 0) {
                        int best = -1, bestn = 0;
                        for (int c = 0; c < num_classes; ++c) {
                            const std::string& cn = classes[c];
                            const bool base_readable =
                                cn == "latin" || cn == "han" || cn == "kana" ||
                                cn == "han_kana" || cn == "other_symbol";
                            if (base_readable) continue;
                            if (reader_dir_for(cn) == opts.rec_dir) continue;
                            if (cnt[c] > bestn) {
                                bestn = cnt[c];
                                best = c;
                            }
                        }
                        if (best >= 0 &&
                            static_cast<double>(bestn) >=
                                opts.page_prior_share * static_cast<double>(total)) {
                            bool base_reads_s = false;
                            const bool dbg_prior =
                                std::getenv("QUESEL_OCR_DEBUG_CLS") != nullptr;
                            for (size_t i : jobs) {
                                const ScriptPrediction& p = final_preds[i];
                                const cv::Mat& c = crops[i];
                                if (p.top1 != best ||
                                    static_cast<long long>(c.cols) < 2LL * c.rows ||
                                    static_cast<double>(p.p1) < 0.8)
                                    continue;
                                const RecOutcome& b = base_by_box[i];
                                const double bc =
                                    b.ok ? static_cast<double>(b.confidence) : 0.0;
                                if (dbg_prior) {
                                    std::fprintf(stderr,
                                                 "prior-ev box=%zu p1=%.3f baseok=%d "
                                                 "baseconf=%.3f blank=%d\n",
                                                 i, static_cast<double>(p.p1),
                                                 b.ok ? 1 : 0, bc,
                                                 text_is_blank(b.text) ? 1 : 0);
                                }
                                if (b.ok && !text_is_blank(b.text) && bc >= 0.80) {
                                    base_reads_s = true;
                                }
                            }
                            if (dbg_prior) {
                                std::fprintf(stderr,
                                             "prior script=%s share=%.2f base_reads_s=%d\n",
                                             classes[best].c_str(),
                                             static_cast<double>(bestn) /
                                                 static_cast<double>(total),
                                             base_reads_s ? 1 : 0);
                            }
                            // Enough such lines are S whatever the base reader made of them:
                            // it reads Cyrillic as Latin look-alikes with confidence > 0.9.
                            // The classifier takes outlined Latin letters for Thai or Cyrillic:
                            // the script's own reader has to agree.
                            bool strong = opts.page_prior_strong > 0 &&
                                          bestn >= opts.page_prior_strong;
                            bool prior = !base_reads_s || strong;
                            if (prior && opts.page_prior_strong > 0) {
                                const std::string pdir = reader_dir_for(classes[best]);
                                const std::vector<cv::Mat> pc =
                                    prior_probe_crops(jobs, crops, final_preds, best);
                                std::vector<RecOutcome> pout(pc.size());
                                std::atomic<bool> pfail{!ensure_opt(pdir)};
                                for (size_t k = 0; k < pc.size() && !pfail; ++k) {
                                    std::string pe;
                                    if (!sched->submit_reader(
                                            pdir, reader_threads(pdir), pc[k],
                                            [&, k](const RecOutcome& oc, const std::string&, bool ok) {
                                                if (ok) pout[k] = oc;
                                                else pfail = true;
                                            },
                                            &pe))
                                        pfail = true;
                                }
                                sched->wait_idle();
                                prior = !pfail && prior_probe_confirms(pout, classes[best]);
                                strong = strong && prior;
                            }
                            if (prior) prior_idx = best;
                            if (strong) {
                                prior_strong = true;
                                for (int c = 0; c < num_classes; ++c)
                                    prior_rare[static_cast<size_t>(c)] = 2 * cnt[c] < bestn;
                            }
                        }
                    }
                }
                if (prior_idx < 0) prior_idx = new_page_class;
                base_unreadable = new_script_page || prior_idx >= 0;
                if (opts.cls_fastpath_thresh > 0.f) {
                    for (size_t i : jobs) {
                        const ScriptPrediction& p = final_preds[i];
                        if (p.top1 < 0 || p.top1 >= num_classes || icon_like(i)) continue;
                        const std::string& cn = classes[p.top1];
                        const bool base_readable =
                            cn == "latin" || cn == "han" || cn == "kana" ||
                            cn == "han_kana" || cn == "other_symbol";
                        const bool old_class =
                            cn == "hangul" || cn == "cyrillic" || cn == "arabic" ||
                            cn == "greek" || cn == "thai" || cn == "devanagari";
                        const double th = old_class ? opts.cls_fastpath_old
                                                    : static_cast<double>(opts.cls_fastpath_thresh);
                        if (!base_readable && th > 0.0 &&
                            static_cast<double>(p.p1) >= th)
                            ++nonbase_conf;
                    }
                    if (page_evidence_sufficient(nonbase_conf,
                                                 static_cast<int>(jobs.size()), 1,
                                                 opts.line_route > 0.0 ? std::max(0.2, opts.cls_fastpath_share)
                                                                       : opts.cls_fastpath_share))
                        base_unreadable = true;
                }
                base_page = !japanese_page && !base_unreadable &&
                            (jobs.empty() ||
                             (cjk_frac >= 0.25 && med_conf >= 0.70) ||
                             (cjk_frac < 0.25 && med_conf >= 0.90));
                if (debug_cls) {
                    std::fprintf(stderr,
                                 "cls page base=%d japanese=%d base_unreadable=%d "
                                 "new_script=%d kana_conf=%d nonbase_conf=%d cjk_frac=%.3f "
                                 "med_conf=%.3f lines=%zu prior=%s\n",
                                 base_page ? 1 : 0, japanese_page ? 1 : 0,
                                 base_unreadable ? 1 : 0, new_script_page ? 1 : 0,
                                 kana_conf_count, nonbase_conf, cjk_frac, med_conf,
                                 jobs.size(),
                                 prior_idx >= 0 ? classes[prior_idx].c_str() : "-");
                }
            }
            double cls_wall = 0.0;
            if (cls_had_any) {
                Clock::time_point done_tp = cls_done_tp;
                if (done_tp < cls_start) done_tp = cls_start;
                cls_wall = elapsed_ms(cls_start, done_tp);
            }
            res.stages.cls_ms = cls_wall + post_ms;

            // A line that the base reader reads as known Latin words is Latin, whatever the
            // classifier makes of its letter shapes ("Scottish Pub" in blackletter as Lao).
            if (has_cls && (opts.script_check > 0.0 || opts.line_route > 0.0) && word_table.loaded()) {
                const auto lat = std::find(classes.begin(), classes.end(), "latin");
                for (size_t i : jobs) {
                    ScriptPrediction& p = final_preds[i];
                    if (lat == classes.end() || p.top1 < 0 || p.top1 >= num_classes) continue;
                    const std::string& cn = classes[static_cast<size_t>(p.top1)];
                    // Cyrillic and Greek look-alikes are left to --script-check.
                    if (cn == "latin" || cn == "han" || cn == "kana" || cn == "han_kana" || cn == "other_symbol" ||
                        cn == "cyrillic" || cn == "greek")
                        continue;
                    const RecOutcome& b = base_by_box[i];
                    if (!b.ok || b.confidence < 0.7f || dominant_script(b.text) != "latin") continue;
                    const WordEvidence e = word_evidence(word_table, b.text);
                    // Look-alike letters of Armenian or Gujarati make short "words" too.
                    const bool all_words = p.p1 < 0.9f && e.known >= 0.8 && e.longest >= 5;
                    const bool some_words =
                        p.p1 < 0.7f && p.top1 != prior_idx && b.confidence >= 0.8f && e.known >= 0.3 && e.longest >= 3;
                    if (!all_words && !some_words) continue;
                    p.top2 = p.top1;
                    p.p2 = 0.f;
                    p.top1 = static_cast<int>(lat - classes.begin());
                    p.p1 = 1.f;
                }
            }

            // --ar-crop-pad-y/x: give the Arabic/Sorani readers a larger crop.
            // The route is known from the script classifier before the per-line
            // candidates run, so no line is read twice for this: replace the
            // crop (and its crop->image geometry) of lines whose top-1 class is
            // Arabic.  The base reading of those lines stays on the original
            // crop; every per-script re-read uses the padded one.
            if ((opts.ar_crop_pad_y > 0.0 || opts.ar_crop_pad_x > 0.0) && has_cls &&
                !base_page) {
                const std::string& ar_dir = raw_reader_dir_for("arabic");
                if (!ar_dir.empty() && ar_dir != opts.rec_dir && !optional_missing(ar_dir)) {
                    std::vector<std::array<cv::Point2f, 4>> quads(boxes.size());
                    for (size_t k = 0; k < boxes.size(); ++k) quads[k] = boxes[k].pts;
                    for (size_t i : jobs) {
                        if (is_curved[i]) continue;
                        const ScriptPrediction& p = final_preds[i];
                        if (p.top1 < 0 || p.top1 >= num_classes) continue;
                        if (classes[static_cast<size_t>(p.top1)] != "arabic") continue;
                        const std::array<cv::Point2f, 4> pad =
                            ar_pad_quad(boxes[i].pts, quads, i, opts.ar_crop_pad_y,
                                        opts.ar_crop_pad_x, bgr.cols, bgr.rows);
                        cv::Mat pc = crop_box(bgr, pad, &crop_to_image[i], 0.0);
                        if (pc.rows < 2 || pc.cols < 2) continue;
                        crops[i] = pc;
                        ls[i]->geom = {crop_to_image[i],
                                       static_cast<double>(pc.rows), pc.cols};
                    }
                }
            }

            // ---- per-line chains ------------------------------------------
            auto effective_class = [&](int idx) -> int {
                if (japanese_page && kana_idx >= 0 && idx >= 0 && idx < num_classes &&
                    (classes[idx] == "han" || classes[idx] == "kana")) {
                    return kana_idx;
                }
                return idx;
            };
            auto reader_dir_for_class = [&](int idx) -> const std::string& {
                if (idx >= 0 && idx < num_classes && classes[idx] == "other_symbol" &&
                    page_recs.find("other_symbol") ==
                        page_recs.end()) {
                    const std::string& cyr = reader_dir_for("cyrillic");
                    if (cyr != opts.rec_dir) return cyr;
                }
                return reader_dir_for(classes[static_cast<size_t>(idx)]);
            };
            // Configured directory of a class before the missing-reader fallback.
            auto raw_reader_dir_for_class = [&](int idx) -> const std::string& {
                if (idx >= 0 && idx < num_classes && classes[idx] == "other_symbol" &&
                    page_recs.find("other_symbol") ==
                        page_recs.end()) {
                    const std::string& cyr = raw_reader_dir_for("cyrillic");
                    if (cyr != opts.rec_dir) return cyr;
                }
                return raw_reader_dir_for(classes[static_cast<size_t>(idx)]);
            };
            std::map<std::string, std::string> dir_class;
            if (opts.route_by_text) {
                for (const auto& kv : page_recs) {
                    if (!kv.second.empty()) dir_class.emplace(kv.second, kv.first);
                }
            }
            std::string latin_dir, cjk_dir;
            if (!opts.cascade_rec_dir.empty() || !opts.cascade_rec2_dir.empty()) {
                auto routed_dir_of = [&](const char* script) -> std::string {
                    auto it = page_recs.find(script);
                    return it == page_recs.end() ? std::string() : it->second;
                };
                latin_dir = routed_dir_of("latin");
                cjk_dir = routed_dir_of("han_kana");
                if (cjk_dir.empty()) cjk_dir = routed_dir_of("han");
            }
            const bool tta_enabled = opts.tta_threshold() > 0.0 && !tta_kinds.empty();
            const bool orient_gate =
                has_orient && !opts.tta_orient_all &&
                std::find(tta_kinds.begin(), tta_kinds.end(), TtaKind::Rot180) !=
                    tta_kinds.end();

            auto script_index = [&](const char* name) {
                const auto it = std::find(classes.begin(), classes.end(), name);
                return it == classes.end() ? -1 : static_cast<int>(it - classes.begin());
            };
            std::function<void(size_t)> finish_routing;
            std::function<void(size_t)> start_route_by_text_stage;
            std::function<void(size_t)> start_script_check_stage;
            std::function<void(size_t)> start_latin_check_stage;
            std::function<void(size_t)> start_cascade_stage;
            std::function<void(size_t)> start_cascade_combine;
            std::function<void(size_t)> start_tta_stage;
            std::function<void(size_t, float)> start_tta_variants;
            std::function<void(size_t)> start_tta_combine;
            std::function<void(size_t)> start_dual_stage;

            const bool script_checks = opts.script_check > 0.0;
            finish_routing = [&](size_t i) {
                LineState& st = *ls[i];
                {
                    std::lock_guard<std::mutex> g(st.m);
                    const auto& cands = st.cands;
                    if (!cands.empty()) {
                        if (cands.size() == 1) {
                            st.by_box = cands[0].oc;
                            st.reader_dir =
                                cands[0].cls_idx >= 0
                                    ? reader_dir_for(classes[static_cast<size_t>(
                                          cands[0].cls_idx)])
                                    : opts.rec_dir;
                            st.routed = st.reader_dir != opts.rec_dir;
                            // Joined handwriting taken for a foreign script: its reader finds nothing sure
                            // where the base reader does.
                            const RecOutcome& base = base_by_box[i];
                            // A blank reading loses to a sure one ("3" on a page in Arabic).
                            const bool blank = (!st.by_box.ok || text_is_blank(st.by_box.text)) && base.confidence >= 0.8f;
                            if (script_checks && st.routed && base.ok && !text_is_blank(base.text) &&
                                (blank ||
                                 (cands[0].cls_idx != prior_idx && final_preds[i].p1 < 0.95f && st.by_box.confidence < 0.7f &&
                                  base.confidence >= st.by_box.confidence + 0.1f &&
                                  !dominant_script(base.text).empty()))) {
                                st.by_box = base;
                                st.reader_dir = opts.rec_dir;
                                st.routed = false;
                            }
                            if (std::getenv("QUESEL_OCR_DEBUG_CHECK"))
                                std::fprintf(stderr, "cand box=%zu only %s '%s' %.3f\n", i, st.reader_dir.c_str(),
                                             st.by_box.text.c_str(), static_cast<double>(st.by_box.confidence));
                        } else {
                            int best = 0;
                            double best_score = -1.0;
                            auto lost = [&](const RecOutcome& oc) {
                                if (loses_letters(oc.text, base_by_box[i].text)) return true;
                                return std::any_of(cands.begin(), cands.end(), [&](const CandState& c) {
                                    return c.oc.ok && c.oc.confidence >= 0.5f && loses_letters(oc.text, c.oc.text);
                                });
                            };
                            for (size_t k = 0; k < cands.size(); ++k) {
                                const RecOutcome& oc = cands[k].oc;
                                if (!oc.ok || text_is_blank(oc.text)) {
                                    if (best_score < 0.0 && k == 0) {
                                        best = static_cast<int>(k);
                                        best_score = 0.0;
                                    }
                                    continue;
                                }
                                const std::string& cname =
                                    classes[static_cast<size_t>(cands[k].cls_idx)];
                                const double share = script_share(oc.text, cname);
                                double score = static_cast<double>(oc.confidence) * (0.05 + 0.95 * share);
                                if (script_checks && lost(oc)) score *= 0.5;
                                if (std::getenv("QUESEL_OCR_DEBUG_CHECK"))
                                    std::fprintf(stderr, "cand box=%zu %s '%s' %.3f score %.3f\n", i, cname.c_str(),
                                                 oc.text.c_str(), static_cast<double>(oc.confidence), score);
                                if (score > best_score) {
                                    best_score = score;
                                    best = static_cast<int>(k);
                                }
                            }
                            st.by_box = cands[static_cast<size_t>(best)].oc;
                            st.reader_dir =
                                cands[static_cast<size_t>(best)].cls_idx >= 0
                                    ? reader_dir_for(classes[static_cast<size_t>(
                                          cands[static_cast<size_t>(best)].cls_idx)])
                                    : opts.rec_dir;
                            st.routed = st.reader_dir != opts.rec_dir;
                        }
                        // The reader gave blanks for letters that the base reader saw.
                        if (script_checks && st.reader_dir != opts.rec_dir && base_by_box[i].ok &&
                            st.reader_dir == reader_dir_for("latin") &&
                            loses_letters(st.by_box.text, base_by_box[i].text)) {
                            st.by_box = base_by_box[i];
                            st.reader_dir = opts.rec_dir;
                            st.routed = false;
                        }
                    }
                }
                start_route_by_text_stage(i);
            };

            start_route_by_text_stage = [&](size_t i) {
                if (!opts.route_by_text) {
                    start_script_check_stage(i);
                    return;
                }
                std::string target;
                float at_least = 0.0f;
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    if (st.reader_dir != opts.rec_dir && st.by_box.ok &&
                        !text_is_blank(st.by_box.text)) {
                        auto dc = dir_class.find(st.reader_dir);
                        if (dc != dir_class.end()) {
                            auto same_script = [](const std::string& cls, const char* cs) {
                                if (cls == cs) return true;
                                return std::strcmp(cs, "han_kana") == 0 &&
                                       (cls == "han" || cls == "kana");
                            };
                            bool own = false;
                            for (size_t p = 0; p < st.by_box.text.size();) {
                                const char* cs = cp_script(next_cp(st.by_box.text, &p));
                                if (same_script(dc->second, cs)) {
                                    own = true;
                                    break;
                                }
                            }
                            // Latin handwriting taken for Cyrillic: a stray look-alike letter ("ewenЍt") does
                            // not make the line Cyrillic. The Latin reader has to be as sure.
                            if (own && script_checks && (dc->second == "cyrillic" || dc->second == "greek") &&
                                st.by_box.confidence < 0.9f && dominant_script(st.by_box.text) == "latin") {
                                own = false;
                                at_least = st.by_box.confidence;
                            }
                            if (!own) {
                                const std::string cls = dominant_script(st.by_box.text);
                                if (!cls.empty()) {
                                    auto it = page_recs.find(cls);
                                    if (cls == "han_kana") {
                                        for (const char* alt : {"han_kana", "kana", "han"}) {
                                            it = page_recs.find(alt);
                                            if (it != page_recs.end() &&
                                                !it->second.empty())
                                                break;
                                        }
                                    }
                                    if (it != page_recs.end() &&
                                        !it->second.empty() && it->second != st.reader_dir)
                                        target = it->second;
                                }
                            }
                        }
                    }
                }
                // Joined Latin handwriting gets an odd class (han, kana) and stays with the base reader; the
                // Latin reader is better at it.
                if (target.empty() && script_checks && has_cls && !base_page) {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    const LineState& st = *ls[i];
                    const std::string dir = reader_dir_for("latin");
                    const int t1 = final_preds[i].top1;
                    if (st.reader_dir == opts.rec_dir && dir != opts.rec_dir && st.by_box.ok &&
                        st.by_box.confidence < 0.9f && t1 >= 0 && t1 < num_classes &&
                        classes[static_cast<size_t>(t1)] != "latin" && letter_count(st.by_box.text) >= 4 &&
                        dominant_script(st.by_box.text) == "latin") {
                        target = dir;
                        at_least = st.by_box.confidence;
                    }
                }
                // Missing optional reader: leave the current reading untouched.
                if (!target.empty() && !ensure_opt(target)) target.clear();
                if (target.empty()) {
                    start_script_check_stage(i);
                    return;
                }
                std::string e;
                if (!sched->submit_reader(
                        target, reader_threads(target), crops[i],
                        [&, i, target, at_least](const RecOutcome& oc, const std::string& jerr,
                                                 bool ok) {
                            if (!ok) {
                                set_error("recogniser " + target + ": " + jerr);
                                return;
                            }
                            {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                if (oc.ok && !text_is_blank(oc.text) && oc.confidence >= at_least) {
                                    ls[i]->by_box = oc;
                                    ls[i]->reader_dir = target;
                                }
                            }
                            start_script_check_stage(i);
                        },
                        &e)) {
                    set_error("recogniser " + target + ": " + e);
                    return;
                }
            };

            struct LatinFacts {
                std::vector<uint32_t> letters;
                std::string signs;       // digits and signs, without spaces
                int spaces = 0;
                bool other = false;      // a letter of another script
                int accents = 0;         // accented letters
                bool accent = false;
                bool odd_case = false;   // "iSTANBUL": a small letter before two capitals
                bool capitals = false;   // less than a quarter small letters
            };
            auto latin_facts = [&](const std::string& t) {
                LatinFacts f;
                int after_small = -1;  // capitals since the last small letter
                int small = 0;
                for (size_t p = 0; p < t.size();) {
                    const size_t from = p;
                    const uint32_t cp = next_cp(t, &p);
                    const char* cs = cp_script(cp);
                    small += cp >= 'a' && cp <= 'z';
                    if (cp >= 'a' && cp <= 'z')
                        after_small = 0;
                    else if (cp >= 'A' && cp <= 'Z' && after_small >= 0)
                        f.odd_case = f.odd_case || ++after_small == 2;
                    else
                        after_small = -1;
                    if (std::strcmp(cs, "latin") == 0) {
                        f.letters.push_back(cp);
                        f.accents += cp >= 0x80;
                        f.accent = f.accents > 0;
                    } else if (cs[0] != '\0') {
                        f.other = true;
                    } else if (cp == ' ') {
                        ++f.spaces;
                    } else {
                        f.signs.append(t, from, p - from);
                    }
                }
                f.capitals = 4 * small < static_cast<int>(f.letters.size());
                return f;
            };

            // --script-check: Cyrillic and Greek capitals against their Latin look-alikes.
            const int check_latin = script_index("latin");
            const int check_scripts[2] = {script_index("cyrillic"), script_index("greek")};
            // Whether the reading `alt` in script a beats `cur` in script c.
            auto check_prefers = [&](size_t i, const RecOutcome& alt, int a, const RecOutcome& cur, int c) {
                double sa = 0.0, sc = 0.0;
                if (!alt.ok || !word_line_score(word_table, alt.text, opts.word_space_oov, &sa)) return false;
                if (!cur.ok || !word_line_score(word_table, cur.text, opts.word_space_oov, &sc)) return true;
                const std::vector<float>& p = final_preds[i].probs;
                auto prob = [&](int k) { return std::max(0.02, static_cast<double>(p[static_cast<size_t>(k)])); };
                const double gain = sa - sc + opts.script_check_weight * std::log(prob(a) / prob(c)) +
                                    4.0 * (static_cast<double>(alt.confidence) - static_cast<double>(cur.confidence));
                if (std::getenv("QUESEL_OCR_DEBUG_CHECK"))
                    std::fprintf(stderr, "check box=%zu '%s' %.3f words %.1f p %.2f -> '%s' %.3f words %.1f p %.2f gain %.1f\n",
                                 i, cur.text.c_str(), static_cast<double>(cur.confidence), sc, prob(c), alt.text.c_str(),
                                 static_cast<double>(alt.confidence), sa, prob(a), gain);
                // "OPO" is a word in no script: a few letters alone do not make a line foreign to its page.
                const bool short_foreign = a != check_latin && a != prior_idx && letter_count(alt.text) < 5;
                if (gain > (short_foreign ? 4.0 : 0.0)) return true;
                // Several unknown words ("Випічка") cost a right reading more than one long wrong word.
                return a != check_latin && !short_foreign && alt.confidence >= 0.9f &&
                       alt.confidence >= cur.confidence + 0.1f && prob(a) > prob(c) &&
                       word_evidence(word_table, cur.text).known < 0.5;
            };
            // Mixed letters ("VIШІ") that one_script_words cannot repair: no real word.
            auto mixes_scripts = [&](const std::string& text) {
                const std::string t = one_script_words(word_table, text, true);
                bool latin = false, other = false;
                for (size_t p = 0; p < t.size();) {
                    const uint32_t cp = next_cp(t, &p);
                    const char* cs = cp_script(cp);
                    if (cp == ' ') latin = other = false;
                    latin |= std::strcmp(cs, "latin") == 0;
                    other |= std::strcmp(cs, "cyrillic") == 0 || std::strcmp(cs, "greek") == 0;
                    if (latin && other) return true;
                }
                return false;
            };
            // A line that looks Greek without a known word ("Απτεκα") may be Cyrillic: known words decide.
            auto start_cyrillic_try = [&](size_t i) {
                const std::string dir = check_scripts[0] >= 0 ? reader_dir_for("cyrillic") : opts.rec_dir;
                std::string e;
                if (dir == opts.rec_dir || !ensure_opt(dir) ||
                    !sched->submit_reader(
                        dir, reader_threads(dir), crops[i],
                        [&, i, dir](const RecOutcome& oc, const std::string&, bool ok) {
                            if (!ok) {
                                mark_optional_missing(dir);
                                add_missing(dir);
                            } else if (oc.ok && oc.confidence >= 0.5f && dominant_script(oc.text) == "cyrillic" &&
                                       word_evidence(word_table, oc.text).known >= 0.5) {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                ls[i]->by_box = oc;
                                ls[i]->reader_dir = dir;
                                ls[i]->routed = true;
                            }
                            start_cascade_stage(i);
                        },
                        &e))
                    start_cascade_stage(i);
            };
            start_script_check_stage = [&](size_t i) {
                std::string dir;
                int cls = -1, from = check_latin;
                if (opts.script_check > 0.0 && word_table.loaded() && check_latin >= 0 &&
                    static_cast<int>(final_preds[i].probs.size()) == num_classes) {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    const std::string script = st.by_box.ok ? dominant_script(st.by_box.text) : std::string();
                    for (int k : check_scripts) {
                        if (k < 0) continue;
                        const std::string& name = classes[static_cast<size_t>(k)];
                        const std::string d = reader_dir_for(name);
                        if (d == opts.rec_dir) continue;
                        const RecOutcome& base = base_by_box[i];
                        if (st.reader_dir == d) {
                            // Languages without words in the table (Kazakh, Mongolian) make every
                            // reading unknown: only real Latin words take a line back.
                            const double known = word_evidence(word_table, st.by_box.text).known;
                            if (script == name && dominant_script(base.text) == "latin" && known < 0.6 &&
                                word_evidence(word_table, base.text).known >= std::max(0.5, known + 0.2) &&
                                check_prefers(i, base, check_latin, st.by_box, k)) {
                                st.by_box = base;
                                st.reader_dir = opts.rec_dir;
                                st.routed = false;
                            }
                            cls = -1;
                            // The classifier mixes up Greek and Cyrillic display fonts ("Απτεκα" for
                            // "Аптека"): a Greek line without known words is read by the Cyrillic reader too.
                            // Joined Latin handwriting looks like Cyrillic: a weak reading without known words
                            // is compared with the Latin reader's.
                            const bool weak = st.by_box.confidence < 0.85f && known < 0.3;
                            const int other = k == check_scripts[1] ? check_scripts[0] : weak ? check_latin : -1;
                            if (st.reader_dir == d && (script == name || (weak && script == "latin")) && known < 0.5 &&
                                k != prior_idx && other >= 0 && letter_count(st.by_box.text) >= 3) {
                                const std::string od = reader_dir_for(classes[static_cast<size_t>(other)]);
                                if (od != opts.rec_dir && od != d) {
                                    cls = other;
                                    from = script == name ? k : check_latin;
                                    dir = od;
                                }
                            }
                            break;
                        }
                        const double p = static_cast<double>(final_preds[i].probs[static_cast<size_t>(k)]);
                        if ((st.reader_dir != opts.rec_dir && st.reader_dir != reader_dir_for("latin")) ||
                            script != "latin" || p < (k == prior_idx ? 0.3 : 1.0) * opts.script_check)
                            continue;
                        if (cls >= 0 && p <= static_cast<double>(final_preds[i].probs[static_cast<size_t>(cls)])) continue;
                        // One or two letters on a page in another script are icons ("О" for a round one).
                        if (k != prior_idx && letter_count(st.by_box.text) < 3) continue;
                        const WordEvidence e = word_evidence(word_table, st.by_box.text);
                        if (e.known >= 0.6 && e.longest >= 5) continue;
                        if (k != prior_idx) {
                            // Small letters show the script better than capitals do ("Home", "Note"), and a
                            // page with many lines is a screen: only clear cases there.
                            const LatinFacts f = latin_facts(st.by_box.text);
                            if (!f.capitals && e.known >= 0.6 && e.longest >= 3) continue;
                            if (opts.latin_check_lines > 0 && static_cast<int>(boxes.size()) > opts.latin_check_lines &&
                                (p < 0.3 || (!f.capitals && st.by_box.confidence >= 0.95f)))
                                continue;
                            if (st.by_box.confidence < 0.7f && icon_row(st.by_box.text)) continue;
                        }
                        cls = k;
                        dir = d;
                    }
                }
                if (cls < 0 || !ensure_opt(dir)) {
                    start_cascade_stage(i);
                    return;
                }
                if (std::getenv("QUESEL_OCR_DEBUG_CHECK"))
                    std::fprintf(stderr, "script box=%zu %dx%d %s p %.2f '%s' %.3f\n", i, crops[i].cols, crops[i].rows,
                                 classes[static_cast<size_t>(cls)].c_str(),
                                 static_cast<double>(final_preds[i].probs[static_cast<size_t>(cls)]),
                                 ls[i]->by_box.text.c_str(), static_cast<double>(ls[i]->by_box.confidence));
                std::string e;
                if (!sched->submit_reader(
                        dir, reader_threads(dir), crops[i],
                        [&, i, dir, cls, from](const RecOutcome& oc, const std::string&, bool ok) {
                            bool greek_guess = false;
                            if (!ok) {
                                mark_optional_missing(dir);
                                add_missing(dir);
                            } else {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                LineState& st = *ls[i];
                                const bool own = oc.ok && dominant_script(oc.text) == classes[static_cast<size_t>(cls)];
                                greek_guess = own && cls == check_scripts[1] && cls != prior_idx && from == check_latin &&
                                              letter_count(oc.text) >= 4 && word_evidence(word_table, oc.text).known < 0.5;
                                if (own && (cls == check_latin || !mixes_scripts(oc.text)) &&
                                    oc.confidence >= 0.5f && check_prefers(i, oc, cls, st.by_box, from) &&
                                    (cls == prior_idx || word_evidence(word_table, oc.text).known >= 0.5 ||
                                     ((from == check_latin || cls == check_latin) &&
                                      oc.confidence >= st.by_box.confidence) ||
                                     // "HE KAHTOBATb": every letter has a Latin twin, so the Latin reader is sure too.
                                     (from == check_latin && oc.confidence >= 0.9f &&
                                      final_preds[i].probs[static_cast<size_t>(cls)] >= 0.8f))) {
                                    st.by_box = oc;
                                    st.reader_dir = dir;
                                    st.routed = true;
                                }
                            }
                            if (greek_guess) start_cyrillic_try(i);
                            else start_cascade_stage(i);
                        },
                        &e)) {
                    mark_optional_missing(dir);
                    add_missing(dir);
                    start_cascade_stage(i);
                }
            };

            start_cascade_stage = [&](size_t i) {
                bool selected = false;
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    if (opts.cascade_revive_conf > 0.0) {
                        st.pre_pass = line_passes_filters(opts, st.by_box.text,
                                                          st.by_box.confidence, st.routed);
                    }
                    if (!opts.cascade_rec_dir.empty() ||
                        !opts.cascade_rec2_dir.empty()) {
                        bool skip = false;
                        if (st.routed) {
                            const bool latin_cjk =
                                (!latin_dir.empty() && st.reader_dir == latin_dir) ||
                                (!cjk_dir.empty() && st.reader_dir == cjk_dir);
                            if (!opts.cascade_routed || !latin_cjk) skip = true;
                        }
                        if (!skip && cascade_gate_selected(opts, st.by_box) && !sure_by_words(st.by_box)) {
                            const RereadSkip why =
                                reread_skip_reason(opts, crops[i], st.by_box, boxes[i].score);
                            if (why != RereadSkip::None) {
                                st.cascade_skip = static_cast<int>(why);
                                if (std::getenv("QUESEL_OCR_DEBUG_REREAD"))
                                    std::fprintf(
                                        stderr,
                                        "reread skip stage=cascade box=%zu crop=%dx%d "
                                        "det=%.3f conf=%.3f reason=%d text=%s\n",
                                        i, crops[i].cols, crops[i].rows,
                                        static_cast<double>(boxes[i].score),
                                        static_cast<double>(st.by_box.confidence),
                                        static_cast<int>(why), st.by_box.text.c_str());
                            } else {
                                selected = true;
                                st.cascade_selected = true;
                            }
                        }
                    }
                }
                if (!selected) {
                    start_latin_check_stage(i);
                    return;
                }
                // A cascade reader that cannot load is skipped (as if
                // --cascade-rec/--cascade-rec2 were not set); only lines that
                // would actually have been re-read record it.
                const bool has1 = !opts.cascade_rec_dir.empty() &&
                                  ensure_opt(opts.cascade_rec_dir);
                const bool has2 = !opts.cascade_rec2_dir.empty() &&
                                  ensure_opt(opts.cascade_rec2_dir);
                if (!has1 && !has2) {
                    {
                        std::lock_guard<std::mutex> g(ls[i]->m);
                        ls[i]->cascade_selected = false;
                    }
                    start_latin_check_stage(i);
                    return;
                }
                const bool same_dir =
                    has1 && has2 && opts.cascade_rec2_dir == opts.cascade_rec_dir;
                bool no_jobs = false;
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    st.cascade_has1 = has1;
                    st.cascade_has2 = has2;
                    st.cascade_ok1 = has1;
                    st.cascade_ok2 = has2;
                    st.cascade_out1 = RecOutcome{};
                    st.cascade_out2 = RecOutcome{};
                    st.cascade_pending = (has1 ? 1 : 0) + ((has2 && !same_dir) ? 1 : 0);
                    no_jobs = st.cascade_pending == 0;
                }
                if (no_jobs) {
                    start_latin_check_stage(i);
                    return;
                }
                auto submit_one = [&](const std::string& dir, bool is1) -> bool {
                    std::string e;
                    if (!sched->submit_reader(
                            dir, reader_threads(dir), crops[i],
                            [&, i, dir, is1](const RecOutcome& oc,
                                             const std::string& jerr, bool ok) {
                                if (!ok && dir != opts.rec_dir) {
                                    // Optional cascade reader failed at run
                                    // time: skip it for this line.
                                    mark_optional_missing(dir);
                                    add_missing(dir);
                                    bool last = false;
                                    {
                                        std::lock_guard<std::mutex> g(ls[i]->m);
                                        LineState& st = *ls[i];
                                        if (is1) {
                                            st.cascade_has1 = false;
                                            st.cascade_out1 = RecOutcome{};
                                        } else {
                                            st.cascade_has2 = false;
                                            st.cascade_out2 = RecOutcome{};
                                        }
                                        if (--st.cascade_pending == 0) last = true;
                                    }
                                    if (last) start_cascade_combine(i);
                                    return;
                                }
                                if (!ok) {
                                    set_error("recogniser " + dir + ": " + jerr);
                                    return;
                                }
                                bool last = false;
                                {
                                    std::lock_guard<std::mutex> g(ls[i]->m);
                                    LineState& st = *ls[i];
                                    if (is1) st.cascade_out1 = oc;
                                    else st.cascade_out2 = oc;
                                    if (--st.cascade_pending == 0) last = true;
                                }
                                if (last) start_cascade_combine(i);
                            },
                            &e)) {
                        if (dir != opts.rec_dir) {
                            mark_optional_missing(dir);
                            add_missing(dir);
                            bool last = false;
                            {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                LineState& st = *ls[i];
                                if (is1) {
                                    st.cascade_has1 = false;
                                    st.cascade_out1 = RecOutcome{};
                                } else {
                                    st.cascade_has2 = false;
                                    st.cascade_out2 = RecOutcome{};
                                }
                                if (--st.cascade_pending == 0) last = true;
                            }
                            if (last) start_cascade_combine(i);
                            return true;
                        }
                        set_error("recogniser " + dir + ": " + e);
                        return false;
                    }
                    return true;
                };
                bool ok = true;
                if (has1) ok = submit_one(opts.cascade_rec_dir, true);
                if (ok && has2 && !same_dir)
                    ok = submit_one(opts.cascade_rec2_dir, false);
                (void)ok;
            };

            start_cascade_combine = [&](size_t i) {
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    if (st.cascade_has2 &&
                        opts.cascade_rec2_dir == opts.cascade_rec_dir)
                        st.cascade_out2 = st.cascade_out1;
                    double top_conf = static_cast<double>(st.by_box.confidence);
                    if (st.cascade_has1) {
                        const RecOutcome& alt = st.cascade_out1;
                        st.readers_agree |= opts.revive_agree && word_table.loaded() && alt.ok && st.by_box.ok &&
                                            same_letters(word_table, alt.text, st.by_box.text);
                        const bool lost = loses_letters(alt.text, st.by_box.text);
                        if (!lost && (opts.cascade_always || alt.confidence > st.by_box.confidence)) {
                            st.by_box = alt;
                            st.reader_dir = opts.cascade_rec_dir;
                            st.routed = false;
                            st.cascade_used = true;
                            cascade_used[i] = 1;
                        }
                        if (!lost) top_conf = std::max(top_conf, static_cast<double>(alt.confidence));
                    }
                    if (st.cascade_has2) {
                        const RecOutcome& alt2 = st.cascade_out2;
                        if (static_cast<double>(alt2.confidence) > top_conf + opts.cascade2_margin &&
                            !loses_letters(alt2.text, st.by_box.text)) {
                            bool allow = true;
                            if (!opts.cascade2_revive) {
                                allow = line_passes_filters(opts, st.by_box.text,
                                                            st.by_box.confidence,
                                                            st.routed);
                            }
                            if (allow) {
                                st.by_box = alt2;
                                st.reader_dir = opts.cascade_rec2_dir;
                                st.routed = false;
                                st.cascade_used = true;
                                cascade_used[i] = 1;
                            }
                        }
                    }
                }
                start_latin_check_stage(i);
            };

            // --latin-check: the Latin reader knows accented capitals of display fonts, the base
            // reader does not ("ŁODZ" for "ŁÓDŹ").
            const std::string check_latin_dir =
                opts.latin_check_dir.empty() ? reader_dir_for("latin") : opts.latin_check_dir;
            auto latin_check_wanted = [&](const LineState& st, const cv::Mat& crop) {
                if (opts.latin_check <= 0.0 || !word_table.loaded() || check_latin_dir == opts.rec_dir ||
                    st.reader_dir == check_latin_dir || !st.by_box.ok ||
                    (st.reader_dir != opts.rec_dir && st.reader_dir != reader_dir_for("latin") &&
                     st.reader_dir != opts.cascade_rec_dir))
                    return false;
                const LatinFacts f = latin_facts(st.by_box.text);
                if (f.other) return false;
                const double conf = static_cast<double>(st.by_box.confidence);
                if (conf < opts.min_conf && icon_row(st.by_box.text)) return false;
                // One or two letters are mostly icons, but not in a large and wide box ("a6" for "ŻÓŁĆ").
                if (f.letters.size() < 3)
                    return conf < opts.min_conf && crop.rows >= 40 && 2 * crop.cols >= 3 * crop.rows;
                // A page with many lines is a screen or a document in an ordinary font: only unsure
                // lines there, and no scraps of icons.
                if (opts.latin_check_lines > 0 && static_cast<int>(boxes.size()) > opts.latin_check_lines)
                    return conf < opts.latin_check && conf >= 0.5 && f.letters.size() >= 4 &&
                           word_evidence(word_table, st.by_box.text).plausible < 0.6;
                if (conf < opts.latin_check) return true;
                if ((f.accent || f.odd_case) && conf < (f.capitals || f.odd_case ? opts.latin_check_accent : 0.95)) return true;
                // Capitals lose their accents ("GDANSK") without a drop in confidence.
                if (f.capitals && f.signs.empty() && conf < opts.latin_check_accent &&
                    !all_common_words(word_table, st.by_box.text))
                    return true;
                return conf < std::min(0.98, opts.latin_check_accent) &&
                       word_evidence(word_table, st.by_box.text).plausible < 0.6;
            };
            auto accent_next_to_digit = [](const std::string& t) {
                bool accent = false, digit = false;
                for (size_t p = 0; p < t.size();) {
                    const uint32_t cp = next_cp(t, &p);
                    if (cp == ' ') accent = digit = false;
                    accent |= cp >= 0xC0 && std::strcmp(cp_script(cp), "latin") == 0;
                    digit |= cp >= '0' && cp <= '9';
                    if (accent && digit) return true;
                }
                return false;
            };
            start_latin_check_stage = [&, accent_next_to_digit](size_t i) {
                bool wanted = false;
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    wanted = latin_check_wanted(*ls[i], crops[i]);
                }
                if (!wanted || !ensure_opt(check_latin_dir)) {
                    start_tta_stage(i);
                    return;
                }
                std::string e;
                if (!sched->submit_reader(
                        check_latin_dir, reader_threads(check_latin_dir), crops[i],
                        [&, i](const RecOutcome& oc, const std::string&, bool ok) {
                            if (!ok) {
                                mark_optional_missing(check_latin_dir);
                                add_missing(check_latin_dir);
                            } else if (oc.ok && !text_is_blank(oc.text) && oc.confidence >= 0.5f) {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                LineState& st = *ls[i];
                                const LatinFacts fc = latin_facts(st.by_box.text);
                                LatinFacts fa = latin_facts(oc.text);
                                RecOutcome plain;
                                const RecOutcome* use = &oc;
                                // This reader likes accents. The other readers know them on small letters,
                                // and one alone in a long line of capitals is noise ("THIŚ REQUISITION").
                                // Codes have no accents ("ÊAD7C").
                                if (fa.accent && !fc.accent &&
                                    (!fa.capitals || accent_next_to_digit(oc.text) || 12 * fa.accents < static_cast<int>(fa.letters.size()))) {
                                    plain = oc;
                                    plain.text = without_accents(word_table, oc.text);
                                    for (CtcCharSpan& c : plain.chars) c.text = without_accents(word_table, c.text);
                                    use = &plain;
                                    fa = latin_facts(plain.text);
                                }
                                const bool same = same_letters(word_table, oc.text, st.by_box.text);
                                const double dc = static_cast<double>(oc.confidence) -
                                                  static_cast<double>(st.by_box.confidence);
                                double sa = 0.0, sc = 0.0, gain = -1.0;
                                const bool signs = fa.signs != fc.signs && dc < 0.1;
                                if (fa.letters.size() < 3 || (signs && same)) {
                                    // icons, or a digit read as a letter
                                } else if (same) {
                                    if (fa.letters != fc.letters)
                                        gain = dc + (!fa.accent || !fa.capitals ? 0.0
                                                     : fc.accent || fc.odd_case ? 0.15
                                                                                : 0.05);
                                } else if (fa.capitals && dc > -0.05 && !signs &&
                                           adds_accented_letters(word_table, use->text, st.by_box.text)) {
                                    gain = dc + 0.05;  // "MIÊNG" for "MING"
                                } else if (!fc.capitals && fc.letters.size() >= 12 && dc <= 0.0) {
                                    // joined handwriting: a few more short words by chance
                                } else if (dc > -0.1 && oc.confidence >= 0.7f &&
                                           word_line_score(word_table, oc.text, opts.word_space_oov, &sa) &&
                                           word_line_score(word_table, st.by_box.text, opts.word_space_oov, &sc)) {
                                    gain = sa - sc + 12.0 * dc - (signs ? 5.0 : 1.0) -
                                           30.0 * std::max(0.0, static_cast<double>(st.by_box.confidence) - 0.8);
                                    // A reading that the filter would drop has nothing to lose.
                                    if (!signs && static_cast<double>(st.by_box.confidence) < opts.min_conf &&
                                        static_cast<double>(oc.confidence) >= std::max(0.8, opts.min_conf))
                                        gain = std::max(gain, dc);
                                }
                                if (std::getenv("QUESEL_OCR_DEBUG_CHECK"))
                                    std::fprintf(stderr, "latin box=%zu '%s' %.3f -> '%s' %.3f same %d words %.1f %.1f gain %.2f\n",
                                                 i, st.by_box.text.c_str(), static_cast<double>(st.by_box.confidence),
                                                 use->text.c_str(), static_cast<double>(oc.confidence), same ? 1 : 0, sc, sa,
                                                 gain);
                                st.readers_agree |= opts.revive_agree && same;
                                if (gain > 0.0) {
                                    st.by_box = *use;
                                    st.reader_dir = check_latin_dir;
                                    st.pre_pass = true;
                                }
                            }
                            start_tta_stage(i);
                        },
                        &e)) {
                    mark_optional_missing(check_latin_dir);
                    add_missing(check_latin_dir);
                    start_tta_stage(i);
                }
            };

            start_tta_stage = [&](size_t i) {
                if (!tta_enabled) {
                    start_dual_stage(i);
                    return;
                }
                bool selected = false;
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    // Not for Tesseract readings: it is about as sure of a line turned upside down.
                    if (!st.by_box.tesseract && reread_gate_signal(opts, st.by_box, opts.tta_gate) <
                        opts.tta_threshold()) {
                        const RereadSkip why =
                            reread_skip_reason(opts, crops[i], st.by_box, boxes[i].score);
                        if (why != RereadSkip::None) {
                            st.tta_skip = static_cast<int>(why);
                            if (std::getenv("QUESEL_OCR_DEBUG_REREAD"))
                                std::fprintf(
                                    stderr,
                                    "reread skip stage=tta box=%zu crop=%dx%d det=%.3f "
                                    "conf=%.3f reason=%d text=%s\n",
                                    i, crops[i].cols, crops[i].rows,
                                    static_cast<double>(boxes[i].score),
                                    static_cast<double>(st.by_box.confidence),
                                    static_cast<int>(why), st.by_box.text.c_str());
                        } else {
                            selected = true;
                            st.tta_selected = true;
                        }
                    }
                }
                if (!selected) {
                    start_dual_stage(i);
                    return;
                }
                // The image wanted the orientation classifier for this line
                // but it could not be loaded: TTA runs without the gate.
                if (!opts.tta_orient_dir.empty() && !has_orient &&
                    std::find(tta_kinds.begin(), tta_kinds.end(), TtaKind::Rot180) !=
                        tta_kinds.end())
                    add_missing(opts.tta_orient_dir);
                if (orient_gate) {
                    sched->submit_task(
                        crops[i].cols,
                        [&, i](ncnn::UnlockedPoolAllocator& blob_alloc,
                               ncnn::UnlockedPoolAllocator& ws_alloc,
                               std::string* terr) {
                            ncnn::Mat in;
                            OrientPrediction p;
                            std::string e;
                            if (!orient.prepare(crops[i], &in, &e) ||
                                !orient.classify_prepared(in, &p, &blob_alloc, &ws_alloc,
                                                          &e)) {
                                *terr = e;
                                return false;
                            }
                            std::lock_guard<std::mutex> g(ls[i]->m);
                            ls[i]->p180 = p.p180;
                            return true;
                        },
                        [&, i](const std::string& jerr, bool ok) {
                            if (!ok) {
                                set_error("orientation classifier: " + jerr);
                                return;
                            }
                            float p180 = 1.0f;
                            {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                p180 = ls[i]->p180;
                                if (static_cast<double>(p180) < opts.tta_orient_thresh)
                                    ls[i]->orient_skipped = true;
                            }
                            start_tta_variants(i, p180);
                        });
                } else {
                    start_tta_variants(i, 1.0f);
                }
            };

            start_tta_variants = [&](size_t i, float p180) {
                LineGeom base_geom{};
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    base_geom = ls[i]->geom;
                }
                std::vector<VarState> vars;
                for (TtaKind kind : tta_kinds) {
                    if (kind == TtaKind::Rot180 && orient_gate &&
                        static_cast<double>(p180) < opts.tta_orient_thresh)
                        continue;
                    cv::Mat vc;
                    std::array<double, 9> v2c{};
                    double gh = 0.0;
                    int gw = 0;
                    if (!make_tta_variant(crops[i], kind, &vc, &v2c, &gh, &gw)) continue;
                    if (vc.empty() || vc.rows < 2 || vc.cols < 2) continue;
                    VarState vs;
                    vs.crop = std::move(vc);
                    vs.geom = mat_mul(base_geom.m, v2c);
                    vs.geom_h = gh;
                    vs.geom_w = gw;
                    vars.push_back(std::move(vs));
                }
                if (vars.empty()) {
                    start_dual_stage(i);
                    return;
                }
                std::stable_sort(vars.begin(), vars.end(),
                                 [](const VarState& a, const VarState& b) {
                                     return a.crop.cols > b.crop.cols;
                                 });
                std::string dir;
                std::vector<cv::Mat> vcrops;
                vcrops.reserve(vars.size());
                for (const VarState& v : vars) vcrops.push_back(v.crop);
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    dir = st.reader_dir;
                    st.variants = std::move(vars);
                    st.tta_pending = static_cast<int>(st.variants.size());
                    st.tta_reread = true;
                }
                if (!ensure_opt(dir)) {
                    // The reader that produced the reading is gone (unusual):
                    // keep the reading, skip TTA.
                    {
                        std::lock_guard<std::mutex> g(ls[i]->m);
                        ls[i]->tta_reread = false;
                    }
                    start_dual_stage(i);
                    return;
                }
                for (size_t k = 0; k < vcrops.size(); ++k) {
                    std::string e;
                    if (!sched->submit_reader(
                            dir, reader_threads(dir), vcrops[k],
                            [&, i, k, dir](const RecOutcome& oc, const std::string& jerr,
                                           bool ok) {
                                if (!ok && dir != opts.rec_dir) {
                                    mark_optional_missing(dir);
                                    add_missing(dir);
                                    bool last = false;
                                    {
                                        std::lock_guard<std::mutex> g(ls[i]->m);
                                        LineState& st = *ls[i];
                                        if (--st.tta_pending == 0) last = true;
                                    }
                                    if (last) start_tta_combine(i);
                                    return;
                                }
                                if (!ok) {
                                    set_error("recogniser " + dir + ": " + jerr);
                                    return;
                                }
                                bool last = false;
                                {
                                    std::lock_guard<std::mutex> g(ls[i]->m);
                                    LineState& st = *ls[i];
                                    st.variants[k].oc = oc;
                                    if (--st.tta_pending == 0) last = true;
                                }
                                if (last) start_tta_combine(i);
                            },
                            &e)) {
                        if (dir != opts.rec_dir) {
                            mark_optional_missing(dir);
                            add_missing(dir);
                            bool last = false;
                            {
                                std::lock_guard<std::mutex> g(ls[i]->m);
                                LineState& st = *ls[i];
                                if (--st.tta_pending == 0) last = true;
                            }
                            if (last) start_tta_combine(i);
                            continue;
                        }
                        set_error("recogniser " + dir + ": " + e);
                        return;
                    }
                }
            };

            start_tta_combine = [&](size_t i) {
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    LineState& st = *ls[i];
                    const double before = static_cast<double>(st.by_box.confidence);
                    for (size_t k = 0; k < st.variants.size(); ++k) {
                        const VarState& v = st.variants[k];
                        const RecOutcome& alt = v.oc;
                        if (static_cast<double>(alt.confidence) >
                            static_cast<double>(st.by_box.confidence) + opts.tta_margin) {
                            st.by_box = alt;
                            st.geom = {v.geom, v.geom_h, v.geom_w};
                            st.crop_origin = 2 + static_cast<int>(k);
                            st.pre_pass |= turned_line(opts, alt, before);
                        }
                    }
                }
                start_dual_stage(i);
            };

            start_dual_stage = [&](size_t i) {
                bool do_dual = false;
                std::string dir;
                {
                    std::lock_guard<std::mutex> g(ls[i]->m);
                    if (opts.det_curved_dual && is_curved[i] && alt_valid[i]) {
                        do_dual = true;
                        dir = ls[i]->reader_dir;
                    }
                }
                if (!do_dual) return;
                std::string e;
                if (!sched->submit_reader(
                        dir, reader_threads(dir), alt_crops[i],
                        [&, i, dir](const RecOutcome& oc, const std::string& jerr,
                                    bool ok) {
                            if (!ok) {
                                set_error("recogniser " + dir + ": " + jerr);
                                return;
                            }
                            std::lock_guard<std::mutex> g(ls[i]->m);
                            LineState& st = *ls[i];
                            if (oc.confidence > st.by_box.confidence) {
                                st.by_box = oc;
                                st.geom = {alt_to_image[i],
                                           static_cast<double>(alt_crops[i].rows),
                                           alt_crops[i].cols};
                                st.crop_origin = 1;
                                is_curved[i] = 0;
                            }
                        },
                        &e)) {
                    set_error("recogniser " + dir + ": " + e);
                    return;
                }
            };

            bool setup_failed = false;
            if (!has_cls) {
                for (size_t i : jobs) {
                    ls[i]->by_box = base_by_box[i];
                    ls[i]->reader_dir = opts.rec_dir;
                    ls[i]->routed = false;
                    start_route_by_text_stage(i);
                    std::lock_guard<std::mutex> lk(err_m);
                    if (!chain_err.empty()) {
                        setup_failed = true;
                        break;
                    }
                }
            } else if (base_page) {
                auto digits_in_word = [](const std::string& t) {
                    int letters = 0, digits = 0;
                    for (size_t p = 0; p < t.size();) {
                        const uint32_t cp = next_cp(t, &p);
                        if (cp == ' ') letters = digits = 0;
                        digits += cp >= '0' && cp <= '9';
                        letters += std::strcmp(cp_script(cp), "latin") == 0;
                        if (letters >= 1 && digits >= 1 && letters + digits >= 4) return true;
                    }
                    return false;
                };
                // --line-route: a line of another script on a page of base-reader text (one Arabic
                // caption on a Latin poster) that the base reader could not read well.
                auto foreign_reader = [&](size_t i) -> std::string {
                    const ScriptPrediction& p = final_preds[i];
                    if (opts.line_route <= 0.0 || p.top1 < 0 || p.top1 >= num_classes || icon_like(i))
                        return std::string();
                    // Letters read as digits ("O5'13A" for "ОБ'ЇЗД") are a sign of a foreign script too.
                    const RecOutcome& r0 = base_by_box[i];
                    const bool odd = script_checks && r0.ok && r0.confidence < 0.85f && digits_in_word(r0.text);
                    if (static_cast<double>(p.p1) < (odd ? 0.8 : 1.0) * opts.line_route) return std::string();
                    const std::string& cn = classes[static_cast<size_t>(p.top1)];
                    const RecOutcome& b = base_by_box[i];
                    // The fast base reader has no kana ("鳥①湯" for "鳥の湯").
                    const bool kana_line = cn == "kana" && script_checks && p.p1 >= 0.9f && b.ok && b.confidence < 0.8f &&
                                           dominant_script(b.text) == "han_kana";
                    if (cn == "latin" || cn == "han" || (cn == "kana" && !kana_line) || cn == "han_kana" ||
                        cn == "other_symbol")
                        return std::string();
                    if (b.ok && !text_is_blank(b.text) && static_cast<double>(b.confidence) >= opts.line_route_keep)
                        return std::string();
                    const std::string dir = raw_reader_dir_for_class(p.top1);
                    return dir != opts.rec_dir && ensure_opt(dir) ? dir : std::string();
                };
                for (size_t i : jobs) {
                    ls[i]->by_box = base_by_box[i];
                    ls[i]->reader_dir = opts.rec_dir;
                    ls[i]->routed = false;
                    const std::string dir = foreign_reader(i);
                    std::string se;
                    const bool sent =
                        !dir.empty() &&
                        sched->submit_reader(
                            dir, reader_threads(dir), crops[i],
                            [&, i, dir](const RecOutcome& oc, const std::string&, bool ok) {
                                if (!ok) {
                                    mark_optional_missing(dir);
                                    add_missing(dir);
                                } else if (oc.ok && !text_is_blank(oc.text)) {
                                    std::lock_guard<std::mutex> g(ls[i]->m);
                                    const std::string& cn =
                                        classes[static_cast<size_t>(final_preds[i].top1)];
                                    if (script_share(oc.text, cn) >= 0.5 && !dominant_script(oc.text).empty() &&
                                        oc.confidence > ls[i]->by_box.confidence) {
                                        ls[i]->by_box = oc;
                                        ls[i]->reader_dir = dir;
                                        ls[i]->routed = true;
                                    }
                                }
                                start_route_by_text_stage(i);
                            },
                            &se);
                    if (!dir.empty() && !sent) {
                        mark_optional_missing(dir);
                        add_missing(dir);
                    }
                    if (!sent) start_route_by_text_stage(i);
                    std::lock_guard<std::mutex> lk(err_m);
                    if (!chain_err.empty()) {
                        setup_failed = true;
                        break;
                    }
                }
            } else {
                std::vector<char> page_has_class(static_cast<size_t>(num_classes), 0);
                for (size_t i : jobs) {
                    const ScriptPrediction& p = final_preds[i];
                    if (p.top1 >= 0 && p.top1 < num_classes &&
                        p.p1 >= opts.cls_top2_thresh)
                        page_has_class[static_cast<size_t>(effective_class(p.top1))] = 1;
                }
                for (size_t i : jobs) {
                    std::vector<CandState> base_cands;
                    std::vector<CandState> nonbase_cands;
                    auto add_candidate_i = [&](int raw_cls_idx) {
                        const int cls_idx = effective_class(raw_cls_idx);
                        const std::string& mapped = raw_reader_dir_for_class(cls_idx);
                        // A mapped reader that cannot load behaves as unmapped:
                        // the base reading is the only candidate.
                        if (mapped != opts.rec_dir && !ensure_opt(mapped)) {
                            CandState c;
                            c.cls_idx = cls_idx;
                            c.dir = opts.rec_dir;
                            c.oc = base_by_box[i];
                            c.need_job = false;
                            base_cands.push_back(std::move(c));
                            return;
                        }
                        const std::string& dir = reader_dir_for_class(cls_idx);
                        CandState c;
                        c.cls_idx = cls_idx;
                        c.dir = dir;
                        if (dir == opts.rec_dir) {
                            c.oc = base_by_box[i];
                            c.need_job = false;
                            base_cands.push_back(std::move(c));
                        } else {
                            c.need_job = true;
                            nonbase_cands.push_back(std::move(c));
                        }
                    };
                    const ScriptPrediction& p = final_preds[i];
                    bool route_kept = false;
                    if (opts.route_keep_conf > 0.0 || opts.route_keep_conf_other > 0.0) {
                        const int eff1 = effective_class(p.top1);
                        const std::string c1 =
                            (eff1 >= 0 && eff1 < num_classes) ? classes[eff1]
                                                              : std::string();
                        const RecOutcome& b = base_by_box[i];
                        const bool base_script =
                            c1 == "latin" || c1 == "han_kana" || c1 == "han";
                        const double th =
                            base_script ? opts.route_keep_conf : opts.route_keep_conf_other;
                        if (th > 0.0 && b.ok && !text_is_blank(b.text) &&
                            static_cast<double>(b.confidence) >= th) {
                            CandState c;
                            c.cls_idx = -1;
                            c.dir = opts.rec_dir;
                            c.oc = b;
                            c.need_job = false;
                            base_cands.push_back(std::move(c));
                            route_kept = true;
                        }
                    }
                    // --kana-top1-evidence: a weak kana top-1 on a page without kana
                    // evidence is read by its top-2 script's reader only.
                    const bool weak_kana =
                        !route_kept && opts.kana_top1_evidence && kana_idx >= 0 &&
                        !japanese_page && effective_class(p.top1) == kana_idx &&
                        p.p1 < opts.cls_top2_thresh &&
                        !page_has_class[static_cast<size_t>(kana_idx)] && p.top2 >= 0 &&
                        p.top2 < num_classes && effective_class(p.top2) != kana_idx;
                    if (weak_kana) {
                        add_candidate_i(p.top2);
                        if (script_checks && prior_idx >= 0 && prior_idx == new_page_class && prior_idx != p.top2)
                            add_candidate_i(prior_idx);
                    } else if (!route_kept) {
                        add_candidate_i(p.top1);
                        bool kana_candidate = effective_class(p.top1) == kana_idx;
                        if (p.p1 < opts.cls_top2_thresh && p.top2 >= 0 &&
                            p.top2 != p.top1) {
                            const int e1 = effective_class(p.top1);
                            const int e2 = effective_class(p.top2);
                            const std::string& dir1 = reader_dir_for_class(e1);
                            const std::string& dir2 = reader_dir_for_class(e2);
                            const bool evidence =
                                !opts.top2_page_evidence ||
                                (e2 >= 0 && e2 < num_classes &&
                                 page_has_class[static_cast<size_t>(e2)]);
                            if (dir2 != dir1 && evidence) add_candidate_i(p.top2);
                            if (e2 == kana_idx && evidence) kana_candidate = true;
                        }
                        const int t1 = p.top1;
                        const bool kana_readable =
                            t1 >= 0 && t1 < num_classes &&
                            (classes[static_cast<size_t>(t1)] == "han" ||
                             classes[static_cast<size_t>(t1)] == "other_symbol");
                        if (japanese_page && kana_idx >= 0 && !kana_candidate &&
                            (kana_readable ||
                             p.p1 < static_cast<float>(opts.kana_cand_below))) {
                            add_candidate_i(kana_idx);
                        }
                        // Page prior: uncertain lines, other_symbol lines and short
                        // Latin lines also get the dominant non-base script's reader.
                        if (prior_idx >= 0) {
                            const bool short_line =
                                static_cast<long long>(crops[i].cols) <
                                3LL * static_cast<long long>(crops[i].rows);
                            const bool uncertain =
                                static_cast<double>(p.p1) < opts.page_prior_below;
                            const bool other_symbol = classes[t1] == "other_symbol";
                            const bool short_latin =
                                classes[t1] == "latin" && short_line;
                            const bool stray = prior_strong && t1 != prior_idx && classes[t1] != "latin" &&
                                               prior_rare[static_cast<size_t>(t1)];
                            // Lines of the page's script taken for another one: no known word in them.
                            const bool not_words =
                                script_checks && t1 != prior_idx && prior_idx == new_page_class &&
                                letter_count(base_by_box[i].text) >= 5 && word_evidence(word_table, base_by_box[i].text).known < 0.3;
                            if (uncertain || other_symbol || short_latin || stray || not_words)
                                add_candidate_i(prior_idx);
                        }
                    }
                    std::stable_sort(nonbase_cands.begin(), nonbase_cands.end(),
                                     [](const CandState& a, const CandState& b) {
                                         return a.dir < b.dir;
                                     });
                    LineState& st = *ls[i];
                    int pending = 0;
                    {
                        std::lock_guard<std::mutex> g(st.m);
                        st.cands = std::move(base_cands);
                        for (auto& c : nonbase_cands) {
                            if (c.need_job) ++pending;
                            st.cands.push_back(std::move(c));
                        }
                        st.cand_pending = pending;
                    }
                    if (pending == 0) {
                        finish_routing(i);
                    } else {
                        for (size_t k = 0; k < st.cands.size(); ++k) {
                            CandState& c = st.cands[k];
                            if (!c.need_job) continue;
                            const std::string dir = c.dir;
                            std::string se;
                            if (!sched->submit_reader(
                                    dir, reader_threads(dir), crops[i],
                                    [&, i, k, dir](const RecOutcome& oc,
                                                   const std::string& jerr, bool ok) {
                                        if (!ok && dir != opts.rec_dir) {
                                            // Optional reader failed at run time
                                            // (e.g. Tesseract init): fall back to
                                            // the base reading for this line.
                                            mark_optional_missing(dir);
                                            add_missing(dir);
                                            bool last = false;
                                            {
                                                std::lock_guard<std::mutex> g(ls[i]->m);
                                                LineState& l = *ls[i];
                                                l.cands[k].oc = base_by_box[i];
                                                l.cands[k].cls_idx = -1;
                                                l.cands[k].dir = opts.rec_dir;
                                                l.cands[k].need_job = false;
                                                if (--l.cand_pending == 0) last = true;
                                            }
                                            if (last) finish_routing(i);
                                            return;
                                        }
                                        if (!ok) {
                                            set_error("recogniser " + dir + ": " + jerr);
                                            return;
                                        }
                                        bool last = false;
                                        {
                                            std::lock_guard<std::mutex> g(ls[i]->m);
                                            LineState& l = *ls[i];
                                            l.cands[k].oc = oc;
                                            if (--l.cand_pending == 0) last = true;
                                        }
                                        if (last) finish_routing(i);
                                    },
                                    &se)) {
                                if (dir != opts.rec_dir) {
                                    mark_optional_missing(dir);
                                    add_missing(dir);
                                    bool last = false;
                                    {
                                        std::lock_guard<std::mutex> g(st.m);
                                        st.cands[k].oc = base_by_box[i];
                                        st.cands[k].cls_idx = -1;
                                        st.cands[k].dir = opts.rec_dir;
                                        st.cands[k].need_job = false;
                                        if (--st.cand_pending == 0) last = true;
                                    }
                                    if (last) finish_routing(i);
                                    continue;
                                }
                                set_error("recogniser " + dir + ": " + se);
                                setup_failed = true;
                                break;
                            }
                        }
                    }
                    std::lock_guard<std::mutex> lk(err_m);
                    if (!chain_err.empty() || setup_failed) {
                        setup_failed = true;
                        break;
                    }
                }
            }
            sched->wait_idle();
            {
                std::lock_guard<std::mutex> lk(err_m);
                if (!chain_err.empty()) return chain_err;
            }
            (void)setup_failed;

            // Reads the crops the lines were read from again with another optional reader.
            // got[i] = 0 where that failed: the line keeps its reading.
            auto read_again = [&](const std::string& dir, const std::vector<size_t>& lines,
                                  std::vector<RecOutcome>* outs, std::vector<char>* got) {
                outs->assign(boxes.size(), RecOutcome());
                got->assign(boxes.size(), 0);
                for (size_t i : lines) {
                    const cv::Mat* cp = &crops[i];
                    {
                        std::lock_guard<std::mutex> g(ls[i]->m);
                        const int org = ls[i]->crop_origin;
                        if (org == 1) cp = &alt_crops[i];
                        else if (org >= 2 && static_cast<size_t>(org - 2) < ls[i]->variants.size())
                            cp = &ls[i]->variants[static_cast<size_t>(org - 2)].crop;
                    }
                    std::string e;
                    if (!sched->submit_reader(
                            dir, reader_threads(dir), *cp,
                            [&, i, outs, got](const RecOutcome& oc, const std::string&, bool ok) {
                                if (!ok) {
                                    mark_optional_missing(dir);
                                    add_missing(dir);
                                    return;
                                }
                                (*outs)[i] = oc;
                                (*got)[i] = 1;
                            },
                            &e)) {
                        mark_optional_missing(dir);
                        add_missing(dir);
                        break;
                    }
                }
                sched->wait_idle();
            };

            // --rec-ckb: on a Sorani Kurdish page (decided from the final
            // Arabic-reader readings), re-read every Arabic-reader line with the
            // Kurdish reader. Loaded lazily on the first triggered page.
            if (!opts.rec_ckb_dir.empty()) {
                std::string arabic_dir;
                auto ait = page_recs.find("arabic");
                if (ait != page_recs.end() && !ait->second.empty())
                    arabic_dir = ait->second;
                if (!arabic_dir.empty()) {
                    std::vector<size_t> arabic_lines;
                    int sorani_lines = 0;
                    double lex_llr = 0.0;
                    int lex_words = 0;
                    for (size_t i : jobs) {
                        LineState& st = *ls[i];
                        if (st.reader_dir != arabic_dir) continue;
                        arabic_lines.push_back(i);
                        if (has_sorani_letter(st.by_box.text)) ++sorani_lines;
                        if (!opts.ckb_route_lex_dir.empty())
                            ckb_route_llr(st.by_box.text, ar_lex, ckb_route_lex,
                                          static_cast<float>(opts.ckb_route_lex_oov),
                                          &lex_llr, &lex_words);
                    }
                    const int arabic_n = static_cast<int>(arabic_lines.size());
                    res.ckb_arabic_lines = arabic_n;
                    res.ckb_sorani_lines = sorani_lines;
                    res.ckb_lex_llr = lex_llr;
                    res.ckb_lex_words = lex_words;
                    std::vector<std::string> ar_texts;
                    for (size_t i : arabic_lines) ar_texts.push_back(ls[i]->by_box.text);
                    bool trigger =
                        !not_kurdish(ar_texts) &&
                        (ckb_page_is_kurdish(arabic_n, sorani_lines, opts.ckb_min_lines) ||
                         (arabic_n > 0 && lex_words > 0 && lex_llr > opts.ckb_route_lex_margin &&
                          lex_rule_applies(ar_texts, sorani_lines)));
                    // The Arabic reader's words on a Kurdish shop sign can be too far off for the word
                    // tables: on an unsure page the Kurdish reader tries the longest lines.
                    std::vector<float> ar_confs;
                    for (size_t i : arabic_lines) ar_confs.push_back(ls[i]->by_box.confidence);
                    if (!trigger && opts.script_check > 0.0 && arabic_n >= 2 && !not_kurdish(ar_texts) &&
                        unsure(ar_confs) && ensure_opt(opts.rec_ckb_dir)) {
                        std::vector<size_t> tried;
                        for (size_t k : longest_lines(ar_texts)) tried.push_back(arabic_lines[k]);
                        std::vector<RecOutcome> outs;
                        std::vector<char> got;
                        read_again(opts.rec_ckb_dir, tried, &outs, &got);
                        double gain = 0.0, mean = 0.0;
                        int letters = 0;
                        for (size_t i : tried) {
                            if (!got[i] || !outs[i].ok) continue;
                            mean += static_cast<double>(outs[i].confidence) / static_cast<double>(tried.size());
                            gain += static_cast<double>(outs[i].confidence) - static_cast<double>(ls[i]->by_box.confidence);
                            letters += has_sorani_letter(outs[i].text);
                            if (std::getenv("QUESEL_OCR_DEBUG_ROUTE"))
                                std::fprintf(stderr, "ckb try '%s' %.3f -> '%s' %.3f\n", ls[i]->by_box.text.c_str(),
                                             static_cast<double>(ls[i]->by_box.confidence), outs[i].text.c_str(),
                                             static_cast<double>(outs[i].confidence));
                        }
                        gain /= static_cast<double>(tried.size());
                        trigger = mean >= 0.75 && ((letters >= 2 && gain >= 0.03) || (letters >= 1 && gain >= 0.1));
                        // Urdu in Nastaliq is no better in either: the reader of those languages decides.
                        if (trigger && !opts.rec_arabic_ext_dir.empty() && ensure_opt(opts.rec_arabic_ext_dir)) {
                            read_again(opts.rec_arabic_ext_dir, tried, &outs, &got);
                            double ext = 0.0;
                            std::vector<std::string> texts;
                            for (size_t i : tried) {
                                if (!got[i] || !outs[i].ok) continue;
                                ext += static_cast<double>(outs[i].confidence) / static_cast<double>(tried.size());
                                texts.push_back(outs[i].text);
                            }
                            if (std::getenv("QUESEL_OCR_DEBUG_ROUTE")) std::fprintf(stderr, "ckb try mean %.3f ext %.3f\n", mean, ext);
                            trigger = ext + 0.03 < mean && !other_arabic_script_page(texts);
                        }
                    }
                    res.ckb_triggered = trigger ? 1 : 0;
                    // Missing --rec-ckb: the page is read as if it were not set.
                    if (trigger && !ensure_opt(opts.rec_ckb_dir)) {
                        // skip the Kurdish re-read
                    } else if (trigger) {
                        res.ckb_lines = arabic_n;
                        std::vector<RecOutcome> outs;
                        std::vector<char> got;
                        read_again(opts.rec_ckb_dir, arabic_lines, &outs, &got);
                        {
                            std::lock_guard<std::mutex> lk(err_m);
                            if (!chain_err.empty()) return chain_err;
                        }
                        for (size_t i : arabic_lines) {
                            if (!got[i]) continue;
                            if (!outs[i].ok || text_is_blank(outs[i].text)) continue;
                            std::lock_guard<std::mutex> g(ls[i]->m);
                            LineState& st = *ls[i];
                            st.by_box = outs[i];
                            st.reader_dir = opts.rec_ckb_dir;
                            st.routed = st.reader_dir != opts.rec_dir;
                        }
                    }
                    if (!opts.rec_arabic_ext_dir.empty() && arabic_n > 0) {
                        // --rec-arabic-ext: Persian, Urdu, Uyghur, Pashto or Sindhi page.
                        std::vector<float> confs;
                        std::vector<std::string> now_texts;
                        for (size_t i : arabic_lines) {
                            confs.push_back(ls[i]->by_box.confidence);
                            now_texts.push_back(ls[i]->by_box.text);
                        }
                        // A page taken for Kurdish without letters that only Kurdish has may be one of them.
                        const int page = trigger ? !sorani_letters_page(now_texts) : arabic_ext_page(ar_texts, confs);
                        if (std::getenv("QUESEL_OCR_DEBUG_ROUTE"))
                            std::fprintf(stderr, "arabic-ext page=%d kurdish=%d lines=%d\n", page, trigger, arabic_n);
                        if (page > 0 && ensure_opt(opts.rec_arabic_ext_dir)) {
                            std::vector<RecOutcome> outs;
                            std::vector<char> got;
                            bool use = page == 2;
                            if (!use) {
                                std::vector<size_t> tried;
                                for (size_t k : longest_lines(ar_texts)) tried.push_back(arabic_lines[k]);
                                read_again(opts.rec_arabic_ext_dir, tried, &outs, &got);
                                std::vector<std::pair<float, float>> c;
                                std::vector<std::string> texts;
                                for (size_t i : tried)
                                    if (got[i]) {
                                        c.emplace_back(ls[i]->by_box.confidence, outs[i].ok ? outs[i].confidence : 0.f);
                                        texts.push_back(outs[i].text);
                                    }
                                use = arabic_ext_wins(c, trigger, texts);
                            }
                            if (use) {
                                read_again(opts.rec_arabic_ext_dir, arabic_lines, &outs, &got);
                                for (size_t i : arabic_lines) {
                                    if (!got[i] || !outs[i].ok || text_is_blank(outs[i].text)) continue;
                                    std::lock_guard<std::mutex> g(ls[i]->m);
                                    LineState& st = *ls[i];
                                    if (outs[i].confidence < st.by_box.confidence - opts.arabic_ext_keep) continue;
                                    st.by_box = outs[i];
                                    st.reader_dir = opts.rec_arabic_ext_dir;
                                    st.routed = true;
                                }
                                res.ckb_triggered = 0;
                            }
                        }
                    }
                }
            }

            // --rec-arabic-numbers: the numbers of lines that kept the Arabic reader's text.
            if (!opts.rec_arabic_numbers_dir.empty()) {
                const auto ait = page_recs.find("arabic");
                std::vector<size_t> lines;
                for (size_t i : jobs)
                    if (ait != page_recs.end() && ls[i]->reader_dir == ait->second && ls[i]->by_box.ok &&
                        may_hold_number(ls[i]->by_box))
                        lines.push_back(i);
                if (!lines.empty()) {
                    std::vector<std::string> texts;
                    for (size_t i : jobs)
                        if (ls[i]->by_box.ok) texts.push_back(ls[i]->by_box.text);
                    if (stray_arabic_page(texts)) lines.clear();
                }
                if (!lines.empty() && ensure_opt(opts.rec_arabic_numbers_dir)) {
                    std::vector<RecOutcome> outs;
                    std::vector<char> got;
                    read_again(opts.rec_arabic_numbers_dir, lines, &outs, &got);
                    for (size_t i : lines) {
                        RecOutcome merged;
                        if (!got[i] || !outs[i].ok) continue;
                        std::lock_guard<std::mutex> g(ls[i]->m);
                        if (merge_numbers(ls[i]->by_box, outs[i], &merged)) ls[i]->by_box = std::move(merged);
                    }
                }
            }

            // --lang-route: the page's language needs letters the fast reader of
            // its script lacks: read its lines again with the language's reader
            // and take over the words that hold such letters.
            if (!opts.lang_route_dir.empty() && !opts.lang_rec_dirs.empty()) {
                std::vector<std::string> texts;
                for (size_t i : jobs)
                    if (ls[i]->by_box.ok) texts.push_back(ls[i]->by_box.text);
                const int lang = page_language(texts, &res);
                const std::string dir = lang < 0 ? std::string() : opts.lang_rec_dirs.at(res.page_language);
                if (lang >= 0 && ensure_opt(dir)) {
                    std::vector<RecOutcome> outs;
                    std::vector<char> got;
                    std::vector<size_t> lines;
                    for (size_t i : jobs)
                        if (ls[i]->by_box.ok && lang_route.has_script_word(lang, ls[i]->by_box.text))
                            lines.push_back(i);
                    read_again(dir, lines, &outs, &got);
                    for (size_t i : jobs) {
                        if (!got[i] || !outs[i].ok || text_is_blank(outs[i].text)) continue;
                        LineState& st = *ls[i];
                        std::lock_guard<std::mutex> g(st.m);
                        RecOutcome merged;
                        const int n = lang_route.merge(lang, st.by_box, outs[i], &merged);
                        if (n > 0) st.by_box = std::move(merged);
                        res.lang_words += n;
                    }
                }
            }

            // ---- rescue re-reads (--tall-restack / --invert-reread) ----
            // After the per-line chains: a low-confidence line gets one more
            // reading of a crop that suits the horizontal reader (restacked
            // upright column) or the polarity (inverted / grey stretched), and
            // the more confident reading is kept.  Off by default, so this
            // block does not run when both options are unset.
            if (opts.tall_restack || opts.invert_reread) {
                auto read_batch = [&](const std::string& dir,
                                      const std::vector<cv::Mat>& cs,
                                      std::vector<RecOutcome>* out) {
                    out->assign(cs.size(), RecOutcome{});
                    if (cs.empty() || !ensure_opt(dir)) return;
                    for (size_t k = 0; k < cs.size(); ++k) {
                        std::string e;
                        sched->submit_reader(
                            dir, reader_threads(dir), cs[k],
                            [&, k](const RecOutcome& oc, const std::string&, bool ok) {
                                if (ok) (*out)[k] = oc;
                            },
                            &e);
                    }
                    sched->wait_idle();
                };
                std::string rescue_arabic_dir;
                {
                    auto ait = page_recs.find("arabic");
                    if (ait != page_recs.end()) rescue_arabic_dir = ait->second;
                }
                std::vector<size_t> rs_jobs;
                std::vector<RestackResult> rs(boxes.size());
                if (opts.tall_restack) {
                    RestackParams rp;
                    rp.min_aspect = opts.tall_restack_min_aspect;
                    rp.valley_frac = opts.tall_restack_valley;
                    rp.min_cell = opts.tall_restack_min_cell;
                    rp.max_cell = opts.tall_restack_max_cell;
                    rp.gap_frac = opts.tall_restack_gap;
                    rp.target = opts.tall_restack_target;
                    for (size_t i : jobs) {
                        if (!valid[i] || is_curved[i]) continue;
                        if (!box_is_tall(boxes[i].pts, rp.min_aspect)) continue;
                        LineState& st = *ls[i];
                        if (reread_gate_signal(opts, st.by_box, opts.tall_restack_gate) >=
                            opts.tall_restack_below)
                            continue;
                        if (reread_skip_reason(opts, crops[i], st.by_box, boxes[i].score) !=
                            RereadSkip::None)
                            continue;
                        RestackResult r = make_tall_restack(crops[i], crop_to_image[i], rp);
                        if (!r.ok) continue;
                        rs[i] = std::move(r);
                        rs_jobs.push_back(i);
                        ++res.restack_lines;
                    }
                }
                if (!rs_jobs.empty()) {
                    struct RJob {
                        size_t i = 0;
                        std::vector<std::string> dirs;
                        std::vector<RecOutcome> outs;
                    };
                    std::vector<RJob> rjobs(rs_jobs.size());
                    std::map<std::string, std::vector<std::pair<size_t, size_t>>> groups;
                    for (size_t k = 0; k < rs_jobs.size(); ++k) {
                        const size_t i = rs_jobs[k];
                        RJob& rj = rjobs[k];
                        rj.i = i;
                        rj.dirs.push_back(ls[i]->reader_dir);
                        if (!opts.cascade_rec_dir.empty())
                            rj.dirs.push_back(opts.cascade_rec_dir);
                        if (!opts.cascade_rec2_dir.empty())
                            rj.dirs.push_back(opts.cascade_rec2_dir);
                        std::vector<std::string> uniq;
                        for (const std::string& d : rj.dirs)
                            if (!d.empty() &&
                                std::find(uniq.begin(), uniq.end(), d) == uniq.end())
                                uniq.push_back(d);
                        rj.dirs = std::move(uniq);
                        rj.outs.assign(rj.dirs.size(), RecOutcome{});
                        for (size_t s = 0; s < rj.dirs.size(); ++s)
                            groups[rj.dirs[s]].push_back({k, s});
                    }
                    for (const auto& g : groups) {
                        std::vector<cv::Mat> cs;
                        cs.reserve(g.second.size());
                        for (const auto& e : g.second)
                            cs.push_back(rs[rjobs[e.first].i].row);
                        std::vector<RecOutcome> out;
                        read_batch(g.first, cs, &out);
                        for (size_t c = 0; c < g.second.size(); ++c)
                            rjobs[g.second[c].first].outs[g.second[c].second] = out[c];
                    }
                    for (RJob& rj : rjobs) {
                        LineState& st = *ls[rj.i];
                        int best = -1;
                        for (size_t s = 0; s < rj.outs.size(); ++s) {
                            if (!rj.outs[s].ok || text_is_blank(rj.outs[s].text)) continue;
                            if (best < 0 ||
                                rj.outs[s].confidence >
                                    rj.outs[static_cast<size_t>(best)].confidence)
                                best = static_cast<int>(s);
                        }
                        if (best < 0) continue;
                        const RecOutcome& b = rj.outs[static_cast<size_t>(best)];
                        if (!(b.confidence >
                              st.by_box.confidence + opts.tall_restack_margin))
                            continue;
                        const std::string& dir = rj.dirs[static_cast<size_t>(best)];
                        const bool weak =
                            !rescue_arabic_dir.empty() && st.reader_dir == rescue_arabic_dir;
                        const bool cascade_dir =
                            dir == opts.cascade_rec_dir || dir == opts.cascade_rec2_dir;
                        if (cascade_dir) st.routed = false;
                        else if (dir != st.reader_dir) st.routed = dir != opts.rec_dir;
                        st.rescue_weak_scale = weak;
                        st.by_box = b;
                        st.reader_dir = dir;
                        st.rescued = true;
                        crops[rj.i] = rs[rj.i].row;
                        st.geom = {identity9,
                                   static_cast<double>(crops[rj.i].rows), crops[rj.i].cols,
                                   std::move(rs[rj.i].cells)};
                        ++res.restack_changed;
                    }
                }
                if (opts.invert_reread) {
                    std::vector<size_t> iv_jobs;
                    std::vector<std::vector<cv::Mat>> iv_crops(boxes.size());
                    for (size_t i : jobs) {
                        if (!valid[i] || is_curved[i]) continue;
                        LineState& st = *ls[i];
                        if (st.by_box.tesseract) continue;  // as sure of nonsense as of text
                        if (reread_gate_signal(opts, st.by_box, opts.invert_reread_gate) >=
                            opts.invert_reread_below)
                            continue;
                        if (reread_skip_reason(opts, crops[i], st.by_box, boxes[i].score) !=
                            RereadSkip::None)
                            continue;
                        const PolarityInfo pol = analyse_polarity(
                            crops[i], opts.invert_reread_sat, opts.invert_reread_border);
                        if (!pol.ok || (!pol.dark_bg && !pol.saturated)) continue;
                        std::vector<cv::Mat> vars;
                        for (const std::string& name : opts.invert_reread_variants) {
                            cv::Mat v;
                            if (name == "invert") v = make_inverted(crops[i]);
                            else if (name == "gray") v = make_gray_stretch(crops[i]);
                            if (!v.empty() && v.rows >= 2 && v.cols >= 2)
                                vars.push_back(std::move(v));
                        }
                        if (vars.empty()) continue;
                        iv_crops[i] = std::move(vars);
                        iv_jobs.push_back(i);
                        ++res.invert_lines;
                    }
                    if (!iv_jobs.empty()) {
                        struct IJob {
                            size_t i = 0;
                            std::vector<RecOutcome> outs;
                        };
                        std::vector<IJob> ijobs(iv_jobs.size());
                        std::map<std::string, std::vector<std::pair<size_t, size_t>>> groups;
                        for (size_t k = 0; k < iv_jobs.size(); ++k) {
                            const size_t i = iv_jobs[k];
                            ijobs[k].i = i;
                            ijobs[k].outs.assign(iv_crops[i].size(), RecOutcome{});
                            for (size_t s = 0; s < iv_crops[i].size(); ++s)
                                groups[ls[i]->reader_dir].push_back({k, s});
                        }
                        for (const auto& g : groups) {
                            std::vector<cv::Mat> cs;
                            cs.reserve(g.second.size());
                            for (const auto& e : g.second)
                                cs.push_back(iv_crops[ijobs[e.first].i][e.second]);
                            std::vector<RecOutcome> out;
                            read_batch(g.first, cs, &out);
                            for (size_t c = 0; c < g.second.size(); ++c)
                                ijobs[g.second[c].first].outs[g.second[c].second] = out[c];
                        }
                        for (IJob& ij : ijobs) {
                            LineState& st = *ls[ij.i];
                            int best = -1;
                            for (size_t s = 0; s < ij.outs.size(); ++s) {
                                if (!ij.outs[s].ok || text_is_blank(ij.outs[s].text)) continue;
                                if (best < 0 ||
                                    ij.outs[s].confidence >
                                        ij.outs[static_cast<size_t>(best)].confidence)
                                    best = static_cast<int>(s);
                            }
                            if (best < 0) continue;
                            const RecOutcome& b = ij.outs[static_cast<size_t>(best)];
                            if (!(b.confidence >
                                  st.by_box.confidence + opts.invert_reread_margin))
                                continue;
                            st.by_box = b;
                            st.rescued = true;
                            st.rescue_weak_scale =
                                !rescue_arabic_dir.empty() &&
                                st.reader_dir == rescue_arabic_dir;
                            ++res.invert_changed;
                        }
                    }
                }
                if (std::getenv("QUESEL_OCR_DEBUG_REREAD"))
                    std::fprintf(stderr,
                                 "rescue restack tried=%d changed=%d invert tried=%d "
                                 "changed=%d\n",
                                 res.restack_lines, res.restack_changed, res.invert_lines,
                                 res.invert_changed);
            }

            // ---- page statistics after all chains ----
            int cskip_empty = 0, cskip_small = 0, cskip_symbol = 0;
            int tskip_empty = 0, tskip_small = 0, tskip_symbol = 0;
            int tta_selected_dbg = 0, orient_skip_dbg = 0;
            for (size_t i : jobs) {
                LineState& st = *ls[i];
                if (st.cascade_skip != 0) {
                    ++res.cascade_skipped;
                    if (st.cascade_skip == static_cast<int>(RereadSkip::Empty))
                        ++cskip_empty;
                    else if (st.cascade_skip == static_cast<int>(RereadSkip::Small))
                        ++cskip_small;
                    else
                        ++cskip_symbol;
                }
                if (st.cascade_selected) ++res.cascade_lines;
                if (st.cascade_used) cascade_used[i] = 1;
                if (st.tta_skip != 0) {
                    ++res.tta_skipped;
                    if (st.tta_skip == static_cast<int>(RereadSkip::Empty))
                        ++tskip_empty;
                    else if (st.tta_skip == static_cast<int>(RereadSkip::Small))
                        ++tskip_small;
                    else
                        ++tskip_symbol;
                }
                if (st.tta_selected) ++tta_selected_dbg;
                if (st.orient_skipped) ++orient_skip_dbg;
                if (st.tta_reread) {
                    ++res.tta_lines;
                    tta_reread_all[i] = 1;
                }
            }
            if ((!opts.cascade_rec_dir.empty() || !opts.cascade_rec2_dir.empty()) &&
                std::getenv("QUESEL_OCR_DEBUG_REREAD")) {
                std::fprintf(stderr,
                             "cascade sel=%d skipped=%d empty=%d small=%d symbol=%d\n",
                             res.cascade_lines, res.cascade_skipped, cskip_empty,
                             cskip_small, cskip_symbol);
            }
            if (tta_enabled && std::getenv("QUESEL_OCR_DEBUG_REREAD")) {
                std::fprintf(stderr, "tta sel=%d skipped=%d empty=%d small=%d symbol=%d\n",
                             tta_selected_dbg, res.tta_skipped, tskip_empty,
                             tskip_small, tskip_symbol);
            }
            if (tta_enabled && orient_gate && std::getenv("QUESEL_OCR_DEBUG_ORIENT")) {
                std::fprintf(stderr, "orient-gate lines=%d skipped=%d ms=%.2f\n",
                             tta_selected_dbg, orient_skip_dbg, 0.0);
            }

            // --side-text: a word on its own mirror image, letters seen from the side.
            if (opts.side_text > 0.0 && !opts.side_rec_dir.empty()) {
                const bool dbg = std::getenv("QUESEL_OCR_DEBUG_SIDE") != nullptr;
                const auto weak = [&](size_t i, double below) {
                    const RecOutcome& oc = ls[i]->by_box;
                    return !oc.ok || static_cast<double>(oc.confidence) < below;
                };
                const auto side_t0 = Clock::now();
                const auto height = [&](size_t i) {
                    const auto& u = boxes[i].upright;
                    return 0.5 * (u[3].y + u[2].y - u[0].y - u[1].y);
                };
                std::vector<size_t> order;
                for (size_t i : jobs)
                    if (valid[i] && !is_curved[i] && boxes[i].has_upright && height(i) >= opts.side_min_height)
                        order.push_back(i);
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return height(a) > height(b); });
                // An unsure line right below another one that is that line turned over.
                std::map<size_t, MirrorLine> turned;
                for (size_t j : order) {
                    const std::string& tj = ls[j]->by_box.text;
                    // Real lines correlate too when they are rows of numbers ("6.000" over "8.000").
                    const bool letters = latin_facts(tj).letters.size() >= 4;
                    const auto signs = [](const std::string& t) {
                        return std::count_if(t.begin(), t.end(), [](char c) { return (c & 0xC0) != 0x80 && c != ' '; });
                    };
                    if (!weak(j, letters ? 0.97 : 0.9) &&
                        (!letters || !word_table.loaded() || known_word_line(word_table, tj)))
                        continue;
                    const double least = weak(j, 0.97) ? opts.side_mirror : std::max(opts.side_mirror, 0.6);
                    const auto& bj = boxes[j].upright;
                    const double hj = height(j), wj = bj[1].x - bj[0].x;
                    for (size_t i : order) {
                        const auto& bi = boxes[i].upright;
                        const double hi = height(i), wi = bi[1].x - bi[0].x;
                        const double both = std::min(bi[1].x, bj[1].x) - std::max(bi[0].x, bj[0].x);
                        if (i == j || !valid[i] || both < 0.6 * wj || wj > 1.4 * wi || hj > 1.6 * hi) continue;
                        const double x = 0.5 * (std::max(bi[0].x, bj[0].x) + std::min(bi[1].x, bj[1].x));
                        const auto at = [&](const std::array<cv::Point2f, 4>& u, int l, int r) {
                            return u[l].y + (u[r].y - u[l].y) * (x - u[l].x) / std::max(1.f, u[r].x - u[l].x);
                        };
                        const double gap = at(bj, 0, 1) - at(bi, 3, 2);
                        if (gap < -0.6 * hi || gap > 0.5 * hi || at(bj, 0, 1) < at(bi, 0, 1) + 0.3 * hi) continue;
                        // A mirror image has about as many letters as the line itself.
                        if (ls[i]->by_box.ok && signs(tj) > 1.5 * static_cast<double>(signs(ls[i]->by_box.text)) + 3.0) continue;
                        if (!turned.count(i)) turned[i] = mirror_line(bgr, bi, 0.75, 1.15);
                        const MirrorLine& ml = turned[i];
                        if (dbg)
                            std::fprintf(stderr, "side below box=%zu '%s' %.3f under box=%zu '%s' %.3f mirror %.3f\n", j,
                                         ls[j]->by_box.text.c_str(), static_cast<double>(ls[j]->by_box.confidence), i,
                                         ls[i]->by_box.text.c_str(), static_cast<double>(ls[i]->by_box.confidence), ml.score);
                        if (ml.score < least) continue;
                        // Two equal lines of letters that look the same turned over ("BOOK").
                        if (!weak(j, 0.9) && tj == ls[i]->by_box.text) continue;
                        valid[j] = 0;
                        ++res.side_mirrors;
                        break;
                    }
                }
                struct View {
                    size_t i;
                    std::array<cv::Point2f, 4> quad;
                    bool halved;
                    double stretch;
                    cv::Mat crop;
                    std::array<double, 9> m;
                    RecOutcome oc;
                };
                if (dbg) std::fprintf(stderr, "side ms below %.1f\n", elapsed_ms(side_t0, Clock::now()));
                std::vector<View> views;
                int lines = 0;
                for (size_t i : order) {
                    if (!valid[i] || !weak(i, opts.side_text) || lines >= opts.side_lines) continue;
                    const LineState& st = *ls[i];
                    if (st.by_box.ok && !st.by_box.tesseract && static_cast<double>(st.by_box.confidence) >= 0.6) {
                        const LatinFacts f = latin_facts(st.by_box.text);
                        if (f.other) continue;  // the reader for this check knows no other scripts well
                    }
                    const auto& u = boxes[i].upright;
                    const double hu = height(i), wu = u[1].x - u[0].x;
                    const double slope = (u[1].y - u[0].y + u[2].y - u[3].y) / std::max(1.0, 2.0 * wu);
                    const double hl = u[3].y - u[0].y, hr = u[2].y - u[1].y;
                    size_t marks = 0;
                    for (const char c : st.by_box.text) marks += (c & 0xC0) != 0x80;
                    // Icons and scraps: a small box needs the shape and the letters of a word.
                    const bool large = hu >= 0.08 * std::min(bgr.cols, bgr.rows);
                    if (!large && (wu < 1.6 * hu || latin_facts(st.by_box.text).letters.size() < 3)) continue;
                    MirrorLine ml;
                    if (wu < 6.0 * hu) ml = mirror_line(bgr, u, 0.35, 0.72);
                    // Ordinary lines gain nothing from a wider crop, however unsure: only slanted, narrowing
                    // or squeezed ones and those with a mirror image.
                    const double len = wu * std::sqrt(1.0 + slope * slope);
                    const bool side = std::fabs(slope) >= 0.1 || len < 0.25 * hu * static_cast<double>(marks) ||
                                      (len < 6.0 * hu && std::max(hl, hr) > 1.2 * std::min(hl, hr) && std::fabs(hl - hr) >= 8.0);
                    const bool unsure = weak(i, opts.min_conf);
                    // The reading decides about the halves: a low bar for a large box that made no sense.
                    const bool halves = (ml.score >= opts.side_mirror && (large || unsure)) ||
                                        (ml.score >= 0.3 && large && weak(i, 0.6) && len < 3.0 * hu);
                    if (!side && !halves) continue;
                    ++lines;
                    const auto add = [&](const std::array<cv::Point2f, 4>& q, double stretch, bool halved) {
                        View v;
                        v.i = i;
                        v.quad = q;
                        v.halved = halved;
                        v.stretch = stretch;
                        v.crop = side_crop(bgr, q, stretch, &v.m);
                        views.push_back(std::move(v));
                    };
                    add(u, 1.5, false);
                    if (dbg) std::fprintf(stderr, "side box=%zu halves %.3f slope %.2f ends %.0f %.0f\n", i, ml.score, slope, hl, hr);
                    if (halves) {
                        auto q = u;
                        q[3].y = static_cast<float>(ml.y(q[3].x) + 0.02 * hu);
                        q[2].y = static_cast<float>(ml.y(q[2].x) + 0.02 * hu);
                        if (q[3].y - q[0].y > 8.f && q[2].y - q[1].y > 8.f) {
                            add(q, 1.5, true);
                        }
                    }
                }
                if (dbg) std::fprintf(stderr, "side ms views %.1f\n", elapsed_ms(side_t0, Clock::now()));
                if (!views.empty() && ensure_opt(opts.side_rec_dir)) {
                    const auto read_views = [&](size_t from) {
                        for (size_t k = from; k < views.size(); ++k) {
                            std::string e;
                            RecOutcome* out = &views[k].oc;
                            sched->submit_reader(opts.side_rec_dir, reader_threads(opts.side_rec_dir), views[k].crop,
                                                 [out](const RecOutcome& oc, const std::string&, bool ok) { if (ok) *out = oc; }, &e);
                        }
                        sched->wait_idle();
                    };
                    read_views(0);
                    // Still unsure: once more 2.2 times as wide, and slanted text along its own slant. Below
                    // 0.6 a third shape has not helped any line.
                    const size_t first = views.size();
                    std::vector<View> wide;
                    for (size_t a = 0; a < first;) {
                        size_t b = a;
                        float conf = 0.f;
                        for (; b < first && views[b].i == views[a].i; ++b) conf = std::max(conf, views[b].oc.ok ? views[b].oc.confidence : 0.f);
                        const auto more = [&](size_t k, const std::array<cv::Point2f, 4>& q, double stretch) {
                            View v;
                            v.i = views[k].i;
                            v.quad = q;
                            v.halved = views[k].halved;
                            v.stretch = stretch;
                            v.crop = side_crop(bgr, q, stretch, &v.m);
                            wide.push_back(std::move(v));
                        };
                        for (size_t k = a; conf >= 0.6f && conf < 0.95f && k < b; ++k) {
                            const auto& q = views[k].quad;
                            more(k, q, 2.2);
                            if (!views[k].halved && std::fabs(q[1].y - q[0].y) > 0.08f * (q[1].x - q[0].x)) more(k, boxes[views[k].i].pts, 1.5);
                        }
                        a = b;
                    }
                    if (!wide.empty()) {
                        views.insert(views.end(), wide.begin(), wide.end());
                        read_views(first);
                        std::stable_sort(views.begin(), views.end(), [](const View& a, const View& b) { return a.i < b.i; });
                    }
                    const auto rank = [&](const RecOutcome& oc) {
                        if (!oc.ok) return 0.0;
                        return oc.confidence + (word_table.loaded() ? 0.08 * word_evidence(word_table, oc.text).known : 0.0);
                    };
                    struct Pick { size_t from, to, best; std::string dir; RecOutcome second; };
                    std::vector<Pick> picks;
                    for (size_t a = 0; a < views.size();) {
                        size_t b = a, best = a;
                        for (; b < views.size() && views[b].i == views[a].i; ++b)
                            if (rank(views[b].oc) > rank(views[best].oc)) best = b;
                        picks.push_back({a, b, best, opts.side_rec_dir, RecOutcome{}});
                        a = b;
                    }
                    // The reader of --latin-check knows the accents of display fonts.
                    if (opts.latin_check > 0.0 && check_latin_dir != opts.side_rec_dir && ensure_opt(check_latin_dir)) {
                        for (Pick& p : picks) {
                            const RecOutcome& oc = views[p.best].oc;
                            const LatinFacts f = latin_facts(oc.text);
                            if (!oc.ok || oc.confidence < 0.6f || f.other || f.letters.size() < 3 || (!f.capitals && oc.confidence >= 0.9f)) continue;
                            std::string e;
                            sched->submit_reader(check_latin_dir, reader_threads(check_latin_dir), views[p.best].crop,
                                                 [&p](const RecOutcome& o, const std::string&, bool ok) { if (ok) p.second = o; }, &e);
                        }
                        sched->wait_idle();
                        for (Pick& p : picks) {
                            RecOutcome& oc = views[p.best].oc;
                            if (!p.second.ok || p.second.confidence < 0.85f) continue;
                            const LatinFacts f2 = latin_facts(p.second.text), f1 = latin_facts(oc.text);
                            const bool accents = p.second.confidence >= std::max(0.9f, oc.confidence - 0.05f) && f2.accent && !f1.accent && f2.capitals && 12 * f2.accents >= static_cast<int>(f2.letters.size()) &&
                                                 f2.signs == f1.signs && same_letters(word_table, p.second.text, oc.text) &&
                                                 !accent_next_to_digit(p.second.text);
                            if (dbg)
                                std::fprintf(stderr, "side second box=%zu '%s' %.3f / '%s' %.3f accents %d\n", views[p.best].i,
                                             oc.text.c_str(), static_cast<double>(oc.confidence), p.second.text.c_str(),
                                             static_cast<double>(p.second.confidence), accents ? 1 : 0);
                            if (accents || (rank(p.second) > rank(oc) + 0.02 && (!f2.accent || f1.accent))) {
                                oc = p.second;
                                p.dir = check_latin_dir;
                            }
                        }
                    }
                    for (const Pick& p : picks) {
                        const size_t a = p.from, b = p.to, best = p.best;
                        View& v = views[best];
                        LineState& st = *ls[v.i];
                        const double cn = v.oc.confidence, co = st.by_box.ok ? st.by_box.confidence : 0.0;
                        double sn = 0.0, so = 0.0, gain = -1.0;
                        const auto signs = [](const std::string& t) {
                            return std::count_if(t.begin(), t.end(), [](char c) { return (c & 0xC0) != 0x80 && c != ' '; });
                        };
                        // Another view of the line gave nearly the same letters: chance does not do that.
                        const auto confirmed = [&] {
                            const std::string t = no_spaces(v.oc.text);
                            if (signs(t) < 5) return false;
                            for (size_t k = a; k < b; ++k)
                                if (k != best && views[k].oc.ok && views[k].oc.confidence >= 0.7f &&
                                    5 * edit_distance(t, no_spaces(views[k].oc.text)) <= signs(t))
                                    return true;
                            return false;
                        };
                        if (v.oc.ok && cn >= std::max(0.8, opts.min_conf) &&
                            (latin_facts(v.oc.text).letters.size() >= 2 || (cn >= 0.97 && signs(v.oc.text) >= 3 && !latin_facts(v.oc.text).letters.empty()))) {
                            const LatinFacts fn = latin_facts(v.oc.text), fo = latin_facts(st.by_box.text);
                            const auto holds = [](const auto& more, const auto& less) {
                                size_t k = 0;
                                for (size_t p = 0; p < more.size() && k < less.size(); ++p) k += more[p] == less[k];
                                return k == less.size();
                            };
                            if (fn.other && !fo.other) gain = -1.0;  // a sign of another script in a Latin line
                            else if (co < opts.min_conf)
                                gain = cn >= 0.9 || !word_table.loaded() || known_word_line(word_table, v.oc.text) ? cn - co - 0.1 : confirmed() ? cn - co : -1.0;
                            // The reader of another script read this line: letters that only look Latin do not
                            // replace it, however sure, unless they are words.
                            else if (st.by_box.tesseract && fo.other && !fn.other &&
                                     !(word_table.loaded() && known_word_line(word_table, v.oc.text))) gain = -1.0;
                            else if (fo.accent && !fn.accent) gain = -1.0;  // this reader knows few accents
                            else if (fn.accent && !fo.accent && (p.dir != opts.side_rec_dir || (fn.capitals && cn >= 0.95 && cn > co)) && same_letters(word_table, v.oc.text, st.by_box.text)) gain = cn - co + 0.1;
                            else if (cn - co < 0.03 || fn.spaces < fo.spaces) gain = -1.0;
                            // Much surer, and the old reading has no known words to lose.
                            else if (cn - co > 0.08 && cn >= 0.95 && word_table.loaded() && !known_word_line(word_table, st.by_box.text) &&
                                     fn.letters.size() >= fo.letters.size()) gain = cn - co;
                            else if (cn - co > 0.05 && cn >= 0.95 && holds(fn.letters, fo.letters)) gain = cn - co;
                            else if (word_table.loaded() && word_line_score(word_table, v.oc.text, opts.word_space_oov, &sn) &&
                                     word_line_score(word_table, st.by_box.text, opts.word_space_oov, &so) &&
                                     !same_letters(word_table, v.oc.text, st.by_box.text))
                                gain = sn - so + 12.0 * (cn - co) - 1.0;
                        }
                        if (dbg)
                            for (size_t k = a; k < b; ++k)
                                std::fprintf(stderr, "side view box=%zu%s %dx%d '%s' %.3f -> '%s' %.3f gain %.2f%s\n", v.i,
                                             views[k].halved ? " upper" : "", views[k].crop.cols, views[k].crop.rows,
                                             st.by_box.text.c_str(), co, views[k].oc.text.c_str(),
                                             static_cast<double>(views[k].oc.confidence), gain, k == best ? " *" : "");
                        if (gain > 0.0) {
                            st.by_box = v.oc;
                            st.reader_dir = p.dir;
                            st.routed = false;
                            st.pre_pass = true;
                            st.readers_agree = false;
                            crops[v.i] = v.crop;
                            st.geom.m = v.m;
                            st.geom.h = v.crop.rows;
                            st.geom.w = v.crop.cols;
                            st.geom.cells.clear();
                            boxes[v.i].pts = v.quad;
                            ++res.side_lines;
                        }
                    }
                }
                if (dbg) std::fprintf(stderr, "side ms %.1f\n", elapsed_ms(side_t0, Clock::now()));
            }

            // "10 oC": the ring of a degree sign read as a letter.
            for (size_t i : jobs) degree_signs(&ls[i]->by_box);

            // --word-table: dropped spaces and nearly read words
            if (!opts.word_table_dir.empty()) {
                const WordSpaceParams wp = word_params();
                for (size_t i : jobs) {
                    RecOutcome& oc = ls[i]->by_box;
                    RecOutcome better;
                    if (!oc.ok || oc.tesseract ||
                        !correct_words(word_table, wp, oc, &better, &res.word_spaces_inserted, &res.words_fixed))
                        continue;
                    if (std::getenv("QUESEL_OCR_DEBUG_LINES"))
                        std::fprintf(stderr, "words '%s' -> '%s'\n", oc.text.c_str(), better.text.c_str());
                    oc = std::move(better);
                }
            }

            // Arabic variant page context (cross-line dependency after chains).
            if (opts.arabic_variant_norm) {
                bool page_ext = false, page_kurdish = false;
                for (size_t i : jobs) {
                    for (size_t p = 0; p < ls[i]->by_box.text.size();) {
                        const uint32_t cp = next_cp(ls[i]->by_box.text, &p);
                        if (is_kurdish_ext_cp(cp)) page_ext = true;
                        if (is_kurdish_only_cp(cp)) {
                            page_kurdish = true;
                            break;
                        }
                    }
                    if (page_kurdish) break;
                }
                if (page_ext) {
                    for (size_t i : jobs)
                        ls[i]->by_box.text = normalise_arabic_variants(
                            ls[i]->by_box.text, true, page_kurdish);
                }
            }

            const bool debug_lines =
                std::getenv("QUESEL_OCR_DEBUG_LINES") != nullptr;
            std::vector<TextLine> out_lines;
            std::vector<const cv::Mat*> out_crops;
            std::vector<int> out_groups;
            for (size_t i = 0; i < boxes.size(); ++i) {
                if (!valid[i]) continue;
                LineState& st = *ls[i];
                const RecOutcome& oc = st.by_box;
                const double rescue_conf =
                    st.rescue_weak_scale ? opts.rescue_min_conf_arabic : -1.0;
                const bool rescue_th =
                    rescue_threshold_active(opts, st.rescued, rescue_conf);
                // An unsure line whose words are known (--min-conf-words).
                const bool known_words =
                    oc.ok && !opts.word_table_dir.empty() && opts.min_conf_words > 0.0 && !oc.tesseract &&
                    static_cast<double>(oc.confidence) >= opts.min_conf_words &&
                    known_word_line(word_table, oc.text);
                // Two readers with the same letters are as good a proof as the words.
                const bool agreed = st.readers_agree && oc.confidence >= 0.6f;
                // A stray line in a script the page is not in, read at random: scribbles and pictures.
                const bool stray = opts.script_check > 0.0 && st.routed && oc.confidence < 0.5f && !known_words &&
                                   st.reader_dir != reader_dir_for("latin") &&
                                   !(final_preds[i].top1 >= 0 && final_preds[i].p1 >= 0.8f &&
                                     dominant_script(oc.text) == classes[static_cast<size_t>(final_preds[i].top1)]) &&
                                   (prior_idx < 0 ||
                                    (st.reader_dir != reader_dir_for(classes[static_cast<size_t>(prior_idx)]) &&
                                     dominant_script(oc.text) != classes[static_cast<size_t>(prior_idx)]));
                // --min-conf-alphabet: hardly one word in twenty is right below 0.6 (one-word lines: one in ten below 0.7).
                const bool noise = [&] {
                    const double floor = opts.min_conf_alphabet > 0.0 ? opts.min_conf_alphabet + (no_spaces(oc.text).size() == oc.text.size() ? 0.1 : 0.0) : 0.0;
                    if (!st.routed || st.rescued || known_words || agreed || oc.tesseract || !(oc.confidence < floor)) return false;
                    const std::string s = dominant_script(oc.text);
                    return (s.empty() || s == "latin" || s == "cyrillic") &&
                           !(word_table.loaded() && word_evidence(word_table, oc.text).known >= 0.6 && word_evidence(word_table, oc.text).longest >= 4);
                }();
                const bool pass_blank =
                    oc.ok && !text_is_blank(oc.text) && !stray && !noise &&
                    (known_words || agreed ||
                     (line_passes_filters(opts, oc.text, oc.confidence, st.routed,
                                          st.rescued, rescue_conf) &&
                      (rescue_th || st.pre_pass ||
                       static_cast<double>(oc.confidence) >= opts.cascade_revive_conf)));
                if (debug_lines) {
                    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
                    for (int j = 0; j < 4; ++j) {
                        const double px = static_cast<double>(boxes[i].pts[j].x);
                        const double py = static_cast<double>(boxes[i].pts[j].y);
                        x0 = std::min(x0, px);
                        y0 = std::min(y0, py);
                        x1 = std::max(x1, px);
                        y1 = std::max(y1, py);
                    }
                    std::fprintf(
                        stderr,
                        "line box=%zu pass=%d cls=%s p1=%.3f top2=%s p2=%.3f "
                        "reader=%s routed=%d conf=%.3f cascade=%d tta=%d x=%.1f y=%.1f "
                        "w=%.1f h=%.1f crop=%dx%d text=%s\n",
                        i, pass_blank ? 1 : 0, diag_cls[i].c_str(),
                        static_cast<double>(diag_p1[i]), diag_top2[i].c_str(),
                        static_cast<double>(diag_p2[i]), st.reader_dir.c_str(),
                        st.routed ? 1 : 0,
                        static_cast<double>(oc.ok ? oc.confidence : 0.f),
                        cascade_used[i] ? 1 : 0, tta_reread_all[i] ? 1 : 0,
                        x0, y0, x1 - x0, y1 - y0, crops[i].cols, crops[i].rows,
                        oc.ok ? oc.text.c_str() : "<fail>");
                }
                if (!oc.ok || text_is_blank(oc.text)) continue;
                if (!pass_blank) continue;
                const LineGeom& g = st.geom;
                bool seg_changed = false;
                std::vector<SegPiece> pieces;
                if ((opts.split_gaps || opts.prune_edges) && !is_curved[i] &&
                    g.cells.empty() && concat_spans_text(oc.chars) == oc.text) {
                    SegGeom sg;
                    sg.crop_to_image = g.m;
                    sg.crop_h = g.h;
                    sg.crop_w = g.w;
                    sg.resized_width = oc.resized_width;
                    sg.num_frames = oc.num_frames;
                    sg.padded_width = oc.padded_width;
                    pieces = segment_line(oc.chars, crops[i], sg, opts, &seg_changed);
                }
                if (seg_changed && pieces.empty()) continue;
                if (seg_changed && !pieces.empty()) {
                    for (const SegPiece& piece : pieces) {
                        TextLine pl;
                        pl.text = piece.text;
                        for (int j = 0; j < 4; ++j) {
                            pl.points[j].x = static_cast<float>(
                                std::lround(static_cast<double>(piece.points[j].x)));
                            pl.points[j].y = static_cast<float>(
                                std::lround(static_cast<double>(piece.points[j].y)));
                        }
                        pl.confidence = piece.confidence;
                        pl.det_confidence = boxes[i].score;
                        pl.reader = st.reader_dir;
                        pl.min_prob = oc.min_prob;
                        pl.min_margin = oc.min_margin;
                        CtcAlignResult aligned =
                            ctc_align(piece.spans, oc.resized_width, oc.num_frames, g.m, g.h,
                                      g.w, oc.padded_width);
                        pl.words = std::move(aligned.words);
                        pl.chars = std::move(aligned.chars);
                        assign_word_texts(pl.text, pl.points, pl.confidence, &pl.words);
                        out_lines.push_back(std::move(pl));
                        out_crops.push_back(&crops[i]);
                        out_groups.push_back(boxes[i].group);
                    }
                } else {
                    TextLine line;
                    RecOutcome corrected;
                    const RecOutcome* use = &oc;
                    if (opts.ar_space_fix) {
                        const bool is_ar =
                            !st.reader_dir.empty() && st.reader_dir == raw_reader_dir_for("arabic");
                        const bool is_ckb_reader =
                            !opts.rec_ckb_dir.empty() && st.reader_dir == opts.rec_ckb_dir;
                        // A Kurdish page that did not trigger the --rec-ckb re-read
                        // is read by the Arabic reader; any line with Sorani-only
                        // letters uses the Sorani table (the HPLT keys are
                        // normalised, so the Arabic-form reading still matches).
                        const bool is_ckb =
                            is_ckb_reader || (is_ar && has_sorani_letter(oc.text));
                        if (is_ar || is_ckb_reader) {
                            const cv::Mat* used = &crops[i];
                            if (st.crop_origin == 1) {
                                used = &alt_crops[i];
                            } else if (st.crop_origin >= 2) {
                                const size_t k = static_cast<size_t>(st.crop_origin - 2);
                                if (k < st.variants.size()) used = &st.variants[k].crop;
                            }
                            ArSpaceParams ap;
                            ap.enabled = true;
                            ap.kind = is_ckb ? 1 : 0;
                            ap.ins = opts.ar_space_ins;
                            ap.del = opts.ar_space_del;
                            ap.w_ps = opts.ar_space_w_ps;
                            ap.w_gap = opts.ar_space_w_gap;
                            ap.w_ink = opts.ar_space_w_ink;
                            ap.w_gappx = opts.ar_space_w_gappx;
                            ap.lex_margin = opts.ar_space_lex_margin;
                            ap.lex_vis = opts.ar_space_lex_vis;
                            ap.lex_uni = opts.ar_space_lex_uni;
                            ap.lex_bi = opts.ar_space_lex_bi;
                            ap.lex_oov = opts.ar_space_lex_oov;
                            ap.lex_oov_len = opts.ar_space_lex_oov_len;
                            ap.lex = is_ckb ? (opts.ckb_space_lex_dir.empty() ? nullptr : &ckb_lex)
                                            : (opts.ar_space_lex_dir.empty() ? nullptr : &ar_lex);
                            std::string nt;
                            std::vector<CtcCharSpan> ns;
                            ArSpaceStats ast;
                            if (ar_correct_spaces(ap, *used, oc, &nt, &ns, &ast)) {
                                corrected = oc;
                                corrected.text = std::move(nt);
                                corrected.chars = std::move(ns);
                                use = &corrected;
                                res.ar_spaces_inserted += ast.inserted;
                                res.ar_spaces_deleted += ast.deleted;
                            }
                        }
                    }
                    line.text = use->text;
                    for (int j = 0; j < 4; ++j) {
                        line.points[j].x = static_cast<float>(
                            std::lround(static_cast<double>(boxes[i].pts[j].x)));
                        line.points[j].y = static_cast<float>(
                            std::lround(static_cast<double>(boxes[i].pts[j].y)));
                    }
                    line.confidence = use->confidence;
                    line.det_confidence = boxes[i].score;
                    line.reader = st.reader_dir;
                    line.min_prob = use->min_prob;
                    line.min_margin = use->min_margin;
                    CtcAlignResult aligned =
                        g.cells.empty()
                            ? ctc_align(use->chars, use->resized_width, use->num_frames, g.m,
                                        g.h, g.w, use->padded_width)
                            : ctc_align_cells(use->chars, use->resized_width, use->num_frames,
                                              g.cells, g.w, use->padded_width);
                    if (is_curved[i]) {
                        for (Word& w : aligned.words)
                            for (Point& p : w.points) p = curved_strip[i].map(p.x, p.y);
                        for (Char& c : aligned.chars)
                            for (Point& p : c.points) p = curved_strip[i].map(p.x, p.y);
                        ++res.curved_lines;
                    }
                    line.words = std::move(aligned.words);
                    line.chars = std::move(aligned.chars);
                    assign_word_texts(line.text, line.points, line.confidence, &line.words);
                    out_lines.push_back(std::move(line));
                    out_crops.push_back(&crops[i]);
                    out_groups.push_back(boxes[i].group);
                }
            }
            if (opts.rejoin_frags && !out_lines.empty())
                rejoin_fragments(&out_lines, out_crops, out_groups, bgr, opts);
            res.lines = std::move(out_lines);
            const auto rec_end = Clock::now();
            double load_delta = sched->load_ms() - load_start;
            if (load_delta < 0.0) load_delta = 0.0;
            res.stages.load_ms = load_delta;
            res.stages.rec_ms = std::max(0.0, elapsed_ms(rec_start, rec_end) - load_delta);
            res.stages.total_ms = elapsed_ms(t0, Clock::now());
            return std::string();
        };
        if (!opts.sched_legacy) {
            std::string nerr = run_new();
            if (!nerr.empty()) return nerr;
            fix_ar_spelling();
            fix_look_alikes();
            note_flat_missing(flat_missing);
            std::sort(res.missing_models.begin(), res.missing_models.end());
            *result = res;
            return std::string();
        }

        // Optional --tta-orient-all: classify every line before recognition and
        // read a line classified 180 degrees rotated first (no confidence gate).
        double orient_pre_ms = 0.0;
        double load_ms = 0.0;
        if (!opts.tta_orient_dir.empty() && !has_orient && opts.tta_orient_all &&
            !jobs.empty())
            add_missing(opts.tta_orient_dir);
        if (has_cls && !opts.script_cls_new_dir.empty() && !has_cls_new &&
            !jobs.empty())
            add_missing(opts.script_cls_new_dir);
        if (has_orient && opts.tta_orient_all) {
            const auto to0 = Clock::now();
            int n180 = 0;
            std::vector<float> orient_p(boxes.size(), 0.f);
            std::string oerr;
            const bool orient_ok = cls_pool->run(
                jobs.size(),
                [&](size_t k, int, ncnn::UnlockedPoolAllocator& blob_alloc,
                    ncnn::UnlockedPoolAllocator& ws_alloc, std::string* terr) {
                    const size_t i = jobs[k];
                    ncnn::Mat in;
                    OrientPrediction p;
                    std::string e;
                    if (!orient.prepare(crops[i], &in, &e) ||
                        !orient.classify_prepared(in, &p, &blob_alloc, &ws_alloc, &e)) {
                        *terr = e;
                        return false;
                    }
                    orient_p[i] = p.p180;
                    return true;
                },
                &oerr);
            if (!orient_ok) return "orientation classifier: " + oerr;
            for (size_t i : jobs) {
                if (static_cast<double>(orient_p[i]) >= opts.tta_orient_thresh) {
                    const int w = crops[i].cols;
                    const int h = crops[i].rows;
                    cv::Mat rotated;
                    cv::flip(crops[i], rotated, -1);
                    crops[i] = rotated;
                    const std::array<double, 9> v2c = {
                        -1, 0, static_cast<double>(w), 0, -1,
                        static_cast<double>(h), 0, 0, 1};
                    if (is_curved[i]) curved_geom[i] = mat_mul(curved_geom[i], v2c);
                    else crop_to_image[i] = mat_mul(crop_to_image[i], v2c);
                    if (alt_valid[i]) {
                        const int aw = alt_crops[i].cols;
                        const int ah = alt_crops[i].rows;
                        cv::Mat arot;
                        cv::flip(alt_crops[i], arot, -1);
                        alt_crops[i] = arot;
                        const std::array<double, 9> av2c = {
                            -1, 0, static_cast<double>(aw), 0, -1,
                            static_cast<double>(ah), 0, 0, 1};
                        alt_to_image[i] = mat_mul(alt_to_image[i], av2c);
                    }
                    ++n180;
                }
            }
            orient_pre_ms = elapsed_ms(to0, Clock::now());
            if (std::getenv("QUESEL_OCR_DEBUG_ORIENT")) {
                std::fprintf(stderr, "orient-all lines=%zu rotated=%d ms=%.2f\n",
                             jobs.size(), n180, orient_pre_ms);
            }
        }

        if (!g_crop_dump_dir.empty() && !g_crop_dump_image.empty()) {
            std::error_code fsec;
            const std::string crop_dir = join_path(g_crop_dump_dir, "crops");
            std::filesystem::create_directories(crop_dir, fsec);
            const std::string manifest_path =
                join_path(g_crop_dump_dir, "manifest.jsonl");
            std::ofstream manifest(manifest_path, std::ios::app);
            std::string stem = g_crop_dump_image;
            const size_t slash = stem.find_last_of("/\\");
            if (slash != std::string::npos) stem = stem.substr(slash + 1);
            const size_t dot = stem.find_last_of('.');
            if (dot != std::string::npos) stem = stem.substr(0, dot);
            auto esc = [](const std::string& s) {
                std::string o;
                for (char c : s) {
                    if (c == '"' || c == '\\') o += '\\';
                    o += c;
                }
                return o;
            };
            for (size_t i : jobs) {
                char suffix[32];
                std::snprintf(suffix, sizeof(suffix), "_b%03zu.png", i);
                const std::string crop_name = stem + suffix;
#ifdef QUESEL_OCR_HAVE_IMWRITE
                cv::imwrite(join_path(crop_dir, crop_name), crops[i]);
#endif
                manifest << "{\"image\":\"" << esc(g_crop_dump_image)
                         << "\",\"box\":" << i
                         << ",\"w\":" << crops[i].cols
                         << ",\"h\":" << crops[i].rows
                         << ",\"score\":" << boxes[i].score
                         << ",\"crop\":\"" << esc(crop_name)
                         << "\",\"quad\":[";
                for (int k = 0; k < 4; ++k) {
                    if (k) manifest << ',';
                    manifest << '[' << boxes[i].pts[k].x << ','
                             << boxes[i].pts[k].y << ']';
                }
                manifest << "]}\n";
            }
        }

        struct CropGeom {
            std::array<double, 9> m{};
            double h = 0.0;
            int w = 0;
            // Non-empty for a restacked reading (--tall-restack): each cell's
            // row x range and image quad.
            std::vector<CtcCell> cells;
        };
        std::vector<RecOutcome> by_box(boxes.size());
        std::vector<char> routed(boxes.size(), 0);  // 1 = read by a non-base reader
        std::vector<char> rescued(boxes.size(), 0);  // 1 = restack/invert reading won
        std::vector<char> rescue_weak(boxes.size(), 0);  // pre-rescue reader was Arabic
        std::vector<std::string> reader_dir(boxes.size());
        std::vector<CropGeom> geom_by_box(boxes.size());
        std::vector<cv::Mat> chosen_crops = crops;
        std::vector<std::string> diag_cls(boxes.size()), diag_top2(boxes.size());
        std::vector<float> diag_p1(boxes.size(), -1.f), diag_p2(boxes.size(), -1.f);
        std::vector<char> cascade_used(boxes.size(), 0), tta_reread_all(boxes.size(), 0);
        for (size_t i : jobs) {
            reader_dir[i] = opts.rec_dir;
            geom_by_box[i] = {is_curved[i] ? curved_geom[i] : crop_to_image[i],
                              static_cast<double>(crops[i].rows), crops[i].cols};
        }
        if (!has_cls) {
            const auto t7 = Clock::now();
            // Longest-first scheduling: widest crops are the most expensive.
            std::vector<size_t> order = jobs;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return crops[a].cols > crops[b].cols;
            });
            std::vector<cv::Mat> job_crops;
            job_crops.reserve(order.size());
            for (size_t i : order) job_crops.push_back(crops[i]);
            std::vector<RecOutcome> outcomes;
            if (!rec.run(job_crops, &outcomes, &err)) return "recogniser: " + err;
            const auto t8 = Clock::now();
            res.stages.rec_ms = elapsed_ms(t7, t8);
            for (size_t k = 0; k < order.size(); ++k) by_box[order[k]] = outcomes[k];
        } else {
            // 1. Classify every line crop with the small script classifier.
            // Class list: the primary classifier's classes, then the classes of the
            // new-script classifier (--script-cls-new) that the primary one lacks.
            std::vector<std::string> classes = cls.classes();
            const int primary_classes = static_cast<int>(classes.size());
            std::vector<int> new_map;  // new-script classifier class -> index in classes
            if (has_cls_new) {
                const std::vector<std::string>& c3 = cls_new.classes();
                new_map.assign(c3.size(), -1);
                for (size_t k = 0; k < c3.size(); ++k) {
                    if (c3[k] == "han_kana") continue;
                    if (std::find(classes.begin(), classes.end(), c3[k]) != classes.end())
                        continue;
                    classes.push_back(c3[k]);
                    new_map[k] = static_cast<int>(classes.size()) - 1;
                }
            }
            const int num_classes = static_cast<int>(classes.size());
            int kana_idx = -1;
            for (int c = 0; c < num_classes; ++c) {
                if (classes[c] == "kana") {
                    kana_idx = c;
                    break;
                }
            }
            std::vector<ScriptPrediction> preds(boxes.size());
            std::vector<ScriptPrediction> p3(has_cls_new ? boxes.size() : 0);
            std::vector<float> kana_whole(boxes.size(), 0.f);  // see whole_line_kana
            // Both classifiers are ScriptClassifier instances with the same
            // preprocessing code (BGR -> grayscale aspect-preserving resize into
            // img_w x img_h, normalised to [-1,1]).  Only the input shape from
            // cfg.txt can differ, so share one prepared input when it matches.
            const bool shared_prep =
                has_cls_new && cls.img_h() == cls_new.img_h() &&
                cls.img_w() == cls_new.img_w();
            const bool debug_cls = std::getenv("QUESEL_OCR_DEBUG_CLS") != nullptr;
            auto tc0 = Clock::now();
            std::string cerr;
            const bool cls_ok = cls_pool->run(
                jobs.size(),
                [&](size_t k, int, ncnn::UnlockedPoolAllocator& blob_alloc,
                    ncnn::UnlockedPoolAllocator& ws_alloc, std::string* terr) {
                    const size_t i = jobs[k];
                    std::string e;
                    if (shared_prep) {
                        ncnn::Mat in;
                        if (!cls.prepare(crops[i], &in, &e)) {
                            *terr = "script classifier: " + e;
                            return false;
                        }
                        if (!cls.classify_prepared(in, &preds[i], &blob_alloc, &ws_alloc,
                                                   &e)) {
                            *terr = "script classifier: " + e;
                            return false;
                        }
                        if (!cls_new.classify_prepared(in, &p3[i], &blob_alloc, &ws_alloc,
                                                       &e)) {
                            *terr = "new-script classifier: " + e;
                            return false;
                        }
                    } else {
                        ncnn::Mat in;
                        if (!cls.prepare(crops[i], &in, &e)) {
                            *terr = "script classifier: " + e;
                            return false;
                        }
                        if (!cls.classify_prepared(in, &preds[i], &blob_alloc, &ws_alloc,
                                                   &e)) {
                            *terr = "script classifier: " + e;
                            return false;
                        }
                        if (has_cls_new) {
                            ncnn::Mat in3;
                            if (!cls_new.prepare(crops[i], &in3, &e)) {
                                *terr = "new-script classifier: " + e;
                                return false;
                            }
                            if (!cls_new.classify_prepared(in3, &p3[i], &blob_alloc,
                                                           &ws_alloc, &e)) {
                                *terr = "new-script classifier: " + e;
                                return false;
                            }
                        }
                    }
                    if (!whole_line_kana(cls, crops[i], preds[i], &blob_alloc, &ws_alloc,
                                         &kana_whole[i], &e)) {
                        *terr = "script classifier: " + e;
                        return false;
                    }
                    if (num_classes > primary_classes &&
                        static_cast<int>(preds[i].probs.size()) == primary_classes)
                        preds[i].probs.resize(num_classes, 0.f);
                    return true;
                },
                &cerr);
            if (!cls_ok) return cerr;
            // New scripts: a line goes to a new-script class when the new-script
            // classifier gives it >= cls_new_thresh and the page has evidence for that
            // script: two lines at >= cls_new_page_thresh, or such lines make up a third
            // of the page.
            // A single stray prediction on a Latin page is ignored.
            bool new_script_page = false;  // a line was moved to a new-script class
            if (has_cls_new) {
                std::map<int, int> n_conf;
                for (size_t i : jobs) {
                    const int t = p3[i].top1;
                    if (t >= 0 && t < static_cast<int>(new_map.size()) && new_map[t] >= 0 &&
                        static_cast<double>(p3[i].p1) >=
                            std::max(opts.cls_new_thresh, opts.cls_new_page_thresh))
                        ++n_conf[new_map[t]];
                }
                if (debug_cls) {
                    for (const auto& kv : n_conf) {
                        if (kv.first < 0 || kv.first >= num_classes) continue;
                        std::fprintf(stderr,
                                     "cls new-script class=%s n=%d lines=%zu enough=%d\n",
                                     classes[kv.first].c_str(), kv.second, jobs.size(),
                                     page_evidence_sufficient(
                                         kv.second, static_cast<int>(jobs.size()), 2,
                                         opts.cls_new_page_share) ? 1 : 0);
                    }
                }
                for (size_t i : jobs) {
                    const int t = p3[i].top1;
                    if (t < 0 || t >= static_cast<int>(new_map.size()) || new_map[t] < 0) continue;
                    if (!(static_cast<double>(p3[i].p1) >= opts.cls_new_thresh)) continue;
                    const int c = new_map[t];
                    const int n = n_conf[c];
                    if (!page_evidence_sufficient(n, static_cast<int>(jobs.size()), 2,
                                                  opts.cls_new_page_share))
                        continue;
                    ScriptPrediction q = preds[i];
                    q.probs.assign(num_classes, 0.f);
                    q.probs[c] = p3[i].p1;
                    q.top2 = preds[i].top1;
                    q.p2 = preds[i].p1 * (1.f - p3[i].p1);
                    if (q.top2 >= 0 && q.top2 < num_classes) q.probs[q.top2] = q.p2;
                    q.top1 = c;
                    q.p1 = p3[i].p1;
                    preds[i] = std::move(q);
                    new_script_page = true;
                }
            }
            // 2. Page context smoothing.  Short lines whose top class is one
            //    of the visually confusable Latin/Cyrillic/Greek scripts are
            //    blended with the mean distribution of confident long lines on
            //    the page (0.7 line + 0.3 page).
            std::vector<double> page_mean(num_classes, 0.0);
            int page_n = 0;
            for (size_t i : jobs) {
                const ScriptPrediction& p = preds[i];
                if (static_cast<int>(p.probs.size()) != num_classes) continue;
                const bool long_line =
                    static_cast<long long>(crops[i].cols) >=
                    3LL * static_cast<long long>(crops[i].rows);
                if (!long_line || p.p1 < 0.85f) continue;
                for (int c = 0; c < num_classes; ++c) page_mean[c] += p.probs[c];
                ++page_n;
            }
            if (page_n > 0) {
                for (double& v : page_mean) v /= page_n;
            }
            auto is_lcg_idx = [&](int idx) {
                return idx >= 0 && idx < num_classes &&
                       (classes[idx] == "latin" || classes[idx] == "cyrillic" ||
                        classes[idx] == "greek");
            };
            std::vector<ScriptPrediction> final_preds(boxes.size());
            for (size_t i : jobs) {
                ScriptPrediction q = preds[i];
                const bool short_line =
                    static_cast<long long>(crops[i].cols) <
                    3LL * static_cast<long long>(crops[i].rows);
                if (short_line && page_n > 0 && is_lcg_idx(q.top1) &&
                    q.p1 < 0.85f &&
                    static_cast<int>(q.probs.size()) == num_classes) {
                    for (int c = 0; c < num_classes; ++c) {
                        q.probs[c] = 0.7f * q.probs[c] +
                                     0.3f * static_cast<float>(page_mean[c]);
                    }
                    q.top1 = 0;
                    q.p1 = -1e30f;
                    q.top2 = -1;
                    q.p2 = -1e30f;
                    for (int c = 0; c < num_classes; ++c) {
                        const float pr = q.probs[c];
                        if (pr > q.p1) {
                            q.p2 = q.p1;
                            q.top2 = q.top1;
                            q.p1 = pr;
                            q.top1 = c;
                        } else if (pr > q.p2) {
                            q.p2 = pr;
                            q.top2 = c;
                        }
                    }
                }
                final_preds[i] = std::move(q);
            }
            // 3. Japanese page detection: confident kana lines need a page
            //    share as well as a count (see page_evidence_sufficient).
            bool japanese_page = false;
            int kana_conf_count = 0;
            if (kana_idx >= 0) {
                for (size_t i : jobs) {
                    if (kana_evidence(final_preds[i], kana_idx, kana_whole[i]) >=
                        opts.cls_kana_page_thresh) {
                        ++kana_conf_count;
                    }
                }
                japanese_page = page_evidence_sufficient(
                    kana_conf_count, static_cast<int>(jobs.size()), 1,
                    opts.cls_kana_page_share);
            }
            for (size_t i : jobs) {
                const ScriptPrediction& p = final_preds[i];
                if (p.top1 >= 0 && p.top1 < num_classes) diag_cls[i] = classes[p.top1];
                if (p.top2 >= 0 && p.top2 < num_classes) diag_top2[i] = classes[p.top2];
                diag_p1[i] = p.p1;
                diag_p2[i] = p.p2;
            }
            if (debug_cls) {
                for (size_t i : jobs) {
                    const ScriptPrediction& raw = preds[i];
                    const ScriptPrediction& p = final_preds[i];
                    std::fprintf(
                        stderr,
                        "cls box=%zu crop=%dx%d raw=%s %.3f final=%s %.3f %s %.3f%s\n",
                        i, crops[i].cols, crops[i].rows,
                        raw.top1 >= 0 && raw.top1 < num_classes
                            ? classes[raw.top1].c_str() : "?",
                        static_cast<double>(raw.p1),
                        p.top1 >= 0 && p.top1 < num_classes
                            ? classes[p.top1].c_str() : "?",
                        static_cast<double>(p.p1),
                        p.top2 >= 0 && p.top2 < num_classes
                            ? classes[p.top2].c_str() : "?",
                        static_cast<double>(p.p2),
                        japanese_page ? " [japanese]" : "");
                }
            }

            auto tc1 = Clock::now();
            res.stages.cls_ms = elapsed_ms(tc0, tc1);
            // rec_ms starts after classification and excludes lazy reader load.
            const auto t7 = Clock::now();
            const double rec_load0 = load_ms;

            // 4. Run the base (v6 tiny) reader over every line first.  Pages
            //    already read confidently by it (Latin/CJK/digit pages) use
            //    these outcomes directly, so those pages pay only the
            //    classifier cost; non-Latin pages then route lines to the
            //    mapped per-script readers.  A Japanese page never takes the
            //    CJK fast path: kana and han lines go to the kana reader.
            std::vector<size_t> order = jobs;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return crops[a].cols > crops[b].cols;
            });
            std::vector<cv::Mat> base_crops;
            base_crops.reserve(order.size());
            for (size_t i : order) base_crops.push_back(crops[i]);
            std::vector<RecOutcome> base_outcomes;
            if (!rec.run(base_crops, &base_outcomes, &err)) return "recogniser: " + err;
            std::vector<RecOutcome> base_by_box(boxes.size());
            for (size_t k = 0; k < order.size(); ++k) base_by_box[order[k]] = base_outcomes[k];

            std::vector<double> base_confs;
            int cjk_chars = 0, total_chars = 0;
            for (size_t i : jobs) {
                const RecOutcome& oc = base_by_box[i];
                if (oc.ok && !text_is_blank(oc.text)) {
                    base_confs.push_back(oc.confidence);
                    count_cjk_chars(oc.text, &cjk_chars, &total_chars);
                }
            }
            const double med_conf =
                base_confs.empty() ? 0.0 : median(base_confs);
            const double cjk_frac =
                total_chars > 0 ? static_cast<double>(cjk_chars) / total_chars : 0.0;
            // A single line the classifier calls kana would make a Latin page
            // "Japanese" and turn off the fast path (every line then goes through
            // several readers). Confirm it: read the kana lines with the kana reader
            // and keep the Japanese page only if that reading contains hiragana or
            // katakana. (The base reader's CJK share is no evidence: it reads UI icons
            // as Han characters.)
            if (japanese_page) {
                auto kit = page_recs.find("kana");
                if (kit != page_recs.end() && !kit->second.empty() &&
                    ensure_opt(kit->second)) {
                    // At most the 3 most confident kana lines, each cut to its first
                    // 10x line-height of width (about 10 characters): the kana reader is
                    // slow on long lines, and kana show up within the first characters of
                    // a Japanese line.
                    std::vector<std::pair<float, size_t>> kl;
                    for (size_t i : jobs) {
                        const float k = kana_evidence(final_preds[i], kana_idx, kana_whole[i]);
                        if (k >= opts.cls_kana_page_thresh) kl.push_back({k, i});
                    }
                    std::sort(kl.begin(), kl.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                    if (kl.size() > 3) kl.resize(3);
                    std::vector<cv::Mat> kcrops;
                    for (const auto& e : kl) {
                        const cv::Mat& c = crops[e.second];
                        const int maxw = std::max(1, 10 * c.rows);
                        kcrops.push_back(c.cols > maxw ? c(cv::Rect(0, 0, maxw, c.rows)) : c);
                    }
                    RecPool* kpool = get_pool(kit->second, &err, &load_ms);
                    if (!kpool) return err;
                    std::vector<RecOutcome> kout;
                    if (!kpool->run(kcrops, &kout, &err))
                        return "recogniser " + kit->second + ": " + err;
                    bool has_kana = false;
                    for (const RecOutcome& oc : kout) {
                        if (!oc.ok) continue;
                        for (size_t q = 0; q < oc.text.size() && !has_kana;) {
                            const uint32_t cp = next_cp(oc.text, &q);
                            if (cp >= 0x3041 && cp <= 0x30FF && cp != 0x30FB) has_kana = true;
                        }
                        if (has_kana) break;
                    }
                    if (!has_kana) japanese_page = false;
                }
            }
            // Page-level script prior: confident long lines dominated by a
            // non-base script S.  The page then gives S's reader as an extra
            // candidate to uncertain / other_symbol / short Latin lines and
            // never takes the base fast path.
            int prior_idx = -1;
            // --page-prior-strong: classes with less than half of the
            // dominant script's lines; a line of one of them also gets S's reader.
            bool prior_strong = false;
            std::vector<char> prior_rare(static_cast<size_t>(std::max(0, num_classes)), 0);
            if (opts.page_prior) {
                std::vector<int> cnt(num_classes, 0);
                int total = 0;
                for (size_t i : jobs) {
                    const cv::Mat& c = crops[i];
                    if (static_cast<long long>(c.cols) < 2LL * c.rows || c.cols < 64)
                        continue;
                    const ScriptPrediction& p = final_preds[i];
                    if (p.top1 < 0 || p.top1 >= num_classes) continue;
                    if (static_cast<double>(p.p1) < 0.8) continue;
                    ++total;
                    ++cnt[p.top1];
                }
                if (total > 0) {
                    int best = -1, bestn = 0;
                    for (int c = 0; c < num_classes; ++c) {
                        const std::string& cn = classes[c];
                        const bool base_readable =
                            cn == "latin" || cn == "han" || cn == "kana" ||
                            cn == "han_kana" || cn == "other_symbol";
                        if (base_readable) continue;
                        if (reader_dir_for(cn) == opts.rec_dir) continue;
                        if (cnt[c] > bestn) {
                            bestn = cnt[c];
                            best = c;
                        }
                    }
                    if (best >= 0 &&
                        static_cast<double>(bestn) >=
                            opts.page_prior_share * static_cast<double>(total)) {
                        // If the base reader already reads the confident lines of
                        // the proposed script S confidently, they are most likely
                        // misclassified base-script text (Latin/etc.), not S.
                        bool base_reads_s = false;
                        const bool dbg_prior =
                            std::getenv("QUESEL_OCR_DEBUG_CLS") != nullptr;
                        for (size_t i : jobs) {
                            const ScriptPrediction& p = final_preds[i];
                            const cv::Mat& c = crops[i];
                            if (p.top1 != best ||
                                static_cast<long long>(c.cols) < 2LL * c.rows ||
                                static_cast<double>(p.p1) < 0.8)
                                continue;
                            const RecOutcome& b = base_by_box[i];
                            const double bc = b.ok ? static_cast<double>(b.confidence) : 0.0;
                            if (dbg_prior) {
                                std::fprintf(stderr,
                                             "prior-ev box=%zu p1=%.3f baseok=%d "
                                             "baseconf=%.3f blank=%d\n",
                                             i, static_cast<double>(p.p1), b.ok ? 1 : 0,
                                             bc, text_is_blank(b.text) ? 1 : 0);
                            }
                            if (b.ok && !text_is_blank(b.text) && bc >= 0.80) {
                                base_reads_s = true;
                            }
                        }
                        if (dbg_prior) {
                            std::fprintf(stderr, "prior script=%s share=%.2f base_reads_s=%d\n",
                                         classes[best].c_str(),
                                         static_cast<double>(bestn) /
                                             static_cast<double>(total),
                                         base_reads_s ? 1 : 0);
                        }
                        // Enough such lines are S whatever the base reader made of them:
                        // it reads Cyrillic as Latin look-alikes with confidence > 0.9.
                        // As in the default scheduler: the script's reader has to agree.
                        bool strong = opts.page_prior_strong > 0 &&
                                      bestn >= opts.page_prior_strong;
                        bool prior = !base_reads_s || strong;
                        if (prior && opts.page_prior_strong > 0) {
                            const std::string pdir = reader_dir_for(classes[best]);
                            RecPool* ppool = ensure_opt(pdir) ? get_pool(pdir, &err, &load_ms) : nullptr;
                            std::vector<RecOutcome> pout;
                            prior = ppool &&
                                    ppool->run(prior_probe_crops(jobs, crops, final_preds, best), &pout, &err) &&
                                    prior_probe_confirms(pout, classes[best]);
                            strong = strong && prior;
                            err.clear();
                        }
                        if (prior) prior_idx = best;
                        if (strong) {
                            prior_strong = true;
                            for (int c = 0; c < num_classes; ++c)
                                prior_rare[static_cast<size_t>(c)] = 2 * cnt[c] < bestn;
                        }
                    }
                }
            }
            // The base reader only covers Latin/CJK/digit text.  If any line is
            // confidently classified as a script the base reader cannot read
            // (hangul/cyrillic/arabic/... and the Tesseract scripts), keep the
            // page off the fast path so its lines can reach their mapped
            // readers even if the garbage base reading looks confident.
            // The base reader cannot read the new scripts; its garbage reading can look
            // confident, so a page with new-script lines never takes the fast path.
            bool base_unreadable = new_script_page || prior_idx >= 0;
            int nonbase_conf = 0;
            if (opts.cls_fastpath_thresh > 0.f) {
                for (size_t i : jobs) {
                    const ScriptPrediction& p = final_preds[i];
                    if (p.top1 < 0 || p.top1 >= num_classes) continue;
                    const std::string& cn = classes[p.top1];
                    const bool base_readable =
                        cn == "latin" || cn == "han" || cn == "kana" ||
                        cn == "han_kana" || cn == "other_symbol";
                    // Scripts of the 10-class model (Cyrillic, Arabic, ...) use their own
                    // threshold (0 = off): the classifier often calls UI icons Cyrillic or
                    // Thai, and guarding them took most screenshots off the fast path.
                    const bool old_class =
                        cn == "hangul" || cn == "cyrillic" || cn == "arabic" ||
                        cn == "greek" || cn == "thai" || cn == "devanagari";
                    const double th = old_class ? opts.cls_fastpath_old
                                                : static_cast<double>(opts.cls_fastpath_thresh);
                    if (!base_readable && th > 0.0 && static_cast<double>(p.p1) >= th)
                        ++nonbase_conf;
                }
                if (page_evidence_sufficient(nonbase_conf, static_cast<int>(jobs.size()), 1, opts.cls_fastpath_share))
                    base_unreadable = true;
            }
            const bool base_page =
                !japanese_page && !base_unreadable &&
                (jobs.empty() ||
                 (cjk_frac >= 0.25 && med_conf >= 0.70) ||
                 (cjk_frac < 0.25 && med_conf >= 0.90));
            if (debug_cls) {
                std::fprintf(stderr,
                             "cls page base=%d japanese=%d base_unreadable=%d new_script=%d "
                             "kana_conf=%d nonbase_conf=%d cjk_frac=%.3f med_conf=%.3f lines=%zu "
                             "prior=%s\n",
                             base_page ? 1 : 0, japanese_page ? 1 : 0,
                             base_unreadable ? 1 : 0, new_script_page ? 1 : 0,
                             kana_conf_count, nonbase_conf, cjk_frac, med_conf, jobs.size(),
                             prior_idx >= 0 ? classes[prior_idx].c_str() : "-");
            }
            if (base_page) {
                for (size_t i : jobs) by_box[i] = base_by_box[i];
            } else {
                // Group recognition jobs by reader directory. Lines where the
                // classifier is unsure are queued for the top-2 readers.
                struct Candidate {
                    size_t box;
                    int cls_idx;
                };
                struct CandidateResult {
                    int cls_idx;
                    RecOutcome oc;
                };
                // On a Japanese page both kana and han lines use the kana
                // reader (kanji outside the tiny dictionary are common).
                auto effective_class = [&](int idx) -> int {
                    // Kana and han lines on a Japanese page use the kana reader
                    // (kanji outside the tiny dictionary are common).
                    if (japanese_page && kana_idx >= 0 && idx >= 0 &&
                        idx < num_classes &&
                        (classes[idx] == "han" || classes[idx] == "kana")) {
                        return kana_idx;
                    }
                    return idx;
                };
                // Symbol-only lines have no script of their own; when no
                // explicit --rec-other_symbol mapping is given, read them
                // with the Cyrillic reader (its Latin/Cyrillic/digit
                // dictionary handles stylised scene glyphs better than tiny).
                auto reader_dir_for_class = [&](int idx) -> const std::string& {
                    if (idx >= 0 && idx < num_classes &&
                        classes[idx] == "other_symbol" &&
                        page_recs.find("other_symbol") ==
                            page_recs.end()) {
                        const std::string& cyr = reader_dir_for("cyrillic");
                        if (cyr != opts.rec_dir) return cyr;
                    }
                    return reader_dir_for(classes[idx]);
                };
                auto raw_reader_dir_for_class = [&](int idx) -> const std::string& {
                    if (idx >= 0 && idx < num_classes &&
                        classes[idx] == "other_symbol" &&
                        page_recs.find("other_symbol") ==
                            page_recs.end()) {
                        const std::string& cyr = raw_reader_dir_for("cyrillic");
                        if (cyr != opts.rec_dir) return cyr;
                    }
                    return raw_reader_dir_for(classes[idx]);
                };
                std::map<std::string, std::vector<Candidate>> groups;
                std::vector<std::vector<CandidateResult>> results(boxes.size());
                std::vector<std::vector<int>> cand_classes(boxes.size());
                auto add_candidate = [&](size_t i, int raw_cls_idx) {
                    const int cls_idx = effective_class(raw_cls_idx);
                    std::vector<int>& seen = cand_classes[i];
                    if (std::find(seen.begin(), seen.end(), cls_idx) != seen.end()) return;
                    seen.push_back(cls_idx);
                    const std::string& mapped = raw_reader_dir_for_class(cls_idx);
                    if (mapped != opts.rec_dir && !ensure_opt(mapped)) {
                        // Missing optional reader: behave as unmapped.
                        results[i].push_back({cls_idx, base_by_box[i]});
                        return;
                    }
                    const std::string& dir = reader_dir_for_class(cls_idx);
                    if (dir == opts.rec_dir) {
                        results[i].push_back({cls_idx, base_by_box[i]});
                    } else {
                        groups[dir].push_back({i, cls_idx});
                    }
                };
                std::vector<char> page_has_class(num_classes, 0);
                for (size_t i : jobs) {
                    const ScriptPrediction& p = final_preds[i];
                    if (p.top1 >= 0 && p.top1 < num_classes && p.p1 >= opts.cls_top2_thresh)
                        page_has_class[effective_class(p.top1)] = 1;
                }
                for (size_t i : jobs) {
                    const ScriptPrediction& p = final_preds[i];
                    if (opts.route_keep_conf > 0.0 || opts.route_keep_conf_other > 0.0) {
                        const int eff1 = effective_class(p.top1);
                        const std::string c1 =
                            (eff1 >= 0 && eff1 < num_classes)
                                ? classes[eff1] : std::string();
                        const RecOutcome& b = base_by_box[i];
                        const bool base_script = c1 == "latin" || c1 == "han_kana" || c1 == "han";
                        const double th = base_script ? opts.route_keep_conf
                                                      : opts.route_keep_conf_other;
                        if (th > 0.0 && b.ok && !text_is_blank(b.text) &&
                            static_cast<double>(b.confidence) >= th) {
                            results[i].push_back({-1, b});  // -1 = base reading kept
                            continue;
                        }
                    }
                    if (opts.kana_top1_evidence && kana_idx >= 0 && !japanese_page &&
                        effective_class(p.top1) == kana_idx && p.p1 < opts.cls_top2_thresh &&
                        !page_has_class[kana_idx] && p.top2 >= 0 && p.top2 < num_classes &&
                        effective_class(p.top2) != kana_idx) {
                        // --kana-top1-evidence: weak kana top-1, no kana on the page.
                        add_candidate(i, p.top2);
                        continue;
                    }
                    add_candidate(i, p.top1);
                    bool kana_candidate = effective_class(p.top1) == kana_idx;
                    if (p.p1 < opts.cls_top2_thresh &&
                        p.top2 >= 0 && p.top2 != p.top1) {
                        const int e1 = effective_class(p.top1);
                        const int e2 = effective_class(p.top2);
                        const std::string& dir1 = reader_dir_for_class(e1);
                        const std::string& dir2 = reader_dir_for_class(e2);
                        const bool evidence = !opts.top2_page_evidence ||
                                              (e2 >= 0 && e2 < num_classes && page_has_class[e2]);
                        if (dir2 != dir1 && evidence) add_candidate(i, p.top2);
                        if (e2 == kana_idx && evidence) kana_candidate = true;
                    }
                    // On a Japanese page the tiny/base readers cannot read
                    // kana; give every remaining line a kana-reader candidate
                    // and let confidence * script_share choose.  This keeps a
                    // stray kana prediction on an Arabic/Cyrillic page harmless
                    // (its mapped reader still wins for that text).
                    // Only for lines the kana reader can read (Latin, CJK, symbols)
                    // or that the classifier is unsure about: a confident Cyrillic,
                    // Arabic or Devanagari line gains nothing from it, and on mixed
                    // pages the extra reads dominated the time (12 s on SD662).
                    const int t1 = p.top1;
                    const bool kana_readable =
                        t1 >= 0 && t1 < num_classes &&
                        (classes[t1] == "han" || classes[t1] == "other_symbol");
                    if (japanese_page && kana_idx >= 0 && !kana_candidate &&
                        (kana_readable || p.p1 < static_cast<float>(opts.kana_cand_below))) {
                        add_candidate(i, kana_idx);
                    }
                    // Page prior: uncertain lines, other_symbol lines and short
                    // Latin lines also get the dominant non-base script S's
                    // reader; the confidence * script-share pick decides.
                    if (prior_idx >= 0) {
                        const bool short_line =
                            static_cast<long long>(crops[i].cols) <
                            3LL * static_cast<long long>(crops[i].rows);
                        const bool uncertain =
                            static_cast<double>(p.p1) < opts.page_prior_below;
                        const bool other_symbol = classes[t1] == "other_symbol";
                        const bool short_latin = classes[t1] == "latin" && short_line;
                        const bool stray = prior_strong && t1 != prior_idx && classes[t1] != "latin" &&
                                           prior_rare[static_cast<size_t>(t1)];
                        if (uncertain || other_symbol || short_latin || stray)
                            add_candidate(i, prior_idx);
                    }
                }

                // Run the reader groups concurrently: on a routed page the lines are spread over
                // several readers, often one or two lines each, and running the groups one
                // after another left most cores idle (measured 70-290 ms per small group).
                struct GroupJob {
                    std::string dir;
                    RecPool* pool = nullptr;
                    std::vector<Candidate>* cands = nullptr;
                    std::vector<cv::Mat> crops;
                    std::vector<RecOutcome> outcomes;
                    std::string err;
                    bool ok = true;
                    double ms = 0.0;
                };
                std::vector<GroupJob> gjobs;
                gjobs.reserve(groups.size());
                for (auto& kv : groups) {
                    std::string perr;
                    RecPool* pool = get_pool(kv.first, &perr, &load_ms);
                    if (!pool) return perr;
                    std::vector<Candidate>& cands = kv.second;
                    std::stable_sort(cands.begin(), cands.end(),
                                     [&](const Candidate& a, const Candidate& b) {
                                         return crops[a.box].cols > crops[b.box].cols;
                                     });
                    GroupJob g;
                    g.dir = kv.first;
                    g.pool = pool;
                    g.cands = &cands;
                    g.crops.reserve(cands.size());
                    for (const Candidate& c : cands) g.crops.push_back(crops[c.box]);
                    gjobs.push_back(std::move(g));
                }
                auto run_group = [](GroupJob* g) {
                    const auto tg0 = Clock::now();
                    g->ok = g->pool->run(g->crops, &g->outcomes, &g->err);
                    g->ms = elapsed_ms(tg0, Clock::now());
                };
                {
                    std::vector<std::thread> gthreads;
                    for (size_t k = 1; k < gjobs.size(); ++k)
                        gthreads.emplace_back(run_group, &gjobs[k]);
                    if (!gjobs.empty()) run_group(&gjobs[0]);
                    for (std::thread& t : gthreads) t.join();
                }
                for (GroupJob& g : gjobs) {
                    if (!g.ok) return "recogniser " + g.dir + ": " + g.err;
                    if (std::getenv("QUESEL_OCR_DEBUG")) {
                        int wsum = 0;
                        for (const cv::Mat& c : g.crops) wsum += c.cols;
                        std::fprintf(stderr, "group %s n=%zu sumw=%d ms=%.1f\n", g.dir.c_str(),
                                     g.crops.size(), wsum, g.ms);
                    }
                    const std::vector<Candidate>& cands = *g.cands;
                    for (size_t k = 0; k < cands.size(); ++k) {
                        results[cands[k].box].push_back({cands[k].cls_idx, g.outcomes[k]});
                    }
                }

                // Pick the better candidate for lines read twice: confidence
                // weighted by the share of characters from that reader's script.
                for (size_t i : jobs) {
                    const auto& cands = results[i];
                    if (cands.empty()) continue;
                    if (cands.size() == 1) {
                        by_box[i] = cands[0].oc;
                        reader_dir[i] = cands[0].cls_idx >= 0
                                            ? reader_dir_for(classes[cands[0].cls_idx])
                                            : opts.rec_dir;
                        routed[i] = reader_dir[i] != opts.rec_dir;
                        continue;
                    }
                    int best = 0;
                    double best_score = -1.0;
                    for (size_t k = 0; k < cands.size(); ++k) {
                        const RecOutcome& oc = cands[k].oc;
                        if (!oc.ok || text_is_blank(oc.text)) {
                            if (best_score < 0.0 && k == 0) {
                                best = static_cast<int>(k);
                                best_score = 0.0;
                            }
                            continue;
                        }
                        const std::string& cname = classes[cands[k].cls_idx];
                        const double share = script_share(oc.text, cname);
                        const double score =
                            static_cast<double>(oc.confidence) * (0.05 + 0.95 * share);
                        if (score > best_score) {
                            best_score = score;
                            best = static_cast<int>(k);
                        }
                    }
                    by_box[i] = cands[best].oc;
                    reader_dir[i] = cands[best].cls_idx >= 0
                                        ? reader_dir_for(classes[cands[best].cls_idx])
                                        : opts.rec_dir;
                    routed[i] = reader_dir[i] != opts.rec_dir;
                }
            }
            if (std::getenv("QUESEL_OCR_DEBUG_ROUTE")) {
                for (size_t i : jobs) {
                    const ScriptPrediction& p = final_preds[i];
                    const char* cn = (p.top1 >= 0 && p.top1 < num_classes)
                                         ? classes[p.top1].c_str() : "?";
                    std::fprintf(stderr,
                                 "route box=%zu crop=%dx%d cls=%s %.3f base=%.3f dir=%s routed=%d\n",
                                 i, crops[i].cols, crops[i].rows, cn,
                                 static_cast<double>(p.p1),
                                 static_cast<double>(base_by_box[i].confidence),
                                 reader_dir[i].c_str(), routed[i] ? 1 : 0);
                }
                std::fprintf(stderr,
                             "route page base=%d japanese=%d new_script=%d nonbase=%d kana_conf=%d\n",
                             base_page ? 1 : 0, japanese_page ? 1 : 0,
                             new_script_page ? 1 : 0, nonbase_conf, kana_conf_count);
            }
            const auto t8 = Clock::now();
            res.stages.rec_ms = elapsed_ms(t7, t8) - (load_ms - rec_load0);
        }
        res.stages.cls_ms += orient_pre_ms;

        // Optional: a routed line whose own reading is dominated by a script
        // other than the reader that produced it is re-read by that script's
        // reader (the classifier sent it to the wrong one). Base-reader lines
        // are untouched.
        if (opts.route_by_text) {
            const auto tb0 = Clock::now();
            const double section_load0 = load_ms;
            // Reverse map: reader directory -> the script class it is for.
            std::map<std::string, std::string> dir_class;
            for (const auto& kv : page_recs) {
                if (!kv.second.empty()) dir_class.emplace(kv.second, kv.first);
            }
            std::map<std::string, std::vector<size_t>> groups;
            for (size_t i : jobs) {
                if (reader_dir[i] == opts.rec_dir) continue;
                if (!by_box[i].ok || text_is_blank(by_box[i].text)) continue;
                // Only when the reading contains no character of the script the
                // reader is for (a purely wrong-reader line): a mixed line that
                // still contains that script is left alone.
                auto dc = dir_class.find(reader_dir[i]);
                if (dc == dir_class.end()) continue;
                // Classifier classes han / kana (10-class model) and han_kana (9-class)
                // all read CJK text (code-point class "han_kana").
                auto same_script = [](const std::string& cls, const char* cs) {
                    if (cls == cs) return true;
                    return std::strcmp(cs, "han_kana") == 0 && (cls == "han" || cls == "kana");
                };
                bool own = false;
                for (size_t p = 0; p < by_box[i].text.size();) {
                    const char* cs = cp_script(next_cp(by_box[i].text, &p));
                    if (same_script(dc->second, cs)) { own = true; break; }
                }
                if (own) continue;
                const std::string cls = dominant_script(by_box[i].text);
                if (cls.empty()) continue;
                auto it = page_recs.find(cls);
                if (cls == "han_kana") {
                    for (const char* alt : {"han_kana", "kana", "han"}) {
                        it = page_recs.find(alt);
                        if (it != page_recs.end() && !it->second.empty()) break;
                    }
                }
                if (it == page_recs.end() || it->second.empty()) continue;
                if (it->second == reader_dir[i]) continue;
                if (!ensure_opt(it->second)) continue;  // missing optional reader
                groups[it->second].push_back(i);
            }
            struct RouteGroup {
                std::string dir;
                RecPool* pool = nullptr;
                std::vector<size_t>* boxes = nullptr;
                std::vector<cv::Mat> rcrops;
                std::vector<RecOutcome> outcomes;
                std::string err;
                bool ok = true;
            };
            std::vector<RouteGroup> rgps;
            rgps.reserve(groups.size());
            for (auto& kv : groups) {
                RecPool* pool = get_pool(kv.first, &err, &load_ms);
                if (!pool) return err;
                RouteGroup g;
                g.dir = kv.first;
                g.pool = pool;
                g.boxes = &kv.second;
                g.rcrops.reserve(kv.second.size());
                for (size_t i : kv.second) g.rcrops.push_back(crops[i]);
                rgps.push_back(std::move(g));
            }
            auto run_route_group = [](RouteGroup* g) {
                g->ok = g->pool->run(g->rcrops, &g->outcomes, &g->err);
            };
            {
                std::vector<std::thread> gthreads;
                for (size_t k = 1; k < rgps.size(); ++k)
                    gthreads.emplace_back(run_route_group, &rgps[k]);
                if (!rgps.empty()) run_route_group(&rgps[0]);
                for (std::thread& t : gthreads) t.join();
            }
            for (RouteGroup& g : rgps) {
                if (!g.ok) return "recogniser " + g.dir + ": " + g.err;
                const std::vector<size_t>& gboxes = *g.boxes;
                for (size_t k = 0; k < gboxes.size(); ++k) {
                    const size_t i = gboxes[k];
                    if (!g.outcomes[k].ok || text_is_blank(g.outcomes[k].text)) continue;
                    by_box[i] = g.outcomes[k];
                    reader_dir[i] = g.dir;
                }
            }
            res.stages.rec_ms +=
                elapsed_ms(tb0, Clock::now()) - (load_ms - section_load0);
        }

        // Which lines would pass the line filters before cascade and TTA re-reads:
        // a line revived by a re-read (failed before, passes after) must then reach
        // cascade_revive_conf (0 = off).
        std::vector<char> pre_pass(boxes.size(), 1);
        if (opts.cascade_revive_conf > 0.0) {
            for (size_t i : jobs)
                pre_pass[i] = line_passes_filters(opts, by_box[i].text, by_box[i].confidence,
                                                  routed[i] != 0) ? 1 : 0;
        }

        // Cascade re-read of base-reader lines that the base reader scored below
        // the threshold. Routed per-script lines are left alone; the line filters
        // below see the final (post-cascade) reading and confidence. The cascade
        // time is added to the rec stage.
        if (!opts.cascade_rec_dir.empty() || !opts.cascade_rec2_dir.empty()) {
            const auto tc = Clock::now();
            const double cascade_load0 = load_ms;
            std::vector<size_t> sel;
            auto routed_dir_of = [&](const char* script) -> std::string {
                auto it = page_recs.find(script);
                return it == page_recs.end() ? std::string() : it->second;
            };
            const std::string latin_dir = routed_dir_of("latin");
            std::string cjk_dir = routed_dir_of("han_kana");
            if (cjk_dir.empty()) cjk_dir = routed_dir_of("han");  // 10-class classifier
            int skip_empty = 0, skip_small = 0, skip_symbol = 0;
            for (size_t i : jobs) {
                if (routed[i]) {
                    // Optionally also re-read lines routed to the Latin or CJK reader: the
                    // cascade reader covers those scripts.
                    const bool latin_cjk = (!latin_dir.empty() && reader_dir[i] == latin_dir) ||
                                           (!cjk_dir.empty() && reader_dir[i] == cjk_dir);
                    if (!opts.cascade_routed || !latin_cjk) continue;
                }
                if (cascade_gate_selected(opts, by_box[i])) {
                    const RereadSkip why =
                        reread_skip_reason(opts, crops[i], by_box[i], boxes[i].score);
                    if (why != RereadSkip::None) {
                        if (why == RereadSkip::Empty) ++skip_empty;
                        else if (why == RereadSkip::Small) ++skip_small;
                        else ++skip_symbol;
                        if (std::getenv("QUESEL_OCR_DEBUG_REREAD"))
                            std::fprintf(stderr,
                                         "reread skip stage=cascade box=%zu crop=%dx%d "
                                         "det=%.3f conf=%.3f reason=%d text=%s\n",
                                         i, crops[i].cols, crops[i].rows,
                                         static_cast<double>(boxes[i].score),
                                         static_cast<double>(by_box[i].confidence),
                                         static_cast<int>(why), by_box[i].text.c_str());
                        continue;
                    }
                    sel.push_back(i);
                }
            }
            res.cascade_skipped = skip_empty + skip_small + skip_symbol;
            if (std::getenv("QUESEL_OCR_DEBUG_REREAD")) {
                std::fprintf(stderr,
                             "cascade sel=%zu skipped=%d empty=%d small=%d symbol=%d\n",
                             sel.size(), res.cascade_skipped, skip_empty, skip_small,
                             skip_symbol);
            }
            if (!sel.empty()) {
                // A cascade reader that cannot load is skipped, as if
                // --cascade-rec/--cascade-rec2 were not set.
                const bool has1 = !opts.cascade_rec_dir.empty() &&
                                  ensure_opt(opts.cascade_rec_dir);
                const bool has2 = !opts.cascade_rec2_dir.empty() &&
                                  ensure_opt(opts.cascade_rec2_dir);
                if (has1 || has2) {
                RecPool* pool1 = nullptr;
                RecPool* pool2 = nullptr;
                if (has1) {
                    pool1 = get_pool(opts.cascade_rec_dir, &err, &load_ms);
                    if (!pool1) return err;
                }
                if (has2) {
                    if (has1 && opts.cascade_rec2_dir == opts.cascade_rec_dir) {
                        pool2 = pool1;
                    } else {
                        pool2 = get_pool(opts.cascade_rec2_dir, &err, &load_ms);
                        if (!pool2) return err;
                    }
                }
                std::stable_sort(sel.begin(), sel.end(), [&](size_t a, size_t b) {
                    return crops[a].cols > crops[b].cols;
                });
                std::vector<cv::Mat> cascade_crops;
                cascade_crops.reserve(sel.size());
                for (size_t i : sel) cascade_crops.push_back(crops[i]);
                std::vector<RecOutcome> cascade1_outcomes;
                std::vector<RecOutcome> cascade2_outcomes;
                std::string err1, err2;
                if (has1 && has2 && pool1 != pool2) {
                    std::thread t1([&] {
                        if (!pool1->run(cascade_crops, &cascade1_outcomes, &err1))
                            err1 = std::string("recogniser ") + opts.cascade_rec_dir +
                                   ": " + err1;
                    });
                    std::thread t2([&] {
                        if (!pool2->run(cascade_crops, &cascade2_outcomes, &err2))
                            err2 = std::string("recogniser ") + opts.cascade_rec2_dir +
                                   ": " + err2;
                    });
                    t1.join();
                    t2.join();
                    if (!err1.empty()) return err1;
                    if (!err2.empty()) return err2;
                } else {
                    if (has1) {
                        if (!pool1->run(cascade_crops, &cascade1_outcomes, &err))
                            return "recogniser " + opts.cascade_rec_dir + ": " + err;
                    }
                    if (has2) {
                        if (pool2 == pool1) {
                            cascade2_outcomes = cascade1_outcomes;
                        } else if (!pool2->run(cascade_crops, &cascade2_outcomes, &err)) {
                            return "recogniser " + opts.cascade_rec2_dir + ": " + err;
                        }
                    }
                }
                for (size_t k = 0; k < sel.size(); ++k) {
                    const size_t i = sel[k];
                    double top_conf = static_cast<double>(by_box[i].confidence);
                    if (has1) {
                        const RecOutcome& alt = cascade1_outcomes[k];
                        if (opts.cascade_always || alt.confidence > by_box[i].confidence) {
                            by_box[i] = alt;
                            reader_dir[i] = opts.cascade_rec_dir;
                            routed[i] = 0;
                            cascade_used[i] = 1;
                        }
                        top_conf = std::max(top_conf, static_cast<double>(alt.confidence));
                    }
                    if (has2) {
                        const RecOutcome& alt2 = cascade2_outcomes[k];
                        if (static_cast<double>(alt2.confidence) > top_conf + opts.cascade2_margin) {
                            bool allow = true;
                            if (!opts.cascade2_revive) {
                                // Do not let cascade2 revive a line that would be filtered out
                                // with its base / first-cascade reading.
                                allow = line_passes_filters(opts, by_box[i].text,
                                                            by_box[i].confidence,
                                                            routed[i] != 0);
                            }
                            if (allow) {
                                by_box[i] = alt2;
                                reader_dir[i] = opts.cascade_rec2_dir;
                                routed[i] = 0;
                                cascade_used[i] = 1;
                            }
                        }
                    }
                }
                res.cascade_lines = static_cast<int>(sel.size());
                }
            }
            res.stages.rec_ms +=
                elapsed_ms(tc, Clock::now()) - (load_ms - cascade_load0);
        }

        // Test-time augmentation re-read of lines whose final confidence is
        // below tta_below. Each variant is read by the reader that produced
        // the line's current reading; all variants of all selected lines are
        // batched into one RecPool::run call per reader. The reading with the
        // highest confidence wins (strict >, same as cascade "max"). The TTA
        // time is added to the rec stage.
        const bool tta_enabled = opts.tta_threshold() > 0.0 && !tta_kinds.empty();
        if (tta_enabled) {
            const auto tt0 = Clock::now();
            const double tta_load0 = load_ms;
            std::vector<size_t> sel;
            int skip_empty = 0, skip_small = 0, skip_symbol = 0;
            for (size_t i : jobs) {
                if (!by_box[i].tesseract && reread_gate_signal(opts, by_box[i], opts.tta_gate) <
                    opts.tta_threshold()) {
                    const RereadSkip why =
                        reread_skip_reason(opts, crops[i], by_box[i], boxes[i].score);
                    if (why != RereadSkip::None) {
                        if (why == RereadSkip::Empty) ++skip_empty;
                        else if (why == RereadSkip::Small) ++skip_small;
                        else ++skip_symbol;
                        if (std::getenv("QUESEL_OCR_DEBUG_REREAD"))
                            std::fprintf(stderr,
                                         "reread skip stage=tta box=%zu crop=%dx%d "
                                         "det=%.3f conf=%.3f reason=%d text=%s\n",
                                         i, crops[i].cols, crops[i].rows,
                                         static_cast<double>(boxes[i].score),
                                         static_cast<double>(by_box[i].confidence),
                                         static_cast<int>(why), by_box[i].text.c_str());
                        continue;
                    }
                    sel.push_back(i);
                }
            }
            res.tta_skipped = skip_empty + skip_small + skip_symbol;
            if (std::getenv("QUESEL_OCR_DEBUG_REREAD")) {
                std::fprintf(stderr,
                             "tta sel=%zu skipped=%d empty=%d small=%d symbol=%d\n",
                             sel.size(), res.tta_skipped, skip_empty, skip_small,
                             skip_symbol);
            }
            // --tta-orient: run the line orientation classifier on the
            // candidate lines first and keep the rot180 re-read only when the
            // line looks upside down.  Other variants are unaffected.
            const bool orient_gate =
                has_orient && !opts.tta_orient_all &&
                std::find(tta_kinds.begin(), tta_kinds.end(), TtaKind::Rot180) !=
                    tta_kinds.end();
            std::vector<float> orient_p180(boxes.size(), 1.f);
            double orient_ms = 0.0;
            int orient_skip = 0;
            if (!sel.empty()) {
                if (!opts.tta_orient_dir.empty() && !has_orient &&
                    std::find(tta_kinds.begin(), tta_kinds.end(), TtaKind::Rot180) !=
                        tta_kinds.end())
                    add_missing(opts.tta_orient_dir);
                if (orient_gate) {
                    const auto to0 = Clock::now();
                    std::string oerr;
                    const bool orient_ok = cls_pool->run(
                        sel.size(),
                        [&](size_t k, int, ncnn::UnlockedPoolAllocator& blob_alloc,
                            ncnn::UnlockedPoolAllocator& ws_alloc, std::string* terr) {
                            const size_t i = sel[k];
                            ncnn::Mat in;
                            OrientPrediction p;
                            std::string e;
                            if (!orient.prepare(crops[i], &in, &e) ||
                                !orient.classify_prepared(in, &p, &blob_alloc, &ws_alloc,
                                                          &e)) {
                                *terr = e;
                                return false;
                            }
                            orient_p180[i] = p.p180;
                            return true;
                        },
                        &oerr);
                    if (!orient_ok) return "orientation classifier: " + oerr;
                    for (size_t i : sel) {
                        if (static_cast<double>(orient_p180[i]) < opts.tta_orient_thresh)
                            ++orient_skip;
                    }
                    orient_ms = elapsed_ms(to0, Clock::now());
                }
                struct VariantJob {
                    size_t box = 0;
                    cv::Mat crop;
                    std::array<double, 9> geom{};
                    double geom_h = 0.0;
                    int geom_w = 0;
                };
                std::map<std::string, std::vector<VariantJob>> groups;
                std::vector<char> reread(boxes.size(), 0);
                for (size_t i : sel) {
                    for (TtaKind kind : tta_kinds) {
                        if (kind == TtaKind::Rot180 && orient_gate &&
                            static_cast<double>(orient_p180[i]) <
                                opts.tta_orient_thresh)
                            continue;
                        cv::Mat vc;
                        std::array<double, 9> v2c{};
                        double gh = 0.0;
                        int gw = 0;
                        if (!make_tta_variant(crops[i], kind, &vc, &v2c, &gh, &gw)) continue;
                        if (vc.empty() || vc.rows < 2 || vc.cols < 2) continue;
                        VariantJob vj;
                        vj.box = i;
                        vj.crop = vc;
                        vj.geom = mat_mul(geom_by_box[i].m, v2c);
                        vj.geom_h = gh;
                        vj.geom_w = gw;
                        groups[reader_dir[i]].push_back(std::move(vj));
                        reread[i] = 1;
                    }
                }
                struct TtaGroup {
                    std::string dir;
                    RecPool* pool = nullptr;
                    std::vector<VariantJob>* vjs = nullptr;
                    std::vector<cv::Mat> tcrops;
                    std::vector<RecOutcome> outcomes;
                    std::string err;
                    bool ok = true;
                };
                std::vector<TtaGroup> tgroups;
                tgroups.reserve(groups.size());
                for (auto& kv : groups) {
                    std::vector<VariantJob>& vjs = kv.second;
                    std::stable_sort(vjs.begin(), vjs.end(),
                                     [](const VariantJob& a, const VariantJob& b) {
                                         return a.crop.cols > b.crop.cols;
                                     });
                    RecPool* pool = get_pool(kv.first, &err, &load_ms);
                    if (!pool) return err;
                    TtaGroup g;
                    g.dir = kv.first;
                    g.pool = pool;
                    g.vjs = &vjs;
                    g.tcrops.reserve(vjs.size());
                    for (const VariantJob& vj : vjs) g.tcrops.push_back(vj.crop);
                    tgroups.push_back(std::move(g));
                }
                auto run_tta_group = [](TtaGroup* g) {
                    g->ok = g->pool->run(g->tcrops, &g->outcomes, &g->err);
                };
                {
                    std::vector<std::thread> gthreads;
                    for (size_t k = 1; k < tgroups.size(); ++k)
                        gthreads.emplace_back(run_tta_group, &tgroups[k]);
                    if (!tgroups.empty()) run_tta_group(&tgroups[0]);
                    for (std::thread& t : gthreads) t.join();
                }
                for (TtaGroup& g : tgroups) {
                    if (!g.ok) return "recogniser " + g.dir + ": " + g.err;
                    const std::vector<VariantJob>& vjs = *g.vjs;
                    for (size_t k = 0; k < vjs.size(); ++k) {
                        const size_t i = vjs[k].box;
                        const RecOutcome& alt = g.outcomes[k];
                        if (static_cast<double>(alt.confidence) >
                            static_cast<double>(by_box[i].confidence) + opts.tta_margin) {
                            if (turned_line(opts, alt, static_cast<double>(by_box[i].confidence))) pre_pass[i] = 1;
                            by_box[i] = alt;
                            geom_by_box[i] = {vjs[k].geom, vjs[k].geom_h, vjs[k].geom_w};
                            chosen_crops[i] = vjs[k].crop;
                        }
                    }
                }
                int n_reread = 0;
                for (size_t i : jobs) {
                    if (reread[i]) tta_reread_all[i] = 1;
                    n_reread += reread[i];
                }
                res.tta_lines = n_reread;
            }
            res.stages.rec_ms += elapsed_ms(tt0, Clock::now()) - (load_ms - tta_load0);
            if (orient_gate && std::getenv("QUESEL_OCR_DEBUG_ORIENT")) {
                std::fprintf(stderr, "orient-gate lines=%zu skipped=%d ms=%.2f\n",
                             sel.size(), orient_skip, orient_ms);
            }
        }

        // --det-curved-dual: for curved lines also read the flat quad crop with
        // the same reader that produced the line's final reading, and keep the
        // higher-confidence reading together with its geometry for word boxes.
        if (opts.det_curved_dual) {
            const auto td0 = Clock::now();
            std::map<std::string, std::vector<size_t>> dual_groups;
            for (size_t i : jobs) {
                if (is_curved[i] && alt_valid[i]) dual_groups[reader_dir[i]].push_back(i);
            }
            for (auto& kv : dual_groups) {
                std::vector<size_t>& sel = kv.second;
                std::stable_sort(sel.begin(), sel.end(), [&](size_t a, size_t b) {
                    return alt_crops[a].cols > alt_crops[b].cols;
                });
                RecPool* pool = get_pool(kv.first, &err);
                if (!pool) return err;
                std::vector<cv::Mat> dcrops;
                dcrops.reserve(sel.size());
                for (size_t i : sel) dcrops.push_back(alt_crops[i]);
                std::vector<RecOutcome> dout;
                if (!pool->run(dcrops, &dout, &err)) {
                    return "recogniser " + kv.first + ": " + err;
                }
                for (size_t k = 0; k < sel.size(); ++k) {
                    const size_t i = sel[k];
                    if (dout[k].confidence > by_box[i].confidence) {
                        by_box[i] = dout[k];
                        geom_by_box[i] = {alt_to_image[i],
                                          static_cast<double>(alt_crops[i].rows),
                                          alt_crops[i].cols};
                        chosen_crops[i] = alt_crops[i];
                        is_curved[i] = 0;
                    }
                }
            }
            res.stages.rec_ms += elapsed_ms(td0, Clock::now());
        }

        // --rec-ckb: on a Sorani Kurdish page (decided from the final
        // Arabic-reader readings), re-read every Arabic-reader line with the
        // Kurdish reader; loaded lazily on the first triggered page.
        if (!opts.rec_ckb_dir.empty()) {
            const auto tckb0 = Clock::now();
            const double ckb_load0 = load_ms;
            std::string arabic_dir;
            auto ait = page_recs.find("arabic");
            if (ait != page_recs.end() && !ait->second.empty())
                arabic_dir = ait->second;
            if (!arabic_dir.empty()) {
                std::vector<size_t> arabic_lines;
                int sorani_lines = 0;
                double lex_llr = 0.0;
                int lex_words = 0;
                for (size_t i : jobs) {
                    if (reader_dir[i] != arabic_dir) continue;
                    arabic_lines.push_back(i);
                    if (has_sorani_letter(by_box[i].text)) ++sorani_lines;
                    if (!opts.ckb_route_lex_dir.empty())
                        ckb_route_llr(by_box[i].text, ar_lex, ckb_route_lex,
                                      static_cast<float>(opts.ckb_route_lex_oov),
                                      &lex_llr, &lex_words);
                }
                const int arabic_n = static_cast<int>(arabic_lines.size());
                res.ckb_arabic_lines = arabic_n;
                res.ckb_sorani_lines = sorani_lines;
                res.ckb_lex_llr = lex_llr;
                res.ckb_lex_words = lex_words;
                std::vector<std::string> ar_texts;
                for (size_t i : arabic_lines) ar_texts.push_back(by_box[i].text);
                const bool trigger =
                    !not_kurdish(ar_texts) &&
                    (ckb_page_is_kurdish(arabic_n, sorani_lines, opts.ckb_min_lines) ||
                     (arabic_n > 0 && lex_words > 0 && lex_llr > opts.ckb_route_lex_margin &&
                      lex_rule_applies(ar_texts, sorani_lines)));
                res.ckb_triggered = trigger ? 1 : 0;
                if (trigger && !arabic_lines.empty() && ensure_opt(opts.rec_ckb_dir)) {
                    res.ckb_lines = arabic_n;
                    RecPool* pool = get_pool(opts.rec_ckb_dir, &err, &load_ms);
                    if (!pool) return err;
                    std::vector<cv::Mat> rcrops;
                    rcrops.reserve(arabic_lines.size());
                    for (size_t i : arabic_lines) rcrops.push_back(chosen_crops[i]);
                    std::vector<RecOutcome> outs;
                    if (!pool->run(rcrops, &outs, &err)) {
                        return "recogniser " + opts.rec_ckb_dir + ": " + err;
                    }
                    for (size_t k = 0; k < arabic_lines.size(); ++k) {
                        const size_t i = arabic_lines[k];
                        if (!outs[k].ok || text_is_blank(outs[k].text)) continue;
                        by_box[i] = outs[k];
                        reader_dir[i] = opts.rec_ckb_dir;
                        routed[i] = reader_dir[i] != opts.rec_dir ? 1 : 0;
                    }
                }
                if (!opts.rec_arabic_ext_dir.empty() && arabic_n > 0) {
                    // --rec-arabic-ext, as in the default scheduler.
                    std::vector<float> confs;
                    std::vector<std::string> now_texts;
                    for (size_t i : arabic_lines) {
                        confs.push_back(by_box[i].confidence);
                        now_texts.push_back(by_box[i].text);
                    }
                    const int page = trigger ? !sorani_letters_page(now_texts) : arabic_ext_page(ar_texts, confs);
                    if (page > 0 && ensure_opt(opts.rec_arabic_ext_dir)) {
                        RecPool* pool = get_pool(opts.rec_arabic_ext_dir, &err, &load_ms);
                        if (!pool) return err;
                        std::vector<cv::Mat> rcrops;
                        std::vector<RecOutcome> outs;
                        bool use = page == 2;
                        if (!use) {
                            const std::vector<size_t> tried = longest_lines(ar_texts);
                            for (size_t k : tried) rcrops.push_back(chosen_crops[arabic_lines[k]]);
                            if (!pool->run(rcrops, &outs, &err))
                                return "recogniser " + opts.rec_arabic_ext_dir + ": " + err;
                            std::vector<std::pair<float, float>> c;
                            std::vector<std::string> texts;
                            for (size_t k = 0; k < tried.size(); ++k) {
                                c.emplace_back(confs[tried[k]], outs[k].ok ? outs[k].confidence : 0.f);
                                texts.push_back(outs[k].text);
                            }
                            use = arabic_ext_wins(c, trigger, texts);
                        }
                        if (use) {
                            rcrops.clear();
                            for (size_t i : arabic_lines) rcrops.push_back(chosen_crops[i]);
                            if (!pool->run(rcrops, &outs, &err))
                                return "recogniser " + opts.rec_arabic_ext_dir + ": " + err;
                            for (size_t k = 0; k < arabic_lines.size(); ++k) {
                                const size_t i = arabic_lines[k];
                                if (!outs[k].ok || text_is_blank(outs[k].text) ||
                                    outs[k].confidence < by_box[i].confidence - opts.arabic_ext_keep)
                                    continue;
                                by_box[i] = outs[k];
                                reader_dir[i] = opts.rec_arabic_ext_dir;
                                routed[i] = 1;
                            }
                            res.ckb_triggered = 0;
                        }
                    }
                }
            }
            res.stages.rec_ms += elapsed_ms(tckb0, Clock::now()) - (load_ms - ckb_load0);
        }

        // --rec-arabic-numbers, as in the default scheduler.
        if (!opts.rec_arabic_numbers_dir.empty()) {
            const auto ait = page_recs.find("arabic");
            std::vector<size_t> lines;
            for (size_t i : jobs)
                if (ait != page_recs.end() && reader_dir[i] == ait->second && by_box[i].ok &&
                    may_hold_number(by_box[i]))
                    lines.push_back(i);
            if (!lines.empty()) {
                std::vector<std::string> texts;
                for (size_t i : jobs)
                    if (by_box[i].ok) texts.push_back(by_box[i].text);
                if (stray_arabic_page(texts)) lines.clear();
            }
            if (!lines.empty() && ensure_opt(opts.rec_arabic_numbers_dir)) {
                const auto tn0 = Clock::now();
                const double num_load0 = load_ms;
                RecPool* pool = get_pool(opts.rec_arabic_numbers_dir, &err, &load_ms);
                if (!pool) return err;
                std::vector<cv::Mat> rcrops;
                for (size_t i : lines) rcrops.push_back(chosen_crops[i]);
                std::vector<RecOutcome> outs;
                if (!pool->run(rcrops, &outs, &err))
                    return "recogniser " + opts.rec_arabic_numbers_dir + ": " + err;
                for (size_t k = 0; k < lines.size(); ++k) {
                    RecOutcome merged;
                    if (outs[k].ok && merge_numbers(by_box[lines[k]], outs[k], &merged))
                        by_box[lines[k]] = std::move(merged);
                }
                res.stages.rec_ms += elapsed_ms(tn0, Clock::now()) - (load_ms - num_load0);
            }
        }

        // --lang-route, as in the default scheduler.
        if (!opts.lang_route_dir.empty() && !opts.lang_rec_dirs.empty()) {
            const auto tl0 = Clock::now();
            const double lang_load0 = load_ms;
            std::vector<std::string> texts;
            for (size_t i : jobs)
                if (by_box[i].ok) texts.push_back(by_box[i].text);
            const int lang = page_language(texts, &res);
            const std::string dir = lang < 0 ? std::string() : opts.lang_rec_dirs.at(res.page_language);
            if (lang >= 0 && ensure_opt(dir)) {
                RecPool* pool = get_pool(dir, &err, &load_ms);
                if (!pool) return err;
                std::vector<size_t> idx;
                std::vector<cv::Mat> rcrops;
                for (size_t i : jobs) {
                    if (!by_box[i].ok || !lang_route.has_script_word(lang, by_box[i].text)) continue;
                    idx.push_back(i);
                    rcrops.push_back(chosen_crops[i]);
                }
                std::vector<RecOutcome> outs;
                if (!rcrops.empty() && !pool->run(rcrops, &outs, &err))
                    return "recogniser " + dir + ": " + err;
                for (size_t k = 0; k < idx.size(); ++k) {
                    if (!outs[k].ok || text_is_blank(outs[k].text)) continue;
                    RecOutcome merged;
                    const int n = lang_route.merge(lang, by_box[idx[k]], outs[k], &merged);
                    if (n > 0) by_box[idx[k]] = std::move(merged);
                    res.lang_words += n;
                }
            }
            res.stages.rec_ms += elapsed_ms(tl0, Clock::now()) - (load_ms - lang_load0);
        }

        // ---- rescue re-reads (--tall-restack / --invert-reread) ----
        // Same idea as the default scheduler's block: restack a low-confidence
        // tall column onto one row, then try inverted / grey-stretched crops on
        // dark or saturated low-confidence crops; keep the better reading.
        if (opts.tall_restack || opts.invert_reread) {
            const auto tres0 = Clock::now();
            const double rescue_load0 = load_ms;
            std::string rescue_arabic_dir;
            {
                auto ait = page_recs.find("arabic");
                if (ait != page_recs.end()) rescue_arabic_dir = ait->second;
            }
            auto read_batch = [&](const std::string& dir,
                                  const std::vector<cv::Mat>& cs,
                                  std::vector<RecOutcome>* out) {
                out->assign(cs.size(), RecOutcome{});
                if (cs.empty() || !ensure_opt(dir)) return;
                RecPool* pool = get_pool(dir, &err, &load_ms);
                if (!pool) return;
                std::vector<RecOutcome> o;
                if (!pool->run(cs, &o, &err)) return;
                *out = std::move(o);
            };
            std::vector<size_t> rs_jobs;
            std::vector<RestackResult> rs(boxes.size());
            if (opts.tall_restack) {
                RestackParams rp;
                rp.min_aspect = opts.tall_restack_min_aspect;
                rp.valley_frac = opts.tall_restack_valley;
                rp.min_cell = opts.tall_restack_min_cell;
                rp.max_cell = opts.tall_restack_max_cell;
                rp.gap_frac = opts.tall_restack_gap;
                rp.target = opts.tall_restack_target;
                for (size_t i : jobs) {
                    if (!valid[i] || is_curved[i]) continue;
                    if (!box_is_tall(boxes[i].pts, rp.min_aspect)) continue;
                    if (reread_gate_signal(opts, by_box[i], opts.tall_restack_gate) >=
                        opts.tall_restack_below)
                        continue;
                    if (reread_skip_reason(opts, chosen_crops[i], by_box[i],
                                           boxes[i].score) != RereadSkip::None)
                        continue;
                    RestackResult r = make_tall_restack(
                        chosen_crops[i], geom_by_box[i].m, rp);
                    if (!r.ok) continue;
                    rs[i] = std::move(r);
                    rs_jobs.push_back(i);
                    ++res.restack_lines;
                }
            }
            if (!rs_jobs.empty()) {
                struct RJob {
                    size_t i = 0;
                    std::vector<std::string> dirs;
                    std::vector<RecOutcome> outs;
                };
                std::vector<RJob> rjobs(rs_jobs.size());
                std::map<std::string, std::vector<std::pair<size_t, size_t>>> groups;
                for (size_t k = 0; k < rs_jobs.size(); ++k) {
                    const size_t i = rs_jobs[k];
                    RJob& rj = rjobs[k];
                    rj.i = i;
                    rj.dirs.push_back(reader_dir[i]);
                    if (!opts.cascade_rec_dir.empty())
                        rj.dirs.push_back(opts.cascade_rec_dir);
                    if (!opts.cascade_rec2_dir.empty())
                        rj.dirs.push_back(opts.cascade_rec2_dir);
                    std::vector<std::string> uniq;
                    for (const std::string& d : rj.dirs)
                        if (!d.empty() &&
                            std::find(uniq.begin(), uniq.end(), d) == uniq.end())
                            uniq.push_back(d);
                    rj.dirs = std::move(uniq);
                    rj.outs.assign(rj.dirs.size(), RecOutcome{});
                    for (size_t s = 0; s < rj.dirs.size(); ++s)
                        groups[rj.dirs[s]].push_back({k, s});
                }
                for (const auto& g : groups) {
                    std::vector<cv::Mat> cs;
                    cs.reserve(g.second.size());
                    for (const auto& e : g.second) cs.push_back(rs[rjobs[e.first].i].row);
                    std::vector<RecOutcome> out;
                    read_batch(g.first, cs, &out);
                    for (size_t c = 0; c < g.second.size(); ++c)
                        rjobs[g.second[c].first].outs[g.second[c].second] = out[c];
                }
                for (RJob& rj : rjobs) {
                    int best = -1;
                    for (size_t s = 0; s < rj.outs.size(); ++s) {
                        if (!rj.outs[s].ok || text_is_blank(rj.outs[s].text)) continue;
                        if (best < 0 ||
                            rj.outs[s].confidence >
                                rj.outs[static_cast<size_t>(best)].confidence)
                            best = static_cast<int>(s);
                    }
                    if (best < 0) continue;
                    const RecOutcome& b = rj.outs[static_cast<size_t>(best)];
                    const size_t i = rj.i;
                    if (!(b.confidence >
                          by_box[i].confidence + opts.tall_restack_margin))
                        continue;
                    const std::string& dir = rj.dirs[static_cast<size_t>(best)];
                    const bool cascade_dir =
                        dir == opts.cascade_rec_dir || dir == opts.cascade_rec2_dir;
                    if (cascade_dir) routed[i] = 0;
                    else if (dir != reader_dir[i])
                        routed[i] = dir != opts.rec_dir ? 1 : 0;
                    const bool weak = !rescue_arabic_dir.empty() &&
                                      reader_dir[i] == rescue_arabic_dir;
                    by_box[i] = b;
                    reader_dir[i] = dir;
                    rescued[i] = 1;
                    rescue_weak[i] = weak ? 1 : 0;
                    chosen_crops[i] = rs[i].row;
                    geom_by_box[i].m = identity9;
                    geom_by_box[i].h = static_cast<double>(chosen_crops[i].rows);
                    geom_by_box[i].w = chosen_crops[i].cols;
                    geom_by_box[i].cells = std::move(rs[i].cells);
                    ++res.restack_changed;
                }
            }
            if (opts.invert_reread) {
                std::vector<size_t> iv_jobs;
                std::vector<std::vector<cv::Mat>> iv_crops(boxes.size());
                for (size_t i : jobs) {
                    if (!valid[i] || is_curved[i]) continue;
                    if (by_box[i].tesseract) continue;  // as sure of nonsense as of text
                    if (reread_gate_signal(opts, by_box[i], opts.invert_reread_gate) >=
                        opts.invert_reread_below)
                        continue;
                    if (reread_skip_reason(opts, chosen_crops[i], by_box[i],
                                           boxes[i].score) != RereadSkip::None)
                        continue;
                    const PolarityInfo pol = analyse_polarity(
                        chosen_crops[i], opts.invert_reread_sat,
                        opts.invert_reread_border);
                    if (!pol.ok || (!pol.dark_bg && !pol.saturated)) continue;
                    std::vector<cv::Mat> vars;
                    for (const std::string& name : opts.invert_reread_variants) {
                        cv::Mat v;
                        if (name == "invert") v = make_inverted(chosen_crops[i]);
                        else if (name == "gray") v = make_gray_stretch(chosen_crops[i]);
                        if (!v.empty() && v.rows >= 2 && v.cols >= 2)
                            vars.push_back(std::move(v));
                    }
                    if (vars.empty()) continue;
                    iv_crops[i] = std::move(vars);
                    iv_jobs.push_back(i);
                    ++res.invert_lines;
                }
                if (!iv_jobs.empty()) {
                    struct IJob {
                        size_t i = 0;
                        std::vector<RecOutcome> outs;
                    };
                    std::vector<IJob> ijobs(iv_jobs.size());
                    std::map<std::string, std::vector<std::pair<size_t, size_t>>> groups;
                    for (size_t k = 0; k < iv_jobs.size(); ++k) {
                        const size_t i = iv_jobs[k];
                        ijobs[k].i = i;
                        ijobs[k].outs.assign(iv_crops[i].size(), RecOutcome{});
                        for (size_t s = 0; s < iv_crops[i].size(); ++s)
                            groups[reader_dir[i]].push_back({k, s});
                    }
                    for (const auto& g : groups) {
                        std::vector<cv::Mat> cs;
                        cs.reserve(g.second.size());
                        for (const auto& e : g.second)
                            cs.push_back(iv_crops[ijobs[e.first].i][e.second]);
                        std::vector<RecOutcome> out;
                        read_batch(g.first, cs, &out);
                        for (size_t c = 0; c < g.second.size(); ++c)
                            ijobs[g.second[c].first].outs[g.second[c].second] = out[c];
                    }
                    for (IJob& ij : ijobs) {
                        int best = -1;
                        for (size_t s = 0; s < ij.outs.size(); ++s) {
                            if (!ij.outs[s].ok || text_is_blank(ij.outs[s].text)) continue;
                            if (best < 0 ||
                                ij.outs[s].confidence >
                                    ij.outs[static_cast<size_t>(best)].confidence)
                                best = static_cast<int>(s);
                        }
                        if (best < 0) continue;
                        const RecOutcome& b = ij.outs[static_cast<size_t>(best)];
                        if (!(b.confidence >
                              by_box[ij.i].confidence + opts.invert_reread_margin))
                            continue;
                        by_box[ij.i] = b;
                        rescued[ij.i] = 1;
                        rescue_weak[ij.i] =
                            (!rescue_arabic_dir.empty() &&
                             reader_dir[ij.i] == rescue_arabic_dir) ? 1 : 0;
                        ++res.invert_changed;
                    }
                }
            }
            res.stages.rec_ms += elapsed_ms(tres0, Clock::now()) - (load_ms - rescue_load0);
            if (std::getenv("QUESEL_OCR_DEBUG_REREAD"))
                std::fprintf(stderr,
                             "rescue restack tried=%d changed=%d invert tried=%d "
                             "changed=%d\n",
                             res.restack_lines, res.restack_changed, res.invert_lines,
                             res.invert_changed);
        }

        // Optional: spell Arabic-script lines in the Persian/Kurdish variant
        // when the line itself uses those letters (see normalise_arabic_variants).
        if (opts.arabic_variant_norm) {
            // Page context: if any line uses letters outside the Arabic core
            // alphabet the page is Persian/Kurdish, so spell the ambiguous
            // Arabic forms that way on every line of the page.
            // Persian/Urdu pages also use peh/tcheh/jeh/gaf but keep HEH, so
            // HEH -> AE needs a Kurdish-only letter on the page.
            bool page_ext = false, page_kurdish = false;
            for (size_t i : jobs) {
                for (size_t p = 0; p < by_box[i].text.size();) {
                    const uint32_t cp = next_cp(by_box[i].text, &p);
                    if (is_kurdish_ext_cp(cp)) page_ext = true;
                    if (is_kurdish_only_cp(cp)) { page_kurdish = true; break; }
                }
                if (page_kurdish) break;
            }
            if (page_ext) {
                for (size_t i : jobs)
                    by_box[i].text =
                        normalise_arabic_variants(by_box[i].text, true, page_kurdish);
            }
        }

        const bool debug_lines = std::getenv("QUESEL_OCR_DEBUG_LINES") != nullptr;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (!valid[i]) continue;
            const RecOutcome& oc = by_box[i];
            const double rescue_conf =
                rescue_weak[i] ? opts.rescue_min_conf_arabic : -1.0;
            const bool rescue_th =
                rescue_threshold_active(opts, rescued[i] != 0, rescue_conf);
            const bool pass_blank = oc.ok && !text_is_blank(oc.text) &&
                                    line_passes_filters(opts, oc.text, oc.confidence,
                                                        routed[i] != 0, rescued[i] != 0,
                                                        rescue_conf) &&
                                    (rescue_th || pre_pass[i] ||
                                     static_cast<double>(oc.confidence) >=
                                         opts.cascade_revive_conf);
            if (debug_lines) {
                double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
                for (int j = 0; j < 4; ++j) {
                    const double px = static_cast<double>(boxes[i].pts[j].x);
                    const double py = static_cast<double>(boxes[i].pts[j].y);
                    x0 = std::min(x0, px);
                    y0 = std::min(y0, py);
                    x1 = std::max(x1, px);
                    y1 = std::max(y1, py);
                }
                std::fprintf(
                    stderr,
                    "line box=%zu pass=%d cls=%s p1=%.3f top2=%s p2=%.3f reader=%s "
                    "routed=%d conf=%.3f cascade=%d tta=%d x=%.1f y=%.1f w=%.1f h=%.1f "
                    "crop=%dx%d text=%s\n",
                    i, pass_blank ? 1 : 0, diag_cls[i].c_str(),
                    static_cast<double>(diag_p1[i]), diag_top2[i].c_str(),
                    static_cast<double>(diag_p2[i]), reader_dir[i].c_str(),
                    routed[i] ? 1 : 0, static_cast<double>(oc.ok ? oc.confidence : 0.f),
                    cascade_used[i] ? 1 : 0, tta_reread_all[i] ? 1 : 0,
                    x0, y0, x1 - x0, y1 - y0, crops[i].cols, crops[i].rows,
                    oc.ok ? oc.text.c_str() : "<fail>");
            }
            if (!oc.ok || text_is_blank(oc.text)) continue;
            if (!line_passes_filters(opts, oc.text, oc.confidence, routed[i] != 0,
                                     rescued[i] != 0, rescue_conf))
                continue;
            if (!rescue_th && !pre_pass[i] &&
                !(static_cast<double>(oc.confidence) >= opts.cascade_revive_conf))
                continue;
            TextLine line;
            line.text = oc.text;
            for (int j = 0; j < 4; ++j) {
                line.points[j].x = static_cast<float>(
                    std::lround(static_cast<double>(boxes[i].pts[j].x)));
                line.points[j].y = static_cast<float>(
                    std::lround(static_cast<double>(boxes[i].pts[j].y)));
            }
            line.confidence = oc.confidence;
            line.det_confidence = boxes[i].score;
            line.reader = reader_dir[i];
            line.min_prob = oc.min_prob;
            line.min_margin = oc.min_margin;
            const CropGeom& g = geom_by_box[i];
            CtcAlignResult aligned =
                g.cells.empty()
                    ? ctc_align(oc.chars, oc.resized_width, oc.num_frames, g.m, g.h,
                                g.w, oc.padded_width)
                    : ctc_align_cells(oc.chars, oc.resized_width, oc.num_frames, g.cells,
                                      g.w, oc.padded_width);
            if (is_curved[i]) {
                for (Word& w : aligned.words)
                    for (Point& p : w.points) p = curved_strip[i].map(p.x, p.y);
                for (Char& c : aligned.chars)
                    for (Point& p : c.points) p = curved_strip[i].map(p.x, p.y);
                ++res.curved_lines;
            }
            line.words = std::move(aligned.words);
            line.chars = std::move(aligned.chars);
            assign_word_texts(line.text, line.points, line.confidence, &line.words);
            res.lines.push_back(line);
        }
        res.stages.load_ms = load_ms;
        res.stages.total_ms = elapsed_ms(t0, Clock::now());
        fix_ar_spelling();
        fix_look_alikes();
        note_flat_missing(flat_missing);
        std::sort(res.missing_models.begin(), res.missing_models.end());
        *result = res;
        return std::string();
    }
};

Engine::Engine() : impl_(new Impl) {}

Engine::~Engine() = default;

std::string Engine::init(const Options& opts) {
    impl_->initialized = false;
    return impl_->init(opts);
}

std::string Engine::run(const cv::Mat& bgr, ImageResult* result) {
    // Options::perf_hint: ADPF session over the engine threads (perf_hint.h).
    const Options& po = impl_->opts;
    const auto perf_t0 = std::chrono::steady_clock::now();
    if (po.perf_hint > 0) {
        const std::string pe = impl_->perf_hint.begin(
            po.perf_hint, static_cast<int64_t>(po.perf_hint_target_ms) * 1000000LL, po.threads,
            po.perf_hint_tick_ms);
        if (!pe.empty() && !impl_->perf_hint_warned) {
            std::fprintf(stderr, "%s\n", pe.c_str());
            impl_->perf_hint_warned = true;
        }
    }
    std::string r = impl_->run(bgr, result);
    if (po.perf_hint > 0)
        impl_->perf_hint.end(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - perf_t0).count());
    if (impl_->sched && impl_->opts.max_readers > 0) {
        for (const std::string& d : impl_->sched->drop_readers(static_cast<size_t>(impl_->opts.max_readers))) {
            // Looked up again when a page needs it.
            std::lock_guard<std::mutex> lk(impl_->optional_m);
            impl_->optional_ok.erase(d);
        }
    }
    static const bool trim_each = [] {
        const char* e = std::getenv("QUESEL_OCR_TRIM_EACH");
        return e && *e && *e != '0';
    }();
    if (trim_each) trim();
    static const bool rss_log = [] {
        const char* e = std::getenv("QUESEL_OCR_RSS_LOG");
        return e && *e && *e != '0';
    }();
    if (rss_log) {
        std::ifstream st("/proc/self/status");
        std::string line, rss, hwm;
        while (std::getline(st, line)) {
            if (line.rfind("VmRSS:", 0) == 0) rss = line.substr(6);
            if (line.rfind("VmHWM:", 0) == 0) hwm = line.substr(6);
        }
        std::fprintf(stderr, "rss lines=%zu rss=%s hwm=%s\n",
                     result ? result->lines.size() : 0, rss.c_str(), hwm.c_str());
    }
    static const bool arspace_log = [] {
        const char* e = std::getenv("QUESEL_OCR_DEBUG_ARSPACE");
        return e && *e && *e != '0';
    }();
    if (arspace_log && result) {
        std::fprintf(stderr, "arspace ins=%d del=%d\n", result->ar_spaces_inserted,
                     result->ar_spaces_deleted);
    }
    return r;
}

void Engine::trim() {
    if (!impl_->initialized) return;
    impl_->det.trim();
    if (impl_->has_det_photo) impl_->det_photo.trim();
    if (impl_->sched) impl_->sched->trim();
    if (impl_->cls_pool) impl_->cls_pool->trim();
#if defined(__GLIBC__)
    malloc_trim(0);
#elif defined(__ANDROID__) && defined(M_PURGE)
    mallopt(M_PURGE, 0);
#endif
}

std::string Engine::run_pixels(const uint8_t* data, int width, int height, int stride_bytes,
                               PixelFormat fmt, ImageResult* result) {
    if (!result) return "run_pixels: null result";
    if (!data) return "run_pixels: null data";
    if (width <= 0 || height <= 0) return "run_pixels: empty image";
    const bool rgb = fmt == PixelFormat::RGB888 || fmt == PixelFormat::BGR888;
    const int channels = rgb ? 3 : 4;
    if (stride_bytes < width * channels)
        return "run_pixels: stride_bytes too small";

    const auto t0 = Clock::now();
    cv::Mat bgr;
    uint8_t* p = const_cast<uint8_t*>(data);
    switch (fmt) {
        case PixelFormat::RGBA8888: {
            const cv::Mat src(height, width, CV_8UC4, p, stride_bytes);
            cv::cvtColor(src, bgr, cv::COLOR_RGBA2BGR);
            break;
        }
        case PixelFormat::BGRA8888: {
            const cv::Mat src(height, width, CV_8UC4, p, stride_bytes);
            cv::cvtColor(src, bgr, cv::COLOR_BGRA2BGR);
            break;
        }
        case PixelFormat::RGB888: {
            const cv::Mat src(height, width, CV_8UC3, p, stride_bytes);
            cv::cvtColor(src, bgr, cv::COLOR_RGB2BGR);
            break;
        }
        case PixelFormat::BGR888:
            bgr = cv::Mat(height, width, CV_8UC3, p, stride_bytes).clone();
            break;
        default:
            return "run_pixels: unknown pixel format";
    }
    const double conv_ms = elapsed_ms(t0, Clock::now());
    const std::string err = impl_->run(bgr, result);
    if (!err.empty()) return err;
    result->stages.decode_ms += conv_ms;
    return std::string();
}

bool Engine::initialized() const { return impl_->initialized; }

}  // namespace quesel_ocr
