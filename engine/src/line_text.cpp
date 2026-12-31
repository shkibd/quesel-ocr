#include "line_text.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "cv_compat.h"
#include "util.h"
#include "word_space.h"
namespace quesel_ocr {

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

std::string no_spaces(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    return s;
}

namespace {
int distance_of(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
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

std::vector<uint32_t> cps_of(const std::string& s) {
    std::vector<uint32_t> v;
    for (size_t i = 0; i < s.size();) v.push_back(next_cp(s, &i));
    return v;
}
}  // namespace

int edit_distance(const std::string& a, const std::string& b) { return distance_of(cps_of(a), cps_of(b)); }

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

bool lost_only_sign_spaces(const std::string& alt, const std::string& text) {
    const auto separator = [](uint32_t c) {
        return c == '-' || c == '|' || c == '>' || c == '+' || c == 0xB7 || c == 0x2013 || c == 0x2014 || c == 0x2022 ||
               c == 0x2192 || c == 0x2605 || c == 0x2606;
    };
    size_t i = 0, k = 0;
    uint32_t last = 0;
    bool lost = false;
    while (k < text.size()) {
        const uint32_t c = next_cp(text, &k);
        if (i < alt.size() && alt[i] == ' ' && c != ' ') return false;
        if (c == ' ') {
            if (i < alt.size() && alt[i] == ' ') {
                ++i;
                continue;
            }
            size_t n = k;
            if (!separator(last) && !(k < text.size() && separator(next_cp(text, &n)))) return false;
            lost = true;
            continue;
        }
        if (i >= alt.size() || next_cp(alt, &i) != c) return false;
        last = c;
    }
    return lost && i == alt.size();
}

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

bool icon_row(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const uint32_t cp = next_cp(s, &i);
        if ((cp >= 0x2460 && cp <= 0x24FF) || (cp >= 0x25A0 && cp <= 0x25FF)) return true;
    }
    return repeats_a_letter(s);
}

bool loses_letters(const std::string& alt, const std::string& cur) {
    const int n = letter_count(cur);
    return n >= 3 && 2 * letter_count(alt) < n;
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

bool is_kurdish_only_cp(uint32_t cp) {
    switch (cp) {
        case 0x06C6: case 0x06CE: case 0x06B5: case 0x06B6: case 0x06B7:
        case 0x06B8: case 0x06D5: case 0x0695: case 0x06A4:
            return true;
        default:
            return false;
    }
}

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

bool kurdish_heh_page(const std::vector<std::string>& texts) {
    int ku = 0, heh = 0;
    for (const std::string& t : texts)
        for (size_t i = 0; i < t.size();) {
            const uint32_t c = next_cp(t, &i);
            ku += is_kurdish_only_cp(c) ? 1 : 0;
            heh += c == 0x647 ? 1 : 0;
        }
    if (std::getenv("QUESEL_OCR_DEBUG_ROUTE")) std::fprintf(stderr, "heh page ku %d heh %d\n", ku, heh);
    return ku > 0 && (heh < 10 || ku * 2 >= heh);
}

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

std::string normalise_arabic_variants(const std::string& s, bool force,
                                      bool heh_to_ae) {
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

bool is_symbol_cp(uint32_t cp) {
    if (((cp >= 0x2010 && cp <= 0x205E) || cp == 0xB7 || (cp >= 0x3001 && cp <= 0x3003) || (cp >= 0x3008 && cp <= 0x301F))) return true;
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

}  // namespace quesel_ocr
