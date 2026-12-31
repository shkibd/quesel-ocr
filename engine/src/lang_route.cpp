#include "lang_route.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "util.h"

namespace quesel_ocr {
namespace {

std::u32string decode(const std::string& s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (i + n > s.size()) n = 1;
        uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1Fu) : n == 3 ? (c & 0x0Fu) : (c & 0x07u);
        for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3Fu);
        out.push_back(static_cast<char32_t>(cp));
        i += n;
    }
    return out;
}

void append(std::string* out, uint32_t cp) {
    if (cp < 0x80) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string encode(const std::u32string& s) {
    std::string out;
    for (char32_t c : s) append(&out, static_cast<uint32_t>(c));
    return out;
}

bool is_latin(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= 0xC0 && c <= 0x24F && c != 0xD7 && c != 0xF7) || c == 0x259 || (c >= 0x1E00 && c <= 0x1EFF);
}
bool is_cyrillic(uint32_t c) { return c >= 0x400 && c <= 0x52F; }

uint32_t lower(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    if (c >= 0xC0 && c <= 0xDE && c != 0xD7) return c + 32;
    switch (c) {
        case 0x130: return 'i';    // Turkish and Azerbaijani capital i with dot
        case 0x178: return 0xFF;
        case 0x18F: return 0x259;  // Azerbaijani schwa
        case 0x1E9E: return 0xDF;
        default: break;
    }
    if ((c >= 0x100 && c <= 0x137) || (c >= 0x14A && c <= 0x177)) return c | 1u;
    if ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) return (c & 1u) ? c + 1 : c;
    if (c == 0x1A0 || c == 0x1AF) return c + 1;
    if (c >= 0x218 && c <= 0x21B) return c | 1u;  // Romanian s and t with comma
    if (c >= 0x1E00 && c <= 0x1EFF) return c | 1u;
    if (c >= 0x400 && c <= 0x40F) return c + 80;
    if (c >= 0x410 && c <= 0x42F) return c + 32;
    if ((c >= 0x460 && c <= 0x481) || (c >= 0x48A && c <= 0x4BF) || (c >= 0x4D0 && c <= 0x52F))
        return c | 1u;
    if (c >= 0x4C1 && c <= 0x4CE) return (c & 1u) ? c + 1 : c;
    return c;
}

// Letters only: marks, digits and punctuation of the Arabic block split words.
bool is_arabic(uint32_t c) {
    return (c >= 0x620 && c <= 0x63F) || (c >= 0x641 && c <= 0x64A) || (c >= 0x66E && c <= 0x6D3 && c != 0x670) ||
           c == 0x6D5 || (c >= 0x6EE && c <= 0x6EF) || (c >= 0x6FA && c <= 0x6FF) || (c >= 0x750 && c <= 0x77F);
}

bool of_script(LangRoute::Script s, uint32_t c) {
    return s == LangRoute::kCyrillic ? is_cyrillic(c) : s == LangRoute::kArabic ? is_arabic(c) : is_latin(c);
}

// Runs of Latin/Cyrillic/Arabic letters of at least two letters with one of the script.
std::vector<std::u32string> script_words(const std::string& text, LangRoute::Script script) {
    std::vector<std::u32string> out;
    std::u32string cur;
    bool hit = false;
    std::u32string s = decode(text);
    s.push_back(U' ');
    for (char32_t c : s) {
        const uint32_t u = static_cast<uint32_t>(c);
        if (is_latin(u) || is_cyrillic(u) || is_arabic(u)) {
            cur.push_back(c);
            hit = hit || of_script(script, u);
            continue;
        }
        if (cur.size() >= 2 && hit) out.push_back(cur);
        cur.clear();
        hit = false;
    }
    return out;
}

double word_cost(const std::u32string& a, const std::u32string& b) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = static_cast<int>(j);
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])});
        std::swap(prev, cur);
    }
    const size_t n = std::max(a.size(), b.size());
    return n ? static_cast<double>(prev[b.size()]) / static_cast<double>(n) : 0.0;
}

}  // namespace

bool LangRoute::load(const std::string& dir, std::string* err) {
    langs_.clear();
    fold_.clear();
    std::ifstream f(join_path(dir, "table.txt"));
    if (!f) {
        if (err) *err = "cannot open " + join_path(dir, "table.txt");
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string kind, tok;
        if (!(is >> kind) || kind[0] == '#') continue;
        if (kind == "fold") {
            while (is >> tok) {
                const std::u32string p = decode(tok);
                if (p.size() == 2) fold_[static_cast<uint32_t>(p[0])] = static_cast<uint32_t>(p[1]);
            }
        } else if (kind == "lang") {
            Lang l;
            std::string script, letters;
            is >> l.name >> script >> letters;
            l.script = script == "cyrillic" ? kCyrillic : script == "arabic" ? kArabic : kLatin;
            if (letters != "-")
                for (char32_t c : decode(letters)) l.letters.insert(static_cast<uint32_t>(c));
            langs_.push_back(std::move(l));
        } else if (kind == "w" && !langs_.empty()) {
            while (is >> tok) langs_.back().words.insert(tok);
        }
    }
    if (langs_.empty()) {
        if (err) *err = "no languages in " + join_path(dir, "table.txt");
        return false;
    }
    return true;
}

std::u32string LangRoute::fold(const std::u32string& w) const {
    std::u32string out;
    out.reserve(w.size());
    for (char32_t c : w) {
        const uint32_t l = lower(static_cast<uint32_t>(c));
        const auto it = fold_.find(l);
        out.push_back(static_cast<char32_t>(it == fold_.end() ? l : it->second));
    }
    return out;
}

int LangRoute::pick(const std::vector<std::string>& lines, const std::vector<std::string>& enabled,
                    int min_words, double min_share) const {
    int best = -1, best_n = 0;
    std::vector<std::string> words[3];
    for (const Script s : {kLatin, kCyrillic, kArabic})
        for (const std::string& t : lines)
            for (const std::u32string& w : script_words(t, s)) words[s].push_back(encode(fold(w)));
    for (size_t i = 0; i < langs_.size(); ++i) {
        const Lang& l = langs_[i];
        if (std::find(enabled.begin(), enabled.end(), l.name) == enabled.end()) continue;
        const std::vector<std::string>& ws = words[l.script];
        int n = 0;
        for (const std::string& w : ws) n += l.words.count(w) != 0;
        if (n >= min_words && n >= min_share * static_cast<double>(ws.size()) && n > best_n) {
            best = static_cast<int>(i);
            best_n = n;
        }
    }
    return best;
}

bool LangRoute::has_script_word(int lang, const std::string& text) const {
    return !script_words(text, langs_[static_cast<size_t>(lang)].script).empty();
}

double LangRoute::distance(const std::string& a, const std::string& b) const {
    const auto plain = [&](const std::string& t) {
        std::u32string w = fold(decode(t));
        w.erase(std::remove(w.begin(), w.end(), U' '), w.end());
        return w;
    };
    return word_cost(plain(a), plain(b));
}

int LangRoute::merge(int lang, const RecOutcome& base, const RecOutcome& alt,
                     RecOutcome* out) const {
    const Lang& l = langs_[static_cast<size_t>(lang)];
    struct Tok {
        size_t b, e;  // char span range (base only)
        std::u32string text, folded;
    };
    std::vector<Tok> x, y;
    std::string joined;
    for (size_t i = 0; i < base.chars.size(); ++i) {
        const std::string& c = base.chars[i].text;
        joined += c;
        if (c == " ") continue;
        if (x.empty() || x.back().e != i) x.push_back({i, i, {}, {}});
        x.back().e = i + 1;
        x.back().text += decode(c);
    }
    if (joined != base.text) return 0;  // spans no longer spell the text
    {
        std::istringstream is(alt.text);
        std::string t;
        while (is >> t) y.push_back({0, 0, decode(t), {}});
    }
    if (x.empty() || y.empty()) return 0;
    for (Tok& t : x) t.folded = fold(t.text);
    for (Tok& t : y) t.folded = fold(t.text);
    // Word alignment: substitution costs the folded edit distance, a gap 0.6.
    const size_t n = x.size(), m = y.size();
    constexpr double kGap = 0.6;
    std::vector<std::vector<double>> d(n + 1, std::vector<double>(m + 1, 0.0)), c = d;
    std::vector<std::vector<char>> step(n + 1, std::vector<char>(m + 1, 0));  // 0 = a pair, 1 = word of base alone, 2 = word of alt alone
    for (size_t i = 1; i <= n; ++i) d[i][0] = kGap * static_cast<double>(i);
    for (size_t j = 1; j <= m; ++j) d[0][j] = kGap * static_cast<double>(j);
    for (size_t i = 1; i <= n; ++i)
        for (size_t j = 1; j <= m; ++j) {
            c[i][j] = word_cost(x[i - 1].folded, y[j - 1].folded);
            const double pair_cost = d[i - 1][j - 1] + c[i][j], skip_x = d[i - 1][j] + kGap, skip_y = d[i][j - 1] + kGap;
            d[i][j] = std::min({pair_cost, skip_x, skip_y});
            step[i][j] = pair_cost <= d[i][j] ? 0 : skip_x <= d[i][j] ? 1 : 2;
        }
    std::vector<int> pair(n, -1);
    for (size_t i = n, j = m; i > 0 && j > 0;) {
        if (step[i][j] == 0) {
            const std::u32string& w = y[j - 1].text;
            bool lacks = false;
            for (char32_t ch : w) lacks = lacks || l.letters.count(lower(static_cast<uint32_t>(ch)));
            if (w != x[i - 1].text && (lacks ? c[i][j] <= 0.67 : c[i][j] == 0.0))
                pair[i - 1] = static_cast<int>(j - 1);
            --i;
            --j;
        } else if (step[i][j] == 1) {
            --i;
        } else {
            --j;
        }
    }
    int changed = 0;
    std::vector<CtcCharSpan> chars;
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        while (pos < x[i].b) chars.push_back(base.chars[pos++]);
        if (pair[i] < 0) {
            while (pos < x[i].e) chars.push_back(base.chars[pos++]);
            continue;
        }
        // The new letters share the old word's frames evenly.
        const std::u32string& w = y[static_cast<size_t>(pair[i])].text;
        const CtcCharSpan& a = base.chars[x[i].b];
        const CtcCharSpan& z = base.chars[x[i].e - 1];
        const double span = z.last_frame - a.first_frame + 1;
        const double k = static_cast<double>(w.size());
        for (size_t q = 0; q < w.size(); ++q) {
            CtcCharSpan s = a;
            s.text.clear();
            append(&s.text, static_cast<uint32_t>(w[q]));
            s.first_frame = a.first_frame + static_cast<int>(span * static_cast<double>(q) / k);
            s.last_frame = std::max(
                s.first_frame, a.first_frame + static_cast<int>(span * static_cast<double>(q + 1) / k) - 1);
            s.peak_frame = (s.first_frame + s.last_frame) / 2;
            chars.push_back(std::move(s));
        }
        pos = x[i].e;
        ++changed;
    }
    if (!changed) return 0;
    while (pos < base.chars.size()) chars.push_back(base.chars[pos++]);
    *out = base;
    out->chars = std::move(chars);
    out->text.clear();
    for (const CtcCharSpan& s : out->chars) out->text += s.text;
    out->text_span.clear();
    return changed;
}

}  // namespace quesel_ocr
