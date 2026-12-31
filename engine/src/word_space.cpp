#include "word_space.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>

#include "util.h"

namespace quesel_ocr {
namespace {

constexpr size_t kMaxWord = 20;   // letters of one word in a split
constexpr size_t kMaxRun = 200;   // longer runs are left alone

uint32_t fnv32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) h = (h ^ c) * 16777619u;
    return h;
}

void put_utf8(uint32_t cp, std::string* out) {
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

template <typename T>
bool read_n(std::ifstream& f, size_t n, std::vector<T>* v) {
    v->resize(n);
    f.read(reinterpret_cast<char*>(v->data()), static_cast<std::streamsize>(n * sizeof(T)));
    return static_cast<bool>(f);
}

constexpr double kMinLog = -1e30;

// Characters that fonts draw alike: O 0, I l 1 |.
bool look_alike(const std::string& a, const std::string& b) {
    auto group = [](const std::string& c) {
        if (c == "0" || c == "O" || c == "o") return 1;
        return c == "1" || c == "l" || c == "I" || c == "i" || c == "|" || c == "!" ? 2 : 0;
    };
    return a == b || (group(a) && group(a) == group(b));
}

// Split positions (index of the letter before the space) of one run; *gain is the
// log score over the unsplit unknown word.
std::vector<size_t> split_run(const WordTable& table, const WordSpaceParams& p,
                              const std::vector<std::string>& ch, const std::vector<double>& ps,
                              double* gain) {
    const size_t n = ch.size();
    std::vector<double> best(n + 1, kMinLog);
    std::vector<size_t> from(n + 1, 0);
    best[0] = 0.0;
    std::string w;
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (best[i] <= kMinLog || (i > 0 && ps[i - 1] < p.min_space)) continue;
        const double q = i ? std::min(ps[i - 1], 1.0 - 1e-5) : 0.5;
        const double start = best[i] + (i ? std::log(q / (1.0 - q)) + p.bias : 0.0);
        w.clear();
        for (size_t j = i + 1; j <= n; ++j) {
            w += ch[j - 1];
            if (j < n && (ps[j - 1] < p.min_space || j - i > kMaxWord)) continue;
            if (!table.score(w, &s)) s = p.oov - static_cast<double>(j - i);
            if (start + s > best[j]) {
                best[j] = start + s;
                from[j] = i;
            }
        }
    }
    std::vector<size_t> cut;
    *gain = best[n] - (p.oov - static_cast<double>(n));
    if (*gain <= p.margin) return cut;
    for (size_t j = from[n]; j > 0; j = from[j]) cut.push_back(j - 1);
    std::reverse(cut.begin(), cut.end());
    return cut;
}

// CTC prefix beam search over a few frames.  Prefixes are nodes of a tree.
struct Beam {
    struct Node {
        int parent = -1;
        std::string text;
        std::vector<int> kids;
    };
    struct Entry {
        int node = 0;
        double pb = 0.0, pn = 0.0;  // probability ending in blank / in the last character
    };
    std::vector<Node> nodes{1};
    std::vector<Entry> beam{Entry{0, 1.0, 0.0}};
    std::vector<Entry> next;

    int child(int node, const std::string& t) {
        for (int k : nodes[static_cast<size_t>(node)].kids)
            if (nodes[static_cast<size_t>(k)].text == t) return k;
        const int id = static_cast<int>(nodes.size());
        nodes[static_cast<size_t>(node)].kids.push_back(id);
        nodes.push_back(Node{node, t, {}});
        return id;
    }
    Entry& at(int node) {
        for (Entry& e : next)
            if (e.node == node) return e;
        next.push_back(Entry{node, 0.0, 0.0});
        return next.back();
    }
    void step(const RecAlt* c, size_t n, size_t width) {
        next.clear();
        for (const Entry& e : beam) {
            for (size_t k = 0; k < n; ++k) {
                const double p = static_cast<double>(c[k].p);
                if (c[k].text.empty()) {
                    at(e.node).pb += (e.pb + e.pn) * p;
                } else if (e.node && nodes[static_cast<size_t>(e.node)].text == c[k].text) {
                    at(e.node).pn += e.pn * p;
                    if (e.pb > 0.0) at(child(e.node, c[k].text)).pn += e.pb * p;
                } else {
                    at(child(e.node, c[k].text)).pn += (e.pb + e.pn) * p;
                }
            }
        }
        std::sort(next.begin(), next.end(),
                  [](const Entry& x, const Entry& y) { return x.pb + x.pn > y.pb + y.pn; });
        if (next.size() > width) next.resize(width);
        beam.swap(next);
    }
    std::vector<std::string> word(int node) const {
        std::vector<std::string> w;
        for (; node > 0; node = nodes[static_cast<size_t>(node)].parent)
            w.push_back(nodes[static_cast<size_t>(node)].text);
        std::reverse(w.begin(), w.end());
        return w;
    }
};

struct Line {
    const WordTable& table;
    const WordSpaceParams& p;
    const RecOutcome& oc;
    std::vector<CtcCharSpan> chars;
    std::vector<uint32_t> f;  // folded letter, '\'' inside a word, 0 otherwise

    static bool arabic(uint32_t folded) { return folded >= 0x600 && folded < 0x700; }

    void fold() {
        const size_t n = chars.size();
        f.assign(n, 0);
        for (size_t k = 0; k < n; ++k) {
            size_t i = 0;
            const uint32_t cp = utf8_next_cp(chars[k].text, &i);
            if (i == chars[k].text.size()) f[k] = (cp == '\'' || cp == 0x2019) ? '\'' : table.fold(cp);
        }
        for (size_t k = 0; k < n; ++k)  // an apostrophe belongs to a word only between two letters
            if (f[k] == '\'' &&
                (k == 0 || k + 1 == n || !f[k - 1] || f[k - 1] == '\'' || !f[k + 1] || f[k + 1] == '\''))
                f[k] = 0;
    }
    bool letter(size_t k) const { return f[k] && f[k] != '\''; }
    bool digit(size_t k) const {
        return chars[k].text.size() == 1 && chars[k].text[0] >= '0' && chars[k].text[0] <= '9';
    }
    // Characters a letter is often misread as.
    bool letter_like(size_t k) const {
        const std::string& c = chars[k].text;
        return (f[k] && !arabic(f[k])) || digit(k) || c == "|" || c == "!" || c == "$" || c == "'" || c == "\xE2\x80\x99";
    }
    std::string folded(size_t a, size_t b) const {
        std::string w;
        for (size_t k = a; k < b; ++k) {
            if (f[k]) put_utf8(f[k], &w);
            else w += chars[k].text;
        }
        return w;
    }
    double space_p(size_t k) const {
        double ps = 0.0;
        const int last = static_cast<int>(oc.path.size()) - 1;
        for (int t = std::max(0, chars[k].peak_frame); t <= std::min(last, chars[k + 1].peak_frame); ++t)
            ps = std::max(ps, static_cast<double>(oc.path[static_cast<size_t>(t)].space_p));
        return ps;
    }

    // The known word the reader nearly read in place of the unknown word chars[a..b), empty if
    // there is none; *gain is its log score over the unknown word.
    // rtl: the characters are in visual order, and a replacement is never shorter (most Arabic
    // words stay words when a letter is dropped).
    std::vector<std::string> near_word(size_t a, size_t b, bool rtl, double* gain) const {
        const int lo = a ? chars[a - 1].last_frame + 1 : 0;
        const int hi = (b < chars.size() ? chars[b].first_frame : oc.num_frames) - 1;
        auto it = std::lower_bound(oc.alts.begin(), oc.alts.end(), lo,
                                   [](const RecAlt& x, int t) { return x.frame < t; });
        if (it == oc.alts.end() || it->frame > hi || hi - lo > 400) return {};
        Beam beam;
        size_t k = a;
        for (int t = lo; t <= hi; ++t) {
            while (k < b && chars[k].last_frame < t) ++k;
            if (it != oc.alts.end() && it->frame == t) {
                auto end = it;
                while (end != oc.alts.end() && end->frame == t) ++end;
                beam.step(&*it, static_cast<size_t>(end - it), 16);
                it = end;
                continue;
            }
            RecAlt sure;
            sure.p = 1.f;
            if (k < b && chars[k].first_frame <= t) sure.text = chars[k].text;
            beam.step(&sure, 1, 16);
        }
        std::vector<std::string> now;
        for (size_t q = a; q < b; ++q) now.push_back(chars[q].text);
        double p0 = 0.0, least = 1.0;
        std::vector<std::vector<std::string>> words;
        for (const Beam::Entry& e : beam.beam) {
            words.push_back(beam.word(e.node));
            least = std::min(least, e.pb + e.pn);
            if (words.back() == now) p0 = e.pb + e.pn;
        }
        if (p0 <= 0.0) p0 = least;
        if (p0 <= 0.0) return {};
        std::vector<std::string> best;
        const double plain = p.oov - static_cast<double>(b - a);
        *gain = p.fix_margin;
        for (size_t w = 0; w < words.size(); ++w) {
            if (words[w].size() < (rtl ? b - a : 2) || words[w] == now) continue;
            std::string folded_w;
            bool ok = true;
            for (size_t q = 0; q < words[w].size(); ++q) {
                const std::string& c = words[w][rtl ? words[w].size() - 1 - q : q];
                size_t i = 0;
                const uint32_t cp = utf8_next_cp(c, &i);
                const uint32_t l = (cp == '\'' || cp == 0x2019) ? '\'' : table.fold(cp);
                if (!l || i != c.size() || arabic(l) != rtl) ok = false;
                else put_utf8(l, &folded_w);
            }
            // Two or three letters say little: only look-alike characters change ("S0", "l'm").
            if (!rtl && b - a < 4) {
                ok = ok && words[w].size() == b - a;
                for (size_t q = 0; ok && q < b - a; ++q) ok = look_alike(words[w][q], now[q]);
            }
            double s = 0.0;
            if (!ok || !table.score(folded_w, &s)) continue;
            const double pw = beam.beam[w].pb + beam.beam[w].pn;
            if (pw <= 0.0) continue;
            const double g = (std::log(pw) - std::log(p0)) / p.fix_weight + s - plain;
            if (g > *gain) {
                *gain = g;
                best = words[w];
            }
        }
        return best;
    }

    // Writes `word` over chars[a..b) (minimum edits, so matching letters keep their frames).
    void replace(size_t a, size_t b, const std::vector<std::string>& word) {
        const size_t n = b - a, m = word.size();
        std::vector<std::vector<int>> d(n + 1, std::vector<int>(m + 1, 0));
        for (size_t i = 0; i <= n; ++i)
            for (size_t j = 0; j <= m; ++j) {
                if (!i || !j) {
                    d[i][j] = static_cast<int>(i + j);
                    continue;
                }
                d[i][j] = std::min(d[i - 1][j - 1] + (chars[a + i - 1].text == word[j - 1] ? 0 : 1),
                                   std::min(d[i - 1][j], d[i][j - 1]) + 1);
            }
        std::vector<CtcCharSpan> out;
        std::vector<char> fresh;  // letters that were not there before
        size_t i = n, j = m;
        while (i || j) {
            if (i && j && d[i][j] == d[i - 1][j - 1] + (chars[a + i - 1].text == word[j - 1] ? 0 : 1)) {
                out.push_back(chars[a + i - 1]);
                fresh.push_back(out.back().text != word[j - 1]);
                out.back().text = word[j - 1];
                --i, --j;
            } else if (j && d[i][j] == d[i][j - 1] + 1) {  // a new letter between its neighbours
                CtcCharSpan c = chars[a + (i ? i - 1 : 0)];
                const int next = i < n ? chars[a + i].first_frame : c.last_frame + 1;
                c.first_frame = c.last_frame = c.peak_frame = i ? (c.last_frame + next) / 2 : c.first_frame;
                c.text = word[j - 1];
                out.push_back(c);
                fresh.push_back(1);
                --j;
            } else {
                --i;
            }
        }
        std::reverse(out.begin(), out.end());
        std::reverse(fresh.begin(), fresh.end());
        // New ASCII letters after the first follow the case of the letters that stayed.
        auto up = [](const std::string& c) { return c.size() == 1 && c[0] >= 'A' && c[0] <= 'Z'; };
        auto low = [](const std::string& c) { return c.size() == 1 && c[0] >= 'a' && c[0] <= 'z'; };
        int caps = 0;
        for (size_t k = 1; k < out.size(); ++k)
            if (!fresh[k]) caps += up(out[k].text) ? 1 : low(out[k].text) ? -1 : 0;
        for (size_t k = 1; k < out.size(); ++k)
            if (fresh[k] && ((caps > 0 && low(out[k].text)) || (caps < 0 && up(out[k].text)))) out[k].text[0] ^= 0x20;
        const auto at = chars.erase(chars.begin() + static_cast<std::ptrdiff_t>(a),
                                    chars.begin() + static_cast<std::ptrdiff_t>(b));
        chars.insert(at, out.begin(), out.end());
    }

    void add_spaces(const std::vector<char>& after) {
        std::vector<CtcCharSpan> out;
        for (size_t k = 0; k < chars.size(); ++k) {
            out.push_back(chars[k]);
            if (!after[k]) continue;
            CtcCharSpan sp;
            sp.text = " ";
            sp.first_frame = sp.last_frame = sp.peak_frame =
                (chars[k].peak_frame + chars[k + 1].peak_frame) / 2;
            sp.prob = sp.peak_prob = 0.5f;
            out.push_back(sp);
        }
        chars = std::move(out);
        fold();
    }

    // One pass over the unknown words: split them or replace them by the word the reader nearly read.
    void words(bool split, int* spaces, int* fixed) {
        fold();
        std::vector<char> after(chars.size(), 0);
        bool any = false;
        for (size_t a = 0; a < chars.size();) {
            if (!letter_like(a)) {
                ++a;
                continue;
            }
            size_t b = a;
            while (b < chars.size() && letter_like(b)) ++b;
            size_t x = a, y = b;
            while (x < y && !f[x] && !digit(x) && chars[x].text != "|") ++x;
            while (y > x && !f[y - 1] && !digit(y - 1) && chars[y - 1].text != "|") --y;
            a = b;
            size_t letters = 0;
            for (size_t k = x; k < y; ++k) letters += letter(k);
            double s = 0.0;
            if (!letters || y - x < 2 || y - x > kMaxRun || table.score(folded(x, y), &s)) continue;
            double fix_gain = kMinLog;
            std::vector<std::string> fix;
            if (p.fix_weight > 0.0 && (letters >= 3 || y - x < 4) && y - x <= 40) fix = near_word(x, y, false, &fix_gain);
            // Split the runs of letters inside.
            std::vector<size_t> cuts;
            double split_gain = 0.0;
            for (size_t i = x; split && i < y;) {
                if (!f[i]) {
                    ++i;
                    continue;
                }
                size_t j = i;
                while (j < y && f[j]) ++j;
                if (j - i >= 3 && !table.score(folded(i, j), &s)) {
                    std::vector<double> ps(j - i - 1);
                    double top = 0.0, g = 0.0;
                    for (size_t k = i; k + 1 < j; ++k) top = std::max(top, ps[k - i] = space_p(k));
                    if (top >= p.min_space) {
                        std::vector<std::string> ch(j - i);
                        for (size_t k = i; k < j; ++k) put_utf8(f[k], &ch[k - i]);
                        const std::vector<size_t> c = split_run(table, p, ch, ps, &g);
                        for (size_t q : c) cuts.push_back(i + q);
                        if (!c.empty()) split_gain += g;
                    }
                }
                i = j;
            }
            if (!fix.empty() && (cuts.empty() || fix_gain > split_gain)) {
                const size_t before = chars.size();
                replace(x, y, fix);
                a = a + chars.size() - before;
                std::vector<char> moved(after.begin(), after.begin() + static_cast<std::ptrdiff_t>(x));
                moved.resize(chars.size(), 0);
                after = std::move(moved);
                fold();
                ++*fixed;
            } else {
                for (size_t c : cuts) after[c] = 1;
                *spaces += static_cast<int>(cuts.size());
                any = any || !cuts.empty();
            }
        }
        if (any) add_spaces(after);
    }

    // Unknown words in Arabic script.  Their spaces have an own corrector (ar_space.h).
    void arabic_words(int* fixed) {
        fold();
        for (size_t a = 0; a < chars.size(); ++a) {
            if (!arabic(f[a])) continue;
            size_t b = a;
            std::string w;
            while (b < chars.size() && arabic(f[b])) ++b;
            for (size_t k = b; k > a; --k) put_utf8(f[k - 1], &w);
            double s = 0.0;
            if (b - a >= 3 && b - a <= 40 && !table.score(w, &s)) {
                const std::vector<std::string> fix = near_word(a, b, true, &s);
                if (!fix.empty()) {
                    const size_t before = chars.size();
                    replace(a, b, fix);
                    b = b + chars.size() - before;
                    fold();
                    ++*fixed;
                }
            }
            a = b;
        }
    }

    // Dropped spaces after punctuation ("back.Send") and between a word and a number ("WORLD2026").
    // Not in handles, mail and web addresses.
    void punctuation(int* spaces) {
        const size_t n = chars.size();
        std::vector<char> after(n, 0);
        int added = 0;
        for (size_t a = 0; a < n;) {
            size_t b = a;
            bool address = false;
            for (; b < n && chars[b].text != " "; ++b) {
                const std::string& c = chars[b].text;
                address = address || c == "@" || c == "/" || c == "_" || c == "#";
            }
            for (size_t k = a; !address && k + 1 < b; ++k) {
                const std::string& c = chars[k].text;
                const bool stop = c == "." || c == "," || c == "!" || c == "?" || c == ";" || c == ":" ||
                                  c == ")" || c == "\xE2\x80\xA6";
                double need = 2.0;
                if (stop && letter(k + 1) && k > a &&
                    (c != "." || (k > a + 1 && letter(k - 1) == letter(k - 2))))
                    need = p.min_space_punct;
                else if ((k > a && letter(k - 1) && letter(k) && digit(k + 1)) ||
                         (digit(k) && k + 2 < b && letter(k + 1) && letter(k + 2)))
                    need = p.min_space_digit;
                if (need > 1.0 || space_p(k) < need) continue;
                after[k] = 1;
                ++added;
            }
            a = b + 1;
        }
        if (added) add_spaces(after);
        *spaces += added;
    }
};

}  // namespace

bool WordTable::load(const std::string& dir, std::string* err) {
    from_.clear();
    to_.clear();
    hashes_.clear();
    scores_.clear();
    const std::string path = join_path(dir, "words.bin");
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    uint32_t np = 0, nw = 0;
    float scale = 0.f;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&np), 4);
    f.read(reinterpret_cast<char*>(&nw), 4);
    f.read(reinterpret_cast<char*>(&scale), 4);
    if (!f || std::memcmp(magic, "OCRWS01\n", 8) != 0 || np > 60000 || nw == 0 || nw > 4000000 ||
        !(scale > 0.01f)) {
        if (err) *err = path + ": not a word table";
        return false;
    }
    std::vector<uint16_t> pairs;
    std::vector<uint32_t> hashes;
    std::vector<int8_t> scores;
    if (!read_n(f, 2 * static_cast<size_t>(np), &pairs) || !read_n(f, nw, &hashes) ||
        !read_n(f, nw, &scores) || !std::is_sorted(hashes.begin(), hashes.end())) {
        if (err) *err = path + ": damaged word table";
        return false;
    }
    for (size_t k = 0; k < np; ++k) {
        from_.push_back(pairs[2 * k]);
        to_.push_back(pairs[2 * k + 1]);
    }
    if (!std::is_sorted(from_.begin(), from_.end())) {
        if (err) *err = path + ": damaged letter table";
        return false;
    }
    hashes_ = std::move(hashes);
    scores_ = std::move(scores);
    scale_ = scale;
    return true;
}

uint32_t WordTable::fold(uint32_t cp) const {
    const auto it = std::lower_bound(from_.begin(), from_.end(), cp);
    return it == from_.end() || *it != cp ? 0u : to_[static_cast<size_t>(it - from_.begin())];
}

bool WordTable::score(const std::string& folded, double* s) const {
    const uint32_t h = fnv32(folded);
    const auto it = std::lower_bound(hashes_.begin(), hashes_.end(), h);
    if (it == hashes_.end() || *it != h) return false;
    *s = static_cast<double>(scores_[static_cast<size_t>(it - hashes_.begin())]) / scale_;
    return true;
}

void degree_signs(RecOutcome* oc) {
    if (!oc->ok || oc->text.size() < 2) return;
    const std::string ring = "\xC2\xB0";
    // Turns the rings of a row of characters into one degree sign each; returns the characters to delete.
    const auto fix = [&](std::vector<std::string*> at) {
        std::vector<size_t> gone;
        const size_t n = at.size();
        const auto digit = [&](size_t k) { return at[k]->size() == 1 && (*at[k])[0] >= '0' && (*at[k])[0] <= '9'; };
        const auto alnum = [&](size_t k) { return at[k]->size() > 1 || std::isalnum(static_cast<unsigned char>((*at[k])[0])); };
        for (size_t k = 0; k < n; ++k) {
            // A ring before the one-character signs of Celsius and Fahrenheit is the ring of that sign read twice.
            if (*at[k] == ring && k + 1 < n && (*at[k + 1] == "\xE2\x84\x83" || *at[k + 1] == "\xE2\x84\x89")) {
                gone.push_back(k++);
                continue;
            }
            size_t e = k;
            while (e < n && e < k + 2 && (*at[e] == "o" || *at[e] == ring)) ++e;
            if (e == k || e >= n || (*at[e] != "C" && *at[e] != "F") || (e + 1 < n && alnum(e + 1))) continue;
            const bool number = (k > 0 && digit(k - 1)) || (k > 1 && *at[k - 1] == " " && digit(k - 2));
            if (!number && !(n == 2 && *at[1] == "C")) continue;
            *at[k] = ring;
            if (e == k + 2) gone.push_back(k + 1);
            k = e;
        }
        return gone;
    };
    std::vector<std::string> cps;
    for (size_t p = 0; p < oc->text.size();) {
        size_t q = p + 1;
        while (q < oc->text.size() && (static_cast<unsigned char>(oc->text[q]) & 0xC0) == 0x80) ++q;
        cps.push_back(oc->text.substr(p, q - p));
        p = q;
    }
    std::vector<std::string*> a, b;
    for (std::string& c : cps) a.push_back(&c);
    for (CtcCharSpan& c : oc->chars) b.push_back(&c.text);
    const bool same = cps.size() == oc->chars.size() && oc->text_span.empty();
    if (!oc->chars.empty() && !same && oc->text_span.size() != cps.size()) return;
    const std::vector<size_t> gone_a = fix(a), gone_b = fix(b);
    if (!oc->chars.empty() && gone_a.size() != gone_b.size()) return;
    for (size_t k = gone_a.size(); k-- > 0;) {
        cps.erase(cps.begin() + static_cast<std::ptrdiff_t>(gone_a[k]));
        if (oc->chars.empty()) continue;
        oc->chars.erase(oc->chars.begin() + static_cast<std::ptrdiff_t>(gone_b[k]));
        if (oc->text_span.empty()) continue;
        oc->text_span.erase(oc->text_span.begin() + static_cast<std::ptrdiff_t>(gone_a[k]));
        for (int& t : oc->text_span) t -= t > static_cast<int>(gone_b[k]);
    }
    oc->text.clear();
    for (const std::string& c : cps) oc->text += c;
}

bool correct_words(const WordTable& table, const WordSpaceParams& p, const RecOutcome& oc,
                   RecOutcome* out, int* spaces, int* fixed) {
    if (!table.loaded() || oc.chars.size() < 2 || oc.path.empty()) return false;
    std::string joined;
    for (const CtcCharSpan& c : oc.chars) joined += c.text;
    // Text of a right-to-left reader is spelled from the characters by spell_text().
    const bool rtl = joined != oc.text;
    if (rtl) {
        RecOutcome again;
        again.chars = oc.chars;
        spell_text(true, true, &again);
        if (again.text != oc.text) return false;  // rewritten since
    }
    Line line{table, p, oc, oc.chars, {}};
    int sp = 0, fx = 0;
    line.words(true, &sp, &fx);
    if (sp > 0 && p.fix_weight > 0.0) line.words(false, &sp, &fx);
    if (rtl) {
        if (p.fix_weight > 0.0) line.arabic_words(&fx);
    } else {
        line.punctuation(&sp);
    }
    if (sp + fx == 0) return false;
    *out = oc;
    out->chars = std::move(line.chars);
    spell_text(rtl, rtl, out);
    if (spaces) *spaces += sp;
    if (fixed) *fixed += fx;
    return true;
}

WordEvidence word_evidence(const WordTable& table, const std::string& text) {
    size_t all = 0, known = 0, other = 0, longest = 0, letters = 0;
    std::string word;
    double s = 0.0;
    auto end_word = [&]() {
        while (!word.empty() && word.back() == '\'') word.pop_back();
        if (letters && table.score(word, &s)) {
            known += letters;
            longest = std::max(longest, letters);
        }
        word.clear();
        letters = 0;
    };
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = utf8_next_cp(text, &i);
        const uint32_t l = table.fold(cp);
        all += cp != ' ';
        if (l) {
            put_utf8(l, &word);
            ++letters;
        } else if ((cp == '\'' || cp == 0x2019) && letters) {
            word.push_back('\'');
        } else {
            end_word();
            other += (cp >= '0' && cp <= '9') || cp == '.' || cp == ',';
        }
    }
    end_word();
    WordEvidence e;
    if (all) {
        e.known = static_cast<double>(known) / static_cast<double>(all);
        e.plausible = static_cast<double>(known + other) / static_cast<double>(all);
    }
    e.longest = longest;
    return e;
}

bool known_word_line(const WordTable& table, const std::string& text) {
    const WordEvidence e = word_evidence(table, text);
    return e.longest >= 5 && e.known >= 0.6;
}

bool word_line_score(const WordTable& table, const std::string& text, double oov, double* score) {
    std::string word;
    size_t letters = 0, total = 0;
    double sum = 0.0;
    // A small letter before a capital or a digit next to a letter: no real word ("HuNT", "Ta6").
    bool small = false, odd = false, digit = false;
    auto end_word = [&]() {
        double s = 0.0;
        while (!word.empty() && word.back() == '\'') word.pop_back();
        if (letters) {
            const double unknown = oov - static_cast<double>(letters);
            sum += !odd && table.score(word, &s) ? std::max(s, unknown) : unknown;
        }
        total += letters;
        word.clear();
        letters = 0;
        small = odd = false;
    };
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = utf8_next_cp(text, &i);
        const uint32_t l = table.fold(cp);
        const bool is_digit = cp >= '0' && cp <= '9';
        if (l) {
            odd = odd || digit || (small && ((cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xDE)));
            small = (cp >= 'a' && cp <= 'z') || (cp >= 0xDF && cp <= 0xFF);
            put_utf8(l, &word);
            ++letters;
        } else if ((cp == '\'' || cp == 0x2019) && letters) {
            word.push_back('\'');
        } else {
            odd = odd || is_digit;
            end_word();
        }
        digit = is_digit;
    }
    end_word();
    *score = sum;
    return total > 0;
}

std::string without_accents(const WordTable& table, const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = utf8_next_cp(text, &i);
        // Letters the table has no plain letter for, but that the fold leaves as they are.
        if (cp == 0xD0 || cp == 0xF0 || cp == 0x126 || cp == 0x127) {
            out.push_back(cp == 0xD0 ? 'D' : cp == 0xF0 ? 'd' : cp == 0x126 ? 'H' : 'h');
            continue;
        }
        const bool latin = (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) || (cp >= 0x1E00 && cp <= 0x1EFF);
        const uint32_t l = latin ? table.fold(cp) : 0;
        if (l < 'a' || l > 'z') {
            put_utf8(cp, &out);
            continue;
        }
        bool capital = false;
        if (cp < 0x100)
            capital = cp <= 0xDE;
        else if ((cp >= 0x139 && cp <= 0x148) || (cp >= 0x179 && cp <= 0x17E))
            capital = cp & 1;
        else
            capital = cp == 0x178 || !(cp & 1);
        out.push_back(static_cast<char>(capital ? l - 32 : l));
    }
    return out;
}

bool same_letters(const WordTable& table, const std::string& a, const std::string& b) {
    // Letters without a plain letter in the table that readers write as one: H for Ħ, E, A or AE for Æ.
    auto plain = [](uint32_t l) -> const char* {
        switch (l) {
            case 0x127: return "h";
            case 0xE6: return "ae";
            case 0x153: return "oe";
            case 0xF0: return "d";
            case 0xFE: return "p";
            case 0x14B: return "n";
            default: return "";
        }
    };
    auto letters = [&](const std::string& t) {
        std::vector<uint32_t> v;
        for (size_t i = 0; i < t.size();) {
            const uint32_t l = table.fold(utf8_next_cp(t, &i));
            if (l) v.push_back(l);
        }
        return v;
    };
    // Letters of y from q on that may stand for the letter l: 0 if none, else how many.
    auto match = [&](uint32_t l, const std::vector<uint32_t>& y, size_t q) -> size_t {
        const char* p = plain(l);
        if (!p[0] || q >= y.size()) return 0;
        const auto at = [&](size_t k) { return static_cast<uint32_t>(static_cast<unsigned char>(p[k])); };
        if (p[1] && q + 1 < y.size() && y[q] == at(0) && y[q + 1] == at(1)) return 2;
        return y[q] == at(0) || (p[1] && y[q] == at(1)) ? 1 : 0;
    };
    const std::vector<uint32_t> la = letters(a), lb = letters(b);
    if (la.size() < 3) return false;
    size_t i = 0, k = 0;
    while (i < la.size() && k < lb.size()) {
        size_t n = 0;
        if (la[i] == lb[k]) {
            ++i, ++k;
        } else if ((n = match(la[i], lb, k)) > 0) {
            ++i, k += n;
        } else if ((n = match(lb[k], la, i)) > 0) {
            ++k, i += n;
        } else {
            return false;
        }
    }
    return i == la.size() && k == lb.size();
}

namespace {

struct Twin {
    uint32_t foreign, latin;
};
constexpr Twin kTwins[] = {
    // Cyrillic
    {0x410, 'A'}, {0x412, 'B'}, {0x415, 'E'}, {0x41A, 'K'}, {0x41C, 'M'}, {0x41D, 'H'}, {0x41E, 'O'}, {0x420, 'P'},
    {0x421, 'C'}, {0x422, 'T'}, {0x423, 'Y'}, {0x425, 'X'}, {0x406, 'I'}, {0x408, 'J'}, {0x405, 'S'}, {0x430, 'a'},
    {0x435, 'e'}, {0x43E, 'o'}, {0x440, 'p'}, {0x441, 'c'}, {0x443, 'y'}, {0x445, 'x'}, {0x456, 'i'}, {0x458, 'j'},
    {0x455, 's'},
    // Greek
    {0x391, 'A'}, {0x392, 'B'}, {0x395, 'E'}, {0x396, 'Z'}, {0x397, 'H'}, {0x399, 'I'}, {0x39A, 'K'}, {0x39C, 'M'},
    {0x39D, 'N'}, {0x39F, 'O'}, {0x3A1, 'P'}, {0x3A4, 'T'}, {0x3A5, 'Y'}, {0x3A7, 'X'}, {0x3BF, 'o'},
};

bool cyrillic_or_greek(uint32_t c) { return (c >= 0x370 && c <= 0x3FF && c != 0x37E && c != 0x387) || (c >= 0x400 && c <= 0x52F); }

uint32_t latin_twin(uint32_t c) {
    for (const Twin& t : kTwins)
        if (t.foreign == c) return t.latin;
    return 0;
}

uint32_t foreign_twin(uint32_t c, bool greek) {
    if (c == 'j' || c == 'J' || c == 's' || c == 'S') return 0;
    for (const Twin& t : kTwins)
        if (t.latin == c && (t.foreign < 0x400) == greek) return t.foreign;
    return 0;
}

}  // namespace

int foreign_only_letters(const std::string& text) {
    int n = 0;
    for (size_t i = 0; i < text.size();) {
        const uint32_t c = utf8_next_cp(text, &i);
        n += cyrillic_or_greek(c) && !latin_twin(c);
    }
    return n;
}

std::string one_script_words(const WordTable& table, const std::string& text, bool foreign_page) {
    std::string out;
    std::vector<uint32_t> w;
    const auto end_word = [&]() {
        int latin = 0, latin_only = 0, twins = 0, foreign = 0, greek = 0;
        for (uint32_t c : w) {
            if (cyrillic_or_greek(c)) {
                (latin_twin(c) ? twins : foreign) += 1;
                greek += c < 0x400;
            } else if ((c < 0x80 && std::isalpha(static_cast<int>(c))) || (c >= 0xC0 && c <= 0x24F && c != 0xD7 && c != 0xF7)) {
                ++latin;
            }
        }
        const bool gr = 2 * greek > twins + foreign;
        for (uint32_t c : w)
            if (!cyrillic_or_greek(c) && ((c < 0x80 && std::isalpha(static_cast<int>(c))) || (c >= 0xC0 && c <= 0x24F && c != 0xD7 && c != 0xF7)))
                latin_only += !foreign_twin(c, gr);
        std::string same, as_latin, as_foreign;
        for (uint32_t c : w) {
            put_utf8(c, &same);
            const uint32_t l = latin_twin(c), f = foreign_twin(c, gr);
            put_utf8(l ? l : c, &as_latin);
            put_utf8(f ? f : c, &as_foreign);
        }
        w.clear();
        if (twins + foreign == 0) {
            out += same;
        } else if (foreign > 0) {
            out += latin > 0 && latin_only == 0 ? as_foreign : same;
        } else if (latin > 0) {
            const bool back = latin_only == 0 && foreign_page && word_evidence(table, as_latin).known < 0.5;
            out += back ? as_foreign : as_latin;
        } else {
            const bool known_latin = word_evidence(table, as_latin).known >= 0.5;
            const bool known_foreign = word_evidence(table, same).known >= 0.5;
            out += !known_foreign && (foreign_page ? known_latin && twins >= 3 : true) ? as_latin : same;
        }
    };
    for (size_t i = 0; i < text.size();) {
        const uint32_t c = utf8_next_cp(text, &i);
        // A hyphen or a slash may join words of two scripts ("Wi-Fi/мережа").
        if (c <= 0x20 || c == '-' || c == '/' || c == 0xA0) {
            end_word();
            put_utf8(c, &out);
        } else {
            w.push_back(c);
        }
    }
    end_word();
    return out;
}

bool adds_accented_letters(const WordTable& table, const std::string& more, const std::string& less) {
    std::vector<uint32_t> rest;
    for (size_t i = 0; i < less.size();) {
        const uint32_t l = table.fold(utf8_next_cp(less, &i));
        if (l) rest.push_back(l);
    }
    size_t k = 0, added = 0;
    for (size_t i = 0; i < more.size();) {
        const uint32_t cp = utf8_next_cp(more, &i);
        const uint32_t l = table.fold(cp);
        if (!l) continue;
        if (k < rest.size() && rest[k] == l)
            ++k;
        else if (cp < 0x80 || ++added > 1 + rest.size() / 2)
            return false;
    }
    return added > 0 && rest.size() >= 3 && k == rest.size();
}

bool all_common_words(const WordTable& table, const std::string& text) {
    size_t words = 0, longest = 0;
    std::string word;
    size_t letters = 0;
    bool open = false, closed = false;  // inside a word; punctuation after its letters
    auto end_word = [&]() {
        double s = 0.0;
        if (!letters) return false;
        while (!word.empty() && word.back() == '\'') word.pop_back();
        if (letters == 1 && word != "a" && word != "i") return false;
        if (!table.score(word, &s) || s < -11.5) return false;
        longest = std::max(longest, letters);
        ++words;
        word.clear();
        letters = 0;
        open = closed = false;
        return true;
    };
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = utf8_next_cp(text, &i);
        if (cp == ' ') {
            if (open && !end_word()) return false;
            continue;
        }
        open = true;
        const uint32_t l = table.fold(cp);
        if (l) {
            if (closed || (cp >= 0xc0 && cp < 0x250)) return false;
            put_utf8(l, &word);
            ++letters;
        } else if ((cp == '\'' || cp == 0x2019) && letters) {
            word.push_back('\'');
        } else if ((cp == '.' || cp == ',' || cp == '!' || cp == '?') && letters && !closed) {
            closed = true;
        } else {
            return false;
        }
    }
    if (open && !end_word()) return false;
    return words > 0 && longest >= 4;
}

}  // namespace quesel_ocr
