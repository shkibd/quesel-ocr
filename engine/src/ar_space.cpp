#include "ar_space.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "ar_lexicon.h"
#include "util.h"

namespace quesel_ocr {
namespace {

struct CharCp {
    std::string ch;
    uint32_t cp = 0;
    int span = -1;  // index into RecOutcome::chars, -1 for a synthetic space
};

constexpr double kNegInf = -1e30;

bool is_particle(int kind, const std::string& w) {
    // One-letter words are blocked unless they are a usual standalone particle.
    if (w == "و") return true;
    if (kind == 1 && (w == "ب" || w == "ل")) return true;
    return false;
}

// Binarised middle band of the crop: ink[x] = some foreground pixel in the
// vertical band [H/4, 3H/4) at column x.
struct InkBand {
    bool ok = false;
    int h = 0;
    std::vector<unsigned char> ink;
    int height() const { return h; }
};

InkBand make_ink_band(const cv::Mat& crop) {
    InkBand band;
    if (crop.empty() || crop.cols < 2 || crop.rows < 4) return band;
    cv::Mat gray;
    if (crop.channels() == 1) {
        gray = crop;
    } else if (crop.channels() == 3) {
        cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    } else if (crop.channels() == 4) {
        cv::cvtColor(crop, gray, cv::COLOR_BGRA2GRAY);
    } else {
        return band;
    }
    const double mean = cv::mean(gray)[0];
    // Dark text on a light background -> foreground is dark (BINARY_INV);
    // light text on a dark background -> foreground is bright (BINARY).
    const int type = (mean > 127.0 ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY) | cv::THRESH_OTSU;
    cv::Mat bin;
    cv::threshold(gray, bin, 0, 255, type);
    const int y0 = std::max(0, bin.rows / 4);
    const int y1 = std::min(bin.rows, (3 * bin.rows) / 4);
    if (y1 <= y0) return band;
    band.h = bin.rows;
    band.ink.assign(static_cast<size_t>(bin.cols), 0);
    for (int y = y0; y < y1; ++y) {
        const unsigned char* row = bin.ptr<unsigned char>(y);
        for (int x = 0; x < bin.cols; ++x)
            if (row[x]) band.ink[static_cast<size_t>(x)] = 1;
    }
    band.ok = true;
    return band;
}

struct Boundary {
    int left_letter = 0;    // index in Run::letters
    size_t left_char = 0;   // index in the decoded logical text
    size_t right_char = 0;
    std::vector<int> space_spans;  // CTC span ids of existing spaces
    bool had_space = false;
    bool space = false;
    double s = 0.0;         // visual log-odds of a space here
    double ps = 0.0;        // max CTC space-class probability between the peaks
    double gap_norm = 0.0;  // inter-peak frame gap / average span
    double ink = 0.0;       // widest zero-ink column run / window width
};

struct Letter {
    size_t ch = 0;
    uint32_t cp = 0;
    int span = -1;
    std::string text;
};

struct Run {
    std::vector<Letter> letters;
    std::vector<Boundary> bounds;  // bounds[k] between letters[k] and [k+1]
};

double boundary_score(const ArSpaceParams& p, const InkBand& band, double frame_px,
                      int num_frames, const RecOutcome& oc, const Letter& a,
                      const Letter& b, double avg_span, double* ps_out,
                      double* gap_norm_out, double* ink_out) {
    double ps = 0.0;
    if (!oc.path.empty() && num_frames > 0 && a.span >= 0 && b.span >= 0) {
        const int pa = oc.chars[static_cast<size_t>(a.span)].peak_frame;
        const int pb = oc.chars[static_cast<size_t>(b.span)].peak_frame;
        const int lo = std::min(pa, pb), hi = std::max(pa, pb);
        for (int t = lo; t <= hi; ++t) {
            const int ti = std::clamp(t, 0, num_frames - 1);
            ps = std::max(ps, static_cast<double>(oc.path[static_cast<size_t>(ti)].space_p));
        }
    }
    double gap_norm = 0.0;
    if (a.span >= 0 && b.span >= 0) {
        const int pa = oc.chars[static_cast<size_t>(a.span)].peak_frame;
        const int pb = oc.chars[static_cast<size_t>(b.span)].peak_frame;
        gap_norm = std::abs(pa - pb) / std::max(1.0, avg_span);
    }
    // Ink between the two character peaks: the widest zero-ink column run.
    double empty_frac = 0.0;
    double gap_px = 0.0;
    bool connected = false;
    if (band.ok && a.span >= 0 && b.span >= 0 && frame_px > 0.0) {
        const double xa = (oc.chars[static_cast<size_t>(a.span)].peak_frame + 0.5) * frame_px;
        const double xb = (oc.chars[static_cast<size_t>(b.span)].peak_frame + 0.5) * frame_px;
        int x0 = static_cast<int>(std::floor(std::min(xa, xb)));
        int x1 = static_cast<int>(std::ceil(std::max(xa, xb)));
        x0 = std::clamp(x0, 0, static_cast<int>(band.ink.size()) - 1);
        x1 = std::clamp(x1, 0, static_cast<int>(band.ink.size()) - 1);
        if (x1 - x0 >= 2) {
            int run = 0, max_run = 0;
            for (int x = x0 + 1; x < x1; ++x) {
                if (!band.ink[static_cast<size_t>(x)]) {
                    ++run;
                    max_run = std::max(max_run, run);
                } else {
                    run = 0;
                }
            }
            const int width = x1 - x0 - 1;
            empty_frac = static_cast<double>(max_run) / static_cast<double>(width);
            gap_px = max_run;
            connected = max_run == 0;
        } else {
            connected = true;
        }
    }
    const double clean_min = std::max(2.0, 0.06 * band.h);
    const bool clean = gap_px >= clean_min;
    const double dual = arabic_dual_joining(a.cp) ? 1.0 : 0.0;
    double ink_term;
    if (band.ok) {
        if (dual > 0.0)
            ink_term = connected ? -1.0 : (clean ? 1.0 : empty_frac);
        else
            ink_term = connected ? -0.5 : (clean ? 0.0 : 0.2);
    } else {
        ink_term = 0.0;
    }
    const double h = band.ok ? std::max(1, band.height()) : 48.0;
    double s = p.w_ps * (2.0 * ps - 1.0) +
               p.w_gap * std::clamp(gap_norm - 1.0, -2.0, 2.0) +
               p.w_ink * ink_term +
               p.w_gappx * std::clamp(gap_px / h - 0.25, -1.0, 2.0);
    if (ps_out) *ps_out = ps;
    if (gap_norm_out) *gap_norm_out = gap_norm;
    if (ink_out) *ink_out = empty_frac;
    return s;
}

// Viterbi over the space-stripped letter sequence of one run.  Writes the
// boundary decisions back into run->bounds.
bool viterbi_run(const ArSpaceParams& p, Run* run) {
    const ArLexicon* lex = p.lex;
    const size_t n = run->letters.size();
    if (!lex || n < 2) return false;
    const int K = std::clamp(p.max_word, 1, 24);
    std::vector<double> s_arr(n - 1), had_arr(n - 1, 0.0);
    for (size_t k = 0; k + 1 < n; ++k) {
        s_arr[k] = run->bounds[k].s;
        had_arr[k] = run->bounds[k].had_space ? 1.0 : 0.0;
    }
    // The absolute visual log-odds has a line-specific offset (crop height,
    // background, glyph size).  Centre it on the run's median boundary so the
    // lexicon decides between equally plausible boundaries; the reader margin
    // (lex_margin) then keeps the reader's own decision unless the words are
    // clearly better.
    std::vector<double> sorted_s = s_arr;
    std::sort(sorted_s.begin(), sorted_s.end());
    const double s_mid = sorted_s.empty() ? 0.0 : sorted_s[sorted_s.size() / 2];
    for (double& v : s_arr) v -= s_mid;
    // Use the visual evidence relative to the line's typical boundary: when the
    // reader gives no space evidence anywhere, the lexicon alone decides.
    if (!s_arr.empty()) {
        std::vector<double> sorted = s_arr;
        std::sort(sorted.begin(), sorted.end());
        const double med = sorted[sorted.size() / 2];
        for (double& v : s_arr) v -= med;
    }
    auto word_of = [&](size_t i, size_t j) {
        std::string w;
        for (size_t k = i; k < j; ++k) w += run->letters[k].text;
        return w;
    };
    // prefix_had[k] = number of reader spaces before boundary k.
    std::vector<double> prefix(n, 0.0);
    for (size_t k = 0; k < n - 1; ++k) prefix[k + 1] = prefix[k] + had_arr[k];
    const size_t maxlen = std::min<size_t>(static_cast<size_t>(K), n);
    std::vector<std::vector<double>> dp(n + 1, std::vector<double>(maxlen + 1, kNegInf));
    std::vector<std::vector<int>> bp(n + 1, std::vector<int>(maxlen + 1, -1));
    for (size_t j = 1; j <= n; ++j) {
        for (size_t len = 1; len <= std::min(maxlen, j); ++len) {
            const size_t i = j - len;
            const std::string word = word_of(i, j);
            const bool known = lex->known(word);
            if (len == 1 && !known && !is_particle(p.kind, word)) continue;
            double uni = lex->word_score(word, static_cast<float>(p.lex_oov));
            if (!known) uni -= p.lex_oov_len * static_cast<double>(len - 1);
            double base = p.lex_uni * uni;
            // Internal boundaries of this word are no-space decisions.
            base -= p.lex_margin * (prefix[j - 1] - prefix[i]);
            if (i > 0) {
                base += p.lex_vis * s_arr[i - 1];
                if (!had_arr[i - 1]) base -= p.lex_margin;
            }
            if (i == 0) {
                dp[j][len] = base;
                bp[j][len] = 0;
                continue;
            }
            double best = kNegInf;
            int best_prev = -1;
            for (size_t plen = 1; plen <= std::min(maxlen, i); ++plen) {
                if (dp[i][plen] <= kNegInf / 2.0) continue;
                const std::string prev = word_of(i - plen, i);
                const double bi = lex->bigram_score(prev, word, 0.0f);
                const double v = dp[i][plen] + p.lex_bi * bi;
                if (v > best) {
                    best = v;
                    best_prev = static_cast<int>(plen);
                }
            }
            if (best_prev >= 0) {
                dp[j][len] = best + base;
                bp[j][len] = best_prev;
            }
        }
    }
    double best = kNegInf;
    int best_len = -1;
    for (size_t len = 1; len <= std::min(maxlen, n); ++len) {
        if (dp[n][len] > best) {
            best = dp[n][len];
            best_len = static_cast<int>(len);
        }
    }
    if (best_len < 0) return false;
    for (Boundary& b : run->bounds) b.space = false;
    size_t j = n;
    int len = best_len;
    std::string dbg_words;
    while (j > 0 && len > 0) {
        const size_t i = j - static_cast<size_t>(len);
        if (i > 0) run->bounds[i - 1].space = true;
        if (std::getenv("QUESEL_OCR_DEBUG_ARSPACE") &&
            std::getenv("QUESEL_OCR_DEBUG_ARSPACE")[0] == '4') {
            if (!dbg_words.empty()) dbg_words += " | ";
            dbg_words += word_of(i, j);
        }
        const int plen = bp[j][static_cast<size_t>(len)];
        j = i;
        len = plen;
    }
    if (!dbg_words.empty())
        std::fprintf(stderr, "arbvit score=%.2f words=%s\n", best, dbg_words.c_str());
    return true;
}

}  // namespace

bool arabic_letter(uint32_t cp) {
    if (!is_arabic_letter_cp(cp)) return false;
    if (cp == 0x0640) return false;  // tatweel
    if (cp >= 0x0600 && cp <= 0x060F) return false;
    if (cp == 0x061B || cp == 0x061C || cp == 0x061E || cp == 0x061F) return false;
    if (cp >= 0x064B && cp <= 0x065F) return false;
    if (cp == 0x0670) return false;
    if (cp == 0x066A || cp == 0x066B || cp == 0x066C || cp == 0x066D) return false;
    if (cp >= 0x06D6 && cp <= 0x06ED) return false;
    return true;
}

bool arabic_dual_joining(uint32_t cp) {
    if (!arabic_letter(cp)) return false;
    switch (cp) {
        case 0x0621:  // ء
        case 0x0622:  // آ
        case 0x0623:  // أ
        case 0x0624:  // ؤ
        case 0x0625:  // إ
        case 0x0627:  // ا
        case 0x0629:  // ة
        case 0x062F:  // د
        case 0x0630:  // ذ
        case 0x0631:  // ر
        case 0x0632:  // ز
        case 0x0648:  // و
        case 0x0671:  // ٱ
        case 0x0695:  // ڕ (Sorani)
        case 0x0698:  // ژ (Sorani/Persian)
        case 0x06C6:  // ۆ (Sorani)
        case 0x06D5:  // ە (Sorani)
            return false;
        default:
            return true;
    }
}

bool ar_correct_spaces(const ArSpaceParams& p, const cv::Mat& crop, const RecOutcome& oc,
                       std::string* text, std::vector<CtcCharSpan>* spans,
                       ArSpaceStats* stats) {
    if (text) *text = oc.text;
    if (spans) *spans = oc.chars;
    if (stats) *stats = ArSpaceStats{};
    if (!p.enabled || !text || !spans) return false;
    if (oc.text_span.empty() || oc.chars.empty() || oc.num_frames <= 0 ||
        oc.resized_width <= 0)
        return false;

    // Decode the logical text and validate the text -> span map.
    std::vector<CharCp> cs;
    cs.reserve(oc.text.size());
    for (size_t i = 0; i < oc.text.size();) {
        const size_t st = i;
        const uint32_t cp = utf8_next_cp(oc.text, &i);
        cs.push_back(CharCp{oc.text.substr(st, i - st), cp, -1});
    }
    if (cs.size() != oc.text_span.size()) return false;
    bool any_arabic = false;
    for (size_t k = 0; k < cs.size(); ++k) {
        cs[k].span = oc.text_span[k];
        if (cs[k].span >= static_cast<int>(oc.chars.size())) return false;
        any_arabic |= arabic_letter(cs[k].cp);
    }
    if (!any_arabic) return false;
    {
        const char* dbg3 = std::getenv("QUESEL_OCR_DEBUG_ARSPACE");
        if (dbg3 && dbg3[0] == '3')
            std::fprintf(stderr, "arspace-enter map=%zu chars=%zu text='%s'\n",
                         oc.text_span.size(), oc.chars.size(), oc.text.c_str());
    }

    // Runs of Arabic-script letters separated only by spaces.
    std::vector<Run> runs;
    for (size_t i = 0; i < cs.size();) {
        if (!arabic_letter(cs[i].cp)) {
            ++i;
            continue;
        }
        Run run;
        size_t j = i;
        while (j < cs.size()) {
            if (arabic_letter(cs[j].cp)) {
                run.letters.push_back(Letter{j, cs[j].cp, cs[j].span, cs[j].ch});
                ++j;
            } else if (cs[j].cp == ' ') {
                ++j;
            } else {
                break;
            }
        }
        if (run.letters.size() >= 2) {
            for (size_t k = 0; k + 1 < run.letters.size(); ++k) {
                Boundary b;
                b.left_letter = static_cast<int>(k);
                b.left_char = run.letters[k].ch;
                b.right_char = run.letters[k + 1].ch;
                for (size_t q = b.left_char + 1; q < b.right_char; ++q) {
                    if (cs[q].cp == ' ' && cs[q].span >= 0) b.space_spans.push_back(cs[q].span);
                }
                b.had_space = b.right_char > b.left_char + 1;
                run.bounds.push_back(std::move(b));
            }
            runs.push_back(std::move(run));
        }
        i = j;
    }
    if (runs.empty()) return false;

    const InkBand band = make_ink_band(crop);
    const int T = oc.num_frames;
    const int stride_w = oc.padded_width > 0 ? oc.padded_width : oc.resized_width;
    const double frame_px =
        (static_cast<double>(stride_w) / static_cast<double>(T)) *
        (static_cast<double>(crop.cols) / static_cast<double>(oc.resized_width));

    bool changed = false;
    int inserted = 0, deleted = 0;
    for (Run& run : runs) {
        double sum_w = 0.0;
        for (const Letter& l : run.letters) {
            if (l.span < 0) continue;
            const CtcCharSpan& sp = oc.chars[static_cast<size_t>(l.span)];
            sum_w += std::max(1, sp.last_frame - sp.first_frame + 1);
        }
        const double avg_span = run.letters.empty() ? 1.0 : sum_w / run.letters.size();
        for (size_t k = 0; k + 1 < run.letters.size(); ++k) {
            Boundary& b = run.bounds[k];
            double ps = 0.0, gap_norm = 0.0, ink = 0.0;
            b.s = boundary_score(p, band, frame_px, T, oc, run.letters[k],
                                 run.letters[k + 1], avg_span, &ps, &gap_norm, &ink);
            b.ps = ps;
            b.gap_norm = gap_norm;
            b.ink = ink;
        }
        bool used_lex = false;
        if (p.lex && p.lex->loaded()) used_lex = viterbi_run(p, &run);
        if (!used_lex) {
            for (Boundary& b : run.bounds) {
                if (b.had_space)
                    b.space = b.s >= p.del;
                else
                    b.space = b.s > p.ins;
            }
        }
        const char* dbg3 = std::getenv("QUESEL_OCR_DEBUG_ARSPACE");
        if (dbg3 && dbg3[0] == '3') {
            for (size_t k = 0; k + 1 < run.letters.size(); ++k) {
                const Boundary& b = run.bounds[k];
                std::fprintf(stderr,
                             "arbdec had=%d space=%d s=%.2f ps=%.2f gap=%.2f ink=%.2f "
                             "dual=%d '%s'|'%s'\n",
                             b.had_space ? 1 : 0, b.space ? 1 : 0, b.s, b.ps, b.gap_norm,
                             b.ink, arabic_dual_joining(run.letters[k].cp) ? 1 : 0,
                             cs[run.letters[k].ch].ch.c_str(),
                             cs[run.letters[k + 1].ch].ch.c_str());
            }
        }
    }
    for (const Run& run : runs) {
        for (const Boundary& b : run.bounds) {
            if (b.space == b.had_space) continue;
            changed = true;
            if (b.space)
                ++inserted;
            else
                deleted += static_cast<int>(std::max<size_t>(1, b.space_spans.size()));
        }
    }
    if (!changed) return false;

    // Rebuild the logical text: drop the spaces of deleted boundaries and add
    // one space at inserted boundaries.  Nothing else changes.
    std::vector<const Boundary*> boundary_ptr(cs.size(), nullptr);
    std::vector<char> skip(cs.size(), 0);
    for (const Run& run : runs) {
        for (const Boundary& b : run.bounds) {
            boundary_ptr[b.left_char] = &b;
            for (size_t q = b.left_char + 1; q < b.right_char; ++q) skip[q] = 1;
        }
    }
    std::string out;
    out.reserve(oc.text.size() + 8);
    for (size_t k = 0; k < cs.size(); ++k) {
        if (skip[k]) continue;
        out += cs[k].ch;
        if (boundary_ptr[k] && boundary_ptr[k]->space) out += ' ';
    }

    // Rebuild the CTC span list in visual order: remove deleted space spans,
    // insert one synthetic space span at each inserted boundary.
    std::vector<char> remove(oc.chars.size(), 0);
    std::map<int, std::vector<CtcCharSpan>> inserts;
    for (const Run& run : runs) {
        for (const Boundary& b : run.bounds) {
            if (!b.space) {
                for (int s : b.space_spans)
                    if (s >= 0) remove[static_cast<size_t>(s)] = 1;
                continue;
            }
            if (b.had_space) continue;
            const int sa = run.letters[static_cast<size_t>(b.left_letter)].span;
            const int sb = run.letters[static_cast<size_t>(b.left_letter) + 1].span;
            if (sa < 0 || sb < 0) continue;
            CtcCharSpan sp;
            sp.text = " ";
            const int pa = oc.chars[static_cast<size_t>(sa)].peak_frame;
            const int pb = oc.chars[static_cast<size_t>(sb)].peak_frame;
            const int mid = std::clamp((pa + pb) / 2, 0, std::max(0, T - 1));
            sp.first_frame = mid;
            sp.last_frame = mid;
            sp.peak_frame = mid;
            sp.prob = 0.5f;
            sp.prob2 = 0.f;
            sp.peak_prob = 0.5f;
            inserts[std::max(sa, sb)].push_back(std::move(sp));
        }
    }
    std::vector<CtcCharSpan> out_spans;
    out_spans.reserve(oc.chars.size() + inserts.size());
    for (int s = 0; s < static_cast<int>(oc.chars.size()); ++s) {
        auto it = inserts.find(s);
        if (it != inserts.end())
            for (const CtcCharSpan& sp : it->second) out_spans.push_back(sp);
        if (!remove[static_cast<size_t>(s)]) out_spans.push_back(oc.chars[static_cast<size_t>(s)]);
    }

    *text = std::move(out);
    *spans = std::move(out_spans);
    if (stats) {
        stats->inserted = inserted;
        stats->deleted = deleted;
    }
    const char* dbg = std::getenv("QUESEL_OCR_DEBUG_ARSPACE");
    if (dbg && dbg[0] == '2') {
        std::fprintf(stderr, "arspace '%s' -> '%s' ins=%d del=%d\n", oc.text.c_str(),
                     text->c_str(), inserted, deleted);
    }
    return true;
}

}  // namespace quesel_ocr
