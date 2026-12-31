// Text seen from the side of the page: mirror images, halved views and the
// second reading that turns them into normal lines.
#include "page_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <allocator.h>
#include <net.h>

#include "cv_compat.h"
#include "line_crop.h"
#include "line_rules.h"
#include "line_text.h"
#include "side_text.h"

namespace quesel_ocr {


void Engine::Impl::PageRun::side_text() {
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
            const bool unsure = weak(i, opts.min_conf);
            // A small box that is read well is never halved: no need to look for its mirror image.
            MirrorLine ml;
            if (wu < 6.0 * hu && (large || unsure)) ml = mirror_line(bgr, u, 0.35, 0.72);
            // Ordinary lines gain nothing from a wider crop, however unsure: only slanted, narrowing
            // or squeezed ones and those with a mirror image.
            const double len = wu * std::sqrt(1.0 + slope * slope);
            const bool side = std::fabs(slope) >= 0.1 || len < 0.25 * hu * static_cast<double>(marks) ||
                              (len < 6.0 * hu && std::max(hl, hr) > 1.2 * std::min(hl, hr) && std::fabs(hl - hr) >= 8.0);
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
                sched->wait_idle("side views");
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
                sched->wait_idle("side check");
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
                    else if (fo.other && !fn.other &&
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
                    st.crop_origin = 0;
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
}

}  // namespace quesel_ocr
