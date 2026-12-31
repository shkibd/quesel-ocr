// What runs after the chains: Kurdish and other Arabic-script pages, numbers,
// the language route, the tall and inverted re-reads and text seen from the
// side.
#include "page_run.h"

#include <algorithm>
#include <array>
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
#include "missed_text.h"
#include "restack.h"
#include "side_text.h"
#include "ar_spelling.h"
#include "number_merge.h"

namespace quesel_ocr {

void Engine::Impl::PageRun::read_again(const std::string& dir, const std::vector<size_t>& lines,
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
    sched->wait_idle("reread");
}

std::string Engine::Impl::PageRun::ckb_page() {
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
                    trigger = ext < mean && !other_arabic_script_page(texts);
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
    return std::string();
}

void Engine::Impl::PageRun::arabic_numbers() {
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
}

void Engine::Impl::PageRun::language_route() {
    // --lang-route: the page's language needs letters the fast reader of
    // its script lacks: read its lines again with the language's reader
    // and take over the words that hold such letters.
    if (!opts.lang_route_dir.empty() && !opts.lang_rec_dirs.empty()) {
        std::vector<std::string> texts;
        // The second reader leaves out letters it does not have ("B nh" for "Bộ nhớ") and is sure of the
        // rest; the first reader puts plain letters in their place, which keeps the words known.
        const auto by_second = [&](size_t i) {
            return ls[i]->cascade_used && ls[i]->crop_origin == 0 && ls[i]->reader_dir == opts.cascade_rec_dir && base_by_box[i].ok;
        };
        for (size_t i : jobs)
            if (ls[i]->by_box.ok) texts.push_back(by_second(i) ? base_by_box[i].text : ls[i]->by_box.text);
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
                // The merge starts from the reading that is nearer to what the language's reader sees.
                const RecOutcome& first = base_by_box[i];
                const bool back = by_second(i) &&
                                  lang_route.distance(first.text, outs[i].text) < lang_route.distance(st.by_box.text, outs[i].text);
                const int n = lang_route.merge(lang, back ? first : st.by_box, outs[i], &merged);
                if (n > 0) {
                    if (back) {
                        merged.confidence = std::max(merged.confidence, st.by_box.confidence);
                        st.reader_dir = opts.rec_dir;
                    }
                    st.by_box = std::move(merged);
                }
                res.lang_words += n;
            }
        }
    }
}

void Engine::Impl::PageRun::rescue_rereads() {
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
            sched->wait_idle("rescue");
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
}

}  // namespace quesel_ocr
