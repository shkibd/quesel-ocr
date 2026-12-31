// The per-line chains: text routing, script check, cascade, TTA and the flat
// crop of a curved line.  A chain ends by handing the line to the next one.
#include "page_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <allocator.h>
#include <net.h>

#include "ar_crop.h"
#include "cv_compat.h"
#include "curved.h"
#include "line_crop.h"
#include "line_rules.h"
#include "line_text.h"
#include "span_reread.h"

namespace quesel_ocr {

int Engine::Impl::PageRun::effective_class(int idx) const {
    if (japanese_page && kana_idx >= 0 && idx >= 0 && idx < num_classes &&
        (classes[idx] == "han" || classes[idx] == "kana")) {
        return kana_idx;
    }
    return idx;
}

const std::string& Engine::Impl::PageRun::reader_dir_for_class(int idx) const {
    if (idx >= 0 && idx < num_classes && classes[idx] == "other_symbol" &&
        page_recs.find("other_symbol") == page_recs.end()) {
        const std::string& cyr = reader_dir_for("cyrillic");
        if (cyr != opts.rec_dir) return cyr;
    }
    return reader_dir_for(classes[static_cast<size_t>(idx)]);
}

const std::string& Engine::Impl::PageRun::raw_reader_dir_for_class(int idx) const {
    if (idx >= 0 && idx < num_classes && classes[idx] == "other_symbol" &&
        page_recs.find("other_symbol") == page_recs.end()) {
        const std::string& cyr = raw_reader_dir_for("cyrillic");
        if (cyr != opts.rec_dir) return cyr;
    }
    return raw_reader_dir_for(classes[static_cast<size_t>(idx)]);
}

int Engine::Impl::PageRun::script_index(const char* name) const {
    const auto it = std::find(classes.begin(), classes.end(), name);
    return it == classes.end() ? -1 : static_cast<int>(it - classes.begin());
}

bool Engine::Impl::PageRun::icon_like(size_t i) const {
    return opts.line_route > 0.0 && jobs.size() > 3 && 2 * crops[i].cols < 3 * crops[i].rows;
}

void Engine::Impl::PageRun::init_chains() {
    dir_class.clear();
    if (opts.route_by_text) {
        for (const auto& kv : page_recs) {
            if (!kv.second.empty()) dir_class.emplace(kv.second, kv.first);
        }
    }
    latin_dir.clear();
    cjk_dir.clear();
    if (!opts.cascade_rec_dir.empty() || !opts.cascade_rec2_dir.empty()) {
        auto routed_dir_of = [&](const char* script) -> std::string {
            auto it = page_recs.find(script);
            return it == page_recs.end() ? std::string() : it->second;
        };
        latin_dir = routed_dir_of("latin");
        cjk_dir = routed_dir_of("han_kana");
        if (cjk_dir.empty()) cjk_dir = routed_dir_of("han");
    }
    tta_enabled = opts.tta_threshold() > 0.0 && !tta_kinds.empty();
    orient_gate =
        has_orient && !opts.tta_orient_all &&
        std::find(tta_kinds.begin(), tta_kinds.end(), TtaKind::Rot180) !=
            tta_kinds.end();
    script_checks = opts.script_check > 0.0;
    check_latin = script_index("latin");
    check_scripts[0] = script_index("cyrillic");
    check_scripts[1] = script_index("greek");
    check_latin_dir =
        opts.latin_check_dir.empty() ? reader_dir_for("latin") : opts.latin_check_dir;
}

void Engine::Impl::PageRun::finish_routing(size_t i) {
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
                    // No class: the reader failed and the base reading stands in for it.
                    const std::string cname = cands[k].cls_idx >= 0
                                                  ? classes[static_cast<size_t>(cands[k].cls_idx)]
                                                  : dominant_script(oc.text);
                    const double share = cname.empty() ? 1.0 : script_share(oc.text, cname);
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
}

void Engine::Impl::PageRun::start_route_by_text_stage(size_t i) {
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
}

auto Engine::Impl::PageRun::latin_facts(const std::string& t) -> LatinFacts {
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
}

bool Engine::Impl::PageRun::check_prefers(size_t i, const RecOutcome& alt, int a, const RecOutcome& cur, int c) {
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
}

bool Engine::Impl::PageRun::mixes_scripts(const std::string& text) {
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
}

void Engine::Impl::PageRun::start_cyrillic_try(size_t i) {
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
}

void Engine::Impl::PageRun::start_script_check_stage(size_t i) {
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
}

void Engine::Impl::PageRun::start_cascade_stage(size_t i) {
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
    cv::Mat cascade_crop;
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
        st.cascade_part = opts.cascade_span > 0.0 && !st.routed && !has2 && !is_curved[i] &&
                          unsure_span(st.by_box, opts.cascade_span, &st.cascade_cut);
        if (st.cascade_part) {
            // Frames to crop columns; the stretch starts on a frame, so its frames line up.
            const RecOutcome& r = st.by_box;
            const double col = static_cast<double>(r.padded_width) / r.num_frames * crops[i].cols / r.resized_width;
            const int x0 = std::clamp(static_cast<int>(std::lround(st.cascade_cut.from * col)), 0, crops[i].cols - 1);
            const int x1 = std::clamp(static_cast<int>(std::lround(st.cascade_cut.to * col)), x0 + 1, crops[i].cols);
            cascade_crop = crops[i].colRange(x0, x1).clone();
        }
    }
    if (no_jobs) {
        start_latin_check_stage(i);
        return;
    }
    auto submit_one = [&](const std::string& dir, bool is1) -> bool {
        std::string e;
        if (!sched->submit_reader(
                dir, reader_threads(dir), cascade_crop.empty() ? crops[i] : cascade_crop,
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
                        if (is1) st.cascade_out1 = st.cascade_part ? with_span(st.by_box, st.cascade_cut, oc) : oc;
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
}

void Engine::Impl::PageRun::start_cascade_combine(size_t i) {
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
            // The same letters, but "Reply \u00B7 12" became "Reply\u00B712": the first reading stays.
            const bool spaces_only = alt.ok && st.by_box.ok && lost_only_sign_spaces(alt.text, st.by_box.text);
            if (spaces_only) {
                st.by_box.confidence = std::max(st.by_box.confidence, alt.confidence);
                st.cascade_used = true;
                cascade_used[i] = 1;
            } else if (!lost && (opts.cascade_always || alt.confidence > st.by_box.confidence)) {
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
}

bool Engine::Impl::PageRun::latin_check_wanted(const LineState& st, const cv::Mat& crop) {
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
}

bool Engine::Impl::PageRun::accent_next_to_digit(const std::string& t) {
    bool accent = false, digit = false;
    for (size_t p = 0; p < t.size();) {
        const uint32_t cp = next_cp(t, &p);
        if (cp == ' ') accent = digit = false;
        accent |= cp >= 0xC0 && std::strcmp(cp_script(cp), "latin") == 0;
        digit |= cp >= '0' && cp <= '9';
        if (accent && digit) return true;
    }
    return false;
}

void Engine::Impl::PageRun::start_latin_check_stage(size_t i) {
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
                               word_line_score(word_table, use->text, opts.word_space_oov, &sa) &&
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
}

void Engine::Impl::PageRun::start_tta_stage(size_t i) {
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
}

void Engine::Impl::PageRun::start_tta_variants(size_t i, float p180) {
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
}

void Engine::Impl::PageRun::start_tta_combine(size_t i) {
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
}

void Engine::Impl::PageRun::start_dual_stage(size_t i) {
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
}

}  // namespace quesel_ocr
