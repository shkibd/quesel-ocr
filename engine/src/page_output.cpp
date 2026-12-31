// The finished lines of a page: spelling fixes, the word table, the filters,
// the final line and character boxes and the reading order.
#include "page_run.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "ar_spelling.h"
#include "keep_rule.h"
#include "line_text.h"
#include "lineseg.h"

#include "ar_space.h"

namespace quesel_ocr {

// A page reader (--flat-rec) that is not installed is wanted only by pages in its script.
void Engine::Impl::PageRun::note_flat_missing(
const std::vector<std::pair<std::string, std::string>>& ms) {
    for (const auto& m : ms)
        for (const TextLine& l : res.lines)
            if (dominant_script(l.text) == m.first) {
                add_missing(m.second);
                break;
            }
};

// The Arabic reader mixes the letter and digit codes of Arabic, Persian and Uyghur
// (ar_spelling.h).
void Engine::Impl::PageRun::fix_ar_spelling() {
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
void Engine::Impl::PageRun::fix_look_alikes() {
    if (opts.script_check <= 0.0 || !word_table.loaded()) return;
    int foreign = 0;
    for (const TextLine& l : res.lines) foreign += foreign_only_letters(l.text);
    for (TextLine& l : res.lines) {
        l.text = one_script_words(word_table, l.text, foreign >= 4);
        for (Word& w : l.words) w.text = one_script_words(word_table, w.text, foreign >= 4);
    }
};

void Engine::Impl::PageRun::finish(ImageResult* result) {
    fix_ar_spelling();
    fix_look_alikes();
    if (opts.reading_order) Engine::Impl::sort_lines(&res.lines);
    note_flat_missing(flat_missing);
    std::sort(res.missing_models.begin(), res.missing_models.end());
    *result = res;
}


void Engine::Impl::PageRun::page_statistics() {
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
}

void Engine::Impl::PageRun::degree_words() {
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
        bool page_ext = false;
        std::vector<std::string> texts;
        for (size_t i : jobs) {
            texts.push_back(ls[i]->by_box.text);
            for (size_t p = 0; p < texts.back().size();)
                if (is_kurdish_ext_cp(next_cp(texts.back(), &p))) page_ext = true;
        }
        if (page_ext) {
            const bool page_kurdish = kurdish_heh_page(texts);
            for (size_t i : jobs)
                ls[i]->by_box.text = normalise_arabic_variants(
                    ls[i]->by_box.text, true, page_kurdish);
        }
    }
}

const cv::Mat* Engine::Impl::PageRun::used_crop(size_t i) const {
    const LineState& st = *ls[i];
    if (st.crop_origin == 1) return &alt_crops[i];
    const size_t k = static_cast<size_t>(std::max(0, st.crop_origin - 2));
    return st.crop_origin >= 2 && k < st.variants.size() ? &st.variants[k].crop : &crops[i];
}

void Engine::Impl::PageRun::build_lines() {
    const bool debug_lines =
        std::getenv("QUESEL_OCR_DEBUG_LINES") != nullptr;
    std::vector<TextLine> out_lines;
    std::vector<const cv::Mat*> out_crops;
    std::vector<int> out_groups;
    // --keep-rule: the chance of every line to be right and their average over the words of the page.
    std::vector<double> chance;
    double page_chance = 0.0;
    if (opts.keep_rule > 0.0 && word_table.loaded()) {
        chance.assign(boxes.size(), 1.0);
        size_t lines = 0;
        const auto has_text = [&](size_t i) { return valid[i] && ls[i]->by_box.ok && !text_is_blank(ls[i]->by_box.text); };
        for (size_t i = 0; i < boxes.size(); ++i) lines += has_text(i);
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (!has_text(i)) continue;
            const RecOutcome& oc = ls[i]->by_box;
            const auto [x0, x1] = std::minmax({boxes[i].pts[0].x, boxes[i].pts[1].x, boxes[i].pts[2].x, boxes[i].pts[3].x});
            const auto [y0, y1] = std::minmax({boxes[i].pts[0].y, boxes[i].pts[1].y, boxes[i].pts[2].y, boxes[i].pts[3].y});
            const WordEvidence ev = word_evidence(word_table, oc.text);
            KeepSignals s;
            s.text = oc.text;
            s.confidence = oc.confidence;
            s.base_confidence = base_by_box[i].confidence;
            s.p1 = diag_p1[i];
            s.p2 = diag_p2[i];
            s.width = x1 - x0;
            s.height = y1 - y0;
            s.det_score = boxes[i].score;
            s.min_prob = oc.min_prob;
            s.peak_min_prob = oc.peak_min_prob;
            s.peak_min_margin = oc.peak_min_margin;
            s.known = ev.known;
            s.longest_known = ev.longest;
            s.readers_agree = ls[i]->readers_agree;
            s.page_lines = lines;
            chance[i] = keep_chance(s);
        }
        // Twice: the nonsense found with the first average does not count in the second one.
        for (int round = 0; round < 2; ++round) {
            const double least = opts.keep_rule * page_chance;
            double sum = 0.0, words = 0.0;
            for (size_t i = 0; i < boxes.size(); ++i) {
                if (!has_text(i) || chance[i] < least) continue;
                const double n = static_cast<double>(keep_words(ls[i]->by_box.text));
                sum += chance[i] * n;
                words += n;
            }
            if (words > 0.0) page_chance = sum / words;
        }
    }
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
        // --det-digits: a small shape beside text counts only as a sure number.
        const bool no_number = boxes[i].digits && [&] {
            size_t digits = 0, others = 0;
            for (const char c : oc.text) (c >= '0' && c <= '9' ? digits : others) += c != ' ' && c != '.' && c != ')' && c != ':';
            return !(digits >= 1 && digits <= 3 && others == 0 && oc.confidence >= 0.9f);
        }();
        const bool pass_blank =
            oc.ok && !text_is_blank(oc.text) && !stray && !noise && !no_number &&
            !(!chance.empty() && chance[i] < opts.keep_rule * page_chance) &&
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
            const WordEvidence ev = word_table.loaded() ? word_evidence(word_table, oc.text) : WordEvidence();
            std::fprintf(
                stderr,
                "line box=%zu pass=%d cls=%s p1=%.3f top2=%s p2=%.3f "
                "reader=%s routed=%d conf=%.3f cascade=%d tta=%d x=%.1f y=%.1f "
                "w=%.1f h=%.1f crop=%dx%d det=%.3f minp=%.3f pminp=%.3f pmargin=%.3f known=%.2f longest=%zu "
                "agree=%d base=%.3f chance=%.4f text=%s\n",
                i, pass_blank ? 1 : 0, diag_cls[i].c_str(),
                static_cast<double>(diag_p1[i]), diag_top2[i].c_str(),
                static_cast<double>(diag_p2[i]), st.reader_dir.c_str(),
                st.routed ? 1 : 0,
                static_cast<double>(oc.ok ? oc.confidence : 0.f),
                cascade_used[i] ? 1 : 0, tta_reread_all[i] ? 1 : 0,
                x0, y0, x1 - x0, y1 - y0, crops[i].cols, crops[i].rows,
                static_cast<double>(boxes[i].score), static_cast<double>(oc.min_prob),
                static_cast<double>(oc.peak_min_prob), static_cast<double>(oc.peak_min_margin), ev.known, ev.longest,
                st.readers_agree ? 1 : 0, static_cast<double>(base_by_box[i].confidence), chance.empty() ? -1.0 : chance[i],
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
            pieces = segment_line(oc.chars, *used_crop(i), sg, opts, &seg_changed);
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
                // Not for --rec-arabic-ext: neither word list knows its languages, and without a list nothing
                // changes (tested on 519 pictures).
                if (is_ar || is_ckb_reader) {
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
                    if (ar_correct_spaces(ap, *used_crop(i), oc, &nt, &ns, &ast)) {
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
    if (opts.icon_text) drop_icon_text(&out_lines);
    res.lines = std::move(out_lines);
    const auto rec_end = Clock::now();
    double load_delta = sched->load_ms() - load_start;
    if (load_delta < 0.0) load_delta = 0.0;
    res.stages.load_ms = load_delta;
    res.stages.rec_ms = std::max(0.0, elapsed_ms(rec_start, rec_end) - load_delta);
    res.stages.total_ms = elapsed_ms(t0, Clock::now());
}

}  // namespace quesel_ocr
