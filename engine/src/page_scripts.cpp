// What the page is: the first reading, the script decisions and the routing
// of the lines into the per-line chains.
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

#include "ar_crop.h"
#include "ar_spelling.h"
#include "cv_compat.h"
#include "curved.h"
#include "line_crop.h"
#include "line_text.h"
#include "screen_layout.h"
#include "span_reread.h"

namespace quesel_ocr {

std::string Engine::Impl::PageRun::init_lines() {
    load_start = sched->load_ms();
    debug_cls = std::getenv("QUESEL_OCR_DEBUG_CLS") != nullptr;

    base_by_box.assign(boxes.size(), RecOutcome());
    diag_cls.assign(boxes.size(), std::string());
    diag_top2.assign(boxes.size(), std::string());
    diag_p1.assign(boxes.size(), -1.f);
    diag_p2.assign(boxes.size(), -1.f);
    cascade_used.assign(boxes.size(), 0);
    tta_reread_all.assign(boxes.size(), 0);
    preds.assign(boxes.size(), ScriptPrediction());
    p3.assign(has_cls_new ? boxes.size() : 0, ScriptPrediction());
    kana_whole.assign(boxes.size(), 0.f);  // see whole_line_kana
    classes.clear();
    new_map.clear();
    primary_classes = 0;
    num_classes = 0;
    kana_idx = -1;
    shared_prep = has_cls_new && cls.img_h() == cls_new.img_h() &&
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

    rec_start = Clock::now();
    cls_start = Clock::now();
    std::mutex cls_done_m;
    cls_done_tp = cls_start;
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
    cls_had_any = (has_cls || orient_all_pre) && !jobs.empty();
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
        sched->wait_idle("orient");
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
    sched->wait_idle("base");
    {
        std::lock_guard<std::mutex> lk(err_m);
        if (!chain_err.empty()) return chain_err;
    }
    return std::string();
}

void Engine::Impl::PageRun::create_line_states() {
    ls.clear();
    ls.resize(boxes.size());
    for (size_t i : jobs) {
        ls[i] = std::make_unique<LineState>();
        ls[i]->reader_dir = opts.rec_dir;
        ls[i]->geom = {is_curved[i] ? curved_geom[i] : crop_to_image[i],
                       static_cast<double>(crops[i].rows), crops[i].cols};
    }
}

void Engine::Impl::PageRun::init_page_state() {
    new_script_page = false;
    new_page_class = -1;  // the new script of a good part of the page's lines
    // Icons look like Burmese, Korean or kana letters to the classifier: with --line-route a crop
    // that is about as high as wide says nothing about the script on a page with more lines.
    japanese_page = false;
    kana_conf_count = 0;
    nonbase_conf = 0;
    base_unreadable = false;
    base_page = true;
    final_preds.assign(boxes.size(), ScriptPrediction());
    post_ms = 0.0;
}

void Engine::Impl::PageRun::decide_page() {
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
                sched->wait_idle("prior1");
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
}

std::string Engine::Impl::PageRun::kana_page() {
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
    med_conf =
        base_confs_all.empty() ? 0.0 : median(base_confs_all);
    cjk_frac =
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
                    if (c.cols > maxw + 2 * c.rows) {  // Latin words or a time may come first
                        kcrops.push_back(c(cv::Rect(c.cols - maxw, 0, maxw, c.rows)));
                        kboxes.push_back(e.second);
                    }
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
                sched->wait_idle("kana");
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
    return std::string();
}

void Engine::Impl::PageRun::page_prior() {
    prior_idx = -1;
    // --page-prior-strong: classes with less than half of the
    // dominant script's lines; a line of one of them also gets S's reader.
    prior_strong = false;
    prior_rare.assign(static_cast<size_t>(std::max(0, num_classes)), 0);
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
                        sched->wait_idle("prior2");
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
}

void Engine::Impl::PageRun::apply_latin_word_evidence() {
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
}

void Engine::Impl::PageRun::pad_arabic_crops() {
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
                if (p.p1 < 0.6f && p.top2 >= 0 && p.top2 < num_classes && classes[static_cast<size_t>(p.top2)] == "latin") continue;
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
}

std::string Engine::Impl::PageRun::route_lines() {
    if (!has_cls)
        route_plain();
    else if (base_page)
        route_base_page();
    else
        route_classified();

    sched->wait_idle("chains");
    {
        std::lock_guard<std::mutex> lk(err_m);
        if (!chain_err.empty()) return chain_err;
    }
    return std::string();
}

void Engine::Impl::PageRun::route_plain() {
    bool setup_failed = false;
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
    (void)setup_failed;
}

void Engine::Impl::PageRun::route_base_page() {
    bool setup_failed = false;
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
    (void)setup_failed;
}

void Engine::Impl::PageRun::route_classified() {
    bool setup_failed = false;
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
            if (prior_idx >= 0 && t1 >= 0 && t1 < num_classes) {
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
    (void)setup_failed;
}

}  // namespace quesel_ocr
