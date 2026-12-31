// Detector input, page pass, photo pass, picture blocks, missed text, joining,
// areas to skip and the crops of one page.
#include "page_run.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <allocator.h>
#include <net.h>

#include "ar_crop.h"
#include "cv_compat.h"
#include "curved.h"
#include "detector.h"
#include "line_crop.h"
#include "line_text.h"
#include "missed_text.h"
#include "screen_layout.h"

namespace quesel_ocr {


Engine::Impl::PageRun::PageRun(Impl& impl, const cv::Mat& image) : e(impl), bgr(image) {
    res.width = bgr.cols;
    res.height = bgr.rows;
    t0 = Clock::now();
    for (const std::string& d : e.init_missing) add_missing(d);
    page_recs = opts.script_rec_dirs;
    if (!opts.flat_rec_dirs.empty() && flat_share(bgr) >= opts.flat_rec_share) {
        for (const auto& kv : opts.flat_rec_dirs) {
            if (!e.optional_missing(kv.second)) page_recs[kv.first] = kv.second;
            else flat_missing.push_back(kv);
        }
    }
}

void Engine::Impl::PageRun::add_missing(const std::string& dir) {
    if (dir.empty()) return;
    std::lock_guard<std::mutex> lk(missing_m);
    if (std::find(res.missing_models.begin(), res.missing_models.end(), dir) ==
        res.missing_models.end())
        res.missing_models.push_back(dir);
}

bool Engine::Impl::PageRun::ensure_opt(const std::string& dir) {
    if (dir.empty() || dir == opts.rec_dir) return true;
    if (e.ensure_optional_reader(dir, e.sched_reader_threads(dir))) return true;
    add_missing(dir);
    return false;
}

// More than 60 % of the line's upright box lies in one of the areas the app does not need.
bool Engine::Impl::PageRun::in_skip_area(const DetBox& b) const {
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    for (const cv::Point2f& q : b.pts) {
        x0 = std::min(x0, q.x), y0 = std::min(y0, q.y);
        x1 = std::max(x1, q.x), y1 = std::max(y1, q.y);
    }
    const float area = (x1 - x0) * (y1 - y0);
    return std::any_of(e.ctl->skip_areas.begin(), e.ctl->skip_areas.end(), [&](const RunControl::Area& a) {
        const float w = std::min(x1, a.x1) - std::max(x0, a.x0), h = std::min(y1, a.y1) - std::max(y0, a.y0);
        return w > 0.f && h > 0.f && w * h > 0.6f * area;
    });
}

std::string Engine::Impl::PageRun::detect_page() {
    ncnn::Mat input;
    int pw = 0, ph = 0;
    std::string err;
    // --det-photo: images that are not screenshot-like (same aspect rule as the adaptive
    // resize policy) use the second detector.
    Detector* dp = &e.det;
    const int mx = std::max(bgr.cols, bgr.rows), mn = std::min(bgr.cols, bgr.rows);
    const double aspect = mn > 0 ? static_cast<double>(mx) / mn : 1.0;
    const double screen_aspect = opts.screenshot_aspect(bgr.cols, bgr.rows);
    sched->set_tight(opts.rec_tight && aspect >= screen_aspect);
    const bool flat = opts.det_photo_max_flat > 0.0 && aspect < screen_aspect &&
                      flat_share(bgr) >= opts.det_photo_max_flat;
    if (flat) {
        // a scan: dense print, the base detector at full scale reads it better
    } else if (has_det_photo) {
        if (aspect < screen_aspect) dp = &e.det_photo;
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

    if (cancelled()) return Engine::kCancelled;
    ncnn::Mat pred;
    if (!det.infer(input, &pred, &err)) return err;
    auto t3 = Clock::now();
    res.stages.det_infer_ms = elapsed_ms(t2, t3);

    // Detections after the first one count as detection time too, not as post-processing.
    double more_infer_ms = 0.0;
    const auto infer_more = [&](Detector& d, const ncnn::Mat& in, ncnn::Mat* out) {
        if (cancelled()) {
            err = Engine::kCancelled;
            return false;
        }
        const auto ti = Clock::now();
        const bool ok = d.infer(in, out, &err);
        more_infer_ms += elapsed_ms(ti, Clock::now());
        return ok;
    };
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
                !infer_more(det, input, &pred) ||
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
                return d.prepare_scaled(crop, c.ratio, &bin, &bw, &bh, &err) && infer_more(d, bin, &bpred) &&
                       d.postprocess(bpred, crop.cols, crop.rows, &bb, &err);
            };
            const bool photo_block = opts.det_block_photo && has_det_photo;
            if (!detect(photo_block ? e.det_photo : det)) return err;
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
        // Highest probability that the page pass gave anywhere in the region.
        const auto region_prob = [&](const cv::Rect& r) {
            const ncnn::Mat map = pred.dims == 2 ? pred : pred.dims == 3 ? pred.channel(0) : pred.channel(0).channel(0);
            const int rows = kept_rows.empty() ? bgr.rows : static_cast<int>(kept_rows.size());
            const int x0 = r.x * map.w / bgr.cols, x1 = std::min(map.w, (r.x + r.width) * map.w / bgr.cols + 1);
            float top = 0.f;
            for (int y = 0; y < map.h; ++y) {
                const int yo = std::min(rows - 1, static_cast<int>((y + 0.5) * rows / map.h));
                const int py = kept_rows.empty() ? yo : kept_rows[static_cast<size_t>(yo)];
                if (py >= r.y && py < r.y + r.height)
                    top = std::max(top, *std::max_element(map.row(y) + x0, map.row(y) + std::max(x1, x0 + 1)));
            }
            return static_cast<double>(top);
        };
        std::vector<InkRegion> regions = missed_ink(bgr, boxes, opts.det_screen_ink);
        if (opts.det_ink_prob > 0.0)
            regions.erase(std::remove_if(regions.begin(), regions.end(), [&](const InkRegion& t) { return region_prob(t.r) < opts.det_ink_prob; }),
                          regions.end());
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
            if (!det.prepare_scaled(crop, rb, &bin, &bw, &bh, &err) || !infer_more(det, bin, &bpred) ||
                !det.postprocess(bpred, crop.cols, crop.rows, &bb, &err))
                return err;
            if (std::getenv("QUESEL_OCR_DEBUG_INK"))
                std::fprintf(stderr, "ink region %d,%d %dx%d cells=%d ratio=%.2f boxes=%zu top=%.3f\n", r.x, r.y,
                             r.width, r.height, regions[k].cells, rb, bb.size(), region_prob(r));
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
    if (e.ctl && !e.ctl->skip_areas.empty()) {
        const size_t found = boxes.size();
        boxes.erase(std::remove_if(boxes.begin(), boxes.end(), [&](const DetBox& b) { return in_skip_area(b); }), boxes.end());
        res.skipped_lines = static_cast<int>(found - boxes.size());
    }
    if (cancelled()) return Engine::kCancelled;
    auto t4 = Clock::now();
    res.stages.det_post_ms = elapsed_ms(t3, t4) - more_infer_ms;
    res.stages.det_infer_ms += more_infer_ms;
    return std::string();
}

void Engine::Impl::PageRun::merge_arabic_boxes() {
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
}

void Engine::Impl::PageRun::make_crops() {
    auto t5 = Clock::now();
    // The page holds the crops; start them empty.
    crops.assign(boxes.size(), cv::Mat());
    crop_to_image.assign(boxes.size(), std::array<double, 9>{});
    alt_crops.assign(boxes.size(), cv::Mat());
    alt_to_image.assign(boxes.size(), std::array<double, 9>{});
    alt_valid.assign(boxes.size(), 0);
    valid.assign(boxes.size(), 0);
    jobs.clear();
    jobs.reserve(boxes.size());
    is_curved.assign(boxes.size(), 0);
    curved_strip.assign(boxes.size(), CurvedStrip());
    curved_geom.assign(boxes.size(), std::array<double, 9>{});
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
}

}  // namespace quesel_ocr
