// Tests for the library option API (parse_options, load_profile) and the raw
// pixel entry point (Engine::run_pixels).

#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <cmath>
#include <array>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "quesel_ocr/quesel_ocr.h"

namespace {

int failures = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        std::printf("FAIL line %d: %s\n", line, expr);
        ++failures;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

bool same_points(const std::array<quesel_ocr::Point, 4>& a,
                 const std::array<quesel_ocr::Point, 4>& b) {
    for (size_t k = 0; k < a.size(); ++k) {
        if (a[k].x != b[k].x || a[k].y != b[k].y) return false;
    }
    return true;
}

// run_pixels must give exactly the same lines as run on the same image: same
// count, text, confidence and geometry.
bool same_result(const quesel_ocr::ImageResult& a, const quesel_ocr::ImageResult& b) {
    if (a.width != b.width || a.height != b.height) return false;
    if (a.lines.size() != b.lines.size()) return false;
    for (size_t i = 0; i < a.lines.size(); ++i) {
        const quesel_ocr::TextLine& x = a.lines[i];
        const quesel_ocr::TextLine& y = b.lines[i];
        if (x.text != y.text) return false;
        if (x.confidence != y.confidence) return false;
        if (x.det_confidence != y.det_confidence) return false;
        if (!same_points(x.points, y.points)) return false;
        if (x.words.size() != y.words.size()) return false;
        for (size_t j = 0; j < x.words.size(); ++j) {
            if (x.words[j].text != y.words[j].text) return false;
            if (x.words[j].confidence != y.words[j].confidence) return false;
            if (!same_points(x.words[j].points, y.words[j].points)) return false;
        }
    }
    return true;
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) {
        if (!s.empty()) s += '|';
        s += x;
    }
    return s;
}

void test_parse_options() {
    quesel_ocr::Options opts;
    quesel_ocr::TessOptions tess;
    std::vector<std::string> unknown;

    std::string err = quesel_ocr::parse_options(
        {"--limit-side", "736", "--fp16", "1", "--threads", "4", "--cascade-rec",
         "models/v6_small_rec_fg", "--script-cls", "models/script_cls_v2",
         "--tess-psm", "13", "--tess-height", "48"},
        &opts, &tess, &unknown);
    CHECK(err.empty());
    CHECK(opts.limit_side_len == 736);
    CHECK(opts.fp16);
    CHECK(opts.threads == 4);
    CHECK(opts.cascade_rec_dir == "models/v6_small_rec_fg");
    CHECK(opts.script_cls_dir == "models/script_cls_v2");
    CHECK(tess.psm == 13);
    CHECK(tess.height == 48);
    CHECK(unknown.empty());

    // --small-max-aspect: only pictures up to --small-max-long, never below --max-aspect.
    {
        quesel_ocr::Options sw;
        quesel_ocr::TessOptions swt;
        std::vector<std::string> swu;
        CHECK(sw.screenshot_aspect(1000, 600) == 1.6);
        CHECK(quesel_ocr::parse_options({"--small-max-aspect", "1.8"}, &sw, &swt, &swu).empty());
        CHECK(sw.screenshot_aspect(1000, 600) == 1.8);
        CHECK(sw.screenshot_aspect(600, 1100) == 1.8);
        CHECK(sw.screenshot_aspect(1101, 650) == 1.6);
        CHECK(quesel_ocr::parse_options({"--small-max-aspect", "1.2"}, &sw, &swt, &swu).empty());
        CHECK(sw.screenshot_aspect(1000, 600) == 1.6);
    }
    // --rec-omp-blocktime is an exact flag, not a --rec-<script> reader dir.
    {
        quesel_ocr::Options rb;
        quesel_ocr::TessOptions rbt;
        std::vector<std::string> rbu;
        CHECK(quesel_ocr::parse_options({"--rec-omp-blocktime", "0"}, &rb, &rbt, &rbu).empty());
        CHECK(rb.rec_omp_blocktime == 0);
        CHECK(rb.omp_blocktime == -1);
        CHECK(rb.script_rec_dirs.empty());
    }

    // Android performance hint: on by default (2, heartbeat 50 ms), 0..2, target >= 1 ms.
    {
        quesel_ocr::Options ph;
        quesel_ocr::TessOptions pht;
        std::vector<std::string> phu;
        CHECK(ph.perf_hint == 2);
        CHECK(ph.perf_hint_target_ms == 33);
        CHECK(ph.perf_hint_tick_ms == 50);
        CHECK(quesel_ocr::parse_options({"--perf-hint", "1", "--perf-hint-target-ms", "50",
                                    "--perf-hint-tick-ms", "0"},
                                   &ph, &pht, &phu).empty());
        CHECK(ph.perf_hint == 1);
        CHECK(ph.perf_hint_tick_ms == 0);
        CHECK(ph.perf_hint_target_ms == 50);
        CHECK(phu.empty());
        CHECK(!quesel_ocr::parse_options({"--perf-hint", "3"}, &ph, &pht, &phu).empty());
        CHECK(!quesel_ocr::parse_options({"--perf-hint-target-ms", "0"}, &ph, &pht, &phu).empty());
    }

    // --kana-top1-evidence (default off).
    {
        quesel_ocr::Options ko;
        quesel_ocr::TessOptions kt;
        std::vector<std::string> ku;
        CHECK(quesel_ocr::parse_options({}, &ko, &kt, &ku).empty());
        CHECK(!ko.kana_top1_evidence);
        CHECK(quesel_ocr::parse_options({"--kana-top1-evidence", "1"}, &ko, &kt, &ku).empty());
        CHECK(ko.kana_top1_evidence);
        CHECK(ku.empty());
        CHECK(ko.new_script_base_veto == 0.0);
        CHECK(quesel_ocr::parse_options({"--new-script-base-veto", "0.95"}, &ko, &kt, &ku).empty());
        CHECK(ko.new_script_base_veto == 0.95);
        CHECK(!quesel_ocr::parse_options({"--new-script-base-veto", "2"}, &ko, &kt, &ku).empty());
    }

    // Screenshot detector options (default off = identical to master).
    {
        quesel_ocr::Options so;
        quesel_ocr::TessOptions st;
        std::vector<std::string> su;
        CHECK(quesel_ocr::parse_options({}, &so, &st, &su).empty());
        CHECK(so.det_collapse_bands == 0);
        CHECK(so.det_collapse_keep == 16);
        CHECK(so.det_collapse_tol == 10);
        CHECK(so.det_screen_min_short == 0);
        CHECK(so.det_screen_min_aspect == 0.0);
        CHECK(!so.det_screen_landscape);
        CHECK(quesel_ocr::parse_options({"--det-collapse-bands", "32", "--screen-min-short", "600",
                                    "--screen-min-aspect", "1.9", "--screen-landscape", "1"},
                                   &so, &st, &su)
                  .empty());
        CHECK(so.det_collapse_bands == 32);
        CHECK(so.det_screen_min_short == 600);
        CHECK(so.det_screen_min_aspect == 1.9);
        CHECK(so.det_screen_landscape);
        CHECK(!quesel_ocr::parse_options({"--det-collapse-bands", "-1"}, &so, &st, &su).empty());
        CHECK(!quesel_ocr::parse_options({"--det-collapse-keep", "1"}, &so, &st, &su).empty());
        CHECK(!quesel_ocr::parse_options({"--det-collapse-tol", "300"}, &so, &st, &su).empty());
        // picture blocks of screenshots detected again alone
        quesel_ocr::Options bo;
        CHECK(quesel_ocr::parse_options({}, &bo, &st, &su).empty());
        CHECK(bo.det_screen_blocks == 0);
        CHECK(bo.det_block_max_ratio == 2.0);
        CHECK(bo.det_block_gain == 1.4);
        CHECK(!bo.det_block_photo);
        CHECK(quesel_ocr::parse_options({"--screen-blocks", "600", "--screen-block-max-ratio", "1.0",
                                    "--screen-block-gain", "2", "--screen-block-photo", "1"},
                                   &bo, &st, &su)
                  .empty());
        CHECK(bo.det_screen_blocks == 600);
        CHECK(bo.det_block_max_ratio == 1.0);
        CHECK(bo.det_block_gain == 2.0);
        CHECK(bo.det_block_photo);
        CHECK(bo.cls_window_aspect == 0.0);
        CHECK(bo.page_prior_strong == 0 && bo.det_photo_first == 0.0);
        CHECK(quesel_ocr::parse_options({"--page-prior-strong", "3", "--photo-first-scale", "0.75", "--photo-small-px", "12", "--photo-max-flat", "0.7"},
                                   &bo, &st, &su)
                  .empty());
        CHECK(bo.page_prior_strong == 3 && bo.det_photo_first == 0.75 && bo.det_photo_small_px == 12.0 && bo.det_photo_max_flat == 0.7);
        CHECK(quesel_ocr::parse_options({"--cls-window", "8", "--lang-route", "lr", "--lang-rec", "vie=a/vie",
                                    "--lang-rec", "srp=b", "--lang-min-words", "4", "--lang-min-share", "0.1"},
                                   &bo, &st, &su)
                  .empty());
        CHECK(bo.cls_window_aspect == 8.0);
        CHECK(bo.lang_route_dir == "lr");
        CHECK(bo.lang_rec_dirs.size() == 2 && bo.lang_rec_dirs.at("vie") == "a/vie");
        CHECK(bo.flat_rec_dirs.empty() && bo.flat_rec_share == 0.5);
        CHECK(quesel_ocr::parse_options({"--flat-rec", "devanagari=a/deva", "--flat-rec-share", "0.6"}, &bo, &st, &su).empty());
        CHECK(bo.flat_rec_dirs.at("devanagari") == "a/deva" && bo.flat_rec_share == 0.6);
        CHECK(!quesel_ocr::parse_options({"--flat-rec", "devanagari"}, &bo, &st, &su).empty());
        CHECK(bo.lang_min_words == 4 && bo.lang_min_share == 0.1);
        CHECK(!quesel_ocr::parse_options({"--lang-rec", "vie"}, &bo, &st, &su).empty());
        CHECK(!quesel_ocr::parse_options({"--screen-blocks", "-1"}, &bo, &st, &su).empty());
        CHECK(!quesel_ocr::parse_options({"--screen-block-max-ratio", "0"}, &bo, &st, &su).empty());
    }

    // INT8 model switch options (default off = identical to master).
    {
        quesel_ocr::Options io;
        quesel_ocr::TessOptions it;
        std::vector<std::string> iu;
        CHECK(quesel_ocr::parse_options({}, &io, &it, &iu).empty());
        CHECK(io.int8_models.empty());
        CHECK(!io.int8_force);
        err = quesel_ocr::parse_options(
            {"--int8-models", "v6_small_rec_fg,v6_tiny_det_fg", "--int8-force", "1"},
            &io, &it, &iu);
        CHECK(err.empty());
        CHECK(io.int8_models == "v6_small_rec_fg,v6_tiny_det_fg");
        CHECK(io.int8_force);
    }

    // Rescue re-read options (default off = current behaviour).
    {
        quesel_ocr::Options ro;
        quesel_ocr::TessOptions rt;
        std::vector<std::string> ru;
        err = quesel_ocr::parse_options(
            {"--tall-restack", "1", "--tall-restack-gate", "minp",
             "--tall-restack-below", "0.8", "--tall-restack-min-aspect", "1.6",
             "--tall-restack-valley", "0.25", "--tall-restack-min-cell", "0.6",
             "--tall-restack-max-cell", "1.5", "--tall-restack-gap", "0.1",
             "--tall-restack-target", "0.85", "--tall-restack-margin", "0.05",
             "--invert-reread", "1", "--invert-reread-gate", "margin",
             "--invert-reread-below", "0.85", "--invert-reread-sat", "0.5",
             "--invert-reread-border", "0.05", "--invert-reread-margin", "0.04",
             "--invert-reread-variants", "invert,gray", "--rescue-min-conf", "0.7",
             "--rescue-min-conf-arabic", "0.75"},
            &ro, &rt, &ru);
        CHECK(err.empty());
        CHECK(ro.tall_restack);
        CHECK(ro.tall_restack_gate == "minp");
        CHECK(ro.tall_restack_below == 0.8);
        CHECK(ro.tall_restack_min_aspect == 1.6);
        CHECK(ro.tall_restack_valley == 0.25);
        CHECK(ro.tall_restack_min_cell == 0.6);
        CHECK(ro.tall_restack_max_cell == 1.5);
        CHECK(ro.tall_restack_gap == 0.1);
        CHECK(ro.tall_restack_target == 0.85);
        CHECK(ro.tall_restack_margin == 0.05);
        CHECK(ro.invert_reread);
        CHECK(ro.invert_reread_gate == "margin");
        CHECK(ro.invert_reread_below == 0.85);
        CHECK(ro.invert_reread_sat == 0.5);
        CHECK(ro.invert_reread_border == 0.05);
        CHECK(ro.invert_reread_margin == 0.04);
        CHECK(join(ro.invert_reread_variants) == "invert|gray");
        CHECK(ro.rescue_min_conf == 0.7);
        CHECK(ro.rescue_min_conf_arabic == 0.75);
        quesel_ocr::Options def;
        quesel_ocr::TessOptions deft;
        std::vector<std::string> defu;
        CHECK(quesel_ocr::parse_options({}, &def, &deft, &defu).empty());
        CHECK(!def.tall_restack);
        CHECK(!def.invert_reread);
        CHECK(def.rescue_min_conf == 0.0);
        CHECK(def.rescue_min_conf_arabic == 0.0);
        CHECK(join(def.invert_reread_variants) == "invert|gray");
    }

    // CLI-only flags come back through *unknown, with their value.
    quesel_ocr::Options cli_opts;
    quesel_ocr::TessOptions cli_tess;
    std::vector<std::string> cli_unknown;
    err = quesel_ocr::parse_options(
        {"--images", "data/parity/images", "--out", "o.jsonl", "--warmup", "0",
         "--chars", "--line-pad-frac", "0.1"},
        &cli_opts, &cli_tess, &cli_unknown);
    CHECK(err.empty());
    CHECK(join(cli_unknown) ==
          "--images|data/parity/images|--out|o.jsonl|--warmup|0|--chars|"
          "--line-pad-frac|0.1");

    // Bad values and missing values are errors.
    quesel_ocr::Options bad;
    quesel_ocr::TessOptions bad_tess;
    std::vector<std::string> bad_unknown;
    CHECK(!quesel_ocr::parse_options({"--threads", "x"}, &bad, &bad_tess, &bad_unknown).empty());
    CHECK(!quesel_ocr::parse_options({"--det-backend", "tensorrt"}, &bad, &bad_tess,
                                &bad_unknown).empty());
    CHECK(!quesel_ocr::parse_options({"--limit-type", "sideways"}, &bad, &bad_tess,
                                &bad_unknown).empty());
    CHECK(!quesel_ocr::parse_options({"--det"}, &bad, &bad_tess, &bad_unknown).empty());
    CHECK(!quesel_ocr::parse_options({"--no-such-flag"}, &bad, &bad_tess, &bad_unknown).empty());

    // Arabic/Sorani space corrector and crop/merge options.
    quesel_ocr::Options ar;
    quesel_ocr::TessOptions ar_tess;
    std::vector<std::string> ar_unknown;
    err = quesel_ocr::parse_options(
        {"--ar-space-fix", "1", "--ar-space-ins", "0.7", "--ar-space-del", "-0.4",
         "--ar-space-lex", "models/lex_ar_v1", "--ckb-space-lex", "models/lex_ckb_v1",
         "--ar-crop-pad-y", "0.2", "--ar-crop-pad-x", "0.06", "--ar-merge-boxes", "1",
         "--ar-merge-gap", "0.55"},
        &ar, &ar_tess, &ar_unknown);
    CHECK(err.empty());
    CHECK(ar.ar_space_fix);
    CHECK(ar.ar_space_ins == 0.7 && ar.ar_space_del == -0.4);
    CHECK(ar.ar_space_lex_dir == "models/lex_ar_v1");
    CHECK(ar.ckb_space_lex_dir == "models/lex_ckb_v1");
    CHECK(ar.ar_crop_pad_y == 0.2 && ar.ar_crop_pad_x == 0.06);
    CHECK(ar.ar_merge_boxes && ar.ar_merge_gap == 0.55);
    CHECK(ar_unknown.empty());

    // Kurdish page route lexicon rule.
    quesel_ocr::Options kr;
    quesel_ocr::TessOptions kr_tess;
    std::vector<std::string> kr_unknown;
    err = quesel_ocr::parse_options({"--rec-ckb", "ckb28_rec", "--ckb-route-lex", "lex_ckb_v1",
                                "--ckb-route-lex-margin", "1.5", "--ckb-route-lex-oov", "-16"},
                               &kr, &kr_tess, &kr_unknown);
    CHECK(err.empty());
    CHECK(kr.ckb_route_lex_dir == "lex_ckb_v1");
    CHECK(kr.ckb_route_lex_margin == 1.5 && kr.ckb_route_lex_oov == -16.0);
    quesel_ocr::Options kd;
    CHECK(kd.ckb_route_lex_dir.empty() && kd.ckb_route_lex_margin == 0.0 &&
          kd.ckb_route_lex_oov == -18.0);
    CHECK(!quesel_ocr::parse_options({"--ckb-route-lex-oov", "2"}, &kr, &kr_tess, &kr_unknown).empty());
}

void test_load_profile() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path path = dir / "quesel_ocr_test_options_profile.txt";
    {
        std::ofstream out(path);
        out << "# detector\n"
            << "--det v6_tiny_det_fg\n"
            << "--det-photo v6_small_det_fg   # photo detector\n"
            << "\n"
            << "# readers\n"
            << "--rec v6_tiny_rec_fg\n"
            << "--rec-latin v5_packs_ip/ocr-latin\n"
            << "--script-cls script_cls_v2\n"
            << "--cascade-rec v6_small_rec_fg\n"
            << "--tta-orient textline_ori_x025\n"
            << "--limit-side 736\n"
            << "--threads 2\n"
            << "--tess-height 48   # Tesseract crop height\n";
    }
    quesel_ocr::Options opts;
    quesel_ocr::TessOptions tess;
    std::string err = quesel_ocr::load_profile(path.string(), "models", &opts, &tess);
    CHECK(err.empty());
    CHECK(opts.det_dir == "models/v6_tiny_det_fg");
    CHECK(opts.det_photo_dir == "models/v6_small_det_fg");
    CHECK(opts.rec_dir == "models/v6_tiny_rec_fg");
    CHECK(opts.script_rec_dirs.at("latin") == "models/v5_packs_ip/ocr-latin");
    CHECK(opts.script_cls_dir == "models/script_cls_v2");
    CHECK(opts.cascade_rec_dir == "models/v6_small_rec_fg");
    CHECK(opts.tta_orient_dir == "models/textline_ori_x025");
    CHECK(opts.limit_side_len == 736);
    CHECK(opts.threads == 2);
    CHECK(tess.height == 48);

    // Absolute model paths are not prefixed with the model root.
    {
        std::ofstream out(path);
        out << "--det /opt/models/v6_tiny_det\n";
    }
    quesel_ocr::Options abs;
    quesel_ocr::TessOptions abs_tess;
    CHECK(quesel_ocr::load_profile(path.string(), "models", &abs, &abs_tess).empty());
    CHECK(abs.det_dir == "/opt/models/v6_tiny_det");

    // Unknown flags in a profile are an error.
    {
        std::ofstream out(path);
        out << "--det v6_tiny_det\n--bogus 1\n";
    }
    quesel_ocr::Options bad;
    quesel_ocr::TessOptions bad_tess;
    CHECK(!quesel_ocr::load_profile(path.string(), "models", &bad, &bad_tess).empty());

    // A missing profile is an error.
    quesel_ocr::Options missing;
    quesel_ocr::TessOptions missing_tess;
    CHECK(!quesel_ocr::load_profile(path.string() + ".does-not-exist", "models", &missing,
                               &missing_tess).empty());

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

std::filesystem::path find_repo_root() {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::current_path(ec);
    for (int i = 0; i < 8; ++i) {
        if (std::filesystem::is_directory(p / "models" / "v6_tiny_det", ec) &&
            std::filesystem::is_directory(p / "data" / "parity" / "images", ec))
            return p;
        if (!p.has_parent_path()) break;
        p = p.parent_path();
    }
    return {};
}

void test_run_pixels() {
    const std::filesystem::path root = find_repo_root();
    if (root.empty()) {
        std::printf("SKIP run_pixels: repository root with models/v6_tiny_det and "
                    "data/parity/images not found from %s\n",
                    std::filesystem::current_path().string().c_str());
        return;
    }
    std::vector<std::string> images;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(root / "data" / "parity" / "images",
                                                              ec)) {
        if (e.is_regular_file(ec)) images.push_back(e.path().string());
    }
    if (images.empty()) {
        std::printf("SKIP run_pixels: no images in data/parity/images\n");
        return;
    }
    std::sort(images.begin(), images.end());
    const std::string image = images.front();

    cv::Mat bgr = cv::imread(image, cv::IMREAD_COLOR);
    CHECK(!bgr.empty());
    if (bgr.empty()) return;

    quesel_ocr::Options opts;
    opts.det_dir = (root / "models" / "v6_tiny_det").string();
    opts.rec_dir = (root / "models" / "v6_tiny_rec").string();
    opts.threads = 4;
    opts.rec_workers = 4;
    quesel_ocr::Engine engine;
    std::string err = engine.init(opts);
    CHECK(err.empty());
    if (!err.empty()) {
        std::printf("init error: %s\n", err.c_str());
        return;
    }

    quesel_ocr::ImageResult ref;
    err = engine.run(bgr, &ref);
    CHECK(err.empty());

    cv::Mat rgba;
    cv::cvtColor(bgr, rgba, cv::COLOR_BGR2RGBA);
    quesel_ocr::ImageResult pix_rgba;
    err = engine.run_pixels(rgba.data, rgba.cols, rgba.rows,
                            static_cast<int>(rgba.step), quesel_ocr::PixelFormat::RGBA8888,
                            &pix_rgba);
    CHECK(err.empty());
    CHECK(same_result(ref, pix_rgba));

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    quesel_ocr::ImageResult pix_rgb;
    err = engine.run_pixels(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                            quesel_ocr::PixelFormat::RGB888, &pix_rgb);
    CHECK(err.empty());
    CHECK(same_result(ref, pix_rgb));

    quesel_ocr::ImageResult pix_bgr;
    err = engine.run_pixels(bgr.data, bgr.cols, bgr.rows, static_cast<int>(bgr.step),
                            quesel_ocr::PixelFormat::BGR888, &pix_bgr);
    CHECK(err.empty());
    CHECK(same_result(ref, pix_bgr));

    // Areas to skip: the first line goes, the rest is read as before.
    if (ref.lines.size() >= 2) {
        quesel_ocr::RunControl c;
        quesel_ocr::RunControl::Area a{1e9f, 1e9f, -1e9f, -1e9f};
        for (const auto& p : ref.lines[0].points) {
            a.x0 = std::min(a.x0, p.x - 2.f), a.y0 = std::min(a.y0, p.y - 2.f);
            a.x1 = std::max(a.x1, p.x + 2.f), a.y1 = std::max(a.y1, p.y + 2.f);
        }
        c.skip_areas.push_back(a);
        quesel_ocr::ImageResult part;
        err = engine.run_pixels(bgr.data, bgr.cols, bgr.rows, static_cast<int>(bgr.step), quesel_ocr::PixelFormat::BGR888, c, &part);
        CHECK(err.empty());
        CHECK(part.skipped_lines >= 1);
        CHECK(!part.lines.empty() && part.lines.size() < ref.lines.size());
        c.skip_areas = {{0.f, 0.f, static_cast<float>(bgr.cols), static_cast<float>(bgr.rows)}};
        err = engine.run(bgr, c, &part);
        CHECK(err.empty());
        CHECK(part.lines.empty());
    }
    // Cancel: at every point where the run asks, it ends with the error and an empty result, and the
    // next run is complete again.
    int asked = 0, stops = 0;
    {
        quesel_ocr::RunControl c;
        std::atomic<int> n{0};
        c.cancelled = [&] { ++n; return false; };
        quesel_ocr::ImageResult full;
        CHECK(engine.run(bgr, c, &full).empty());
        CHECK(same_result(ref, full));
        asked = n;
        CHECK(asked >= 3);
        for (int k = 1; k <= asked; k += std::max(1, asked / 6)) {
            n = 0;
            c.cancelled = [&, k] { return ++n >= k; };
            quesel_ocr::ImageResult part;
            stops += engine.run(bgr, c, &part) == quesel_ocr::Engine::kCancelled && part.lines.empty();
            quesel_ocr::ImageResult next;
            CHECK(engine.run(bgr, &next).empty());
            CHECK(same_result(ref, next));
        }
        CHECK(stops >= 3);
    }

    // The conversion time belongs to decode_ms.
    CHECK(pix_bgr.stages.decode_ms >= 0.0);
}

// A per-script reader directory that does not exist must not fail init or the
// image run: the line keeps the reading it would get without that mapping, the
// image lists the directory in missing_models, and the fallback result is
// identical to an engine that never had the mapping.
void test_missing_reader() {
    const std::filesystem::path root = find_repo_root();
    if (root.empty()) {
        std::printf("SKIP missing_reader: repository root not found\n");
        return;
    }
    std::vector<std::string> images;
    std::error_code ec;
    const std::filesystem::path imgdir = root / "data" / "dev" / "scene_arabic" / "images";
    for (const auto& e : std::filesystem::directory_iterator(imgdir, ec)) {
        if (e.is_regular_file(ec)) images.push_back(e.path().string());
    }
    std::sort(images.begin(), images.end());
    const std::filesystem::path profile = root / "engine" / "profiles" / "best.txt";
    if (images.empty() || !std::filesystem::is_regular_file(profile, ec) ||
        !std::filesystem::is_directory(root / "models" / "script_cls_v2", ec)) {
        std::printf("SKIP missing_reader: scene_arabic images, best profile or "
                    "script_cls_v2 not found\n");
        return;
    }
    cv::Mat bgr = cv::imread(images.front(), cv::IMREAD_COLOR);
    CHECK(!bgr.empty());
    if (bgr.empty()) return;

    quesel_ocr::Options opts;
    quesel_ocr::TessOptions tess;
    std::string err =
        quesel_ocr::load_profile(profile.string(), (root / "models").string(), &opts, &tess);
    CHECK(err.empty());
    if (!err.empty()) return;
    const std::string missing = (root / "models" / "miss31_no_such_reader").string();
    opts.script_rec_dirs["arabic"] = missing;
    opts.threads = 4;
    opts.rec_workers = 4;

    quesel_ocr::Engine engine;
    err = engine.init(opts);
    CHECK(err.empty());
    if (!err.empty()) {
        std::printf("missing_reader init error: %s\n", err.c_str());
        return;
    }
    quesel_ocr::ImageResult with_missing;
    err = engine.run(bgr, &with_missing);
    CHECK(err.empty());
    CHECK(std::find(with_missing.missing_models.begin(),
                    with_missing.missing_models.end(),
                    missing) != with_missing.missing_models.end());

    // Same image and options, but as if the script had no reader mapped.
    quesel_ocr::Options unmapped = opts;
    unmapped.script_rec_dirs.erase("arabic");
    quesel_ocr::Engine plain;
    err = plain.init(unmapped);
    CHECK(err.empty());
    if (err.empty()) {
        quesel_ocr::ImageResult without;
        err = plain.run(bgr, &without);
        CHECK(err.empty());
        CHECK(without.missing_models.empty());
        CHECK(same_result(with_missing, without));
    }
}

// probe_cpu_layout: tries the default layout first, writes a tried layout to the options and
// leaves the per-image options alone.
void test_probe_layout() {
    const std::filesystem::path root = find_repo_root();
    if (root.empty()) {
        std::printf("SKIP probe_layout: repository root not found\n");
        return;
    }
    std::vector<std::string> images;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(root / "data" / "parity" / "images",
                                                              ec)) {
        if (e.is_regular_file(ec)) images.push_back(e.path().string());
    }
    if (images.empty()) {
        std::printf("SKIP probe_layout: no images in data/parity/images\n");
        return;
    }
    std::sort(images.begin(), images.end());
    cv::Mat bgr = cv::imread(images.front(), cv::IMREAD_COLOR);
    quesel_ocr::Options opts;
    opts.det_dir = (root / "models" / "v6_tiny_det").string();
    opts.rec_dir = (root / "models" / "v6_tiny_rec").string();
    opts.min_conf = 0.8f;
    quesel_ocr::ProbeResult pr;
    CHECK(!quesel_ocr::probe_cpu_layout(&opts, cv::Mat(), 1, &pr).empty());  // empty page: error
    const std::string err = quesel_ocr::probe_cpu_layout(&opts, bgr, 1, &pr);
    CHECK(err.empty());
    if (!err.empty()) {
        std::printf("probe error: %s\n", err.c_str());
        return;
    }
    CHECK(!pr.layouts.empty() && pr.layouts.front().name == "default");
    bool found = false;
    for (const quesel_ocr::LayoutTiming& l : pr.layouts) {
        CHECK(l.median_ms > 0);
        if (l.name == pr.chosen) {
            found = true;
            CHECK(opts.threads == l.threads && opts.rec_workers == l.rec_workers &&
                  opts.big_cores == l.big_cores && opts.pin_workers == l.pin_workers);
        }
    }
    CHECK(found);
    CHECK(std::fabs(opts.min_conf - 0.8f) < 1e-6f);  // non-layout options unchanged
}

// A stopped run must leave nothing behind, the lines of a skipped area are not returned, and the
// thread that calls the engine keeps its processor cores.
void test_run_control() {
    const std::filesystem::path root = find_repo_root();
    const std::filesystem::path page = root / "engine" / "tests" / "routing" / "mixed.png";
    std::error_code ec;
    if (root.empty() || !std::filesystem::is_regular_file(page, ec) ||
        !std::filesystem::is_directory(root / "models" / "script_cls_v6", ec)) {
        std::printf("SKIP run_control: page or models not found\n");
        return;
    }
    const cv::Mat bgr = cv::imread(page.string(), cv::IMREAD_COLOR);
    quesel_ocr::Options opts;
    quesel_ocr::TessOptions tess;
    std::string err = quesel_ocr::load_profile((root / "engine" / "profiles" / "best.txt").string(),
                                          (root / "models").string(), &opts, &tess);
    CHECK(err.empty());
    opts.threads = 2;
    opts.rec_workers = 2;
    opts.big_cores = true;
#if defined(__linux__)
    cpu_set_t before, after;
    CHECK(sched_getaffinity(0, sizeof(before), &before) == 0);
    const auto same_cores = [&] {
        return sched_getaffinity(0, sizeof(after), &after) == 0 && CPU_EQUAL(&before, &after);
    };
#else
    const auto same_cores = [] { return true; };
#endif
    quesel_ocr::Engine engine;
    err = engine.init(opts);
    CHECK(err.empty());
    CHECK(same_cores());
    if (!err.empty()) return;
    const auto texts = [](const quesel_ocr::ImageResult& r) {
        std::vector<std::string> t;
        for (const quesel_ocr::TextLine& l : r.lines) t.push_back(l.text);
        return t;
    };
    CHECK(!engine.run(bgr, nullptr).empty());
    // Stopped at different points of the first runs, when no optional reader is loaded yet.
    int asked = 0;
    for (const int stop : {1, 3, 6, 10, 16, 25}) {
        std::atomic<int> n{0};
        quesel_ocr::RunControl c;
        c.cancelled = [&] { return ++n >= stop; };
        quesel_ocr::ImageResult r;
        err = engine.run(bgr, c, &r);
        CHECK(err == quesel_ocr::Engine::kCancelled || n < stop);
        CHECK(r.missing_models.empty());
        asked += err == quesel_ocr::Engine::kCancelled;
    }
    CHECK(asked >= 4);
    quesel_ocr::ImageResult full;
    CHECK(engine.run(bgr, &full).empty());
    CHECK(full.missing_models.empty());
    CHECK(same_cores());
    quesel_ocr::Engine fresh;
    quesel_ocr::ImageResult ref;
    CHECK(fresh.init(opts).empty());
    CHECK(fresh.run(bgr, &ref).empty());
    CHECK(texts(ref).size() >= 6);
    CHECK(texts(full) == texts(ref));
    // One line of the page skipped: it is gone, the others stay.
    const quesel_ocr::TextLine* line = nullptr;
    for (const quesel_ocr::TextLine& l : ref.lines)
        if (l.text == "Continue in English") line = &l;
    CHECK(line != nullptr);
    if (!line) return;
    quesel_ocr::RunControl c;
    c.skip_areas.push_back({line->points[0].x - 9, line->points[0].y - 9, line->points[2].x + 9, line->points[2].y + 9});
    quesel_ocr::ImageResult less;
    CHECK(fresh.run(bgr, c, &less).empty());
    std::vector<std::string> want = texts(ref);
    want.erase(std::remove(want.begin(), want.end(), line->text), want.end());
    CHECK(texts(less) == want);
}

}  // namespace

int main() {
    test_parse_options();
    test_load_profile();
    test_run_pixels();
    test_missing_reader();
    test_probe_layout();
    test_run_control();
    if (failures == 0) {
        std::printf("test_options: all checks passed\n");
        return 0;
    }
    std::printf("test_options: %d failure(s)\n", failures);
    return 1;
}
