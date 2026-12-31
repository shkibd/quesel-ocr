#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "jsonl.h"
#include "rec_lines.h"
#include "quesel_ocr/quesel_ocr.h"
#include "util.h"

namespace quesel_ocr {
// Defined in pipeline.cpp (crop dumping for classifier training sets).
void set_crop_dump_dir(const std::string& dir);
void set_crop_dump_image(const std::string& name);
}  // namespace quesel_ocr

namespace {

void usage(FILE* f) {
    std::fprintf(
        f,
        "usage: quesel_ocr_cli --det DIR --rec DIR --images DIR_OR_FILE --out OUT.jsonl\n"
        "                 [--profile FILE --model-root DIR] [--device-auto]\n"
        "                 [--det-photo DIR]\n"
        "                 [--limit-type min|max] [--limit-side N] [--threads N]\n"
        "                 [--probe-layout IMAGE [--probe-rounds N]]\n"
        "                 [--rec-workers N] [--fp16 0|1] [--vulkan-det 0|1]\n"
        "                 [--vulkan-rec 0|1] [--big-cores 0|1] [--omp-blocktime N]\n"
        "                 [--rec-omp-blocktime N]\n"
        "                 [--warmup W] [--repeats R] [--gap-ms MS]\n"
        "                 [--script-cls DIR] [--rec-<script> DIR ...]\n"
        "                 [--rec-ckb DIR] [--ckb-min-lines N] [--ascii-digits 0|1]\n"
        "                 [--rec-arabic-numbers DIR] [--rec-arabic-ext DIR] [--arabic-ext-below F] [--arabic-ext-margin F] [--arabic-ext-min F] [--arabic-ext-keep F]\n"
        "                 [--ckb-route-lex DIR] [--ckb-route-lex-margin F] [--ckb-route-lex-oov F]\n"
        "                 [--cls-top2-thresh F] [--cls-kana-thresh F] [--kana-cand-below F]\n"
        "                 [--top2-page-evidence 0|1]\n"
        "                 [--page-prior 0|1] [--page-prior-share F] [--page-prior-below F]\n"
        "                 [--cls-fastpath-thresh F] [--cls-fastpath-old F]\n"
        "                 [--cls-new-page-share F] [--cls-fastpath-share F] [--cls-kana-page-share F]\n"
        "                 [--script-cls-new DIR] [--cls-new-thresh F] [--cls-new-page-thresh F] [--chars]\n"
        "                 [--min-conf F] [--min-conf-short F] [--min-conf-routed F]\n"
        "                 [--route-keep-conf F] [--route-keep-conf-other F]\n"
        "                 [--preload-readers 0|1] [--pin-workers 0|1]\n"
        "                 [--perf-hint 0|1|2] [--perf-hint-target-ms MS] [--perf-hint-tick-ms MS]\n"
        "                 [--cascade-threads N] [--cascade-routed 0|1] [--cascade-revive-conf F]\n"
        "                 [--filter-symbols 0|1] [--reread-min-crop N] [--reread-skip-det F]\n"
        "                 [--det-policy fixed|adaptive] [--long-cap N] [--short-side N]\n"
        "                 [--small-max-long N] [--max-aspect F] [--photo-long-cap N]\n"
        "                 [--pixel-budget N] [--det-thresh F] [--det-box-thresh F]\n"
        "                 [--det-unclip-ratio F] [--det-unclip-x F] [--det-unclip-x-ar F] [--crop-margin F]\n"
        "                 [--det-valley-cut 0|1] [--det-valley-depth F] [--det-valley-prom F]\n"
        "                 [--det-valley-min-w F] [--det-valley-min-ar F] [--det-valley-angle F]\n"
        "                 [--det-valley-box-thresh F]\n"
        "                 [--split-gaps 0|1] [--split-min-frames N] [--split-punct-frames N]\n"
        "                 [--split-gap-cjk F] [--split-gap-latin F] [--split-gap-arabic F]\n"
        "                 [--split-gap-indic F] [--split-gap-thai F] [--split-space-mult F]\n"
        "                 [--split-punct-adv F] [--split-max-pitch F] [--split-wide-gap F]\n"
        "                 [--split-min-flat F]\n"
        "                 [--prune-edges 0|1] [--prune-min-flat F]\n"
        "                 [--rejoin-frags 0|1] [--rejoin-gap-cjk F] [--rejoin-gap-latin F]\n"
        "                 [--rejoin-gap-other F] [--rejoin-height-diff F] [--rejoin-ycenter F]\n"
        "                 [--rejoin-de-fg F] [--rejoin-de-bg F] [--rejoin-sw F] [--rejoin-space F]\n"
        "                 [--ar-space-fix 0|1] [--ar-space-ins F] [--ar-space-del F]\n"
        "                 [--ar-space-wps F] [--ar-space-wgap F] [--ar-space-wink F] [--ar-space-wgappx F]\n"
        "                 [--ar-space-lex DIR] [--ckb-space-lex DIR] [--ar-space-lex-margin F]\n"
        "                 [--ar-space-lex-vis F] [--ar-space-lex-uni F] [--ar-space-lex-bi F]\n"
        "                 [--ar-space-lex-oov F] [--ar-space-lex-oov-len F]\n"
        "                 [--ar-crop-pad-y F] [--ar-crop-pad-x F]\n"
        "                 [--ar-merge-boxes 0|1] [--ar-merge-angle F] [--ar-merge-overlap F]\n"
        "                 [--ar-merge-hmin F] [--ar-merge-hmax F] [--ar-merge-gap F]\n"
        "                 [--split-space-cap F] [--split-letter-med F] [--split-letter-mult F]\n"
        "                 [--det-curved 0|1] [--det-curved-ratio F]\n"
        "                 [--det-curved-dual 0|1] [--det-curved-rescue F] [--det-curved-bend F]\n"
        "                 [--det-digits N] [--cascade-span S] [--reading-order 0|1]\n"
        "                 [--word-table DIR] [--word-fix-weight F] [--word-fix-margin F]\n"
        "                 [--min-conf-words F] [--word-sure F]\n"
        "                 [--script-check F] [--script-check-weight F] [--line-route F] [--line-route-keep F]\n"
        "                 [--latin-check F] [--latin-check-accent F] [--latin-check-rec DIR]\n"
        "                 [--latin-check-lines N] [--revive-agree 0|1]\n"
        "                 [--revive-turned F]\n"
        "                 [--side-text F] [--side-rec DIR] [--side-mirror F] [--side-min-height F] [--side-lines N]\n"
        "                 [--min-conf-alphabet F] [--drop-icon-text 0|1] [--join-tilted F]\n"
        "                 [--det-backend ncnn|mnn] [--det-mnn FILE]\n"
        "                 [--mnn-forward cpu|opencl|vulkan] [--mnn-precision low|normal|high]\n"
        "                 [--mnn-cache FILE] [--mnn-tune none|fast|normal|wide] [--mnn-buckets 0|1]\n"
        "                 [--cascade-rec DIR] [--cascade-below F] [--cascade-pick max|always]\n"
        "                 [--cascade-gate mean|minp|margin|any|all] [--cascade-gate-below F]\n"
        "                 [--cascade-minp-below F] [--cascade-margin-below F]\n"
        "                 [--cascade-rec2 DIR] [--cascade2-margin F] [--cascade2-revive 0|1]\n"
        "                 [--int8-models LIST] [--int8-force 0|1]\n"
        "                 [--tta-below F] [--tta-variants LIST] [--tta-margin F]\n"
        "                 [--tta-gate mean|minp|margin] [--tta-gate-below F]\n"
        "                 [--tta-orient DIR] [--tta-orient-thresh F] [--tta-orient-all 0|1]\n"
        "                 [--line-debug 0|1]\n"
        "                 [--tess-height N] [--tess-border N] [--tess-polarity auto|dark|light] [--tess-psm 7|8|13]\n"
        "                 [--dump-crops DIR]\n");
}

bool has_image_ext(const std::string& name) {
    const size_t dot = name.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = name.substr(dot);
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp";
}

bool list_images(const std::string& path, std::vector<std::string>* files, std::string* err) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec)) {
        files->push_back(path);
        return true;
    }
    if (!std::filesystem::is_directory(path, ec)) {
        if (err) *err = "images path is neither a file nor a directory: " + path;
        return false;
    }
    std::filesystem::directory_iterator it(path, ec);
    const std::filesystem::directory_iterator end;
    while (!ec && it != end) {
        if (it->is_regular_file(ec)) {
            const std::string name = it->path().filename().string();
            if (has_image_ext(name)) files->push_back(it->path().string());
        }
        it.increment(ec);
    }
    if (ec) {
        if (err) *err = "cannot list " + path + ": " + ec.message();
        return false;
    }
    std::sort(files->begin(), files->end());
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    quesel_ocr::Options opts;
    quesel_ocr::TessOptions tess_opt;
    std::vector<std::string> args;
    std::string profile_path;
    std::string model_root;
    bool device_auto = false;
    // --profile/--model-root/--device-auto and --help are CLI-level: pull them out first so
    // the profile is applied before the command line (later flags win).
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--profile" || a == "--model-root") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                return 2;
            }
            if (a == "--profile") profile_path = argv[++i];
            else model_root = argv[++i];
        } else if (a == "--device-auto") {
            device_auto = true;
        } else if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        } else {
            args.push_back(a);
        }
    }

    std::string err;
    if (device_auto) {
        // Device defaults first: the profile and the command line override them.
        std::fprintf(stderr, "device-auto: %s\n", quesel_ocr::apply_device_defaults(&opts).c_str());
    }
    if (!profile_path.empty()) {
        err = quesel_ocr::load_profile(profile_path, model_root, &opts, &tess_opt);
        if (!err.empty()) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 2;
        }
    }
    std::vector<std::string> unknown;
    err = quesel_ocr::parse_options(args, &opts, &tess_opt, &unknown);
    if (!err.empty()) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }

    std::string images_path;
    std::string out_path;
    int warmup = 1;
    int repeats = 1;
    bool include_chars = false;
    std::string rec_list;
    double rec_pad_frac = 0.0;
    std::string dump_crops;
    std::string probe_image;
    int probe_rounds = 3;
    int gap_ms = 0;
    for (size_t i = 0; i < unknown.size(); ++i) {
        const std::string& a = unknown[i];
        if (a == "--images") {
            images_path = unknown[++i];
        } else if (a == "--out") {
            out_path = unknown[++i];
        } else if (a == "--warmup") {
            if (!quesel_ocr::parse_int(unknown[++i], &warmup)) {
                std::fprintf(stderr, "bad --warmup value\n");
                return 2;
            }
        } else if (a == "--repeats") {
            if (!quesel_ocr::parse_int(unknown[++i], &repeats)) {
                std::fprintf(stderr, "bad --repeats value\n");
                return 2;
            }
        } else if (a == "--chars") {
            include_chars = true;
        } else if (a == "--line-list") {
            rec_list = unknown[++i];
        } else if (a == "--dump-crops") {
            dump_crops = unknown[++i];
        } else if (a == "--line-pad-frac") {
            rec_pad_frac = std::atof(unknown[++i].c_str());
        } else if (a == "--gap-ms") {
            if (!quesel_ocr::parse_int(unknown[++i], &gap_ms)) {
                std::fprintf(stderr, "bad --gap-ms value\n");
                return 2;
            }
        } else if (a == "--probe-layout") {
            probe_image = unknown[++i];
        } else if (a == "--probe-rounds") {
            if (!quesel_ocr::parse_int(unknown[++i], &probe_rounds)) {
                std::fprintf(stderr, "bad --probe-rounds value\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(stderr);
            return 2;
        }
    }

    if (opts.det_dir.empty() || opts.rec_dir.empty() || out_path.empty() ||
        (images_path.empty() && rec_list.empty())) {
        std::fprintf(stderr, "--det, --rec, --out and (--images or --line-list) are required\n");
        usage(stderr);
        return 2;
    }
    if (warmup < 0) warmup = 0;
    if (repeats < 1) repeats = 1;

    std::vector<std::string> files;
    if (rec_list.empty()) {
        if (!list_images(images_path, &files, &err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        if (files.empty()) {
            std::fprintf(stderr, "error: no images in %s\n", images_path.c_str());
            return 1;
        }
    }

    if (!probe_image.empty()) {
        // First-launch layout probe (probe_cpu_layout): replaces the thread layout.
        cv::Mat page = cv::imread(probe_image, cv::IMREAD_COLOR);
        quesel_ocr::ProbeResult pr;
        const auto t0 = std::chrono::steady_clock::now();
        err = quesel_ocr::probe_cpu_layout(&opts, page, probe_rounds, &pr);
        const double probe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!err.empty()) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        for (const quesel_ocr::LayoutTiming& l : pr.layouts)
            std::fprintf(stderr, "probe: %-14s threads=%d rec_workers=%d big_cores=%d pin=%d median=%.1f ms\n",
                         l.name.c_str(), l.threads, l.rec_workers, l.big_cores ? 1 : 0,
                         l.pin_workers ? 1 : 0, l.median_ms);
        std::fprintf(stderr, "probe: chose %s (%.1f s)\n", pr.chosen.c_str(), probe_s);
    }

    std::fprintf(stderr,
                 "quesel_ocr: det=%s rec=%s images=%zu threads=%d rec_workers=%d fp16=%d "
                 "vulkan_det=%d vulkan_rec=%d big_cores=%d warmup=%d repeats=%d\n",
                 opts.det_dir.c_str(), opts.rec_dir.c_str(), files.size(), opts.threads,
                 opts.rec_workers, opts.fp16 ? 1 : 0, opts.vulkan_det ? 1 : 0,
                 opts.vulkan_rec ? 1 : 0, opts.big_cores ? 1 : 0, warmup, repeats);
    if (!opts.script_cls_dir.empty()) {
        std::fprintf(stderr,
                     "quesel_ocr: script_cls=%s readers=%zu top2_thresh=%.2f kana_thresh=%.2f "
                     "fastpath_thresh=%.2f\n",
                     opts.script_cls_dir.c_str(), opts.script_rec_dirs.size(),
                     static_cast<double>(opts.cls_top2_thresh),
                     static_cast<double>(opts.cls_kana_page_thresh),
                     static_cast<double>(opts.cls_fastpath_thresh));
        for (const auto& kv : opts.script_rec_dirs) {
            std::fprintf(stderr, "  rec-%s=%s\n", kv.first.c_str(), kv.second.c_str());
        }
    }

    if (!opts.rec_ckb_dir.empty()) {
        std::fprintf(stderr, "quesel_ocr: rec-ckb=%s min-lines=%d route-lex=%s margin=%g oov=%g\n",
                     opts.rec_ckb_dir.c_str(), opts.ckb_min_lines,
                     opts.ckb_route_lex_dir.empty() ? "-" : opts.ckb_route_lex_dir.c_str(),
                     opts.ckb_route_lex_margin, opts.ckb_route_lex_oov);
    }
    if (!opts.cascade_rec_dir.empty() || !opts.cascade_rec2_dir.empty()) {
        if (opts.cascade_gate == "any" || opts.cascade_gate == "all") {
            std::fprintf(stderr,
                         "quesel_ocr: cascade=%s below=%.2f minp_below=%.2f margin_below=%.2f "
                         "pick=%s gate=%s\n",
                         opts.cascade_rec_dir.c_str(), opts.cascade_below,
                         opts.cascade_minp_below, opts.cascade_margin_below,
                         opts.cascade_always ? "always" : "max",
                         opts.cascade_gate.c_str());
        } else {
            std::fprintf(stderr, "quesel_ocr: cascade=%s below=%.2f pick=%s gate=%s\n",
                         opts.cascade_rec_dir.c_str(), opts.cascade_threshold(),
                         opts.cascade_always ? "always" : "max",
                         opts.cascade_gate.c_str());
        }
        if (!opts.cascade_rec2_dir.empty()) {
            std::fprintf(stderr, "quesel_ocr: cascade2=%s margin=%.2f revive=%d\n",
                         opts.cascade_rec2_dir.c_str(),
                         static_cast<double>(opts.cascade2_margin),
                         opts.cascade2_revive ? 1 : 0);
        }
    }
    if (opts.tta_threshold() > 0.0 && !opts.tta_variants.empty()) {
        std::fprintf(stderr, "quesel_ocr: tta below=%.2f variants=%zu gate=%s\n",
                     opts.tta_threshold(), opts.tta_variants.size(),
                     opts.tta_gate.c_str());
    }
    if (!opts.tta_orient_dir.empty()) {
        std::fprintf(stderr, "quesel_ocr: tta-orient=%s thresh=%.2f all=%d\n",
                     opts.tta_orient_dir.c_str(), opts.tta_orient_thresh,
                     opts.tta_orient_all ? 1 : 0);
    }

    quesel_ocr::Engine engine;
    err = engine.init(opts);
    if (!err.empty()) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    if (!dump_crops.empty()) {
        quesel_ocr::set_crop_dump_dir(dump_crops);
        std::fprintf(stderr, "quesel_ocr: dumping line crops to %s\n", dump_crops.c_str());
    }

    const std::filesystem::path out_fs(out_path);
    std::error_code ec;
    if (out_fs.has_parent_path()) {
        std::filesystem::create_directories(out_fs.parent_path(), ec);
        if (ec) {
            std::fprintf(stderr, "error: cannot create %s: %s\n",
                         out_fs.parent_path().string().c_str(), ec.message().c_str());
            return 1;
        }
    }
    if (!rec_list.empty()) {
        return quesel_ocr::run_rec_lines(rec_list, out_path, opts, rec_pad_frac);
    }

    std::ofstream out(out_path);
    if (!out) {
        std::fprintf(stderr, "error: cannot write %s\n", out_path.c_str());
        return 1;
    }

    const auto wall_start = quesel_ocr::Clock::now();
    size_t written = 0;
    for (size_t n = 0; n < files.size(); ++n) {
        const std::string& path = files[n];
        if (std::getenv("QUESEL_OCR_DEBUG_SIDE") || std::getenv("QUESEL_OCR_DEBUG_READERS")) std::fprintf(stderr, "picture %s\n", path.c_str());
        const auto td0 = quesel_ocr::Clock::now();
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        const auto td1 = quesel_ocr::Clock::now();
        const double decode_ms = quesel_ocr::elapsed_ms(td0, td1);
        if (img.empty()) {
            std::fprintf(stderr, "WARN cannot read %s\n", path.c_str());
            continue;
        }

        const std::string dump_name = std::filesystem::path(path).filename().string();
        if (!dump_crops.empty()) quesel_ocr::set_crop_dump_image("");
        quesel_ocr::ImageResult warm;
        for (int w = 0; w < warmup && n == 0; ++w) {
            err = engine.run(img, &warm);
            if (!err.empty()) {
                std::fprintf(stderr, "error: %s: %s\n", path.c_str(), err.c_str());
                return 1;
            }
        }

        // --gap-ms: idle time before each timed image, so the CPU clocks drop as they do between
        // two user requests in an app (cold-burst latency).
        if (gap_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        std::vector<double> latencies;
        std::vector<quesel_ocr::StageTimes> stage_runs;
        quesel_ocr::ImageResult result;
        for (int r = 0; r < repeats; ++r) {
            if (!dump_crops.empty())
                quesel_ocr::set_crop_dump_image(r == 0 ? dump_name : "");
            err = engine.run(img, &result);
            if (!err.empty()) {
                std::fprintf(stderr, "error: %s: %s\n", path.c_str(), err.c_str());
                return 1;
            }
            result.stages.decode_ms = decode_ms;
            latencies.push_back(result.stages.total_ms);
            stage_runs.push_back(result.stages);
        }

        quesel_ocr::StageTimes stages;
        stages.decode_ms = decode_ms;
        auto median_of = [&](double quesel_ocr::StageTimes::*field) {
            std::vector<double> values;
            values.reserve(stage_runs.size());
            for (const auto& s : stage_runs) values.push_back(s.*field);
            return quesel_ocr::median(values);
        };
        stages.det_pre_ms = median_of(&quesel_ocr::StageTimes::det_pre_ms);
        stages.det_infer_ms = median_of(&quesel_ocr::StageTimes::det_infer_ms);
        stages.det_post_ms = median_of(&quesel_ocr::StageTimes::det_post_ms);
        stages.crop_ms = median_of(&quesel_ocr::StageTimes::crop_ms);
        stages.cls_ms = median_of(&quesel_ocr::StageTimes::cls_ms);
        stages.load_ms = median_of(&quesel_ocr::StageTimes::load_ms);
        stages.rec_ms = median_of(&quesel_ocr::StageTimes::rec_ms);
        stages.total_ms = median_of(&quesel_ocr::StageTimes::total_ms);

        const std::string name = std::filesystem::path(path).filename().string();
        out << quesel_ocr::record_json(name, result.width, result.height, latencies, stages,
                                  result.lines, include_chars,
                                  (opts.cascade_rec_dir.empty() &&
                                   opts.cascade_rec2_dir.empty())
                                      ? -1
                                      : result.cascade_lines,
                                  (opts.tta_threshold() > 0.0 &&
                                   !opts.tta_variants.empty())
                                      ? result.tta_lines : -1,
                                  std::getenv("QUESEL_OCR_DEBUG_READER") != nullptr,
                                  opts.line_debug, result.missing_models)
            << '\n';
        out.flush();
        if (!out) {
            std::fprintf(stderr, "error: write failed for %s\n", out_path.c_str());
            return 1;
        }
        ++written;

        const double med = quesel_ocr::median(latencies);
        std::fprintf(stderr, "[%zu/%zu] %s %dx%d lines=%zu median=%.1fms",
                     n + 1, files.size(), name.c_str(), result.width, result.height,
                     result.lines.size(), med);
        if (std::getenv("QUESEL_OCR_DEBUG_CURVED")) {
            std::fprintf(stderr, " boxes=%d curved_boxes=%d curved_crops=%d curved_lines=%d",
                         result.det_boxes, result.det_curved, result.curved_crops,
                         result.curved_lines);
        }
        std::fprintf(stderr, "\n");
        if (std::getenv("QUESEL_OCR_DEBUG_REREAD")) {
            std::fprintf(stderr,
                         "reread image=%s cascade=%d cascade_skipped=%d tta=%d tta_skipped=%d\n",
                         name.c_str(), result.cascade_lines, result.cascade_skipped,
                         result.tta_lines, result.tta_skipped);
        }
        if (std::getenv("QUESEL_OCR_DEBUG_CKB")) {
            std::fprintf(stderr,
                         "ckb page=%s arabic_lines=%d sorani_lines=%d lex_words=%d lex_llr=%.2f "
                         "trigger=%d\n",
                         name.c_str(), result.ckb_arabic_lines, result.ckb_sorani_lines,
                         result.ckb_lex_words, result.ckb_lex_llr, result.ckb_triggered);
        }
    }
    const double wall_ms = quesel_ocr::elapsed_ms(wall_start, quesel_ocr::Clock::now());
    std::fprintf(stderr, "wrote %zu records to %s in %.1fs (%.2fs/image)\n", written,
                 out_path.c_str(), wall_ms / 1000.0, wall_ms / 1000.0 / std::max<size_t>(1, written));
    return 0;
}
