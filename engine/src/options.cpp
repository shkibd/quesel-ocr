// Engine option parsing shared by quesel_ocr_cli and the library API.
//
// quesel_ocr_cli used to parse every engine flag itself.  Apps that embed the engine
// (the Android app) must be able to apply the same flags without the CLI and
// load them from a profile file, so the parser lives here:
//   parse_options - flags from a command line / argument vector;
//   load_profile  - flags from a profile text file.
// Flags that only concern the CLI (input images, output file, warmup, repeats,
// crop dumping, rec list, --chars, --line-pad-frac, --help) are not applied:
// parse_options returns them through *unknown (flag, then its value when it
// takes one) so the CLI can handle them.  In a profile they are an error.

#include "quesel_ocr/quesel_ocr.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "cpu_layout.h"
#include "recognizer.h"
#include "util.h"

namespace quesel_ocr {
namespace {

// CLI-only flags: not applied to Options/TessOptions.  true = takes one value.
struct CliFlag {
    const char* name;
    bool takes_value;
};

const CliFlag kCliFlags[] = {
    {"--images", true},      {"--out", true},         {"--warmup", true},
    {"--repeats", true},     {"--chars", false},      {"--line-list", true},
    {"--dump-crops", true},  {"--line-pad-frac", true}, {"--profile", true},
    {"--probe-layout", true}, {"--probe-rounds", true}, {"--gap-ms", true},
    {"--model-root", true},  {"--device-auto", false}, {"-h", false},           {"--help", false},
};

const CliFlag* find_cli_flag(const std::string& a) {
    for (const CliFlag& f : kCliFlags) {
        if (a == f.name) return &f;
    }
    return nullptr;
}

bool is_relative_path(const std::string& value) {
    return !std::filesystem::path(value).is_absolute();
}

std::string resolve_model_path(const std::string& root, const std::string& value) {
    if (value.empty() || root.empty() || !is_relative_path(value)) return value;
    return (std::filesystem::path(root) / value).string();
}

// Parses one argument vector.  model_root empty = no profile path resolution.
std::string parse_args(const std::vector<std::string>& args, const std::string& model_root,
                       Options* opts, TessOptions* tess, std::vector<std::string>* unknown) {
    // Android builds the engine with -fno-exceptions, so errors are collected
    // in err and the loop stops at the end of the iteration that set it.
    std::string err;
    {
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string a = args[i];
            auto value = [&](const char* flag) -> std::string {
                if (i + 1 >= args.size()) {
                    if (err.empty()) err = std::string("missing value for ") + flag;
                    return std::string();
                }
                return args[++i];
            };
            auto bad = [&](const std::string& flag) {
                if (err.empty()) err = "bad " + flag + " value";
            };
            auto dbl = [&](const char* flag) -> double {
                const std::string v = value(flag);
                char* end = nullptr;
                const double d = std::strtod(v.c_str(), &end);
                if (!end || end == v.c_str() || *end != '\0' || !std::isfinite(d)) {
                    bad(flag);
                    return 0.0;
                }
                return d;
            };
            auto int_arg = [&](const std::string& v, const std::string& flag) -> int {
                int out = 0;
                if (!parse_int(v, &out)) bad(flag);
                return out;
            };

            // Values of model-directory/file flags read from a profile are
            // relative to the model root; command-line parsing passes an empty
            // root and leaves them alone.
            auto mpath = [&](const std::string& v) -> std::string {
                return model_root.empty() ? v : resolve_model_path(model_root, v);
            };

            const CliFlag* cli = find_cli_flag(a);
            if (cli) {
                if (!unknown) {
                    err = "unknown flag in profile: " + a;
                    break;
                }
                unknown->push_back(a);
                if (cli->takes_value) unknown->push_back(value(a.c_str()));
                continue;
            }

            if (a == "--det") {
                opts->det_dir = mpath(value("--det"));
            } else if (a == "--det-photo") {
                opts->det_photo_dir = mpath(value("--det-photo"));
            } else if (a == "--det-backend") {
                const std::string v = value("--det-backend");
                if (v != "ncnn" && v != "mnn")
                    err = "--det-backend must be ncnn or mnn";
                opts->det_backend = v;
            } else if (a == "--det-mnn") {
                opts->det_mnn = mpath(value("--det-mnn"));
            } else if (a == "--mnn-forward") {
                const std::string v = value("--mnn-forward");
                if (v != "cpu" && v != "opencl" && v != "vulkan")
                    err = "--mnn-forward must be cpu, opencl or vulkan";
                opts->mnn_forward = v;
            } else if (a == "--mnn-precision") {
                const std::string v = value("--mnn-precision");
                if (v != "low" && v != "normal" && v != "high")
                    err = "--mnn-precision must be low, normal or high";
                opts->mnn_precision = v;
            } else if (a == "--mnn-cache") {
                opts->mnn_cache = value("--mnn-cache");
            } else if (a == "--mnn-tune") {
                const std::string v = value("--mnn-tune");
                if (v != "none" && v != "fast" && v != "normal" && v != "wide")
                    err = "--mnn-tune must be none, fast, normal or wide";
                opts->mnn_tune = v;
            } else if (a == "--mnn-buckets") {
                opts->mnn_buckets = int_arg(value("--mnn-buckets"), a) != 0;
            } else if (a == "--rec") {
                opts->rec_dir = mpath(value("--rec"));
            } else if (a == "--limit-type") {
                opts->limit_type = value("--limit-type");
            } else if (a == "--limit-side") {
                opts->limit_side_len = int_arg(value("--limit-side"), a);
            } else if (a == "--threads") {
                opts->threads = int_arg(value("--threads"), a);
            } else if (a == "--rec-workers") {
                opts->rec_workers = int_arg(value("--rec-workers"), a);
            } else if (a == "--omp-blocktime") {
                const int v = int_arg(value("--omp-blocktime"), a);
                if (v < -1) bad(a);
                opts->omp_blocktime = v;
            } else if (a == "--rec-omp-blocktime") {
                const int v = int_arg(value("--rec-omp-blocktime"), a);
                if (v < -1) bad(a);
                opts->rec_omp_blocktime = v;
            } else if (a == "--cls-pool") {
                int_arg(value("--cls-pool"), a);  // older option files; no effect since the batch scheduler was removed
            } else if (a == "--sched") {
                const std::string v = value("--sched");
                if (v != "new" && v != "chain" && v != "default") err = "--sched: only \"new\" is left";
            } else if (a == "--fp16") {
                opts->fp16 = int_arg(value("--fp16"), a) != 0;
            } else if (a == "--vulkan-det") {
                opts->vulkan_det = int_arg(value("--vulkan-det"), a) != 0;
            } else if (a == "--vulkan-rec") {
                opts->vulkan_rec = int_arg(value("--vulkan-rec"), a) != 0;
            } else if (a == "--big-cores") {
                opts->big_cores = int_arg(value("--big-cores"), a) != 0;
            } else if (a == "--min-conf") {
                opts->min_conf = dbl("--min-conf");
            } else if (a == "--min-conf-short") {
                opts->min_conf_short = dbl("--min-conf-short");
            } else if (a == "--min-conf-routed") {
                opts->min_conf_routed = dbl("--min-conf-routed");
            } else if (a == "--drop-icon-text") {
                opts->icon_text = int_arg(value("--drop-icon-text"), a) != 0;
            } else if (a == "--min-conf-alphabet") {
                opts->min_conf_alphabet = dbl("--min-conf-alphabet");
            } else if (a == "--join-tilted") {
                opts->join_tilted = dbl("--join-tilted");
            } else if (a == "--filter-symbols") {
                opts->filter_symbols = int_arg(value("--filter-symbols"), a) != 0;
            } else if (a == "--route-by-text") {
                opts->route_by_text = int_arg(value("--route-by-text"), a) != 0;
            } else if (a == "--arabic-variant-norm") {
                opts->arabic_variant_norm = int_arg(value("--arabic-variant-norm"), a) != 0;
            } else if (a == "--ar-space-fix") {
                opts->ar_space_fix = int_arg(value("--ar-space-fix"), a) != 0;
            } else if (a == "--ar-space-ins") {
                opts->ar_space_ins = dbl("--ar-space-ins");
            } else if (a == "--ar-space-del") {
                opts->ar_space_del = dbl("--ar-space-del");
            } else if (a == "--ar-space-wps") {
                opts->ar_space_w_ps = dbl("--ar-space-wps");
            } else if (a == "--ar-space-wgap") {
                opts->ar_space_w_gap = dbl("--ar-space-wgap");
            } else if (a == "--ar-space-wink") {
                opts->ar_space_w_ink = dbl("--ar-space-wink");
            } else if (a == "--ar-space-wgappx") {
                opts->ar_space_w_gappx = dbl("--ar-space-wgappx");
            } else if (a == "--ar-space-lex") {
                opts->ar_space_lex_dir = mpath(value("--ar-space-lex"));
            } else if (a == "--ckb-space-lex") {
                opts->ckb_space_lex_dir = mpath(value("--ckb-space-lex"));
            } else if (a == "--ar-space-lex-margin") {
                opts->ar_space_lex_margin = dbl("--ar-space-lex-margin");
            } else if (a == "--ar-space-lex-vis") {
                opts->ar_space_lex_vis = dbl("--ar-space-lex-vis");
            } else if (a == "--ar-space-lex-uni") {
                opts->ar_space_lex_uni = dbl("--ar-space-lex-uni");
            } else if (a == "--ar-space-lex-bi") {
                opts->ar_space_lex_bi = dbl("--ar-space-lex-bi");
            } else if (a == "--ar-space-lex-oov") {
                opts->ar_space_lex_oov = dbl("--ar-space-lex-oov");
            } else if (a == "--ar-space-lex-oov-len") {
                opts->ar_space_lex_oov_len = dbl("--ar-space-lex-oov-len");
            } else if (a == "--ar-crop-pad-y") {
                opts->ar_crop_pad_y = dbl("--ar-crop-pad-y");
            } else if (a == "--ar-crop-pad-x") {
                opts->ar_crop_pad_x = dbl("--ar-crop-pad-x");
            } else if (a == "--ar-merge-boxes") {
                opts->ar_merge_boxes = int_arg(value("--ar-merge-boxes"), a) != 0;
            } else if (a == "--ar-merge-angle") {
                opts->ar_merge_angle = dbl("--ar-merge-angle");
            } else if (a == "--ar-merge-overlap") {
                opts->ar_merge_overlap = dbl("--ar-merge-overlap");
            } else if (a == "--ar-merge-hmin") {
                opts->ar_merge_hmin = dbl("--ar-merge-hmin");
            } else if (a == "--ar-merge-hmax") {
                opts->ar_merge_hmax = dbl("--ar-merge-hmax");
            } else if (a == "--ar-merge-gap") {
                opts->ar_merge_gap = dbl("--ar-merge-gap");
            } else if (a == "--det-policy") {
                const std::string v = value("--det-policy");
                if (v == "fixed") {
                    opts->det_adaptive = false;
                } else if (v == "adaptive") {
                    opts->det_adaptive = true;
                } else {
                    err = "--det-policy must be fixed or adaptive";
                }
            } else if (a == "--long-cap") {
                opts->det_long_cap = int_arg(value("--long-cap"), a);
            } else if (a == "--short-side") {
                opts->det_short_side = int_arg(value("--short-side"), a);
            } else if (a == "--small-max-long") {
                opts->det_small_max_long = int_arg(value("--small-max-long"), a);
            } else if (a == "--max-aspect") {
                opts->det_max_aspect = dbl("--max-aspect");
            } else if (a == "--small-max-aspect") {
                opts->det_small_max_aspect = dbl("--small-max-aspect");
            } else if (a == "--det-collapse-bands") {
                opts->det_collapse_bands = int_arg(value("--det-collapse-bands"), a);
                if (opts->det_collapse_bands < 0) bad(a);
            } else if (a == "--det-collapse-keep") {
                opts->det_collapse_keep = int_arg(value("--det-collapse-keep"), a);
                if (opts->det_collapse_keep < 2) bad(a);
            } else if (a == "--screen-blocks") {
                opts->det_screen_blocks = int_arg(value("--screen-blocks"), a);
                if (opts->det_screen_blocks < 0) bad(a);
            } else if (a == "--screen-block-max-ratio") {
                opts->det_block_max_ratio = dbl("--screen-block-max-ratio");
                if (opts->det_block_max_ratio <= 0.0) bad(a);
            } else if (a == "--screen-block-gain") {
                opts->det_block_gain = dbl("--screen-block-gain");
            } else if (a == "--photo-first-scale") {
                opts->det_photo_first = dbl("--photo-first-scale");
                if (opts->det_photo_first < 0.0 || opts->det_photo_first > 1.0) bad(a);
            } else if (a == "--photo-max-flat") {
                opts->det_photo_max_flat = dbl("--photo-max-flat");
                if (opts->det_photo_max_flat < 0.0 || opts->det_photo_max_flat > 1.0) bad(a);
            } else if (a == "--photo-small-px") {
                opts->det_photo_small_px = dbl("--photo-small-px");
            } else if (a == "--cls-window") {
                opts->cls_window_aspect = dbl("--cls-window");
            } else if (a == "--screen-ink") {
                opts->det_screen_ink = int_arg(value("--screen-ink"), a);
                if (opts->det_screen_ink < 0) bad(a);
            } else if (a == "--screen-ink-ratio") {
                opts->det_ink_ratio = dbl("--screen-ink-ratio");
                if (opts->det_ink_ratio <= 0.0) bad(a);
            } else if (a == "--screen-ink-prob") {
                opts->det_ink_prob = dbl("--screen-ink-prob");
            } else if (a == "--screen-block-photo") {
                opts->det_block_photo = int_arg(value("--screen-block-photo"), a) != 0;
            } else if (a == "--det-collapse-tol") {
                opts->det_collapse_tol = int_arg(value("--det-collapse-tol"), a);
                if (opts->det_collapse_tol < 0 || opts->det_collapse_tol > 255) bad(a);
            } else if (a == "--screen-min-bands") {
                opts->det_screen_min_needs_bands = int_arg(value("--screen-min-bands"), a) != 0;
            } else if (a == "--screen-landscape") {
                opts->det_screen_landscape = int_arg(value("--screen-landscape"), a) != 0;
            } else if (a == "--screen-min-aspect") {
                opts->det_screen_min_aspect = dbl("--screen-min-aspect");
            } else if (a == "--screen-min-short") {
                opts->det_screen_min_short = int_arg(value("--screen-min-short"), a);
            } else if (a == "--photo-long-cap") {
                opts->det_photo_long_cap = int_arg(value("--photo-long-cap"), a);
            } else if (a == "--pixel-budget") {
                const std::string v = value("--pixel-budget");
                char* end = nullptr;
                const long long b = std::strtoll(v.c_str(), &end, 10);
                if (!end || *end != '\0') bad(a);
                opts->det_pixel_budget = b;
            } else if (a == "--crop-margin") {
                opts->crop_margin = dbl("--crop-margin");
            } else if (a == "--det-thresh") {
                opts->det_thresh = dbl("--det-thresh");
            } else if (a == "--det-box-thresh") {
                opts->det_box_thresh = dbl("--det-box-thresh");
            } else if (a == "--det-unclip-ratio") {
                opts->det_unclip_ratio = dbl("--det-unclip-ratio");
            } else if (a == "--det-unclip-x") {
                const double d = dbl("--det-unclip-x");
                if (d < 0.0) bad(a);
                opts->det_unclip_x = d;
            } else if (a == "--det-unclip-x-ar") {
                const double d = dbl("--det-unclip-x-ar");
                if (d <= 1.5) bad(a);
                opts->det_unclip_x_ar = d;
            } else if (a == "--det-valley-cut") {
                opts->det_valley_cut = int_arg(value("--det-valley-cut"), a) != 0;
            } else if (a == "--det-valley-depth") {
                const double d = dbl("--det-valley-depth");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->det_valley_depth = d;
            } else if (a == "--det-valley-prom") {
                const double d = dbl("--det-valley-prom");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->det_valley_prom = d;
            } else if (a == "--det-valley-min-w") {
                const double d = dbl("--det-valley-min-w");
                if (d < 0.0) bad(a);
                opts->det_valley_min_w = d;
            } else if (a == "--det-valley-min-ar") {
                const double d = dbl("--det-valley-min-ar");
                if (d < 0.0) bad(a);
                opts->det_valley_min_ar = d;
            } else if (a == "--det-valley-angle") {
                const double d = dbl("--det-valley-angle");
                if (d < 0.0 || d > 90.0) bad(a);
                opts->det_valley_max_angle = d;
            } else if (a == "--det-valley-box-thresh") {
                const double d = dbl("--det-valley-box-thresh");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->det_valley_box_thresh = d;
            } else if (a == "--prune-min-flat") {
                const double d = dbl("--prune-min-flat");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->prune_min_flat = d;
            } else if (a == "--split-min-flat") {
                const double d = dbl("--split-min-flat");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->split_min_flat = d;
            } else if (a == "--split-max-pitch" || a == "--split-wide-gap") {
                const double d = dbl(a.c_str());
                if (d < 0.0) bad(a);
                if (a == "--split-max-pitch") opts->split_max_pitch = d;
                else opts->split_wide_gap = d;
            } else if (a == "--rejoin-frags") {
                opts->rejoin_frags = int_arg(value("--rejoin-frags"), a) != 0;
            } else if (a == "--rejoin-gap-cjk" || a == "--rejoin-gap-latin" ||
                       a == "--rejoin-gap-other" || a == "--rejoin-height-diff" ||
                       a == "--rejoin-ycenter" || a == "--rejoin-de-fg" ||
                       a == "--rejoin-de-bg" || a == "--rejoin-sw" ||
                       a == "--rejoin-space") {
                const double d = dbl(a.c_str());
                if (d < 0.0) bad(a);
                if (a == "--rejoin-gap-cjk") opts->rejoin_gap_cjk = d;
                else if (a == "--rejoin-gap-latin") opts->rejoin_gap_latin = d;
                else if (a == "--rejoin-gap-other") opts->rejoin_gap_other = d;
                else if (a == "--rejoin-height-diff") opts->rejoin_height_diff = d;
                else if (a == "--rejoin-ycenter") opts->rejoin_ycenter = d;
                else if (a == "--rejoin-de-fg") opts->rejoin_de_fg = d;
                else if (a == "--rejoin-de-bg") opts->rejoin_de_bg = d;
                else if (a == "--rejoin-sw") opts->rejoin_sw = d;
                else opts->rejoin_space_frac = d;
            } else if (a == "--prune-edges") {
                opts->prune_edges = int_arg(value("--prune-edges"), a) != 0;
            } else if (a == "--split-gaps") {
                opts->split_gaps = int_arg(value("--split-gaps"), a) != 0;
            } else if (a == "--split-min-frames") {
                const int v = int_arg(value("--split-min-frames"), a);
                if (v < 1) bad(a);
                opts->split_min_frames = v;
            } else if (a == "--split-punct-frames") {
                const int v = int_arg(value("--split-punct-frames"), a);
                if (v < 1) bad(a);
                opts->split_punct_frames = v;
            } else if (a == "--split-gap-cjk" || a == "--split-gap-latin" ||
                       a == "--split-gap-arabic" || a == "--split-gap-indic" ||
                       a == "--split-gap-thai" || a == "--split-space-mult" ||
                       a == "--split-space-cap" || a == "--split-letter-med" ||
                       a == "--split-letter-mult" || a == "--split-punct-adv") {
                const double d = dbl(a.c_str());
                if (d < 0.0) bad(a);
                if (a == "--split-gap-cjk") opts->split_gap_cjk = d;
                else if (a == "--split-gap-latin") opts->split_gap_latin = d;
                else if (a == "--split-gap-arabic") opts->split_gap_arabic = d;
                else if (a == "--split-gap-indic") opts->split_gap_indic = d;
                else if (a == "--split-gap-thai") opts->split_gap_thai = d;
                else if (a == "--split-space-mult") opts->split_space_mult = d;
                else if (a == "--split-space-cap") opts->split_space_cap = d;
                else if (a == "--split-letter-med") opts->split_letter_med = d;
                else if (a == "--split-letter-mult") opts->split_letter_mult = d;
                else opts->split_punct_adv = d;
            } else if (a == "--det-curved") {
                opts->det_curved = int_arg(value("--det-curved"), a) != 0;
            } else if (a == "--det-curved-ratio") {
                const double d = dbl("--det-curved-ratio");
                if (d <= 0.0) bad(a);
                opts->det_curved_ratio = d;
            } else if (a == "--det-curved-bend") {
                const double d = dbl("--det-curved-bend");
                if (d < 0.0) bad(a);
                opts->det_curved_bend = d;
            } else if (a == "--det-curved-rescue") {
                const double d = dbl("--det-curved-rescue");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->det_curved_rescue = d;
            } else if (a == "--rec-tight") {
                opts->rec_tight = int_arg(value("--rec-tight"), a) != 0;
            } else if (a == "--keep-rule") {
                const double d = dbl("--keep-rule");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->keep_rule = d;
            } else if (a == "--reading-order") {
                opts->reading_order = int_arg(value("--reading-order"), a) != 0;
            } else if (a == "--cascade-span") {
                opts->cascade_span = dbl("--cascade-span");
                if (opts->cascade_span < 0.0 || opts->cascade_span > 1.0) bad(a);
            } else if (a == "--det-digits") {
                opts->det_digits = int_arg(value("--det-digits"), a);
                if (opts->det_digits < 0) bad(a);
            } else if (a == "--det-curved-dual") {
                opts->det_curved_dual = int_arg(value("--det-curved-dual"), a) != 0;
            } else if (a == "--cascade-rec") {
                opts->cascade_rec_dir = mpath(value("--cascade-rec"));
            } else if (a == "--cascade-rec2") {
                opts->cascade_rec2_dir = mpath(value("--cascade-rec2"));
            } else if (a == "--cascade2-margin") {
                const double d = dbl("--cascade2-margin");
                if (d < 0.0) bad(a);
                opts->cascade2_margin = d;
            } else if (a == "--cascade2-revive") {
                opts->cascade2_revive = int_arg(value("--cascade2-revive"), a) != 0;
            } else if (a == "--cascade-below") {
                opts->cascade_below = dbl("--cascade-below");
            } else if (a == "--cascade-gate") {
                const std::string v = value("--cascade-gate");
                if (v != "mean" && v != "minp" && v != "margin" && v != "any" &&
                    v != "all")
                    err = "--cascade-gate must be mean, minp, margin, any or all";
                opts->cascade_gate = v;
            } else if (a == "--cascade-minp-below" || a == "--cascade-margin-below") {
                const double d = dbl(a.c_str());
                if (d < 0.0) bad(a);
                if (a == "--cascade-minp-below") opts->cascade_minp_below = d;
                else opts->cascade_margin_below = d;
            } else if (a == "--cascade-gate-below") {
                const double d = dbl("--cascade-gate-below");
                if (d < 0.0) bad(a);
                opts->cascade_gate_below = d;
            } else if (a == "--gate-signal-frame") {
                const std::string v = value("--gate-signal-frame");
                if (v != "first" && v != "peak")
                    err = "--gate-signal-frame must be first or peak";
                opts->gate_signal_frame = v;
            } else if (a == "--tta-below") {
                const double d = dbl("--tta-below");
                if (d < 0.0) bad(a);
                opts->tta_below = d;
            } else if (a == "--tta-gate") {
                const std::string v = value("--tta-gate");
                if (v != "mean" && v != "minp" && v != "margin")
                    err = "--tta-gate must be mean, minp or margin";
                opts->tta_gate = v;
            } else if (a == "--tta-gate-below") {
                const double d = dbl("--tta-gate-below");
                if (d < 0.0) bad(a);
                opts->tta_gate_below = d;
            } else if (a == "--tta-variants") {
                const std::string v = value("--tta-variants");
                opts->tta_variants.clear();
                size_t start = 0;
                while (start <= v.size()) {
                    const size_t comma = v.find(',', start);
                    const size_t end = comma == std::string::npos ? v.size() : comma;
                    const std::string item = v.substr(start, end - start);
                    if (!item.empty()) {
                        if (item != "stretch15" && item != "stretch20" && item != "invert" &&
                            item != "gray_norm" && item != "pad" && item != "rot180")
                            err = "unknown --tta-variants entry: " + item;
                        opts->tta_variants.push_back(item);
                    }
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
                if (!err.empty()) break;
            } else if (a == "--cascade-pick") {
                const std::string v = value("--cascade-pick");
                if (v == "max") {
                    opts->cascade_always = false;
                } else if (v == "always") {
                    opts->cascade_always = true;
                } else {
                    err = "--cascade-pick must be max or always";
                }
            } else if (a == "--script-cls") {
                opts->script_cls_dir = mpath(value("--script-cls"));
            } else if (a == "--script-cls-new") {
                opts->script_cls_new_dir = mpath(value("--script-cls-new"));
            } else if (a == "--cls-new-thresh" || a == "--cls-new-page-thresh" ||
                       a == "--cls-fastpath-old") {
                const double d = dbl(a.c_str());
                if (d < 0.0 || d > 1.01) bad(a);
                if (a == "--cls-new-thresh") opts->cls_new_thresh = d;
                else if (a == "--cls-new-page-thresh") opts->cls_new_page_thresh = d;
                else opts->cls_fastpath_old = d;
            } else if (a == "--cls-top2-thresh") {
                const double d = dbl("--cls-top2-thresh");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->cls_top2_thresh = static_cast<float>(d);
            } else if (a == "--tta-orient") {
                opts->tta_orient_dir = mpath(value("--tta-orient"));
            } else if (a == "--tta-orient-thresh") {
                const double d = dbl("--tta-orient-thresh");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->tta_orient_thresh = d;
            } else if (a == "--tta-orient-all") {
                opts->tta_orient_all = int_arg(value("--tta-orient-all"), a) != 0;
            } else if (a == "--tta-margin") {
                const double d = dbl("--tta-margin");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->tta_margin = d;
            } else if (a == "--cascade-revive-conf") {
                const double d = dbl("--cascade-revive-conf");
                if (d < 0.0 || d > 1.01) bad(a);
                opts->cascade_revive_conf = d;
            } else if (a == "--tall-restack") {
                opts->tall_restack = int_arg(value("--tall-restack"), a) != 0;
            } else if (a == "--tall-restack-gate") {
                const std::string v = value("--tall-restack-gate");
                if (v != "mean" && v != "minp" && v != "margin")
                    err = "--tall-restack-gate must be mean, minp or margin";
                opts->tall_restack_gate = v;
            } else if (a == "--tall-restack-below") {
                const double d = dbl("--tall-restack-below");
                if (d < 0.0) bad(a);
                opts->tall_restack_below = d;
            } else if (a == "--tall-restack-min-aspect") {
                const double d = dbl("--tall-restack-min-aspect");
                if (d < 1.0) bad(a);
                opts->tall_restack_min_aspect = d;
            } else if (a == "--tall-restack-valley") {
                const double d = dbl("--tall-restack-valley");
                if (d <= 0.0 || d > 1.0) bad(a);
                opts->tall_restack_valley = d;
            } else if (a == "--tall-restack-min-cell" ||
                       a == "--tall-restack-max-cell") {
                const double d = dbl(a.c_str());
                if (d <= 0.0) bad(a);
                if (a == "--tall-restack-min-cell") opts->tall_restack_min_cell = d;
                else opts->tall_restack_max_cell = d;
            } else if (a == "--tall-restack-gap") {
                const double d = dbl("--tall-restack-gap");
                if (d < 0.0 || d > 0.5) bad(a);
                opts->tall_restack_gap = d;
            } else if (a == "--tall-restack-target") {
                const double d = dbl("--tall-restack-target");
                if (d <= 0.0 || d > 2.0) bad(a);
                opts->tall_restack_target = d;
            } else if (a == "--tall-restack-margin") {
                const double d = dbl("--tall-restack-margin");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->tall_restack_margin = d;
            } else if (a == "--invert-reread") {
                opts->invert_reread = int_arg(value("--invert-reread"), a) != 0;
            } else if (a == "--invert-reread-gate") {
                const std::string v = value("--invert-reread-gate");
                if (v != "mean" && v != "minp" && v != "margin")
                    err = "--invert-reread-gate must be mean, minp or margin";
                opts->invert_reread_gate = v;
            } else if (a == "--invert-reread-below") {
                const double d = dbl("--invert-reread-below");
                if (d < 0.0) bad(a);
                opts->invert_reread_below = d;
            } else if (a == "--invert-reread-sat") {
                const double d = dbl("--invert-reread-sat");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->invert_reread_sat = d;
            } else if (a == "--invert-reread-border") {
                const double d = dbl("--invert-reread-border");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->invert_reread_border = d;
            } else if (a == "--invert-reread-margin") {
                const double d = dbl("--invert-reread-margin");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->invert_reread_margin = d;
            } else if (a == "--invert-reread-variants") {
                const std::string v = value("--invert-reread-variants");
                opts->invert_reread_variants.clear();
                size_t start = 0;
                while (start <= v.size()) {
                    const size_t comma = v.find(',', start);
                    const size_t end = comma == std::string::npos ? v.size() : comma;
                    const std::string item = v.substr(start, end - start);
                    if (!item.empty()) {
                        if (item != "invert" && item != "gray")
                            err = "unknown --invert-reread-variants entry: " + item;
                        opts->invert_reread_variants.push_back(item);
                    }
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
                if (!err.empty()) break;
            } else if (a == "--rescue-min-conf") {
                const double d = dbl("--rescue-min-conf");
                if (d < 0.0 || d > 1.01) bad(a);
                opts->rescue_min_conf = d;
            } else if (a == "--rescue-min-conf-arabic") {
                const double d = dbl("--rescue-min-conf-arabic");
                if (d < 0.0 || d > 1.01) bad(a);
                opts->rescue_min_conf_arabic = d;
            } else if (a == "--cascade-routed") {
                opts->cascade_routed = int_arg(value("--cascade-routed"), a) != 0;
            } else if (a == "--cascade-threads") {
                const int v = int_arg(value("--cascade-threads"), a);
                if (v < 1) bad(a);
                opts->cascade_threads = v;
            } else if (a == "--pin-workers") {
                opts->pin_workers = int_arg(value("--pin-workers"), a) != 0;
            } else if (a == "--perf-hint") {
                const int v = int_arg(value("--perf-hint"), a);
                if (v < 0 || v > 2) bad(a);
                opts->perf_hint = v;
            } else if (a == "--perf-hint-target-ms") {
                const int v = int_arg(value("--perf-hint-target-ms"), a);
                if (v < 1) bad(a);
                opts->perf_hint_target_ms = v;
            } else if (a == "--perf-hint-tick-ms") {
                const int v = int_arg(value("--perf-hint-tick-ms"), a);
                if (v < 0) bad(a);
                opts->perf_hint_tick_ms = v;
            } else if (a == "--preload-readers") {
                opts->preload_readers = int_arg(value("--preload-readers"), a) != 0;
            } else if (a == "--route-keep-conf-other") {
                const double d = dbl("--route-keep-conf-other");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->route_keep_conf_other = d;
            } else if (a == "--route-keep-conf") {
                const double d = dbl("--route-keep-conf");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->route_keep_conf = d;
            } else if (a == "--top2-page-evidence") {
                opts->top2_page_evidence = int_arg(value("--top2-page-evidence"), a) != 0;
            } else if (a == "--new-script-base-veto") {
                const double d = dbl("--new-script-base-veto");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->new_script_base_veto = d;
            } else if (a == "--kana-top1-evidence") {
                opts->kana_top1_evidence = int_arg(value("--kana-top1-evidence"), a) != 0;
            } else if (a == "--page-prior") {
                opts->page_prior = int_arg(value("--page-prior"), a) != 0;
            } else if (a == "--page-prior-share") {
                const double d = dbl("--page-prior-share");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->page_prior_share = d;
            } else if (a == "--page-prior-strong") {
                opts->page_prior_strong = int_arg(value("--page-prior-strong"), a);
                if (opts->page_prior_strong < 0) bad(a);
            } else if (a == "--page-prior-below") {
                const double d = dbl("--page-prior-below");
                if (d < 0.0 || d > 1.01) bad(a);
                opts->page_prior_below = d;
            } else if (a == "--kana-cand-below") {
                const double d = dbl("--kana-cand-below");
                if (d < 0.0 || d > 1.01) bad(a);
                opts->kana_cand_below = d;
            } else if (a == "--cls-kana-thresh") {
                const double d = dbl("--cls-kana-thresh");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->cls_kana_page_thresh = static_cast<float>(d);
            } else if (a == "--cls-fastpath-thresh") {
                const double d = dbl("--cls-fastpath-thresh");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->cls_fastpath_thresh = static_cast<float>(d);
            } else if (a == "--cls-new-page-share" || a == "--cls-fastpath-share" ||
                       a == "--cls-kana-page-share") {
                const double d = dbl(a.c_str());
                if (d < 0.0 || d > 1.0) bad(a);
                if (a == "--cls-new-page-share") opts->cls_new_page_share = d;
                else if (a == "--cls-fastpath-share") opts->cls_fastpath_share = d;
                else opts->cls_kana_page_share = d;
            } else if (a == "--reread-min-crop") {
                const int v = int_arg(value("--reread-min-crop"), a);
                if (v < 0) bad(a);
                opts->reread_min_crop = v;
            } else if (a == "--reread-skip-det") {
                const double d = dbl("--reread-skip-det");
                if (d < 0.0 || d > 1.01) bad(a);
                opts->reread_skip_det = d;
            } else if (a == "--rec-ckb") {
                opts->rec_ckb_dir = mpath(value("--rec-ckb"));
            } else if (a == "--rec-arabic-numbers") {
                opts->rec_arabic_numbers_dir = mpath(value("--rec-arabic-numbers"));
            } else if (a == "--rec-arabic-ext") {
                opts->rec_arabic_ext_dir = mpath(value("--rec-arabic-ext"));
            } else if (a == "--arabic-ext-below") {
                opts->arabic_ext_below = static_cast<float>(dbl("--arabic-ext-below"));
            } else if (a == "--arabic-ext-min") {
                opts->arabic_ext_min = static_cast<float>(dbl("--arabic-ext-min"));
            } else if (a == "--arabic-ext-margin") {
                opts->arabic_ext_margin = static_cast<float>(dbl("--arabic-ext-margin"));
            } else if (a == "--arabic-ext-keep") {
                opts->arabic_ext_keep = static_cast<float>(dbl("--arabic-ext-keep"));
            } else if (a == "--ascii-digits") {
                opts->ascii_digits = int_arg(value("--ascii-digits"), a) != 0;
            } else if (a == "--word-table") {
                opts->word_table_dir = mpath(value("--word-table"));
            } else if (a == "--min-conf-words") {
                opts->min_conf_words = dbl("--min-conf-words");
            } else if (a == "--word-sure") {
                opts->word_sure = dbl("--word-sure");
            } else if (a == "--revive-turned") {
                const double d = dbl("--revive-turned");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->revive_turned = d;
            } else if (a == "--revive-agree") {
                opts->revive_agree = int_arg(value("--revive-agree"), a) != 0;
            } else if (a == "--script-check") {
                opts->script_check = dbl("--script-check");
            } else if (a == "--latin-check") {
                opts->latin_check = dbl("--latin-check");
            } else if (a == "--latin-check-rec") {
                opts->latin_check_dir = mpath(value("--latin-check-rec"));
            } else if (a == "--latin-check-accent") {
                opts->latin_check_accent = dbl("--latin-check-accent");
            } else if (a == "--latin-check-lines") {
                opts->latin_check_lines = int_arg(value("--latin-check-lines"), a);
            } else if (a == "--side-text") {
                opts->side_text = dbl("--side-text");
            } else if (a == "--side-rec") {
                opts->side_rec_dir = mpath(value("--side-rec"));
            } else if (a == "--side-mirror") {
                opts->side_mirror = dbl("--side-mirror");
            } else if (a == "--side-min-height") {
                opts->side_min_height = dbl("--side-min-height");
            } else if (a == "--side-lines") {
                opts->side_lines = int_arg(value("--side-lines"), a);
            } else if (a == "--line-route") {
                opts->line_route = dbl("--line-route");
            } else if (a == "--line-route-keep") {
                opts->line_route_keep = dbl("--line-route-keep");
            } else if (a == "--script-check-weight") {
                opts->script_check_weight = dbl("--script-check-weight");
            } else if (a == "--word-fix-weight") {
                opts->word_fix_weight = dbl("--word-fix-weight");
            } else if (a == "--word-fix-margin") {
                opts->word_fix_margin = dbl("--word-fix-margin");
            } else if (a == "--word-space-bias") {
                opts->word_space_bias = dbl("--word-space-bias");
            } else if (a == "--word-space-min") {
                opts->word_space_min = dbl("--word-space-min");
            } else if (a == "--word-space-margin") {
                opts->word_space_margin = dbl("--word-space-margin");
            } else if (a == "--word-space-oov") {
                opts->word_space_oov = dbl("--word-space-oov");
            } else if (a == "--lang-route") {
                opts->lang_route_dir = mpath(value("--lang-route"));
            } else if (a == "--lang-rec") {
                const std::string v = value("--lang-rec");
                const size_t eq = v.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 == v.size()) bad(a);
                opts->lang_rec_dirs[v.substr(0, eq)] = mpath(v.substr(eq + 1));
            } else if (a == "--flat-rec") {
                const std::string v = value("--flat-rec");
                const size_t eq = v.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 == v.size()) bad(a);
                opts->flat_rec_dirs[v.substr(0, eq)] = mpath(v.substr(eq + 1));
            } else if (a == "--flat-rec-share") {
                const double d = dbl("--flat-rec-share");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->flat_rec_share = d;
            } else if (a == "--lang-min-words") {
                const int v = int_arg(value("--lang-min-words"), a);
                if (v < 1) bad(a);
                opts->lang_min_words = v;
            } else if (a == "--lang-min-share") {
                const double d = dbl("--lang-min-share");
                if (d < 0.0 || d > 1.0) bad(a);
                opts->lang_min_share = d;
            } else if (a == "--ckb-min-lines") {
                const int v = int_arg(value("--ckb-min-lines"), a);
                if (v < 0) bad(a);
                opts->ckb_min_lines = v;
            } else if (a == "--ckb-route-lex") {
                opts->ckb_route_lex_dir = mpath(value("--ckb-route-lex"));
            } else if (a == "--ckb-route-lex-margin") {
                opts->ckb_route_lex_margin = dbl("--ckb-route-lex-margin");
            } else if (a == "--ckb-route-lex-oov") {
                const double d = dbl("--ckb-route-lex-oov");
                if (d > 0.0) bad(a);
                opts->ckb_route_lex_oov = d;
            } else if (a.rfind("--rec-", 0) == 0) {
                // --rec-<script> DIR, dashes in the script name accepted as
                // underscores.
                std::string script = a.substr(6);
                for (char& c : script) {
                    if (c == '-') c = '_';
                }
                if (script.empty()) err = "bad reader option: " + a;
                opts->script_rec_dirs[script] = mpath(value(a.c_str()));
            } else if (a == "--pool-cap-mb") {
                const int v = int_arg(value("--pool-cap-mb"), a);
                if (v < 0) bad(a);
                opts->pool_cap_mb = v;
            } else if (a == "--max-readers") {
                const int v = int_arg(value("--max-readers"), a);
                if (v < 0) bad(a);
                opts->max_readers = v;
            } else if (a == "--fp32-models") {
                opts->fp32_models = value("--fp32-models");
            } else if (a == "--int8-models") {
                opts->int8_models = value("--int8-models");
            } else if (a == "--int8-force") {
                opts->int8_force = int_arg(value("--int8-force"), a) != 0;
            } else if (a == "--line-debug") {
                opts->line_debug = int_arg(value("--line-debug"), a) != 0;
            } else if (a == "--tess-height") {
                const int v = int_arg(value("--tess-height"), a);
                if (v < 16) bad(a);
                tess->height = v;
            } else if (a == "--tess-border") {
                const int v = int_arg(value("--tess-border"), a);
                if (v < 0) bad(a);
                tess->border = v;
            } else if (a == "--tess-psm") {
                const int v = int_arg(value("--tess-psm"), a);
                if (v != 7 && v != 13 && v != 8)
                    err = "--tess-psm must be 7, 8 or 13";
                tess->psm = v;
            } else if (a == "--tess-polarity") {
                const std::string v = value("--tess-polarity");
                if (v == "auto") {
                    tess->polarity = 0;
                } else if (v == "dark") {
                    tess->polarity = 1;
                } else if (v == "light") {
                    tess->polarity = 2;
                } else {
                    err = "--tess-polarity must be auto, dark or light";
                }
            } else {
                err = "unknown argument: " + a;
            }
            if (!err.empty()) break;
        }
        if (!err.empty()) return err;
        if (!opts->limit_type.empty() && opts->limit_type != "min" &&
            opts->limit_type != "max")
            return "--limit-type must be min or max";
        // Same normalisation as the CLI has always done after parsing.
        if (opts->threads < 1) opts->threads = 1;
        if (opts->rec_workers < 1) opts->rec_workers = 1;
    }
    if (tess) set_tess_options(*tess);
    return std::string();
}

}  // namespace

std::string parse_options(const std::vector<std::string>& args, Options* opts,
                          TessOptions* tess, std::vector<std::string>* unknown) {
    if (!opts) return "parse_options: null Options";
    if (!tess) return "parse_options: null TessOptions";
    return parse_args(args, std::string(), opts, tess, unknown);
}

std::string load_profile(const std::string& profile_path, const std::string& model_root,
                         Options* opts, TessOptions* tess) {
    if (!opts) return "load_profile: null Options";
    if (!tess) return "load_profile: null TessOptions";
    std::ifstream in(profile_path, std::ios::binary);
    if (!in) return "cannot open profile: " + profile_path;
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    std::vector<std::string> args;
    std::string cur;
    bool comment = false;
    for (char c : text) {
        if (comment) {
            if (c == '\n') comment = false;
            continue;
        }
        if (c == '#' && cur.empty()) {  // a # inside a name belongs to the name
            comment = true;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) {
                args.push_back(cur);
                cur.clear();
            }
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) args.push_back(cur);
    const std::string err = parse_args(args, model_root, opts, tess, nullptr);
    if (!err.empty()) return profile_path + ": " + err;
    return std::string();
}

std::string apply_device_defaults(Options* opts) {
    const std::vector<long> caps = cpu_capacities();
    long mx = 0, mn = 0;
    bool any = false;
    for (long c : caps) {
        if (c <= 0) continue;
        if (!any) { mx = mn = c; any = true; }
        mx = std::max(mx, c);
        mn = std::min(mn, c);
    }
    const int n = static_cast<int>(caps.size());
    opts->fp16 = true;
    if (!any || n == 0) {
        opts->threads = 4;
        opts->rec_workers = 4;
        opts->big_cores = false;
        return "cpu layout unknown: threads 4, rec_workers 4, all cores";
    }
    const double ratio = static_cast<double>(mn) / static_cast<double>(mx);
    if (ratio < 0.5) {
        const int big = std::max(1, static_cast<int>(big_cores_of(caps).size()));
        opts->rec_workers = big;
        opts->threads = std::min(4, big);
        opts->big_cores = true;
        return "big.LITTLE, little/big capacity " + std::to_string(ratio).substr(0, 4) +
               ": rec_workers " + std::to_string(big) + " on big cores";
    }
    opts->rec_workers = n;
    opts->threads = std::min(4, n);
    opts->big_cores = false;
    return "little/big capacity " + std::to_string(ratio).substr(0, 4) + ": rec_workers " +
           std::to_string(n) + " on all cores";
}

}  // namespace quesel_ocr
