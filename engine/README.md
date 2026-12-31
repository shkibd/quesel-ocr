# quesel-ocr — PP-OCRv6 detector + recogniser on ncnn

C++17 engine that runs the stock PP-OCRv6 detector and recogniser with ncnn and
reproduces `tools/ref/ppocr_ref.py` (ONNX Runtime reference) on the host.  The
same sources build for Android arm64-v8a (opencv-mobile, static ncnn and static
OpenMP).

> This is the engine's full option and design reference, written during development.
> Paths under `tools/`, `data/`, `runs/` and `third_party/dl/` refer to the maintainers'
> research repository and are not part of this repository. To integrate the engine, start
> with `docs/INTEGRATION.md`; for the dependencies use `scripts/fetch_deps.sh`, for the
> models `scripts/fetch_models.py`.

## Layout

- `include/quesel_ocr/quesel_ocr.h` – public `quesel_ocr::Engine` API.
- `src/detector.*` – DetResizeForTest, ImageNet normalisation, DB
  post-processing (min-area rect, box score, analytic unclip).
- `src/recognizer.*` – perspective crop input preprocessing, CTC greedy decode,
  and the persistent worker pool (`num_threads=1`, shared net).  This ncnn
  version's `Extractor` is single-use (reusing one returns the previous
  output), so each recognition job creates a fresh extractor from the shared
  net while the OS threads stay alive.
- `src/pipeline.cpp` – `Engine`: loading, one run, the list of stages of a page. The page itself is `PageRun`
  (`src/page_run.h`: everything that one stage leaves for a later one), with one file per group of stages:
  `page_detect.cpp` (text boxes, picture blocks, missed text, crops), `page_scripts.cpp` (script of the page and of each
  line, first reading), `page_chains.cpp` (second readings of single lines), `page_rescue.cpp` (rules for whole pages after
  that), `page_side.cpp` (text seen from the side), `page_output.cpp` (words, filters, boxes, order).
- `src/line_text.*`, `line_crop.*`, `line_rules.*`, `screen_layout.*` – helpers without page state.
- `src/options.cpp` – `parse_options` / `load_profile` (the single engine-flag
  parser used by the CLI and the library).
- `src/cli.cpp` – `quesel_ocr_cli`.
- `profiles/{fast,best,accurate}.txt` – tuned engine flags (see Profiles).

## Model directories

Each `--det DIR` holds `det.ncnn.param`/`det.ncnn.bin` plus `cfg.txt`; each
`--rec DIR` holds `rec.ncnn.param`/`rec.ncnn.bin` plus `cfg.txt` and `dict.txt`.
Generate the flat files from `inference.yml` (models/ is gitignored):

```sh
.venv/bin/python tools/export_cfg.py models/v6_tiny_det models/v6_tiny_rec
.venv/bin/python tools/export_cfg.py models/v6_small_det models/v6_small_rec
```

`cfg.txt` keys (defaults mirror `ppocr_ref.py`):

```
det_thresh det_box_thresh det_unclip_ratio det_max_candidates det_min_size
det_limit_side_len det_limit_type
rec_img_h rec_img_w_max rec_num_classes rec_use_space
```

`dict.txt` is one UTF-8 character per line; index 0 in the model is the CTC
blank, and the space class is appended when `rec_num_classes == len(dict)+2`
(exactly the reference rule).

The PP-OCRv6_manga packs are new model directories `models/manga_rec`,
`models/manga_rec_fg` (fast-GELU) and `models/manga_det`, built from
`third_party/dl/manga_kellenok/` by `tools/manga24_convert.py`; see
`docs/MODEL-CHANGES.md` section 6 for the source, conversion settings and
ncnn-vs-ONNX checks (`tools/manga24_parity.py`, `tools/manga24_det_probe.cpp`).

## Build

```sh
engine/build_host.sh      # x86_64 host: ncnn-host + system OpenCV (same as ref)
rm -rf engine/build-android
engine/build_android.sh   # arm64-v8a, API 28, static ncnn/opencv-mobile/OpenMP
```

The host build links the *system* OpenCV (5.1.0, the same version the Python
reference wheel uses) because the bundled opencv-mobile static libs are Android
binaries.  The Android build uses `third_party/opencv-mobile/sdk/native`
(`staticlibs/arm64-v8a`).

## Using the library

The engine is a C++17 static library (`libquesel_ocr.a`, public header
`include/quesel_ocr/quesel_ocr.h`).  An app sets the device options, loads one of the
profiles in `engine/profiles/`, initialises one `Engine` and feeds it images:

```cpp
#include "quesel_ocr/quesel_ocr.h"

quesel_ocr::Options opts;
quesel_ocr::TessOptions tess;
std::string err = quesel_ocr::load_profile("profiles/fast.txt", "models", &opts, &tess);
if (!err.empty()) return fail(err);

// Per-device settings, not profile settings (threads, rec_workers,
// big_cores, fp16), chosen from the CPU layout:
quesel_ocr::apply_device_defaults(&opts);

quesel_ocr::Engine engine;
err = engine.init(opts);
if (!err.empty()) return fail(err);

// data = Android Bitmap.Config.ARGB_8888 pixels (bytes R,G,B,A)
quesel_ocr::ImageResult result;
err = engine.run_pixels(data, width, height, stride_bytes,
                        quesel_ocr::PixelFormat::RGBA8888, &result);
```

`load_profile(path, model_root, &opts, &tess)` reads a profile text file (flags
separated by whitespace or newlines, `#` starts a comment), resolves every
relative model path in it against `model_root` and sets the global Tesseract
options from `tess`.  `parse_options(args, &opts, &tess, &unknown)` applies
the same engine flags from a command line (it is the CLI's parser) and returns
the CLI-only flags, with their values, in `unknown`.  Both functions apply
flags on top of the current `Options`, so a command line can override a
profile; they may be called in either order.  `TessOptions` is part of the
public header.

`run_pixels` accepts `PixelFormat::RGBA8888` (Android `Bitmap.Config.ARGB_8888`
memory), `BGRA8888`, `RGB888` and `BGR888`, converts the buffer to the BGR
`cv::Mat` that `run` takes and adds the conversion time to
`result.stages.decode_ms`; the result is identical to `run` on the converted
image.  The public header already includes `opencv2/core.hpp` for
`run(const cv::Mat&)`, so an app links OpenCV as the library does.

Both take an optional `RunControl` before the result:

```cpp
quesel_ocr::RunControl control;
control.skip_areas.push_back({x0, y0, x1, y1});          // text the app knows already
control.cancelled = [&] { return page_gone.load(); };    // an atomic flag of the app
err = engine.run_pixels(data, width, height, stride_bytes,
                        quesel_ocr::PixelFormat::RGBA8888, control, &result);
if (err == quesel_ocr::Engine::kCancelled) return;
```

Detected lines with more than 60 % of their box inside one of the areas are dropped before
reading and are not returned (`result.skipped_lines` counts them); decisions about the whole
page, such as its language, then rest on the remaining lines.  `cancelled` is asked before each
detection and before each line, from several threads, so it must be quick.  A network that is
already computing finishes first.  The engine is ready for the next picture right away.

Required and optional models: `Engine::init` requires the detector (`--det`),
the base reader (`--rec`) and, when set, the script classifier
(`--script-cls`); if one of these cannot be loaded, init returns an error.
Every other model directory is optional: the per-script readers
(`--rec-<script>`, including Tesseract reader directories such as
`tess/<script>` and `--rec-kana`), `--rec-ckb`, `--script-cls-new`,
`--cascade-rec`, `--cascade-rec2`, `--tta-orient` and `--det-photo`.  When an
optional model is missing (directory or files not found/unreadable, or a
Tesseract reader fails to initialise) the engine prints one line on stderr the
first time it notices that directory and continues as if the option were not
set: a line routed to a missing per-script reader keeps the base reading (the
same result an unmapped script gets), and a missing cascade / second cascade /
TTA orientation / second script classifier / Kurdish reader / photo detector
is skipped.  A failing directory is tried at most once per `Engine`; the
failure is remembered until `Engine::init` is called again (a new `Engine` or a
new `init()` retries, so the app can download the model in between).
`ImageResult::missing_models` lists the optional model directories the image
wanted but could not use; `quesel_ocr_cli` writes it to the JSONL record as
`"missing_models": [...]` only when it is non-empty (output is unchanged when
all models are present).

Device settings: `apply_device_defaults(&opts)` reads the CPU layout from
sysfs (`cpu_capacity`, else `cpuinfo_max_freq`).  When the slowest core has
less than half the capacity of the fastest it reads with one worker per big
core on the big cores only, otherwise with one worker per core on all cores
(measurements in its header comment; `quesel_ocr_cli --device-auto` does the same).
`probe_cpu_layout(&opts, page, rounds, &result)` (20 Dec) then times that
default against up to four alternatives on a real page (workers pinned to the
fastest cores, one detector thread fewer, half the detector threads, all
cores on big.LITTLE), each with its own `Engine::init`, a warm-up and `rounds`
timed runs, twice in alternating order, and keeps an alternative only if its
median is at least 10 % faster.  The app runs it once per device and engine
version and caches the four layout fields; `quesel_ocr_cli --probe-layout IMAGE
[--probe-rounds N]` runs it before the image loop and prints every layout's
median.  Tensor G4: picks pinned workers + 2 detector threads (p50 -23 %);
Snapdragon 845 and 662: keep the default.
`opts.perf_hint` (default 2; `--perf-hint 0|1|2`, Android API 33+, a no-op
elsewhere) runs each `Engine::run` inside an `APerformanceHint` session over
the engine's own threads (persistent reader and classifier workers, the
calling thread and its OpenMP team), with target `opts.perf_hint_target_ms`
(33 ms, below any real run so the session always asks for more); a helper
thread reports the elapsed time every `opts.perf_hint_tick_ms` (50 ms, 0 = only
at the end) so the session does not go stale during the run, and mode 2 sends
`notifyWorkloadSpike` (API 36+) at the start.  Where the device's power HAL has
no hint sessions the first run prints `perf hint: createSession failed` once
and nothing else changes.  Tensor G4: p50 -50 % after 3 s idle, -38 % warm
(`docs/MODEL-CHANGES.md`, "Recent SoCs").
fp16 is always on: ncnn uses fp16 arithmetic only where the CPU has it.
`opts.fp32_models` (`--fp32-models a,b`, directory names) keeps the listed
models in fp32 while the rest run in fp16 (on ARM fp16 arithmetic changes some
results; x86 hosts never use it).  Measurements are in `docs/MODEL-CHANGES.md`
("fp16 on the phone"); no model is listed by default.
`opts.int8_models` (`--int8-models a,b`, directory names) makes the engine use
the sibling `<dir>_int8` model directory on CPUs with ARMv8.2 dot-product
instructions (`ncnn::cpu_support_arm_asimddp()`); when the `_int8` directory
does not exist nothing changes.  `--int8-force 1` applies the switch on any CPU
(host tests).  Empty by default, so output is identical to the float models.
See `docs/MODEL-CHANGES.md` section 13 for the INT8 reader.

Memory: each recogniser/classifier worker keeps at most `opts.pool_cap_mb`
(default 8 MiB, `--pool-cap-mb`) of freed ncnn buffers per pool for reuse;
ncnn's own pool kept everything (Snapdragon 845 best profile, 240 screenshots, 8 workers:
1.28 GB peak; cap 8: 430-450 MB at the same speed; cap 0: 230 MB but 35%
slower).  The detectors keep at most 64 MiB each.  Of the line readers at most
`opts.max_readers` (`--max-readers`, default 8, 0 = no limit) stay loaded
between images besides the base reader; the least recently used ones are
unloaded and load again when a page needs them.  `Engine::trim()` frees the cached buffers (models stay loaded):
call it when the app goes idle or from `onTrimMemory`, never during `run()`.

Threading: `Engine::init`/`run`/`run_pixels` are not thread-safe on the same
`Engine` — per-script readers are loaded lazily on first use and mutate the
engine, and the detector and recogniser pools are shared.  Call one `Engine`
from one thread at a time, or use one `Engine` per thread (each keeps its own
model copies and pools).  Inside one run the engine uses `opts.threads`
detector threads and `opts.rec_workers` recogniser workers; the profile's
`--cascade-threads` (a re-read setting, not a device setting) splits workers
for the cascade reader (profiles: 1 since 19 Dec; same output, Snapdragon 865 9-18 % and Snapdragon 845
up to 7 % faster than 2 on dense/Japanese pages, Snapdragon 662 1-3 % slower).  Per-device knobs the app sets after loading a profile
are `opts.threads`, `opts.rec_workers`, `opts.fp16`, `opts.big_cores`,
`opts.omp_blocktime`, `opts.rec_omp_blocktime`,
`opts.pin_workers`, `opts.perf_hint` and, in the Android
build only, `opts.vulkan_det`/`opts.vulkan_rec`.  Thread counts and `--fp16`
are deliberately not part of the profiles.

## Profiles

`engine/profiles/{fast,best,accurate}.txt` hold the tuned engine flags, one
flag per line, grouped into detector, readers per script, script classifiers,
re-read gates and post-processing.  Model paths are relative to the model root
(`--model-root models` in this repository).  The three profiles correspond to
`runs/flags_{fast,best,accurate}.txt`: the fast profile uses the v6 tiny
detector and readers, the best one adds cascade/TTA/orientation re-reads, and
the accurate one reads every line with v6 small and uses the v6 small detector
for photos (`--det-photo`).  Thread counts (`--threads`, `--rec-workers`,
`--fp16`) are device settings and are not in the profiles: the app sets them
(replace `--rec-...` with your model directory names if you ship a different
layout).

## Optional MNN detector backend

`--det-backend ncnn` is the default and leaves the pipeline unchanged.
`--det-backend mnn` runs only the detector network in MNN; preprocessing
(DetResizeForTest/adaptive policy, ImageNet normalisation) and DB
post-processing stay the engine's existing code. `--det DIR` is still required
for `cfg.txt` (DB settings and the ncnn fallback model); the network comes from
`--det-mnn FILE`. Other MNN flags:

* `--mnn-forward cpu|opencl|vulkan` (default `cpu`);
* `--mnn-precision low|normal|high` (default `low`);
* `--mnn-tune none|fast|normal|wide` (default `fast`), mapped to MNN's
  `ScheduleConfig::mode` GPU tuning bits `MNN_GPU_TUNING_{NONE,FAST,NORMAL,WIDE}`;
* `--mnn-cache FILE`: OpenCL tuning cache; loaded at init if present and saved
  after the first inference of each new input shape. A missing file is created;
  MNN reports the absent-cache load on stderr;
* `--mnn-buckets 0|1` (default 0): pad the detector input on the bottom/right up
  to the smallest fitting bucket from the 36 HxW pairs made from
  `{320,480,640,736,960,1280}` (chosen by smallest area), using the normalised
  zero value in the padded region (equivalent to continuing the image with the
  mean-normalised colour, since the ncnn path resizes rather than pads), and
  crop the probability map back to the unpadded size before post-processing.
  Inputs exceeding 1280 in either dimension have no fitting bucket and run
  unpadded.

The session is created with strict backend selection and its actual backend
type is checked after creation (`MNN_FORWARD_CPU`/`CPU_EXTENSION` accepted for
CPU). If the model cannot be loaded, the session cannot be created, the actual
backend is not the requested one, or a later inference fails, the engine prints
a warning and falls back to the ncnn CPU detector; the engine does not fail
because of the MNN backend. The host build links `third_party/mnn-host`
(CPU only); the Android build links `third_party/mnn-android-v80` (CPU +
OpenCL + Vulkan, built without global `-march=armv8.2-a+fp16` so non-ARM82
code stays ARMv8.0-safe while MNN's ARM82 kernels keep their own flag).
`third_party/build_mnn.sh` builds both trees. CMake option `QUESEL_OCR_MNN` defaults
ON when the install is found and can be forced OFF
(`-DQUESEL_OCR_MNN=OFF`, no MNN backend); `QUESEL_OCR_MNN_ROOT` overrides the install path.

## Optional Tesseract LSTM reader

`-DQUESEL_OCR_TESS=ON` adds a second recogniser backend for scripts PaddleOCR has
no reader for.  A reader directory that contains `tess.txt` (first line: the
traineddata language, e.g. `Bengali`) and `<Language>.traineddata` is read by
Tesseract instead of ncnn; directories without `tess.txt` keep the ncnn path,
so `--rec` and the per-script reader dirs work unchanged.

Build the static libraries (Leptonica 1.85 + Tesseract 5.5.1, no image codecs,
libarchive, curl, OpenMP, training tools or ScrollView) into
`third_party/tess-host` and `third_party/tess-android`:

```sh
scripts/build_tess.sh host
scripts/build_tess.sh android          # arm64-v8a, android-28, same NDK
engine/build_host.sh                 # default: QUESEL_OCR_TESS=OFF, unchanged
cmake -S engine -B engine/build-host-tess -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DQUESEL_OCR_TESS=ON -DQUESEL_OCR_TESS_ROOT=$PWD/third_party/tess-host \
    -Dncnn_DIR=$PWD/third_party/ncnn-host/lib/cmake/ncnn
cmake --build engine/build-host-tess -j4
```

`QUESEL_OCR_TESS_ROOT` defaults to `third_party/tess-host` (host) or
`third_party/tess-android` (Android).  `tools/make_tess_models.sh` creates
`models/tess/<script>/{tess.txt,<Language>.traineddata -> third_party/dl/tessdata_fast/...}`.
The traineddata filename must match the language line in `tess.txt` (the
engine opens `<dir>/<lang>.traineddata`); the Sorani Kurdish readers
`models/tess/ckb_fast` and `models/tess/ckb_best` use `tess.txt` = `ckb` with
`ckb.traineddata` symlinked to the two `third_party/dl/tess_ckb/ckbLayer*.traineddata`
models.  `tools/arab24_pack.py` builds the additional reader packs
(`models/arabic_v6s_medyas`, `models/arabic_v5m_medyas`, `models/en_v5m`) with the
same Paddle->ONNX->ncnn path as `tools/make_pack.py`; `--rtl 1` writes the Arabic
`cfg.txt` flags (`rec_rtl`, `rec_strip_ar_marks`, `rec_ascii_digits`), which the engine
reads from the reader's `cfg.txt` regardless of the directory name given to
`--rec-arabic`.  `tools/arab24_parity.py` checks a pack against its ONNX reference on
GT line crops.

With the 27-class script classifier, pass `--script-cls models/script_cls_v3` and map
the new classes to these directories, e.g. `--rec-tamil models/tess/tamil
--rec-bengali models/tess/bengali` (one `--rec-<class>` per new script).  The
detector-crop fine-tuned second classifier was `models/script_cls_v4`; since 23 December the profiles use
`models/script_cls_v5` (10 classes) and `models/script_cls_v6` (27 classes), trained further with display
fonts (used as `--script-cls models/script_cls_v5 --script-cls-new models/script_cls_v6`; see `tools/script_cls/README.md`);
routed lines
are recognised by Tesseract and scored by confidence times script share like the
other per-script readers.  `--route-by-text 1` can re-read a line whose wrong-reader
output is dominated by one of these scripts (the Unicode ranges are in `cp_script`).

Backend: one `tesseract::TessBaseAPI` per recogniser worker thread, initialised
once with `OEM_LSTM_ONLY` and `PSM_SINGLE_LINE` before the worker takes jobs.
Each crop is converted to grey, scaled to `--tess-height` px (default 32;
32/48/64 measured), optionally given a white border
(`--tess-border`, default 0), and inverted when Otsu says the background is
darker than the text (`--tess-polarity auto|dark|light`, default auto; forcing
the right polarity halves the time on light-on-dark lines because it avoids
Tesseract's own inversion retry).  `RecOutcome.text`/`confidence` come from
Tesseract (mean word confidence / 100).  For boxes, `num_frames`,
`resized_width` and `padded_width` are the pre-border content width, and each
`CtcCharSpan` is the x-span of a `RIL_SYMBOL`; one synthetic space span is
inserted between `RIL_WORD` groups so `ctc_align` prints per-word boxes.  RTL
word groups are sorted into visual (left-to-right box) order, which the
pipeline's word-text mapping expects.  ZWNJ/ZWSP/BOM are dropped from Tesseract output:
its Indic models emit spurious U+200C (85/200 Tamil lines in the test set).

`--dump-crops DIR` (training-set collection): for each image's first (non-warmup)
engine run, writes every detector line crop exactly as the script classifier
receives it (BGR perspective crop after the 90-degree rotation rule, `crops/
<image>_b<box>.png`) and appends a JSONL record to `DIR/manifest.jsonl` with
`image`, `box`, `w`, `h`, detection `score`, crop file name and the detector
quad in image coordinates (`quad`).  Used by
`tools/script_cls/build_det_crops.py` to build real detector-crop training sets;
the output is byte-for-byte the crop passed to `ScriptClassifier::classify`.

`--line-list` JSONL records now also carry `"ms"` (per-line recogniser time)
and `"words"`/`"chars"` quads in crop pixels, used by `tools/tess_boxes.py`.

Test set and measurements (host, single threaded):

```sh
.venv/bin/python tools/tess_lines.py                  # data/tess_lines/<script>/
.venv/bin/python tools/tess_eval.py --scripts all
.venv/bin/python tools/tess_eval.py --scripts tamil,telugu,kannada --kind both
.venv/bin/python tools/tess_boxes.py --scripts all
```

## CLI

```
quesel_ocr_cli --det DIR --rec DIR --images DIR_OR_FILE --out OUT.jsonl
          [--profile FILE --model-root DIR]
          [--limit-type min|max] [--limit-side N] [--threads N] [--rec-workers N]
          [--fp16 0|1] [--vulkan-det 0|1] [--vulkan-rec 0|1] [--big-cores 0|1]
          [--omp-blocktime N] [--rec-omp-blocktime N] [--warmup W] [--repeats R] [--chars]
          [--script-cls DIR] [--rec-<script> DIR ...]
          [--rec-ckb DIR] [--ckb-min-lines N] [--cls-top2-thresh F]
          [--cls-fastpath-thresh F] [--cls-new-page-share F]
          [--cls-fastpath-share F] [--cls-kana-page-share F]
          [--page-prior 0|1] [--page-prior-share F] [--page-prior-below F]
          [--page-prior-strong N] [--cls-window A]
          [--word-table DIR] [--word-fix-weight F] [--word-fix-margin F] [--min-conf-words F]
          [--word-sure F]
          [--script-check F] [--script-check-weight F] [--line-route F] [--line-route-keep F]
          [--latin-check F] [--latin-check-accent F] [--latin-check-rec DIR] [--latin-check-lines N]
          [--revive-agree 0|1] [--revive-turned F]
          [--side-text F] [--side-rec DIR] [--side-mirror F] [--side-min-height F] [--side-lines N]
          [--min-conf-alphabet F] [--join-tilted F]
          [--word-space-bias F] [--word-space-min F] [--word-space-margin F] [--word-space-oov F]
          [--lang-route DIR] [--lang-rec LANG=DIR ...] [--lang-min-words N] [--lang-min-share F]
          [--flat-rec SCRIPT=DIR ...] [--flat-rec-share F]
          [--min-conf F] [--min-conf-short F] [--filter-symbols 0|1]
          [--reread-min-crop N] [--reread-skip-det F] [--crop-margin F]
          [--det-policy fixed|adaptive] [--long-cap N] [--short-side N]
          [--small-max-long N] [--max-aspect F] [--small-max-aspect F]
          [--photo-long-cap N]
          [--det-collapse-bands N] [--det-collapse-keep N] [--det-collapse-tol N]
          [--screen-min-short N] [--screen-min-aspect F] [--screen-min-bands 0|1]
          [--screen-landscape 0|1] [--screen-blocks KPX] [--screen-block-max-ratio F]
          [--screen-block-gain G] [--screen-block-photo 0|1]
          [--screen-ink N] [--screen-ink-ratio F] [--screen-ink-prob F]
          [--photo-first-scale F] [--photo-small-px F] [--photo-max-flat F]
          [--pixel-budget N] [--det-thresh F] [--det-box-thresh F]
          [--det-unclip-ratio F] [--crop-margin F] [--det-curved 0|1]
          [--det-curved-ratio F] [--det-curved-dual 0|1] [--det-curved-rescue P] [--det-curved-bend B]
          [--det-unclip-x F] [--det-unclip-x-ar F]
          [--det-valley-cut 0|1] [--det-valley-depth F] [--det-valley-prom F]
          [--det-valley-min-w F] [--det-valley-min-ar F] [--det-valley-angle F]
          [--det-valley-box-thresh F]
          [--split-gaps 0|1] [--split-min-frames N] [--split-punct-frames N]
          [--split-gap-cjk F] [--split-gap-latin F] [--split-gap-arabic F]
          [--split-gap-indic F] [--split-gap-thai F] [--split-space-mult F]
          [--split-space-cap F] [--split-letter-med F] [--split-letter-mult F]
          [--split-punct-adv F] [--split-max-pitch F] [--split-wide-gap F]
          [--split-min-flat F]
          [--prune-edges 0|1] [--prune-min-flat F]
          [--rejoin-frags 0|1] [--rejoin-gap-cjk F] [--rejoin-gap-latin F]
          [--rejoin-gap-other F] [--rejoin-height-diff F] [--rejoin-ycenter F]
          [--rejoin-de-fg F] [--rejoin-de-bg F] [--rejoin-sw F] [--rejoin-space F]
          [--ar-space-fix 0|1] [--ar-space-ins F] [--ar-space-del F]
          [--ar-space-lex DIR] [--ckb-space-lex DIR] [--ar-space-lex-margin F]
          [--ar-crop-pad-y F] [--ar-crop-pad-x F]
          [--ar-merge-boxes 0|1] [--ar-merge-angle F] [--ar-merge-overlap F]
          [--ar-merge-hmin F] [--ar-merge-hmax F] [--ar-merge-gap F]
          [--cascade-rec DIR] [--cascade-below F] [--cascade-pick max|always]
          [--cascade-gate mean|minp|margin|any|all] [--cascade-gate-below F]
          [--cascade-minp-below F] [--cascade-margin-below F]
          [--gate-signal-frame first|peak]
          [--cascade-rec2 DIR] [--cascade2-margin F] [--cascade2-revive 0|1]
          [--cascade-span F] [--det-digits N] [--reading-order 0|1] [--rec-tight 0|1]
          [--keep-rule F] [--drop-icon-text 0|1]
          [--int8-models LIST] [--int8-force 0|1]
          [--tall-restack 0|1] [--tall-restack-gate mean|minp|margin]
          [--tall-restack-below F] [--tall-restack-min-aspect F]
          [--tall-restack-valley F] [--tall-restack-min-cell F]
          [--tall-restack-max-cell F] [--tall-restack-target F]
          [--tall-restack-gap F] [--tall-restack-margin F]
          [--invert-reread 0|1] [--invert-reread-gate mean|minp|margin]
          [--invert-reread-below F] [--invert-reread-sat F]
          [--invert-reread-border F] [--invert-reread-margin F]
          [--invert-reread-variants invert,gray]
          [--rescue-min-conf F] [--rescue-min-conf-arabic F]
          [--det-backend ncnn|mnn] [--det-mnn FILE]
          [--mnn-forward cpu|opencl|vulkan] [--mnn-precision low|normal|high]
          [--mnn-cache FILE] [--mnn-tune none|fast|normal|wide] [--mnn-buckets 0|1]
          [--tta-below F] [--tta-variants LIST] [--tta-margin F]
          [--tta-gate mean|minp|margin] [--tta-gate-below F]
          [--line-debug 0|1]
          [--tta-orient DIR] [--tta-orient-thresh F] [--tta-orient-all 0|1]
          [--tess-height N] [--tess-border N] [--tess-polarity auto|dark|light]
          [--dump-crops DIR]
```

Defaults: threads 4, rec-workers 4, fp16 0, Vulkan off, all cores, openmp
blocktime: ncnn default 20 (`--omp-blocktime N` overrides; 0 made the 4-thread
detector about 3x slower on the Snapdragon 845, 71 -> 235 ms), warmup 1, repeats 1.  `--rec-omp-blocktime N` sets the blocktime for
reader nets only (default -1 = use `--omp-blocktime`): the detector, script
classifiers and orientation net keep `--omp-blocktime`, while every reader net
(`RecScheduler`, including a `--cascade-threads 2` multi-threaded
cascade reader) uses `--rec-omp-blocktime`.  `--limit-side`/`--limit-type`
default to the values exported from
`inference.yml` (736/min for the v6 models).  Recognition jobs are scheduled
widest crop first.  Warmup runs only on the first image, like the reference.

`--profile FILE --model-root DIR` loads the engine flags from a profile file
(see Profiles above) before applying the flags given on the command line, so
command-line flags override the profile.  Model paths in the profile are
resolved against `DIR`; `engine/profiles/{fast,best,accurate}.txt` reproduce
`runs/flags_*.txt`, so `--profile engine/profiles/best.txt --model-root models
--threads 4 --rec-workers 4` is the equivalent of the old flag list plus the
device settings.  All engine flags are parsed by `parse_options`; the remaining
CLI flags (`--images`, `--out`, `--warmup`, `--repeats`, `--chars`,
`--line-list`, `--dump-crops`, `--line-pad-frac`) are the ones the library API
hands back as "unknown".

All readers, script/orientation classifiers and per-line chains (route_by_text -> cascade ->
TTA -> curved-dual) run on one shared scheduler of `--rec-workers` threads, with per-worker
allocators.  The older stage-by-stage pipeline (`--sched legacy`, `--cls-pool`) was removed on
29 Dec; `--cls-pool N` and `--sched new` are still accepted, without effect.

Multi-script mode (`--script-cls DIR` plus `--rec-<script> DIR` mappings):
the tiny classifier in `models/script_cls_v3` picks the reader per line;
readers are loaded lazily and kept loaded.  Classes are
`latin han kana hangul cyrillic arabic greek thai devanagari other_symbol`
plus the Tesseract-read scripts `armenian bengali ethiopic georgian gujarati
gurmukhi hebrew kannada khmer lao malayalam myanmar oriya sinhala tamil telugu
tibetan`; the class name is also the `--rec-<script>` key, so e.g.
`--rec-tamil models/tess/tamil` routes Tamil lines to the Tesseract reader.
Pages read confidently by the base `--rec` reader (Latin/CJK) keep the base
results and pay only the classifier cost; other pages route each line to its
mapped reader, and low-confidence lines are read by the top-2 readers and
scored by confidence times script share.  The base reader cannot read the
non-Latin/CJK classes, so a page is kept off the fast path when a share of its
lines are classified as one of those classes with probability >=
`--cls-fastpath-thresh` (default 0.65; 0 disables the guard).  Page-level
script decisions require a share of the page's line count as well as a count:
a new script needs `n >= max(2, ceil(--cls-new-page-share * lines))` confident
lines (default 0.05, 0 = count-only; a third of a tiny page still counts), the
fast-path guard and the Japanese-page test use the same rule with count 1
(`--cls-fastpath-share`, default 0.05; `--cls-kana-page-share`, default 0.005).  A page
is treated as Japanese when its confident kana lines meet that evidence rule
(`--cls-kana-thresh`, default 0.65) and (unless the base reading is CJK-heavy)
the kana reader's reading actually contains kana; kana and han lines then use
the kana reader.  On a routed page a line classified as latin/han whose base
reading is already confident (>= `--route-keep-conf`, default 0.9999) keeps the
base reading unless its own class is another script.  The Arabic reader
config enables `rec_w_scale S` (stretch the input horizontally by S; 1 when absent), `rec_rtl 1` (visual LTR -> logical order),
and `rec_strip_ar_marks 1`. Eastern Arabic digits stay as printed; `--ascii-digits 1` writes them as 0-9
(the old `rec_ascii_digits` key is ignored).

Right-to-left text order (`rec_rtl`): the reader's visual left-to-right text
is reordered with the Unicode bidi rules for a right-to-left line. Latin words
and numbers keep their internal order; Arabic-Indic digits count as numbers,
not letters. A run continues across spaces only after a Latin letter ("NATIONAL
BANK 2011"), and across one number separator between digits ("45:90", "25.5").
Space-separated numbers in Arabic text are separate runs ("لیبیا 2011 1ی").
Signs next to a number (`%`, `٪`, `$`, `°`, ...) move with it only when the
number follows a Latin word or starts the line (bidi W5). After an Arabic
letter the number is an Arabic number (W2) and the sign stays a separate
neutral: "خصم 50% اليوم" is shown as "اليوم %50 خصم" and read back correctly.
Lines without a right-to-left letter are left as read. Brackets and guillemets in right-to-left
runs are mirrored (bidi L4), so "(" opens in reading order.

At the end of a page the letter codes that look alike are set to those of the page's language:
Persian yeh and kaf on Persian pages, the Uyghur yehs, Persian or Arabic digits
(`src/ar_spelling.h`). A comma or semicolon between two letters, and a full stop before a Hangul
syllable, get a space after them.

An Arabic-script letter followed by a Latin letter or digit, or a Latin letter
followed by an Arabic letter, is split into two words ("متر2" -> "متر 2"). This
is done both in the text and in the word boxes (`ctc_align`). A digit followed
by an Arabic letter stays one word (Kurdish and Persian number suffixes,
"1994دا"). Word boxes of RTL lines get their texts in bidi order, so Latin and
number runs inside Arabic lines map to the right boxes.
See `tools/script_cls/README.md` for the classifier and model export.

Line filters (post-recognition; the confidence/symbol filters are off by
default so the default pipeline keeps parity):

* `--min-conf F` drops lines with recognition confidence < F (0 = off).
* `--min-conf-short F` uses F instead of `--min-conf` for lines of <= 2
  characters after trimming whitespace (0 = same as `--min-conf`).
* `--route-keep-conf F`: on a page that leaves the base fast path, a line whose top-1
  script is latin or han_kana keeps the base reading when its confidence is >= F; only
  uncertain and other-script lines go to a per-script reader (default 0.9999; 0 = off). The
  v5 readers cost about 4x the v6 tiny reader per line.
* `--route-keep-conf-other F`: the same for lines classified as any other script
  (0 = off). Per-script reader groups run concurrently.
* `--pin-workers 1` pins recogniser worker threads to CPUs, fastest first (sysfs
  `cpu_capacity`, else max frequency). On big.LITTLE CPUs, workers on cores below 80% of the
  top capacity take only the narrowest remaining crops, and only when every fast worker is
  busy, so a few lines run on the big cores.
* `--cascade-routed 1` also cascades low-confidence lines read by the Latin or CJK
  per-script reader (default: base-reader lines only).
* `--cascade-revive-conf F`: a line that fails the line filters (`--min-conf`,
  `--min-conf-short`, `--min-conf-routed`, `--filter-symbols`) before the cascade and TTA
  re-reads, and passes them after, is kept only if its final confidence is >= F (0 = off).
  The re-reads otherwise revive UI fragments and icons on screenshots with a confident
  v6-small reading: 0.95 gives realdev 0.7273 -> 0.7331 and dev MEAN 0.5217 -> 0.5229.
* `--tess-psm 7|8|13`: Tesseract page segmentation mode for line crops (default 7, single
  line). 13 (raw line) was worse on every script but Myanmar on `data/tess_lines` (e.g. Hebrew CER
  8.05 -> 13.0 %, Tamil 0.13 -> 1.37 %), `runs/tess_psm.log`.
* `--top2-page-evidence 1`: a line whose top-1 script probability is below
  `--cls-top2-thresh` gets its top-2 script's reader as an extra candidate only when some
  line of the same page has that script as its confident top-1 (>= `--cls-top2-thresh`).
  Stray second guesses (Arabic on a Japanese sign, 22 of 123 lines) were a third read per line.
  Host dev MEAN 0.5223 -> 0.5237 (scene_latin +0.006, curved +0.009, ukrainian -0.003),
  scene_arabic mean time 436 -> 304 ms. On in all profiles.
* `--kana-top1-evidence 1`: a line whose top-1 script is kana below `--cls-top2-thresh`, on a
  page that is not Japanese and has no line classified kana at >= `--cls-top2-thresh`, is read
  by its top-2 script's reader only, not by the kana reader (v6 small, the slowest reader).
  Latin UI lines classified kana at ~0.46 sent 2-3 lines per page to it. Host: every dev
  subset within -0.0007 (fast, best, accurate; dev MEAN 0.5159 -> 0.5162 fast, 0.5537 ->
  0.5541 accurate), scene_kurdish within -0.0002. Phones (realdev, p95): Snapdragon 865
  581 -> 520-524 ms, Snapdragon 662 3128 -> 2913-2923 ms, Snapdragon 845 898 -> 876-882 ms.
  On in all profiles (20 Dec).
* `--new-script-base-veto F`: a line whose base (v6 tiny) reading is non-blank with
  confidence >= F is neither page evidence for a new-script class (`--script-cls-new`) nor
  moved to one. The new-script classifier calls small Latin web text Malayalam or Georgian at
  0.5-0.7; two such lines sent a 19-line page the base reader read at median 0.98 to the v5
  and Tesseract readers (host 913 -> 265 ms; 4.8 s on a Snapdragon 662). 0.95: every subset of
  dev + jp_ext_a + the 17 script_pages sets within -0.0002 on fast, best and accurate (script
  pages unchanged), scene_kurdish unchanged; 0.9 lost 0.004 on Armenian. 0.95 in all profiles
  (20 Dec). Phones, realdev, with `--kana-top1-evidence 1` in both arms (off, off / on, on):
  Snapdragon 865 best p95 511, 529 / 478, 478 ms, mean 246, 250 / 240, 239 ms; Snapdragon 662
  fast p95 2909, 2949 / 2895, 2867 ms, mean 1115, 1115 / 1096, 1095 ms; Snapdragon 845 best
  inside its run-to-run drift (mean 725, 631 / 700, 699 ms).
* `--page-prior 1` (off by default): page-level script prior for every per-script reader.
  When confident long lines (crop width >= 2 x height and >= 64 px, top-1 probability
  >= 0.8) are dominated by a non-base script S with at least `--page-prior-share`
  (default 0.5) of those lines, every uncertain line (top-1 probability below
  `--page-prior-below`, default 0.8), every `other_symbol` line and every short Latin
  line (width < 3 x height) also gets S's reader as a candidate; the existing
  confidence x script-share pick decides. Such a page does not take the base fast path.
  If the base reader already reads any confident line of S with confidence >= 0.8,
  the script evidence is treated as a misclassified base-script page and the prior
  is not applied (`QUESEL_OCR_DEBUG_CLS=1` prints `prior=...` and `prior-ev ...` lines).
  On `scene_arabic` host dev with `--page-prior 1` F1 0.6240 -> 0.6551; scene_latin,
  curved_totaltext, documents/forms/receipts, scene_japanese, video_cleartext and
  meme_hard are unchanged or slightly better, scene_kurdish +0.0010.
* `--page-prior-strong N` (off by default): with at least N confident long lines of S the base
  reader's confidence is ignored (it reads Cyrillic as Latin look-alikes, "METPO", at 0.9 and
  more, which used to switch the prior off and send whole Cyrillic pages to the base reader),
  and lines of a script with less than half as many lines as S get S's reader too. With this option every page
  prior has to be confirmed: S's reader reads up to 3 of the most confident S lines first, and most of them must come out in S.
* `--cls-window A` (off by default): the script classifiers see the middle part of a line, at
  most A line heights wide, at full height.  Without it the whole line is shrunk to the 256 px
  input, so a 911x48 line became 13 px high and was often called Japanese or Thai.
  A wide line called Han or kana is classified once more as a whole: the middle of a Japanese line is
  often all kanji, and either view counts for the Japanese-page decision.
* `--flat-rec SCRIPT=DIR` (off by default): the script's reader on page-like images, where at
  least `--flat-rec-share` (0.5) of the pixels have one tone (web pages, app screens, scans);
  photos keep `--rec-SCRIPT`. Shipped: Devanagari with the Tesseract reader. If DIR is not
  installed, `--rec-SCRIPT` reads the page and `missing_models` names DIR when the page has text in that script.
* `--rec-arabic-numbers DIR` (off by default): second reader for the numbers of lines that the
  Arabic reader read. Lines that may hold a number are read again and only the numbers are taken
  over (`src/number_merge.h`). The profiles use `ckb28_rec`.
* `--rec-arabic-ext DIR` (off by default): second Arabic-script reader for Persian, Urdu, Punjabi,
  Uyghur, Pashto and Sindhi pages (shipped: `arx113_rec_v2`). Pages in one of them by their words or
  letters are read again with it. On other Arabic-script pages whose median line confidence is
  below `--arabic-ext-below` (0.90) the three longest lines are tried, and the page is read again if
  their confidence rises by `--arabic-ext-margin` (0.20) to at least `--arabic-ext-min` (0.70). A page that the Kurdish rule took but that
  shows no Sorani letters is tried the same way. A line keeps its first reading where the new one is
  less sure by `--arabic-ext-keep` (0.10).
* `--word-table DIR` (off by default, on in the profiles; `src/word_space.h`) corrects the lines of the ncnn
  readers in Latin, Cyrillic, Greek and Arabic letters with a table of word frequencies. It runs on the
  finished readings, so it costs no network time. Words of the table are never changed.
  * Dropped spaces: an unknown run of letters is split where the table's words and the space probability
    that the reader itself gave agree ("MONDAYWHOBUYS" -> "MONDAY WHO BUYS"). `--word-space-bias` (6) is added
    to the log-odds of every space, `--word-space-margin` (1) is the log gain needed, no space goes where the
    reader's probability is under `--word-space-min` (0.002), an unknown word scores `--word-space-oov` (-15)
    minus 1 per letter. After punctuation ("back.Send") and between a word and a number the reader's
    probability decides alone (0.02 and 0.05; not in tokens with `@`, `/`, `_` or `#`). Not for Arabic
    letters, which have `--ar-space-fix`.
  * Nearly read words: the reader keeps its six best characters on every frame where the first is under
    0.98 (`RecOutcome::alts`). A CTC beam search over them lists the words the reader nearly read; a word of
    the table replaces an unknown one when log(P(new) / P(old)) / `--word-fix-weight` (0.5, 0 = off) plus the
    difference of the word scores is above `--word-fix-margin` (2.4): "wi1liams", "pronotion". In Arabic
    script the new word is never shorter.
  * `--min-conf-words F` (0.6, 0 = off): a line under `--min-conf` is kept from this confidence on when at
    least 60 % of its characters belong to known words, one of them with 5 letters or more.
  * Two and three letters: such a word is replaced only by a known one that differs in look-alike characters
    (`l`, `1`, `|`, `I`; `0`, `O`).
  * `--word-sure F` (0 = off, `best` uses 0.5): the cascade does not read a line again when the line is
    nothing but common words of the table (no digits, accents or signs other than . , ! ?) and its least sure
    character has at least probability F.
  Lines read by Tesseract are not touched. `ImageResult::word_spaces_inserted` and `words_fixed` count the
  edits; `QUESEL_OCR_DEBUG_LINES=1` prints every changed line.
* Second readings of single lines (all off by default, on in the profiles; they need `--word-table`; `QUESEL_OCR_DEBUG_CHECK=1` prints every comparison):
  * `--script-check F` (0.1): Cyrillic and Greek capitals look like Latin ones and the base reader is sure of
    its look-alikes ("HAWA" for "НАША"). A Latin line without known words whose Cyrillic or Greek probability
    is at least F (0.3 F when the page is mostly in that script) is read by that script's reader too. The word
    scores of both readings, `--script-check-weight` (1.5) times the log ratio of the script probabilities and
    the confidences decide. A line that was read as Cyrillic or Greek goes back to the base reading only when
    that one consists of real Latin words. A line that stays in Cyrillic or Greek without known words is read
    by the other of the two as well and taken from there when at least half of its words are known ("Аптека"
    was read as "Απτεκα"). A foreign reading of fewer than five letters needs a much better score unless the
    page is in that script ("OPO" on a boarding pass is not Greek).
  * `--line-route F` (0.65): on a page that the base reader reads well, a line in a script it cannot read
    (probability at least F) goes to that script's reader when the base confidence is below
    `--line-route-keep` (0.9). The surer reading stays. Before, a Korean caption on an English poster was lost.
  * `--latin-check F` (0.9) with `--latin-check-rec DIR` (default `--rec-latin`): a Latin line of three letters
    or more below F, and one with accents, odd capitals ("iSTANBUL") or unknown words below
    `--latin-check-accent` (1.01, unknown words at most 0.98), is read by a second Latin reader. With the same
    letters its accents are taken (for lines in capitals or that had accents already), otherwise the word
    scores and the confidences decide. A second reading that only adds accented letters is taken too ("MIÊNG"
    for "MING"). Accents of a sure reading are dropped when the word is known without them. Runs after the
    cascade.
  * `--latin-check-lines N` (0 = off, 12 in the profiles): on a page with more than N boxes only lines of four
    letters or more, without known words, with a confidence of 0.5 to 0.9 are read again. Dense pages have many
    short names and codes that a second reading does not improve.
  * `--revive-agree 1`: a line under `--min-conf` stays when two readers gave the same letters (at least three,
    without case and accents) and its confidence is 0.6 or more.
  * `--revive-turned 0.9` (best and accurate): a line found upside down. `--cascade-revive-conf` asks 0.95 of a
    line whose first reading was poor, and that of an upside-down line always is. The turned reading counts like a
    first one when it has this confidence, is at least 0.15 surer than before and has four letters or digits.
* `--cascade-span F` (0 = off): when the unsure words of a line cover at most the share F of it, the second reader
  (`--cascade-rec`) reads only the stretch from the first to the last of them, and the result is put back into the line.
* `--det-digits N` (0 = off): up to N small shapes per picture that the detector found but dropped (too thin or too
  unsure) are read when they stand level with a text line or one under another in a column, such as line numbers.
  They stay only when read surely as one to three digits.
* `--rec-tight 1` (0 = off, on in the profiles): on screenshots, readers without attention layers (the base reader) get
  the line without empty columns behind it, its width rounded to 8 instead of filled up to 32. The empty part only
  weakens the averages these networks take over the whole width. Readers with attention layers were trained with it and
  keep it; so do all readers on photos, where nothing was gained.
* `--keep-rule 0.25` (0 = off, on in the profiles; needs `--word-table`; `src/keep_rule.h`): drops nonsense lines. All signals of a
  line (confidence, unsure letters, script classifier, detector score, size, known words, agreement of two readers) are weighed into the
  chance that its words are right; a line below a quarter of the average of its page goes. A page that is hard to read as a whole
  keeps its lines, because its average is low too. The rule only drops, it never brings a rejected line back.
  The average is taken twice, the second time without the lines that fell below the first one.
* `--drop-icon-text 1` (0 = off, on in the profiles): drops icons that were read as text: a row of one repeated letter
  ("f f f f", status bars and stars), a lone small Latin letter, a lone sign, and a lone Chinese or Japanese letter on a
  page of at least four lines that has hardly any others.
* `--reading-order 1` (0 = off, on in the profiles; `src/reading_order.h`): the lines come in reading order. The page is cut again and again
  at empty strips into columns of running text and into rows; rows and columns of right-to-left scripts run from the
  right, vertical lines from right to left. Level columns count as text and not as a table when both hold five or more
  long, closely set lines and are about equally wide. Off, the lines come in rows of 10 pixels over the whole width.
* `--min-conf-alphabet F` (0 = off, 0.6 in the profiles): a line that a routed Latin or Cyrillic reader, or the reader for digits, gave with less
  confidence is dropped as texture; lines of one word need 0.1 more. Lines with enough known words, lines two readers agree on, rescued lines
  and those of Tesseract stay.
* `--join-tilted F` (0 = off, 0.7 in the profiles): joins boxes that follow each other along a slant of 15 to 75 degrees when the gap is at most
  F line heights and their heights are alike (slanted axis labels that the detector cuts into pieces).
* Text seen from the side and mirror images (off by default, on in the profiles; default scheduler; `src/side_text.h`;
  `QUESEL_OCR_DEBUG_SIDE=1` prints every view and decision; details in docs/MODEL-CHANGES.md):
  * `--side-text F` (0 = off, 0.95 in the profiles) with `--side-rec DIR` (`v6_small_rec_side_v3`): a Latin line below F that is
    slanted, narrowing, squeezed or on top of its own mirror image is read again from a crop with upright sides, 1.5
    times as wide as it is. A result from 0.6 to 0.95 is followed by one 2.2 times as wide and, for slanted lines, one
    along the slant. With a mirror image the upper half is read too. The new reading must be clearly surer or have
    better known words. The reader of `--latin-check` supplies the accents of capitals.
    A line that Tesseract read in another script only gives way to a reading with known words, unless it was below `--min-conf`.
  * `--side-mirror F` (0.5): how much the lower part of a box, or the line below, must look like the upper one turned
    over (correlation, 0 to 1). An unsure line that is the mirror image of the line above it is dropped (0.6 for surer ones).
  * `--side-min-height F` (24): lines lower than this many pixels are left alone.
  * `--side-lines N` (6): at most N lines per image, the highest first.
  A reading from 0.8 also counts when a second view gives nearly the same letters.
  `ImageResult::side_lines` counts the lines that got a new reading, `side_mirrors` the dropped mirror images.
  * With `--script-check` on, a reading that lost more than half of the letters that another reader saw is not
    taken: a reader gives blanks, with a high confidence, for letters it cannot write ("+1 ()," for
    "UTC+1 (CET), лети").
  * Page script: when at least a quarter of the lines (three or more) look like one of the scripts of
    `--script-cls-new`, that script becomes the script of the page. Its reader first reads up to three clear
    lines and has to be sure of its letters (mean confidence 0.5; 0.2 when most lines are in the script with a
    mean probability of 0.9), otherwise the lines keep their old class. Joined handwriting looked like Sinhala
    before this check. Boxes about as high as wide on pages with more than three lines are icons and no
    evidence for a script.
  * Latin handwriting that went to the Cyrillic or Greek reader: a reading below 0.9 that is mostly Latin
    letters goes to the Latin reader, which has to be as sure; a reading below 0.85 without known words is
    compared with the Latin reader's by words.
  * Look-alike letters: the letters of one word are all written in one script ("Соруright" with Cyrillic
    letters becomes "Copyright"), and on a page without other Cyrillic or Greek text a line made only of
    look-alikes is written in Latin unless it is a known Cyrillic word.
  * Kurdish signs: when the word tables leave a page with the Arabic reader although that reader is unsure, the
    Kurdish reader tries the three longest lines. It takes the page when its mean confidence is at least 0.75 and
    either two of the lines hold Sorani letters and it gains 0.03, or one does and it gains 0.1, unless the reader
    of the other Arabic-script languages is as sure or surer or the text holds letters of Urdu or its relatives.
  * Stray lines: a line in a script the page is not in, read below 0.5 and without known words, is dropped unless
    the classifier gives that script 0.8 or more.
* `--rec-other_symbol DIR`: reader for lines of the class `other_symbol` (digits, signs, icons). The profiles
  name the base reader; without the option they go to the reader the class table names.
* `--lang-route DIR` with `--lang-rec LANG=DIR` (off by default): page language rule for
  languages whose letters the base reader cannot write or often gets wrong (shipped:
  Vietnamese, Azerbaijani, Romanian, Turkish).
  A page whose readings hold `--lang-min-words` (3) typical words of the language, and at least
  `--lang-min-share` (0.08) of its words of that script, is read again by the language's reader.
  Words are aligned; a word that holds a letter the fast reader lacks, or that agrees after
  folding the accents, replaces the first reading.  The table is built by
  `tools/lang_route_build.py`.  A missing reader or table leaves the page as it was.
  With the table loaded, a page recognised as Persian, Urdu or Uyghur never goes to
  `--rec-ckb` (Persian shares words and letters with Sorani).
* Japanese pages: a line classified `kana` makes the page Japanese only if the page's base
  reading is CJK-heavy (>= 25 % CJK characters) or the kana reader's reading of the kana
  lines contains hiragana/katakana. A stray kana prediction on a Latin page used to turn
  off the fast path and send every line through several readers (meme_hard host mean
  806 -> 445 ms, realdev p95 1834 -> 591 ms).
* `--preload-readers 1` loads every per-script reader at init (default: on first use, which
  is reported in the `load` stage instead of `rec` on the first page that needs that reader).
* `--min-conf-routed F` is the threshold for lines read by a routed
  per-script reader (0 = off). `--min-conf`/`--min-conf-short` apply only to
  lines from the base reader: the v5 readers report lower confidences, and the
  base thresholds dropped most routed Arabic lines (F1 0.60 -> 0.15).
* `--filter-symbols 1` drops lines made only of symbols/pictographs or ASCII
  punctuation: arrows/math/technical/box-drawing/geometric symbols
  (U+2190-U+2BFF), CJK radicals (U+2E80-U+2FDF), emoji/symbol blocks
  (U+1F000-U+1FAFF), private-use areas, U+FFFD/U+FEFF and non-alphanumeric
  ASCII (whitespace ignored).
* `--crop-margin F` expands the recognition crop box around its centre by
  fraction F (0 = off; negative values ignored).  Not used by the chosen
  configuration (it lowered scene_latin F1).
* `--route-by-text 1` (off by default): after routing, a line read by a
  per-script reader whose reading contains no character of that reader's own
  script is re-read with the reader of the script that dominates its reading
  (fixes lines the script classifier sent to the wrong reader; base-reader lines
  are left alone).  Added to `rec` stage time.
* `--arabic-variant-norm 1` (off by default): Arabic-script orthographic
  variants.  When any line on the page contains Persian/Kurdish-only letters
  (peh, tcheh, jeh, gaf, veh, oe, yeh-with-small-v, ae, lam/reh-with-v,
  noon-with-v), the page's texts map Arabic YEH (U+064A) and ALEF MAKSURA
  (U+0649) to Farsi YEH (U+06CC) and Arabic HEH (U+0647) to AE (U+06D5).
  A code-point rule, no word list; pages without those letters are unchanged.
  HEH becomes AE only on a page with a letter that only Kurdish uses; with 10 or more HEH there must be
  at least half as many of those letters, so that a misread logo does not change a Persian or Pashto page.
* `--rec-ckb DIR` (off by default = empty): Sorani Kurdish page re-reader.  After
  all normal re-reads (routing, route-by-text, cascade, TTA, curved dual), the
  lines whose final reader is the `--rec-arabic` reader (no effect when there is
  no `--rec-arabic`) are counted.  A line counts as Sorani if its text contains
  at least one Sorani-only letter (U+0695 REH WITH SMALL V BELOW, U+06B5 LAM
  WITH SMALL V, U+06CE YEH WITH SMALL V, U+06C6 OE, U+06D5 AE).  The page is
  Kurdish when that count is >= `--ckb-min-lines N` (default 2) or is at least
  one third of the page's Arabic-reader lines (and >= 1).  On a Kurdish page
  every Arabic-reader line is re-read by the reader in `DIR` with the same crop
  and geometry handling; the Kurdish reading (text, confidence, word boxes)
  replaces the Arabic one unless the Kurdish reading is empty.  The reader is
  loaded lazily on the first triggered page (load time in `load`, re-read time
  in `rec`).  The `--arabic-variant-norm` rule runs afterwards on the final
  texts.
* `--ckb-route-lex DIR` (off by default = empty; all profiles use
  `lex_ckb_v1`): second page rule for `--rec-ckb`, from word tables.  Needs
  `--rec-ckb` and a loaded `--ar-space-lex` table (otherwise the rule is off;
  a table that cannot be loaded is listed in `missing_models`).  Every word of
  the page's Arabic-reader lines (a maximal run of U+0600..U+06FF code points,
  at least two code points long) is looked up in both tables with the tables'
  shared Arabic/Sorani normalisation; a word known to neither is skipped, a
  word known to one table only scores `--ckb-route-lex-oov F` (default -18,
  natural log) on the other.  The page is also Kurdish when at least one word
  was scored and the sum of log P_ckb(w) - log P_ar(w) is above
  `--ckb-route-lex-margin F` (default 0).  The Arabic reader rarely writes the
  Sorani-only letters on photos (the letter rule fired on 4 of 150 KSTRV2
  photos), so this rule carries most Kurdish pages.
* `QUESEL_OCR_DEBUG_CKB=1` prints one stderr line per page: `ckb page=<image>
  arabic_lines=A sorani_lines=S lex_words=N lex_llr=X trigger=0|1`.
* `--ar-space-fix 1` (off by default) runs the space-only corrector on lines whose
  final reader is `--rec-arabic` or `--rec-ckb`.  It may only insert or delete
  ASCII spaces between Arabic-script letters: every other character stays as
  read (removing all spaces from the old and new text gives the same string).
  Per adjacent logical character pair the scorer combines the maximum CTC
  space-class probability between the two character peaks (`RecFrame::space_p`,
  kept by the decoder), the inter-peak frame gap and the crop's baseline ink
  (Otsu-binarised middle 50 % vertical band, projected to columns).  After a
  dual-joining letter an unbroken baseline stroke vetoes a space and a clean
  zero-ink column favours one; after a right-joining/non-joining letter
  (ا د ذ ر ز و, Sorani ڕ ژ ۆ ە, ...) the gap is ambiguous.  `--ar-space-ins F`
  (default 1.0) and `--ar-space-del F` (default -1.0) are the visual log-odds
  thresholds for inserting/deleting; `--ar-space-wps/-wgap/-wink/-wgappx`
  (3, 0.6, 1, 0.5) weigh the signals.  `--ar-space-lex DIR` (Arabic) and
  `--ckb-space-lex DIR` (Sorani) add the unigram+bigram Viterbi over the
  space-stripped Arabic span: word unigrams and bigrams are read from
  `models/lex_ar_v1/lex.bin` / `models/lex_ckb_v1/lex.bin` (built by
  `tools/ar33_lex_build.py` from HPLT 2.0 CC0 counts); `--ar-space-lex-margin`
  (1.0) is the cost of disagreeing with the reader, `--ar-space-lex-vis/-uni/-bi`
  (1, 0.35, 0.25) weigh the visual term and the language terms,
  `--ar-space-lex-oov`/`--ar-space-lex-oov-len` (-14, 1) score out-of-vocabulary
  words.  A table that cannot be loaded does not fail `init()`: the corrector
  then runs without it and every image lists the directory in
  `missing_models`.  One-letter words are blocked except the particles و (and ب/ل in
  Sorani).  Word boxes are rebuilt from the corrected spaces.  With the option
  off the JSONL output is unchanged.  `QUESEL_OCR_DEBUG_ARSPACE=1` prints the
  per-image inserted/deleted counts, `QUESEL_OCR_DEBUG_ARSPACE=2` every changed line.
* `--ar-crop-pad-y F` / `--ar-crop-pad-x F` (default 0 = off) enlarge the crop
  quad passed to the Arabic/Sorani readers by F x box height (per vertical
  side) and F x box width (per horizontal side), clamped to half the gap to the
  nearest neighbouring box and to the image bounds.  The padding is applied to
  lines whose script-classifier top-1 is Arabic, after classification and
  before the per-script candidates, so no line is read twice; the base reading
  keeps the original crop.
* `--ar-merge-boxes 1` (off by default) merges co-linear detector boxes before
  reading when both boxes are near-horizontal (`--ar-merge-angle` 8 degrees),
  their vertical overlap is at least `--ar-merge-overlap` (0.6) of the smaller
  height, their height ratio is within `--ar-merge-hmin`..`--ar-merge-hmax`
  (0.7..1.4) and the horizontal gap is below `--ar-merge-gap` x mean height
  (0.7).  The page is merged only when a sample of its largest boxes is
  classified Arabic.

* `QUESEL_OCR_DEBUG_READER=1` adds `"reader"` (the model directory that produced the
  line's final reading) to each JSONL line record; default output is unchanged.
* `QUESEL_OCR_DEBUG_CLS=1` prints the per-line classifier output, page decision
  counts (`new_script`, `kana_conf`, `nonbase_conf`) and new-script evidence;
  `QUESEL_OCR_DEBUG_ROUTE=1` prints the chosen reader per line; `QUESEL_OCR_DEBUG_REREAD=1`
  prints cascade/TTA selected and skipped line counts (empty/small/symbol).

Analysis harness: `--line-list FILE` recognises one line crop per manifest entry
without running the detector (manifest line `IMAGE|X1,Y1;X2,Y2;X3,Y3;X4,Y4|GT`,
uses `--crop-margin` for the crop margin), writing one JSONL record per line; the
optional `--line-pad-frac F` adds F x crop height of replicated pixels above and
below.  Used by `tools/arab17_crops.py` / `tools/arab17_ceiling.py` to measure a
reader's ceiling on GT polygons.

Cascade re-read (`--cascade-rec DIR`, off by default = empty): after the base
or multi-script reading, every line whose final reading came from the base
`--rec` reader (routed per-script lines are left alone) and whose selected gate
signal is below the threshold is re-read in one batch by the reader in `DIR`,
loaded lazily on first use. The default gate signal is the mean top-1
confidence (`--cascade-gate mean`, threshold `--cascade-below`, default 0.9).
`--cascade-gate minp` uses the minimum top-1 probability over the CTC frames
that emit a character, and `--cascade-gate margin` the minimum top-1 minus
top-2 probability margin; `--cascade-gate-below F` overrides the threshold
(< 0 = unset). Combined gates: `--cascade-gate any` re-reads when
mean < `--cascade-below` OR minp < `--cascade-minp-below` OR
margin < `--cascade-margin-below`; `--cascade-gate all` requires every set
condition to hold (a threshold <= 0 is unused; `all` needs at least one).
Lines with no characters have both new signals at 0.
`--gate-signal-frame first|peak` (default `first`) selects the frame of each
CTC character span used by the minp/margin signals: `first` is the first frame
that emits the character (existing behaviour), `peak` the frame inside the span
with the highest top-1 probability (`margin` then uses top-1 minus top-2 on
that frame). It applies to every cascade/TTA gate that selects on minp or
margin; mean confidence is unaffected.
Tesseract readers use the minimum per-symbol confidence for `minp` and the
line confidence for `margin` (no second-best class). `--cascade-pick max` (default)
keeps the reading with the higher confidence; `always` takes the cascade
reading. The line filters below see the final reading and confidence, and the
cascade time is included in the `rec` stage. With the cascade off the JSONL
output is unchanged; when it is on each record carries `"cascade": N` (lines
re-read for that image) after `stages`.

`--cascade-rec2 DIR` (off by default = empty) adds a second cascade reader read
on the same selected lines; when both are set, the two reader groups run
concurrently (separate `RecPool`s, each using the `--cascade-threads`
configuration) and the most confident of base / cascade / cascade2 wins.
`--cascade2-margin F` (default 0) requires cascade2 to beat the best of the
other readings by strictly more than F; `--cascade-pick always` still applies
to the first cascade reader only. `--cascade2-revive 0` (default) lets cascade2
replace only lines that already pass the post-recognition filters with their
base / first-cascade reading (cascade2 cannot revive a filtered-out line;
`--cascade2-revive 1` allows it, subject to the usual `--cascade-revive-conf`
gate). When cascade2 is set, `"cascade": N` is also written if only cascade2 is
enabled. The two directories may be the same (then the batch runs once).

Test-time augmentation (`--tta-below F`, off by default with F = 0 or an empty
variant list): after routing and the cascade, lines whose selected gate signal
is below the threshold are re-read with each variant in `--tta-variants LIST`
(`--tta-gate mean|minp|margin` and `--tta-gate-below F` work like the cascade
gate options; activation uses the effective threshold, so `--tta-gate minp
--tta-gate-below 0.5` enables TTA without `--tta-below`). (comma-separated
subset of the names below) by the reader that produced the line's current
reading (base, routed per-script reader or cascade reader). All variants of all
selected lines are batched into one `RecPool::run` call per reader, and the
reading with the highest confidence is kept (strict `>`, the same rule as
`--cascade-pick max`). Variants:

* `stretch15`, `stretch20`: horizontal stretch x1.5 / x2.0 before the normal
  height-48 resize/pad (more output frames per character for condensed fonts).
* `invert`: 255 - pixel.
* `gray_norm`: grayscale, then min-max contrast stretch over the crop.
* `pad`: add a margin of 15% of the crop height on all sides, filled with the
  per-channel median of the crop's border pixels.
* `rot180`: rotate the crop 180 degrees.

Word boxes stay in the original image frame: for stretch, invert, gray_norm and
pad the CTC frame-to-crop mapping is adjusted (for pad the horizontal frames use
the padded width minus the margin; the vertical extent stays the line crop
height), and for rotated variants word quads are mapped through the rotation so
they cover the line in its original orientation. The TTA time is added to the
`rec` stage. Each JSONL record carries `"tta": N` (number of lines actually
re-read for that image) after `cascade`/`stages` when TTA is enabled; with TTA
off the JSONL output is unchanged. Recommended setting from
The TTA setting used by the profiles: `--tta-below 0.9 --tta-variants rot180`.

Recognition rescue re-reads (`--tall-restack 1`, `--invert-reread 1`; both off
by default, so the default pipeline is unchanged).  They run after the
per-line chains (routing, route-by-text, cascade, TTA, curved dual) and before
the line filters:

* `--tall-restack 1`: a crop whose pre-rotation height/width is at least
  `--tall-restack-min-aspect` (default 1.5, the same rule `crop_box` uses for
  its 90-degree rotation, i.e. the reader got a rotated upright column) and
  whose reading is below `--tall-restack-below` (default 0.9) by the gate
  signal selected with `--tall-restack-gate mean|minp|margin` is cut into
  character cells and laid left to right on one row with small gaps.  The
  upright column is rotated back from the crop the reader got; per-row ink
  (distance from the crop border colour) gives a horizontal projection, and a
  1D DP (restack.cpp) chooses cell boundaries: cell heights stay within
  `--tall-restack-min-cell`..`--tall-restack-max-cell` x the column width
  (defaults 0.65..1.45) and boundaries snap to low-ink rows, aiming at
  `--tall-restack-target` x the width (default 1.0); columns without clear
  valleys fall back to near-square cells of the column width.  The row
  (background = the column's border colour, gap
  `--tall-restack-gap` x width, default 0.08) is read by the reader that
  produced the current reading and, when `--cascade-rec`/`--cascade-rec2` are
  configured, by the cascade readers too; the most confident reading wins
  (strictly higher, or by more than `--tall-restack-margin`, default 0; the
  cascade reader's reading clears the routed flag like the cascade stage).
  Word and character boxes of a restacked reading map
  each character back to its own cell of the column (`ctc_align_cells`), so a
  word covering the line gets the column box.
* `--invert-reread 1`: a crop below `--invert-reread-below` (default 0.9; gate
  `--invert-reread-gate`) is re-read with inverted and/or grey
  contrast-stretched variants (`--invert-reread-variants invert,gray`) when its
  border is darker than its centre by at least `--invert-reread-border`
  (default 0.03 of full scale; light text on a dark background) or its median
  HSV saturation is at least `--invert-reread-sat` (default 0.45).  The same
  reader reads the variants and the most confident reading wins (strictly
  higher, or by more than `--invert-reread-margin`, default 0).  Geometry is
  unchanged, so word boxes stay the normal crop homography (restacked lines
  keep their cell map).
* `--rescue-min-conf F` (default 0 = normal filters): a line whose final
  reading came from one of these rescue re-reads uses F instead of
  `--min-conf`/`--min-conf-short`/`--min-conf-routed`, and is not subject to
  the `--cascade-revive-conf` rule (the rescue itself is the re-read).
  `--rescue-min-conf-arabic F` is the same for rescued lines whose reading
  before the rescue came from the `--rec-arabic` reader (default 0 = those
  lines use the normal filters): the v5 Arabic reader's confidence scale is
  lower, and 0.9 dropped true Arabic lines (scene_arabic 0.6617 -> 0.6549).

The counters `ImageResult::restack_lines`, `restack_changed`, `invert_lines`,
`invert_changed` (tried / reading won) are not written to the JSONL; set
`QUESEL_OCR_DEBUG_REREAD=1` to print `rescue restack tried=... changed=... invert
tried=... changed=...` per image to stderr; `tools/rescue_stats.py LOG` sums
them.  Rescue time is in the `rec` stage.  TTA is not run on a restacked row
(an artificial row is not re-augmented).

Measured on the host with the best profile (2 threads): jp_ext_a
BOW_f1_image 0.4631 -> 0.4659, jp_ext_b 0.5132 -> 0.5168 and
`data/dev/scene_japanese` 0.4877 -> 0.4918 with `--tall-restack 1
--invert-reread 1 --invert-reread-variants gray --rescue-min-conf 0.9`.  The
10 dev subsets, meme_hard and web_practice are within -0.0012 of master
(scene_arabic +0.0022, scene_kurdish +0.0090).  The re-reads without the
rescue threshold are neutral.

`--line-debug 1` adds the per-line `min_prob` and `min_margin` signals of the
final reading to every JSONL line record (default output is unchanged). These
are always the first-frame values, so they stay comparable when
`--gate-signal-frame peak` is used.

Before selecting lines for the cascade or TTA, lines that cannot survive the
line filters are skipped and counted: empty readings (not ok, or blank/zero
confidence with detector score below `--reread-skip-det`, default 0.5),
crops with both sides shorter than `--reread-min-crop` pixels (default 7;
0 = off), and single-symbol lines with detector score below `--reread-skip-det`
when `--filter-symbols 1` is on (`--reread-skip-det 0` never skips blank/symbol
lines, `> 1` skips all of them).  The skipped counts are in
`ImageResult::cascade_skipped`/`tta_skipped`; `QUESEL_OCR_DEBUG_REREAD=1` prints
per-stage and per-image counts to stderr.

Text-line orientation classifier (`--tta-orient DIR`, off by default): a
PP-LCNet text-line orientation model (two classes, 0 and 180 degrees) loaded
from a model directory with `orient.ncnn.param/bin` and `cfg.txt` (input size,
mean/std and class order from the model's `inference.yml`; see
`models/textline_ori_x025` and `models/textline_ori_x10`).  With TTA enabled,
the classifier runs on the lines that would be re-read (confidence below
`--tta-below`) and the `rot180` variant is queued only for a line with
P(180) >= `--tta-orient-thresh` (default 0.9); other variants are unaffected.
The classifier time is added to the `rec` stage.  `--tta-orient-all 1` runs the
classifier on every line before recognition and reads lines with
P(180) >= thresh rotated first (no confidence gate); that classifier time is
added to the `cls` stage.  The existing TTA block is unchanged in that mode;
combine with `--tta-below 0` to avoid re-reading rotated variants.
`QUESEL_OCR_DEBUG_ORIENT=1` prints per-image classifier line counts and time to
stderr.

Detector input policy (`--det-policy fixed` is the default and uses
`--limit-type`/`--limit-side` unchanged).  `--det-policy adaptive` chooses the
resize per image: if the image is not screenshot-like (aspect ratio
max/min < `--max-aspect`, default 1.6), is small (long side <=
`--small-max-long`, default 1100) and its short side is below `--short-side`
(default 0 = disabled), it upscales so the short side reaches `--short-side`.
Otherwise the long side is capped at `--long-cap` (default 960); non-screenshot
large photos can use `--photo-long-cap` (default 0 = same as `--long-cap`).
`--pixel-budget N` then shrinks any result above N pixels (0 = off).
`--small-max-aspect F` (off by default; 1.8 in `best` and `accurate`): pictures with a long side
of at most `--small-max-long` are too small for phone screenshots, so they count as photos up to
this aspect: larger detector scale and `--det-photo`. When at least half of the lines of such a
picture are in Myanmar script, it is read once more without this rule.

Phone screenshots (all three profiles since 21 Dec). A 20:9 screenshot (1080x2400) capped at
long side 960 is 432 px wide at the detector, too small for stylised text in a picture shown
on the screen (quesel reads the whole screen). Three options, all off by default:
* `--det-collapse-bands N` (profiles: 32): on portrait screenshot-like images (taller than
  wide, aspect >= `--max-aspect`), every run of at least N uniform rows (each pixel within
  `--det-collapse-tol`, default 10, of the row's first pixel in every channel) is cut to
  `--det-collapse-keep` rows (default 16, half at each end) before detection, when that removes
  at least 10 % of the rows. The cut page is detected at the uncut page's scale and the boxes
  are mapped back, so only the detector time changes (letterboxed memes, blank app space).
* `--screen-min-short N` (profiles: 600) with `--screen-min-aspect F` (profiles: 1.9): portrait
  screenshot-like images of aspect >= F get a detector width of at least N px (never above the
  original's), even past `--long-cap`. 16:9 images (540 px at the cap) are unchanged.
* `--screen-min-bands 1` (profiles: on): the minimum width applies only when the page has a
  uniform band of `--det-collapse-bands` rows. Screenshots have one; camera photos do not, and
  tall photos (handwritten pages) lost accuracy at the larger scale.
* `--screen-landscape 1` (profiles: on): landscape screenshot-like images get the same minimum
  short side (their height) when that height is at least `--screen-min-short` (screen captures;
  smaller wide images such as page crops keep the plain policy). With `--screen-min-bands`, a
  run of uniform rows or columns counts as the band. Nothing is cut on them.
* `--screen-blocks KPX` (profiles: fast 600, best and accurate 1000) with
  `--screen-block-max-ratio F` (default 2.0, profiles 1.0) and `--screen-block-gain G`
  (default 1.4): on screenshot-like pages with a band, the page is cut along runs of 16+
  uniform rows and columns (XY-cut, 6 levels). A block of at least 96x96 px and at most 90 %
  of the page is a picture when its most common colour differs from the page colour just
  outside it or when 45 % of it is far from that colour (a framed picture, a chat thumbnail,
  a photo); a text paragraph on the page background is neither. A picture whose own detector
  scale (the policy for an image of its size, at most F, and at most KPX thousand pixels)
  is at least G times the page's is detected again alone (at most two blocks, the largest
  gains first): the page boxes centred in it are replaced by its boxes.
* `--screen-block-photo 1` (off by default): picture blocks are detected with `--det-photo`
  when it is loaded. A block where it finds fewer lines than the page pass did (it joins
  tightly set lines) is detected with `--det` instead.
* `--screen-ink N` (off by default, 8 in the profiles; `src/missed_text.h`): second look at text the page
  pass left without a box, on the same pages. Cells of 16x16 px with at least N strong brightness steps
  outside every box count as text; touching cells form a region (20 cells or more, at least 128 px
  wide, not too scattered). A box over several joined lines does not count as cover. Up to three regions
  are detected again with `--det` at `--screen-ink-ratio` (2.0) detector pixels per page pixel, or less when they would
  take more than the `--screen-blocks` budget together. New lines are added, scraps of boxes
  under them go, lines that had a box keep it.
* `--screen-ink-prob F` (off by default): a region is only detected again when the page pass gave at least one of its
  pixels the text probability F. Pictures and patterns that only look busy have almost none.
Measurements are in `docs/MODEL-CHANGES.md` ("Phone screenshots" and "Pictures inside
screenshots").

`--det-photo DIR` loads a second detector (ncnn only, its own `cfg.txt`) and uses
it for images that are not screenshot-like (aspect max/min < `--max-aspect`);
screenshot-like images keep `--det`.  The resize policy is the same for both.
Off (not given) = no change.  The profiles use v6 tiny for screenshots and v6
small for photos.
`--photo-first-scale F` (off by default) detects such images first at F times the policy scale;
the full-scale pass follows only when at least two boxes and a quarter of all boxes are lower
than `--photo-small-px` (14) detector pixels.
`--photo-max-flat F` (off by default): an image with at least that share of pixels within 12
grey levels of one level is a scan and keeps `--det` at full scale.

DB overrides `--det-thresh`, `--det-box-thresh` and `--det-unclip-ratio`
(< 0 = value from `det cfg.txt`).

Curved text lines (`--det-curved 1`, off by default; `--det-curved-ratio T`
default 0.78; `--det-curved-dual 1` off by default): the detector approximates
each contour with `approxPolyDP`,
offsets the polygon outward by `poly_area * unclip_ratio / perimeter`
(miter offset), and marks the line curved when the expanded polygon has more
than four points and `polygon area / minAreaRect area < T`.  Straight lines
keep the unchanged quad and crop.  Curved lines are unwarped into a flat
strip: the polygon is sliced along the minAreaRect long axis, upper and lower
boundaries are sampled along the centreline arc length at N = 8..16 matching
point pairs, and each quad between consecutive pairs is perspective-warped
into a strip column of width proportional to the edge length and height equal
to the polygon's mean local height (mean distance between matched top/bottom
points, so slanted caps are not stretched); the columns are placed side by
side.  Recognition runs
on the strip as on a normal crop (90 deg rotation rule unchanged), and word /
character boxes from the CTC alignment are projected back through the
per-segment homographies.  With `--det-curved-dual 1`, each curved line is
also read as its ordinary flat quad crop with the same final reader
(route/cascade/TTA reader) and the higher-confidence reading wins; the word
boxes use the geometry of the chosen crop.  The output line box remains the
4-point minAreaRect quad (the JSONL schema has four line corners); with
`--det-curved 0` the output is identical to the default pipeline.
`--det-curved-rescue P` (off by default, 0.6 in the profiles): the box score is the mean text probability
inside the upright rectangle, and most of the rectangle around an arc is background, so long arcs failed it
and got no box at all. A contour at least four times as long as high is kept as a curved line when the mean
probability inside its own outline is P or more.
`--det-curved-bend B` (0 = off, 0.3 in the profiles): the strip follows a smooth centreline (a cubic fitted to
the middle of the outline, up to 48 columns) instead of the sampled outline, and a line whose centreline
leaves the straight line by less than B text heights keeps its ordinary crop.

Screen/UI line segmentation (all off by default;):

- `--det-unclip-x F` (`--det-unclip-x-ar`, default 4.5): asymmetric unclip in
  DB post-processing; the long axis of a box keeps full vertical expansion
  while its horizontal expansion tapers from the normal `unclip_ratio` at
  aspect 1.5 to `F` at aspect `>= --det-unclip-x-ar`.  Default off (`F = 0`).
- `--det-valley-cut 0|1` (+ `--det-valley-depth` 0.58, `--det-valley-prom`
  0.20, `--det-valley-min-w` 2.0, `--det-valley-min-ar` 2.5,
  `--det-valley-angle` 15, `--det-valley-box-thresh` 0.55): 1D valley cutting
  on the probability map inside long near-horizontal contours before unclip;
  cuts at column-max minima that are below `depth`, have prominence `>= prom`,
  keep both parts at least `min-w` map px wide and above the part box score.
  Each part becomes its own box (sharing a contour group id).
- `--split-gaps 0|1` (+ `--split-min-frames` 2, `--split-punct-frames` 5,
  `--split-gap-cjk` 0.85, `--split-gap-latin` 1.15, `--split-gap-arabic`
  1.25, `--split-gap-indic` 1.30, `--split-gap-thai` 1.35,
  `--split-space-mult` 2.2, `--split-space-cap` 1.8, `--split-letter-med`
  0.30, `--split-letter-mult` 2.5, `--split-punct-adv` 0.55,
  `--split-max-pitch` 1.35, `--split-wide-gap` 0.30, `--split-min-flat`
  0.90): post-recognition gap splitter on the rectified line crop.  Candidate
  gaps are CTC character gaps plus the crop's ink-column projection gap
  normalised by the line's core ink height; CJK/other script thresholds,
  punctuation built-in advance, median word-space and letter-spacing guards,
  wide-tracked-line and textured-background guards are applied.  Split
  pieces keep their own text, crop-mapped line box and CTC-aligned words.
- `--prune-edges 0|1` (+ `--prune-min-flat` 0.85): deterministic edge
  icon/divider cascade on flat-background lines: tall thin pipe/bar divider,
  multi-colour/saturated glyphs, filled badges and low-confidence edge
  tokens with a gap (up to two edge characters per side; standalone tall
  divider lines are dropped).  Boxes are re-mapped to the remaining text.
- `--rejoin-frags 0|1` (+ `--rejoin-gap-cjk` 0.25, `--rejoin-gap-latin`
  0.45, `--rejoin-gap-other` 0.50, `--rejoin-height-diff` 0.22,
  `--rejoin-ycenter` 0.35, `--rejoin-de-fg` 16, `--rejoin-de-bg` 5,
  `--rejoin-sw` 1.30, `--rejoin-space` 0.25): selective merge of over-split
  fragments from the same detector contour group on the same row: similar
  height/colour/stroke width, gap below the script threshold, no vertical
  divider between them; boundary words are joined when no space is inserted.

Chosen UI profile on `web_practice` / `web_51nb` (all other flags unchanged;
regression checked on dev + meme_hard):

```
--split-gaps 1 --prune-edges 1 --rejoin-frags 1
```

Chosen dev configuration (flags also in `tools/acc3_chosen.flags`, all other
defaults unchanged;):

```
quesel_ocr_cli --det models/v6_tiny_det_fg --rec models/v6_tiny_rec_fg --fp16 0 \
          --det-policy adaptive --long-cap 960 --short-side 960 \
          --min-conf 0.8 --min-conf-short 0.85 --filter-symbols 1 \
          --images DIR --out OUT.jsonl --threads 4 --rec-workers 4
```

Output is JSONL, one record per image: `image`, `engine:"quesel_ocr"`, `width`,
`height`, `latency_ms`, `latency_ms_median`, `stages` (median ms of `decode`
(excluded from `total`), `det_pre`, `det_infer`, `det_post`, `crop`, `cls`,
`load` (lazy per-script reader loading, excluded from `rec`), `rec`, `total`)
and `lines` (`text`, `points` = 4 integer corners, `confidence`,
`det_confidence`, `words` with `text`, `points` and `confidence`).  With
`--chars` each line also carries `chars` (`text` = one UTF-8 character and
`points`), aligned from the CTC greedy path (`src/ctc_align.*`).

## Parity check

```sh
.venv/bin/python tools/parity.py runs/ref_tiny.jsonl runs/ours_tiny.jsonl
```

Matches lines by IoU >= 0.5 and reports matched rate, exact-text rate, mean
corner distance and every mismatch; exits 0 when >= 98 % lines matched, >= 98 %
exact text and mean corner distance <= 1.5 px.

## Android

Push the model directories (with `cfg.txt`/`dict.txt` generated on the host) and
run, e.g. (for the MNN detector also pass `--det-mnn models/mnn/v6_tiny_det_f16s.mnn`;
`phone/run_engine.sh` pushes the model dirs, `--det-mnn` file and `--mnn-cache`
file and maps their paths on the device):

```sh
adb push engine/build-android/quesel_ocr_cli /data/local/tmp/
adb push models/v6_small_det models/v6_small_rec /data/local/tmp/
adb shell /data/local/tmp/quesel_ocr_cli --det /data/local/tmp/v6_small_det \
    --rec /data/local/tmp/v6_small_rec --images /data/local/tmp/images \
    --out /data/local/tmp/quesel_ocr_small.jsonl --threads 4 --rec-workers 4 \
    --fp16 1 --big-cores 1
```
