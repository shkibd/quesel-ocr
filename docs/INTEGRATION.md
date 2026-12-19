# Integrating quesel-ocr into an Android app

State: 19 Dec 2026 (models release 2026.12.19). Later releases keep the same API and profile
files and change only models, flags and engine internals.

## 1. What you get

- `engine/`: C++17 library `quesel_ocr` (static, `libquesel_ocr.a`) and a test CLI `quesel_ocr_cli`.
  Runs on the CPU with ncnn (fp16 on ARMv8.2+), Android arm64-v8a, API 28+.
- `engine/profiles/{fast,best,accurate}.txt`: the tuned settings (section 4).
- Model directories (section 5), downloadable from the GitHub release named in
  `models/manifest.json`: 148 MB of zip archives for all three profiles (215 MB unpacked),
  including 106 MB (unpacked) of Tesseract LSTM readers for 17 scripts PaddleOCR does not cover.
- `docs/MODEL-CHANGES.md`: every change made to a model, with results.
- `engine/README.md`: every option and the design notes behind it.

## 2. Build

Dependencies (all permissive licences):

| dependency | version | licence | notes |
|---|---|---|---|
| ncnn | 20261020, stock, CPU + Vulkan build | BSD-3-Clause | Vulkan is not used by the profiles; a CPU-only ncnn build works |
| opencv-mobile | 4.14.0 (release v38; core, imgproc) | Apache-2.0 | only resize, warp and colour conversion are used |
| Tesseract | 5.5.1 + leptonica | Apache-2.0 / BSD-2-Clause | optional (`QUESEL_OCR_TESS=ON`); needed for the 17 extra scripts |
| MNN | 3.x | Apache-2.0 | optional (`QUESEL_OCR_MNN`); GPU detector, not used by the profiles: build with `-DQUESEL_OCR_MNN=OFF` |

`scripts/fetch_deps.sh [--tess]` downloads and builds them into `third_party/`, pinned by
sha256 to the exact versions the engine was measured with. Then `engine/build_host.sh` (test
CLI and unit tests, needs a system OpenCV) and `engine/build_android.sh` (arm64-v8a); set
`QUESEL_OCR_TESS=ON` for the Tesseract readers. In your own Android build:

```sh
cmake -S engine -B build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DCMAKE_BUILD_TYPE=Release \
  -DQUESEL_OCR_ANDROID=ON -DQUESEL_OCR_TESS=ON -DQUESEL_OCR_TESS_ROOT=<tesseract install> \
  -DQUESEL_OCR_MNN=OFF -Dncnn_DIR=<ncnn>/lib/cmake/ncnn -DQUESEL_OCR_OCV_ROOT=<opencv-mobile>/sdk/native
```

The library links ncnn with OpenMP (static libomp from the NDK).

## 3. API

Full reference: `engine/README.md`, section "Using the library". The minimum:

```cpp
#include "quesel_ocr/quesel_ocr.h"

quesel_ocr::Options opts;
quesel_ocr::TessOptions tess;
std::string err = quesel_ocr::load_profile(dir + "/profiles/best.txt", dir + "/models", &opts, &tess);
quesel_ocr::apply_device_defaults(&opts);      // threads / big cores from the CPU layout
quesel_ocr::Engine engine;
err = engine.init(opts);                  // loads detector, base reader, classifiers

quesel_ocr::ImageResult r;                     // Bitmap.Config.ARGB_8888 pixels
err = engine.run_pixels(pixels, width, height, stride, quesel_ocr::PixelFormat::RGBA8888, &r);
for (const auto& line : r.lines)          // line.text, line.points (quad), line.confidence
    for (const auto& w : line.words) {}   // w.text, w.points: word boxes for selection
// r.missing_models: optional model dirs this image wanted but could not load
```

- Every call returns an empty string on success or an error message (no exceptions; the
  Android build uses `-fno-exceptions`).
- One `Engine` from one thread at a time. It owns its worker threads.
- `engine.trim()` frees cached buffers (models stay loaded): call it when the app goes idle
  and from `onTrimMemory`, never while `run_pixels()` is running.
- Missing optional models: only the detector, the base reader and the script classifier are
  required. Any other model directory may be absent (not downloaded yet): lines that would
  use it keep the base reading and `missing_models` names the directory, so the app can
  download it and read again. A new `init()` picks up newly downloaded models.
- Text is in logical order (Arabic, Hebrew right to left as typed); line and word boxes are
  quads in image pixels.

## 4. Profiles

| profile | use it for | what it does |
|---|---|---|
| fast | weak phones (Snapdragon 6xx, Exynos 850, Helio G) and live/continuous capture | one reading per line with the right reader for its script; no re-reads; Arabic-script word spacing corrected |
| best | the default on mid and high-end phones | fast + low-confidence lines re-read by the larger v6 small reader and upside down (180 degrees) |
| accurate | an explicit "read harder" action | best + the larger detector on photos (not on screenshots) + rescue re-reads of tall and light-on-dark lines |

All three profiles also correct the spaces in Arabic-script lines (`--ar-space-fix` with the
`lex_ar_v1` word table) and decide Kurdish pages from the Arabic and Sorani word tables
(`--ckb-route-lex lex_ckb_v1`) before re-reading them with the Kurdish reader; the accurate
profile also re-reads tall and light-on-dark lines (`--tall-restack`, `--invert-reread`).
Details and measurements: `docs/MODEL-CHANGES.md`.

Device settings are not in the profile files. `apply_device_defaults()` sets them from the
CPU layout: when the little cores have less than half the capacity of the big ones (e.g.
Snapdragon 865) it reads with one thread per big core on the big cores only, otherwise with
one thread per core (Snapdragon 845, Snapdragon 662, all-little Exynos 850). The rule comes from three
phones (section 6); override `rec_workers` / `big_cores` if a phone measures better otherwise.

Accuracy (word F1 per image, BOW_f1_image, measured on the host; set names are the
maintainers' evaluation sets, not published; phone results are within about 0.004):

| set | fast | best | accurate |
|---|---:|---:|---:|
| screenshots (realdev, 240) | 0.7347 | 0.7373 | 0.7379 |
| web pages (web_51nb, 62) | 0.6710 | 0.7036 | |
| hard memes (meme_hard, 240, synthetic) | 0.8647 | 0.8827 | |
| held-out screens (bench300) | | 0.7342 | |
| held-out multi-script (cts200) | | 0.8636 | |
| Arabic scene photos | 0.6618 | 0.6694 | 0.6763 |
| Japanese scene photos | | 0.4877 | 0.5231 |
| Kurdish scene photos | 0.3807 | 0.4302 | 0.4624 |

Speed and memory per phone: section 6.

## 5. Model files

Each profile file names model directories relative to a model root. Readers are loaded the
first time a page needs them, so the app can ship a core set and download the rest:

| directory | MB | needed for | licence |
|---|---:|---|---|
| v6_tiny_det_fg | 1.7 | always (line detector) | Apache-2.0 (PaddleOCR PP-OCRv6), graph changed |
| v6_tiny_rec_fg | 4.2 | always (Latin, Chinese, Japanese kanji, digits) | Apache-2.0, graph changed |
| script_cls_v2, script_cls_v4 | 0.6 | always (script of each line) | ours, trained on Tatoeba text (CC BY 2.0 FR) rendered with OFL fonts |
| textline_ori_x025 | 0.9 | best, accurate | Apache-2.0 (PaddleOCR) |
| v6_small_rec_fg | 20.2 | Japanese kana pages; re-reads in best/accurate | Apache-2.0, graph changed |
| v5_packs_ip/ocr-latin | 7.6 | accented Latin languages | Apache-2.0, graph changed |
| v5_packs_ip/ocr-{arabic,cyrillic,devanagari,greek,thai} | 7.4-7.6 each | that script | Apache-2.0, graph changed |
| v5_packs_ip/ocr-korean | 12.8 | Korean | Apache-2.0, graph changed |
| ckb28_rec | 7.6 | Sorani Kurdish pages | ours, fine-tuned from PaddleOCR Arabic on Wikipedia text (CC BY-SA 4.0) and OFL fonts |
| v6_small_det_fg | 9.4 | accurate profile only | Apache-2.0, graph changed |
| lex_ar_v1 | 3.6 | Arabic word spacing (all profiles; optional: without it the corrector uses the image evidence only, and each result lists it in `missing_models`) | ours, word/bigram counts from HPLT 2.0 cleaned Arabic (CC0 1.0) |
| lex_ckb_v1 | 1.9 | Kurdish page decision (all profiles; optional like lex_ar_v1: without it only the Kurdish-letter rule decides, and each result lists it in `missing_models`) | ours, word/bigram counts from HPLT 2.0 cleaned Sorani (CC0 1.0) |
| tess/<script> (17) | 106 total | Armenian, Bengali, Ethiopic, Georgian, Gujarati, Gurmukhi, Hebrew, Kannada, Khmer, Lao, Malayalam, Myanmar, Oriya, Sinhala, Tamil, Telugu, Tibetan | Apache-2.0 (tessdata_fast) |

"Graph changed" means the weights are the stock weights; only the ncnn graph was rewritten
for speed (fast GELU, SE blocks as InnerProduct). Details in `docs/MODEL-CHANGES.md`.

### Downloading the models

Every model directory is one zip archive on the GitHub release `models-<version>`;
`models/manifest.json` lists the archives with sizes and sha256 hashes, which profiles use
each one, and whether it is required. `models/README.md` describes the format and the
download steps an app should follow; `scripts/fetch_models.py` is a working reference:

```sh
scripts/fetch_models.py --repo shkibd/quesel-ocr --profile best --out models
```

A typical app flow: download the required archives (detector, base reader, script classifier,
about 6 MB) before the first read, start the engine, and fetch the rest in the background or
when `ImageResult::missing_models` names a directory, then call `init()` again.

## 6. Speed and memory per phone

ms per image (decode excluded), 240 screenshots of `realdev` unless noted, ncnn CPU fp16,
peak memory of the whole process (all models loaded that the set needed), 18 Dec build with
the 8 MiB buffer cap.

| phone | threads | profile | p50 | mean | p95 | peak memory |
|---|---|---|---:|---:|---:|---:|
| Snapdragon 865, 12 GB | 4, big cores | fast | 111 | 149 | 331 | 283 MB |
| SD865 | 4, big cores | best | 204 | 256 | 559 | 352 MB |
| SD865 | 4, big cores | fast, hard memes | 207 | 366 | 1211 |
| Snapdragon 845, 8 GB | 8, all cores | fast | 190 | 278 | 715 | 340-360 MB |
| SD845 | 8, all cores | best | 347-379 | 414-459 | 930 | 430-450 MB |
| Snapdragon 662, 4 GB | 8, all cores | fast | 776 | 1128 | 3091 | 415 MB |
| SD662 | 8, all cores | best | 1390 | 1703 | 4015 | 527 MB |

Thread layout (fast profile, p50): SD865 177 ms with 8 threads on all cores vs 111 ms with
4 on the big cores; SD845 190 vs 225 ms; SD662 783 vs 1041 ms. Hence the rule in section 4.

Memory before the buffer cap (17 Dec build, SD845, 8 threads): best profile 1.28 GB on
screenshots, 1.49 GB on the multi-script set, 1.53 GB on hard memes. With the cap: 430-450 MB
on screenshots at the same speed. Without any buffer reuse (`pool_cap_mb = 0`) it is 230 MB
but 35% slower; with 4 threads instead of 8 on the SD845, 280-300 MB and 13-18% slower.

Other sets, same build and thread rule (p50 / mean / p95 ms, peak memory, word F1 on the
phone; the F1 matches between the two phones and is within 0.004 of the host runs):

| set | profile | SD865 (4, big cores) | SD845 (8, all cores) | F1 |
|---|---|---|---|---:|
| hard memes (240) | best | 450 / 538 / 1259, 443 MB | 689 / 879 / 2055, 561 MB |
| hard memes | fast | 207 / 366 / 1211, 382 MB | 391 / 630 / 1906, 460 MB |
| held-out multi-script (200) | best | 303 / 365 / 856, 528 MB | 503 / 603 / 1382, 744 MB |
| Chinese web pages (62) | best | 467 / 525 / 934, 367 MB | 803 / 871 / 1385, 405 MB |
| Chinese web pages | fast | 271 / 286 / 426, 288 MB | 493 / 509 / 738, 372 MB |
| documents (40) | best | 428 / 602 / 1511, 434 MB | 755 / 1008 / 2528, 532 MB | 0.837 |
| Japanese photos (40) | best | 853 / 1039 / 2023, 410 MB | 1354 / 1669 / 3181, 500 MB |
| Japanese photos | accurate | 953 / 1144 / 2207, 610 MB | - |

The multi-script set is the largest: every script reader it needs is loaded (Tesseract and
v5 packs), hence 744 MB on the SD845. Readers load on first use, so an app that only sees Latin
and CJK stays near the screenshot numbers.

## 7. Known limits

- Japanese and Arabic scene photos are the weakest sets (about 0.49-0.52 and 0.66-0.68).
- Curved and stylised Latin: 0.52 vs 0.60.
- On a Snapdragon 845 phone (8 GB) the best profile's median on screenshots is about 350 ms; fast is about 190 ms.
- The device rule is based on three phones; Dimensity, Exynos 2xxx and Tensor are not measured.
- Japanese text in vertical columns and single large characters are often missed.
