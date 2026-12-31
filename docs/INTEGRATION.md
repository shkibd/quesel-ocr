# Integrating quesel-ocr into an Android app

State: 31 Dec 2026 (models release 2026.12.31). Drops keep the same API and profile files and only change models, flags and
engine internals. New since release 2026.12.27 (end of `docs/MODEL-CHANGES.md`):
- lines come in reading order: columns one after the other, right-to-left scripts from the right (`--reading-order 1` in the profiles);
- icons and nonsense are no longer returned as text (`--drop-icon-text 1`, `--keep-rule 0.25`);
- a read can leave out areas and can be cancelled (`RunControl`); the calling thread keeps its own processor cores after `init` and `run`;
- new weights for the Cyrillic, Persian/Urdu/Pashto/Sindhi/Uyghur, second Latin and side-text readers, under new directory names (`cyrd_rec_v2`, `arx113_rec_v2`,
  `latd_rec_v3`, `v6_small_rec_side_v3`; the old directories can be deleted);
- the ncnn networks are stored at half size, with the same results on processors with 16-bit arithmetic;
- `best` finds the language of Vietnamese pages again, and Kurdish pages use their own word list for spaces.

`words` and `chars` of right-to-left lines run from left to right as on the picture, `text` is in reading order (see `quesel_ocr.h`).

New on 23 December (`docs/MODEL-CHANGES.md`, sections 17-20): text in display fonts is read, not dropped
("ŁÓDŹ" in Impact), with two new script classifiers, a second Latin reader and a new Cyrillic reader; curved lines get a box;
pages in Kurdish, Khmer, Lao and other scripts go to the right reader more often; characters of four bytes (emoji) come out as
valid UTF-8. New on 22 December (`docs/MODEL-CHANGES.md`, "Full re-check"): a **crash fix that every
integration needs** (OpenCV resize, section 2), a better photo detector in `best`, a full Cyrillic
reader, page-language readers for Vietnamese, Azerbaijani, Romanian and Turkish, Tesseract for
Devanagari pages, a new reader for Persian, Urdu, Pashto, Sindhi and Uyghur pages, and script routing that no longer leaves whole pages with the wrong reader.

## 1. What you get

- `engine/`: C++17 library `quesel_ocr` (static, `libquesel_ocr.a`) and a test CLI `quesel_ocr_cli`.
  Runs on the CPU with ncnn (fp16 on ARMv8.2+), Android arm64-v8a, API 28+.
- `engine/profiles/{fast,best,accurate}.txt`: the tuned settings (section 4).
- Model directories (section 5), downloadable from the GitHub release named in
  `models/manifest.json`: 125 MB of zip archives for all three profiles (200 MB unpacked),
  including 116 MB (unpacked) of Tesseract LSTM readers (17 scripts PaddleOCR does not cover, Devanagari pages, Vietnamese).
  The ncnn networks are stored with 16-bit weights, half the size: the output is identical on processors with 16-bit arithmetic (nearly all since 2018)
  and scores the same on Snapdragon 662, which has none. The sizes in section 5 are those of the 32-bit networks.
- `docs/MODEL-CHANGES.md`: every change made to a model, with results.
- `engine/README.md`: every option and the design notes behind it.

## 2. Build

Dependencies (all permissive licences):

| dependency | version | licence | notes |
|---|---|---|---|
| ncnn | 20261020, stock, CPU + Vulkan build | BSD-3-Clause | Vulkan is not used by the profiles; a CPU-only ncnn build works |
| opencv-mobile | 4.14.0 (release v38; core, imgproc) | Apache-2.0 | only resize, warp and colour conversion are used |
| Tesseract | 5.5.1 + leptonica | Apache-2.0 / BSD-2-Clause | optional (`QUESEL_OCR_TESS=ON`); needed for the 17 extra scripts, Vietnamese and Devanagari pages |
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

**Crash in OpenCV 4.13/4.14 on arm64.** `cv::resize` (bilinear, 8-bit, 3 channels) reads up to one row past the
end of the source image (KleidiCV 26.03, OpenCV issue 29794). When that memory is not mapped, the app
dies with SIGSEGV; it was seen on an Exynos 850 and can happen on any arm64 phone. The engine goes
through `resize_u8()` (`engine/src/cv_compat.h`), which adds spare rows. Engine versions before
22 Dec 2026 do not have it. App code that calls `cv::resize` on 3-channel images itself needs the
same guard. `engine/tests/test_resize_guard.cpp` checks it on a phone.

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
- Digits come out as printed since 22 Dec: Eastern Arabic and Persian digits stay "٢٠٢٦" / "۲۰۲۶" (they were turned
  into 0-9 before). `ascii_digits` (`--ascii-digits 1`) gives the old form.

## 4. Profiles

| profile | use it for | what it does |
|---|---|---|
| fast | weak phones (Snapdragon 6xx, Exynos 850, Helio G) and live/continuous capture | one reading per line with the right reader for its script; no re-reads except on pages in Vietnamese, Azerbaijani, Romanian, Turkish, Persian, Urdu, Pashto, Sindhi or Uyghur; Arabic-script word spacing corrected |
| best | the default on mid and high-end phones | fast + low-confidence lines re-read by the larger v6 small reader and upside down (180 degrees); the larger detector on photos and on pictures inside screenshots |
| accurate | an explicit "read harder" action | best + every line also read by the larger reader + rescue re-reads of tall and light-on-dark lines |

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

**Self-probe for phones nobody measured (20 Dec).** The rule above is a starting point, not
the best layout everywhere: on a Tensor G4 phone (1x X4 + 3x A720 + 4x A520) it was 21-24 %
slower than pinning the reader threads to the fast cores and using 2 detector threads, while
on the Snapdragon 845 and the Snapdragon 662 those same changes were slower. So call
`probe_cpu_layout(&opts, page, 2, &result)` once (after `load_profile`, on a background thread,
with an ordinary screenshot the app has just read, ideally one with 20-50 lines) and cache
`opts.threads`, `rec_workers`, `big_cores`, `pin_workers` per device + engine version. It times
the default and up to four alternatives (pinned workers; one detector thread fewer; half the
detector threads; on big.LITTLE, all cores), twice in alternating order, and switches only for
a gain of at least 10 %. Measured with 3 rounds, before the performance hint: Tensor G4 phone
13.6 s, picks pinned + 2 threads (realdev p50 377 -> 286-298 ms, same output); Snapdragon 845 12.2 s,
keeps the default; Snapdragon 662 32 s, keeps the default. With the hint on (default since
20 Dec) every Tensor G4 layout was within 8 % on the probe page (about 10 s); one of two probes
picked all cores at 7.7 %, which was 11-15 % slower on cold realdev40 (285-295 vs 247-265 ms),
hence the 10 % bar (was 5 %). With 2 rounds it costs about a quarter less. CLI: `--probe-layout IMAGE
[--probe-rounds N]`.

**Android performance hint (20 Dec, on by default).** `opts.perf_hint` wraps every
`Engine::run` in an ADPF `APerformanceHint` session over the engine's own threads (reader
workers, classifier pool, the calling thread and its OpenMP team; never the app's UI threads),
target `perf_hint_target_ms` (33), elapsed time reported every `perf_hint_tick_ms` (50) during
the run and at its end, plus `notifyWorkloadSpike` at the start (mode 2, API 36+). Without it
the CPU clocks are still low when a read starts after the user has been idle. Tensor G4 phone: cold
reads (3 s idle) p50 498-525 -> 248-266 ms, warm realdev p50 337-375 -> 210-228 ms, same
output. Phones
whose vendor power HAL has no hint sessions (Snapdragon 845, the Snapdragon 662 GSI) get no session and
run as before. Run the probe with the hint on (the default): on the Tensor G4 it then keeps the
default layout, which is faster than pinning once the hint is on. CLI: `--perf-hint 0|1|2`,
`--perf-hint-target-ms MS`, `--perf-hint-tick-ms MS`.

Accuracy (word F1 per image, release 2026.12.31 on a Snapdragon 865; the tables of earlier releases were measured on a
computer, which reads a few unsure lines differently; set names are the maintainers' evaluation sets, not published):

| set | fast | best | accurate |
|---|---:|---:|---:|
| screenshots (realdev, 240) | 0.7431 | 0.7437 | 0.7434 |
| app screens (rico, 134) | 0.8905 | 0.8872 | 0.8860 |
| hard memes (meme_hard, 240, synthetic) | 0.9200 | 0.9336 | 0.9350 |
| Chinese web pages (web_51nb, 62) | 0.6911 | 0.7286 | 0.7444 |
| web pages, Cyrillic and Vietnamese (web_lang, 63) | 0.8890 | 0.8897 | 0.8904 |
| web pages, 28 languages (web_lang2, 56) | 0.8351 | 0.8380 | 0.8396 |
| web pages, Arabic-script languages (web_ara/test, 37, held out) | 0.7628 | 0.7629 | 0.7629 |
| held-out screens (bench300) | 0.7484 | 0.7488 | 0.7492 |
| held-out multi-script (cts200) | 0.9313 | 0.9301 | 0.9308 |
| Latin street photos (scene_latin, 40) | 0.7385 | 0.7759 | 0.7762 |
| Arabic scene photos | 0.6991 | 0.7195 | 0.7195 |
| Japanese scene photos | 0.5038 | 0.5394 | 0.5441 |
| Kurdish scene photos (scene_kurdish) | 0.4601 | 0.4737 | 0.4792 |
| memes on phone screens (meme_scr, 120) | 0.9282 | 0.9465 | 0.9480 |
| reshared posts, half size (190) | 0.5838 | 0.6079 | 0.6095 |
| documents, forms, receipts (40) | 0.8231 | 0.8587 | 0.8627 |
| English handwriting (40) | 0.6789 | 0.7273 | 0.7277 |

Changes since the last release: `docs/MODEL-CHANGES.md` (last section; for the 23 December release section 20).

Speed and memory per phone: section 6.

## 5. Model files

Each profile file names model directories relative to a model root. Readers are loaded the
first time a page needs them, so the app can ship a core set and download the rest:

| directory | MB | needed for | licence |
|---|---:|---|---|
| v6_tiny_det_fg | 1.7 | always (line detector) | Apache-2.0 (PaddleOCR PP-OCRv6), graph changed |
| v6_tiny_rec_fg | 4.2 | always (Latin, Chinese, Japanese kanji, digits) | Apache-2.0, graph changed |
| script_cls_v5, script_cls_v6 | 0.7 | always (script of each line; replace script_cls_v2 and v4) | ours, trained on Tatoeba text (CC BY 2.0 FR) and HPLT words (CC0) rendered with OFL and Apache-2.0 fonts over Open Images photos (CC BY 2.0) |
| textline_ori_x025 | 0.9 | best, accurate | Apache-2.0 (PaddleOCR) |
| v6_small_rec_fg | 20.2 | Japanese kana pages; re-reads in best/accurate | Apache-2.0, graph changed |
| v6_small_rec_side_v3 | 11.7 | text seen from the side (all profiles; loaded when a picture has such a line) | ours, 50 % blend of a fine-tune of PaddleOCR `PP-OCRv6_small_rec` (Apache-2.0) with the original, on rendered 3D lettering, Tatoeba text (CC BY 2.0 FR), OFL and Apache-2.0 fonts, Poly Haven surroundings (CC0), Open Images photos (CC BY 2.0) |
| v5_packs_ip/ocr-latin | 7.6 | accented Latin languages | Apache-2.0, graph changed |
| v5_packs_ip/ocr-{arabic,devanagari,greek,thai} | 7.4-7.6 each | that script | Apache-2.0, graph changed |
| cyrd_rec_v2 | 7.7 | Cyrillic (all languages; replaces cyrillic_all_rec; weights renewed on 28 Dec) | ours, fine-tuned from PaddleOCR `cyrillic_PP-OCRv5_mobile_rec` (Apache-2.0) on HPLT words (CC0), OFL and Apache-2.0 fonts, Open Images photos (CC BY 2.0) |
| latd_rec_v3 | 7.7 | second reading of unsure Latin lines: accented capitals and display fonts (all profiles; optional; weights renewed on 29 Dec) | ours, fine-tuned from PaddleOCR `latin_PP-OCRv5_mobile_rec` (Apache-2.0), same data |
| lang_route_v3 | 0.04 | page language (all profiles; optional) | ours, word lists from Tatoeba (CC BY 2.0 FR) and Wikipedia word counts |
| tess_vie | 0.5 | Vietnamese pages | Apache-2.0 (tessdata_fast) |
| tess_devanagari | 18 | Devanagari web pages and screens (photos use v5_packs_ip/ocr-devanagari) | Apache-2.0 (tessdata_fast) |
| v5_packs_ip/ocr-korean | 12.8 | Korean | Apache-2.0, graph changed |
| ckb28_rec | 7.6 | Sorani Kurdish pages; the numbers in Arabic-script lines | ours, fine-tuned from PaddleOCR Arabic on Wikipedia text (CC BY-SA 4.0) and OFL fonts |
| arx113_rec_v2 | 7.6 | Persian, Urdu (Nastaliq too), Punjabi, Pashto, Sindhi and Uyghur pages (weights renewed on 29 Dec) | ours, fine-tuned from PaddleOCR Arabic on Wikipedia text (CC BY-SA 4.0) and OFL fonts |
| v6_small_det_fg | 9.4 | best, accurate: photos and pictures inside screenshots | Apache-2.0, graph changed |
| lex_ar_v1 | 3.6 | Arabic word spacing (all profiles; optional: without it the corrector uses the image evidence only, and each result lists it in `missing_models`) | ours, word/bigram counts from HPLT 2.0 cleaned Arabic (CC0 1.0) |
| lex_ckb_v1 | 1.9 | Kurdish page decision and word spacing (all profiles; optional like lex_ar_v1: without it only the Kurdish-letter rule decides and the spaces stay as the image shows them, and each result lists it in `missing_models`) | ours, word/bigram counts from HPLT 2.0 cleaned Sorani (CC0 1.0) |
| word_table_v1 | 6.3 | corrects dropped spaces and nearly read words in Latin, Cyrillic, Greek and Arabic letters (all profiles; optional: without it the lines stay as read and `--keep-rule` does nothing, and each result lists it in `missing_models`) | ours, word counts of 58 languages from HPLT 2.0 cleaned (CC0 1.0) |
| tess/<script> (8) | 50 total | Armenian, Bengali, Georgian, Hebrew, Myanmar, Oriya, Tamil, Tibetan | Apache-2.0 (tessdata_fast) |
| tess_int/<script> (9) | 47 total | Ethiopic, Gujarati, Gurmukhi, Kannada, Khmer, Lao, Malayalam, Sinhala, Telugu | Apache-2.0 (tessdata_best with integer weights; Khmer: tessdata_fast) |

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
about 3 MB) before the first read, start the engine, and fetch the rest in the background or
when `ImageResult::missing_models` names a directory, then call `init()` again.

## 6. Speed and memory per phone

**Release 2026.12.31 against 2026.12.27**

The same speed. 168 pictures of all kinds, Snapdragon 865, order ABBA, the faster of two runs per picture: `fast` median 496 -> 494 ms, mean 570 -> 580 ms;
`best` median 713 -> 662 ms, mean 798 -> 780 ms. Tensor G4 and Exynos phones have not been measured with this version.

**Release 2026.12.27 against 2026.12.23**: four changes, each measured on its own. Tensor G4 and Exynos phones have not been measured with this version.

**Small wide pictures (27 Dec, `best` and `accurate`):** pictures of at most 1100 px with an aspect of 1.6 to 1.8 are read as photos. They take about twice as long
(Snapdragon 845: 290 -> 517 ms on photos); phone screenshots and larger pictures are unchanged. Details: end of `docs/MODEL-CHANGES.md`.

**Reader for side text (`v6_small_rec_side`) against `v6_small_rec_fg` in its place:** no difference in speed on Snapdragon 662, 845 and 865 and Dimensity 6100+; `best` needs up to
about 12 MB more memory when a picture has text seen from the side. Details: end of `docs/MODEL-CHANGES.md`.

**Confidence floor, slanted labels and look-alikes (24 Dec):** within 2 % on Snapdragon 845 and 865 and
Dimensity 6100+, and on memes on the Snapdragon 662. Screenshots there took about 5 % longer (1724 -> 1809 ms). Table: end of `docs/MODEL-CHANGES.md`.

**Second look at side text (`--side-text`, 24 Dec) against release 2026.12.23.** Mean ms per image, 12 memes and 10 screenshots, two runs each. The cost falls on
images with a line that is read again:

| chip | memes, `fast` | memes, `best` | screenshots, `fast` | screenshots, `best` |
|---|---:|---:|---:|---:|
| Snapdragon 845 | 496 -> 557 | 1014 -> 1077 | 204 -> 214 | 378 -> 392 |
| Snapdragon 865 | 356 -> 386 | 676 -> 710 | 157 -> 165 | 248 -> 266 |
| Dimensity 6100+ | 645 -> 681 | 1217 -> 1247 | 263 -> 272 | 422 -> 429 |
| Snapdragon 662 | 4746 -> 5194 | - | 1741 -> 1723 | - |

**Release 2026.12.23 (lines without the right reader, display fonts, curved text) against 2026.12.22.2.** Tensor G4, p50 / mean ms
per image, same phone, order ABBA, average of the two runs (`accurate`: one run each):

| set | `fast` | `best` | `accurate` |
|---|---|---|---|
| realdev (screens) | 120 / 151 -> 127 / 158 | 252 / 299 -> 250 / 299 | 465 / 550 -> 451 / 538 |
| memes on screens | 252 / 312 -> 300 / 343 | - | - |
| scene_latin (photos) | 220 / 290 -> 240 / 305 | - | - |

Screens cost `fast` about 5 % and `best` nothing; memes cost 10 % on average because more of their text is read. The realdev times are from
a build a few hours older than the final one; in a repeat with the final build the phone warmed up during the runs and the order of the two
builds changed from pair to pair (`fast` mean 140 -> 147, then 164 -> 199; `best` 345 -> 358, then 349 -> 327). The other phones have not been
measured with this build.

**Release 2026.12.22.2 (word table, second look for missed text) against 2026.12.22.** p50 / mean ms per image,
same phone, order ABBA, average of the two runs. Snapdragon times include decoding the image file, Exynos times do not.

| set | Snapdragon 865 `fast` | Snapdragon 865 `best` | Exynos 850 `fast` |
|---|---|---|---|
| realdev (screens) | 113 / 143 -> 115 / 144 | 227 / 280 -> 216 / 269 | 344 / 418 -> 346 / 426 |
| rico (app screens) | 117 / 156 -> 121 / 160 | 236 / 304 -> 235 / 303 | 395 / 465 -> 398 / 471 |
| memes on screens | 188 / 296 -> 223 / 309 | 571 / 616 -> 561 / 597 | 515 / 799 -> 668 / 868 |
| reshared posts | 205 / 480 -> 229 / 496 | 456 / 724 -> 491 / 734 | 792 / 1776 -> 807 / 1833 |
| scene_latin (photos) | 185 / 267 -> 188 / 265 | 226 / 441 -> 234 / 435 | - |
| web_lang (text-heavy pages) | 729 / 786 -> 755 / 807 | 894 / 921 -> 929 / 958 | - |

Memes and posts take longer because text that got no box before is now found and read. On plain screens `fast` now reads
about as well as `best` in half the time; `best` is worth its time on photos, memes, documents and handwriting.

**22 Dec build against the 19 Dec drop** (`best`; p50 / mean ms per image; same phone, alternating runs, 40 images per set
unless a phone was too slow for that):

| set | Snapdragon 865 | Dimensity 6100+ | Snapdragon 662 |
|---|---|---|---|
| realdev (screens) | 236 / 270 -> 214 / 236 | 383 / 473 -> 382 / 446 | 1902 / 2097 -> 1813 / 1927 |
| rico (app screens) | 214 / 242 -> 209 / 224 | 410 / 446 -> 370 / 424 | 1854 / 1973 -> 1749 / 1800 |
| thumbnails | 145 / 164 -> 140 / 155 | 246 / 288 -> 250 / 285 | 1080 / 1310 -> 1043 / 1300 |
| scene_latin (photos) | 177 / 309 -> 191 / 390 | 333 / 645 -> 381 / 851 | 1545 / 3086 -> 1906 / 4267 |
| web_lang (text-heavy pages) | 615 / 717 -> 681 / 711 | 1349 / 1594 -> 1545 / 1622 | 7051 / 7916 -> 7893 / 8635 |

Screens got faster, photos cost 26-46 % more on average (the larger detector reads them now) and gain 0.03 F1. An app that
wants the old photo speed removes `--det-photo` from the profile. The tables below are from the 18-20 Dec builds.

**Memory of the 22 Dec build** (whole process; peak / held after a page, MB). Two faults are fixed: the detectors kept a set of buffers for
every image size, and every script reader ever used stayed loaded.

| phone | set | fast | best |
|---|---|---:|---:|
| Snapdragon 865 | realdev (40 screens) | 265 / 220 | 412 / 290 |
| Snapdragon 662 | realdev (40 screens) | 354 / 280 | 564 / 359 |
| Snapdragon 662 | hard memes (20) | 296 / 263 | 414 / 328 |
| Dimensity 6100+ | realdev (40) and photos | 321 / 205 | 502 / 266 |
| Exynos 850 | realdev (60) | 292 / 264 | 463 / 307 |
| Exynos 850 | photos (40) | 365 / 253 | 511 / 330 |
| Exynos 850 | 28 languages in a row (56 pages) | - | 618 / 434 |

`Engine::trim()` frees the kept buffers when the app goes idle. `max_readers` (default 8) sets how many script readers stay loaded.

**Exynos 850, 22 Dec build against the 19 Dec drop**, `fast`, p50 / mean ms: realdev 373 / 495 -> 367 / 455, rico 444 / 603 -> 439 / 534,
hard memes 684 / 1562 -> 644 / 1495, documents 937 / 1138 -> 904 / 985, photos 625 / 977 -> 669 / 975. Pages in other scripts take longer because they are now
read with the right reader: web_lang 1898 / 1994 -> 2555 / 2766 (word F1 0.47 -> 0.86), Arabic-script pages 1698 / 1876 -> 2594 / 2931 (0.42 -> 0.67).

ms per image (decode excluded), 240 screenshots of `realdev` unless noted, ncnn CPU fp16,
peak memory of the whole process (all models loaded that the set needed), 18 Dec build with
the 8 MiB buffer cap.

| phone | threads | profile | p50 | mean | p95 | peak memory |
|---|---|---|---:|---:|---:|---:|
| Snapdragon 865 | 4, big cores | fast | 111 | 149 | 331 | 283 MB |
| Snapdragon 865 | 4, big cores | best | 204 | 256 | 559 | 352 MB |
| Snapdragon 865 | 4, big cores | fast, hard memes | 207 | 366 | 1211 | 382 MB |
| Snapdragon 845 | 8, all cores | fast | 190 | 278 | 715 | 340-360 MB |
| Snapdragon 845 | 8, all cores | best | 347-379 | 414-459 | 930 | 430-450 MB |
| Snapdragon 662 | 8, all cores | fast | 776 | 1128 | 3091 | 415 MB |
| Snapdragon 662 | 8, all cores | best | 1390 | 1703 | 4015 | 527 MB |

Thread layout (fast profile, p50): Snapdragon 865 177 ms with 8 threads on all cores vs 111 ms with
4 on the big cores; Snapdragon 845 190 vs 225 ms; Snapdragon 662 783 vs 1041 ms. Hence the rule in section 4.

Tensor G4 (8 GB; best profile, realdev, battery cooled to <= 36 C before each run,
20 Dec): rule default (4 workers on X4 + 3x A720, 4 detector threads) p50 376-389 ms; reader
workers pinned (`pin_workers`) 297-353 ms; pinned + 2 detector threads 279-288 ms (detector 55
vs 81-96 ms); all 8 cores 536 ms. Same F1 (0.7376) in every layout. The Tensor G4 is no faster than
the Snapdragon 845 with the rule default, and about 25 % faster with the probed layout. The Mali-G715 GPU
(`vulkan_det`) gives wrong boxes; int8 models are slower (readers) or lose accuracy on photos
(detector): see `docs/MODEL-CHANGES.md`, "Recent SoCs". With the performance hint (on by
default since 20 Dec) the Tensor G4 reads realdev at p50 210-222 ms with the default layout, about
45 % faster than the Snapdragon 845.

Memory before the buffer cap (17 Dec build, Snapdragon 845, 8 threads): best profile 1.28 GB on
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

- Handwritten Ukrainian (0.17), Japanese scene photos (0.54), curved or stylised Latin (0.64) and Arabic scene photos (0.72) are the weakest sets (`best`).
- Single digits that stand alone (line numbers, row numbers) often get no box, more so in `best` than in `fast`.
- Line ends on round objects, Cyrillic handwriting and lines with two scripts lose letters.
- On a Snapdragon 845 phone the best profile's median on screenshots is about 350 ms; fast is about 190 ms.
- Measured chips: Snapdragon 662, 845 and 865, Dimensity 6100+, Exynos 850, Tensor G4. Recent flagships (Snapdragon 8 Gen/Elite,
  Dimensity 9xxx, Exynos 2xxx) are not measured: use `probe_cpu_layout` there.
- Languages in Arabic script on real web pages (word F1): Urdu 0.72-0.89, Persian 0.74-0.82, Pashto 0.80-0.89, Uyghur 0.67; still weak are
  Sindhi (0.41-0.43), South Azerbaijani (0.44-0.67) and Western Punjabi. Photos of Nastaliq signs are not measured.
- Japanese text in vertical columns and single large characters are often missed.
- Letters seen from the side (`--side-text`) are read again only in Latin script. The numbers come from rendered images: about three of
  four words at 72 degrees; no real photos were measured. The numbers are from before `v6_small_rec_side` (26 Dec), which reads such text better.
- Chrome letters at steep angles are not found at all: the detector gives no box at any scale. A fine-tuned detector
  found more of them but lost on curved text (27 Dec, not shipped).
- `best` and `accurate` miss some low-contrast raised letters (tyres) that `fast` reads.
