# quesel-ocr

On-device OCR engine for Android phones: a C++17 library on ncnn (CPU, fp16 on ARMv8.2+),
arm64-v8a, API 28+. It finds text lines, picks the script of each line, reads it with a
matching reader and returns line and word boxes, for screenshots, web pages, documents,
photos and memes.

- Readers: PaddleOCR PP-OCRv6 (Latin, Chinese, Japanese), PP-OCRv5 per-script readers
  (accented Latin, Arabic, Cyrillic, Devanagari, Greek, Korean, Thai), a Sorani Kurdish reader, a
  reader for Persian, Urdu, Punjabi, Pashto, Sindhi and Uyghur, and optional Tesseract LSTM readers for 17 more scripts (Armenian, Bengali, Ethiopic,
  Georgian, Gujarati, Gurmukhi, Hebrew, Kannada, Khmer, Lao, Malayalam, Myanmar, Oriya, Sinhala,
  Tamil, Telugu, Tibetan), Vietnamese and Devanagari pages.
- Three tuned profiles: `fast` (weak phones, live capture), `best` (default), `accurate`
  (explicit "read harder").
- Models are downloaded on demand from this repository's GitHub releases; only about 6 MB
  is needed before the first read.
- Measured on phones with a Snapdragon 662 (4 GB RAM), 845 (8 GB) and 865 (12 GB), Dimensity 6100+,
  Exynos 850 and Tensor G4 (8 GB); screenshot medians from 111 ms (SD865, fast) to 1.4 s (SD662, best).

## Quick start

```sh
scripts/fetch_deps.sh                 # ncnn + opencv-mobile (add --tess for Tesseract)
engine/build_host.sh                  # test CLI + unit tests (needs a system OpenCV)
engine/build_android.sh               # arm64-v8a CLI and libquesel_ocr.a (needs the Android NDK)
scripts/fetch_models.py --repo shkibd/quesel-ocr --profile best --out models
engine/build-host/quesel_ocr_cli --images path/to/images --out results.jsonl \
    --profile engine/profiles/best.txt --model-root models
```

`ctest --test-dir engine/build-host` runs the unit tests.

## Using the library

```cpp
#include "quesel_ocr/quesel_ocr.h"

quesel_ocr::Options opts;
quesel_ocr::TessOptions tess;
std::string err = quesel_ocr::load_profile(profiles_dir + "/best.txt", model_root, &opts, &tess);
quesel_ocr::apply_device_defaults(&opts);      // threads and cores from the CPU layout
quesel_ocr::Engine engine;
err = engine.init(opts);

quesel_ocr::ImageResult r;                     // Bitmap.Config.ARGB_8888 pixels
err = engine.run_pixels(pixels, width, height, stride, quesel_ocr::PixelFormat::RGBA8888, &r);
for (const auto& line : r.lines)          // line.text (logical order), line.points (quad)
    for (const auto& w : line.words) {}   // word boxes
```

Every call returns an empty string on success or an error message. Read
`docs/INTEGRATION.md` before integrating: threading, memory (`Engine::trim()`), optional
models and `missing_models`, profiles, speed and memory per phone, known limits.

## Documentation

| file | what |
|---|---|
| `docs/INTEGRATION.md` | build, API, profiles, model files, speed and memory, limits |
| `models/README.md` | model release format and the download steps for an app |
| `docs/MODEL-CHANGES.md` | every change made to a stock model, every new model, with results |
| `engine/README.md` | every engine option and the design notes behind it |
| `THIRD_PARTY_NOTICES.md` | dependencies, model sources and their licences |

## Licence

The engine source code is licensed under the Apache License 2.0 (`LICENSE`). The models
have their own licences, listed per model in `models/manifest.json`, in each archive and in
`THIRD_PARTY_NOTICES.md` (Apache-2.0 and CC0-1.0).
