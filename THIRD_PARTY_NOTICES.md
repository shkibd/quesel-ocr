# Third-party notices

## Libraries the engine links (not included in this repository)

`scripts/fetch_deps.sh` downloads them from their official releases.

| library | version | licence | source |
|---|---|---|---|
| ncnn | 20261020 | BSD-3-Clause | https://github.com/Tencent/ncnn |
| opencv-mobile | 4.14.0 (release v38) | Apache-2.0 | https://github.com/nihui/opencv-mobile |
| Tesseract (optional) | 5.5.1 | Apache-2.0 | https://github.com/tesseract-ocr/tesseract |
| Leptonica (optional) | 1.85.0 | BSD-2-Clause | https://github.com/DanBloomberg/leptonica |
| LLVM OpenMP runtime (static, from the Android NDK) | NDK r30 | Apache-2.0 with LLVM exception | https://github.com/llvm/llvm-project |

An app that links the engine must carry these libraries' notices.

## Models (release assets, not in git)

| models | licence | source | changes |
|---|---|---|---|
| v6_tiny_det_fg, v6_tiny_rec_fg, v6_small_det_fg, v6_small_rec_fg | Apache-2.0 | PaddleOCR PP-OCRv6 (PaddlePaddle Authors), https://github.com/PaddlePaddle/PaddleOCR | converted to ncnn; fast GELU in the graph; weights unchanged |
| v5_packs_ip/ocr-* (6 scripts) | Apache-2.0 | PaddleOCR PP-OCRv5 mobile recognisers | converted to ncnn; squeeze-excite convolutions as InnerProduct; weights unchanged |
| textline_ori_x025 | Apache-2.0 | PaddleOCR PP-LCNet_x0_25_textline_ori | converted to ncnn; weights unchanged |
| tess/* (8 scripts), tess_int/khmer, tess_vie, tess_devanagari | Apache-2.0 | Tesseract tessdata_fast, https://github.com/tesseract-ocr/tessdata_fast | unchanged |
| tess_int/* (8 other scripts) | Apache-2.0 | Tesseract tessdata_best, https://github.com/tesseract-ocr/tessdata_best | weights converted to integers |
| v6_small_rec_side_v3 | Apache-2.0 | fine-tuned from PaddleOCR PP-OCRv6 small recogniser | new weights, see below |
| cyrd_rec_v2 | Apache-2.0 | fine-tuned from PaddleOCR `cyrillic_PP-OCRv5_mobile_rec` | new weights, see below |
| latd_rec_v3 | Apache-2.0 | fine-tuned from PaddleOCR `latin_PP-OCRv5_mobile_rec` | new weights, see below |
| arx113_rec_v2 | Apache-2.0 | fine-tuned from the PaddleOCR PP-OCRv5 mobile Arabic recogniser | new weights, see below |
| lang_route_v3 | Apache-2.0 | new word table, see below | new data |
| ckb28_rec | Apache-2.0 | fine-tuned from the PaddleOCR PP-OCRv5 mobile Arabic recogniser | new weights, see below |
| script_cls_v5, script_cls_v6 | Apache-2.0 | trained for quesel-ocr | new models, see below |
| lex_ar_v1, lex_ckb_v1, word_table_v1 | CC0-1.0 | built for quesel-ocr from HPLT 2.0 | new data, see below |

Data used to train or build the new models (not redistributed):

- Tatoeba sentences, CC BY 2.0 FR, https://tatoeba.org (script classifiers' synthetic text,
  page-language word table, ordinary lines for v6_small_rec_side_v3).
- Wikipedia (Sorani Kurdish, Arabic, Persian, Urdu, Pashto, Sindhi, Uyghur and others), CC BY-SA 4.0,
  Wikimedia Foundation and Wikipedia contributors, https://wikipedia.org (synthetic text of the Kurdish
  reader and of arx113_rec_v2; word counts of the page-language table).
- HPLT 2.0 cleaned data, CC0 1.0, https://hplt-project.org (word tables; words of the synthetic text for cyrd_rec_v2,
  latd_rec_v3, v6_small_rec_side_v3 and the script classifiers).
- Photos from Open Images, CC BY 2.0, their authors on Flickr, https://storage.googleapis.com/openimages/web/index.html
  (backgrounds of synthetic text for cyrd_rec_v2, latd_rec_v3, v6_small_rec_side_v3 and the script classifiers; lines of
  photos for v6_small_rec_side_v3).
- Surroundings and surfaces from Poly Haven, CC0 1.0, https://polyhaven.com (rendered 3D lettering for v6_small_rec_side_v3).
- Fonts: Noto and other Google Fonts families, SIL Open Font License 1.1 or Apache-2.0 (rendering only).

Licence texts: `LICENSES/Apache-2.0.txt`, `LICENSES/CC0-1.0.txt`.
