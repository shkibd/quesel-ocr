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
| v5_packs_ip/ocr-* (7 scripts) | Apache-2.0 | PaddleOCR PP-OCRv5 mobile recognisers | converted to ncnn; squeeze-excite convolutions as InnerProduct; weights unchanged |
| textline_ori_x025 | Apache-2.0 | PaddleOCR PP-LCNet_x0_25_textline_ori | converted to ncnn; weights unchanged |
| tess/* (17 scripts) | Apache-2.0 | Tesseract tessdata_fast, https://github.com/tesseract-ocr/tessdata_fast | unchanged |
| ckb28_rec | Apache-2.0 | fine-tuned from the PaddleOCR PP-OCRv5 mobile Arabic recogniser | new weights, see below |
| script_cls_v2, script_cls_v4 | Apache-2.0 | trained for quesel-ocr | new models, see below |
| lex_ar_v1, lex_ckb_v1 | CC0-1.0 | built for quesel-ocr from HPLT 2.0 | new data, see below |

Data used to train or build the new models (not redistributed):

- Tatoeba sentences, CC BY 2.0 FR, https://tatoeba.org (script classifiers' synthetic text).
- Wikipedia (Sorani Kurdish and Arabic), CC BY-SA 4.0, Wikimedia Foundation and Wikipedia
  contributors, https://wikipedia.org (Kurdish reader's synthetic text).
- HPLT 2.0 cleaned data, CC0 1.0, https://hplt-project.org (word tables).
- Fonts: Noto and other Google Fonts families, SIL Open Font License 1.1 (rendering only).

Licence texts: `LICENSES/Apache-2.0.txt`, `LICENSES/CC0-1.0.txt`.
