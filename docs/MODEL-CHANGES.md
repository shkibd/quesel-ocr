# Model changes

Every change made to a stock model, and every new model, shipped with quesel-ocr. Evaluation set
names (realdev, scene_*, ar_ext_*, ckb_ext_*, meme_hard, web_*, bench300, cts200, ...) refer to the
maintainers' evaluation sets, which are not published; scores are BOW_f1_image (word F1 per image).
`tools/...` and `data/...` paths refer to the maintainers' research repository, which is not
published; the public repository holds the engine, the profiles and the model release tooling.

Stock sources:
PP-OCRv6 tiny/small/medium detector and recogniser (official ONNX, converted to ncnn with pnnx)
and PP-OCRv5 mobile per-script recognisers (`models/v5_packs/ocr-*`, plus the converted
Telugu/Tamil PP-OCRv5 and Kannada PP-OCRv3 readers in `models/v5_packs_ip/ocr-*`). Weights of
the stock models are unchanged unless a section below says otherwise.

## 1. Fast GELU variants (`models/v6_*_fg/`)

- What: in the ncnn `.param` files of the v6 detector and recogniser, every `GELU` layer gets
  `0=1` (ncnn's fast GELU, the tanh approximation `0.5x(1+tanh(0.79788(x+0.044715x^3)))`)
  in place of the exact erf GELU. Weights (`.bin`) are byte-identical copies.
- Why: the erf GELU is one of the costliest element-wise ops on ARM CPUs; the tanh form uses
  ncnn's vectorised path.
- Effect: maximum activation error about 5e-4; parity against the stock reference stays PASS
  for text (same text, sub-pixel boxes) on `data/parity`. Dev F1 unchanged within noise.
- Reproduce: `sed 's/^\(GELU .*\)$/\1 0=1/'` on `det.ncnn.param` / `rec.ncnn.param`.

## 2. Script classifier (`models/script_cls/`, new model)

- What: a new small CNN that picks the script of a detected line, so the line goes to the
  matching PP-OCRv5 per-script reader. Classes: latin, han_kana, hangul, cyrillic, arabic,
  greek, thai, devanagari, other_symbol.
- Architecture: grayscale input, height 32, width up to 256 (aspect kept), small conv stack,
  global average + max pooling, linear head. 62,657 parameters, 6.4 MFLOPs, about 0.3 ms per
  line on one host core.
- Training: synthetic crops only. Text from Tatoeba (`data/corpora/sample.tsv`, CC BY 2.0 FR)
  rendered with Noto fonts (SIL OFL), heavy augmentation (backgrounds, polarity, outlines,
  rotation, shear, elastic warp, blur, JPEG, noise). 16,200 training crops, 2,250 held-out
  crops with disjoint text and fonts; 73.3% held-out accuracy (synthetic fonts are harder than
  real text; the page fast path covers the cases it gets wrong). No dev data used for
  training. Scripts: `tools/script_cls/{gen_data,train,eval_cls}.py`.
- Copy of the first version: `models/script_cls_v1/`.

## 2b. Script classifier v4 for new scripts (`models/script_cls_v4/`, new model)

- What: the 27-class new-script classifier (`--script-cls-new`) retrained so it works on real
  detector crops. v3 was trained on synthetic 32-px renders, but the classifier resizes a
  typical 669x39 detector crop to about 17 px high; v3 got 0.521 on held-out detector crops
  (Tamil lines mostly predicted as kana).
- Same architecture as v3 (95,199 parameters, 10.98 MFLOPs, same input 32x256), so speed is
  unchanged.
- Training data: 5,670 synthetic multi-script pages (27 classes, train text split and train
  fonts only), run through the engine's own detector with `--dump-crops`; each crop labelled
  by overlap with its GT line: 56,915 detector crops, mixed with the v3 synthetic and hard
  sets (145,625 crops). Fine-tuned from v3 with self-teacher distillation on the old 10
  classes, then a per-class final-logit scaling (sinhala 0.3, bengali 1.5, khmer 1.3,
  ethiopic 1.1) chosen with the validation pages and the dev table.
- Held-out detector crops: 0.755 overall, 0.886 on the 17 new classes (v3 0.521 / 0.496).
  Engine (best profile with `--cls-new-page-thresh 0.5`): 17 script-page sets mean
  BOW_f1_image 0.4476 -> 0.6987, dev and web unchanged (0.5756 -> 0.5758).
- Tools: `tools/script_cls/{gen_pages_train,build_det_crops,ncnn_to_checkpoint,
  blend_checkpoint,calibrate_new_classes}.py`; the v2 primary classifier is unchanged.

## 3. PP-OCRv5 per-script reader packs (`models/v5_packs/ocr-*`)

- What: stock PP-OCRv5 mobile recognisers (ncnn). Added `cfg.txt` and `dict.txt` generated
  from each pack's `rec.yml` (`tools/export_cfg.py`); the Arabic pack is marked `rec_rtl 1`.
  Weights unchanged.
- Engine side (not a model change): Arabic output is converted from visual to logical order,
  tatweel and harakat dropped, Arabic-Indic digits mapped to ASCII.

## 3b. v5 reader packs without the ncnn 1-D convolution path (`models/v5_packs_ip/ocr-*`)

- What: in each v5 pack's `rec.param`, the four 1x1 Convolution layers of the squeeze-excite
  blocks that receive the 1-D output of a global Pooling layer are rewritten as InnerProduct
  layers with the same weights (`tools/fix_conv1d.py`). `rec.bin`, `cfg.txt` and `dict.txt`
  are the stock files (symlinks).
- Why: ncnn ran those layers through its deprecated "Convolution 1d input compatibility path",
  printing a warning per call.
- Effect: identical text on 831/831 lines (40 screenshots, v5 latin); no measurable speed
  change on the SD845. Kept because it removes a deprecated path that later ncnn releases drop.

## 4. Text-line orientation classifiers (`models/textline_ori_x025/`, `models/textline_ori_x10/`, new models)

- What: stock PaddleOCR text-line orientation classifiers converted to ncnn,
  unchanged weights.  `PP-LCNet_x0_25_textline_ori` (0.96 MB, two classes
  0/180 degrees, reported 98.85% accuracy) and `PP-LCNet_x1_0_textline_ori`
  (6.7 MB ncnn weights), from the official PaddlePaddle Hugging Face repos
  `https://huggingface.co/PaddlePaddle/PP-LCNet_x0_25_textline_ori` and
  `.../PP-LCNet_x1_0_textline_ori`, Apache-2.0 per their model cards, in Paddle
  inference format.
- Preprocessing (from each model's `inference.yml`): BGR crop stretched to
  160x80 (no aspect preserved), x/255, per-channel mean 0.485/0.456/0.406 and
  std 0.229/0.224/0.225 in BGR channel order (the PaddleOCR convention), CHW.
  Classes: `0_degree` then `180_degree`.
- Conversion: Paddle inference -> ONNX with paddle2onnx 2.1.0, opset 14; ONNX ->
  ncnn with the pnnx 20261020 binary, `fp16=0` (fp32 weights), fixed
  `inputshape=[1,3,80,160]f32`.  `tools/ori_export.py` rebuilds both packs and
  writes `cfg.txt` (`ori_img_h`, `ori_img_w`, `ori_mean`, `ori_std`,
  `ori_scale`, `ori_num_classes`, `ori_input_blob`, `ori_output_blob`,
  `ori_classes`).  Files: `orient.ncnn.param/bin`, `inference.yml`, `cfg.txt`.
- ncnn vs ONNX Runtime (fp32) on 50 detected line crops from `data/dev`: same
  top class on 50/50 crops for both models; max |probability difference|
  1.8e-5 (x0_25) and 1.7e-6 (x1_0), well inside 1e-3.

## 11. Sorani Kurdish reader fine-tune (`models/ckb28_rec/`, new model; `models/ckb28_e1/` epoch-1 stand-in)

- What: the official PP-OCRv5 mobile Arabic recogniser (`arabic_PP-OCRv5_mobile_rec_pretrained.pdparams`,
  PaddleOCR v3.8.0, Apache-2.0) fine-tuned on synthetic Sorani Kurdish and Arabic lines. Same
  architecture (PPLCNetV3 0.95 + SVTR_LCNet, CTC head exported), same 747-line Arabic dictionary
  (all Sorani letters and the three digit sets were already in it), same `cfg.txt` as
  `models/v5_packs_ip/ocr-arabic`, so input size and speed per line are unchanged
  (`rec.bin` 7.5 MB).
- Data (all permissive): Wikipedia `ckb` and `ar` (snapshot 20231101, CC BY-SA 4.0, attribution
  Wikimedia Foundation / Wikipedia contributors), split by article into disjoint train and val;
  17 Google Fonts families, SIL OFL-1.1, each checked for every Sorani letter. 400k Sorani + 100k
  Arabic synthetic lines rendered with PIL+raqm (labels in visual order, see the kit README).
  `RazhanHameed/kurdish-ocr` (GPL-3.0) was not used. No real Kurdish image was used for training
  or selection.
- Training: Colab L4, 3 epochs (16,254 steps, 5 h 34 min), Adam 3e-4 cosine, warmup 0.2 epoch.
  Epoch chosen by synthetic Sorani val exact-line accuracy only: epoch 1 / 2 / 3 =
  0.744 / 0.825 / 0.841 (Arabic val 0.737 / 0.828 / 0.850; Sorani CER 0.057 / 0.037 / 0.034).
  Epoch 3 is `models/ckb28_rec` (checkpoint sha256 `d3144405...`). The training kit (configs, manifests with the sha256 of every asset) is kept by the maintainers.
- Not a replacement for `--rec-arabic`: as the Arabic reader on all lines the epoch-1 model dropped
  `scene_arabic` 0.6551 -> 0.4624 (it writes Sorani spellings such as U+06CC/U+06D5 into Arabic
  words). It is used only through the `--rec-ckb` page route (engine change, below).
- Engine route `--rec-ckb DIR [--ckb-min-lines N]` (default N=2): after all per-line reading, count
  the page's lines read by the `--rec-arabic` reader whose text contains a Sorani-only letter
  (U+0695, U+06B5, U+06CE, U+06C6, U+06D5). If the count is >= N, or >= 1 and at least a third of
  the page's Arabic-reader lines, re-read every Arabic-reader line on that page with the Kurdish
  reader (same crop, including a TTA/curved alternative if that was chosen) and keep its text,
  confidence and word boxes unless the result is empty. `--arabic-variant-norm` still runs after.
  Off = byte-identical output.
- Results (best profile, host, BOW_f1_image):
  - `data/ckb_practice` (30 synthetic Sorani pages from the held-out val text, tuning set):
    0.3773 off -> 0.9079 (epoch 1) -> 0.9232 (final); CER 0.232 -> 0.043. Fast profile 0.9211.
  - realdev, web_51nb, scene_arabic, meme_hard: byte-identical to the profile without the route
    (0 differences); the worker's run found 0 triggered pages on 29 non-Kurdish sets.
  - `scene_kurdish` final gate (run once, final model only): 0.3607 -> 0.3668 (CER 0.2250 ->
    0.2288); the route fired on 3 of 40 images (2 better, 1 worse). Most images there have fewer
    than 2 Arabic-script lines, and the main loss on that set is detection, not reading.
  - SD845 timing (binary 22a3d5a, fp16, mean of two interleaved rounds): ckb_practice best
    242 -> 336 ms mean (p50 224 -> 315), fast 207 -> 307 ms; the extra time is the second
    reading of the page's Arabic-script lines (rec stage 168 -> 257 ms). SD845 F1 0.370 -> 0.9246
    (best and fast). realdev best: text and boxes identical (0 differences), 408 vs 406 ms mean
    (noise).
- Adopted in the fast, best and accurate profiles.

## 12. Arabic/Sorani lexical tables (`models/lex_ar_v1/`, `models/lex_ckb_v1/`, new data)

- Purpose: word unigram + word bigram tables for the `--ar-space-fix` / `--ar-space-lex`
  corrector. Not used by the reader itself; output is unchanged unless `--ar-space-fix 1`
  and the matching `--ar-space-lex DIR` / `--ckb-space-lex DIR` are given.
- Source: HPLT 2.0 cleaned shards (`ara_Arab`, `ckb_Arab`), CC0 1.0 (public domain); counts
  built with `tools/lex_count.py` (top words/bigrams, bounded memory), tables packed by
  `tools/ar33_lex_build.py` (format in its docstring).
- `models/lex_ckb_v1/lex.bin`: 58,000 words, 92,000 bigrams, 1,941,166 bytes (i8
  log-probabilities, scale 4). Keys are folded with a shared Arabic/Sorani normalisation
  (أ/إ/آ→ا, ى/ی/ێ/ئ→ي, ة/ە→ه, ک→ك, ۆ/ؤ/ۇ/ۈ/ۋ→و, ڕ→ر, ڵ→ل, ZWNJ and tatweel dropped), because
  the HPLT Sorani shard is written in Arabic letter forms while the Kurdish reader emits
  Sorani letters.
- `models/lex_ar_v1/lex.bin`: 130,000 words, 175,000 bigrams, 3,759,563 bytes (i8
  log-probabilities, scale 4), built by the same tool from the HPLT 2.0 cleaned `ara_Arab`
  shard (1,173,349 documents; bounded-memory count, rare entries approximate). Not committed
  in git (models/ is gitignored). Build:
  `.venv/bin/python tools/ar33_lex_build.py --words third_party/dl/hplt/ara.words.tsv
  --bigrams third_party/dl/hplt/ara.bigrams.tsv --out models/lex_ar_v1 --top-words 130000
  --top-bigrams 175000`.
- Licence: HPLT 2.0 is CC0 1.0; each table directory carries a README with the source and
  build command. No other corpus or word list is used.

### 12b. Kurdish page rule from the word tables (ckb40, 19 Dec; engine change, `lex_ckb_v1` now shipped)

- Problem: `--rec-ckb` decided a page was Kurdish only from Sorani-only letters in the Arabic
  reader's text. On photos the Arabic reader almost never writes them (it writes HEH for AE,
  WAW/WAW WITH HAMZA for OE, ...), so the route fired on 4 of 150 KSTRV2 photos in
  `data/ckb_ext_a` (5 of 150 in `ckb_ext_b`). Forcing the route on every page showed the
  ceiling: ckb_ext_a 0.3836 -> 0.4963, but Arabic photos (ar_ext_a) 0.7421 -> 0.6192, so a page
  decision is needed.
- Change: `--ckb-route-lex DIR` adds a second page rule. Each Arabic-reader word is looked up
  in the Arabic (`--ar-space-lex`, `lex_ar_v1`) and Sorani (`lex_ckb_v1`) unigram tables with their
  shared normalisation; the page is Kurdish when the summed log-likelihood ratio over words known
  to either table is above 0 (a word known to one table only scores -18 on the other). The old
  letter rule still applies. Off = byte-identical output. Tables and reader are unchanged.
- Tuning (on `ckb_ext_a`, `ar_ext_a` and two new synthetic negative sets only): threshold
  -2/0/2/4 and unknown-word score -16/-18; 0 and -18 kept. A per-line choice on triggered pages
  and an extra character-based rule (Persian letters vs Arabic article/TEH MARBUTA) were tried and
  lost or added Arabic false triggers. New negative sets: `data/fa_practice`, `data/ur_practice`
  (30 synthetic pages each, Tatoeba Persian/Urdu sentences, CC BY 2.0 FR, rendered by
  `tools/faur_practice.py` with the `ckb_practice` renderer and OFL fonts). The Kurdish reader
  reads them better than the Arabic reader (forced route fa 0.7269 -> 0.7833, ur 0.3653 ->
  0.4213), so a trigger there is not a loss.
- Results, best profile, host (BOW_f1_image; pages triggered by the new rule in brackets):
  ckb_ext_a 0.3836 -> 0.4688 (81), ckb_ext_b 0.3807 -> 0.4506 (79), ar_ext_a 0.7421 -> 0.7421
  (0), ar_ext_b 0.7438 -> 0.7437 (1), fa_practice 0.7269 -> 0.7720 (24), ur_practice 0.3653 ->
  0.4109 (21); realdev (1 junk-icon page) and scene_japanese (1) unchanged to 4 decimals;
  scene_arabic, web_practice, web_51nb, meme_hard, documents, scene_latin, curved,
  handwriting x2, video, jp_ext_a, ckb_practice: no page triggered (identical). Held-out,
  scored only: bench300 0.7340 -> 0.7337 (5 pages), cts200 0.8285 -> 0.8280 (3 real Persian/Urdu
  screens; the Kurdish reader writes AE for HEH there).
- scene_kurdish final gate (run once, profiles, eval_dev): fast 0.3236 -> 0.3807, best
  0.3664 -> 0.4302, accurate 0.3780 -> 0.4624.
- SD845 (binary at this commit, best profile, fp16, two interleaved rounds): ckb_ext_a mean
  339 -> 378 ms (p50 312-323 -> 349, p95 585-590 -> 607-624), F1 on the phone 0.3857 -> 0.4741.
  Pages that do not trigger only pay the word lookups.
- SD662 (4 GB, same binary, fast profile, two interleaved rounds): ckb_ext_a mean
  1456-1465 -> 1660-1663 ms (+14 %; p50 1315-1333 -> 1513-1518, p95 2594-2641 -> 3089-3096),
  F1 on the phone 0.3866 -> 0.4711.
- Adopted in fast, best and accurate (`engine/profiles/*.txt`).

## Not model changes (engine behaviour that affects output)

- Word boxes: from the CTC greedy path, frame positions mapped through the crop homography.
- Line filters: `--min-conf`, `--min-conf-short` (base reader lines only), `--min-conf-routed`,
  `--filter-symbols`.
- Adaptive detector input (`--det-policy adaptive`): screenshots capped at long side 960,
  small photos upscaled to short side 960.
- Curved-line polygon strip unwarping (`--det-curved 1 --det-curved-ratio T`,
  `--det-curved-dual 0|1`, off by default): DB post-processing approximates each contour with `approxPolyDP`, offsets it
  as a polygon (`area * unclip_ratio / perimeter`, miter join), and marks a line curved
  when the expanded polygon has > 4 points and poly area / minAreaRect area < T (default
  0.78). Curved lines are unwarped into a flat strip whose height is the polygon's mean
  local height (mean distance between matched top/bottom points) from matching
  upper/lower boundary pairs resampled along the centreline arc length
  (N = 8..16), and word/char boxes map back through the per-segment homographies. Line
  boxes stay the 4-point minAreaRect quad (JSONL has four line corners). With
  `--det-curved-dual 1`, each curved line is also read as its flat quad crop with the
  same final reader and the higher-confidence reading (with its geometry) wins. Straight
  lines and `--det-curved 0` keep the existing quad and crop byte-for-byte.

- Screen/UI line segmentation (`--det-unclip-x`, `--det-valley-cut`,
  `--split-gaps`, `--prune-edges`, `--rejoin-frags`, all off by default):
  asymmetric unclip on long boxes; 1D valley cutting on the detector
  probability map before unclip; post-recognition CTC/ink gap splitting of a
  line into pieces with their own text/box/words; deterministic edge
  icon/divider pruning on flat-background crops; selective same-row re-join by
  detector contour group.  Chosen UI profile: `--split-gaps 1 --prune-edges 1
  --rejoin-frags 1` (web_51nb BOW_f1_image 0.6678 -> 0.6835, web_practice
  0.5842 -> 0.5881, dev 10 + meme_hard within -0.0006).  `tools/web_capture.py`
  now strips Unicode private-use glyphs (U+E000-U+F8FF, U+F0000-U+FFFFD) from
  GT text and marks their boxes illegible.


- Page script prior (`--page-prior 1`, on in every profile): when confident long lines are
  dominated by a non-base script S, uncertain lines, `other_symbol` lines and short Latin lines
  also get S's reader as a candidate (the usual confidence x script-share pick decides); not
  applied when the base reader already reads a confident line of S well. scene_arabic
  BOW_f1_image 0.6246 -> 0.6551 on host; other subsets unchanged. Details in
  `engine/README.md` (`--page-prior`).
- Second cascade reader (`--cascade-rec2 DIR --cascade2-margin F --cascade2-revive F`, off by
  default): an optional third reading (e.g. PP-OCRv6_manga rec) for lines the cascade did not
  settle. Not used in any profile (accurate +0.0008 F1 for about 2x time on the SD845).
- Recognition scheduler (`--sched stream`, default; `--sched legacy` keeps the old batch
  order): one shared queue for base reads, cascade re-reads and TTA re-reads, with per-line
  chains so a line's re-read starts as soon as its base read finishes. Output is identical;
  SD845 realdev best p95 798 -> 662 ms.
- Re-read gates (`--cascade-gate any|all|mean|minp|margin`, `--cascade-minp-below F`,
  `--tta-gate mean|minp|margin`, `--tta-gate-below F`): the decoder also reports the lowest
  per-character probability and the smallest top-1/top-2 margin of a line. The best profile
  re-reads a line with the cascade reader when its mean confidence < 0.95 OR its lowest
  character probability < 0.575, and runs TTA only when the top-1/top-2 margin < 0.238. Dev
  mean BOW_f1_image 0.5690 -> 0.5731, web_51nb +0.020.
- Recognition rescue re-reads (`--tall-restack 1`, `--invert-reread 1`, off by default;
  `--rescue-min-conf F`): after all per-line chains, a low-confidence tall crop (pre-rotation
  height/width >= 1.5) is rotated back to its upright column, cut into character cells at
  ink valleys of the row projection (DP with cell heights near the column width; near-square
  fallback) and restacked left to right on one row, which is read by the current reader and
  the cascade readers; the more confident reading wins and its word/char boxes map each
  character back to its cell.  A low-confidence crop with a dark or saturated background is
  re-read inverted and/or grey contrast-stretched by the same reader and the more confident
  reading wins.  `--rescue-min-conf` replaces the line filters for rescued lines (0 = the
  normal filters); `--rescue-min-conf-arabic` is the variant for lines rescued
  from an Arabic-reader reading (0 = normal filters).  Options are documented in
  `engine/README.md`; off = byte-identical output.  Host best profile: jp_ext_a
  0.4631 -> 0.4659, jp_ext_b 0.5132 -> 0.5168, scene_japanese 0.4877 -> 0.4918;
  the 10 dev subsets, meme_hard and web_practice stay within -0.0012
  (scene_arabic +0.0022, scene_kurdish +0.0090).
- Faster screen line segmentation (segfast27): the seg26 analysis computes crop statistics
  once per crop and shares edge features; output is byte-identical (26 host runs), segmentation
  time 36.2 -> 3.9 ms/image on web_practice.
- Photo detector (`--det-photo DIR`, accurate profile only): images that are not screenshot-like
  (aspect < `--max-aspect`, 1.6) are detected with PP-OCRv6 small det (`models/v6_small_det_fg`,
  fast GELU as in section 1) instead of tiny; screenshots keep tiny and are byte-identical.
  Host, 11 dev sets, accurate profile: 0.5989 -> 0.6046 (curved 0.5345 -> 0.5793, scene_japanese
  0.4887 -> 0.5211, scene_latin 0.7063 -> 0.7260, meme_hard 0.8879 -> 0.8911; documents
  0.8429 -> 0.8325, handwriting_english 0.6593 -> 0.6484). Small det everywhere scored 0.6056
  but lost on web screenshots (0.7369 -> 0.7288). Lower small-det input sizes lose the gain
  (long side 768: meme_hard 0.835).
- Right-to-left text order (bug fix, engine only): the Arabic-script readers emit visual
  left-to-right text, which the engine reorders to logical order. Arabic-Indic digits were
  treated as letters, so numbers came out reversed ("1300" -> "0031", "1994" -> "4991").
  Reordering now follows the Unicode bidi rules: Latin and number runs keep their order;
  space-separated numbers in Arabic text are separate runs; a sign (`%`, `$`) attaches to a
  number only after a Latin word or at the line start (W2/W5). An Arabic letter followed by a
  Latin letter or digit, or a Latin letter followed by an Arabic letter, becomes two words
  ("متر2" -> "متر 2"); a digit followed by an Arabic letter stays one word (Kurdish suffixes,
  "1994دا"). Word boxes of right-to-left lines now get their texts in bidi order (Latin
  runs inside Arabic lines were mapped to the wrong boxes); Tesseract right-to-left words are
  sorted by box position. Lines without a right-to-left letter keep the reader's order.
  Host, best profile: scene_arabic 0.6551 -> 0.6617, ckb_practice 0.9232 (CER 0.0426 ->
  0.0411), realdev 0.7369 -> 0.7373; other dev sets within 0.0003. SD845: scene_arabic
  0.6332 -> 0.6395, realdev 0.7373 -> 0.7376.
- Arabic/Sorani space-only corrector (`--ar-space-fix 1`, off by default; `--ar-space-lex DIR`,
  `--ckb-space-lex DIR`): may only insert/delete ASCII spaces between Arabic-script letters on
  lines read by `--rec-arabic` / `--rec-ckb` (and on Arabic-reader lines that contain Sorani-only
  letters, which uses the Sorani table). Evidence per boundary: the per-frame space-class
  posterior kept by the CTC decoder (`RecFrame::space_p`), the inter-peak frame gap, and a
  column projection of the Otsu-binarised middle 50 % band of the crop; the first letter's
  joining class decides whether an unbroken baseline vetoes a space. With a lexicon a
  unigram+bigram Viterbi runs over the space-stripped span, centred on the line's median visual
  score, with a per-edit margin so the reader's decision is kept unless the words clearly
  disagree; one-letter words are blocked except و (and ب/ل in Sorani). Word boxes are rebuilt
  from the corrected spaces. Defaults: `--ar-space-ins 1.0 --ar-space-del -1.0
  --ar-space-lex-margin 1.0 --ar-space-lex-uni 0.35 --ar-space-lex-bi 0.25
  --ar-space-lex-oov -14 --ar-space-lex-oov-len 1.0`.
- Measured (best profile, host, `--ar-space-fix 1 --ar-space-lex models/lex_ar_v1
  --ar-space-lex-margin 2.5`): `ar_ext_a` 0.7348 -> 0.7421 (+0.0073, word_e2e 0.6522 ->
  0.6571; margin 2.0 gives 0.7422), `ar_ext_b` 0.7401 -> 0.7430 (word_e2e 0.6531 -> 0.6556),
  `scene_arabic` 0.6617 -> 0.6694 (word_e2e 0.5650 -> 0.5714). `jp_err` ar_ext_a: merged
  0.052 -> 0.039, split 0.046 -> 0.049. Tuning grid on ar_ext_a (margin 1.0/1.5/2.0/2.5/3.0):
  0.7387 / 0.7411 / 0.7422 / 0.7421 / 0.7389.
- The CKB table (`models/lex_ckb_v1`): ckb_ext_a 0.3824 -> 0.3861 (16 spaces inserted, 5
  deleted; +0.0037 F1, word_e2e 0.2833 -> 0.2864), ckb_ext_b 0.3776 -> 0.3777 (word_e2e
  -0.0016), but it loses the `scene_kurdish` final gate (0.3664 -> 0.3619, -0.0045 > 0.002),
  so it is experimental and not in the recommended setting. The Arabic table does not change
  Kurdish-reader lines: those use the CKB table only with `--ckb-space-lex`, otherwise the
  no-lexicon thresholds (scene_kurdish `--ar-space-fix 1` 0.3660, -0.0004).

- Arabic crop padding (`--ar-crop-pad-y/x F`) and co-linear word-box merging
  (`--ar-merge-boxes 1`) are implemented and default off, but both lose on the tune sets and
  are not recommended: ar_ext_a 0.7348 -> 0.6800 (pad-y 0.2, pad-x 0.06), -> 0.7147 (pad-y
  0.05), -> 0.7304 (merge). The padding shrinks the text in the fixed 48-px reader input.

## fp16 on the phone (18 Dec, `--fp32-models`)

Phone (ARM fp16 arithmetic) and host (x86) (fp32; x86 ncnn has no fp16 arithmetic) agree within
0.004 F1 on most sets, but `scene_arabic` read 0.6395 on both phones vs 0.6617 on the host (x86).
`--fp32-models` (new, default empty) keeps named model directories in fp32. Snapdragon 865 (12 GB),
best profile, 4 workers on the big cores , F1 / p50 ms:

| fp32 models | scene_arabic (40, tuned on) | ar_ext_a (189, never tuned on) |
|---|---|---|
| none (all fp16) | 0.6395 / 184 | 0.7311 / 165 |
| ocr-arabic | 0.6457 / 193 | 0.7320 / 210 |
| v6_tiny_det_fg | 0.6551 / 228 | 0.7336 / 235 |
| v6_tiny_det_fg, ocr-arabic | 0.6595 / 253 | 0.7352 / 283 |
| script classifiers, orientation, v6 tiny/small readers (each alone) | 0.6395-0.6406 | - |
| host (x86) fp32 | 0.6617 | 0.7348 |

Detector in fp32 on other sets: hard memes 0.8829 -> 0.8811 (p50 472 -> 554), realdev
0.7376 -> 0.7376 (209 -> 229), scene_latin 0.7039 -> 0.7029 (198 -> 280), scene_japanese
0.4915 -> 0.4889 (935 -> 1008).

Conclusion: the true fp16 cost on Arabic is ~0.004 (ar_ext_a); the 0.022 gap on scene_arabic
is mostly that set's choices having been tuned on host (x86) (fp32) output. Keeping models in fp32
costs 45-120 ms per photo and does not help other sets, so nothing is listed by default.

## Phone measurements of engine settings (18-19 Dec)

Interleaved runs (A B B A), best profile, master binaries; output text and boxes identical
between the variants of each test unless F1 is given. Mean / p50 ms per image.

- **Output head of v6 small (head22, `tools/head22_bench.cpp`, fp16):** Gemm + Softmax is
  11-15 % of a line's time on the SD865 (1 and 4 concurrent big-core extractors) and 10-12 %
  on the SD845 (1 and 8 extractors). A script-sliced head or a Softmax-free decode would save at
  most that share; not built.
- **`--cascade-threads 1` vs the profile's 2** (identical output): SD845 scene_japanese 2160 ->
  2009 (-7 %), documents 1269 -> 1239, meme_hard 1148 -> 1154; SD662 scene_japanese 8292
  -> 8347, documents 4951 -> 5109 (p50 3460 -> 3866). Mixed by device; the profile keeps 2.
  SD865 (4 big-core workers, 19 Dec): scene_japanese 1009 -> 823 (-18 %, p95 1973 -> 1540),
  documents 605 -> 552 (-9 %), meme_hard 603 -> 599 (p95 -6 %). The best and accurate profiles
  use 1 since 19 Dec (the SD662, where 2 is 1-3 % faster, should use the fast profile anyway).
- **INT8 attention in v6 small (int835, `--int8-models v6_small_rec_fg`) on the SD865:**
  active (output differs on 341/1677 Japanese lines) but no faster: scene_japanese 1009 ->
  1022, documents 605 -> 614, meme_hard 603 -> 646. Stays off; the option remains for later
  int8 models.
- **`--rec-omp-blocktime 0`** (eng35; reader nets only, OpenMP spin off): SD845 scene_japanese
  2095 -> 2506 (+20 %), documents 1240 -> 1389 (+12 %). Keep the default (-1, ncnn's 20 ms).
- **Phone cost of the ar33/jp32b options (SD845):**

  | set | options | F1 | mean ms | p95 ms |
  |---|---|---|---|---|
  | scene_arabic | off | 0.6395 | 400 | 620 |
  | scene_arabic | ar33 only | 0.6526 | 400 | 596 |
  | scene_arabic | ar33 + jp32b | 0.6543 | 455 | 936 |
  | scene_japanese | off | 0.4926 | 2140 | 3928 |
  | scene_japanese | ar33 + jp32b | 0.4957 | 2223 | 4302 |
  | meme_hard | off | 0.8827 | 1222 | 3013 |
  | meme_hard | ar33 + jp32b | 0.8828 | 1289 | 3078 |

  The ar33 spacing corrector is free on the phone and gains more there (+0.013) than on the
  host (x86) (+0.008). The jp32b re-reads run as one extra pass after all line chains, which adds
  a barrier and a round of reads: +4 % (Japanese), +5 % (memes), +14 % mean / +50 % p95
  (Arabic) for +0.003 on Japanese only.
