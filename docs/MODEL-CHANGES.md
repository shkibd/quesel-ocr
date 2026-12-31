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
- Weak kana guesses (`--kana-top1-evidence 1`, all profiles since 20 Dec): a line classified
  kana below `--cls-top2-thresh` on a non-Japanese page with no confident kana line goes to its
  top-2 script's reader instead of the kana reader (v6 small). Host dev subsets within
  -0.0007, scene_kurdish within -0.0002; realdev p95 on the Snapdragon 865 581 -> 520-524 ms,
  Snapdragon 662 3128 -> 2913-2923 ms (engine README).
- Confident base lines are not new-script evidence (`--new-script-base-veto 0.95`, all
  profiles since 20 Dec): see the engine README. Host: dev, jp_ext_a and the 17 script_pages
  sets within -0.0002 on every profile, scene_kurdish unchanged. Realdev p95 on the
  Snapdragon 865 511-529 -> 478 ms, Snapdragon 662 2909-2949 -> 2867-2895 ms.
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
  settle. Not used in any profile (accurate +0.0008 F1 for about 2x time on the Snapdragon 845).
- Recognition scheduler (since 29 Dec the only one; the old batch order was removed): one shared queue for base reads, cascade re-reads and TTA re-reads, with per-line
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
## Recent SoCs: Tensor G4 (20 Dec, no model shipped)

Tensor G4 phone: Tensor G4 (cpu0-3 Cortex-A520 capacity 191, cpu4-6 A720 741, cpu7 X4 1024; i8mm,
bf16, SVE2, dotprod), Mali-G715, 8 GB, Android 17. Best profile, realdev 240, each run started
with the battery at <= 36 C, A/B runs interleaved (unguarded runs drifted 331 -> 411 ms p50 as
the phone warmed).

- **Thread layout** (identical output, F1 0.7376 everywhere): rule default 376-389 ms p50;
  `--pin-workers 1` 297-353 ms (reader 205-234 vs 272-285 ms); pinned + `--threads 2` 279-288
  ms (detector 55-57 vs 81-96 ms); pinned + 3 threads 291-303; pinned + 1 thread 318-332; all
  8 cores 536, 6 workers on all cores 516, 3 big-core workers 437. The same changes on other
  phones (realdev, two interleaved rounds): pinning on the Snapdragon 845 p50 384/390 vs 382/384, p95
  1028/1013 vs 856/852; on the Snapdragon 662 (fast) 790/777 vs 759/769; 3 detector threads on
  the Snapdragon 845 399/409 vs 386/394 (2 threads 410/423), on the Snapdragon 662 816/824 vs 773/765.
  Hence no new static rule but the first-launch probe `probe_cpu_layout` (engine README).
- **GPU (Mali-G715, ncnn Vulkan):** `--vulkan-det 1` gives wrong detections (139 cascade
  re-reads per image, 2.3 s per image); with `--vulkan-rec 1` too, 8 s per image. Matches
  ncnn issue #7054 (Mali-G715 driver, fp16). GPU stays off.
- **INT8 readers (rejected):** full `ncnn2table` (kl, the 950 int835 line crops) +
  `ncnn2int8` of `v6_tiny_rec_fg` and `v5_packs_ip/ocr-latin`: on the Tensor G4 *slower* (reader
  stage 457-475 vs 272-283 ms, p95 1.6 s), host F1 realdev 0.7373 -> 0.7361, scene_latin
  0.7076 -> 0.7024 (-0.0052), documents 0.8364 -> 0.8452. ncnn's int8 path on variable-width
  line crops does not pay off even with i8mm.
- **INT8 detector (rejected):** `v6_tiny_det_fg` calibrated on 210 pages resized to the
  detector input (realdev 60, web_practice 30, meme_synth 30, documents 25, scene_latin 25,
  jp_ext_a 20, ar_ext_a 20; ImageNet mean/std, BGR, kl). Detector 85-87 vs 93-98 ms on the
  Tensor G4 (-10 %), host F1 realdev +0.0004 but scene_latin -0.0161, scene_arabic -0.0123,
  curved -0.0357, documents -0.0043. Not worth a mixed-precision search for 10 %.
- **ncnn2int8 bug (ncnn 20261020):** the written .param drops `Reshape` params 12/13
  (`12=0 13=0` become the default 233), which breaks the detector's squeeze-excitation blocks
  (0 lines). Re-adding them restores the output (`sed -E 's/^(Reshape +[^ ]+ +1 1 [^ ]+ [^ ]+)
  /\1 12=0 13=0 /'`). The readers have no such Reshape. Tool to compare float and int8
  detector maps: `tools/det_int8_sens.cpp` (mean abs difference and IoU at 0.3 on pre-resized
  pages; full int8 IoU 0.916).
- **CPU clocks: Android performance hint (`opts.perf_hint`, on by default, 20 Dec).** After
  a few seconds idle a read was 35-55 % slower on the Tensor G4 (realdev40 with `--gap-ms 3000`:
  det_pre 9 -> 45 ms, detector 53 -> 100 ms, readers 202 -> 260 ms): the scheduler raises a
  thread's clock only as its load history grows, and a command-line process gets no touch boost.
  Warming the CPU first did not help (busy-spin or memory streaming for 50-200 ms on the
  fastest cores: p50 383-432 vs 405-426 ms). An ADPF session (`APerformanceHint`, API 33+,
  looked up with dlsym) over the engine's own threads, target 33 ms, the actual duration
  reported after each run, fixed it (numbers below: session only, `--perf-hint 1`). Tensor G4 phone, default layout, two interleaved rounds, F1 0.7376
  in every run: cold realdev40 p50 468/525 -> 279/274 ms (p95 758/780 -> 584/525); warm full
  realdev p50 375/337 -> 210/222 ms (readers 278/252 -> 165/176 ms). With the hint the default
  layout beats the probed one (pinned + 2 threads: warm 262/279 ms, cold 279/272 ms), so the
  probe, which times with the hint on, keeps the default on the Tensor G4. The Tensor G4 power HAL
  drops a session's boost when no report arrives for target x StaleTimeFactor (5 x 33 ms),
  shorter than a read, so a heartbeat thread now reports the elapsed time every 50 ms during a
  run (`perf_hint_tick_ms`), and the default mode 2 also sends `notifyWorkloadSpike` (API 36+)
  at the start of each run. Cold realdev40 p50 (sweeps 13 and 15, two rounds each): off
  498/501; session only 285/297 and 291/320; target 100 ms 278/282; + heartbeat 258/269;
  + heartbeat + spike 248/252 and 261/266 (default). Warm back-to-back runs depend more on the
  phone's temperature than on the mode (the second of two full-set runs is ~280 ms whichever
  mode it uses, the first ~217 ms). Output identical in every mode (`rt25_compare`
  differences=0, F1 0.7376). The Snapdragon 845 (Android 12L) and
  the Snapdragon 662 (Android 16 GSI on the original vendor image) return no session
  (`perf hint: createSession failed`, printed once): there the hint is a no-op and timings are
  unchanged (Snapdragon 845 realdev40 p50 402 ms; SD662 fast 850-877 vs 852-896 ms). Which phones support
  it: Tensor phones, recent Exynos,
  Snapdragon and Dimensity flagships; not old vendor images. Code: `engine/src/perf_hint.cpp`.

## Snapdragon 662 / 865 checks (20 Dec, no model shipped)

Snapdragon 662, Snapdragon 662: 4x A73 + 4x A53, CPU features `fp asimd ... crc32` only (no fp16
arithmetic, no dot product), Adreno 610. Final 20 Dec build, fast profile, realdev40 p50 (two
rounds, order swapped; detector / reader stage medians):

| variant | p50 | detector | readers |
|---|---:|---:|---:|
| default (4 detector threads, all cores) | 857-883 | 366 | 452-498 |
| `--fp16 0` | 887-889 | 366 | 492-495 |
| `--vulkan-det 1` (Adreno 610) | 1231-1244 | 826-827 | 413-421 |
| `--big-cores 1` (detector and readers on the A73s) | 1096-1119 | 468 | 660-675 |
| `--big-cores 1 --pin-workers 1` (readers over all cores) | 957-977 | 463-467 | 471-477 |
| `--threads 6` / `--threads 8` | 894-905 / 885-905 | 385-397 | 465-484 |
| int8 detector (`--int8-force 1`, the Tensor G4 PTQ model) | 849-863 | 336 | 476-482 |
| int8 readers (v6 tiny + v5 Latin) | 3507-3547 | 369-373 | 2960-2987 |

- Without fp16 arithmetic ncnn already computes in fp32, so `--fp16 0` changes nothing; the
  detector is 5x the Snapdragon 845's (366 vs 70 ms), the readers 1.6x.
- ncnn's int8 path without dot product is 6x slower for the line readers; the int8 detector is
  8 % faster but finds fewer lines (660 vs 682 on realdev40) and lost 0.016 on scene_latin on
  the host: neither is used.
- The slow tail (p95 3.1 s) is routing, not the detector: pages that leave the base fast path
  read every line with a v5 reader (4x the v6 tiny reader per line). Causes and fixes:
  `--kana-top1-evidence` (above), `--new-script-base-veto` (engine README) and, for weak
  phones only, `--route-keep-conf 0.9 --route-keep-conf-other 0.97`: realdev p95 3009 ->
  2193-2503 ms, mean 1139 -> 1022 ms (round 2), host fast dev MEAN 0.5162 -> 0.5111
  (scene_latin -0.007, scene_japanese -0.006); `--route-keep-conf 0.9` alone: p95 2850-3031,
  MEAN 0.5139. A per-SoC choice for the app, not a default.

Snapdragon 865, Snapdragon 865 (Android 14): the performance hint gets a session but changes
nothing (realdev40 warm 227/219 vs 231/225 ms, after 3 s idle 248/251 vs 244/256 ms: the
detector only goes 38 -> 56 ms after idle). `probe_cpu_layout` kept the default twice (9-10 s;
pin 191-195, all cores 268-335 ms on the probe page); realdev p50 211-215 ms.

## Phone screenshots (scr21, 21 Dec; engine change, on in all three profiles)

Problem (found in quesel): quesel reads the whole screen, e.g. 1080x2400. The adaptive policy
caps the long side at 960, so a 20:9 screenshot reaches the detector 432 px wide. Stylised text
inside a picture on the screen (memes, ads) is then too small and is missed. quesel's old
pipeline detected at long side 1600 (720 px wide) and found more of it.

Test set `data/meme_scr` (not in the repo): the 120 meme_hard images pasted at width 1080 into
1080x2400 frames of colour (18,18,18), ground truth shifted. Host BOW_f1_image:

| variant (best profile unless noted) | meme_scr | web_practice | other effects |
|---|---:|---:|---|
| current (long cap 960) | 0.7905 | 0.5919 | |
| minimum width 540 | 0.8586 (s540 run) | -0.0044 | handwriting_english -0.0026 |
| minimum width 720 | 0.8860 | -0.0083 | detector 186 -> 372 ms (host) |
| band cut + scale-up of the cut page, all images | 0.8858 | | script_pages swing +-0.05 (tibetan -0.054, kannada -0.047), scene_arabic -0.009 |
| second detector pass where the probability map has uncovered mass | +0.037 | -0.002 | realdev -0.003 |
| portrait band cut (same scale) + width 600, aspect >= 1.6 | +0.078 | -0.0005 | handwriting_english -0.0039, scene_japanese -0.0025 |
| same, aspect >= 1.9 | | | handwriting_english -0.0051 best / -0.0132 fast (two tall 945x2048 photos) |
| **shipped: same + width only with a uniform band of 32+ rows** | **0.8685 (+0.0780)** | **+0.0007** | realdev +0.0009, all other sets 0.0000 |

A colour-count test for "photo inside a screenshot" could not separate memes from web pages
and was dropped. The uniform-band test works because screenshots have flat areas (letterbox,
app background) and camera photos do not.

Shipped options (engine README, "Phone screenshots"): `--det-collapse-bands 32` cuts uniform row
runs to 16 rows before detection on portrait screenshot-like pages (the cut page keeps the uncut
page's scale; boxes are mapped back), `--screen-min-short 600 --screen-min-aspect 1.9` sets the
minimum detector width, `--screen-min-bands 1` applies it only when a band was found.

Final gate (all 30 sets, against the b0c829d profiles; every set not listed is unchanged to
four decimals, scene_kurdish included):

| profile | realdev | web_practice | meme_scr |
|---|---:|---:|---:|
| fast | 0.7331 -> 0.7320 (-0.0011) | 0.5782 -> 0.5798 (+0.0016) | 0.7766 -> 0.8534 (+0.0768) |
| best | 0.7371 -> 0.7380 (+0.0009) | 0.5919 -> 0.5926 (+0.0007) | 0.7905 -> 0.8685 (+0.0780) |
| accurate | 0.7382 -> 0.7386 (+0.0004) | 0.5982 -> 0.5980 (-0.0002) | 0.7946 -> 0.8733 (+0.0787) |

Phone times, p50 ms (two rounds, order b f f b; b = without, f = with the options):

| phone, profile | realdev (240) | web_practice (44) | meme_scr (120) |
|---|---|---|---|
| Tensor G4, best | 258/273 -> 247/260 | 594/602 -> 618/644 | 322/383 -> 428/457 |
| Tensor G4, fast | 145/154 -> 141/148 | 331/381 -> 419/430 | 191/215 -> 221/226 |
| Snapdragon 845, best | 420/427 -> 398/405 | 835/888 -> 911/939 | 504/539 -> 655/662 |
| Snapdragon 662, fast | 811/813 -> 747/754 | 2274/2282 -> 2520/2527 | 1168/1203 -> 1427/1495 |
| Snapdragon 865, best | 206/208 -> 195 | 430/452 -> 470/472 | 252/278 -> 409/410 |
| Dimensity 6100+, best | 370/372 -> 347/350 | 935/936 -> 969/973 | 573/574 -> 870 |
| Dimensity 6100+, fast | 214 -> 202 | 574/578 -> 594/595 | 298/299 -> 315/317 |
| Exynos 850, fast | 386-391 -> 360-364 | 955/977 -> 1119/1123 | 521/536 -> 569 |

p95 on the later three: Snapdragon 865 realdev 470/459 -> 498/497 ms, web 1.37 -> 1.16-1.20 s;
Dimensity 6100+ best realdev 1.01 -> 1.08 s, web 3.08 -> 2.71 s; Exynos 850 realdev 1.18 ->
0.98 s (detector 194 -> 121 ms).

- realdev gets faster on every phone: its portrait screenshots lose their blank bands before
  detection (Snapdragon 662 detector 375 -> 235 ms, p95 3.0 -> 2.3 s).
- web pages cost 3-25 % more at p50 (wider detector input); on the Snapdragon 662 the p95 drops
  (9.2 -> 7.8 s) because the wider input finds whole lines instead of fragments.
- meme screenshots cost 15-35 % more, almost all in the readers: more text is found and read
  (recall 0.616 -> 0.688 fast, 0.644 -> 0.721 best; word end-to-end F1 0.54 -> 0.72 fast).
  The detector time is unchanged (the cut removes the frame, the width adds it back).

## Pictures inside screenshots (blk21, 21 Dec; engine change, on in all three profiles)

Problem: after the "Phone screenshots" change, two screen layouts still lost most of their text.

- A picture shown small inside a portrait screenshot (a chat thumbnail, a quoted post). The page
  is detected 600 px wide, so a 560 px picture in a 1080 px screenshot reaches the detector at
  about half its size, and its text is too small to find.
- Landscape screen captures (2400x1080, a phone held sideways, tablets). The portrait-only rules
  did not apply, so the page was capped at long side 960 (text at 0.4x).

Test sets (the screen suite, `tools/make_screen_suite.py`, 190 images per layout built from 11
dev sources, ground truth moved and scaled with the picture; `data/scr/*`, not in the repo):
`native` (the picture alone), `p_fhd_dark` / `p_fhd_feed` / `p_fhd_blur` / `p_hd_dark` /
`p_qhd_dark` / `p_fhd_dark_jpg` (portrait screens of 720-1440 px), `p_fhd_thumb` (chat
thumbnail, picture fitted into 560x560), `l_fhd_dark` (landscape 2400x1080), `t_tab_dark`
(tablet), and two harder layouts added as standing gates: `p_fhd_reshare` (half-size JPEG q45
picture in a q80 screenshot, a re-shared screenshot) and `p_fhd_small` (picture fitted into
420x420 inside an outlined card on a white page).

Two options, both only for screenshot-like pages (aspect >= 1.6):

- `--screen-landscape 1`: landscape pages also get the 600 px minimum short side, but only when
  their height is at least 600 (a screen capture). Smaller wide images, such as the 440x1024
  script page crops, keep the plain policy: applying it to them swung those sets by +-0.07.
- `--screen-blocks KPX` (with `--screen-block-max-ratio F`, `--screen-block-gain G`): an XY cut of
  the page on uniform runs of 16+ pixels (depth 6, full resolution) finds rectangular blocks. A
  block is a picture when its most common colour differs from the pixel just outside it, or when
  45 % or more of it is ink. Blocks of at least 96x96 and at most 90 % of the page are detected
  again at their own scale, min(F, the policy ratio of the block alone), limited to KPX thousand
  pixels, when that scale is at least G (1.4) times the page's. At most two blocks; their
  detections replace the page detections centred inside them.

Host BOW_f1_image, best profile (base = the "Phone screenshots" profiles):

| variant | p_fhd_thumb | l_fhd_dark | meme_scr | realdev | p_fhd_feed | web_practice |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.2776 | 0.4994 | 0.8685 | 0.7380 | 0.7510 | 0.5926 |
| landscape only | | 0.6033 | | | | |
| blocks 1000 kpx, max ratio 2.0 | 0.5592 | 0.7101 | 0.8804 | 0.7319 | 0.7538 | 0.5927 |
| same, gain 2.0 | 0.5454 | 0.6253 | 0.8760 | 0.7371 | | 0.5926 |
| same, max ratio 1.4 | 0.5511 | 0.7102 | 0.8800 | 0.7319 | | |
| **shipped: max ratio 1.0** | **0.5264** | **0.6999** | **0.8797** | **0.7316** | **0.7546** | **0.5943** |

Max ratio 1.0 (never upscale a block) gives up 0.03 on thumbnails against 2.0 but halves the
block detector cost: on the Exynos 850 a 2.0 block costs about 410 ms (1 Mpx), a 1.0 block
about 115 ms. The fast profile uses a 600 kpx budget (thumbnails 0.4880, same gain as 1000;
memes +0.0065 instead of +0.0080).

A first version cut the page at half resolution (cut 34 -> 15 ms on the Exynos) and lost
landscape (0.700 -> 0.643): a picture edge on an odd pixel moved the block edge onto the
picture, so the "colour outside" sample fell inside it and the block was not taken. The cut is
at full resolution, with a one-pass column check and a 16-pixel vector row check (34 -> 20 ms,
output identical).

Final gate (all 30 sets plus the 12 screen layouts; every set not listed is unchanged to
+-0.0015, scene_kurdish and all 17 script-page sets included):

| set | fast | best | accurate |
|---|---|---|---|
| p_fhd_thumb | 0.2530 -> 0.4880 | 0.2776 -> 0.5264 | 0.2815 -> 0.5348 |
| l_fhd_dark | 0.4767 -> 0.6641 | 0.4994 -> 0.6999 | 0.5040 -> 0.7072 |
| t_tab_dark | 0.7173 -> 0.7269 | 0.7382 -> 0.7510 | 0.7428 -> 0.7551 |
| p_qhd_dark | 0.7188 -> 0.7295 | 0.7456 -> 0.7554 | 0.7530 -> 0.7607 |
| meme_scr | 0.8534 -> 0.8599 | 0.8685 -> 0.8797 | 0.8733 -> 0.8842 |
| p_fhd_reshare | 0.5706 -> 0.5732 | 0.6071 -> 0.6178 | 0.6108 -> 0.6205 |
| p_fhd_dark / p_fhd_dark_jpg | 0 / 0 | +0.0055 / +0.0049 | +0.0041 / +0.0041 |
| p_fhd_feed | 0.7280 -> 0.7245 (-0.0035) | +0.0036 | +0.0030 |
| web_practice | 0 | +0.0017 | +0.0017 |
| realdev | 0.7320 -> 0.7258 (-0.0062) | 0.7380 -> 0.7316 (-0.0064) | 0.7386 -> 0.7324 (-0.0062) |
| p_fhd_small | 0.1172 (unchanged) | 0.1323 (unchanged) | 0.1342 (unchanged) |

- These profiles did not meet the project gate (no set may lose more than 0.002): realdev lost
  0.006 in all three and p_fhd_feed lost 0.0035 in fast. Audit of 21 Dec (evening):
  - realdev: one image carries most of the loss. rico_34969 embeds a grade table whose text the
    Rico ground truth does not label; the block pass reads it (18 -> 112 lines, 0.882 -> 0.388).
    Without that image best loses 0.0010 and fast 0.0005. The other changed images are mixed
    (best: 5 better, 19 worse, almost all by less than 0.06): newly read background text, but
    also junk ('fffffå') and lost spaces ("attendvigil").
  - p_fhd_feed fast is a real defect, not noise. The block pass replaced good page boxes when the
    text was already large enough: one handwriting page lost 45 matched words, and Japanese lines
    were lost. Over the portrait and tablet layouts, blocks whose text the page pass saw at a
    median height above 24 detector pixels got worse in fast (outside thumbnails, 24-32 px:
    8 images better, 28 worse), blocks with smaller or no text got better.
- The character error rate over matched lines rises by about 0.01 on most portrait layouts.
- p_fhd_small is not helped: a white meme in an outlined card on a white page is neither split
  out by the cut (the outline joins it to the page) nor a picture by colour. Open problem.

Phone times, p50 ms, base -> with the options (two rounds):

| phone, profile | thumbnails (40) | landscape (40) | meme_scr (120) | realdev (240) | web_practice (44) |
|---|---|---|---|---|---|
| Snapdragon 865, best | 90 -> 136 | 104 -> 218 | 405 -> 459 | 192 -> 208 | 462 -> 497 |
| Snapdragon 845, best | 215 -> 270 | 240 -> 412 | 636 -> 765 | 380 -> 413 | 891 -> 946 |
| Dimensity 6100+, best | 141 -> 235 | 195 -> 398 | 875 -> 988 | 348 -> 375 | 973 -> 990 |
| Dimensity 6100+, fast (600) | 108 -> 196 | 147 -> 331 | 319 -> 334 | 203 -> 214 | 624 -> 632 |
| Snapdragon 662, fast (600) | 419 -> 740 | 594 -> 1280 | 1464 -> 1573 | 723 -> 799 | 2522 -> 2599 |
| Exynos 850, fast (600) | 243 -> 423 | 300 -> 761 | 561 -> 682 | 364 -> 393 | 1107 -> 1179 |

(The best rows were measured with the half-resolution cut; the cut is about 15 ms of them.)
Thumbnails and landscape pages cost 1.3-2.6x: that is the price of reading them at all (the
F1 of thumbnails doubles). meme_scr costs 5-22 %, realdev 5-11 % and web_practice 1-8 % at p50.
Camera photos (aspect below 1.6) do not enter this code; their time was not measured apart.

New benchmark tools: `tools/make_screen_suite.py` (layouts, `--only`), `tools/ref_recall.py`
(recall against a reference transcript, for user screenshots without ground truth),
`tools/per_image_diff.py` (per-image score differences of two runs).

## Full re-check (21-22 Dec; on in all three profiles unless noted)

A check of everything from the start: the scorer, the test sets, where words are lost, every
default. What was wrong, and what changed. The table of the final gate is at the end.

### Crash on phones: OpenCV resize reads past the image

`cv::resize` (bilinear, 8-bit colour) of opencv-mobile 4.14 on Android reads one row past the end of
the source when the scale is close to 1.0 (KleidiCV 26.03; OpenCV issue 29794, no fixed 4.x
release). If the memory after the image is not mapped, the app dies with a segmentation fault. It happened on
the Exynos 850 at web_lang image 52, with this version and with every earlier one, so the public
release and the copy in quesel have it too. `resize_u8` in `engine/src/cv_compat.h` gives the source two spare rows.
Checked on the Exynos 850: the plain call crashes in `test_resize_guard`, the guarded one passes 1,296 sizes, and web_lang completes
(63 of 63).

### Cyrillic reader

`models/v5_packs_ip/ocr-cyrillic` is PaddleOCR's East Slavic model: it cannot write the Serbian,
Macedonian, Kazakh, Kyrgyz, Tatar or Mongolian letters. `models/cyrillic_all_rec` is the
official `cyrillic_PP-OCRv5_mobile_rec` (Apache-2.0, official ONNX export, converted with
`tools/make_pack.py --onnx`, 7.6 MB, 852 classes, same speed). web_lang pages, F1: Serbian 0.625 -> 0.795 and
0.642 -> 0.879, Kazakh 0.418 -> 0.833, Tatar 0.543 -> 0.864, Mongolian 0.729 -> 0.936, Kyrgyz
0.805 -> 0.930, Macedonian 0.581 -> 0.787, Belarusian 0.617 -> 0.793, Ukrainian 0.716 -> 0.837; Russian and Bulgarian
unchanged. (These include the page prior below.)

### Script of a line and of a page

- `--cls-window 8`: the script classifiers shrank a whole line into 192 px, so a long line became a grey bar.
  They now see the middle 8 line heights at full height. web_clean 0.8427 -> 0.8573,
  Arabic photos +0.005, Ukrainian handwriting +0.014. The set averages hid one loss: the middle of a long
  Japanese line is often all kanji, so some Japanese pages were no longer recognised and went to
  the reader without kana (fast profile; the image-by-image check on a phone showed it). Wide lines called Han or
  kana are now classified a second time as a whole, and either view counts as evidence for a
  Japanese page. jp_ext_a, fast: 0.4446 -> 0.4520, 6 pages gain 4-21 words each.
- `--page-prior-strong 3`: the base reader has no Cyrillic, Armenian, ... letters but reads look-alikes
  with high confidence, so whole pages stayed with it. When 3 or more confident long lines of
  a page are in one script, that script's reader is used for the unsure lines even where the base reader looks
  sure. web_lang 0.7247 -> 0.7614.
- The script is confirmed first (22 Dec): the classifiers call outlined Latin letters Thai, whole meme pages at a time, and
  the rule above then gave the `fast` profile garbled text (`best` read it again with the larger reader). The script's own
  reader now reads up to 3 of the most confident lines, and most of them must come out in that script. Five tablet screens
  of memes, `fast`: 0.867 -> 0.963, and up to 3 times faster.

### Page language rule (`--lang-route`, `--lang-rec`; `models/lang_route_v3`, `models/tess_vie`)

The base reader has no Vietnamese tone letters and often drops the Azerbaijani, Romanian and
Turkish ones. A page with at least 3 typical words of such a language (and 8 % of its
words) is read again by a reader that has them; the readings are aligned word by word and the base word boxes stay. Vietnamese:
Tesseract `vie` (tessdata_fast, Apache-2.0, 0.5 MB); Azerbaijani: `v6_small_rec_fg`; Romanian and Turkish:
`v5_packs_ip/ocr-latin`. F1: Vietnamese 0.52 -> 0.92-0.96, Azerbaijani 0.695 -> 0.886, Romanian 0.779 -> 0.899,
Turkish 0.800 -> 0.919. The word table (27 kB) comes from Tatoeba (CC BY 2.0 FR) and Wikipedia word counts
(`tools/lang_route_build.py`); on held-out text no page of another language is taken for one of these (0 of
about 23,000 pages; close Turkic relatives of Turkish and Azerbaijani are not counted).

The table also holds Persian, Urdu and Uyghur words: a page in one of them no longer goes to the
Kurdish reader. Persian web pages 0.243 -> 0.699, Kurdish practice pages unchanged (0.923). Of two
languages in Arabic script, a word counts for one only when it is 8 times more frequent there than in the other
(2 times for other scripts); with 2 times, one Kurdish page of 40 was taken for Persian.

### Letters, digits, brackets and spaces of Arabic-script text (22 Dec, no model change)

Found with `web_lang3` (127 screens, the same article in 63 languages):

- **Brackets.** The reader sees the picture from left to right, so its "(" is the ")" of right-to-left text. The
  engine reversed the order but kept the picture's bracket: every bracket in Arabic, Persian and Kurdish text
  was the wrong one. They are now mirrored (Unicode bidi rule L4), also `[ ] { } < > « »`; the brackets of a Latin run stay.
- **Letter codes.** The Arabic reader mixes the codes of letters that look the same. On Persian pages
  `U+064A`/`U+0649` become `U+06CC` and `U+0643` becomes `U+06A9`; on Uyghur pages the two yehs are chosen by the
  Uyghur syllable rule (`engine/src/ar_spelling.h`). Kurdish pages keep what was read. fa_practice 0.7397 -> 0.781,
  Uyghur web pages about 0.24 -> 0.93.
- **Digits.** Eastern Arabic digits were rewritten as 0-9. They now stay as printed (`--ascii-digits 1` gives
  the old form; `rec_ascii_digits` in `cfg.txt` is no longer read). ckb_practice 0.923 -> 0.969. The ground truth of
  scene_arabic and ar_ext_a writes the digits in the photo as 0-9, so their plain score drops by 0.007-0.009;
  with digits folded on both sides it does not (0.6700 -> 0.6767 and 0.7745 -> 0.7756).
- **Kurdish page rule.** The word tables compare Sorani with Arabic only, so Pashto, Azerbaijani and
  some Persian pages went to the Kurdish reader. More than 30 words without a single Sorani letter are no longer taken for Kurdish,
  nor is a page with at least 3 letters that only Uyghur, Urdu, Pashto or Sindhi use. The word table (now
  `models/lang_route_v3`) also knows South Azerbaijani, Pashto, Sindhi and Western Punjabi (Wikipedia intros): on held-out text
  three sentences are enough to name the language in 98-99 % of the cases (Punjabi 91 %, Kurdish 64 %), and never the wrong one.
- **Spaces.** "a ،b" becomes "a، b"; "a,b" between letters and "가.나" before a Hangul syllable get their space.

- **Kurdish heh.** The Kurdish reader writes heh as `U+06BE`, as the Kurdish Wikipedia does. News sites and the photo
  sets write `U+0647` (209 of 209), which looks the same: on Kurdish pages it is `U+0647` now. A bar next to a number ("| 6")
  that was read as an Eastern one ("6١") is dropped there.

### Numbers of Arabic-script lines (`--rec-arabic-numbers ckb28_rec`, 22 Dec, no model change)

PaddleOCR's Arabic reader is weak on numbers: "۲۰۲۶" came out as "۲۰۲", "21" as "٢١", and a bold "1040" in a line of
text was skipped. The Kurdish reader, trained on all three digit series, reads them right, but it is worse on Arabic and
Persian letters. A line that the Arabic reader read and that has a digit, a lone ain (what it writes for an 8) or a stretch of
about one line height without a character is now read a second time with the Kurdish reader, and only the numbers and
the spaces around them are taken from it (`engine/src/number_merge.h`; the two readings are aligned by their position
in the crop). Of the same number only the digit codes change, so "45.90" keeps its point. Pages without such lines cost nothing.

On a page of at least 10 letters with under a fifth of them Arabic (handwriting or a form of which a line went to the Arabic
reader by mistake) the rule is off, and Eastern digits are written as 0-9.

### Second Arabic-script reader (`--rec-arabic-ext arx113_rec`, `models/arx113_rec`, new model, 7.6 MB)

PaddleOCR's Arabic reader hardly reads Nastaliq type (most Urdu sites) and is weak on the extra letters of Persian,
Pashto, Sindhi and Uyghur. `arabic_PP-OCRv5_mobile_rec` (Apache-2.0) was fine-tuned on one Colab L4 for one epoch
(10,817 steps, learning rate 3e-4). No layer was changed; the character list is the stock one.

- **Data.** Synthetic lines only: text from the Urdu, Uyghur, Persian, Pashto, Sindhi and Arabic Wikipedia
  (dump of 2023-11-01, CC BY-SA 4.0), drawn with 26 OFL-1.1 fonts (Nastaliq, Naskh and sans); half look like screens, half like photos.
- **Input.** Lines are stretched 1.6 times in width (`rec_w_scale` in `cfg.txt`). Nastaliq stacks letters, so a normal line has
  more letters than the reader has output steps.
- **Validation** (synthetic, character error rate): Uyghur 5.3 %, Persian 8.6 %, Arabic 9.0 %, Sindhi 9.3 %, Urdu Naskh 9.5 %, Urdu Nastaliq
  11.7 %, Pashto 12.6 %.
- **Export.** The exporter turns Paddle 3.3's `linear_v2` into
  matmul + add, which paddle2onnx 2.1.0 needs.

As the only Arabic reader it is much worse on photos (ar_ext_a 0.45 against 0.77), so a page rule decides:

1. A page whose words (`lang_route_v3`) or letters say Persian, Urdu, Punjabi, Pashto, Sindhi or Uyghur is read again with it.
2. Another Arabic-script page where the Arabic reader's median line confidence is below 0.90 (it writes nonsense for Nastaliq) has its three
   longest lines tried. The page is read again if their confidence rises by 0.20 on average. With 0.05 some Arabic photos were taken.
   The new confidence must also reach 0.70: real text gives 0.85-0.98, Latin handwriting that went to the Arabic reader by mistake 0.3-0.6.
3. A page that the Kurdish rule took but that has no Sorani letters after the Kurdish reading gets the same trial. The three lines must then hold
   letters or words of one of these languages.
4. A line keeps its first reading where the new one is less sure by 0.10 or more.

Word F1, `best`, host:

| set | without | with |
|---|---:|---:|
| Urdu practice (`ur_practice`, 30) | 0.4151 | 0.9502 |
| Persian practice (`fa_practice`) | 0.7761 | 0.9417 |
| `web_ara/dev` and other development pages in 9 Arabic-script languages | 0.5387 | 0.6768 |
| `web_lang3`, Arabic-script pages | 0.5022 | 0.7213 |
| `web_lang2` (28 languages) | 0.7921 | 0.8341 |
| Arabic photos (scene_arabic / ar_ext_a) | 0.6744 / 0.7672 | 0.6744 / 0.7655 |
| Kurdish (ckb_practice / ckb_ext_a) | 0.9145 / 0.5197 | 0.9145 / 0.5198 |

Pages of these languages are read twice: on a Tensor G4 the Urdu practice pages take 188 -> 264 ms on average, the web pages 577 -> 697 ms. Other pages
cost nothing. Still weak: Sindhi (0.41-0.43), South Azerbaijani (0.44-0.67) and Western Punjabi (0.17, one page).

**Trained again at natural line width (29 Dec, in use).** The first training squeezed every line to 40 reading steps (see "Two faults when
fine-tuning PaddleOCR readers"). From the official weights on 600,000 generated lines of the same kinds, one epoch (10,534 steps, learning rate 3e-4)
on a Colab L4, 266 minutes with the set-up. Generated held-out lines after training, at natural width:

| lines | read without any error | character errors | character errors reported for the first training |
|---|---:|---:|---:|
| Urdu, Nastaliq | 0.645 | 3.6 % | 11.7 % |
| Urdu, Naskh | 0.794 | 2.0 % | 9.5 % |
| Uyghur | 0.829 | 1.5 % | 5.3 % |
| Persian | 0.810 | 1.7 % | 8.6 % |
| Pashto | 0.576 | 3.8 % | 12.6 % |
| Sindhi | 0.646 | 3.5 % | 9.3 % |
| Arabic | 0.740 | 2.9 % | 9.0 % |

The last column was measured when the first reader was trained, so it is a guide and not an exact comparison.

The pack in use is half the new and half the old weights, chosen on `web_ara/dev`. Two page rules of the engine changed with it:

- **Kurdish trial.** The Kurdish reader took a page only when it was surer than this reader by more than 0.03. The new reader is 0.03 to 0.10 surer on Kurdish photos,
  so it kept two of them and ckb_ext_a lost 0.004. Now the surer reader takes the page. On the nine development pictures that reach the rule this is right every time,
  but the margin is small (-0.005 on an Urdu page, +0.013 on the nearest page of the Kurdish reader).
- **Heh on Kurdish pages.** One Kurdish-only letter anywhere made the engine write every `ه` of the page as `ە`. A misread logo was enough: a Pashto page of `web_lang3` fell
  from 0.88 to 0.63, and a Persian and a South Azerbaijani page of `web_ara/dev` were wrong with the old reader too. A page with 10 or more `ه` now needs at least half
  as many Kurdish-only letters. Kurdish photos of the development sets have at most 6 `ه`, so none of them changes.

Tested in the engine (every picture that asks this reader or has a Kurdish-only letter in its output; 58 sets):

| set | `fast` | `best` | `accurate` |
|---|---|---|---|
| web_ara/dev | 0.6763 -> 0.7102 | 0.6744 -> 0.7085 | 0.6753 -> 0.7095 |
| of that, from the heh rule | +0.0188 | +0.0188 | +0.0189 |
| web_ara/test (not used for any choice) | 0.7445 -> 0.7546 | 0.7436 -> 0.7540 | 0.7441 -> 0.7549 |
| web_lang2 | 0.8294 -> 0.8321 | 0.8294 -> 0.8320 | 0.8322 -> 0.8348 |
| web_lang3 | 0.8330 -> 0.8381 | 0.8378 -> 0.8428 | 0.8404 -> 0.8454 |
| real_cts200 | 0.9204 -> 0.9212 | 0.9145 -> 0.9153 | 0.9124 -> 0.9135 |
| scene_kurdish | 0.4263 -> 0.4263 | 0.4844 -> 0.4878 | 0.4794 -> 0.4828 |
| ckb_ext_a | 0.5519 -> 0.5524 | 0.5415 -> 0.5420 | 0.5367 -> 0.5373 |

No set loses more than 0.0001. The first run of the held-out sets failed on `web_lang3` (-0.0067 in `best` and `accurate`), and that failure led to the heh rule. Its numbers come from
development pages, but `web_lang3` is no longer an independent check of it. Not timed on phones; the size of the reader is the same.

### No upside-down or grey re-reads for Tesseract lines (22 Dec)

`accurate` reads lines a second time turned by 180 degrees, and light-on-dark lines in grey, and keeps the surer reading. Tesseract is often as sure of nonsense
as of text, so in the Tesseract scripts `accurate` was worse than `best` (Tibetan 0.62 against 0.85). Lines read by Tesseract are no longer read again in either way: Tibetan 0.623 -> 0.851, Kannada 0.844 -> 0.861.

### Marks for gaps in lines of Indian scripts

On outlined or noisy text the Tesseract models write ". / , |" for the gap between two words. A line with two or more
marks glued to letters on both sides (one if the line is unsure) gets spaces instead; dotted abbreviations stay.

### Tesseract readers of nine scripts (`models/tess_int`, 47 MB)

The Tesseract readers came from tessdata_fast, which holds smaller networks. The tessdata_best networks, converted to integers
with `combine_tessdata -c`, have about the same size and speed, and some of them read better. Word F1 on
`script_pages` (40 pages each) and on real web pages (`web_lang2`, `web_lang3`):

| script | model now | script_pages | web pages |
|---|---|---|---|
| Ethiopic | `amh` | 0.597 -> 0.723 | 0.756 -> 0.827 |
| Gujarati | `script/Gujarati` | 0.899 -> 0.933 | 0.761 -> 0.800 |
| Gurmukhi | `script/Gurmukhi` | 0.852 -> 0.883 | - |
| Kannada | `script/Kannada` | 0.846 -> 0.862 | 0.639 -> 0.662 |
| Lao | `lao` | 0.227 -> 0.303 | 0.583 -> 0.631 |
| Malayalam | `script/Malayalam` | 0.798 -> 0.866 | 0.574 -> 0.679 |
| Sinhala | `sin` | 0.894 -> 0.964 | 0.733 -> 0.763, 0.867 -> 0.811 |
| Telugu | `script/Telugu` | 0.885 -> 0.909 | 0.690 -> 0.714 |
| Khmer | `khm` (tessdata_fast) | 0.535 -> 0.572 | 0.422 -> 0.398 (character pairs 0.770 -> 0.783) |

Armenian, Bengali, Burmese, Georgian, Hebrew, Oriya, Tamil, Tibetan, Devanagari and Vietnamese were tested the same way and were no better,
so they keep their models. All Apache-2.0.

### Devanagari web pages and screens (`--flat-rec`, `models/tess_devanagari`)

PaddleOCR's Devanagari reader drops conjuncts in small print. On page-like images (at least half of the image
one flat tone, `--flat-rec-share 0.5`) Devanagari lines now go to Tesseract's script model (tessdata_fast
`script/Devanagari`, Apache-2.0, 18 MB); photos keep the PaddleOCR reader. F1: Marathi 0.836 -> 0.865, Nepali
0.807 -> 0.873, Hindi 0.815 -> 0.835, and faster. The Tesseract script models for Thai, Greek, Hangul, Arabic and Cyrillic
were not better than the readers in use.

### Photo detector (best and accurate)

Photos used the tiny detector in `best`. `v6_small_det_fg` finds much more, but at full size it
costs 60-90 % more time on a photo. Now it runs at 0.767 of the size (736 px instead of 960), and again at full size only when at
least a quarter of the boxes are under 14 px high (`--photo-first-scale`, `--photo-small-px`). Pages of
which 70 % is one flat tone (scans, web pages) keep the tiny detector (`--photo-max-flat`), which reads dense
print better. `accurate` had the small detector at full size on every photo and now uses the same rule.

Pictures inside screenshots use it too (`--screen-block-photo 1`), unless it finds fewer lines
than the page pass did: it joins tightly set lines of capitals.

Tried and dropped: second pass with the tiny detector (scene_latin 0.7105 against 0.7368); a limit
of 11 px; keeping page lines of 24 px or more when a picture block is read again (thumbnails 0.565 -> 0.453).

### Detector memory (22 Dec, engine)

ncnn keeps every buffer a net ever used in a pool of its own when the extractor is given none, and each image size leaves another set. The
detectors used it: after a few photos the photo detector alone held about 300 MB. The engine now gives them its own pool
(`DetectorPool`, `engine/src/bounded_pool.h`), which reuses buffers during a run and keeps at most 64 MB afterwards; `Engine::trim()`
frees those too. Dimensity 6100+, 35 screens and photos mixed, same text:

| profile | peak, before -> after | held after a page, before -> after | detector, mean ms |
|---|---:|---:|---:|
| best | 768 -> 490 MB | 721 -> 245 MB | 88.9 -> 92.3 |
| fast | 402 -> 306 MB | 367 -> 187 MB | 79.0 -> 81.3 |

The kept size was chosen from 0 / 16 / 32 / 64 / 128 MB: peak 412 / 431 / 458 / 490 / 533 MB, detector 107 / 102 / 96 / 92 / 90 ms.

Readers have a limit as well. Each script's reader loads on first use and stayed loaded for good (Tesseract ones once per worker), so a
session with many languages reached about 1 GB. `--max-readers 8` (default) unloads the least recently used ones after an image; they load
again when needed. Exynos 850, 28 languages one after another (`web_lang2`), `best`: peak 1097 -> 618 MB, held 916 -> 434 MB, mean
2070 -> 2006 ms, same text.

A leak is fixed too: the result iterator of every Tesseract line was never freed (432 bytes a line).

### Ground truth and test sets

- The web half of `realdev` (and so of `bench300`) and `web_practice` have wrong ground truth: text hidden
  behind other elements and text outside the screenshot is listed. Use `data/rico` (app screenshots, 120) and `data/web_clean`.
- New: `web_lang` (63 screens, 12 Cyrillic and Vietnamese sites), `web_lang2` (56 screens, 28 languages),
  `web_lang3` (127 screens, the article on Paris in 63 languages), `web_ara` (news sites and encyclopedia pages in Arabic,
  Persian, Pashto, Sindhi, Urdu, Punjabi, Uyghur, Azerbaijani and Kurdish: 20 screens for development, 37 held out),
  `scr/p_fhd_post` (a picture in a feed post). Made with `tools/web_capture.py` and `tools/make_screen_suite.py`.
- `tools/web_capture.py` had two faults, now fixed: in right-to-left lines it joined the pieces of a line (links) from the
  wrong side, and text behind a cookie banner or dialog counted as visible.
- Boxes at a cut band were mapped back to the far side of the band (`engine/src/collapse_map.h`), which moved the
  first line under a blank area; rico +0.005.
- A plain frame around a page is now peeled before the picture cut: p_fhd_small 0.1323 -> 0.2742.

### Phone times, best profile, p50 / mean ms, before -> after (two rounds, order ABBA)

| set | Snapdragon 865 | Dimensity 6100+ | Snapdragon 662 |
|---|---|---|---|
| realdev40 | 236 / 270 -> 214 / 236 | 383 / 473 -> 382 / 446 | 1902 / 2097 -> 1813 / 1927 |
| rico40 | 214 / 242 -> 209 / 224 | 410 / 446 -> 370 / 424 | 1854 / 1973 -> 1749 / 1800 |
| thumbnails (40) | 145 / 164 -> 140 / 155 | 246 / 288 -> 250 / 285 | 1080 / 1310 -> 1043 / 1300 |
| scene_latin (40 photos) | 177 / 309 -> 191 / 390 | 333 / 645 -> 381 / 851 | 1545 / 3086 -> 1906 / 4267 |
| web_lang (63) | 615 / 717 -> 681 / 711 | 1349 / 1594 -> 1545 / 1622 | 7051 / 7916 -> 7893 / 8635 |

App screenshots get faster because fewer lines are sent through several readers. (The thumbnail row is without
`--screen-block-photo`.)

### Final gate

Host, `BOW_f1_image` (word F1 per image), engine of 20 Dec -> this version, 52 sets (one value: not run with the old engine).
`web_ara_test` (37 screens) was held out: no setting was chosen on it.

| set | fast | best | accurate |
|---|---:|---:|---:|
| ar_ext_a | 0.7505 | 0.7378 -> 0.7655 | 0.7642 |
| ckb_ext_a | 0.5080 | 0.4690 -> 0.5198 | 0.5142 |
| ckb_practice | 0.9123 | 0.9232 -> 0.9145 | 0.9145 |
| curved_totaltext | 0.4655 -> 0.4708 | 0.5247 -> 0.5828 | 0.5835 -> 0.5956 |
| documents_forms_receipts | 0.7912 -> 0.7901 | 0.8364 -> 0.8386 | 0.8325 -> 0.8435 |
| handwriting_english | 0.5700 -> 0.5695 | 0.6594 -> 0.6620 | 0.6489 -> 0.6653 |
| handwriting_ukrainian | 0.0605 -> 0.0633 | 0.0611 -> 0.0677 | 0.0523 -> 0.0677 |
| jp_ext_a | 0.4505 -> 0.4518 | 0.4632 -> 0.4882 | 0.4868 -> 0.4910 |
| meme_scr | 0.8599 -> 0.8644 | 0.8797 -> 0.8810 | 0.8842 -> 0.8857 |
| realdev | 0.7258 -> 0.7287 | 0.7316 -> 0.7341 | 0.7324 -> 0.7346 |
| rico | 0.8638 | 0.8644 -> 0.8680 | 0.8678 |
| scene_arabic | 0.6612 -> 0.6624 | 0.6689 -> 0.6744 | 0.6763 -> 0.6717 |
| scene_japanese | 0.4702 -> 0.4797 | 0.4877 -> 0.5202 | 0.5228 -> 0.5253 |
| scene_kurdish | 0.3816 -> 0.3922 | 0.4307 -> 0.4558 | 0.4622 -> 0.4621 |
| scene_latin | 0.6874 -> 0.6862 | 0.7076 -> 0.7388 | 0.7273 -> 0.7397 |
| scr_l_fhd_dark | 0.6641 -> 0.6654 | 0.6999 -> 0.7023 | 0.7072 -> 0.7087 |
| scr_native | 0.7390 -> 0.7403 | 0.7579 -> 0.7699 | 0.7679 -> 0.7755 |
| scr_p_fhd_blur | 0.7222 -> 0.7252 | 0.7432 -> 0.7465 | 0.7497 -> 0.7525 |
| scr_p_fhd_dark | 0.7236 -> 0.7246 | 0.7506 -> 0.7488 | 0.7553 -> 0.7535 |
| scr_p_fhd_dark_jpg | 0.7225 -> 0.7237 | 0.7469 -> 0.7458 | 0.7523 -> 0.7509 |
| scr_p_fhd_feed | 0.7245 -> 0.7259 | 0.7546 -> 0.7524 | 0.7590 -> 0.7573 |
| scr_p_fhd_post | 0.4391 | 0.4698 -> 0.4742 | 0.4749 |
| scr_p_fhd_reshare | 0.5732 -> 0.5762 | 0.6178 -> 0.6200 | 0.6205 -> 0.6224 |
| scr_p_fhd_small | 0.1172 -> 0.2383 | 0.1323 -> 0.3043 | 0.1342 -> 0.3092 |
| scr_p_fhd_thumb | 0.4880 -> 0.4871 | 0.5264 -> 0.5370 | 0.5348 -> 0.5393 |
| scr_p_hd_dark | 0.6932 -> 0.6930 | 0.7173 -> 0.7182 | 0.7252 -> 0.7255 |
| scr_p_qhd_dark | 0.7295 -> 0.7294 | 0.7554 -> 0.7561 | 0.7607 -> 0.7626 |
| scr_t_tab_dark | 0.7269 -> 0.7280 | 0.7510 -> 0.7541 | 0.7551 -> 0.7584 |
| script_pages_armenian | 0.6857 -> 0.8594 | 0.7271 -> 0.8578 | 0.7274 -> 0.8563 |
| script_pages_bengali | 0.8658 -> 0.9385 | 0.8673 -> 0.9385 | 0.8593 -> 0.9385 |
| script_pages_ethiopic | 0.5119 -> 0.7230 | 0.5121 -> 0.7230 | 0.5060 -> 0.7217 |
| script_pages_georgian | 0.8663 -> 0.9526 | 0.8765 -> 0.9550 | 0.8824 -> 0.9550 |
| script_pages_gujarati | 0.8770 -> 0.9326 | 0.8775 -> 0.9326 | 0.8832 -> 0.9317 |
| script_pages_gurmukhi | 0.7278 -> 0.8839 | 0.7273 -> 0.8839 | 0.7249 -> 0.8830 |
| script_pages_hebrew | 0.6704 -> 0.6941 | 0.6704 -> 0.6941 | 0.6584 -> 0.6941 |
| script_pages_kannada | 0.7605 -> 0.8638 | 0.7589 -> 0.8623 | 0.7552 -> 0.8609 |
| script_pages_khmer | 0.5165 -> 0.5717 | 0.5159 -> 0.5717 | 0.4821 -> 0.5717 |
| script_pages_lao | 0.2171 -> 0.3032 | 0.2192 -> 0.3032 | 0.2182 -> 0.3032 |
| script_pages_malayalam | 0.7050 -> 0.8660 | 0.7063 -> 0.8660 | 0.7036 -> 0.8646 |
| script_pages_myanmar | 0.6447 -> 0.6859 | 0.6433 -> 0.6846 | 0.6290 -> 0.6846 |
| script_pages_oriya | 0.6867 -> 0.7463 | 0.6950 -> 0.7463 | 0.6917 -> 0.7441 |
| script_pages_sinhala | 0.6089 -> 0.9643 | 0.6153 -> 0.9643 | 0.6306 -> 0.9627 |
| script_pages_tamil | 0.5754 -> 0.9651 | 0.5740 -> 0.9651 | 0.5736 -> 0.9636 |
| script_pages_telugu | 0.8584 -> 0.9086 | 0.8584 -> 0.9086 | 0.8633 -> 0.9086 |
| script_pages_tibetan | 0.8499 -> 0.8512 | 0.8452 -> 0.8512 | 0.6462 -> 0.8512 |
| video_cleartext | 0.2731 -> 0.2731 | 0.2795 -> 0.2795 | 0.2787 -> 0.2787 |
| web_ara_dev | 0.6692 | 0.6704 | 0.6702 |
| web_ara_test | 0.7408 | 0.7407 | 0.7416 |
| web_clean | 0.8863 | 0.8362 -> 0.8922 | 0.8939 |
| web_lang | 0.8415 | 0.4657 -> 0.8426 | 0.8429 |
| web_lang2 | 0.8256 | 0.6963 -> 0.8271 | 0.8301 |
| web_practice | 0.5794 -> 0.5886 | 0.5943 -> 0.6018 | 0.5997 -> 0.6070 |

More than 0.002 lower: `ckb_practice` in `best` and `scene_arabic` in `accurate`, both from spelling (the Kurdish heh is written `U+0647` now, digits stay as printed;
with digits folded on both sides scene_arabic rises to 0.683), and `scr_p_fhd_feed` in `best` (-0.0022). `web_ara_test` was about 0.40 with the old engine.

Reported sets with the final build (the first two are held out and were scored once):

| set | fast | best | accurate |
|---|---:|---:|---:|
| real_bench300 (screens) | 0.7325 | 0.7342 -> 0.7350 | 0.7361 |
| real_cts200 (many scripts) | 0.9035 | 0.8636 -> 0.9011 | 0.8953 |
| web_51nb (Chinese pages) | 0.6710 -> 0.6696 | 0.7036 -> 0.7016 | 0.7357 |
| meme_hard | 0.8647 -> 0.8827 | 0.8827 -> 0.9005 | 0.9040 |

On the phones (Snapdragon 662 and 865, Dimensity 6100+, Tensor G4; 7 to 13 sets each) no score is more than 0.005 below the host, apart from
handwriting_english: 0.655 against 0.662 in `best`, 0.546 against 0.570 in `fast` (0.552 on the phone with the 19 Dec engine). The build before
this one read some handwriting pages with the larger Japanese reader by mistake, better but six times slower; `best` uses that reader on unsure lines on purpose.

## Findings without a shipped change (21 Dec)

- **bf16 storage** (`QUESEL_OCR_NCNN_BF16`, experiment switch only). Snapdragon 662, fast, realdev:
  p50 765 -> 675 ms, p95 2900 -> 2115 ms (readers 425 -> 290 ms; the detector slightly slower,
  366 -> 375 ms), realdev -0.0013. Rejected: the host gate loses georgian -0.0245,
  handwriting_english -0.0189, sinhala -0.0077, video -0.0071, curved -0.0047 (all nets but the
  detector); readers only: georgian -0.0149; readers without the base reader: georgian -0.006,
  handwriting -0.0068, sinhala -0.0077, kannada -0.0041, and the realdev gain is gone.
- **Exynos 850** (fast): `--threads 8` and Winograd off change nothing (p50 about 380 ms, p95
  1150-1230 ms); the defaults stay. Detector on meme_scr at width 432 / 540 / 720: 163 / 245 /
  412 ms; realdev detector with the band cut 195 -> 146 ms.
- **INT8 v6 small reader on dot-product phones** (`--int8-models v6_small_rec_fg`, section 13):
  no speed gain, so it stays off. Best profile with the screenshot settings, p50 ms float ->
  int8 (two rounds each): Snapdragon 865 realdev 194-195 -> 195-198, meme_scr 395-401 ->
  415-424, jp_ext_a 775-793 -> 783-810; Dimensity 6100+ realdev 348-350 -> 348-351, meme_scr
  873-874 -> 876-884, jp_ext_a 1643-1711 -> 1706-1713. Only the two attention blocks are int8,
  and they are a small part of the reader's time; the gain is the size (21 -> 10 MB).
- **Mali-G715 Vulkan** (Tensor G4): fp16 arithmetic gives NaN output (ncnn issue 7054), which
  also produced invalid JSON (`jsonl.cpp` now writes 0 for non-finite numbers).
  `QUESEL_OCR_VK_FP32=2` (fp16 storage, fp32 arithmetic) is correct: detector 41 ms vs 40 ms on the
  CPU; `=1` (all fp32) is correct but 77 ms. At width 720 the GPU detector is 72 ms vs 83-105 ms
  on the CPU, but no whole-page gain: the GPU stays off. The switch is kept for experiments.

## 13. INT8 v6 small reader (`models/v6_small_rec_fg_int8/`, new model)

- What: an INT8 ncnn conversion of `v6_small_rec_fg` made with the stock ncnn quantiser
  (`ncnn2table` + `ncnn2int8`, ncnn 20261020). Only the two `MultiHeadAttention` blocks
  (`attention_90`, `attention_91`) are int8; all 43 `Convolution`, 14 `ConvolutionDepthWise`,
  5 `Gemm` and the LayerNorm/GELU layers stay float (the .bin stores those weights as fp16,
  half the size of the fp32 float model). Calibration was 950 ground-truth line crops from
  `jp_ext_a` (300), `dev/realdev` (220), `meme_synth` (150), `documents_forms_receipts` (110),
  `scene_latin` (100) and `ar_ext_a` (70), cut exactly like the engine's `crop_box` and reader
  preprocessing (48 px high, right-padded to a multiple of 32 with the normalised-zero value;
  variable padded width 32-3200, median 224, 672/950 <= 320). `ncnn2table` ran with
  `shape=[0,0,3]` (no resize, the calibrated shapes vary), `mean=[127.5,127.5,127.5]`,
  `norm=[0.007843137,...]` (the engine's `(x/255-0.5)/0.5`), `pixel=BGR`, `method=kl`,
  `thread=2`. Tools: `tools/int835_calib.py`, `tools/int835_line_list.py`,
  `tools/int835_table_filter.py`, `tools/int835_cmp_lines.py`.
- Why: ARMv8.2 dot-product CPUs (Snapdragon 855+, Dimensity, Tensor, recent Exynos) run
  ncnn int8 GEMM/attention kernels faster than fp32; `--int8-models v6_small_rec_fg` switches
  the reader on such CPUs only (see the engine README), so the Snapdragon 845 (no dot product) is
  unchanged.
- Accuracy of the discarded variants, on 1,197 held-out GT line crops (exact text agreement
  with the float model / character error rate, `tools/int835_cmp_lines.py`): full int8 kl
  72.8 % / 7.03 %; aciq 69.8 % / 7.50 %; percentile 0.9999 78.3 % / 4.83 %; percentile 1
  (absmax) 69.1 % / 7.97 %; `method=eq` crashed in ncnn2table (SIGSEGV at the first layer, not
  used). Page F1 of the full-int8 kl model, best profile, reader in the cascade and kana roles:
  jp_ext_a 0.4631 -> 0.4443 (-0.0188), meme_hard 0.8827 -> 0.8757 (-0.0070), realdev
  0.7373 -> 0.7374 (+0.0001) - rejected. Keeping the attention blocks and/or the first
  convolutions float did not recover it; the last-stage 1x1 convolutions alone already cost
  4.1 % CER (`conv_82` is the most sensitive single layer). Quantising only the 120x18710 CTC
  head Gemm gave 0.45 % CER but lost 0.0021 BOW_f1_image on scene_latin (bar 0.002), so it was
  not adopted either; an equivalent per-output-channel `InnerProduct` head was worse (2.95 %
  CER) because ncnn's InnerProduct int8 uses one scalar activation scale, unlike Gemm's
  dynamic per-tile scales.
- Chosen model (`models/v6_small_rec_fg_int8/`): MHA-only int8, 98.3 % exact / 0.22 % CER on
  the line-crop check. Host best profile, reader in both roles, BOW_f1_image float -> int8
  (delta): jp_ext_a 0.4631 -> 0.4625 (-0.0006), meme_hard 0.8827 -> 0.8827 (+0.0000),
  realdev 0.7373 -> 0.7372 (-0.0000), jp_ext_b 0.5131 -> 0.5137 (+0.0006), scene_japanese
  0.4877 -> 0.4875 (-0.0001), documents_forms_receipts 0.8364 -> 0.8361 (-0.0003),
  web_practice 0.5919 -> 0.5914 (-0.0005), video_cleartext 0.2795 -> 0.2820 (+0.0025),
  scene_latin 0.7076 -> 0.7076 (+0.0000). Size 21.07 MB -> 10.45 MB. Single-thread host line
  time (`tools/head22_bench.cpp`, width 320): 38.13 -> 36.89 ms; the MHA part of it
  4.62 -> 3.80 ms (-18 %). x86 has no dot product, so the phone gain must be measured on the
  Snapdragon 865.
- Reproduce: generate the crops and list with `tools/int835_calib.py`; run `ncnn2table` with
  the options above -> `table`; `tools/int835_table_filter.py table table_mha --only
  attention_90,attention_91`; build the model with the modified ncnn2int8 copy
  `tools/int835_ncnn2int8.cpp` (it adds `INT8_FLOAT_LAYERS=gemm_0,gemm_1,gemm_2,gemm_3,gemm_4`
  to keep the Gemm layers float - stock ncnn2int8 quantises every Gemm unconditionally) and
  `table_mha`; copy `cfg.txt`/`dict.txt` from `v6_small_rec_fg`. The stock float directory is
  untouched.

## 14. Word table (`models/word_table_v1/`, new data, 6.3 MB; 22 Dec, on in all three profiles)

The error counts after the 22 Dec build showed that on Latin text most wrong words were nearly right: two words
glued together ("MONDAYWHOBUYS"), one letter off ("pronotion", "wi1liams"), or a right line dropped because the reader was not sure.
The readers are small and see only shapes. The table gives them the words.

- **Data:** word counts of 58 languages from HPLT 2.0 cleaned (CC0 1.0): the languages in Latin, Cyrillic and Greek
  letters plus eight in Arabic letters. The 30,000 most frequent words of a main language, 20,000 of a small one, 60,000 for
  English, Arabic, Persian, Urdu and Sorani; 1,250,158 words after folding case and accents. Words are 32-bit hashes with an
  8-bit log frequency (mixture: English 0.3, 19 main languages 0.6, the rest 0.1).
- **Build:** `tools/ws_count.py` (counts words from a text stream), then
  `tools/ws_lex_build.py --counts third_party/dl/hplt/ws --out models/word_table_v1 --top 30000`.
- **Engine** (`src/word_space.cpp`, engine README `--word-table`): the reader now keeps its six best characters on every
  frame where it is not sure. Unknown words are split where the table and the reader's own space probability agree, or replaced by a known word
  that the reader gave nearly the same probability. Known words are never changed. Words of two or three
  letters change only between look-alike characters. A line of known words is accepted from confidence 0.6 instead of 0.8.
- **Checks:** counted against the truth, a replacement is right about 100 times for each time it breaks a right word. On
  `web_lang3` (63 languages, most of them not in the table) word F1 went 0.8343 -> 0.8354, so
  languages without words in the table are not harmed.
- **Cost:** none measurable on Snapdragon 865 (p50 / mean ms without -> with, `fast`: realdev 104 / 128 -> 102 / 126, memes on
  screens 170 / 275 -> 168 / 271; `best`: 203 / 250 -> 199 / 248, 535 / 586 -> 551 / 585). About 6 MB of memory.
- **Output scan:** finding the best class of each frame is now vectorised (NEON, SSE2) with identical results; on a
  Cortex-A55 a frame of the 6,906-class reader takes 6.4 instead of 28.4 microseconds.

**Fewer second readings (`--word-sure 0.5`, `best` only).** The cascade does not read a line again when it is nothing but common
words and its least sure character has at least probability 0.5. Snapdragon 865, `best`, mean ms: memes on screens 594 -> 548,
realdev 265 -> 257, documents 578 -> 563; no set lost more than 0.001. A loose rule (all words known, line confidence
0.8 or 0.9) saved twice as much but lost 0.006 to 0.012 on documents, handwriting and memes: rare words and glued words passed as known
("Project Nane", "WEARE SO BACK").

**Tried and dropped:**

- The cascade picks the reading with more known words instead of the more confident one: curved text -0.0025.
- A cascade in `fast` for lines with unknown words: memes +0.003 to +0.008, photos +0.011 to +0.017, but rico -0.003 to -0.012 and 35 to 55 % more time on ordinary screens.

## 15. Missed text (`--screen-ink 8`; engine change, 22 Dec, on in all three profiles)

On screenshots the detector sees the page at about half size. Tightly set or small text then leaves no trace in its output:
whole cards of clear text got no box at all (12 % of the words of `meme_scr`). The second look of
"Pictures inside screenshots" did not help, because it only takes blocks that look like pictures.

- **Method** (`src/missed_text.cpp`): the page is divided into cells of 16 x 16 px. A cell with at least 8 strong brightness
  steps outside every box looks like text; touching cells form a region. Up to three regions are detected again at up to
  twice the page's resolution, within the `--screen-blocks` budget. A box over several joined lines does not count as cover (it changes between ink
  and ground far more often per row than one line of its height can). Lines that had a box keep it.
- **Results** (Snapdragon 865, word F1, before -> after): memes on screens `fast` 0.8895 -> 0.9173, `best` 0.9073 -> 0.9356;
  reshared posts at half size (`scr_p_fhd_post`) `fast` 0.4740 -> 0.5246; feed posts 0.7545 -> 0.7591; realdev 0.7340 -> 0.7329
  and rico 0.8693 -> 0.8686 (small print the ground truth does not list).
- **Cost** (mean ms, `fast`): realdev 140 -> 142, rico 153 -> 156, web_clean 461 -> 487, memes on screens 283 -> 304 (more text to read).
- The first version treated every tall box as joined lines: half of its second looks were spent on large single words.
- What `scr_p_fhd_post` still misses is mostly text of 4 to 7 px, which is not readable in the picture.

## 16. Gate of the word table and missed text build (22 Dec evening)

Host, `BOW_f1_image`, release 2026.12.22 -> this version, 52 sets (one value: unchanged). `web_ara_test` was held out.

| set | fast | best | accurate |
|---|---:|---:|---:|
| ar_ext_a | 0.7505 -> 0.7647 | 0.7655 -> 0.7799 | 0.7642 -> 0.7797 |
| ckb_ext_a | 0.5080 -> 0.5243 | 0.5198 -> 0.5346 | 0.5142 -> 0.5288 |
| ckb_practice | 0.9123 -> 0.9167 | 0.9145 -> 0.9167 | 0.9145 -> 0.9167 |
| curved_totaltext | 0.4708 -> 0.4947 | 0.5828 -> 0.5897 | 0.5956 -> 0.5935 |
| documents_forms_receipts | 0.7901 -> 0.8211 | 0.8386 -> 0.8572 | 0.8435 -> 0.8607 |
| handwriting_english | 0.5695 -> 0.6587 | 0.6620 -> 0.7317 | 0.6653 -> 0.7343 |
| handwriting_ukrainian | 0.0633 -> 0.0697 | 0.0677 -> 0.0739 | 0.0677 -> 0.0739 |
| jp_ext_a | 0.4518 -> 0.4525 | 0.4882 -> 0.4892 | 0.4910 -> 0.4924 |
| meme_scr | 0.8644 -> 0.9174 | 0.8810 -> 0.9326 | 0.8857 -> 0.9362 |
| realdev | 0.7287 -> 0.7306 | 0.7341 -> 0.7349 | 0.7346 -> 0.7352 |
| rico | 0.8638 -> 0.8641 | 0.8680 -> 0.8675 | 0.8678 -> 0.8673 |
| scene_arabic | 0.6624 -> 0.6704 | 0.6744 -> 0.6894 | 0.6717 -> 0.6828 |
| scene_japanese | 0.4797 -> 0.4791 | 0.5202 | 0.5253 -> 0.5273 |
| scene_kurdish | 0.3922 -> 0.3982 | 0.4558 -> 0.4588 | 0.4621 -> 0.4694 |
| scene_latin | 0.6862 -> 0.7012 | 0.7388 -> 0.7517 | 0.7397 -> 0.7513 |
| scr_l_fhd_dark | 0.6654 -> 0.7083 | 0.7023 -> 0.7428 | 0.7087 -> 0.7489 |
| scr_native | 0.7403 -> 0.7695 | 0.7699 -> 0.7947 | 0.7755 -> 0.7989 |
| scr_p_fhd_blur | 0.7252 -> 0.7500 | 0.7465 -> 0.7691 | 0.7525 -> 0.7742 |
| scr_p_fhd_dark | 0.7246 -> 0.7545 | 0.7488 -> 0.7744 | 0.7535 -> 0.7797 |
| scr_p_fhd_dark_jpg | 0.7237 -> 0.7543 | 0.7458 -> 0.7739 | 0.7509 -> 0.7786 |
| scr_p_fhd_feed | 0.7259 -> 0.7567 | 0.7524 -> 0.7791 | 0.7573 -> 0.7844 |
| scr_p_fhd_post | 0.4391 -> 0.5442 | 0.4742 -> 0.5848 | 0.4749 -> 0.5890 |
| scr_p_fhd_reshare | 0.5762 -> 0.6268 | 0.6200 -> 0.6673 | 0.6224 -> 0.6696 |
| scr_p_fhd_small | 0.2383 -> 0.3853 | 0.3043 -> 0.4386 | 0.3092 -> 0.4433 |
| scr_p_fhd_thumb | 0.4871 -> 0.5334 | 0.5370 -> 0.5838 | 0.5393 -> 0.5906 |
| scr_p_hd_dark | 0.6930 -> 0.7250 | 0.7182 -> 0.7469 | 0.7255 -> 0.7535 |
| scr_p_qhd_dark | 0.7294 -> 0.7579 | 0.7561 -> 0.7813 | 0.7626 -> 0.7865 |
| scr_t_tab_dark | 0.7280 -> 0.7554 | 0.7541 -> 0.7792 | 0.7584 -> 0.7840 |
| script_pages_armenian | 0.8594 | 0.8578 | 0.8563 |
| script_pages_bengali | 0.9385 | 0.9385 | 0.9385 |
| script_pages_ethiopic | 0.7230 | 0.7230 | 0.7217 |
| script_pages_georgian | 0.9526 | 0.9550 | 0.9550 |
| script_pages_gujarati | 0.9326 | 0.9326 | 0.9317 |
| script_pages_gurmukhi | 0.8839 | 0.8839 | 0.8830 |
| script_pages_hebrew | 0.6941 | 0.6941 | 0.6941 |
| script_pages_kannada | 0.8638 | 0.8623 | 0.8609 |
| script_pages_khmer | 0.5717 | 0.5717 | 0.5717 |
| script_pages_lao | 0.3032 | 0.3032 | 0.3032 |
| script_pages_malayalam | 0.8660 | 0.8660 | 0.8646 |
| script_pages_myanmar | 0.6859 -> 0.6876 | 0.6846 -> 0.6863 | 0.6846 -> 0.6863 |
| script_pages_oriya | 0.7463 | 0.7463 | 0.7441 |
| script_pages_sinhala | 0.9643 | 0.9643 | 0.9627 |
| script_pages_tamil | 0.9651 | 0.9651 | 0.9636 |
| script_pages_telugu | 0.9086 | 0.9086 | 0.9086 |
| script_pages_tibetan | 0.8512 | 0.8512 | 0.8512 |
| video_cleartext | 0.2731 -> 0.3030 | 0.2795 -> 0.3004 | 0.2787 -> 0.2991 |
| web_ara_dev | 0.6692 -> 0.6752 | 0.6704 -> 0.6759 | 0.6702 -> 0.6767 |
| web_ara_test | 0.7408 -> 0.7425 | 0.7407 -> 0.7425 | 0.7416 -> 0.7432 |
| web_clean | 0.8863 -> 0.8877 | 0.8922 -> 0.8930 | 0.8939 -> 0.8945 |
| web_lang | 0.8415 -> 0.8496 | 0.8426 -> 0.8499 | 0.8429 -> 0.8502 |
| web_lang2 | 0.8256 -> 0.8287 | 0.8271 -> 0.8297 | 0.8301 -> 0.8325 |
| web_practice | 0.5886 -> 0.5896 | 0.6018 -> 0.6006 | 0.6070 -> 0.6079 |

One value is at the limit of 0.002: `curved_totaltext` in `accurate` (0.5956 -> 0.5935). The new build reads four more words of the truth there;
the score falls because it also reads real words that the annotation marks as unreadable or leaves out ("bakery", "grill", "lookout").

Reported sets (nothing is tuned on them):

| set | fast | best | accurate |
|---|---:|---:|---:|
| real_bench300 (screens, held out) | 0.7325 -> 0.7367 | 0.7350 -> 0.7385 | 0.7361 -> 0.7401 |
| real_cts200 (many scripts, held out) | 0.9035 -> 0.9039 | 0.9011 -> 0.9019 | 0.8953 -> 0.9008 |
| web_51nb (Chinese pages) | 0.6696 -> 0.6769 | 0.7016 -> 0.7079 | 0.7357 -> 0.7371 |
| meme_hard | 0.8827 -> 0.9107 | 0.9005 -> 0.9249 | 0.9040 -> 0.9270 |
| web_lang3 (63 languages) | 0.8270 | 0.8324 | 0.8351 |

## 17. Script classifiers for display lettering (`models/script_cls_v5/`, `models/script_cls_v6/`; 23 Dec, on in all three profiles)

The classifiers decide which reader a line goes to. They had seen text fonts only. On 2200 line crops of poster, meme and
comic fonts that no training run has seen, the shipped ones were right for about half of the lines: "ŁÓDŹ" in Impact came
out as Korean or Greek. `script_cls_v5` (10 classes, replaces `script_cls_v2`) and `script_cls_v6` (27 classes, replaces
`script_cls_v4`) were trained further from the old 27-class weights, with display-font crops added to the old training data.

| held-out display crops | shipped | new |
|---|---:|---:|
| 10 classes, all | 0.514 | 0.880 |
| Latin | 0.55 | 0.90 |
| Cyrillic | 0.49 | 0.84 |
| Greek | 0.05 | 0.86 |
| Korean | 0.57 | 0.90 |
| Devanagari | 0.34 | 0.71 |
| 27 classes, all | 0.472 | 0.828 |

Same network and size (372 KB each; v5 has the wider channels 12, 24, 48, 72). Fonts: 79 open fonts from Google Fonts
(OFL or Apache-2.0) and Noto; words: HPLT word lists (CC0); backgrounds: Open Images photos (CC BY 2.0).

## 18. Readers for display lettering (`models/latd_rec/`, `models/cyrd_rec/`; 23 Dec, on in all three profiles)

No reader of the set knew accented capitals in heavy fonts. They read "ŁÓDŹ" as "tODZ" or "LÓDZ" with a confidence below
the filter, so the line vanished.

* `latd_rec`: the PP-OCRv5 Latin reader, trained one more epoch on 360,000 generated lines: words with accents (half of
  them, mostly capitals), the same words without accents, screen text; 79 display fonts plus Noto; outlines, shadows, gradients, photo
  backgrounds, blur, JPEG. It is a second reader for unsure Latin lines (`--latin-check-rec`), not the first one.
* `cyrd_rec`: the PP-OCRv5 Cyrillic reader, one epoch on 200,000 lines in 12 languages with Cyrillic letters and
  English. It replaces `cyrillic_all_rec`. A second
  stage from there (150,000 lines, more English and mixed lines, learning rate 1e-4, 2900 steps, 65 min) was better on web pages and
  worse on handwriting. The pack in use is the average of the weights of both, which is the best
  on web pages and keeps most of the gain on handwriting:

  | `fast`, word F1 | shipped reader | stage 1 | stage 2 | average |
  |---|---:|---:|---:|---:|
  | web_lang | 0.8496 | 0.8732 | 0.8770 | 0.8808 |
  | handwriting_ukrainian | 0.0697 | 0.1505 | 0.1157 | 0.1406 |

Both keep network, dictionary and size (7.7 MB). Learning rate 2e-4, Colab L4, 5381 steps (2 h 20 min) and 3223 steps (75 min).

Share of lines read without any error, generated held-out sets (stage 1; the averaged pack was only measured in the engine):

| Cyrillic reader | before | after |
|---|---:|---:|
| letters outside the Russian alphabet, fonts never seen | 0.264 | 0.671 |
| the same, fonts seen | 0.236 | 0.690 |
| plain words, fonts never seen | 0.329 | 0.748 |
| screen text | 0.735 | 0.831 |
| long lines | 0.663 | 0.870 |

**Trained again at natural line width (28 Dec, in use).** The first training squeezed every line to 40 reading steps (see "Two faults when
fine-tuning PaddleOCR readers"). The same two stages from the official weights, without the squeeze; two trials of 400 steps
showed no difference between frozen and free batch-norm statistics (0.709 and 0.711), so they are free. 3435 and 2900 steps on a Colab L4, 173 minutes with
the set-up. Share of generated held-out lines read without any error (each stage has its own sets):

| | first training | natural width |
|---|---:|---:|
| stage 1, mean of the five sets | 0.762 | 0.828 |
| stage 2, mean of its five sets | 0.601 | 0.776 |

The large gain on generated lines is a small one on real pictures. Tested in the engine (58 development sets, `fast`; only the 2,269 pictures
that ask this reader are read again):

| reader | web_lang | handwriting_ukrainian | sets below -0.002 |
|---|---:|---:|---|
| in use before | 0.8839 | 0.1415 | |
| stage 1 | 0.8774 | 0.1637 | web_lang, ckb_ext_a |
| stage 2 | 0.8819 | 0.1426 | script_pages_georgian, web_lang |
| average of both | 0.8863 | 0.1610 | script_pages_georgian, ckb_ext_a |
| 75 % that average, 25 % the reader before | 0.8866 | 0.1704 | none |
| **half and half** (in use) | 0.8862 | 0.1678 | none |

The losses on the Georgian and Kurdish sets come from one picture each: the reader also sees lines of other scripts, and what it writes there can tip a decision for the page.
Half and half had fewer small losses than 75 %. It then passed `best` and `accurate` (web_lang +0.0021 in both, handwriting_ukrainian +0.027, user_v3d +0.006; the worst set is
x_curved_totaltext with -0.0011) and the held-out sets (real_bench300, real_cts200, web_51nb, web_lang3, scene_kurdish) in all three profiles.
Pack: the average of both stages, averaged again with the pack before.

**`latd_rec` trained again the same way (29 Dec, in use).** One stage from the official weights on the same kind of 360,000 lines, learning rate 2e-4,
5729 steps on a Colab L4, 141 minutes with the set-up. The pack in use is half the new and half the old weights. Share of generated held-out lines
read without any error at natural width (4,500 lines, ncnn packs, reader alone):

| lines | before | **half and half** (in use) | new alone |
|---|---:|---:|---:|
| accented words, fonts never seen | 0.712 | 0.743 | 0.761 |
| accented words, fonts seen | 0.771 | 0.821 | 0.794 |
| plain words, fonts never seen | 0.781 | 0.802 | 0.796 |
| screen text | 0.917 | 0.938 | 0.939 |
| long lines | 0.858 | 0.883 | 0.893 |

On real pictures it is close to neutral, because the reader is only the second reading of unsure lines (58 development sets; user_v3d, text seen from the side,
is not in the mean):

| profile, reader | mean change | worst set | user_v3d |
|---|---:|---|---:|
| `fast`, half and half | +0.0003 | x_scene_arabic -0.0013 | +0.0056 |
| `fast`, new alone | +0.0003 | curved_totaltext -0.0012 | below 0.0005 |
| `fast`, 75 % new | +0.0002 | curved_totaltext -0.0052 (fails) | +0.0058 |
| `best`, half and half | -0.0000 | x_curved_totaltext -0.0016 | +0.0049 |
| `accurate`, half and half | +0.0000 | x_curved_totaltext -0.0016 | +0.0049 |

The held-out sets (real_bench300, real_cts200, web_51nb, web_lang3, scene_kurdish) pass in all three profiles; the only change of 0.0005 or more is scene_kurdish +0.0016 in `best` and `accurate`.

The new Cyrillic reader has one weakness: it writes Latin capitals with Cyrillic look-alikes ("Соруright", all but the last
letters Cyrillic). Rules in the engine keep it from Latin text: lines of unknown script (`other_symbol`) no longer go to
the Cyrillic reader (`--rec-other_symbol`), a Latin line only becomes Cyrillic when the Cyrillic reading has known words or
is the surer one, a reading that is mostly Latin letters goes to the Latin reader, and the letters of one word are written in
one script.

## 19. Second readings of single lines (engine change, 23 Dec, on in all three profiles)

`--script-check`, `--line-route`, `--latin-check`, `--latin-check-lines`, `--revive-agree`; described in `engine/README.md`. They compare
two readings of a line by known words (the word table), confidence and script probability. Further changes of the same kind:

* On pages in Persian with Arabic lines, those lines keep Arabic letters and digits.
* A page whose Arabic reading is unsure is tried with the Kurdish reader on its three longest lines; the word tables alone
  missed Kurdish shop signs in display fonts.
* A page in a script of the 27-class classifier (Khmer, Lao, Georgian and so on) takes that script for all its unsure lines, after its
  reader has confirmed it on up to three lines. Icons (boxes as high as wide) no longer count as evidence.
* Upside-down lines (`--revive-turned 0.9`, best and accurate). A line whose first reading was poor needed 0.95 after a second reading.
  The first reading of an upside-down line is always poor, so good turned readings of 0.90 to 0.95 were dropped. The final gate showed it:
  two phone numbers on a Kurdish sign were lost (`scene_kurdish`, `accurate`, 0.4694 -> 0.4600; with the rule 0.4701). On the eight
  photo and document sets the rule changes two images in `best`: both gain correct lines, no wrong line appears.
* A stray line in a script the page is not in, read below 0.5, is dropped: these were scribbles and pictures.

## 20. Curved lines (engine change, 23 Dec, on in all three profiles)

`--det-curved-rescue 0.6`, `--det-curved 1`, `--det-curved-bend 0.3`. The detector found long arcs, but the box score was
taken over the upright rectangle around them, which is mostly background, so they were dropped. They are now scored inside
their outline and read from a strip along a smooth centreline.

**Gate of sections 17 to 20 together** (word F1 per image, release 2026.12.22.2 -> 2026.12.23). No set loses more than 0.002.

| set | fast | best | accurate |
|---|---:|---:|---:|
| ar_ext_a | 0.7647 -> 0.7862 | 0.7799 -> 0.8014 | 0.7797 -> 0.8031 |
| ckb_ext_a | 0.5243 -> 0.5468 | 0.5346 -> 0.5395 | 0.5288 -> 0.5344 |
| ckb_practice | 0.9167 -> 0.9246 | 0.9167 -> 0.9246 | 0.9167 -> 0.9246 |
| curved_totaltext | 0.4947 -> 0.5806 | 0.5897 -> 0.6426 | 0.5935 -> 0.6413 |
| documents_forms_receipts | 0.8211 -> 0.8202 | 0.8572 -> 0.8569 | 0.8607 |
| handwriting_english | 0.6587 -> 0.6616 | 0.7316 | 0.7342 |
| handwriting_ukrainian | 0.0697 -> 0.1406 | 0.0739 -> 0.1441 | 0.0739 -> 0.1443 |
| jp_ext_a | 0.4525 -> 0.4646 | 0.4892 -> 0.4947 | 0.4924 -> 0.4966 |
| meme_scr | 0.9174 -> 0.9255 | 0.9326 -> 0.9428 | 0.9362 -> 0.9458 |
| realdev | 0.7306 -> 0.7319 | 0.7349 -> 0.7347 | 0.7352 -> 0.7350 |
| rico | 0.8641 -> 0.8665 | 0.8675 -> 0.8666 | 0.8673 -> 0.8659 |
| scene_arabic | 0.6704 -> 0.6832 | 0.6894 -> 0.7005 | 0.6828 -> 0.6974 |
| scene_japanese | 0.4791 -> 0.4911 | 0.5202 -> 0.5267 | 0.5273 -> 0.5323 |
| scene_kurdish | 0.3982 -> 0.4122 | 0.4588 -> 0.4720 | 0.4694 -> 0.4701 |
| scene_latin | 0.7012 -> 0.7237 | 0.7517 -> 0.7654 | 0.7513 -> 0.7687 |
| scr_l_fhd_dark | 0.7083 -> 0.7260 | 0.7428 -> 0.7493 | 0.7489 -> 0.7537 |
| scr_native | 0.7695 -> 0.7778 | 0.7947 -> 0.8001 | 0.7989 -> 0.8047 |
| scr_p_fhd_blur | 0.7500 -> 0.7591 | 0.7691 -> 0.7751 | 0.7742 -> 0.7797 |
| scr_p_fhd_dark | 0.7545 -> 0.7651 | 0.7744 -> 0.7845 | 0.7797 -> 0.7884 |
| scr_p_fhd_dark_jpg | 0.7543 -> 0.7656 | 0.7739 -> 0.7822 | 0.7786 -> 0.7862 |
| scr_p_fhd_feed | 0.7567 -> 0.7647 | 0.7791 -> 0.7854 | 0.7844 -> 0.7888 |
| scr_p_fhd_post | 0.5442 -> 0.5669 | 0.5848 -> 0.5922 | 0.5890 -> 0.5958 |
| scr_p_fhd_reshare | 0.6268 -> 0.6405 | 0.6673 -> 0.6760 | 0.6696 -> 0.6774 |
| scr_p_fhd_small | 0.3853 -> 0.4082 | 0.4386 -> 0.4532 | 0.4433 -> 0.4569 |
| scr_p_fhd_thumb | 0.5334 -> 0.5587 | 0.5838 -> 0.5961 | 0.5906 -> 0.6006 |
| scr_p_hd_dark | 0.7250 -> 0.7504 | 0.7469 -> 0.7663 | 0.7535 -> 0.7714 |
| scr_p_qhd_dark | 0.7579 -> 0.7697 | 0.7813 -> 0.7877 | 0.7865 -> 0.7923 |
| scr_t_tab_dark | 0.7554 -> 0.7627 | 0.7792 -> 0.7872 | 0.7840 -> 0.7912 |
| script_pages_armenian | 0.8594 -> 0.8608 | 0.8578 -> 0.8593 | 0.8563 -> 0.8577 |
| script_pages_bengali | 0.9385 | 0.9385 | 0.9385 |
| script_pages_ethiopic | 0.7230 -> 0.7487 | 0.7230 -> 0.7487 | 0.7217 -> 0.7474 |
| script_pages_georgian | 0.9526 -> 0.9743 | 0.9550 -> 0.9743 | 0.9550 -> 0.9743 |
| script_pages_gujarati | 0.9326 | 0.9326 | 0.9317 |
| script_pages_gurmukhi | 0.8839 -> 0.8920 | 0.8839 -> 0.8920 | 0.8830 -> 0.8910 |
| script_pages_hebrew | 0.6941 -> 0.6948 | 0.6941 -> 0.6948 | 0.6941 -> 0.6948 |
| script_pages_kannada | 0.8638 | 0.8623 | 0.8609 |
| script_pages_khmer | 0.5717 -> 0.5811 | 0.5717 -> 0.5804 | 0.5717 -> 0.5804 |
| script_pages_lao | 0.3032 -> 0.3442 | 0.3032 -> 0.3442 | 0.3032 -> 0.3442 |
| script_pages_malayalam | 0.8660 | 0.8660 | 0.8646 |
| script_pages_myanmar | 0.6876 -> 0.6879 | 0.6863 | 0.6863 |
| script_pages_oriya | 0.7463 | 0.7463 | 0.7441 |
| script_pages_sinhala | 0.9643 -> 0.9735 | 0.9643 -> 0.9735 | 0.9627 -> 0.9719 |
| script_pages_tamil | 0.9651 -> 0.9722 | 0.9651 -> 0.9722 | 0.9636 -> 0.9707 |
| script_pages_telugu | 0.9086 -> 0.9092 | 0.9086 -> 0.9092 | 0.9086 -> 0.9092 |
| script_pages_tibetan | 0.8512 | 0.8512 | 0.8512 |
| video_cleartext | 0.3030 -> 0.3035 | 0.3004 -> 0.2987 | 0.2991 -> 0.2975 |
| web_ara_dev | 0.6752 -> 0.6754 | 0.6759 -> 0.6740 | 0.6767 -> 0.6748 |
| web_ara_test | 0.7425 -> 0.7423 | 0.7425 -> 0.7419 | 0.7432 -> 0.7425 |
| web_clean | 0.8877 -> 0.8893 | 0.8930 -> 0.8950 | 0.8945 -> 0.8964 |
| web_lang | 0.8496 -> 0.8808 | 0.8499 -> 0.8814 | 0.8502 -> 0.8819 |
| web_lang2 | 0.8287 -> 0.8284 | 0.8297 -> 0.8289 | 0.8325 -> 0.8316 |
| web_practice | 0.5896 -> 0.5914 | 0.6006 -> 0.6020 | 0.6079 -> 0.6093 |

The mean gain over the 52 sets is 0.0125 (`fast`), 0.0094 (`best`) and 0.0089 (`accurate`). The largest losses are 0.0019 (`web_ara_dev` in `best` and
`accurate`), 0.0017 (`video_cleartext`) and 0.0014 (`rico` in `accurate`).

Reported sets (nothing is tuned on them):

| reported set | fast | best | accurate |
|---|---:|---:|---:|
| meme_hard | 0.9107 -> 0.9176 | 0.9249 -> 0.9314 | 0.9270 -> 0.9335 |
| real_bench300 | 0.7367 -> 0.7366 | 0.7385 -> 0.7373 | 0.7401 -> 0.7387 |
| real_cts200 | 0.9039 -> 0.9183 | 0.9019 -> 0.9136 | 0.9008 -> 0.9117 |
| web_51nb | 0.6769 -> 0.6804 | 0.7079 -> 0.7104 | 0.7371 -> 0.7385 |
| web_lang3 | 0.8270 -> 0.8313 | 0.8324 -> 0.8365 | 0.8351 -> 0.8391 |

The table of `fast` was measured just before `--revive-turned` was added. `fast` reads no line turned, so the option is not in its profile.
The scoring of `web_51nb` found an output that was not valid UTF-8: the new look-alike rule wrote an emoji as three bytes. It is fixed there and in the
older rule for Kurdish and Urdu letters, which had the same mistake. Afterwards that image is the only one that changed in `web_51nb`, and no
line changed in `web_lang`, `web_lang2`, `jp_ext_a` and `realdev` (`fast` and `accurate`).

## Text seen from the side and mirror images (24 Dec; engine change, on in all three profiles)

Block letters photographed from the side, thick letters and words standing on a glossy floor were read badly or not at all. Causes, found on
rendered images (turn, thickness, floor text, gloss, chrome and mirror image, alone and together):

- The detector's box is a slanted rectangle. Its crop shears the letters, whose sides are still upright in the picture.
- Seen from the side, a word is squeezed. The readers know wide letters better: a crop 1.5 to 2.2 times as wide reads correctly.
- A mirror image joins the box of its word (the crop then holds two rows, one upside down) or becomes a line of its own.

`--side-text` (`engine/src/side_text.cpp`, stage before the word table) does this for Latin lines below 0.95 confidence:

1. An unsure line right below another one that is this line turned over is dropped. It must have about as many letters.
2. Slanted, narrowing or squeezed lines and those with a mirror image are read again by `v6_small_rec_fg` from a crop with upright sides, 1.5
   times as wide; the upper half too when there is a mirror image. From 0.6 to 0.95 a second round 2.2 times as wide follows.
3. The new reading counts when it is clearly surer or has better known words. It may not lose spaces or bring in letters of another
   script, and the replacement of a line that would have been dropped needs 0.9 or a known word.

No model changed then; since 26 Dec the reader is `v6_small_rec_side` (end of this file). Options: `engine/README.md`.

Words read exactly on 384 rendered images (24 texts, 16 conditions, set `c`) that were not looked at before the rules were final:

| condition | fast | best |
|---|---:|---:|
| turned 55 degrees | 79 % -> 83 % | 79 % -> 88 % |
| turned 65 degrees | 58 % -> 79 % | 62 % -> 83 % |
| turned 72 degrees | 42 % -> 75 % | 50 % -> 75 % |
| thick, turned 40 degrees | 79 % -> 88 % | 83 % -> 88 % |
| thick, turned 55 degrees | 62 % -> 75 % | 79 % -> 79 % |
| thick, turned 65 degrees | 54 % -> 75 % | 62 % -> 79 % |
| text on the floor | 75 % -> 83 % | 83 % -> 92 % |
| all together, 25 degrees | 50 % -> 75 % | 54 % -> 75 % |
| all together, 40 degrees | 42 % -> 67 % | 50 % -> 67 % |
| all together, 55 degrees | 46 % -> 75 % | 50 % -> 71 % |
| all together, 65 degrees | 38 % -> 62 % | 46 % -> 54 % |

The other conditions (flat, 40 degrees, thick from the front, gloss, chrome) did not change. One text is 4 points, so single rows are rough.
These are rendered images; no set of real photos of such text exists here.

Mean time per image, old -> new (12 memes, 10 screenshots, two runs each):

| chip | memes, fast | memes, best | screenshots, fast | screenshots, best |
|---|---:|---:|---:|---:|
| Snapdragon 845 | 496 -> 557 ms | 1014 -> 1077 ms | 204 -> 214 ms | 378 -> 392 ms |
| Snapdragon 865 | 356 -> 386 ms | 676 -> 710 ms | 157 -> 165 ms | 248 -> 266 ms |
| Dimensity 6100+ | 645 -> 681 ms | 1217 -> 1247 ms | 263 -> 272 ms | 422 -> 429 ms |
| Snapdragon 662 | 4746 -> 5194 ms | - | 1741 -> 1723 ms | - |

A lone crop is read on one core (readers are loaded with one thread each), so a single wide line costs 60 to 200 ms on the Snapdragon 845.

Gate against the build of 23 December (word F1, 52 development sets, no set may lose more than 0.002):

| profile | mean change | worst set | best sets |
|---|---:|---|---|
| fast | +0.0004 | none below -0.001 | handwriting_english +0.0055, scene_latin +0.0044, script_pages_khmer +0.0022 |
| best | +0.0002 | curved_totaltext -0.0013 | script_pages_khmer +0.0022 |
| accurate | +0.0002 | curved_totaltext -0.0013 | script_pages_khmer +0.0022 |

Reported sets, never used for tuning, old -> new:

| set | fast | best | accurate |
|---|---:|---:|---:|
| real_bench300 | 0.7366 -> 0.7367 | 0.7373 -> 0.7374 | 0.7387 -> 0.7387 |
| real_cts200 | 0.9183 -> 0.9183 | 0.9136 -> 0.9136 | 0.9117 -> 0.9117 |
| web_51nb | 0.6804 -> 0.6804 | 0.7104 -> 0.7104 | 0.7385 -> 0.7385 |
| web_lang3 | 0.8313 -> 0.8314 | 0.8365 -> 0.8365 | 0.8391 -> 0.8391 |
| meme_hard | 0.9176 -> 0.9181 | 0.9314 -> 0.9317 | 0.9335 -> 0.9338 |

## Junk lines, slanted labels and look-alikes (24 Dec; engine change, on in all three profiles)

No model changed.

1. **Confidence floor for alphabet readers** (`--min-conf-alphabet 0.6`). Texture such as marble, water or asphalt goes to the Latin, Cyrillic or digit
   reader, which gives short strings with low confidence. Such lines are dropped below 0.6, lines of one word below 0.7. Lines with enough known words, lines
   two readers agree on, rescued lines and lines of Tesseract stay. The floor was chosen on the development sets: 0.7 for all
   lines would cost handwriting_ukrainian 0.0068.
2. **Slanted labels** (`--join-tilted 0.7`). The detector cuts a label at 15 to 75 degrees into pieces. Pieces of like height that follow each other
   along the slant become one box.
3. **Degree sign.** `10 oC`, `15ooC` and a ring followed by the one-character sign `℃` get one ring. Fahrenheit only after a number.
4. **Cyrillic capitals that all have Latin twins** (`НЕ КАНТОВАТЬ`): the Cyrillic reading now also replaces a sure Latin one, when it has a
   confidence of 0.9 and the script classifier gives at least 0.8.
5. **Side text** takes a reading from 0.8 when a second view gives nearly the same letters, and short mixes such as `N18` from 0.97.
6. `fast` and `best` got `--tall-restack 1` and `--rescue-min-conf 0.9`, which `accurate` already had.

Mean time per image, old -> new (12 memes, 10 screenshots, two runs each):

| chip | memes, fast | memes, best | screenshots, fast | screenshots, best |
|---|---:|---:|---:|---:|
| Snapdragon 845 | 543 -> 547 ms | 1056 -> 1060 ms | 208 -> 210 ms | 372 -> 379 ms |
| Snapdragon 865 | 389 -> 387 ms | 693 -> 702 ms | 166 -> 166 ms | 269 -> 264 ms |
| Dimensity 6100+ | 684 -> 673 ms | 1241 -> 1240 ms | 278 -> 278 ms | 428 -> 430 ms |
| Snapdragon 662 | 5286 -> 5270 ms | - | 1724 -> 1809 ms | - |

Screenshots on the Snapdragon 662 were timed in a second series of three runs each, because one run of the first series (old build, 1377 ms) was
far from the others (1674 to 1749 ms). In the second series the runs spread from 1631 to 1801 ms (old) and 1733 to 1854 ms (new). The new build is
probably about 5 % slower there; the cause was not looked for.

Gate against the build before (word F1, 52 development sets, no set may lose more than 0.002; the changes against the 23 December build are in brackets):

| profile | mean change | worst set | best sets |
|---|---:|---|---|
| fast | +0.0023 (+0.0027) | script_pages_malayalam -0.0005 | scene_arabic +0.0118, ar_ext_a +0.0103, scene_kurdish +0.0092 |
| best | +0.0012 (+0.0014) | handwriting_ukrainian -0.0007 | scene_arabic +0.0064, script_pages_georgian +0.0048, curved_totaltext +0.0039 |
| accurate | +0.0009 (+0.0012) | handwriting_ukrainian -0.0008 | script_pages_georgian +0.0048, curved_totaltext +0.0039, scene_arabic +0.0035 |

The gain is precision: fewer invented words, not more text found. In five sets that were checked for it (scene_arabic, ar_ext_a, scene_latin,
scr_p_fhd_reshare, rico; `fast` and `best`) recall stayed the same or fell by up to 0.0016 (scene_arabic in `fast`).

Reported sets, never used for tuning, build before -> new:

| set | fast | best | accurate |
|---|---:|---:|---:|
| real_bench300 | 0.7367 -> 0.7381 | 0.7374 -> 0.7380 | 0.7387 -> 0.7393 |
| real_cts200 | 0.9183 -> 0.9203 | 0.9136 -> 0.9144 | 0.9117 -> 0.9124 |
| web_51nb | 0.6804 -> 0.6801 | 0.7104 -> 0.7102 | 0.7385 -> 0.7383 |
| web_lang3 | 0.8314 -> 0.8326 | 0.8365 -> 0.8374 | 0.8391 -> 0.8400 |
| meme_hard | 0.9181 -> 0.9182 | 0.9317 -> 0.9318 | 0.9338 -> 0.9338 |

The rule for `°` followed by `℃` was added after the gate had started. In all gate outputs only one string has that form (`10,6°℃` in web_lang3).

## 64 px reader input for second readings (24 Dec, not shipped)

Idea from SVTRv2: give the reader a taller line picture. `v6_small_rec_fg` was converted for lines 64 px high instead
of 48, without training; one pooling layer was changed so that the height still ends at one row.

On cut-out lines it helps (exact lines, letters and digits only):

| lines | 48 px | 64 px |
|---|---:|---:|
| 339 side-on 3D crops | 81.4 % | 87.3 % |
| 246 lines of curved-text photos | 90.2 % | 92.7 % |
| 278 lines of ordinary photos | 74.8 % | 75.5 % |

For side text the engine already uses a crop 1.5 times wider, which alone gives 87.0 % on the same crops; both together add nothing.

In the engine:

- For every second reading: rejected in `best`, handwriting_english lost 0.016.
- Only for crops narrower than 2.5 times their height: passes the gate, but gains nothing (53 development sets, limit 0.002).

| profile | mean change | worst set | best sets |
|---|---:|---|---|
| best | +0.0000 | documents_forms_receipts -0.0016 | curved_totaltext +0.0040, scene_latin +0.0024, rico +0.0017 |
| accurate | -0.0000 | documents_forms_receipts -0.0014 | rico +0.0015, curved_totaltext +0.0014, scene_latin +0.0013 |

It would need a second copy of the reader in memory (21 MB of weights), so it was left out.

## Two faults when fine-tuning PaddleOCR readers (24 Dec)

Found while preparing the fine-tune for 3D lettering; both are worked around there.

1. **Lines are squeezed to 40 reading steps in training.** The PPLCNetV3 and PPLCNetV4 backbones pool the width to a fixed 40 steps in training mode,
   but use width / 8 when reading. With lines of varying width the reader is then trained on another scale than it is used with, and long lines can have
   more letters than steps. The training code here uses width / 8 in both modes. The fine-tuned readers `cyrd_rec`, `latd_rec` and `arx113_rec`
   were first trained before this was known. All three were trained again at natural width on 28 and 29 Dec: a small gain on real pictures for `cyrd_rec`, nearly
   neutral for `latd_rec` (both in section 18), better on web pages in Arabic script for `arx113_rec` ("Second Arabic-script reader"). The new packs ship as
   `cyrd_rec_v2` and `arx113_rec_v2`, and the Latin one averaged with the official weights as `latd_rec_v3`, because a directory name stands for one set of weights;
   the text of this file uses the names without a number.
2. **Batch-norm statistics drift** when batches hold few or similar lines: the loss on lines the reader already reads rose from about 0 to over 100.
   The training code here keeps the statistics frozen.

With both fixed the first training step has a loss of 7.4 instead of 95.

## Reader for text seen from the side (26 Dec; `models/v6_small_rec_side/`, new model, on in all three profiles)

`--side-text` now uses its own reader, fine-tuned from PaddleOCR `PP-OCRv6_small_rec` (Apache-2.0) for block letters photographed from the side, chrome and
reflections. All other text keeps its reader.

**Training** (Colab L4, 5 epochs, Adam, learning rate 1e-4, DCTC weight 0.2, frozen batch-norm statistics, natural line width). About 280,000 lines:

- cut-outs of 6,628 rendered 3D scenes (Blender; OFL and Apache-2.0 fonts; Poly Haven surroundings, CC0);
- thick letters turned in front of a camera, plain, glossy or like chrome, on Open Images photos (CC BY 2.0);
- ordinary lines in all scripts of the dictionary (Tatoeba, CC BY 2.0 FR);
- lines of photos and pages as the original reader reads them, against forgetting.

No picture of a test set was used.

**Blend.** The tuned reader alone reads 3D lines much better (49.7 -> 74.5 % exact on 322 scenes it never saw) but ordinary photos worse, and it is surer of scraps. The
shipped weights are 30 % tuned and 70 % original. In `fast` and `best` 20, 30, 40 and 50 % were compared (20 % in `fast` only):

| share | 3D scenes, fast | 3D scenes, best | sets that lose more than 0.002 |
|---|---:|---:|---|
| original | 0.5273 | 0.5560 | - |
| 20 % | 0.5527 | - | none |
| 30 % | 0.5536 | 0.5702 | none |
| 40 % | 0.5645 | 0.5778 | script_pages_myanmar -0.0060, x_curved_totaltext -0.0023 |
| 50 % | 0.5675 | 0.5832 | scene_kurdish -0.0022 (`fast`, final gate) |

**Engine rule.** With the new reader alone, Armenian pages lost 0.0024: lines that Tesseract had read correctly gave way to surer Latin nonsense. A line that Tesseract
read in another script now only gives way to a reading with known words, unless its own confidence was below `--min-conf`. With the original reader the rule changes nothing.

**Gate** (word F1, 63 sets, no set may lose more than 0.002). Only pictures on which the side reader is asked were run again; all others are the same by construction
(with the original reader the comparison gives zero differences).

| profile | mean change | worst set | best sets | rendered 3D scenes |
|---|---:|---|---|---:|
| fast | -0.0000 | x_curved_totaltext -0.0013, video_cleartext -0.0013 | curved_totaltext +0.0041 | 0.5273 -> 0.5536 |
| best | +0.0001 | x_scene_arabic -0.0003 | x_curved_totaltext +0.0043, curved_totaltext +0.0013 | 0.5560 -> 0.5702 |
| accurate | +0.0001 | x_scene_arabic -0.0003 | x_curved_totaltext +0.0013, curved_totaltext +0.0013 | 0.5658 -> 0.5789 |

real_bench300, real_cts200, web_51nb, web_lang3 and scene_kurdish change by at most 0.0001. The gain is limited to text seen from the side, and rendered scenes are the
only measure of it. About a quarter of the 3D lines still give no text at all.

**Speed and memory** (12 memes, 12 pictures with side text, 10 screenshots, two runs each, order ABBA): no difference beyond the spread of the runs on Snapdragon 845,
865 and 662 and Dimensity 6100+. On the Snapdragon 662 screenshots looked 5 to 11 % slower, but nine of the ten never ask this reader and the times of the same
picture vary up to twofold there. Peak memory: `fast` the same, `best` up to about 12 MB more (Dimensity 6100+). The download grows by 20.2 MB.

## Photo detector fine-tuned on 3D lettering (24 to 27 Dec, not shipped)

About a quarter of the rendered 3D lines give no text at all, so PP-OCRv6 small det (`v6_small_det_fg`) was fine-tuned three times on a Colab L4 (6,628
rendered scenes with their own boxes, 3,600 photos and 1,847 pages with the original detector's boxes as labels). Runs a and b had wrong training targets (shrink ratio;
teacher boxes grown twice). Run c has corrected ones, 5 epochs, learning rate 1e-4.

Matched boxes (F at IoU 0.5; on photos and pages this is agreement with the original detector, not accuracy):

| weights | 3D scenes | photos | pages |
|---|---:|---:|---:|
| original | 0.634 | 1.000 | 1.000 |
| c, epoch 1 | 0.781 | 0.810 | 0.968 |
| c, epoch 5 | 0.853 | 0.790 | 0.967 |

In the engine (`best`, change of word F1), blended into the original weights:

| blend | 3D scenes | x_curved_totaltext | x_scene_arabic | x_scene_latin | x_scene_japanese | x_documents_forms_receipts |
|---|---:|---:|---:|---:|---:|---:|
| epoch 1, 30 % | +0.0068 | -0.0178 | +0.0149 | +0.0018 | -0.0003 | -0.0013 |
| epoch 1, 60 % | +0.0080 | -0.0098 | +0.0140 | -0.0051 | -0.0003 | -0.0015 |
| epoch 1, 100 % | +0.0182 | -0.0227 | +0.0120 | -0.0156 | -0.0024 | -0.0028 |
| epoch 5, 15 % | +0.0047 | -0.0088 | +0.0112 | +0.0029 | +0.0022 | +0.0002 |
| epoch 5, 30 % | +0.0037 | -0.0144 | +0.0119 | -0.0031 | -0.0017 | -0.0008 |
| epoch 5, 50 % | +0.0068 | -0.0078 | +0.0165 | -0.0034 | -0.0010 | -0.0023 |

Every blend loses on curved text, so none passes (limit 0.002). A likely reason, not tested: all labels are four-cornered boxes. A further attempt should use outlines of
curved lines.

## Small wide pictures (27 Dec; engine change, on in `best` and `accurate`)

The engine took every picture with an aspect of 1.6 or more for a phone screenshot, which gets the tiny detector and no enlargement. That also hit small photos and page
cut-outs: 122 of the 322 rendered 3D scenes never reached the photo detector. `--small-max-aspect 1.8` treats pictures of at most 1100 px (`--small-max-long`) as photos up
to an aspect of 1.8. Larger pictures, among them all phone screenshots, are read as before.

**Myanmar exception.** On fresh Myanmar pages the larger boxes made the reader worse (0.679 -> 0.649). Neither other line heights (`--tess-height` 36 to 44) nor
trimming the empty rows of a line repaired it without harm to other scripts. A picture with at least half of its lines in Myanmar script is therefore read once more without the rule.

**Gate** (word F1; 380 pictures of the development sets can change). Mean change over the 58 sets without the 3D scenes: `best` +0.0025, `accurate` +0.0025.

| profile | 3D scenes | best sets | worst sets |
|---|---:|---|---|
| best | 0.5702 -> 0.5828 | khmer +0.0608, lao +0.0456, telugu +0.0120, x_scene_latin +0.0033 | tibetan -0.0034, oriya -0.0027, rico -0.0014 |
| accurate | 0.5789 -> 0.5864 | khmer +0.0608, lao +0.0456, telugu +0.0120, x_scene_latin +0.0030 | tibetan -0.0034, rico -0.0020 |

Tibetan and Oriya are over the limit of 0.002, by 7 and 19 pages. The exception was made because of a larger fresh sample (rendered script pages with
an aspect of 1.6 to 1.8, `best`; the change was not tuned on it except for Myanmar):

| script | pages | before | after |
|---|---:|---:|---:|
| tibetan | 73 | 0.7962 | 0.8839 |
| oriya | 164 | 0.7134 | 0.7458 |
| tamil | 29 | 0.9614 | 0.9811 |
| hebrew | 97 | 0.6273 | 0.6467 |
| armenian | 69 | 0.8353 | 0.8421 |
| myanmar (with the exception) | 87 | 0.6793 | 0.6791 |

Held-back sets, four pictures affected: real_bench300 +0.0002 / +0.0003, scene_kurdish +0.0073 / +0.0067 (`best` / `accurate`). **Not in `fast`:** there scene_kurdish lost
0.0054 (one picture), and the time matters most there.

**Wider still** (aspect above 1.8) was tried and left out: most scripts gain, but myanmar -0.0203, ckb_practice -0.0165 and tibetan -0.0118, at about twice the time.

**Cost** (`best`, only for these pictures; mean ms of 10 pictures, two runs each, order ABBA). Like other small photos, they now take about twice as long:

| pictures | Snapdragon 845 | Snapdragon 662 |
|---|---:|---:|
| 3D scenes | 212 -> 435 | 1924 -> 3859 |
| photos | 290 -> 517 | 2369 -> 4792 |
| script pages | 490 -> 807 | 3235 -> 6127 |
| small screenshots | 469 -> 654 | 3989 -> 6126 |

Peak memory on them: up to 142 MB more on the Snapdragon 845 (at most 400 MB) and up to 276 MB more on the 662 (at most 565 MB).

## Changes of 29 and 30 December (engine changes and two new sets of weights, on in all three profiles)

What changed in the shipped models and settings.
Numbers are word F1 of `fast` on the phones (Snapdragon 865, Snapdragon 845, Dimensity 6100+, which share the development pictures); intervals are 95 %
over groups of source pictures.

**Base reader without empty columns on screenshots (`--rec-tight 1`).** Line crops were padded to a multiple of 32 pixels. A reader without attention layers
(`v6_tiny_rec_fg`) sees only its near surroundings, and the empty columns at the end of a line cost it letters. On screenshots its width is now rounded to 8 pixels
with nothing added. Readers with attention layers keep the padding they were trained with.

| rule | screenshots | photos | remarks |
|---|---:|---:|---|
| base reader, all pictures | +0.0037 (+0.0012 to +0.0071) | -0.0003 | street signs lose |
| base reader, screenshots only (**on**) | +0.0036 | -0.0005 | 8 sets better, 3 below the limit: scr_thumb -0.0046, scr_p_fhd_feed -0.0034, x_curved_totaltext -0.0026 |
| fixed end of 16 pixels for the attention readers | | | web_ara -0.011, x_scene_arabic -0.009, scene_latin -0.0085: rejected |

**Latin check reader `latd_rec_v3`.** The equal average of `latd_rec_v2` and the official weights it was trained from (`latin_PP-OCRv5_mobile_rec`, Apache-2.0),
converted like its predecessor. No training. Screenshots +0.0034 (+0.0020 to +0.0051), memes +0.0081 (+0.0040 to +0.0127), photos +0.0025 (0 to +0.0055), English
handwriting +0.0069; no set below the limit. Rendered side text -0.008 (-0.024 to +0.008), within the noise. 70 % renewed weights were slightly worse.
The same average does not help the second Arabic-script reader (web_ara -0.032 at one half, -0.006 at 70 %), so `arx113_rec_v2` stays. The renewed Latin reader cannot replace
`ocr-latin` either (screenshots -0.027, documents -0.080).

**Side-text reader `v6_small_rec_side_v2`.** The weights of `v6_small_rec_side` with an output layer cut down to Latin letters, digits and signs: 21.2 -> 12.3 MB.
8 of 1,761 pictures changed, no set by 0.001.

**Reading order (`--reading-order 1`).** Lines are returned column by column. Neighbouring words in the right order: 0.7915 -> 0.8027 over all sets. The word score does not change.

**Tested and left out:** leaving the side-text reader out on flat backgrounds (side text -0.036), one shared Arabic-script reader (Arabic photos -0.15, Kurdish pages
-0.30 for the average of the three), `--screen-ink-prob` (45 of 108 regions the detector was silent on did hold text).

## Which lines to keep (30 Dec; engine change, `--keep-rule 0.25`, on in all three profiles)

Until now fixed limits on the confidence decided which lines are returned, but every reader counts differently: 0.8 from one reader is surer than
0.9 from another. `src/keep_rule.cpp` weighs 31 statistics of a line (confidence, lowest letter probabilities, script classifier, detector score, size, length, kind of
letters, known words, agreement of two readers, number of lines on the page) into the chance that its words are right: a logistic regression on 122,807 lines of the
development pictures, read by three phones. A line below a quarter of the average chance of its page is dropped. A page that is hard to read as a whole keeps its lines.
The rule works after the old limits and only drops.

What the tests showed on the way:

* Bringing rejected lines back does harm (screenshots -0.0009, 22 pictures better, 77 worse); the whole gain is in dropping.
* The rule does not need to know the reader; without it no set falls below the limit, and the rule holds for other profiles.
* The limit relative to the page makes a separate fixed limit useless.
* First labels were wrong for handwriting_ukrainian, whose ground truth holds a line as one word; the labels now use the tokens of the scorer.

Predicted by cross-validation on 6,078 pictures (fitted without the source picture): +0.0030 (95 % +0.0025 to +0.0035), 568 pictures better, 73 worse. Fitted without the
whole family of the set (screenshots, memes, Arabic script, ...): +0.0029. These are the figures to go by. In the engine, `fast`, against the same build without the rule (the final weights are fitted on these pictures too):

| pictures (three phones, 6,078) | word F1 | better / worse |
|---|---:|---:|
| all | +0.0032 (+0.0027 to +0.0038) | 590 / 86 |
| screenshots | +0.0024 (+0.0018 to +0.0029) | 206 / 34 |
| photos | +0.0058 (+0.0047 to +0.0070) | 342 / 47 |
| documents, handwriting | +0.0004 (0 to +0.0010) | 17 / 3 |
| script pages | +0.0004 (+0.0001 to +0.0008) | 12 / 1 |
| rendered side text | +0.0025 (+0.0001 to +0.0063) | 4 / 0 |
| memes | +0.0005 (-0.0003 to +0.0013) | 10 / 2 |

No set below the limit of 0.002; the time does not change.

## Second readings of `best` at the peak of each letter (30 Dec; `--gate-signal-frame peak`, `--cascade-minp-below 0.73`, `--tta-gate-below 0.4`)

`best` reads a line again when its lowest letter probability or its margin is low. Both were taken at the first frame of a letter, where the
probability is still rising; at the peak they find wrong lines better (area under the curve 0.776 against 0.733 for the probability, 0.764 against 0.700 for the margin). The limits were
moved so that as many lines are read again as before. `best`, 4,052 pictures on two phones: +0.0004 (0 to +0.0009), screenshots +0.0010 (+0.0003 to +0.0017), 101 better, 52 worse; one set
below the limit (curved_totaltext -0.0040, 2 of 27 pictures changed). `accurate` reads every line again and is not affected.

## Everything since the readers of 29 December together

The build of 29 December before these changes (readers `cyrd_rec_v2`, `latd_rec_v2`, `arx113_rec_v2`) against the final one, 6,078 development pictures shared by Snapdragon 865, Snapdragon 845 and Dimensity 6100+; word F1 per picture, 95 % intervals over groups of source pictures.

| pictures | `fast` | `best` | `accurate` |
|---|---:|---:|---:|
| all | +0.0043 (+0.0026 to +0.0058) | +0.0024 (+0.0013 to +0.0034) | +0.0021 (+0.0011 to +0.0029) |
| screenshots | +0.0074 (+0.0048 to +0.0105) | +0.0019 (-0.0014 to +0.0045) | +0.0028 (+0.0014 to +0.0041) |
| photos | +0.0066 (+0.0048 to +0.0085) | +0.0039 (+0.0023 to +0.0056) | +0.0033 (+0.0020 to +0.0048) |
| documents, handwriting | +0.0035 (-0.0023 to +0.0087) | +0.0022 (+0.0001 to +0.0045) | +0.0020 (+0.0003 to +0.0043) |
| script pages | +0.0006 (+0.0002 to +0.0011) | +0.0005 (+0.0002 to +0.0008) | +0.0005 (+0.0002 to +0.0008) |
| rendered side text | -0.0036 (-0.0172 to +0.0102) | -0.0023 (-0.0112 to +0.0043) | -0.0024 (-0.0112 to +0.0042) |
| memes | +0.0050 (+0.0026 to +0.0078) | +0.0042 (+0.0010 to +0.0078) | +0.0026 (+0.0008 to +0.0049) |
| better / worse | 799 / 245 | 648 / 246 | 560 / 197 |
| sets below / above the limit of 0.002 | 0 / 30 | 0 / 29 | 0 / 26 |

The single rendered 3D set user_v3d is no part of the limit per set (it is what the row "rendered side text" shows). `--rec-tight` stays on in `best` too: without it 5 of 21 sets of screens fall
below the limit and 145 pictures get worse against 105 better (two phones).

Median time per picture in the same runs, before and after (Snapdragon 865 / 845 / Dimensity 6100+; no alternating runs, so only a rough check): `best` 560 to 546, 768 to 744, 643 to 637 ms; `accurate` 636 to 617,
920 to 874, 749 to 741 ms. `fast` in alternating runs: Snapdragon 845 median 667 to 668 ms, mean 846 to 816 ms.

Held-out sets, read once at the end:

| held-out set (`fast`, Snapdragon 662) | pictures | before | after | better / worse |
|---|---:|---:|---:|---:|
| real_bench300 (screens) | 300 | 0.7375 | 0.7445 | 130 / 38 |
| real_cts200 (many scripts) | 200 | 0.9219 | 0.9295 | 118 / 26 |
| web_51nb (Chinese pages) | 62 | 0.6770 | 0.6886 | 34 / 20 |
| web_lang3 (web pages, many languages) | 127 | 0.8387 | 0.8439 | 57 / 13 |
| web_ara_test (Arabic-script pages) | 37 | 0.7542 | 0.7585 | 12 / 0 |
| scene_kurdish (photos) | 40 | 0.4378 | 0.4521 | 11 / 1 |
| per picture, all | 766 | | +0.0076 (+0.0059 to +0.0093) | 362 / 98 |

The same sets in the other two profiles (Snapdragon 865):

| held-out set | `best` | better / worse | `accurate` | better / worse |
|---|---:|---:|---:|---:|
| real_bench300 | 0.7392 -> 0.7448 | 115 / 32 | 0.7403 -> 0.7449 | 106 / 33 |
| real_cts200 | 0.9152 -> 0.9213 | 106 / 37 | 0.9141 -> 0.9205 | 108 / 24 |
| web_51nb | 0.7100 -> 0.7283 | 37 / 18 | 0.7392 -> 0.7441 | 25 / 19 |
| web_lang3 | 0.8479 -> 0.8501 | 47 / 22 | 0.8496 -> 0.8523 | 47 / 18 |
| web_ara_test | 0.7575 -> 0.7626 | 12 / 0 | 0.7575 -> 0.7626 | 12 / 0 |
| scene_kurdish | 0.4694 -> 0.4727 | 11 / 1 | 0.4653 -> 0.4781 | 10 / 0 |
| per picture, 766 | +0.0065 (+0.0044 to +0.0086) | 328 / 110 | +0.0058 (+0.0041 to +0.0074) | 308 / 94 |

# Changes of 31 December

## Networks at half size (31 Dec, the format of the release)

`python3 tools/opt_ncnn.py IN OUT --half --full-kinds conv3x3` stores weights as 16-bit numbers and leaves the layers as they are. All networks of the three profiles together: 135.3 -> 68.2 MB.

ncnn expands the numbers when it loads them. A processor with 16-bit arithmetic (nearly all since 2018) rounds most weights to 16 bits anyway, so nothing is lost there. The exception are 3x3
convolutions with stride 1: ncnn first transforms their weights in 32 bits (Winograd) and rounds afterwards, so weights that are already rounded end in slightly other values. Tried kind by kind on
24 pictures (Snapdragon 865), only these made a difference; 1x1 and other convolutions, depthwise, deconvolution, fully connected and attention layers made none. They stay at 32 bits, which costs 0.3 MB.

Every value of the output (text, confidence, boxes) compared with the full-size networks, `best`, every third development picture:

| processor | pictures | lines | pictures with any difference |
|---|---:|---:|---:|
| Snapdragon 865 | 676 | 11,232 | 0 |
| Dimensity 6100+ | 676 | 12,225 | 0 |
| Snapdragon 845 | 676 | 11,514 | 0 |

The final build of 31 December with the half-size networks (the new side-text reader included) was checked once more against the full-size run on Snapdragon 865: `best` 676 pictures, `fast` and `accurate`
338 each, 22,040 lines, no difference in any value.

Snapdragon 662 has no 16-bit arithmetic and uses the full 32 bits, so there the rounding shows: in `fast` the text differs on 25 of 144 pictures, in unsure lines and in both directions. The score of the 121
pictures with ground truth in that list is the same (0.7678 and 0.7682, 95 % of the difference -0.0011 to +0.0021, 6 better, 5 worse).

With the final build and the half-size networks, Snapdragon 662, `fast`, held-out sets against the build of 30 December with full-size networks: +0.0026 per picture (95 % +0.0016 to +0.0037), 117 of 766 pictures better, 43 worse,
no set loses more than 0.0006. Alternating runs on 122 development pictures: median 1700 -> 1728 ms, mean 3298 -> 3357 ms; score -0.0010 (-0.0089 to +0.0063), 13 better, 11 worse.

## Side-text reader with rows for the removed letters (31 Dec, `v6_small_rec_side_v3`)

`v6_small_rec_side_v2` kept only Latin letters, digits and signs in its last layer. The removed letters no longer took part in the probabilities, so a sign of another script became a sure Latin letter.
`tools/slice_sink.py` (with `tools/rec_features.cpp`) fits eight extra rows that stand in for them, from the full reader's own scores on 2,150 development crops; no text labels are used. On the held-out
fifth of the crops the mean error of the removed letters' share falls from 0.0893 to 0.0108, and 94 % of the frames of other scripts are recognised as such (0.1 % false). `tools/slice_rec.py --sink` writes
the rows into the pack; the engine reads them as a letter of another script. 588 + 8 classes, 12.3 MB.

The pack is built from the blend of 50 % 3D training and 50 % original weights (30 % before). `best`, 969 pictures that ask this reader, Snapdragon 865 and Dimensity 6100+, against the pack in use:

| blend | rendered 3D lettering | better / worse, all | sets below the limit |
|---|---:|---:|---|
| 30 % | -0.0031 | 3 / 3 | none |
| **50 %** | +0.0266 (95 % +0.0042 to +0.0569) | 15 / 10 | none |
| 70 % | +0.0148 (-0.0088 to +0.0461) | 17 / 20 | x_curved_totaltext -0.0075, script_pages_khmer -0.0069 |

## Icons read as text (31 Dec, `--drop-icon-text 1`)

The second reader of `best` and `accurate` read rows of icons as "f f f f" with high confidence. That was nearly the whole reason why `best` was worse than `fast` on app screenshots. The rule drops a row of one
repeated letter, a lone small Latin letter, a lone sign, and a lone Chinese or Japanese letter on a page of at least four lines with hardly any others. On the saved results of 6,078 pictures: rico +0.0106 in `best`,
+0.0101 in `accurate`, +0.0046 in `fast`; the worst set of `best` loses 0.0004.

## Smaller changes to the rules (31 Dec)

* **Kurdish word list for spaces** (`--ckb-space-lex lex_ckb_v1`, now in all profiles): the spaces of Kurdish lines are checked against Kurdish words, as those of Arabic lines already were.
* **Separators keep their spaces:** when the second reader has the same letters and lacks only spaces beside `· • - – — | > + → ★ ☆`, the first reading stays.
* **Average of the page in `--keep-rule`:** computed a second time without the lines that fell below the limit in the first round.
* **Reading order:** two columns with common baselines are read one after the other when both hold paragraphs; all columns are compared; a row is measured against its average.
* **Language step in `best` and `accurate`:** looks at the text of the first reader too. Vietnamese was never found there, because the larger reader had already dropped its accents.
* **Side text:** a line of another script only gives way to a reading with known words, whichever reader it came from.
* **Persian, Urdu, Pashto and Sindhi digits, capital letters `İ ẞ Ÿ Ə Ș Ț`, embedded Chinese, Thai or Indian text in right-to-left lines:** corrected.

## Everything of 31 December together

6,078 development pictures shared by Snapdragon 865, Snapdragon 845 and Dimensity 6100+, word F1 per picture against the final build of 30 December, 95 % intervals over the source pictures:

| pictures | `fast` | `best` | `accurate` |
|---|---:|---:|---:|
| all | +0.0019 (+0.0006 to +0.0033) | +0.0019 (+0.0006 to +0.0032) | +0.0017 (+0.0004 to +0.0028) |
| screenshots | +0.0020 (+0.0011 to +0.0031) | +0.0029 (+0.0020 to +0.0039) | +0.0028 (+0.0019 to +0.0038) |
| photos | +0.0010 (0 to +0.0019) | +0.0009 (-0.0006 to +0.0023) | +0.0006 (-0.0009 to +0.0020) |
| documents, handwriting | +0.0005 (0 to +0.0012) | -0.0005 (-0.0017 to +0.0003) | -0.0002 (-0.0013 to +0.0006) |
| script pages | 0 | 0 | 0 |
| rendered side text | +0.0109 (-0.0018 to +0.0239) | +0.0096 (-0.0018 to +0.0216) | +0.0086 (-0.0027 to +0.0207) |
| memes | +0.0001 (-0.0002 to +0.0006) | 0 | 0 |
| better / worse | 267 / 93 | 234 / 79 | 229 / 80 |
| sets below / above the limit of 0.002 | 0 / 4 | 0 / 4 | 0 / 3 |
| app screens (rico) | 0.8839 -> 0.8905 | 0.8747 -> 0.8872 | 0.8744 -> 0.8860 |
| screenshots (realdev) | 0.7403 -> 0.7431 | 0.7383 -> 0.7437 | 0.7383 -> 0.7434 |

On app screens the distance between `best` and `fast` falls from 0.0092 to 0.0033; on realdev `best` is no longer behind.

Speed, alternating runs on Snapdragon 865, 168 pictures, three runs each, fastest run per picture: `fast` mean 565 -> 572 ms (median 488 -> 475), `best` mean 764 -> 776 ms (median 639 -> 670).
Repeated runs of the same build differ by about as much.

Held-out sets, read once at the end (Snapdragon 865):

| held-out set | `fast` | better / worse | `best` | better / worse | `accurate` | better / worse |
|---|---:|---:|---:|---:|---:|---:|
| real_bench300 (screens, 300) | 0.7461 -> 0.7484 | 42 / 2 | 0.7448 -> 0.7488 | 58 / 2 | 0.7449 -> 0.7492 | 64 / 1 |
| real_cts200 (many scripts, 200) | 0.9304 -> 0.9313 | 25 / 6 | 0.9213 -> 0.9301 | 67 / 5 | 0.9205 -> 0.9308 | 69 / 5 |
| web_51nb (Chinese pages, 62) | 0.6909 -> 0.6911 | 4 / 1 | 0.7283 -> 0.7286 | 4 / 0 | 0.7441 -> 0.7444 | 4 / 0 |
| web_lang3 (web pages, many languages, 127) | 0.8459 -> 0.8461 | 8 / 2 | 0.8501 -> 0.8506 | 14 / 2 | 0.8523 -> 0.8528 | 15 / 2 |
| web_ara_test (Arabic-script pages, 37) | 0.7625 -> 0.7628 | 2 / 0 | 0.7626 -> 0.7629 | 2 / 0 | 0.7626 -> 0.7629 | 2 / 0 |
| scene_kurdish (photos, 40) | 0.4591 -> 0.4601 | 0 / 0 | 0.4727 -> 0.4737 | 2 / 0 | 0.4781 -> 0.4792 | 2 / 0 |
| per picture, 766 | +0.0018 (+0.0012 to +0.0025) | 81 / 11 | +0.0048 (+0.0037 to +0.0059) | 147 / 9 | +0.0054 (+0.0042 to +0.0066) | 156 / 8 |

## Release 2026.12.31 against 2026.12.27

Both releases on the same phone. Held-out sets, Snapdragon 865:

| held-out set | `fast` | better / worse | `best` | better / worse | `accurate` | better / worse |
|---|---:|---:|---:|---:|---:|---:|
| real_bench300 (screens, 300) | 0.7396 -> 0.7484 | 146 / 37 | 0.7391 -> 0.7488 | 138 / 32 | 0.7403 -> 0.7492 | 134 / 28 |
| real_cts200 (many scripts, 200) | 0.9201 -> 0.9313 | 130 / 27 | 0.9144 -> 0.9301 | 138 / 19 | 0.9136 -> 0.9308 | 134 / 14 |
| web_51nb (Chinese pages, 62) | 0.6802 -> 0.6911 | 34 / 19 | 0.7102 -> 0.7286 | 38 / 18 | 0.7394 -> 0.7444 | 27 / 19 |
| web_lang3 (web pages, many languages, 127) | 0.8345 -> 0.8461 | 64 / 17 | 0.8400 -> 0.8506 | 61 / 22 | 0.8421 -> 0.8528 | 61 / 18 |
| web_ara_test (Arabic-script pages, 37) | 0.7449 -> 0.7628 | 23 / 5 | 0.7447 -> 0.7629 | 23 / 5 | 0.7452 -> 0.7629 | 23 / 5 |
| scene_kurdish (photos, 40) | 0.4447 -> 0.4601 | 12 / 1 | 0.4624 -> 0.4737 | 11 / 1 | 0.4632 -> 0.4792 | 10 / 0 |
| per picture, 766 | +0.0118 (+0.0092 to +0.0148) | 409 / 106 | +0.0136 (+0.0108 to +0.0165) | 409 / 97 | +0.0131 (+0.0105 to +0.0159) | 389 / 84 |

Development pictures (2,026 shared by Snapdragon 845 and Dimensity 6100+), word F1 per picture, 95 % intervals over pictures; no set loses more than 0.002:

| pictures | `fast` | better / worse | `best` | better / worse |
|---|---:|---:|---:|---:|
| all | +0.0082 (+0.0057 to +0.0109) | 663 / 232 | +0.0059 (+0.0039 to +0.0083) | 555 / 245 |
| screenshots | +0.0087 (+0.0054 to +0.0125) | 446 / 177 | +0.0063 (+0.0039 to +0.0086) | 384 / 164 |
| photos | +0.0068 (+0.0031 to +0.0109) | 142 / 36 | +0.0044 (-0.0001 to +0.0086) | 100 / 46 |
| documents, handwriting | +0.0076 (-0.0007 to +0.0153) | 18 / 4 | +0.0045 (+0.0009 to +0.0089) | 16 / 7 |
| memes | +0.0100 (+0.0039 to +0.0165) | 42 / 12 | +0.0045 (+0.0005 to +0.0089) | 41 / 26 |
| script pages | +0.0007 (+0.0001 to +0.0013) | 5 / 0 | +0.0017 (+0.0002 to +0.0040) | 7 / 0 |
| rendered side text | +0.0241 (-0.0117 to +0.0602) | 10 / 3 | +0.0205 (-0.0009 to +0.0449) | 7 / 2 |

Speed, 168 development pictures of all kinds, Snapdragon 865, order ABBA, the faster of two runs per picture: `fast` median 496 -> 494 ms, mean 570 -> 580 ms; `best` median 713 -> 662 ms, mean 798 -> 780 ms.
