#ifndef QUESEL_OCR_REC_LINES_H
#define QUESEL_OCR_REC_LINES_H

#include <string>

#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

// Analysis mode: recognise one line per manifest entry, no detector.
// Manifest line: IMAGE_PATH|X1,Y1;X2,Y2;X3,Y3;X4,Y4|GT_TEXT
// (GT_TEXT may be empty).  Writes one JSONL record per line.  Used to
// measure a reader's ceiling on GT polygons (tools/arab17_crops.py).
int run_rec_lines(const std::string& list_path, const std::string& out_path,
                  const Options& opts, double pad_frac);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_REC_LINES_H
