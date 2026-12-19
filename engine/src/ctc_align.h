#ifndef QUESEL_OCR_CTC_ALIGN_H
#define QUESEL_OCR_CTC_ALIGN_H

#include <array>
#include <string>
#include <vector>

#include "quesel_ocr/quesel_ocr.h"

namespace quesel_ocr {

// One character emitted by CTC greedy decoding.  `first_frame`/`last_frame`
// are the inclusive frame range of the argmax class run that produced it
// (frames where the argmax equals the character's class).  `prob` is the
// argmax probability on the emission frame.
struct CtcCharSpan {
    std::string text;  // one UTF-8 character, " " for the space class
    int first_frame = 0;
    int last_frame = 0;
    float prob = 0.f;
    // Frame with the highest argmax probability inside the span (ASCII peak
    // of the CTC spike) and the second-best class probability on that frame.
    // Used by the post-recognition gap splitter and edge pruning.
    int peak_frame = 0;
    float prob2 = 0.f;
    // Top-1 probability on peak_frame (prob above is the emission-frame one).
    float peak_prob = 0.f;
};

struct CtcAlignResult {
    std::vector<Word> words;
    std::vector<Char> chars;
};

// Maps greedy CTC character spans to image-space quads.
//
// inputs:
//   spans           emitted characters in decoded order (including spaces)
//   resized_width   recogniser input width before padding (crop width scale)
//   num_frames      number of output frames T from the recogniser
//   crop_to_image   row-major 3x3 homography mapping crop pixels to image
//   crop_height     height of the crop that was fed to the recogniser
//   crop_width      width of the crop that was fed to the recogniser; when
//                   > 0, resized-width x coordinates are scaled to crop pixels
//                   by crop_width / resized_width (0 = no scaling)
//   padded_width    padded input width (multiple of 32) actually fed to the
//                   network; when > 0 it gives the network horizontal stride
//                   as padded_width / num_frames.  When 0, the stride is
//                   resized_width / num_frames.
//
// Frame t covers [t*stride, (t+1)*stride] in crop x coordinates.  A character
// span is extended by half a stride into a neighbouring blank frame and
// clamped to [0, resized_width].  Words are split on space spans; each word
// quad is the union of its characters along the line direction.
CtcAlignResult ctc_align(const std::vector<CtcCharSpan>& spans,
                         int resized_width, int num_frames,
                         const std::array<double, 9>& crop_to_image,
                         double crop_height, int crop_width = 0,
                         int padded_width = 0);

// One cell of a restacked line (--tall-restack): a stretch of the restacked
// row [x0, x1) in crop pixels that came from one character cell of the upright
// column; `quad` is that cell's image-space quad.  q[0]->q[1] runs along the
// line direction (row x), q[3]->q[2] is the far edge, so a sub-span of the row
// interpolates along the q[0]/q[1] and q[3]/q[2] edges.
struct CtcCell {
    double x0 = 0.0;
    double x1 = 0.0;
    std::array<Point, 4> quad{};
};

// Like ctc_align, but for a crop assembled from cells (a restacked vertical
// column): character and word quads are built from the cells a span covers,
// which maps each character back to its own cell instead of one affine
// transform.
CtcAlignResult ctc_align_cells(const std::vector<CtcCharSpan>& spans,
                               int resized_width, int num_frames,
                               const std::vector<CtcCell>& cells, int crop_width,
                               int padded_width = 0);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_CTC_ALIGN_H
