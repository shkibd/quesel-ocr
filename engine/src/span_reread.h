#ifndef QUESEL_OCR_SPAN_REREAD_H
#define QUESEL_OCR_SPAN_REREAD_H

#include "recognizer.h"

namespace quesel_ocr {

// --cascade-span: a stretch of whole words of a line, in output frames of its reading.
struct FrameSpan {
    int from = 0;  // first frame
    int to = 0;    // one past the last frame
    size_t char_from = 0, char_to = 0;  // characters of the reading inside (RecOutcome::chars)
};

// The words of a line that hold its unsure characters, from the first to the last of them, cut in the
// middle of the spaces around them. False when there is no unsure word, the line has one word only,
// or the stretch covers more than max_share of the line's frames.
bool unsure_span(const RecOutcome& oc, double max_share, FrameSpan* span);

// The reading `line` with the characters of `span` replaced by the reading `part` of just that stretch.
RecOutcome with_span(const RecOutcome& line, const FrameSpan& span, const RecOutcome& part);

}  // namespace quesel_ocr

#endif
