// Numbers of a second Arabic-script reading put into the first one.
#pragma once

#include "recognizer.h"

namespace quesel_ocr {

// The line may hold a number: a digit, an ain standing alone (the Arabic reader writes one for
// an 8 or a 4), or a wide stretch without characters.
bool may_hold_number(const RecOutcome& line);

// base and alt are two readings of the same crop. Every stretch of the line where either has
// digits, with no letters between them, takes alt's characters if alt has digits there
// (of the same number only the digit codes and the spaces around it); the rest stays base's. Returns the number of changed stretches; 0 leaves *out alone.
int merge_numbers(const RecOutcome& base, const RecOutcome& alt, RecOutcome* out);

}  // namespace quesel_ocr
