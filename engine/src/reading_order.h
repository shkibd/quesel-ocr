// Reading order of the lines of a page, from their boxes and writing directions alone.
#ifndef QUESEL_OCR_READING_ORDER_H
#define QUESEL_OCR_READING_ORDER_H

#include <cstddef>
#include <vector>

namespace quesel_ocr {

struct OrderBox {
    float x0 = 0.f, y0 = 0.f, x1 = 0.f, y1 = 0.f;
    bool rtl = false;       // the line is in a right-to-left script
    bool vertical = false;  // the line runs from top to bottom
};

// Indices of `boxes` in reading order. The page is cut again and again at empty stripes: into
// columns of running text where there are some, otherwise into blocks one below the other. Cells of
// a table (short lines at the same heights in neighbouring columns) are read row by row. Rows and
// columns run from right to left where most lines are in a right-to-left script or vertical.
std::vector<size_t> reading_order(const std::vector<OrderBox>& boxes);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_READING_ORDER_H
