#include "ctc_align.h"

#include "util.h"

#include <algorithm>
#include <cmath>

namespace quesel_ocr {

namespace {

Point map_point(const std::array<double, 9>& m, double x, double y) {
    const double w = m[6] * x + m[7] * y + m[8];
    const double iw = (std::abs(w) > 1e-12) ? (1.0 / w) : 1.0;
    Point p;
    p.x = static_cast<float>((m[0] * x + m[1] * y + m[2]) * iw);
    p.y = static_cast<float>((m[3] * x + m[4] * y + m[5]) * iw);
    return p;
}

std::array<Point, 4> crop_quad(const std::array<double, 9>& m, double x0,
                               double x1, double height) {
    std::array<Point, 4> q;
    q[0] = map_point(m, x0, 0.0);
    q[1] = map_point(m, x1, 0.0);
    q[2] = map_point(m, x1, height);
    q[3] = map_point(m, x0, height);
    return q;
}

bool is_space(const std::string& s) {
    return s == " " || s == "\t" || s == "\n" || s == "\r";
}

struct Box {
    double x0 = 0.0;
    double x1 = 0.0;
};

// Frame span -> crop-x box, with the same blank-frame extension and clamping as
// the historical ctc_align.
std::vector<Box> span_boxes(const std::vector<CtcCharSpan>& spans, int resized_width,
                            int num_frames, int padded_width) {
    const int stride_width = padded_width > 0 ? padded_width : resized_width;
    const double stride =
        static_cast<double>(stride_width) / static_cast<double>(num_frames);
    std::vector<Box> boxes(spans.size());
    for (size_t i = 0; i < spans.size(); ++i) {
        int first = std::clamp(spans[i].first_frame, 0, num_frames - 1);
        int last = std::clamp(spans[i].last_frame, first, num_frames - 1);
        double x0 = static_cast<double>(first) * stride;
        double x1 = static_cast<double>(last + 1) * stride;

        // Extend halfway into an adjacent blank frame.  A frame is blank when
        // it is not the last frame of the previous emitter and not the first
        // frame of the next emitter (space is a non-blank class).
        const bool left_blank =
            first > 0 &&
            (i == 0 || spans[i - 1].last_frame < first - 1);
        const bool right_blank =
            last < num_frames - 1 &&
            (i + 1 == spans.size() || spans[i + 1].first_frame > last + 1);
        if (left_blank) x0 -= 0.5 * stride;
        if (right_blank) x1 += 0.5 * stride;

        x0 = std::clamp(x0, 0.0, static_cast<double>(resized_width));
        x1 = std::clamp(x1, 0.0, static_cast<double>(resized_width));
        if (x1 < x0) x1 = x0;
        boxes[i] = {x0, x1};
    }
    return boxes;
}

// Shared char/word assembly.  quad(x0, x1) maps a crop-pixel x range to an
// image quad; x coordinates passed to it are already in crop pixels.
template <typename QuadFn>
CtcAlignResult align_spans(const std::vector<CtcCharSpan>& spans, int resized_width,
                           int num_frames, int padded_width, int crop_width,
                           QuadFn quad) {
    CtcAlignResult out;
    if (spans.empty() || resized_width <= 0 || num_frames <= 0) return out;

    const double crop_sx =
        crop_width > 0 ? static_cast<double>(crop_width) / resized_width : 1.0;
    const std::vector<Box> boxes = span_boxes(spans, resized_width, num_frames,
                                              padded_width);

    for (size_t i = 0; i < spans.size(); ++i) {
        Char ch;
        ch.text = spans[i].text;
        ch.points = quad(boxes[i].x0 * crop_sx, boxes[i].x1 * crop_sx);
        out.chars.push_back(ch);
    }

    // Split on spaces; a word spans the union of its characters along the
    // line direction (crop x).
    bool active = false;
    std::string text;
    double wx0 = 0.0, wx1 = 0.0;
    double prob_sum = 0.0;
    int prob_count = 0;
    auto flush = [&]() {
        if (!active) return;
        Word w;
        w.text = text;
        w.points = quad(wx0 * crop_sx, wx1 * crop_sx);
        w.confidence =
            prob_count > 0 ? static_cast<float>(prob_sum / prob_count) : 0.f;
        out.words.push_back(w);
        active = false;
        text.clear();
        prob_sum = 0.0;
        prob_count = 0;
    };
    for (size_t i = 0; i < spans.size(); ++i) {
        if (is_space(spans[i].text)) {
            flush();
            continue;
        }
        // An Arabic-script letter next to a Latin letter or digit starts a new
        // word (the reader's text gets the same split, split_arabic_ltr).
        if (active && i > 0 && !is_space(spans[i - 1].text) &&
            arabic_ltr_boundary_visual(spans[i - 1].text, spans[i].text))
            flush();
        if (!active) {
            active = true;
            wx0 = boxes[i].x0;
            wx1 = boxes[i].x1;
        } else {
            wx0 = std::min(wx0, boxes[i].x0);
            wx1 = std::max(wx1, boxes[i].x1);
        }
        text += spans[i].text;
        prob_sum += spans[i].prob;
        ++prob_count;
    }
    flush();
    return out;
}

// Quad of a span inside a restacked row: interpolate along the cell quad's
// edges.  q[0]->q[1] runs along the line direction, q[3]->q[2] is the far edge.
std::array<Point, 4> cell_span_quad(const std::vector<CtcCell>& cells, double x0,
                                    double x1) {
    std::array<Point, 4> q{};
    if (cells.empty()) return q;
    auto lerp = [](const Point& a, const Point& b, double f) {
        Point p;
        p.x = static_cast<float>(a.x + f * (b.x - a.x));
        p.y = static_cast<float>(a.y + f * (b.y - a.y));
        return p;
    };
    // First and last overlapping cell in cell order; cells cover the row from
    // left to right, so a span is a contiguous run (a span in a gap snaps to
    // the nearest cell edge).
    int first = -1, last = -1;
    for (size_t k = 0; k < cells.size(); ++k) {
        const CtcCell& c = cells[k];
        if (c.x1 <= c.x0) continue;
        if (x0 >= c.x1 || x1 <= c.x0) continue;
        if (first < 0) first = static_cast<int>(k);
        last = static_cast<int>(k);
    }
    if (first < 0) {
        // No overlap: snap to the nearest cell and produce a zero-width quad
        // at the matching edge, so every character still gets a box.
        double best = 1e30;
        int bk = 0;
        for (size_t k = 0; k < cells.size(); ++k) {
            const CtcCell& c = cells[k];
            const double d = x1 <= c.x0 ? c.x0 - x1 : x0 - c.x1;
            if (d < best) {
                best = d;
                bk = static_cast<int>(k);
            }
        }
        const CtcCell& c = cells[static_cast<size_t>(bk)];
        const double f = x1 <= c.x0 ? 0.0 : 1.0;
        q[0] = lerp(c.quad[0], c.quad[1], f);
        q[1] = q[0];
        q[2] = lerp(c.quad[3], c.quad[2], f);
        q[3] = q[2];
        return q;
    }
    const CtcCell& cf = cells[static_cast<size_t>(first)];
    const CtcCell& cl = cells[static_cast<size_t>(last)];
    const double a0 = std::max(x0, cf.x0);
    const double b1 = std::min(x1, cl.x1);
    const double f0 = std::clamp((a0 - cf.x0) / (cf.x1 - cf.x0), 0.0, 1.0);
    const double f1 = std::clamp((b1 - cl.x0) / (cl.x1 - cl.x0), 0.0, 1.0);
    q[0] = lerp(cf.quad[0], cf.quad[1], f0);
    q[1] = lerp(cl.quad[0], cl.quad[1], f1);
    q[2] = lerp(cl.quad[3], cl.quad[2], f1);
    q[3] = lerp(cf.quad[3], cf.quad[2], f0);
    return q;
}

}  // namespace

CtcAlignResult ctc_align(const std::vector<CtcCharSpan>& spans,
                         int resized_width, int num_frames,
                         const std::array<double, 9>& crop_to_image,
                         double crop_height, int crop_width, int padded_width) {
    return align_spans(
        spans, resized_width, num_frames, padded_width, crop_width,
        [&](double x0, double x1) {
            return crop_quad(crop_to_image, x0, x1, crop_height);
        });
}

CtcAlignResult ctc_align_cells(const std::vector<CtcCharSpan>& spans,
                               int resized_width, int num_frames,
                               const std::vector<CtcCell>& cells, int crop_width,
                               int padded_width) {
    return align_spans(
        spans, resized_width, num_frames, padded_width, crop_width,
        [&](double x0, double x1) { return cell_span_quad(cells, x0, x1); });
}

}  // namespace quesel_ocr
