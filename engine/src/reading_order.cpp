#include "reading_order.h"

#include <algorithm>
#include <cmath>

namespace quesel_ocr {
namespace {

using Index = std::vector<size_t>;

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

struct Order {
    const std::vector<OrderBox>& b;

    bool leftwards(const Index& in) const {
        size_t n = 0;
        for (size_t i : in) n += b[i].rtl;
        return 2 * n > in.size();
    }

    // Boxes that share more than half of their height are one row.
    Index rows(Index in) const {
        std::stable_sort(in.begin(), in.end(), [&](size_t p, size_t q) { return b[p].y0 + b[p].y1 < b[q].y0 + b[q].y1; });
        std::vector<Index> out;
        for (size_t i : in) {
            if (!out.empty()) {
                // Measured against the average of the row, so that a staircase does not become one row.
                float y0 = 0.f, y1 = 0.f;
                for (size_t k : out.back()) {
                    y0 += b[k].y0;
                    y1 += b[k].y1;
                }
                y0 /= out.back().size();
                y1 /= out.back().size();
                const OrderBox& q = b[i];
                if (std::min(y1, q.y1) - std::max(y0, q.y0) > 0.5f * std::min(y1 - y0, q.y1 - q.y0)) {
                    out.back().push_back(i);
                    continue;
                }
            }
            out.push_back({i});
        }
        Index r;
        for (Index& row : out) {
            const bool left = leftwards(row);
            std::stable_sort(row.begin(), row.end(), [&](size_t p, size_t q) { return left ? b[p].x0 > b[q].x0 : b[p].x0 < b[q].x0; });
            r.insert(r.end(), row.begin(), row.end());
        }
        return r;
    }

    // Vertical lines: from right to left, those one below the other from top to bottom.
    Index columns(Index in) const {
        std::stable_sort(in.begin(), in.end(), [&](size_t p, size_t q) { return b[p].x0 + b[p].x1 > b[q].x0 + b[q].x1; });
        std::vector<Index> out;
        for (size_t i : in) {
            if (!out.empty()) {
                const OrderBox &p = b[out.back().front()], &q = b[i];
                if (std::min(p.x1, q.x1) - std::max(p.x0, q.x0) > 0.5f * std::min(p.x1 - p.x0, q.x1 - q.x0)) {
                    out.back().push_back(i);
                    continue;
                }
            }
            out.push_back({i});
        }
        Index r;
        for (Index& c : out) {
            std::stable_sort(c.begin(), c.end(), [&](size_t p, size_t q) { return b[p].y0 < b[q].y0; });
            r.insert(r.end(), c.begin(), c.end());
        }
        return r;
    }

    // Groups separated by an empty stripe wider than `gap`, across (x) or down (y) the page.
    std::vector<Index> cut(Index in, bool across, float gap) const {
        const auto lo = [&](size_t i) { return across ? b[i].x0 : b[i].y0; };
        const auto hi = [&](size_t i) { return across ? b[i].x1 : b[i].y1; };
        std::stable_sort(in.begin(), in.end(), [&](size_t p, size_t q) { return lo(p) < lo(q); });
        std::vector<Index> out;
        float end = 0.f;
        for (size_t i : in) {
            if (out.empty() || lo(i) - end > gap) out.emplace_back();
            end = out.back().empty() ? hi(i) : std::max(end, hi(i));
            out.back().push_back(i);
        }
        return out;
    }

    // Columns of running text, not of a table or a grid of buttons.
    bool text_columns(const std::vector<Index>& c) const {
        size_t full = 0;
        for (const Index& k : c) {
            if (k.size() < 2) return false;
            full += k.size() >= 3;
            float x0 = b[k[0]].x0, x1 = b[k[0]].x1;
            std::vector<float> w;
            for (size_t i : k) {
                x0 = std::min(x0, b[i].x0);
                x1 = std::max(x1, b[i].x1);
                w.push_back(b[i].x1 - b[i].x0);
            }
            if (median(w) < 0.5f * (x1 - x0)) return false;
        }
        if (full < 2) return false;
        // Paragraphs: five or more long lines, closely below each other, that nearly fill the column.
        // Two columns of a paper or a magazine often share their baselines.
        const auto extent = [&](const Index& k) {
            float x0 = b[k[0]].x0, x1 = b[k[0]].x1;
            for (size_t i : k) {
                x0 = std::min(x0, b[i].x0);
                x1 = std::max(x1, b[i].x1);
            }
            return x1 - x0;
        };
        const auto paragraph = [&](const Index& k) {
            if (k.size() < 5) return false;
            std::vector<float> w, h, aspect, y, step;
            for (size_t i : k) {
                w.push_back(b[i].x1 - b[i].x0);
                h.push_back(b[i].y1 - b[i].y0);
                aspect.push_back(w.back() / std::max(1.f, h.back()));
                y.push_back(0.5f * (b[i].y0 + b[i].y1));
            }
            std::sort(y.begin(), y.end());
            for (size_t n = 1; n < y.size(); ++n) step.push_back(y[n] - y[n - 1]);
            return median(w) >= 0.8f * extent(k) && median(aspect) >= 10.f && median(step) <= 1.85f * median(h);
        };
        // The columns of a page are about equally wide, those of a receipt are not.
        bool prose = std::all_of(c.begin(), c.end(), paragraph);
        for (size_t k = 1; prose && k < c.size(); ++k) {
            const float p = extent(c[k - 1]), q = extent(c[k]);
            prose = std::max(p, q) <= 1.5f * std::min(p, q);
        }
        if (prose) return true;
        for (size_t k = 1; k < c.size(); ++k) {
            size_t level = 0;
            for (size_t i : c[k - 1])
                level += std::any_of(c[k].begin(), c[k].end(), [&](size_t j) {
                    return std::fabs(b[i].y0 + b[i].y1 - b[j].y0 - b[j].y1) < 0.3f * (b[i].y1 - b[i].y0);
                });
            if (2 * level >= std::min(c[k - 1].size(), c[k].size())) return false;
        }
        return true;
    }

    Index page(const Index& in, int depth) const {
        if (in.size() < 2) return in;
        if (std::all_of(in.begin(), in.end(), [&](size_t i) { return b[i].vertical; })) return columns(in);
        if (depth > 12) return rows(in);
        std::vector<float> t;
        for (size_t i : in) t.push_back(std::min(b[i].x1 - b[i].x0, b[i].y1 - b[i].y0));
        const float size = median(t);
        std::vector<Index> parts = cut(in, true, 0.6f * size);
        if (parts.size() > 1 && text_columns(parts)) {
            if (leftwards(in)) std::reverse(parts.begin(), parts.end());
        } else {
            parts = cut(in, false, 0.5f * size);
            if (parts.size() < 2) return rows(in);
        }
        Index r;
        for (const Index& p : parts) {
            const Index q = page(p, depth + 1);
            r.insert(r.end(), q.begin(), q.end());
        }
        return r;
    }
};

}  // namespace

std::vector<size_t> reading_order(const std::vector<OrderBox>& boxes) {
    Index all(boxes.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    return Order{boxes}.page(all, 0);
}

}  // namespace quesel_ocr
