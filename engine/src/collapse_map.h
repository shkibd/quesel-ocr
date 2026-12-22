// Row mapping of --det-collapse-bands: collapsed page -> original page.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace quesel_ocr {

// Original row of position y on the collapsed page; kept[i] is the original row of row i,
// `center` the vertical centre of the box y belongs to.
//
// A box is wider than its text (unclip padding), so next to a cut its edge can lie past the
// cut, in the rows kept at the band's far side. Mapped literally that edge jumps over the whole
// band and the box grows 2-3x; the line then reads as junk and is dropped. An edge at most
// `keep` rows past the first cut seen from the centre therefore stays on the centre's side; an
// edge further out has reached content behind the band and is mapped literally.
inline float uncollapse_y(const std::vector<int>& kept, int keep, float y, float center) {
    const int n = static_cast<int>(kept.size());
    auto at = [&](int i) { return static_cast<float>(kept[static_cast<size_t>(i)]); };
    if (n == 0) return y;
    if (n == 1) return at(0) + y;
    const int c = std::max(0, std::min(n - 1, static_cast<int>(std::lround(center))));
    const int dir = y < static_cast<float>(c) ? -1 : 1;
    for (int i = c; i + dir >= 0 && i + dir < n && static_cast<float>(dir) * (y - static_cast<float>(i)) > 0.f; i += dir) {
        if (std::abs(kept[static_cast<size_t>(i + dir)] - kept[static_cast<size_t>(i)]) <= 1) continue;
        const float past = y - static_cast<float>(i);
        if (std::fabs(past) <= static_cast<float>(keep)) return at(i) + past;
        break;
    }
    if (y <= 0.f) return at(0) + y;
    if (y >= static_cast<float>(n - 1)) return at(n - 1) + (y - static_cast<float>(n - 1));
    const int i = static_cast<int>(y);
    return at(i) + (y - static_cast<float>(i)) * (at(i + 1) - at(i));
}

}  // namespace quesel_ocr
