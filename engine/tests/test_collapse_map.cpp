// Box edges next to a cut band must stay on their line's side (collapse_map.h).
#include <cstdio>
#include <vector>

#include "../src/collapse_map.h"

static int failures = 0;
#define NEAR(a, b)                                                                      \
    do {                                                                                \
        const float va = (a), vb = (b);                                                 \
        if (std::fabs(va - vb) > 0.01f) {                                               \
            std::printf("line %d: %s = %.2f, want %.2f\n", __LINE__, #a, va, vb);      \
            ++failures;                                                                 \
        }                                                                               \
    } while (0)

int main() {
    using quesel_ocr::uncollapse_y;
    // Text rows 0-99, blank band 100-299 cut to 100-107 + 292-299, text rows 300-399.
    std::vector<int> kept;
    for (int y = 0; y < 108; ++y) kept.push_back(y);
    for (int y = 292; y < 400; ++y) kept.push_back(y);
    const int keep = 16;
    // the line below the band (centre row 130 = original 314): padding past the cut
    NEAR(uncollapse_y(kept, keep, 103.f, 130.f), 287.f);
    NEAR(uncollapse_y(kept, keep, 145.f, 130.f), 329.f);
    // the line above the band (centre 90): padding past the cut
    NEAR(uncollapse_y(kept, keep, 112.f, 90.f), 112.f);
    NEAR(uncollapse_y(kept, keep, 75.f, 90.f), 75.f);
    // a box that reaches real text behind the band is mapped literally
    NEAR(uncollapse_y(kept, keep, 60.f, 130.f), 60.f);
    NEAR(uncollapse_y(kept, keep, 150.f, 90.f), 334.f);
    // outside the page, no cut, single row
    NEAR(uncollapse_y(kept, keep, -4.f, 10.f), -4.f);
    NEAR(uncollapse_y(kept, keep, 219.f, 200.f), 403.f);
    NEAR(uncollapse_y({0, 1, 2, 3}, keep, 1.5f, 2.f), 1.5f);
    if (failures) return 1;
    std::puts("collapse map: ok");
    return 0;
}
