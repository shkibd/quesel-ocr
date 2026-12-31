// Reading order of the lines of a page.
#include <algorithm>
#include <cstdio>
#include <random>

#include "../src/reading_order.h"

using quesel_ocr::OrderBox;
static int failed = 0;
static void check(const char* name, const std::vector<OrderBox>& b, const std::vector<size_t>& want) {
    const auto got = quesel_ocr::reading_order(b);
    if (got == want) return;
    ++failed;
    std::printf("FAIL %s:", name);
    for (size_t i : got) std::printf(" %zu", i);
    std::printf("\n");
}

int main() {
    check("empty", {}, {});
    check("one", {{0, 0, 10, 10}}, {0});
    // A title over two columns whose lines are not at the same heights.
    check("two columns", {{0, 0, 420, 20}, {0, 40, 200, 50}, {220, 47, 420, 57}, {0, 56, 200, 66}, {220, 63, 420, 73}, {0, 72, 200, 82}, {220, 79, 420, 89}},
          {0, 1, 3, 5, 2, 4, 6});
    // Short cells at the same heights: a table, read row by row.
    check("table", {{0, 0, 200, 10}, {300, 0, 330, 10}, {0, 20, 60, 30}, {300, 20, 340, 30}, {0, 40, 70, 50}, {300, 40, 320, 50}}, {0, 1, 2, 3, 4, 5});
    // Two columns of a paper on the same baselines.
    std::vector<OrderBox> paper;
    std::vector<size_t> down;
    for (int k = 0; k < 12; ++k) paper.push_back({k % 2 ? 220.f : 0.f, 16.f * (k / 2), k % 2 ? 420.f : 200.f, 16.f * (k / 2) + 10.f});
    for (size_t k = 0; k < 12; ++k) down.push_back(k < 6 ? 2 * k : 2 * (k - 6) + 1);
    check("level columns", paper, down);
    // The same with hardly a line height between the columns.
    for (OrderBox& q : paper)
        if (q.x0 > 0.f) q.x0 = 208.f;
    check("narrow gap", paper, down);
    // Three columns: the third one level with the second makes it a table.
    check("table on the right", {{0, 0, 60, 10}, {100, 5, 160, 15}, {200, 5, 260, 15}, {0, 16, 60, 26}, {100, 21, 160, 31}, {200, 21, 260, 31}, {0, 32, 60, 42}, {100, 37, 160, 47}, {200, 37, 260, 47}},
          {0, 1, 2, 3, 4, 5, 6, 7, 8});
    // Each box half a line lower than the one before: two rows at least.
    check("staircase", {{300, 0, 400, 20}, {150, 8, 250, 28}, {0, 16, 100, 36}}, {1, 0, 2});
    // A row whose right part sits a little higher stays from left to right.
    check("row", {{300, 0, 400, 20}, {0, 4, 200, 24}}, {1, 0});
    check("right to left row", {{0, 4, 200, 24, true}, {300, 0, 400, 20, true}}, {1, 0});
    check("vertical", {{0, 0, 20, 200, false, true}, {40, 0, 60, 100, false, true}, {40, 120, 60, 200, false, true}}, {1, 2, 0});
    // Any input gives every index once.
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(0.f, 1000.f);
    for (int k = 0; k < 3000; ++k) {
        std::vector<OrderBox> b(g() % 60);
        for (OrderBox& q : b) { q.x0 = u(g); q.y0 = u(g); q.x1 = q.x0 + u(g) * 0.3f; q.y1 = q.y0 + u(g) * 0.05f; q.rtl = g() % 2; q.vertical = g() % 5 == 0; }
        auto o = quesel_ocr::reading_order(b);
        std::sort(o.begin(), o.end());
        for (size_t i = 0; i < b.size(); ++i)
            if (o.size() != b.size() || o[i] != i) { ++failed; std::printf("FAIL lost a line\n"); break; }
    }
    std::printf(failed ? "%d failed\n" : "ok\n", failed);
    return failed != 0;
}
