// Visual to logical order of right-to-left lines (rtl_order.h) and Uyghur spelling (ar_spelling.h).
#include <cstdio>
#include <string>
#include <vector>

#include "../src/rtl_order.h"
#include "../src/util.h"
#include "../src/ar_spelling.h"

using namespace quesel_ocr;

static std::string logical(const std::string& visual) {
    std::vector<uint32_t> cps;
    std::vector<std::string> parts;
    for (size_t i = 0; i < visual.size();) {
        const size_t st = i;
        cps.push_back(utf8_next_cp(visual, &i));
        parts.push_back(visual.substr(st, i - st));
    }
    std::vector<char> mir;
    std::string out;
    for (size_t k : rtl_logical_char_order(cps, &mir)) {
        const char* m = mir[k] ? mirrored_bracket(cps[k]) : nullptr;
        out += m ? std::string(m) : parts[k];
    }
    return out;
}

static int fails = 0;
static void eq(const std::string& got, const std::string& want, const char* what) {
    if (got == want) return;
    std::printf("FAIL %s: got '%s' want '%s'\n", what, got.c_str(), want.c_str());
    ++fails;
}

int main() {
    // Visual order: leftmost character first. \u0627 alef, \u0628 beh, \u062A teh.
    eq(logical("(\u0628\u0627) \u062A"), "\u062A (\u0627\u0628)", "bracketed word");
    eq(logical("\u00AB\u0628\u0627\u00BB"), "\u00AB\u0627\u0628\u00BB", "guillemets");
    eq(logical("(Foo) \u062A"), "\u062A (Foo)", "bracketed Latin word");
    eq(logical("Foo (bar) \u062A"), "\u062A Foo (bar)", "brackets inside a Latin run");
    eq(logical("Foo (bar) baz \u062A"), "\u062A Foo (bar) baz", "brackets in the middle of a Latin run");
    eq(logical("(1994) \u062A"), "\u062A (1994)", "bracketed number");
    eq(logical("50% \u062A"), "\u062A %50", "Arabic number and sign");
    // Uyghur: rayonining, sheherli, millet, daimiy, xitaylar, dunya.
    eq(uyghur_spelling("\u0631\u0627\u06CC\u0648\u0646\u06CC\u0646\u06CC\u06AD"),
       "\u0631\u0627\u064A\u0648\u0646\u0649\u0646\u0649\u06AD", "rayonining");
    eq(uyghur_spelling("\u06CC\u06D5\u062A\u062A\u06D5 \u0645\u06CC\u0644\u0644\u06D5\u062A"),
       "\u064A\u06D5\u062A\u062A\u06D5 \u0645\u0649\u0644\u0644\u06D5\u062A", "yette millet");
    eq(uyghur_spelling("\u062F\u0627\u0626\u06CC\u0645\u06CC\u06CC"), "\u062F\u0627\u0626\u0649\u0645\u0649\u064A", "daimiy");
    eq(uyghur_spelling("\u062E\u06CC\u062A\u062A\u0627\u06CC\u0644\u0627\u0631"),
       "\u062E\u0649\u062A\u062A\u0627\u064A\u0644\u0627\u0631", "xittaylar");
    eq(uyghur_spelling("\u062F\u06C7\u0646\u06CC\u0627"), "\u062F\u06C7\u0646\u064A\u0627", "dunya");
    eq(uyghur_spelling("\u0626\u06CC\u0634"), "\u0626\u0649\u0634", "ish");
    eq(uyghur_spelling("\u0626\u0624\u06CC\u063A\u0624\u0631"), "\u0626\u06C7\u064A\u063A\u06C7\u0631", "uyghur");
    if (!uyghur_page({"\u0626\u06C7\u064A\u063A\u06C7\u0631 \u0634\u0649\u0646\u062C\u0627\u06AD"})) { std::puts("FAIL uyghur page"); ++fails; }
    if (uyghur_page({"\u06A9\u0648\u0631\u062F\u06CE \u0628\u06C6 \u06A9\u0648\u0631\u062F"})) { std::puts("FAIL kurdish page"); ++fails; }
    eq(persian_spelling("\u0643\u064A\u0649\u0647"), "\u06A9\u06CC\u06CC\u0647", "persian letters");
    if (!quesel_ocr::stray_arabic_page({"handwritten note", "\u0661 6"}) || quesel_ocr::stray_arabic_page({"\u0662\u0665"}) ||
        quesel_ocr::stray_arabic_page({"Main Street", "\u0634\u0627\u0631\u0639 \u0627\u0644\u0631\u0626\u064A\u0633\u064A"})) {
        std::puts("FAIL stray arabic page"); ++fails;
    }
    eq(sorani_spelling("\u06BE\u06D5 6\u0661 21 \u0661\u0662"), "\u0647\u06D5 6 21 \u0661\u0662", "sorani heh and bar");
    if (!persian_letters_page({"\u067E\u0627\u06CC\u062A\u062E\u062A \u0627\u06CC\u0631\u0627\u0646"})) { std::puts("FAIL persian page"); ++fails; }
    if (persian_letters_page({"\u0645\u062F\u064A\u0646\u0629 \u0641\u064A \u06AF\u06CC\u06CC"})) { std::puts("FAIL arabic page"); ++fails; }
    // An Arabic line on a page that is mostly Persian.
    if (quesel_ocr::arabic_line("\u0627\u0644\u0645\u062F\u06CC\u0646\u0629 \u0627\u0644\u0642\u062F\u06CC\u0645\u0629") != 1 || quesel_ocr::arabic_line("\u06A9\u0645\u06CC\u0646\u0647 \u062F\u0645\u0627 \u06F4 \u0648 \u0628\u06CC\u0634\u06CC\u0646\u0647") != -1 ||
        quesel_ocr::arabic_line("\u067E\u0627\u06CC\u062A\u062E\u062A") != -1 || quesel_ocr::arabic_line("12:30") != 0) {
        std::puts("FAIL arabic line"); ++fails;
    }
    eq(quesel_ocr::arabic_spelling("\u0627\u0644\u0645\u062F\u06CC\u0646\u0629 \u0639\u0644\u06CC \u0627\u0644\u0631\u0626\u06CC\u0633\u06CC \u06A9\u062A\u0627\u0628"), "\u0627\u0644\u0645\u062F\u064A\u0646\u0629 \u0639\u0644\u0649 \u0627\u0644\u0631\u0626\u064A\u0633\u064A \u0643\u062A\u0627\u0628", "Arabic letters");
    eq(eastern_digits("\u0661\u0669\u06F9\u06F4 a1", 0x6F0), "\u06F1\u06F9\u06F9\u06F4 a1", "Persian digits");
    eq(eastern_digits("\u06F1\u0669", 0x660), "\u0661\u0669", "Arabic digits");
    eq(eastern_digits("\u06F1\u0669", '0'), "19", "ASCII digits");
    auto split = [&](uint32_t a, uint32_t m, uint32_t b, bool want, const char* what) {
        if (clause_split(a, m, b) != want) { std::printf("FAIL %s\n", what); ++fails; }
    };
    split('a', ',', 'b', true, "a,b");
    split('1', ',', '0', false, "1,0");
    split('a', '.', 'b', false, "a.b");
    split(0xB2E4, '.', 0xB2E4, true, "Hangul full stop");
    split(0x4E00, ',', 0x4E00, false, "Han comma");
    split(0x628, 0x60C, 0x628, true, "Arabic comma");
    if (!fails) std::puts("rtl text ok");
    return fails != 0;
}
