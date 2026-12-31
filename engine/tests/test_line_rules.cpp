// Rules for the lines that are kept: icon text, filters, page evidence, gates, CKB.
#include <cstdio>
#include <string>
#include <vector>

#include "line_rules.h"
#include "line_text.h"
#include "recognizer.h"

using namespace quesel_ocr;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static TextLine line(const std::string& text) {
    TextLine l;
    l.text = text;
    return l;
}

// True when the one-line page is left empty by the icon filter.
static bool dropped(const std::string& text) {
    std::vector<TextLine> lines{line(text)};
    drop_icon_text(&lines);
    return lines.empty();
}

int main() {
    // Icons read as text: one letter over and over, a lone lowercase letter, a lone sign.
    CHECK(dropped("f f f f f"));
    CHECK(dropped("f"));
    CHECK(!dropped("A"));
    CHECK(!dropped("5"));
    CHECK(!dropped("?"));
    CHECK(!dropped("ha ha ha"));
    CHECK(!dropped("Buffalo"));
    CHECK(!dropped("ff"));

    // The surviving lines keep their order.
    {
        std::vector<TextLine> lines = {line("f f f f f"), line("first"), line("f"), line("second")};
        drop_icon_text(&lines);
        CHECK(lines.size() == 2);
        CHECK(lines.size() == 2 && lines[0].text == "first" && lines[1].text == "second");
    }
    // Empty input is fine.
    {
        std::vector<TextLine> lines;
        drop_icon_text(&lines);
        CHECK(lines.empty());
    }
    // A lone Chinese letter is an icon on a page of Latin lines only...
    {
        std::vector<TextLine> page = {line("hello"), line("world"), line("text"), line("page"),
                                      line("\xE4\xB8\xAD")};
        drop_icon_text(&page);
        CHECK(page.size() == 4);
    }
    // ... but not on a page that has Chinese lines...
    {
        std::vector<TextLine> page = {line("hello"), line("world"), line("text"), line("page"),
                                      line("\xE4\xB8\xAD\xE6\x96\x87\xE5\xAD\x97"),
                                      line("\xE4\xB8\xAD")};
        drop_icon_text(&page);
        CHECK(page.size() == 6);
    }
    // ... nor on a page with fewer than four lines.
    {
        std::vector<TextLine> page = {line("hello"), line("\xE4\xB8\xAD")};
        drop_icon_text(&page);
        CHECK(page.size() == 2);
    }

    // Line filters: confidence thresholds, routed lines, rescued lines, symbols.
    {
        Options o;
        CHECK(line_passes_filters(o, "hello", 0.0f, false));
        o.min_conf = 0.5;
        CHECK(!line_passes_filters(o, "hello", 0.4f, false));
        CHECK(line_passes_filters(o, "hello", 0.5f, false));
        o.min_conf_short = 0.8;
        CHECK(!line_passes_filters(o, "ok", 0.7f, false));
        CHECK(line_passes_filters(o, "okay", 0.7f, false));
    }
    {
        Options o;
        o.min_conf = 0.9;
        o.min_conf_routed = 0.3;
        CHECK(!line_passes_filters(o, "hello", 0.5f, false));
        CHECK(line_passes_filters(o, "hello", 0.5f, true));
    }
    {
        Options o;
        o.min_conf = 0.9;
        o.rescue_min_conf = 0.2;
        CHECK(line_passes_filters(o, "hello", 0.5f, false, true, -1.0));
        CHECK(!line_passes_filters(o, "hello", 0.5f, false, true, 0.6));
        CHECK(!line_passes_filters(o, "hello", 0.5f, false, true, 0.0));
    }
    {
        Options o;
        o.filter_symbols = true;
        CHECK(!line_passes_filters(o, "...", 1.0f, false));
        CHECK(line_passes_filters(o, "a...", 1.0f, false));
    }

    // Spaces beside separators that the second reader left out.
    CHECK(lost_only_sign_spaces("Reply\xC2\xB7" "12", "Reply \xC2\xB7 12"));
    CHECK(lost_only_sign_spaces("7 AM-9 PM", "7 AM - 9 PM"));
    CHECK(!lost_only_sign_spaces("Exit(North)", "Exit (North)"));
    CHECK(!lost_only_sign_spaces("YOU ARE!", "YOUARE!"));
    CHECK(!lost_only_sign_spaces("YOUARE!", "YOU ARE!"));
    CHECK(!lost_only_sign_spaces("a - b", "a - b"));
    CHECK(!lost_only_sign_spaces("a-c", "a - b"));
    CHECK(!lost_only_sign_spaces("a-b c", "a - bc"));

    // Page evidence: a minimum count, a share, and a third of a tiny page.
    CHECK(!page_evidence_sufficient(0, 10, 1, 0.0));
    CHECK(!page_evidence_sufficient(2, 10, 3, 0.0));
    CHECK(page_evidence_sufficient(3, 10, 3, 0.0));
    CHECK(!page_evidence_sufficient(2, 10, 1, 0.5));
    CHECK(page_evidence_sufficient(4, 10, 1, 0.4));
    CHECK(page_evidence_sufficient(1, 3, 10, 0.0));

    // CKB page rule: enough Sorani lines or at least a third of the Arabic lines.
    CHECK(!ckb_page_is_kurdish(10, 0, 2));
    CHECK(ckb_page_is_kurdish(10, 2, 2));
    CHECK(ckb_page_is_kurdish(3, 1, 2));
    CHECK(!ckb_page_is_kurdish(4, 1, 2));
    CHECK(!ckb_page_is_kurdish(0, 5, 2));

    // Cascade gates: mean, minp, margin, the peak frame and the combined gates.
    {
        RecOutcome oc;
        oc.text = "hello";
        oc.confidence = 0.8f;
        oc.min_prob = 0.5f;
        oc.min_margin = 0.1f;
        oc.peak_min_prob = 0.95f;
        oc.peak_min_margin = 0.95f;

        Options o;
        o.cascade_gate = "mean";
        o.cascade_below = 0.9;
        CHECK(cascade_gate_selected(o, oc));
        o.cascade_gate_below = 0.7;  // overrides cascade_below for the single-signal gates
        CHECK(!cascade_gate_selected(o, oc));

        Options p;
        p.cascade_gate = "minp";
        p.cascade_below = 0.9;
        CHECK(cascade_gate_selected(p, oc));
        p.gate_signal_frame = "peak";
        CHECK(!cascade_gate_selected(p, oc));

        Options m;
        m.cascade_gate = "margin";
        m.cascade_below = 0.9;
        CHECK(cascade_gate_selected(m, oc));
        m.gate_signal_frame = "peak";
        CHECK(!cascade_gate_selected(m, oc));

        Options any;
        any.cascade_gate = "any";
        any.cascade_below = 0.9;
        any.cascade_minp_below = 0.6;
        any.cascade_margin_below = 0.2;
        oc.confidence = 0.95f;
        CHECK(cascade_gate_selected(any, oc));  // minp alone selects
        oc.min_prob = 0.7f;
        oc.min_margin = 0.3f;
        CHECK(!cascade_gate_selected(any, oc));
        Options unused;
        unused.cascade_gate = "any";  // every threshold <= 0 is unused
        unused.cascade_below = 0.0;
        CHECK(!cascade_gate_selected(unused, oc));

        Options all;
        all.cascade_gate = "all";
        all.cascade_below = 0.9;
        all.cascade_minp_below = 0.6;
        all.cascade_margin_below = 0.2;
        oc.confidence = 0.8f;
        oc.min_prob = 0.5f;
        oc.min_margin = 0.1f;
        CHECK(cascade_gate_selected(all, oc));
        oc.min_margin = 0.3f;
        CHECK(!cascade_gate_selected(all, oc));
        Options one;
        one.cascade_gate = "all";
        one.cascade_below = 0.9;  // minp/margin stay unused
        CHECK(cascade_gate_selected(one, oc));
        Options none;
        none.cascade_gate = "all";
        none.cascade_below = 0.0;
        oc.confidence = 0.5f;
        CHECK(!cascade_gate_selected(none, oc));
    }

    if (!fails) std::printf("line rules ok\n");
    return fails ? 1 : 0;
}
