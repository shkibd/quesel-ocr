// Word table corrections (--word-table): dropped spaces and nearly read words.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>

#include "word_space.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

using namespace quesel_ocr;

static uint32_t fnv(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) h = (h ^ c) * 16777619u;
    return h;
}

static void write_table(const std::string& path, const std::map<std::string, double>& words) {
    std::map<uint32_t, int> h;
    for (const auto& w : words) h[fnv(w.first)] = static_cast<int>(std::lround(w.second * 8));
    std::ofstream f(path, std::ios::binary);
    auto put = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    f.write("OCRWS01\n", 8);
    put(uint32_t{58});
    put(static_cast<uint32_t>(h.size()));
    put(8.f);
    for (int up = 1; up >= 0; --up)
        for (int c = 'a'; c <= 'z'; ++c) {
            put(static_cast<uint16_t>(up ? c - 32 : c));
            put(static_cast<uint16_t>(c));
        }
    const uint16_t accents[6][2] = {{0xC6, 0xE6}, {0xD3, 'o'}, {0x126, 0x127}, {0x141, 'l'}, {0x179, 'z'}, {0x17A, 'z'}};
    for (const auto& a : accents) {
        put(a[0]);
        put(a[1]);
    }
    for (const auto& w : h) put(w.first);
    for (const auto& w : h) put(static_cast<int8_t>(w.second));
}

// Three frames per character; `space` gives the space probability before character k.
static RecOutcome line(const std::string& text, const std::map<int, double>& space = {}) {
    RecOutcome o;
    o.ok = true;
    o.text = text;
    o.num_frames = static_cast<int>(3 * text.size() + 1);
    o.path.resize(static_cast<size_t>(o.num_frames));
    for (size_t k = 0; k < text.size(); ++k) {
        CtcCharSpan c;
        c.text = text.substr(k, 1);
        c.first_frame = c.last_frame = c.peak_frame = static_cast<int>(3 * k + 1);
        c.prob = c.peak_prob = 1.f;
        o.chars.push_back(c);
    }
    for (const auto& s : space) o.path[static_cast<size_t>(3 * s.first)].space_p = static_cast<float>(s.second);
    return o;
}

static void unsure(RecOutcome* o, int k, const std::vector<std::pair<std::string, double>>& alts) {
    for (const auto& a : alts) o->alts.push_back(RecAlt{3 * k + 1, static_cast<float>(a.second), a.first});
}

static std::string fix(const WordTable& t, const RecOutcome& o, int* spaces = nullptr, int* fixed = nullptr) {
    RecOutcome out;
    if (!correct_words(t, WordSpaceParams{}, o, &out, spaces, fixed)) return o.text;
    std::string joined;
    int last = -1;
    for (const CtcCharSpan& c : out.chars) {
        joined += c.text;
        CHECK(c.first_frame >= last && c.last_frame < o.num_frames);  // frames stay in reading order
        last = c.first_frame;
    }
    CHECK(joined == out.text);
    return out.text;
}

int main() {
    const std::string dir = (std::filesystem::temp_directory_path() / "quesel_ocr_word_table").string();
    std::filesystem::create_directories(dir);
    write_table(dir + "/words.bin", {{"monday", -9}, {"who", -6}, {"buys", -10}, {"i", -4}, {"love", -7},
                                     {"williams", -11}, {"promotion", -11}, {"back", -7}, {"send", -8}, {"don't", -7}, {"so", -6}, {"i'm", -7}, {"to", -4}});
    WordTable t;
    std::string err;
    CHECK(!t.load(dir + "/none", &err));
    CHECK(t.load(dir, &err));

    // Score of a line: known words count with their frequency, unknown ones with oov - letters.
    double score = 0.0;
    CHECK(word_line_score(t, "Send 12 back!", -15.0, &score) && std::fabs(score + 15.0) < 0.2);
    CHECK(word_line_score(t, "HAWA", -15.0, &score) && std::fabs(score + 19.0) < 1e-6);
    CHECK(!word_line_score(t, "12:30", -15.0, &score));
    CHECK(same_letters(t, "\u0141\u00d3D\u0179", "Lodz!") && same_letters(t, "SO  WHAT", "so what"));
    CHECK(without_accents(t, "\u0141\u00d3D\u0179 \u017a \u041d\u0410 1!") == "LODZ z \u041d\u0410 1!");
    CHECK(without_accents(t, "AN\u00d0 \u0126\u0127\u00f0") == "AND Hhd");
    // Look-alike letters: one script per word.
    CHECK(one_script_words(t, "\u0421\u043e\u0440\u0443right 1", true) == "Copyright 1");
    CHECK(one_script_words(t, "Ba\u0441\u0438\u043b\u044ceB", true) == "\u0412\u0430\u0441\u0438\u043b\u044c\u0435\u0412");
    CHECK(one_script_words(t, "\u0422\u041d\u0415 X\u0418", false) == "THE \u0425\u0418");
    CHECK(one_script_words(t, "\u0422\u041d\u0420", true) == "\u0422\u041d\u0420" && foreign_only_letters("\u0422\u0438 a") == 1);
    CHECK(same_letters(t, "MILIT\u00c6R", "militer") && same_letters(t, "MILITAER", "MILIT\u00c6R"));
    CHECK(same_letters(t, "\u0126DEJN", "HDEJN") && !same_letters(t, "MILIT\u00c6R", "MILITOR") &&
          !same_letters(t, "MILIT\u00c6", "MILIT"));
    CHECK(adds_accented_letters(t, "G\u00d3RKA", "GRKA") && !adds_accented_letters(t, "GORKA", "GRKA") &&
          !adds_accented_letters(t, "GRKA", "GRKA") && !adds_accented_letters(t, "G\u00d3R", "GRKA"));
    CHECK(!same_letters(t, "to", "to") && !same_letters(t, "HAWA", "HAVA"));

    int spaces = 0, fixed = 0;
    // The reader dropped the spaces but saw a trace of them.
    CHECK(fix(t, line("MONDAYWHOBUYS", {{6, 0.2}, {9, 0.1}}), &spaces, &fixed) == "MONDAY WHO BUYS");
    CHECK(spaces == 2 && fixed == 0);
    CHECK(fix(t, line("Ilove", {{1, 0.3}})) == "I love");
    // No trace of a space: left alone.  A known word is never split.
    CHECK(fix(t, line("MONDAYWHOBUYS")) == "MONDAYWHOBUYS");
    CHECK(fix(t, line("promotion", {{3, 0.4}})) == "promotion");

    // Second choices of the reader.
    RecOutcome o = line("wi1liams");
    unsure(&o, 2, {{"1", 0.6}, {"l", 0.3}});
    CHECK(fix(t, o, &spaces, &fixed) == "williams" && fixed == 1);
    o = line("PRONOTION");
    unsure(&o, 3, {{"N", 0.7}, {"m", 0.2}});
    CHECK(fix(t, o) == "PROMOTION");  // the case of the other letters
    o = line("promotlon");
    unsure(&o, 6, {{"l", 0.5}, {"", 0.3}, {"i", 0.2}});
    CHECK(fix(t, o) == "promotion");
    // A sure reading stays, also when a known word is one letter away.
    CHECK(fix(t, line("pronotion")) == "pronotion");
    // Missing letter: the blank wins over the letter.
    o = line("wiliams");
    o.alts = {RecAlt{9, 0.6f, ""}, RecAlt{9, 0.35f, "l"}};
    CHECK(fix(t, o) == "williams");
    // Short words: only look-alike characters.
    o = line("S0");
    unsure(&o, 1, {{"0", 0.6}, {"O", 0.3}});
    CHECK(fix(t, o) == "SO");
    o = line("l'm");
    unsure(&o, 0, {{"l", 0.6}, {"I", 0.3}});
    CHECK(fix(t, o) == "I'm");
    o = line("5o");
    unsure(&o, 0, {{"5", 0.6}, {"s", 0.3}});
    CHECK(fix(t, o) == "5o");
    // Split and replaced.
    o = line("BACKSENB", {{4, 0.2}});
    unsure(&o, 7, {{"B", 0.6}, {"D", 0.3}});
    CHECK(fix(t, o) == "BACK SEND");

    // Punctuation and numbers, not in addresses.
    CHECK(fix(t, line("back.Send", {{5, 0.1}})) == "back. Send");
    CHECK(fix(t, line("@back.send", {{6, 0.1}})) == "@back.send");
    CHECK(fix(t, line("a.b", {{2, 0.1}})) == "a.b");
    CHECK(fix(t, line("back2026", {{4, 0.1}})) == "back 2026");
    // Rewritten or right-to-left text (text differs from the spans) is not touched.
    o = line("MONDAYWHO", {{6, 0.3}});
    o.text = "x";
    CHECK(fix(t, o) == "x");
    CHECK(known_word_line(t, "I love promotion xx"));
    CHECK(known_word_line(t, "Don't, WILLIAMS!"));
    CHECK(!known_word_line(t, "who love i"));           // no long word
    CHECK(!known_word_line(t, "monday qwrtzx plmokn"));  // mostly unknown
    CHECK(!known_word_line(t, "") && !known_word_line(t, "'"));
    // Characters of four bytes come out as they went in.
    CHECK(without_accents(t, "a\U0001F60B") == "a\U0001F60B");
    CHECK(one_script_words(t, "\u0421\u043E\u0440\u0443right \U0001F60B\U00020BB7", false) == "Copyright \U0001F60B\U00020BB7");
    // Degree signs read as a small o.
    const auto degrees = [](RecOutcome r) {
        degree_signs(&r);
        std::string t;
        for (const auto& c : r.chars) t += c.text;
        return r.text == t ? t : "chars " + t + " text " + r.text;
    };
    CHECK(degrees(line("-10 oC")) == "-10 \u00B0C");
    CHECK(degrees(line("72oF, sunny")) == "72\u00B0F, sunny");
    CHECK(degrees(line("oC")) == "\u00B0C");
    CHECK(degrees(line("15ooC")) == "15\u00B0C");
    RecOutcome twice = line("15xy");
    twice.text = "15\u00B0\u2103";
    twice.chars[2].text = "\u00B0";
    twice.chars[3].text = "\u2103";
    CHECK(degrees(twice) == "15\u2103");
    CHECK(degrees(line("oF")) == "oF" && degrees(line("No C")) == "No C" && degrees(line("10 oCean")) == "10 oCean");
    std::filesystem::remove_all(dir);
    if (!fails) std::printf("word space ok\n");
    return fails ? 1 : 0;
}
