// Page language rule and word merge of --lang-route / --lang-rec.
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "lang_route.h"

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static quesel_ocr::RecOutcome line(const std::vector<std::string>& cs) {
    quesel_ocr::RecOutcome o;
    o.ok = true;
    for (size_t i = 0; i < cs.size(); ++i) {
        quesel_ocr::CtcCharSpan s;
        s.text = cs[i];
        s.first_frame = s.last_frame = s.peak_frame = static_cast<int>(2 * i);
        o.chars.push_back(s);
        o.text += cs[i];
    }
    return o;
}

int main() {
    const std::string dir = (std::filesystem::temp_directory_path() / "quesel_ocr_lang_route").string();
    std::filesystem::create_directories(dir);
    std::ofstream(dir + "/table.txt")
        << "# comment\nfold ườ ợo ềe ệe ưu ờo âa êe đd ћh јj\n"
           "lang vie latin ợềệờ\nw nguoi viet khong duoc\n"
           "lang srp cyrillic ћј\nw сам нисам веома\n";
    quesel_ocr::LangRoute r;
    std::string err;
    CHECK(!r.load(dir + "/none", &err));
    CHECK(r.load(dir, &err));
    CHECK(r.size() == 2);
    const std::vector<std::string> both = {"vie", "srp"};
    CHECK(r.pick({"Nguoi Viêt", "khong the"}, both, 3, 0.08) == 0);
    CHECK(r.pick({"Nguoi Viêt", "khong the"}, {"srp"}, 3, 0.08) == -1);
    CHECK(r.pick({"Nguoi Viêt"}, both, 3, 0.08) == -1);
    CHECK(r.pick({"Nguoi Viêt khong", "the quick brown fox jumps"}, both, 3, 0.5) == -1);
    CHECK(r.pick({"Сам нисам", "ВЕОМА", "hello world"}, both, 3, 0.08) == 1);
    CHECK(r.has_script_word(1, "a да"));
    CHECK(!r.has_script_word(1, "hello"));

    // "Viêt Nam x1": the first word gets its letter, the others stay.
    quesel_ocr::RecOutcome base = line({"V", "i", "ê", "t", " ", "N", "a", "m", " ", "x", "1"});
    quesel_ocr::RecOutcome alt, out;
    alt.ok = true;
    alt.text = "Việt Nan x7";
    CHECK(r.merge(0, base, alt, &out) == 1);
    CHECK(out.text == "Việt Nam x1");
    CHECK(out.chars.size() == base.chars.size());
    CHECK(out.chars[3].last_frame <= base.chars[3].last_frame);
    // A different word is not taken even with a lacking letter.
    alt.text = "Nguyền Nam x1";
    CHECK(r.merge(0, base, alt, &out) == 0);
    // Lost and extra words do not shift the pairs.
    alt.text = "@ Việt x1";
    CHECK(r.merge(0, base, alt, &out) == 1);
    CHECK(out.text == "Việt Nam x1");
    // Same letters after folding: the second reading is taken.
    base = line({"n", "g", "u", "o", "i"});
    alt.text = "người";
    CHECK(r.merge(0, base, alt, &out) == 1);
    CHECK(out.text == "người");
    CHECK(out.chars.back().last_frame == 8);
    std::filesystem::remove_all(dir);
    if (!fails) std::printf("lang_route ok\n");
    return fails ? 1 : 0;
}
