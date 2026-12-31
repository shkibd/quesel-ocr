// Letter codes of the Arabic reader's output on Uyghur, Persian, Kurdish and Urdu pages.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "util.h"

namespace quesel_ocr {

// The Arabic reader writes Farsi yeh (U+06CC) for both Uyghur i (U+0649) and y (U+064A), which
// look alike inside a word, hamza-waw (U+0624) for u (U+06C7) and Persian kaf for kaf. Uyghur
// spelling decides i or y: a syllable never starts with a vowel letter (it takes a hamza), so a
// yeh at the start of a word, after a vowel or before a vowel is y; any other is i.
// One character stays one character.
inline std::string uyghur_spelling(const std::string& s) {
    std::vector<uint32_t> c;
    std::vector<std::string> p;
    for (size_t i = 0; i < s.size();) {
        const size_t st = i;
        c.push_back(utf8_next_cp(s, &i));
        p.push_back(s.substr(st, i - st));
    }
    auto vowel = [](uint32_t x) {
        return x == 0x627 || x == 0x6D5 || x == 0x648 || x == 0x6C7 || x == 0x6C6 || x == 0x6C8 ||
               x == 0x6D0 || x == 0x649;
    };
    auto letter = [](uint32_t x) { return (x >= 0x620 && x <= 0x64A) || (x >= 0x671 && x <= 0x6D3) || x == 0x6D5; };
    std::string out;
    for (size_t i = 0; i < c.size(); ++i) {
        if (c[i] == 0x624) {
            c[i] = 0x6C7;
            p[i] = "\u06C7";
        } else if (c[i] == 0x6A9) {
            c[i] = 0x643;
            p[i] = "\u0643";
        } else if (c[i] == 0x6CC || c[i] == 0x649 || c[i] == 0x64A) {
            const uint32_t next = i + 1 < c.size() ? (c[i + 1] == 0x624 ? 0x6C7 : c[i + 1]) : 0;
            const bool y = i == 0 || !letter(c[i - 1]) || vowel(c[i - 1]) || vowel(next);
            c[i] = y && !(i > 0 && c[i - 1] == 0x626) ? 0x64A : 0x649;
            p[i] = c[i] == 0x64A ? "\u064A" : "\u0649";
        }
        out += p[i];
    }
    return out;
}

// Arabic script is a stray guess on this page: at least 10 letters, under a fifth of them Arabic.
// Such pages are handwriting or forms of which a line went to the Arabic reader by mistake.
inline bool stray_arabic_page(const std::vector<std::string>& texts) {
    int ar = 0, other = 0;
    for (const std::string& t : texts)
        for (size_t i = 0; i < t.size();) {
            const uint32_t c = utf8_next_cp(t, &i);
            if ((c >= 0x620 && c <= 0x64A) || (c >= 0x671 && c <= 0x6D3) || c == 0x6D5) ++ar;
            else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c <= 0x5FF) ||
                     (c >= 0x700 && c <= 0x1FFF) || (c >= 0x3040 && c <= 0xD7FF)) ++other;
        }
    return ar + other >= 10 && ar * 4 < other;
}

// The page is Uyghur: at least 3 of its letters u, ü, w and ng, more than letters of Sorani,
// Urdu, Pashto and Sindhi.
inline bool uyghur_page(const std::vector<std::string>& texts) {
    int ug = 0, other = 0;
    for (const std::string& t : texts)
        for (size_t i = 0; i < t.size();) {
            switch (utf8_next_cp(t, &i)) {
                case 0x6AD: case 0x6C7: case 0x6C8: case 0x6CB: ++ug; break;
                case 0x6CE: case 0x6B5: case 0x695: case 0x6A4:                          // Sorani
                case 0x679: case 0x688: case 0x691: case 0x6BA: case 0x6D2:              // Urdu
                case 0x67C: case 0x689: case 0x693: case 0x696: case 0x69A: case 0x6AB:  // Pashto
                case 0x6BC: case 0x67B: case 0x680: case 0x684: case 0x683: case 0x6BB:  // Sindhi
                    ++other; break;
                default: break;
            }
        }
    return ug >= 3 && ug > other;
}

// Persian, Kurdish and Urdu write U+06CC and U+06A9 where Arabic has U+064A / U+0649 and U+0643;
// the reader mixes them, and the letters look the same. One character stays one character.
inline std::string persian_spelling(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const size_t st = i;
        const uint32_t c = utf8_next_cp(s, &i);
        if (c == 0x64A || c == 0x649) out += "\u06CC";
        else if (c == 0x643) out += "\u06A9";
        else out.append(s, st, i - st);
    }
    return out;
}

// The page uses those letters: at least 3 Farsi yehs, Persian kafs and letters Arabic does not
// have (peh, tcheh, jeh, gaf), and more than twice as many as Arabic yehs, alef maksuras and
// teh marbutas.
inline bool persian_letters_page(const std::vector<std::string>& texts) {
    int fa = 0, ar = 0;
    for (const std::string& t : texts)
        for (size_t i = 0; i < t.size();) {
            const uint32_t c = utf8_next_cp(t, &i);
            fa += c == 0x6CC || c == 0x6A9 || c == 0x67E || c == 0x686 || c == 0x698 || c == 0x6AF ||
                  c == 0x679 || c == 0x688 || c == 0x691 || c == 0x6BA || c == 0x6D2 || c == 0x6C1 || c == 0x6BE;  // Urdu
            ar += c == 0x64A || c == 0x649 || c == 0x629;
        }
    return fa >= 3 && fa > 2 * ar;
}

// Arabic lines on a page that also has Persian or Urdu (a news site with several languages):
// 1 = the line is Arabic, -1 = Persian or Urdu, 0 = cannot tell (numbers, short words). Arabic has
// teh marbuta, alef with hamza and words with the article; Persian and Urdu have the letters listed.
inline int arabic_line(const std::string& s) {
    int words = 0, arabic = 0, n = 0;
    uint32_t w0 = 0, w1 = 0;
    bool mark = false;
    const auto end_word = [&]() {
        if (n >= 2) ++words, arabic += mark || (n >= 4 && w0 == 0x627 && w1 == 0x644);
        n = 0, w0 = w1 = 0, mark = false;
    };
    for (size_t i = 0; i < s.size();) {
        const uint32_t c = utf8_next_cp(s, &i);
        if (c == 0x67E || c == 0x686 || c == 0x698 || c == 0x6AF || c == 0x679 || c == 0x688 || c == 0x691 || c == 0x6BA ||
            c == 0x6D2 || c == 0x6C1 || c == 0x6BE)
            return -1;
        if ((c >= 0x620 && c <= 0x64A) || (c >= 0x671 && c <= 0x6D3)) {
            if (n == 0) w0 = c;
            if (n == 1) w1 = c;
            ++n;
            mark |= c == 0x629 || c == 0x623 || c == 0x625;
        } else if (c < 0x64B || c > 0x652) {
            end_word();
        }
    }
    end_word();
    if (!words) return 0;
    return arabic * 3 >= words ? 1 : words >= 3 && !arabic ? -1 : 0;
}

// The opposite of persian_spelling, for such a line. At the end of a word Arabic has both yeh and
// alef maksura: the latter in the common words listed.
inline std::string arabic_spelling(const std::string& s) {
    static const char* const kMaksura[] = {"عل", "إل", "ال", "حت", "لد", "مت", "مد", "الأول", "أول", "أخر", "الأخر", "كبر", "الكبر",
                                           "مستو", "المستو", "مستشف", "المستشف", "معن", "موس", "عيس", "الأقص", "أقص", "أعل", "الأعل"};
    std::string out, word;
    for (size_t i = 0; i < s.size();) {
        const size_t st = i;
        const uint32_t c = utf8_next_cp(s, &i);
        size_t j = i;
        const uint32_t next = i < s.size() ? utf8_next_cp(s, &j) : 0;
        const bool letter = c >= 0x620 && c <= 0x6D3 && !(c >= 0x660 && c <= 0x66D);
        const bool last = !((next >= 0x620 && next <= 0x65F) || (next >= 0x671 && next <= 0x6D3));
        std::string p = s.substr(st, i - st);
        if (c == 0x6A9) p = "\u0643";
        if (c == 0x6CC) {
            p = "\u064A";
            if (last)
                for (const char* m : kMaksura)
                    if (word == m || word == std::string("و") + m) p = "\u0649";
        }
        word = letter ? word + p : std::string();
        out += p;
    }
    return out;
}

// At least 3 letters that Sorani Kurdish has and Persian does not.
inline bool sorani_letters_page(const std::vector<std::string>& texts) {
    int n = 0;
    for (const std::string& t : texts)
        for (size_t i = 0; i < t.size();) {
            const uint32_t c = utf8_next_cp(t, &i);
            n += c == 0x6CE || c == 0x6B5 || c == 0x695 || c == 0x6C6 || c == 0x6D5;
        }
    return n >= 3;
}

// Sorani text as news sites and signs write it. The Kurdish reader writes heh as U+06BE, the
// Wikipedia form; elsewhere it is U+0647, which looks the same. A lone Eastern one at the end of
// an ASCII number ("6\u0661") is a bar next to it ("| 6").
inline std::string sorani_spelling(const std::string& s) {
    std::vector<uint32_t> c;
    std::vector<std::string> p;
    for (size_t i = 0; i < s.size();) {
        const size_t st = i;
        c.push_back(utf8_next_cp(s, &i));
        p.push_back(s.substr(st, i - st));
    }
    auto ascii = [](uint32_t x) { return x >= '0' && x <= '9'; };
    auto digit = [&](uint32_t x) { return ascii(x) || (x >= 0x660 && x <= 0x669) || (x >= 0x6F0 && x <= 0x6F9); };
    std::string out;
    for (size_t i = 0; i < c.size(); ++i) {
        if (c[i] == 0x6BE) {
            out += "\u0647";
            continue;
        }
        const uint32_t prev = i > 0 ? c[i - 1] : 0, next = i + 1 < c.size() ? c[i + 1] : 0;
        if ((c[i] == 0x661 || c[i] == 0x6F1) &&
            ((ascii(prev) && !digit(next)) || (ascii(next) && !digit(prev))))
            continue;
        out += p[i];
    }
    return out;
}

// Writes Eastern Arabic digits in one series: that of Arabic (zero U+0660), that of Persian,
// Urdu and Pashto (zero U+06F0) or ASCII (zero '0'). Seven of the ten digits look the same in
// the first two, so the reader mixes them.
inline std::string eastern_digits(const std::string& s, uint32_t zero) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const size_t st = i;
        const uint32_t c = utf8_next_cp(s, &i);
        const int d = c >= 0x660 && c <= 0x669 ? int(c - 0x660) : c >= 0x6F0 && c <= 0x6F9 ? int(c - 0x6F0) : -1;
        if (d < 0) out.append(s, st, i - st);
        else if (zero < 0x80) out += static_cast<char>(zero + d);
        else {  // U+0660..U+06F9: two bytes
            const uint32_t v = zero + static_cast<uint32_t>(d);
            out += static_cast<char>(0xC0 | (v >> 6));
            out += static_cast<char>(0x80 | (v & 0x3F));
        }
    }
    return out;
}

}  // namespace quesel_ocr
