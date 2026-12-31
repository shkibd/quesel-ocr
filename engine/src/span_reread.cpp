#include "span_reread.h"

#include <algorithm>

namespace quesel_ocr {

namespace {

constexpr float kUnsureChar = 0.8f;   // one character below this makes its word unsure
constexpr float kUnsureWord = 0.95f;  // so does a mean below this

}  // namespace

bool unsure_span(const RecOutcome& oc, double max_share, FrameSpan* span) {
    const std::vector<CtcCharSpan>& c = oc.chars;
    if (!oc.ok || oc.tesseract || c.empty() || oc.num_frames <= 0 || oc.resized_width <= 0 || oc.padded_width <= 0) return false;
    // Frames that hold the line itself, without the padding on the right.
    const int used = std::min(oc.num_frames, (oc.resized_width * oc.num_frames + oc.padded_width - 1) / oc.padded_width);
    size_t first = c.size(), last = 0, words = 0;
    for (size_t a = 0; a < c.size();) {
        if (c[a].text == " ") {
            ++a;
            continue;
        }
        size_t b = a;
        float sum = 0.f, least = 1.f;
        for (; b < c.size() && c[b].text != " "; ++b) {
            sum += c[b].prob;
            least = std::min(least, c[b].prob);
        }
        ++words;
        if (least < kUnsureChar || sum / static_cast<float>(b - a) < kUnsureWord) {
            first = std::min(first, a);
            last = b;
        }
        a = b;
    }
    if (words < 2 || first >= last) return false;
    int from = 0, to = used;
    if (first > 0) {
        size_t p = first;
        while (p > 0 && c[p - 1].text == " ") --p;
        if (p > 0) from = (c[p - 1].last_frame + 1 + c[first].first_frame + 1) / 2;
    }
    if (last < c.size()) {
        size_t n = last;
        while (n < c.size() && c[n].text == " ") ++n;
        if (n < c.size()) to = (c[last - 1].last_frame + 1 + c[n].first_frame + 1) / 2;
    }
    if (to - from < 4 || to - from > max_share * used) return false;
    *span = FrameSpan{from, to, first, last};
    return true;
}

RecOutcome with_span(const RecOutcome& line, const FrameSpan& s, const RecOutcome& part) {
    RecOutcome r = line;
    const int len = s.to - s.from;
    // A line cut to the reader's widest input has fewer frames per pixel than the stretch alone.
    const double part_used = part.padded_width > 0 ? static_cast<double>(part.num_frames) * part.resized_width / part.padded_width : 0.0;
    const double scale = part_used > 1.25 * len ? len / part_used : 1.0;
    std::vector<CtcCharSpan> mid;
    for (CtcCharSpan c : part.chars) {
        for (int* f : {&c.first_frame, &c.last_frame, &c.peak_frame}) *f = s.from + std::clamp(static_cast<int>(*f * scale), 0, len - 1);
        mid.push_back(std::move(c));
    }
    while (!mid.empty() && mid.front().text == " ") mid.erase(mid.begin());
    while (!mid.empty() && mid.back().text == " ") mid.pop_back();
    // Nothing read in the stretch: its words must not vanish while the rest looks surer.
    if (mid.empty()) return line;
    r.chars.assign(line.chars.begin(), line.chars.begin() + static_cast<std::ptrdiff_t>(s.char_from));
    r.chars.insert(r.chars.end(), mid.begin(), mid.end());
    r.chars.insert(r.chars.end(), line.chars.begin() + static_cast<std::ptrdiff_t>(s.char_to), line.chars.end());
    for (int t = s.from; t < s.to && t < static_cast<int>(r.path.size()); ++t) {
        const size_t k = static_cast<size_t>(t - s.from);
        r.path[static_cast<size_t>(t)] = k < part.path.size() ? part.path[k] : RecFrame{0, 1.f, 0.f};
        // Class numbers differ between readers: only blank or not matters later.
    }
    r.alts.clear();
    for (const RecAlt& a : line.alts)
        if (a.frame < s.from) r.alts.push_back(a);
    for (RecAlt a : part.alts) {
        a.frame = s.from + static_cast<int>(a.frame * scale);
        if (a.frame < s.to) r.alts.push_back(std::move(a));
    }
    for (const RecAlt& a : line.alts)
        if (a.frame >= s.to) r.alts.push_back(a);
    double sum = 0.0;
    r.min_prob = r.min_margin = r.peak_min_prob = r.peak_min_margin = 1.f;
    for (const CtcCharSpan& c : r.chars) {
        sum += static_cast<double>(c.prob);
        r.min_prob = std::min(r.min_prob, c.prob);
        r.peak_min_prob = std::min(r.peak_min_prob, c.peak_prob);
        r.peak_min_margin = std::min(r.peak_min_margin, c.peak_prob - c.prob2);
    }
    r.min_margin = std::min(line.min_margin, part.min_margin);
    r.confidence = r.chars.empty() ? 0.f : static_cast<float>(sum / static_cast<double>(r.chars.size()));
    r.ok = part.ok && !r.chars.empty();
    r.ms = line.ms + part.ms;
    spell_text(false, false, &r);
    return r;
}

}  // namespace quesel_ocr
