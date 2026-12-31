#include "jsonl.h"

#include <cmath>
#include <cstdio>

#include "util.h"

namespace quesel_ocr {

namespace {

void append_number(std::string& s, double v, int decimals) {
    // JSON has no NaN or infinity (a broken GPU driver can produce them): write 0.
    if (!std::isfinite(v)) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    s += buf;
}

long whole(float v) { return std::isfinite(v) ? std::lround(static_cast<double>(v)) : 0; }

}  // namespace

std::string record_json(const std::string& image, int width, int height,
                        const std::vector<double>& latency_ms, const StageTimes& stages,
                        const std::vector<TextLine>& lines, bool include_chars,
                        int cascade_lines, int tta_lines, bool include_reader,
                        bool include_signals, const std::vector<std::string>& missing_models) {
    std::string s;
    s.reserve(256 + lines.size() * 160);
    s += "{\"image\":\"";
    s += json_escape(image);
    s += "\",\"engine\":\"quesel_ocr\",\"width\":";
    s += std::to_string(width);
    s += ",\"height\":";
    s += std::to_string(height);
    s += ",\"latency_ms\":[";
    for (size_t i = 0; i < latency_ms.size(); ++i) {
        if (i) s += ',';
        append_number(s, latency_ms[i], 3);
    }
    s += "],\"latency_ms_median\":";
    append_number(s, median(latency_ms), 3);

    s += ",\"stages\":{\"decode\":";
    append_number(s, stages.decode_ms, 3);
    s += ",\"det_pre\":";
    append_number(s, stages.det_pre_ms, 3);
    s += ",\"det_infer\":";
    append_number(s, stages.det_infer_ms, 3);
    s += ",\"det_post\":";
    append_number(s, stages.det_post_ms, 3);
    s += ",\"crop\":";
    append_number(s, stages.crop_ms, 3);
    s += ",\"cls\":";
    append_number(s, stages.cls_ms, 3);
    s += ",\"load\":";
    append_number(s, stages.load_ms, 3);
    s += ",\"rec\":";
    append_number(s, stages.rec_ms, 3);
    s += ",\"total\":";
    append_number(s, stages.total_ms, 3);

    s += '}';
    if (cascade_lines >= 0) {
        s += ",\"cascade\":";
        s += std::to_string(cascade_lines);
    }
    if (tta_lines >= 0) {
        s += ",\"tta\":";
        s += std::to_string(tta_lines);
    }
    if (!missing_models.empty()) {
        s += ",\"missing_models\":[";
        for (size_t i = 0; i < missing_models.size(); ++i) {
            if (i) s += ',';
            s += '"';
            s += json_escape(missing_models[i]);
            s += '"';
        }
        s += ']';
    }
    s += ",\"lines\":[";
    for (size_t i = 0; i < lines.size(); ++i) {
        const TextLine& line = lines[i];
        if (i) s += ',';
        s += "{\"text\":\"";
        s += json_escape(line.text);
        s += "\",\"points\":[";
        for (int j = 0; j < 4; ++j) {
            if (j) s += ',';
            s += '[';
            s += std::to_string(whole(line.points[j].x));
            s += ',';
            s += std::to_string(whole(line.points[j].y));
            s += ']';
        }
        s += "],\"confidence\":";
        append_number(s, line.confidence, 6);
        s += ",\"det_confidence\":";
        append_number(s, line.det_confidence, 6);
        if (include_reader) {
            s += ",\"reader\":\"";
            s += json_escape(line.reader);
            s += '"';
        }
        if (include_signals) {
            s += ",\"min_prob\":";
            append_number(s, line.min_prob, 6);
            s += ",\"min_margin\":";
            append_number(s, line.min_margin, 6);
        }
        s += ",\"words\":[";
        for (size_t w = 0; w < line.words.size(); ++w) {
            const Word& word = line.words[w];
            if (w) s += ',';
            s += "{\"text\":\"";
            s += json_escape(word.text);
            s += "\",\"points\":[";
            for (int j = 0; j < 4; ++j) {
                if (j) s += ',';
                s += '[';
                append_number(s, word.points[j].x, 1);
                s += ',';
                append_number(s, word.points[j].y, 1);
                s += ']';
            }
            s += "],\"confidence\":";
            append_number(s, word.confidence, 6);
            s += '}';
        }
        s += ']';
        if (include_chars) {
            s += ",\"chars\":[";
            for (size_t c = 0; c < line.chars.size(); ++c) {
                const Char& ch = line.chars[c];
                if (c) s += ',';
                s += "{\"text\":\"";
                s += json_escape(ch.text);
                s += "\",\"points\":[";
                for (int j = 0; j < 4; ++j) {
                    if (j) s += ',';
                    s += '[';
                    append_number(s, ch.points[j].x, 1);
                    s += ',';
                    append_number(s, ch.points[j].y, 1);
                    s += ']';
                }
                s += "]}";
            }
            s += ']';
        }
        s += '}';
    }
    s += "]}";
    return s;
}

}  // namespace quesel_ocr
