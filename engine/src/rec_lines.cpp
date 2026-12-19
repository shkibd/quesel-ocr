#include "rec_lines.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "recognizer.h"
#include "bounded_pool.h"
#include "ctc_align.h"
#include "util.h"

namespace quesel_ocr {

namespace {

struct Entry {
    std::string image;
    std::array<cv::Point2f, 4> pts{};
    std::string gt;
};

bool parse_entry(const std::string& line, Entry* e) {
    const size_t b1 = line.find('|');
    if (b1 == std::string::npos) return false;
    const size_t b2 = line.find('|', b1 + 1);
    if (b2 == std::string::npos) return false;
    e->image = line.substr(0, b1);
    e->gt = line.substr(b2 + 1);
    const std::string pts = line.substr(b1 + 1, b2 - b1 - 1);
    size_t pos = 0;
    for (int i = 0; i < 4; ++i) {
        const size_t sc = pts.find(';', pos);
        const std::string one = pts.substr(pos, sc == std::string::npos ? sc : sc - pos);
        const size_t c = one.find(',');
        if (c == std::string::npos) return false;
        e->pts[i].x = static_cast<float>(std::atof(one.substr(0, c).c_str()));
        e->pts[i].y = static_cast<float>(std::atof(one.substr(c + 1).c_str()));
        if (sc == std::string::npos) break;
        pos = sc + 1;
    }
    return true;
}

cv::Mat crop_line(const cv::Mat& img, const std::array<cv::Point2f, 4>& box_in,
                  double margin, double pad_frac) {
    std::array<cv::Point2f, 4> box = box_in;
    if (margin > 0.0) {
        cv::Point2f c(0.f, 0.f);
        for (const cv::Point2f& p : box) {
            c.x += p.x * 0.25f;
            c.y += p.y * 0.25f;
        }
        const float f = static_cast<float>(1.0 + margin);
        for (cv::Point2f& p : box) {
            p.x = c.x + (p.x - c.x) * f;
            p.y = c.y + (p.y - c.y) * f;
        }
    }
    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        const float dx = a.x - b.x;
        const float dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);
    };
    const int w = std::max(static_cast<int>(std::max(dist(box[0], box[1]),
                                                    dist(box[2], box[3]))), 1);
    const int h = std::max(static_cast<int>(std::max(dist(box[0], box[3]),
                                                    dist(box[1], box[2]))), 1);
    const cv::Point2f src[4] = {box[0], box[1], box[2], box[3]};
    const cv::Point2f dst[4] = {cv::Point2f(0.f, 0.f),
                                cv::Point2f(static_cast<float>(w), 0.f),
                                cv::Point2f(static_cast<float>(w), static_cast<float>(h)),
                                cv::Point2f(0.f, static_cast<float>(h))};
    cv::Mat m = cv::getPerspectiveTransform(src, dst);
    cv::Mat crop;
    cv::warpPerspective(img, crop, m, cv::Size(w, h), cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);
    if (static_cast<double>(crop.rows) / static_cast<double>(crop.cols) >= 1.5) {
        cv::rotate(crop, crop, cv::ROTATE_90_COUNTERCLOCKWISE);
    }
    if (pad_frac > 0.0) {
        const int pad = static_cast<int>(std::lround(pad_frac * crop.rows));
        if (pad > 0) {
            cv::Mat padded;
            cv::copyMakeBorder(crop, padded, pad, pad, 0, 0, cv::BORDER_REPLICATE);
            crop = padded;
        }
    }
    return crop;
}

}  // namespace

int run_rec_lines(const std::string& list_path, const std::string& out_path,
                  const Options& opts, double pad_frac) {
    std::ifstream in(list_path);
    if (!in) {
        std::fprintf(stderr, "error: cannot read %s\n", list_path.c_str());
        return 1;
    }
    std::vector<Entry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Entry e;
        if (!parse_entry(line, &e)) {
            std::fprintf(stderr, "error: bad manifest line: %s\n", line.c_str());
            return 1;
        }
        entries.push_back(e);
    }
    std::string err;
    RecPool rec;
    const int rec_bt = opts.rec_omp_blocktime >= 0 ? opts.rec_omp_blocktime : opts.omp_blocktime;
    if (!rec.init(opts.rec_dir, opts.rec_workers, opts.fp16, opts.vulkan_rec, &err,
                  opts.pin_workers, 1, rec_bt, pool_cap_from_mb(opts.pool_cap_mb))) {
        std::fprintf(stderr, "error: recogniser: %s\n", err.c_str());
        return 1;
    }
    std::ofstream out(out_path);
    if (!out) {
        std::fprintf(stderr, "error: cannot write %s\n", out_path.c_str());
        return 1;
    }
    // Group consecutive entries by image so each image is decoded once.
    size_t i = 0;
    while (i < entries.size()) {
        size_t j = i;
        while (j < entries.size() && entries[j].image == entries[i].image) ++j;
        cv::Mat img = cv::imread(entries[i].image, cv::IMREAD_COLOR);
        if (img.empty()) {
            std::fprintf(stderr, "WARN cannot read %s\n", entries[i].image.c_str());
            i = j;
            continue;
        }
        std::vector<cv::Mat> crops;
        for (size_t k = i; k < j; ++k) {
            crops.push_back(crop_line(img, entries[k].pts, opts.crop_margin, pad_frac));
        }
        std::vector<RecOutcome> outcomes;
        const auto t0 = Clock::now();
        if (!rec.run(crops, &outcomes, &err)) {
            std::fprintf(stderr, "error: recogniser: %s\n", err.c_str());
            return 1;
        }
        const double ms_per_line =
            elapsed_ms(t0, Clock::now()) / static_cast<double>(outcomes.size());
        const std::array<double, 9> ident = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        for (size_t k = 0; k < outcomes.size(); ++k) {
            const RecOutcome& oc = outcomes[k];
            const CtcAlignResult al =
                ctc_align(oc.chars, oc.resized_width, oc.num_frames, ident,
                          static_cast<double>(crops[k].rows), crops[k].cols,
                          oc.padded_width);
            out << "{\"image\":\"" << json_escape(entries[i + k].image)
                << "\",\"index\":" << (i + k)
                << ",\"width\":" << crops[k].cols << ",\"height\":" << crops[k].rows
                << ",\"text\":\"" << json_escape(oc.text)
                << "\",\"confidence\":" << static_cast<double>(oc.confidence)
                << ",\"ms\":" << ms_per_line;
            if (opts.line_debug) {
                out << ",\"min_prob\":" << static_cast<double>(oc.min_prob)
                    << ",\"min_margin\":" << static_cast<double>(oc.min_margin);
            }
            out << ",\"gt\":\"" << json_escape(entries[i + k].gt) << "\"";
            out << ",\"words\":[";
            for (size_t w = 0; w < al.words.size(); ++w) {
                if (w) out << ",";
                out << "{\"text\":\"" << json_escape(al.words[w].text)
                    << "\",\"confidence\":" << static_cast<double>(al.words[w].confidence)
                    << ",\"points\":[";
                for (int q = 0; q < 4; ++q) {
                    if (q) out << ",";
                    out << "[" << static_cast<double>(al.words[w].points[q].x) << ","
                        << static_cast<double>(al.words[w].points[q].y) << "]";
                }
                out << "]}";
            }
            out << "],\"chars\":[";
            for (size_t c = 0; c < al.chars.size(); ++c) {
                if (c) out << ",";
                out << "{\"text\":\"" << json_escape(al.chars[c].text) << "\",\"points\":[";
                for (int q = 0; q < 4; ++q) {
                    if (q) out << ",";
                    out << "[" << static_cast<double>(al.chars[c].points[q].x) << ","
                        << static_cast<double>(al.chars[c].points[q].y) << "]";
                }
                out << "]}";
            }
            out << "]}\n";
        }
        i = j;
    }
    std::fprintf(stderr, "wrote %zu lines to %s\n", entries.size(), out_path.c_str());
    return 0;
}

}  // namespace quesel_ocr
