#include "line_crop.h"

#include <algorithm>
#include <cmath>
#include <fstream>

#include "cv_compat.h"
namespace quesel_ocr {

std::vector<cv::Mat> prior_probe_crops(const std::vector<size_t>& jobs, const std::vector<cv::Mat>& crops,
                                       const std::vector<ScriptPrediction>& preds, int script) {
    std::vector<std::pair<float, size_t>> v;
    for (size_t i : jobs) {
        const cv::Mat& c = crops[i];
        if (preds[i].top1 == script && c.cols >= 64 && static_cast<long long>(c.cols) >= 2LL * c.rows)
            v.push_back({preds[i].p1, i});
    }
    std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    if (v.size() > 3) v.resize(3);
    std::vector<cv::Mat> out;
    for (const auto& e : v) {
        const cv::Mat& c = crops[e.second];
        const int maxw = std::max(1, 10 * c.rows);
        out.push_back(c.cols > maxw ? c(cv::Rect(0, 0, maxw, c.rows)) : c);
    }
    return out;
}

bool parse_tta_kind(const std::string& name, TtaKind* kind) {
    if (name == "stretch15") *kind = TtaKind::Stretch15;
    else if (name == "stretch20") *kind = TtaKind::Stretch20;
    else if (name == "invert") *kind = TtaKind::Invert;
    else if (name == "gray_norm") *kind = TtaKind::GrayNorm;
    else if (name == "pad") *kind = TtaKind::Pad;
    else if (name == "rot180") *kind = TtaKind::Rot180;
    else return false;
    return true;
}

std::array<double, 9> mat_mul(const std::array<double, 9>& a,
                              const std::array<double, 9>& b) {
    std::array<double, 9> r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double v = 0.0;
            for (int k = 0; k < 3; ++k) v += a[static_cast<size_t>(i * 3 + k)] *
                                               b[static_cast<size_t>(k * 3 + j)];
            r[static_cast<size_t>(i * 3 + j)] = v;
        }
    }
    return r;
}

bool make_tta_variant(const cv::Mat& crop, TtaKind kind, cv::Mat* out,
                      std::array<double, 9>* variant_to_crop,
                      double* geom_h, int* geom_w) {
    const int w = crop.cols;
    const int h = crop.rows;
    const std::array<double, 9> ident = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    *geom_h = static_cast<double>(h);
    *geom_w = w;
    switch (kind) {
        case TtaKind::Stretch15:
        case TtaKind::Stretch20: {
            const double factor = kind == TtaKind::Stretch15 ? 1.5 : 2.0;
            const int nw = std::max(1, static_cast<int>(
                                          std::lround(static_cast<double>(w) * factor)));
            if (nw == w) {
                crop.copyTo(*out);
                *variant_to_crop = ident;
                return true;
            }
            resize_u8(crop, *out, cv::Size(nw, h), cv::INTER_LINEAR);
            const double sx = static_cast<double>(w) / static_cast<double>(nw);
            *variant_to_crop = {sx, 0, 0, 0, 1, 0, 0, 0, 1};
            *geom_w = nw;
            return true;
        }
        case TtaKind::Invert:
            cv::bitwise_not(crop, *out);
            *variant_to_crop = ident;
            return true;
        case TtaKind::GrayNorm: {
            cv::Mat gray;
            cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
            double mn = 0.0, mx = 0.0;
            cv::minMaxLoc(gray, &mn, &mx);
            if (mx > mn) {
                const double a = 255.0 / (mx - mn);
                const double b = -mn * a;
                gray.convertTo(gray, CV_8U, a, b);
            }
            cv::cvtColor(gray, *out, cv::COLOR_GRAY2BGR);
            *variant_to_crop = ident;
            return true;
        }
        case TtaKind::Pad: {
            const int m = std::max(1, static_cast<int>(
                                          std::lround(0.15 * static_cast<double>(h))));
            // Border colour: per-channel median of the crop's border pixels.
            const int nb = 2 * w + 2 * std::max(0, h - 2);
            std::vector<uchar> vals[3];
            for (int c = 0; c < 3; ++c) vals[c].reserve(static_cast<size_t>(std::max(0, nb)));
            for (int x = 0; x < w; ++x) {
                const cv::Vec3b& top = crop.at<cv::Vec3b>(0, x);
                const cv::Vec3b& bot = crop.at<cv::Vec3b>(h - 1, x);
                for (int c = 0; c < 3; ++c) {
                    vals[c].push_back(top[c]);
                    vals[c].push_back(bot[c]);
                }
            }
            for (int y = 1; y + 1 < h; ++y) {
                const cv::Vec3b& left = crop.at<cv::Vec3b>(y, 0);
                const cv::Vec3b& right = crop.at<cv::Vec3b>(y, w - 1);
                for (int c = 0; c < 3; ++c) {
                    vals[c].push_back(left[c]);
                    vals[c].push_back(right[c]);
                }
            }
            uchar med[3] = {0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                if (!vals[c].empty()) {
                    const size_t mid = vals[c].size() / 2;
                    std::nth_element(vals[c].begin(), vals[c].begin() + mid, vals[c].end());
                    med[c] = vals[c][mid];
                }
            }
            cv::Mat padded(h + 2 * m, w + 2 * m, CV_8UC3,
                           cv::Scalar(med[0], med[1], med[2]));
            crop.copyTo(padded(cv::Rect(m, m, w, h)));
            *out = padded;
            // Variant x coordinates include the padding margin; map them back
            // to the original crop.  The vertical extent stays the original
            // crop height so word boxes cover the line box, not the margin.
            *variant_to_crop = {1, 0, -static_cast<double>(m), 0, 1, 0, 0, 0, 1};
            *geom_h = static_cast<double>(h);
            *geom_w = w + 2 * m;
            return true;
        }
        case TtaKind::Rot180: {
            cv::Mat flipped;
            cv::flip(crop, flipped, -1);
            *out = flipped;
            *variant_to_crop = {-1, 0, static_cast<double>(w), 0, -1,
                                static_cast<double>(h), 0, 0, 1};
            return true;
        }
    }
    return false;
}

cv::Mat crop_box(const cv::Mat& img, const std::array<cv::Point2f, 4>& box_in,
                 std::array<double, 9>* crop_to_image,
                 double margin) {
    std::array<cv::Point2f, 4> box = box_in;
    if (margin > 0.0) {
        cv::Point2f center(0.f, 0.f);
        for (int i = 0; i < 4; ++i) {
            center.x += box[i].x * 0.25f;
            center.y += box[i].y * 0.25f;
        }
        const float f = static_cast<float>(1.0 + margin);
        for (int i = 0; i < 4; ++i) {
            box[i].x = center.x + (box[i].x - center.x) * f;
            box[i].y = center.y + (box[i].y - center.y) * f;
        }
    }
    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        const float dx = a.x - b.x;
        const float dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);  // float32, as np.linalg.norm
    };
    const float wf = std::max(dist(box[0], box[1]), dist(box[2], box[3]));
    const float hf = std::max(dist(box[0], box[3]), dist(box[1], box[2]));
    const int w = std::max(static_cast<int>(wf), 1);
    const int h = std::max(static_cast<int>(hf), 1);

    const cv::Point2f src[4] = {box[0], box[1], box[2], box[3]};
    const cv::Point2f dst[4] = {cv::Point2f(0.f, 0.f), cv::Point2f(static_cast<float>(w), 0.f),
                                cv::Point2f(static_cast<float>(w), static_cast<float>(h)),
                                cv::Point2f(0.f, static_cast<float>(h))};
    cv::Mat m = cv::getPerspectiveTransform(src, dst);
    cv::Mat crop;
    cv::warpPerspective(img, crop, m, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    bool rotated = false;
    if (static_cast<double>(crop.rows) / static_cast<double>(crop.cols) >= 1.5) {
        cv::rotate(crop, crop, cv::ROTATE_90_COUNTERCLOCKWISE);
        rotated = true;
    }
    if (crop_to_image) {
        cv::Mat m64;
        m.convertTo(m64, CV_64F);
        cv::Mat pre_to_img = m64.inv();  // pre-rotation crop -> image
        cv::Mat total = pre_to_img;
        if (rotated) {
            // Final rotated crop -> pre-rotation crop: old x = w - y',
            // old y = x' (90 deg counter-clockwise).
            cv::Mat rmat = cv::Mat::zeros(3, 3, CV_64F);
            rmat.at<double>(0, 1) = -1.0;
            rmat.at<double>(0, 2) = static_cast<double>(w);
            rmat.at<double>(1, 0) = 1.0;
            rmat.at<double>(2, 2) = 1.0;
            total = pre_to_img * rmat;
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                (*crop_to_image)[static_cast<size_t>(r * 3 + c)] =
                    total.at<double>(r, c);
            }
        }
    }
    return crop;
}

bool box_is_tall(const std::array<cv::Point2f, 4>& box, double min_aspect) {
    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        const float dx = a.x - b.x;
        const float dy = a.y - b.y;
        return std::sqrt(dx * dx + dy * dy);
    };
    const float wf = std::max(dist(box[0], box[1]), dist(box[2], box[3]));
    const float hf = std::max(dist(box[0], box[3]), dist(box[1], box[2]));
    return wf > 0.f && static_cast<double>(hf) / static_cast<double>(wf) >= min_aspect;
}

bool write_ppm(const std::string& path, const cv::Mat& m) {
    if (m.empty() || m.type() != CV_8UC3) return false;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << m.cols << " " << m.rows << "\n255\n";
    for (int y = 0; y < m.rows; ++y)
        f.write(reinterpret_cast<const char*>(m.ptr<uchar>(y)),
                static_cast<std::streamsize>(m.cols) * 3);
    return static_cast<bool>(f);
}

}  // namespace quesel_ocr
