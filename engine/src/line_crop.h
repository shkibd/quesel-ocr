// Crops of a line for the readers and their variants for another reading.
#ifndef QUESEL_OCR_LINE_CROP_H
#define QUESEL_OCR_LINE_CROP_H

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "quesel_ocr/quesel_ocr.h"
#include "script_cls.h"

namespace quesel_ocr {

// --page-prior-strong: the lines to show to the script's own reader before the page is taken for its script,
// at most 3 of the most confident ones, cut to 10 line heights.
std::vector<cv::Mat> prior_probe_crops(const std::vector<size_t>& jobs, const std::vector<cv::Mat>& crops,
                                       const std::vector<ScriptPrediction>& preds, int script);

enum class TtaKind { Stretch15, Stretch20, Invert, GrayNorm, Pad, Rot180 };

bool parse_tta_kind(const std::string& name, TtaKind* kind);

std::array<double, 9> mat_mul(const std::array<double, 9>& a,
                              const std::array<double, 9>& b);

// Builds one TTA variant of `crop`.  `variant_to_crop` maps variant crop
// coordinates back to the coordinates of `crop`; `geom_h`/`geom_w` tell
// ctc_align how the variant pixels relate to the network input (for pad the
// horizontal frame scale uses the padded width while the vertical extent
// stays the original crop height).
bool make_tta_variant(const cv::Mat& crop, TtaKind kind, cv::Mat* out,
                      std::array<double, 9>* variant_to_crop,
                      double* geom_h, int* geom_w);

// PaddleOCR get_rotate_crop_image: perspective crop, rotate 90 CCW when the
// crop is at least 1.5x taller than wide.
cv::Mat crop_box(const cv::Mat& img, const std::array<cv::Point2f, 4>& box_in,
                 std::array<double, 9>* crop_to_image = nullptr,
                 double margin = 0.0);

// Same side-length rule crop_box uses to decide the 90-degree rotation: true
// when the perspective crop is at least min_aspect taller than wide before the
// rotation (i.e. the reader received a rotated upright column).
bool box_is_tall(const std::array<cv::Point2f, 4>& box, double min_aspect);

// Write a binary PPM (no image codecs needed in the engine); used only by
// the QUESEL_OCR_DUMP_CURVED_DIR debug hook.
bool write_ppm(const std::string& path, const cv::Mat& m);

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_LINE_CROP_H
