#include "recognizer.h"

#include "rtl_order.h"
#include "perf_hint.h"
#include "bounded_pool.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <fstream>
#include <limits>
#include <utility>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <allocator.h>
#include <net.h>

#if QUESEL_OCR_TESS
#include <leptonica/allheaders.h>
#include <leptonica/arrayaccess.h>
#include <tesseract/baseapi.h>
#include <tesseract/resultiterator.h>
#endif

#include "cv_compat.h"

#include "config.h"
#include "net_options.h"
#include "util.h"

namespace tesseract {
class TessBaseAPI;
}

namespace quesel_ocr {

namespace {
TessOptions g_tess_options;
}

void set_tess_options(const TessOptions& opts) { g_tess_options = opts; }
const TessOptions& tess_options() { return g_tess_options; }

// One loaded reader model directory: shared ncnn::Net (or Tesseract config)
// and the immutable settings.  Extractors and allocators live on the calling
// worker thread; loading happens once before the model is published.
struct RecModel {
    std::string dir;
    ncnn::Net net;
    bool attention = false;  // the network has attention layers
    RecSettings set;

    bool tess = false;              // tess.txt present: Tesseract LSTM reader
    std::string tess_dir;           // directory with <lang>.traineddata
    std::string tess_lang;
    TessOptions tess_opt;
    int threads_per_worker = 1;

    bool load(const std::string& dir, bool fp16, bool vulkan, int threads,
              int omp_blocktime, std::string* err);
    bool preprocess(const cv::Mat& crop, bool tight, ncnn::Mat* out, int* resized_w,
                    int* pad_w) const;
    // tight: no empty part behind the line for readers without attention layers
    bool recognize(const cv::Mat& crop, bool tight, RecOutcome* outcome, std::string* err,
                   tesseract::TessBaseAPI* api,
                   ncnn::UnlockedPoolAllocator* blob_alloc,
                   ncnn::UnlockedPoolAllocator* ws_alloc) const;
    bool decode(const ncnn::Mat& feat, RecOutcome* outcome, std::string* err) const;
};

struct RecPool::Impl {
    RecModel model;
    std::vector<std::thread> threads;

    int ready_workers = 0;
    bool init_failed = false;
    std::condition_variable ready_cv;

    std::mutex m;
    std::condition_variable job_cv;
    std::condition_variable done_cv;
    std::vector<cv::Mat> jobs;
    std::vector<RecOutcome> results;
    size_t n_jobs = 0;
    size_t completed = 0;
    size_t next_job = 0;   // fast workers take from the front (widest crops first)
    size_t back_job = 0;   // slow workers take from the back (narrowest); [next_job, back_job)
    bool tiered = false;   // some workers are pinned to slower CPUs
    int idle_fast = 0;     // fast workers waiting for a job
    bool stop = false;
    std::string first_error;
    size_t pool_cap_bytes = 0;  // per-instance allocator cap (Options::pool_cap_mb)

    void worker_main(int cpu, bool fast);
};

namespace {

// CPUs sorted by capacity, fastest first. capacity from cpu_capacity (Linux EAS), else
// cpuinfo_max_freq, else all equal.
struct CpuInfo {
    int id;
    long capacity;
};
std::vector<CpuInfo> cpus_by_capacity() {
    std::vector<CpuInfo> out;
    const unsigned n = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned i = 0; i < n; ++i) {
        long cap = 0;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/";
        std::ifstream f(base + "cpu_capacity");
        if (!(f >> cap)) {
            std::ifstream g(base + "cpufreq/cpuinfo_max_freq");
            if (!(g >> cap)) cap = 1;
        }
        out.push_back({static_cast<int>(i), cap});
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const CpuInfo& a, const CpuInfo& b) { return a.capacity > b.capacity; });
    return out;
}

void pin_current_thread(int cpu) {
#if defined(__linux__)
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);  // 0 = calling thread on Linux
#else
    (void)cpu;
#endif
}

// UnlockedPoolAllocator is not thread-safe.  A RecPool worker normally runs a
// single-threaded net (opt.num_threads = 1), but --cascade-threads > 1 gives a
// worker a multi-threaded net whose layer-parallel OpenMP regions allocate
// temporaries from the extractor's allocator on several threads.  Keep one
// per-worker UnlockedPoolAllocator in that case too, with a mutex around it.
class LockedUnlockedPoolAllocator : public BoundedPoolAllocator {
public:
    using BoundedPoolAllocator::BoundedPoolAllocator;
    void* fastMalloc(size_t size) override {
        std::lock_guard<std::mutex> lk(m_);
        return BoundedPoolAllocator::fastMalloc(size);
    }
    void fastFree(void* ptr) override {
        std::lock_guard<std::mutex> lk(m_);
        BoundedPoolAllocator::fastFree(ptr);
    }

private:
    std::mutex m_;
};

std::string resolve_param(const std::string& dir) {
    std::error_code ec;
    const std::string a = join_path(dir, "rec.ncnn.param");
    if (std::filesystem::exists(a, ec)) return a;
    return join_path(dir, "rec.param");
}
std::string resolve_model(const std::string& dir) {
    std::error_code ec;
    const std::string a = join_path(dir, "rec.ncnn.bin");
    if (std::filesystem::exists(a, ec)) return a;
    return join_path(dir, "rec.bin");
}

uint32_t decode_utf8_cp(const std::string& s, size_t* i) {
    unsigned char c = static_cast<unsigned char>(s[*i]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
    if (*i + len > s.size()) { *i += 1; return 0xFFFD; }
    for (size_t k = 1; k < len; ++k)
        cp = (cp << 6) | (static_cast<unsigned char>(s[*i + k]) & 0x3F);
    *i += len;
    return cp;
}

std::string drop_arabic_marks(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        size_t start = i;
        const uint32_t cp = decode_utf8_cp(s, &i);
        if (cp == 0x0640 || (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670) continue;
        out.append(s, start, i - start);
    }
    return out;
}

std::string arabic_digits_to_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        size_t start = i;
        const uint32_t cp = decode_utf8_cp(s, &i);
        if (cp >= 0x0660 && cp <= 0x0669) {
            out.push_back(static_cast<char>('0' + (cp - 0x0660)));
        } else if (cp >= 0x06F0 && cp <= 0x06F9) {
            out.push_back(static_cast<char>('0' + (cp - 0x06F0)));
        } else {
            out.append(s, start, i - start);
        }
    }
    return out;
}

#if QUESEL_OCR_TESS
std::mutex g_tess_init_mutex;

std::string trim_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// Grey, scale to a fixed height, pick polarity (light text on dark background
// is inverted) and add a white border.  `content_w` is the width before the
// border; Tesseract symbol boxes are mapped back by subtracting the border.
bool tess_preprocess(const cv::Mat& crop, const TessOptions& opt, cv::Mat* out,
                     int* content_w, std::string* err) {
    if (crop.empty() || crop.cols < 1 || crop.rows < 1) {
        if (err) *err = "empty crop";
        return false;
    }
    cv::Mat gray;
    if (crop.channels() == 1) {
        gray = crop;
    } else if (crop.channels() == 4) {
        cv::cvtColor(crop, gray, cv::COLOR_BGRA2GRAY);
    } else {
        cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    }
    const int H = std::clamp(opt.height, 16, 256);
    const double scale = static_cast<double>(H) / static_cast<double>(gray.rows);
    const int W = std::max(1, static_cast<int>(std::lround(gray.cols * scale)));
    cv::Mat img;
    resize_u8(gray, img, cv::Size(W, H),
               scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);

    int polarity = opt.polarity;
    if (polarity == 0) {
        // Otsu split; the class with more pixels is the background.  If the
        // background is the darker class the crop is light-on-dark.
        cv::Mat bin;
        cv::threshold(img, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        double sum_lo = 0.0, sum_hi = 0.0;
        long long n_lo = 0, n_hi = 0;
        for (int y = 0; y < img.rows; ++y) {
            const uchar* v = img.ptr<uchar>(y);
            const uchar* b = bin.ptr<uchar>(y);
            for (int x = 0; x < img.cols; ++x) {
                if (b[x]) {
                    sum_hi += v[x];
                    ++n_hi;
                } else {
                    sum_lo += v[x];
                    ++n_lo;
                }
            }
        }
        if (n_lo > 0 && n_hi > 0) {
            const double mean_lo = sum_lo / static_cast<double>(n_lo);
            const double mean_hi = sum_hi / static_cast<double>(n_hi);
            const bool bg_is_lo = n_lo > n_hi;
            const double bg_mean = bg_is_lo ? mean_lo : mean_hi;
            const double fg_mean = bg_is_lo ? mean_hi : mean_lo;
            if (bg_mean < fg_mean) polarity = 2;
        }
    }
    if (polarity == 2) cv::bitwise_not(img, img);

    const int b = std::max(0, opt.border);
    if (b > 0) {
        cv::copyMakeBorder(img, img, b, b, b, b, cv::BORDER_CONSTANT,
                           cv::Scalar(255));
    }
    *out = img;
    *content_w = W;
    return true;
}

struct TessSym {
    std::string text;
    int left = 0;
    int right = 0;
    float conf = 0.f;
};
struct TessWord {
    std::vector<TessSym> syms;
    int left = 0;
    int right = 0;
    bool has = false;
    void add(TessSym s) {
        if (!has) {
            left = s.left;
            right = s.right;
            has = true;
        } else {
            left = std::min(left, s.left);
            right = std::max(right, s.right);
        }
        syms.push_back(std::move(s));
    }
};

bool has_rtl_codepoint(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const uint32_t cp = decode_utf8_cp(s, &i);
        if ((cp >= 0x0590 && cp <= 0x05FF) || (cp >= 0x0600 && cp <= 0x08FF) ||
            (cp >= 0xFB1D && cp <= 0xFDFF) || (cp >= 0xFE70 && cp <= 0xFEFF))
            return true;
    }
    return false;
}

// Tesseract's Indic LSTM models insert U+200C (ZWNJ) as an invisible glyph
// separator (85/200 Tamil and 55/200 Sinhala lines on the rendered set).  It
// is not visible text; drop ZWNJ/ZWSP/BOM, keep ZWJ (legitimate in Malayalam
// and Sinhala conjuncts).
std::string strip_invisible_format(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const size_t start = i;
        const uint32_t cp = decode_utf8_cp(s, &i);
        if (cp == 0x200B || cp == 0x200C || cp == 0xFEFF) continue;
        out.append(s, start, i - start);
    }
    return out;
}

// On outlined or noisy text the models of Indian scripts write a stop, slash, comma, ... for
// the gap between two words. A mark glued to letters on both sides is rare in print, so a line
// with two or more of them, or an unsure line with one, gets spaces instead.
void indic_gap_marks(std::vector<std::string*> c, bool unsure) {
    auto cp = [&](size_t k) {
        size_t i = 0;
        return c[k]->empty() ? 0u : static_cast<uint32_t>(decode_utf8_cp(*c[k], &i));
    };
    auto letter = [&](size_t k) {
        const uint32_t x = cp(k);
        return x >= 0x900 && x <= 0xDFF && x != 0x964 && x != 0x965 && ((x & 0x7F) < 0x66 || (x & 0x7F) > 0x6F);
    };
    // Letters of the word that ends before (d < 0) or starts after (d > 0) the mark.
    auto length = [&](size_t k, int d) {
        int n = 0;
        for (long i = static_cast<long>(k) + d; i >= 0 && i < static_cast<long>(c.size()) && letter(static_cast<size_t>(i)); i += d) ++n;
        return n;
    };
    std::vector<size_t> marks;
    for (size_t k = 1; k + 1 < c.size(); ++k)
        if (c[k]->size() == 1 && std::strchr(".,;/|!'(", (*c[k])[0]) && std::min(length(k, -1), length(k, 1)) >= 2 &&
            std::max(length(k, -1), length(k, 1)) >= 3)  // not a dotted abbreviation
            marks.push_back(k);
    if (marks.size() >= (unsure ? 1u : 2u))
        for (size_t k : marks) *c[k] = " ";
}

bool tess_recognize(const cv::Mat& crop, const TessOptions& opt,
                    tesseract::TessBaseAPI* api, RecOutcome* out,
                    std::string* err) {
    if (!api) {
        if (err) *err = "tesseract reader is not initialised";
        return false;
    }
    cv::Mat img;
    int content_w = 0;
    if (!tess_preprocess(crop, opt, &img, &content_w, err)) return false;

    Pix* pix = pixCreate(img.cols, img.rows, 8);
    if (!pix) {
        if (err) *err = "pixCreate failed";
        return false;
    }
    const int wpl = pixGetWpl(pix);
    l_uint32* pdata = pixGetData(pix);
    for (int y = 0; y < img.rows; ++y) {
        const uchar* src = img.ptr<uchar>(y);
        l_uint32* row = pdata + static_cast<size_t>(y) * static_cast<size_t>(wpl);
        // SET_DATA_BYTE handles Leptonica's 32-bit word packing (and its
        // little-/big-endian byte order) for 8 bpp Pix data.
        for (int x = 0; x < img.cols; ++x) SET_DATA_BYTE(row, x, src[x]);
    }
    api->SetImage(pix);
    const int rc = api->Recognize(nullptr);
    if (rc != 0) {
        pixDestroy(&pix);
        if (err) *err = "tesseract Recognize failed";
        return false;
    }

    std::string text;
    if (char* t = api->GetUTF8Text()) {
        text = strip_invisible_format(t);
        delete[] t;
    }
    for (char& c : text) {
        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
    }
    text = trim_ws(text);

    std::vector<TessWord> words;
    std::unique_ptr<tesseract::ResultIterator> it(api->GetIterator());  // owned by the caller
    if (it) {
        it->Begin();
        do {
            if (it->IsAtBeginningOf(tesseract::RIL_WORD)) words.emplace_back();
            if (!words.empty()) {
                char* st = it->GetUTF8Text(tesseract::RIL_SYMBOL);
                int l = 0, t = 0, r = 0, b = 0;
                const bool box = it->BoundingBox(tesseract::RIL_SYMBOL, &l, &t, &r, &b);
                if (st && *st && box && r >= l) {
                    TessSym s;
                    s.text = strip_invisible_format(st);
                    s.left = l;
                    s.right = r;
                    s.conf = it->Confidence(tesseract::RIL_SYMBOL);
                    if (!s.text.empty()) words.back().add(std::move(s));
                }
                delete[] st;
            }
        } while (it->Next(tesseract::RIL_SYMBOL));
    }
    pixDestroy(&pix);

    std::vector<TessWord> kept;
    kept.reserve(words.size());
    for (TessWord& w : words) {
        if (w.has) kept.push_back(std::move(w));
    }

    if (text.empty() && !kept.empty()) {
        for (size_t i = 0; i < kept.size(); ++i) {
            if (i) text += ' ';
            for (const TessSym& s : kept[i].syms) text += s.text;
        }
        text = trim_ws(text);
    }

    // The det/CTC alignment layer expects spans in visual left-to-right order:
    // the pipeline reverses word texts for RTL lines (it assumes a CTC reader
    // emits visual order).  Tesseract's iterator yields logical order, so
    // put the word groups in visual (left-to-right box) order for RTL scripts.
    if (has_rtl_codepoint(text))
        std::stable_sort(kept.begin(), kept.end(),
                         [](const TessWord& a, const TessWord& b) { return a.left < b.left; });

    const int B = std::max(0, opt.border);
    auto to_frame = [&](int x) {
        return std::clamp(x - B, 0, std::max(0, content_w - 1));
    };

    out->chars.clear();
    double conf_sum = 0.0;
    int conf_n = 0;
    float sym_min = 1.f;
    for (size_t wi = 0; wi < kept.size(); ++wi) {
        const TessWord& w = kept[wi];
        for (const TessSym& s : w.syms) {
            CtcCharSpan cs;
            cs.text = s.text;
            cs.first_frame = to_frame(s.left);
            cs.last_frame = std::max(cs.first_frame, to_frame(s.right));
            cs.peak_frame = (cs.first_frame + cs.last_frame) / 2;
            cs.prob = std::clamp(s.conf / 100.0f, 0.0f, 1.0f);
            if (cs.prob < sym_min) sym_min = cs.prob;
            cs.prob2 = 0.f;
            cs.peak_prob = cs.prob;
            out->chars.push_back(std::move(cs));
            conf_sum += cs.prob;
            ++conf_n;
        }
        if (wi + 1 < kept.size()) {
            int x0 = to_frame(w.right + 1);
            int x1 = to_frame(kept[wi + 1].left - 1);
            if (x1 < x0) {
                const int mid = std::clamp((x0 + x1) / 2, 0, std::max(0, content_w - 1));
                x0 = x1 = mid;
            }
            CtcCharSpan sp;
            sp.text = " ";
            sp.first_frame = x0;
            sp.last_frame = std::max(x0, x1);
            sp.peak_frame = (sp.first_frame + sp.last_frame) / 2;
            sp.prob = 0.5f;
            sp.prob2 = 0.f;
            sp.peak_prob = 0.5f;
            out->chars.push_back(std::move(sp));
        }
    }

    {
        std::vector<std::string> cps;
        for (size_t i = 0; i < text.size();) {
            const size_t st = i;
            decode_utf8_cp(text, &i);
            cps.push_back(text.substr(st, i - st));
        }
        std::vector<std::string*> a, b;
        for (std::string& s : cps) a.push_back(&s);
        for (CtcCharSpan& s : out->chars) b.push_back(&s.text);
        const bool unsure = api->MeanTextConf() < 60;
        indic_gap_marks(std::move(a), unsure);
        indic_gap_marks(std::move(b), unsure);
        text.clear();
        for (const std::string& s : cps) text += s;
    }

    float conf = static_cast<float>(api->MeanTextConf()) / 100.0f;
    if (!(conf > 0.0f) && conf_n > 0) {
        conf = static_cast<float>(conf_sum / static_cast<double>(conf_n));
    }
    out->text = std::move(text);
    out->confidence = std::clamp(conf, 0.0f, 1.0f);
    // Tesseract exposes per-symbol confidences but no second-best class, so
    // min_prob comes from the symbols (falling back to the line confidence when
    // there are none) and min_margin falls back to the line confidence.
    if (!out->text.empty()) {
        out->min_prob = conf_n > 0 ? sym_min : out->confidence;
        out->min_margin = out->confidence;
    } else {
        out->min_prob = 0.f;
        out->min_margin = 0.f;
    }
    // Tesseract has no CTC peak frame; the peak signals equal the first ones.
    out->peak_min_prob = out->min_prob;
    out->peak_min_margin = out->min_margin;
    out->resized_width = content_w;
    out->padded_width = content_w;
    out->num_frames = content_w;
    out->path.clear();
    out->text_span.clear();
    out->ok = true;
    out->tesseract = true;
    return true;
}
#endif  // QUESEL_OCR_TESS

}  // namespace

bool RecModel::load(const std::string& dir, bool fp16, bool vulkan, int threads,
                    int omp_blocktime, std::string* err) {
    threads_per_worker = std::max(1, threads);
    std::error_code ec;
    const std::string tess_txt = join_path(dir, "tess.txt");
    if (std::filesystem::exists(tess_txt, ec)) {
#if QUESEL_OCR_TESS
        std::ifstream tf(tess_txt);
        std::string lang;
        if (!tf || !std::getline(tf, lang)) {
            if (err) *err = "cannot read " + tess_txt;
            return false;
        }
        while (!lang.empty() && std::isspace(static_cast<unsigned char>(lang.back())))
            lang.pop_back();
        size_t b = 0;
        while (b < lang.size() && std::isspace(static_cast<unsigned char>(lang[b]))) ++b;
        lang.erase(0, b);
        if (lang.empty()) {
            if (err) *err = "empty language name in " + tess_txt;
            return false;
        }
        const std::string data = join_path(dir, lang + ".traineddata");
        if (!std::filesystem::exists(data, ec)) {
            if (err) *err = "missing " + data;
            return false;
        }
        tess = true;
        tess_dir = dir;
        tess_lang = lang;
        tess_opt = tess_options();
        return true;
#else
        if (err)
            *err = dir + "/tess.txt needs a build with -DQUESEL_OCR_TESS=ON";
        return false;
#endif
    }
    Config cfg;
    if (!cfg.load(join_path(dir, "cfg.txt"), err)) {
        if (err) *err += " (run tools/export_cfg.py " + dir + ")";
        return false;
    }
    set.img_h = cfg.get_int("rec_img_h", 48);
    set.img_w_max = cfg.get_int("rec_img_w_max", 320);
    set.w_scale = cfg.get_double("rec_w_scale", 1.0);
    if (!(set.w_scale > 0.0)) set.w_scale = 1.0;
    set.num_classes = cfg.get_int("rec_num_classes", 0);
    set.use_space = cfg.get_int("rec_use_space", 0) != 0;
    set.rtl = cfg.get_int("rec_rtl", 0) != 0;
    set.strip_ar_marks = cfg.get_int("rec_strip_ar_marks", 0) != 0;
    set.input_blob = cfg.get_str("rec_input_blob", "in0");
    set.output_blob = cfg.get_str("rec_output_blob", "out0");
    Dict dict;
    if (!dict.load(join_path(dir, "dict.txt"), err)) return false;
    set.chars = dict.chars;
    if (set.num_classes != static_cast<int>(set.chars.size()) + 1 &&
        set.num_classes != static_cast<int>(set.chars.size()) + 2) {
        if (err)
            *err = "cfg rec_num_classes=" + std::to_string(set.num_classes) +
                   " does not match dictionary of " +
                   std::to_string(set.chars.size()) + " characters";
        return false;
    }
    set.use_space = set.num_classes == static_cast<int>(set.chars.size()) + 2;

    net.opt.num_threads = threads_per_worker;
    apply_net_options(net.opt, omp_blocktime, NetRole::kReader);
    if (const char* ex = std::getenv("QUESEL_OCR_NCNN_BF16_EXCLUDE")) {
        // Experiment: comma-separated substrings of reader directories kept out of bf16.
        std::string list(ex);
        size_t pos = 0;
        while (pos <= list.size()) {
            const size_t e = std::min(list.find(',', pos), list.size());
            const std::string item = list.substr(pos, e - pos);
            if (!item.empty() && dir.find(item) != std::string::npos) net.opt.use_bf16_storage = false;
            pos = e + 1;
        }
    }
    net.opt.use_fp16_packed = fp16;
    net.opt.use_fp16_storage = fp16;
    net.opt.use_fp16_arithmetic = fp16;
#if NCNN_VULKAN
    net.opt.use_vulkan_compute = vulkan;
    if (vulkan) apply_vulkan_precision(net.opt);
#else
    (void)vulkan;
#endif
    const std::string param = resolve_param(dir);
    const std::string model = resolve_model(dir);
    if (net.load_param(param.c_str()) != 0) {
        if (err) *err = "cannot load " + param;
        return false;
    }
    if (net.load_model(model.c_str()) != 0) {
        if (err) *err = "cannot load " + model;
        return false;
    }
    attention = std::any_of(net.layers().begin(), net.layers().end(), [](const ncnn::Layer* l) { return l->type == "MultiHeadAttention"; });
    return true;
}

bool RecModel::preprocess(const cv::Mat& crop, bool tight, ncnn::Mat* out,
                          int* resized_w_out, int* pad_w_out) const {
    const int h = crop.rows;
    const int w = crop.cols;
    const double ratio = set.w_scale * static_cast<double>(w) / static_cast<double>(h);
    // Python round() is half-to-even.
    int resized_w =
        static_cast<int>(std::max(16.0, std::nearbyint(static_cast<double>(set.img_h) * ratio)));
    resized_w = std::min(resized_w, std::max(set.img_w_max, 3200));

    // Readers that are only convolutions gain nothing from the empty part behind the line, it only
    // weakens the averages over the whole width.  Readers with attention layers were trained with it.
    const bool fit = tight && !attention;
    if (fit) resized_w = std::max(16, (resized_w + 4) / 8 * 8);
    cv::Mat resized;
    resize_u8(crop, resized, cv::Size(resized_w, set.img_h), cv::INTER_LINEAR);
    const int pad_w = fit ? resized_w : (resized_w + 31) / 32 * 32;

    float lut[256];
    for (int v = 0; v < 256; ++v) {
        lut[v] = (static_cast<float>(v) / 255.0f - 0.5f) / 0.5f;
    }

    ncnn::Mat in(pad_w, set.img_h, 3);
    in.fill(0.f);  // padding is normalised 0, as in the reference canvas
    for (int c = 0; c < 3; ++c) {
        float* dst = in.channel(c);
        const int stride = pad_w;
        for (int y = 0; y < set.img_h; ++y) {
            const uchar* src = resized.ptr<uchar>(y);
            float* drow = dst + static_cast<size_t>(y) * stride;
            for (int x = 0; x < resized_w; ++x) drow[x] = lut[src[x * 3 + c]];
        }
    }
    *out = in;
    if (resized_w_out) *resized_w_out = resized_w;
    if (pad_w_out) *pad_w_out = pad_w;
    return true;
}

void spell_text(bool rtl, bool strip_ar_marks, RecOutcome* outcome) {
    std::vector<std::string> parts;
    std::vector<int> part_span;
    for (size_t k = 0; k < outcome->chars.size(); ++k) {
        parts.push_back(outcome->chars[k].text);
        part_span.push_back(static_cast<int>(k));
    }
    // Annotated post-processing: the same transformations as before, on parts +
    // span indices, so `text_span` maps every final code point to its CTC span
    // (-1 for a space inserted by split_arabic_ltr).
    auto part_cp = [](const std::string& p) {
        size_t k = 0;
        return decode_utf8_cp(p, &k);
    };
    if (strip_ar_marks) {
        std::vector<std::string> np;
        std::vector<int> ns;
        np.reserve(parts.size());
        ns.reserve(parts.size());
        for (size_t k = 0; k < parts.size(); ++k) {
            const uint32_t cp = part_cp(parts[k]);
            if (cp == 0x0640 || (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670) continue;
            np.push_back(std::move(parts[k]));
            ns.push_back(part_span[k]);
        }
        parts = std::move(np);
        part_span = std::move(ns);
    }
    if (rtl) {
        bool any_rtl = false;
        std::vector<uint32_t> cps;
        cps.reserve(parts.size());
        for (const std::string& p : parts) {
            const uint32_t cp = part_cp(p);
            cps.push_back(cp);
            any_rtl |= is_rtl_cp(cp);
        }
        if (any_rtl) {
            std::vector<char> mirrored;
            const std::vector<size_t> order = rtl_logical_char_order(cps, &mirrored);
            std::vector<std::string> np;
            std::vector<int> ns;
            np.reserve(parts.size());
            ns.reserve(parts.size());
            for (size_t k : order) {
                const char* m = mirrored[k] ? mirrored_bracket(cps[k]) : nullptr;
                np.push_back(m ? std::string(m) : std::move(parts[k]));
                ns.push_back(part_span[k]);
            }
            // A comma, full stop, ... belongs to the word before it; the reader often sees the
            // gap on its other side: "a ،b" -> "a، b".
            for (size_t k = 1; k + 2 < np.size(); ++k)
                if (np[k] == " " && np[k - 1] != " " && is_clause_mark(part_cp(np[k + 1])) &&
                    is_rtl_cp(part_cp(np[k - 1])) && is_rtl_letter_cp(part_cp(np[k + 2]))) {
                    std::swap(np[k], np[k + 1]);
                    std::swap(ns[k], ns[k + 1]);
                }
            parts = std::move(np);
            part_span = std::move(ns);
        }
    }
    {
        std::vector<std::string> np;
        std::vector<int> ns;
        np.reserve(parts.size() + 8);
        ns.reserve(parts.size() + 8);
        uint32_t prev2_cp = 0, prev_cp = 0;
        for (size_t k = 0; k < parts.size(); ++k) {
            const uint32_t cp = part_cp(parts[k]);
            if (prev_cp &&
                (arabic_ltr_split_pair(prev_cp, cp) || clause_split(prev2_cp, prev_cp, cp))) {
                np.push_back(" ");
                ns.push_back(-1);
            }
            np.push_back(std::move(parts[k]));
            ns.push_back(part_span[k]);
            prev2_cp = prev_cp;
            prev_cp = cp;
        }
        parts = std::move(np);
        part_span = std::move(ns);
    }
    std::string text;
    text.reserve(outcome->chars.size() + 8);
    for (const std::string& p : parts) text += p;
    outcome->text_span = std::move(part_span);
    outcome->text = text;
}

// Largest value of row[a..b), at least -1.
float max_of(const float* row, int a, int b) {
    float m = -1.f;
    int i = a;
#if defined(__ARM_NEON)
    float32x4_t m0 = vdupq_n_f32(m), m1 = m0, m2 = m0, m3 = m0;
    for (; i + 16 <= b; i += 16) {
        m0 = vmaxq_f32(m0, vld1q_f32(row + i));
        m1 = vmaxq_f32(m1, vld1q_f32(row + i + 4));
        m2 = vmaxq_f32(m2, vld1q_f32(row + i + 8));
        m3 = vmaxq_f32(m3, vld1q_f32(row + i + 12));
    }
    m = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
#elif defined(__SSE2__)
    __m128 m0 = _mm_set1_ps(m), m1 = m0, m2 = m0, m3 = m0;
    for (; i + 16 <= b; i += 16) {
        m0 = _mm_max_ps(m0, _mm_loadu_ps(row + i));
        m1 = _mm_max_ps(m1, _mm_loadu_ps(row + i + 4));
        m2 = _mm_max_ps(m2, _mm_loadu_ps(row + i + 8));
        m3 = _mm_max_ps(m3, _mm_loadu_ps(row + i + 12));
    }
    alignas(16) float v[4];
    _mm_store_ps(v, _mm_max_ps(_mm_max_ps(m0, m1), _mm_max_ps(m2, m3)));
    m = std::max(std::max(v[0], v[1]), std::max(v[2], v[3]));
#endif
    for (; i < b; ++i)
        if (row[i] > m) m = row[i];
    return m;
}

// First largest class of one frame, its probability and the second largest probability.
// The readers have up to 18,700 classes, so the scan runs over blocks.
void top_two(const float* row, int n, int* best, float* p1, float* p2) {
    constexpr int kBlock = 256;
    int at = 0;
    float m = -1.f, second = -1.f;
    for (int a = 0; a < n; a += kBlock) {
        const float v = max_of(row, a, std::min(n, a + kBlock));
        if (v > m) {
            second = m;
            m = v;
            at = a;
        } else if (v > second) {
            second = v;
        }
    }
    const int end = std::min(n, at + kBlock);
    int i = at;
    while (i < end - 1 && !(row[i] == m)) ++i;
    second = std::max(second, std::max(max_of(row, at, i), max_of(row, i + 1, end)));
    *best = i;
    *p1 = row[i];
    *p2 = std::max(second, 0.f);
}

// Classes of an unsure frame with at least kAltMin probability, the six best (RecOutcome::alts).
constexpr float kSureFrame = 0.98f;
constexpr float kAltMin = 0.003f;
void add_alternatives(const RecSettings& set, const float* row, int n, int t, std::vector<RecAlt>* alts) {
    const size_t start = alts->size();
    const int nchars = static_cast<int>(set.chars.size());
    for (int a = 0; a < n; a += 256) {
        const int b = std::min(n, a + 256);
        if (max_of(row, a, b) < kAltMin) continue;
        for (int i = a; i < b; ++i)
            if (row[i] >= kAltMin)
                alts->push_back(RecAlt{t, row[i], i == 0 ? "" : i <= nchars ? set.chars[static_cast<size_t>(i - 1)] : " "});
    }
    std::sort(alts->begin() + static_cast<std::ptrdiff_t>(start), alts->end(),
              [](const RecAlt& x, const RecAlt& y) { return x.p > y.p; });
    if (alts->size() > start + 6) alts->resize(start + 6);
}

bool RecModel::decode(const ncnn::Mat& feat, RecOutcome* outcome,
                      std::string* err) const {
    int T = 0, C = 0;
    const ncnn::Mat* plane = nullptr;
    ncnn::Mat flat;
    if (feat.dims == 2) {
        flat = feat;
        plane = &flat;
        T = flat.h;
        C = flat.w;
    } else if (feat.dims == 3 && feat.c == 1) {
        flat = feat.channel(0);
        plane = &flat;
        T = flat.h;
        C = flat.w;
    } else if (feat.dims == 4 && feat.c == 1 && feat.d == 1) {
        flat = feat.channel(0).channel(0);
        plane = &flat;
        T = flat.h;
        C = flat.w;
    } else {
        if (err) *err = "unexpected recogniser output shape";
        return false;
    }
    if (T <= 0 || C <= 0) {
        if (err) *err = "empty recogniser output";
        return false;
    }
    if (set.num_classes > 0 && C != set.num_classes) {
        if (err)
            *err = "recogniser output has " + std::to_string(C) + " classes, cfg says " +
                   std::to_string(set.num_classes);
        return false;
    }

    const int nchars = static_cast<int>(set.chars.size());
    const int space_cls = set.use_space && C == nchars + 2 ? nchars + 1 : -1;
    double conf_sum = 0.0;
    int conf_count = 0;
    float min_p = 1.f;
    float min_margin = 1.f;
    int prev = -1;
    outcome->num_frames = T;
    outcome->path.clear();
    outcome->path.reserve(static_cast<size_t>(T));
    outcome->alts.clear();
    outcome->chars.clear();
    int cur_span = -1;
    float cur_peak_p = -1.f;
    for (int t = 0; t < T; ++t) {
        const float* row = plane->row(t);
        int best = 0;
        float best_p = 0.f, second_p = 0.f;
        top_two(row, C, &best, &best_p, &second_p);
        const float space_p = space_cls >= 0 ? row[space_cls] : 0.f;
        outcome->path.push_back(RecFrame{best, best_p, space_p});
        if (best_p < kSureFrame) add_alternatives(set, row, C, t, &outcome->alts);
        if (best != prev) {
            cur_span = -1;
            cur_peak_p = -1.f;
            if (best != 0) {
                std::string ch;
                if (best <= nchars) {
                    ch = set.chars[static_cast<size_t>(best - 1)];
                } else if (set.use_space && best == nchars + 1) {
                    ch = " ";
                }
                conf_sum += static_cast<double>(best_p);
                ++conf_count;
                if (best_p < min_p) min_p = best_p;
                const float margin = best_p - second_p;
                if (margin < min_margin) min_margin = margin;
                if (!ch.empty()) {
                    CtcCharSpan span;
                    span.text = std::move(ch);
                    span.first_frame = t;
                    span.last_frame = t;
                    span.prob = best_p;
                    span.peak_frame = t;
                    span.prob2 = second_p;
                    span.peak_prob = best_p;
                    cur_peak_p = best_p;
                    outcome->chars.push_back(span);
                    cur_span = static_cast<int>(outcome->chars.size()) - 1;
                }
            }
        } else if (best != 0 && cur_span >= 0) {
            outcome->chars[static_cast<size_t>(cur_span)].last_frame = t;
            if (best_p > cur_peak_p) {
                cur_peak_p = best_p;
                outcome->chars[static_cast<size_t>(cur_span)].peak_frame = t;
                outcome->chars[static_cast<size_t>(cur_span)].prob2 = second_p;
                outcome->chars[static_cast<size_t>(cur_span)].peak_prob = best_p;
            }
        }
        prev = best;
    }
    spell_text(set.rtl, set.strip_ar_marks, outcome);
    outcome->confidence =
        conf_count > 0 ? static_cast<float>(conf_sum / conf_count) : 0.f;
    outcome->min_prob = conf_count > 0 ? min_p : 0.f;
    outcome->min_margin = conf_count > 0 ? min_margin : 0.f;
    // Peak-frame variants: min over the emitted character spans of the
    // highest top-1 probability and of top-1 minus top-2 on that frame.
    float peak_min_p = 1.f;
    float peak_min_margin = 1.f;
    for (const CtcCharSpan& cs : outcome->chars) {
        if (cs.peak_prob < peak_min_p) peak_min_p = cs.peak_prob;
        const float m = cs.peak_prob - cs.prob2;
        if (m < peak_min_margin) peak_min_margin = m;
    }
    outcome->peak_min_prob = outcome->chars.empty() ? 0.f : peak_min_p;
    outcome->peak_min_margin = outcome->chars.empty() ? 0.f : peak_min_margin;
    return true;
}

bool RecModel::recognize(const cv::Mat& crop, bool tight, RecOutcome* outcome,
                         std::string* err, tesseract::TessBaseAPI* api,
                         ncnn::UnlockedPoolAllocator* blob_alloc,
                         ncnn::UnlockedPoolAllocator* ws_alloc) const {
#if QUESEL_OCR_TESS
    if (tess) return tess_recognize(crop, tess_opt, api, outcome, err);
#else
    (void)api;
#endif
    ncnn::Mat in;
    int resized_w = 0, pad_w = 0;
    if (!preprocess(crop, tight, &in, &resized_w, &pad_w)) return false;
    outcome->resized_width = resized_w;
    outcome->padded_width = pad_w;
    // This ncnn version's extractor is single-use: reusing one after clear()
    // loses the input blob table, so every job gets a fresh extractor.  The
    // OS threads themselves are persistent (the pool keeps them alive).
    ncnn::Extractor ex = net.create_extractor();
    if (blob_alloc) ex.set_blob_allocator(blob_alloc);
    if (ws_alloc) ex.set_workspace_allocator(ws_alloc);
    if (ex.input(set.input_blob.c_str(), in) != 0) {
        if (err) *err = "recogniser input blob '" + set.input_blob + "' not found";
        return false;
    }
    ncnn::Mat feat;
    if (ex.extract(set.output_blob.c_str(), feat) != 0) {
        if (err) *err = "recogniser output blob '" + set.output_blob + "' not found";
        return false;
    }
    return decode(feat, outcome, err);
}

RecPool::RecPool() : impl_(new Impl) {}

RecPool::~RecPool() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->m);
        impl_->stop = true;
    }
    impl_->job_cv.notify_all();
    for (std::thread& t : impl_->threads) {
        if (t.joinable()) t.join();
    }
}

const RecSettings& RecPool::settings() const { return impl_->model.set; }

bool RecPool::init(const std::string& dir, int workers, bool fp16, bool vulkan,
                   std::string* err, bool pin, int threads_per_worker,
                   int omp_blocktime, size_t pool_cap_bytes) {
    if (!impl_->model.load(dir, fp16, vulkan, threads_per_worker, omp_blocktime, err))
        return false;
    impl_->pool_cap_bytes = pool_cap_bytes;

    const int n = std::max(1, workers);
    impl_->threads.reserve(n);
    std::vector<CpuInfo> cpus;
    long top = 0;
    if (pin) {
        cpus = cpus_by_capacity();
        top = cpus.empty() ? 0 : cpus.front().capacity;
        // Tiers only matter when capacities differ (big.LITTLE); fast = >= 80% of the top.
        impl_->tiered = !cpus.empty() && cpus.back().capacity * 10 < top * 8;
    }
    for (int i = 0; i < n; ++i) {
        int cpu = -1;
        bool fast = true;
        if (pin && !cpus.empty()) {
            const CpuInfo& c = cpus[static_cast<size_t>(i) % cpus.size()];
            cpu = c.id;
            fast = !impl_->tiered || c.capacity * 10 >= top * 8;
        }
        impl_->threads.emplace_back([this, cpu, fast] { impl_->worker_main(cpu, fast); });
    }
#if QUESEL_OCR_TESS
    if (impl_->model.tess) {
        // Worker threads create and initialise their TessBaseAPI before taking
        // jobs; surface an init failure here instead of on the first line.
        std::unique_lock<std::mutex> lk(impl_->m);
        impl_->ready_cv.wait(lk, [&] { return impl_->ready_workers >= n; });
        if (impl_->init_failed) {
            if (err) *err = impl_->first_error;
            return false;
        }
    }
#endif
    return true;
}

bool RecPool::run(const std::vector<cv::Mat>& crops, std::vector<RecOutcome>* outcomes,
                  std::string* err) {
    const size_t n = crops.size();
    outcomes->assign(n, RecOutcome{});
    if (n == 0) return true;
    {
        std::lock_guard<std::mutex> lk(impl_->m);
        impl_->jobs = crops;
        impl_->results.assign(n, RecOutcome{});
        impl_->n_jobs = n;
        impl_->completed = 0;
        impl_->next_job = 0;
        impl_->back_job = n;
        impl_->first_error.clear();
    }
    impl_->job_cv.notify_all();
    {
        std::unique_lock<std::mutex> lk(impl_->m);
        impl_->done_cv.wait(lk, [&] { return impl_->completed == impl_->n_jobs; });
        outcomes->swap(impl_->results);
        if (!impl_->first_error.empty()) {
            if (err) *err = impl_->first_error;
            return false;
        }
    }
    return true;
}

void RecPool::Impl::worker_main(int cpu, bool fast) {
    PerfThreadScope perf_scope;  // joins the Options::perf_hint session
    pin_current_thread(cpu);
    // One pool allocator per worker thread: avoids the mutex-locked shared
    // PoolAllocator on the Net and keeps recycled buffers cache-local.
    std::unique_ptr<ncnn::UnlockedPoolAllocator> blob_alloc;
    std::unique_ptr<ncnn::UnlockedPoolAllocator> ws_alloc;
    if (model.net.opt.num_threads > 1) {
        blob_alloc = std::make_unique<LockedUnlockedPoolAllocator>(pool_cap_bytes);
        ws_alloc = std::make_unique<LockedUnlockedPoolAllocator>(pool_cap_bytes);
    } else {
        blob_alloc = std::make_unique<BoundedPoolAllocator>(pool_cap_bytes);
        ws_alloc = std::make_unique<BoundedPoolAllocator>(pool_cap_bytes);
    }
#if QUESEL_OCR_TESS
    std::unique_ptr<tesseract::TessBaseAPI> tess_api;
    bool tess_ok = true;
    std::string tess_err;
    if (model.tess) {
        tess_api = std::make_unique<tesseract::TessBaseAPI>();
        int rc = 0;
        {
            // Tesseract's first Init touches process-global caches; keep the
            // per-worker initialisations serial.
            std::lock_guard<std::mutex> g(g_tess_init_mutex);
            rc = tess_api->Init(model.tess_dir.c_str(), model.tess_lang.c_str(),
                                tesseract::OEM_LSTM_ONLY);
        }
        if (rc != 0) {
            tess_ok = false;
            tess_err = "cannot init Tesseract language '" + model.tess_lang + "' from " +
                       model.tess_dir;
        } else {
            tess_api->SetPageSegMode(static_cast<tesseract::PageSegMode>(model.tess_opt.psm));
            tess_api->SetVariable("user_defined_dpi", "300");
        }
    }
    {
        std::lock_guard<std::mutex> lk(m);
        ++ready_workers;
        if (!tess_ok && first_error.empty()) {
            first_error = tess_err;
            init_failed = true;
        }
        ready_cv.notify_all();
    }
    if (!tess_ok) return;
#endif
    for (;;) {
        size_t idx = 0;
        {
            std::unique_lock<std::mutex> lk(m);
            if (fast) {
                ++idle_fast;
                job_cv.wait(lk, [&] { return stop || next_job < back_job; });
                --idle_fast;
                if (stop) return;
                idx = next_job++;
                // A busy fast worker may let a waiting slow worker take a job now.
                if (tiered && next_job < back_job) job_cv.notify_all();
            } else {
                // A slow worker takes a job only when there are more jobs left than idle
                // fast workers, and then the narrowest one (jobs are sorted widest first).
                job_cv.wait(lk, [&] {
                    return stop || (next_job < back_job &&
                                    static_cast<int>(back_job - next_job) > idle_fast);
                });
                if (stop) return;
                idx = --back_job;
            }
        }
        RecOutcome outcome;
        std::string err;
        tesseract::TessBaseAPI* tess_api_ptr = nullptr;
#if QUESEL_OCR_TESS
        tess_api_ptr = tess_api.get();
#endif
        const auto t0 = Clock::now();
        const bool ok = model.recognize(jobs[idx], false, &outcome, &err, tess_api_ptr,
                                        blob_alloc.get(), ws_alloc.get());
        outcome.ms = elapsed_ms(t0, Clock::now());
        outcome.ok = ok;
        {
            std::lock_guard<std::mutex> lk(m);
            results[idx] = std::move(outcome);
            if (!ok && first_error.empty()) first_error = err;
            ++completed;
            if (completed == n_jobs) done_cv.notify_all();
        }
    }
}

// ---- Shared recognition scheduler --------------------------------------

struct RecScheduler::Impl {
    struct Job {
        uint64_t id = 0;
        int width = 0;
        int cost = 1;
        bool is_reader = false;
        std::shared_ptr<RecModel> model;
        cv::Mat crop;
        bool tight = false;
        RecScheduler::JobDone done;
        RecScheduler::TaskFn fn;
        RecScheduler::TaskDone tdone;
    };

    struct WorkerLocal {
        int id = 0;
        int cpu = -1;
        bool fast = true;
        // Single-threaded nets use unlocked allocators; multi-threaded nets
        // (cascade worker with num_threads > 1) allocate from OpenMP threads
        // and need the locked variant.
        std::unique_ptr<ncnn::UnlockedPoolAllocator> blob;
        std::unique_ptr<ncnn::UnlockedPoolAllocator> ws;
        std::unique_ptr<ncnn::UnlockedPoolAllocator> blob_mt;
        std::unique_ptr<ncnn::UnlockedPoolAllocator> ws_mt;
#if QUESEL_OCR_TESS
        std::map<const RecModel*, std::unique_ptr<tesseract::TessBaseAPI>> tess_apis;
#endif
    };

    int workers = 1;
    bool fp16 = false;
    std::string fp32_models;
    bool vulkan = false;
    int omp_blocktime = -1;
    size_t pool_cap_bytes = 0;
    bool locked_allocators = false;

    mutable std::mutex readers_m;
    std::map<std::string, std::shared_ptr<RecModel>> readers;
    std::map<std::string, uint64_t> last_use;  // reader -> use_clock of its last job
    uint64_t use_clock = 0;
    std::string base;
    double load_ms_acc = 0.0;

    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<WorkerLocal>> locals;

    std::mutex m;
    std::condition_variable job_cv;
    std::condition_variable idle_cv;
    std::map<int, std::deque<std::shared_ptr<Job>>, std::greater<int>> ready;
    size_t ready_count = 0;
    int running_cost = 0;
    size_t active = 0;
    int idle_fast = 0;
    bool tiered = false;
    bool stop = false;
    uint64_t next_id = 0;
    std::function<bool()> cancelled;
    std::atomic<bool> tight{false};  // set_tight
    // QUESEL_OCR_DEBUG_IDLE: worker time without work since the last wait_idle(), jobs waiting or not.
    double idle_ms = 0.0, span_ms = 0.0;
    Clock::time_point idle_t = Clock::now();
    const bool count_idle = std::getenv("QUESEL_OCR_DEBUG_IDLE") != nullptr;
    void count_idle_locked() {
        if (!count_idle) return;
        const auto now = Clock::now();
        if (active > 0) {
            span_ms += elapsed_ms(idle_t, now);
            idle_ms += elapsed_ms(idle_t, now) * (workers - running_cost);
        }
        idle_t = now;
    }

    int cost_of(const Job& j) const {
        return std::min(std::max(1, j.cost), workers);
    }

    std::shared_ptr<RecModel> get_reader(const std::string& dir, int threads_per_worker,
                                         std::string* err) {
        std::lock_guard<std::mutex> lk(readers_m);
        last_use[dir] = ++use_clock;
        auto it = readers.find(dir);
        if (it != readers.end()) return it->second;
        auto model = std::make_shared<RecModel>();
        model->dir = dir;
        const auto t0 = Clock::now();
        if (!model->load(dir, fp16 && !model_in_list(fp32_models, dir), vulkan,
                         threads_per_worker, omp_blocktime, err))
            return nullptr;
        load_ms_acc += elapsed_ms(t0, Clock::now());
        readers.emplace(dir, model);
        return model;
    }

    void submit(std::shared_ptr<Job> job) {
        {
            std::lock_guard<std::mutex> lk(m);
            count_idle_locked();
            job->id = ++next_id;
            ready[job->width].push_back(job);
            ++ready_count;
            ++active;
        }
        job_cv.notify_all();
    }

    bool can_pop_locked(bool fast) const {
        if (ready_count == 0) return false;
        const int avail = workers - running_cost;
        if (!fast) {
            if (ready_count <= static_cast<size_t>(idle_fast)) return false;
            for (auto it = ready.rbegin(); it != ready.rend(); ++it) {
                const auto& dq = it->second;
                for (auto jit = dq.rbegin(); jit != dq.rend(); ++jit) {
                    if (cost_of(**jit) <= avail) return true;
                }
            }
            return false;
        }
        for (auto it = ready.begin(); it != ready.end(); ++it) {
            const auto& dq = it->second;
            for (auto jit = dq.begin(); jit != dq.end(); ++jit) {
                if (cost_of(**jit) <= avail) return true;
            }
        }
        return false;
    }

    std::shared_ptr<Job> pop_locked(bool fast) {
        const int avail = workers - running_cost;
        if (fast) {
            for (auto it = ready.begin(); it != ready.end(); ++it) {
                auto& dq = it->second;
                for (auto jit = dq.begin(); jit != dq.end(); ++jit) {
                    if (cost_of(**jit) <= avail) {
                        auto job = *jit;
                        dq.erase(jit);
                        if (dq.empty()) ready.erase(it);
                        --ready_count;
                        running_cost += cost_of(*job);
                        return job;
                    }
                }
            }
        } else {
            for (auto it = ready.end(); it != ready.begin();) {
                --it;
                auto& dq = it->second;
                for (auto jit = dq.rbegin(); jit != dq.rend(); ++jit) {
                    if (cost_of(**jit) <= avail) {
                        auto job = *jit;
                        dq.erase(std::next(jit).base());
                        if (dq.empty()) ready.erase(it);
                        --ready_count;
                        running_cost += cost_of(*job);
                        return job;
                    }
                }
            }
        }
        return nullptr;
    }

#if QUESEL_OCR_TESS
    tesseract::TessBaseAPI* tess_api(WorkerLocal& wl, const RecModel& model,
                                     std::string* err) {
        auto it = wl.tess_apis.find(&model);
        if (it != wl.tess_apis.end()) return it->second.get();
        auto api = std::make_unique<tesseract::TessBaseAPI>();
        int rc = 0;
        {
            std::lock_guard<std::mutex> g(g_tess_init_mutex);
            rc = api->Init(model.tess_dir.c_str(), model.tess_lang.c_str(),
                           tesseract::OEM_LSTM_ONLY);
        }
        if (rc != 0) {
            if (err)
                *err = "cannot init Tesseract language '" + model.tess_lang + "' from " +
                       model.tess_dir;
            return nullptr;
        }
        api->SetPageSegMode(static_cast<tesseract::PageSegMode>(model.tess_opt.psm));
        api->SetVariable("user_defined_dpi", "300");
        tesseract::TessBaseAPI* p = api.get();
        wl.tess_apis.emplace(&model, std::move(api));
        return p;
    }
#endif

    void run_job(WorkerLocal& wl, const std::shared_ptr<Job>& job) {
        if (cancelled && cancelled()) {
            if (job->is_reader) {
                if (job->done) job->done(RecOutcome(), "cancelled", false);
            } else if (job->tdone) {
                job->tdone("cancelled", false);
            }
        } else if (job->is_reader) {
            RecOutcome outcome;
            std::string err;
            bool ok = true;
            tesseract::TessBaseAPI* api = nullptr;
#if QUESEL_OCR_TESS
            if (job->model->tess) {
                api = tess_api(wl, *job->model, &err);
                if (!api) ok = false;
            }
#endif
            if (ok) {
                const auto t0 = Clock::now();
                ncnn::UnlockedPoolAllocator* ba = wl.blob.get();
                ncnn::UnlockedPoolAllocator* wa = wl.ws.get();
                if (wl.blob_mt && job->model->net.opt.num_threads > 1) {
                    ba = wl.blob_mt.get();
                    wa = wl.ws_mt.get();
                }
                ok = job->model->recognize(job->crop, job->tight, &outcome, &err, api, ba, wa);
                outcome.ms = elapsed_ms(t0, Clock::now());
                outcome.ok = ok;
                static const bool cost = std::getenv("QUESEL_OCR_DEBUG_COST") != nullptr;
                if (cost) std::fprintf(stderr, "cost %s %dx%d %.1f\n", job->model->dir.c_str(), job->crop.cols, job->crop.rows, outcome.ms);
            }
            if (job->done) job->done(outcome, err, ok);
        } else {
            std::string err;
            bool ok = true;
            if (job->fn) ok = job->fn(*wl.blob, *wl.ws, &err);
            if (job->tdone) job->tdone(err, ok);
        }
        const int cost = cost_of(*job);
        {
            std::lock_guard<std::mutex> lk(m);
            count_idle_locked();
            running_cost -= cost;
            if (active > 0) --active;
            if (active == 0) idle_cv.notify_all();
        }
        job_cv.notify_all();
    }

    void worker_main(int id) {
        WorkerLocal& wl = *locals[static_cast<size_t>(id)];
        PerfThreadScope perf_scope;  // joins the Options::perf_hint session
        pin_current_thread(wl.cpu);
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lk(m);
                if (stop) return;
                if (wl.fast) {
                    ++idle_fast;
                    job_cv.wait(lk, [&] { return stop || can_pop_locked(true); });
                    --idle_fast;
                } else {
                    job_cv.wait(lk, [&] { return stop || can_pop_locked(false); });
                }
                if (stop) return;
                count_idle_locked();
                job = pop_locked(wl.fast);
                if (!job) continue;
                if (wl.fast && tiered && ready_count > 0) job_cv.notify_all();
            }
            run_job(wl, job);
        }
    }
};

RecScheduler::RecScheduler() : impl_(new Impl) {}

RecScheduler::~RecScheduler() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->m);
        impl_->stop = true;
    }
    impl_->job_cv.notify_all();
    for (std::thread& t : impl_->threads) {
        if (t.joinable()) t.join();
    }
}

void RecScheduler::set_fp32_models(const std::string& list) { impl_->fp32_models = list; }

bool RecScheduler::init(const std::string& base_dir, int workers, bool fp16, bool vulkan,
                        bool pin, int omp_blocktime, bool multi_thread_readers,
                        size_t pool_cap_bytes, std::string* err) {
    impl_->workers = std::max(1, workers);
    impl_->fp16 = fp16;
    impl_->vulkan = vulkan;
    impl_->omp_blocktime = omp_blocktime;
    impl_->pool_cap_bytes = pool_cap_bytes;
    impl_->locked_allocators = multi_thread_readers;
    impl_->base = base_dir;
    std::string e;
    if (!impl_->get_reader(base_dir, 1, &e)) {
        if (err) *err = e;
        return false;
    }

    std::vector<CpuInfo> cpus;
    long top = 0;
    if (pin) {
        cpus = cpus_by_capacity();
        top = cpus.empty() ? 0 : cpus.front().capacity;
        impl_->tiered = !cpus.empty() && cpus.back().capacity * 10 < top * 8;
    }
    impl_->locals.reserve(static_cast<size_t>(impl_->workers));
    for (int i = 0; i < impl_->workers; ++i) {
        auto wl = std::make_unique<Impl::WorkerLocal>();
        wl->id = i;
        if (pin && !cpus.empty()) {
            const CpuInfo& c = cpus[static_cast<size_t>(i) % cpus.size()];
            wl->cpu = c.id;
            wl->fast = !impl_->tiered || c.capacity * 10 >= top * 8;
        }
        wl->blob = std::make_unique<BoundedPoolAllocator>(impl_->pool_cap_bytes);
        wl->ws = std::make_unique<BoundedPoolAllocator>(impl_->pool_cap_bytes);
        if (impl_->locked_allocators) {
            wl->blob_mt = std::make_unique<LockedUnlockedPoolAllocator>(impl_->pool_cap_bytes);
            wl->ws_mt = std::make_unique<LockedUnlockedPoolAllocator>(impl_->pool_cap_bytes);
        }
        impl_->locals.push_back(std::move(wl));
    }
    impl_->threads.reserve(static_cast<size_t>(impl_->workers));
    for (int i = 0; i < impl_->workers; ++i)
        impl_->threads.emplace_back(&Impl::worker_main, impl_.get(), i);
    return true;
}

bool RecScheduler::ensure_reader(const std::string& dir, int threads_per_worker,
                                 std::string* err) {
    return impl_->get_reader(dir, threads_per_worker, err) != nullptr;
}

bool RecScheduler::submit_reader(const std::string& dir, int threads_per_worker,
                                 const cv::Mat& crop, JobDone done, std::string* err) {
    static const bool trace = std::getenv("QUESEL_OCR_DEBUG_READERS") != nullptr;
    if (trace) std::fprintf(stderr, "reader %s\n", dir.c_str());
    auto model = impl_->get_reader(dir, threads_per_worker, err);
    if (!model) return false;
    auto job = std::make_shared<Impl::Job>();
    job->is_reader = true;
    job->model = std::move(model);
    job->crop = crop;
    job->tight = impl_->tight;
    job->width = crop.cols;
    job->cost = job->model->threads_per_worker;
    job->done = std::move(done);
    impl_->submit(std::move(job));
    return true;
}

bool RecScheduler::submit_task(int width, TaskFn fn, TaskDone done) {
    // Classifier tasks are short and gate page decisions/chains; run them
    // before the long reader jobs instead of leaving them behind the widest
    // crop.  width is kept for API symmetry/debug ordering within the bucket.
    (void)width;
    auto job = std::make_shared<Impl::Job>();
    job->is_reader = false;
    job->width = std::numeric_limits<int>::max();
    job->cost = 1;
    job->fn = std::move(fn);
    job->tdone = std::move(done);
    impl_->submit(std::move(job));
    return true;
}

void RecScheduler::set_cancel(std::function<bool()> cancelled) {
    wait_idle();
    std::lock_guard<std::mutex> lk(impl_->m);
    impl_->cancelled = std::move(cancelled);
}

void RecScheduler::set_tight(bool on) { impl_->tight = on; }

void RecScheduler::wait_idle(const char* what) {
    std::unique_lock<std::mutex> lk(impl_->m);
    impl_->idle_cv.wait(lk, [&] { return impl_->active == 0; });
    static const bool dbg = std::getenv("QUESEL_OCR_DEBUG_IDLE") != nullptr;
    if (dbg && impl_->span_ms > 0.0)
        std::fprintf(stderr, "idle span=%.1f idle=%.1f workers=%d %s\n", impl_->span_ms, impl_->idle_ms, impl_->workers, what);
    impl_->span_ms = impl_->idle_ms = 0.0;
}

void RecScheduler::trim() {
    std::unique_lock<std::mutex> lk(impl_->m);
    impl_->idle_cv.wait(lk, [&] { return impl_->active == 0; });
    // Workers only touch their allocators while running a job, and none can
    // start one while this lock is held.
    for (auto& wl : impl_->locals) {
        if (!wl) continue;
        release_pool(wl->blob.get());
        release_pool(wl->ws.get());
        release_pool(wl->blob_mt.get());
        release_pool(wl->ws_mt.get());
    }
}

std::vector<std::string> RecScheduler::drop_readers(size_t keep) {
    std::vector<std::string> dropped;
    std::unique_lock<std::mutex> lk(impl_->m);
    impl_->idle_cv.wait(lk, [&] { return impl_->active == 0; });
    std::lock_guard<std::mutex> rk(impl_->readers_m);
    while (impl_->readers.size() > keep + 1) {
        auto old = impl_->readers.end();
        for (auto it = impl_->readers.begin(); it != impl_->readers.end(); ++it)
            if (it->first != impl_->base &&
                (old == impl_->readers.end() || impl_->last_use[it->first] < impl_->last_use[old->first]))
                old = it;
        if (old == impl_->readers.end()) break;
#if QUESEL_OCR_TESS
        // No job runs while `m` is held, so the workers' Tesseract instances are free.
        for (auto& wl : impl_->locals)
            if (wl) wl->tess_apis.erase(old->second.get());
#endif
        dropped.push_back(old->first);
        impl_->readers.erase(old);
    }
    return dropped;
}

double RecScheduler::load_ms() const {
    std::lock_guard<std::mutex> lk(impl_->readers_m);
    return impl_->load_ms_acc;
}

}  // namespace quesel_ocr
