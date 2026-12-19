// mnnbench: time one MNN detector graph (probability map output) on CPU / OpenCL / Vulkan
// and dump the probability map of one image for parity checks.
//
// Usage:
//   mnnbench --model det.mnn --backend cpu|opencl|vulkan --shape 1x3xHxW
//            [--precision low|normal|high] [--threads 4] [--cores 0,1,2,3]
//            [--cache-dir DIR] [--image PATH --out PROB.raw]
//            [--runs 20] [--warmup 3] [--fallback-cpu]
//
// Pre-processing matches tools/ref/ppocr_ref.py (cv2.imread BGR, INTER_LINEAR resize to
// HxW, /255, ImageNet mean/std in BGR channel order, ToCHW), with the resize target fixed
// by --shape.  Output raw file is float32 W*H (1x1xHxW probability map).
#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>
#include <MNN/Tensor.hpp>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/imgcodecs.hpp>)
#include <opencv2/imgcodecs.hpp>
#else
#include <opencv2/highgui/highgui.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <unistd.h>
#include <set>
#include <string>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static bool parse_shape(const char* s, int& w, int& h) {
    int n = 0, c = 0, hh = 0, ww = 0;
    if (sscanf(s, "%dx%dx%dx%d", &n, &c, &hh, &ww) != 4) return false;
    if (n != 1 || c != 3 || hh <= 0 || ww <= 0) return false;
    h = hh;
    w = ww;
    return true;
}

static bool read_int_file(const std::string& path, long long* out) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return false;
    long long v = 0;
    bool ok = fscanf(f, "%lld", &v) == 1;
    fclose(f);
    if (ok) *out = v;
    return ok;
}

// Big cores: highest cpufreq tier among the CPUs this process is allowed to run on.
static std::vector<int> detect_big_cores() {
    std::vector<int> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (CPU_ISSET(c, &set)) allowed.push_back(c);
        }
    }
    if (allowed.empty()) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (long i = 0; i < n && i < 64; i++) allowed.push_back((int)i);
    }
    std::vector<std::pair<int, long long>> freq;
    long long maxf = 0;
    for (int c : allowed) {
        long long f = 0;
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/";
        if (!read_int_file(base + "cpuinfo_max_freq", &f) &&
            !read_int_file(base + "scaling_max_freq", &f)) {
            continue;
        }
        if (f > 0) {
            freq.push_back({c, f});
            if (f > maxf) maxf = f;
        }
    }
    std::vector<int> big;
    if (maxf > 0) {
        for (auto& p : freq) {
            // SD845: 2.80 GHz vs 1.77 GHz (ratio 0.63); a 0.75 threshold keeps
            // prime+big clusters and drops little cores on most SoCs.
            if (p.second * 100 >= maxf * 75) big.push_back(p.first);
        }
    }
    if (big.empty()) big = allowed;
    return big;
}

static std::vector<int> parse_cores(const char* s) {
    std::vector<int> v;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        long c = strtol(p, &end, 10);
        if (end == p) break;
        v.push_back((int)c);
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return v;
}

// Load image and build NCHW float32 input exactly like ppocr_ref.py (resize forced to WxH).
static bool make_image_input(const char* path, int w, int h, std::vector<float>& chw) {
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
        fprintf(stderr, "mnnbench: cannot read image %s\n", path);
        return false;
    }
    cv::Mat r;
    cv::resize(img, r, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    chw.assign((size_t)3 * w * h, 0.f);
    for (int y = 0; y < h; y++) {
        const cv::Vec3b* row = r.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < 3; c++) {
                float v = row[x][c] / 255.0f;
                chw[(size_t)c * h * w + (size_t)y * w + x] = (v - mean[c]) / stdv[c];
            }
        }
    }
    return true;
}

static void make_synthetic_input(int w, int h, std::vector<float>& chw) {
    chw.assign((size_t)3 * w * h, 0.f);
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float v = 0.5f * std::sin(0.01f * x + 0.013f * y + 0.7f * c) +
                          0.25f * ((x / 7 + y / 11) % 3 == 0 ? 1.f : -1.f);
                chw[(size_t)c * h * w + (size_t)y * w + x] = v;
            }
        }
    }
}

static const char* precision_name(MNN::BackendConfig::PrecisionMode p) {
    switch (p) {
        case MNN::BackendConfig::Precision_High: return "high";
        case MNN::BackendConfig::Precision_Low: return "low";
        case MNN::BackendConfig::Precision_Low_BF16: return "low_bf16";
        case MNN::BackendConfig::Precision_Normal:
        default: return "normal";
    }
}

int main(int argc, char** argv) {
    std::string model, backend = "cpu", shape_str = "1x3x544x960";
    std::string precision = "low", image_path, out_path, cache_dir, cores_arg;
    int threads = 4, runs = 20, warmup = 3;
    bool allow_fallback = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "mnnbench: missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--backend") backend = next();
        else if (a == "--shape") shape_str = next();
        else if (a == "--precision") precision = next();
        else if (a == "--threads") threads = atoi(next());
        else if (a == "--cores") cores_arg = next();
        else if (a == "--cache-dir") cache_dir = next();
        else if (a == "--image") image_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--runs") runs = atoi(next());
        else if (a == "--warmup") warmup = atoi(next());
        else if (a == "--fallback-cpu") allow_fallback = true;
        else if (a == "-h" || a == "--help") {
            printf("usage: mnnbench --model FILE --backend cpu|opencl|vulkan --shape 1x3xHxW "
                   "[--precision low|normal|high] [--threads N] [--cores a,b,..] [--cache-dir DIR] "
                   "[--image PATH] [--out RAW] [--runs N] [--warmup N] [--fallback-cpu]\n");
            return 0;
        } else {
            fprintf(stderr, "mnnbench: unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty()) { fprintf(stderr, "mnnbench: --model required\n"); return 2; }
    int W = 0, H = 0;
    if (!parse_shape(shape_str.c_str(), W, H)) {
        fprintf(stderr, "mnnbench: bad --shape %s (want 1x3xHxW)\n", shape_str.c_str());
        return 2;
    }
    MNNForwardType fwd = MNN_FORWARD_CPU;
    if (backend == "cpu") fwd = MNN_FORWARD_CPU;
    else if (backend == "opencl") fwd = MNN_FORWARD_OPENCL;
    else if (backend == "vulkan") fwd = MNN_FORWARD_VULKAN;
    else { fprintf(stderr, "mnnbench: bad backend %s\n", backend.c_str()); return 2; }

    MNN::BackendConfig::PrecisionMode prec = MNN::BackendConfig::Precision_Low;
    if (precision == "high") prec = MNN::BackendConfig::Precision_High;
    else if (precision == "normal") prec = MNN::BackendConfig::Precision_Normal;
    else if (precision == "low") prec = MNN::BackendConfig::Precision_Low;
    else { fprintf(stderr, "mnnbench: bad precision %s\n", precision.c_str()); return 2; }

    std::vector<float> image_chw;
    if (!image_path.empty()) {
        if (!make_image_input(image_path.c_str(), W, H, image_chw)) return 1;
    }
    std::vector<float> input_chw = image_chw;
    if (input_chw.empty()) make_synthetic_input(W, H, input_chw);

    std::vector<int> cores;
    if (!cores_arg.empty()) cores = parse_cores(cores_arg.c_str());
    else if (fwd == MNN_FORWARD_CPU) cores = detect_big_cores();

    printf("mnnbench model=%s backend=%s precision=%s shape=1x3x%dx%d threads=%d image=%s\n",
           model.c_str(), backend.c_str(), precision_name(prec), H, W, threads,
           image_path.empty() ? "-" : image_path.c_str());
    printf("cores=");
    for (size_t i = 0; i < cores.size(); i++) printf("%s%d", i ? "," : "", cores[i]);
    printf("\n");
    fflush(stdout);

    auto t_init0 = std::chrono::steady_clock::now();
    std::unique_ptr<MNN::Interpreter, void (*)(MNN::Interpreter*)> net(
        MNN::Interpreter::createFromFile(model.c_str()), MNN::Interpreter::destroy);
    if (!net) { fprintf(stderr, "mnnbench: cannot load %s\n", model.c_str()); return 1; }
    net->setSessionMode(MNN::Interpreter::Session_Resize_Defer);
    std::string cache_file;
    if (!cache_dir.empty() && fwd != MNN_FORWARD_CPU) {
        std::string base = model;
        auto slash = base.find_last_of('/');
        if (slash != std::string::npos) base = base.substr(slash + 1);
        cache_file = cache_dir + "/" + backend + "_" + base + "_" + std::to_string(W) + "x" +
                     std::to_string(H) + ".cache";
        net->setCacheFile(cache_file.c_str());
    }
    if (fwd == MNN_FORWARD_CPU && !cores.empty()) {
        net->setSessionHint(MNN::Interpreter::HintMode::CPU_CORE_IDS, cores.data(), cores.size());
    }
    MNN::ScheduleConfig config;
    config.type = fwd;
    if (fwd == MNN_FORWARD_CPU) config.numThread = threads;
    else config.mode = MNN_GPU_TUNING_WIDE;
    config.backupType = allow_fallback ? MNN_FORWARD_CPU : fwd;
    MNN::BackendConfig backendConfig;
    backendConfig.precision = prec;
    backendConfig.memory = MNN::BackendConfig::Memory_Normal;
    backendConfig.power = MNN::BackendConfig::Power_Normal;
    config.backendConfig = &backendConfig;
    MNN::Session* session = net->createSession(config);
    if (!session) { fprintf(stderr, "mnnbench: createSession failed\n"); return 1; }
    MNN::Tensor* input_tensor = nullptr;
    std::string in_name;
    auto in_map = net->getSessionInputAll(session);
    if (!in_map.empty()) {
        input_tensor = in_map.begin()->second;
        in_name = in_map.begin()->first;
    }
    if (!input_tensor) { fprintf(stderr, "mnnbench: no input tensor\n"); return 1; }
    auto in_dim_type = input_tensor->getDimensionType();
    std::vector<int> in_shape;
    if (in_dim_type == MNN::Tensor::TENSORFLOW) in_shape = {1, H, W, 3};
    else in_shape = {1, 3, H, W};
    net->resizeTensor(input_tensor, in_shape);
    net->resizeSession(session);
    if (!cache_file.empty()) net->updateCacheFile(session);
    int resize_status = 0;
    net->getSessionInfo(session, MNN::Interpreter::RESIZE_STATUS, &resize_status);
    if (resize_status != 0) { fprintf(stderr, "mnnbench: resizeSession failed (%d)\n", resize_status); return 1; }

    auto out_map = net->getSessionOutputAll(session);
    if (out_map.empty()) { fprintf(stderr, "mnnbench: no output tensor\n"); return 1; }
    MNN::Tensor* output_tensor = nullptr;
    std::string out_name;
    auto it_named = out_map.find("fetch_name_0");
    if (it_named != out_map.end()) {
        output_tensor = it_named->second;
        out_name = it_named->first;
    } else {
        output_tensor = out_map.begin()->second;
        out_name = out_map.begin()->first;
    }
    float mem_usage = 0.f, flops = 0.f;
    net->getSessionInfo(session, MNN::Interpreter::MEMORY, &mem_usage);
    net->getSessionInfo(session, MNN::Interpreter::FLOPS, &flops);
    int btypes[2] = {0, 0};
    net->getSessionInfo(session, MNN::Interpreter::BACKENDS, btypes);
    int in_dim_type_i = (int)in_dim_type;
    double init_ms = ms_since(t_init0);
    printf("input_tensor=%s dim_type=%d in_shape=%dx%dx%dx%d output_tensor=%s mem_mb=%.2f flops_mf=%.2f "
           "backend_types=%d,%d\n",
           in_name.c_str(), in_dim_type_i, in_shape[0], in_shape[1], in_shape[2],
           in_shape[3], out_name.c_str(), mem_usage, flops, btypes[0], btypes[1]);
    if (!cache_file.empty()) printf("cache_file=%s\n", cache_file.c_str());

    MNN::Tensor input_host(input_tensor, in_dim_type);
    const size_t in_n = (size_t)3 * W * H;
    if (input_host.elementSize() != (int)in_n) {
        fprintf(stderr, "mnnbench: input elementSize %d != %zu\n", input_host.elementSize(), in_n);
        return 1;
    }
    float* in_ptr = input_host.host<float>();
    if (!in_ptr) { fprintf(stderr, "mnnbench: input host ptr null\n"); return 1; }
    if (in_dim_type == MNN::Tensor::TENSORFLOW) {
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++)
                    in_ptr[((size_t)y * W + x) * 3 + c] = input_chw[(size_t)c * H * W + (size_t)y * W + x];
    } else {
        memcpy(in_ptr, input_chw.data(), in_n * sizeof(float));
    }

    auto out_dim_type = output_tensor->getDimensionType();
    MNN::Tensor output_host(output_tensor, out_dim_type);
    size_t out_n = (size_t)output_host.elementSize();
    if (out_n != (size_t)W * H) {
        fprintf(stderr, "mnnbench: output elementSize %zu != %d (%dx%d), out shape %dx%dx%dx%d\n", out_n,
                W * H, W, H, output_host.batch(), output_host.channel(), output_host.height(),
                output_host.width());
        return 1;
    }
    if (output_host.getType().code != halide_type_float || output_host.getType().bits != 32) {
        fprintf(stderr, "mnnbench: output type is not float32 (code=%d bits=%d)\n",
                (int)output_host.getType().code, (int)output_host.getType().bits);
        return 1;
    }

    auto run_once = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        input_tensor->copyFromHostTensor(&input_host);
        net->runSession(session);
        output_tensor->copyToHostTensor(&output_host);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    // warm up the output_host copy target once? Keep first run strictly first.
    double first_ms = run_once();
    std::vector<double> warm;
    for (int i = 0; i < warmup; i++) warm.push_back(run_once());
    std::vector<double> timed;
    for (int i = 0; i < runs; i++) timed.push_back(run_once());

    std::vector<double> sorted = timed;
    std::sort(sorted.begin(), sorted.end());
    double median = sorted[sorted.size() / 2];
    if (sorted.size() % 2 == 0) median = 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
    size_t p90_idx = (size_t)std::ceil(0.9 * (double)sorted.size()) - 1;
    if (p90_idx >= sorted.size()) p90_idx = sorted.size() - 1;
    double p90 = sorted[p90_idx];
    double min_ms = sorted.front();

    printf("init_ms=%.3f first_ms=%.3f\n", init_ms, first_ms);
    printf("warmup_ms=");
    for (size_t i = 0; i < warm.size(); i++) printf("%s%.3f", i ? "," : "", warm[i]);
    printf("\n");
    printf("runs_ms=");
    for (size_t i = 0; i < timed.size(); i++) printf("%s%.3f", i ? "," : "", timed[i]);
    printf("\n");
    printf("median_ms=%.3f p90_ms=%.3f min_ms=%.3f out_shape=%dx%d\n", median, p90, min_ms, H, W);

    if (!out_path.empty()) {
        const float* out = output_host.host<float>();
        FILE* f = fopen(out_path.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "mnnbench: cannot write %s\n", out_path.c_str());
            return 1;
        }
        size_t written = fwrite(out, sizeof(float), out_n, f);
        fclose(f);
        if (written != out_n) {
            fprintf(stderr, "mnnbench: short write %zu/%zu\n", written, out_n);
            return 1;
        }
        printf("raw_out=%s elements=%zu\n", out_path.c_str(), out_n);
    }
    net->releaseSession(session);
    return 0;
}
