// netbench: time one ncnn graph with its real weights on a constant, random or image-like input.
// Usage: netbench PARAM BIN W H C LOOPS THREADS POWERSAVE FP16 MODE(zero|rand|img) [FZ16 0|1]
#include <net.h>
#include <cpu.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <algorithm>
#include <vector>

static void set_fz(bool on) {
#if defined(__aarch64__)
    unsigned long fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    // FZ (bit 24) flushes fp32 denormals, FZ16 (bit 19) flushes fp16 denormals.
    if (on) fpcr |= (1UL << 24) | (1UL << 19);
    asm volatile("msr fpcr, %0" : : "r"(fpcr));
#else
    (void)on;
#endif
}

int main(int argc, char** argv) {
    if (argc < 11) { fprintf(stderr, "usage\n"); return 2; }
    int w = atoi(argv[3]), h = atoi(argv[4]), c = atoi(argv[5]);
    int loops = atoi(argv[6]), threads = atoi(argv[7]), ps = atoi(argv[8]), fp16 = atoi(argv[9]);
    const char* mode = argv[10];
    bool fz = argc > 11 && atoi(argv[11]);
    ncnn::set_cpu_powersave(ps);
    set_fz(fz);
    ncnn::Net net;
    net.opt.num_threads = threads;
    net.opt.use_fp16_storage = net.opt.use_fp16_packed = net.opt.use_fp16_arithmetic = fp16;
    if (net.load_param(argv[1]) || net.load_model(argv[2])) { fprintf(stderr, "load failed\n"); return 1; }
    ncnn::Mat in(w, h, c);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    for (int k = 0; k < c; k++) {
        float* p = in.channel(k);
        for (int i = 0; i < w * h; i++) {
            if (mode[0] == 'z') p[i] = 0.f;
            else if (mode[0] == 'r') p[i] = u(rng);
            else p[i] = ((i / w) % 40 < 8 && (i % w) % 7 < 3) ? -1.8f : 1.9f;  // text-like stripes
        }
    }
    std::vector<double> t;
    for (int i = 0; i < loops + 1; i++) {
        auto a = std::chrono::steady_clock::now();
        ncnn::Extractor ex = net.create_extractor();
        ex.input("in0", in);
        ncnn::Mat out;
        ex.extract("out0", out);
        auto b = std::chrono::steady_clock::now();
        if (i) t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    printf("%s fz=%d fp16=%d t=%d ps=%d: min %.1f med %.1f max %.1f\n", mode, fz, fp16, threads, ps,
           t.front(), t[t.size() / 2], t.back());
    return 0;
}
