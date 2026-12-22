// resize_u8 must not read past an image that ends right before an unmapped page
// (opencv issue 29794, KleidiCV on arm64).  Meaningful on arm64: run it on a phone.
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>

#include "cv_compat.h"

int main() {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    int n = 0;
    for (int w : {97, 960, 1082, 1736}) {
        for (int h : {90, 449, 1200, 2598}) {
            const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
            const size_t len = (bytes + page - 1) / page * page;
            auto* m = static_cast<unsigned char*>(
                mmap(nullptr, len + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            if (m == MAP_FAILED || mprotect(m + len, page, PROT_NONE) != 0) return 1;
            cv::Mat img(h, w, CV_8UC3, m + len - bytes);
            img.setTo(cv::Scalar(10, 20, 30));
            // The read past the end shows within a few rows of the full size.
            for (int k = -20; k <= 60; ++k) {
                const cv::Size size = k < 0 ? cv::Size(w * (100 + 3 * k) / 100, h * (100 + 3 * k) / 100)
                                            : cv::Size(w - k % 4, h - k / 4);
                cv::Mat out;
                quesel_ocr::resize_u8(img, out, size, cv::INTER_LINEAR);
                const cv::Vec3b v = out.at<cv::Vec3b>(out.rows - 1, out.cols - 1);
                if (v != cv::Vec3b(10, 20, 30)) {
                    std::printf("FAIL %dx%d to %dx%d: %d %d %d\n", w, h, size.width, size.height, v[0], v[1], v[2]);
                    return 1;
                }
                ++n;
            }
            munmap(m, len + page);
        }
    }
    std::printf("resize_guard ok (%d sizes)\n", n);
    return 0;
}
