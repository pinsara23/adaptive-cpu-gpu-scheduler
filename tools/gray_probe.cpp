// One-off diagnostic (GPU step 2a): find the exact formula cv::cvtColor(BGR2GRAY) uses for
// 8-bit input on this machine/build. Every (B,G,R) value is tested once, in 1280x720 images.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>

struct Cand { const char* name; int cb, cg, cr, shift; };

int main() {
    cv::setNumThreads(1);                       // same as the pipeline
    const int W = 1280, H = 720, N = W * H;
    const Cand cands[] = {
        {"14-bit B1868 G9617  R4899 >>14", 1868, 9617, 4899, 14},   // current GPU kernel
        {"15-bit B3735 G19235 R9798 >>15", 3735, 19235, 9798, 15},
        {"15-bit B3736 G19235 R9798 >>15", 3736, 19235, 9798, 15},
        {"15-bit B3736 G19234 R9798 >>15", 3736, 19234, 9798, 15},
    };
    const int nc = sizeof(cands) / sizeof(cands[0]);
    long long mism[nc] = {0}, mism_float = 0, tested = 0;
    int printed = 0;

    const long long all = 1LL << 24;            // every (B,G,R) combination
    cv::Mat bgr(H, W, CV_8UC3), gray;
    for (long long base = 0; base < all; base += N) {
        uchar* p = bgr.ptr<uchar>(0);           // continuous Mat
        for (int i = 0; i < N; ++i) {
            const long long c = (base + i) % all;   // last image wraps around
            p[3 * i] = c & 255; p[3 * i + 1] = (c >> 8) & 255; p[3 * i + 2] = (c >> 16) & 255;
        }
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        const uchar* y = gray.ptr<uchar>(0);
        for (int i = 0; i < N; ++i) {
            const int b = p[3 * i], g = p[3 * i + 1], r = p[3 * i + 2], cv_y = y[i];
            for (int k = 0; k < nc; ++k) {
                const Cand& c = cands[k];
                const int v = (b * c.cb + g * c.cg + r * c.cr + (1 << (c.shift - 1))) >> c.shift;
                if (v != cv_y) {
                    ++mism[k];
                    if (k == 0 && printed < 5) {
                        std::printf("  14-bit mismatch: x=%d B=%d G=%d R=%d opencv=%d formula=%d\n",
                                    i % W, b, g, r, cv_y, v);
                        ++printed;
                    }
                }
            }
            if (cvRound(0.114f * b + 0.587f * g + 0.299f * r) != cv_y) ++mism_float;
        }
        tested += N;
    }
    std::printf("pixels tested: %lld (all %lld BGR values covered)\n", tested, all);
    for (int k = 0; k < nc; ++k)
        std::printf("  %-32s mismatches: %lld\n", cands[k].name, mism[k]);
    std::printf("  %-32s mismatches: %lld\n", "float 0.114/0.587/0.299 cvRound", mism_float);
    return 0;
}