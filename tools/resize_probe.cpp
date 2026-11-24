// One-off diagnostic (GPU step 2b.1): find the exact integer formula cv::resize(INTER_LINEAR)
// uses for 8-bit images on this OpenCV build, by comparing candidate re-implementations
// against cv::resize on random images and on every video frame.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int kCoefScale = 2048;   // INTER_RESIZE_COEF_SCALE: 11 fractional bits

// Per destination index along one axis: source index and two 11-bit weights.
struct Axis { std::vector<int> ofs, a0, a1; };

Axis make_axis(int sn, int dn, bool clamp_edges, bool use_double) {
    Axis ax;
    const double scale = 1.0 / (static_cast<double>(dn) / sn);   // as OpenCV: 1 / inv_scale
    for (int d = 0; d < dn; ++d) {
        const double fd = (d + 0.5) * scale - 0.5;
        int s;
        double frac;
        if (use_double) { s = static_cast<int>(std::floor(fd)); frac = fd - s; }
        else { float f = static_cast<float>(fd); s = cvFloor(f); f -= s; frac = f; }
        if (clamp_edges) {                       // columns: clamp index, weight 2048/0
            if (s < 0)       { s = 0;      frac = 0; }
            if (s >= sn - 1) { s = sn - 1; frac = 0; }
        }
        int w0, w1;
        if (use_double) {
            w0 = cv::saturate_cast<short>((1.0 - frac) * kCoefScale);
            w1 = cv::saturate_cast<short>(frac * kCoefScale);
        } else {
            const float f = static_cast<float>(frac);
            w0 = cv::saturate_cast<short>((1.f - f) * kCoefScale);
            w1 = cv::saturate_cast<short>(f * kCoefScale);
        }
        ax.ofs.push_back(s); ax.a0.push_back(w0); ax.a1.push_back(w1);
    }
    return ax;
}

// Vertical combination of two horizontal sums (each up to 255 * 2048).
int v_scalar(int s0, int s1, int b0, int b1) {
    const long long v = 1LL * s0 * b0 + 1LL * s1 * b1 + (1LL << 21);
    return static_cast<int>(v >> 22);
}
int v_simd(int s0, int s1, int b0, int b1) {
    const int h0 = std::min(s0 >> 4, 32767), h1 = std::min(s1 >> 4, 32767);   // pack to int16
    const int m = ((h0 * b0) >> 16) + ((h1 * b1) >> 16);                      // mul_hi
    return (m + 2) >> 2;                                                        // rounding shift
}

struct Cand { const char* name; bool use_double; bool simd; };
const Cand kCands[] = {
    {"A float coefs,  scalar vertical (>>22)", false, false},
    {"B float coefs,  SIMD-style vertical    ", false, true},
    {"C double coefs, SIMD-style vertical    ", true,  true},
    {"D double coefs, scalar vertical (>>22) ", true,  false},
};
constexpr int kNumCands = sizeof(kCands) / sizeof(kCands[0]);

cv::Mat ref_resize(const cv::Mat& src, cv::Size dsz, const Cand& c) {
    const int cn = src.channels(), sw = src.cols, sh = src.rows, dw = dsz.width, dh = dsz.height;
    const Axis ax = make_axis(sw, dw, true, c.use_double);
    const Axis ay = make_axis(sh, dh, false, c.use_double);   // rows: clamp at fetch time
    std::vector<int> hbuf(static_cast<size_t>(sh) * dw * cn);
    for (int y = 0; y < sh; ++y) {                            // horizontal pass, exact ints
        const uchar* S = src.ptr<uchar>(y);
        int* D = &hbuf[static_cast<size_t>(y) * dw * cn];
        for (int dx = 0; dx < dw; ++dx) {
            const int sx = ax.ofs[dx], sx1 = std::min(sx + 1, sw - 1);
            for (int k = 0; k < cn; ++k)
                D[dx * cn + k] = S[sx * cn + k] * ax.a0[dx] + S[sx1 * cn + k] * ax.a1[dx];
        }
    }
    cv::Mat dst(dsz, src.type());
    for (int dy = 0; dy < dh; ++dy) {                         // vertical pass
        const int r0 = std::clamp(ay.ofs[dy], 0, sh - 1);
        const int r1 = std::clamp(ay.ofs[dy] + 1, 0, sh - 1);
        const int* S0 = &hbuf[static_cast<size_t>(r0) * dw * cn];
        const int* S1 = &hbuf[static_cast<size_t>(r1) * dw * cn];
        uchar* out = dst.ptr<uchar>(dy);
        for (int i = 0; i < dw * cn; ++i) {
            const int v = c.simd ? v_simd(S0[i], S1[i], ay.a0[dy], ay.a1[dy])
                                 : v_scalar(S0[i], S1[i], ay.a0[dy], ay.a1[dy]);
            out[i] = cv::saturate_cast<uchar>(v);
        }
    }
    return dst;
}

struct Acc { long long diff = 0, elems = 0; int maxd = 0; };
bool g_printed[kNumCands] = {};

void compare(const cv::Mat& src, cv::Size dsz, Acc* acc) {
    cv::Mat cv_out;
    cv::resize(src, cv_out, dsz);   // same call as filters::resize_frame (INTER_LINEAR)
    const int cn = src.channels();
    for (int c = 0; c < kNumCands; ++c) {
        const cv::Mat r = ref_resize(src, dsz, kCands[c]);
        cv::Mat d;
        cv::absdiff(cv_out, r, d);
        const cv::Mat f = d.reshape(1);
        double mx = 0;
        cv::minMaxLoc(f, nullptr, &mx);
        const long long n = cv::countNonZero(f);
        acc[c].diff += n;
        acc[c].elems += static_cast<long long>(f.total());
        acc[c].maxd = std::max(acc[c].maxd, static_cast<int>(mx));
        if (n > 0 && !g_printed[c]) {               // first mismatches of each candidate, once
            std::vector<cv::Point> pts;
            cv::findNonZero(f, pts);
            std::printf("    first mismatches of %c (image %dx%d ch=%d -> %dx%d):\n", kCands[c].name[0],
                        src.cols, src.rows, cn, dsz.width, dsz.height);
            for (int i = 0; i < 3 && i < static_cast<int>(pts.size()); ++i)
                std::printf("      x=%d y=%d c=%d opencv=%d candidate=%d\n", pts[i].x / cn, pts[i].y,
                            pts[i].x % cn, cv_out.ptr<uchar>(pts[i].y)[pts[i].x],
                            r.ptr<uchar>(pts[i].y)[pts[i].x]);
            g_printed[c] = true;
        }
    }
}

void report(const std::string& title, const Acc* acc) {
    std::printf("[%s]\n", title.c_str());
    for (int c = 0; c < kNumCands; ++c)
        std::printf("  %s  differing %lld / %lld  max %d\n", kCands[c].name, acc[c].diff,
                    acc[c].elems, acc[c].maxd);
}

void random_group(const char* title, cv::Size s, cv::Size d, int ch, int count, cv::RNG& rng) {
    Acc acc[kNumCands];
    for (int i = 0; i < count; ++i) {
        cv::Mat img(s, CV_MAKETYPE(CV_8U, ch));
        rng.fill(img, cv::RNG::UNIFORM, 0, 256);
        compare(img, d, acc);
    }
    report(title, acc);
}

}  // namespace

int main(int argc, char** argv) {
    cv::setNumThreads(1);   // same as the pipeline
    const std::string video = argc > 1 ? argv[1] : "videos/input.mp4";
    cv::RNG rng(12345);     // fixed seed: reproducible

    random_group("pipeline size 768x432 -> 1280x720 ch=3, 10 random", {768, 432}, {1280, 720}, 3, 10, rng);
    random_group("768x432 -> 1280x720 ch=1, 3 random", {768, 432}, {1280, 720}, 1, 3, rng);
    random_group("odd 37x23 -> 61x41 ch=3, 20 random", {37, 23}, {61, 41}, 3, 20, rng);
    random_group("odd 100x60 -> 161x97 ch=3, 10 random", {100, 60}, {161, 97}, 3, 10, rng);
    random_group("downscale 1280x720 -> 768x432 ch=3, 3 random (info)", {1280, 720}, {768, 432}, 3, 3, rng);

    // Info only: how far INTER_LINEAR_EXACT is from INTER_LINEAR at the pipeline size.
    {
        cv::Mat img(432, 768, CV_8UC3), a, b, d;
        rng.fill(img, cv::RNG::UNIFORM, 0, 256);
        cv::resize(img, a, {1280, 720}, 0, 0, cv::INTER_LINEAR);
        cv::resize(img, b, {1280, 720}, 0, 0, cv::INTER_LINEAR_EXACT);
        cv::absdiff(a, b, d);
        double mx = 0;
        cv::minMaxLoc(d.reshape(1), nullptr, &mx);
        std::printf("[info] INTER_LINEAR vs INTER_LINEAR_EXACT (1 random 768x432 ch=3): differing %d / %d, max %d\n",
                    cv::countNonZero(d.reshape(1)), static_cast<int>(d.total() * 3), static_cast<int>(mx));
    }

    cv::VideoCapture cap(video);
    if (!cap.isOpened()) { std::fprintf(stderr, "cannot open %s\n", video.c_str()); return 2; }
    Acc acc[kNumCands];
    cv::Mat frame;
    int n = 0;
    while (cap.read(frame) && !frame.empty()) { compare(frame, {1280, 720}, acc); ++n; }
    report("video " + video + ", " + std::to_string(n) + " frames -> 1280x720", acc);
    return 0;
}