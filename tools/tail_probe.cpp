// One-off diagnostic (GPU roadmap step 4.0): find out exactly what this OpenCV build computes
// for the CPU tail stages, before any CUDA kernel is written:
//   CLAHE   cv::createCLAHE(2.0, 8x8)->apply   (filters::apply_clahe)
//   Sobel   Sobel CV_16S dx/dy ksize 3 -> convertScaleAbs -> addWeighted 0.5/0.5  (filters::apply_sobel)
//   sharpen filter2D, float kernel [0 -1 0; -1 5 -1; 0 -1 0]  (filters::apply_sharpen)
// Each stage is compared stage-isolated: the candidate gets the SAME input as OpenCV
// (for the video: OpenCV's own output of the previous stage).
// Build with -ffp-contract=off so the host compiler cannot fuse a*b+c into an FMA.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef __FMA__
#warning "FMA enabled for the host build: build without -march=native and with -ffp-contract=off"
#endif

namespace {

// ---------------------------------------------------------------- OpenCV reference (= filters.cpp)
cv::Mat cv_clahe(const cv::Mat& g) {
    cv::Mat out;
    cv::createCLAHE(2.0, cv::Size(8, 8))->apply(g, out);
    return out;
}
cv::Mat cv_sobel(const cv::Mat& in) {
    cv::Mat gx, gy, ax, ay, out;
    cv::Sobel(in, gx, CV_16S, 1, 0, 3);
    cv::Sobel(in, gy, CV_16S, 0, 1, 3);
    cv::convertScaleAbs(gx, ax);
    cv::convertScaleAbs(gy, ay);
    cv::addWeighted(ax, 0.5, ay, 0.5, 0, out);
    return out;
}
cv::Mat cv_sharpen(const cv::Mat& in) {
    cv::Mat out;
    cv::Mat k = (cv::Mat_<float>(3, 3) << 0, -1, 0, -1, 5, -1, 0, -1, 0);
    cv::filter2D(in, out, in.depth(), k);
    return out;
}

// ---------------------------------------------------------------- helpers (same as planned GPU code)
inline int reflect101(int i, int n) {          // BORDER_REFLECT_101 (BORDER_DEFAULT), n >= 2
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}
inline int round_even(float v) { return static_cast<int>(std::lrintf(v)); }   // = __float2int_rn
inline uchar sat_u8(int v) { return static_cast<uchar>(std::clamp(v, 0, 255)); }

// ---------------------------------------------------------------- CLAHE candidate
enum class Interp { Float, Fma, Double };

struct ClaheInfo { int tw = 0, th = 0, clip = 0; float lut_scale = 0; };

// Re-implementation for 8-bit, clip 2.0, 8x8 tiles, image size divisible by 8 (no padding).
cv::Mat clahe_cand(const cv::Mat& src, Interp mode, ClaheInfo* info = nullptr) {
    constexpr int TX = 8, TY = 8, HIST = 256;
    const int W = src.cols, H = src.rows;
    if (W % TX || H % TY) { std::fprintf(stderr, "size %dx%d not divisible by 8\n", W, H); std::exit(2); }
    const int tw = W / TX, th = H / TY, area = tw * th;
    const float lut_scale = static_cast<float>(HIST - 1) / area;
    const int clip = std::max(static_cast<int>(2.0 * area / HIST), 1);
    if (info) *info = {tw, th, clip, lut_scale};

    // 1) one LUT per tile: histogram -> clip -> redistribute -> cumulative sum -> scale
    std::vector<uchar> lut(TX * TY * HIST);
    for (int t = 0; t < TX * TY; ++t) {
        const int ty = t / TX, tx = t % TX;
        int hist[HIST] = {};
        for (int y = ty * th; y < (ty + 1) * th; ++y) {
            const uchar* r = src.ptr<uchar>(y);
            for (int x = tx * tw; x < (tx + 1) * tw; ++x) ++hist[r[x]];
        }
        int clipped = 0;
        for (int i = 0; i < HIST; ++i)
            if (hist[i] > clip) { clipped += hist[i] - clip; hist[i] = clip; }
        const int batch = clipped / HIST, residual = clipped - batch * HIST;
        const int step = residual ? std::max(HIST / residual, 1) : 1;
        for (int i = 0; i < HIST; ++i) {
            hist[i] += batch;
            // per-bin form of OpenCV's loop (as the GPU will do it):
            // bins 0, step, 2*step, ... receive +1, the first `residual` of them
            if (residual && i % step == 0 && i / step < residual) ++hist[i];
        }
        int sum = 0;
        for (int i = 0; i < HIST; ++i) {
            sum += hist[i];
            lut[t * HIST + i] = sat_u8(round_even(static_cast<float>(sum) * lut_scale));
        }
    }

    // 2) column / row tables (host-built in the GPU version too)
    const float inv_tw = 1.0f / tw, inv_th = 1.0f / th;
    std::vector<int> c1(W), c2(W);
    std::vector<float> xa(W), xa1(W);
    for (int x = 0; x < W; ++x) {
        const float txf = static_cast<float>(x) * inv_tw - 0.5f;
        int t1 = cvFloor(txf);
        xa[x] = txf - static_cast<float>(t1);
        xa1[x] = 1.0f - xa[x];
        c2[x] = std::min(t1 + 1, TX - 1);
        c1[x] = std::max(t1, 0);
    }

    // 3) bilinear blend of the 4 neighbouring tile LUTs
    cv::Mat dst(src.size(), CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const float tyf = static_cast<float>(y) * inv_th - 0.5f;
        int r1 = cvFloor(tyf);
        const float ya = tyf - static_cast<float>(r1), ya1 = 1.0f - ya;
        const int r2 = std::min(r1 + 1, TY - 1);
        r1 = std::max(r1, 0);
        const uchar* L1 = &lut[r1 * TX * HIST];
        const uchar* L2 = &lut[r2 * TX * HIST];
        const uchar* s = src.ptr<uchar>(y);
        uchar* d = dst.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            const int v = s[x];
            const float a = L1[c1[x] * HIST + v], b = L1[c2[x] * HIST + v];
            const float c = L2[c1[x] * HIST + v], e = L2[c2[x] * HIST + v];
            float res;
            if (mode == Interp::Float) {          // OpenCV's order, every op rounded to float
                const float top = a * xa1[x] + b * xa[x];
                const float bot = c * xa1[x] + e * xa[x];
                res = top * ya1 + bot * ya;
            } else if (mode == Interp::Fma) {     // what FMA contraction (e.g. nvcc default) would do
                const float top = std::fmaf(b, xa[x], a * xa1[x]);
                const float bot = std::fmaf(e, xa[x], c * xa1[x]);
                res = std::fmaf(bot, ya, top * ya1);
            } else {                              // same weights, double arithmetic
                const double top = double(a) * xa1[x] + double(b) * xa[x];
                const double bot = double(c) * xa1[x] + double(e) * xa[x];
                res = static_cast<float>(top * ya1 + bot * ya);
            }
            d[x] = sat_u8(round_even(res));
        }
    }
    return dst;
}

// ---------------------------------------------------------------- Sobel candidate
enum class Blend { HalfEven, HalfUp, Trunc };

inline int blend_half(int a, int b, Blend m) {      // a*0.5 + b*0.5, rounded
    const int s = a + b, q = s >> 1;
    if (!(s & 1)) return q;
    if (m == Blend::HalfEven) return q + (q & 1);
    if (m == Blend::HalfUp) return q + 1;
    return q;
}

cv::Mat sobel_cand(const cv::Mat& src, Blend m) {
    const int W = src.cols, H = src.rows;
    cv::Mat dst(src.size(), CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const uchar* u = src.ptr<uchar>(reflect101(y - 1, H));
        const uchar* c = src.ptr<uchar>(y);
        const uchar* l = src.ptr<uchar>(reflect101(y + 1, H));
        uchar* d = dst.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            const int xl = reflect101(x - 1, W), xr = reflect101(x + 1, W);
            const int gx = (u[xr] - u[xl]) + 2 * (c[xr] - c[xl]) + (l[xr] - l[xl]);
            const int gy = (l[xl] + 2 * l[x] + l[xr]) - (u[xl] + 2 * u[x] + u[xr]);
            d[x] = static_cast<uchar>(blend_half(std::min(std::abs(gx), 255), std::min(std::abs(gy), 255), m));
        }
    }
    return dst;
}

// ---------------------------------------------------------------- sharpen candidate
cv::Mat sharpen_cand(const cv::Mat& src) {
    const int W = src.cols, H = src.rows;
    cv::Mat dst(src.size(), CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const uchar* u = src.ptr<uchar>(reflect101(y - 1, H));
        const uchar* c = src.ptr<uchar>(y);
        const uchar* l = src.ptr<uchar>(reflect101(y + 1, H));
        uchar* d = dst.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            const int v = 5 * c[x] - u[x] - l[x] - c[reflect101(x - 1, W)] - c[reflect101(x + 1, W)];
            d[x] = sat_u8(v);
        }
    }
    return dst;
}

// ---------------------------------------------------------------- comparison bookkeeping
struct Acc {
    long long diff = 0, elems = 0;
    int maxd = 0, images = 0;
    long long hist[4] = {};   // |d| = 1, 2, 3, >=4
    bool printed = false;
};

void compare(const cv::Mat& ref, const cv::Mat& cand, const cv::Mat& src, const char* cname,
             const char* group, Acc& acc) {
    cv::Mat d;
    cv::absdiff(ref, cand, d);
    double mx = 0;
    cv::minMaxLoc(d, nullptr, &mx);
    const long long n = cv::countNonZero(d);
    acc.diff += n;
    acc.elems += static_cast<long long>(d.total());
    acc.maxd = std::max(acc.maxd, static_cast<int>(mx));
    ++acc.images;
    if (n == 0) return;
    for (int y = 0; y < d.rows; ++y)
        for (int x = 0; x < d.cols; ++x) {
            const int v = d.at<uchar>(y, x);
            if (v) ++acc.hist[std::min(v, 4) - 1];
        }
    if (!acc.printed) {
        std::vector<cv::Point> pts;
        cv::findNonZero(d, pts);
        std::printf("    first mismatches of %s in [%s] (%dx%d):\n", cname, group, d.cols, d.rows);
        for (int i = 0; i < 3 && i < static_cast<int>(pts.size()); ++i)
            std::printf("      x=%d y=%d src=%d opencv=%d candidate=%d\n", pts[i].x, pts[i].y,
                        src.at<uchar>(pts[i]), ref.at<uchar>(pts[i]), cand.at<uchar>(pts[i]));
        acc.printed = true;
    }
}

void report_line(const char* cname, const Acc& a) {
    std::printf("  %-34s differing %lld / %lld  max %d", cname, a.diff, a.elems, a.maxd);
    if (a.diff)
        std::printf("  (|d|=1: %lld, 2: %lld, 3: %lld, >=4: %lld)", a.hist[0], a.hist[1], a.hist[2], a.hist[3]);
    std::printf("\n");
}

// All candidates of all three stages, so one group runs everything on the same inputs.
struct StageAccs {
    Acc clahe[3];   // Float, Fma, Double
    Acc sobel[3];   // HalfEven, HalfUp, Trunc
    Acc sharpen;
};
const char* kClaheNames[3] = {"CLAHE A float, OpenCV order", "CLAHE B FMA-contracted (diag)",
                              "CLAHE C double (diag)"};
const char* kSobelNames[3] = {"Sobel A blend half-to-even", "Sobel B blend half-up",
                              "Sobel C blend truncate"};

// Stage-isolated: each candidate gets OpenCV's input for that stage.
// do_clahe / do_tail: synthetic groups test one stage at a time on purpose-made inputs.
void run_stages(const cv::Mat& gray, const char* group, StageAccs& s, bool do_clahe, bool do_tail) {
    cv::Mat tail_in = gray;
    if (do_clahe) {
        const cv::Mat ref = cv_clahe(gray);
        const Interp modes[3] = {Interp::Float, Interp::Fma, Interp::Double};
        for (int i = 0; i < 3; ++i)
            compare(ref, clahe_cand(gray, modes[i]), gray, kClaheNames[i], group, s.clahe[i]);
        tail_in = ref;   // video chain: Sobel gets OpenCV's CLAHE output
    }
    if (do_tail) {
        const cv::Mat ref = cv_sobel(tail_in);
        const Blend modes[3] = {Blend::HalfEven, Blend::HalfUp, Blend::Trunc};
        for (int i = 0; i < 3; ++i)
            compare(ref, sobel_cand(tail_in, modes[i]), tail_in, kSobelNames[i], group, s.sobel[i]);
        const cv::Mat sh_in = do_clahe ? ref : tail_in;   // chain: sharpen gets OpenCV's Sobel output
        compare(cv_sharpen(sh_in), sharpen_cand(sh_in), sh_in, "sharpen A integer 5c-4n, clamp", group,
                s.sharpen);
        if (!do_clahe) {   // synthetic tail groups: also sharpen the raw input (saturation cases)
            compare(cv_sharpen(tail_in), sharpen_cand(tail_in), tail_in, "sharpen A integer 5c-4n, clamp",
                    group, s.sharpen);
        }
    }
}

void report(const std::string& title, const StageAccs& s, bool do_clahe, bool do_tail) {
    std::printf("[%s]\n", title.c_str());
    if (do_clahe) for (int i = 0; i < 3; ++i) report_line(kClaheNames[i], s.clahe[i]);
    if (do_tail) {
        for (int i = 0; i < 3; ++i) report_line(kSobelNames[i], s.sobel[i]);
        report_line("sharpen A integer 5c-4n, clamp", s.sharpen);
    }
}

// ---------------------------------------------------------------- synthetic content
enum class Content { Constant, TwoLevel, Uniform, Dark, Gradient, Binary };
const char* content_name(Content c) {
    switch (c) {
        case Content::Constant: return "constant 77";
        case Content::TwoLevel: return "two-level 40/200 halves";
        case Content::Uniform:  return "uniform random 0-255";
        case Content::Dark:     return "dark low-contrast N(30,6)";
        case Content::Gradient: return "diagonal gradient";
        case Content::Binary:   return "binary random 0/255";
    }
    return "?";
}
cv::Mat make_content(cv::Size sz, Content c, cv::RNG& rng) {
    cv::Mat m(sz, CV_8UC1);
    switch (c) {
        case Content::Constant: m.setTo(77); break;
        case Content::TwoLevel:
            m.setTo(40);
            m(cv::Rect(0, 0, sz.width / 2, sz.height)).setTo(200);
            break;
        case Content::Uniform: rng.fill(m, cv::RNG::UNIFORM, 0, 256); break;
        case Content::Dark: {
            cv::Mat f(sz, CV_32FC1);
            rng.fill(f, cv::RNG::NORMAL, 30, 6);
            f.convertTo(m, CV_8U);   // saturates to 0..255
            break;
        }
        case Content::Gradient:
            for (int y = 0; y < sz.height; ++y)
                for (int x = 0; x < sz.width; ++x)
                    m.at<uchar>(y, x) = static_cast<uchar>((x + y) * 255 / (sz.width + sz.height - 2));
            break;
        case Content::Binary:
            rng.fill(m, cv::RNG::UNIFORM, 0, 2);
            m *= 255;
            break;
    }
    return m;
}

void exhaustive_checks() {
    // addWeighted 0.5/0.5 for all 65,536 (a, b) pairs: which rounding does it use?
    cv::Mat a(256, 256, CV_8UC1), b(256, 256, CV_8UC1), out;
    for (int r = 0; r < 256; ++r)
        for (int c = 0; c < 256; ++c) { a.at<uchar>(r, c) = static_cast<uchar>(r); b.at<uchar>(r, c) = static_cast<uchar>(c); }
    cv::addWeighted(a, 0.5, b, 0.5, 0, out);
    std::printf("[exhaustive addWeighted(a, 0.5, b, 0.5, 0), 65536 pairs]\n");
    const Blend modes[3] = {Blend::HalfEven, Blend::HalfUp, Blend::Trunc};
    const char* names[3] = {"half-to-even", "half-up", "truncate"};
    for (int i = 0; i < 3; ++i) {
        int bad = 0;
        for (int r = 0; r < 256; ++r)
            for (int c = 0; c < 256; ++c)
                if (out.at<uchar>(r, c) != blend_half(r, c, modes[i])) ++bad;
        std::printf("  %-34s mismatches %d / 65536\n", names[i], bad);
    }

    // convertScaleAbs CV_16S -> CV_8U for every 16-bit value: is it min(|v|, 255)?
    cv::Mat s(1, 65536, CV_16SC1), u;
    for (int i = 0; i < 65536; ++i) s.at<short>(0, i) = static_cast<short>(i - 32768);
    cv::convertScaleAbs(s, u);
    int bad = 0;
    for (int i = 0; i < 65536; ++i)
        if (u.at<uchar>(0, i) != std::min(std::abs(i - 32768), 255)) ++bad;
    std::printf("[exhaustive convertScaleAbs CV_16S, 65536 values]\n  %-34s mismatches %d / 65536\n",
                "min(|v|, 255)", bad);
}

}  // namespace

int main(int argc, char** argv) {
    cv::setNumThreads(1);   // same as the pipeline
    const std::string video = argc > 1 ? argv[1] : "videos/input.mp4";
    cv::RNG rng(12345);     // fixed seed: reproducible

    {   // CLAHE parameters this candidate derives at the pipeline size
        ClaheInfo info;
        clahe_cand(cv::Mat(720, 1280, CV_8UC1, cv::Scalar(0)), Interp::Float, &info);
        std::printf("[info] CLAHE at 1280x720: tile %dx%d, clip limit %d, lutScale %.9g\n",
                    info.tw, info.th, info.clip, info.lut_scale);
    }
    exhaustive_checks();

    // CLAHE on synthetic content: data-dependent paths (heavy clipping, residual, none)
    const Content contents[] = {Content::Constant, Content::TwoLevel, Content::Uniform,
                                Content::Dark, Content::Gradient, Content::Binary};
    struct SizeCase { cv::Size sz; int count; };
    const SizeCase sizes[] = {{{1280, 720}, 3}, {{1920, 1080}, 2}, {{3840, 2160}, 1},
                              {{640, 480}, 3}, {{64, 48}, 10}};
    for (const SizeCase& sc : sizes) {
        StageAccs s;
        for (Content c : contents)
            for (int i = 0; i < sc.count; ++i) {
                const cv::Mat g = make_content(sc.sz, c, rng);
                run_stages(g, content_name(c), s, true, false);
            }
        report("CLAHE synthetic " + std::to_string(sc.sz.width) + "x" + std::to_string(sc.sz.height) +
                   ", 6 contents x " + std::to_string(sc.count),
               s, true, false);
    }

    // Sobel + sharpen on synthetic content, incl. odd sizes (borders) and saturation
    const SizeCase tail_sizes[] = {{{1280, 720}, 2}, {{37, 23}, 10}, {{61, 17}, 10}, {{3, 3}, 10}};
    for (const SizeCase& sc : tail_sizes) {
        StageAccs s;
        for (Content c : contents)
            for (int i = 0; i < sc.count; ++i) {
                const cv::Mat g = make_content(sc.sz, c, rng);
                run_stages(g, content_name(c), s, false, true);
            }
        report("Sobel/sharpen synthetic " + std::to_string(sc.sz.width) + "x" + std::to_string(sc.sz.height) +
                   ", 6 contents x " + std::to_string(sc.count),
               s, false, true);
    }

    // Video: the real chain, stage-isolated (gray = resize + blur + cvtColor, as filters.cpp)
    cv::VideoCapture cap(video);
    if (!cap.isOpened()) { std::fprintf(stderr, "cannot open %s\n", video.c_str()); return 2; }
    StageAccs s;
    cv::Mat frame, rs, bl, gray;
    int n = 0;
    while (cap.read(frame) && !frame.empty()) {
        cv::resize(frame, rs, {1280, 720});
        cv::GaussianBlur(rs, bl, cv::Size(5, 5), 0);
        cv::cvtColor(bl, gray, cv::COLOR_BGR2GRAY);
        run_stages(gray, "video", s, true, true);
        ++n;
    }
    report("video " + video + ", " + std::to_string(n) + " frames, 1280x720 gray chain", s, true, true);
    return 0;
}