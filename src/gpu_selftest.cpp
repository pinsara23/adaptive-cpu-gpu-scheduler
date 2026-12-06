#include "gpu_selftest.hpp"
#include "gpu_blur.hpp"
#include "filters.hpp"
#include "config.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <vector>
#include <cstring>

namespace {

struct DiffStats {
    long long elements = 0, differing = 0;
    double sum_abs = 0.0;
    int max_abs = 0;

    void add(const cv::Mat& cpu, const cv::Mat& gpu) {
        cv::Mat diff;
        cv::absdiff(cpu, gpu, diff);
        cv::Mat flat = diff.reshape(1);          // one channel: every byte counted
        double mx = 0.0;
        cv::minMaxLoc(flat, nullptr, &mx);
        max_abs = std::max(max_abs, static_cast<int>(mx));
        differing += cv::countNonZero(flat);
        sum_abs += cv::sum(flat)[0];
        elements += static_cast<long long>(flat.total());
    }
    void merge(const DiffStats& o) {
        elements += o.elements; differing += o.differing;
        sum_abs += o.sum_abs;   max_abs = std::max(max_abs, o.max_abs);
    }
};

// Print the first n differing elements: location, channel and both values.
void print_first_diffs(const cv::Mat& cpu, const cv::Mat& gpu, int n) {
    const int ch = cpu.channels();
    cv::Mat diff;
    cv::absdiff(cpu, gpu, diff);
    std::vector<cv::Point> pts;
    cv::findNonZero(diff.reshape(1), pts);
    for (int i = 0; i < static_cast<int>(pts.size()) && i < n; ++i) {
        const int y = pts[i].y, xb = pts[i].x;
        std::printf("      (x=%d, y=%d, c=%d) cpu=%d gpu=%d\n", xb / ch, y, xb % ch,
                    cpu.ptr<uchar>(y)[xb], gpu.ptr<uchar>(y)[xb]);
    }
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

const char* mode_name(GpuMode m) { return m == GpuMode::BlurGray ? "blur+gray" : "blur"; }

// CPU reference for each GPU mode: the same filters functions the pipelines use.
cv::Mat cpu_reference(const cv::Mat& in, GpuMode mode) {
    cv::Mat blurred = filters::apply_blur(in);
    return mode == GpuMode::BlurGray ? filters::apply_gray(blurred) : blurred;
}

int out_type_for(GpuMode mode, int in_channels) {
    return mode == GpuMode::BlurGray ? CV_8UC1 : CV_MAKETYPE(CV_8U, in_channels);
}

// Odd sizes exercise border mirroring and partial thread blocks, which 1280x720 hides.
bool synthetic_tests(int tolerance, GpuMode mode, BlockShape block) {
    const cv::Size sizes[] = {{37, 23}, {61, 17}, {1280, 720}};
    const int channel_counts[] = {1, 3};
    cv::RNG rng(12345);                      // fixed seed: reproducible
    bool ok = true;
    for (const cv::Size& sz : sizes) {
        for (int ch : channel_counts) {
            if (mode == GpuMode::BlurGray && ch != 3) continue;   // gray needs BGR input
            GpuBlur5 g(sz.width, sz.height, ch, true, mode);
            g.set_block(block);
            cv::Mat in(sz, CV_MAKETYPE(CV_8U, ch), g.host_in());  // header over pinned memory
            rng.fill(in, cv::RNG::UNIFORM, 0, 256);
            g.run_sync();
            cv::Mat gpu(sz, out_type_for(mode, ch), g.host_out());
            cv::Mat cpu = cpu_reference(in, mode);
            DiffStats d;
            d.add(cpu, gpu);
            const bool pass = d.max_abs <= tolerance;
            std::printf("  synthetic %4dx%-4d ch=%d  max_abs=%d  differing=%lld/%lld  %s\n",
                        sz.width, sz.height, ch, d.max_abs, d.differing, d.elements,
                        pass ? "ok" : "FAIL");
            if (!pass) { print_first_diffs(cpu, gpu, 5); ok = false; }
        }
    }
    return ok;
}

int run_check(const std::string& input_path, int tolerance, GpuMode mode, BlockShape block, const char* tag) {
    try {
        std::printf("GPU %s check (pass rule: max abs diff <= %d, block %dx%d)\n",
                    mode_name(mode), tolerance, block.x, block.y);
        std::printf("[1] Synthetic random images\n");
        const bool synth_ok = synthetic_tests(tolerance, mode, block);

        const int W = config::TARGET_WIDTH, H = config::TARGET_HEIGHT;
        std::printf("[2] Video frames: %s, resized to %dx%d (BGR in, %s out)\n", input_path.c_str(),
                    W, H, mode == GpuMode::BlurGray ? "gray" : "BGR");
        cv::VideoCapture cap(input_path);
        if (!cap.isOpened()) {
            std::fprintf(stderr, "Error: cannot open %s\n", input_path.c_str());
            return 2;
        }

        GpuBlur5 g(W, H, 3, true, mode);
        g.set_block(block);
        cv::Mat staged(H, W, CV_8UC3, g.host_in());                  // pinned input, wrapped
        cv::Mat gpu_out(H, W, out_type_for(mode, 3), g.host_out());  // pinned output, wrapped

        DiffStats total;
        std::vector<double> cpu_ms, h2d_ms, kern_ms, d2h_ms, wall_ms;
        int frames = 0, failing_frames = 0;
        cv::Mat frame;

        while (cap.read(frame)) {
            if (frame.empty()) break;
            // Same resize function as the real pipeline; copyTo reuses the pinned buffer.
            filters::resize_frame(frame, W, H).copyTo(staged);
            CV_Assert(staged.data == g.host_in());

            const auto c0 = std::chrono::steady_clock::now();
            cv::Mat cpu_out = cpu_reference(staged, mode);
            const auto c1 = std::chrono::steady_clock::now();
            const GpuBlurTimings t = g.run_sync();

            DiffStats d;
            d.add(cpu_out, gpu_out);
            if (d.max_abs > tolerance) {
                if (failing_frames == 0) {
                    std::printf("  first failing frame: %d (max_abs=%d, differing=%lld)\n",
                                frames, d.max_abs, d.differing);
                    print_first_diffs(cpu_out, gpu_out, 5);
                }
                ++failing_frames;
            }
            total.merge(d);

            cpu_ms.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
            h2d_ms.push_back(t.h2d_ms);
            kern_ms.push_back(t.kernel_ms);
            d2h_ms.push_back(t.d2h_ms);
            wall_ms.push_back(t.wall_ms);
            ++frames;
        }

        const bool video_ok = frames > 0 && failing_frames == 0;
        std::printf("  frames compared:      %d (container says %d)\n", frames,
                    static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)));
        std::printf("  max abs diff:         %d\n", total.max_abs);
        std::printf("  differing elements:   %lld / %lld (%.6f%%)\n", total.differing,
                    total.elements, total.elements ? 100.0 * total.differing / total.elements : 0.0);
        std::printf("  mean abs diff:        %.6f\n",
                    total.elements ? total.sum_abs / total.elements : 0.0);
        std::printf("  failing frames:       %d\n", failing_frames);
        std::printf("[3] Per-frame medians (GPU parts = CUDA events; GPU wall = host clock)\n");
        std::printf("  CPU %-17s %.3f ms (1 thread)\n", (std::string(mode_name(mode)) + ":").c_str(),
                    median(cpu_ms));
        std::printf("  GPU H2D:              %.3f ms\n", median(h2d_ms));
        std::printf("  GPU kernels (h+v):    %.3f ms\n", median(kern_ms));
        std::printf("  GPU D2H:              %.3f ms\n", median(d2h_ms));
        std::printf("  GPU wall total:       %.3f ms\n", median(wall_ms));

        const bool ok = synth_ok && video_ok;
        std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s error: %s\n", tag, e.what());
        return 2;
    }
}

// Front mode: synthetic random images, several decoded/working size pairs (incl. odd sizes
// and a downscale). Each case checks the resize stage and the final gray separately.
bool front_synthetic(int tolerance, BlockShape block) {
    struct Case { cv::Size src, dst; };
    const Case cases[] = {{{768, 432}, {1280, 720}}, {{37, 23}, {61, 41}},
                          {{100, 60}, {161, 97}},    {{1280, 720}, {768, 432}}};
    cv::RNG rng(12345);
    bool ok = true;
    for (const Case& cs : cases) {
        GpuBlur5 g(cs.dst.width, cs.dst.height, 3, true, GpuMode::Front, cs.src.width, cs.src.height);
        g.set_block(block);
        cv::Mat in(cs.src, CV_8UC3, g.host_in());   // header over pinned memory
        rng.fill(in, cv::RNG::UNIFORM, 0, 256);
        g.run_sync();
        cv::Mat gpu_resized(cs.dst, CV_8UC3);
        g.download_resized(gpu_resized.data);
        cv::Mat gpu_gray(cs.dst, CV_8UC1, g.host_out());
        const cv::Mat cpu_resized = filters::resize_frame(in, cs.dst.width, cs.dst.height);
        const cv::Mat cpu_gray = filters::apply_gray(filters::apply_blur(cpu_resized));
        DiffStats dr, dg;
        dr.add(cpu_resized, gpu_resized);
        dg.add(cpu_gray, gpu_gray);
        const bool pass = dr.max_abs <= tolerance && dg.max_abs <= tolerance;
        std::printf("  synthetic %4dx%-4d -> %4dx%-4d  resize max=%d diff=%lld/%lld  "
                    "front max=%d diff=%lld/%lld  %s\n",
                    cs.src.width, cs.src.height, cs.dst.width, cs.dst.height,
                    dr.max_abs, dr.differing, dr.elements, dg.max_abs, dg.differing, dg.elements,
                    pass ? "ok" : "FAIL");
        if (!pass) {
            if (dr.max_abs > tolerance) print_first_diffs(cpu_resized, gpu_resized, 5);
            else                        print_first_diffs(cpu_gray, gpu_gray, 5);
            ok = false;
        }
    }
    return ok;
}

// ---- Clahe mode (step 4a) ------------------------------------------------------------

// CLAHE is data-dependent (histogram clipping), so the synthetic test varies the content:
// uniform noise (smoothed by the blur, many full bins), constant (one bin: maximum clipping
// and a non-zero residual), dark low-contrast noise (CCTV-like), binary 0/255.
enum class Content { Uniform, Constant, Dark, Binary };
const char* content_name(Content c) {
    switch (c) {
        case Content::Uniform:  return "uniform";
        case Content::Constant: return "constant";
        case Content::Dark:     return "dark";
        case Content::Binary:   return "binary";
    }
    return "?";
}

// Fills `bgr` (a header over pinned memory) in place; the buffer is never reallocated.
void fill_content(cv::Mat& bgr, Content c, cv::RNG& rng) {
    uint8_t* const data = bgr.data;
    cv::Mat tmp(bgr.size(), bgr.type());
    switch (c) {
        case Content::Uniform:  rng.fill(tmp, cv::RNG::UNIFORM, 0, 256); break;
        case Content::Constant: tmp.setTo(cv::Scalar(77, 77, 77)); break;
        case Content::Dark: {
            cv::Mat f(bgr.size(), CV_32FC3);
            rng.fill(f, cv::RNG::NORMAL, 30, 6);
            f.convertTo(tmp, CV_8U);
            break;
        }
        case Content::Binary:
            rng.fill(tmp, cv::RNG::UNIFORM, 0, 2);
            tmp *= 255;
            break;
    }
    tmp.copyTo(bgr);
    CV_Assert(bgr.data == data);
}

// The three comparisons of one frame (see run_gpu_clahe_check).
struct ClaheDiffs { DiffStats front, chain, iso; };

ClaheDiffs clahe_compare(const cv::Mat& cpu_gray, const cv::Mat& gpu_gray, const cv::Mat& gpu_clahe,
                         const cv::Mat& cpu_clahe) {
    ClaheDiffs d;
    d.front.add(cpu_gray, gpu_gray);
    d.chain.add(cpu_clahe, gpu_clahe);
    d.iso.add(filters::apply_clahe(gpu_gray), gpu_clahe);
    return d;
}

bool clahe_failed(const ClaheDiffs& d, int tolerance) {
    return d.front.max_abs > tolerance || d.chain.max_abs > tolerance || d.iso.max_abs > tolerance;
}

bool clahe_synthetic(int tolerance, BlockShape block) {
    struct Case { cv::Size src, dst; };
    // dst sizes must be divisible by the 8x8 tile grid; 37x23 -> 64x48 gives 8x6 tiles,
    // 100x60 -> 160x96 gives 20x12 tiles; the last case is 1080p from a 0.6x decode.
    const Case cases[] = {{{768, 432}, {1280, 720}},  {{37, 23}, {64, 48}},
                          {{100, 60}, {160, 96}},     {{1280, 720}, {768, 432}},
                          {{1152, 648}, {1920, 1080}}};
    const Content contents[] = {Content::Uniform, Content::Constant, Content::Dark, Content::Binary};
    cv::RNG rng(12345);
    bool ok = true;
    for (const Case& cs : cases) {
        GpuBlur5 g(cs.dst.width, cs.dst.height, 3, true, GpuMode::Clahe, cs.src.width, cs.src.height);
        g.set_block(block);
        cv::Mat in(cs.src, CV_8UC3, g.host_in());              // header over pinned memory
        cv::Mat gpu_clahe(cs.dst, CV_8UC1, g.host_out());
        cv::Mat gpu_gray(cs.dst, CV_8UC1);
        for (Content c : contents) {
            fill_content(in, c, rng);
            g.run_sync();
            g.download_gray(gpu_gray.data);
            const cv::Mat cpu_gray =
                filters::apply_gray(filters::apply_blur(filters::resize_frame(in, cs.dst.width, cs.dst.height)));
            const cv::Mat cpu_clahe = filters::apply_clahe(cpu_gray);
            const ClaheDiffs d = clahe_compare(cpu_gray, gpu_gray, gpu_clahe, cpu_clahe);
            const bool pass = !clahe_failed(d, tolerance);
            std::printf("  synthetic %4dx%-4d -> %4dx%-4d %-8s front max=%d  clahe max=%d diff=%lld/%lld"
                        "  isolated max=%d  %s\n",
                        cs.src.width, cs.src.height, cs.dst.width, cs.dst.height, content_name(c),
                        d.front.max_abs, d.chain.max_abs, d.chain.differing, d.chain.elements,
                        d.iso.max_abs, pass ? "ok" : "FAIL");
            if (!pass) {
                if (d.front.max_abs > tolerance) print_first_diffs(cpu_gray, gpu_gray, 5);
                else                             print_first_diffs(cpu_clahe, gpu_clahe, 5);
                ok = false;
            }
        }
    }
    return ok;
}

// ---- All mode (step 4b) --------------------------------------------------------------

// CPU reference chain and the GPU's intermediates for one frame (all W x H gray).
struct AllFrames { cv::Mat gray, clahe, sobel, final_out; };

AllFrames cpu_all_chain(const cv::Mat& bgr, int w, int h) {
    AllFrames c;
    c.gray = filters::apply_gray(filters::apply_blur(filters::resize_frame(bgr, w, h)));
    c.clahe = filters::apply_clahe(c.gray);
    c.sobel = filters::apply_sobel(c.clahe);
    c.final_out = filters::apply_sharpen(c.sobel);
    return c;
}

// gpu.final_out must already hold the GPU output (host_out); the rest is downloaded.
void download_all(GpuBlur5& g, AllFrames& gpu) {
    g.download_gray(gpu.gray.data);
    g.download_clahe(gpu.clahe.data);
    g.download_sobel(gpu.sobel.data);
}

struct AllDiffs { DiffStats front, clahe, sobel, sobel_iso, final_out, final_iso; };

AllDiffs all_compare(const AllFrames& cpu, const AllFrames& gpu) {
    AllDiffs d;
    d.front.add(cpu.gray, gpu.gray);
    d.clahe.add(cpu.clahe, gpu.clahe);
    d.sobel.add(cpu.sobel, gpu.sobel);
    d.sobel_iso.add(filters::apply_sobel(gpu.clahe), gpu.sobel);
    d.final_out.add(cpu.final_out, gpu.final_out);
    d.final_iso.add(filters::apply_sharpen(gpu.sobel), gpu.final_out);
    return d;
}

int all_max(const AllDiffs& d) {
    return std::max({d.front.max_abs, d.clahe.max_abs, d.sobel.max_abs, d.sobel_iso.max_abs,
                     d.final_out.max_abs, d.final_iso.max_abs});
}

// Print the first differing values of the earliest stage that fails.
void print_all_first_diffs(const AllFrames& cpu, const AllFrames& gpu, const AllDiffs& d, int tol) {
    if (d.front.max_abs > tol)          { std::printf("    stage front:\n"); print_first_diffs(cpu.gray, gpu.gray, 5); }
    else if (d.clahe.max_abs > tol)     { std::printf("    stage clahe:\n"); print_first_diffs(cpu.clahe, gpu.clahe, 5); }
    else if (d.sobel.max_abs > tol)     { std::printf("    stage sobel:\n"); print_first_diffs(cpu.sobel, gpu.sobel, 5); }
    else                                { std::printf("    stage final:\n"); print_first_diffs(cpu.final_out, gpu.final_out, 5); }
}

AllFrames make_gpu_frames(cv::Size sz, uint8_t* host_out) {
    AllFrames g;
    g.gray.create(sz, CV_8UC1);
    g.clahe.create(sz, CV_8UC1);
    g.sobel.create(sz, CV_8UC1);
    g.final_out = cv::Mat(sz, CV_8UC1, host_out);   // pinned GPU output, wrapped
    return g;
}

bool all_synthetic(int tolerance, BlockShape block) {
    struct Case { cv::Size src, dst; };
    // Same size pairs as CLAHE_CHECK (dst divisible by the 8x8 CLAHE grid).
    const Case cases[] = {{{768, 432}, {1280, 720}},  {{37, 23}, {64, 48}},
                          {{100, 60}, {160, 96}},     {{1280, 720}, {768, 432}},
                          {{1152, 648}, {1920, 1080}}};
    const Content contents[] = {Content::Uniform, Content::Constant, Content::Dark, Content::Binary};
    cv::RNG rng(12345);
    bool ok = true;
    for (const Case& cs : cases) {
        GpuBlur5 g(cs.dst.width, cs.dst.height, 3, true, GpuMode::All, cs.src.width, cs.src.height);
        g.set_block(block);
        cv::Mat in(cs.src, CV_8UC3, g.host_in());   // header over pinned memory
        AllFrames gpu = make_gpu_frames(cs.dst, g.host_out());
        for (Content c : contents) {
            fill_content(in, c, rng);
            g.run_sync();
            download_all(g, gpu);
            const AllFrames cpu = cpu_all_chain(in, cs.dst.width, cs.dst.height);
            const AllDiffs d = all_compare(cpu, gpu);
            const bool pass = all_max(d) <= tolerance;
            std::printf("  synthetic %4dx%-4d -> %4dx%-4d %-8s front=%d clahe=%d sobel=%d/%d final=%d/%d"
                        " (max, chain/isolated)  %s\n",
                        cs.src.width, cs.src.height, cs.dst.width, cs.dst.height, content_name(c),
                        d.front.max_abs, d.clahe.max_abs, d.sobel.max_abs, d.sobel_iso.max_abs,
                        d.final_out.max_abs, d.final_iso.max_abs, pass ? "ok" : "FAIL");
            if (!pass) { print_all_first_diffs(cpu, gpu, d, tolerance); ok = false; }
        }
    }
    return ok;
}

}  // namespace

int run_gpu_blur_check(const std::string& input_path, int tolerance, BlockShape block) {
    return run_check(input_path, tolerance, GpuMode::Blur, block, "BLUR_CHECK");
}

int run_gpu_gray_check(const std::string& input_path, int tolerance, BlockShape block) {
    return run_check(input_path, tolerance, GpuMode::BlurGray, block, "GRAY_CHECK");
}

int run_gpu_front_check(const std::string& input_path, int tolerance, BlockShape block) {
    try {
        std::printf("GPU front check: resize -> blur -> gray on the GPU "
                    "(pass rule: max abs diff <= %d for resize and final, block %dx%d)\n",
                    tolerance, block.x, block.y);
        std::printf("[1] Synthetic random images (BGR in)\n");
        const bool synth_ok = front_synthetic(tolerance, block);

        const int W = config::TARGET_WIDTH, H = config::TARGET_HEIGHT;
        cv::VideoCapture cap(input_path);
        cv::Mat frame;
        if (!cap.isOpened() || !cap.read(frame) || frame.empty()) {
            std::fprintf(stderr, "Error: cannot read %s\n", input_path.c_str());
            return 2;
        }
        const cv::Size src = frame.size();
        std::printf("[2] Video frames: %s, %dx%d decoded -> %dx%d on the GPU\n", input_path.c_str(),
                    src.width, src.height, W, H);

        GpuBlur5 g(W, H, 3, true, GpuMode::Front, src.width, src.height);
        g.set_block(block);
        cv::Mat gpu_gray(H, W, CV_8UC1, g.host_out());
        cv::Mat gpu_resized(H, W, CV_8UC3);

        DiffStats tr, tg;
        std::vector<double> cpu_ms, h2d_ms, rs_ms, kern_ms, d2h_ms, wall_ms;
        int frames = 0, failing_frames = 0;
        do {
            CV_Assert(frame.type() == CV_8UC3 && frame.size() == src && frame.isContinuous());
            std::memcpy(g.host_in(), frame.data, g.in_bytes());   // decoded frame -> pinned input

            const auto c0 = std::chrono::steady_clock::now();
            const cv::Mat cpu_resized = filters::resize_frame(frame, W, H);
            const cv::Mat cpu_gray = filters::apply_gray(filters::apply_blur(cpu_resized));
            const auto c1 = std::chrono::steady_clock::now();
            const GpuBlurTimings t = g.run_sync();
            g.download_resized(gpu_resized.data);   // check only; not part of the timings

            DiffStats dr, dg;
            dr.add(cpu_resized, gpu_resized);
            dg.add(cpu_gray, gpu_gray);
            if (dr.max_abs > tolerance || dg.max_abs > tolerance) {
                if (failing_frames == 0) {
                    std::printf("  first failing frame: %d (resize max=%d, front max=%d)\n",
                                frames, dr.max_abs, dg.max_abs);
                    if (dr.max_abs > tolerance) print_first_diffs(cpu_resized, gpu_resized, 5);
                    else                        print_first_diffs(cpu_gray, gpu_gray, 5);
                }
                ++failing_frames;
            }
            tr.merge(dr);
            tg.merge(dg);
            cpu_ms.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
            h2d_ms.push_back(t.h2d_ms);   rs_ms.push_back(t.resize_ms);
            kern_ms.push_back(t.kernel_ms); d2h_ms.push_back(t.d2h_ms);
            wall_ms.push_back(t.wall_ms);
            ++frames;
        } while (cap.read(frame) && !frame.empty());

        auto stats = [](const char* name, const DiffStats& d) {
            std::printf("  %-7s max abs diff %d, differing %lld / %lld (%.6f%%), mean abs %.6f\n",
                        name, d.max_abs, d.differing, d.elements,
                        d.elements ? 100.0 * d.differing / d.elements : 0.0,
                        d.elements ? d.sum_abs / d.elements : 0.0);
        };
        const bool video_ok = frames > 0 && failing_frames == 0;
        std::printf("  frames compared:      %d (container says %d)\n", frames,
                    static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)));
        stats("resize:", tr);
        stats("front:", tg);
        std::printf("  failing frames:       %d\n", failing_frames);
        std::printf("[3] Per-frame medians (GPU parts = CUDA events; GPU wall = host clock)\n");
        std::printf("  CPU resize+blur+gray: %.3f ms (1 thread)\n", median(cpu_ms));
        std::printf("  GPU H2D:              %.3f ms\n", median(h2d_ms));
        std::printf("  GPU resize kernel:    %.3f ms\n", median(rs_ms));
        std::printf("  GPU blur+gray kernels:%.3f ms\n", median(kern_ms));
        std::printf("  GPU D2H:              %.3f ms\n", median(d2h_ms));
        std::printf("  GPU wall total:       %.3f ms\n", median(wall_ms));

        const bool ok = synth_ok && video_ok;
        std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FRONT_CHECK error: %s\n", e.what());
        return 2;
    }
}

int run_gpu_clahe_check(const std::string& input_path, int tolerance, BlockShape block) {
    try {
        std::printf("GPU clahe check: resize -> blur -> gray -> CLAHE (clip %.1f, %dx%d tiles) on the GPU\n"
                    "(pass rule: max abs diff <= %d for front, clahe and isolated clahe, block %dx%d;"
                    " the CLAHE LUT kernel always uses 256-thread blocks)\n",
                    config::CLAHE_CLIP_LIMIT, config::CLAHE_TILES, config::CLAHE_TILES, tolerance,
                    block.x, block.y);
        std::printf("[1] Synthetic images (BGR in; 4 contents per size)\n");
        const bool synth_ok = clahe_synthetic(tolerance, block);

        const int W = config::TARGET_WIDTH, H = config::TARGET_HEIGHT;
        cv::VideoCapture cap(input_path);
        cv::Mat frame;
        if (!cap.isOpened() || !cap.read(frame) || frame.empty()) {
            std::fprintf(stderr, "Error: cannot read %s\n", input_path.c_str());
            return 2;
        }
        const cv::Size src = frame.size();
        std::printf("[2] Video frames: %s, %dx%d decoded -> %dx%d on the GPU\n", input_path.c_str(),
                    src.width, src.height, W, H);

        GpuBlur5 g(W, H, 3, true, GpuMode::Clahe, src.width, src.height);
        g.set_block(block);
        cv::Mat gpu_clahe(H, W, CV_8UC1, g.host_out());
        cv::Mat gpu_gray(H, W, CV_8UC1);

        DiffStats tf, tc, ti;
        std::vector<double> cpu_front_ms, cpu_clahe_ms, h2d_ms, rs_ms, kern_ms, clahe_ms, d2h_ms, wall_ms;
        int frames = 0, failing_frames = 0;
        do {
            CV_Assert(frame.type() == CV_8UC3 && frame.size() == src && frame.isContinuous());
            std::memcpy(g.host_in(), frame.data, g.in_bytes());   // decoded frame -> pinned input

            const auto c0 = std::chrono::steady_clock::now();
            const cv::Mat cpu_gray = filters::apply_gray(filters::apply_blur(filters::resize_frame(frame, W, H)));
            const auto c1 = std::chrono::steady_clock::now();
            const cv::Mat cpu_clahe = filters::apply_clahe(cpu_gray);
            const auto c2 = std::chrono::steady_clock::now();
            const GpuBlurTimings t = g.run_sync();
            g.download_gray(gpu_gray.data);   // check only; not part of the timings

            const ClaheDiffs d = clahe_compare(cpu_gray, gpu_gray, gpu_clahe, cpu_clahe);
            if (clahe_failed(d, tolerance)) {
                if (failing_frames == 0) {
                    std::printf("  first failing frame: %d (front max=%d, clahe max=%d, isolated max=%d)\n",
                                frames, d.front.max_abs, d.chain.max_abs, d.iso.max_abs);
                    if (d.front.max_abs > tolerance) print_first_diffs(cpu_gray, gpu_gray, 5);
                    else                             print_first_diffs(cpu_clahe, gpu_clahe, 5);
                }
                ++failing_frames;
            }
            tf.merge(d.front);
            tc.merge(d.chain);
            ti.merge(d.iso);
            cpu_front_ms.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
            cpu_clahe_ms.push_back(std::chrono::duration<double, std::milli>(c2 - c1).count());
            h2d_ms.push_back(t.h2d_ms);     rs_ms.push_back(t.resize_ms);
            kern_ms.push_back(t.kernel_ms); clahe_ms.push_back(t.clahe_ms);
            d2h_ms.push_back(t.d2h_ms);     wall_ms.push_back(t.wall_ms);
            ++frames;
        } while (cap.read(frame) && !frame.empty());

        auto stats = [](const char* name, const DiffStats& d) {
            std::printf("  %-9s max abs diff %d, differing %lld / %lld (%.6f%%), mean abs %.6f\n",
                        name, d.max_abs, d.differing, d.elements,
                        d.elements ? 100.0 * d.differing / d.elements : 0.0,
                        d.elements ? d.sum_abs / d.elements : 0.0);
        };
        const bool video_ok = frames > 0 && failing_frames == 0;
        std::printf("  frames compared:      %d (container says %d)\n", frames,
                    static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)));
        stats("front:", tf);
        stats("clahe:", tc);
        stats("isolated:", ti);
        std::printf("  failing frames:       %d\n", failing_frames);
        std::printf("[3] Per-frame medians (GPU parts = CUDA events; GPU wall = host clock)\n");
        std::printf("  CPU resize+blur+gray: %.3f ms (1 thread)\n", median(cpu_front_ms));
        std::printf("  CPU CLAHE:            %.3f ms (1 thread)\n", median(cpu_clahe_ms));
        std::printf("  GPU H2D:              %.3f ms\n", median(h2d_ms));
        std::printf("  GPU resize kernel:    %.3f ms\n", median(rs_ms));
        std::printf("  GPU blur+gray kernels:%.3f ms\n", median(kern_ms));
        std::printf("  GPU CLAHE kernels:    %.3f ms (LUT + interpolation)\n", median(clahe_ms));
        std::printf("  GPU D2H:              %.3f ms\n", median(d2h_ms));
        std::printf("  GPU wall total:       %.3f ms\n", median(wall_ms));

        const bool ok = synth_ok && video_ok;
        std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CLAHE_CHECK error: %s\n", e.what());
        return 2;
    }
}

int run_gpu_all_check(const std::string& input_path, int tolerance, BlockShape block) {
    try {
        std::printf("GPU all check: resize -> blur -> gray -> CLAHE -> Sobel -> sharpen on the GPU\n"
                    "(pass rule: max abs diff <= %d at every stage boundary, chain and isolated;"
                    " block %dx%d; the CLAHE LUT kernel always uses 256-thread blocks)\n",
                    tolerance, block.x, block.y);
        std::printf("[1] Synthetic images (BGR in; 4 contents per size)\n");
        const bool synth_ok = all_synthetic(tolerance, block);

        const int W = config::TARGET_WIDTH, H = config::TARGET_HEIGHT;
        cv::VideoCapture cap(input_path);
        cv::Mat frame;
        if (!cap.isOpened() || !cap.read(frame) || frame.empty()) {
            std::fprintf(stderr, "Error: cannot read %s\n", input_path.c_str());
            return 2;
        }
        const cv::Size src = frame.size();
        std::printf("[2] Video frames: %s, %dx%d decoded -> %dx%d on the GPU\n", input_path.c_str(),
                    src.width, src.height, W, H);

        GpuBlur5 g(W, H, 3, true, GpuMode::All, src.width, src.height);
        g.set_block(block);
        AllFrames gpu = make_gpu_frames({W, H}, g.host_out());

        AllDiffs total;
        std::vector<double> cpu_ms, cpu_tail_ms, h2d_ms, rs_ms, kern_ms, clahe_ms, sobel_ms, sharpen_ms,
                            d2h_ms, wall_ms;
        int frames = 0, failing_frames = 0;
        do {
            CV_Assert(frame.type() == CV_8UC3 && frame.size() == src && frame.isContinuous());
            std::memcpy(g.host_in(), frame.data, g.in_bytes());   // decoded frame -> pinned input

            const auto c0 = std::chrono::steady_clock::now();
            const AllFrames cpu = cpu_all_chain(frame, W, H);
            const auto c1 = std::chrono::steady_clock::now();
            const GpuBlurTimings t = g.run_sync();
            download_all(g, gpu);   // check only; not part of the timings

            const AllDiffs d = all_compare(cpu, gpu);
            if (all_max(d) > tolerance) {
                if (failing_frames == 0) {
                    std::printf("  first failing frame: %d (front=%d clahe=%d sobel=%d/%d final=%d/%d)\n",
                                frames, d.front.max_abs, d.clahe.max_abs, d.sobel.max_abs,
                                d.sobel_iso.max_abs, d.final_out.max_abs, d.final_iso.max_abs);
                    print_all_first_diffs(cpu, gpu, d, tolerance);
                }
                ++failing_frames;
            }
            total.front.merge(d.front);         total.clahe.merge(d.clahe);
            total.sobel.merge(d.sobel);         total.sobel_iso.merge(d.sobel_iso);
            total.final_out.merge(d.final_out); total.final_iso.merge(d.final_iso);

            // CPU time of Sobel + sharpen alone, for comparison with the two new kernels.
            const auto s0 = std::chrono::steady_clock::now();
            const cv::Mat tail = filters::apply_sharpen(filters::apply_sobel(cpu.clahe));
            const auto s1 = std::chrono::steady_clock::now();
            CV_Assert(tail.size() == cpu.final_out.size());

            cpu_ms.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
            cpu_tail_ms.push_back(std::chrono::duration<double, std::milli>(s1 - s0).count());
            h2d_ms.push_back(t.h2d_ms);       rs_ms.push_back(t.resize_ms);
            kern_ms.push_back(t.kernel_ms);   clahe_ms.push_back(t.clahe_ms);
            sobel_ms.push_back(t.sobel_ms);   sharpen_ms.push_back(t.sharpen_ms);
            d2h_ms.push_back(t.d2h_ms);       wall_ms.push_back(t.wall_ms);
            ++frames;
        } while (cap.read(frame) && !frame.empty());

        auto stats = [](const char* name, const DiffStats& d) {
            std::printf("  %-15s max abs diff %d, differing %lld / %lld (%.6f%%)\n",
                        name, d.max_abs, d.differing, d.elements,
                        d.elements ? 100.0 * d.differing / d.elements : 0.0);
        };
        const bool video_ok = frames > 0 && failing_frames == 0;
        std::printf("  frames compared:      %d (container says %d)\n", frames,
                    static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)));
        stats("front:", total.front);
        stats("clahe:", total.clahe);
        stats("sobel:", total.sobel);
        stats("sobel isolated:", total.sobel_iso);
        stats("final:", total.final_out);
        stats("final isolated:", total.final_iso);
        std::printf("  failing frames:       %d\n", failing_frames);
        std::printf("[3] Per-frame medians (GPU parts = CUDA events; GPU wall = host clock)\n");
        std::printf("  CPU whole chain:      %.3f ms (1 thread)\n", median(cpu_ms));
        std::printf("  CPU Sobel+sharpen:    %.3f ms (1 thread)\n", median(cpu_tail_ms));
        std::printf("  GPU H2D:              %.3f ms\n", median(h2d_ms));
        std::printf("  GPU resize kernel:    %.3f ms\n", median(rs_ms));
        std::printf("  GPU blur+gray kernels:%.3f ms\n", median(kern_ms));
        std::printf("  GPU CLAHE kernels:    %.3f ms\n", median(clahe_ms));
        std::printf("  GPU Sobel kernel:     %.3f ms\n", median(sobel_ms));
        std::printf("  GPU sharpen kernel:   %.3f ms\n", median(sharpen_ms));
        std::printf("  GPU D2H:              %.3f ms\n", median(d2h_ms));
        std::printf("  GPU wall total:       %.3f ms\n", median(wall_ms));

        const bool ok = synth_ok && video_ok;
        std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ALL_CHECK error: %s\n", e.what());
        return 2;
    }
}