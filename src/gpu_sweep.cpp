// A9 pre-study (GPU_SWEEP): GPU-only configuration sweep. Measures how GPU throughput
// depends on GPU mode, resolution, stream count and thread-block shape. Not an algorithm.
// Submission model = GPU_STREAM_BENCH: one host thread, frame i -> stream i % S; each stream
// has its own pinned input/output pair, reused only after that stream's previous frame finished.
//
// Modes: blur, blurgray, front, clahe, all (clahe/all added for the pre-study re-run).
// Content: random = fixed-seed uniform noise (fine for the data-independent kernels);
// video = real frames, evenly spaced over the video, resized on the CPU to the slot's input
// size (needed for CLAHE, whose work depends on the histogram). Each slot gets its own image.
#include "gpu_sweep.hpp"
#include "gpu_blur.hpp"
#include "filters.hpp"
#include "config.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double median_of(std::vector<double> v) {   // upper median, same as GPU_STREAM_BENCH
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Res { int w, h; std::string name; };

struct FileCloser { void operator()(std::FILE* f) const { if (f) std::fclose(f); } };

struct SweepConfig {
    std::vector<GpuMode> modes{GpuMode::Blur, GpuMode::BlurGray, GpuMode::Front};
    std::vector<Res> res{{1280, 720, "720p"}};
    std::vector<int> streams{1, 2, 4, 8, 16};
    std::vector<BlockShape> blocks{BlockShape{}};
    int frames = 200;
    int reps = 5;
    int warmup = 10;          // untimed frames before every measurement (keeps PCIe at Gen4)
    double src_scale = 0.6;   // resizing modes: decoded size = working size * src_scale (real video 768/1280)
    bool video_content = false;                  // content=video: real frames instead of noise
    std::string video = "../videos/input.mp4";   // used when content=video
    std::string out;          // CSV path; default ../results/gpu_sweep_<timestamp>.csv
};

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> parts;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) parts.push_back(item);
    return parts;
}

int to_int(const std::string& key, const std::string& v, int min_value) {
    size_t pos = std::string::npos;
    int x = 0;
    try { x = std::stoi(v, &pos); } catch (const std::exception&) { pos = std::string::npos; }
    if (v.empty() || pos != v.size() || x < min_value)
        throw std::invalid_argument("GPU_SWEEP: bad value '" + v + "' for " + key);
    return x;
}

double to_double(const std::string& key, const std::string& v, double lo, double hi) {
    size_t pos = std::string::npos;
    double x = 0.0;
    try { x = std::stod(v, &pos); } catch (const std::exception&) { pos = std::string::npos; }
    if (v.empty() || pos != v.size() || !(x > lo && x <= hi))
        throw std::invalid_argument("GPU_SWEEP: bad value '" + v + "' for " + key);
    return x;
}

bool parse_res(const std::string& s, Res& r) {
    if (s == "480p")                { r = {640, 480, s};      return true; }
    if (s == "720p")                { r = {1280, 720, s};     return true; }
    if (s == "1080p")               { r = {1920, 1080, s};    return true; }
    if (s == "4k" || s == "2160p")  { r = {3840, 2160, "4k"}; return true; }
    int w = 0, h = 0;
    char sep = 0, extra = 0;
    if (std::sscanf(s.c_str(), "%d%c%d%c", &w, &sep, &h, &extra) == 3 &&
        (sep == 'x' || sep == 'X') && w >= 3 && h >= 3) {
        r = {w, h, s};
        return true;
    }
    return false;
}

SweepConfig parse_config(const std::vector<std::string>& args) {
    SweepConfig c;
    for (const std::string& a : args) {
        const size_t eq = a.find('=');
        if (eq == std::string::npos || eq == 0)
            throw std::invalid_argument("GPU_SWEEP: expected key=value, got '" + a + "'");
        const std::string key = a.substr(0, eq), val = a.substr(eq + 1);
        const std::vector<std::string> items = split(val, ',');
        if (items.empty()) throw std::invalid_argument("GPU_SWEEP: empty value for " + key);

        if (key == "mode") {
            c.modes.clear();
            for (const auto& it : items) {
                GpuMode m = GpuMode::Blur;
                if (!parse_gpu_mode(it, m))
                    throw std::invalid_argument("GPU_SWEEP: unknown mode '" + it + "'");
                c.modes.push_back(m);
            }
        } else if (key == "res") {
            c.res.clear();
            for (const auto& it : items) {
                Res r{0, 0, ""};
                if (!parse_res(it, r))
                    throw std::invalid_argument("GPU_SWEEP: bad resolution '" + it +
                                                "' (480p, 720p, 1080p, 4k or WxH)");
                c.res.push_back(r);
            }
        } else if (key == "streams") {
            c.streams.clear();
            for (const auto& it : items) c.streams.push_back(to_int(key, it, 1));
            std::sort(c.streams.begin(), c.streams.end());
            c.streams.erase(std::unique(c.streams.begin(), c.streams.end()), c.streams.end());
        } else if (key == "block") {
            c.blocks.clear();
            for (const auto& it : items) {
                BlockShape b;
                if (!parse_block_shape(it, b))
                    throw std::invalid_argument("GPU_SWEEP: bad block '" + it + "'");
                if ((b.x * b.y) % 32 != 0)
                    throw std::invalid_argument("GPU_SWEEP: block '" + it +
                                                "' is not a multiple of 32 threads (warp size)");
                c.blocks.push_back(b);
            }
        } else if (key == "content") {
            if (val == "random")      c.video_content = false;
            else if (val == "video")  c.video_content = true;
            else throw std::invalid_argument("GPU_SWEEP: content must be random or video");
        }
        else if (key == "video")       c.video = val;
        else if (key == "frames")      c.frames = to_int(key, val, 1);
        else if (key == "reps")        c.reps = to_int(key, val, 1);
        else if (key == "warmup")      c.warmup = to_int(key, val, 0);
        else if (key == "src_scale")   c.src_scale = to_double(key, val, 0.0, 4.0);
        else if (key == "out")         c.out = val;
        else throw std::invalid_argument("GPU_SWEEP: unknown key '" + key + "'");
    }
    return c;
}

std::string timestamp() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y%m%d_%H%M%S", &tm);
    return buf;
}

// Per-slot bytes. in/out are checked against GpuBlur5::in_bytes()/out_bytes(); the VRAM
// figure is an estimate from the GpuBlur5 allocation list (clahe/all terms from the step 4
// documentation) - vram_slot_meas (cudaMemGetInfo) is authoritative (Finding 36b).
struct SlotBytes { size_t in, out, vram, pinned; };
SlotBytes slot_bytes(GpuMode m, int w, int h, int sw, int sh) {
    const size_t px   = static_cast<size_t>(w) * h;
    const size_t work = px * 3;
    const bool resizes = gpu_mode_resizes(m);
    const size_t in   = resizes ? static_cast<size_t>(sw) * sh * 3 : work;
    const size_t out  = (m == GpuMode::Blur) ? work : px;
    size_t vram = work + 2 * work + out;                                   // d_in, d_tmp (u16), d_out
    if (resizes) vram += in + 16 * (static_cast<size_t>(w) + h);           // d_src, x/y tables (int4)
    if (gpu_mode_clahe(m))
        vram += px + 64 * 256 + 16 * (static_cast<size_t>(w) + h);         // d_clahe, 64 LUTs, ClaheAxis tables
    if (gpu_mode_all(m)) vram += 2 * px;                                    // d_sobel, d_final
    return {in, out, vram, in + out};
}

// CPU reference for one input frame: the same filters chain as the pipelines, cut at the
// GPU mode's last stage (every mode is a prefix of the chain).
cv::Mat cpu_reference(const cv::Mat& in, GpuMode m, int w, int h) {
    cv::Mat x = gpu_mode_resizes(m) ? filters::resize_frame(in, w, h) : in;
    x = filters::apply_blur(x);
    if (m == GpuMode::Blur) return x;
    x = filters::apply_gray(x);
    if (!gpu_mode_clahe(m)) return x;
    x = filters::apply_clahe(x);
    if (!gpu_mode_all(m)) return x;
    return filters::apply_sharpen(filters::apply_sobel(x));
}

// n frames evenly spaced over the video (decoded size, BGR); duplicates if n > frame count.
std::vector<cv::Mat> load_video_frames(const std::string& path, int n) {
    cv::VideoCapture cap(path);
    if (!cap.isOpened()) throw std::runtime_error("GPU_SWEEP: cannot open video " + path);
    const int total = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    if (total < 1) throw std::runtime_error("GPU_SWEEP: video reports no frames: " + path);
    std::vector<int> want;
    for (int i = 0; i < n; ++i)
        want.push_back(n == 1 ? 0 : static_cast<int>(std::lround(
                                        static_cast<double>(i) * (total - 1) / (n - 1))));
    std::vector<cv::Mat> frames;
    cv::Mat f;
    size_t next = 0;
    for (int idx = 0; next < want.size() && cap.read(f) && !f.empty(); ++idx)
        while (next < want.size() && want[next] == idx) { frames.push_back(f.clone()); ++next; }
    if (frames.size() != want.size())
        throw std::runtime_error("GPU_SWEEP: video has fewer frames than its header reports");
    return frames;
}

struct Run { double wall_ms, h2d, rs, kern, d2h, cl, sb, sp; };   // event fields = per-run medians

// n frames round-robin over the first S slots (GPU_STREAM_BENCH loop).
Run run_frames(std::vector<std::unique_ptr<GpuBlur5>>& slots,
               std::vector<std::unique_ptr<PinnedBuffer>>& hin,
               std::vector<std::unique_ptr<PinnedBuffer>>& hout, int S, int n) {
    std::vector<char> busy(static_cast<size_t>(S), 0);
    std::vector<double> h2d, rs, kern, d2h, cl, sb, sp;
    h2d.reserve(n); rs.reserve(n); kern.reserve(n); d2h.reserve(n);
    cl.reserve(n); sb.reserve(n); sp.reserve(n);
    auto collect = [&](const GpuBlurTimings& t) {
        h2d.push_back(t.h2d_ms); rs.push_back(t.resize_ms);
        kern.push_back(t.kernel_ms); d2h.push_back(t.d2h_ms);
        cl.push_back(t.clahe_ms); sb.push_back(t.sobel_ms); sp.push_back(t.sharpen_ms);
    };
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) {
        const int s = i % S;
        if (busy[s]) collect(slots[s]->wait());   // stream s free again
        slots[s]->enqueue(hin[s]->data(), hout[s]->data());
        busy[s] = 1;
    }
    for (int s = 0; s < S; ++s)
        if (busy[s]) collect(slots[s]->wait());
    const double wall = ms_since(t0);
    return {wall, median_of(h2d), median_of(rs), median_of(kern), median_of(d2h),
            median_of(cl), median_of(sb), median_of(sp)};
}

// 26 original columns + 4 appended (clahe/sobel/sharpen medians, content), so older
// analysis keeps its column positions.
const char* kCsvHeader =
    "mode,w,h,src_w,src_h,streams,block_x,block_y,frames,rep,wall_ms,ms_per_frame,fps,gbps,"
    "h2d_med,resize_med,kern_med,d2h_med,in_bytes,out_bytes,vram_slot_calc,vram_slot_meas,"
    "pinned_slot,setup_ms,exact,status,clahe_med,sobel_med,sharpen_med,content\n";

// One CSV row (30 columns). run == nullptr, vram_meas < 0, setup_ms < 0, exact < 0 -> empty.
void write_row(std::FILE* f, GpuMode m, int w, int h, int sw, int sh, int S, BlockShape blk,
               int frames, int rep, const Run* run, const SlotBytes& b, long long vram_meas,
               double setup_ms, int exact, const char* status, const char* content) {
    std::fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,", gpu_mode_name(m), w, h, sw, sh, S,
                 blk.x, blk.y, frames, rep);
    if (run) {
        const double mpf  = run->wall_ms / frames;
        const double gbps = static_cast<double>(b.in + b.out) * frames / (run->wall_ms * 1e-3) / 1e9;
        std::fprintf(f, "%.3f,%.4f,%.1f,%.3f,%.4f,%.4f,%.4f,%.4f,", run->wall_ms, mpf,
                     1000.0 / mpf, gbps, run->h2d, run->rs, run->kern, run->d2h);
    } else {
        std::fprintf(f, ",,,,,,,,");
    }
    std::fprintf(f, "%zu,%zu,%zu,", b.in, b.out, b.vram);
    if (vram_meas >= 0) std::fprintf(f, "%lld,", vram_meas); else std::fprintf(f, ",");
    std::fprintf(f, "%zu,", b.pinned);
    if (setup_ms >= 0) std::fprintf(f, "%.1f,", setup_ms); else std::fprintf(f, ",");
    if (exact >= 0) std::fprintf(f, "%d,", exact); else std::fprintf(f, ",");
    std::fprintf(f, "%s,", status);
    if (run) std::fprintf(f, "%.4f,%.4f,%.4f,", run->cl, run->sb, run->sp);
    else     std::fprintf(f, ",,,");
    std::fprintf(f, "%s\n", content);
}

}  // namespace

int run_gpu_sweep(const std::vector<std::string>& args) {
    SweepConfig c = parse_config(args);
    if (c.out.empty()) c.out = "../results/gpu_sweep_" + timestamp() + ".csv";
    const char* content = c.video_content ? "video" : "random";

    size_t free_b = 0, total_b = 0;
    gpu_mem_info(free_b, total_b);   // creates the CUDA context before anything is measured

    // Real frames are loaded once (one per slot of the largest S), resized per group below.
    std::vector<cv::Mat> frames;
    if (c.video_content) frames = load_video_frames(c.video, c.streams.back());

    std::FILE* csv = std::fopen(c.out.c_str(), "w");
    if (!csv) throw std::runtime_error("GPU_SWEEP: cannot write " + c.out);
    std::unique_ptr<std::FILE, FileCloser> csv_guard(csv);    
    std::fputs(kCsvHeader, csv);

    std::printf("GPU_SWEEP (A9 pre-study): GPU only, one host thread, frame i -> stream i %% S\n");
    std::printf("frames=%d reps=%d warmup=%d src_scale=%.3f content=%s; VRAM free %.0f / %.0f MB\n",
                c.frames, c.reps, c.warmup, c.src_scale, content, free_b / 1e6, total_b / 1e6);
    if (c.video_content)
        std::printf("video: %s (%zu frames loaded, %dx%d)\n", c.video.c_str(), frames.size(),
                    frames[0].cols, frames[0].rows);
    for (GpuMode m : c.modes)
        if (gpu_mode_clahe(m) && !c.video_content)
            std::printf("WARNING: mode %s with content=random: CLAHE timing depends on the "
                        "histogram; use content=video for representative numbers\n",
                        gpu_mode_name(m));
    std::printf("CSV: %s\n", c.out.c_str());

    constexpr size_t kVramMargin = 256ull << 20;   // left free for the driver / other users
    constexpr size_t kPinnedCap  = 2ull << 30;     // total pinned host memory per group
    int failures = 0;

    for (GpuMode mode : c.modes) {
        for (const Res& r : c.res) {
            const bool resizes = gpu_mode_resizes(mode);
            const int W = r.w, H = r.h;
            const int SW = resizes ? std::max(1, static_cast<int>(std::lround(W * c.src_scale))) : W;
            const int SH = resizes ? std::max(1, static_cast<int>(std::lround(H * c.src_scale))) : H;
            const SlotBytes b = slot_bytes(mode, W, H, SW, SH);

            // ---- CLAHE modes need sizes divisible by the tile grid (no padding, decision D4)
            if (gpu_mode_clahe(mode) &&
                (W % config::CLAHE_TILES != 0 || H % config::CLAHE_TILES != 0)) {
                std::printf("  %s %s: skipped_tiles (%dx%d not divisible by %d)\n",
                            gpu_mode_name(mode), r.name.c_str(), W, H, config::CLAHE_TILES);
                for (int S : c.streams)
                    for (const BlockShape& blk : c.blocks)
                        write_row(csv, mode, W, H, SW, SH, S, blk, c.frames, 0, nullptr, b, -1,
                                  -1.0, -1, "skipped_tiles", content);
                continue;
            }

            // ---- feasibility per stream count
            size_t free_before = 0, tot = 0;
            gpu_mem_info(free_before, tot);
            std::vector<int> run_s;
            for (int S : c.streams) {
                const size_t need_vram = static_cast<size_t>(S) * b.vram / 10 * 11 + kVramMargin;
                const bool vram_ok = need_vram <= free_before;
                const bool pin_ok  = static_cast<size_t>(S) * b.pinned <= kPinnedCap;
                if (vram_ok && pin_ok) { run_s.push_back(S); continue; }
                const char* why = vram_ok ? "skipped_pinned" : "skipped_vram";
                std::printf("  %s %s S=%d: %s\n", gpu_mode_name(mode), r.name.c_str(), S, why);
                for (const BlockShape& blk : c.blocks)
                    write_row(csv, mode, W, H, SW, SH, S, blk, c.frames, 0, nullptr, b, -1, -1.0,
                              -1, why, content);
            }
            if (run_s.empty()) continue;
            const int smax = run_s.back();   // streams list is sorted

            std::printf("\nrunning %s %s (%dx%d", gpu_mode_name(mode), r.name.c_str(), W, H);
            if (resizes) std::printf(", src %dx%d", SW, SH);
            std::printf("): %zu stream counts x %zu blocks x %d reps\n",
                        run_s.size(), c.blocks.size(), c.reps);
            std::fflush(stdout);

            // ---- setup: slots + pinned pairs (timed), measured VRAM per slot
            const auto t_setup = Clock::now();
            std::vector<std::unique_ptr<GpuBlur5>> slots;
            std::vector<std::unique_ptr<PinnedBuffer>> hin, hout;
            for (int s = 0; s < smax; ++s) {
                slots.push_back(std::make_unique<GpuBlur5>(W, H, 3, false, mode, SW, SH));
                hin.push_back(std::make_unique<PinnedBuffer>(b.in));
                hout.push_back(std::make_unique<PinnedBuffer>(b.out));
            }
            const double setup_ms = ms_since(t_setup);
            size_t free_after = 0;
            gpu_mem_info(free_after, tot);
            const long long vram_meas = free_before > free_after
                ? static_cast<long long>((free_before - free_after) / static_cast<size_t>(smax)) : 0;
            if (slots[0]->in_bytes() != b.in || slots[0]->out_bytes() != b.out)
                throw std::logic_error("GPU_SWEEP: slot byte sizes differ from slot_bytes()");

            // ---- input content, one image per slot (outside setup timing)
            for (int s = 0; s < smax; ++s) {
                cv::Mat m(SH, SW, CV_8UC3, hin[s]->data());
                if (c.video_content) {
                    const cv::Mat& f = frames[static_cast<size_t>(s) % frames.size()];
                    if (f.cols == SW && f.rows == SH) f.copyTo(m);
                    else cv::resize(f, m, m.size(), 0, 0, cv::INTER_LINEAR);
                    CV_Assert(m.data == hin[s]->data());   // written in place, not reallocated
                } else {
                    cv::RNG rng(12345 + s);   // fixed-seed random content
                    rng.fill(m, cv::RNG::UNIFORM, 0, 256);
                }
            }

            // ---- exactness: every slot (different content) x every block vs CPU reference
            const int out_type = CV_MAKETYPE(CV_8U, gpu_out_channels(mode));
            std::vector<int> exact(c.blocks.size(), 1);
            for (int s = 0; s < smax; ++s) {
                const cv::Mat in_s(SH, SW, CV_8UC3, hin[s]->data());
                const cv::Mat ref = cpu_reference(in_s, mode, W, H);
                for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
                    slots[s]->set_block(c.blocks[bi]);
                    std::memset(hout[s]->data(), 0, b.out);   // a stale result cannot pass
                    slots[s]->run_sync(hin[s]->data(), hout[s]->data());
                    const cv::Mat got(H, W, out_type, hout[s]->data());
                    cv::Mat diff;
                    cv::absdiff(ref, got, diff);
                    const int n = cv::countNonZero(diff.reshape(1));
                    if (n != 0) {
                        if (exact[bi]) ++failures;
                        exact[bi] = 0;
                        std::printf("  FAIL exactness: %s %s slot %d block %dx%d, %d differing values\n",
                                    gpu_mode_name(mode), r.name.c_str(), s, c.blocks[bi].x,
                                    c.blocks[bi].y, n);
                    }
                }
            }

            // ---- interleaved measurements: rep -> S -> block
            std::vector<std::vector<std::vector<Run>>> runs(
                run_s.size(), std::vector<std::vector<Run>>(c.blocks.size()));
            for (int rep = 1; rep <= c.reps; ++rep) {
                for (size_t si = 0; si < run_s.size(); ++si) {
                    const int S = run_s[si];
                    for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
                        for (auto& sl : slots) sl->set_block(c.blocks[bi]);
                        if (c.warmup > 0) run_frames(slots, hin, hout, S, c.warmup);
                        const Run run = run_frames(slots, hin, hout, S, c.frames);
                        runs[si][bi].push_back(run);
                        write_row(csv, mode, W, H, SW, SH, S, c.blocks[bi], c.frames, rep, &run,
                                  b, vram_meas, setup_ms, exact[bi], "ok", content);
                    }
                }
                std::printf("  rep %d/%d done\n", rep, c.reps);
                std::fflush(stdout);
            }
            std::fflush(csv);

            // ---- group summary
            std::printf("=== %s %s %dx%d", gpu_mode_name(mode), r.name.c_str(), W, H);
            if (resizes) std::printf(" (src %dx%d)", SW, SH);
            std::printf(" content=%s ===\n  per slot: VRAM %.1f MB calc / %.1f MB measured, pinned %.1f MB, "
                        "PCIe %.2f MB/frame; setup of %d slots %.0f ms\n",
                        content, b.vram / 1e6, vram_meas / 1e6, b.pinned / 1e6, (b.in + b.out) / 1e6,
                        smax, setup_ms);
            std::printf("  %7s %7s | %8s %8s %8s | %8s | %6s | %6s | %6s %6s %6s %6s %6s %6s %6s | %s\n",
                        "streams", "block", "ms/frame", "min", "max", "frames/s", "vs S=1", "GB/s",
                        "H2D", "resize", "kern", "CLAHE", "Sobel", "sharp", "D2H", "exact");
            const auto s1 = std::find(run_s.begin(), run_s.end(), 1);
            for (size_t si = 0; si < run_s.size(); ++si) {
                for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
                    std::vector<double> mpf, h2d, rs, kern, cl, sb, sp, d2h;
                    for (const Run& x : runs[si][bi]) {
                        mpf.push_back(x.wall_ms / c.frames);
                        h2d.push_back(x.h2d); rs.push_back(x.rs); kern.push_back(x.kern);
                        cl.push_back(x.cl); sb.push_back(x.sb); sp.push_back(x.sp);
                        d2h.push_back(x.d2h);
                    }
                    const double med = median_of(mpf);
                    const double mn = *std::min_element(mpf.begin(), mpf.end());
                    const double mx = *std::max_element(mpf.begin(), mpf.end());
                    char vs[32] = "-";
                    if (s1 != run_s.end()) {
                        std::vector<double> base;
                        for (const Run& x : runs[static_cast<size_t>(s1 - run_s.begin())][bi])
                            base.push_back(x.wall_ms / c.frames);
                        std::snprintf(vs, sizeof vs, "%.2fx", median_of(base) / med);
                    }
                    char blk[32];
                    std::snprintf(blk, sizeof blk, "%dx%d", c.blocks[bi].x, c.blocks[bi].y);
                    const double gbps = (b.in + b.out) / (med * 1e-3) / 1e9;
                    std::printf("  %7d %7s | %8.4f %8.4f %8.4f | %8.0f | %6s | %6.2f | "
                                "%6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f | %s\n",
                                run_s[si], blk, med, mn, mx, 1000.0 / med, vs, gbps,
                                median_of(h2d), median_of(rs), median_of(kern), median_of(cl),
                                median_of(sb), median_of(sp), median_of(d2h),
                                exact[bi] ? "yes" : "NO");
                }
            }
            std::fflush(stdout);
        }   // slots and pinned buffers freed here, before the next group
    }

    std::printf("\nCSV written: %s\n", c.out.c_str());
    std::printf("SWEEP RESULT: %s\n", failures ? "FAIL (GPU output differs from CPU reference)"
                                               : "all GPU outputs exact");
    return failures ? 1 : 0;
}