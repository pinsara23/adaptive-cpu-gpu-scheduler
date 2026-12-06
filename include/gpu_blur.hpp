#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "gpu_mode.hpp"

// Thread-block shape used by every kernel of one GpuBlur5 (A9 pre-study parameter).
// Default 32x8 = the Stage 5 value.
struct BlockShape {
    int x = 32;
    int y = 8;
};

// Parses "<x>x<y>" (e.g. "32x8"). Checks syntax and the CUDA limit x*y <= 1024; the
// height-dependent grid limit is checked by GpuBlur5::set_block.
inline bool parse_block_shape(const std::string& s, BlockShape& out) {
    int x = 0, y = 0;
    char sep = 0, extra = 0;
    if (std::sscanf(s.c_str(), "%d%c%d%c", &x, &sep, &y, &extra) != 3) return false;
    if (sep != 'x' && sep != 'X') return false;
    if (x < 1 || y < 1 || static_cast<long long>(x) * y > 1024) return false;
    out = {x, y};
    return true;
}

// Opaque CUDA handle types (identical to cudaStream_t / cudaEvent_t). Declared here
// so .cpp files compiled by g++ can use this header without including cuda_runtime.h.
struct CUstream_st;
struct CUevent_st;

// Clahe mode: per output column (or row) {first tile offset, second tile offset, weight of
// the second tile, weight of the first tile}. Defined in gpu_blur.cu.
struct ClaheAxis;

struct GpuBlurTimings {
    float  h2d_ms;    // CUDA events: host -> device copy
    float  resize_ms; // CUDA events: resize kernel (Front mode; 0 otherwise)
    float  kernel_ms; // CUDA events: both blur passes
    float  d2h_ms;    // CUDA events: device -> host copy
    double wall_ms;   // host clock around run_sync (0 when using enqueue/wait)
    float  clahe_ms;  // CUDA events: CLAHE LUT + interpolation kernels (Clahe/All mode; 0 otherwise)
    float  sobel_ms;  // CUDA events: Sobel + blend kernel (All mode; 0 otherwise)
    float  sharpen_ms;// CUDA events: sharpen kernel (All mode; 0 otherwise)
};

// Page-locked (pinned) host memory, owned. Needed for truly asynchronous copies.
class PinnedBuffer {
public:
    explicit PinnedBuffer(size_t bytes);
    ~PinnedBuffer();
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    uint8_t* data() { return ptr_; }
    size_t size() const { return bytes_; }
private:
    uint8_t* ptr_ = nullptr;
    size_t bytes_;
};


// Intended to equal cv::GaussianBlur(src, dst, Size(5,5), 0) for CV_8UC1 / CV_8UC3:
// weights [1 4 6 4 1]/16 (separable), BORDER_REFLECT_101, round-to-nearest.
// Owns device buffers, one CUDA stream and timing events; optionally its own pinned
// host buffers (own_host_buffers=false: callers pass their own pinned host pointers).
class GpuBlur5 {
public:
    // Front/Clahe mode: src_width x src_height is the decoded frame size (h_in), width x height
    // the working size the GPU resizes to. Other modes ignore src_* (input = working size).
    // Clahe/All mode needs width and height divisible by config::CLAHE_TILES (no CLAHE padding).
    GpuBlur5(int width, int height, int channels, bool own_host_buffers = true,
             GpuMode mode = GpuMode::Blur, int src_width = 0, int src_height = 0);
    ~GpuBlur5();
    GpuBlur5(const GpuBlur5&) = delete;
    GpuBlur5& operator=(const GpuBlur5&) = delete;

    // Own pinned host buffers (nullptr if own_host_buffers=false), frame_bytes() each.
    uint8_t* host_in()  { return h_in_; }
    uint8_t* host_out() { return h_out_; }
    size_t in_bytes() const { return in_bytes_; }      // host input bytes (decoded size in Front)
    size_t frame_bytes() const { return in_bytes_; }   // same (older name)
    size_t out_bytes() const { return out_bytes_; }    // host output bytes (W*H when gray)
    GpuMode mode() const { return mode_; }

    // Thread-block shape for all one-thread-per-pixel kernels. Results do not depend on it;
    // only speed may. Exception: the CLAHE LUT kernel always uses one 256-thread block per
    // tile (shared-memory histogram). Used by the next enqueue(); already launched kernels
    // keep their shape. Throws std::invalid_argument if invalid.
    void set_block(BlockShape b);
    BlockShape block() const { return block_; }

    // Check helper (Front/Clahe mode): synchronously copy the GPU's resized BGR frame
    // (width*height*3 bytes) to `host`. Call after wait()/run_sync().
    void download_resized(uint8_t* host);

    // Check helper (Clahe/All mode): synchronously copy the gray frame BEFORE CLAHE
    // (width*height bytes) to `host`. Call after wait()/run_sync().
    void download_gray(uint8_t* host);

    // Check helpers (All mode only): synchronously copy the CLAHE output / the Sobel output
    // (width*height bytes each) to `host`. Call after wait()/run_sync().
    void download_clahe(uint8_t* host);
    void download_sobel(uint8_t* host);

    // Synchronous: copy in, blur, copy out, wait. Throws std::runtime_error on error.
    GpuBlurTimings run_sync();                                  // own host buffers
    GpuBlurTimings run_sync(const uint8_t* h_in, uint8_t* h_out); // caller's pinned buffers

    // Asynchronous building blocks. enqueue() returns immediately; wait() blocks until
    // this stream's work is done and returns CUDA-event timings (wall_ms = 0).
    // h_in/h_out must stay valid and untouched until wait() returns. Call wait() only
    // after an enqueue().
    void enqueue(const uint8_t* h_in, uint8_t* h_out);
    GpuBlurTimings wait();

private:
    int width_, height_, channels_;
    GpuMode mode_;
    int src_width_, src_height_;
    BlockShape block_{};
    size_t bytes_;       // working frame bytes (width*height*channels): d_in_, d_tmp_
    size_t in_bytes_;    // host input bytes
    size_t out_bytes_;   // host output bytes
    uint8_t*  h_in_  = nullptr;
    uint8_t*  h_out_ = nullptr;
    uint8_t*  d_src_ = nullptr;   // Front: decoded frame (src size)
    int*      d_xtab_ = nullptr;  // Front: per output column {sx0, sx1, a0, a1}
    int*      d_ytab_ = nullptr;  // Front: per output row    {sy0, sy1, b0, b1}
    uint8_t*  d_in_  = nullptr;   // working-size BGR (Front: the resized frame)
    uint16_t* d_tmp_ = nullptr;   // horizontal-pass result, exact (max 16*255)
    uint8_t*  d_out_ = nullptr;   // blur output (BGR or gray); in Clahe mode the CLAHE input
    uint8_t*  d_clahe_ = nullptr; // Clahe/All: CLAHE output (W*H); Clahe: copied to the host
    uint8_t*  d_sobel_ = nullptr; // All: Sobel + blend output (W*H)
    uint8_t*  d_final_ = nullptr; // All: sharpen output = final frame (W*H), copied to the host
    uint8_t*  d_lut_   = nullptr; // Clahe: one 256-entry LUT per tile
    ClaheAxis* d_cx_   = nullptr; // Clahe: per column tile offsets and weights
    ClaheAxis* d_cy_   = nullptr; // Clahe: per row tile offsets and weights
    int   clahe_clip_  = 0;       // Clahe: integer clip limit per histogram bin
    float clahe_scale_ = 0.f;     // Clahe: 255 / tile area (float, as OpenCV)
    CUstream_st* stream_ = nullptr;
    // ev_: 0 start, 1 after H2D, 2 after resize, 3 after blur(+gray), 4 after CLAHE,
    //      5 after Sobel, 6 after sharpen, 7 after D2H
    CUevent_st*  ev_[8]  = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    void download(const uint8_t* dev, uint8_t* host, const char* who);
    void release() noexcept;
};

// Stage 5a microbenchmark: pageable vs pinned host memory, H2D and D2H, several sizes.
void run_pcie_bench();

// Stage 5c (option C): GPU-only stream scaling. One host thread, frames round-robin
// over S = 1, 2, 4, ... max_streams streams, no CPU stages.
void run_gpu_stream_bench(int frames, int max_streams);

// Free and total device memory (cudaMemGetInfo), for .cpp code that must not include
// CUDA headers. The first call also creates the CUDA context.
void gpu_mem_info(size_t& free_bytes, size_t& total_bytes);