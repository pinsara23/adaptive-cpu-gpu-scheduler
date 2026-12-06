// Stage 5a/5c: exact 5x5 Gaussian blur on the GPU, PCIe benchmark, stream benchmark.
#include "gpu_blur.hpp"
#include "cuda_check.hpp"
#include "config.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

// The CLAHE weight tables below are built on the host and must use separately rounded float
// operations, exactly as OpenCV does (Finding 38). Host FMA instructions (e.g. -march=native)
// would let the compiler fuse x * inv - 0.5f; CLAHE_CHECK would then fail.
#if !defined(__CUDA_ARCH__) && defined(__FMA__)
#warning "host FMA is enabled: CLAHE tables may differ from OpenCV (build without -march=native)"
#endif

// Defined here (declared in gpu_blur.hpp). 16-byte aligned: one vector load per lookup.
struct ClaheAxis {
    alignas(16) int i1;   // offset of the first tile's LUT  (column: tx1*256, row: ty1*tiles*256)
    int   i2;             // offset of the second tile's LUT (clamped at the image edge)
    float w;              // weight of the second tile (fraction, OpenCV xa / ya)
    float w1;             // weight of the first tile (1 - w, OpenCV xa1 / ya1)
};


// ------------------------------------------------------------------ kernels

// BORDER_REFLECT_101 (OpenCV default): mirror without repeating the edge pixel.
//   index:  -2 -1 | 0 1 2 ... n-1 | n   n+1
//   maps:    2  1 | 0 1 2 ... n-1 | n-2 n-3
// One reflection is enough because the radius (2) is smaller than n (n >= 3, host-checked).
__device__ __forceinline__ int reflect101(int i, int n) {
    if (i < 0)  i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

// Pass 1: horizontal [1 4 6 4 1] on interleaved 8-bit pixels -> exact uint16 sums.
__global__ void blur5_h(const uint8_t* __restrict__ src, uint16_t* __restrict__ tmp,
                        int width, int height, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;       // partial blocks at right/bottom edges

    const int stride = width * channels;          // contiguous rows
    const uint8_t* row = src + static_cast<size_t>(y) * stride;
    const int c0 = reflect101(x - 2, width) * channels;
    const int c1 = reflect101(x - 1, width) * channels;
    const int c2 = x * channels;
    const int c3 = reflect101(x + 1, width) * channels;
    const int c4 = reflect101(x + 2, width) * channels;
    uint16_t* out = tmp + static_cast<size_t>(y) * stride + c2;

    for (int c = 0; c < channels; ++c) {
        out[c] = static_cast<uint16_t>(row[c0 + c] + 4 * row[c1 + c] + 6 * row[c2 + c]
                                     + 4 * row[c3 + c] + row[c4 + c]);   // max 16*255
    }
}

// Pass 2: vertical [1 4 6 4 1] on the uint16 sums -> S (max 256*255), round S/256.
__global__ void blur5_v(const uint16_t* __restrict__ tmp, uint8_t* __restrict__ dst,
                        int width, int height, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t stride = static_cast<size_t>(width) * channels;
    const size_t col = static_cast<size_t>(x) * channels;
    const size_t r0 = reflect101(y - 2, height) * stride;
    const size_t r1 = reflect101(y - 1, height) * stride;
    const size_t r2 = static_cast<size_t>(y) * stride;
    const size_t r3 = reflect101(y + 1, height) * stride;
    const size_t r4 = reflect101(y + 2, height) * stride;

    for (int c = 0; c < channels; ++c) {
        const size_t i = col + c;
        const unsigned s = tmp[r0 + i] + 4u * tmp[r1 + i] + 6u * tmp[r2 + i]
                         + 4u * tmp[r3 + i] + tmp[r4 + i];
        dst[r2 + i] = static_cast<uint8_t>((s + 128u) >> 8);   // round half up; max 255
    }
}

// Pass 2, R1b: vertical [1 4 6 4 1] on 3-channel sums. Each channel is rounded to 8 bits
// exactly like blur5_v, THEN converted to gray with the fixed-point form that
// cv::cvtColor(BGR2GRAY, 8-bit) uses in this OpenCV 4.6 build: B 3735, G 19235, R 9798,
// sum = 32768 = 1 << 15, round half up. Verified against cvtColor for all 2^24 BGR values
// (tools/gray_probe.cpp); the 14-bit 1868/9617/4899 form differs in 45,874 cases.
// Rounding per channel first is what makes this equal cvtColor(GaussianBlur(x)).
__global__ void blur5_v_gray(const uint16_t* __restrict__ tmp, uint8_t* __restrict__ gray,
                             int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t stride = static_cast<size_t>(width) * 3;
    const size_t col = static_cast<size_t>(x) * 3;
    const size_t r0 = reflect101(y - 2, height) * stride;
    const size_t r1 = reflect101(y - 1, height) * stride;
    const size_t r2 = static_cast<size_t>(y) * stride;
    const size_t r3 = reflect101(y + 1, height) * stride;
    const size_t r4 = reflect101(y + 2, height) * stride;

    unsigned v[3];   // blurred B, G, R as 8-bit values
    for (int c = 0; c < 3; ++c) {
        const size_t i = col + c;
        const unsigned s = tmp[r0 + i] + 4u * tmp[r1 + i] + 6u * tmp[r2 + i]
                         + 4u * tmp[r3 + i] + tmp[r4 + i];
        v[c] = (s + 128u) >> 8;
    }
    gray[static_cast<size_t>(y) * width + x] =
        static_cast<uint8_t>((v[0] * 3735u + v[1] * 19235u + v[2] * 9798u + 16384u) >> 15);
}

// Front mode, first kernel: bilinear resize of 3-channel 8-bit, equal to
// cv::resize(INTER_LINEAR) on this OpenCV 4.6 build (tools/resize_probe.cpp, candidate B:
// 0 differences on 377 video frames and on random/odd sizes). Per output pixel: two exact
// horizontal sums with 11-bit column weights, then OpenCV's SIMD-style vertical combination:
// (sum >> 4) * row weight keeping the high 16 bits, add both, (m + 2) >> 2.
// The plain (b0*H0 + b1*H1 + 2^21) >> 22 differs by 1 in ~10% of values.
// Indices in the tables are already clamped, so no bounds logic is needed here.
__global__ void resize_linear_8u3(const uint8_t* __restrict__ src, int src_w,
                                  uint8_t* __restrict__ dst, int dst_w, int dst_h,
                                  const int4* __restrict__ xtab, const int4* __restrict__ ytab) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    const int4 cx = xtab[x];   // {sx0, sx1, a0, a1}
    const int4 cy = ytab[y];   // {sy0, sy1, b0, b1}
    const size_t sstride = static_cast<size_t>(src_w) * 3;
    const uint8_t* r0 = src + cy.x * sstride;
    const uint8_t* r1 = src + cy.y * sstride;
    const int i0 = cx.x * 3, i1 = cx.y * 3;
    uint8_t* out = dst + (static_cast<size_t>(y) * dst_w + x) * 3;

    for (int c = 0; c < 3; ++c) {
        const int h0 = r0[i0 + c] * cx.z + r0[i1 + c] * cx.w;   // <= 255 * 2048
        const int h1 = r1[i0 + c] * cx.z + r1[i1 + c] * cx.w;
        // h >> 4 <= 32640: OpenCV's pack to int16 never saturates here.
        const int m = (((h0 >> 4) * cy.z) >> 16) + (((h1 >> 4) * cy.w) >> 16);
        out[c] = static_cast<uint8_t>(min(max((m + 2) >> 2, 0), 255));
    }
}

// ---- CLAHE (step 4a), equal to cv::createCLAHE(2.0, 8x8)->apply on this OpenCV 4.6 build
// (tools/tail_probe.cpp: 0 differences on 377 frames and synthetic content; Finding 38).

constexpr int kClaheBins = 256;   // 8-bit histogram; also the LUT kernel's block size

// Kernel 1: one block per tile, one thread per histogram bin (blockDim.x must be 256).
// Histogram (shared-memory atomics; order-independent integer counts) -> clip at `clip` ->
// spread the clipped excess: `batch` to every bin, the `residual` one count each to bins
// 0, step, 2*step, ... (OpenCV's loop, written per bin) -> inclusive prefix sum ->
// LUT = round-half-even(float(sum) * lut_scale) with explicit _rn intrinsics (no FMA).
__global__ void clahe_lut(const uint8_t* __restrict__ gray, int width, int tiles_x,
                          int tile_w, int tile_h, int clip, float lut_scale,
                          uint8_t* __restrict__ lut) {
    __shared__ int hist[kClaheBins];
    __shared__ int clipped;
    const int bin = threadIdx.x;
    const int tile = blockIdx.x;
    const int tx = tile % tiles_x, ty = tile / tiles_x;

    hist[bin] = 0;
    if (bin == 0) clipped = 0;
    __syncthreads();

    // Histogram: the block walks the tile's pixels row-major (consecutive threads read
    // consecutive bytes of a row).
    const uint8_t* base = gray + static_cast<size_t>(ty) * tile_h * width
                               + static_cast<size_t>(tx) * tile_w;
    const int area = tile_w * tile_h;
    for (int i = bin; i < area; i += kClaheBins) {
        const int y = i / tile_w, x = i - y * tile_w;
        atomicAdd(&hist[base[static_cast<size_t>(y) * width + x]], 1);
    }
    __syncthreads();

    // Clip and count the excess.
    int h = hist[bin];
    if (h > clip) {
        atomicAdd(&clipped, h - clip);
        h = clip;
    }
    __syncthreads();

    // Redistribute (every thread computes the same batch/residual/step).
    const int total = clipped;
    const int batch = total / kClaheBins;
    const int residual = total - batch * kClaheBins;
    h += batch;
    if (residual > 0) {
        const int step = max(kClaheBins / residual, 1);
        if (bin % step == 0 && bin / step < residual) ++h;
    }

    // Inclusive prefix sum over the 256 bins (Hillis-Steele: 8 rounds).
    hist[bin] = h;
    __syncthreads();
    for (int off = 1; off < kClaheBins; off <<= 1) {
        const int add = bin >= off ? hist[bin - off] : 0;
        __syncthreads();              // everyone has read before anyone writes
        hist[bin] += add;
        __syncthreads();
    }

    const int v = __float2int_rn(__fmul_rn(__int2float_rn(hist[bin]), lut_scale));
    lut[tile * kClaheBins + bin] = static_cast<uint8_t>(min(max(v, 0), 255));
}

// Kernel 2: one thread per pixel. Bilinear blend of the 4 neighbouring tiles' LUT values
// in OpenCV's operation order: (L11*xa1 + L12*xa)*ya1 + (L21*xa1 + L22*xa)*ya.
// Every multiply and add is a separate round-to-nearest float operation (__fmul_rn /
// __fadd_rn are never contracted into FMA); with FMA ~37k values per run differ by 1.
__global__ void clahe_interp(const uint8_t* __restrict__ gray, uint8_t* __restrict__ dst,
                             int width, int height, const uint8_t* __restrict__ lut,
                             const ClaheAxis* __restrict__ cx_tab,
                             const ClaheAxis* __restrict__ cy_tab) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t i = static_cast<size_t>(y) * width + x;
    const int v = gray[i];
    const ClaheAxis cx = cx_tab[x];
    const ClaheAxis cy = cy_tab[y];
    const float l11 = lut[cy.i1 + cx.i1 + v], l12 = lut[cy.i1 + cx.i2 + v];   // exact
    const float l21 = lut[cy.i2 + cx.i1 + v], l22 = lut[cy.i2 + cx.i2 + v];

    const float top = __fadd_rn(__fmul_rn(l11, cx.w1), __fmul_rn(l12, cx.w));
    const float bot = __fadd_rn(__fmul_rn(l21, cx.w1), __fmul_rn(l22, cx.w));
    const float res = __fadd_rn(__fmul_rn(top, cy.w1), __fmul_rn(bot, cy.w));
    dst[i] = static_cast<uint8_t>(min(max(__float2int_rn(res), 0), 255));   // = cvRound
}

// ---- Sobel + sharpen (step 4b), equal to filters::apply_sobel / apply_sharpen on this build
// (tools/tail_probe.cpp, Finding 38). Both are exact integer maths; borders REFLECT_101.

// Sobel 3x3: gx = [-1 0 1; -2 0 2; -1 0 1], gy = [-1 -2 -1; 0 0 0; 1 2 1] (CV_16S, exact),
// convertScaleAbs = min(|g|, 255), addWeighted(0.5, 0.5) = (a + b) / 2 rounded half to even
// (exhaustively verified). Without saturation a + b is always even; a .5 case needs a
// saturated gradient (Finding 38).
__global__ void sobel_blend(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                            int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const uint8_t* u = src + static_cast<size_t>(reflect101(y - 1, height)) * width;
    const uint8_t* c = src + static_cast<size_t>(y) * width;
    const uint8_t* d = src + static_cast<size_t>(reflect101(y + 1, height)) * width;
    const int xl = reflect101(x - 1, width), xr = reflect101(x + 1, width);

    const int gx = (u[xr] - u[xl]) + 2 * (c[xr] - c[xl]) + (d[xr] - d[xl]);
    const int gy = (d[xl] + 2 * d[x] + d[xr]) - (u[xl] + 2 * u[x] + u[xr]);
    const int s = min(abs(gx), 255) + min(abs(gy), 255);
    const int q = s >> 1;
    dst[static_cast<size_t>(y) * width + x] = static_cast<uint8_t>(q + (s & q & 1));   // half to even
}

// Sharpen: filter2D with [0 -1 0; -1 5 -1; 0 -1 0]; integer sum, saturate to 0..255.
__global__ void sharpen3(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                         int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const uint8_t* u = src + static_cast<size_t>(reflect101(y - 1, height)) * width;
    const uint8_t* c = src + static_cast<size_t>(y) * width;
    const uint8_t* d = src + static_cast<size_t>(reflect101(y + 1, height)) * width;
    const int v = 5 * c[x] - u[x] - d[x] - c[reflect101(x - 1, width)] - c[reflect101(x + 1, width)];
    dst[static_cast<size_t>(y) * width + x] = static_cast<uint8_t>(min(max(v, 0), 255));
}

namespace {
// Host: CLAHE table for one axis of n pixels split into `tiles` tiles, with OpenCV's float
// maths: t = i * (1.0f / tile) - 0.5f, t1 = floor(t), w = t - t1, w1 = 1 - w, tile indices
// clamped to [0, tiles-1] and multiplied by `stride` (LUT offset of one tile step).
std::vector<ClaheAxis> make_clahe_table(int n, int tiles, int stride) {
    const int tile = n / tiles;
    const float inv = 1.0f / tile;
    std::vector<ClaheAxis> t(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float tf = static_cast<float>(i) * inv - 0.5f;
        const int t1 = static_cast<int>(std::floor(tf));
        const float w = tf - static_cast<float>(t1);
        t[i].i1 = std::max(t1, 0) * stride;
        t[i].i2 = std::min(t1 + 1, tiles - 1) * stride;
        t[i].w  = w;
        t[i].w1 = 1.0f - w;
    }
    return t;
}

// Host: per destination index {src0, src1, w0, w1} for one axis, using the same float maths
// as cv::resize(INTER_LINEAR) (verified by tools/resize_probe.cpp). Columns clamp the index
// and set the weights to 2048/0 at the edges; rows keep the weights and clamp the row index.
std::vector<int> make_linear_table(int src_n, int dst_n, bool columns) {
    std::vector<int> t(4 * static_cast<size_t>(dst_n));
    const double scale = 1.0 / (static_cast<double>(dst_n) / src_n);
    for (int d = 0; d < dst_n; ++d) {
        float f = static_cast<float>((d + 0.5) * scale - 0.5);
        int s = static_cast<int>(std::floor(f));
        f -= static_cast<float>(s);
        int s0, s1;
        if (columns) {
            if (s < 0)          { s = 0;         f = 0.f; }
            if (s >= src_n - 1) { s = src_n - 1; f = 0.f; }
            s0 = s;
            s1 = std::min(s + 1, src_n - 1);
        } else {
            s0 = std::clamp(s, 0, src_n - 1);
            s1 = std::clamp(s + 1, 0, src_n - 1);
        }
        t[4 * d + 0] = s0;
        t[4 * d + 1] = s1;
        t[4 * d + 2] = static_cast<int>(std::lrintf((1.f - f) * 2048.f));   // = cvRound
        t[4 * d + 3] = static_cast<int>(std::lrintf(f * 2048.f));
    }
    return t;
}
}  // namespace

// ------------------------------------------------------------------ PinnedBuffer

PinnedBuffer::PinnedBuffer(size_t bytes) : bytes_(bytes) {
    CUDA_CHECK(cudaMallocHost(&ptr_, bytes_));
}

PinnedBuffer::~PinnedBuffer() {
    if (ptr_) CUDA_WARN(cudaFreeHost(ptr_));
}

// ------------------------------------------------------------------ GpuBlur5

GpuBlur5::GpuBlur5(int width, int height, int channels, bool own_host_buffers, GpuMode mode,
                   int src_width, int src_height)
    : width_(width), height_(height), channels_(channels), mode_(mode),
      src_width_(gpu_mode_resizes(mode) ? src_width : width),
      src_height_(gpu_mode_resizes(mode) ? src_height : height),
      bytes_(static_cast<size_t>(width) * height * channels),
      in_bytes_(static_cast<size_t>(src_width_) * src_height_ * channels),
      out_bytes_(mode == GpuMode::Blur ? bytes_ : static_cast<size_t>(width) * height) {
    if (width < 3 || height < 3 || (channels != 1 && channels != 3))
        throw std::invalid_argument("GpuBlur5: need width,height >= 3 and channels 1 or 3");
    if (mode != GpuMode::Blur && channels != 3)
        throw std::invalid_argument("GpuBlur5: gray modes need 3-channel (BGR) input");
    if (gpu_mode_resizes(mode) && (src_width < 1 || src_height < 1))
        throw std::invalid_argument("GpuBlur5: Front/Clahe mode needs the decoded frame size");
    if (gpu_mode_clahe(mode) && (width % config::CLAHE_TILES || height % config::CLAHE_TILES))
        throw std::invalid_argument("GpuBlur5: Clahe/All mode needs width and height divisible by "
                                    "the CLAHE tile count (no CLAHE padding)");
    try {
        if (own_host_buffers) {
            CUDA_CHECK(cudaMallocHost(&h_in_,  in_bytes_));    // pinned
            CUDA_CHECK(cudaMallocHost(&h_out_, out_bytes_));   // pinned
        }
        if (gpu_mode_resizes(mode)) {
            CUDA_CHECK(cudaMalloc(&d_src_, in_bytes_));
            const std::vector<int> xt = make_linear_table(src_width_, width_, true);
            const std::vector<int> yt = make_linear_table(src_height_, height_, false);
            CUDA_CHECK(cudaMalloc(&d_xtab_, xt.size() * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_ytab_, yt.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_xtab_, xt.data(), xt.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ytab_, yt.data(), yt.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_in_,  bytes_));
        CUDA_CHECK(cudaMalloc(&d_tmp_, bytes_ * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_out_, out_bytes_));
        if (gpu_mode_clahe(mode)) {
            const int tiles = config::CLAHE_TILES;
            const int area = (width_ / tiles) * (height_ / tiles);
            clahe_clip_ = std::max(static_cast<int>(config::CLAHE_CLIP_LIMIT * area / kClaheBins), 1);
            clahe_scale_ = static_cast<float>(kClaheBins - 1) / area;
            const std::vector<ClaheAxis> cx = make_clahe_table(width_, tiles, kClaheBins);
            const std::vector<ClaheAxis> cy = make_clahe_table(height_, tiles, tiles * kClaheBins);
            CUDA_CHECK(cudaMalloc(&d_clahe_, out_bytes_));
            CUDA_CHECK(cudaMalloc(&d_lut_, static_cast<size_t>(tiles) * tiles * kClaheBins));
            CUDA_CHECK(cudaMalloc(&d_cx_, cx.size() * sizeof(ClaheAxis)));
            CUDA_CHECK(cudaMalloc(&d_cy_, cy.size() * sizeof(ClaheAxis)));
            CUDA_CHECK(cudaMemcpy(d_cx_, cx.data(), cx.size() * sizeof(ClaheAxis), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cy_, cy.data(), cy.size() * sizeof(ClaheAxis), cudaMemcpyHostToDevice));
        }
        if (gpu_mode_all(mode)) {
            CUDA_CHECK(cudaMalloc(&d_sobel_, out_bytes_));
            CUDA_CHECK(cudaMalloc(&d_final_, out_bytes_));
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
    } catch (...) {
        release();
        throw;
    }
}

GpuBlur5::~GpuBlur5() { release(); }

void GpuBlur5::set_block(BlockShape b) {
    if (b.x < 1 || b.y < 1 || static_cast<long long>(b.x) * b.y > 1024)
        throw std::invalid_argument("GpuBlur5::set_block: need x, y >= 1 and x*y <= 1024");
    if ((height_ + b.y - 1) / b.y > 65535)   // gridDim.y limit
        throw std::invalid_argument("GpuBlur5::set_block: grid.y would exceed 65535");
    block_ = b;
}

void GpuBlur5::release() noexcept {
    for (auto& e : ev_) { if (e) CUDA_WARN(cudaEventDestroy(e)); e = nullptr; }
    if (stream_) CUDA_WARN(cudaStreamDestroy(stream_));
    if (d_out_)  CUDA_WARN(cudaFree(d_out_));
    if (d_tmp_)  CUDA_WARN(cudaFree(d_tmp_));
    if (d_in_)   CUDA_WARN(cudaFree(d_in_));
    if (h_out_)  CUDA_WARN(cudaFreeHost(h_out_));
    if (h_in_)   CUDA_WARN(cudaFreeHost(h_in_));
    stream_ = nullptr; d_out_ = nullptr; d_tmp_ = nullptr; d_in_ = nullptr;
    h_out_ = nullptr; h_in_ = nullptr;
    if (d_ytab_) CUDA_WARN(cudaFree(d_ytab_));
    if (d_xtab_) CUDA_WARN(cudaFree(d_xtab_));
    if (d_src_)  CUDA_WARN(cudaFree(d_src_));
    d_ytab_ = nullptr; d_xtab_ = nullptr; d_src_ = nullptr;
    if (d_cy_)    CUDA_WARN(cudaFree(d_cy_));
    if (d_cx_)    CUDA_WARN(cudaFree(d_cx_));
    if (d_lut_)   CUDA_WARN(cudaFree(d_lut_));
    if (d_clahe_) CUDA_WARN(cudaFree(d_clahe_));
    d_cy_ = nullptr; d_cx_ = nullptr; d_lut_ = nullptr; d_clahe_ = nullptr;
    if (d_final_) CUDA_WARN(cudaFree(d_final_));
    if (d_sobel_) CUDA_WARN(cudaFree(d_sobel_));
    d_final_ = nullptr; d_sobel_ = nullptr;
}

void GpuBlur5::enqueue(const uint8_t* h_in, uint8_t* h_out) {
    if (!h_in || !h_out) throw std::invalid_argument("GpuBlur5::enqueue: null host buffer");
    const dim3 block(static_cast<unsigned>(block_.x), static_cast<unsigned>(block_.y));
    const dim3 grid((width_ + block.x - 1) / block.x, (height_ + block.y - 1) / block.y);

    CUDA_CHECK(cudaEventRecord(ev_[0], stream_));
    if (gpu_mode_resizes(mode_)) {
        CUDA_CHECK(cudaMemcpyAsync(d_src_, h_in, in_bytes_, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_[1], stream_));
        resize_linear_8u3<<<grid, block, 0, stream_>>>(d_src_, src_width_, d_in_, width_, height_,
                                                       reinterpret_cast<const int4*>(d_xtab_),
                                                       reinterpret_cast<const int4*>(d_ytab_));
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_in_, h_in, bytes_, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaEventRecord(ev_[1], stream_));
    }
    CUDA_CHECK(cudaEventRecord(ev_[2], stream_));   // resize time = ev1 -> ev2 (0 without Front)
    blur5_h<<<grid, block, 0, stream_>>>(d_in_, d_tmp_, width_, height_, channels_);
    CUDA_CHECK(cudaGetLastError());
    if (mode_ == GpuMode::Blur) {
        blur5_v<<<grid, block, 0, stream_>>>(d_tmp_, d_out_, width_, height_, channels_);
    } else {
        blur5_v_gray<<<grid, block, 0, stream_>>>(d_tmp_, d_out_, width_, height_);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_[3], stream_));
    const uint8_t* d_final = d_out_;
    if (gpu_mode_clahe(mode_)) {
        const int tiles = config::CLAHE_TILES;
        clahe_lut<<<tiles * tiles, kClaheBins, 0, stream_>>>(d_out_, width_, tiles, width_ / tiles,
                                                            height_ / tiles, clahe_clip_,
                                                            clahe_scale_, d_lut_);
        CUDA_CHECK(cudaGetLastError());
        clahe_interp<<<grid, block, 0, stream_>>>(d_out_, d_clahe_, width_, height_, d_lut_,
                                                  d_cx_, d_cy_);
        CUDA_CHECK(cudaGetLastError());
        d_final = d_clahe_;
    }
    CUDA_CHECK(cudaEventRecord(ev_[4], stream_));   // CLAHE time = ev3 -> ev4 (0 without Clahe)
    if (gpu_mode_all(mode_)) {
        sobel_blend<<<grid, block, 0, stream_>>>(d_clahe_, d_sobel_, width_, height_);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(ev_[5], stream_));   // Sobel time = ev4 -> ev5 (0 without All)
    if (gpu_mode_all(mode_)) {
        sharpen3<<<grid, block, 0, stream_>>>(d_sobel_, d_final_, width_, height_);
        CUDA_CHECK(cudaGetLastError());
        d_final = d_final_;
    }
    CUDA_CHECK(cudaEventRecord(ev_[6], stream_));   // sharpen time = ev5 -> ev6 (0 without All)
    CUDA_CHECK(cudaMemcpyAsync(h_out, d_final, out_bytes_, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaEventRecord(ev_[7], stream_));
}

GpuBlurTimings GpuBlur5::wait() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));   // execution errors surface here
    GpuBlurTimings t{};
    CUDA_CHECK(cudaEventElapsedTime(&t.h2d_ms,    ev_[0], ev_[1]));
    CUDA_CHECK(cudaEventElapsedTime(&t.resize_ms, ev_[1], ev_[2]));
    CUDA_CHECK(cudaEventElapsedTime(&t.kernel_ms, ev_[2], ev_[3]));
    CUDA_CHECK(cudaEventElapsedTime(&t.clahe_ms,  ev_[3], ev_[4]));
    CUDA_CHECK(cudaEventElapsedTime(&t.sobel_ms,  ev_[4], ev_[5]));
    CUDA_CHECK(cudaEventElapsedTime(&t.sharpen_ms, ev_[5], ev_[6]));
    CUDA_CHECK(cudaEventElapsedTime(&t.d2h_ms,    ev_[6], ev_[7]));
    return t;
}

void GpuBlur5::download_resized(uint8_t* host) {
    if (!gpu_mode_resizes(mode_)) throw std::logic_error("download_resized: Front/Clahe mode only");
    if (!host) throw std::invalid_argument("download_resized: null host buffer");
    CUDA_CHECK(cudaMemcpyAsync(host, d_in_, bytes_, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void GpuBlur5::download(const uint8_t* dev, uint8_t* host, const char* who) {
    if (!host) throw std::invalid_argument(std::string(who) + ": null host buffer");
    CUDA_CHECK(cudaMemcpyAsync(host, dev, out_bytes_, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void GpuBlur5::download_gray(uint8_t* host) {
    if (!gpu_mode_clahe(mode_)) throw std::logic_error("download_gray: Clahe/All mode only");
    download(d_out_, host, "download_gray");
}

void GpuBlur5::download_clahe(uint8_t* host) {
    if (!gpu_mode_all(mode_)) throw std::logic_error("download_clahe: All mode only");
    download(d_clahe_, host, "download_clahe");
}

void GpuBlur5::download_sobel(uint8_t* host) {
    if (!gpu_mode_all(mode_)) throw std::logic_error("download_sobel: All mode only");
    download(d_sobel_, host, "download_sobel");
}

GpuBlurTimings GpuBlur5::run_sync(const uint8_t* h_in, uint8_t* h_out) {
    const auto t0 = std::chrono::steady_clock::now();
    enqueue(h_in, h_out);
    GpuBlurTimings t = wait();
    t.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return t;
}

GpuBlurTimings GpuBlur5::run_sync() { return run_sync(h_in_, h_out_); }

// ------------------------------------------------------------------ helpers

namespace {
struct Stat { double median, min, max; };
Stat summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}
}  // namespace

// ------------------------------------------------------------------ PCIe bench

void run_pcie_bench() {
    constexpr size_t kMax = 64ull << 20;
    struct Case { size_t bytes; const char* label; };
    const Case cases[] = {
        {1280ull * 720,     "720p gray 0.92MB"},
        {1280ull * 720 * 3, "720p BGR 2.76MB"},
        {kMax,              "64 MiB"},
    };
    constexpr int kWarmup = 10, kReps = 100;

    std::vector<uint8_t> pageable(kMax, 1);   // written once so every page really exists
    uint8_t* pinned = nullptr;
    uint8_t* dev = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CUDA_CHECK(cudaMallocHost(&pinned, kMax));
    std::memset(pinned, 1, kMax);
    CUDA_CHECK(cudaMalloc(&dev, kMax));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    std::printf("PCIe transfer benchmark: %d warm-up + %d timed copies per row\n", kWarmup, kReps);
    std::printf("wall  = host clock around copy + sync (what a pipeline thread pays)\n");
    std::printf("event = GPU-side; for pageable memory it may miss the driver's staging copy\n\n");
    std::printf("%-17s %-8s %-3s | %9s %9s %9s | %9s | %7s\n", "size", "host mem", "dir",
                "wall med", "wall min", "wall max", "event med", "GB/s");

    for (const Case& cs : cases) {
        for (int pin = 0; pin < 2; ++pin) {
            uint8_t* host = pin ? pinned : pageable.data();
            for (int h2d = 1; h2d >= 0; --h2d) {
                std::vector<double> wall, ev;
                for (int i = 0; i < kWarmup + kReps; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaEventRecord(e0, s));
                    if (h2d) CUDA_CHECK(cudaMemcpyAsync(dev, host, cs.bytes, cudaMemcpyHostToDevice, s));
                    else     CUDA_CHECK(cudaMemcpyAsync(host, dev, cs.bytes, cudaMemcpyDeviceToHost, s));
                    CUDA_CHECK(cudaEventRecord(e1, s));
                    CUDA_CHECK(cudaStreamSynchronize(s));
                    const auto t1 = std::chrono::steady_clock::now();
                    if (i < kWarmup) continue;
                    float ms = 0.f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    wall.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    ev.push_back(ms);
                }
                const Stat w = summarize(wall), e = summarize(ev);
                const double gbps = cs.bytes / (w.median * 1e-3) / 1e9;   // decimal GB/s
                std::printf("%-17s %-8s %-3s | %9.3f %9.3f %9.3f | %9.3f | %7.2f\n", cs.label,
                            pin ? "pinned" : "pageable", h2d ? "H2D" : "D2H",
                            w.median, w.min, w.max, e.median, gbps);
                std::fflush(stdout);
            }
        }
    }
    CUDA_WARN(cudaEventDestroy(e0));
    CUDA_WARN(cudaEventDestroy(e1));
    CUDA_WARN(cudaStreamDestroy(s));
    CUDA_WARN(cudaFree(dev));
    CUDA_WARN(cudaFreeHost(pinned));
}

// ------------------------------------------------------------------ stream bench

void run_gpu_stream_bench(int frames, int max_streams) {
    if (frames < 1 || max_streams < 1)
        throw std::invalid_argument("GPU_STREAM_BENCH: need frames >= 1 and max_streams >= 1");
    const int W = config::TARGET_WIDTH, H = config::TARGET_HEIGHT, C = 3;
    const size_t bytes = static_cast<size_t>(W) * H * C;
    constexpr int kReps = 5;

    std::vector<int> counts;
    for (int s = 1; s <= max_streams; s *= 2) counts.push_back(s);
    if (counts.back() != max_streams) counts.push_back(max_streams);

    // One pinned input/output pair per stream, filled once with a fixed pattern.
    std::vector<std::unique_ptr<PinnedBuffer>> hin, hout;
    for (int i = 0; i < max_streams; ++i) {
        hin.push_back(std::make_unique<PinnedBuffer>(bytes));
        hout.push_back(std::make_unique<PinnedBuffer>(bytes));
        uint8_t* p = hin.back()->data();
        for (size_t j = 0; j < bytes; ++j) p[j] = static_cast<uint8_t>((j * 31 + i * 17) & 0xFF);
    }

    std::printf("GPU stream benchmark: %d frames per run, %dx%d BGR, %d timed runs after warm-up\n",
                frames, W, H, kReps);
    std::printf("One host thread; frame i -> stream i %% S; a stream's buffers are reused only\n");
    std::printf("after its previous frame finished. Per-op event times include waiting for a\n");
    std::printf("busy copy engine when streams overlap; compare throughput, not per-op times.\n\n");
    std::printf("%7s | %9s %9s %9s | %8s | %8s | %6s | %6s %6s %6s\n", "streams", "total ms",
                "min", "max", "ms/frame", "frames/s", "vs S=1", "H2D", "kern", "D2H");

    double base = 0.0;
    for (int S : counts) {
        std::vector<std::unique_ptr<GpuBlur5>> slots;
        for (int s = 0; s < S; ++s) slots.push_back(std::make_unique<GpuBlur5>(W, H, C, false));
        for (int s = 0; s < S; ++s) slots[s]->enqueue(hin[s]->data(), hout[s]->data());   // warm-up
        for (int s = 0; s < S; ++s) slots[s]->wait();

        std::vector<double> totals, h2d, kern, d2h;
        for (int rep = 0; rep < kReps; ++rep) {
            std::vector<char> busy(S, 0);
            auto collect = [&](const GpuBlurTimings& t) {
                h2d.push_back(t.h2d_ms); kern.push_back(t.kernel_ms); d2h.push_back(t.d2h_ms);
            };
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < frames; ++i) {
                const int s = i % S;
                if (busy[s]) collect(slots[s]->wait());   // stream s free again
                slots[s]->enqueue(hin[s]->data(), hout[s]->data());
                busy[s] = 1;
            }
            for (int s = 0; s < S; ++s) if (busy[s]) collect(slots[s]->wait());
            totals.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
        }
        const Stat t = summarize(totals);
        if (S == 1) base = t.median;
        const double per_frame = t.median / frames;
        std::printf("%7d | %9.2f %9.2f %9.2f | %8.3f | %8.0f | %5.2fx | %6.3f %6.3f %6.3f\n",
                    S, t.median, t.min, t.max, per_frame, 1000.0 / per_frame,
                    base > 0 ? base / t.median : 1.0,
                    summarize(h2d).median, summarize(kern).median, summarize(d2h).median);
        std::fflush(stdout);
    }
}

void gpu_mem_info(size_t& free_bytes, size_t& total_bytes) {
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
}