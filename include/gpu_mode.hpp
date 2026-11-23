#pragma once
#include <string>

// What the GPU computes per frame in A6-A8 (GPU roadmap step 2). Front (resize on the
// GPU) is added in step 2b. Header-only, no CUDA: also used by CPU-only builds.
//   Blur:     BGR -> blur -> BGR (R1, Stage 5)
//   BlurGray: BGR -> blur -> BGR2GRAY -> gray (R1b); D2H is 1/3 of Blur's
enum class GpuMode { Blur, BlurGray };

inline const char* gpu_mode_name(GpuMode m) {
    switch (m) {
        case GpuMode::Blur:     return "blur";
        case GpuMode::BlurGray: return "blurgray";
    }
    return "?";
}

inline bool parse_gpu_mode(const std::string& s, GpuMode& out) {
    if (s == "blur")     { out = GpuMode::Blur;     return true; }
    if (s == "blurgray") { out = GpuMode::BlurGray; return true; }
    return false;
}

// Channels of the GPU output frame (input is always BGR at working resolution).
inline int gpu_out_channels(GpuMode m) { return m == GpuMode::BlurGray ? 1 : 3; }