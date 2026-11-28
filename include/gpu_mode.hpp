#pragma once
#include <string>

//   Front:    decoded BGR -> resize -> blur -> BGR2GRAY -> gray (step 2b; --gpu=front)
enum class GpuMode { Blur, BlurGray, Front };

inline const char* gpu_mode_name(GpuMode m) {
    switch (m) {
        case GpuMode::Blur:     return "blur";
        case GpuMode::BlurGray: return "blurgray";
        case GpuMode::Front:    return "front";
    }
    return "?";
}

inline bool parse_gpu_mode(const std::string& s, GpuMode& out) {
    if (s == "blur")     { out = GpuMode::Blur;     return true; }
    if (s == "blurgray") { out = GpuMode::BlurGray; return true; }
    if (s == "front")    { out = GpuMode::Front;    return true; }
    return false;
}

// Channels of the GPU output frame (input is always BGR at working resolution).
inline int gpu_out_channels(GpuMode m) { return m == GpuMode::Blur ? 3 : 1; }