#pragma once
#include <string>

// GPU placement: the GPU runs a prefix of the stage chain, the CPU runs the rest
// (process_tail_after_gpu). Each mode extends the previous one by GPU stages.
//   Blur:     resized BGR -> blur -> BGR (Stage 5; --gpu=blur)
//   BlurGray: resized BGR -> blur -> BGR2GRAY -> gray (step 2a; --gpu=blurgray)
//   Front:    decoded BGR -> resize -> blur -> BGR2GRAY -> gray (step 2b; --gpu=front)
//   Clahe:    decoded BGR -> resize -> blur -> BGR2GRAY -> CLAHE -> gray (step 4a; --gpu=clahe)
//   All:      decoded BGR -> resize -> blur -> BGR2GRAY -> CLAHE -> Sobel -> sharpen -> final
//             frame (step 4b; --gpu=all). The CPU only copies the frame out (process_tail_after_gpu)
enum class GpuMode { Blur, BlurGray, Front, Clahe, All };

inline const char* gpu_mode_name(GpuMode m) {
    switch (m) {
        case GpuMode::Blur:     return "blur";
        case GpuMode::BlurGray: return "blurgray";
        case GpuMode::Front:    return "front";
        case GpuMode::Clahe:    return "clahe";
        case GpuMode::All:      return "all";
    }
    return "?";
}

// Names accepted by --gpu= (and listed in its error message).
inline const char* gpu_mode_choices() { return "blur, blurgray, front, clahe, all"; }

inline bool parse_gpu_mode(const std::string& s, GpuMode& out) {
    if (s == "blur")     { out = GpuMode::Blur;     return true; }
    if (s == "blurgray") { out = GpuMode::BlurGray; return true; }
    if (s == "front")    { out = GpuMode::Front;    return true; }
    if (s == "clahe")    { out = GpuMode::Clahe;    return true; }
    if (s == "all")      { out = GpuMode::All;      return true; }
    return false;
}

// Channels of the GPU output frame (input is always BGR).
inline int gpu_out_channels(GpuMode m) { return m == GpuMode::Blur ? 3 : 1; }

// True if the GPU input is the decoded frame and the GPU resizes (Front and later modes).
inline bool gpu_mode_resizes(GpuMode m) {
    return m == GpuMode::Front || m == GpuMode::Clahe || m == GpuMode::All;
}

// True if the GPU runs CLAHE (Clahe and All).
inline bool gpu_mode_clahe(GpuMode m) { return m == GpuMode::Clahe || m == GpuMode::All; }

// True if the GPU runs every stage (Sobel and sharpen too); the GPU output is the final frame.
inline bool gpu_mode_all(GpuMode m) { return m == GpuMode::All; }