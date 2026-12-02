#pragma once
#include <string>

// GPU placement: the GPU runs a prefix of the stage chain, the CPU runs the rest
// (process_tail_after_gpu). Each mode extends the previous one by GPU stages.
//   Blur:     resized BGR -> blur -> BGR (Stage 5; --gpu=blur)
//   BlurGray: resized BGR -> blur -> BGR2GRAY -> gray (step 2a; --gpu=blurgray)
//   Front:    decoded BGR -> resize -> blur -> BGR2GRAY -> gray (step 2b; --gpu=front)
//   Clahe:    decoded BGR -> resize -> blur -> BGR2GRAY -> CLAHE -> gray (step 4a;
//             selectable with --gpu=clahe from step 4a.3, checks only until then)
enum class GpuMode { Blur, BlurGray, Front, Clahe };

inline const char* gpu_mode_name(GpuMode m) {
    switch (m) {
        case GpuMode::Blur:     return "blur";
        case GpuMode::BlurGray: return "blurgray";
        case GpuMode::Front:    return "front";
        case GpuMode::Clahe:    return "clahe";
    }
    return "?";
}

// Step 4a.2: "clahe" is deliberately NOT accepted yet; A6/A7/A8 still need their Clahe
// tail and stage-in (step 4a.3). Until then only CLAHE_CHECK uses GpuMode::Clahe.
inline bool parse_gpu_mode(const std::string& s, GpuMode& out) {
    if (s == "blur")     { out = GpuMode::Blur;     return true; }
    if (s == "blurgray") { out = GpuMode::BlurGray; return true; }
    if (s == "front")    { out = GpuMode::Front;    return true; }
    return false;
}

// Channels of the GPU output frame (input is always BGR).
inline int gpu_out_channels(GpuMode m) { return m == GpuMode::Blur ? 3 : 1; }

// True if the GPU input is the decoded frame and the GPU resizes (Front and later modes).
inline bool gpu_mode_resizes(GpuMode m) { return m == GpuMode::Front || m == GpuMode::Clahe; }

// True if the GPU runs CLAHE (the CPU tail then starts at Sobel).
inline bool gpu_mode_clahe(GpuMode m) { return m == GpuMode::Clahe; }