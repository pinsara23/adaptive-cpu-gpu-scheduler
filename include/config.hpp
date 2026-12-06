#pragma once
#include "gpu_mode.hpp"

namespace config {
    // Working resolution for the CPU pipeline. One definition for the whole project.
    constexpr int TARGET_WIDTH  = 1280;
    constexpr int TARGET_HEIGHT = 720;

    // CLAHE parameters, shared by filters::apply_clahe (CPU) and GpuMode::Clahe (GPU),
    // so the two can never drift apart.
    constexpr double CLAHE_CLIP_LIMIT = 2.0;
    constexpr int    CLAHE_TILES      = 8;   // CLAHE_TILES x CLAHE_TILES tile grid

    // A8 (Stage 6): DEFAULT number of GPU streams (frames in flight) of the GPU stage
    // thread, used when S is not given on the command line (A8 T R [S]). Kept at 2
    // (Finding 18) so earlier A8 results stay comparable; in all mode S limits A8
    // (Finding 45). Spare pinned pairs beyond R + S + T: A8_POOL_SLACK (override: HPC_A8_SLACK).
    constexpr int A8_GPU_STREAMS = 2;
    constexpr int A8_POOL_SLACK  = 4;

    // Compute-only benchmarking mode (--no-encode): frames are fully processed
    // but never written. Default false, so normal runs are unchanged.
    inline bool no_encode = false;

    // GPU placement for A6-A8 (--gpu=blur|blurgray|front|clahe|all). Default = blur (Stage 5 behaviour).
    inline GpuMode gpu_mode = GpuMode::Blur;
}