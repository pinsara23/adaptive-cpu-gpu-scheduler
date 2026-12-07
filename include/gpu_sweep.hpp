#pragma once
#include <string>
#include <vector>

// A9 pre-study: GPU-only configuration sweep (command GPU_SWEEP). Not an algorithm.
// args = "key=value[,value...]" strings: mode (blur,blurgray,front,clahe,all), res, streams,
// block, frames, reps, warmup, src_scale, content (random|video), video (path), out.
// Returns 0 = all GPU outputs exact, 1 = an exactness check failed.
// Throws std::invalid_argument on bad arguments, std::runtime_error on CUDA/file errors.
int run_gpu_sweep(const std::vector<std::string>& args);