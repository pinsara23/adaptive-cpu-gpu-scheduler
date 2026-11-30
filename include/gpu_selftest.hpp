#pragma once
#include <string>

#include "gpu_blur.hpp"

// Stage 5a: GPU 5x5 blur vs filters::apply_blur on synthetic images and on every
// resized video frame. Returns 0 = PASS, 1 = FAIL, 2 = setup/CUDA error.
int run_gpu_blur_check(const std::string& input_path, int tolerance, BlockShape block = {});

// GPU step 2a: fused GPU blur+gray (GpuMode::BlurGray) vs filters::apply_blur followed by
// filters::apply_gray, synthetic + every resized video frame. Same return codes.
int run_gpu_gray_check(const std::string& input_path, int tolerance, BlockShape block = {});

// GPU step 2b: Front mode (resize -> blur -> gray on the GPU). Checks the GPU's resized
// frame vs filters::resize_frame AND the final gray vs resize_frame + apply_blur + apply_gray,
// on synthetic sizes and every video frame. Same return codes.
int run_gpu_front_check(const std::string& input_path, int tolerance, BlockShape block = {});