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

// GPU step 4a: Clahe mode (resize -> blur -> gray -> CLAHE on the GPU). Checks, on synthetic
// sizes/contents and every video frame: (1) the GPU gray before CLAHE vs the CPU front,
// (2) the GPU CLAHE output vs the CPU chain (front + apply_clahe), and (3) stage-isolated:
// apply_clahe applied to the GPU's own gray vs the GPU CLAHE output. Same return codes.
int run_gpu_clahe_check(const std::string& input_path, int tolerance, BlockShape block = {});

// GPU step 4b: All mode (every stage on the GPU). Per stage boundary on synthetic
// sizes/contents and every video frame: front (gray), clahe, sobel and final vs the CPU
// chain, plus stage-isolated Sobel (apply_sobel on the GPU's CLAHE output) and sharpen
// (apply_sharpen on the GPU's Sobel output). Same return codes.
int run_gpu_all_check(const std::string& input_path, int tolerance, BlockShape block = {});