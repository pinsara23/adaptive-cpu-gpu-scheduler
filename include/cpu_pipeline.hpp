#pragma once
#include <string>
#include <opencv2/core.hpp>
#include <cstddef>
#include <cstdint>

#include "trace_manager.hpp"
#include "gpu_mode.hpp"

// Runs the whole CPU chain on a decoded frame: resize -> blur -> gray -> CLAHE -> Sobel ->
// sharpen. Emits one start/end trace event pair per stage.
// `resource` labels the executing worker in the trace (e.g. "CPU_W2").
cv::Mat process_frame_cpu(const cv::Mat& input,
                          int frame_id,
                          TraceManager& tracer,
                          const std::string& resource,
                          int width,
                          int height);

// Runs Gray -> CLAHE -> Sobel -> Sharpen on an already-blurred BGR frame (CPU).
// Shared by process_frame_cpu and by GPU algorithms that blur on the GPU, so the
// stages after blur are the same code in every algorithm.
cv::Mat process_tail_cpu(const cv::Mat& blurred,
                         int frame_id,
                         TraceManager& tracer,
                         const std::string& resource);

// Runs CLAHE -> Sobel -> Sharpen on an already-blurred GRAY frame (CV_8UC1).
// Used directly by GPU modes that return gray (blur+gray fused on the GPU), and by
// process_tail_cpu after its BGR->gray step.
cv::Mat process_tail_gray_cpu(const cv::Mat& gray,
                              int frame_id,
                              TraceManager& tracer,
                              const std::string& resource);

// Runs Sobel -> Sharpen on a CLAHE-enhanced GRAY frame (CV_8UC1).
// CPU tail of GPU modes that run CLAHE on the GPU, and the last part of
// process_tail_gray_cpu, so these two stages are the same code in every algorithm.
cv::Mat process_tail_after_clahe_cpu(const cv::Mat& clahe,
                                     int frame_id,
                                     TraceManager& tracer,
                                     const std::string& resource);

// CPU tail after a GPU stage, chosen by what the GPU already did:
//   Blur             -> BGR out: gray -> CLAHE -> Sobel -> sharpen
//   BlurGray / Front -> gray out: CLAHE -> Sobel -> sharpen
//   Clahe            -> CLAHE-enhanced gray out: Sobel -> sharpen
//   All              -> final frame out: copy-out only (trace event "copy_out"). The GPU output
//                       lives in a pinned buffer that is reused for a later frame (A7 worker
//                       buffer, A8 pinned pair) while the frame may still wait in the reorder
//                       buffer, so the returned frame is always an owning copy.
cv::Mat process_tail_after_gpu(const cv::Mat& gpu_out, GpuMode mode,
                               int frame_id, TraceManager& tracer,
                               const std::string& resource);

// Prepares a decoded frame as GPU input in pinned memory. Modes in which the GPU resizes
// (gpu_mode_resizes: Front, Clahe, All) copy the decoded BGR frame unchanged (traced as
// "stage_in"); the other modes resize it to width x height on the CPU (traced as "resize").
// in_bytes = the GPU object's in_bytes().
void stage_gpu_input(const cv::Mat& decoded, GpuMode mode, uint8_t* pinned_in, size_t in_bytes,
                     int width, int height, int frame_id, TraceManager& tracer,
                     const std::string& resource);