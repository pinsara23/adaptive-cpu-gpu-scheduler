#pragma once
#include <string>
#include <opencv2/core.hpp>
#include <cstddef>
#include <cstdint>

#include "trace_manager.hpp"
#include "gpu_mode.hpp"

// Runs Gray -> CLAHE -> Sobel -> Sharpen on an already-blurred BGR frame (CPU).
// Emits the same start/end trace events as the original inline code.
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

// CPU tail after a GPU stage: Blur returns BGR (gray conversion still on the CPU),
// BlurGray returns gray (tail starts at CLAHE).
cv::Mat process_tail_after_gpu(const cv::Mat& gpu_out, GpuMode mode,
                               int frame_id, TraceManager& tracer,
                               const std::string& resource);

// Prepares a decoded frame as GPU input in pinned memory. Front mode copies the decoded BGR
// frame unchanged (the GPU resizes; traced as "stage_in"); the other modes resize it to
// width x height on the CPU (traced as "resize"). in_bytes = the GPU object's in_bytes().
void stage_gpu_input(const cv::Mat& decoded, GpuMode mode, uint8_t* pinned_in, size_t in_bytes,
                     int width, int height, int frame_id, TraceManager& tracer,
                     const std::string& resource);