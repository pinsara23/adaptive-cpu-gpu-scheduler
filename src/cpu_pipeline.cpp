#include "cpu_pipeline.hpp"
#include "filters.hpp"

cv::Mat process_tail_gray_cpu(const cv::Mat& gray,
                              int frame_id,
                              TraceManager& tracer,
                              const std::string& resource) {
    CV_Assert(gray.type() == CV_8UC1);

    tracer.recordEvent(frame_id, "clahe", "start", resource);
    cv::Mat clahe = filters::apply_clahe(gray);
    tracer.recordEvent(frame_id, "clahe", "end", resource);

    tracer.recordEvent(frame_id, "sobel", "start", resource);
    cv::Mat sobel = filters::apply_sobel(clahe);
    tracer.recordEvent(frame_id, "sobel", "end", resource);

    tracer.recordEvent(frame_id, "sharpen", "start", resource);
    cv::Mat sharp = filters::apply_sharpen(sobel);
    tracer.recordEvent(frame_id, "sharpen", "end", resource);

    return sharp;
}

cv::Mat process_tail_cpu(const cv::Mat& blurred,
                         int frame_id,
                         TraceManager& tracer,
                         const std::string& resource) {
    CV_Assert(blurred.type() == CV_8UC3);

    tracer.recordEvent(frame_id, "gray", "start", resource);
    cv::Mat gray = filters::apply_gray(blurred);
    tracer.recordEvent(frame_id, "gray", "end", resource);

    return process_tail_gray_cpu(gray, frame_id, tracer, resource);
}

cv::Mat process_frame_cpu(const cv::Mat& input,
                          int frame_id,
                          TraceManager& tracer,
                          const std::string& resource,
                          int width,
                          int height) {
    tracer.recordEvent(frame_id, "resize", "start", resource);
    cv::Mat resized = filters::resize_frame(input, width, height);
    tracer.recordEvent(frame_id, "resize", "end", resource);

    tracer.recordEvent(frame_id, "blur", "start", resource);
    cv::Mat blurred = filters::apply_blur(resized);
    tracer.recordEvent(frame_id, "blur", "end", resource);

    return process_tail_cpu(blurred, frame_id, tracer, resource);
}

cv::Mat process_tail_after_gpu(const cv::Mat& gpu_out, GpuMode mode,
                               int frame_id, TraceManager& tracer,
                               const std::string& resource) {
    return gpu_out_channels(mode) == 1
        ? process_tail_gray_cpu(gpu_out, frame_id, tracer, resource)
        : process_tail_cpu(gpu_out, frame_id, tracer, resource);
}