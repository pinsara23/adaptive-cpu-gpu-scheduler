#pragma once
#include <cstddef>
#include <string>

// Properties of the current CUDA device that A9 records and uses (no CUDA headers here,
// so .cpp code can call it, as with gpu_mem_info in gpu_blur.hpp).
struct GpuDeviceInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    int async_engines = 0;          // copy engines that can overlap kernels (0 = no overlap)
    bool concurrent_kernels = false;
    size_t free_bytes = 0, total_bytes = 0;
};

// Queries the current device (creates the CUDA context if needed). Throws on CUDA errors.
GpuDeviceInfo gpu_device_info();