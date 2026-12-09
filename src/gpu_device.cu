#include "gpu_device.hpp"
#include "cuda_check.hpp"

#include <cuda_runtime.h>

GpuDeviceInfo gpu_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    GpuDeviceInfo d;
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.sm_count = p.multiProcessorCount;
    d.async_engines = p.asyncEngineCount;
    d.concurrent_kernels = p.concurrentKernels != 0;
    CUDA_CHECK(cudaMemGetInfo(&d.free_bytes, &d.total_bytes));
    return d;
}