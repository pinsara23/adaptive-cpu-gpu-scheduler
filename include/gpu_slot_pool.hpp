#pragma once
#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
#include "gpu_blur.hpp"

// A fixed pool of S GPU "slots". Each slot = one CUDA stream + its own device buffers
// (a GpuBlur5 without host buffers). A thread acquires a free slot, runs one frame on
// it and releases it, so at most S frames are on the GPU at once and no two frames
// ever share device buffers. acquire() blocks while all slots are busy (a counting
// semaphore built from a mutex, a condition variable and a free list).
class GpuSlotPool {
public:
    GpuSlotPool(int num_slots, int width, int height, int channels,
                GpuMode mode = GpuMode::Blur, int src_width = 0, int src_height = 0) {
        if (num_slots < 1) throw std::invalid_argument("GpuSlotPool: need >= 1 slot");
        for (int i = 0; i < num_slots; ++i) {
            slots_.push_back(std::make_unique<GpuBlur5>(width, height, channels, false, mode,
                                                        src_width, src_height));
            free_.push_back(i);
        }
    }

    // Host input / output bytes every slot uses (all slots share one mode).
    size_t in_bytes()  const { return slots_.front()->in_bytes(); }
    size_t out_bytes() const { return slots_.front()->out_bytes(); }

    int size() const { return static_cast<int>(slots_.size()); }

    int acquire() {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return !free_.empty(); });
        const int s = free_.back();
        free_.pop_back();
        return s;
    }

    void release(int s) {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            free_.push_back(s);
        }
        cv_.notify_one();
    }

    // Destroys slots n..size()-1 (stream + device buffers), which must all be free (not
    // acquired). Used by A9 after tuning (decision D4) to release the VRAM of slots it will
    // not use again. Afterwards acquire() only returns slots 0..n-1.
    void shrink_to(int n) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (n < 1 || n > static_cast<int>(slots_.size()))
            throw std::invalid_argument("GpuSlotPool::shrink_to: slot count out of range");
        for (int s = n; s < static_cast<int>(slots_.size()); ++s)
            if (std::find(free_.begin(), free_.end(), s) == free_.end())
                throw std::logic_error("GpuSlotPool::shrink_to: slot still in use");
        free_.erase(std::remove_if(free_.begin(), free_.end(), [n](int s) { return s >= n; }),
                    free_.end());
        slots_.resize(static_cast<size_t>(n));   // unique_ptr destructors free the GPU resources
    }

    GpuBlur5& slot(int s) { return *slots_[s]; }

private:
    std::vector<std::unique_ptr<GpuBlur5>> slots_;
    std::vector<int> free_;
    std::mutex mtx_;
    std::condition_variable cv_;
};