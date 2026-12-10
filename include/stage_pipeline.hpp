#pragma once
#include <chrono>
#include <string>

// Shared CPU-GPU stage pipeline (the A8 structure: decode -> R stage-in/resize -> GPU thread
// -> T tail -> reorder) with a RUN-TIME limit on GPU frames in flight.
//   A8: fixed limit (no policy).
//   A9: GPU auto-tuning passes a policy that changes the limit while the video is processed.
// The limit only gates submissions in the GPU thread; slots and pinned pairs are sized for
// pool_streams, so changing it never affects buffer ownership or output correctness.

class InFlightPolicy {
public:
    using Clock = std::chrono::steady_clock;
    virtual ~InFlightPolicy() = default;

    // Called by the GPU thread (only) right after a frame completed (D2H finished) at time t.
    // done      = number of frames completed so far (1, 2, ...),
    // limit     = in-flight limit in force when that frame completed,
    // in_flight = frames that were on the GPU when it completed, including itself (>= 1)
    //             (A9.3b: the GPU's natural demand when the limit does not restrict it).
    // Returns the limit for the next submissions; the pipeline clamps it to [1, slots].
    virtual int on_frame_done(long done, Clock::time_point t, int limit, int in_flight) = 0;

    // Called by the GPU thread right after on_frame_done. Returns how many GPU slots the policy
    // still needs (0 = no change). If it is smaller than the current pool, the GPU thread stops
    // submitting, completes every in-flight frame, destroys the other slots (frees their VRAM)
    // and continues; the policy must not return a limit above that number afterwards (A9.3, D4).
    virtual int slots_to_keep() { return 0; }

    // Called once after the run, after timing has stopped: print / write the policy's report.
    virtual void report() {}
};

struct StagePipelineConfig {
    std::string input_path;
    std::string output_path;
    int num_tail = 6;
    int num_resize = 1;
    int pool_streams = 2;            // GPU slots created = largest possible in-flight limit
    int initial_limit = 2;           // limit at start, 1..pool_streams
    std::string name = "A8";         // header / summary label
    std::string trace_prefix = "a8"; // ../traces/<prefix>_trace.csv, <prefix>_gpu_timings.csv
};

// Runs the whole pipeline. policy may be nullptr (fixed limit = initial_limit).
void run_stage_pipeline(const StagePipelineConfig& cfg, InFlightPolicy* policy);