// A8 (Stage 6): CPU-GPU overlapped STAGE pipeline, and the shared pipeline used by A9.
//
//   main (decode) -> Q1[20] -> R resize workers -> Q2[K] -> 1 GPU thread (async streams)
//                 -> Q3[K] -> T tail workers -> FrameReorder (in-order encode)
//
// Unlike A7 (each worker runs every stage and blocks on the GPU), each stage here has its
// own threads, so CPU and GPU work on different frames at the same time and no CPU tail
// thread ever waits for the GPU.
//
// GPU frames in flight: at most `limit`, a run-time value (A9.1). The pool has pool_streams
// slots; A8 keeps limit = S fixed (A8 T R [S], default config::A8_GPU_STREAMS = 2), A9 passes
// an InFlightPolicy that changes the limit while running (stage_pipeline.hpp).
//
// Buffer ownership: a frame owns one pinned in/out pair (PinnedPairPool, K pairs) from
// resize until its tail has finished; queue pushes transfer ownership. Q2/Q3 have
// capacity K, so pushes into them can never block (enforced with try_push: a failed
// push is an invariant violation and aborts the run). K = R + pool_streams + T + slack.
//
// Liveness: a resize worker acquires a pair BEFORE popping Q1, so frames leave Q1 in
// decode order already owning a pair (no frame waits for a pair after it was dequeued).
// Overtaking is then bounded by (R-1) + (T-1), far below the reorder capacity (60).
//
// Only compiled in CUDA builds (listed with the other GPU sources in CMakeLists.txt).

#include "pipeline.hpp"
#include "stage_pipeline.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bounded_queue.hpp"
#include "config.hpp"
#include "cpu_pipeline.hpp"
#include "cpu_topology.hpp"
#include "filters.hpp"
#include "frame_reorder.hpp"
#include "frame_task.hpp"
#include "gpu_blur.hpp"
#include "gpu_slot_pool.hpp"
#include "pinned_pair_pool.hpp"
#include "trace_manager.hpp"

namespace {

using Clock = std::chrono::steady_clock;

// What travels through Q2 and Q3: no pixels, only the index of the frame's pinned pair.
struct A8Packet {
    int frame_id = -1;
    double video_timestamp = 0.0;
    int pair = -1;
};

// Per-thread time accounting (written only by its own thread; summed after join).
struct A8Stats {
    double busy_ms = 0.0;      // useful work
    double wait_in_ms = 0.0;   // waiting for input (starved by the stage upstream)
    double wait_out_ms = 0.0;  // blocked by the stage downstream / GPU completion / reorder
    long frames = 0;
};

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

bool pin_current_thread(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (*end != '\0') throw std::invalid_argument(std::string(name) + " must be an integer");
    return static_cast<int>(x);
}

A8Stats sum_stats(const std::vector<A8Stats>& v) {
    A8Stats a;
    for (const auto& s : v) {
        a.busy_ms += s.busy_ms;
        a.wait_in_ms += s.wait_in_ms;
        a.wait_out_ms += s.wait_out_ms;
        a.frames += s.frames;
    }
    return a;
}

[[noreturn]] void fatal(const char* who, int id, const char* what) {
    // A lost frame would stall the reorder buffer forever, so any thread error is fatal.
    std::fprintf(stderr, "A8 %s %d failed: %s\n", who, id, what);
    std::_Exit(2);
}

// Test policy for A9.1 (HPC_A8_CYCLE=<n>): cycles the in-flight limit 1, 2, ..., max, 1, ...
// every n completed frames, so every limit and every transition is exercised. Output must
// stay md5-identical. Development check only, not a tuning policy.
class CyclePolicy : public InFlightPolicy {
public:
    CyclePolicy(int max_limit, int step)
        : max_(max_limit), step_(step), frames_at_(static_cast<size_t>(max_limit) + 1, 0) {}

        int on_frame_done(long done, Clock::time_point, int limit, int /*in_flight*/) override {
        frames_at_[static_cast<size_t>(limit)]++;
        if (done % step_ != 0) return limit;
        ++changes_;
        return limit % max_ + 1;   // 1..max, wrapping
    }

    void report() override {
        std::printf("A8 cycle test: %ld limit changes (every %d frames); frames completed per limit:",
                    changes_, step_);
        for (int l = 1; l <= max_; ++l) std::printf(" %d:%ld", l, frames_at_[static_cast<size_t>(l)]);
        std::printf("\n");
    }

private:
    int max_, step_;
    long changes_ = 0;
    std::vector<long> frames_at_;
};

}  // namespace

void run_stage_pipeline(const StagePipelineConfig& cfg, InFlightPolicy* policy) {
    const int num_tail = cfg.num_tail;
    const int num_resize = cfg.num_resize;
    const int S = cfg.pool_streams;                 // slots created = largest in-flight limit
    if (num_tail < 1 || num_resize < 1 || S < 1)
        throw std::invalid_argument("stage pipeline needs tail, resize and pool_streams >= 1");
    if (cfg.initial_limit < 1 || cfg.initial_limit > S)
        throw std::invalid_argument("stage pipeline: initial_limit must be in 1..pool_streams");
    const int slack = env_int("HPC_A8_SLACK", config::A8_POOL_SLACK);
    if (slack < 0) throw std::invalid_argument("HPC_A8_SLACK must be >= 0");
    const int K = num_resize + S + num_tail + slack;
    const GpuMode mode = config::gpu_mode;
    const char* name = cfg.name.c_str();

    // Pinning is opt-in (Stage 6 finding): the plain P-then-E order put tail workers, and with
    // them the serial encode, on E-cores (full mode ~13% slower, compute-only no gain).
    // Default = unpinned, like A4/A7. HPC_A8_PIN=1 enables cpu_assignment_order() placement.
    const bool pin = env_int("HPC_A8_PIN", 0) != 0;

    std::cout << "Executing " << name << ": CPU-GPU Stage Pipeline (" << num_tail << " tail workers, "
              << num_resize << (gpu_mode_resizes(mode) ? " stage-in" : " resize") << " workers, "
              << S << " GPU streams, " << K << " pinned pairs, GPU mode: " << gpu_mode_name(mode) << ")...\n";
    if (policy)
        std::cout << name << " in-flight limit: run-time policy, initial " << cfg.initial_limit
                  << " of " << S << " slots\n";
    
    TraceManager tracer("../traces/" + cfg.trace_prefix + "_trace.csv");

    cv::VideoCapture cap(cfg.input_path);
    if (!cap.isOpened()) { std::cerr << "Error: Could not open input video at " << cfg.input_path << "\n"; return; }

    const int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    const int W = config::TARGET_WIDTH;
    const int H = config::TARGET_HEIGHT;
    const int SW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));    // decoded frame size
    const int SH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const char* r_role = gpu_mode_resizes(mode) ? "stagein" : "resize";   // what the R stage does

    cv::VideoWriter writer(cfg.output_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           cap.get(cv::CAP_PROP_FPS), cv::Size(W, H), false);
    if (!writer.isOpened()) {
        std::cerr << "Error: Could not open output video for writing: " << cfg.output_path << "\n";
        return;
    }
    FrameReorder reorder(writer, tracer, total_frames);

    // Thread placement (decision D3): main, GPU thread, resize workers, tail workers, in
    // cpu_assignment_order(). Capture and writer are opened above, before any pinning,
    // so FFmpeg's own threads keep the default affinity (as in A5).
    const std::vector<int> order = cpu_assignment_order();
    const int n_threads = 2 + num_resize + num_tail;
    auto cpu_of = [&order](int i) { return order[static_cast<size_t>(i) % order.size()]; };
    if (pin) {
        std::cout << name << " pinning: main -> CPU " << cpu_of(0) << ", gpu -> " << cpu_of(1) << ", resize ->";
        for (int i = 0; i < num_resize; ++i) std::cout << " " << cpu_of(2 + i);
        std::cout << ", tail ->";
        for (int i = 0; i < num_tail; ++i) std::cout << " " << cpu_of(2 + num_resize + i);
        std::cout << "\n";
        if (static_cast<size_t>(n_threads) > order.size())
            std::cerr << "Warning: " << name << " uses " << n_threads << " threads but only " << order.size()
                      << " CPUs are available; some threads share a CPU.\n";
    } else {
        std::cout << name << " pinning: off (default; HPC_A8_PIN=1 enables)\n";    
    }

    // GPU setup (excluded from Total Time, reported separately): S slots (stream + device
    // buffers), K pinned pairs (allocated and touched), one warm-up frame per slot.
    const auto setup_t0 = Clock::now();
    
    GpuSlotPool slots(S, W, H, 3, mode, SW, SH);
    PinnedPairPool pairs(K, slots.in_bytes(), slots.out_bytes());
    
    for (int s = 0; s < S; ++s) slots.slot(s).run_sync(pairs.in(0), pairs.out(0));
    const double setup_s = std::chrono::duration<double>(Clock::now() - setup_t0).count();

    std::vector<std::string> slot_names;
    for (int s = 0; s < S; ++s) slot_names.push_back("GPU_S" + std::to_string(s));

    BoundedQueue<FrameTask> q1(20);
    BoundedQueue<A8Packet> q2(static_cast<size_t>(K));
    BoundedQueue<A8Packet> q3(static_cast<size_t>(K));
    std::atomic<int> resize_alive{num_resize};

    A8Stats main_st, gpu_st;
    std::vector<A8Stats> resize_st(num_resize), tail_st(num_tail);

    struct GpuRecord { int frame_id; int slot; int pair; double submit_to_done_ms; GpuBlurTimings t; int limit; Clock::time_point done; };
    std::vector<GpuRecord> gpu_records;   // written only by the GPU thread
    gpu_records.reserve(total_frames > 0 ? static_cast<size_t>(total_frames) : 1024);

    // A9.3 (decision D4): record of the one-time slot shrink, written only by the GPU thread.
    struct ShrinkInfo { bool done = false; int before = 0, after = 0, drained = 0; long at_frame = 0;
                        size_t free_before = 0, free_after = 0; double ms = 0.0; };
    ShrinkInfo shrink;

    // ---- R workers: [pool wait] -> pop Q1 -> resize (or stage-in copy when the GPU resizes) into pinned in -> Q2 ----
    auto resize_func = [&](int id) {
        try {
            if (pin && !pin_current_thread(cpu_of(2 + id)))
                std::fprintf(stderr, "Warning: failed to pin %s resize worker %d\n", name, id);
            const std::string tname = cfg.name + "_RESIZE_" + std::to_string(id);
            A8Stats& st = resize_st[id];
            FrameTask task;
            while (true) {
                const auto t0 = Clock::now();
                const int p = pairs.acquire();          // pair first: keeps Q1 order (liveness)
                const auto t1 = Clock::now();
                if (!q1.pop(task)) { pairs.release(p); break; }
                const auto t2 = Clock::now();

                stage_gpu_input(task.input_frame, mode, pairs.in(p), slots.in_bytes(), W, H,
                                task.frame_id, tracer, tname);
                task.input_frame.release();
                const auto t3 = Clock::now();

                if (!q2.try_push(A8Packet{task.frame_id, task.video_timestamp, p}))
                    throw std::runtime_error("Q2 push would block (pair-pool invariant violated)");

                st.wait_out_ms += ms_between(t0, t1);   // pool wait = back-pressure
                st.wait_in_ms  += ms_between(t1, t2);   // Q1 empty = decode too slow
                st.busy_ms     += ms_between(t2, t3);
                st.frames++;
            }
            if (resize_alive.fetch_sub(1) == 1) q2.finish();   // last resize worker closes Q2
        } catch (const std::exception& e) { fatal("resize worker", id, e.what()); }
    };

    // ---- GPU thread: async submit up to `limit` frames, complete oldest first -> Q3 ----
    auto gpu_func = [&]() {
        try {
            if (pin && !pin_current_thread(cpu_of(1)))
                std::fprintf(stderr, "Warning: failed to pin %s GPU thread\n", name);
            struct InFlight { A8Packet pkt; int slot; Clock::time_point submitted; };
            std::deque<InFlight> inflight;
            bool input_open = true;
            int limit = cfg.initial_limit;   // run-time in-flight limit (fixed without a policy)
            long done = 0;

            // Complete the oldest frame. Only after D2H has finished may the tail read
            // pairs.out(pair), so Q3 gets the packet only after wait(). Returns the completion time.
            auto complete_oldest = [&]() -> Clock::time_point {
                InFlight f = inflight.front();
                inflight.pop_front();
                const auto t0 = Clock::now();
                const GpuBlurTimings t = slots.slot(f.slot).wait();
                const auto t1 = Clock::now();
                tracer.recordEvent(f.pkt.frame_id, "blur", "end", slot_names[f.slot]);
                slots.release(f.slot);
                gpu_st.wait_out_ms += ms_between(t0, t1);
                gpu_st.frames++;
                gpu_records.push_back({f.pkt.frame_id, f.slot, f.pkt.pair, ms_between(f.submitted, t1), t, limit, t1});
                if (!q3.try_push(std::move(f.pkt)))
                    throw std::runtime_error("Q3 push would block (pair-pool invariant violated)");
                return t1;
            };

            while (true) {
                // 1) Fill free slots up to the limit. Block on Q2 only when nothing is on the GPU.
                //    If the policy lowered the limit below the current in-flight count, nothing
                //    is submitted until enough frames have completed.
                while (input_open && static_cast<int>(inflight.size()) < limit) {
                    A8Packet pkt;
                    if (inflight.empty()) {
                        const auto t0 = Clock::now();
                        const bool got = q2.pop(pkt);
                        gpu_st.wait_in_ms += ms_between(t0, Clock::now());
                        if (!got) { input_open = false; break; }   // Q2 finished and drained
                    } else if (!q2.try_pop(pkt)) {
                        break;                                       // nothing ready: complete oldest
                    }
                    const auto t0 = Clock::now();
                    const int s = slots.acquire();                   // never blocks: < limit <= slots
                    tracer.recordEvent(pkt.frame_id, "blur", "start", slot_names[s]);
                    slots.slot(s).enqueue(pairs.in(pkt.pair), pairs.out(pkt.pair));
                    gpu_st.busy_ms += ms_between(t0, Clock::now());
                    inflight.push_back({pkt, s, t0});
                }
                // Reached with nothing in flight only after Q2 is finished and drained.
                if (inflight.empty()) break;

                // 2) Complete the oldest frame.
                const auto t1 = complete_oldest();
                ++done;

                // 3) Policy (A9): may change the limit, and once may ask to free unused slots.
                if (policy) {
                    limit = std::clamp(policy->on_frame_done(done, t1, limit,
                                                             static_cast<int>(inflight.size()) + 1),
                                       1, slots.size());
                    const int keep = policy->slots_to_keep();
                    if (keep > 0 && keep < slots.size()) {
                        // D4: drain every in-flight frame (all slots free), then destroy slots keep..
                        const auto d0 = Clock::now();
                        shrink.drained = static_cast<int>(inflight.size());
                        while (!inflight.empty()) { complete_oldest(); ++done; }
                        size_t total = 0;
                        gpu_mem_info(shrink.free_before, total);
                        shrink.before = slots.size();
                        slots.shrink_to(keep);
                        gpu_mem_info(shrink.free_after, total);
                        shrink.after = keep;
                        shrink.at_frame = done;
                        shrink.ms = ms_between(d0, Clock::now());
                        shrink.done = true;
                        limit = std::min(limit, keep);
                    }
                }
            }
            q3.finish();
        } catch (const std::exception& e) { fatal("GPU thread", 0, e.what()); }
    };

    // ---- Tail workers: pop Q3 -> CPU tail of the GPU mode (process_tail_after_gpu) from pinned
    //      `out` -> release pair -> reorder ----
    auto tail_func = [&](int id) {
        try {
            if (pin && !pin_current_thread(cpu_of(2 + num_resize + id)))
                std::fprintf(stderr, "Warning: failed to pin %s tail worker %d\n", name, id);
            const std::string tname = cfg.name + "_TAIL_" + std::to_string(id);
            A8Stats& st = tail_st[id];
            A8Packet pkt;
            while (true) {
                const auto t0 = Clock::now();
                if (!q3.pop(pkt)) break;
                const auto t1 = Clock::now();

                cv::Mat gpu_result(H, W, CV_8UC(gpu_out_channels(mode)), pairs.out(pkt.pair));
                FrameTask task;
                task.frame_id = pkt.frame_id;
                task.video_timestamp = pkt.video_timestamp;
                task.output_frame = process_tail_after_gpu(gpu_result, mode, pkt.frame_id, tracer, tname);
                CV_Assert(task.output_frame.data != gpu_result.data);  // tail must not alias the pair
                pairs.release(pkt.pair);   // release BEFORE reorder: a waiting frame holds no pair
                const auto t2 = Clock::now();

                reorder.push_and_write(std::move(task));   // in full mode may include encoding
                const auto t3 = Clock::now();

                st.wait_in_ms  += ms_between(t0, t1);
                st.busy_ms     += ms_between(t1, t2);
                st.wait_out_ms += ms_between(t2, t3);
                st.frames++;
            }
        } catch (const std::exception& e) { fatal("tail worker", id, e.what()); }
    };

    std::vector<std::thread> threads;
    threads.emplace_back(gpu_func);
    for (int i = 0; i < num_resize; ++i) threads.emplace_back(resize_func, i);
    for (int i = 0; i < num_tail; ++i) threads.emplace_back(tail_func, i);

    // Pin main after launching the workers (they pin themselves) and before the timer.
    if (pin && !pin_current_thread(cpu_of(0)))
        std::fprintf(stderr, "Warning: failed to pin %s main thread\n", name);

    int current_frame_id = 0;
    const std::string main_name = cfg.name + "_MAIN";
    const auto start_time = Clock::now();

    // ---- Main thread = decode stage ----
    while (true) {
        FrameTask task;   // fresh Mat per read: no clone needed, the frame is never reused
        const auto t0 = Clock::now();
        tracer.recordEvent(current_frame_id, "decode", "start", main_name);
        if (!cap.read(task.input_frame) || task.input_frame.empty()) break;
        tracer.recordEvent(current_frame_id, "decode", "end", main_name);
        const auto t1 = Clock::now();

        task.frame_id = current_frame_id;
        task.video_timestamp = cap.get(cv::CAP_PROP_POS_MSEC);
        tracer.recordEvent(current_frame_id, "enqueue", "start", main_name);
        q1.push(std::move(task));
        tracer.recordEvent(current_frame_id, "enqueue", "end", main_name);
        const auto t2 = Clock::now();

        main_st.busy_ms     += ms_between(t0, t1);
        main_st.wait_out_ms += ms_between(t1, t2);
        main_st.frames++;
        current_frame_id++;
        if (current_frame_id % 50 == 0) {
            std::cout << "Decoded & Dispatched " << current_frame_id << " / " << total_frames << " frames...\n";
        }
    }

    q1.finish();
    for (auto& t : threads) t.join();

    const bool ok = reorder.finalize(current_frame_id);

    cap.release();
    writer.release();
    const auto end_time = Clock::now();
    const std::chrono::duration<double> elapsed = end_time - start_time;

    tracer.flush();

    // Per-frame GPU timings (written after timing stops). `limit` (appended column) = the
    // in-flight limit in force when the frame completed.
    std::vector<double> h2d, rsz, kern, clh, sob, shp, d2h, lat;
    std::ofstream csv("../traces/" + cfg.trace_prefix + "_gpu_timings.csv");
    csv << "frame_id,slot,pair,h2d_ms,resize_ms,kernel_ms,d2h_ms,submit_to_done_ms,clahe_ms,sobel_ms,sharpen_ms,limit,done_ms\n";    
    for (const auto& r : gpu_records) {
        csv << r.frame_id << ',' << r.slot << ',' << r.pair << ',' << r.t.h2d_ms << ','
            << r.t.resize_ms << ',' << r.t.kernel_ms << ',' << r.t.d2h_ms << ','
            << r.submit_to_done_ms << ',' << r.t.clahe_ms << ',' << r.t.sobel_ms << ','
            << r.t.sharpen_ms << ',' << r.limit << ',' << ms_between(start_time, r.done) << '\n';        
        h2d.push_back(r.t.h2d_ms); rsz.push_back(r.t.resize_ms); kern.push_back(r.t.kernel_ms);
        clh.push_back(r.t.clahe_ms); sob.push_back(r.t.sobel_ms); shp.push_back(r.t.sharpen_ms);
        d2h.push_back(r.t.d2h_ms); lat.push_back(r.submit_to_done_ms);
    }

    std::cout << "Pipeline " << name << (ok ? " finished successfully.\n" : " finished WITH ERRORS.\n");
    std::cout << "Total Frames: " << current_frame_id << "\n";
    std::cout << "Frames Emitted: " << reorder.frames_emitted() << "\n";
    std::cout << "Total Time:   " << elapsed.count() << " seconds\n";
    std::cout << "GPU Setup Time: " << setup_s << " seconds (excluded from Total Time)\n";
    std::printf("GPU %s per frame (median, CUDA events): H2D %.3f ms, resize %.3f ms, kernels %.3f ms, "
                "CLAHE %.3f ms, Sobel %.3f ms, sharpen %.3f ms, D2H %.3f ms; submit-to-done (host) %.3f ms\n",
                gpu_mode_name(mode), median_of(h2d), median_of(rsz), median_of(kern), median_of(clh),
                median_of(sob), median_of(shp), median_of(d2h), median_of(lat));

    // Stage summary: per-frame means; util = busy / (threads x Total Time).
    const double total_ms = elapsed.count() * 1000.0;
    auto line = [total_ms](const char* role, int n, const A8Stats& s,
                           const char* in_name, const char* out_name) {
        const double f = s.frames > 0 ? static_cast<double>(s.frames) : 1.0;
        std::printf("  %-6s x%-2d busy %6.3f  util %5.1f%%  %-14s %6.3f  %-17s %6.3f\n",
                    role, n, s.busy_ms / f, 100.0 * s.busy_ms / (n * total_ms),
                    in_name, s.wait_in_ms / f, out_name, s.wait_out_ms / f);
    };
    std::printf("%s stage summary (ms/frame; util = busy / (threads x Total Time)):\n", name);
    line("decode", 1, main_st, "-", "Q1 push wait");
    line("gpu", 1, gpu_st, "Q2 pop wait", "GPU done wait");
    line("tail", num_tail, sum_stats(tail_st), "Q3 pop wait", "reorder(+encode)");
    line(r_role, num_resize, sum_stats(resize_st), "Q1 pop wait", "pool wait");

    if (policy) policy->report();
    if (shrink.done)
        std::printf("%s slots freed after frame %ld: %d -> %d (drained %d in-flight frames, %.2f ms incl. freeing); "
                    "VRAM free %.1f -> %.1f MB (%.1f MB released)\n",
                    name, shrink.at_frame, shrink.before, shrink.after, shrink.drained, shrink.ms,
                    shrink.free_before / 1e6, shrink.free_after / 1e6,
                    (static_cast<double>(shrink.free_after) - static_cast<double>(shrink.free_before)) / 1e6);
}

// A8: the stage pipeline with a fixed in-flight limit S. HPC_A8_CYCLE=<n> (development test,
// A9.1) instead cycles the limit 1..S every n completed frames to exercise run-time changes.
void run_a8_stage_pipeline(const std::string& input_path, const std::string& output_path,
                           int num_tail, int num_resize, int num_streams) {
    if (num_streams < 1) throw std::invalid_argument("A8 needs streams >= 1");
    StagePipelineConfig cfg;
    cfg.input_path = input_path;
    cfg.output_path = output_path;
    cfg.num_tail = num_tail;
    cfg.num_resize = num_resize;
    cfg.pool_streams = num_streams;
    cfg.initial_limit = num_streams;

    const int cycle = env_int("HPC_A8_CYCLE", 0);
    if (cycle < 0) throw std::invalid_argument("HPC_A8_CYCLE must be >= 0");
    if (cycle > 0) {
        CyclePolicy policy(num_streams, cycle);
        run_stage_pipeline(cfg, &policy);
    } else {
        run_stage_pipeline(cfg, nullptr);
    }
}