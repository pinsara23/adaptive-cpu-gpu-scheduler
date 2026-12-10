# HPC Project Progress

## Current status
- Current stage: A9 GPU RESOURCE AUTO-TUNING COMPLETE (2026-12-10): implemented (A9.0-A9.3b) and evaluated (A9.4, Findings 52-53). A9 = A8 stage pipeline whose GPU thread chooses S online (explore rounds, occupancy step-down, paired unanimous confirm, paired majority recheck, slot freeing). Evaluation (compute-only, 10 interleaved repeats, unpinned): all mode 3,770 frames A9 1.211 s = 1.24x vs fixed S=2 but 4.9% slower than the best fixed S=8 (constant tuning cost ~57 ms); 37,700 frames A9 within noise of S=8 (11.860 vs 11.835 s, 0.2%) and 1.26x vs S=2; front/clahe: every configuration ties, A9 uses S=1-4 (2-4 slots instead of 8-16); 377 frames: tuning incomplete, A9 14% slower than S=8. Chosen S stable (W1 S=8 in 9/10, W4 final S=8 5/5). Limits: in GPU-bound mode A9 keeps 16 slots (chosen 8 + next larger for rechecks); host pinned memory always sized for S_max; generality not yet tested on a second machine. Final verify on the final code: verify_cpu.sh 55/55 identical, HPC_A8_CYCLE=7 zero-slack long-input run identical (3770). NEXT: A10 (definition first); optional RTX 2060 run (W5)
- Previous stage (implementation detail): A9.0-A9.3b (2026-12-08 to 2026-12-10): --input option + long inputs, shared stage pipeline with run-time in-flight limit, tuner, paired decision rule, slot freeing, occupancy step-down
- Previous stage: A8 run-time stream count COMPLETE (2026-12-07): `A8 T R [S]` (default config::A8_GPU_STREAMS = 2), verify_cpu.sh 51/51, bench_cpu.sh labels T/R/S, interleaved 10-repeat benchmark of A8 1/1 and 4/1 all at S = 1, 2, 4, 8 (Findings 48-49). Result: Finding 45 confirmed inside A8: S is sensitive end-to-end (best vs S=2: 1.16x for 1/1, 1.28x for 4/1), the pipeline keeps 85-92% of S frames in flight, and above S=4 extra frames mostly queue (GPU near saturation at ~0.34 ms/frame); decode (84% busy) is the next limit. A8 1/1 S=8 0.125 s = 18.0x with 4 threads ties A7 8/8 (9 threads)
- Previous stage: GPU roadmap step 4 COMPLETE (2026-12-07): ALL stages on the GPU, bit-exact. 4a CLAHE (GpuMode::Clahe, `--gpu=clahe`, 2026-12-03) and 4b Sobel + sharpen (GpuMode::All, `--gpu=all`, 2026-12-07): ALL_CHECK 0 differences at every stage boundary, A6/A7/A8 md5-identical to A0 (verify_cpu.sh 47/47), benchmarked both modes (Findings 43-47). Best compute-only: A7 8/8 all 0.126 s = 17.8x vs A0; best full mode: A8 4/1 all 2.091 s = 2.09x (encode-bound). KEY RESULT: in all mode the number of frames in flight S sets end-to-end time (A7 4 workers: S=1/2/4/8 = 0.251/0.183/0.139/0.138 s; Finding 45), so A9 now has a real end-to-end target at 720p (revises Finding 36)
- Previous stage: GPU roadmap step 4a COMPLETE (2026-12-03): CLAHE on the GPU; Findings 38-42
- Previous stage: A9 pre-study COMPLETE (2026-12-01): GPU configuration sensitivity sweep (GPU_SWEEP) over GPU mode x working resolution (720p/1080p/4K) x stream count (1-16) x block shape (7 shapes), 5 interleaved repeats; all 315 configurations bit-exact; Findings 34-37. Result: stream count S is a real tuning parameter (best S depends on the GPU mode's bottleneck), block shape is not; at 720p the GPU has 3.6-5.6x headroom over the pipeline's demand, so A9 cannot change end-to-end time on the current workload (revised for all mode by Findings 45, 48)
- Last updated: 2026-12-10
- Official CPU baseline v2 measured on commit b7a2a6c; re-confirmed on f477a60 and f6f573b (medians within noise). Day-to-day machine drift ~5% (A0 noenc 2.18-2.29 s): compare only within one interleaved bench run
- Commits: de2736e + follow-up (CUDA optional build), f477a60 (5a), f6f573b (5b), 8030e35 (GPU setup time, extended CUDA_INFO), 46a308d (5c: A7 + GPU_STREAM_BENCH, old A7 removed), 9a49958 (bench/verify parsing fix), 275a896 (PROGRESS Stage 5), Stage 6 main commit (new A8, before dd0679f), dd0679f (A8 pinning opt-in), 9bf0be7 (Stage 6 benchmark CSVs + older result CSVs), ca1c818 (old 3x3 GPU path removed), 60dd861 (PROGRESS Stage 6), step 2a.1 (tail split), step 2a.2 (BlurGray + GRAY_CHECK + tools/gray_probe.cpp), 51da98d = step 2a.3 (--gpu flag; HEAD for the step 2a benchmarks), PROGRESS step 2a, step 2b.2 (Front mode + FRONT_CHECK + tools/resize_probe.cpp), e956981 = step 2b.3 (--gpu=front in A6/A7/A8; HEAD for the step 2b benchmarks), 532973f / 9566030 (PROGRESS step 2), pre-study P.1 (run-time block shape), P.2 (GPU_SWEEP), aa322af (P.3: full sweep results, summary script, monitor log), front re-run commit (results/gpu_sweep_20261201_003446_front_*), step 4.0 (tools/tail_probe.cpp), 8f8f429 (4a.1 CPU tail split), 54af6c2 (4a.2 GpuMode::Clahe + CLAHE_CHECK + unknown-command fix), 9fe1d3c (4a.3 --gpu=clahe in A6/A7/A8, verify 39 checks), 799c1d6 (main: --gpu error message lists all modes; HEAD for the step 4a benchmarks), 7358ec2 (PROGRESS step 4a + results), Finding 42 diagnostic PROGRESS commit, 36a398c (4b.1 GpuMode::All, Sobel + sharpen kernels, ALL_CHECK, 8 CUDA events), 798f84c (4b.2 --gpu=all in A6/A7/A8, copy-out tail, verify 47 checks; HEAD for the step 4b benchmarks), fc2176d (PROGRESS step 4 + step 4b results), A8 run-time S + verify 51 checks and bench_cpu.sh T/R/S label (HEAD d8e0587 for the A8 S benchmark), PROGRESS A8 S + results, P.4a GPU_SWEEP clahe/all + content=video (HEAD for the re-run), re-run results + summary script 3b

## Stage status
| Stage | Status |
|---|---|
| 1 Environment | Done; all versions recorded below |
| 2 Sequential pipeline (A0) | Done; verified; reference saved (~/hpc_ref/A0_ref.md5, A0_ref.mp4) |
| 3 Timing and tracing | Done for A0-A8: frame_id, decode/copy/enqueue/stage/encode events, CSV export; separate `gray` event (cvtColor) since step 2a; `copy_out` event in all mode; A6/A7/A8 also per-frame CUDA-event CSV (clahe_ms since step 4a, sobel_ms/sharpen_ms since step 4b); A7 traces gpu_wait; A8 prints per-role stage summary. video_timestamp not yet exported |
| 4 CPU algorithms (A1-A5) | Done; all bit-identical to A0; benchmarked in two modes |
| 5 CUDA/GPU | Done (blur-only GPU path): exact GPU blur, error checks, BLUR_CHECK, PCIE_BENCH (5a); A6 single-stream (5b); A7 fixed multi-stream with slot pool and safe buffer reuse, GPU_STREAM_BENCH (5c). All GPU algorithms md5-identical to A0 |
| 6 CPU-GPU overlap (A8) | Done: stage pipeline (decode -> R resize -> GPU thread with S async streams -> T tail -> reorder), pinned-pair pool ownership hand-off, md5-identical to A0 (incl. zero-slack stress), benchmarked both modes and at equal thread budgets. S run-time since 2026-12-07 (`A8 T R [S]`, default 2) |
| GPU roadmap step 2a (R1b) | Done: fused blur+gray kernel exact (GRAY_CHECK), `--gpu=blurgray` in A6/A7/A8, md5-identical to A0 (incl. zero-slack stress), benchmarked both modes |
| GPU roadmap step 2b (front on GPU) | Done: GPU resize exact (resize_probe + FRONT_CHECK), `--gpu=front` in A6/A7/A8 (A8 R stage = stage-in copy), md5-identical to A0 (incl. zero-slack stress), benchmarked both modes and at 9/12-thread budgets |
| A9 pre-study (GPU sensitivity sweep) | Done (2026-12-01): P.1 run-time block shape (exact for all shapes), P.2 GPU_SWEEP command (validated against GPU_STREAM_BENCH), P.3 full sweep + summary script + clock monitoring; front re-run after thermal throttling found; Findings 34-37 |
| GPU roadmap step 4a (CLAHE on GPU) | Done (2026-12-03): 4.0 exactness probe for CLAHE/Sobel/sharpen (tools/tail_probe.cpp, all exact, Finding 38); 4a.1 CPU tail split; 4a.2 GpuMode::Clahe kernels exact (CLAHE_CHECK, Finding 39); 4a.3 `--gpu=clahe` in A6/A7/A8, md5-identical to A0 (39/39 incl. zero-slack stress), benchmarked both modes (Findings 40-42) |
| GPU roadmap step 4b (Sobel + sharpen on GPU) | Done (2026-12-07): 4b.1 GpuMode::All kernels exact (ALL_CHECK, Finding 43); 4b.2 `--gpu=all` in A6/A7/A8 with copy-out tail, md5-identical to A0 (47/47 incl. zero-slack stress), benchmarked both modes incl. an A7 S-sweep (Findings 44-47) |
| A8 run-time stream count | Done (2026-12-07): S.1 `A8 T R [S]` (S >= 1, default config::A8_GPU_STREAMS = 2); S.2 verify_cpu.sh 51/51 (S=1, S=8, blur S=4, zero-slack S=8); S.3 bench_cpu.sh label T/R/S + 10-repeat interleaved compute-only benchmark A8 1/1 and 4/1 all at S=1/2/4/8 with A7 references, clock monitor, single-run stage summaries with mean frames in flight (Findings 48-49) |
| A9 pre-study re-run (clahe/all) | Done (2026-12-07, shorter variant: S x 2 blocks, no full block grid): P.4a GPU_SWEEP clahe/all + real frames (smoke tests incl. skipped_tiles and argument errors); P.4b 720p/1080p/4K, one invocation each from < 55 deg C with clock logs; P.4c summary script (clahe/all kernels, section 3b tie sets), regression vs the old front summary (only 3b added); Findings 50-51 |
| 7 A9 GPU auto-tuning | Done (2026-12-10): A9.0 --input + long inputs (x10, x100) + reference; A9.1 shared stage pipeline with run-time in-flight limit (InFlightPolicy, cycle test); A9.2 tuner + `A9 T R`; A9.2b paired confirm/recheck rule (after an instability diagnostic); A9.3 slot freeing (D4); A9.3b occupancy step-down; A9.4 evaluation W1-W4 (Findings 52-53). Final verify 2026-12-10: verify_cpu.sh 55/55, cycle test (HPC_A8_CYCLE=7, zero slack, long input) identical |
| 8-12 | Not started (A10 next per plan) |

## Algorithm status
| Algo | Status | Notes |
|---|---|---|
| A0 sequential | verified, reference | single processing thread; FFmpeg uses 20 decoder threads |
| A1 single core | verified | whole process (incl. decoder threads) pinned to CPU 0 |
| A2 single-core SMT | verified | `A2 1` / `A2 2`: workers on core 0 (CPU 0 / CPUs 0+1), main+decoder on CPU 2 |
| A3 static | verified | per-worker queues, frame_id % workers |
| A4 dynamic | verified | one shared bounded queue (20) |
| A5 pinned | verified | topology-aware pinning: main CPU 0, workers 2,4,6,8 (one per P-core first) |
| A6 single-stream GPU | verified, benchmarked | one thread, one stream, synchronous; `--gpu=blur` (default): 1.06x vs A0 compute-only; `--gpu=blurgray`: 1.16x; `--gpu=front`: 1.42x compute-only, 1.18x full; `--gpu=clahe`: 3.19x compute-only, 1.55x full (2026-12-03 benchmark); `--gpu=all`: 0.307 s = 7.33x compute-only, 2.373 s = 1.84x full (= A4 8 in full mode; 2026-12-07); md5-identical to A0 in all modes |
| A7 fixed multi-stream GPU | verified, benchmarked | `A7 M S [--gpu=...]`: A4 structure, M CPU workers share S GPU stream slots; md5-identical to A0 (1/1, 4/2, 8/8, all GPU modes); compute-only 8/2: blur 4.68x, blurgray 5.28x, front 6.22x vs A0 (2b run); 2026-12-03 run: 8/2 front 6.39x, clahe 0.261 s = 8.68x; 11/2 clahe slower than 8/2 clahe; full mode clahe 1.97x (front 1.88x). all mode (2026-12-07): 8/8 0.126 s = 17.8x, 4/4 0.139 s, 4/2 0.183, 4/1 0.251, 8/2 0.187 (S decides, Finding 45); full 8/2 all 2.04x. A8 S benchmark (2026-12-07, same day): 4/4 0.140, 8/8 0.131 s |
| A8 CPU-GPU stage pipeline | verified, benchmarked | `A8 T R [S] [--gpu=...]` (tail workers, R workers = resize, or stage-in copy when the GPU resizes; defaults 6 1 2; S run-time since 2026-12-07); md5-identical to A0 (1/1, 6/1, 8/2, 8/2 with HPC_A8_SLACK=0, all GPU modes; plus 1/1 S=1 all, 4/1 S=8 all, 6/1 S=4 blur, 8/2 S=8 all with HPC_A8_SLACK=0); unpinned by default (HPC_A8_PIN=1 opt-in). Best compute-only: all mode 1/1 S=8 0.125 s = 18.0x vs A0 (4 threads; ties A7 8/8, 1/1 S=4 and 4/1 S=8; Findings 48-49); at default S=2 1/1 0.145, 4/1 0.162 s. clahe 4/1 0.254 s = 8.90x. Full: 1.97x with clahe, 4/1 all 2.091 s = 2.09x at S=2 (best full-mode result overall; S not tested in full mode) |
| A9 GPU auto-tuning | implemented, verified, evaluated | `A9 T R [--gpu=...]` (defaults 6 1): A8 stage pipeline with S chosen online by the GPU thread (Findings 48-53). md5-identical to A0 in every tested configuration (short/long input, all GPU modes, zero slack, forced 16 -> 1 shrink). Compute-only 4/1 all: 3,770 frames 1.211 s (S=2 1.497, best fixed S=8 1.154); 37,700 frames 11.860 s (S=8 11.835, S=2 14.976); chooses S=8 (sometimes 4/16) in all mode, S=1-2 (occupancy) in front/clahe/full mode |
| A10, A11 | not started | |

## Environment
- Ubuntu 24.04.5 LTS, kernel 7.0.0-38-generic
- NVIDIA driver 595.91.07 (CUDA 13.2 reported); nvcc 12.0.140; g++ 13.3.0; CMake 3.28.3; OpenCV 4.6.0 (apt package 4.6.0+dfsg-13.1ubuntu1 for libopencv-core406t64 / libopencv-imgproc406t64; CPU baseline SSE/SSE2, dispatched SSE4.1-AVX512_SKX, parallel framework TBB, no IPP shown in `opencv_version -v`); C++17 (CMAKE_CXX_STANDARD / CMAKE_CUDA_STANDARD 17)
- CPU: i7-12700H, 20 logical CPUs. P-cores with SMT: CPU pairs 0/1, 2/3, 4/5, 6/7, 8/9, 10/11 (max 4.6-4.7 GHz). E-cores: CPUs 12-19 (max 3.5 GHz). L2 11.5 MiB, L3 24 MiB. cpu_assignment_order() = 0,2,4,6,8,10,12-19,1,3,5,7,9,11
- GPU (CUDA_INFO, 2026-11-16): RTX 3050 Laptop, compute capability 8.6, 16 SMs, 3770 MB usable VRAM, 80 W cap, concurrent kernels yes, 2 async copy engines, L2 1536 KB, memory bus 128-bit, reported memory clock 6001 MHz (nominal 192 GB/s via the CUDA-samples formula 2 x clock x bus/8; not verified for GDDR6), reported max GPU clock 1740 MHz (observed 1965 MHz under load in nvidia-smi), 65536 registers/SM, 100 KB shared memory/SM (48 KB/block default), 1536 max threads/SM, 1024 max threads/block, warp 32. nvidia-smi total memory 4096 MiB; cudaMemGetInfo at sweep start: 3806 MB free / 3953 MB total (decimal MB)
- GPU thermals (measured 2026-12-01, nvidia-smi 1 s samples): sustained GPU_SWEEP load holds ~1,890-1,920 MHz SM clock for ~6 min, then throttles to ~1,425-1,450 MHz at 88-89 deg C (Finding 37)
- PCIe (measured 2026-11-16): link is dynamic. Idle Gen 1 x8; under sustained transfer load Gen 4 x8. nvidia-smi 250 ms samples during PCIE_BENCH: 50 Gen1, 8 Gen2, 24 Gen4; width x8 in every sample (GPU reports max Gen4 x16, platform runs x8). After load ends the link stays Gen4 ~2 s, then steps down Gen2 -> Gen1. During the 2026-12-01 sweep (10 warm-up frames before every measurement): Gen4 in 465 of 466 1 s samples
- Build: Release (-O3), CUDA arch 86 (sm_86 cubin confirmed), -Wall -Wextra (host code in .cu also), warning-free (CUDA and CPU-only builds re-checked after the A8 run-time S change, 2026-12-07). No -march=native: required for exact CLAHE tables (gpu_blur.cu warns if host FMA is enabled, Finding 38). CPU-only build directory: build_cpu (-DHPC_ENABLE_CUDA=OFF)
- Power during benchmarks: AC, platform_profile=performance, governor=powersave (intel_pstate)
- Repo on NTFS (ntfs3) volume; effect on I/O timing not tested. Scripts are not executable on this mount: run them as `bash scripts/<name>.sh`
- Python: python3 available; pandas NOT installed (scripts use the standard library only); matplotlib not checked
- Profilers: nsys and ncu installed (/usr/bin); not yet used (ncu may need counter permissions on this GPU)
- Input: videos/input.mp4, h264, 768x432, 12.5 fps, 377 frames, sha256 d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34 (not in repo; record in README)
- Long test input (A9.0): videos/input_x10.mp4 = `ffmpeg -stream_loop 9 -i videos/input.mp4 -c copy` (stream copy, no re-encode), h264 768x432 25/2 fps, 3770 frames (ffprobe -count_frames), sha256 8a645544996689e008b831de786cadda21619e51270bd835183178051e67d748; A0 reference ~/hpc_ref/A0_x10_ref.md5 (3770 lines)
- Very long test input (A9.4 W4, compute-only, no reference needed): videos/input_x100.mp4 = `ffmpeg -stream_loop 99 -i videos/input.mp4 -c copy`, 37700 frames (ffprobe -count_frames), sha256 593d65f15e3a2ea25622651e5f3d0cc80be0b6bf275ab0344b89c9b878e14054

## Implemented files
- CMakeLists.txt: default Release; optional CUDA (HPC_ENABLE_CUDA, auto-detected via check_language); defines HPC_HAS_CUDA when CUDA is available; GPU sources (gpu_pipeline.cu, gpu_blur.cu, gpu_selftest.cpp, a8_pipeline.cpp, gpu_sweep.cpp) only in CUDA builds
- include/: bounded_queue.hpp, config.hpp, cpu_pipeline.hpp, cpu_topology.hpp, cuda_check.hpp, filters.hpp, frame_reorder.hpp, frame_task.hpp, gpu_blur.hpp, gpu_mode.hpp, gpu_pipeline.hpp, gpu_selftest.hpp, gpu_slot_pool.hpp, gpu_sweep.hpp, pinned_pair_pool.hpp, pipeline.hpp, trace_manager.hpp
- src/: a8_pipeline.cpp, cpu_pipeline.cpp, cpu_topology.cpp, filters.cpp, frame_reorder.cpp, gpu_blur.cu, gpu_pipeline.cu (CUDA_INFO only), gpu_selftest.cpp, gpu_sweep.cpp (GPU files CUDA builds only), main.cpp, pipeline.cpp (A0-A7; A6/A7 inside #ifdef HPC_HAS_CUDA), trace_manager.cpp
- tools/: gray_probe.cpp, resize_probe.cpp, tail_probe.cpp (one-off diagnostics, not in CMake; build with `g++ -O2 -std=c++17 tools/<name>.cpp -o /tmp/<name> $(pkg-config --cflags --libs opencv4)`, tail_probe additionally with -Wall -Wextra -ffp-contract=off; resize_probe and tail_probe take the video path, run from repo root)
- Stage 5a: cuda_check.hpp (CUDA_CHECK throws, CUDA_WARN for cleanup); gpu_blur.hpp/.cu (GpuBlur5: separable [1 4 6 4 1] kernels blur5_h/blur5_v, 32x8 blocks, non-blocking stream, 4 CUDA events; run_pcie_bench); gpu_selftest.hpp/.cpp (BLUR_CHECK). main.cpp commands PCIE_BENCH and BLUR_CHECK [tol]
- Stage 5b: filters::resize_into; process_tail_cpu; process_frame_cpu = resize + blur + process_tail_cpu; run_a6_gpu_pipeline (traces/a6_trace.csv, traces/a6_gpu_timings.csv); A6 prints GPU Setup Time
- Stage 5c: PinnedBuffer (RAII pinned host memory); GpuBlur5 optional own host buffers (own_host_buffers=false), run_sync(h_in, h_out) with caller's pinned buffers, async enqueue()/wait(); gpu_slot_pool.hpp (GpuSlotPool: S x GpuBlur5 without host buffers, acquire/release counting semaphore); run_a7_multistream_pipeline (`A7 M S`, defaults 4 2; traces/a7_trace.csv incl. gpu_wait; traces/a7_gpu_timings.csv with worker, slot, wait, H2D/kernel/D2H/wall; prints GPU Setup Time, GPU medians, slot wait mean/median); run_gpu_stream_bench (`GPU_STREAM_BENCH [frames=200] [max_streams=8]`); old run_a7_concurrent_pipeline deleted; main.cpp validates A7 args (>= 1)
- Stage 6:
  - bounded_queue.hpp: added non-blocking try_push (false if full or finished) and try_pop (false if empty); existing push/pop unchanged
  - pinned_pair_pool.hpp (new): PinnedPairPool, K pinned in/out pairs, touched at setup, blocking acquire()/release() free list (A8 back-pressure point)
  - a8_pipeline.cpp (new): run_a8_stage_pipeline(input, output, T, R) (S added 2026-12-07, see below). Threads: main = decode; R resize workers; 1 GPU thread (GpuSlotPool with S slots, async enqueue, completes oldest first); T tail workers (tail, then FrameReorder::push_and_write). Q1 BoundedQueue<FrameTask>(20); Q2/Q3 BoundedQueue<A8Packet>(K) carrying {frame_id, video_timestamp, pair index}. Traces: traces/a8_trace.csv, traces/a8_gpu_timings.csv. Prints GPU Setup Time, GPU medians, per-role stage summary. Env: HPC_A8_SLACK (spare pairs, default 4), HPC_A8_PIN=1 (opt-in pinning)
  - config.hpp: A8_GPU_STREAMS = 2, A8_POOL_SLACK = 4
  - main.cpp: `A8 <tail> <resize>` (defaults 6 1, validated >= 1, exceptions -> exit 2); A7 argument check returns -1
  - gpu_pipeline.hpp/.cu: only print_cuda_device_info (CUDA_INFO)
  - scripts/verify_cpu.sh: adds A8 runs and a stress run HPC_A8_SLACK=0 A8 8 2; md5 check factored into check()
- GPU roadmap step 2a (2026-11-24):
  - 2a.1 filters: apply_gray (BGR->gray via cv::cvtColor; 1-channel input returned as-is); apply_clahe uses apply_gray and no longer clones gray input (output unchanged). cpu_pipeline: process_tail_gray_cpu (CLAHE -> Sobel -> sharpen on CV_8UC1, asserts type); process_tail_cpu = `gray` trace event + apply_gray + process_tail_gray_cpu (asserts CV_8UC3)
  - 2a.2 gpu_blur: GpuMode::BlurGray; kernel blur5_v_gray (vertical pass, each channel rounded (S+128)>>8, then gray = (3735 B + 19235 G + 9798 R + 16384) >> 15); GpuBlur5(width, height, channels, own_host_buffers, mode), out_bytes() (W*H in BlurGray), mode(); D2H uses out_bytes. gpu_selftest: shared run_check(mode) for BLUR_CHECK and new GRAY_CHECK [tol] (synthetic 37x23, 61x17, 1280x720 + all video frames vs apply_blur + apply_gray)
  - 2a.3 gpu_mode.hpp (new, header-only, also in CPU-only builds): enum class GpuMode {Blur, BlurGray}, gpu_mode_name, parse_gpu_mode, gpu_out_channels. config::gpu_mode (default Blur). main.cpp: `--gpu=blur|blurgray` parsed anywhere (like --no-encode; unknown value -> error, exit -1; ignored by A0-A5). GpuSlotPool(…, mode) + out_bytes(); PinnedPairPool(K, in_bytes, out_bytes). process_tail_after_gpu(gpu_out, mode, …) picks the BGR or gray tail. A6/A7/A8 construct the GPU objects with the mode, size output buffers with out_bytes(), wrap outputs as CV_8UC(gpu_out_channels(mode)), print the mode in the header and in the "GPU <mode> per frame" line
  - scripts/verify_cpu.sh: adds blurgray runs (A6, A7 1 1, 4 2, 8 8, A8 1 1, 6 1, 8 2) and a blurgray zero-slack stress run (23 checks total in CUDA builds at that point; corrected 2026-12-01, previously stated as 24)
  - scripts/bench_cpu.sh: specs may contain `--gpu=<mode>`; CSV header `algo,workers,gpu,run,total_s,sys_s,faults,maxrss_kb` (gpu = `-` when no flag, i.e. blur for A6-A8); summary grouped by (algo, workers, gpu). Older CSVs have no gpu column
- GPU roadmap step 2b (2026-11-25 to 2026-11-29):
  - 2b.1 tools/resize_probe.cpp: four candidate re-implementations of cv::resize(INTER_LINEAR, 8-bit) vs OpenCV on random images (768x432 -> 1280x720 at 3 and 1 channels, 37x23 -> 61x41, 100x60 -> 161x97, 1280x720 -> 768x432) and all video frames; also prints INTER_LINEAR vs INTER_LINEAR_EXACT
  - 2b.2 gpu_mode.hpp: GpuMode::Front ("front"); gpu_out_channels = 1 for BlurGray and Front. gpu_blur: GpuBlurTimings.resize_ms; GpuBlur5(…, mode, src_width, src_height) (Front: host input = decoded size); members src_width_/src_height_, bytes_ (working frame), in_bytes_ (host input), out_bytes_; Front device buffers d_src_ (decoded), d_xtab_/d_ytab_ (int4 per output column/row: {src0, src1, w0, w1}, built on the host at setup by make_linear_table with the probe's float maths, std::lrintf = cvRound); kernel resize_linear_8u3 (one thread per output pixel, exact horizontal sums, SIMD-style vertical); enqueue: H2D -> [resize] -> blur5_h -> blur5_v_gray (any gray mode) -> D2H; 5 CUDA events (h2d, resize, kernel, d2h); in_bytes(); download_resized() (check helper). cpu_pipeline: process_tail_after_gpu chooses the tail by gpu_out_channels. gpu_selftest: FRONT_CHECK [tol] (front_synthetic + all video frames; checks GPU resized frame vs filters::resize_frame AND final gray vs resize_frame + apply_blur + apply_gray)
  - 2b.3 parse_gpu_mode accepts "front". GpuSlotPool(…, mode, src_w, src_h) + in_bytes(). cpu_pipeline: stage_gpu_input(decoded, mode, pinned_in, in_bytes, W, H, …): Front = memcpy of the decoded frame (asserts CV_8UC3, continuous, size = in_bytes; trace event `stage_in`), other modes = resize_into pinned (trace `resize`). A6/A7/A8 read the decoded size from CAP_PROP_FRAME_WIDTH/HEIGHT, stage input via stage_gpu_input, size host inputs with in_bytes(); A8 pairs = PinnedPairPool(K, slots.in_bytes(), slots.out_bytes()), R role printed as `stagein` in front mode. GPU timing CSVs (a6/a7/a8_gpu_timings.csv) gain resize_ms; summary lines print resize time
  - scripts/verify_cpu.sh: adds front runs (A6, A7 1 1, 4 2, 8 8, A8 1 1, 6 1, 8 2) and a front zero-slack stress run (31 checks total in CUDA builds: 28 loop entries = 7 CPU + 3 GPU modes x 7, plus 3 zero-slack stress runs; corrected 2026-12-01, previously stated as 32)
- A9 pre-study (2026-11-30 to 2026-12-01):
  - P.1 gpu_blur.hpp: struct BlockShape {x = 32, y = 8}; inline parse_block_shape("<x>x<y>", checks x, y >= 1 and x*y <= 1024). GpuBlur5::set_block(BlockShape) (validates x*y <= 1024 and grid.y = ceil(H / y) <= 65535; takes effect at the next enqueue) and block(); enqueue launches all kernels (resize, blur5_h, blur5_v / blur5_v_gray) with block_ (default 32x8, so A6-A8 and GPU_STREAM_BENCH unchanged). gpu_selftest: BLUR_CHECK / GRAY_CHECK / FRONT_CHECK take a BlockShape (default {}) applied to every GpuBlur5 they create, header line prints the block. main.cpp: `BLUR_CHECK|GRAY_CHECK|FRONT_CHECK [tol] [<x>x<y>]` in one branch (bad shape -> error, exit 255); `--gpu=` error message lists all three modes
  - P.2 gpu_blur.hpp/.cu: gpu_mem_info(free, total) (cudaMemGetInfo wrapper so .cpp code needs no CUDA headers). gpu_sweep.hpp/.cpp (new): run_gpu_sweep(args), command `GPU_SWEEP key=list ...` with keys mode (blur,blurgray,front; default all), res (480p, 720p, 1080p, 4k/2160p or WxH; default 720p), streams (default 1,2,4,8,16; sorted, deduplicated), block (default 32x8; must be a multiple of 32 threads), frames (200), reps (5), warmup (10 untimed frames before every measurement), src_scale (0.6: Front decoded size = working size x 0.6, the real video's ratio), out (default ../results/gpu_sweep_<timestamp>.csv). Per (mode, res) group: feasibility per S (S x calculated VRAM x 1.1 + 256 MB margin <= free VRAM; S x pinned bytes <= 2 GB; else `skipped_vram` / `skipped_pinned` rows); creates max(S) slots (GpuBlur5 without own host buffers) + one pinned in/out pair per slot, timed as setup_ms; measured VRAM/slot = cudaMemGetInfo delta / max(S); checks its byte arithmetic against GpuBlur5::in_bytes()/out_bytes() (logic_error if different); fixed-seed random inputs (cv::RNG(12345 + slot)); exactness per block shape: slot 0 output (memset to 0 first) vs CPU reference (filters::resize_frame / apply_blur / apply_gray); measurements interleaved rep -> S -> block; submission model = GPU_STREAM_BENCH (one host thread, frame i -> stream i % S, a stream's buffers reused only after its previous frame finished). CSV (26 columns): mode,w,h,src_w,src_h,streams,block_x,block_y,frames,rep,wall_ms,ms_per_frame,fps,gbps,h2d_med,resize_med,kern_med,d2h_med,in_bytes,out_bytes,vram_slot_calc,vram_slot_meas,pinned_slot,setup_ms,exact,status. Stdout: per-group table (median/min/max ms/frame over repeats, frames/s, vs S=1, GB/s, event medians, exact). Returns 0 (all exact) / 1 (an exactness check failed); argument/CUDA errors -> exit 2. FileCloser deleter for the CSV (avoids -Wignored-attributes with decltype(&fclose)). main.cpp: `GPU_SWEEP` branch (args after the command), listed in the CPU-only "needs CUDA" error branch. CMakeLists.txt: src/gpu_sweep.cpp in the CUDA source list
  - P.3 scripts/gpu_sweep_summary.py (new, standard library only): `python3 scripts/gpu_sweep_summary.py <csv> [--default-s 2] [--default-block 32x8] [--threshold 1.05] [--load-s 4]`; upper median over repeats (same as the C++ code); prints markdown tables: exactness/skips, (1) default vs best per (mode, res) with non-overlap and sensitivity flags, (2) per-parameter sensitivity (S at the default block; block at S=2, S=1 and the best S), (3) stream scaling at the default block, (4a) block shape kernel ms at S=1, (4b) block shape ms/frame at S=4, (5) memory and setup per slot. Several sweep CSVs can be merged first (one header + all rows)
- GPU roadmap step 4a (2026-12-01 to 2026-12-03):
  - 4.0 tools/tail_probe.cpp (new): stage-isolated re-implementations vs this OpenCV build (each candidate gets OpenCV's own input for that stage): CLAHE candidate A (integer per-tile histogram, clip, batch + per-bin residual, LUT = round-half-even(float(cumsum) x float(255/area)), float bilinear blend in OpenCV's order) plus diagnostics B (FMA-contracted) and C (double); Sobel CV_16S + min(|g|,255) with blend rules half-to-even / half-up / truncate; sharpen integer 5c - 4 neighbours, clamp; BORDER_REFLECT_101. Exhaustive addWeighted(0.5, 0.5) over 65,536 pairs and convertScaleAbs over all 65,536 16-bit values. Synthetic content (constant, two-level, uniform, dark N(30,6), gradient, binary) at 1280x720, 1920x1080, 3840x2160, 640x480, 64x48 (CLAHE) and 1280x720, 37x23, 61x17, 3x3 (Sobel/sharpen), plus the full video chain
  - 4a.1 cpu_pipeline: process_tail_after_clahe_cpu (Sobel -> sharpen on CV_8UC1, asserts type); process_tail_gray_cpu = `clahe` event + apply_clahe + process_tail_after_clahe_cpu (outputs and trace names unchanged); process_frame_cpu comment corrected
  - 4a.2 config.hpp: CLAHE_CLIP_LIMIT = 2.0, CLAHE_TILES = 8 (filters::apply_clahe and the GPU both use them). gpu_mode.hpp: GpuMode::Clahe ("clahe"), gpu_mode_resizes() (Front, Clahe), gpu_mode_clahe(). gpu_blur.hpp/.cu: GpuBlurTimings.clahe_ms (last member); struct ClaheAxis {i1, i2, w, w1} (16-byte aligned; declared in the header, defined in the .cu); kernels clahe_lut (one 256-thread block per tile: shared-memory histogram with atomicAdd, clip with shared `clipped` counter, batch + per-bin residual, Hillis-Steele inclusive scan, LUT = __float2int_rn(__fmul_rn(__int2float_rn(sum), scale)); fixed block size, does not use the run-time block shape) and clahe_interp (one thread per pixel, run-time block shape, 4 LUT lookups, __fmul_rn/__fadd_rn in OpenCV's order, __float2int_rn); host make_clahe_table (OpenCV's float maths: t = i * (1.0f / tile) - 0.5f); GpuBlur5 Clahe mode: requires width/height divisible by CLAHE_TILES (no padding), d_clahe_ (W*H), d_lut_ (64 x 256 B), d_cx_/d_cy_ tables, clahe_clip_ = max(int(2.0 x area / 256), 1), clahe_scale_ = 255.0f / area; enqueue: ... -> blur5_v_gray -> [clahe_lut -> clahe_interp] -> D2H (from d_clahe_ in Clahe mode); 6 CUDA events (start, H2D, resize, blur(+gray), CLAHE, D2H); download_gray() (check helper: gray before CLAHE); download_resized() also in Clahe mode; `#warning` if host FMA is enabled. gpu_selftest: CLAHE_CHECK [tol] [<x>x<y>] (5 size pairs incl. 37x23 -> 64x48 and 1152x648 -> 1920x1080 x 4 contents uniform/constant/dark/binary, plus all video frames; three comparisons per frame: front = GPU gray vs CPU resize+blur+gray, clahe = GPU CLAHE vs CPU chain, isolated = apply_clahe(GPU gray) vs GPU CLAHE; per-frame medians incl. CPU CLAHE and GPU CLAHE kernels). main.cpp: CLAHE_CHECK in the check branch and in the CPU-only "needs CUDA" list; unknown command now prints "unknown algorithm or command" (previously `algo.substr(6)` threw std::out_of_range for names shorter than 6 characters, e.g. `A9`)
  - 4a.3 gpu_mode.hpp: parse_gpu_mode accepts "clahe"; gpu_mode_choices() (used by the `--gpu=` error message). cpu_pipeline: stage_gpu_input copies the decoded frame whenever gpu_mode_resizes(mode); process_tail_after_gpu: Clahe -> process_tail_after_clahe_cpu. A6/A7 (pipeline.cpp) and A8: GPU timing CSVs append a clahe_ms column (last), "GPU <mode> per frame" lines print CLAHE time; A8 header and R-role label use gpu_mode_resizes (R role `stagein` in clahe mode). scripts/verify_cpu.sh: clahe runs (A6, A7 1 1, 4 2, 8 8, A8 1 1, 6 1, 8 2) + clahe zero-slack stress run; duplicate comment removed (39 checks in CUDA builds: 35 loop entries = 7 CPU + 4 GPU modes x 7, plus 4 zero-slack stress runs). bench_cpu.sh unchanged (`--gpu=clahe` works through specs)
- GPU roadmap step 4b (2026-12-07):
  - 4b.1 (planned 4b.1 Sobel and 4b.2 sharpen merged: both tiny exact integer kernels, exactness already proven by tail_probe; ALL_CHECK still checks every stage boundary separately). gpu_mode.hpp: GpuMode::All ("all"), gpu_mode_resizes includes All, gpu_mode_clahe = Clahe or All, gpu_mode_all(). gpu_blur.hpp/.cu: GpuBlurTimings.sobel_ms, sharpen_ms (appended); kernels sobel_blend (one thread per pixel, run-time block shape, REFLECT_101, integer gx/gy, min(|g|,255), (a+b)/2 rounded half to even as q + (s & q & 1)) and sharpen3 (integer 5c - 4 neighbours, clamp); All-mode device buffers d_sobel_, d_final_ (separate per stage, downloadable); enqueue: ... -> CLAHE -> sobel_blend -> sharpen3 -> D2H from d_final_; 8 CUDA events (start, H2D, resize, blur(+gray), CLAHE, Sobel, sharpen, D2H); private download() helper; download_gray (Clahe/All), download_clahe and download_sobel (All). gpu_selftest: ALL_CHECK [tol] [<x>x<y>] (same 5 size pairs x 4 contents as CLAHE_CHECK + all video frames; per frame: front, clahe, sobel, final vs the CPU chain, plus isolated sobel = apply_sobel(GPU clahe) and isolated final = apply_sharpen(GPU sobel); per-frame medians incl. CPU Sobel+sharpen and every GPU kernel). main.cpp: ALL_CHECK in the check branch, the CPU-only list and the usage line
  - 4b.2 gpu_mode.hpp: parse_gpu_mode accepts "all", gpu_mode_choices lists it. cpu_pipeline: process_tail_after_gpu in All mode returns gpu_out.clone() (trace event `copy_out`), checked BEFORE the CLAHE branch (All is also a CLAHE mode). Reason: FrameReorder stores FrameTask by value until its turn, so an output Mat aliasing a pinned buffer would be overwritten by a later frame (A7 worker buffer) or after the A8 pair release; A6 would not need the copy but uses the same rule. A6/A7 (pipeline.cpp) and A8: GPU timing CSVs append sobel_ms, sharpen_ms; "GPU <mode> per frame" lines print Sobel and sharpen. config.hpp comment and main usage list `all`. scripts/verify_cpu.sh: all runs (A6, A7 1 1, 4 2, 8 8, A8 1 1, 6 1, 8 2) + all zero-slack stress run (47 checks in CUDA builds: 42 loop entries = 7 CPU + 5 GPU modes x 7, plus 5 zero-slack stress runs)
- A8 run-time stream count (2026-12-07):
  - S.1 pipeline.hpp: run_a8_stage_pipeline(input, output, num_tail, num_resize, num_streams) (no default in the header). a8_pipeline.cpp: S = num_streams (throws std::invalid_argument if < 1); everything else already used the local S (GpuSlotPool size, K = R + S + T + slack, slot names, warm-up loop, in-flight limit, header line); header comment documents S. config.hpp: A8_GPU_STREAMS = 2 is now the default S (comment updated). main.cpp: `A8 <tail> <resize> [streams]` (third number optional, default config::A8_GPU_STREAMS; all three validated >= 1, error -> exit 255); duplicate (dead) `--gpu=` parsing branch removed; usage line shows `A7 [M S] | A8 [T R [S]]`
  - S.2 scripts/verify_cpu.sh: loop entries "A8 1 1 1 --gpu=all", "A8 4 1 8 --gpu=all", "A8 6 1 4" (blur, largest buffers) and stress run `HPC_A8_SLACK=0 A8 8 2 8 --gpu=all` (K = 18 exactly); 51 checks in CUDA builds (45 loop entries + 6 zero-slack stress runs; count documented in the script header)
  - S.3 scripts/bench_cpu.sh: CSV `workers` label = all numeric spec arguments joined with '/' (A4 8 -> 8, A7 4 2 -> 4/2, A8 4 1 8 -> 4/1/8; `-` if none); previously only the first two numbers were used, which would have merged A8 rows with different S. A8 specs without S stay labelled T/R (S=2). Summary `wk` column widened to 8
- A9 pre-study re-run (2026-12-07):
  - P.4a gpu_sweep.cpp: modes clahe and all (slot_bytes: in/out via gpu_mode_resizes, VRAM estimate adds d_clahe + 64 LUTs + ClaheAxis tables and in all mode d_sobel + d_final; estimate from the documented allocation list, measured value authoritative); cpu_reference = filters chain cut at the mode's last stage (resize? -> blur -> gray -> CLAHE? -> Sobel + sharpen?); keys content=random|video (default random, so old sweeps reproduce) and video=<path> (default ../videos/input.mp4): max(S) frames evenly spaced over the video loaded once, resized on the CPU (INTER_LINEAR) to each slot's input size (720p resizing modes: the decoded 768x432 frame itself), one frame per slot; warning when a CLAHE mode runs on random content; CLAHE modes with sizes not divisible by CLAHE_TILES write `skipped_tiles` rows; exactness now checked for EVERY slot x every block (was slot 0 only); Run/CSV/stdout gain CLAHE, Sobel, sharpen medians; CSV 30 columns (4 appended: clahe_med, sobel_med, sharpen_med, content). gpu_sweep.hpp comment lists the keys
  - P.4c scripts/gpu_sweep_summary.py: MODE_ORDER includes clahe/all; kernel time = resize + blur/gray + CLAHE + Sobel + sharpen (missing columns in older CSVs count as 0, so older summaries are unchanged); new section 3b: S values tied with the best S at the default block (best not faster with non-overlapping ranges), smallest tied S, best ms/frame / S=1 kernel time (~1 = kernel-bound)
- A9 implementation (2026-12-08):
  - A9.1 include/stage_pipeline.hpp (new): InFlightPolicy (on_frame_done(done, t, limit) -> next limit, called only by the GPU thread; report() after the run), StagePipelineConfig (input/output, T, R, pool_streams, initial_limit, name, trace_prefix), run_stage_pipeline(cfg, policy). a8_pipeline.cpp: body moved into run_stage_pipeline; GPU thread uses a run-time `limit` (fill loop `inflight < limit`; policy result clamped to 1..pool_streams after each completion, after the Q3 push); labels/trace paths from cfg (A8 output text unchanged); a8_gpu_timings.csv appends `limit` (and, since 2026-12-10, `done_ms` = completion time since the start of Total Time); run_a8_stage_pipeline = wrapper (pool = limit = S); test policy CyclePolicy via HPC_A8_CYCLE=<n> (limit 1..S, wrapping, every n completions; report prints changes and frames per limit)
  - A9.2 include/gpu_device.hpp + src/gpu_device.cu (new): GpuDeviceInfo gpu_device_info() (name, compute capability, SMs, asyncEngineCount, concurrentKernels, free/total VRAM; no CUDA headers in the .hpp). src/a9_autotune.cpp (new): run_a9_autotune_pipeline(input, output, T, R): device + workload detection (decoded size and frame count from the video), one probe GpuBlur5 created/destroyed to MEASURE VRAM per slot (fallback in+out bytes if 0), physical RAM via sysconf; candidates = powers of two 1..HPC_A9_SMAX (16) kept if S x VRAM_slot x 1.1 + margin (HPC_A9_VRAM_MARGIN_MB 256) <= free and K(S) x pair bytes <= pinned cap (HPC_A9_PINNED_MB, default 10% of RAM); none -> error (exit 2); one -> used without tuning; warning when the video is shorter than candidates x rounds x (settle + min_frames); detection time printed (excluded). A9Tuner (InFlightPolicy): schedule rounds x candidates in snake order (up, down, up); window = settle (ignore max(HPC_A9_SETTLE 8, previous S) completions) + measured part ending when >= HPC_A9_MIN_FRAMES (24) frames AND >= HPC_A9_MIN_MS (20) ms; per-S upper median/min/max of ms/frame; best = lowest median; tied = ranges overlap the best; chosen = smallest tied S, kept for the rest of the video; report: per-S stats, tie set, `A9 chosen S=..` with tuning frames, span, estimated overhead (span - frames x chosen median) and decision time, or `A9 tuning INCOMPLETE` with the best so far; traces/a9_tuning.csv (round, streams, settle_frames, frames, ms, ms_per_frame); pipeline runs with name A9, traces a9_*, pool = largest feasible S. pipeline.hpp declaration; main.cpp `A9 [T R]` (defaults 6 1), CPU-only needs-CUDA list, usage; CMakeLists: a9_autotune.cpp + gpu_device.cu in the CUDA sources; verify_cpu.sh: A9 1 1 all, A9 4 1 all, A9 6 1 (blur) + zero-slack A9 8 2 all (55 checks)
  - A9.0 main.cpp: `--input=<path>` flag (parsed with --gpu/--no-encode, anywhere on the line; empty path -> error, exit 255; default ../videos/input.mp4; prints `INPUT: <path>` only when not the default); usage line lists it; output names unchanged. scripts/verify_cpu.sh: env INPUT (passed as --input=, path relative to build/ or absolute), REF (reference md5 list, default ~/hpc_ref/A0_ref.md5, existence checked), ONLY="spec;spec" (subset, skips the stress runs); prints reference/input header; without env unchanged (51 checks)
- CUDA_INFO prints copy engines, L2, memory bus/clock, GPU clock, registers/shared memory/threads per SM, warp size
- scripts/: verify_cpu.sh, bench_cpu.sh (warm-up, interleaved repeats, median/min/max, sys/faults/RSS, machine-state header incl. mode and GPU name, frames-emitted check, MODE=full|noenc, GPU=0 to skip, ONLY="..." subset; anchored result patterns ^Total Time:, ^Total Frames:, ^Frames Emitted:; workers label = all numeric arguments joined with '/'), stage_means.py (per-stage n/mean/median from trace CSVs; A0 trace is traces/sequential_trace.csv), gpu_sweep_summary.py
- results/: baseline v2 CSVs (20261115_131917/132142); re-checks 20261116_0117/0119; f6f573b incl. A6 (20261116_013328/013619); A7 matrix cpu_bench_noenc_20261117_000557.csv and full 20261117_000656; Stage 6: cpu_bench_noenc_20261119_020224.csv, cpu_bench_full_20261119_020305.csv, cpu_bench_noenc_20261119_021031.csv (equal thread budget; shown untracked in git on 2026-11-20, commit it); step 2a: cpu_bench_noenc_20261124_021047.csv, cpu_bench_full_20261124_021221.csv; step 2b: cpu_bench_noenc_20261129_012557.csv, cpu_bench_full_20261129_012804.csv; pcie_bench_20261116_*.txt; A9 pre-study run 1 (all modes; blur and blurgray valid, front superseded): gpu_sweep_20261201_000726.csv + _monitor.csv, _run.txt, _state.txt, _summary.md; pre-study front re-run: gpu_sweep_20261201_003446_front_{720p,1080p,4k}.csv + per-resolution _monitor.csv / _run.txt, merged _front_all.csv, _front_summary.md; step 4a: cpu_bench_noenc_20261203_011340.csv, cpu_bench_full_20261203_011449.csv, bench_step4a_noenc.txt, bench_step4a_full.txt, bench_step4a_monitor.csv; step 4b: cpu_bench_noenc_20261207_011435.csv, cpu_bench_full_20261207_011529.csv, bench_step4b_noenc.txt, bench_step4b_full.txt, bench_step4b_monitor.csv; A8 run-time S: cpu_bench_noenc_20261207_020249.csv, bench_a8s_noenc.txt, bench_a8s_monitor.csv; pre-study re-run (clahe/all): gpu_sweep_20261207_232624_clahe_all_{720p,1080p,4k}.csv + per-resolution _monitor.csv / _run.txt, merged _clahe_all_merged.csv, _clahe_all_summary.md
- Repo also has docs/PROGRESS.md (local copy of this file; keep in sync)

## Verified functionality
- A0-A5 outputs bit-identical to A0 reference (decoded-frame md5, 377/377) after every change, including all Stage 5, Stage 6, step 2, pre-study P.1, step 4 and A8 run-time S work
- A6 and A7 (1/1, 4/2, 8/8) outputs bit-identical to A0 reference (377/377) in all five GPU modes (blur, blurgray, front, clahe, all); Frames Emitted = 377 in both measurement modes. A7 8/8 is the buffer-race stress case
- A8 (1/1, 6/1, 8/2, and 8/2 with HPC_A8_SLACK=0) bit-identical to A0 reference (377/377) in all five GPU modes; the Q2/Q3 try_push invariant never fired (a failure aborts with exit code 2)
- A8 run-time S (2026-12-07): A8 1/1 S=1 all, 4/1 S=8 all, 6/1 S=4 blur and 8/2 S=8 all with HPC_A8_SLACK=0 (K = 18) bit-identical to A0 (377/377). Header prints S and K correctly (S=1/2/8 at 4/1 or 1/1: K = 7 / 11 / 17); A8 4/1 S=8 used all 8 slots (45-50 frames each); `A8 4 1 0` rejected (exit 255). CUDA and CPU-only builds warning-free
- verify_cpu.sh after the A8 run-time S change (2026-12-07): 51/51 runs md5-identical to the A0 reference (45 loop entries + 6 zero-slack stress runs); 47/47 after step 4b.2; 39/39 after 4a.3 and after 4b.1; 31/31 after 4a.1 and 4a.2
- GPU CLAHE (Clahe mode: resize + blur + gray + CLAHE) BIT-IDENTICAL to filters::resize_frame + apply_blur + apply_gray + apply_clahe (CLAHE_CHECK, tolerance 0, 2026-12-03): video 377 frames front 0 / 347,443,200, clahe (chain) 0 / 347,443,200, isolated (apply_clahe on the GPU's gray) 0 / 347,443,200; synthetic 768x432 -> 1280x720, 37x23 -> 64x48, 100x60 -> 160x96, 1280x720 -> 768x432, 1152x648 -> 1920x1080, each with uniform, constant, dark and binary content: all 0. Same result with block shapes 7x3 and 16x16. FRONT_CHECK, GRAY_CHECK and BLUR_CHECK still PASS after the event layout change (6 events)
- GPU all (every stage) BIT-IDENTICAL to the CPU chain (ALL_CHECK, tolerance 0, 2026-12-07): video 377 frames front, clahe, sobel, sobel isolated, final, final isolated all 0 / 347,443,200; 20 synthetic cases (5 size pairs x uniform/constant/dark/binary) all 0; same with block 7x3. CLAHE_CHECK and FRONT_CHECK still PASS after the 8-event layout
- SASS of clahe_interp and clahe_lut contains no FFMA instruction (cuobjdump -sass, nvcc 12.0.140, sm_86, checked in a scratch build); a control build of clahe_interp with plain a*b+c contains FFMA (nvcc contracts by default)
- tools/tail_probe.cpp on this machine (2026-12-01): CLAHE, Sobel+blend and sharpen candidates exact on all synthetic groups and 377 frames (Finding 38)
- `--gpu=nonsense` rejected (exit 255); unknown command (e.g. `A9`) prints an error and exits 255 instead of aborting with std::out_of_range (fixed in 4a.2); `--gpu=` error message lists blur, blurgray, front, clahe (799c1d6), and all since 4b.2
- GPU front (Front mode: resize + blur + gray) BIT-IDENTICAL to filters::resize_frame + apply_blur + apply_gray: resize stage 0 / 1,042,329,600 and final gray 0 / 347,443,200 differing values over 377 video frames; synthetic 768x432 -> 1280x720, 37x23 -> 61x41, 100x60 -> 161x97, 1280x720 -> 768x432 all exact (FRONT_CHECK, tolerance 0)
- Block shape does not change any GPU result (P.1, 2026-11-30): BLUR_CHECK 64x4, GRAY_CHECK 128x1, FRONT_CHECK 16x16 and FRONT_CHECK 7x3 (partial warps, odd shape) all 0 differences on synthetic sizes and all 377 frames; default 32x8 unchanged (0 differences; kernel medians blur 0.135, blur+gray 0.111, front resize 0.056 + blur+gray 0.105 ms). Invalid shapes (64x32 = 2048 threads, "abc") rejected with exit 255. Also CLAHE_CHECK 7x3 and 16x16 (step 4a)
- GPU_SWEEP (P.2, 2026-11-30): reproduces GPU_STREAM_BENCH in the same session within 3% (blur 720p 32x8, ms/frame S=1/2/4/8: sweep 0.685 / 0.492 / 0.397 / 0.404 vs stream bench 0.667 / 0.494 / 0.396 / 0.405; vs S=1 1.39 / 1.72 / 1.70x vs 1.35 / 1.69 / 1.65x); 8K blur S=16 correctly skipped (skipped_vram), S=1 runs and is exact; bad arguments (block 7x3, res=foo, frames=0, unknown key) rejected with exit 2
- A9 final verify (2026-12-10, final A9.3b code): verify_cpu.sh 55/55 identical (incl. A9 1/1, 4/1, 6/1 and A9 8/2 zero slack); HPC_A8_CYCLE=7 + HPC_A8_SLACK=0 A8 8/2 S=8 all on the long input identical (3770)
- A9.1 (2026-12-10): verify 51/51 through the shared pipeline; HPC_A8_CYCLE=16 (A8 4/1 S=8 all, 1/1 S=4 all, 6/1 S=8 blur) identical, 23 limit changes, 48 frames per limit (41 for the last, partial), CSV limit column agrees; HPC_A8_CYCLE=7 + HPC_A8_SLACK=0 A8 8/2 S=8 all on the long video identical (3770), 538 limit changes. A8 parity, compute-only 10 repeats (results/cpu_bench_noenc_20261210_004842.csv): 1/1 S=8 0.128 (0.125-0.132), 4/1 S=2 0.162 (0.156-0.167), 4/1 S=8 0.127 (0.125-0.179, one slow run) vs 0.125 / 0.162 / 0.127 in Finding 48 (overlapping)
- A9.2 (2026-12-10): CUDA and CPU-only builds warning-free; CPU-only `A9` -> needs CUDA (255). verify 55/55 (incl. A9 8/2 zero slack); A9 4/1 and 1/1 all md5-identical on the long video (full mode). Edge cases: HPC_A9_SMAX=1 -> S=1 without tuning; SMAX=5 -> candidates 1, 2, 4; VRAM margin 100000 MB -> all rejected, `A9 failed: no feasible GPU configuration`; HPC_A9_ROUNDS=0 -> rejected. Device line: RTX 3050 Laptop, cc 8.6, 16 SMs, 2 copy engines, concurrent kernels yes, 3806/3953 MB free; measured VRAM per slot in the pipeline probe 16.8 MB (all, 720p; the sweep's average over 16 slots was 15.7 MB: a single slot carries more allocation-granularity overhead, conservative); pinned cap 1636 MB (10% of 16364 MB RAM); detection ~0.2 s; GPU Setup Time (16 slots) 0.026 s
- A9.0 (2026-12-08): input_x10.mp4 3770 frames; A0 on it: Total/Emitted 3770 (43.65 s full mode); first 377 lines of A0_x10_ref.md5 identical to A0_ref.md5 (the mp4v encoder depends only on past frames; after the loop point the output differs from a repeated short run, so the long video needs its own reference); A8 1/1 all, A8 4/1 S=8 all, A7 4/4 all md5-identical on the long video (3770/3770); default path unchanged (A0, A8 4/1 S=8 identical, 377)
- A9 pre-study re-run (2026-12-07): all 60 configurations (clahe/all x 720p/1080p/4K x S 1-16 x 32x8/16x16) exact vs the CPU chain on real frames, checked for every slot (16 different frames per group); smoke tests: 30 columns per CSV line, front with random content still exact (0.367 / 0.167 ms at S=1 / 4 vs 0.358 / 0.162 in the pre-study, single runs), 100x60 clahe -> skipped_tiles, content=noise -> exit 2. Summary script regression: the old front summary is unchanged apart from the added section 3b
- A9 pre-study sweep: all 315 configurations (3 modes x 3 resolutions x 5 S x 7 blocks) exact vs the CPU reference in both runs; no configuration skipped (4K S=16 fits: ~1.6 GB VRAM blur)
- cv::resize(INTER_LINEAR, 8-bit) on this build reproduced exactly by "candidate B" (tools/resize_probe.cpp): 0 differences on all probe groups and 377 frames
- A8 logic was also exercised before hardware runs with a fake-GPU harness (development check only, not a measurement)
- Every A0-A8 run reports Frames Emitted = 377 in both measurement modes; reorder fails loudly on missing/stranded/duplicate frames
- --no-encode mode: same processing, no write, real outputs untouched (writes noencode_*.mp4)
- Allocator tuning: faults ~1.07M -> ~24k, sys ~1.0 s -> ~0.06 s, +3.5 MB peak RSS (A0)
- Topology helper (TOPO command) matches lscpu; pinning verified via ps snapshots (A2)
- CPU-only build (-DHPC_ENABLE_CUDA=OFF) compiles and links after steps 4a.1, 4a.2 and 4a.3 (2026-12-03) and after the A8 run-time S change (2026-12-07, build_cpu)
- OpenCV 4.6 getGaussianKernel(5, 0) = [1 4 6 4 1]/16 (measured)
- GPU blur (GpuBlur5, Blur mode) BIT-IDENTICAL to filters::apply_blur: synthetic 37x23, 61x17, 1280x720 at 1 and 3 channels; video 377/377 frames, 0 / 1,042,329,600 differing elements (BLUR_CHECK; re-run after step 2a.2, after pre-study P.1 and after step 4a.2, unchanged)
- GPU blur+gray (BlurGray mode) BIT-IDENTICAL to apply_blur + apply_gray (cvtColor BGR2GRAY): synthetic 37x23, 61x17, 1280x720; video 377/377 frames, 0 / 347,443,200 differing elements (GRAY_CHECK, tolerance 0)
- cv::cvtColor(BGR2GRAY, 8-bit) on this build = (3735 B + 19235 G + 9798 R + 16384) >> 15 for all 2^24 BGR values (tools/gray_probe.cpp, 1280x720 images, 0 mismatches)
- Step 2a.1 tail split: A0 trace gray 0.291 + clahe 2.457 ms (single full-mode run) ~= previous combined clahe stage; all outputs unchanged

## Test results: official CPU baseline v2 (commit b7a2a6c, 5 repeats after warm-up, 377 frames)
Full mode (encode on):
| algo | wk | median s | min-max | speedup |
|---|---|---|---|---|
| A0 | - | 4.253 | 4.245-4.304 | 1.00 |
| A1 | - | 4.471 | 4.462-4.478 | 0.95 |
| A2 | 1 | 4.215 | 4.205-4.273 | 1.01 |
| A2 | 2 | 3.576 | 3.569-3.578 | 1.19 |
| A3 | 4 | 2.298 | 2.271-2.350 | 1.85 |
| A4 | 4 | 2.319 | 2.304-2.372 | 1.83 |
| A5 | 4 | 2.300 | 2.262-2.320 | 1.85 |

Compute-only (--no-encode):
| algo | wk | median s | min-max | speedup |
|---|---|---|---|---|
| A0 | - | 2.200 | 2.182-2.209 | 1.00 |
| A1 | - | 2.419 | 2.410-2.420 | 0.91 |
| A2 | 1 | 2.161 | 2.157-2.169 | 1.02 |
| A2 | 2 | 2.117 | 2.114-2.127 | 1.04 |
| A3 | 4 | 0.733 | 0.718-0.769 | 3.00 |
| A4 | 4 | 0.713 | 0.711-0.737 | 3.09 |
| A5 | 4 | 0.722 | 0.720-0.730 | 3.05 |

Other measurements:
- Run-to-run noise ~1-5% under the benchmark protocol; single runs can be off by ~10% (2026-11-19 single runs up to ~30%); day-to-day drift ~5%. Differences inside overlapping ranges are not reported as findings. A3 occasionally has a single outlier run (spread 16-18%); medians unaffected. 2026-11-19 equal-budget run: A4 11 and A7 11/2 each had one slow first run (spread 48% / 30%), medians unaffected
- A4 worker scaling, full: 1w 4.18 s, 2w 2.40, 3w 2.33, 4w 2.30, 6w 2.32, 8w 2.34 (plateau)
- A4 worker scaling, compute-only: 1w 2.19, 2w 1.32, 4w 0.73, 6w 0.55, 8w 0.49
- Per-stage times, A0 compute-only trace (2026-11-16, f6f573b, one run, mean ms): decode 0.188, resize 0.795, blur 1.019, clahe 2.592 (incl. cvtColor/clone/createCLAHE; since step 2a cvtColor is a separate `gray` event, ~0.29 ms), sobel 0.787, sharpen 0.375; sum 5.757 ms ~= measured 5.78 ms/frame. Shares: clahe 45%, blur 18%, resize 14%, sobel 14%, sharpen 7%, decode 3%
- A0 full-mode trace after step 2a.1 (2026-11-24, one run, mean ms): decode 0.235, resize 0.851, blur 1.090, gray 0.291, clahe 2.457, sobel 0.898, sharpen 0.391, encode 5.651
- Full-mode encode ~5.6-5.9 ms/frame (older trace); 6.29 ms (A4 4 full trace, 2026-11-19)
- A4 8 workers compute-only, main thread per frame: decode wait 0.40, copy 0.23, enqueue wait 0.60 ms
- RSS: ~143 MB (A0) to ~210-235 MB (4 workers)

## Test results: Stage 5a GPU (2026-11-16)
BLUR_CHECK per-frame medians, 377 frames, 1280x720 BGR (2.76 MB), single stream, pinned buffers, synchronous:
| part | ms | share of GPU wall |
|---|---|---|
| H2D (CUDA events) | 0.334 | 43% |
| kernels h+v (CUDA events) | 0.133 | 17% |
| D2H (CUDA events) | 0.298 | 38% |
| GPU wall total (host clock) | 0.781 | - |
| CPU blur, cv::GaussianBlur, 1 thread | 1.090 | - |
- Kernel traffic estimate (arithmetic, not measured): ~16.6 MB/frame / 0.133 ms ~ 125 GB/s, ~65% of the nominal 192 GB/s -> likely memory-bound (hypothesis; confirm with Nsight Compute)

PCIE_BENCH (10 warm-up + 100 timed copies per row; wall = host clock around copy + sync; GB/s from wall median, decimal):
| size | host mem | dir | wall med ms | min-max | event med ms | GB/s |
|---|---|---|---|---|---|---|
| 0.92 MB | pageable | H2D | 0.119 | 0.110-0.338 | 0.115 | 7.72 |
| 0.92 MB | pageable | D2H | 0.176 | 0.165-0.413 | 0.172 | 5.23 |
| 0.92 MB | pinned | H2D | 0.078 | 0.078-0.838 | 0.074 | 11.76 |
| 0.92 MB | pinned | D2H | 0.075 | 0.075-0.107 | 0.071 | 12.25 |
| 2.76 MB | pageable | H2D | 0.372 | 0.319-1.221 | 0.366 | 7.44 |
| 2.76 MB | pageable | D2H | 0.432 | 0.392-0.823 | 0.428 | 6.40 |
| 2.76 MB | pinned | H2D | 0.267 | 0.259-1.173 | 0.262 | 10.37 |
| 2.76 MB | pinned | D2H | 0.289 | 0.280-0.651 | 0.284 | 9.57 |
| 64 MiB | pageable | H2D | 9.355 | 8.206-12.801 | 9.348 | 7.17 |
| 64 MiB | pageable | D2H | 9.737 | 8.842-14.863 | 9.733 | 6.89 |
| 64 MiB | pinned | H2D | 6.939 | 6.082-9.865 | 6.934 | 9.67 |
| 64 MiB | pinned | D2H | 6.920 | 6.643-8.273 | 6.910 | 9.70 |
- Event and wall medians agree within ~5 us for all rows (incl. pageable)

## Test results: Stage 5b A6 (commit f6f573b, 2026-11-16, 5 repeats after warm-up, interleaved with A0-A5)
| mode | A0 median (min-max) s | A6 median (min-max) s | diff | speedup |
|---|---|---|---|---|
| full | 4.296 (4.253-4.306) | 4.147 (4.112-4.193) | -0.149 s (-0.40 ms/frame) | 1.04 |
| compute-only | 2.179 (2.175-2.181) | 2.095 (2.090-2.099) | -0.084 s (-0.22 ms/frame) | 1.04 |
- Ranges do not overlap in either mode -> reportable
- Process resources (median, /usr/bin/time, whole process incl. setup): A6 sys 0.29 s full / 0.27 noenc (A0 0.06 / 0.05), faults ~30.5k / 28.5k (A0 ~24.2k / 22.3k), RSS 235 / 227 MB (A0 144 / 137)
- A6 single-run GPU medians (CUDA events): H2D 0.312, kernels 0.133, D2H 0.283-0.286, wall 0.739-0.740 ms
- GPU Setup Time, single runs across A6/A7/A8: 0.105-0.23 s (typically ~0.11-0.13 s)

Per-stage, compute-only traces (one run each, mean ms):
| stage | A0 | A6 | diff |
|---|---|---|---|
| decode | 0.188 | 0.193 | ~0 |
| resize | 0.795 | 0.809 | +0.014 |
| blur | 1.019 | 0.736 | -0.283 |
| clahe | 2.592 | 2.671 | +0.079 |
| sobel | 0.787 | 0.788 | ~0 |
| sharpen | 0.375 | 0.376 | ~0 |
| sum | 5.757 | 5.574 | -0.183 |

## Test results: Stage 5c (commits 46a308d / 9a49958, 2026-11-17)
GPU_STREAM_BENCH 200 8 (GPU only, no CPU stages, 1280x720 BGR, 5 timed runs after warm-up, one host thread, round-robin):
| streams | total ms med (min-max) | ms/frame | frames/s | vs S=1 | H2D / kern / D2H event med ms |
|---|---|---|---|---|---|
| 1 | 136.80 (134.27-141.10) | 0.684 | 1462 | 1.00x | 0.262 / 0.124 / 0.282 |
| 2 | 99.32 (98.30-102.49) | 0.497 | 2014 | 1.38x | 0.373 / 0.131 / 0.326 |
| 4 | 80.14 (79.52-85.05) | 0.401 | 2495 | 1.71x | 0.619 / 0.151 / 0.395 |
| 8 | 79.61 (79.39-87.54) | 0.398 | 2512 | 1.72x | 1.033 / 0.158 / 0.386 |
- Per-op event times grow with S because they include waiting for a busy copy engine; throughput is the valid metric
- At S=8: 5.53 MB per frame (2.76 MB each direction) / 0.398 ms ~ 13.9 GB/s combined, vs ~9.6-10.4 GB/s single-direction pinned (PCIE_BENCH)
- Re-run 2026-11-30 (same session as the GPU_SWEEP validation): S=1/2/4/8 0.667 / 0.494 / 0.396 / 0.405 ms/frame (1.35 / 1.69 / 1.65x vs S=1)

A7 benchmark, compute-only (9a49958, 5 repeats after warm-up, interleaved; machine ~5% slower than previous days, compare within run only):
| algo | M/S | median s | min-max | speedup vs A0 | vs A4 same M | sys s | RSS MB |
|---|---|---|---|---|---|---|---|
| A0 | - | 2.285 | 2.265-2.299 | 1.00 | - | 0.04 | 136 |
| A4 | 4 | 0.763 | 0.750-0.769 | 3.00 | - | 0.07 | 199 |
| A7 | 4/1 | 0.699 | 0.694-0.718 | 3.27 | 1.09x | 0.26 | 287 |
| A7 | 4/2 | 0.714 | 0.684-0.725 | 3.20 | 1.07x | 0.21 | 288 |
| A7 | 4/4 | 0.710 | 0.705-0.725 | 3.22 | 1.07x | 0.21 | 288 |
| A4 | 8 | 0.508 | 0.502-0.519 | 4.50 | - | 0.10 | 258 |
| A7 | 8/1 | 0.490 | 0.489-0.495 | 4.66 | 1.04x | 0.23 | 340 |
| A7 | 8/2 | 0.480 | 0.475-0.482 | 4.76 | 1.06x | 0.24 | 342 |
| A7 | 8/4 | 0.483 | 0.479-0.486 | 4.73 | 1.05x | 0.23 | 340 |
| A7 | 8/8 | 0.484 | 0.479-0.486 | 4.72 | 1.05x | 0.23 | 340 |
- A7 vs A4: ranges do not overlap at M=4 or M=8 -> reportable. At M=4, S=1/2/4 overlap (no difference). At M=8, S=1 vs S=2/4 do not overlap (S>=2 ~2% faster); S=2/4/8 overlap

A7 benchmark, full mode (same session):
| algo | M/S | median s | min-max | speedup vs A0 |
|---|---|---|---|---|
| A0 | - | 4.346 | 4.332-4.400 | 1.00 |
| A4 | 4 | 2.375 | 2.360-2.383 | 1.83 |
| A7 | 4/2 | 2.335 | 2.290-2.376 | 1.86 |
| A4 | 8 | 2.383 | 2.360-2.401 | 1.82 |
| A7 | 8/4 | 2.343 | 2.325-2.382 | 1.86 |
- Ranges overlap: A7 = A4 in full mode (encode ceiling, Finding 1)

A7 slot waits, compute-only single runs (46a308d): 4/1 mean 0.043 ms/frame (median 0), 4/2 0.003-0.012, 8/1 1.062 (median 0.981), 8/4 0.004

Per-stage under parallel load, compute-only traces (9a49958, 2026-11-17, one run each, mean ms):
| stage | A0 | A4 4 | A7 4/2 |
|---|---|---|---|
| decode (main) | 0.192 | 0.270 | 0.278 |
| copy (main) | - | 0.114 | 0.118 |
| enqueue (main, incl. queue-full wait) | - | 1.357 | 1.260 |
| resize | 0.806 | 1.004 (+25%) | 0.998 |
| gpu_wait | - | - | 0.004 |
| blur | 1.030 | 1.309 (+27%) | 0.978 (GPU, worker view) |
| clahe | 2.637 | 3.235 (+23%) | 3.228 |
| sobel | 0.818 | 1.247 (+52%) | 1.230 |
| sharpen | 0.381 | 0.465 (+22%) | 0.457 |
| worker stages total | 5.673 | 7.260 | 6.895 |

## Test results: Stage 6 A8 (2026-11-19)
Threads = all own threads (main + workers; A8 also counts resize threads and the GPU thread): A4 M -> M+1, A7 M/S -> M+1, A8 T/R -> T+R+2.

Benchmark 1, compute-only (commit dd0679f, A8 unpinned, 5 repeats after warm-up, interleaved; results/cpu_bench_noenc_20261119_020224.csv):
| algo | cfg | threads | median s | min-max | vs A0 | sys s | RSS MB |
|---|---|---|---|---|---|---|---|
| A0 | - | 1 | 2.249 | 2.186-2.280 | 1.00 | 0.04 | 137 |
| A4 | 8 | 9 | 0.511 | 0.501-0.522 | 4.40 | 0.11 | 260 |
| A7 | 8/2 | 9 | 0.472 | 0.466-0.481 | 4.77 | 0.29 | 341 |
| A8 | 4/1 | 7 | 0.544 | 0.522-0.563 | 4.14 | 0.23 | 322 |
| A8 | 6/1 | 9 | 0.459 | 0.453-0.469 | 4.90 | 0.24 | 348 |
| A8 | 6/2 | 10 | 0.435 | 0.434-0.459 | 5.18 | 0.24 | 355 |
| A8 | 8/2 | 12 | 0.416 | 0.405-0.422 | 5.40 | 0.26 | 381 |

Benchmark 1, full mode (same session; results/cpu_bench_full_20261119_020305.csv):
| algo | cfg | median s | min-max | vs A0 | sys s | RSS MB |
|---|---|---|---|---|---|---|
| A0 | - | 4.408 | 4.336-4.419 | 1.00 | 0.06 | 144 |
| A4 | 8 | 2.394 | 2.374-2.426 | 1.84 | 0.13 | 269 |
| A7 | 8/2 | 2.381 | 2.349-2.401 | 1.85 | 0.35 | 354 |
| A8 | 4/1 | 2.305 | 2.295-2.341 | 1.91 | 0.26 | 333 |
| A8 | 6/1 | 2.335 | 2.318-2.355 | 1.89 | 0.28 | 360 |
| A8 | 6/2 | 2.335 | 2.309-2.353 | 1.89 | 0.29 | 366 |
| A8 | 8/2 | 2.341 | 2.328-2.345 | 1.88 | 0.30 | 391 |

Benchmark 2, equal thread budgets, compute-only (commit 9bf0be7, 5 repeats, interleaved; results/cpu_bench_noenc_20261119_021031.csv):
| threads | algo | cfg | median s | min-max | vs A4 8 |
|---|---|---|---|---|---|
| 9 | A4 | 8 | 0.512 | 0.498-0.526 | 1.00 |
| 9 | A7 | 8/2 | 0.477 | 0.471-0.510 | 1.07 |
| 9 | A8 | 6/1 | 0.478 | 0.463-0.492 | 1.07 |
| 12 | A4 | 11 | 0.467 | 0.446-0.669 | 1.10 |
| 12 | A7 | 11/2 | 0.440 | 0.435-0.567 | 1.16 |
| 12 | A8 | 8/2 | 0.417 | 0.404-0.421 | 1.23 |

Pinning diagnostic (single session, 3 runs each, before dd0679f, when A8 was pinned by default; pinning order main, GPU, resize, tail in cpu_assignment_order(), so A8 6/1 tails on CPUs 6, 8, 10, 12, 13, 14):
| config | mode | Total Time, 3 runs (s) |
|---|---|---|
| A8 6/1 pinned | full | 2.67-2.73 |
| A8 6/1 unpinned | full | 2.25-2.29 |
| A8 3/1 pinned (tails on P-cores 6, 8, 10) | full | 2.27-2.31 |
| A4 4 | full | 2.35-2.43 |
| A8 6/1 pinned | compute-only | 0.466-0.552 |
| A8 6/1 unpinned | compute-only | 0.462-0.522 |
- Encode stage from traces (one run each, full): A8 6/1 pinned mean 7.13 ms (median 6.80), A4 4 mean 6.29 ms (median 6.22). Total Time / 377: A8 pinned ~7.2 ms, A4 ~6.3 ms -> total time tracks encode time in both
- Same A8 pinned trace: clahe mean 3.55 / median 3.94 ms, sobel 1.45 / 1.68 (median above mean: consistent with a fast/slow mix of P- and E-core workers; not verified per thread)

A8 stage summaries (single runs, ms/frame; util = busy / (threads x Total Time)):
| config | stage | busy | util | input wait | output wait |
|---|---|---|---|---|---|
| 6/1 noenc (unpinned) | decode | 0.483 | 38.6% | - | Q1 push 0.679 |
| | resize x1 | 1.191 | 95.1% | Q1 pop 0.035 | pool 0.002 |
| | gpu | 0.038 | 3.0% | Q2 pop 0.171 | GPU done 1.021 |
| | tail x6 | 7.007 | 93.2% | Q3 pop 0.441 | reorder 0.002 |
| 8/2 noenc (unpinned) | decode | 0.544 | 49.8% | - | Q1 push 0.450 |
| | resize x2 | 1.612 | 73.7% | Q1 pop 0.072 | pool 0.418 |
| | gpu | 0.051 | 4.7% | Q2 pop 0.043 | GPU done 0.956 |
| | tail x8 | 8.153 | 93.3% | Q3 pop 0.454 | reorder 0.003 |
| 4/1 full (unpinned) | decode | 0.301 | 4.8% | - | Q1 push 5.471 |
| | resize x1 | 0.998 | 15.9% | Q1 pop 0.039 | pool 5.023 |
| | gpu | 0.050 | 0.8% | Q2 pop 5.295 | GPU done 0.728 |
| | tail x4 | 4.546 | 18.1% | Q3 pop 0.196 | reorder(+encode) 20.260 |
- A8 GPU medians (CUDA events, single runs, 6/1 pinned): compute-only H2D 0.602, kernels 0.126, D2H 0.562, submit-to-done 1.332 ms; full H2D 0.350, kernels 0.125, D2H 0.315, submit-to-done 0.818 ms

## Test results: GPU roadmap step 2a, R1b blur+gray (2026-11-24)
Per-stage check medians (sequential, one stream, pinned, synchronous; single runs of BLUR_CHECK / GRAY_CHECK):
| part | Blur (R1) | BlurGray (R1b) | change |
|---|---|---|---|
| H2D (events) | 0.311 ms | 0.319 ms | same 2.76 MB |
| kernels h+v (events) | 0.133 ms | 0.110 ms | -17% (vertical pass writes 1/3 of the bytes) |
| D2H (events) | 0.284 ms | 0.100 ms | -65% (0.92 MB instead of 2.76 MB) |
| GPU wall (host) | 0.743 ms | 0.538 ms | -28% |
| CPU equivalent, 1 thread | blur 1.078 ms | blur + gray 1.362 ms | |
- Bytes over PCIe per frame: 5.53 MB (R1) -> 3.69 MB (R1b)

Benchmark, compute-only (commit 51da98d, 5 repeats after warm-up, interleaved; results/cpu_bench_noenc_20261124_021047.csv):
| algo | cfg | threads | gpu | median s | min-max | vs A0 | vs same cfg blur | sys s | RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| A0 | - | 1 | - | 2.283 | 2.268-2.306 | 1.00 | - | 0.04 | 136 |
| A4 | 8 | 9 | - | 0.525 | 0.521-0.530 | 4.35 | - | 0.10 | 266 |
| A6 | - | 1 | blur | 2.152 | 2.143-2.167 | 1.06 | - | 0.23 | 227 |
| A6 | - | 1 | blurgray | 1.976 | 1.960-1.981 | 1.16 | 1.09x | 0.19 | 226 |
| A7 | 8/2 | 9 | blur | 0.492 | 0.482-0.500 | 4.64 | - | 0.26 | 348 |
| A7 | 8/2 | 9 | blurgray | 0.437 | 0.433-0.440 | 5.23 | 1.13x | 0.24 | 327 |
| A8 | 6/1 | 9 | blur | 0.487 | 0.478-0.492 | 4.69 | - | 0.24 | 352 |
| A8 | 6/1 | 9 | blurgray | 0.459 | 0.453-0.468 | 4.98 | 1.06x | 0.23 | 326 |
| A8 | 6/2 | 10 | blur | 0.458 | 0.443-0.467 | 4.99 | - | 0.25 | 360 |
| A8 | 6/2 | 10 | blurgray | 0.425 | 0.413-0.429 | 5.37 | 1.08x | 0.24 | 331 |
| A8 | 8/2 | 12 | blur | 0.422 | 0.420-0.439 | 5.40 | - | 0.27 | 388 |
| A8 | 8/2 | 12 | blurgray | 0.383 | 0.379-0.388 | 5.96 | 1.10x | 0.25 | 353 |
- Every blurgray vs blur pair: ranges do not overlap -> reportable
- 9 threads: A7 8/2 blurgray 0.437 (0.433-0.440) vs A8 6/1 blurgray 0.459 (0.453-0.468): non-overlapping, A7 faster (with blur they tied, Finding 22)

Benchmark, full mode (same commit and session; results/cpu_bench_full_20261124_021221.csv):
| algo | cfg | gpu | median s | min-max | vs A0 |
|---|---|---|---|---|---|
| A0 | - | - | 4.362 | 4.353-4.422 | 1.00 |
| A4 | 8 | - | 2.387 | 2.385-2.431 | 1.83 |
| A7 | 8/2 | blur | 2.372 | 2.359-2.390 | 1.84 |
| A7 | 8/2 | blurgray | 2.379 | 2.352-2.394 | 1.83 |
| A8 | 4/1 | blur | 2.339 | 2.310-2.352 | 1.86 |
| A8 | 4/1 | blurgray | 2.321 | 2.310-2.357 | 1.88 |
| A8 | 8/2 | blur | 2.337 | 2.287-2.364 | 1.87 |
| A8 | 8/2 | blurgray | 2.324 | 2.309-2.367 | 1.88 |
- blur vs blurgray ranges overlap for every algorithm: no difference in full mode (encode ceiling, Finding 1)

A8 stage summaries, compute-only, single runs (ms/frame):
| config | gpu | GPU H2D / kern / D2H / submit-to-done | resize busy / util | tail busy / util | tail Q3 pop wait | gpu thread util |
|---|---|---|---|---|---|---|
| 6/1 | blur | 0.501 / 0.125 / 0.456 / 1.085 | 1.231 / 94.8% | 6.939 / 89.1% | 0.743 | 2.4% |
| 6/1 | blurgray | 0.486 / 0.104 / 0.144 / 0.763 | 1.146 / 95.3% | 5.804 / 80.4% | 1.338 | 5.8% |
| 8/2 | blur | 0.851 / 0.149 / 0.808 / 2.025 | 1.625 / 72.1% | 8.283 / 91.9% | 0.633 | 5.0% |
| 8/2 | blurgray | 0.741 / 0.107 / 0.231 / 1.106 | 1.603 / 79.3% | 7.583 / 93.8% | 0.391 | 3.9% |

## Test results: GPU roadmap step 2b, front on GPU (2026-11-25 / 2026-11-29)
Per-stage check medians (FRONT_CHECK, sequential, one stream, pinned, synchronous; single run):
| part | ms |
|---|---|
| CPU resize + blur + gray, 1 thread | 2.121 |
| GPU H2D (995,328 B decoded frame) | 0.105 |
| GPU resize kernel | 0.056 |
| GPU blur + gray kernels | 0.105 |
| GPU D2H (921,600 B gray) | 0.097 |
| GPU wall (host) | 0.372 |
- Bytes over PCIe per frame: 5.53 MB (R1 blur) -> 3.69 MB (blurgray) -> 1.92 MB (front)

resize_probe (2b.1), differing values / total, max |d| (candidate B = float coords + SIMD-style vertical; A = float coords + scalar >>22; C, D = same with double coords):
| group | A | B | C | D |
|---|---|---|---|---|
| 768x432 -> 1280x720 ch3, 10 random | 2,795,973 / 27.6M, 1 | 0 | 0 | = A |
| 768x432 -> 1280x720 ch1, 3 random | 279,969 / 2.76M, 1 | 0 | 0 | = A |
| 37x23 -> 61x41 ch3, 20 random | 18,649 / 150,060, 1 | 0 | 0 | = A |
| 100x60 -> 161x97 ch3, 10 random | 59,819 / 468,510, 1 | 0 | 0 | = A |
| 1280x720 -> 768x432 ch3, 3 random | 242,516 / 2.99M, 1 | 0 | 0 | = A |
| video, 377 frames | 56,118,486 / 1.04G, 1 | 0 | 0 | = A |
- INTER_LINEAR vs INTER_LINEAR_EXACT (1 random 768x432 ch3): 412,506 / 2,764,800 differ (max 1)

Benchmark, compute-only (commit e956981, 5 repeats after warm-up, interleaved; results/cpu_bench_noenc_20261129_012557.csv):
| threads | algo | cfg | gpu | median s | min-max | vs A0 | sys s | RSS MB |
|---|---|---|---|---|---|---|---|---|
| 1 | A0 | - | - | 2.286 | 2.276-2.303 | 1.00 | 0.05 | 136 |
| 1 | A6 | - | blur | 2.148 | 2.139-2.163 | 1.06 | 0.24 | 227 |
| 1 | A6 | - | blurgray | 1.970 | 1.943-1.985 | 1.16 | 0.19 | 226 |
| 1 | A6 | - | front | 1.615 | 1.598-1.633 | 1.42 | 0.19 | 225 |
| 9 | A4 | 8 | - | 0.516 | 0.505-0.526 | 4.43 | 0.11 | 264 |
| 9 | A7 | 8/2 | blur | 0.488 | 0.481-0.491 | 4.68 | 0.25 | 350 |
| 9 | A7 | 8/2 | blurgray | 0.433 | 0.423-0.436 | 5.28 | 0.23 | 328 |
| 9 | A7 | 8/2 | front | 0.368 | 0.361-0.372 | 6.22 | 0.23 | 312 |
| 9 | A8 | 6/1 | blur | 0.487 | 0.473-0.500 | 4.69 | 0.24 | 353 |
| 9 | A8 | 6/1 | blurgray | 0.453 | 0.446-0.464 | 5.04 | 0.23 | 325 |
| 9 | A8 | 6/1 | front | 0.381 | 0.380-0.383 | 5.99 | 0.22 | 303 |
| 12 | A4 | 11 | - | 0.471 | 0.456-0.475 | 4.85 | 0.14 | 307 |
| 12 | A7 | 11/2 | blurgray | 0.397 | 0.389-0.401 | 5.76 | 0.25 | 358 |
| 12 | A7 | 11/2 | front | 0.326 | 0.323-0.335 | 7.02 | 0.25 | 339 |
| 12 | A8 | 8/2 | blur | 0.426 | 0.422-0.433 | 5.37 | 0.26 | 387 |
| 12 | A8 | 8/2 | blurgray | 0.380 | 0.370-0.390 | 6.01 | 0.25 | 352 |
| 12 | A8 | 8/2 | front | 0.345 | 0.343-0.358 | 6.63 | 0.23 | 324 |
| 12 | A8 | 9/1 | front | 0.332 | 0.326-0.339 | 6.89 | 0.24 | 331 |
- front vs blurgray, same config: non-overlapping for every config (A6 1.22x, A7 8/2 1.18x, A8 6/1 1.19x, A7 11/2 1.22x, A8 8/2 1.10x)
- 9 threads, front: A7 8/2 0.368 (0.361-0.372) vs A8 6/1 0.381 (0.380-0.383): non-overlapping, A7 faster
- 12 threads, front: A7 11/2 0.326 (0.323-0.335) vs A8 9/1 0.332 (0.326-0.339): overlap (tie); both beat A8 8/2 front 0.345 (0.343-0.358), non-overlapping
- 12 threads, blurgray: A7 11/2 0.397 (0.389-0.401) vs A8 8/2 0.380 (0.370-0.390): overlap (tie)

Benchmark, full mode (same commit and session; results/cpu_bench_full_20261129_012804.csv):
| algo | cfg | gpu | median s | min-max | vs A0 |
|---|---|---|---|---|---|
| A0 | - | - | 4.410 | 4.352-4.419 | 1.00 |
| A6 | - | blurgray | 4.089 | 4.028-4.094 | 1.08 |
| A6 | - | front | 3.734 | 3.681-3.736 | 1.18 |
| A4 | 8 | - | 2.372 | 2.356-2.427 | 1.86 |
| A7 | 8/2 | blurgray | 2.371 | 2.347-2.394 | 1.86 |
| A7 | 8/2 | front | 2.336 | 2.312-2.351 | 1.89 |
| A8 | 4/1 | blurgray | 2.331 | 2.315-2.380 | 1.89 |
| A8 | 4/1 | front | 2.322 | 2.303-2.339 | 1.90 |
| A8 | 8/2 | blurgray | 2.317 | 2.311-2.358 | 1.90 |
| A8 | 8/2 | front | 2.333 | 2.313-2.351 | 1.89 |
- A6 front vs blurgray: non-overlapping (1.10x). All parallel algorithms: front vs blurgray ranges overlap (encode ceiling, Finding 1)

A8 stage summaries, front mode, compute-only, single runs (ms/frame):
| config | Total s | GPU H2D / resize / kern / D2H / submit-to-done | stage-in busy / util / pool wait | tail busy / util / Q3 pop wait | gpu thread util |
|---|---|---|---|---|---|
| 6/1 (blurgray, for comparison) | 0.455 | 0.482 / 0.002 / 0.107 / 0.143 / 0.762 | resize 1.150 / 95.2% / 0.000 | 6.045 / 83.4% / 1.118 | 5.0% |
| 6/1 | 0.376 | 0.249 / 0.055 / 0.100 / 0.176 / 0.616 | 0.227 / 22.7% / 0.692 | 5.655 / 94.5% / 0.232 | 6.2% |
| 8/2 | - | 0.288 / 0.058 / 0.106 / 0.205 / 0.717 | 0.291 / 16.9% / 1.268 | 6.468 / 94.1% / 0.315 | 6.0% |
| 9/1 | - | 0.316 / 0.055 / 0.100 / 0.233 / 0.753 | 0.339 / 38.6% / 0.468 | 7.448 / 94.1% / 0.354 | 6.0% |
- Single runs of A6 front (2b.3): compute-only 1.611 s; GPU H2D 0.114, resize 0.052, kernels 0.099, D2H 0.099, wall 0.373 ms

## Test results: A9 pre-study, GPU configuration sweep (2026-11-30 / 2026-12-01)
Setup: GPU_SWEEP, GPU only (no CPU stages), one host thread, frame i -> stream i % S, pinned buffers, 200 timed frames per measurement after 10 untimed warm-up frames, 5 interleaved repeats (rep -> S -> block), fixed-seed random content (kernels are data-independent), Front decoded size = working size x 0.6. Statistics: upper median, min-max over repeats. Reporting rule fixed before measuring: a parameter is SENSITIVE in a (mode, resolution) cell if the best setting beats the default (S=2, 32x8) by >= 1.05x with non-overlapping ranges.
- Run 1 (results/gpu_sweep_20261201_000726.*, all 9 groups, ~7.8 min): blur and blurgray groups valid (SM clock ~1,890-1,920 MHz, short dips to ~1,840). Front groups ran last and throttled (front 720p/1080p ~1,680-1,840 MHz, front 4K ~1,425-1,450 MHz at 88-89 deg C; group boundaries estimated from per-group durations) -> superseded by run 2
- Run 2, front only (results/gpu_sweep_20261201_003446_front_*): one resolution per invocation, each started below 55 deg C, own monitor log. Busy SM clock min / median / max and max temp: 720p 1665 / 1897 / 1957 MHz, 78 C; 1080p 1605 / 1815 / 1942 MHz, 85 C; 4K 1530 / 1680 / 1950 MHz, 87 C (4K still partly throttled; kept, with the clock recorded, because run 1 and run 2 give the same conclusions)
- PCIe Gen4 in 465 of 466 samples (run 1); all 315 configurations exact in both runs

Sensitivity, default vs best (ms/frame, median (min-max); blur/blurgray from run 1, front from run 2):
| mode | res | default S=2 32x8 | best config | best | default/best | non-overlap | worst/best | sensitive |
|---|---|---|---|---|---|---|---|---|
| blur | 1280x720 | 0.5000 (0.4907-0.5035) | S=4 32x4 | 0.3978 (0.3973-0.4017) | 1.257 | yes | 1.75 | YES |
| blur | 1920x1080 | 1.0834 (1.0772-1.0971) | S=4 32x4 | 0.8877 (0.8835-0.9175) | 1.220 | yes | 2.04 | YES |
| blur | 3840x2160 | 4.1712 (4.1688-4.1741) | S=4 32x4 | 3.4835 (3.4825-3.4885) | 1.197 | yes | 1.67 | YES |
| blurgray | 1280x720 | 0.2996 (0.2995-0.2999) | = default | 0.2996 | 1.000 | no | 1.66 | no |
| blurgray | 1920x1080 | 0.6658 (0.6657-0.6659) | S=2 16x8 | 0.6655 (0.6653-0.6659) | 1.000 | no | 1.58 | no |
| blurgray | 3840x2160 | 2.6445 (2.6423-2.6770) | S=2 32x4 | 2.6437 (2.6425-2.8617) | 1.000 | no | 1.52 | no |
| front | 1280x720 | 0.2442 (0.2148-0.2489) | S=8 32x4 | 0.1582 (0.1573-0.1640) | 1.544 | yes | 2.46 | YES |
| front | 1920x1080 | 0.4800 (0.4501-0.6377) | S=8 32x4 | 0.3496 (0.3447-0.3536) | 1.373 | yes | 2.31 | YES |
| front | 3840x2160 | 1.6445 (1.6136-1.6918) | S=8 32x4 | 1.4231 (1.3687-1.4526) | 1.156 | yes | 2.40 | YES |
- Per parameter: S at 32x8 is SENSITIVE in all 6 blur/front cells (blur 1080p: medians 1.21x but one slow S=4 repeat makes the S-only ranges overlap; the overall best vs default is non-overlapping). Block shape at the best S: best block vs 32x8 <= 1.011x with overlapping ranges in every cell
- Set of S values tied with the best (overlapping ranges, 32x8): blur 4 (S=8 also at 720p and 1080p); blurgray 2 (S=4 also at 4K); front 4, 8 and 16 at every resolution. In the throttled run 1 front looked resolution-dependent (best 8 at 720p, 4 at 1080p/4K); run 2 does not support that
- Front 1080p S=1 flagged SENSITIVE for block shape in run 1 (1.105x) is not a block effect: kernel times 0.338 (32x4) vs 0.330 ms (32x8); the difference is in the copies (H2D 0.210 vs 0.233 ms). Not reproduced in run 2 (1.011x, overlap)

Stream scaling at 32x8, ms/frame median (speed-up vs S=1):
| mode | res | S=1 | S=2 | S=4 | S=8 | S=16 |
|---|---|---|---|---|---|---|
| blur | 1280x720 | 0.6655 | 0.5000 (1.33x) | 0.3994 (1.67x) | 0.4029 (1.65x) | 0.4119 (1.62x) |
| blur | 1920x1080 | 1.6122 | 1.0834 (1.49x) | 0.8924 (1.81x) | 0.8934 (1.80x) | 0.9137 (1.76x) |
| blur | 3840x2160 | 5.7571 | 4.1712 (1.38x) | 3.4859 (1.65x) | 3.5203 (1.64x) | 3.6057 (1.60x) |
| blurgray | 1280x720 | 0.4694 | 0.2996 (1.57x) | 0.3041 (1.54x) | 0.3066 (1.53x) | 0.3114 (1.51x) |
| blurgray | 1920x1080 | 1.0158 | 0.6658 (1.53x) | 0.6759 (1.50x) | 0.6829 (1.49x) | 0.6923 (1.47x) |
| blurgray | 3840x2160 | 3.9452 | 2.6445 (1.49x) | 2.6834 (1.47x) | 2.6885 (1.47x) | 2.7366 (1.44x) |
| front | 1280x720 | 0.3582 | 0.2442 (1.47x) | 0.1615 (2.22x) | 0.1600 (2.24x) | 0.1623 (2.21x) |
| front | 1920x1080 | 0.7575 | 0.4800 (1.58x) | 0.3639 (2.08x) | 0.3527 (2.15x) | 0.3594 (2.11x) |
| front | 3840x2160 | 2.8876 | 1.6445 (1.76x) | 1.4283 (2.02x) | 1.4295 (2.02x) | 1.4473 (2.00x) |
- Transfer rates at the best S (arithmetic from the table): blurgray S=2 = host-to-device bytes / ms per frame = 9.2 (720p), 9.3 (1080p), 9.4 GB/s (4K), vs PCIE_BENCH pinned H2D 9.67 GB/s at 64 MiB; blur S=4 combined both directions 13.8-14.3 GB/s at all resolutions (Finding 16: 13.9 GB/s)
- Front at the best S vs its own S=1 kernel time (resize + blur+gray, 32x8, run 2): 0.158 vs 0.152 ms (720p, 1.04x), 0.350 vs 0.323 (1080p, 1.08x), 1.423 vs 1.232 (4K, 1.16x)

Block shape, GPU kernel time at S=1 (CUDA events, resize + blur kernels), ratio vs 32x8 (range of ratios across the 3 resolutions; front from run 2):
| mode | 16x8 | 16x16 | 32x4 | 32x16 | 64x4 | 128x1 |
|---|---|---|---|---|---|---|
| blur | 1.03-1.04 | 1.05 | 0.98-0.99 | 1.06 | 0.99-1.00 | 0.98-0.99 |
| blurgray | 1.06-1.08 | 1.08-1.10 | 0.97-0.98 | 1.06-1.07 | 0.99-1.00 | 0.98-0.99 |
| front | 1.06-1.09 | 1.07-1.08 | 0.98-0.99 | 1.06-1.07 | 1.00-1.01 | 0.99 |
- Most 16-wide / 32x16 / 32x4 / 128x1 differences are non-overlapping (real but small). Throughput at S=4: blur and blurgray 0.99-1.02 for every shape (no effect); front 16x8 1.01-1.08, 16x16 1.07-1.10, 32x16 1.04-1.07 slower than 32x8, others within 0.97-1.03

Memory and setup per slot (MB = 10^6 bytes; setup = creating all 16 slots incl. pinned buffers; front from run 2):
| mode | res | src | VRAM calc | VRAM measured | pinned | PCIe MB/frame | setup ms (16 slots) |
|---|---|---|---|---|---|---|---|
| blur | 1280x720 | - | 11.1 | 14.8 | 5.5 | 5.53 | 21.7 |
| blur | 1920x1080 | - | 24.9 | 25.2 | 12.4 | 12.44 | 71.3 |
| blur | 3840x2160 | - | 99.5 | 100.7 | 49.8 | 49.77 | 189.3 |
| blurgray | 1280x720 | - | 9.2 | 11.5 | 3.7 | 3.69 | 18.0 |
| blurgray | 1920x1080 | - | 20.7 | 21.0 | 8.3 | 8.29 | 37.0 |
| blurgray | 3840x2160 | - | 82.9 | 83.9 | 33.2 | 33.18 | 128.7 |
| front | 1280x720 | 768x432 | 10.2 | 12.7 | 1.9 | 1.92 | 10.0 |
| front | 1920x1080 | 1152x648 | 23.0 | 25.4 | 4.3 | 4.31 | 20.4 |
| front | 3840x2160 | 2304x1296 | 92.0 | 94.6 | 17.3 | 17.25 | 68.7 |
- 8K blur (7680x4320, P.2 test): 398.1 MB calc / 400.6 MB measured per slot; S=1 22.7 ms/frame

Pipeline headroom at 720p (arithmetic): A8 9/1 front needs 0.332 s / 377 = 0.88 ms per frame; GPU-only front delivers 0.244 ms at S=2 (3.6x headroom) and 0.158 ms at the best S (5.6x). GPU-only times exclude CPU contention, which slows copies inside the pipelines (Findings 20, 30)

Smoke-test lesson (P.2 test 2, 20 frames, 1 repeat): single short runs were misleading (e.g. 4K blur S=16 32x8 vs 16x16: 5.06 vs 3.71 ms/frame with identical kernel times 1.125 / 1.126 ms; 4K S=1 H2D appeared to run at 5.7 GB/s, vs 11.2 GB/s in the full run)

## Test results: GPU roadmap step 4a, CLAHE on GPU (2026-12-01 / 2026-12-03)
tail_probe (4.0, OpenCV 4.6.0+dfsg-13.1ubuntu1; stage-isolated; differing values / total, max |d|):
| stage | candidate | video 377 frames | synthetic groups | diagnostics (video) |
|---|---|---|---|---|
| CLAHE(2.0, 8x8) | A: integer histogram/clip/per-bin residual, LUT = rn(float(cumsum) x float(255/area)), float blend in OpenCV order, no FMA | 0 / 347,443,200 | 0 in every group (64x48 to 3840x2160, 6 contents) | B FMA-contracted 37,460 (max 1); C double 39,758 (max 1) |
| Sobel + convertScaleAbs + addWeighted 0.5/0.5 | A: integer gx/gy, min(|g|,255), blend round half to even | 0 / 347,443,200 | 0 | half-up 45,951; truncate 48,732 (max 1) |
| sharpen filter2D [0 -1 0; -1 5 -1; 0 -1 0] | integer 5c - 4n, clamp | 0 / 347,443,200 | 0 (incl. 3x3 and binary 0/255 saturation) | - |
- Exhaustive: addWeighted(a, 0.5, b, 0.5, 0) = round-half-even((a+b)/2) for all 65,536 pairs (half-up and truncate: 16,384 mismatches each); convertScaleAbs CV_16S -> CV_8U = min(|v|, 255) for all 65,536 values
- CLAHE parameters at 1280x720: tile 160x90, clip limit 112, lutScale 0.0177083332. Probe run time 12.9 s

CLAHE_CHECK per-frame medians (4a.2, sequential, one stream, pinned, synchronous; single runs, 377 frames):
| part | 32x8 (default) | 7x3 | 16x16 |
|---|---|---|---|
| CPU resize + blur + gray, 1 thread | 2.093 | 2.099 | 2.119 |
| CPU CLAHE, 1 thread (incl. createCLAHE) | 2.343 | 2.329 | 2.368 |
| GPU H2D (995,328 B) | 0.108 | 0.106 | 0.101 |
| GPU resize kernel | 0.056 | 0.150 | 0.056 |
| GPU blur + gray kernels | 0.106 | 0.281 | 0.116 |
| GPU CLAHE kernels (LUT + interpolation) | 0.047 | 0.134 | 0.047 |
| GPU D2H (921,600 B) | 0.100 | 0.102 | 0.098 |
| GPU wall (host) | 0.427 | 0.784 | 0.429 |
- PCIe bytes per frame unchanged vs front (1.92 MB)

Benchmark, compute-only (commit 799c1d6, 5 repeats after warm-up, interleaved; results/cpu_bench_noenc_20261203_011340.csv):
| threads | algo | cfg | gpu | median s | min-max | vs A0 | clahe vs front | sys s | RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A0 | - | - | 2.263 | 2.209-2.276 | 1.00 | - | 0.04 | 136 |
| 9 | A4 | 8 | - | 0.515 | 0.512-0.525 | 4.39 | - | 0.11 | 265 |
| 1 | A6 | - | front | 1.603 | 1.579-1.629 | 1.41 | - | 0.23 | 225 |
| 1 | A6 | - | clahe | 0.709 | 0.704-0.718 | 3.19 | 2.26x | 0.19 | 224 |
| 9 | A7 | 8/2 | front | 0.354 | 0.349-0.359 | 6.39 | - | 0.23 | 310 |
| 9 | A7 | 8/2 | clahe | 0.261 | 0.260-0.264 | 8.68 | 1.36x | 0.22 | 309 |
| 12 | A7 | 11/2 | front | 0.330 | 0.324-0.334 | 6.87 | - | 0.24 | 336 |
| 12 | A7 | 11/2 | clahe | 0.272 | 0.269-0.278 | 8.31 | 1.21x | 0.24 | 336 |
| 9 | A8 | 6/1 | front | 0.381 | 0.377-0.389 | 5.95 | - | 0.23 | 303 |
| 9 | A8 | 6/1 | clahe | 0.256 | 0.253-0.258 | 8.84 | 1.49x | 0.23 | 306 |
| 12 | A8 | 9/1 | front | 0.334 | 0.323-0.335 | 6.78 | - | 0.24 | 332 |
| 12 | A8 | 9/1 | clahe | 0.269 | 0.267-0.280 | 8.41 | 1.24x | 0.26 | 335 |
| 6 | A8 | 3/1 | clahe | 0.265 | 0.259-0.268 | 8.53 | - | 0.21 | 276 |
| 7 | A8 | 4/1 | clahe | 0.254 | 0.252-0.255 | 8.90 | - | 0.22 | 286 |
- clahe vs front, same config: non-overlapping for every config
- clahe: more threads are slower: A7 11/2 (0.272, 0.269-0.278) vs A7 8/2 (0.261, 0.260-0.264) non-overlapping; A8 9/1 (0.269, 0.267-0.280) vs A8 6/1 (0.256, 0.253-0.258) and vs 4/1 (0.254, 0.252-0.255) non-overlapping; A8 4/1 vs 6/1 overlap (tie); A8 3/1 (0.265) slower than 4/1, non-overlapping
- clahe, A8 4/1 (7 threads) 0.254 vs A7 8/2 (9 threads) 0.261: non-overlapping, A8 2.8% faster with fewer threads; A8 6/1 vs A7 8/2 (both 9 threads): non-overlapping, A8 faster
- front configurations in this run are 2-4% faster than in the step 2b run (A7 8/2 0.354 vs 0.368; A8 9/1 0.334 vs 0.332 equal): day-to-day drift, compare within run only

Benchmark, full mode (commit 799c1d6, same session; results/cpu_bench_full_20261203_011449.csv):
| algo | cfg | gpu | median s | min-max | vs A0 | clahe vs front |
|---|---|---|---|---|---|---|
| A0 | - | - | 4.357 | 4.314-4.378 | 1.00 | - |
| A4 | 8 | - | 2.374 | 2.354-2.393 | 1.84 | - |
| A6 | - | front | 3.708 | 3.644-3.733 | 1.18 | - |
| A6 | - | clahe | 2.816 | 2.808-2.821 | 1.55 | 1.32x |
| A7 | 8/2 | front | 2.313 | 2.305-2.320 | 1.88 | - |
| A7 | 8/2 | clahe | 2.217 | 2.196-2.224 | 1.97 | 1.04x |
| A8 | 4/1 | front | 2.305 | 2.282-2.309 | 1.89 | - |
| A8 | 4/1 | clahe | 2.207 | 2.197-2.218 | 1.97 | 1.04x |
| A8 | 8/2 | front | 2.289 | 2.283-2.310 | 1.90 | - |
| A8 | 8/2 | clahe | 2.208 | 2.190-2.229 | 1.97 | 1.04x |
- clahe vs front: non-overlapping for every algorithm, including the parallel ones (first GPU mode that changes full-mode time of parallel algorithms, Finding 41)
- GPU clock/temperature log for both runs: results/bench_step4a_monitor.csv (~228 one-second samples). SM clock distribution: 1740 MHz 157 samples, 1942-1957 MHz 42, 210 MHz (idle) 22, 427-885 MHz 7 (transitions). No thermal throttling pattern (Finding 37 drops to ~1,430 MHz). Note: inside the pipelines the GPU mostly runs at 1740 MHz, below the ~1,900 MHz of the GPU-only sweeps (hypothesis: light, bursty GPU load does not trigger full boost; temperature column not inspected), so per-frame GPU event times in pipelines are not directly comparable to GPU_SWEEP numbers

A8 6/1, compute-only, single runs after the benchmark (stage summary, ms/frame):
| gpu | GPU H2D / resize / kern / CLAHE / D2H / submit-to-done | decode busy / util | stage-in busy / util / pool wait | tail busy / util / Q3 pop wait | gpu thread util |
|---|---|---|---|---|---|
| front | 0.254 / 0.059 / 0.106 / 0.002 / 0.170 / 0.636 | 0.403 / 43.4% | 0.252 / 27.2% / 0.599 | 5.248 / 94.4% / 0.238 | 6.4% |
| clahe | 0.393 / 0.076 / 0.136 / 0.077 / 0.288 / 1.128 | 0.542 / 83.4% | 0.398 / 61.3% / 0.192 | 3.594 / 92.2% / 0.251 | 8.8% |

Same two runs, per-stage trace means (stage_means.py, ms):
| stage | A0 (2026-11-16) | A8 6/1 front | A8 6/1 clahe |
|---|---|---|---|
| decode | 0.188 | 0.402 | 0.540 |
| stage_in | - | 0.249 | 0.394 |
| blur (GPU, submit to done) | - | 0.653 | 1.128 |
| clahe | 2.592 | 3.076 | (GPU) |
| sobel | 0.787 | 1.696 | 3.065 (median 2.936) |
| sharpen | 0.375 | 0.474 | 0.523 |

## Test results: GPU roadmap step 4b, all stages on GPU (2026-12-07)
ALL_CHECK per-frame medians (4b.1, sequential, one stream, pinned, synchronous; single runs, 377 frames):
| part | 32x8 (default) | 7x3 |
|---|---|---|
| CPU whole chain (resize ... sharpen), 1 thread | 5.639 | 5.612 |
| CPU Sobel + sharpen, 1 thread | 1.100 | 1.088 |
| GPU H2D (995,328 B) | 0.107 | 0.108 |
| GPU resize kernel | 0.055 | 0.147 |
| GPU blur + gray kernels | 0.105 | 0.281 |
| GPU CLAHE kernels | 0.047 | 0.134 |
| GPU Sobel kernel | 0.038 | 0.117 |
| GPU sharpen kernel | 0.032 | 0.121 |
| GPU D2H (921,600 B) | 0.098 | 0.100 |
| GPU wall (host), decoded frame in -> final frame out | 0.493 | 1.017 |
- PCIe bytes per frame unchanged (1.92 MB). Kernels total ~0.28 ms per frame at 32x8

Benchmark, compute-only (commit 798f84c, 5 repeats after warm-up, interleaved; results/cpu_bench_noenc_20261207_011435.csv):
| threads | algo | cfg (M/S or T/R) | gpu | median s | min-max | vs A0 | sys s | RSS MB |
|---|---|---|---|---|---|---|---|---|
| 1 | A0 | - | - | 2.250 | 2.181-2.257 | 1.00 | 0.04 | 136 |
| 1 | A6 | - | clahe | 0.711 | 0.700-0.714 | 3.17 | 0.23 | 224 |
| 1 | A6 | - | all | 0.307 | 0.306-0.310 | 7.33 | 0.18 | 218 |
| 9 | A7 | 8/2 | clahe | 0.260 | 0.258-0.269 | 8.65 | 0.24 | 309 |
| 9 | A7 | 8/2 | all | 0.187 | 0.185-0.188 | 12.03 | 0.21 | 266 |
| 5 | A7 | 4/1 | all | 0.251 | 0.251-0.255 | 8.95 | 0.21 | 248 |
| 5 | A7 | 4/2 | all | 0.183 | 0.180-0.185 | 12.27 | 0.20 | 248 |
| 5 | A7 | 4/4 | all | 0.139 | 0.132-0.143 | 16.20 | 0.20 | 249 |
| 5 | A7 | 4/8 | all | 0.138 | 0.135-0.142 | 16.29 | 0.21 | 248 |
| 9 | A7 | 8/8 | all | 0.126 | 0.123-0.133 | 17.82 | 0.21 | 250 |
| 7 | A8 | 4/1 | clahe | 0.253 | 0.248-0.258 | 8.90 | 0.22 | 286 |
| 7 | A8 | 4/1 | all | 0.164 | 0.155-0.168 | 13.73 | 0.21 | 259 |
| 4 | A8 | 1/1 | all | 0.154 | 0.138-0.160 | 14.60 | 0.20 | 250 |
| 5 | A8 | 2/1 | all | 0.161 | 0.150-0.166 | 13.97 | 0.22 | 253 |
- all vs clahe, same config: non-overlapping for A6 (2.32x), A7 8/2 (1.39x), A8 4/1 (1.54x)
- A7 4 workers, S sweep (all): S=1 -> 2 -> 4 non-overlapping at each step (1.37x, 1.32x); S=4 vs 8 overlap (frames on the GPU are capped at min(M, S) = 4). A7 8/2 (0.187) and 4/2 (0.183) overlap (0.185): at fixed S the worker count does not matter. A7 8/8 (0.126, 0.123-0.133) vs 4/4 (0.139, 0.132-0.143): overlap at 0.132-0.133 (no clear gain from 8 workers)
- A8 (fixed S=2): 1/1, 2/1, 4/1 all overlap (0.138-0.168); A8 4/1 all is slower than A7 4/4 all (0.155-0.168 vs 0.132-0.143, non-overlapping)
- Spreads are larger than usual for the fastest configs (A7 8/8 8.0%, A8 4/1 8.3%, A8 1/1 14.5%): ~0.13-0.16 s runs make scheduling jitter visible (hypothesis)
- CPU-only reference: A4 8 was not in this run; on 2026-12-03 (same A0 level, 2.263 vs 2.250 s) A4 8 = 0.515 s, so A7 8/8 all is ~4.1x faster than the best measured CPU-only configuration (cross-run comparison, approximate)

Benchmark, full mode (commit 798f84c, same session; results/cpu_bench_full_20261207_011529.csv):
| algo | cfg | gpu | median s | min-max | vs A0 |
|---|---|---|---|---|---|
| A0 | - | - | 4.363 | 4.317-4.380 | 1.00 |
| A4 | 8 | - | 2.356 | 2.337-2.421 | 1.85 |
| A6 | - | clahe | 2.813 | 2.786-2.822 | 1.55 |
| A6 | - | all | 2.373 | 2.364-2.376 | 1.84 |
| A7 | 8/2 | clahe | 2.224 | 2.219-2.244 | 1.96 |
| A7 | 8/2 | all | 2.136 | 2.129-2.156 | 2.04 |
| A8 | 4/1 | clahe | 2.209 | 2.199-2.227 | 1.97 |
| A8 | 4/1 | all | 2.091 | 2.073-2.098 | 2.09 |
| A8 | 1/1 | all | 2.111 | 2.108-2.124 | 2.07 |
- all vs clahe: non-overlapping for every algorithm (A6 1.19x, A7 8/2 1.04x, A8 4/1 1.06x)
- A6 all (1 CPU processing thread + GPU) 2.373 s vs A4 8 (9 threads) 2.356 s: ranges overlap (tie)
- A8 4/1 all vs 1/1 all: non-overlapping, 4/1 1% faster
- GPU clock log (results/bench_step4b_monitor.csv, ~179 one-second samples): 1740 MHz 120, 1942-1957 MHz 35, 210 MHz (idle) 22, 765 MHz 2. No throttling pattern; again mostly 1740 MHz inside the pipelines

Single runs after the benchmark, compute-only:
- A6 all trace (stage_means, ms): decode 0.184, stage_in 0.067, blur (GPU wall, synchronous) 0.502, copy_out 0.056; sum 0.810 ms/frame (measured 0.307 s / 377 = 0.814). GPU: H2D 0.115, resize 0.057, blur+gray 0.105, CLAHE 0.047, Sobel 0.038, sharpen 0.032, D2H 0.100, wall 0.500 ms
- A7 4/4 all: GPU per-frame event medians H2D 0.212, resize 0.087, blur+gray 0.162, CLAHE 0.113, Sobel 0.078, sharpen 0.077, D2H 0.177, wall 0.961 ms; slot wait 0.000 ms
- A8 4/1 all stage summary (ms/frame): decode busy 0.255 / util 58.2% / Q1 push wait 0.145; gpu busy 0.019 / 4.3% / Q2 pop wait 0.034 / GPU done wait 0.377; tail x4 busy 0.111 / 6.3% / Q3 pop wait 1.552; stagein busy 0.139 / 31.7% / pool wait 0.244. GPU: H2D 0.182, resize 0.062, blur+gray 0.135, CLAHE 0.103, Sobel 0.059, sharpen 0.038, D2H 0.116; submit-to-done 0.792 ms

## Test results: A8 run-time stream count (2026-12-07)
Predictions written before measuring (Little's law, from the step 4b numbers): A8 all S=1 ~0.19-0.23 s; S=2 0.154-0.164 s (step 4b); S=4 ~0.13-0.14 s (~ A7 4/4); S=8 ~ S=4 or slightly faster; 1/1 = 4/1 at every S. Reporting rule (same as the pre-study): S sensitive in A8 if the best S beats S=2 by >= 1.05x with non-overlapping ranges.

Benchmark, compute-only (commit d8e0587, 10 repeats after warm-up, interleaved; results/cpu_bench_noenc_20261207_020249.csv, stdout results/bench_a8s_noenc.txt):
| threads | algo | cfg (M/S or T/R/S) | gpu | median s | min-max | spread % | vs A0 | sys s | RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A0 | - | - | 2.259 | 2.199-2.271 | 3.1 | 1.00 | 0.04 | 136 |
| 5 | A7 | 4/4 | all | 0.140 | 0.137-0.142 | 3.7 | 16.15 | 0.23 | 247 |
| 9 | A7 | 8/8 | all | 0.131 | 0.126-0.133 | 6.0 | 17.30 | 0.21 | 254 |
| 4 | A8 | 1/1/1 | all | 0.200 | 0.199-0.204 | 2.4 | 11.31 | 0.20 | 248 |
| 4 | A8 | 1/1/2 | all | 0.145 | 0.139-0.152 | 9.6 | 15.56 | 0.20 | 250 |
| 4 | A8 | 1/1/4 | all | 0.127 | 0.125-0.133 | 6.4 | 17.81 | 0.21 | 255 |
| 4 | A8 | 1/1/8 | all | 0.125 | 0.124-0.128 | 3.5 | 18.02 | 0.21 | 263 |
| 7 | A8 | 4/1/1 | all | 0.200 | 0.198-0.204 | 2.9 | 11.32 | 0.21 | 257 |
| 7 | A8 | 4/1/2 | all | 0.162 | 0.144-0.168 | 14.4 | 13.92 | 0.21 | 259 |
| 7 | A8 | 4/1/4 | all | 0.134 | 0.129-0.138 | 7.4 | 16.83 | 0.21 | 264 |
| 7 | A8 | 4/1/8 | all | 0.127 | 0.125-0.128 | 1.8 | 17.81 | 0.21 | 272 |
- Rule applied: A8 1/1: best S=8 vs S=2 1.16x, non-overlapping -> SENSITIVE; S=4 and S=8 overlap (tie; smallest-S tie-break -> S=4). A8 4/1: best S=8 vs S=2 1.28x, non-overlapping -> SENSITIVE; S=8 vs S=4 non-overlapping (1.055x). S=1 vs S=2 non-overlapping in both (1.38x / 1.23x). Worst/best 1.60x (1/1), 1.57x (4/1)
- Predictions: S=1 0.200 (in 0.19-0.23); S=4 4/1 0.134 (in 0.13-0.14), 1/1 0.127 (slightly better than predicted); S=8 1/1 = S=4, 4/1 1.055x faster than S=4; 1/1 vs 4/1 overlap at every S (S=1, 4, 8 also close in median; S=2 medians 1.12x apart but 4/1/2 is bimodal: 8 runs 0.158-0.168, 2 runs 0.144-0.145)
- vs A7 (same session): A8 1/1/8 (4 threads) vs A7 8/8 (9 threads) overlap (0.126-0.128); A8 1/1/4 and 1/1/8 vs A7 4/4 (5 threads): non-overlapping, A8 1.10-1.12x faster; A8 4/1/4 vs A7 4/4 overlap (0.137-0.138)
- Same configs as step 4b, same day: A7 4/4 0.140 vs 0.139, A8 4/1 S=2 0.162 vs 0.164, A8 1/1 S=2 0.145 vs 0.154 (overlapping ranges in each case)
- GPU clock log (results/bench_a8s_monitor.csv, 73 one-second samples): 1935-1957 MHz 47, 1867-1905 MHz 4, 1740 MHz 4, 765-772 MHz 2, 345 MHz 2; max temperature 70 deg C; no throttling. Unlike steps 4a/4b (mostly 1740 MHz), the GPU ran mostly at ~1,940 MHz; configurations repeated from step 4b gave the same medians, so the clock difference did not visibly change results (per-configuration clocks not separated)
- Optional full-mode check (S=2 vs S=4) not run

A8 4/1 all, compute-only, single runs after the benchmark (stage summary, ms/frame; frames in flight = sum of submit-to-done / Total Time, slightly overstated because submit-to-done includes time a finished frame waits behind an older one):
| S | Total s | Total/377 ms | mean frames in flight | submit-to-done med ms | interval = s-t-d / in flight | GPU H2D / kern / CLAHE / D2H med ms | decode busy / util | stagein busy / util / pool wait | GPU done wait | tail Q3 pop wait |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.205 | 0.543 | 0.92 | 0.496 | 0.54 | 0.110 / 0.105 / 0.046 / 0.104 | 0.244 / 44.8% | 0.127 / 23.4% / 0.354 | 0.480 | 2.043 |
| 2 | 0.160 | 0.425 | 1.79 | 0.767 | 0.43 | 0.178 / 0.134 / 0.100 / 0.121 | 0.269 / 63.2% | 0.140 / 33.0% / 0.226 | 0.356 | 1.559 |
| 4 | 0.134 | 0.356 | 3.47 | 1.206 | 0.35 | 0.262 / 0.176 / 0.151 / 0.211 | 0.279 / 78.5% | 0.191 / 53.7% / 0.107 | 0.281 | 1.250 |
| 8 | 0.128 | 0.339 | 6.80 | 2.350 | 0.35 | 0.290 / 0.184 / 0.158 / 0.221 | 0.283 / 83.5% | 0.171 / 50.6% / 0.103 | 0.275 | 1.189 |
- GPU thread busy 0.018-0.028 ms/frame (3-8% util) at every S; tails 4-10% util
- S.1 smoke test (single run, A8 4/1 S=8): all 8 slots used, 45-50 frames each; submit-to-done 2.280 ms

## Test results: A9 pre-study re-run, clahe/all (2026-12-07)
Setup: GPU_SWEEP (P.4a), mode=clahe,all, streams 1,2,4,8,16, block 32x8 and 16x16 (control), content=video (16 real frames per group, one per slot; 720p = decoded 768x432 frames, 1080p/4K = CPU-upscaled to 1152x648 / 2304x1296), 200 frames per measurement after 10 warm-up frames, 5 interleaved repeats (rep -> S -> block), one invocation per resolution, each started below 55 deg C, own clock log. Summary: results/gpu_sweep_20261207_232624_clahe_all_summary.md. Reporting rule as in the pre-study (sensitive = best beats S=2 32x8 by >= 1.05x with non-overlapping ranges)
- Clocks (busy samples = utilisation > 20%): 720p 7 samples, SM 1837 / 1860 / 1950 MHz (min / median / max), max 71 deg C; 1080p 14 samples, 1732 / 1867 / 1935 MHz, 80 deg C; 4K 54 samples, 1680 / 1807 / 1942 MHz, 87 deg C (partly throttled, as the front 4K re-run; interleaving keeps the S comparisons within the run fair)
- Predictions written before measuring: (1) S sensitive at 720p/1080p, best S 4-8, S=16 ties or slightly slower - confirmed; (2) smaller S gain at 4K - REFUTED (4K 1.35-1.51x, same as 720p/1080p); (3) block shape not sensitive - confirmed (16x16 slightly worse); (4) GPU-only all 720p best below the in-pipeline ~0.34 ms/frame - confirmed (0.275 ms); (5) VRAM per slot ~12-15 MB at 720p - confirmed (13.8 / 15.7 MB)

Default vs best and tie sets (ms/frame median (min-max); tied = best not faster with non-overlapping ranges, at 32x8):
| mode | res | default S=2 32x8 | best | default/best | worst/best | sensitive | tied S (32x8) | smallest tied S | best / S=1 kernel ms |
|---|---|---|---|---|---|---|---|---|---|
| clahe | 1280x720 | 0.3345 (0.3062-0.3377) | S=8 32x8 0.2160 (0.2146-0.2177) | 1.549 | 2.04 | YES | 8,16 | 8 | 1.09 |
| clahe | 1920x1080 | 0.7019 (0.6937-0.7414) | S=16 16x16 0.5040 (0.4774-0.5116); at 32x8 S=8 0.5072 | 1.393 | 1.93 | YES | 4,8,16 | 4 | 1.22 |
| clahe | 3840x2160 | 2.6305 (2.4695-2.6840) | S=8 32x8 1.7442 (1.7202-1.7507) | 1.508 | 1.94 | YES | 4,8,16 | 4 | 1.10 |
| all | 1280x720 | 0.3896 (0.3670-0.4293) | S=4 32x8 0.2751 (0.2607-0.3151) | 1.416 | 1.85 | YES | 4,8,16 | 4 | 1.06 |
| all | 1920x1080 | 0.8213 (0.7998-0.8711) | S=16 32x8 0.5853 (0.5747-0.6021) | 1.403 | 1.79 | YES | 8,16 | 8 | 1.06 |
| all | 3840x2160 | 3.1075 (3.1024-3.1123) | S=16 32x8 2.2999 (2.2910-2.3182) | 1.351 | 1.69 | YES | 4,8,16 | 4 | 1.09 |
- Same section 3b on the old front re-run CSV: tied S 4,8,16 at all three resolutions (smallest 4); best / S=1 kernel 1.05 / 1.09 / 1.16

Stream scaling at 32x8, ms/frame median (speed-up vs S=1):
| mode | res | S=1 | S=2 | S=4 | S=8 | S=16 |
|---|---|---|---|---|---|---|
| clahe | 1280x720 | 0.4372 | 0.3345 (1.31x) | 0.2356 (1.86x) | 0.2160 (2.02x) | 0.2190 (2.00x) |
| clahe | 1920x1080 | 0.9407 | 0.7019 (1.34x) | 0.5337 (1.76x) | 0.5072 (1.85x) | 0.5170 (1.82x) |
| clahe | 3840x2160 | 3.2731 | 2.6305 (1.24x) | 1.7949 (1.82x) | 1.7442 (1.88x) | 1.7530 (1.87x) |
| all | 1280x720 | 0.5082 | 0.3896 (1.30x) | 0.2751 (1.85x) | 0.2926 (1.74x) | 0.3111 (1.63x) |
| all | 1920x1080 | 1.0450 | 0.8213 (1.27x) | 0.6195 (1.69x) | 0.6011 (1.74x) | 0.5853 (1.79x) |
| all | 3840x2160 | 3.7819 | 3.1075 (1.22x) | 2.3029 (1.64x) | 2.3014 (1.64x) | 2.2999 (1.64x) |
- all 720p ranges are wide (S=4 0.2607-0.3151, 19%); medians rise above S=4 but S=8/16 overlap with S=4. 1080p clahe also noisy (S=8 0.4912-0.6825)
- S=1 per-frame CUDA-event medians, 32x8 (all mode): 720p H2D 0.102, resize 0.053, blur+gray 0.099, CLAHE 0.043, Sobel 0.034, sharpen 0.030, D2H 0.099 ms; 1080p 0.214 / 0.107 / 0.216 / 0.094 / 0.074 / 0.062 / 0.215; 4K 0.809 / 0.388 / 0.841 / 0.358 / 0.286 / 0.242 / 0.831. At S>=2 the event times grow strongly (e.g. 4K CLAHE 0.358 -> 1.18 ms at S=2, ~2.1 ms at S=4) because they include waiting for busy engines/SMs

Block shape (16x16 vs 32x8; * = non-overlapping):
| mode | res | kernel ms at S=1 | ms/frame at S=4 | ms/frame at best S |
|---|---|---|---|---|
| clahe | 1280x720 | 1.04 | 1.03 | 1.035* (S=8) |
| clahe | 1920x1080 | 1.06* | 1.06 | 0.97 (S=16, overlap) |
| clahe | 3840x2160 | 1.06* | 1.06* | 1.063* (S=8) |
| all | 1280x720 | 1.04* | 1.09 | 1.09 (S=4, overlap) |
| all | 1920x1080 | 1.05* | 1.05 | 1.057* (S=16) |
| all | 3840x2160 | 1.05* | 1.06* | 1.058* (S=16) |

Memory and setup per slot (MB = 10^6 bytes; setup = 16 slots incl. pinned buffers):
| mode | res | src | VRAM calc | VRAM measured | pinned | PCIe MB/frame | setup ms (16 slots) |
|---|---|---|---|---|---|---|---|
| clahe | 1280x720 | 768x432 | 11.2 | 13.8 | 1.9 | 1.92 | 12.1 |
| clahe | 1920x1080 | 1152x648 | 25.2 | 27.5 | 4.3 | 4.31 | 23.9 |
| clahe | 3840x2160 | 2304x1296 | 100.4 | 103.2 | 17.3 | 17.25 | 83.3 |
| all | 1280x720 | 768x432 | 13.1 | 15.7 | 1.9 | 1.92 | 11.4 |
| all | 1920x1080 | 1152x648 | 29.3 | 31.6 | 4.3 | 4.31 | 24.4 |
| all | 3840x2160 | 2304x1296 | 117.0 | 119.8 | 17.3 | 17.25 | 71.5 |
- Measured exceeds calculated by 2.3-2.8 MB per slot (Finding 36b). Setup per slot ~0.7 (720p), ~1.5 (1080p), ~4.5-5.2 ms (4K)

## Test results: A9.2 first A9 runs (2026-12-10, single runs)
A9 4/1 all, compute-only, long video (3770 frames): Total Time 1.658 s; chosen S=8 after 1012 tuning frames (351.5 ms of the run), estimated overhead vs chosen S 56.0 ms (3.4% of the run), decision 2.7 us
| S | windows | ms/frame median (min-max) |
|---|---|---|
| 1 | 3 | 0.5028 (0.4881-0.5370) |
| 2 | 3 | 0.3955 (0.3793-0.4125) |
| 4 | 3 | 0.3080 (0.3048-0.3097) |
| 8 | 3 | 0.2920 (0.2886-0.2954) |
| 16 | 3 | 0.3046 (0.2909-0.3058) |
- Tie set {8, 16} -> S=8 (P3 confirmed). Windows 38-70 frames each (20 ms minimum dominates at 720p), settle 8 (16 after S=16). Frames per limit (a9_gpu_timings.csv): 1:143, 2:177, 4:220, 8:2996, 16:234. In-pipeline S=8 beats S=4 (non-overlapping), as in the A8 4/1 benchmark (Finding 48)
- P2 (overhead < 1%) NOT met at 3,770 frames: the tuning span is 27% of this video; the overhead comes mainly from the S=1 and S=2 windows. It scales with 1/video length (~0.3% at ~38k frames, arithmetic); optional refinement: drop clearly dominated candidates after round 1-2
- Discrepancy to explain: the run averages 1.658 s / 3770 = 0.44 ms/frame, but the windows (and post-tuning S=8) run at ~0.29 ms/frame; the estimated tuning overhead (56 ms) explains only ~10% of the gap. Hypothesis (untested): the long input itself is slower per frame (e.g. decoder work at the 9 loop boundaries of the stream-copied file), outside the measured windows. Diagnostic (2026-12-10, A8 4/1 S=8 all compute-only, 3 alternating single runs short/long): short 0.338 / 0.724 / 0.384 ms/frame, long 0.299 / 0.407 / 0.376 ms/frame -> the long input is NOT slower (hypothesis rejected). Instead run-to-run variation is large (up to 2.1x on the short input), and it is in decode: decode busy 0.257-0.654 ms/frame at 83-90% utilisation tracks Total Time in every run (decode-bound at S=8, Finding 48); GPU done wait 0.27-0.60. So the A9 run's 0.44 ms/frame average is within the A8 spread; whether decode speed also drifts WITHIN a run (windows fast, later frames slow) is open -> next: per-frame completion times (done_ms) and a throughput time series; cause of the decode variation untested (CPU frequency/power state, FFmpeg's decoder threads, background load)
- Throughput time series (2026-12-10, done_ms column, 200 ms buckets, long input, compute-only, single runs; machine: powersave governor, performance profile, AC, load 0.4): A8 4/1 S=8 run 1 flat ~0.32-0.36 ms/frame; run 2 0.34 until ~600 ms, then a STEP to ~0.44 ms/frame for the rest of the run (decode-bound, decode util 84%). A9 4/1 run 1 chose S=2 (946 tuning frames), then ran GPU-limited at limit 2 at ~0.41-0.43 ms/frame for the whole run (decode util only 60%, Q1 push wait 0.16), i.e. ~25% slower than A8 S=8 in the run before; A9 run 2 chose S=4 and ran at ~0.30 ms/frame. Across 3 A9 runs: chosen S = 8, 2, 4 -> the selection is UNSTABLE. Mechanism (consistent with the data, partly hypothesis): decode speed changes in steps within and between runs (cause untested: decode/main thread migrating between P- and E-cores, CPU frequency/power state); with 3 short (20 ms) windows per S, a window measured during a slow-decode phase widens that candidate's min-max range, ranges overlap more, and the smallest-tied-S rule then picks a too-small S. The error is asymmetric: too small an S limits the GPU for the rest of the run (S=2: ~0.42 vs ~0.33 ms/frame), too large an S only costs memory -> the tie rule needs revising before A9.3/A9.4 (design decision pending; diagnostic: pinned vs unpinned A8 series and A9 choice stability)
- Pinning diagnostic (2026-12-10, A8 4/1 S=8, long input, 200 ms buckets): unpinned all 3 runs drift (0.29-0.48 ms/frame); HPC_A8_PIN=1 runs 1-2 flat 0.30-0.31, run 3 still one step (0.34 -> 0.44 -> 0.30). Old rule, chosen S over 6 runs: unpinned 1, 4, 8, 4, 4, 2 (S=1 run 1.901 s); pinned 2, 4, 4, 4, 4, 4. Thread migration is a likely contributor but not the only cause (FFmpeg's decoder threads stay unpinned; CPU frequency/power untested)
- REVISED RULE (A9.2b, paired confirm/recheck), long input, compute-only, A9 4/1 all, 12 runs: unpinned explore best 16, 16, 8, 4, 8, 8 -> chosen 4, 8, 8, 4, 8, 8 -> final (after rechecks) 8, 16, 8, 4, 8, 8, Total 1.579 / 1.566 / 1.519 / 1.417 / 1.283 / 1.304 s; pinned chosen 8, 8, 8, 8, 4, 8 -> final 8, 8, 8, 8, 8, 8, Total 1.307 / 1.346 / 1.268 / 1.220 / 1.355 / 1.207 s. Chosen S never 1 or 2 (prediction: 4 or 8 in >= 11/12, never 1-2: met, 12/12); rechecks moved up 3 times (4->8 twice, 8->16 once). The higher unpinned totals occur with good S values: decode variation, not the choice
- Detailed run (unpinned): explore best 8; confirm S=4 vs 8 paired ratios 1.046 1.130 1.118 -> keep 8 (matches Finding 48: in A8 4/1 S=8 beats S=4); recheck S=8 vs 16 ratios 1.092 1.045 0.960 -> median 1.045 < 1.05 -> stay, although the whole pipeline had slowed to ~0.44-0.51 ms/frame during the check (paired ratios cancel the common slowdown). Tuning 1453 frames (492.5 ms), estimated overhead 69.9 ms (~5% of the run; the confirm windows add to the explore cost), decision time 68.8 us
- Full mode (encode-bound), long input: explore best 16; confirm S=8 vs 16 ratios 0.866 0.824 1.090 -> not unanimous -> kept S=16 (old rule chose S=1). Prediction (steps down to a small S) NOT met: in the encode-bound regime the windows are very noisy, and the unanimous rule then keeps the larger S. Throughput is unaffected (21.49 s, = A8), but the memory benefit is lost (16 slots instead of 1). Possible refinement (optional, not implemented): an occupancy signal - if the mean frames in flight at S_b is far below S_b, S is not binding and a smaller S is safe without a throughput comparison
- All A9 verify runs identical: short input A9 1/1 all, 4/1 all, 6/1 blur; long input A9 4/1 all (full mode) and A9 8/2 all with HPC_A8_SLACK=0
- A9.3 slot freeing (2026-12-10, long input, compute-only unless noted): all mode, rechecks on: chosen 8, kept 16 of 16 (next larger kept for rechecks), nothing freed (as expected); rechecks off: chosen 4 (2071 tuning frames: explore + 3 confirm steps), `slots freed after frame 2087: 16 -> 4 (drained 15 in-flight frames, 10.41 ms incl. freeing); VRAM free 3551.8 -> 3740.5 MB (188.7 MB released)` = 12 x ~15.7 MB; front mode default: chosen 8 (4 rechecks, Total 4.85 s), kept 16 -> prediction "small S in CPU-bound front" NOT met (same mechanism as full mode: S does not matter, windows are noisy, the unanimous step-down rule keeps the larger S); shrink off: kept 16. Forced shrink for md5 checks (HPC_A9_TOL_PCT=100, rechecks off, full mode, long input): A9 4/1 all, 4/1 front, 6/1 blur and 8/2 all with zero slack identical (3770); 16 -> 1 freed 220.2 MB (blur, 15 x ~14.7) and 234.9 MB (all, 15 x ~15.7); drained 0 frames in full mode (encode-bound, <= 1 frame in flight), so the drain-with-frames-in-flight path is verified only in compute-only runs (no md5 there). Short-input A9 runs identical. The estimated-overhead figure becomes unreliable under decode drift (negative values -125 / -460 ms): it compares tuning windows with the chosen S's explore median; the end-to-end comparison in A9.4 is the valid overhead measure
- A9.3b occupancy step-down (2026-12-10, long input; occupancy = frames on the GPU at each completion during the explore windows at S=16; step down to the smallest candidate >= p95 if below the best-median S): all compute-only: mean 16.00, p95 16 -> no step-down (as predicted); chosen by speed over 7 runs: 16, 8, 8, 8, 16, 16, 8 (Totals with 16: 1.389 / 1.826 / 1.434 s, with 8: 1.166-1.218 s; the confirm 8 vs 16 fails unanimity in noisy runs, so S=16 is kept: memory, not throughput, should differ; the slower totals coincide with noisy runs) -> prediction "4 or 8 in all runs" NOT met (3/7 chose 16). front compute-only: mean 1.10, p95 2 -> S=2 (occupancy), 5 rechecks, final 2, kept 4, 16 -> 4 freed 151.0 MB, Total 4.886 s (4.85 s before, unchanged). clahe compute-only: mean 1.40, p95 2 -> S=2, one recheck moved up to 4, kept 4, freed 163.6 MB, Total 2.741 s. all FULL mode: mean 1.22, p95 2 -> S=2, one recheck up to 4 (7 rechecks), kept 4, freed 188.7 MB, Total 21.85 s (= A8). blur 6/1 full mode (verify run): mean 1.00, p95 1 -> S=1, kept 2, freed 205.5 MB. In noisy, non-GPU-bound regimes the majority recheck occasionally moves up once (bounded: only the next larger slot is kept). All verify runs identical (short A9 1/1, 4/1 all, 6/1; long front, clahe, blur full mode; A9 8/2 all zero slack). Frames Emitted 3770 in every run
- A9 1/1 all, FULL mode, long video: chosen S=1 after 495 tuning frames (2.67 s of the run), overhead 15.3 ms: encode-bound, all S tie, so the smallest-S rule picks S=1 (least VRAM; behaviour as intended, P4-like)
- Short video (377 frames): `tuning INCOMPLETE` after 5 of 15 windows (one round), best so far S=8 (not applied); output identical

## Test results: A9.4 evaluation (2026-12-10)
Protocol: bench_cpu.sh compute-only, A8 4/1 at fixed S vs A9 4/1, interleaved, one discarded warm-up, 10 repeats (W4: 5), unpinned (default), commit ffc1362 (uncommitted_files=0), nvidia-smi clock log per workload. Rule: a difference counts only with non-overlapping min-max ranges. Speed-up column = vs the first row (A8 S=2). CSVs: results/cpu_bench_noenc_20261210_120301 (W1), _120428 (W2), _121034 (W3), _121049 (W4); stdout results/bench_a9_W{1..4}.txt, clock logs bench_a9_W{1..4}_monitor.csv

W1, all mode, long input (3,770 frames):
| cfg | median s | min-max | vs S=2 | sys s | faults | RSS MB |
|---|---|---|---|---|---|---|
| A8 S=2 | 1.497 | 1.465-1.522 | 1.00 | 0.34 | 41192 | 274 |
| A8 S=4 | 1.178 | 1.163-1.188 | 1.27 | 0.32 | 42202 | 278 |
| A8 S=8 | 1.154 | 1.134-1.166 | 1.30 | 0.33 | 45256 | 290 |
| A8 S=16 | 1.172 | 1.149-1.183 | 1.28 | 0.35 | 49430 | 306 |
| A9 | 1.211 | 1.183-1.225 | 1.24 | 0.34 | 49134 | 305 |
- A9 chosen S=8 x9, S=4 x1; final = chosen in all runs. S=4/8/16 overlap with each other (S=8 nominally best); A9 vs S=8 non-overlapping (+4.9%, +57 ms); A9 vs S=4 and S=16 touch at 1.183 s; A9 vs S=2 non-overlapping (1.24x)

W2, front and clahe, long input:
| mode | A8 S=2 | A8 S=8 | A8 S=16 | A9 | A9 chosen | A9 final |
|---|---|---|---|---|---|---|
| front | 5.180 (5.053-5.306) | 5.179 (4.984-5.217) | 5.121 (4.998-5.173) | 5.097 (4.899-5.196) | S=1 x5, S=2 x5 | S=1 x5, S=2 x5 |
| clahe | 2.468 (2.420-2.551) | 2.492 (2.465-2.512) | 2.501 (2.445-2.651) | 2.500 (2.458-2.589) | S=1 x7, S=2 x2, S=4 x1 | S=1 x5, S=2 x4, S=4 x1 |
- All ranges overlap within each mode (tie). A9 keeps chosen + next larger slots (2-4, max 8 in one clahe run) vs 8 or 16 for the fixed configurations; with the measured per-slot VRAM (~13-17 MB at 720p) that is ~25-70 MB vs ~100-270 MB of GPU slot memory (arithmetic, not measured per run). RSS (host) is the same as S=16 because the pinned pairs are sized for S_max

W3, all mode, short input (377 frames): A8 S=2 0.166 (0.159-0.173), A8 S=8 0.127 (0.125-0.135), A9 0.145 (0.142-0.160); A9 tuning incomplete in 10/10 runs (chosen -). A9 vs S=8 non-overlapping (+14%), vs S=2 non-overlapping (1.15x)

W4, all mode, very long input (37,700 frames, 5 repeats): A8 S=2 14.976 (14.851-15.107), A8 S=8 11.835 (11.795-11.867), A9 11.860 (11.852-12.002); A9 chosen S=8 x4, S=4 x1 (moved up to 8), final S=8 x5. A9 vs S=8 overlap (+25 ms, 0.2%); vs S=2 non-overlapping (1.26x)

Clocks (busy samples): W1 SM min/median/max 1552/1792/1950 MHz, max 89 deg C; W2 1740/1740/1935, 77 C; W3 1897/1920/1920, 78 C; W4 1530/1545/1905, 91 C (W4, ~4 min sustained, ran throttled as in Finding 37; interleaving keeps the comparison fair; A8 S=8 per frame 0.314 ms at 1,545 MHz vs 0.306 ms in W1 at 1,792 MHz: the decode co-limit (Finding 48) makes the pipeline almost insensitive to the GPU clock)

Prediction check (pre-registered in the A9.4 plan): P1 A9 vs S=2 >= 1.15x, non-overlapping: MET (1.24x W1, 1.26x W4). P2 A9 0-8% slower than the best fixed S at 3,770 frames: MET (+4.9%, non-overlapping). P3 chosen S in {4, 8, 16}, never 1-2: MET (10/10). P4 front/clahe tie, A9 S <= 4: MET (final S 1-4 in 20/20). P5 short video not faster than S=8: MET (14% slower, tuning incomplete). P6 37,700 frames within noise of S=8: MET (overlap, 0.2%)

## Findings (supported by data; mechanisms marked as hypotheses)
1. Serial encode caps full-pipeline speedup at ~1.85-1.9x: encode ~5.9 ms/frame under the reorder lock ~= 6.1 ms/frame achieved; ceiling lifts when encode is removed (compute-only scales to 4.5x at 8 workers). Also caps all GPU algorithms in full mode (A7 = A4; A8 1.86-1.91x; blurgray changes nothing in full mode). Refined by Finding 41: with clahe the parallel algorithms reach 1.97x, so the "ceiling" depends on how fast the encoding thread runs, not only on encode work
2. Default glibc allocation cost ~1 s/run of kernel page-fault time; fixed with process-wide mallopt (HPC_NO_MALLOC_TUNE=1 restores default)
3. Static vs dynamic vs pinned scheduling: no measurable difference on this workload (both modes)
4. SMT: ~2% gain for filter-only work, 1.18x when encode and filters can overlap on the two hardware threads (mechanism = hypothesis; needs perf IPC)
5. Confining FFmpeg decoder threads to the processing CPU (A1) costs 5% (full) / 10% (compute-only); moving decode off-core gains ~2%
6. At 8 workers compute-only, workers (not the main thread) are the limit: main thread waits ~0.6 ms/frame on a full queue (cause untested: E-cores, memory bandwidth, or lock contention)
7. Original A5 penalty (~25%) came from main thread and worker 0 sharing one physical core; fixed by topology-aware pinning
8. An integer separable GPU implementation ([1 4 6 4 1], REFLECT_101, (S+128)>>8) reproduces OpenCV 4.6's 8-bit GaussianBlur(5x5, sigma 0) exactly; GPU correctness for blur needs no tolerance. Consequence: A6, A7 and A8 end-to-end outputs are md5-identical to A0
9. PCIe link is power-managed: Gen1 x8 idle, Gen4 x8 under load; pinned 64 MiB reaches ~9.7 GB/s (~62% of Gen4 x8 theoretical 15.75 GB/s). Pinned is ~1.3-1.5x faster than pageable at frame sizes
10. For the blur-only GPU path, transfers are ~81% of GPU wall time per frame (kernels 0.133 ms). Reducing transferred bytes matters more than kernel speed (confirmed by step 2a: D2H 0.28 -> 0.10 ms gives most of the 0.21 ms wall saving, Finding 26)
11. A6 (blur on GPU, one stream, synchronous) is 1.04x faster than A0 in both modes. The gain is small because blur is ~18% of compute and its GPU time is mostly transfer
12. In A6 the blur stage drops 1.019 -> 0.736 ms but CLAHE rises 2.592 -> 2.671 ms (+0.079). Hypothesis: blurred frame arrives by DMA into pinned memory and is cold in CPU caches. Test later with perf cache-miss counters
13. GPU algorithms use more kernel time (+~0.15-0.22 s sys), page faults (+5-8k) and memory (+~80-90 MB RSS) than their CPU counterparts; measured process-wide, most likely CUDA context/runtime and pinned-buffer setup (outside Total Time). A8 adds the pinned pair pool: RSS 322-391 MB vs A4 8 260 MB. blurgray lowers RSS by ~20-35 MB (smaller pinned outputs)
14. GPU setup (~0.11 s, up to 0.23 s) is about as large as or larger than the GPU gain on this 377-frame video (A6 0.08-0.15 s; A7 0.02-0.06 s compute-only). Including setup, GPU offload does not pay off on this short video; break-even for A6 estimated ~270-830 frames. Relevant to A10 (video length) and to the evaluation plan (longer videos). With blurgray the A6 gain is 0.18 s compute-only, i.e. now larger than a typical setup time (~0.12 s); with clahe it is 1.55 s (Finding 40)
15. In A6 the GPU is busy ~13% of each frame; one synchronous host thread cannot feed multiple streams
16. GPU-only stream scaling (GPU_STREAM_BENCH): 1.38x at S=2, 1.71-1.72x at S=4-8 (plateau ~0.40 ms/frame, ~2500 frames/s). Copy/compute overlap across streams is real but partial: combined copy throughput ~13.9 GB/s vs ~10 GB/s single-direction, i.e. H2D and D2H overlap only ~1.35-1.4x instead of 2x. Cause untested (hypotheses: bidirectional PCIe/host-memory limits, single-thread issue overhead); Nsight Systems timeline would show it. Reproduced by GPU_SWEEP (2026-11-30) and shown to be resolution-independent for blur (13.8-14.3 GB/s at 720p/1080p/4K, Finding 34)
17. A7 is faster than A4 in compute-only mode at both M: M=4 1.07-1.09x, M=8 1.04-1.06x (non-overlapping ranges). Partial explanation (single-run traces): with 4 workers EVERY CPU stage slows 22-52% vs A0 (cause untested: shared memory bandwidth/cache/clock), not only blur. CPU blur in A4 is therefore 1.31 ms, so offloading it saves ~0.33 ms/frame of worker time in A7 (vs 0.28 ms for A6 vs A0), ~5% of worker time (7.26 -> 6.90 ms). This accounts for most but not all of the 7-9% benchmark gain; remainder unexplained (traces are single runs from another session)
18. Stream count barely matters for the blur-only pipeline: M=4 S=1/2/4 indistinguishable; M=8 S=1 ~2% slower than S>=2 (mean slot wait 1.06 ms/frame vs ~0.004 ms at S=4), S=2/4/8 equal. The GPU is far from saturated: the pipeline needs ~785 frames/s, one stream delivers ~1460 frames/s, S>=4 ~2500 frames/s. CPU stages are the limit. Open: why 1 ms wait/frame at 8/1 costs only ~2%
19. Consequence for A9: with blur-only GPU work there is almost no stream-count tuning space (S=2 suffices). A meaningful A9 study needs a workload where GPU configuration matters (more stages on GPU, higher resolution, or both). Still true after step 2a: the A8 GPU thread is 4-6% busy and kernels are ~0.1 ms/frame. Refined by the pre-study (Findings 34-36): GPU-only, S does matter (up to 1.25x blur, 1.54x front); inside the current pipelines it cannot matter because of the headroom
20. Under 4-worker load the GPU blur costs the worker ~0.98 ms (A7 4/2 trace) vs ~0.74 ms in sequential A6; cause untested (slower copies under concurrent CPU memory traffic, sync/wake-up latency). A8 shows the same effect from the GPU thread's side: compute-only H2D/D2H 0.60/0.56 ms vs 0.35/0.32 ms in full mode (single runs); at 8/2 blur 0.85/0.81 ms (step 2a single run)
21. Topology-ordered pinning that is not role-aware hurts A8 in full mode by ~13%: with main, GPU and resize threads placed first, half of the 6 tail workers land on E-cores (12-14), and because encode runs in whichever tail worker completes the next frame, the serial encode sometimes runs on an E-core (encode mean 7.13 vs 6.29 ms in A4; Total Time / 377 tracks the encode mean in both). Unpinned (2.25-2.29 s) or all tails on P-cores (A8 3/1 pinned, 2.27-2.31 s) remove the penalty; in compute-only mode pinning makes no measurable difference. Consequence: placement must know which thread carries the serial critical path (motivation for role-aware placement in A10). A8 default is therefore unpinned (HPC_A8_PIN=1 opt-in)
22. CPU-GPU stage pipeline vs frame-parallel, compute-only, equal thread budgets (blur mode): at 9 threads A8 6/1 = A7 8/2 (0.478 vs 0.477 s, ranges overlap), both faster than A4 8; at 12 threads A8 8/2 0.417 s beats A7 11/2 0.440 s (1.06x) and A4 11 0.467 s (1.12x), non-overlapping. Hypothesis (consistent with stage summaries, untested): in A7 each worker waits ~1 ms/frame for the GPU (Finding 20); in A8 only the dedicated GPU thread waits, so tail workers never block on the GPU; at 9 threads A8 cannot benefit because 2 of its threads (GPU thread ~3% busy, single resize thread) are not tail workers. Changed by blurgray at 9 threads: see Finding 28
23. A8 bottleneck structure (stage summaries, single runs, blur mode): 6/1 is limited by both resize (95% util, 1 thread) and tail (93%); 8/2 is tail-limited (resize 74%, tail 93%). Pipeline model T / tail-busy predicts 8 / 8.15 ms = 1.02 ms/frame (~0.38 s for 377 frames) vs 0.417 s measured. Per-frame CPU stage costs rise with thread count (tail 7.0 -> 8.15 ms from 9 to 12 threads; resize 1.19 -> 1.61 ms with 2 resize workers), the same contention pattern as Finding 17. The GPU thread is ~3-5% busy: one GPU thread is enough for the blur-only path
24. Full mode, A8 vs A4/A7 (benchmark 1): every A8 config (2.305-2.341 s) is faster than A4 8 (2.394 s; non-overlapping, 2-4%); vs A7 8/2 only A8 4/1 and 8/2 do not overlap. The fastest full-mode A8 is the one with the fewest threads (4/1). Stage summary 4/1 full: tails 18% busy and wait 20 ms/frame in reorder(+encode), i.e. still encode-bound (Finding 1). Hypothesis (untested): fewer busy threads leave more CPU/memory bandwidth for the serial encode
25. OpenCV 4.6 (this apt build, AVX2 dispatch) computes 8-bit BGR2GRAY as (3735 B + 19235 G + 9798 R + 16384) >> 15, verified for all 2^24 BGR values at width 1280 (tools/gray_probe.cpp). The 14-bit form (1868/9617/4899, >>14) differs in 45,874 cases (by 1), float 0.114/0.587/0.299 in 23,372. With these weights, and each channel rounded after the blur first, the fused GPU blur+gray is bit-identical (GRAY_CHECK 0 / 347M, also at odd widths 37 and 61). Consequence: R1b needs no tolerance and all GPU modes stay md5-identical to A0. Caveat: other OpenCV versions/builds may differ; GRAY_CHECK is the per-machine guard
26. R1b per-frame GPU cost (sequential, single-run medians): D2H 0.284 -> 0.100 ms, kernels 0.133 -> 0.110 ms, GPU wall 0.743 -> 0.538 ms, while the GPU now replaces 1.36 ms of single-thread CPU work (blur + gray) instead of 1.08 ms. Under A8 8/2 load (single run): D2H 0.81 -> 0.23 ms, submit-to-done 2.03 -> 1.11 ms
27. blurgray is faster than blur in compute-only mode for every GPU algorithm (non-overlapping ranges, 2026-11-24): A6 1.09x, A7 8/2 1.13x, A8 6/1 1.06x, 6/2 1.08x, 8/2 1.10x. A6 saves 0.47 ms/frame, matching the per-stage prediction (GPU wall -0.205 ms + CPU cvtColor 0.29 ms = 0.50 ms; arithmetic from single runs). Best compute-only result so far: A8 8/2 blurgray 0.383 s = 5.96x vs A0. Full mode: no difference (Finding 1). Also: RSS -20 to -35 MB, sys time and page faults slightly lower
28. Placing more work on the GPU shifts the A8 bottleneck, and a fixed stage-to-thread split does not follow it (stage summaries, single runs): A8 6/1 blurgray becomes resize-bound (single resize thread 95% util; tails drop to 80% util and wait 1.34 ms/frame on Q3 vs 0.74 with blur), so it gains least (1.06x); at 9 threads A7 8/2 blurgray (0.437 s) now beats A8 6/1 blurgray (0.459 s), non-overlapping, whereas with blur they tied (Finding 22). A8 8/2 (2 resize threads) stays tail-bound (tail util 92-94% in both modes) and gains 1.10x; pipeline model T / tail-busy predicts 8/8.28 -> 8/7.58 ms, ratio 1.09, vs measured 1.10. Per-frame tail cost fell by more than the removed cvtColor (6/1: -1.14 ms, 8/2: -0.70 ms vs ~0.3-0.4 ms cvtColor under load); hypothesis (untested): less inter-thread contention when tails are less busy, plus a smaller (0.92 MB) gray input. Consequences: (a) the next GPU step (resize on the GPU, step 2b) targets exactly the new A8 bottleneck; (b) the best thread split per stage depends on GPU placement -> motivation for adaptive stage/thread allocation in A10
29. OpenCV 4.6 (this build) cv::resize(INTER_LINEAR) for 8-bit images = float coordinate maths (f = (float)((d + 0.5) * scale - 0.5), floor, 11-bit weights cvRound((1-f)*2048) / cvRound(f*2048); columns: index clamped and weights 2048/0 at the edges; rows: weights kept, row index clamped at fetch) + horizontal exact integer sums + SIMD-style vertical pass ((H0>>4)*b0 >> 16) + ((H1>>4)*b1 >> 16), then (m+2) >> 2. Verified with 0 differences on 377 video frames and random images at the pipeline size (1 and 3 channels), odd sizes and a downscale (tools/resize_probe.cpp). The textbook scalar form (b0*H0 + b1*H1 + 2^21) >> 22 differs by 1 in ~10% of values; INTER_LINEAR_EXACT differs from INTER_LINEAR in ~15%. The GPU kernel reproduces it (FRONT_CHECK 0 diffs). Consequence: the whole front (resize + blur + gray) on the GPU is bit-exact, no tolerance or in-process --check needed, md5 identity holds for all GPU modes. Caveat as Finding 25: other OpenCV builds may differ; FRONT_CHECK / resize_probe are the per-machine guards
30. Front per-frame GPU cost (sequential, single run): H2D 0.105, resize 0.056, blur+gray 0.105, D2H 0.097 ms, GPU wall 0.372 ms, replacing 2.12 ms of single-thread CPU work (R1: 0.743 ms wall for 1.08 ms of CPU work). PCIe bytes per frame 1.92 MB vs 5.53 MB in R1. Under A8 load (single runs): H2D 0.25-0.32, D2H 0.18-0.23, submit-to-done 0.62-0.75 ms
31. front is the fastest GPU mode in compute-only mode for every algorithm and configuration (non-overlapping ranges, 2026-11-29): vs blurgray A6 1.22x, A7 8/2 1.18x, A8 6/1 1.19x, A7 11/2 1.22x, A8 8/2 1.10x; vs blur (whole step 2) A6 1.33x, A7 8/2 1.33x, A8 6/1 1.28x, A8 8/2 1.23x. Best compute-only results: A7 11/2 front 0.326 s (7.02x vs A0) and A8 9/1 front 0.332 s (6.89x), tied. Full mode: parallel algorithms stay at 1.86-1.90x (encode ceiling, Finding 1); the sequential A6 is not capped and gains (front 3.734 s vs blurgray 4.089 s, 1.10x; 1.18x vs A0). front also lowers RSS (A8 6/1 303 MB vs 353 MB with blur) and page faults. Superseded as fastest mode by clahe (Finding 40)
32. In front mode the A8 R stage is a 0.23-0.34 ms copy (17-39% util) that waits on the pinned-pair pool, and A8 is tail-bound (tail util 94% in 6/1, 8/2, 9/1; single runs). One R thread is enough: at 12 threads A8 9/1 front (0.332 s) beats 8/2 front (0.345 s), non-overlapping. Per-frame tail cost rises with the number of tails (5.66 / 6.47 / 7.45 ms at 6 / 8 / 9 tails, single runs; contention, Finding 23), and the simple T / tail-busy model ranks 8/2 above 9/1, the opposite of the measurement: the model is not reliable for choosing between near-equal splits (the second R thread also consumes CPU) -> measure. Equal thread budgets: at 9 threads A7 8/2 front (0.368 s) beats A8 6/1 front (0.381 s), non-overlapping; at 12 threads A7 11/2 front = A8 9/1 front (overlap) and both beat A8 8/2 front. The A8 advantage over A7 at 12 threads seen with blur (Finding 22) does not persist with blurgray or front. Hypothesis (untested): with less GPU time per frame, A7 workers lose less time blocking on the GPU (the mechanism Finding 22 credited to A8), while A8 still spends 2 threads on light roles (GPU thread ~6% busy, stage-in). Consequence for A10: the best algorithm and the best stage/thread split depend on GPU placement and thread budget (with Finding 28)
33. The GPU is still lightly loaded in front mode: GPU thread ~6% busy; kernels ~0.16 ms per frame against ~0.88 ms per frame achieved by A8 9/1; the CPU tail (CLAHE ~45% of A0 compute, plus Sobel and sharpen) is the limit. Consequences: (a) for A9, the tuning headroom of GPU parameters (streams, block shape) at 720p is likely small; it should be measured (including higher resolutions, Finding 19) before A9 is defined (done: Findings 34-36); (b) roadmap step 3 (Sobel + sharpen on GPU) conflicts with the contiguity constraint while CLAHE stays on the CPU: it would need a second round trip (GPU-CPU-GPU, ~0.92 MB each way), so it is only natural after CLAHE on the GPU (step 4)
34. GPU stream count S is a real tuning parameter, and its best value depends on the GPU mode (A9 pre-study, GPU-only, 5 interleaved repeats, 2026-12-01). By the pre-registered rule (>= 1.05x and non-overlapping vs the default S=2 32x8), S is sensitive in 6 of 9 (mode, resolution) cells: blur 1.20-1.26x (best S=4), front 1.16-1.54x (best S=4-16, tied), blurgray not at all (S=2 already best; S>2 1-3% slower). The best S differs between modes (2 / 4 / 4-8); within a mode it does not change with resolution once throttling is removed (front looked resolution-dependent only in the throttled run, Finding 37). Mechanism, consistent with the numbers but untested (hypothesis; Nsight Systems would confirm): the best S is set by the mode's bottleneck resource. blurgray (output 1/3 of input) is bound by the single H2D copy engine: at S=2 it moves 9.2-9.4 GB/s host-to-device, the measured one-direction pinned limit (~9.7 GB/s), so more streams cannot help. blur is bound by both copy directions: S=4 is needed to keep both engines busy and it then plateaus at 13.8-14.3 GB/s combined at every resolution (Finding 16). front transfers little (1.92 MB/frame at 720p), so at the best S it approaches its own kernel time (1.04-1.16x of the S=1 kernel time) and needs 4+ streams to hide the copies behind kernels. Prediction for the all-GPU mode (step 4): more kernel-bound, so the S optimum and its value should be re-measured
35. Thread-block shape is not worth tuning for the current kernels (all of which are one-thread-per-pixel, no shared memory). It never changes the result (P.1 checks; all 315 sweep configurations exact). Kernel times at S=1 differ slightly but measurably: 32x4, 64x4 and 128x1 within -3% to +1% of 32x8; 16-wide blocks 3-10% slower (hypothesis: a warp spans two rows, i.e. two memory segments), 32x16 5-7% slower. In copy-bound modes (blur, blurgray) these differences vanish completely in throughput (0.99-1.02x at S=4); in kernel-bound front they show only for the bad shapes (16-wide, 32x16: 1-10% slower at S=4). The best shape at the best S is never more than 1.1% better than 32x8 (overlapping ranges in every cell). Consequence: A9 keeps block shape fixed at 32x8; re-test when CLAHE kernels (shared memory, atomics) exist. Step 4a single runs: 16x16 = 32x8 for all clahe-mode kernels; a 7x3 block (21 threads, 11 of 32 lanes idle) slows every kernel 2.5-3x without changing results (Finding 39)
36. On the current pipeline workload (720p, front on the GPU), tuning the GPU configuration cannot change end-to-end time: GPU-only front delivers 0.244 ms/frame at the default S=2 and 0.158 ms at the best S, against the 0.88 ms/frame that A8 9/1 front achieves (GPU headroom 3.6-5.6x; arithmetic; GPU-only figures exclude the slower copies under CPU load, Findings 20, 30). A measurable A9 effect therefore needs a GPU-bound workload (all stages on the GPU, higher resolutions, or a GPU-only policy). Revised by Findings 45, 48 and 50-51: with all stages on the GPU, S changes end-to-end time at 720p (1.32x default vs best in A7 4/S; 1.16-1.28x in A8). Costs that A9 must account for: (a) memory grows linearly with S (4K blur measured 100.7 MB VRAM + 49.8 MB pinned per slot, ~1.6 GB VRAM at S=16) while throughput is flat or slightly worse above the knee (S=16 2-4% slower than S=4 in blur/blurgray), so ties should go to the smallest S; (b) measured VRAM per slot exceeds the allocation sum by 0.3-3.7 MB (larger relative overhead at small frames; hypothesis: allocation granularity), so feasibility checks must use measured, not calculated, sizes; (c) slot setup takes 10-189 ms for 16 slots, and one 210-frame candidate measurement ~0.03-0.05 s at 720p up to ~0.7-1.2 s at 4K, i.e. a full S search can cost more than a short video's processing time (same pattern as GPU setup, Finding 14)
37. Sustained GPU load throttles this laptop GPU after ~6 minutes: SM clock ~1,890-1,920 MHz for the first ~6 min of the full sweep, then 1,425-1,450 MHz (~25% lower) at 88-89 deg C. Cooling to < 55 deg C before each run restores full clocks at 720p (median 1,897 MHz) but a ~1.5-min 4K run still drifts to a 1,680 MHz median (87 deg C). Throttling changed the apparent best S for front (run 1 vs run 2) but not the sensitivity conclusions. Consequences: (a) every long GPU measurement needs a clock/temperature log, and comparisons must be checked for clock drift; (b) the planned 10k-100k-frame evaluation runs will run throttled; (c) a configuration tuned on a cold GPU may not stay best on a hot one, which motivates A9's optional runtime reassessment (spec A9 step 11)
38. OpenCV 4.6.0+dfsg-13.1ubuntu1 (this machine), stage-isolated probe (tools/tail_probe.cpp, built with -ffp-contract=off): CLAHE(2.0, 8x8) for 8-bit images whose size divides by 8 = integer per-tile histogram, clip limit int(2.0 x area / 256) (112 at 160x90 tiles), excess spread as batch + residual (bin i gets +1 iff i % max(256/residual, 1) == 0 and i / step < residual), LUT = round-half-even(float(cumsum) x float(255/area)), then a float bilinear blend in OpenCV's operation order with every operation rounded (no FMA). This reproduces OpenCV exactly (0 / 347,443,200 on 377 frames; 0 on synthetic constant, two-level, uniform, dark, gradient and binary content at 64x48 to 3840x2160). The same maths with FMA contraction differs in 37,460 values (max 1), with double arithmetic in 39,758. Sobel CV_16S + convertScaleAbs = min(|g|, 255) exactly (exhaustive), and addWeighted 0.5/0.5 = round half to even of (a+b)/2 (exhaustive, 65,536 pairs). Without saturation |gx| + |gy| always has the parity of 2(l[x+1] - u[x-1]), i.e. is even, so rounding only matters where a gradient saturates; the real video has such pixels (half-up: 45,951 differences). sharpen (filter2D, integer-valued float kernel) = integer 5c - 4 neighbours with clamping, exactly. Borders REFLECT_101. Source check: the upstream 4.6.0 clahe.cpp CPU path is scalar (no SIMD), consistent with the probe. Consequence: all stages can be bit-exact on the GPU, provided the CLAHE kernels use explicit round-to-nearest float intrinsics (no FMA). tail_probe and CLAHE_CHECK (later ALL_CHECK) are the per-machine guards
39. GPU CLAHE (clahe_lut: one 256-thread block per tile, shared-memory histogram with atomics, clip, per-bin residual, Hillis-Steele scan; clahe_interp: one thread per pixel, host-built float tables, __fmul_rn/__fadd_rn, __float2int_rn) is bit-identical to cv::CLAHE(2.0, 8x8) on this build (CLAHE_CHECK: 0 / 347,443,200 on 377 frames for the front, chain and isolated comparisons; 0 on 20 synthetic cases incl. constant content with maximum clipping and non-zero residual; also with 7x3 and 16x16 blocks). Both kernels contain no FFMA in SASS; a control build with plain a*b+c does (nvcc contracts by default, which would cost ~37k differences per run, Finding 38). Cost (single run, 32x8): CLAHE kernels 0.047 ms per frame vs CPU CLAHE 2.343 ms (1 thread, incl. createCLAHE); GPU wall decoded frame -> CLAHE output 0.427 ms vs 0.372 ms for front (Finding 30), with the same 1.92 MB of PCIe traffic. The LUT kernel's low parallelism (64 blocks on 16 SMs) and shared-memory atomic contention on dark content are not a bottleneck at 720p (per-kernel split not measured)
40. clahe is the fastest GPU mode in compute-only mode for every algorithm and configuration (non-overlapping ranges, 2026-12-03): vs front A6 2.26x, A7 8/2 1.36x, A7 11/2 1.21x, A8 6/1 1.49x, A8 9/1 1.24x. Best compute-only results: A8 4/1 clahe 0.254 s (8.90x vs A0, 7 threads) and A8 6/1 clahe 0.256 s (tied); A7 8/2 clahe 0.261 s (8.68x). A6 clahe 0.709 s = 3.19x vs A0 (single thread + GPU). With clahe, adding threads makes runs SLOWER: A7 11/2 > 8/2, A8 9/1 > 6/1 and 4/1 (non-overlapping), A8 3/1 > 4/1; i.e. the pipeline is no longer limited by CPU tail capacity. At 9 threads A8 6/1 clahe beats A7 8/2 clahe (0.256 vs 0.261, non-overlapping), reversing the front result (Finding 32). The plateau at ~0.25-0.26 s (~1,470 frames/s) is close to the decode stage's capacity: in A8 6/1 clahe the single decode thread is 83% busy at 0.54 ms per frame (0.20 s for 377 frames; single run) -> decode is becoming the bottleneck (with Finding 42)
41. clahe is the first GPU mode that lowers full-mode time for the parallel algorithms: A7 8/2, A8 4/1 and A8 8/2 all 2.21-2.22 s vs 2.29-2.31 s with front (1.04x, non-overlapping), 1.97x vs A0 (previous "ceiling" 1.86-1.90x, Finding 1). A6 full clahe 2.816 s vs front 3.708 s (1.32x; 1.55x vs A0). Encode is still the dominant serial work (~5.7-6.3 ms per frame in earlier traces, ~2.1-2.4 s for 377 frames). Hypothesis (untested, same as Finding 24): the encode, which runs in whichever worker completes the next frame, runs faster when the other threads do less CPU work (less contention for cores, caches and memory bandwidth). Test: encode trace means in A8 4/1 full, front vs clahe
42. Moving CLAHE to the GPU makes the remaining memory-heavy CPU operations much more expensive per frame (A8 6/1 compute-only, single runs, front -> clahe): Sobel 1.70 -> 3.07 ms (A0: 0.79), stage-in copy 0.25 -> 0.39 ms, decode 0.40 -> 0.54 ms, GPU H2D / D2H 0.25 / 0.17 -> 0.39 / 0.29 ms; sharpen only 0.47 -> 0.52 ms. The tail is still 92% busy, but with 3.6 ms of work per frame instead of 5.2 ms. At the same time the frame rate rises from ~990 to ~1,470 frames/s. Two hypotheses were tested with single-run diagnostics (2026-12-03): (b) "Sobel reads a DMA-written pinned buffer that is cold in CPU caches / write-combined" is REJECTED: all pinned host memory is plain cudaMallocHost (cached, not write-combined), and in sequential A6 clahe (no contention) Sobel takes 0.804 ms reading straight from the pinned output (A6 front 0.883, A0 0.787); sharpen 0.365 (front 0.381). (a) contention between concurrent threads for memory bandwidth/caches therefore remains the likely cause (more frames per second means more memory traffic: Sobel writes and reads two CV_16S gradient images plus two 8-bit images per frame, ~6.5 MB; all copies/DMA slow together); not directly measured (perf uncore/memory-bandwidth counters would confirm). Same A6 runs: front 1.676 s, clahe 0.722 s; CPU sum of stage means 4.44 -> 1.91 ms per frame. Consequence for step 4b: moving Sobel + sharpen to the GPU removes exactly the stage that grew; the CPU side then is decode + stage-in + reorder, so decode (single thread, Finding 40) becomes the expected limit
43. The whole pipeline runs bit-exactly on the GPU (ALL_CHECK, 2026-12-07): sobel_blend (integer gx/gy, min(|g|,255), round-half-even blend) and sharpen3 (integer, clamp) give 0 differences at every stage boundary, chain and isolated, on 377 frames and 20 synthetic cases, also with a 7x3 block. Single-run cost at 32x8: Sobel 0.038 ms + sharpen 0.032 ms (CPU 1.10 ms); all GPU kernels together ~0.28 ms; GPU wall decoded frame -> final frame 0.493 ms vs 5.64 ms for the CPU chain on one thread (11.4x per frame, sequential, synchronous). PCIe traffic is unchanged (1.92 MB/frame). The all-mode CPU tail is a 0.056 ms copy-out (A6 trace), required because FrameReorder keeps the frame while the pinned buffer is reused
44. all is the fastest GPU mode in compute-only mode for every algorithm (non-overlapping vs clahe: A6 2.32x, A7 8/2 1.39x, A8 4/1 1.54x). Best compute-only results: A7 8/8 all 0.126 s = 17.8x vs A0 (~3,000 frames/s), A7 4/4 all 0.139 s = 16.2x with only 5 threads; A6 all 0.307 s = 7.33x with one CPU thread. Against the best measured CPU-only configuration (A4 8, 0.515 s on 2026-12-03 at the same A0 level) the best all-GPU configuration is ~4.1x faster (cross-run, approximate). In A6 all, the synchronous GPU wall is 62% of the per-frame time (0.50 of 0.81 ms; decode 0.18, stage-in 0.07, copy-out 0.06), i.e. A6 is now bound by GPU latency, not CPU work. This gives the spec's CPU-only vs GPU-only vs hybrid comparison its data points at 720p: CPU-only (A0-A5), GPU-heavy hybrids (front/clahe), and GPU-only processing with CPU decode/encode (all). Extended by Finding 49 (A8 with tuned S: 1/1 S=8 0.125 s = 18.0x with 4 threads)
45. In all mode the number of frames in flight S sets end-to-end throughput, i.e. the GPU configuration now matters inside the pipeline (revises Findings 19 and 36 for the all mode). A7 with 4 workers: S=1 0.251 s, S=2 0.183, S=4 0.139, S=8 0.138 (each step to S=4 non-overlapping; S=8 = S=4 because at most min(M, S) = 4 frames can be on the GPU); A7 8/2 = A7 4/2 (overlap): at fixed S the worker count does not matter. By the pre-registered pre-study rule (>= 1.05x and non-overlapping vs the default S=2) S is SENSITIVE end-to-end: best/default = 0.183/0.139 = 1.32x, worst/best 1.81x. A8, whose S is the compile-time constant 2, is limited by it: no stage is saturated (decode 58%, stage-in 32%, tails 6%, GPU thread 4% busy) while the GPU thread waits 0.377 ms/frame for completion; with 2 frames in flight and 0.79 ms submit-to-done the throughput bound is ~0.40 ms/frame = 0.149 s for 377 frames, close to the measured 0.154-0.164 s; A8 4/1 all is slower than A7 4/4 all (non-overlapping). Per-frame GPU event times grow with the number of frames in flight (wall 0.50 ms in A6, 0.79 submit-to-done in A8 at S=2, 0.96 ms in A7 4/4) because frames share the copy engines and SMs: throughput, not per-frame latency, is the metric (as Finding 16). Consequences: (a) A9 has a real end-to-end target at 720p; (b) A8's S must become a run-time parameter (A8 cannot otherwise benefit) - done 2026-12-07, explanation confirmed by Finding 48; (c) the useful S range is bounded by how many frames the pipeline can supply (A7: M workers), so frames-in-flight and worker/stage counts interact (A9/A10 boundary, spec section 10); (d) the GPU-only optimum S for all mode is unknown until GPU_SWEEP covers it
46. Full mode: all lowers the encode-bound parallel algorithms further: 2.09-2.14 s vs 2.21-2.22 s with clahe (non-overlapping, 1.04-1.06x); best full-mode result A8 4/1 all 2.091 s = 2.09x vs A0; A8 1/1 all (4 threads) 2.111 s. A6 all (one CPU processing thread + GPU) 2.373 s ties A4 8 (9 threads, 2.356 s). Compute is now <= 8% of full-mode time (A8 4/1: 0.164 s compute-only vs 2.091 s full), so the serial encode (~5.1-5.5 ms per frame) is the floor; the remaining full-mode gains since front (2.29-2.31 -> 2.09 s) are consistent with the encode running faster when other threads do less work (Findings 24, 41; hypothesis). Consequence: further full-mode gains need encode work (parallel/segmented encoding, a different codec, or a hardware encoder; whether NVENC is usable through this OpenCV build is untested) - outside the current scope; relevant to A10's policy space and to the evaluation's interpretation
47. GPU clock inside the pipelines stays mostly at 1740 MHz (step 4a: 157 of ~228 samples; step 4b: 120 of ~179), with short bursts at ~1,950 MHz and idle samples; no thermal throttling in these short runs. GPU-only sweeps ran at ~1,900 MHz (Finding 37). Hypothesis (untested): bursty pipeline load does not keep the GPU in its highest boost state. Consequence: GPU-only sweep numbers and in-pipeline GPU times are measured at different clocks; A9 candidate measurements should be taken inside the pipeline (or at least under pipeline-like load), not only GPU-only. Note (A8 S benchmark, 2026-12-07): that run sat mostly at ~1,940 MHz (47 of 73 samples, 4 at 1740) while configurations repeated from step 4b gave the same medians; the clock pattern therefore varies between sessions and its effect on these runs was not visible
48. A8's stream count S is a sensitive end-to-end parameter in all mode, and the S-bound explanation of Finding 45 holds inside A8 (2026-12-07, 10 interleaved repeats, compute-only). A8 1/1: S=1/2/4/8 = 0.200/0.145/0.127/0.125 s; A8 4/1: 0.200/0.162/0.134/0.127 s. By the pre-registered rule: best vs default S=2 = 1.16x (1/1, S=8; S=4 and S=8 tied, smallest-S tie-break -> S=4) and 1.28x (4/1, S=8; S=8 beats S=4, non-overlapping, 1.055x); S=1 is 1.23-1.38x slower than S=2; worst/best 1.57-1.60x. All predictions written before measuring held (S=1 0.19-0.23 s, S=4 ~0.13-0.14 s, S=8 ~ S=4 or slightly faster, 1/1 = 4/1 by overlapping ranges at every S). Mechanism (single runs, A8 4/1, Little's law): the pipeline supplies the frames: mean frames in flight 0.92/1.79/3.47/6.80 (85-92% of S); per-frame interval = submit-to-done median / frames in flight = 0.54/0.43/0.35/0.35 ms vs measured Total Time / 377 = 0.54/0.43/0.36/0.34 ms. From S=4 to S=8 submit-to-done doubles (1.21 -> 2.35 ms) while the per-operation CUDA event times rise only 3-11% (H2D 0.262 -> 0.290, kernels 0.176 -> 0.184 ms), i.e. the extra frames mostly queue: the GPU is close to saturation at ~0.34 ms/frame (~2,900 frames/s) inside this pipeline (hypothesis: queueing for the copy engines/SMs; Nsight Systems would confirm). GPU done wait 0.48 -> 0.36 -> 0.28 -> 0.28 ms; decode utilisation 45 -> 63 -> 79 -> 84% (busy 0.24 -> 0.28 ms/frame), so decode (single thread) and GPU throughput are now both near their limits. Consequences: S above ~4-8 cannot help at 720p in all mode (both limits within ~20% of each other); further gains need a faster decode (or decode into pinned memory to drop the stage-in copy) as well as GPU-side work
49. With a tuned S, A8 reaches the best compute-only results with the fewest threads: A8 1/1 S=8 0.125 s (0.124-0.128) = 18.0x vs A0 with 4 threads ties A7 8/8 0.131 s (0.126-0.133; 9 threads) and beats A7 4/4 0.140 s (0.137-0.142; 5 threads; non-overlapping, 1.12x); A8 1/1 S=4 also beats A7 4/4 (non-overlapping). The configurations A8 1/1 S=4, 1/1 S=8, 4/1 S=8 and A7 8/8 overlap (0.124-0.133 s, 17.3-18.0x): there is no single fastest configuration. This reverses step 4b's "A8 4/1 all slower than A7 4/4 all" (Finding 45), which was caused by the fixed S=2. Consequences for A9: (a) the best S depends on the pipeline configuration even within one GPU mode (A8 1/1: 4 by the smallest-S tie-break; 4/1: 8; A7 4 workers: 4, capped by M), so a fixed S cannot be best everywhere and A9 must measure candidates inside the pipeline (with Finding 47); (b) the margin between S=4 and S=8 is <= ~5%, so tuning time and memory matter in the objective (S=8 vs S=4: RSS +8 MB; VRAM per slot in all mode 15.7 MB at 720p, measured in the re-run, Finding 50)
50. clahe and all are S-sensitive GPU-only at every resolution and kernel-bound at the best S (pre-study re-run, 2026-12-07, real frames, 5 interleaved repeats, all 60 configurations exact). Best vs default S=2 (32x8): clahe 1.55 / 1.39 / 1.51x, all 1.42 / 1.40 / 1.35x at 720p / 1080p / 4K, all non-overlapping (SENSITIVE in 6 of 6 cells); S=2 gains only 1.22-1.34x over S=1, S >= 4 reaches 1.64-2.02x. At the best S, ms/frame is 1.06-1.10x of the summed S=1 kernel time (1.22x clahe 1080p, the noisiest group), i.e. the copies are almost fully hidden and the GPU is bound by its kernels at every resolution - the regime Finding 34 predicted for these modes. The prediction that the S gain would be smaller at 4K (extrapolated from front, where S=2 already captures most of the gain) was refuted: in clahe/all S=2 is far from the optimum at every resolution. Why S=2 hides so little here is untested (hypothesis: with only two frames in flight a frame's long kernel chain - 5-7 kernels incl. the low-parallelism clahe_lut, 64 blocks on 16 SMs - cannot overlap enough copy and kernel work of the other frame; per-op event times at S=2 triple, e.g. 4K CLAHE 0.36 -> 1.18 ms; Nsight Systems would show it). Block shape: 16x16 is 4-6% slower than 32x8 in kernel time at S=1 (non-overlapping in 5 of 6 cells) and 3-9% slower in throughput (non-overlapping at 4K and in three best-S cells); never better by the rule -> 32x8 stays fixed (Finding 35 extended to the CLAHE/Sobel/sharpen kernels). Memory: measured VRAM per slot clahe 13.8 / 27.5 / 103.2 MB, all 15.7 / 31.6 / 119.8 MB (2.3-2.8 MB above the allocation sum); setup ~0.7 / 1.5 / 4.5-5 ms per slot. GPU-only all 720p best 0.275 ms/frame vs ~0.33 ms/frame achieved by A8 1/1 S=8 (Finding 49): A8 reaches ~83% of the GPU-only throughput at similar clocks (~1,850-1,950 MHz in both runs); the gap is consistent with decode/stage-in being a co-limit (Finding 48; hypothesis). The 4K run was partly throttled (busy SM clock median 1,807 MHz, min 1,680, 87 deg C)
51. A fixed S=8 is within noise of the best S almost everywhere on this machine: S=8 is in the tie set (best not faster with non-overlapping ranges) in 11 of 15 GPU-only (mode, resolution) cells - front, clahe and all at 720p/1080p/4K, blur at 720p/1080p - and missing only for blur 4K (best 4) and blurgray (best 2, S=8 ~2% slower) at all resolutions; inside the pipelines S=8 is best or tied in A8 1/1 and 4/1 all (Finding 48), and in A7 with 4 workers S=8 = S=4 (capped by M). The smallest tied S differs between cells (4 or 8, Finding 50; 2 for blurgray, 4 for blur), but the throughput lost by always using S=8 is <= ~2-3% in every measured cell. Consequences for A9 (honest framing before it is designed): (a) A9 must be compared against the BEST FIXED S (S=8 on this machine), not only against the S=2 default; against S=2 it will show 1.2-1.5x simply because S=2 is a bad default for kernel-heavy modes; (b) on this laptop at these resolutions, A9's throughput advantage over a fixed S=8 is expected to be small; its measurable value must come from cases where a fixed S is wrong or costly: memory (all 4K: S=8 needs ~960 MB VRAM measured-based vs ~480 MB at S=4 for the same throughput; at 8K or with several pipelines a large fixed S may not fit), modes where S=8 is not best (blurgray, blur 4K), other machines (RTX 2060 desktop untested), and run-time changes (throttling, Finding 37); (c) tuning cost must stay below the gain: a full S search costs slot setup (~0.7-5 ms per slot) plus candidate measurements, so on short videos even a correct search can lose to a fixed S (Finding 36c)
52. A9 (online GPU auto-tuning of frames in flight) reaches the throughput of the best fixed configuration without an offline sweep, at a roughly constant tuning cost (A9.4, compute-only, 10 interleaved repeats). All mode, A8 4/1 pipeline: vs the S=2 default A9 is 1.24x (3,770 frames) and 1.26x (37,700 frames) faster, non-overlapping; vs the best fixed S on this machine (S=8, known only from the offline sweep and benchmarks, Findings 48, 51) A9 is 57 ms (4.9%, non-overlapping) slower at 3,770 frames and 25 ms (0.2%, overlapping) at 37,700 frames, i.e. the cost is the ~1,000-1,500 tuning frames (explore + confirm windows at slower candidates) and does not grow with the video; on 377 frames tuning does not finish (A9 14% slower than S=8, still 1.15x vs S=2). The choice is stable under the paired decision rule (W1 S=8 in 9/10 runs, W4 final S=8 5/5), whereas the first rule (min-max overlap + smallest tied S) chose S = 1-8 depending on decode noise and once cost 25-60% (A9.2 diagnostics; asymmetric error costs). All six pre-registered predictions were met. Consequence: A9 is worth it where the right S is not known in advance (other machines, modes, resolutions) and the video is long enough to amortise ~1,000 frames of tuning; where an offline sweep has already found S, a fixed S is equally fast and slightly cheaper on short videos
53. Resource side: when the GPU is not the bottleneck (front and clahe modes, CPU/decode-bound; full mode, encode-bound) every S gives the same throughput (W2: all ranges overlap), and A9's occupancy step-down (natural demand at S=16: mean 1.1-1.4, p95 2 frames on the GPU) selects S = 1-2 and frees 12-14 of 16 slots (151-206 MB of VRAM measured in A9.3b runs): same speed with ~4-8x less GPU slot memory than a fixed S of 8-16. When the GPU is the bottleneck (all mode, demand = 16 of 16) A9 keeps the chosen S=8 plus the next larger candidate for its rechecks, i.e. 16 slots, the same VRAM as fixed S=16 and twice fixed S=8; host pinned memory is always sized for the largest candidate (RSS = fixed S=16 in every workload). Refinements that would close these gaps (not implemented): release the next larger slot after a few rechecks without a move; size pinned pairs for the chosen S (needs a PinnedPairPool shrink, used concurrently by R/T workers); drop clearly dominated candidates early to cut tuning frames

## Stage 5 decisions (2026-11-15)
- M1 GPU blur definition: exact integer equivalent of cv::GaussianBlur(5x5, sigma 0): separable [1 4 6 4 1], BORDER_REFLECT_101, output (S + 128) >> 8. CONFIRMED: bit-identical, tolerance 0 (Finding 8)
- Correctness checks: (a) per-stage: BLUR_CHECK, GRAY_CHECK, FRONT_CHECK, CLAHE_CHECK, ALL_CHECK (each stage boundary separately; optional block shape argument since the pre-study); (b) end-to-end: GPU algorithms md5 vs A0 reference via verify_cpu.sh (A6, A7, A8 in all five GPU modes confirmed). In-process --check not needed: every stage turned out exact (Findings 38, 39, 43)
- M2: GPU algorithms use the same working resolution as the CPU path (1280x720). Done for A6, A7, A8
- Placement: R1 = blur only on GPU, BGR in/out (2.76 MB each way). R1b = blur + gray on GPU (DONE in step 2a, exact). R2 = front on GPU, resize + blur + gray (DONE in step 2b, exact). R3 = front + CLAHE (DONE in step 4a, exact, `--gpu=clahe`). R4 all stages (DONE in step 4b, exact, `--gpu=all`); Sobel/sharpen alone only as GPU-CPU-GPU (Finding 33)
- GPU code structure must allow changing which stages run on the GPU without a rewrite (needed by A10). Done via GpuMode + process_tail_after_gpu (step 2a); since step 4a every mode is a prefix of the stage chain (gpu_mode_resizes / gpu_mode_clahe helpers)
- GPU code keeps OpenCV out of .cu files; .cpp code uses gpu_blur.hpp via forward-declared CUDA handle types (and gpu_mem_info for VRAM queries; ClaheAxis also forward-declared)
- Timing rule for GPU algorithms: GPU setup (CUDA context, buffers, one warm-up per stream) before the timer and reported as "GPU Setup Time"; GPU sub-stage times from CUDA events; Total Time boundary same as the matching CPU algorithm
- Buffer ownership: A6 reuses one pinned in/out pair (safe because sequential). A7: device buffers belong to a slot, pinned host buffers belong to a worker (one frame at a time per worker), so no two in-flight frames share memory. A8: see below

## Step 4 decisions (2026-12-01; D1-D5 = recommendations, accepted by the user)
- Scope: step 4 = all stages on the GPU, in two parts: 4a CLAHE (GpuMode::Clahe, intermediate placement front + CLAHE on GPU, Sobel + sharpen on CPU) and 4b Sobel + sharpen (GpuMode::All, CPU tail = copy-out only)
- D1: keep the intermediate `clahe` mode (end-to-end md5 test of the hardest stage before more kernels are stacked on it; a real hybrid placement option for A10)
- D2: keep the class name GpuBlur5 during step 4 (misnomer; rename later in a pure-rename commit)
- D3: GPU trace event keeps the name `blur` in all modes (in clahe mode it includes resize, gray and CLAHE)
- D4: no CLAHE padding: Clahe mode requires width and height divisible by CLAHE_TILES (720p, 1080p, 4K, 480p qualify); throws otherwise
- D5: clahe_lut uses a fixed 256-thread block (shared-memory histogram); one-thread-per-pixel kernels use the run-time block shape
- Exactness method per stage: probe first (tail_probe), then kernel + stage check (CLAHE_CHECK), then end-to-end md5. Float stages use explicit _rn intrinsics; host tables are built with OpenCV's float expressions
- `all` mode (4b) plan: Sobel kernel (integer gx/gy, min(|g|,255), round-half-even blend) and sharpen kernel (integer, clamp), separate device buffers per stage (checkable), ALL_CHECK per stage boundary; the final frame aliases the pinned output buffer, so the `all` CPU tail must clone it (copy-out) before the buffer is reused (A7 worker buffer, A8 pair release)
- Executed 2026-12-07: 4b.1 = Sobel + sharpen kernels + ALL_CHECK together (planned as two sub-steps; merged because both are tiny exact integer kernels and ALL_CHECK checks each boundary separately), 4b.2 = wiring + copy-out
- Default GPU mode stays `blur`

## Pre-study re-run decisions (2026-12-07; user chose the shorter variant)
- Shorter grid: modes clahe/all, S 1-16, blocks 32x8 + one 16x16 control (not the 7-shape grid), 720p/1080p/4K, 5 repeats, real frames (content=video), one invocation per resolution with cool-down < 55 deg C and clock log
- Random content stays the GPU_SWEEP default (old sweeps reproducible); CLAHE modes on random content print a warning
- Exactness checked for every slot (different frame per slot), not only slot 0
- New CSV columns appended at the end (30 columns); summary script reads both layouts

## A8 run-time S decisions (2026-12-07)
- Interface: `A8 T R [S]`; S optional, default config::A8_GPU_STREAMS = 2 so plain `A8 T R` runs and earlier results keep their meaning; validated S >= 1 like T and R (no upper cap: a very large S fails at allocation with a CUDA error, exit 2; all mode at 720p needs ~13 MB VRAM per slot, calculated)
- No default in the pipeline.hpp declaration: main.cpp always passes S, so the default lives in config.hpp only
- Benchmark: 10 repeats (instead of 5) because the ~0.13-0.20 s runs showed spreads up to 14.5%; A7 4/4 and 8/8 all as same-session references; explicit S=2 specs so the old default has its own label

## A7 definition (implemented in 46a308d; user chose option B + C on 2026-11-16)
- Inputs: video, M CPU workers, S GPU stream slots (`A7 M S`, defaults 4 2; both >= 1), GPU mode (`--gpu=`, default blur). Output: same video as A0 (md5-identical), traces, per-frame GPU timings, GPU setup time, slot-wait stats
- Structure = A4: main thread decodes + clones into one shared bounded queue (20); M workers; FrameReorder encodes in order (inside push_and_write). Timer starts after worker launch, like A4
- Per frame (worker): stage GPU input into the worker's pinned input -> acquire slot (gpu_wait) -> H2D + kernels + D2H on the slot's stream, wait -> release -> process_tail_after_gpu reads worker's pinned output -> reorder
- Decision logic: none (fixed S, M); adaptive selection is A9
- Constraints: frames on GPU <= min(M, S); VRAM ~11 MB per slot (blur) / ~9 MB (blurgray) calculated; measured 14.8 / 11.5 MB (Finding 36); clahe adds ~0.9 MB output + 16 KB LUT + tables per slot (calculated); pinned host ~5.5 MB (blur) / ~3.7 MB (blurgray) / ~1.9 MB (front, clahe) per worker
- Overheads: GPU setup (separate), slot waits (traced), per-frame launch/sync; worker threads may spin while waiting on the stream (default CUDA scheduling; cudaDeviceScheduleBlockingSync is an optional experiment)
- Worker error -> message + exit code 2 (a lost frame would stall the reorder buffer)
- Option C: GPU_STREAM_BENCH (GPU-only stream scaling; auxiliary test, not an algorithm; Blur mode only; superseded for new measurements by GPU_SWEEP, kept for reproducibility)

## A8 definition (implemented in Stage 6; decisions D1-D4 = recommendations, user 2026-11-17; pinning default changed 2026-11-19; GPU mode added 2026-11-24; run-time S 2026-12-07)
- Purpose: CPU-GPU overlapped STAGE pipeline (spec 7.3/7.4). Distinct from A7 (A7 = frame-parallel workers that each run all stages and block on the GPU); in A8 CPU and GPU work on different frames at the same time and no tail worker waits for the GPU
- Inputs: video, T tail workers, R resize workers, S GPU streams (`A8 T R [S]`, defaults 6 1 2, all >= 1), GPU mode (`--gpu=`, default blur); S default = config::A8_GPU_STREAMS = 2 (Finding 18; run-time since 2026-12-07, Findings 45, 48); K = R + S + T + slack pinned pairs (slack = config::A8_POOL_SLACK = 4, env HPC_A8_SLACK). Output: same video as A0 (md5-identical), traces, per-frame GPU timings, GPU setup time, per-role stage summary
- Data flow: main (decode, fresh Mat per read, no clone) -> Q1 BoundedQueue<FrameTask>(20) -> R workers (acquire pinned pair, then pop Q1, resize_into pair.in, or stage-in copy when the GPU resizes) -> Q2(K) -> GPU thread (up to S frames in flight on GpuSlotPool slots, async enqueue; waits on the oldest; pushes to Q3 only after wait() returns, i.e. after D2H) -> Q3(K) -> T tail workers (process_tail_after_gpu on pair.out, release pair, push_and_write) -> FrameReorder (encode inside push_and_write, D2 = as A4/A7)
- Buffer ownership: one pinned in/out pair per frame from resize until the tail has finished (in 2.76 MB, or the decoded frame 0.995 MB when the GPU resizes; out 2.76 MB blur / 0.92 MB gray modes); queue push = ownership transfer; at most K frames hold pairs and Q2/Q3 have capacity K, so pushes there never block (enforced with try_push; failure = invariant violation, exit 2)
- Liveness: resize acquires the pair BEFORE popping Q1, so frames leave Q1 in decode order already owning a pair; overtaking bounded by (R-1)+(T-1) << reorder capacity 60. Tails release the pair before push_and_write, so a frame waiting in the reorder buffer holds no pinned memory
- Shutdown: main closes Q1 at EOF; last resize worker closes Q2 (atomic counter); GPU thread drains in-flight frames and closes Q3; join; reorder.finalize(decoded count); any thread exception -> message + std::_Exit(2)
- Timing: GPU setup (S slots, K pinned pairs allocated and touched, one warm-up per slot) before the timer, printed as GPU Setup Time; Total Time from after thread launch to writer released (same boundary as A4/A7)
- Placement: unpinned by default (like A4/A7; Finding 21). HPC_A8_PIN=1: main, GPU thread, resize, tail in cpu_assignment_order() (D3), capture/writer opened before pinning so FFmpeg threads keep default affinity
- Metrics: per-role busy ms/frame, utilisation = busy / (threads x Total Time), input wait (Q1/Q2/Q3 pop), output wait (Q1 push / pool / GPU done / reorder incl. encode); GPU CUDA-event medians (incl. CLAHE, Sobel, sharpen) and submit-to-done host time; mean frames in flight can be derived as sum(submit_to_done_ms in a8_gpu_timings.csv) / Total Time
- Overheads: one extra hop per queue; GPU thread spins while waiting (default CUDA sync); pinned memory K x 5.5 MB (blur, ~72 MB at 6/1) or K x 3.7 MB (blurgray) or K x 1.9 MB (front, clahe, all)

## A9 definition (proposed 2026-12-07, approved by the user 2026-12-08 with all recommendations D1-D4; user requirement: general, not tuned to this PC)
- Question: can the pipeline find a good GPU configuration by itself, at low cost and without an offline sweep, match the best fixed configuration, and use less memory when several are equally fast? No claim that A9 beats a well-chosen fixed S unless measured (Finding 51)
- Scope: tunes S = frames in flight of the A8 GPU thread only. Fixed: block shape 32x8 (Findings 35, 50); T, R and GPU mode are inputs (where work runs = A10, spec section 10); K = R + S_max + T + slack derived; batch size and queue capacity not implemented (not measured sensitive / A10)
- D2 pipeline: A8 only (A7 caps frames in flight at M, Finding 45c; A7 support optional). Implementation: A8's pipeline becomes a shared function with a run-time in-flight limit; A8 passes a fixed S, A9 passes a tuner object (a9_autotune.cpp); A8 behaviour and timing must stay unchanged
- D1 method: ONLINE tuning on the real frames: the GPU thread processes the first frames under candidate S values (no discarded work; measured under real pipeline conditions, Findings 47, 49), selects one and keeps it for the rest of the video. Changing S only changes the in-flight cap, so buffer ownership and md5 identity are unaffected (K sized for the largest candidate)
- Decision logic (spec A9 steps 1-11): (1-2) detect device (name, SMs, copy engines, concurrent kernels, free VRAM), frame sizes and bytes; create one slot and MEASURE its VRAM (Finding 36b). (4, 7) candidates = powers of two 1..S_cap (S_cap default 16, configurable); reject S with S x measured VRAM x 1.1 + 256 MB > free VRAM or with pinned pairs above a cap derived from physical RAM (configurable); create slots/pairs for the largest feasible S. (3, 5, 6) online rounds interleaved round -> S; each window = settle frames (ignored, in-flight count adjusts) + a measured part that ends when BOTH a minimum frame count and a minimum time are reached (works at any frame size/resolution); throughput = frames completed by the GPU thread per wall time (= pipeline rate with bounded queues). (8-9) Pareto scoring without invented weights (spec section 11): best median throughput; candidates whose min-max over rounds overlaps the best are tied; choose the SMALLEST tied S (least VRAM for equal throughput). (10) run the rest at the chosen S; D4: free the unused slots if GpuSlotPool allows it simply (check gpu_slot_pool.hpp), otherwise report the VRAM the chosen S needs. (11, optional extension) periodic reassessment of S/2, S, 2S with the same rule
- DECISION RULE REVISED (2026-12-10, user approved options 1 + 2 after the instability diagnostic): (1) explore rounds give the best-median S_b; A9 steps DOWN only on unanimous paired evidence: the next smaller candidate c is measured in back-to-back pairs with S_b (HPC_A9_PAIRS, default 3), and c is accepted only if EVERY paired ratio ms/frame(c)/ms/frame(S_b) <= 1 + tol (HPC_A9_TOL_PCT, default 5 = the project's 1.05 materiality threshold); repeated downward (always against S_b) until a pair test fails; (2) after the decision, every HPC_A9_RECHECK_MS (default 500 ms; 0 = off) the chosen S is compared with the next larger candidate in back-to-back pairs and A9 moves UP if the median paired ratio ms/frame(S)/ms/frame(2S) >= 1 + tol. Rationale: paired windows see the same decode/CPU state; errors are asymmetric (too small an S limits the GPU for the rest of the run, too large an S only costs VRAM that the feasibility check guarantees), so going down needs unanimous evidence, going up a majority. The min-max overlap test stays the REPORTING rule for benchmarks, no longer A9's decision rule. Consequence for D4/A9.3: keep slots for the chosen S and the next larger candidate (the recheck needs them)
- OCCUPANCY STEP-DOWN (A9.3b, user-approved 2026-12-10): during the explore windows at the largest candidate the limit does not restrict the GPU; the frames on the GPU at each completion (incl. the completing one) give its natural demand; if the smallest candidate >= the HPC_A9_OCC_PCT (95) percentile is below the best-median S_b, A9 chooses it without a speed comparison (Little's law: a limit above the demand cannot bind); otherwise the paired confirm decides. Interface: InFlightPolicy::on_frame_done(done, t, limit, in_flight)
- D3 candidates: approved as {2, 4, 8, 16}; amended 2026-12-08 for generality to powers of two from 1 to S_cap (S=1 is worst on this PC but may tie on GPUs with fewer copy engines; its cost is a few slow windows). Defaults (rounds 3, settle 8 frames, measured >= 24 frames and a minimum time) are configurable via HPC_A9_* environment variables; command `A9 T R [--gpu=...]`
- Portability rules (user requirement): no decision may depend on numbers measured on this PC (no default "S=8"); candidate limits from measured VRAM, free memory and physical RAM; windows defined by frames AND time; device capabilities logged; behaves correctly on a GPU without concurrent copy/compute (then simply picks the best measured S); CPU-only build: `A9` needs CUDA (as A6-A8). Generality claims require the second machine (RTX 2060 desktop); without it, results are stated as this-machine only
- Inputs: video (--input=), T, R, GPU mode, tuning settings. Outputs: same video as A0 (md5-identical), A8 traces/summary, traces/a9_tuning.csv (round, S, frames, ms/frame per window), stdout: device info, candidates + rejections, tie set, chosen S, tuning frames/time, estimated tuning overhead (window time minus the same frames at the chosen S's rate), measured VRAM per slot, peak vs final VRAM
- Constraints: never exceed VRAM/pinned caps; no feasible candidate -> S=1 with a warning, or a clear error if S=1 does not fit; video ends during tuning -> output still correct, report "tuning incomplete" and the best S so far; all decisions inside the GPU thread (no new locks/threads)
- Overheads (measured): detection/feasibility time, extra slot setup for the largest candidate and peak VRAM, frames at slower candidates (estimated overhead and end-to-end vs best fixed S), decision time, settle frames
- Evaluation (fixed before coding): baselines A8 same T/R with fixed S=2 (old default), the best fixed S on the machine under test (S=8 here) and S=4; interleaved, 10 repeats, clock log, non-overlapping rule. Workloads: 720p all on a long video (input looped ~10x, ~3,770 frames; main comparison); front/clahe (CPU/decode-bound: A9 should tie and pick a small S); the 377-frame video (short-video cost); the RTX 2060 desktop (needed for generality); 4K in the pipeline later (needs a working-resolution option). Predictions: P1 long 720p all: A9 = best fixed S within noise and 1.15-1.3x faster than S=2; P2 tuning overhead < 1% of total time; P3 chosen S = 4 or 8 here; P4 front/clahe: ties every fixed S, chooses S <= 4; P5 377 frames: not faster than fixed S=8, possibly slower. Note: 720p runs last seconds, far below the ~6 min before throttling (Finding 37), so reassessment is unlikely to show a benefit in these runs
- Essential: --input option + long test video + its A0 reference; shared A8/A9 pipeline with A8 parity (md5 + quick benchmark); tuner (detection, feasibility, online rounds, tie rule, logging, fallback); verify_cpu.sh A9 runs incl. zero slack; evaluation benchmark. Optional: freeing unused slots (D4, if not simple), reassessment, A7 support, 4K pipeline runs
- D4 detail (gpu_slot_pool.hpp read 2026-12-08): free list is a LIFO stack and slots are unique_ptr<GpuBlur5>, so after selection the GPU thread drains all in-flight frames once, then a new GpuSlotPool::shrink_to(n) (under the mutex: check slots n.. are free, drop them from the free list, destroy them) frees their VRAM; verified by gpu_mem_info before/after. Pinned pairs stay sized for the largest candidate (used concurrently by R/T workers; host RAM less scarce) and are reported
- Sub-steps: A9.0 --input option + long video + reference; A9.1 shared pipeline with run-time in-flight cap (A8 parity); A9.2 tuner + `A9` command + verify runs; A9.3 free unused slots (D4); A9.4 evaluation

## A9 pre-study definition (user decision 2026-11-29: option a; D1-D4 = recommendations, 2026-11-30)
- Question: before A9 is designed, how much does GPU throughput depend on GPU configuration, and does the best configuration change with the workload? Measurement tool, not an algorithm (no A-number)
- Varied: GPU mode (blur, blurgray, front; later clahe and all), working resolution (720p, 1080p, 4K), stream count S = frames in flight (1, 2, 4, 8, 16), block shape for all kernels of a mode (16x8, 16x16, 32x4, 32x8, 32x16, 64x4, 128x1). D1: Front decoded size = working x 0.6 (real video ratio). D2: full grid in one run (cheap: ~8 min) instead of separate S and block sub-experiments. D3: one block shape for all kernels of a mode (per-kernel shapes optional later). D4: 480p not included (supported by the command)
- Fixed: pinned host memory, one host thread, round-robin submission (= GPU_STREAM_BENCH and the A8 GPU thread), same kernels, fixed-seed synthetic frames (kernels are data-independent; CLAHE is not: use real frames or realistic content for the clahe/all re-run)
- Excluded (pipeline-level, not GPU-only): queue capacity, pinned pair count (A8 K/slack); optional and not done: frames in flight > S, blocking vs spin sync, pageable host memory
- Measured: wall time for N frames (primary: ms/frame, frames/s), CUDA-event medians (diagnostic at S>1), effective PCIe GB/s, VRAM per slot (calculated and measured), pinned bytes per slot, setup time, exactness per block shape
- Protocol: groups (mode, resolution) with slots created once; interleaved repeats rep -> S -> block; 10 warm-up frames before every measurement (keeps PCIe at Gen4); clock/temperature/PCIe monitor log (nvidia-smi 1 s) for every run; cool-down to < 55 deg C before each group when kernel-bound groups are measured (Finding 37)
- Reporting rule (fixed before measuring): sensitive = best beats default (S=2, 32x8) by >= 1.05x with non-overlapping ranges; only sensitive parameters enter A9's candidate space; a best configuration that differs between cells is the evidence for auto-tuning

## A9 pre-study decisions for A9 (provisional, 2026-12-01; confirm after the pre-study re-run on the clahe/all-GPU modes)
- Candidate space: S (frames in flight) in {1, 2, 4, 8, 16}, filtered by MEASURED VRAM per slot (+ margin) and a pinned-memory cap (Finding 36b; clahe/all per-slot VRAM measured in the re-run, Finding 50); in a pipeline also capped by how many frames it can supply (A7: M workers, Finding 45c). Block shape fixed at 32x8 (Finding 35; re-run: 16x16 4-6% slower for the CLAHE/Sobel/sharpen kernels, Finding 50)
- Baselines for A9's evaluation: the S=2 default AND the best fixed S (S=8 on this machine, Finding 51); report A9's gain against both, plus memory used and tuning time
- Workload (2026-12-07): all mode is the first workload where S matters end-to-end at 720p (Findings 45, 48); clahe/front stay CPU- or decode-bound in the pipelines
- Measure candidates under pipeline conditions (Finding 47: GPU clocks differ between GPU-only sweeps and pipelines; Finding 49a: best S depends on the pipeline configuration)
- Objective: maximum throughput; candidates within noise of the best -> smallest S (memory, Finding 36a). In A8 at 720p all mode the gains above S=4 are <= ~5% (Finding 49b), so tie handling decides the outcome
- Report tuning time (slot setup + candidate measurements) separately, like GPU setup (Finding 36c); record clocks/temperature (Finding 37)
- Integration: A7 (`A7 M S`) and A8 (`A8 T R [S]`, since 2026-12-07) both take S at run time, so A9 can drive either
- Optional extension: runtime reassessment of S when clocks drop (Finding 37c)

## GPU stage roadmap (plan, 2026-11-16; each step pending the previous step's measurements)
- Goal: GPU covers more than blur. Blur-only is the starting point, not the final design: blur is ~18% of compute and needs a 2.76 MB round trip; A10 needs real stage-placement choices; A9 needs GPU-heavy work to tune (Finding 19)
- Constraint: stage order resize -> blur -> gray -> CLAHE -> Sobel -> sharpen; GPU work must be contiguous. Splits: "front on GPU" (resize+blur+gray on GPU; 995,328 B up at 768x432 BGR, 921,600 B down gray), "front + CLAHE" (same bytes), "all on GPU", "GPU-CPU-GPU" (not planned)
- Step 1 (DONE, Stage 5): blur on GPU, A6 and A7 (and A8 in Stage 6)
- Step 2a (DONE, 2026-11-24): BGR->gray fused into the blur (R1b, GpuMode::BlurGray, `--gpu=blurgray`), exact (Finding 25), benchmarked (Findings 26-28)
- Step 2b (DONE, 2026-11-29): resize on the GPU -> "front on GPU" (GpuMode::Front, `--gpu=front`): GPU input = decoded 768x432 BGR (995,328 B), resize -> blur -> gray on the GPU, gray out (921,600 B); exact (Finding 29, found empirically with tools/resize_probe.cpp; the planned ±1 tolerance and --check were not needed); FRONT_CHECK checks resize and final output separately; 5 CUDA events; A8 R workers = stage-in copy (D3); benchmarked (Findings 30-32). The predicted removal of the A8 resize bottleneck (Finding 28) was confirmed
  - Optional later: decode directly into a Mat header over pinned memory (only if OpenCV reuses the buffer; check data pointer) to drop the stage-in copy; fuse resize into the horizontal blur pass. Low expected value while the CPU tail is the limit (Finding 33). The fused resize+blur would also shorten front's kernel time, which bounds front's GPU throughput at the best S (Finding 34). Dropping the stage-in copy gains value now that decode/stage-in approach the limit (Findings 40, 42, 48)
- A9 pre-study (DONE, 2026-12-01): GPU_SWEEP, Findings 34-37
- Step 3 (merged into step 4b): Sobel and sharpen on the GPU after CLAHE (no GPU-CPU-GPU split)
- Step 4a (DONE, 2026-12-03): CLAHE on the GPU (GpuMode::Clahe, `--gpu=clahe`), exact (Findings 38-39), benchmarked (Findings 40-42)
- Step 4b (DONE, 2026-12-07): Sobel + sharpen on the GPU (GpuMode::All, `--gpu=all`), exact (Finding 43), benchmarked (Findings 44-47). All six processing stages now run on the GPU; the CPU decodes, stages the input, copies the result out and encodes
- Every added stage gets its own per-stage correctness check and CUDA-event timing before the next step; new kernels must respect GpuBlur5's run-time block shape (or document why a kernel uses a fixed shape, e.g. clahe_lut's shared-memory histogram)
- Custom CUDA kernels, not OpenCV's cv::cuda module (believed absent from the Ubuntu apt OpenCV 4.6 build)
- Exactness method (learned in step 2a, reused in 2b and 4): verify OpenCV's integer/float formula empirically on this build with an exhaustive or large probe of candidate formulas before writing the kernel; do not rely on recollection of OpenCV source (Findings 25, 29, 38); for float stages also check the SASS for FFMA

## Design decisions
- Shared CPU stage chain: process_frame_cpu() = resize + blur + process_tail_cpu(); process_tail_cpu() = gray + process_tail_gray_cpu(); process_tail_gray_cpu() = CLAHE + process_tail_after_clahe_cpu(); process_tail_after_clahe_cpu() = Sobel + sharpen (cpu_pipeline.cpp). A0-A5 use process_frame_cpu; A6/A7/A8 use process_tail_after_gpu, which picks the tail suffix from the GPU mode
- GPU placement is a run-time mode, not a separate algorithm: GpuMode {Blur, BlurGray, Front, Clahe, All}, selected with `--gpu=`; each mode is a prefix of the stage chain; GPU input is prepared by stage_gpu_input (copy when gpu_mode_resizes, CPU resize otherwise); the default stays blur (reproducibility of earlier results) — whether to change it is open (decisions D1/D2 of step 2, recommendations accepted 2026-11-20): blur stays selectable for reproducibility and as an A10 placement option; a flag (not env var) so modes can be interleaved in one bench run
- Block shape is a run-time property of GpuBlur5 (set_block, default 32x8 = Stage 5 value); A6-A8 use the default; only checks and GPU_SWEEP change it; clahe_lut always uses 256-thread blocks
- Stream count is a run-time argument for A7 (`A7 M S`) and A8 (`A8 T R [S]`, default 2); A6 is single-stream by definition
- CLAHE parameters live in config.hpp (CLAHE_CLIP_LIMIT, CLAHE_TILES) and are used by both filters::apply_clahe and the GPU
- In blurgray, front and clahe modes the GPU trace stage keeps the name `blur` (it includes gray, and in front/clahe also resize, in clahe also CLAHE) and the CPU trace has no `gray` row (no `clahe` row in clahe mode); when the GPU resizes, the CPU `resize` event is replaced by `stage_in` (the copy)
- A8 summary label of the R stage: `resize` or `stagein` (front, clahe, all); in all mode the A8 tail role is the copy-out
- GPU timing CSVs: new columns are appended at the end (resize_ms in 2b, clahe_ms in 4a, sobel_ms and sharpen_ms in 4b) so older analysis keeps column positions
- Working resolution: config::TARGET_WIDTH/HEIGHT = 1280x720 (A0-A8)
- Filters: GaussianBlur 5x5 sigma 0; BGR2GRAY (cvtColor); CLAHE clip 2.0, 8x8 tiles (grayscale); Sobel 3x3 CV_16S, convertScaleAbs, addWeighted 0.5/0.5; sharpen filter2D 3x3 kernel [0 -1 0; -1 5 -1; 0 -1 0]; output grayscale mp4v
- Timing: steady_clock; Total Time = first read to writer released; setup and trace flush excluded; GPU algorithms print GPU Setup Time
- Process-wide malloc tuning in main.cpp (applies to all algorithms)
- Two measurement modes: full (default; correctness and demo) and --no-encode (compute-only benchmarking)
- Benchmark protocol: one discarded warm-up pass, >=5 interleaved repeats (10 for the ~0.13-0.20 s all-mode runs), report median + min/max, record machine state; compare only within one run (day-to-day drift ~5%). Compare parallel algorithms also at equal total thread counts (Stage 6). Compare GPU modes interleaved in the same run (step 2a). Since the pre-study: log GPU clocks/temperature/PCIe (nvidia-smi -lms 1000) during every GPU benchmark and check for throttling before interpreting (Finding 37); never interpret single short runs (pre-study smoke test). Write predictions and the reporting rule down before measuring
- Thread placement uses cpu_assignment_order(): one logical CPU per SMT core, then single-thread cores, then siblings (A5; A8 opt-in). A4/A7/A8 default unpinned. Placement must consider thread roles, not only topology (Finding 21)
- cv::setNumThreads(1): OpenCV internal parallelism disabled; FFmpeg decoder threads remain (documented)
- CPU parallelism is hand-written (std::thread, bounded queues, reorder buffer, pthread affinity); OpenMP not used (optional extension)
- Reorder buffer always admits the next-expected frame (no deadlock); completeness checked against decoded count
- CMake option HPC_ENABLE_CUDA (auto-detected); on other GPUs pass -DCMAKE_CUDA_ARCHITECTURES=<cc> (e.g. 75 expected for RTX 2060; confirm with CUDA_INFO)
- GPU host buffers are pinned; GPU timing from CUDA events, plus host wall clock for what the calling thread pays
- No extra host copies on the GPU path: resize writes into pinned input, the tail reads pinned output; exception: all mode copies the final frame out of the pinned buffer (0.056 ms, Finding 43)
- Script output parsing uses anchored patterns (^Total Time: etc.); any new output line containing these words must not start with them (A8 summary lines start with spaces or "A8 "; GPU lines start with "GPU ")
- New algorithms get their own source file (a8_pipeline.cpp; planned a9_*.cpp, a10_*.cpp, a11_*.cpp); pipeline.cpp keeps A0-A7. Measurement tools also get their own file (gpu_sweep.cpp)
- Analysis scripts use the Python standard library only (pandas not installed)
- Work order (user decisions 2026-11-17 / 2026-11-29 / 2026-12-07): Stage 6 (A8) -> GPU roadmap step 2 -> A9 pre-study -> step 4 (all on GPU, done 2026-12-07) -> A8 run-time S (done 2026-12-07) -> pre-study re-run on clahe/all (shorter variant, done 2026-12-07) -> define A9 -> implement + evaluate A9 (done 2026-12-10) -> A10

## Known issues / open items
- Finding 42: cold-cache/write-combined hypothesis rejected by the A6 diagnostic; memory-bandwidth contention not directly measured (perf uncore counters)
- Findings 41/46 mechanism untested (why clahe/all lower full-mode time of the encode-bound parallel algorithms): compare encode trace means front vs clahe vs all
- A8 run-time S not tested in full mode (expected no change: encode-bound); optional check A8 4/1 all S=2 vs S=4
- A9: generality claim untested (needs the RTX 2060 desktop, W5); tuning cost ~1,000-1,500 frames (5% at 3,770 frames, Finding 52); GPU-bound runs keep 16 slots (chosen + next larger) and pinned pairs stay sized for S_max (Finding 53); in noisy non-GPU-bound regimes the majority recheck occasionally moves up one level; the printed "estimated tuning overhead" is unreliable under decode drift (end-to-end comparison is the valid measure); A9 not tested with A7; tuning at 4K inside the pipeline untested (working resolution not a CLI option)
- Decode-speed variation within and between runs (up to 2.1x, steps within runs; partly thread migration, rest untested) is the dominant noise source for all decode-bound GPU pipelines; HPC_A8_PIN=1 reduces it
- A8 S benchmark: A8 4/1 S=2 bimodal (8 runs 0.158-0.168 s, 2 runs 0.144-0.145 s, spread 14.4%); A8 4/1 medians slightly above 1/1 at S=2 and S=4 (overlapping ranges, not reportable); cause untested (hypothesis: 3 extra mostly idle tail threads add wake-up/scheduling jitter)
- GPU saturation at S=8 in A8 (Finding 48) inferred from submit-to-done vs per-operation event times; not confirmed with a timeline (Nsight Systems)
- VRAM per slot and GPU setup time as functions of S in all mode not measured (needed for A9's candidate filter and tuning-cost report)
- Why S=2 hides so little copy time in clahe/all (Finding 50) untested; Nsight Systems timeline of GPU_SWEEP clahe/all at S=2 vs S=4
- Re-run 1080p groups noisy (clahe S=8 0.4912-0.6825 ms, all 720p S=4 19% range); 4K partly throttled (median 1,807 MHz); not repeated
- Largest compute-only spreads so far for the ~0.13-0.16 s all-mode runs (up to 14.5%, A8 1/1 S=2 in step 4b and A8 4/1 S=2 here): 10 repeats used for the A8 S benchmark; longer videos would help
- GPU clock pattern varies between sessions: mostly 1740 MHz inside the pipelines in steps 4a/4b, mostly ~1,940 MHz in the A8 S benchmark (Finding 47 note); cause untested
- CLAHE: no padding (D4); non-divisible working sizes throw in Clahe mode. The CPU path pads (OpenCV); add GPU padding only if a non-divisible resolution is needed
- clahe_lut per-kernel time not separated from clahe_interp (one CUDA event pair for both); use Nsight Systems if the CLAHE kernels ever matter
- GpuBlur5 is a misnomer (runs the whole chain in all mode); rename later in a pure-rename commit (D2)
- A8 GPU thread waits on its oldest frame; a frame arriving in Q2 while a slot is free is submitted only after that wait returns (delay up to one GPU frame time). Optional fix: non-blocking GpuBlur5::ready() via cudaEventQuery; only if summaries show Q2 pop wait together with serial GPU work. A8 S benchmark: Q2 pop wait 0.036-0.038 ms/frame at every S, and frames in flight reach 85-92% of S, so not a visible limit at S = 1-8
- A8 stage summary is per role, not per thread: P-core vs E-core tail workers are not distinguishable (optional: per-thread rows or a CPU column via sched_getcpu)
- A8 GPU thread spins during "GPU done wait" (default CUDA sync); visible in user CPU time, not in the summary's busy column
- A8 R/T/slack not swept systematically (optional; may belong to A10). Findings 28 and 40 show the best R/T depends on GPU placement (with clahe 4/1 = 6/1 > 9/1)
- Tail cost drop larger than the removed cvtColor (Finding 28) unexplained (hypothesis: contention)
- Why the A8-over-A7 advantage at 12 threads (Finding 22) disappears with blurgray/front (Finding 32): hypothesis untested (A7 per-worker GPU wait could be measured from a7_gpu_timings / gpu_wait traces in each mode)
- Tail cost grows with the number of tail workers (Finding 32); the simple pipeline model mis-ranks near-equal splits; per-thread/per-core breakdown not available (A8 summary is per role)
- Default GPU mode still `blur`; changing it to `front`, `clahe` or `all` would change what plain `A6`/`A7`/`A8` runs measure (decide explicitly)
- GPU_STREAM_BENCH and PCIE_BENCH cover Blur mode only (GPU_SWEEP covers all five modes since P.4a)
- GPU thermal throttling (Finding 37): long GPU runs drift in clock; front 4K pre-study numbers measured at a 1,680 MHz busy median (partly throttled, kept). No clock locking used (nvidia-smi -lgc needs root and may not be supported on this laptop GPU; not tried)
- GPU_SWEEP limitations: default content is synthetic uniform noise (use content=video for CLAHE modes); video content at 1080p/4K is upscaled 768x432 video (realistic histograms, not real high-resolution detail); each slot reuses one fixed pinned input/output pair, so host-side cache effects may differ from the pipelines (fresh frames); groups are not interleaved with each other (modes/resolutions compared across time)
- Front at S=1-2 is noisy in GPU_SWEEP (ranges up to ±15-30%, e.g. front 1080p S=2 32x8 0.4501-0.6377 ms); cause untested (short per-frame times make host-side issue jitter visible: hypothesis)
- Mechanisms in Finding 34 (copy-engine / kernel-bound regimes) and Finding 16 (partial bidirectional overlap) untested; Nsight Systems (installed) would show the copy/kernel timeline
- Role-aware placement (tails/encoding on P-cores, light threads on E-cores) and a dedicated writer thread on a P-core (D2 variant) untested: candidates for A10 (Finding 21)
- Full-mode A8 gain mechanism (Finding 24) untested
- All CPU stages slow 22-52% with 4 workers (Finding 17) and further with more threads (Findings 23, 42); cause untested (perf: cache misses, memory bandwidth; per-core clock under load)
- Unexplained remainder of A7 vs A4 gain (Finding 17); A7 GPU blur worker-view cost 0.98 vs 0.74 ms (Finding 20)
- A7 M=8 S=1: 1 ms mean slot wait per frame costs only ~2%; cause open
- GPU stream overlap plateau (Finding 16) cause untested; Nsight Systems installed (/usr/bin/nsys) but not yet used
- Spin vs blocking CUDA sync in worker/GPU threads untested (optional experiment)
- A6 full-mode saving per frame (0.40 ms) larger than compute-only (0.22 ms); cause untested
- CLAHE slower in A6 than A0 (Finding 12); cause hypothesis untested
- CUDA_INFO "max" GPU clock (1740 MHz) is below the observed 1965 MHz under load; use nvidia-smi for actual clocks
- A0 hard-codes 1280x720 instead of config::TARGET_WIDTH/HEIGHT (same values)
- H2D for 2.76 MB: ~0.31-0.85 ms inside pipelines vs 0.262 ms (event) in PCIE_BENCH; cause untested
- 0.92 MB pinned D2H (12.25 GB/s) faster than 64 MiB pinned D2H (9.70 GB/s); hypothesis: small D2H stays in CPU LLC; untested. Related: in GPU_SWEEP 4K S=1 blur, H2D of 24.9 MB took 2.23 ms (~11.2 GB/s), above PCIE_BENCH's 64 MiB pinned H2D (9.67 GB/s); cause untested
- verify_cpu.sh: all runs of one algorithm write the same output_<algo>.mp4, and check() reads it right after each run; correct because runs are sequential, would break if runs were parallelised
- video_timestamp not exported to traces
- Encode trace label in FrameReorder is "CPU_MAIN" although executed by worker threads (hides which thread/core encoded; relevant to Findings 21, 41)
- Tracing overhead not measured (--no-trace flag planned)
- NTFS vs ext4 effect on I/O not tested; scripts not executable on the NTFS mount (run with bash)
- Git housekeeping (2026-11-20): .gitignore shows as modified (still modified on 2026-11-29), untracked a8_inputs.txt / a8_inputs2.txt, results/cpu_bench_noenc_20261119_021031.csv untracked although listed as committed in 9bf0be7 -> check and commit/clean (`git status --short` was clean on 2026-12-07, so these may be resolved; verify). A8 S result files (results/*20261207_020249*, bench_a8s_*) to be committed
- GPU timing CSVs have no mode or S column (mode and S only in stdout)
- Input/output paths hardcoded; working resolution not a CLI option (needed for large-video tests)
- Trace keeps all events in RAM (~2M events at 100k frames; likely fits in 16 GB but adds overhead)
- A0 and A1 Frames Emitted = loop count (sanity warning vs container metadata added)
- Topology helper ignores L3/CCX groups (relevant on multi-CCD AMD Ryzen)
- "CLAHE" stage time still includes createCLAHE per frame (cvtColor and clone removed from it in step 2a)
- Worker-count argument not validated for A3/A4/A5: 0 crashes A3/A5 (modulo by zero) and hangs A4. Non-numeric arguments crash every algorithm that takes numbers (stoi throws outside the try blocks), incl. A7/A8. Optional fix
- Fixed in 9a49958: bench_cpu.sh/verify_cpu.sh matched "Total Time" inside the "GPU Setup Time ... (excluded from Total Time)" line
- Fixed in Stage 6: A7 argument check did not return; old A8 issues resolved by deletion
- Fixed in step 2a: "CLAHE stage includes cvtColor" (now a separate `gray` event)
- Fixed 2026-12-01: verify_cpu.sh check counts in this file (31 after step 2b, 23 after step 2a; previously stated as 32 / 24)
- Fixed in 4a.2 (54af6c2): unknown command aborted with std::out_of_range for names shorter than 6 characters
- Fixed 799c1d6: `--gpu=` error message listed only blur/blurgray
- Fixed 2026-12-07: GPU_SWEEP could not run clahe/all (P.4a); A8 stream count was a compile-time constant (now `A8 T R [S]`); bench_cpu.sh label used only the first two numbers (would have merged A8 rows with different S); duplicate dead `--gpu=` branch in main.cpp removed

## Other machines (planned / optional)
- Available: RTX 2060 desktop; AMD Ryzen PCs; one PC without NVIDIA GPU (CPU-only build, A0-A5)
- Per machine: same input (check sha256), record lscpu/versions/power settings, run TOPO and compare with lscpu -e=CPU,CORE, make that machine's own A0 reference, verify_cpu.sh, bench both modes; keep result files tagged by machine. GPU machines: also CUDA_INFO, BLUR_CHECK, GRAY_CHECK, FRONT_CHECK, CLAHE_CHECK, ALL_CHECK (+ gray_probe / resize_probe / tail_probe if one fails or the OpenCV version differs), PCIE_BENCH with nvidia-smi link monitor, GPU_STREAM_BENCH, GPU_SWEEP with clock monitor (a desktop GPU may not throttle: compare with Finding 37), A8 S sweep in all mode (best S per machine, Findings 48-49)
- Compare patterns (encode ceiling, SMT effect, scheduler ties, GPU transfer share, stream overlap, stage-pipeline vs frame-parallel, effect of pinning on hybrid vs non-hybrid CPUs, effect of GPU placement on the A8 bottleneck, best S per GPU mode and per pipeline) more than raw times; software versions must be recorded

## Future evaluation goal (user decision 2026-11-15: max 100,000 frames)
- End-of-project tests on several videos at 100, 1,000, 10,000 and 100,000 frames, multiple resolutions (e.g. 640x480, 1280x720, 1920x1080, 3840x2160 where feasible). 1,000,000 frames dropped (disk/time cost)
- Test inputs: generate with ffmpeg (scale for resolution, -stream_loop for length; verify real frame count with ffprobe -count_frames); include at least one different real video, not only the looped input
- Estimated cost at 720p (extrapolated from 377-frame runs; thermals will change it, Finding 37): output ~11.6 GB per 100k-frame full-mode run; A0 full ~19 min, 4 workers full ~10 min, A0 compute-only ~10 min, 4 workers compute-only ~3 min per 100k-frame run. Full CPU matrix (7 configs x 2 modes x 5 repeats) at 100k ~12-13 h per resolution
- Plan: full matrix (all algorithms, 5 repeats) for 100-10,000 frames; reduced set at 100,000 (best algorithm per family, 3 repeats, mostly compute-only, outputs on ext4)
- Needs before Stage 11: input-path and working-resolution CLI args, --no-trace (or periodic trace flush), per-video A0 references and frame counts in scripts, GPU VRAM check for large resolutions (~25 MB per 4K BGR frame; measured per-slot figures in the pre-study tables), GPU clock/temperature logging during every long run (Finding 37). Longer videos also amortize GPU setup and A9 tuning cost (Findings 14, 36); higher resolutions increase GPU work (Finding 19). CLAHE needs working sizes divisible by 8 on the GPU (D4)

## Next steps
1. Housekeeping: commit this PROGRESS (docs/PROGRESS.md) and the A9.4 result files (results/cpu_bench_noenc_20261210_12*.csv, results/bench_a9_W*) if not yet committed (final verify done: 55/55 + cycle test)
2. NEXT: A10 (Adaptive CPU-GPU Workload Scheduling): definition first (inputs, outputs, policies CPU-only / GPU-only / hybrid placements = GPU modes, T/R split, decision logic, overheads, evaluation), using the A0-A9 measurements (Findings 28, 32, 40, 44-53); A10 may call A9 for the GPU configuration (spec section 10)
3. Optional for A9: W5 on the RTX 2060 desktop (generality; same commands, its own A0 reference and CMAKE_CUDA_ARCHITECTURES); refinements from Finding 53 (release the next larger slot after stable rechecks, pinned-pair sizing, early elimination); A9 at 1080p/4K inside the pipeline once a working-resolution option exists
4. Optional A8 experiments (may move into A10): role-aware placement, dedicated writer thread on a P-core, GpuBlur5::ready() polling, per-thread summary rows, R/T/slack sweep per GPU mode (Findings 28, 32, 40); dropping the stage-in copy (decode into pinned memory) and faster decode, now a co-limit with the GPU (Findings 48, 50); encode-side options for full mode (Finding 46); A8 S in full mode (expected no change)
5. Optional checks anytime: Nsight Systems timeline of A8 1/1 all at S=4 vs S=8, A7 4/4 all, and GPU_SWEEP clahe/all at S=2 vs S=4 (Findings 45, 48, 50) and of GPU_SWEEP at the regime boundaries (Finding 34); Nsight Compute on blur5_v (Finding 10) and on 16x16 vs 32x8 (Findings 35, 50); perf counters for the multi-worker slowdown (Findings 17, 23, 28, 32, 42)