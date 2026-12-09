#include <iostream>
#include <string>
#include <stdexcept>
#include "pipeline.hpp"
#include <opencv2/core.hpp>
#include <malloc.h>
#include <cstdlib>
#include <vector>

#include "gpu_pipeline.hpp"
#include "cpu_topology.hpp"
#include "config.hpp"
#ifdef HPC_HAS_CUDA
#include "gpu_blur.hpp"
#include "gpu_selftest.hpp"
#include "gpu_sweep.hpp"
#endif

using namespace std;

// Process-wide allocator configuration, applied identically to every algorithm.
// Stops glibc from returning large frame buffers to the OS on every free, which
// otherwise causes repeated page faults (kernel time) in the per-frame loop.
// Set HPC_NO_MALLOC_TUNE=1 to measure the default allocator instead.
static void configure_allocator() {
    if (std::getenv("HPC_NO_MALLOC_TUNE")) return;
    mallopt(M_MMAP_THRESHOLD, 32 * 1024 * 1024);
    mallopt(M_TRIM_THRESHOLD, 1024 * 1024 * 1024);
    mallopt(M_TOP_PAD,        64 * 1024 * 1024);
}

int main(int argc, char** argv) {

    configure_allocator();

    string input_path = "../videos/input.mp4";   // default input; --input=<path> overrides

    // Flags may appear anywhere; everything else stays positional (argv[1] = algorithm).
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-encode") config::no_encode = true;
        else if (a.rfind("--gpu=", 0) == 0) {
            if (!parse_gpu_mode(a.substr(6), config::gpu_mode)) {
                cerr << "Error: unknown GPU mode '" << a.substr(6) << "' (use one of: "
                     << gpu_mode_choices() << ")\n";
                return -1;
            }
        }
        else if (a.rfind("--input=", 0) == 0) {
            input_path = a.substr(8);
            if (input_path.empty()) {
                cerr << "Error: --input= needs a path (e.g. --input=../videos/input.mp4)\n";
                return -1;
            }
        }
        else argv[out++] = argv[i];
    }
    argc = out;

    // Enforce strict manual multithreading for accurate benchmarking
    cv::setNumThreads(1);

    // Default to A0 if the user doesn't type an algorithm name
    string algo = "A0";
    if (argc > 1) {
        algo = argv[1];
    }

    string output_path = "../output/output_" + algo + ".mp4"; // Saves as output_A0.mp4, output_A1.mp4, etc.

    if (config::no_encode) {
        output_path = "../output/noencode_" + algo + ".mp4";   // never clobber real outputs
        cout << "MODE: compute-only (encode skipped, output not written)\n";
    }
    if (input_path != "../videos/input.mp4") cout << "INPUT: " << input_path << "\n";

    if (algo == "CUDA_INFO") {
#ifdef HPC_HAS_CUDA
        std::cout << "Querying GPU Hardware...\n";
        print_cuda_device_info();
#else
        std::cout << "Built without CUDA: no GPU information available.\n";
#endif
        return 0;
    }
    else if (algo == "A0") {
        cout << "Executing Algorithm A0: Sequential Baseline...\n";
        run_sequential_pipeline(input_path, output_path);
    }
    else if (algo == "A1") {
        cout << "Executing Algorithm A1: Single Core Pipeline Baseline...\n";
        run_a1_single_core_pipeline(input_path, output_path);
    }
    else if (algo == "A2") {
        int num_workers = (argc > 2) ? stoi(argv[2]) : 2;
        run_a2_smt_pipeline(input_path, output_path, num_workers);
    }
    else if (algo == "A3") {
        int num_workers = (argc > 2) ? stoi(argv[2]) : 4;
        run_a3_static_multicore_pipeline(input_path, output_path, num_workers);
    }
    else if (algo == "A4") {
        int num_workers = (argc > 2) ? stoi(argv[2]) : 4;
        run_a4_dynamic_multicore_pipeline(input_path, output_path, num_workers);
    }
    else if (algo == "A5") {
        int num_workers = (argc > 2) ? stoi(argv[2]) : 4;
        run_a5_pinned_multicore_pipeline(input_path, output_path, num_workers);
    }

#ifdef HPC_HAS_CUDA
    else if (algo == "A6") {
        try { run_a6_gpu_pipeline(input_path, output_path); }
        catch (const std::exception& e) { cerr << "A6 failed: " << e.what() << "\n"; return 2; }
    }
    else if (algo == "A7") {
        int workers = (argc > 2) ? stoi(argv[2]) : 4;
        int slots = (argc > 3) ? stoi(argv[3]) : 2;
        if (workers < 1 || slots < 1){
            cerr << "Error: A7 needs workers >= 1 and slots >= 1 (usage: A7 <workers> <slots>)\n"; 
            return -1;          
        }
        try { 
            run_a7_multistream_pipeline(input_path, output_path, workers, slots); 
        }catch (const std::exception& e) { 
            cerr << "A7 failed: " << e.what() << "\n"; return 2; 
        }
    }
    else if (algo == "GPU_STREAM_BENCH") {
        int frames      = (argc > 2) ? stoi(argv[2]) : 200;
        int max_streams = (argc > 3) ? stoi(argv[3]) : 8;
        try { run_gpu_stream_bench(frames, max_streams); }
        catch (const std::exception& e) { cerr << e.what() << "\n"; return 2; }
        return 0;
    }
    else if (algo == "GPU_SWEEP") {
        const std::vector<std::string> args(argv + 2, argv + argc);
        try { return run_gpu_sweep(args); }
        catch (const std::exception& e) { cerr << "GPU_SWEEP failed: " << e.what() << "\n"; return 2; }
    }
    else if (algo == "A8") {
        int tail    = (argc > 2) ? stoi(argv[2]) : 6;
        int resize  = (argc > 3) ? stoi(argv[3]) : 1;
        int streams = (argc > 4) ? stoi(argv[4]) : config::A8_GPU_STREAMS;
        if (tail < 1 || resize < 1 || streams < 1) {
            cerr << "Error: A8 needs tail >= 1, resize >= 1 and streams >= 1"
                    " (usage: A8 <tail_workers> <resize_workers> [streams])\n";
            return -1;
        }
        try { run_a8_stage_pipeline(input_path, output_path, tail, resize, streams); }
        catch (const std::exception& e) { cerr << "A8 failed: " << e.what() << "\n"; return 2; }
    }
    else if (algo == "A9") {
        int tail   = (argc > 2) ? stoi(argv[2]) : 6;
        int resize = (argc > 3) ? stoi(argv[3]) : 1;
        if (tail < 1 || resize < 1) {
            cerr << "Error: A9 needs tail >= 1 and resize >= 1 (usage: A9 <tail_workers> <resize_workers>)\n";
            return -1;
        }
        try { run_a9_autotune_pipeline(input_path, output_path, tail, resize); }
        catch (const std::exception& e) { cerr << "A9 failed: " << e.what() << "\n"; return 2; }
    }
    else if (algo == "PCIE_BENCH") {
        try { run_pcie_bench(); }
        catch (const std::exception& e) { cerr << e.what() << "\n"; return 2; }
        return 0;
    }
    else if (algo == "BLUR_CHECK" || algo == "GRAY_CHECK" || algo == "FRONT_CHECK" ||
             algo == "CLAHE_CHECK" || algo == "ALL_CHECK") {
        int tolerance = (argc > 2) ? stoi(argv[2]) : 0;
        BlockShape block;                                   // default 32x8
        if (argc > 3 && !parse_block_shape(argv[3], block)) {
            cerr << "Error: block shape must be <x>x<y> with x*y <= 1024 (e.g. 32x8)\n";
            return -1;
        }
        if (algo == "BLUR_CHECK") return run_gpu_blur_check(input_path, tolerance, block);
        if (algo == "GRAY_CHECK") return run_gpu_gray_check(input_path, tolerance, block);
        if (algo == "CLAHE_CHECK") return run_gpu_clahe_check(input_path, tolerance, block);
        if (algo == "ALL_CHECK") return run_gpu_all_check(input_path, tolerance, block);
        return run_gpu_front_check(input_path, tolerance, block);
    }
#else
    else if (algo == "A6" || algo == "A7" || algo == "A8" || algo == "A9" ||
             algo == "PCIE_BENCH" || algo == "BLUR_CHECK" || algo == "GRAY_CHECK" || algo == "GPU_STREAM_BENCH" || algo == "FRONT_CHECK" || algo == "GPU_SWEEP" ||
             algo == "CLAHE_CHECK" || algo == "ALL_CHECK") {
        cerr << "Error: " << algo << " needs CUDA, but this build has no CUDA support.\n";
        return -1;
    }
#endif

    else if (algo == "TOPO") {
        print_cpu_topology();
        return 0;
    }
    else {
        cerr << "Error: unknown algorithm or command '" << algo << "'\n";
        cerr << "Usage: ./video_pipeline [A0..A6 | A7 [M S] | A8 [T R [S]] | A9 [T R]] [--gpu=blur|blurgray|front|clahe|all]"
                " | CUDA_INFO | TOPO | PCIE_BENCH |"
                " BLUR_CHECK|GRAY_CHECK|FRONT_CHECK|CLAHE_CHECK|ALL_CHECK [tol] [<x>x<y>] | GPU_STREAM_BENCH | GPU_SWEEP ..."
                " [--no-encode] [--input=<path>]\n";
        return -1;
    }

    return 0;
}