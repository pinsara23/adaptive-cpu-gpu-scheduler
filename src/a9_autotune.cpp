// A9: GPU Resource Auto-Tuning (spec section A9 / Stage 7).
//
// Chooses the number of GPU frames in flight S for the A8 stage pipeline by itself, ONLINE on
// the real frames of the run (decision D1). Decision rule (revised 2026-12-10, user-approved):
//   explore: candidates in interleaved rounds (snake order) -> S_b = best median ms/frame;
//   occupancy step-down (A9.3b): during the explore windows at the LARGEST candidate the limit
//     does not restrict the GPU, so the frames on the GPU at each completion show its natural
//     demand; if the smallest candidate >= its occ_pct percentile is below S_b, the limit is not
//     the bottleneck and A9 steps down to that candidate without a speed comparison;
//   confirm (going DOWN on speed needs unanimous evidence): the next smaller candidate c is
//     measured in back-to-back pairs with S_b; c is accepted only if EVERY paired ratio
//     ms/frame(c) / ms/frame(S_b) <= 1 + tol; repeated downward (always against S_b);
//   recheck (going UP needs a majority): every recheck_ms the chosen S is paired with the next
//     larger candidate; move up if the MEDIAN ratio ms/frame(S) / ms/frame(2S) >= 1 + tol.
// Paired windows see the same decode/CPU state (common-mode noise cancels in the ratio). The
// asymmetry follows the costs: too small an S limits the GPU for the rest of the run, too large
// an S only uses VRAM that the feasibility check has already guaranteed.
// After the decision (D4, A9.3) the slots that will not be used again are freed: A9 keeps the
// chosen S and, when rechecks are on, the next larger candidate.
//
// General by design (user requirement): no value measured on the development PC is built in.
// Candidates = powers of two up to HPC_A9_SMAX, kept only if they fit the MEASURED VRAM per
// slot, the free VRAM and a pinned-memory cap derived from physical RAM; windows end after a
// minimum number of frames AND a minimum time. Not tuned: block shape (32x8), T, R, GPU mode.
//
// Env (optional): HPC_A9_SMAX (16), HPC_A9_ROUNDS (3), HPC_A9_SETTLE (8), HPC_A9_MIN_FRAMES (24),
//   HPC_A9_MIN_MS (20), HPC_A9_PAIRS (3), HPC_A9_TOL_PCT (5), HPC_A9_RECHECK_MS (500, 0 = off),
//   HPC_A9_OCC_PCT (95, 0 = off), HPC_A9_SHRINK (1, 0 = keep all slots), HPC_A9_VRAM_MARGIN_MB
//   (256), HPC_A9_PINNED_MB (10% of physical RAM); HPC_A8_SLACK and HPC_A8_PIN apply as in A8.
//   CUDA builds only.

#include "pipeline.hpp"
#include "stage_pipeline.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

#include "config.hpp"
#include "gpu_blur.hpp"
#include "gpu_device.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

long env_long(const char* name, long fallback, long min_value) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (*end != '\0' || x < min_value)
        throw std::invalid_argument(std::string(name) + " must be an integer >= " +
                                    std::to_string(min_value));
    return x;
}

struct Stat { int n = 0; double med = 0.0, lo = 0.0, hi = 0.0; };

Stat stat_of(std::vector<double> v) {   // upper median, min, max (as in all project summaries)
    Stat s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.n = static_cast<int>(v.size());
    s.med = v[v.size() / 2];
    s.lo = v.front();
    s.hi = v.back();
    return s;
}

// Online tuner. Called only by the pipeline's GPU thread (no locking needed).
class A9Tuner : public InFlightPolicy {
public:
    struct Params {
        std::vector<int> cands;   // ascending, all feasible
        int rounds = 3;
        int settle = 8;           // minimum ignored completions after a change
        int min_frames = 24;      // measured part ends after >= min_frames ...
        double min_ms = 20.0;     // ... AND >= min_ms
        int pairs = 3;            // back-to-back pairs per confirm / recheck
        double tol = 0.05;        // materiality threshold (ratio 1 + tol)
        double recheck_ms = 500.0;
        int occ_pct = 95;         // occupancy percentile for the step-down (0 = off)
        bool shrink = true;       // D4: free unused slots after the decision
        std::string csv_path;
    };

    explicit A9Tuner(Params p) : p_(std::move(p)) {
        pool_ = p_.cands.back();
        const size_t n = p_.cands.size();
        if (n == 1) { single_ = true; chosen_ = p_.cands[0]; phase_ = Phase::Run; return; }
        for (int r = 0; r < p_.rounds; ++r)            // snake order: up, down, up, ...
            for (size_t i = 0; i < n; ++i)
                plan_.push_back(Window{"explore", r + 1, p_.cands[(r % 2 == 0) ? i : n - 1 - i]});
    }

    int initial_limit() const { return single_ ? chosen_ : plan_.front().S; }

    int on_frame_done(long done, Clock::time_point t, int limit, int in_flight) override {
        if (single_) return chosen_;
        if (first_done_ < 0) { first_done_ = done; first_t_ = t; }

        if (phase_ == Phase::Run) {                     // decided: periodic upward recheck
            if (p_.recheck_ms <= 0.0 || next_up() < 0 || t < next_check_t_) return chosen_;
            return start_check(limit);
        }
        if (!in_window_) { begin_window(p_.settle); return cur_.S; }

        if (!measuring_) {   // settle: completions of frames submitted under the previous limit
            if (++settled_ >= settle_target_) { measuring_ = true; w_start_ = t; cur_.settle = settled_; }
            return cur_.S;
        }
        ++cur_.frames;       // measure
        if (phase_ == Phase::Explore && cur_.S == p_.cands.back()) occ_.push_back(in_flight);
        const double el = ms_between(w_start_, t);
        if (cur_.frames < p_.min_frames || el < p_.min_ms) return cur_.S;

        cur_.ms = el;        // window complete
        log_.push_back(cur_);
        in_window_ = false;
        const int prev = cur_.S;
        if (!plan_.empty()) { begin_window(std::max(p_.settle, prev)); return cur_.S; }

        const auto d0 = Clock::now();
        const int next = end_of_plan(done, t, prev);
        decision_us_ += ms_between(d0, Clock::now()) * 1000.0;
        return next;
    }

    // D4: once, right after the decision: keep the chosen S and (rechecks on) the next larger one.
    int slots_to_keep() override {
        if (!decided_ || shrink_sent_ || !p_.shrink) return 0;
        shrink_sent_ = true;
        const int up = p_.recheck_ms > 0.0 ? next_up() : -1;
        const int keep = up > 0 ? up : chosen_;
        pool_ = keep;   // rechecks never go above the kept slots
        return keep < p_.cands.back() ? keep : 0;
    }

    void report() override {
        if (single_) {
            std::printf("A9 tuning: one feasible candidate, S=%d used without tuning\n", chosen_);
            return;
        }
        std::printf("A9 tuning settings: rounds %d, pairs %d, tol %.1f%%, settle >= %d frames, window >= %d "
                    "frames and >= %.1f ms, recheck every %.0f ms, occupancy p%d, free unused slots %s\n",
                    p_.rounds, p_.pairs, p_.tol * 100.0, p_.settle, p_.min_frames, p_.min_ms, p_.recheck_ms,
                    p_.occ_pct, p_.shrink ? "yes" : "no");
        explore_stats();
        if (!decided_) {
            if (phase_ == Phase::Explore)
                std::printf("A9 tuning INCOMPLETE: the video ended during exploration (%zu explore windows done); "
                            "best median so far S=%d (not applied)\n", log_.size(),
                            best_ >= 0 ? p_.cands[static_cast<size_t>(best_)] : 0);
            else
                std::printf("A9 tuning INCOMPLETE: the video ended while confirming S=%d against S=%d; "
                            "choice so far S=%d\n", test_, ref_, chosen_);
        }
        for (size_t c = 0; c < p_.cands.size(); ++c) {
            const Stat& s = stats_[c];
            if (s.n == 0) { std::printf("A9   explore S=%-2d no complete window\n", p_.cands[c]); continue; }
            std::printf("A9   explore S=%-2d %d windows, ms/frame median %.4f (min %.4f, max %.4f)\n",
                        p_.cands[c], s.n, s.med, s.lo, s.hi);
        }
        if (best_ >= 0)
            std::printf("A9 explore: best median S=%d\n", p_.cands[static_cast<size_t>(best_)]);
        if (occ_checked_)
            std::printf("A9 occupancy at S=%d (explore, %zu completions): mean %.2f, p%d %d, max %d frames on "
                        "the GPU -> %s\n", p_.cands.back(), occ_.size(), occ_mean_, p_.occ_pct, occ_q_, occ_max_,
                        occ_used_ ? "limit not binding, step down without speed comparison"
                                  : "no occupancy step-down (demand reaches the best S)");
        for (const PairResult& r : results_) {
            std::printf("A9 %s S=%d vs S=%d: paired ms/frame ratios", r.phase, r.a, r.b);
            for (double x : r.ratios) std::printf(" %.3f", x);
            std::printf(" -> %s\n", r.accepted ? (r.is_check ? "move up" : "tied, accept smaller")
                                               : (r.is_check ? "stay" : "not tied, keep larger"));
        }
        if (decided_) {
            const double span = ms_between(first_t_, decide_t_);
            const long frames = decide_done_ - first_done_;
            const double mpf = stats_[index_of(decided_S_)].med;
            std::printf("A9 chosen S=%d (%s) after %ld tuning frames (%.1f ms of the run); estimated tuning "
                        "overhead vs chosen S: %.1f ms; decision time %.1f us\n",
                        decided_S_, occ_used_ ? "occupancy" : "speed", frames, span, span - frames * mpf,
                        decision_us_);
            std::printf("A9 rechecks: %d, moved up %d time(s); final S=%d; slots kept %d of %d\n",
                        checks_, ups_, chosen_, pool_, p_.cands.back());
        }
        std::ofstream f(p_.csv_path);
        f << "phase,group,streams,settle_frames,frames,ms,ms_per_frame\n";
        for (const Window& w : log_)
            f << w.phase << ',' << w.group << ',' << w.S << ',' << w.settle << ',' << w.frames << ','
              << w.ms << ',' << w.ms / static_cast<double>(w.frames) << '\n';
        std::printf("A9 tuning log: %s\n", p_.csv_path.c_str());
    }

private:
    enum class Phase { Explore, Confirm, Run, Check };
    struct Window { const char* phase; int group; int S; int settle = 0; long frames = 0; double ms = 0.0; };
    struct PairResult { const char* phase; int a; int b; std::vector<double> ratios; bool accepted; bool is_check; };

    size_t index_of(int S) const {
        return static_cast<size_t>(std::find(p_.cands.begin(), p_.cands.end(), S) - p_.cands.begin());
    }
    int next_up() const {      // smallest candidate above the chosen S that still has slots, or -1
        for (int c : p_.cands) if (c > chosen_ && c <= pool_) return c;
        return -1;
    }
    int next_down(int S) const {   // largest candidate below S, or -1
        int r = -1;
        for (int c : p_.cands) if (c < S) r = c;
        return r;
    }

    void begin_window(int settle_target) {
        cur_ = plan_.front();
        plan_.pop_front();
        in_window_ = true;
        measuring_ = false;
        settled_ = 0;
        settle_target_ = settle_target;
    }

    void enqueue_pairs(const char* phase, int a, int b) {
        for (int k = 1; k <= p_.pairs; ++k) {
            plan_.push_back(Window{phase, k, a});
            plan_.push_back(Window{phase, k, b});
        }
    }

    // Ratios ms/frame(a) / ms/frame(b) per pair, from the last 2 * pairs windows.
    std::vector<double> pair_ratios(int a, int b) const {
        std::map<int, double> ma, mb;
        for (size_t i = log_.size() - static_cast<size_t>(2 * p_.pairs); i < log_.size(); ++i) {
            const Window& w = log_[i];
            const double mpf = w.ms / static_cast<double>(w.frames);
            if (w.S == a) ma[w.group] = mpf; else if (w.S == b) mb[w.group] = mpf;
        }
        std::vector<double> r;
        for (const auto& kv : ma)
            if (mb.count(kv.first)) r.push_back(kv.second / mb.at(kv.first));
        return r;
    }

    void explore_stats() {
        stats_.assign(p_.cands.size(), Stat{});
        for (size_t c = 0; c < p_.cands.size(); ++c) {
            std::vector<double> v;
            for (const Window& w : log_)
                if (std::string(w.phase) == "explore" && w.S == p_.cands[c])
                    v.push_back(w.ms / static_cast<double>(w.frames));
            stats_[c] = stat_of(v);
        }
        best_ = -1;
        for (size_t c = 0; c < stats_.size(); ++c)
            if (stats_[c].n > 0 && (best_ < 0 || stats_[c].med < stats_[static_cast<size_t>(best_)].med))
                best_ = static_cast<int>(c);
    }

    // Occupancy step-down: returns the candidate covering the occ_pct percentile of the natural
    // demand measured at the largest candidate, or -1 if disabled / no data.
    int occupancy_candidate() {
        if (p_.occ_pct <= 0 || occ_.empty()) return -1;
        std::vector<int> v = occ_;
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        size_t k = static_cast<size_t>(std::ceil(p_.occ_pct / 100.0 * static_cast<double>(n)));
        k = std::min(std::max<size_t>(k, 1), n);
        occ_q_ = v[k - 1];
        occ_max_ = v.back();
        double sum = 0.0;
        for (int x : v) sum += x;
        occ_mean_ = sum / static_cast<double>(n);
        occ_checked_ = true;
        for (int c : p_.cands) if (c >= occ_q_) return c;
        return p_.cands.back();
    }

    int try_step_down(long done, Clock::time_point t, int prev) {
        const int c = next_down(chosen_);
        if (c < 0) return finish(done, t);
        test_ = c;
        enqueue_pairs("confirm", c, ref_);
        phase_ = Phase::Confirm;
        begin_window(std::max(p_.settle, prev));
        return cur_.S;
    }

    int finish(long done, Clock::time_point t) {
        decided_ = true;
        decided_S_ = chosen_;
        decide_done_ = done;
        decide_t_ = t;
        phase_ = Phase::Run;
        next_check_t_ = t + std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<double, std::milli>(p_.recheck_ms));
        return chosen_;
    }

    int start_check(int limit) {
        test_ = next_up();
        enqueue_pairs("check", chosen_, test_);
        phase_ = Phase::Check;
        begin_window(std::max(p_.settle, limit));
        return cur_.S;
    }

    int end_of_plan(long done, Clock::time_point t, int prev) {
        if (phase_ == Phase::Explore) {
            explore_stats();
            ref_ = p_.cands[static_cast<size_t>(best_)];
            chosen_ = ref_;
            const int occ = occupancy_candidate();
            if (occ > 0 && occ < ref_) {     // limit not binding: no speed comparison needed
                chosen_ = occ;
                occ_used_ = true;
                return finish(done, t);
            }
            return try_step_down(done, t, prev);
        }
        if (phase_ == Phase::Confirm) {   // unanimous: every pair within tolerance
            std::vector<double> r = pair_ratios(test_, ref_);
            const bool ok = !r.empty() && *std::max_element(r.begin(), r.end()) <= 1.0 + p_.tol;
            results_.push_back({"confirm", test_, ref_, r, ok, false});
            if (ok) { chosen_ = test_; return try_step_down(done, t, prev); }
            return finish(done, t);
        }
        // Check (recheck after the decision): majority = median of the paired ratios
        std::vector<double> r = pair_ratios(chosen_, test_);
        const bool up = !r.empty() && stat_of(r).med >= 1.0 + p_.tol;
        results_.push_back({"check", chosen_, test_, r, up, true});
        ++checks_;
        if (up) { chosen_ = test_; ++ups_; }
        phase_ = Phase::Run;
        next_check_t_ = t + std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<double, std::milli>(p_.recheck_ms));
        return chosen_;
    }

    Params p_;
    Phase phase_ = Phase::Explore;
    std::deque<Window> plan_;
    std::vector<Window> log_;
    Window cur_{"explore", 0, 1};
    bool single_ = false, in_window_ = false, measuring_ = false, decided_ = false, shrink_sent_ = false;
    bool occ_checked_ = false, occ_used_ = false;
    int settled_ = 0, settle_target_ = 0;
    int chosen_ = 1, ref_ = 1, test_ = 1, decided_S_ = 1, best_ = -1, checks_ = 0, ups_ = 0, pool_ = 1;
    int occ_q_ = 0, occ_max_ = 0;
    double occ_mean_ = 0.0;
    std::vector<int> occ_;
    Clock::time_point w_start_, first_t_, decide_t_, next_check_t_;
    long first_done_ = -1, decide_done_ = 0;
    double decision_us_ = 0.0;
    std::vector<Stat> stats_;
    std::vector<PairResult> results_;
};

}  // namespace

void run_a9_autotune_pipeline(const std::string& input_path, const std::string& output_path,
                              int num_tail, int num_resize) {
    if (num_tail < 1 || num_resize < 1) throw std::invalid_argument("A9 needs tail >= 1 and resize >= 1");
    const auto t0 = Clock::now();
    const GpuMode mode = config::gpu_mode;

    // ---- (spec steps 1-2) detect the device and the workload
    const GpuDeviceInfo dev = gpu_device_info();
    std::printf("A9 device: %s, compute capability %d.%d, %d SMs, %d async copy engine(s), "
                "concurrent kernels %s, VRAM free %.0f / %.0f MB\n",
                dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sm_count, dev.async_engines,
                dev.concurrent_kernels ? "yes" : "no", dev.free_bytes / 1e6, dev.total_bytes / 1e6);
    if (dev.async_engines == 0)
        std::printf("A9 note: no async copy engine, so copies cannot overlap kernels; more streams "
                    "may not help (A9 measures anyway)\n");

    cv::VideoCapture cap(input_path);
    if (!cap.isOpened()) throw std::runtime_error("A9: cannot open input video " + input_path);
    const int SW = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int SH = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const long video_frames = static_cast<long>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    cap.release();
    const int W = config::TARGET_WIDTH, H = config::TARGET_HEIGHT;

    // ---- measured VRAM of one slot (probe slot created and destroyed)
    size_t free0 = 0, total = 0, free1 = 0;
    gpu_mem_info(free0, total);
    size_t in_b = 0, out_b = 0;
    {
        GpuBlur5 probe(W, H, 3, false, mode, SW, SH);
        gpu_mem_info(free1, total);
        in_b = probe.in_bytes();
        out_b = probe.out_bytes();
    }
    size_t vram_slot = free0 > free1 ? free0 - free1 : 0;
    if (vram_slot == 0) {   // should not happen; never let a zero measurement disable the VRAM check
        vram_slot = in_b + out_b;
        std::printf("A9 warning: VRAM per slot measured as 0; using %zu bytes (host in+out) instead\n", vram_slot);
    }
    size_t free_now = 0;
    gpu_mem_info(free_now, total);

    // ---- (steps 4, 7) feasible candidates: powers of two up to HPC_A9_SMAX
    const long smax = env_long("HPC_A9_SMAX", 16, 1);
    const long slack = env_long("HPC_A8_SLACK", config::A8_POOL_SLACK, 0);
    const size_t margin = static_cast<size_t>(env_long("HPC_A9_VRAM_MARGIN_MB", 256, 0)) * 1000000ull;
    const size_t ram = static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
    const size_t pin_cap = static_cast<size_t>(env_long("HPC_A9_PINNED_MB",
                               static_cast<long>(ram / 10 / 1000000ull), 1)) * 1000000ull;
    std::printf("A9 workload: %s mode, decoded %dx%d -> working %dx%d, %ld frames; per slot: VRAM %.1f MB "
                "(measured), pinned pair %.2f MB; pinned cap %.0f MB (RAM %.0f MB), VRAM margin %.0f MB\n",
                gpu_mode_name(mode), SW, SH, W, H, video_frames, vram_slot / 1e6, (in_b + out_b) / 1e6,
                pin_cap / 1e6, ram / 1e6, margin / 1e6);

    std::vector<int> cands;
    for (long S = 1; S <= smax; S *= 2) {
        const size_t need_vram = static_cast<size_t>(S) * vram_slot / 10 * 11 + margin;
        const size_t K = static_cast<size_t>(num_resize + S + num_tail + slack);
        const size_t need_pin = K * (in_b + out_b);
        const bool vram_ok = need_vram <= free_now, pin_ok = need_pin <= pin_cap;
        std::printf("A9 candidate S=%-2ld: VRAM need %.1f MB of %.1f free, pinned %.1f MB of %.0f cap -> %s\n",
                    S, need_vram / 1e6, free_now / 1e6, need_pin / 1e6, pin_cap / 1e6,
                    vram_ok && pin_ok ? "ok" : (!vram_ok ? "rejected (VRAM)" : "rejected (pinned)"));
        if (vram_ok && pin_ok) cands.push_back(static_cast<int>(S));
    }
    if (cands.empty())
        throw std::runtime_error("A9: no feasible GPU configuration (even S=1 exceeds the VRAM/pinned limits)");

    A9Tuner::Params p;
    p.cands = cands;
    p.rounds = static_cast<int>(env_long("HPC_A9_ROUNDS", 3, 1));
    p.settle = static_cast<int>(env_long("HPC_A9_SETTLE", 8, 0));
    p.min_frames = static_cast<int>(env_long("HPC_A9_MIN_FRAMES", 24, 1));
    p.min_ms = static_cast<double>(env_long("HPC_A9_MIN_MS", 20, 0));
    p.pairs = static_cast<int>(env_long("HPC_A9_PAIRS", 3, 1));
    p.tol = static_cast<double>(env_long("HPC_A9_TOL_PCT", 5, 0)) / 100.0;
    p.recheck_ms = static_cast<double>(env_long("HPC_A9_RECHECK_MS", 500, 0));
    p.occ_pct = static_cast<int>(env_long("HPC_A9_OCC_PCT", 95, 0));
    if (p.occ_pct > 100) throw std::invalid_argument("HPC_A9_OCC_PCT must be 0..100");
    p.shrink = env_long("HPC_A9_SHRINK", 1, 0) != 0;
    p.csv_path = "../traces/a9_tuning.csv";

    if (cands.size() > 1) {
        const long need = static_cast<long>(cands.size()) * p.rounds * (p.settle + p.min_frames);
        if (video_frames > 0 && video_frames < need)
            std::printf("A9 warning: the video has %ld frames; exploration alone needs at least ~%ld, so tuning "
                        "will likely not finish (output stays correct)\n", video_frames, need);
    }
    std::printf("A9 detection time: %.1f ms (excluded from Total Time)\n", ms_between(t0, Clock::now()));

    A9Tuner tuner(p);
    StagePipelineConfig cfg;
    cfg.input_path = input_path;
    cfg.output_path = output_path;
    cfg.num_tail = num_tail;
    cfg.num_resize = num_resize;
    cfg.pool_streams = cands.back();          // slots for the largest feasible candidate
    cfg.initial_limit = tuner.initial_limit();
    cfg.name = "A9";
    cfg.trace_prefix = "a9";
    run_stage_pipeline(cfg, &tuner);
}