#!/usr/bin/env bash
# Benchmark: one discarded warm-up pass, then N interleaved repeats.
# Usage (from repo root): bash scripts/bench_cpu.sh [repeats=5] [workers=4]
# Env: MODE=full|noenc  EXPECTED=377  HPC_NO_MALLOC_TUNE=1 (default allocator)
#      GPU=0 (skip GPU algorithms)  ONLY="A0;A4 4;A7 4 2" (run only these specs, ';'-separated)
# CSV column "workers" = all numeric spec arguments joined with '/' (A4 8 -> 8, A7 4 2 -> 4/2,
# A8 4 1 8 -> 4/1/8 = T/R/S; "-" if none). A8 specs without S run at the default S=2 and are
# labelled T/R (as in older CSVs). Flags such as --gpu=, --input= are passed through.
# Columns a9_chosen / a9_final (appended 2026-12-10): S chosen by A9's tuning and S at the end
# of the run (after rechecks); "-" for other algorithms or when tuning did not finish.
set -u
REPEATS=${1:-5}
W=${2:-4}
EXPECTED=${EXPECTED:-377}
MODE=${MODE:-full}            # MODE=noenc runs compute-only (--no-encode)
EXTRA=""; [ "$MODE" = "noenc" ] && EXTRA="--no-encode"

has_cuda=0
if [ "${GPU:-1}" != "0" ] && ! (cd build && ./video_pipeline CUDA_INFO) | grep -q "Built without CUDA"; then
  has_cuda=1
fi
if [ -n "${ONLY:-}" ]; then
  IFS=';' read -ra ALGOS <<< "$ONLY"
else
  ALGOS=("A0" "A1" "A2 1" "A2 2" "A3 $W" "A4 $W" "A5 $W")
  [ "$has_cuda" = 1 ] && ALGOS+=("A6" "A7 $W 2")
fi

mkdir -p results
OUT="results/cpu_bench_${MODE}_$(date +%Y%m%d_%H%M%S).csv"
TMP=$(mktemp)
: > /tmp/bench_err.log

commit=$(git rev-parse --short HEAD)
dirty=$(git status --porcelain -- src include CMakeLists.txt | wc -l)
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
prof=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo na)
ac=$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)
tune=on; [ -n "${HPC_NO_MALLOC_TUNE:-}" ] && tune=off
btype=$(grep '^CMAKE_BUILD_TYPE' build/CMakeCache.txt | cut -d= -f2)
gpu=none
[ "$has_cuda" = 1 ] && gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '_')
echo "# commit=$commit mode=$MODE uncommitted_files=$dirty governor=$gov profile=$prof ac=${ac:-na} malloc_tune=$tune build=$btype gpu=${gpu:-na}" | tee "$OUT"
echo "algo,workers,gpu,run,total_s,sys_s,faults,maxrss_kb,a9_chosen,a9_final" >> "$OUT"

run_one() {   # args: spec words -> prints: total frames sys faults rss emitted a9_chosen a9_final
  local out total frames sys faults rss emitted chosen final
  out=$(cd build && /usr/bin/time -o "$TMP" -f "%S %R %M" ./video_pipeline "$@" $EXTRA 2>>/tmp/bench_err.log)
  total=$(echo "$out"   | awk '/^Total Time:/     {print $3}')
  frames=$(echo "$out"  | awk '/^Total Frames:/   {print $3}')
  emitted=$(echo "$out" | awk '/^Frames Emitted:/ {print $3}')
  chosen=$(echo "$out"  | sed -n 's/^A9 chosen S=\([0-9]*\).*/\1/p')
  final=$(echo "$out"   | sed -n 's/^A9 rechecks:.*final S=\([0-9]*\);.*/\1/p')
  read -r sys faults rss < "$TMP"
  echo "$total $frames $sys $faults $rss $emitted ${chosen:--} ${final:--}"
}

echo "warm-up pass (discarded)..."
for spec in "${ALGOS[@]}"; do run_one $spec > /dev/null; done

for r in $(seq 1 "$REPEATS"); do
  for spec in "${ALGOS[@]}"; do
    nums=(); gm="-"
    for x in $spec; do
      case $x in --gpu=*) gm=${x#--gpu=} ;; --*) ;; *) nums+=("$x") ;; esac
    done
    a=${nums[0]}
    label=$(IFS=/; echo "${nums[*]:1}")    # every numeric argument, '/'-separated
    label=${label:--}
    read -r total frames sys faults rss emitted chosen final < <(run_one $spec)
    if [ -z "$total" ] || [ "$frames" != "$EXPECTED" ] || [ "$emitted" != "$EXPECTED" ]; then
      echo "FAIL: $spec run $r (total='$total' frames='$frames', expected $EXPECTED). See /tmp/bench_err.log"
      exit 1
    fi
    echo "$a,$label,$gm,$r,$total,$sys,$faults,$rss,$chosen,$final" >> "$OUT"
    if [ "$chosen" != "-" ]; then
      echo "  run $r  $spec: ${total}s  (A9 chosen S=$chosen, final S=$final)"
    else
      echo "  run $r  $spec: ${total}s"
    fi
  done
done
rm -f "$TMP"

python3 - "$OUT" <<'PY'
import csv, statistics as st, sys
from collections import OrderedDict, Counter
rows = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith('#')))
g = OrderedDict()
for r in rows: g.setdefault((r['algo'], r['workers'], r.get('gpu', '-')), []).append(r)
base = None
print(f"\n{'algo':<5}{'wk':<8}{'gpu':<10}{'median_s':>9}{'min':>8}{'max':>8}{'spread%':>9}{'speedup':>9}{'sys_s':>7}{'faults':>9}{'rss_MB':>8}")
for (a, w, gm), rs in g.items():
    t = [float(r['total_s']) for r in rs]
    med = st.median(t)
    base = base or med
    print(f"{a:<5}{w:<8}{gm:<10}{med:9.3f}{min(t):8.3f}{max(t):8.3f}{(max(t)-min(t))/med*100:9.1f}{base/med:9.2f}"
          f"{st.median(float(r['sys_s']) for r in rs):7.2f}"
          f"{st.median(int(r['faults']) for r in rs):9.0f}"
          f"{st.median(int(r['maxrss_kb']) for r in rs)/1024:8.0f}")

def dist(rs, col):
    c = Counter(r.get(col) or '-' for r in rs)
    key = lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 0)
    return ", ".join(f"S={s} x{n}" if s.isdigit() else f"{s} x{n}" for s, n in sorted(c.items(), key=key))

a9 = [(k, rs) for k, rs in g.items() if any((r.get('a9_chosen') or '-') != '-' or k[0] == 'A9' for r in rs)]
if a9:
    print()
    for (a, w, gm), rs in a9:
        print(f"{a} {w} {gm}: chosen {dist(rs, 'a9_chosen')} | final {dist(rs, 'a9_final')}")
print(f"\nraw data: {sys.argv[1]}")
PY