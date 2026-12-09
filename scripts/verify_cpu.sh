#!/usr/bin/env bash
# Runs A0-A5 (and A6-A9 when the build has CUDA) and compares decoded-frame md5s
# against the saved A0 reference.
# CUDA builds: 55 checks = 48 loop entries (7 CPU + 5 GPU modes x 7 + 3 A8 run-time S runs
#              + 3 A9 runs) + 7 zero-slack stress runs (A8 one per GPU mode + A8 S=8 + A9).
# Usage (from repo root): bash scripts/verify_cpu.sh
# Env (optional): INPUT=<video, relative to build/ or absolute> (passed as --input=),
#                 REF=<reference md5 list> (default ~/hpc_ref/A0_ref.md5; must match INPUT),
#                 ONLY="A0;A8 4 1 8 --gpu=all" (run only these specs; skips the stress runs)
set -u
REF="${REF:-$HOME/hpc_ref/A0_ref.md5}"
EXTRA=()
[ -n "${INPUT:-}" ] && EXTRA=("--input=$INPUT")
md5_of() { ffmpeg -loglevel error -i "$1" -f framemd5 - | grep -v '^#' | awk -F, '{print $NF}'; }

[ -f "$REF" ] || { echo "reference not found: $REF"; exit 1; }
cd build || exit 1
specs=("A0" "A1" "A2 1" "A2 2" "A3 4" "A4 4" "A5 4")
has_cuda=1
if ./video_pipeline CUDA_INFO | grep -q "Built without CUDA"; then
  echo "(CPU-only build: skipping GPU algorithms)"
  has_cuda=0
else
  specs+=("A6" "A7 1 1" "A7 4 2" "A7 8 8" "A8 1 1" "A8 6 1" "A8 8 2"
          "A6 --gpu=blurgray" "A7 1 1 --gpu=blurgray" "A7 4 2 --gpu=blurgray" "A7 8 8 --gpu=blurgray"
          "A8 1 1 --gpu=blurgray" "A8 6 1 --gpu=blurgray" "A8 8 2 --gpu=blurgray"
          "A6 --gpu=front" "A7 1 1 --gpu=front" "A7 4 2 --gpu=front" "A7 8 8 --gpu=front"
          "A8 1 1 --gpu=front" "A8 6 1 --gpu=front" "A8 8 2 --gpu=front"
          "A6 --gpu=clahe" "A7 1 1 --gpu=clahe" "A7 4 2 --gpu=clahe" "A7 8 8 --gpu=clahe"
          "A8 1 1 --gpu=clahe" "A8 6 1 --gpu=clahe" "A8 8 2 --gpu=clahe"
          "A6 --gpu=all" "A7 1 1 --gpu=all" "A7 4 2 --gpu=all" "A7 8 8 --gpu=all"
          "A8 1 1 --gpu=all" "A8 6 1 --gpu=all" "A8 8 2 --gpu=all"
          # A8 run-time stream count S (A8 T R S): S=1, S=8, and S=4 in blur mode (largest buffers)
          "A8 1 1 1 --gpu=all" "A8 4 1 8 --gpu=all" "A8 6 1 4"
          # A9 auto-tuning (limit changes during the run; on the short video tuning may not finish)
          "A9 1 1 --gpu=all" "A9 4 1 --gpu=all" "A9 6 1")
fi
if [ -n "${ONLY:-}" ]; then
  IFS=';' read -ra specs <<< "$ONLY"
fi
echo "reference: $REF ($(wc -l < "$REF") frames)  input: ${INPUT:-default}"

fail=0
check() {   # args: label log algo
  md5_of "../output/output_$3.mp4" > "/tmp/$3.md5"
  local n; n=$(wc -l < "/tmp/$3.md5")
  if [ "$n" -gt 0 ] && cmp -s "$REF" "/tmp/$3.md5"; then
    echo "$1: identical ($n frames)  $(grep '^Total Time' "$2")"
  else
    echo "$1: DIFFERENT ($n frames)"; fail=1
  fi
}

for spec in "${specs[@]}"; do
  set -- $spec
  ./video_pipeline "$@" "${EXTRA[@]}" > "/tmp/run_$1.log" 2>&1
  check "$spec" "/tmp/run_$1.log" "$1"
done

# A8 stress case: no spare pinned pairs (K = R + S + T), maximum buffer reuse.
if [ "$has_cuda" = 1 ] && [ -z "${ONLY:-}" ]; then
  HPC_A8_SLACK=0 ./video_pipeline A8 8 2 "${EXTRA[@]}" > /tmp/run_A8_stress.log 2>&1
  check "A8 8 2 (HPC_A8_SLACK=0)" /tmp/run_A8_stress.log A8
  HPC_A8_SLACK=0 ./video_pipeline A8 8 2 --gpu=blurgray "${EXTRA[@]}" > /tmp/run_A8_stress.log 2>&1
  check "A8 8 2 --gpu=blurgray (HPC_A8_SLACK=0)" /tmp/run_A8_stress.log A8
  HPC_A8_SLACK=0 ./video_pipeline A8 8 2 --gpu=front "${EXTRA[@]}" > /tmp/run_A8_stress.log 2>&1
  check "A8 8 2 --gpu=front (HPC_A8_SLACK=0)" /tmp/run_A8_stress.log A8
  HPC_A8_SLACK=0 ./video_pipeline A8 8 2 --gpu=clahe "${EXTRA[@]}" > /tmp/run_A8_stress.log 2>&1
  check "A8 8 2 --gpu=clahe (HPC_A8_SLACK=0)" /tmp/run_A8_stress.log A8
  HPC_A8_SLACK=0 ./video_pipeline A8 8 2 --gpu=all "${EXTRA[@]}" > /tmp/run_A8_stress.log 2>&1
  check "A8 8 2 --gpu=all (HPC_A8_SLACK=0)" /tmp/run_A8_stress.log A8
  # Run-time S stress: 8 frames in flight with K = 2 + 8 + 8 = 18 pairs exactly.
  HPC_A8_SLACK=0 ./video_pipeline A8 8 2 8 --gpu=all "${EXTRA[@]}" > /tmp/run_A8_stress.log 2>&1
  check "A8 8 2 8 --gpu=all (HPC_A8_SLACK=0)" /tmp/run_A8_stress.log A8
  # A9 stress: tuning limit changes with K = R + S_max + T exactly.
  HPC_A8_SLACK=0 ./video_pipeline A9 8 2 --gpu=all "${EXTRA[@]}" > /tmp/run_A9_stress.log 2>&1
  check "A9 8 2 --gpu=all (HPC_A8_SLACK=0)" /tmp/run_A9_stress.log A9
fi
exit $fail