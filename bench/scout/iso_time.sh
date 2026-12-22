#!/usr/bin/env bash
# Reruns the recorded results: the variants use the SCOUT_REF_LEAF,
# SCOUT_REF_CHECK and SCOUT_CLOCK_EVERY flags, which exist only at commit
# 4e5c66d (git checkout 4e5c66d -- src bench), not in later sources.
# Equal-time check for the clock interval: the fast build (clock every 32)
# given the time budget that the coarser clocks actually spend per call at
# 60 us (their measured mean_us), on both sets, plus the verify receipts.
#   bash bench/scout/iso_time.sh <results_dir> [reps]
set -e
cd "$(dirname "$0")"
out="$1/iso_time.txt"
reps="${2:-3}"
B=build
: > "$out"
for r in $(seq "$reps"); do
  for set in ../data/sp13_positions.txt ../data/run91_mate_positions.txt; do
    for tt in game cold; do
      for v in "fast 60" "fast 76" "fast 144" "fast_c128 60" "fast_c512 60"; do
        set -- $v
        echo "set=$(basename "$set") $("$B/$1/Release/scout_bench.exe" perf "$set" "$2" 0 "$tt" 0)" >> "$out"
      done
    done
  done
done
ver="$(dirname "$out")/verify.txt"
: > "$ver"
for args in "8 7" "40 1" "40 2"; do
  "$B/fast/Release/scout_bench.exe" verify ../data/sp13_positions.txt $args >> "$ver"
done
"$B/fast/Release/scout_bench.exe" verify ../data/run91_positions.txt 8 7 >> "$ver"
cat "$ver"
