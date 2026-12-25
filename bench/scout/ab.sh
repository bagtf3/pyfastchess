#!/usr/bin/env bash
# ab.sh <rounds> <live_us> <label>...: gauntlet builds take turns on the live
# sections; median time per label at fixed nodes, and mates found on the clock
cd "$(dirname "$0")/../.."
n=$1; us=$2; shift 2
rm -f build/ab_*.txt

for i in $(seq $n); do for v in "$@"; do
  build/$v/Release/gauntlet.exe bench/data/ab_one.txt bench/data/gauntlet_live.txt 1 0 >> build/ab_t_$v.txt
  build/$v/Release/gauntlet.exe bench/data/ab_quick.txt bench/data/ab_one.txt 1 $us >> build/ab_f_$v.txt
done; done
med() { sort -n | awk '{a[NR]=$1; s+=$1} END{printf "median %s mean %.2f (%s to %s)\n", a[int((NR+1)/2)], s/NR, a[1], a[NR]}'; }
for v in "$@"; do
  for s in clock warm; do
    echo "$v $s us/call: $(grep " $s " build/ab_t_$v.txt | sed -E 's/.*us\/call= *([0-9.]+).*/\1/' | med)"
  done
  echo "$v mates found in ${us}us: $(grep " livemate " build/ab_f_$v.txt | sed -E 's/.*found= *([0-9]+).*/\1/' | med)"
done
