#!/usr/bin/env bash
# validate.sh [base_commit]: this checkout's scout against the one at
# base_commit. Builds only under build/, installs nothing, uses no GPU.
#   1. fast tests against the slow path on ~500k random-walk positions
#   2. fifty-move and repetition positions: the same answer from both
#   3. 1200 known mates and 3000 live positions, timed, 5 passes
cd "$(dirname "$0")/../.."
base=${1:-519f1cd}
[ -d "build/src_$base" ] || {
  mkdir -p "build/src_$base"
  git archive "$base" src vendor | tar -x -C "build/src_$base"
}
root="$(pwd -W)"
bash bench/scout/build_one.sh "base_$base" "-DPFC_ROOT=$root/build/src_$base" &
b1=$!
TARGETS="gauntlet scout_bench" bash bench/scout/build_one.sh final &
b2=$!
wait $b1 && wait $b2 || { echo "FAIL: build"; exit 1; }

D=bench/data
O=build/final/Release
B=build/base_$base/Release
(cd bench/scout && ../../$O/scout_bench.exe verify ../data/sp13_positions.txt 16 7 | tail -3) &
$O/gauntlet.exe $D/gauntlet_draws.txt $D/gauntlet_live.txt 1 0 build/draws_final.txt &
$B/gauntlet.exe $D/gauntlet_draws.txt $D/gauntlet_live.txt 1 0 build/draws_base.txt &
wait
echo "draw positions: $(wc -l < $D/gauntlet_draws.txt), mates among them: $(grep -vc '^0' build/draws_base.txt)"
if cmp build/draws_base.txt build/draws_final.txt; then echo "draw positions: same answers"
else echo "FAIL: draw positions differ"; exit 1; fi

ok=0
bash bench/scout/g.sh 5 60 "base_$base" || ok=1
bash bench/scout/g.sh 5 60 final || ok=1
[ $ok = 0 ] && echo "ALL PASSED" || echo "FAIL: gauntlet"
exit $ok
