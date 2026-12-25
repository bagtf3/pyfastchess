#!/usr/bin/env bash
# g.sh <reps> <live_us> <label>...: the gauntlet for each built label in turn
cd "$(dirname "$0")/../.."
r=$1; us=$2; shift 2
for l in "$@"; do build/$l/Release/gauntlet.exe bench/data/gauntlet_mates.txt bench/data/gauntlet_live.txt $r $us; done
