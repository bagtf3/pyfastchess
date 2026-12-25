#!/usr/bin/env bash
# build_one.sh <label> [-DDEFS="A=1;B=2"]: gauntlet from this checkout's src
# into build/<label>, nothing installed.
set -e
cd "$(dirname "$0")"
l="$1"; shift
export PATH="/c/Users/bryan/miniforge3/envs/chess/Scripts:$PATH"
cmake -S . -B "../../build/$l" -DVARIANT="$l" "$@" > "/tmp/cfg_$l.txt" 2>&1 || { tail -20 "/tmp/cfg_$l.txt"; exit 1; }
cmake --build "../../build/$l" --config Release --target ${TARGETS:-gauntlet} > "/tmp/bld_$l.txt" 2>&1 || { grep -E "error|FAILED" "/tmp/bld_$l.txt" | head -20; exit 1; }
echo "built $l"
