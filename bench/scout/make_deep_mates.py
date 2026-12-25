"""Candidate deep mates for the gauntlet: positions n plies before the end of
selfplay lines that finish in checkmate, one per game.
Usage: make_deep_mates.py <run dir> <out> [per length]
The length in the file is the played one, an upper bound: confirm each with
`gauntlet <out> <live> 1 0 <found> <cap_us>` and keep_exact_mates.py."""
import glob
import json
import random
import sys

import chess

run, out = sys.argv[1:3]
per = int(sys.argv[3]) if len(sys.argv) > 3 else 150
LENGTHS = range(9, 21)
games = []
for path in sorted(glob.glob(run + "/game_indices/game_index_run*.json")):
    for line in open(path):
        if '"proven_mate"' in line:
            games.append(json.loads(line))
random.Random(11).shuffle(games)
lines, need = [], {n: per for n in LENGTHS}
for r in games:
    n = max(need, key=need.get)
    if not need[n]:
        break
    h = r.get("history_uci") or []
    if len(h) < n + 4:
        continue
    b = chess.Board(r["init_fen"])
    for u in h[:-n]:
        b.push_uci(u)
    start = b.copy()
    for u in h[-n:]:
        b.push_uci(u)
    if not b.is_checkmate():
        continue
    need[n] -= 1
    lines.append(f"mate{n}|{1 if n % 2 else -1}|{n}|{r['init_fen']}|{' '.join(h[:-n])}"
                 f"\t{chess.popcount(start.occupied)}")
open(out, "w", newline="\n").write("\n".join(x.split("\t")[0] for x in lines) + "\n")
print(len(games), "proven games,", len(lines), "candidates, left", need)
