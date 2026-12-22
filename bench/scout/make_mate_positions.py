"""Write a mate-rich bench set: the positions of a positions file where the
base scout (run_bench.py builds it) proves a mate either way within 32 plies
under a node cap and no clock. The set is picked by base alone, so it does
not favour any variant.

    python bench/scout/make_mate_positions.py <src> <out> [nodes]
    python bench/scout/make_mate_positions.py --index <game_index.json>
        <n_games> <seed> <positions_out>

The --index form first writes a positions file (G/M/P lines, every ply from
start_ply) from n_games drawn at random from a game index; source logs are
only read.
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "build", "base", "Release", "scout_bench.exe")


def from_index(index, n_games, seed, out):
    rows = [json.loads(line) for line in open(index)]
    rows = [g for g in rows if g.get("history_uci") and g.get("init_fen")]
    random.Random(seed).shuffle(rows)
    n = 0
    with open(out, "w") as f:
        for g in rows[:n_games]:
            plies = list(range(g["start_ply"], len(g["history_uci"]) + 1))
            n += len(plies)
            f.write(f"G {g['init_fen']}\n")
            f.write("M " + " ".join(g["history_uci"]) + "\n")
            f.write("P " + " ".join(map(str, plies)) + "\n")
    print(f"{min(n_games, len(rows))} games, {n} positions -> {out}")


def select(src, out, nodes):
    calls = os.path.join(HERE, "build", f"mate_select_{os.path.basename(src)}_{nodes}.txt")
    print(subprocess.run([EXE, "check", src, calls, nodes, "cold"], check=True,
                         capture_output=True, text=True).stdout.strip())
    hits = {}
    for line in open(calls):
        g, ply, result = map(int, line.split()[:3])
        if result:
            hits.setdefault(g, []).append(ply)
    lines = open(src).read().splitlines()
    games = [lines[i:i + 3] for i in range(0, len(lines), 3)]
    n = 0
    with open(out, "w") as f:
        for g, plies in sorted(hits.items()):
            f.write(games[g][0] + "\n" + games[g][1] + "\n")
            f.write("P " + " ".join(map(str, plies)) + "\n")
            n += len(plies)
    print(f"{n} positions from {len(hits)} games -> {out} (node cap {nodes})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--index":
        from_index(a[1], int(a[2]), int(a[3]), a[4])
    else:
        select(a[0], a[1], a[2] if len(a) > 2 else "50000")
