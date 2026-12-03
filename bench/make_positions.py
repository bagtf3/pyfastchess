"""Write a bench positions file (G/M/P lines) from selfplay13 game lines.

    python bench/make_positions.py [n_games] [out] [seed]

Games are drawn at random from game_index.json (each row carries init_fen and
the moves played); every ply from start_ply to the end is a position, so
history, repetitions and the halfmove clock are real. Source logs are only
read."""
import json
import os
import random
import sys

RUN = r"D:\Data\chessbot_data\selfplay_runs\m137_8c8t_selfplay13"
HERE = os.path.dirname(os.path.abspath(__file__))

n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data", "sp13_positions.txt")
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 13

rows = [json.loads(l) for l in open(os.path.join(RUN, "game_index.json"))]
rows = [g for g in rows if g.get("history_uci") and g.get("init_fen")]
random.Random(seed).shuffle(rows)
picked = rows[:n_games]

os.makedirs(os.path.dirname(out), exist_ok=True)
n_pos = 0
with open(out, "w") as f:
    for g in picked:
        moves = g["history_uci"]
        plies = list(range(g["start_ply"], len(moves) + 1))
        n_pos += len(plies)
        f.write(f"G {g['init_fen']}\n")
        f.write("M " + " ".join(moves) + "\n")
        f.write("P " + " ".join(map(str, plies)) + "\n")

scen = {}
for g in picked:
    scen[g["scenario"]] = scen.get(g["scenario"], 0) + 1
print(f"{len(picked)} games, {n_pos} positions -> {out}")
print(dict(sorted(scen.items())))
