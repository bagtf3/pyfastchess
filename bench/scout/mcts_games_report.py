"""Compares mcts_games.py outputs move by move: g_<mode>_<shard>.json in build/.
Usage: mcts_games_report.py <mode> <mode> ..."""
import glob
import json
import random
import sys
from collections import defaultdict

modes = sys.argv[1:]
data = {}
for m in modes:
    d = {}
    for p in glob.glob(f"build/g_{m}_*.json"):
        j = json.load(open(p))
        for r in j["rows"]:
            d[r[0], r[1]] = r
        if any(j["checks"].values()):
            print("mode", m, p, j["checks"])
    data[m] = d
keys = sorted(set.intersection(*(set(d) for d in data.values())))
games = defaultdict(list)
for k in keys:
    games[k[0]].append(k)
ids = list(games)
print(len(keys), "searches in", len(ids), "games")
base = data[modes[0]]
rng = random.Random(1)
for m in modes:
    d = data[m]
    proven = [k for k in keys if d[k][2]]
    calls = sum(d[k][5] for k in keys)
    hits = sum(d[k][6] for k in keys)
    print(f"mode {m}: roots proven {len(proven)} ({len(proven) / len(keys):.2%}), wrong side "
          f"{sum(d[k][8] < 0 for k in proven)}, sims {sum(d[k][4] for k in keys)}, scout calls "
          f"{calls}, hit {hits / calls:.2%}, ms {sum(d[k][7] for k in keys):.0f}")
    if m == modes[0]:
        continue
    both = [k for k in proven if base[k][2]]
    only = len(proven) - len(both)
    lost = sum(1 for k in keys if base[k][2] and not d[k][2])
    diffs = []
    for _ in range(500):
        pick = [k for g in rng.choices(ids, k=len(ids)) for k in games[g]]
        a = sum(base[k][2] for k in pick)
        diffs.append(sum(d[k][2] for k in pick) / a - 1 if a else 0)
    diffs.sort()
    print(f"   vs mode {modes[0]}: gained {only}, lost {lost}, 95% range {diffs[12]:+.1%} to "
          f"{diffs[487]:+.1%}; both proven: plies "
          f"{sum(base[k][3] for k in both) / max(1, len(both)):.2f} -> "
          f"{sum(d[k][3] for k in both) / max(1, len(both)):.2f}, sims to prove "
          f"{sum(base[k][4] for k in both) / max(1, len(both)):.0f} -> "
          f"{sum(d[k][4] for k in both) / max(1, len(both)):.0f}")
