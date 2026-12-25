"""Split make_deep_mates.py candidates by what the full-width scout found.
Usage: keep_exact_mates.py <cand> <found> <exact out> <hard out>
exact: found, labelled with the found length (iterative deepening returns the
shortest). hard: not found in the cap, labelled with the played length, an
upper bound."""
import sys
from collections import Counter

cand, found, exact_out, hard_out = sys.argv[1:5]
exact, hard, seen = [], [], set()
for line, f in zip(open(cand), open(found)):
    _, side, n, fen, moves = line.rstrip("\n").split("|")
    f = int(f)
    if (fen, moves) in seen:
        continue
    seen.add((fen, moves))
    assert f == 0 or (f > 0) == (int(side) > 0), line
    k = abs(f) or int(n)
    row = f"{'mate' if f else 'hard'}{k}|{side}|{k}|{fen}|{moves}"
    (exact if f else hard).append((k, row))
exact = [x for x in exact if x[0] >= 7]
for path, rows in ((exact_out, exact), (hard_out, hard)):
    rows.sort(key=lambda x: x[0])
    open(path, "w", newline="\n").write("\n".join(r for _, r in rows) + "\n")
    print(path, len(rows), sorted(Counter(k for k, _ in rows).items()))
