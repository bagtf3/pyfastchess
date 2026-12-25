"""Does the scout use stored mates it cannot reach itself, and only when they
really add up to a mate? Known exact mates; parts of each are proven into the
MateTT, then the position gets a call too shallow to find the mate alone.
  attacker   the position after the mating move is stored: a win, one- and
             two-sided
  defender   every reply is stored as lost: a loss of the exact length
  one open   as defender with one reply left out: no result allowed
  escape     some replies lose, at least one is not known to: no result allowed
  2 down     the win is stored two plies below
  3 down     the win is stored three plies below
Usage: planted_wins.py [count] [shard] [shards]
Uses build/pkg, or the package folder in PF_PKG."""
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.abspath(os.environ.get("PF_PKG") or os.path.join(ROOT, "build", "pkg", "pyfastchess"))
sys.meta_path = [f for f in sys.meta_path if not type(f).__name__.startswith("ScikitBuild")]
sys.path.insert(0, os.path.dirname(PKG))
import pyfastchess as pf
import pyfastchess._core as core

assert os.path.abspath(core.__file__).startswith(PKG), core.__file__
want = int(sys.argv[1]) if len(sys.argv) > 1 else 60
shard = int(sys.argv[2]) if len(sys.argv) > 2 else 0
shards = int(sys.argv[3]) if len(sys.argv) > 3 else 1
KINDS = ("attacker", "two-sided", "defender", "one open", "escape", "2 down", "3 down")
tally = {k: {"ok": 0, "missed": 0, "longer": 0, "WRONG": 0} for k in KINDS}


def full(b, plies, side):
    return pf.mate_scout(b, plies=plies, side=side, nodes=0)


def score(kind, r, result, plies):
    """plies is the exact length, so a shorter claim is wrong."""
    if r["result"] == result:
        what = "ok" if not result or r["plies"] == plies else (
            "longer" if r["plies"] > plies else "WRONG")
    else:
        what = "missed" if result and not r["result"] else "WRONG"
    tally[kind][what] += 1
    if what == "WRONG":
        print("WRONG", kind, r, result, plies, b.fen(), flush=True)


def plant(b, replies, plies):
    """Proves the mate after each reply; returns the lengths, 0 = none found."""
    lens = []
    for u in replies:
        b.push_uci(u)
        r = full(b, plies, 1)
        lens.append(r["plies"] if r["result"] == 1 else 0)
        b.unmake()
    return lens


rows = []
for line in open(os.path.join(ROOT, "bench", "data", "gauntlet_mates.txt")):
    _, side, plies, fen, moves = line.rstrip("\n").split("|")
    if int(side) > 0 and int(plies) >= 7:
        rows.append((int(plies), fen, moves.split()))
for plies, fen, moves in rows[:want][shard::shards]:
    b = pf.Board(fen)
    for u in moves:
        b.push_uci(u)
    pf.mate_tt_clear()
    r = full(b, plies, 1)
    assert r["result"] == 1 and r["plies"] == plies
    mating = r["move"]

    for kind, s in (("attacker", 1), ("two-sided", 0)):
        b.push_uci(mating)
        pf.mate_tt_clear()
        assert full(b, plies - 1, -1)["plies"] == plies - 1
        b.unmake()
        score(kind, pf.mate_scout(b, plies=1, side=s, nodes=0), 1, plies)

    b.push_uci(mating)
    replies = list(b.legal_moves())
    pf.mate_tt_clear()
    lens = plant(b, replies, plies - 2)
    assert all(lens) and max(lens) == plies - 2
    score("defender", pf.mate_scout(b, plies=2, side=-1, nodes=0), -1, plies - 1)

    for skip in replies[:3] if len(replies) > 1 else []:
        pf.mate_tt_clear()
        plant(b, [u for u in replies if u != skip], plies - 2)
        r = pf.mate_scout(b, plies=2, side=-1, nodes=0)
        if r["result"]:
            # fine only if the other proofs happened to store this reply too
            b.push_uci(skip)
            stored = pf.mate_scout(b, plies=1, side=1, nodes=0)
            b.unmake()
            if stored["result"] == 1 and r["plies"] >= plies - 1:
                continue
        score("one open", r, 0, 0)

    b.unmake()
    for m in [u for u in b.legal_moves() if u != mating][:4]:
        b.push_uci(m)
        kids = list(b.legal_moves())
        pf.mate_tt_clear()
        lens = plant(b, kids, 5)
        if any(lens) and not all(lens):
            for s in (-1, 0):
                r = pf.mate_scout(b, plies=2, side=s, nodes=0)
                if r["result"] != 1:
                    score("escape", r, 0, 0)
        b.unmake()

    pf.mate_tt_clear()
    b.push_uci(mating)
    plant(b, replies, plies - 2)
    b.unmake()
    score("2 down", pf.mate_scout(b, plies=5, side=1, nodes=0), 1, plies)

    if plies >= 9:
        b.push_uci(mating)
        nexts = []
        for u in replies:
            b.push_uci(u)
            pf.mate_tt_clear()
            nexts.append(full(b, plies - 2, 1)["move"])
            b.unmake()
        pf.mate_tt_clear()
        for u, v in zip(replies, nexts):
            b.push_uci(u)
            b.push_uci(v)
            full(b, plies - 3, -1)
            b.unmake()
            b.unmake()
        b.unmake()
        score("3 down", pf.mate_scout(b, plies=7, side=1, nodes=0), 1, plies)

for k in KINDS:
    print(f"{k:10}", tally[k])
print("WRONG total", sum(t["WRONG"] for t in tally.values()))
