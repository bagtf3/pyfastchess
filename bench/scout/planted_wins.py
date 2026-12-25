"""Does the scout use a stored win that is longer than its depth?
For known mates of 7+ plies: prove the position after the mating move, so the
MateTT holds the opponent's loss in n - 1, then give the parent a 100 us call.
Usage: planted_wins.py [count]   (private build in build/pkg)"""
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(ROOT, "build", "pkg", "pyfastchess")
sys.meta_path = [f for f in sys.meta_path if not type(f).__name__.startswith("ScikitBuild")]
sys.path.insert(0, os.path.dirname(PKG))
import pyfastchess as pf
import pyfastchess._core as core

assert os.path.abspath(core.__file__).startswith(PKG), core.__file__
want = int(sys.argv[1]) if len(sys.argv) > 1 else 60
tally = {"exact": 0, "longer": 0, "missed": 0, "WRONG": 0}
n = 0
for line in open(os.path.join(ROOT, "bench", "data", "gauntlet_mates.txt")):
    _, side, plies, fen, moves = line.rstrip("\n").split("|")
    side, plies = int(side), int(plies)
    if side < 0 or plies < 7 or n >= want:
        continue
    b = pf.Board(fen)
    for u in moves.split():
        b.push_uci(u)
    pf.mate_tt_clear()
    r = pf.mate_scout(b, plies=plies, side=1, nodes=0)
    assert r["result"] == 1 and r["plies"] == plies
    b.push_uci(r["move"])
    pf.mate_tt_clear()
    c = pf.mate_scout(b, plies=plies - 1, side=-1, nodes=0)
    assert c["result"] == -1 and c["plies"] == plies - 1
    b.unmake()
    p = pf.mate_scout(b, plies=128, time_us=100, side=1, nodes=0)
    n += 1
    if p["result"] == 0:
        tally["missed"] += 1
    elif p["result"] < 0 or p["plies"] < plies:
        tally["WRONG"] += 1
    else:
        tally["exact" if p["plies"] == plies else "longer"] += 1
print("SCOUT_TTW", os.environ.get("SCOUT_TTW", "0"), n, "planted:", tally)
