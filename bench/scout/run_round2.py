"""Reruns the recorded results: the variants use the SCOUT_REF_LEAF,
SCOUT_REF_CHECK and SCOUT_CLOCK_EVERY flags, which exist only at commit
4e5c66d (git checkout 4e5c66d -- src bench), not in later sources.

Round 2: clock every 32 vs 64, and finish_depth, at live settings.

    python bench/scout/run_round2.py [--reps N] [--iso US] [--seed S]

Uses the builds run_bench.py makes plus build/fast_c64 (CLOCK_EVERY=64).
Equivalence first (finish off, node-capped, no clock: fast and fast_c64 must
match base call for call), then interleaved shuffled perf runs:
  fast 60 us | fast_c64 60 us | fast --iso us (equal time to fast_c64) |
  fast 60 us + finish_depth
on both sets, warm (game) and cold TT. Each run is a fresh process.
Results go to bench/scout/results/<stamp>_round2/.
"""
import argparse
import datetime
import itertools
import os
import random
import statistics
import sys

from run_bench import HERE, POS, MATES, exe, parse, sh

SETS = {"all": (POS, 4), "mates": (MATES, 1)}
CONDS = [("game", 0), ("cold", 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--iso", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    configs = [("fast", 60, 0), ("fast_c64", 60, 0), ("fast", a.iso, 0),
               ("fast", 60, 1)]

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    res = os.path.join(HERE, "results", stamp + "_round2")
    os.makedirs(os.path.join(res, "check"))
    log = open(os.path.join(res, "raw.txt"), "w")

    def run(args):
        out = sh(args).strip().splitlines()[-1]
        log.write(out + "\n")
        log.flush()
        return parse(out)[1]

    md = [f"# Mate scout round 2 {stamp}", "",
          f"reps {a.reps}, shuffle seed {a.seed}, iso time {a.iso} us", ""]
    ok = True
    md += ["### Equivalence (finish off, node-capped, no clock)", "",
           "| nodes | tt | variant | calls | proofs | hash | vs base |",
           "|---|---|---|---|---|---|---|"]
    for tt in ("cold", "game"):
        texts = {}
        for v in ("base", "fast", "fast_c64"):
            f = os.path.join(res, "check", f"{v}_2000_{tt}.txt")
            d = run([exe(v), "check", POS, f, "2000", tt, "1"])
            texts[v] = open(f).read()
            same = texts[v] == texts["base"]
            ok &= same
            md.append(f"| 2000 | {tt} | {v} | {d['calls']} | {d['proofs']} | "
                      f"{d['hash']} | {'identical' if same else 'DIFF'} |")
    md.append("")
    print("equivalence", "OK" if ok else "FAILED", flush=True)

    rng = random.Random(a.seed)
    got = {}
    for rep in range(a.reps):
        jobs = list(itertools.product(SETS, CONDS, configs))
        rng.shuffle(jobs)
        for ps, (tt, flush), (v, t, fin) in jobs:
            path, fstride = SETS[ps]
            stride = str(fstride) if flush else "1"
            d = run([exe(v), "perf", path, str(t), "0", tt, str(flush), stride,
                     str(fin)])
            got.setdefault((ps, tt, flush, v, t, fin), []).append(d)
        print("rep", rep + 1, "done", flush=True)

    def med(ds, k, fmt):
        xs = [float(d[k]) for d in ds]
        return (f"{fmt.format(statistics.median(xs))} "
                f"[{fmt.format(min(xs))}..{fmt.format(max(xs))}]")

    cols = ["set", "tt", "flush", "config", "calls", "proofs", "mean depth",
            "nodes/us", "mean us", "p99 us", "max us", "finished", "finish nodes",
            "finish proofs", "finished mean us", "finished max us"]
    md += ["### Live settings (32 plies, no node cap)", "",
           "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for ps, (tt, flush), (v, t, fin) in itertools.product(SETS, CONDS, configs):
        ds = got[(ps, tt, flush, v, t, fin)]
        name = f"{v} {t}us" + (" finish" if fin else "")
        md.append("| " + " | ".join([
            ps, tt, str(flush), name, ds[0]["calls"],
            med(ds, "proofs", "{:.0f}"), med(ds, "mean_depth", "{:.3f}"),
            med(ds, "nodes_per_us", "{:.3f}"), med(ds, "mean_us", "{:.2f}"),
            med(ds, "p99_us", "{:.1f}"), med(ds, "max_us", "{:.0f}"),
            med(ds, "finished", "{:.0f}"), med(ds, "finish_nodes", "{:.0f}"),
            med(ds, "finish_proofs", "{:.0f}"),
            med(ds, "finished_mean_us", "{:.1f}"),
            med(ds, "finished_max_us", "{:.0f}")]) + " |")
    md += ["", "Cells are median [min..max] over reps. Raw lines: raw.txt."]
    open(os.path.join(res, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("results:", res)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
