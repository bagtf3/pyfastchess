"""One-sided mate scout (ScoutLimits.side) vs two-sided.

    python bench/scout/run_side.py [--reps N] [--skip-build]

1. gate: side 0 on all of sp13, 2000 nodes, cold TT, no clock, must give the
   recorded two-sided hash (results/20261222_091138, base build).
2. truth: two-sided, no clock, 20k node cap on the run91 mate set; each
   position's proof sign is its class (+1 STM mates, -1 STM gets mated).
3. perf, every run its own process, shuffled, N reps:
   mates: side 0 | truth | wrong, at 60 and 100 us, cold and game TT
   sp13 every 8th position: side 0 | rand, at 60 and 100 us, cold TT
Wrong-sign sensitivity is the exact mix of the truth and wrong runs:
proofs(p) = (1 - p) * proofs(truth) + p * proofs(wrong), the same for time.
Results go to bench/scout/results/<stamp>_side/.
"""
import argparse
import datetime
import itertools
import os
import random
import statistics
import sys
import time

from run_bench import HERE, ROOT, POS, MATES, parse, sh

GATE_HASH = "ae5e8d9ed4369730"
EXE = os.path.join(HERE, "build", "side", "Release", "scout_bench.exe")
TRUTH = os.path.join(HERE, "build", "truth_run91_mates.txt")
TIMES = (60, 100)
RATES = (0.01, 0.02, 0.05, 0.10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()

    if not a.skip_build:
        out = os.path.join(HERE, "build", "side")
        sh(["cmake", "-S", HERE, "-B", out, f"-DPFC_ROOT={ROOT}", "-DVARIANT=side"])
        sh(["cmake", "--build", out, "--config", "Release"])
        print("built", flush=True)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    res = os.path.join(HERE, "results", stamp + "_side")
    os.makedirs(res)
    log = open(os.path.join(res, "raw.txt"), "w")

    def run(args):
        line = sh([EXE] + args).strip().splitlines()[-1]
        log.write(line + "\n")
        log.flush()
        return parse(line)[1]

    t0 = time.time()
    gate = run(["check", POS, os.path.join(res, "gate_side0.txt"), "2000", "cold"])
    gate_ok = gate["hash"] == GATE_HASH
    t_gate = time.time() - t0
    print("gate", "OK" if gate_ok else "FAILED", f"{t_gate:.1f}s", flush=True)

    run(["check", MATES, TRUTH, "20000", "cold"])
    cls = [int(line.split()[2]) for line in open(TRUTH)]
    n_p, n_m, n_z = cls.count(1), cls.count(-1), cls.count(0)

    t1 = time.time()
    jobs = [("mates", s, t, tt) for s in ("0", "truth", "wrong") for t in TIMES
            for tt in ("cold", "game")]
    jobs += [("sp13", s, t, "cold") for s in ("0", "rand:7") for t in TIMES]
    rng = random.Random(a.seed)
    got = {}
    for _ in range(a.reps):
        rng.shuffle(jobs)
        for job in jobs:
            ps, side, t, tt = job
            if ps == "mates":
                args = ["perf", MATES, str(t), "0", tt, "0", "1", side, TRUTH]
            else:
                args = ["perf", POS, str(t), "0", tt, "0", "8", side]
            got.setdefault(job, []).append(run(args))
    t_perf = time.time() - t1

    def m(job, key):
        return statistics.median(float(d[key]) for d in got[job])

    bad = sum(int(d["sign_bad"]) + int(d["plies_bad"])
              for ds in got.values() for d in ds)
    md = [f"# One-sided scout {stamp}", "",
          f"- gate (side 0 == recorded two-sided, sp13, 2000 nodes, cold): "
          f"{'identical' if gate_ok else 'DIFF'} ({gate['hash']}), {t_gate:.1f} s",
          f"- truth (two-sided, no clock, 20k nodes): {len(cls)} mate positions, "
          f"{n_p} STM mates (+1), {n_m} STM mated (-1), {n_z} unproven",
          f"- perf: {len(jobs)} runs x {a.reps} reps in {t_perf:.1f} s; cells are "
          f"medians", f"- soundness: sign_bad + plies_bad over every run = {bad}",
          ""]

    md += ["### Mate set: proofs and mean us per call, by true class", "",
           "| time | tt | class | calls | proofs 2-sided | proofs right | "
           "proofs wrong | us 2-sided | us right | us wrong |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for t, tt in itertools.product(TIMES, ("cold", "game")):
        for c, name in (("p", "+1 STM mates"), ("m", "-1 STM mated")):
            jb, jt, jw = (("mates", s, t, tt) for s in ("0", "truth", "wrong"))
            calls = m(jb, f"{c}_calls")
            md.append(f"| {t} | {tt} | {name} | {calls:.0f} | "
                      f"{m(jb, f'{c}_proofs'):.0f} | {m(jt, f'{c}_proofs'):.0f} | "
                      f"{m(jw, f'{c}_proofs'):.0f} | "
                      f"{m(jb, f'{c}_us') / calls:.1f} | "
                      f"{m(jt, f'{c}_us') / calls:.1f} | "
                      f"{m(jw, f'{c}_us') / calls:.1f} |")
    md.append("")

    md += ["### Mate set: wrong-sign sensitivity (exact mix of right and wrong "
           "runs)", "",
           "| time | tt | 2-sided proofs | " +
           " | ".join(f"proofs @{r:.0%}" for r in RATES) +
           " | break-even wrong rate | 2-sided us | " +
           " | ".join(f"us @{r:.0%}" for r in RATES) + " |",
           "|---|---|---|" + "---|" * len(RATES) + "---|---|" + "---|" * len(RATES)]
    for t, tt in itertools.product(TIMES, ("cold", "game")):
        jb, jt, jw = (("mates", s, t, tt) for s in ("0", "truth", "wrong"))
        pb, pt, pw = m(jb, "proofs"), m(jt, "proofs"), m(jw, "proofs")
        ub, ut, uw = m(jb, "mean_us"), m(jt, "mean_us"), m(jw, "mean_us")
        be = (pt - pb) / (pt - pw) if pt > pw else float("nan")
        md.append(f"| {t} | {tt} | {pb:.0f} | " +
                  " | ".join(f"{(1 - r) * pt + r * pw:.1f}" for r in RATES) +
                  f" | {be:.1%} | {ub:.1f} | " +
                  " | ".join(f"{(1 - r) * ut + r * uw:.1f}" for r in RATES) + " |")
    md.append("")

    md += ["### sp13 every 8th position (mostly no mate): random sign stands in "
           "for mch", "",
           "| time | side | calls | proofs | mean us | p99 us | nodes/us | "
           "mean depth |", "|---|---|---|---|---|---|---|---|"]
    for t in TIMES:
        for side in ("0", "rand:7"):
            j = ("sp13", side, t, "cold")
            md.append(f"| {t} | {'2-sided' if side == '0' else 'one-sided, random'}"
                      f" | {m(j, 'calls'):.0f} | {m(j, 'proofs'):.0f} | "
                      f"{m(j, 'mean_us'):.1f} | {m(j, 'p99_us'):.1f} | "
                      f"{m(j, 'nodes_per_us'):.3f} | {m(j, 'mean_depth'):.3f} |")
    md += ["", "mean depth: one-sided searches step 2 plies per iteration, so its "
           "depth is not comparable to two-sided. Raw lines: raw.txt."]
    open(os.path.join(res, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("results:", res)
    return 0 if gate_ok and bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
