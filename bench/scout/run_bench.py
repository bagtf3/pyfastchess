"""Reruns the recorded results: the variants use the SCOUT_REF_LEAF,
SCOUT_REF_CHECK and SCOUT_CLOCK_EVERY flags, which exist only at commit
4e5c66d (git checkout 4e5c66d -- src bench), not in later sources.

Mate scout A/B bench: build, equivalence check, interleaved timing.

    python bench/scout/run_bench.py [--reps N] [--base SHA] [--skip-build]

Builds scout_bench for each variant (base = the committed scout at --base,
the rest from the working tree with fast paths toggled), runs `check` on every
variant and compares the per-call output with base, then runs `perf` in
interleaved, shuffled order (rep x condition x variant). Everything goes to
bench/scout/results/<stamp>/: raw.txt (every output line), check/*.txt and
summary.md. Run with selfplay stopped: timings are void otherwise.
"""
import argparse
import datetime
import io
import itertools
import os
import platform
import random
import statistics
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
POS = os.path.join(ROOT, "bench", "data", "sp13_positions.txt")
# make_mate_positions.py: run91 positions where base proves a mate under a
# 20k node cap
MATES = os.path.join(ROOT, "bench", "data", "run91_mate_positions.txt")
SETS = {"all": (POS, 4), "mates": (MATES, 1)}  # name -> (file, flush stride)
BUILD = os.path.join(HERE, "build")

# name -> cmake -D flags; base builds from the --base commit
VARIANTS = {
    "base": [],
    "ref": ["-DREF_LEAF=ON", "-DREF_CHECK=ON"],
    "leaf": ["-DREF_CHECK=ON"],
    "check": ["-DREF_LEAF=ON"],
    "fast": [],
    "fast_c128": ["-DCLOCK_EVERY=128"],
    "fast_c512": ["-DCLOCK_EVERY=512"],
}
# fixed work: same trees in every variant, so time is the only difference
THROUGHPUT = ["base", "leaf", "check", "fast"]
LIVE = ["base", "fast", "fast_c128", "fast_c512"]
CONDS = [("game", 0), ("cold", 0), ("game", 1), ("cold", 1)]
CHECKS = [(2000, "cold", 1), (2000, "game", 1), (20000, "cold", 4), (20000, "game", 4)]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def exe(name):
    return os.path.join(BUILD, name, "Release", "scout_bench.exe")


def build(base_sha):
    src = os.path.join(BUILD, "base_src")
    if not os.path.isdir(src):
        tar = subprocess.run(["git", "-C", ROOT, "archive", "--format=tar", base_sha,
                              "src", "vendor"], check=True, capture_output=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(src)
    for name, flags in VARIANTS.items():
        root = src if name == "base" else ROOT
        out = os.path.join(BUILD, name)
        sh(["cmake", "-S", HERE, "-B", out, f"-DPFC_ROOT={root}",
            f"-DVARIANT={name}"] + flags)
        sh(["cmake", "--build", out, "--config", "Release"])
        print("built", name, flush=True)


def parse(line):
    head, *kv = line.split()
    return head, dict(p.split("=", 1) for p in kv)


def run(args, log):
    out = sh(args).strip().splitlines()[-1]
    log.write(out + "\n")
    log.flush()
    return parse(out)[1]


def num(d, k):
    return float(d[k])


def table(rows, cols, title):
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |",
             "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines + [""]


def spread(xs, fmt):
    return f"{fmt.format(statistics.median(xs))} [{fmt.format(min(xs))}..{fmt.format(max(xs))}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--base", default="6593d7c")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    if not a.skip_build:
        build(a.base)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    res = os.path.join(HERE, "results", stamp)
    os.makedirs(os.path.join(res, "check"))
    log = open(os.path.join(res, "raw.txt"), "w")
    head = sh(["git", "-C", ROOT, "rev-parse", "HEAD"]).strip()
    diff = sh(["git", "-C", ROOT, "diff", "--stat"]).strip()
    log.write(f"# head={head} base={a.base} reps={a.reps} seed={a.seed} "
              f"machine={platform.processor()}\n# working tree diff:\n")
    log.write("".join(f"#   {l}\n" for l in diff.splitlines()))

    md = [f"# Mate scout bench {stamp}", "",
          f"- HEAD `{head[:7]}` + working tree; base = `{a.base}`",
          f"- positions: `bench/data/sp13_positions.txt`; reps {a.reps}, "
          f"shuffle seed {a.seed}", f"- machine: {platform.processor()}", ""]

    # equivalence: node-capped, no clock, so output must match base exactly
    rows, ok = [], True
    for nodes, tt, stride in CHECKS:
        files = {}
        for name in VARIANTS:
            if name.startswith("fast_c"):
                continue
            f = os.path.join(res, "check", f"{name}_{nodes}_{tt}.txt")
            d = run([exe(name), "check", POS, f, str(nodes), tt, str(stride)], log)
            files[name] = (open(f).read(), d)
        ref_text, ref_d = files["base"]
        for name, (text, d) in files.items():
            same = text == ref_text
            ok &= same
            rows.append([nodes, tt, stride, name, d["calls"], d["proofs"],
                         d["total_nodes"], d["hash"], "identical" if same else "DIFF"])
    md += table(rows, ["nodes", "tt", "stride", "variant", "calls", "proofs",
                       "total_nodes", "hash", "vs base"],
                "Equivalence (node-capped, no clock; per-call result, plies, move, "
                "nodes, depth)")
    print("equivalence", "OK" if ok else "FAILED", flush=True)

    rng = random.Random(a.seed)
    thr, live = {}, {}
    for rep in range(a.reps):
        for tt, flush in CONDS:
            jobs = [("thr", "all", v) for v in THROUGHPUT]
            jobs += [("live", ps, v) for ps in SETS for v in LIVE]
            rng.shuffle(jobs)
            for kind, ps, v in jobs:
                if kind == "thr":
                    d = run([exe(v), "perf", POS, "0", "2000", tt, str(flush), "4"], log)
                    thr.setdefault((tt, flush, v), []).append(d)
                else:
                    path, fstride = SETS[ps]
                    stride = str(fstride) if flush else "1"
                    d = run([exe(v), "perf", path, "60", "0", tt, str(flush), stride],
                            log)
                    live.setdefault((ps, tt, flush, v), []).append(d)
        print("rep", rep + 1, "done", flush=True)

    rows = []
    for tt, flush in CONDS:
        base = statistics.median(num(d, "total_us") for d in thr[(tt, flush, "base")])
        for v in THROUGHPUT:
            ds = thr[(tt, flush, v)]
            t = [num(d, "total_us") / 1e3 for d in ds]
            npu = [num(d, "nodes_per_us") for d in ds]
            rows.append([tt, flush, v, ds[0]["total_nodes"], spread(t, "{:.1f}"),
                         spread(npu, "{:.3f}"),
                         f"{base / 1e3 / statistics.median(t):.3f}x"])
    md += table(rows, ["tt", "flush", "variant", "nodes", "ms [min..max]",
                       "nodes/us [min..max]", "speed vs base"],
                "Throughput: 2000-node cap, no clock, every 4th position (same "
                "trees in every variant)")

    rows = []
    for ps, (tt, flush), v in itertools.product(SETS, CONDS, LIVE):
        ds = live[(ps, tt, flush, v)]
        rows.append([ps, tt, flush, v, ds[0]["calls"],
                     spread([num(d, "proofs") for d in ds], "{:.0f}"),
                     spread([num(d, "mean_depth") for d in ds], "{:.3f}"),
                     spread([num(d, "nodes_per_us") for d in ds], "{:.3f}"),
                     spread([num(d, "mean_us") for d in ds], "{:.2f}"),
                     spread([num(d, "p99_us") for d in ds], "{:.1f}"),
                     spread([num(d, "max_us") for d in ds], "{:.0f}")])
    md += table(rows, ["set", "tt", "flush", "variant", "calls", "proofs",
                       "mean depth", "nodes/us", "mean us", "p99 us", "max us"],
                "Live settings: 60 us, no node cap, 32 plies (set all, flush "
                "runs: every 4th position)")
    md += ["Cells are median [min..max] over reps. Raw lines: raw.txt."]
    open(os.path.join(res, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("results:", res)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
