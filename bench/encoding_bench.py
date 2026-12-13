"""Leaf encoders across the Python barrier, the way the looper drives them.

    python bench/encoding_bench.py <positions> [reps] [sims]

GAMES_AT_ONCE game lines run at once on one forest. Each pass, as the looper
does it: resolve_all_inflight, then collect_many_leaves on each tree (mbs
schedule by root visits) until MACRO leaves, then one forest gather into
numpy, then a fake NN into the raw cache. A tree that trips at sims_max
advances along its game line; a finished line takes the next one. Fake NN
time is excluded. Timed until the encoded batch is a numpy array in Python.

Encodings: xc0h (get_all_history_tokens), lc0 (get_all_lc0_features, trees
write no descent rows), xc0h_atk and xc0bpa (get_all_leaf_rows)."""
import sys
import time
from collections import deque

import numpy as np
import pyfastchess as pfc

GAMES_AT_ONCE = 96
MACRO = 384
MBS_SCHEDULE = ((2400, 16), (800, 8), (100, 4), (0, 2))


def load_lines(path):
    lines, cur = [], None
    for raw in open(path):
        tag, rest = raw[:1], raw[2:].strip()
        if tag == "G":
            cur = {"fen": rest, "moves": [], "plies": []}
            lines.append(cur)
        elif tag == "M":
            cur["moves"] = rest.split()
        elif tag == "P":
            cur["plies"] = [int(p) for p in rest.split()]
    return lines


def mbs_for(tree):
    n = tree.root().N
    return next(m for v, m in MBS_SCHEDULE if n >= v)


class Line:
    def __init__(self, g, params, enc):
        self.g, self.params, self.enc = g, params, enc
        self.i = 0
        self.tree = self.new_tree(g["plies"][0])

    def new_tree(self, ply):
        b = pfc.Board(self.g["fen"])
        for m in self.g["moves"][:ply]:
            b.push_uci(m)
        t = pfc.MCTSTree(b, self.params)
        t.set_leaf_encoding(self.enc)
        return t

    def next_search(self):
        """Advance to the next ply; False when the line is done."""
        g, ply = self.g, self.g["plies"][self.i]
        self.i += 1
        if self.i >= len(g["plies"]) or ply >= len(g["moves"]):
            return False
        nxt = g["plies"][self.i]
        if nxt == ply + 1:
            self.tree.advance_root(g["moves"][ply])
        else:
            self.tree = self.new_tree(nxt)
        self.tree.reset_early_stop()
        return True


def run(lines, name, params, rep):
    pfc.priors_cache_clear()
    pfc.raw_cache_clear()
    pfc.mate_tt_clear()
    forest = pfc.MCTSForest()
    enc = {"xc0h": pfc.LEAF_XC0H, "lc0": pfc.LEAF_NONE,
           "xc0h_atk": pfc.LEAF_XC0HA, "xc0bpa": pfc.LEAF_XC0BPA}[name]
    gather = {"xc0h": forest.get_all_history_tokens,
              "lc0": forest.get_all_lc0_features}.get(name, forest.get_all_leaf_rows)

    rng = np.random.default_rng(rep)
    pol = rng.random((MACRO * 4, 1858), dtype=np.float32) * 4
    wdl = rng.dirichlet((1, 1, 1), MACRO * 4).astype(np.float32)

    todo = deque(lines)
    active = []

    def refill():
        while len(active) < GAMES_AT_ONCE and todo:
            ln = Line(todo.popleft(), params, enc)
            forest.add_tree(ln.tree)
            active.append(ln)

    refill()
    t_collect = t_gather = t_resolve = t_nn = 0.0
    leaves = nbytes = calls = 0
    t_start = time.perf_counter()
    while active:
        t0 = time.perf_counter()
        forest.resolve_all_inflight()
        t1 = time.perf_counter()
        t_resolve += t1 - t0
        filled = 0
        for ln in list(active):
            t = ln.tree
            if t.es_tripped:
                forest.pop_tree(t)
                if ln.next_search():
                    forest.add_tree(ln.tree)
                else:
                    active.remove(ln)
                    continue
            res = t.collect_many_leaves(min(mbs_for(t), MACRO - filled))
            filled += res.count_new
            if filled >= MACRO:
                break
        t2 = time.perf_counter()
        t_collect += t2 - t1
        keys, arr = gather()
        t3 = time.perf_counter()
        t_gather += t3 - t2
        calls += 1
        B = len(keys)
        if B:
            leaves += B
            nbytes += arr.nbytes
            for s in range(0, B, MACRO * 4):
                k = keys[s:s + MACRO * 4]
                pfc.raw_cache_bulk_insert_np(k, wdl[:len(k)], pol[:len(k)])
        refill()
        t_nn += time.perf_counter() - t3
    wall = time.perf_counter() - t_start - t_nn
    return {"wall": wall, "collect": t_collect, "gather": t_gather,
            "resolve": t_resolve, "leaves": leaves, "bytes": nbytes, "calls": calls,
            "row_shape": arr.shape[1:], "dtype": str(arr.dtype)}


def main():
    lines = load_lines(sys.argv[1])
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    sims = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    params = {"sims_max": sims, "dirichlet_eps": 0.0, "sharp_boost": 0.05,
              "tree_reuse": False}
    npos = sum(len(g["plies"]) for g in lines)
    print(f"lines={len(lines)} positions={npos} sims={sims} games_at_once={GAMES_AT_ONCE} "
          f"macro={MACRO}")
    print("rep encoding wall_s collect_us_per_leaf gather_us_per_leaf "
          "collect_plus_gather_us_per_leaf leaves bytes_per_leaf row dtype gathers")
    names = ["xc0h", "lc0", "xc0h_atk", "xc0bpa"]
    for rep in range(reps):
        for j in range(len(names)):
            name = names[(j + rep) % len(names)]
            r = run(lines, name, params, rep)
            n = max(r["leaves"], 1)
            print(f"{rep} {name} {r['wall']:.3f} {1e6 * r['collect'] / n:.3f} "
                  f"{1e6 * r['gather'] / n:.3f} "
                  f"{1e6 * (r['collect'] + r['gather']) / n:.3f} {r['leaves']} "
                  f"{r['bytes'] / n:.0f} {r['row_shape']} {r['dtype']} {r['calls']}",
                  flush=True)


if __name__ == "__main__":
    main()
