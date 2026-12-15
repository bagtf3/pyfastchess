"""Deterministic search driver for tests: a stub eval keyed by zobrist and
the encoded tokens (no network, no GPU) and a forest loop shaped like
self-play's."""
import zlib

import numpy as np
import pyfastchess as pf

POLICY_DIM = 1858
HISTORY_K = 6
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MID_FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 9"
KPK_FEN = "k7/8/8/8/8/4P3/4K3/8 w - - 0 1"


def hashed_infer(keys_np, enc_np):
    """WDL and policy logits from a hash of each leaf's key and its encoded
    row, so every run of the same search sees the same evals and a wrong
    encoding changes them."""
    n = len(keys_np)
    policy = np.zeros((n, POLICY_DIM), dtype=np.float32)
    wdl = np.zeros((n, 3), dtype=np.float32)
    enc = np.ascontiguousarray(enc_np)
    for i, k in enumerate(np.asarray(keys_np).tolist()):
        rng = np.random.default_rng([int(k) & 0xFFFFFFFF, zlib.crc32(enc[i].tobytes())])
        policy[i] = rng.normal(0.0, 1.0, POLICY_DIM)
        w, l = rng.uniform(0.05, 0.6, 2)
        d = max(0.0, 1.0 - w - l)
        s = w + d + l
        wdl[i] = (w / s, d / s, l / s)
    return policy, wdl


def run_search(fen, params, infer=hashed_infer, batch=8, max_iters=5000, tree=None):
    """Search one position until the tree trips or stops making progress.
    Returns the tree (left out of any forest)."""
    if tree is None:
        pf.priors_cache_clear()
        pf.raw_cache_clear()
        pf.mate_tt_clear()
        tree = pf.MCTSTree(pf.Board(fen), **params)
    forest = pf.MCTSForest()
    forest.add_tree(tree)
    for _ in range(max_iters):
        forest.resolve_all_inflight()
        if tree.es_tripped:
            break
        res = tree.collect_many_leaves(batch, 1024)
        got = res.count_new + res.count_cached + res.count_terminal
        keys_np, enc_np = forest.get_all_history_tokens()
        if len(keys_np):
            res_nn = infer(keys_np, enc_np)
            if len(res_nn) == 3:
                policy, wdl, mch = res_nn
                pf.raw_cache_bulk_insert_np(keys_np, wdl, policy, mch)
            else:
                policy, wdl = res_nn
                pf.raw_cache_bulk_insert_np(keys_np, wdl, policy)
        if got == 0 and not tree.es_tripped and not len(keys_np):
            break
    forest.resolve_all_inflight()
    forest.pop_tree(tree)
    return tree


def root_summary(tree):
    """{uci: (N, n_done, Q)} for every visited root child, plus root N."""
    out = {cd.uci: (int(cd.N), int(cd.n_done), float(cd.Q))
           for cd in tree.root_child_details()}
    return out, int(tree.root().N)


# the golden cases: (name, fen, params). No noise, so every run is identical.
BASE = dict(c_puct=2.0, sims_max=1200, dirichlet_eps=0.0,
            pruning_factor=1.2, fpu_reduction=0.2)
GOLDEN_CASES = [
    ("start_es_off", START_FEN, BASE),
    ("mid_es_off", MID_FEN, BASE),
    ("kpk_es_off", KPK_FEN, dict(BASE, sims_max=800)),
]
