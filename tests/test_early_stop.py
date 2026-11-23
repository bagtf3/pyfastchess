"""The "full" budget stop and reset_early_stop, without the search controller.

Pure pyfastchess-level tests: build a tree, drive collect_many_leaves with a
deterministic stub eval (no chessbot dependency), and check es_stop_reason.
"""
import numpy as np
import pyfastchess as pf

POLICY_DIM = 1858
HISTORY_K = 6
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def root_child_zobrists(fen):
    """uci -> zobrist for every legal move at `fen`, via clone()+push_uci()."""
    b = pf.Board(fen)
    out = {}
    for mv in b.legal_moves():
        child = b.clone()
        child.push_uci(mv)
        out[mv] = child.hash()
    return out


def make_stub_infer(value_by_zobrist, default_wdl=(0.34, 0.33, 0.33)):
    """policy is always uniform (zero logits); WDL comes from a lookup table
    keyed by zobrist, falling back to a neutral default elsewhere in the tree.
    """
    default = np.array(default_wdl, dtype=np.float32)

    def infer(keys_np, enc_np):
        n = len(keys_np)
        policy = np.zeros((n, POLICY_DIM), dtype=np.float32)
        wdl = np.tile(default, (n, 1)).astype(np.float32)
        for i, k in enumerate(keys_np.tolist()):
            if k in value_by_zobrist:
                wdl[i] = value_by_zobrist[k]
        return policy, wdl

    return infer


def run_search(fen, infer_fn, sim_budget=4000, batch=8, max_fastpath=1024,
               max_iters=2000):
    pf.priors_cache_clear()
    pf.raw_cache_clear()

    board = pf.Board(fen)
    tree = pf.MCTSTree(
        board,
        c_puct=2.25, sims_max=sim_budget, pruning_factor=1.2,
        prior_uniform_eps=0.001, prior_clip_max=0.65,
    )
    forest = pf.MCTSForest()
    forest.add_tree(tree)

    sims = 0
    for _ in range(max_iters):
        forest.resolve_all_inflight()
        if tree.es_tripped:
            break
        res = tree.collect_many_leaves(batch, max_fastpath)
        got = res.count_new + res.count_cached + res.count_terminal
        if got == 0 and not tree.es_tripped:
            break
        sims += got

        keys_np, enc_np = forest.get_all_history_tokens(HISTORY_K)
        if len(keys_np):
            policy, wdl = infer_fn(keys_np, enc_np)
            pf.raw_cache_bulk_insert_np(keys_np, wdl, policy)

    forest.pop_tree(tree)
    return tree, sims


def test_full_fires_at_sims_max():
    tree, sims = run_search(START_FEN, make_stub_infer({}), sim_budget=600)

    assert tree.es_tripped
    assert tree.es_stop_reason == "full"
    assert sims >= 600


def test_reset_early_stop_clears_state():
    zobrists = root_child_zobrists(START_FEN)
    values = {zobrists["e2e4"]: (0.02, 0.08, 0.9)}

    tree, _ = run_search(START_FEN, make_stub_infer(values), sim_budget=600)
    assert tree.es_tripped

    tree.reset_early_stop()
    assert tree.es_tripped is False
    assert tree.es_stop_reason == ""
