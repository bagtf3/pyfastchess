"""Stored tree statistics stay valid: boost and force counts never exceed a
child's visits (blocked descents give them back), and derived W/D/L never go
below zero on near-decided trees. Stub evals only, no GPU."""
import os
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from search_harness import MID_FEN, POLICY_DIM, START_FEN, run_search  # noqa: E402

# sharp positions: checks and captures for the boost to act on
TACTICAL_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5"
KQK_FEN = "k7/8/1K6/8/8/8/8/3Q4 w - - 0 1"
KRK_FEN = "k7/8/2K5/8/8/8/8/1R6 w - - 0 1"
MATE_B_FEN = "8/8/8/8/8/1k6/3q4/K7 b - - 0 1"

BASE = dict(c_puct=2.0, dirichlet_eps=0.0, fpu_reduction=0.2)
BOOST_FORCE = dict(BASE, sims_max=4000, sharp_boost=0.5, sharp_lo=0,
                   sharp_hi=100000, sharp_M=50.0)


def one_sided_infer(keys_np, enc_np):
    """Every leaf is a win-or-draw or a loss-or-draw, never all three. Under
    proven mates the true p_win or p_loss of a node is 0, so float drift in
    the derived W/D/L shows as negative."""
    n = len(keys_np)
    policy = np.zeros((n, POLICY_DIM), dtype=np.float32)
    wdl = np.zeros((n, 3), dtype=np.float32)
    enc = np.ascontiguousarray(enc_np)
    for i, k in enumerate(np.asarray(keys_np).tolist()):
        rng = np.random.default_rng([int(k) & 0xFFFFFFFF, zlib.crc32(enc[i].tobytes())])
        policy[i] = rng.normal(0.0, 1.0, POLICY_DIM)
        w = rng.uniform(0.3, 0.7)
        wdl[i] = (w, 1.0 - w, 0.0) if rng.random() < 0.5 else (0.0, 1.0 - w, w)
    return policy, wdl


@pytest.mark.parametrize("fen", [MID_FEN, TACTICAL_FEN])
@pytest.mark.parametrize("batch", [8, 64, 256])
def test_boost_counts_within_visits(fen, batch):
    tree = run_search(fen, BOOST_FORCE, batch=batch)
    details = tree.root_child_details()
    assert sum(cd.boosted_N for cd in details) > 0, "nothing boosted"
    for cd in details:
        assert cd.boosted_N >= 0, cd.uci
        assert cd.boosted_N <= cd.N, cd.uci
        assert 0 <= cd.n_done <= cd.N, cd.uci


@pytest.mark.parametrize("fen", [KQK_FEN, KRK_FEN, MATE_B_FEN])
@pytest.mark.parametrize("batch", [8, 64])
def test_wdl_never_negative_when_decided(fen, batch):
    params = dict(BASE, sims_max=20000)
    tree = run_search(fen, params, infer=one_sided_infer, batch=batch, max_iters=40000)
    r = tree.root()
    assert r.n_done >= 10000
    assert min(r.p_win, r.p_draw, r.p_loss) >= 0.0
    for cd in tree.root_child_details():
        if cd.n_done:
            assert min(cd.win, cd.draw, cd.loss) >= 0.0, cd.uci


def test_collect_results_as_tuple_matches_fields():
    import pyfastchess as fc
    b = fc.Board(TACTICAL_FEN)
    tree = fc.MCTSTree(b, dict(BASE, sims_max=200, sharp_boost=0.5,
                               sharp_lo=0, sharp_hi=1000, sharp_M=10.0))
    res = tree.collect_many_leaves(8, 1024)
    expected = (
        res.count_new, res.count_terminal, res.count_proven, res.count_cached,
        res.total_must_visit, res.total_blocked,
        res.total_skipped, res.total_pruned,
        res.total_puct, res.total_penalty,
        res.total_depth, res.total_sharp,
        res.total_scout, res.total_scout_found,
        res.total_scout_us, res.total_scout_nodes,
        res.total_scout_depth, res.total_scout_hit_ply,
        res.max_scout_hit_ply,
    )
    assert res.as_tuple() == expected
    assert len(res.as_tuple()) == 19


def test_mate_lock_toggle_disables_must_visit_and_penalty():
    import pyfastchess as fc
    # Mate-in-2 position where terminal backups trigger both must_visit and penalty
    fen = "k7/8/2K5/8/8/8/8/7R w - - 0 1"
    for mate_lock in (True, False):
        fc.priors_cache_clear()
        fc.raw_cache_clear()
        fc.mate_tt_clear()
        b = fc.Board(fen)
        tree = fc.MCTSTree(b, dict(BASE, sims_max=300, mate_lock=mate_lock))
        forest = fc.MCTSForest()
        forest.add_tree(tree)
        mv = pen = 0
        for _ in range(80):
            res = tree.collect_many_leaves(8, 1024)
            mv += res.total_must_visit
            pen += res.total_penalty
            keys, enc = forest.get_all_leaf_rows()
            if len(keys):
                pol, wdl = one_sided_infer(keys, enc)
                fc.raw_cache_bulk_insert_np(keys, wdl, pol)
                forest.resolve_all_inflight()
            if tree.root().N >= 300:
                break
        if mate_lock:
            assert mv > 0 or pen > 0
        else:
            assert mv == 0 and pen == 0
