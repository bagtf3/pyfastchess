"""Next-gen pyfastchess tests: 128 B MCTSNode & FlatEntry layouts, MCH plumbing
and backup, Q + MCH selection (max +/-2.0), terminal & proven mate overrides,
MCH scout trigger, and tree-level RootChildStats. CPU-only, stub evals."""
import os
import sys

import numpy as np
import pytest

import pyfastchess as pf

sys.path.insert(0, os.path.dirname(__file__))
from search_harness import MID_FEN, POLICY_DIM, START_FEN, hashed_infer, run_search  # noqa: E402

# White to move: d7d8, d7c8, d7b7, d7a7 mate in 1
MATE_W = "k7/3Q4/1K6/8/8/8/8/8 w - - 0 1"
WHITE_MATES = ("d7d8", "d7c8", "d7b7", "d7a7")
# Black to move: d2d1 mates in 1
MATE_B = "8/8/8/8/8/1k6/3q4/K7 b - - 0 1"
# White to move: c2b3 stalemates
STALE = "8/8/8/8/8/8/2Q5/k2K4 w - - 0 1"
# White Kc6 Rh1, black Ka8: Kb6 Kb8 Rh8# (mate in 2)
KC6 = "k7/8/2K5/8/8/8/8/7R w - - 0 80"
# Black to move middlegame
BLACK_FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R b KQ - 0 9"

PARAMS = dict(c_puct=2.0, sims_max=600, dirichlet_eps=0.0, fpu_reduction=0.2,
              contempt_fight_c=0.0)
TOL = 2e-3  # f16 rounding tolerance for NN values


def test_struct_layouts_128_bytes():
    assert pf.SIZEOF_MCTS_NODE == 128
    assert pf.SIZEOF_FLAT_ENTRY == 128
    assert pf.SIZEOF_CHILD_ENTRY == 32
    assert pf.SIZEOF_NODE_STATS == 20
    assert pf.FLAT_K == 35
    assert pf.FLAT_TOP == 5
    assert pf.FLAT_EMPTY_IDX == 255


def test_vscale_and_qmm_removed():
    for removed in ("vscale", "vscale_gate_q", "qmm_force", "qmm_gate", "qmm_min_visits"):
        with pytest.raises(KeyError):
            pf.MCTSTree(pf.Board(START_FEN), **{removed: 1})
    assert not hasattr(pf.MCTSTree, "active_vscale")


@pytest.mark.parametrize("fen, stm_mch, want_white_mch", [
    (START_FEN,  0.6,  0.6),
    (BLACK_FEN,  0.6, -0.6),
    (BLACK_FEN, -0.5,  0.5),
])
def test_mch_stm_flip_and_flat_cache_roundtrip(fen, stm_mch, want_white_mch):
    def infer_const_mch(keys_np, enc_np):
        pol, wdl = hashed_infer(keys_np, enc_np)
        mch = np.full(len(keys_np), stm_mch, dtype=np.float32)
        return pol, wdl, mch

    # First tree resolves from NN and writes to FlatCache
    t1 = run_search(fen, dict(PARAMS, sims_max=1), infer=infer_const_mch, batch=1)
    r1 = t1.root()
    assert r1.nn_mch == pytest.approx(want_white_mch, abs=TOL)
    assert r1.nn_mch_stm == pytest.approx(stm_mch, abs=TOL)
    assert r1.mch == pytest.approx(want_white_mch, abs=TOL)
    em = t1.emulate_nn_result()
    assert em["mch"] == pytest.approx(want_white_mch, abs=TOL)

    # Second tree expands root from FlatCache (no NN calls)
    nn_calls = []

    def fail_if_called(keys_np, enc_np):
        nn_calls.append(len(keys_np))
        return infer_const_mch(keys_np, enc_np)

    t2 = pf.MCTSTree(pf.Board(fen), **dict(PARAMS, sims_max=1))
    run_search(fen, dict(PARAMS, sims_max=1), infer=fail_if_called, batch=1, tree=t2)
    assert nn_calls == []
    r2 = t2.root()
    assert r2.nn_mch == pytest.approx(want_white_mch, abs=TOL)
    assert r2.mch == pytest.approx(want_white_mch, abs=TOL)
    assert r2.nn_wdl_white == pytest.approx(r1.nn_wdl_white, abs=TOL)


def test_select_values_equals_q_plus_mch():
    def infer_with_mch(keys_np, enc_np):
        pol, wdl = hashed_infer(keys_np, enc_np)
        # Non-zero varying STM-POV MCH
        mch = np.clip((wdl[:, 0] - wdl[:, 2]) * 0.8, -1.0, 1.0).astype(np.float32)
        return pol, wdl, mch

    tree = run_search(MID_FEN, PARAMS, infer=infer_with_mch)
    r = tree.root()
    sel = tree.select_values()
    assert sel["root"] == pytest.approx(r.Q + r.mch, abs=1e-5)
    assert r.Q == pytest.approx((r.p_win - r.p_loss) / r.n_done, abs=1e-5)
    for cd in tree.root_child_details():
        if cd.n_done > 0:
            assert sel[cd.uci] == pytest.approx(cd.Q + cd.mch, abs=1e-5)
            assert cd.Q == pytest.approx(cd.win - cd.loss, abs=1e-5)


@pytest.mark.parametrize("fen, mates, want_q, want_mch, want_sel", [
    (MATE_W, WHITE_MATES,                        1.0,  1.0,  2.0),
    (MATE_B, ("d2d1", "d2c1", "d2b2", "d2a2"),  -1.0, -1.0, -2.0),
])
def test_terminal_mates_override_wdl_and_mch_to_2(fen, mates, want_q, want_mch, want_sel):
    def uniform_infer(keys_np, enc_np):
        n = len(keys_np)
        pol = np.zeros((n, POLICY_DIM), dtype=np.float32)
        wdl = np.tile(np.array([0.3, 0.4, 0.3], dtype=np.float32), (n, 1))
        mch = np.zeros(n, dtype=np.float32)
        return pol, wdl, mch

    tree = run_search(fen, dict(PARAMS, sims_max=100, pruning_factor=0.0), infer=uniform_infer, batch=1)
    sel = tree.select_values()
    details = {cd.uci: cd for cd in tree.root_child_details()}
    hit = [m for m in mates if m in sel]
    assert hit
    for m in hit:
        cd = details[m]
        assert cd.Q == pytest.approx(want_q, abs=1e-5)
        assert cd.mch == pytest.approx(want_mch, abs=1e-5)
        assert sel[m] == pytest.approx(want_sel, abs=1e-5)
        if want_q > 0:
            assert (cd.win, cd.draw, cd.loss) == pytest.approx((1.0, 0.0, 0.0), abs=1e-5)
        else:
            assert (cd.win, cd.draw, cd.loss) == pytest.approx((0.0, 0.0, 1.0), abs=1e-5)


def test_terminal_stalemate_overrides_wdl_and_mch_to_0():
    tree = run_search(STALE, PARAMS)
    stale = next(cd for cd in tree.root_child_details() if cd.uci == "c2b3")
    assert stale.n_done > 0
    assert (stale.win, stale.draw, stale.loss) == pytest.approx((0.0, 1.0, 0.0), abs=1e-5)
    assert stale.Q == pytest.approx(0.0, abs=1e-5)
    assert stale.mch == pytest.approx(0.0, abs=1e-5)
    assert tree.select_values()["c2b3"] == pytest.approx(0.0, abs=1e-5)


def test_proven_mate_overrides_wdl_and_mch():
    """With sticky_bounds, a mate-scout proven child backs up exact WDL=(1,0,0)
    and MCH=+1.0 (select_q = +2.0), ignoring neutral NN predictions."""
    def neutral_infer(keys_np, enc_np):
        n = len(keys_np)
        pol = np.zeros((n, POLICY_DIM), dtype=np.float32)
        wdl = np.tile(np.array([0.3, 0.4, 0.3], dtype=np.float32), (n, 1))
        mch = np.zeros(n, dtype=np.float32)
        return pol, wdl, mch

    params = dict(PARAMS, sims_max=300, sticky_bounds=True, scout_mch_gate=0.0, scout_plies=2)
    tree = run_search(KC6, params, infer=neutral_infer)
    root = tree.root()
    assert root.lo == root.hi == 1 and root.end_plies == 3
    kid = {cd.uci: cd for cd in tree.root_child_details()}[root.proof_move]
    assert kid.n_done > 0
    assert kid.Q == pytest.approx(1.0, abs=1e-5)
    assert kid.mch == pytest.approx(1.0, abs=1e-5)
    assert (kid.win, kid.draw, kid.loss) == pytest.approx((1.0, 0.0, 0.0), abs=1e-5)
    assert tree.select_values()[root.proof_move] == pytest.approx(2.0, abs=1e-5)


def test_mch_steers_selection_when_q_tied():
    """When all moves have identical Q and uniform priors, PUCT steers visits
    heavily toward the child with high white-POV MCH (Q + MCH up to 2.0)."""
    b = pf.Board(START_FEN)
    b.push_uci("e2e4")
    e2e4_key = int(b.cache_key())  # black to move
    e2e4_reply_keys = set()        # white to move (depth 2 under e2e4)
    for reply in b.legal_moves():
        b.push_uci(reply)
        e2e4_reply_keys.add(int(b.cache_key()))
        b.unmake()

    def mch_bias_infer(keys_np, enc_np):
        n = len(keys_np)
        pol = np.zeros((n, POLICY_DIM), dtype=np.float32)
        # Neutral WDL (Q = 0.0) everywhere so MCH alone decides selection
        wdl = np.tile(np.array([0.3, 0.4, 0.3], dtype=np.float32), (n, 1))
        mch = np.zeros(n, dtype=np.float32)
        for i, k in enumerate(keys_np.tolist()):
            ki = int(k)
            if ki == e2e4_key:
                # Black to move: STM-POV -0.9 => white-POV +0.9
                mch[i] = -0.9
            elif ki in e2e4_reply_keys:
                # White to move: STM-POV +0.9 => white-POV +0.9
                mch[i] = 0.9
        return pol, wdl, mch

    params = dict(c_puct=1.5, sims_max=100, dirichlet_eps=0.0,
                  fpu_reduction=0.2, prior_uniform_eps=0.0, prior_clip_max=1.0)
    tree = run_search(START_FEN, params, infer=mch_bias_infer, batch=1)
    details = tree.root_child_details()
    assert details[0].uci == "e2e4"
    assert details[0].N > 3 * details[1].N
    assert details[0].mch > 0.2
    assert tree.select_values()["e2e4"] == pytest.approx(details[0].Q + details[0].mch, abs=1e-5)


def test_scout_mch_gate_triggers_on_high_mch():
    """Scout triggers solely on |parent_mch| >= scout_mch_gate (default 0.12)."""
    assert pf.SearchParams().scout_mch_gate == pytest.approx(0.12, abs=1e-6)

    def make_infer(mch_val):
        def _infer(keys_np, enc_np):
            n = len(keys_np)
            pol = np.zeros((n, POLICY_DIM), dtype=np.float32)
            # High |Q| = 0.9 to verify |Q| alone does NOT open the gate
            wdl = np.tile(np.array([0.95, 0.0, 0.05], dtype=np.float32), (n, 1))
            mch = np.full(n, mch_val, dtype=np.float32)
            return pol, wdl, mch
        return _infer

    # Below default 0.12 gate: only root is scouted (calls == 1) even with |Q| = 0.9
    p_def = dict(PARAMS, sims_max=40, scout_plies=2, scout_nodes=1000)
    t_low = run_search(MID_FEN, p_def, infer=make_infer(0.05), batch=1)
    assert t_low.get_scout_stats()["calls"] == 1

    # At/above default 0.12 gate (both positive and negative MCH): opens gate
    t_pos = run_search(MID_FEN, p_def, infer=make_infer(0.20), batch=1)
    assert t_pos.get_scout_stats()["calls"] > 5
    t_neg = run_search(MID_FEN, p_def, infer=make_infer(-0.20), batch=1)
    assert t_neg.get_scout_stats()["calls"] > 5


def test_root_child_stats_lifecycle():
    """RootChildStats (Qema, Qdelta_sign, visit_share, last_visit, boosted_N)
    track cleanly across search, advance_root, and rebuild_root."""
    params = dict(PARAMS, sims_max=300, sharp_boost=0.5, sharp_lo=0, sharp_hi=1000, sharp_M=50.0)
    tree = run_search(MID_FEN, params, batch=4)
    det = tree.root_child_details()
    assert det[0].N > 0
    assert det[0].visit_share > 0.0
    assert det[0].last_visit > 0
    assert abs(det[0].Qema) <= 1.0 + 1e-5
    assert sum(cd.boosted_N for cd in det) > 0

    best_mv = tree.best()[0]
    assert tree.advance_root(best_mv)
    tree.reset_early_stop()
    assert tree.root().N == 0
    run_search(None, None, tree=tree, batch=4)
    det2 = tree.root_child_details()
    assert det2[0].N > 0 and det2[0].visit_share > 0.0

    tree.rebuild_root()
    assert tree.root().N == 0
    run_search(None, None, tree=tree, batch=4)
    det3 = tree.root_child_details()
    assert det3[0].N > 0 and det3[0].visit_share > 0.0


def test_flat_cache_move_sig_roundtrip():
    """FlatCache stores and returns move_sig alongside nn_mch."""
    c = pf.FlatCache(64)
    c.insert(12345, (0.6, 0.2, 0.2), [0, 1, 2], [0.5, 0.3, 0.2], mch=0.45, move_sig=0xBEEF)
    e = c.lookup(12345)
    assert e is not None
    assert e["move_sig"] == 0xBEEF
    assert e["nn_mch"] == pytest.approx(0.45, abs=2e-3)
    assert e["nn_wdl"] == pytest.approx((0.6, 0.2, 0.2), abs=2e-3)

