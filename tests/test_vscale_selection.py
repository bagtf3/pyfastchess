"""vscale applies only at PUCT selection. Stored statistics stay raw; the
selection value is (vscale * network part + terminal part) / n_done, read
through tree.select_values(). Stub evals only, no GPU.

Each check works on one tree: changing vscale after the backups leaves the
stored statistics alone, so no two search trajectories are compared."""
import os
import sys

import numpy as np
import pytest

import pyfastchess as pf

sys.path.insert(0, os.path.dirname(__file__))
from search_harness import MID_FEN, START_FEN, run_search  # noqa: E402

# white to move: d7d8, d7c8, d7b7, d7a7 mate
MATE_W = "k7/3Q4/1K6/8/8/8/8/8 w - - 0 1"
WHITE_MATES = ("d7d8", "d7c8", "d7b7", "d7a7")
# black to move: d2d1 mates
MATE_B = "8/8/8/8/8/1k6/3q4/K7 b - - 0 1"
# white to move, no mate in one: c2b3 stalemates; quiet moves lead to mates
STALE = "8/8/8/8/8/8/2Q5/k2K4 w - - 0 1"
# black to move: every reply lets white mate, so each child mixes its own
# network eval with terminal results below it
MATED_NEXT = "k7/3Q4/1K5p/8/8/8/8/8 b - - 0 1"

PARAMS = dict(c_puct=2.0, sims_max=600, sims_min=300, dirichlet_eps=0.0, fpu_reduction=0.2,
              es_check_every=0, contempt_fight_c=0.0, tree_reuse=True, vscale_gate_q=0.0)
TOL = 1e-5


def search(fen, vscale, **over):
    return run_search(fen, dict(PARAMS, vscale=vscale, **over))


def stored(tree):
    """Every stored statistic the bindings expose for the root and its children."""
    r = tree.root()
    out = {"root": (r.N, r.n_done, r.p_win, r.p_draw, r.p_loss, r.W, r.Q, r.Q_eff)}
    for cd in tree.root_child_details():
        out[cd.uci] = (cd.N, cd.n_done, cd.win, cd.draw, cd.loss, cd.Q, cd.Q_eff, cd.Qema,
                       cd.Qdelta_sign, cd.Qmm, cd.visit_share)
    return out


def split(tree, key):
    """Network part A and terminal part T of a node's selection value, from
    two vscales: select = vscale * A + T."""
    v = {}
    for s in (0.25, 0.5):
        tree.set_params(vscale=s)
        v[s] = tree.select_values()[key]
    a = (v[0.5] - v[0.25]) / 0.25
    return a, v[0.5] - 0.5 * a


def q_of(tree, key):
    if key == "root":
        return tree.root().Q
    return next(cd.Q for cd in tree.root_child_details() if cd.uci == key)


def test_network_only_values_scale_and_raw_q_does_not():
    tree = search(START_FEN, 0.5, sims_max=300)
    for key, sel in tree.select_values().items():
        q = q_of(tree, key)
        assert sel == pytest.approx(0.5 * q, abs=TOL), key
    for cd in tree.root_child_details():
        if cd.n_done:
            assert cd.Q == pytest.approx(cd.win - cd.loss, abs=TOL)


@pytest.mark.parametrize("fen, mates, want", [(MATE_W, WHITE_MATES, 1.0),
                                              (MATE_B, ("d2d1",), -1.0)])
def test_terminal_results_keep_full_strength(fen, mates, want):
    tree = search(fen, 0.5)
    for s in (0.5, 0.1):
        tree.set_params(vscale=s)
        sel = tree.select_values()
        hit = [m for m in mates if m in sel]
        assert hit
        for m in hit:
            assert sel[m] == pytest.approx(want, abs=TOL)


def test_mixed_root_follows_the_formula():
    tree = search(MATE_W, 0.5)
    r = tree.root()
    a, t = split(tree, "root")
    # raw Q is the sum of both parts; the mates alone put a floor under T
    assert a + t == pytest.approx(r.Q, abs=TOL)
    mates = sum(cd.n_done for cd in tree.root_child_details()
                if cd.uci in WHITE_MATES)
    assert mates > 0 and t >= mates / r.n_done - TOL
    for s in (0.3, 0.7, 0.9):
        tree.set_params(vscale=s)
        assert tree.select_values()["root"] == pytest.approx(s * a + t, abs=TOL)


def test_draws_add_draw_mass_and_no_value():
    tree = search(STALE, 0.5)
    stale = next(cd for cd in tree.root_child_details() if cd.uci == "c2b3")
    assert stale.n_done > 0
    assert stale.draw == pytest.approx(1.0) and stale.Q == pytest.approx(0.0)
    assert tree.select_values()["c2b3"] == pytest.approx(0.0, abs=TOL)
    r = tree.root()
    assert r.p_draw >= stale.n_done - TOL


def test_changing_vscale_changes_selection_only():
    tree = search(MATE_W, 0.5)
    before, sel_before = stored(tree), tree.select_values()
    tree.set_params(vscale=0.8)
    after, sel_after = stored(tree), tree.select_values()
    assert before == after
    moved = [k for k in sel_before if abs(sel_before[k] - sel_after[k]) > TOL]
    assert "root" in moved
    tree.set_params(vscale=1.0)
    for key, sel in tree.select_values().items():
        assert sel == pytest.approx(q_of(tree, key), abs=TOL)


def test_reused_root_keeps_totals_and_split():
    tree = search(MATED_NEXT, 0.5)
    keep = None
    for cd in tree.root_child_details():
        if cd.n_done < 20:
            continue
        a, t = split(tree, cd.uci)
        if abs(t) > TOL and abs(a) > TOL:
            keep = (cd.uci, cd.n_done, cd.win, cd.draw, cd.loss, cd.Q, a, t)
            break
    assert keep is not None, "no child with mixed results; widen the search"
    uci, n_done, win, draw, loss, q, a, t = keep
    tree.set_params(vscale=0.5)
    assert tree.advance_root(uci)
    r = tree.root()
    assert r.n_done == n_done and r.Q == pytest.approx(q, abs=TOL)
    assert (r.p_win / n_done, r.p_draw / n_done, r.p_loss / n_done) == pytest.approx(
        (win, draw, loss), abs=TOL)
    a2, t2 = split(tree, "root")
    assert (a2, t2) == pytest.approx((a, t), abs=TOL)


def test_exports_and_controller_inputs_are_raw():
    tree = search(MID_FEN, 0.5)
    r = tree.root()
    assert r.Q == pytest.approx((r.p_win - r.p_loss) / r.n_done, abs=TOL)
    assert r.Q_eff == pytest.approx(r.Q, abs=TOL)
    details = tree.root_child_details()
    for cd in details:
        if cd.n_done:
            assert cd.Q == pytest.approx(cd.win - cd.loss, abs=TOL)
            assert cd.Q_eff == pytest.approx(cd.Q, abs=TOL)
    f = np.asarray(tree.search_check_in_features())
    stm = 1.0 if tree.root_stm == "w" else -1.0
    backed = r.p_win + r.p_draw + r.p_loss
    assert f[1] - f[3] == pytest.approx(stm * (r.p_win - r.p_loss) / backed, abs=1e-4)
    assert f[7] == pytest.approx(stm * details[0].Q, abs=1e-4)


def test_gate_applies_vscale_only_in_decided_positions():
    gate = dict(vscale_gate_q=0.9)
    quiet = search(START_FEN, 0.9, sims_max=300, **gate)
    assert abs(quiet.root().Q) <= 0.9 and quiet.active_vscale() == 1.0
    for key, sel in quiet.select_values().items():
        assert sel == pytest.approx(q_of(quiet, key), abs=TOL), key

    decided = search(MATED_NEXT, 0.9, **gate)
    assert abs(decided.root().Q) > 0.9 and decided.active_vscale() == pytest.approx(0.9)
    a, t = split(decided, "root")   # split sets vscale; the gate stays open
    decided.set_params(vscale=0.9)
    assert decided.select_values()["root"] == pytest.approx(0.9 * a + t, abs=TOL)

    decided.set_params(vscale_gate_q=0.0)
    assert quiet.get_params("vscale_gate_q")["vscale_gate_q"] == pytest.approx(0.9)
    assert decided.active_vscale() == pytest.approx(0.9)
