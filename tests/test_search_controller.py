"""Search controller in C++: controller-off behaviour, model parity, check-in
features, the stop / lock / extension rules, the play-order tie-break and
validation. Stub evals only, no GPU.

Needs an exported two-head controller (xerces export_controller); set
PYFASTCHESS_CTRL_DIR to its .ctrl directory or rely on the default path.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import pyfastchess as pf

sys.path.insert(0, os.path.dirname(__file__))
from search_harness import (GOLDEN_CASES, MID_FEN, START_FEN, hashed_infer,  # noqa: E402
                            root_summary, run_search)

CTRL_DIR = os.environ.get(
    "PYFASTCHESS_CTRL_DIR",
    "D:/Data/chessbot_data/experiments/collections/ctrl_selfplay_m137_20261228/"
    "controller_M_two_head_1024_log.ctrl")
GOLDEN = os.path.join(os.path.dirname(__file__), "data", "golden_search.json")

pytestmark = pytest.mark.skipif(not os.path.isdir(CTRL_DIR), reason="no exported controller")

# controller on; agreement can't fire and locks are never extended unless a
# test turns them on
CTRL = dict(c_puct=2.0, sims_max=1000, dirichlet_eps=0.0, fpu_reduction=0.2,
            ctrl_enable=True, ctrl_record=True, ctrl_s_thresh=1.01,
            ctrl_ext_sims=0)
# every lock is extended (any D, any quality)
EXTEND_ALWAYS = dict(ctrl_ext_sims=500, ctrl_ext_d_max=2.0, ctrl_ext_slope=0.0)


@pytest.fixture(scope="module", autouse=True)
def model():
    return pf.load_search_controller(CTRL_DIR)


def search(fen=MID_FEN, infer=hashed_infer, **over):
    params = dict(CTRL, **over)
    return run_search(fen, params, infer=infer), params


# MID_FEN with a root policy that puts nearly all its mass on one move, so
# visits pile onto it and the lock fires well before sims_max
DOMINANT = "e1e2"


def dominant_infer(keys_np, enc_np):
    b = pf.Board(MID_FEN)
    root_key, idx = int(b.cache_key()), int(b.moves_to_indices([DOMINANT])[0])
    pol, wdl = hashed_infer(keys_np, enc_np)
    for i, k in enumerate(np.asarray(keys_np).tolist()):
        if int(k) == root_key:
            pol[i, idx] = 12.0
    return pol, wdl


def rules(tree):
    return [pf.CTRL_RULES[int(r)] for r in tree.get_ctrl_record()["rule"]]


def test_controller_off_matches_golden():
    with open(GOLDEN) as f:
        gold = json.load(f)
    for name, fen, params in GOLDEN_CASES:
        tree = run_search(fen, params)
        children, root_n = root_summary(tree)
        got = json.loads(json.dumps({"root_n": root_n, "stop": tree.es_stop_reason,
                                     "children": children}))
        assert got == gold[name], name


def test_model_parity_with_pytorch():
    fx = np.load(os.path.join(CTRL_DIR, "parity.npz"))
    for i, n in enumerate(fx["lengths"]):
        got = pf.controller_run(fx["context"][i], fx["checkins"][i, :n])
        want = 1.0 / (1.0 + np.exp(-fx["logits"][i, :n]))
        np.testing.assert_allclose(got, want, atol=1e-4)


def stepwise(tree, on_return, sims_max):
    """Drive one leaf at a time so two drivers make the same descents."""
    forest = pf.MCTSForest()
    forest.add_tree(tree)
    for _ in range(20 * sims_max):
        forest.resolve_all_inflight()
        if tree.es_tripped:
            break
        on_return(tree)
        keys, enc = forest.get_all_history_tokens()
        if len(keys):
            pol, wdl = hashed_infer(keys, enc)
            pf.raw_cache_bulk_insert_np(keys, wdl, pol)
    forest.resolve_all_inflight()
    forest.pop_tree(tree)
    return tree


def test_check_in_features_match_python_boundaries():
    sims_max = 800
    # A: the C++ hook, returning at every check-in (it may stop early on a lock)
    pf.priors_cache_clear(); pf.raw_cache_clear()
    a = pf.MCTSTree(pf.Board(MID_FEN), **dict(CTRL, sims_max=sims_max, checkin_break=True))
    stepwise(a, lambda t: t.collect_many_leaves(1, 0), sims_max)
    rec = a.get_ctrl_record()

    # B: no controller; Python lands on each boundary, as the collector does
    pf.priors_cache_clear(); pf.raw_cache_clear()
    b = pf.MCTSTree(pf.Board(MID_FEN), c_puct=2.0, sims_max=sims_max,
                    dirichlet_eps=0.0, fpu_reduction=0.2)
    b.reset_early_stop()
    state = {"boundary": 100, "rows": []}

    def python_boundary(t):
        left = state["boundary"] - t.root().N
        t.collect_many_leaves(1, left)
        if t.root().N == state["boundary"]:
            state["rows"].append(t.search_check_in_features())
            state["boundary"] += 100

    stepwise(b, python_boundary, sims_max)
    n = len(rec["root_n"])
    want = np.array(state["rows"][:n], np.float32)
    assert n >= 3 and list(rec["root_n"]) == [100 * (i + 1) for i in range(n)]
    np.testing.assert_array_equal(rec["features"], want.astype(np.float16))


def test_agreement_stops_at_the_earliest_stop():
    tree, _ = search(ctrl_s_thresh=0.0, ctrl_q_thresh=0.0)
    rec = tree.get_ctrl_record()
    assert tree.es_stop_reason == "ctrl" and tree.root().N >= 300
    assert rec["leader"][-1] == rec["leader"][-2]
    if len(set(rec["leader"])) == 1:
        assert tree.root().N == 300   # the streak built from check-in 100


def test_no_stop_below_ctrl_min_stop():
    tree, _ = search(ctrl_s_thresh=0.0, ctrl_q_thresh=0.0, ctrl_min_stop=600)
    assert tree.es_stop_reason == "ctrl" and tree.root().N >= 600


def test_sims_max_rounds_up_to_a_check_in_and_the_earliest_stop():
    tree = pf.MCTSTree(pf.Board(START_FEN), **dict(CTRL, sims_max=1234))
    assert tree.get_params("sims_max")["sims_max"] == 1300
    tree.set_params(sims_max=150)
    assert tree.get_params("sims_max")["sims_max"] == 300


def test_lock_is_accepted_and_exact():
    tree, p = search(infer=dominant_infer, sims_max=4000, pruning_factor=1.0)
    n = tree.root().N
    assert tree.es_stop_reason == "lock" and n % 100 == 0 and n < p["sims_max"]
    d = tree.root_child_details()
    assert d[0].uci == DOMINANT
    assert d[0].N - d[1].N > p["sims_max"] - n


def test_check_in_at_sims_max_is_a_lock_decision():
    tree, _ = search(sims_max=300)
    assert tree.root().N == 300 and tree.es_stop_reason == "lock"


def test_extensions_stop_at_the_end_of_ctrl_ext_q0():
    for fen in (MID_FEN, START_FEN):
        for n in (1, 2, 3):
            tree, p = search(fen, sims_max=600, ctrl_ext_q0=[2.0] * n, **EXTEND_ALWAYS)
            assert rules(tree).count("extend") == n
            assert tree.get_ctrl_summary()["ext"] == n
            assert tree.get_params("sims_max")["sims_max"] >= p["sims_max"] + n * 500
            assert tree.es_stop_reason == "lock"


def test_empty_ctrl_ext_q0_never_extends():
    tree, _ = search(sims_max=600, ctrl_ext_q0=[], **EXTEND_ALWAYS)
    assert tree.es_stop_reason == "lock" and "extend" not in rules(tree)
    assert tree.get_ctrl_summary()["ext"] == 0
    assert tree.get_ctrl_summary()["rb"] == 0


def test_each_extension_reads_its_own_ctrl_ext_q0_entry():
    # quality is in [0, 1]: a 2.0 entry rejects every lock, a -1.0 entry none
    for q0, extends in (([2.0, -1.0, 2.0], 1), ([2.0, 2.0, -1.0], 2),
                        ([-1.0, 2.0, 2.0], 0)):
        tree, _ = search(sims_max=600, ctrl_ext_q0=q0, **EXTEND_ALWAYS)
        assert rules(tree).count("extend") == extends, q0
        assert tree.get_ctrl_summary()["ext"] == extends, q0
        assert tree.es_stop_reason == "lock"


def test_rebuild_starts_over_then_extends():
    tree, p = search(sims_max=600, ctrl_ext_q0=[2.0], ctrl_ext_rebuilds=1, **EXTEND_ALWAYS)
    assert tree.es_stop_reason == "rebuild" and rules(tree)[-1] == "rebuild"
    first_n = tree.root().N
    leader = tree.best()[0]
    s = tree.get_ctrl_summary()
    assert s["rb"] == 1 and s["rb_rejected"] == leader and s["ext"] == 0
    tree.rebuild_root()
    assert tree.root().N == 0 and not tree.es_tripped
    assert tree.get_ctrl_record()["rule"].size == 0
    tree = run_search(None, None, tree=tree)
    s = tree.get_ctrl_summary()
    # the rebuilt tree's first rejection extends; one rebuild per move
    assert s["rb"] == 1 and s["rb_sims"] == first_n and s["rb_rejected"] == leader
    assert rules(tree).count("extend") == 1 and "rebuild" not in rules(tree)
    assert tree.es_stop_reason == "lock"
    tree.reset_early_stop()
    s = tree.get_ctrl_summary()
    assert s["rb"] == 0 and s["rb_sims"] == 0 and s["rb_rejected"] == ""


def test_rebuild_at_deadline():
    tree, p = search(sims_max=2000, ctrl_ext_rebuilds=1, ctrl_rebuild_deadline=300,
                     ctrl_ext_q0=[-1.0])
    assert tree.es_stop_reason == "rebuild" and tree.root().N == 300
    leader = tree.best()[0]
    tree.rebuild_root()
    tree = run_search(None, None, tree=tree)
    s = tree.get_ctrl_summary()
    assert s["rb"] == 1 and s["rb_sims"] == 300 and s["rb_rejected"] == leader
    assert "rebuild" not in rules(tree) and tree.es_stop_reason == "lock"


def test_rebuild_at_lock():
    # no rejections and no deadline: only an accepted lock can rebuild
    tree, p = search(sims_max=300, ctrl_ext_rebuilds=1, ctrl_rebuild_deadline=0,
                     ctrl_ext_q0=[-1.0])
    assert tree.es_stop_reason == "lock" and tree.get_ctrl_summary()["rb"] == 0
    tree, p = search(sims_max=300, ctrl_ext_rebuilds=1, ctrl_rebuild_deadline=0,
                     ctrl_ext_q0=[-1.0], ctrl_rebuild_lock=True)
    assert tree.es_stop_reason == "rebuild" and tree.root().N == 300
    leader = tree.best()[0]
    tree.rebuild_root()
    tree = run_search(None, None, tree=tree)
    s = tree.get_ctrl_summary()
    assert s["rb"] == 1 and s["rb_sims"] == 300 and s["rb_rejected"] == leader
    assert "rebuild" not in rules(tree) and tree.es_stop_reason == "lock"


def test_lock_follows_root_pruning():
    """Pruning shrinks the lead a lock needs, so it locks sooner, at a lead
    the unpruned rule would not accept."""
    plain, p = search(infer=dominant_infer, sims_max=4000, pruning_factor=1.0)
    tree, _ = search(infer=dominant_infer, sims_max=4000, pruning_factor=1.5)
    n = tree.root().N
    assert tree.es_stop_reason == plain.es_stop_reason == "lock"
    assert n < plain.root().N < p["sims_max"]
    d = tree.root_child_details()
    remaining = p["sims_max"] - n
    assert remaining / 1.5 < d[0].N - d[1].N <= remaining


def test_one_leader_everywhere():
    """Visit ties go to STM Q (W / n_done), then visit share, prior, list
    order; details[0], best() and the check-in leader all agree."""
    tree, _ = search(START_FEN, sims_max=1000)
    d = tree.root_child_details()
    stm = 1.0 if tree.root_stm == "w" else -1.0
    for x, y in zip(d, d[1:]):
        assert x.N >= y.N
        if x.N == y.N and x.n_done > 0 and y.n_done > 0:
            assert stm * x.Q >= stm * y.Q
    assert tree.best()[0] == d[0].uci == tree.get_ctrl_record()["leader"][-1]


def test_checkin_break_never_runs_past_a_check_in():
    """A call can also end early on a blocked descent; what checkin_break
    guarantees is that no call carries on past a check-in boundary."""
    pf.priors_cache_clear(); pf.raw_cache_clear()
    tree = pf.MCTSTree(pf.Board(START_FEN), **dict(CTRL, checkin_break=True))
    forest = pf.MCTSForest()
    forest.add_tree(tree)
    landed = 0
    for _ in range(5000):
        forest.resolve_all_inflight()
        if tree.es_tripped:
            break
        before = tree.root().N
        tree.collect_many_leaves(100000, 0)
        after = tree.root().N
        assert after <= (before // 100 + 1) * 100
        landed += after > before and after % 100 == 0
        keys, enc = forest.get_all_history_tokens()
        if len(keys):
            pol, wdl = hashed_infer(keys, enc)
            pf.raw_cache_bulk_insert_np(keys, wdl, pol)
    forest.pop_tree(tree)
    assert tree.es_tripped
    assert landed == tree.root().N // 100


def test_check_ins_start_over_after_advance_root():
    """advance_root starts a fresh root, so the next move's check-ins count
    from zero again."""
    tree, _ = search(sims_max=900)
    tree.advance_root(tree.best()[0])
    assert tree.root().N == 0
    tree.set_params(sims_max=500)
    tree.reset_early_stop()
    tree = run_search(None, None, tree=tree)
    rec = tree.get_ctrl_record()
    assert len(rec["root_n"]) > 0
    assert list(rec["root_n"]) == [100 * (i + 1) for i in range(len(rec["root_n"]))]
    # v4 log1p check-in count and leader_run / checkins fraction
    for k, rn in enumerate(rec["root_n"]):
        expected_ck = min(np.log1p((rn / 100) / 40.0), 3.0)
        assert np.isclose(float(rec["features"][k, 0]), expected_ck, atol=5e-4)
        lr = float(rec["features"][k, 50])
        assert 0.0 < lr <= 1.0 + 1e-6


def test_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="ctrl_agree_consec"):
        pf.MCTSTree(pf.Board(START_FEN), ctrl_enable=True, ctrl_agree_consec=0)
    bad = tmp_path / "bad.ctrl"
    shutil.copytree(CTRL_DIR, bad)
    meta = json.loads((bad / "meta.json").read_text())
    meta["checkin_names"] = meta["checkin_names"][:-1] + ["not_a_feature"]
    (bad / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="checkin_names"):
        pf.load_search_controller(str(bad))
    bad_ver = tmp_path / "bad_ver.ctrl"
    shutil.copytree(CTRL_DIR, bad_ver)
    m2 = json.loads((bad_ver / "meta.json").read_text())
    m2["feature_version"] = "context48-v1/checkin64-v3"
    (bad_ver / "meta.json").write_text(json.dumps(m2))
    with pytest.raises(ValueError, match="feature_version"):
        pf.load_search_controller(str(bad_ver))


def test_ctrl_enable_without_a_model_is_refused():
    # a fresh process, where no model has been loaded
    code = ("import pyfastchess as pf\n"
            "try:\n"
            "    pf.MCTSTree(pf.Board(), ctrl_enable=True)\n"
            "except ValueError as e:\n"
            "    print('refused:', e)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert "refused" in out.stdout and "load_search_controller" in out.stdout


def test_extension_widens_pruning_until_the_next_move():
    tree, _ = search(sims_max=600, pruning_factor=1.1, **EXTEND_ALWAYS)
    assert "extend" in rules(tree)
    assert tree.get_params("pruning_factor")["pruning_factor"] == pytest.approx(0.5)
    # the next move: Python's advance sets the move params, then resets
    tree.advance_root(tree.best()[0])
    tree.set_params(sims_max=600)
    assert tree.get_params("pruning_factor")["pruning_factor"] == pytest.approx(0.5)
    tree.reset_early_stop()
    assert tree.get_params("pruning_factor")["pruning_factor"] == pytest.approx(1.1)
    tree.reset_early_stop()
    assert tree.get_params("pruning_factor")["pruning_factor"] == pytest.approx(1.1)


def test_pruning_left_alone_without_an_extension():
    tree, _ = search(pruning_factor=1.1)
    assert "extend" not in rules(tree)
    assert tree.get_params("pruning_factor")["pruning_factor"] == pytest.approx(1.1)
