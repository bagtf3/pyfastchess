"""The scout inside the real MCTS: replays the last plies of won selfplay games,
one search per ply, the tree dropped and the MateTT kept between moves as in
selfplay. CPU only: a stand-in for the network knows who won (WDL and MCH) and
gives noisy priors, so every build sees the same games and evals.
Usage: mcts_games.py <games.json> <shard> <shards> <out.json> [sims] [verify]
verify = 1 replays every proof; long_ counts are mates over 9 plies.
Uses the private build in build/pkg (see private_tests.py)."""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(ROOT, "build", "pkg", "pyfastchess")
sys.meta_path = [f for f in sys.meta_path if not type(f).__name__.startswith("ScikitBuild")]
sys.path[:0] = [os.path.dirname(PKG), os.path.join(ROOT, "tests")]
import chess
import numpy as np
import pyfastchess as pf
import pyfastchess._core as core

assert os.path.abspath(core.__file__).startswith(PKG), core.__file__

src, shard, shards, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sims = int(sys.argv[5]) if len(sys.argv) > 5 else 400
do_verify = len(sys.argv) > 6 and sys.argv[6] == "1"
BLACK_TO_MOVE = 6 * 64 + 6 + 1
pool = np.random.default_rng(7).normal(0.0, 1.5, (4096, 1858)).astype(np.float32)
params = dict(c_puct=1.5, fpu_reduction=0.2, sims_max=sims, dirichlet_eps=0.0,
              sticky_bounds=True, scout_mch_gate=0.12, mch_lambda=0.5,
              scout_plies=128, scout_time_us=100, cache_priors_start=200)


def infer(keys, enc, winner_white):
    keys = np.asarray(keys)
    policy = pool[(keys % 4096).astype(np.int64)]
    black = np.asarray(enc).reshape(len(keys), -1)[:, BLACK_TO_MOVE] == 1
    stm_wins = black != winner_white
    noise = ((keys >> np.uint64(20)) % np.uint64(1000)).astype(np.float32) / 1000
    strong = 0.75 + 0.2 * noise
    wdl = np.empty((len(keys), 3), np.float32)
    wdl[:, 1] = (1 - strong) * 0.8
    wdl[:, 0] = np.where(stm_wins, strong, (1 - strong) * 0.2)
    wdl[:, 2] = np.where(stm_wins, (1 - strong) * 0.2, strong)
    mch = np.where(stm_wins, 1, -1).astype(np.float32) * (0.25 + 0.4 * noise)
    return policy, wdl, mch


def search(tree, winner_white):
    forest = pf.MCTSForest()
    forest.add_tree(tree)
    while True:
        forest.resolve_all_inflight()
        r = tree.root()
        if tree.es_tripped or r.lo == r.hi:
            break
        res = tree.collect_many_leaves(8, 1024)
        keys, enc = forest.get_all_history_tokens()
        if len(keys):
            policy, wdl, mch = infer(keys, enc, winner_white)
            pf.raw_cache_bulk_insert_np(keys, wdl, policy, mch)
        elif res.count_new + res.count_cached + res.count_terminal == 0:
            break
    forest.resolve_all_inflight()
    forest.pop_tree(tree)


def sound(b, uci_history, fen, root, cap=100000):
    """Every defender reply played out in python-chess; None = gave up after
    cap moves."""
    from test_mate_scout import Verifier
    cb = chess.Board(fen)
    for u in uci_history:
        cb.push_uci(u)
    v = Verifier(cb, b, dict(nodes=20000, plies=root.end_plies))
    v.hint_left = 0

    class Stop(Exception):
        pass

    push = v.push

    def capped(u):
        if v.nodes > cap:
            raise Stop
        push(u)

    v.push = capped
    winner = root.lo == (1 if cb.turn else -1)
    try:
        return v.attack(root.end_plies, root.proof_move) if winner else v.defend(root.end_plies)
    except Stop:
        return None


rows = []
checks = {n + k: 0 for n in ("", "long_") for k in ("sound", "unsound", "gave_up")}
t0 = time.time()
for g in json.load(open(src))[shard::shards]:
    pf.priors_cache_clear()
    pf.raw_cache_clear()
    b = pf.Board(g["fen"])
    for u in g["moves"][:g["start"]]:
        b.push_uci(u)
    tree = pf.MCTSTree(b, **params)
    tree.set_leaf_encoding("xc0h") if hasattr(tree, "set_leaf_encoding") and False else None
    prev = {}
    for i in range(g["start"], len(g["moves"]) - 4):
        search(tree, g["white_won"])
        r = tree.root()
        s = dict(tree.get_scout_stats())
        d = {k: s[k] - prev.get(k, 0) for k in s}
        prev = s
        proven = r.lo == r.hi and r.lo != 0
        rows.append([g["id"], i, int(proven), int(r.end_plies) if proven else 0, int(r.N),
                     d["calls"], d["wins"] + d["losses"], d["ms"],
                     int(r.lo) * (1 if g["white_won"] else -1) if proven else 0])
        if proven and do_verify:
            vb = pf.Board(g["fen"])
            for u in g["moves"][:i]:
                vb.push_uci(u)
            ok = sound(vb, g["moves"][:i], g["fen"], r)
            verdict = "gave_up" if ok is None else "sound" if ok else "unsound"
            checks[("long_" if r.end_plies > 9 else "") + verdict] += 1
            if ok is False:
                print("UNSOUND", g["id"], i, r.end_plies, flush=True)
        tree.advance_root(g["moves"][i])
        tree.reset_early_stop()
json.dump({"rows": rows, "checks": checks, "s": time.time() - t0}, open(out, "w"))
