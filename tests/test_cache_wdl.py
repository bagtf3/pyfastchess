"""Cache WDL blend: search results EMA'd into priors-cache entries, white-POV."""
import pyfastchess as pf

from search_harness import BASE, MID_FEN, run_search

# MID_FEN with black to move
BLACK_FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R b KQ - 0 9"
ON = dict(BASE, sims_max=100, sims_min=1, update_cache_wdl_every=100,
          update_cache_wdl_ema_span=4)
ALPHA = 2.0 / (4 + 1)


def mean_white(node):
    n = node.n_done
    return node.p_win / n, node.p_draw / n, node.p_loss / n


def check_one_write(fen):
    tree = run_search(fen, ON, batch=1)
    root = tree.root()
    assert root.n_done == 100
    nn, blend, n = pf.priors_cache_wdl(root.zobrist)
    assert n == 100
    assert tree.cache_wdl_stats() == (1, 1)
    # the node keeps its raw NN WDL; the cache keeps it too
    assert all(abs(a - b) < 1e-6 for a, b in zip(root.nn_wdl_white, nn))
    search = mean_white(root)
    for b, v, s in zip(blend, nn, search):
        assert abs(b - (v + ALPHA * (s - v))) < 2e-3   # fp16 storage
    return tree, nn, blend


def test_blend_white_root():
    check_one_write(MID_FEN)


def test_blend_black_root():
    check_one_write(BLACK_FEN)


def test_blend_is_read_and_n_guards():
    for fen in (MID_FEN, BLACK_FEN):
        _, nn, blend = check_one_write(fen)
        # caches kept: the root's first backup is the blend, node value is raw
        t2 = pf.MCTSTree(pf.Board(fen), **dict(ON, sims_max=1))
        run_search(fen, ON, batch=1, tree=t2)
        root = t2.root()
        assert abs(root.Q - (blend[0] - blend[2])) < 1e-6
        assert all(abs(a - b) < 1e-6 for a, b in zip(root.nn_wdl_white, nn))
        # a second 100-visit search may not overwrite the n=100 write
        t3 = pf.MCTSTree(pf.Board(fen), **ON)
        run_search(fen, ON, batch=1, tree=t3)
        assert t3.cache_wdl_stats() == (1, 0)
        assert pf.priors_cache_wdl(t3.root().zobrist)[1] == blend


def test_cache_hit_expands_like_nn_result():
    # the root of the first tree is expanded from an NN result, the second
    # tree's from the priors-cache entry that result wrote
    for fen, params in ((MID_FEN, ON), (BLACK_FEN, dict(ON, prior_clip_max=0.2))):
        r1 = run_search(fen, dict(params, sims_max=1), batch=1).root()
        t2 = pf.MCTSTree(pf.Board(fen), **dict(params, sims_max=1))
        r2 = run_search(fen, params, batch=1, tree=t2).root()
        assert r1.legal_moves == r2.legal_moves
        assert r1.priors() == r2.priors()
        assert r1.nn_wdl_white == r2.nn_wdl_white
        assert abs(sum(r1.priors().values()) - 1.0) < 1e-2


def test_off_writes_nothing():
    tree = run_search(MID_FEN, dict(ON, update_cache_wdl_every=0), batch=1)
    nn, blend, n = pf.priors_cache_wdl(tree.root().zobrist)
    assert n == 0 and blend == nn
    assert tree.cache_wdl_stats() == (0, 0)
