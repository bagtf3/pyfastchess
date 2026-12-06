"""Cache priors override: a search's top-4 visit shares, set in the priors cache
when its most-visited move differs from the top raw prior, blended into the
priors of nodes later expanded from that entry."""
import pyfastchess as pf

from search_harness import BASE, MID_FEN, START_FEN, run_search

BLACK_FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R b KQ - 0 9"
# bare priors, so a node's search priors are exactly its base priors
ON = dict(BASE, sims_max=1200, update_cache_priors=True,
          prior_uniform_eps=0.0, prior_clip_max=1.0)


def weight(n):
    return 0.75 if n >= 1600 else 0.5 if n >= 800 else 0.33 if n >= 400 else 0.25


def test_flat_cache_override_and_n_guard():
    c = pf.FlatCache(64)
    moves = list(range(1, 51))
    raw = [1.0 / 50] * 50
    c.insert(7, (0.3, 0.4, 0.3), moves, raw)
    assert c.lookup(7)["prior_n"] == 0 and c.lookup(7)["top"] == []
    assert c.update_priors(7, 200, [9, 3, 45, 1], [0.5, 0.2, 0.1, 0.05]) == "written"
    e = c.lookup(7)
    assert e["prior_n"] == 200
    assert e["top"] == [(9, 127), (3, 51), (45, 25), (1, 12)]
    assert c.update_priors(7, 200, [2], [0.9]) == "skipped"
    # a clear keeps its n, so a smaller search can't set an override again
    assert c.update_priors(7, 400, [], []) == "written"
    assert c.lookup(7)["top"] == [] and c.lookup(7)["prior_n"] == 400
    assert c.update_priors(7, 399, [2], [0.9]) == "skipped"
    assert c.update_priors(7, 70000, [2], [0.9]) == "written"
    assert c.lookup(7)["prior_n"] == 65535
    assert c.update_priors(8, 400, [2], [0.9]) == "miss"
    # a new NN result for the key starts the entry over
    c.insert(7, (0.3, 0.4, 0.3), moves, raw)
    assert c.lookup(7)["prior_n"] == 0 and c.lookup(7)["top"] == []


def expected_base(details, top):
    """Python mirror of cache_priors_base: {uci: base prior}."""
    raw = {d.uci: d.raw_prior for d in details}
    shares = dict(top)
    rest = max(0.0, 1.0 - sum(s / 255.0 for s in shares.values()))
    rest_raw = sum(p for u, p in raw.items() if u not in shares)
    comp = {u: shares[u] / 255.0 if u in shares else p * rest / rest_raw
            for u, p in raw.items()}
    tot = sum(comp.values())
    return {u: p for u, p in raw.items()}, {u: c / tot for u, c in comp.items()}


def test_root_checkpoint_writes_and_expands():
    wrote = 0
    for fen in (START_FEN, MID_FEN, BLACK_FEN):
        t1 = run_search(fen, ON, batch=1)
        root = t1.root()
        assert root.n_done == 1200   # the last root checkpoint is the final state
        det = t1.root_child_details()
        raw_top = max(det, key=lambda d: d.raw_prior)
        vis_top = max(d.n_done for d in det)
        prior_n, top = pf.priors_cache_override(root.zobrist)
        assert prior_n == 1200
        if raw_top.n_done >= vis_top:
            assert top == []
            continue
        wrote += 1
        total = sum(d.n_done for d in det)
        by_n = sorted(det, key=lambda d: -d.n_done)[:4]
        assert [s for _, s in top] == [int(d.n_done / total * 255) for d in by_n]
        top_uci = [(d.uci, s) for d, (_, s) in zip(by_n, top)]

        # a new tree expands its root from the entry: priors blended at w(1200)
        t2 = run_search(fen, dict(ON, sims_max=1), batch=1,
                        tree=pf.MCTSTree(pf.Board(fen), **dict(ON, sims_max=1)))
        got = {d.uci: d.prior for d in t2.root_child_details()}
        raw, comp = expected_base(t2.root_child_details(), top_uci)
        w = weight(1200)
        for u in raw:
            assert abs(got[u] - ((1 - w) * raw[u] + w * comp[u])) < 2e-3   # f16
        assert abs(sum(got.values()) - 1.0) < 1e-2
        # raw priors untouched
        assert {d.uci: d.raw_prior for d in t2.root_child_details()} == \
               {d.uci: d.raw_prior for d in det}

        # off: the same entry expands to the raw priors
        t3 = run_search(fen, dict(ON, sims_max=1), batch=1,
                        tree=pf.MCTSTree(pf.Board(fen), **dict(
                            ON, sims_max=1, update_cache_priors=False)))
        for d in t3.root_child_details():
            assert abs(d.prior - d.raw_prior) < 1e-3
    assert wrote, "no root flipped; pick other positions"


def test_interior_writes_and_stats():
    tree = run_search(MID_FEN, dict(ON, sims_max=4000), batch=1)
    checks, writes, clears = tree.cache_priors_stats()
    assert checks > 1 and writes + clears <= checks


def test_root_skips_200_and_off_is_silent():
    tree = run_search(MID_FEN, dict(ON, sims_max=200), batch=1)
    assert tree.root().n_done == 200
    assert tree.cache_priors_stats() == (0, 0, 0)
    assert pf.priors_cache_override(tree.root().zobrist) == (0, [])
    tree = run_search(MID_FEN, dict(ON, sims_max=4000, update_cache_priors=False),
                      batch=1)
    assert tree.cache_priors_stats() == (0, 0, 0)
    assert pf.priors_cache_override(tree.root().zobrist) == (0, [])
