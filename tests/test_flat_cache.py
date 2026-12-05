"""The flat priors cache: a cache hit on a position with more legal moves than
FLAT_K slots expands every legal move exactly once, and the FlatCache's own
rules (eviction, generation wrap, key 0, the blend n guard)."""
import pyfastchess as pf

from search_harness import BASE, run_search

FLAT_K = 41
# 218 legal moves
BIG_FEN = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"
# 66 legal moves, 40 of them promotions
PROMO_FEN = "1r1r1r2/P1P1P1P1/8/8/8/3Q4/8/K6k w - - 0 1"
ONE = dict(BASE, sims_max=1, sims_min=1)


def nn_and_hit_roots(fen):
    """The root expanded from an NN result, then from the cache entry it wrote."""
    r1 = run_search(fen, ONE, batch=1).root()
    t2 = pf.MCTSTree(pf.Board(fen), **ONE)
    r2 = run_search(fen, ONE, batch=1, tree=t2).root()
    return r1, r2


def check_truncated_hit(fen):
    r1, r2 = nn_and_hit_roots(fen)
    m1, m2 = r1.legal_moves, r2.legal_moves
    n = len(pf.Board(fen).legal_moves())
    assert len(m1) == n > FLAT_K
    # every legal move exactly once, the stored ones first in the same order
    assert len(m2) == len(set(m2)) == n and set(m2) == set(m1)
    assert m2[:FLAT_K] == m1[:FLAT_K]
    p1, p2 = r1.priors(), r2.priors()
    assert all(p2[u] == p1[u] for u in m1[:FLAT_K])
    tail = m2[FLAT_K:]
    assert len({p2[u] for u in tail}) == 1
    mean_tail = sum(p1[u] for u in tail) / len(tail)
    assert abs(p2[tail[0]] - mean_tail) < 2e-3
    assert abs(sum(p2.values()) - 1.0) < 1e-2
    stats = pf.priors_cache_stats()
    # run_search cleared the cache (and trunc_hits) before the NN expansion
    assert stats["invariant_fails"] == 0 and stats["trunc_hits"] >= 1
    return m1, tail


def test_truncated_hit_expands_every_move():
    check_truncated_hit(BIG_FEN)


def test_truncated_hit_keeps_split_promotions():
    m1, tail = check_truncated_hit(PROMO_FEN)
    # the case a from/to match would get wrong: a promotion stored, another
    # promotion on the same from/to left out
    stored = {u[:4] for u in m1[:FLAT_K] if len(u) == 5}
    assert any(len(u) == 5 and u[:4] in stored for u in tail)


def test_deep_search_on_wide_positions_stays_consistent():
    for fen in (BIG_FEN, PROMO_FEN):
        run_search(fen, dict(BASE, sims_max=400), batch=8)
        t = pf.MCTSTree(pf.Board(fen), **dict(BASE, sims_max=400))
        run_search(fen, dict(BASE, sims_max=400), batch=8, tree=t)
        assert pf.priors_cache_stats()["invariant_fails"] == 0


def key(b1, b2, i):
    # bucket 1 is the low bits, bucket 2 bits 40 and up
    return (i << 1) | b1 | (b2 << 40)


WDL = (0.3, 0.4, 0.3)


def put(c, k):
    c.insert(k, WDL, [1, 2], [0.6, 0.4])


def test_evicts_oldest_and_a_hit_refreshes():
    c = pf.FlatCache(16, 8, False)   # 2 buckets of 8
    ks = [key(0, 0, i) for i in range(1, 9)]
    for k in ks:
        put(c, k)
    assert c.lookup(ks[0]) is not None   # refreshed: no longer the oldest
    put(c, key(0, 0, 9))
    assert c.lookup(ks[1]) is None
    assert all(c.lookup(k) is not None for k in ks[:1] + ks[2:])
    assert c.evictions == 1


def test_equal_age_evicts_lowest_blend_n():
    # 128 buckets, so the age clock ticks every 16 inserts: these 9 share an age
    c = pf.FlatCache(1024, 8, False)
    ks = [(i << 7) | 5 for i in range(1, 9)]   # all in bucket 5
    for k in ks:
        put(c, k)
    for i, k in enumerate(ks):
        if i != 4:
            assert c.update_blend(k, WDL, 100 * (i + 1), 0.4) == "written"
    put(c, (9 << 7) | 5)
    assert c.lookup(ks[4]) is None   # the one entry with no search knowledge
    assert all(c.lookup(k) is not None for k in ks[:4] + ks[5:])


def test_two_choice_evicts_across_both_buckets():
    c = pf.FlatCache(16, 8, True)
    b0 = [key(0, 0, i) for i in range(1, 9)]
    b1 = [key(1, 1, i) for i in range(1, 9)]
    for k in b0 + b1:
        put(c, k)
    for k in b0:
        c.lookup(k)
    put(c, key(0, 1, 20))   # both its buckets are full
    assert c.lookup(b1[0]) is None   # the oldest of the two buckets
    assert all(c.lookup(k) is not None for k in b0)


def test_clear_and_generation_wrap():
    c = pf.FlatCache(16, 8, True)
    k = key(0, 0, 3)
    put(c, k)
    for _ in range(300):
        c.clear()
        assert c.lookup(k) is None
    assert c.size == 0
    put(c, k)
    assert c.lookup(k) is not None and c.size == 1


def test_key_zero_is_never_stored():
    c = pf.FlatCache(16, 8, True)
    put(c, 0)
    assert c.size == 0 and c.lookup(0) is None
    assert c.update_blend(0, WDL, 100, 0.4) == "miss"


def test_blend_n_guard_and_clamp():
    c = pf.FlatCache(16, 8, True)
    k = key(1, 0, 5)
    put(c, k)
    assert c.update_blend(k, (0.9, 0.1, 0.0), 100, 0.4) == "written"
    assert c.update_blend(k, (0.9, 0.1, 0.0), 100, 0.4) == "skipped"
    assert c.update_blend(k, (0.9, 0.1, 0.0), 99, 0.4) == "skipped"
    assert c.update_blend(k, (0.9, 0.1, 0.0), 70000, 0.4) == "written"
    assert c.lookup(k)["blend_n"] == 65535
    assert c.update_blend(k, (0.9, 0.1, 0.0), 70000, 0.4) == "skipped"
    assert c.update_blend(key(1, 0, 6), WDL, 100, 0.4) == "miss"


def test_top_k_slots_and_tail_mass():
    c = pf.FlatCache(16, 8, True)
    n = 50
    raw = [1.0 / (j + 1) ** 1.3 for j in range(n)]
    s = sum(raw)
    raw = [p / s for p in raw]
    k = key(0, 1, 7)
    c.insert(k, WDL, list(range(1, n + 1)), raw)
    e = c.lookup(k)
    assert e["n_legal"] == n and len(e["slots"]) == FLAT_K
    assert [m for m, _ in e["slots"]] == list(range(1, FLAT_K + 1))
    assert abs(e["tail_mass"] - sum(raw[FLAT_K:])) < 1e-3
