"""Cache priors override: a search's pack (the visited moves furthest from
their raw priors) and their visit shares, set in the priors cache when its
most-visited move differs from the top raw prior or the pack deviates far
enough, blended into the priors of nodes later expanded from that entry."""
import pyfastchess as pf

from search_harness import BASE, MID_FEN, START_FEN, run_search

BLACK_FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R b KQ - 0 9"
# bare priors, so a node's search priors are exactly its base priors
ON = dict(BASE, sims_max=1200, cache_priors_start=200,
          prior_uniform_eps=0.0, prior_clip_max=1.0)


def weight(n, s=200):
    return 0.5 if n >= 4 * s else 0.33 if n >= 2 * s else 0.25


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


TOP = pf.FLAT_TOP
ZERO_TOP = [(pf.FLAT_EMPTY_IDX, 0)] * TOP


def test_top_hard_cleared():
    moves = list(range(1, 51))
    raw = [1.0 / 50] * 50
    full = ([9, 3, 45, 1, 7], [0.5, 0.2, 0.1, 0.05, 0.04])
    c = pf.FlatCache(64)
    c.insert(7, (0.3, 0.4, 0.3), moves, raw)
    c.update_priors(7, 400, *full)
    # a shorter write zeroes the slots it does not use
    c.update_priors(7, 800, [2, 4], [0.6, 0.3])
    assert c.lookup(7)["top_raw"] == [(2, 153), (4, 76)] + ZERO_TOP[2:]
    # a clear zeroes them all
    c.update_priors(7, 1200, [], [])
    assert c.lookup(7)["top_raw"] == ZERO_TOP
    # re-insert of the same key
    c.update_priors(7, 1600, *full)
    c.insert(7, (0.3, 0.4, 0.3), moves, raw)
    assert c.lookup(7)["top_raw"] == ZERO_TOP and c.lookup(7)["prior_n"] == 0
    # a new key in a slot whose old entry had an override, after clear()
    c.update_priors(7, 400, *full)
    c.clear()
    c.insert(7, (0.3, 0.4, 0.3), moves, raw)
    assert c.lookup(7)["top_raw"] == ZERO_TOP and c.lookup(7)["prior_n"] == 0

    # eviction: one 8-way bucket, every entry overridden, then all replaced
    c = pf.FlatCache(8)
    for k in range(1, 9):
        c.insert(k, (0.3, 0.4, 0.3), moves, raw)
        c.update_priors(k, 400, *full)
    # checked right after each insert: tied ages let a later insert evict an
    # earlier new key
    for k in range(101, 109):
        c.insert(k, (0.3, 0.4, 0.3), moves, raw)
        e = c.lookup(k)
        assert e["top_raw"] == ZERO_TOP and e["prior_n"] == 0
    assert c.evictions == 8


def expected_base(details, top):
    """Python mirror of cache_priors_base: ({uci: raw}, {uci: composite}).
    Moves outside the pack share the rest by raw prior."""
    raw = {d.uci: d.raw_prior for d in details}
    shares = {u: s / 255.0 for u, s in top}
    left = max(0.0, 1.0 - sum(shares.values()))
    rest = {u: p for u, p in raw.items() if u not in shares}
    rest_sum = sum(rest.values())
    comp = dict(shares)
    comp.update({u: p * left / rest_sum for u, p in rest.items()})
    tot = sum(comp.values())
    return raw, {u: c / tot for u, c in comp.items()}


def test_share_clamp():
    c = pf.FlatCache(64)
    c.insert(7, (0.3, 0.4, 0.3), list(range(1, 51)), [1.0 / 50] * 50)
    c.update_priors(7, 200, [9, 3, 45, 1, 2], [0.95, 0.03, 0.001, 0.0, 0.01])
    assert c.lookup(7)["top"] == [(9, 200), (3, 7), (45, 1), (1, 1), (2, 2)]


def test_rest_keeps_raw_proportions():
    # moves outside the pack split the rest in proportion to their raw priors
    fen = MID_FEN
    t1 = run_search(fen, dict(ON, sims_max=1), batch=1)
    det = sorted(t1.root_child_details(), key=lambda d: -d.raw_prior)
    big = det[0]
    top = [d.uci for d in det[1:TOP + 1]]
    shares = [0.3, 0.05, 0.03, 0.02, 0.01]
    assert pf.priors_cache_set_override(fen, t1.root().zobrist, 1600, top, shares)
    t2 = run_search(fen, dict(ON, sims_max=1), batch=1,
                    tree=pf.MCTSTree(pf.Board(fen), **dict(ON, sims_max=1)))
    got = {d.uci: d.prior for d in t2.root_child_details()}
    raw, comp = expected_base(t2.root_child_details(),
                              [(u, max(1, int(s * 255))) for u, s in zip(top, shares)])
    w = weight(1600)
    for u in raw:
        assert abs(got[u] - ((1 - w) * raw[u] + w * comp[u])) < 2e-3   # f16
    for d in det[TOP + 1:]:
        assert abs(comp[d.uci] / comp[big.uci] - d.raw_prior / big.raw_prior) < 1e-6
    assert abs(sum(got.values()) - 1.0) < 1e-2


def test_root_checkpoint_writes_and_expands():
    wrote = 0
    for fen in (START_FEN, MID_FEN, BLACK_FEN):
        t1 = run_search(fen, ON, batch=1)
        root = t1.root()
        assert root.n_done == 1200   # the last root checkpoint is the final state
        det = t1.root_child_details()
        raw_top = max(det, key=lambda d: d.raw_prior)
        vis_top = max(d.n_done for d in det)
        total = sum(d.n_done for d in det)
        visited = [d for d in det if d.n_done > 0]
        assert len(visited) >= TOP
        dev = {d.uci: abs(d.n_done / total - d.raw_prior) for d in visited}
        pack = sorted(visited, key=lambda d: -dev[d.uci])[:TOP]
        prior_n, top = pf.priors_cache_override(root.zobrist)
        assert prior_n == 1200
        if raw_top.n_done >= vis_top and sum(dev[d.uci] for d in pack) <= 0.5:
            assert top == []
            continue
        wrote += 1
        assert sorted(s for _, s in top) == sorted(
            min(200, max(1, int(d.n_done / total * 255))) for d in pack)
        top_uci = [(d.uci, min(200, max(1, int(d.n_done / total * 255))))
                   for d in pack]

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
                            ON, sims_max=1, cache_priors_start=0)))
        for d in t3.root_child_details():
            assert abs(d.prior - d.raw_prior) < 1e-3
    assert wrote, "no root flipped; pick other positions"


def test_interior_writes_and_stats():
    """Root children check in on the same schedule as the root: each one past
    S holds its own last checkpoint, and at least one wrote a pack."""
    tree = run_search(MID_FEN, dict(ON, sims_max=4000), batch=1)
    checks, writes, clears = tree.cache_priors_stats()
    assert writes > 0 and writes + clears <= checks
    b = pf.Board(MID_FEN)
    kids, packs = 0, 0
    for d in tree.root_child_details():
        if not 200 <= d.n_done < 1000:
            continue
        c = b.clone()
        c.push_uci(d.uci)
        prior_n, top = pf.priors_cache_override(c.hash())
        assert prior_n == d.n_done // 100 * 100, d.uci
        kids += 1
        packs += bool(top)
    assert kids >= 2 and packs >= 1


def test_off_is_silent():
    tree = run_search(MID_FEN, dict(ON, sims_max=4000, cache_priors_start=0), batch=1)
    assert tree.cache_priors_stats() == (0, 0, 0)


def test_checkin_schedule():
    # S, 2S, 4S and, from S on, every 100 to 1000, every 200 to 2000 and
    # every 400 after; the root checks in like any node
    for s, n, last in ((75, 250, 200), (75, 299, 200), (75, 350, 300),
                       (100, 750, 700), (100, 1100, 1000), (100, 1300, 1200),
                       (200, 2300, 2000), (200, 2500, 2400), (500, 1100, 1000),
                       (500, 2000, 2000)):
        pf.priors_cache_clear()
        tree = run_search(MID_FEN, dict(ON, sims_max=n, cache_priors_start=s), batch=1)
        assert tree.root().n_done == n
        assert pf.priors_cache_override(tree.root().zobrist)[0] == last, (s, n)
    pf.priors_cache_clear()
    # nothing below S, even on the step
    for s, n in ((75, 74), (500, 450)):
        pf.priors_cache_clear()
        tree = run_search(MID_FEN, dict(ON, sims_max=n, cache_priors_start=s), batch=1)
        assert pf.priors_cache_override(tree.root().zobrist) == (0, [])


def test_weight_tiers_follow_start():
    fen = MID_FEN
    t1 = run_search(fen, dict(ON, sims_max=1), batch=1)
    det = sorted(t1.root_child_details(), key=lambda d: -d.raw_prior)
    top = [d.uci for d in det[1:TOP + 1]]
    shares = [0.4, 0.2, 0.1, 0.05, 0.05]
    for n in (75, 150, 300, 2000):
        pf.priors_cache_clear()
        t1 = run_search(fen, dict(ON, sims_max=1), batch=1)
        assert pf.priors_cache_set_override(fen, t1.root().zobrist, n, top, shares)
        p = dict(ON, sims_max=1, cache_priors_start=75)
        t2 = run_search(fen, p, batch=1, tree=pf.MCTSTree(pf.Board(fen), **p))
        got = {d.uci: d.prior for d in t2.root_child_details()}
        raw, comp = expected_base(t2.root_child_details(),
                                  [(u, int(s * 255)) for u, s in zip(top, shares)])
        w = weight(n, 75)
        for u in raw:
            assert abs(got[u] - ((1 - w) * raw[u] + w * comp[u])) < 2e-3, n
