"""Mate scout: every proof is checked by brute force in python-chess, which
plays every defender reply and only the attacker's hinted move. Hints come
from the scout, but a proof tree is sound however its moves were found."""
import gzip
import pickle

import chess
import pytest

import pyfastchess as pf
from search_harness import hashed_infer, run_search

GAUNTLET = r"C:\Users\bryan\repos\pyfastchess\tests\data\gauntlet\games.pkl.gz"
LIMITS = dict(nodes=200000, plies=5)


def outcome(cb):
    """Terminal value for the side to move, in the order the C++ uses:
    -1 mated, 0 draw, None not over."""
    if cb.halfmove_clock >= 100:
        return -1 if cb.is_checkmate() else 0
    if cb.is_insufficient_material() or cb.is_repetition(3):
        return 0
    if cb.is_checkmate():
        return -1
    if cb.is_stalemate():
        return 0
    return None


class Verifier:
    """cb and pb hold the same position and history."""

    def __init__(self, cb, pb, limits):
        self.cb, self.pb, self.limits = cb, pb, limits
        self.nodes = 0

    def push(self, uci):
        self.cb.push_uci(uci)
        assert self.pb.push_uci(uci)
        self.nodes += 1

    def pop(self):
        self.cb.pop()
        self.pb.unmake()

    def hint(self, left):
        """A mating move within left plies: the scout's, then uncapped."""
        for lim in (self.limits, dict(nodes=2000000, plies=left)):
            r = pf.mate_scout(self.pb, **lim)
            if r["result"] == 1 and r["plies"] <= left:
                return r["move"]
        return None

    def attack(self, left, move=None):
        if outcome(self.cb) is not None or left < 1:
            return False
        if move is None:
            move = self.hint(left)
            if move is None:
                return False
        if chess.Move.from_uci(move) not in self.cb.legal_moves:
            return False
        self.push(move)
        ok = self.defend(left - 1)
        self.pop()
        return ok

    def defend(self, left):
        o = outcome(self.cb)
        if o is not None:
            return o == -1
        for m in list(self.cb.legal_moves):
            self.push(m.uci())
            ok = self.attack(left - 1)
            self.pop()
            if not ok:
                return False
        return True


def boards(init_fen, moves):
    cb, pb = chess.Board(init_fen), pf.Board(init_fen)
    for m in moves:
        cb.push_uci(m)
        assert pb.push_uci(m)
    return cb, pb


def verify(cb, pb, r, limits=LIMITS):
    """True when the scout result r for this position is a sound proof."""
    v = Verifier(cb, pb, limits)
    if r["result"] == 1:
        return v.attack(r["plies"], r["move"])
    return v.defend(r["plies"])


def gauntlet_positions(pred):
    with gzip.open(GAUNTLET, "rb") as f:
        games = pickle.load(f)["games"]
    for g in games:
        for p in g["plies"]:
            if pred(p):
                yield g["init_fen"], g["moves"][:p["ply"]], p


def is_mate_ply(p):
    return bool(p["mate_distance"]) or bool(p["xc0_mate_distance"])


def test_mate_positions_sound():
    proofs = 0
    for fen, moves, p in gauntlet_positions(is_mate_ply):
        cb, pb = boards(fen, moves)
        r = pf.mate_scout(pb, **LIMITS)
        if r["result"]:
            proofs += 1
            assert verify(cb, pb, r), (fen, moves, r)
    assert proofs > 0


@pytest.mark.parametrize("plies", [3, 5])
def test_no_mate_positions(plies):
    """False-positive probe: every ply where SF saw no mate, at aggressive
    settings. Any proof there must pass the verifier."""
    lim = dict(nodes=200000, plies=plies)
    for fen, moves, p in gauntlet_positions(lambda p: not p["mate_distance"]):
        cb, pb = boards(fen, moves)
        r = pf.mate_scout(pb, **lim)
        if r["result"]:
            assert verify(cb, pb, r, lim), (fen, moves, r)
    for fen in [chess.STARTING_FEN,
                "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 9"]:
        assert pf.mate_scout(pf.Board(fen), plies=2)["result"] == 0


# white Kc6 Rh1, black Ka8: Kb6 Kb8 Rh8# is a mate in 2 with a quiet first move
KC6 = "k7/8/2K5/8/8/8/8/7R w - - {} 80"


@pytest.mark.parametrize("hmc, plies", [(0, 3), (97, 3), (98, 0)])
def test_fifty_move_rule(hmc, plies):
    """At hmc 97 the mate lands on ply 100 and counts; at 98 the defender's
    reply reaches 100 first and draws."""
    cb, pb = chess.Board(KC6.format(hmc)), pf.Board(KC6.format(hmc))
    r = pf.mate_scout(pb, plies=3)
    assert r["plies"] == plies
    if plies:
        assert verify(cb, pb, r, dict(plies=3))


def test_threefold_blocks_mate():
    """After Kb6 the only reply Kb8 is lost, unless the position after it has
    already been seen twice: then it is a threefold draw."""
    cb, pb = boards(KC6.format(0), ["c6b6"])
    assert pf.mate_scout(pb)["result"] == -1
    # the position after Kb8 twice, then back to KC6 without passing it
    kb8 = "1k6/8/1K6/8/8/8/8/7R w - - 0 1"
    hist = ["h1h2", "b8c8", "h2h1", "c8b8", "b6c6", "b8a8"]
    cb, pb = boards(kb8, hist + ["c6b6"])
    assert outcome(cb) is None
    assert pf.mate_scout(pb)["result"] == 0
    lim = dict(plies=5)
    cb, pb = boards(kb8, hist)
    r = pf.mate_scout(pb, **lim)
    assert r["result"] == 1 and r["move"] != "c6b6"
    assert verify(cb, pb, r, lim)


def test_search_integration():
    """Scout + sticky bounds over real positions: proven leaves never reach
    the network, root proofs land in the MateTT and verify."""
    params = dict(c_puct=2.0, sims_max=200, dirichlet_eps=0.0,
                  sticky_bounds=True, scout_mch_gate=0.0,
                  scout_nodes=5000, scout_plies=5)
    sent_proven = []

    def infer(keys, enc):
        for k in keys.tolist():
            e = pf.mate_tt_lookup(int(k))
            if e is not None and e["lo"] == e["hi"]:
                sent_proven.append(k)
        return hashed_infer(keys, enc)

    picked = list(gauntlet_positions(lambda p: is_mate_ply(p) or "check" in p["tags"]))
    proofs = root_proofs = 0
    for fen, moves, p in picked[::max(1, len(picked) // 200)]:
        cb, pb = boards(fen, moves)
        if outcome(cb) is not None:
            continue
        tree = pf.MCTSTree(pb, **params)
        pf.priors_cache_clear()
        pf.raw_cache_clear()
        pf.mate_tt_clear()
        sent_proven.clear()
        root_key = tree.root().zobrist
        run_search(fen, params, infer=infer, tree=tree)
        assert all(k == root_key for k in sent_proven), (fen, moves)
        s = tree.get_scout_stats()
        proofs += s["wins"] + s["losses"]
        root = tree.root()
        if root.lo == root.hi != 0:
            root_proofs += 1
            win = (root.lo > 0) == cb.turn
            r = {"result": 1 if win else -1, "plies": root.end_plies,
                 "move": root.proof_move}
            assert verify(cb, pb, r), (fen, moves, r)
            e = pf.mate_tt_lookup(int(root_key))
            assert e and e["lo"] == e["hi"] == root.lo, (fen, moves, e)
    assert proofs > 0 and root_proofs > 0


def test_time_limit():
    """A deep scout stops at its time limit, emits no proof it had not
    finished, and the same scout without a limit runs past it."""
    fen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 9"
    lim = dict(nodes=10**8, plies=9)
    pf.mate_tt_clear()
    r = pf.mate_scout(pf.Board(fen), time_us=200, **lim)
    assert r["timed_out"] and r["result"] == 0 and r["nodes"] < 10**8
    pf.mate_tt_clear()
    full = pf.mate_scout(pf.Board(fen), nodes=4 * r["nodes"], plies=9)
    assert not full["timed_out"] and full["nodes"] > r["nodes"]
    # a mate in one completes before the clock is ever read
    cb, pb = chess.Board(KC6.format(0)), pf.Board(KC6.format(0))
    pb.push_uci("c6b6")
    pb.push_uci("a8b8")
    cb.push_uci("c6b6")
    cb.push_uci("a8b8")
    r = pf.mate_scout(pb, time_us=1, **lim)
    assert r["result"] == 1 and r["plies"] == 1 and verify(cb, pb, r)


@pytest.mark.parametrize("sticky", [True, False])
def test_scouted_leaf_is_exact(sticky):
    """KC6 with a 2-ply scout: the root mate in 2 is out of reach, but a
    child where black is mated in 2 plies is proven when it is expanded and
    proves the root. The bounds move up either way; only with sticky_bounds
    does the child back up exactly."""
    params = dict(c_puct=2.0, sims_max=400, dirichlet_eps=0.0,
                  sticky_bounds=sticky, scout_mch_gate=0.0,
                  scout_plies=2)
    tree = run_search(KC6.format(0), params)
    root = tree.root()
    assert root.lo == root.hi == 1 and root.end_plies == 3
    kid = {cd.uci: cd for cd in tree.root_child_details()}[root.proof_move]
    assert kid.N > 0 and kid.lo == kid.hi == 1 and kid.end_plies == 2
    assert (abs(abs(kid.Q) - 1.0) < 1e-6) == sticky
    cb, pb = chess.Board(KC6.format(0)), pf.Board(KC6.format(0))
    r = {"result": 1, "plies": root.end_plies, "move": root.proof_move}
    assert verify(cb, pb, r)


def test_mate_tt_persists_across_priors_clear():
    """MateTT entries survive priors_cache_clear() and cut warm probe nodes."""
    pf.mate_tt_clear()
    pb = pf.Board(KC6.format(0))
    r1 = pf.mate_scout(pb, plies=3)
    assert r1["result"] == 1 and r1["plies"] == 3 and r1["nodes"] > 0

    pf.priors_cache_clear()
    entry = pf.mate_tt_lookup(int(pb.cache_key()))
    assert entry is not None and entry["lo"] == entry["hi"] == 1 and entry["end_plies"] == 3

    r2 = pf.mate_scout(pb, plies=3)
    assert r2["result"] == 1 and r2["plies"] == 3 and r2["move"] == r1["move"]
    assert r2["nodes"] < r1["nodes"]


def test_stored_mate_beyond_depth_is_used():
    """A mate held in the MateTT is reported even when it is longer than the
    scout searches, for the attacker and, when every reply is lost, the defender."""
    pf.mate_tt_clear()
    pb = pf.Board(KC6.format(0))
    assert pf.mate_scout(pb, plies=1)["result"] == 0
    pb.push_uci("c6b6")
    assert pf.mate_scout(pb, plies=2, side=-1)["plies"] == 2
    pb.unmake()
    r = pf.mate_scout(pb, plies=1)
    assert r["result"] == 1 and r["plies"] == 3 and r["move"] == "c6b6"

    # Kb6 with the reply's mate in 1 stored: black is lost in 2 at depth 1
    pf.mate_tt_clear()
    _, kid = boards(KC6.format(0), ["c6b6", "a8b8"])
    assert pf.mate_scout(kid, plies=1)["plies"] == 1
    _, pb = boards(KC6.format(0), ["c6b6"])
    r = pf.mate_scout(pb, plies=1)
    assert r["result"] == -1 and r["plies"] == 2 and r["move"] == "a8b8"


def test_stored_wins_need_every_reply():
    """Stored mates after some replies are no proof while one reply is open;
    after all of them they are, with the longest one's length."""
    fen = "8/8/k4N2/2K5/8/8/8/1R6 b - - 16 82"
    pb = pf.Board(fen)
    replies = list(pb.legal_moves())
    assert len(replies) == 2
    for skip in [*replies, None]:
        pf.mate_tt_clear()
        lens = []
        for u in replies:
            if u != skip:
                _, kid = boards(fen, [u])
                lens.append(pf.mate_scout(kid, plies=5, side=1)["plies"])
        r = pf.mate_scout(pb, plies=1)
        if skip:
            assert r["result"] == 0, skip
        else:
            assert r["result"] == -1 and r["plies"] == max(lens) + 1 == 6
            e = pf.mate_tt_lookup(pb.cache_key())
            assert e["lo"] == e["hi"] and e["end_plies"] == 6


def test_two_sided_call_skips_the_beaten_side():
    """With a stored win the two-sided call costs no more than the one-sided."""
    pb = pf.Board(KC6.format(0))
    nodes = {}
    for side in (0, 1):
        pf.mate_tt_clear()
        pb.push_uci("c6b6")
        assert pf.mate_scout(pb, plies=2, side=-1)["result"] == -1
        pb.unmake()
        r = pf.mate_scout(pb, plies=2, side=side)
        assert r["result"] == 1 and r["plies"] == 3
        nodes[side] = r["nodes"]
    assert nodes[0] == nodes[1]


def test_mate_tt_proof_sig_separates_histories():
    """Same board with different hmc / repetition history never shares MateTT proofs."""
    pf.mate_tt_clear()
    # Warm TT with hmc=97 (mate in 3), then query hmc=98 (50-move draw).
    r97 = pf.mate_scout(pf.Board(KC6.format(97)), plies=3)
    assert r97["result"] == 1 and r97["plies"] == 3
    r98 = pf.mate_scout(pf.Board(KC6.format(98)), plies=3)
    assert r98["result"] == 0

    # Warm TT with non-repetition loss after Kb6, then query threefold-protected history.
    _, pb_loss = boards(KC6.format(0), ["c6b6"])
    assert pf.mate_scout(pb_loss)["result"] == -1
    kb8 = "1k6/8/1K6/8/8/8/8/7R w - - 0 1"
    hist = ["h1h2", "b8c8", "h2h1", "c8b8", "b6c6", "b8a8"]
    _, pb_draw = boards(kb8, hist + ["c6b6"])
    assert pf.mate_scout(pb_draw)["result"] == 0


def test_mate_tt_speedup_and_stats():
    """Warm MateTT cuts scout nodes dramatically and reports stats cleanly."""
    pf.mate_tt_clear()
    s0 = pf.mate_tt_stats()
    assert s0["size"] == 0 and s0["capacity"] > 0

    fen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 9"
    lim = dict(nodes=50000, plies=4)
    r_cold = pf.mate_scout(pf.Board(fen), **lim)
    assert r_cold["result"] == 0 and r_cold["nodes"] > 0

    r_warm = pf.mate_scout(pf.Board(fen), **lim)
    assert r_warm["result"] == 0 and r_warm["nodes"] < r_cold["nodes"]

    s1 = pf.mate_tt_stats()
    assert s1["size"] > 0 and s1["hits"] > 0 and s1["disproof_hits"] > 0
    pf.mate_tt_clear()
    assert pf.mate_tt_stats()["size"] == 0


def test_mate_tt_works_when_scout_off():
    """With scout_plies=0 (scout off), MateTT still stores and reloads sticky bounds."""
    pf.mate_tt_clear()
    pf.priors_cache_clear()
    pf.raw_cache_clear()
    params = dict(c_puct=2.0, sims_max=400, dirichlet_eps=0.0,
                  sticky_bounds=True, scout_plies=0)
    # Mate in 1: Rh8#
    pb = pf.Board(KC6.format(0))
    pb.push_uci("c6b6")
    pb.push_uci("a8b8")
    tree1 = pf.MCTSTree(pb, **params)
    run_search(pb.fen(), params, tree=tree1)
    assert tree1.get_scout_stats()["calls"] == 0
    assert tree1.root().lo == tree1.root().hi == 1 and tree1.root().end_plies == 1
    e = pf.mate_tt_lookup(int(tree1.root().zobrist))
    assert e is not None and e["lo"] == e["hi"] == 1 and e["end_plies"] == 1

    # Fresh tree (after clearing priors cache) picks up the proven bound from MateTT.
    pf.priors_cache_clear()
    pf.raw_cache_clear()
    hits0 = pf.mate_tt_stats()["proof_hits"]
    tree2 = pf.MCTSTree(pb, **params)
    run_search(pb.fen(), params, tree=tree2)
    assert pf.mate_tt_stats()["proof_hits"] > hits0
    assert tree2.get_scout_stats()["calls"] == 0
    assert tree2.root().lo == tree2.root().hi == 1 and tree2.root().proof_move == "h1h8"


def test_proven_pv_walks_live_tree_and_first_move_override():
    """proven_pv walks the live MCTS tree even with a cleared MateTT, and
    accepts first_move_uci for an alternate move (e.g. a losing defender move)."""
    params = dict(c_puct=2.0, sims_max=400, dirichlet_eps=0.0,
                  sticky_bounds=True, scout_mch_gate=0.0, scout_plies=2)
    # KC6: white mates in 2 (3 plies), proven by MCTS backup on top of 2-ply scout
    fen = KC6.format(0)
    tree = run_search(fen, params)
    assert tree.root().lo == tree.root().hi == 1
    # Clear MateTT completely so extraction relies on the live tree
    pf.mate_tt_clear()
    pv = tree.proven_pv(64)
    assert len(pv) == 3 and pv[0]["uci"] == tree.root().proof_move
    b = pf.Board(fen)
    for st in pv:
        b.push_uci(st["uci"])
    assert b.is_game_over()[0] == "checkmate"

    # Losing defender position (after c6b6, black has multiple legal moves, all losing)
    b2 = pf.Board(fen)
    b2.push_uci("c6b6")
    t2 = run_search(b2.fen(), params)
    assert t2.root().lo == t2.root().hi == 1
    lms = b2.legal_moves()
    alt = next((m for m in lms if m != t2.root().proof_move), lms[0])
    pf.mate_tt_clear()
    pv_alt = t2.proven_pv(64, alt)
    assert len(pv_alt) >= 2 and pv_alt[0]["uci"] == alt
    b_chk = pf.Board(b2.fen())
    for st in pv_alt:
        b_chk.push_uci(st["uci"])
    assert b_chk.is_game_over()[0] == "checkmate"
