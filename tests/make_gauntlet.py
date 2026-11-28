"""Build tests/data/gauntlet/games.pkl.gz: a fixed set of selfplay13 game lines
picked by case, each ply tagged. Source logs are only read."""
import gzip
import json
import os
import pickle

import chess

RUN = r"D:\Data\chessbot_data\selfplay_runs\m137_8c8t_selfplay13"
OUT = os.path.join(os.path.dirname(__file__), "data", "gauntlet", "games.pkl.gz")
STICKY_START = 1795837829
PICKS = {
    "checkmate": 4,
    "threefold_repetition": 2,
    "fifty_move_rule": 2,
    "syzygy": 1,
    "stalemate": 1,
    "insufficient_material": 1,
}
# deep proofs from paired validation (mate in 10 for and against xc0)
VAL_IDS = ("09625a2a", "ed22723a")


def tags(b, seen):
    t = []
    n = len(b.piece_map())
    t.append("opening" if b.fullmove_number <= 12 else
             "endgame" if n <= 12 else "middlegame")
    if b.is_check():
        t.append("check")
    if seen[b._transposition_key()] >= 1:
        t.append("repeat")
    if b.halfmove_clock >= 40:
        t.append("hmc40")
    moves = list(b.legal_moves)
    if any(m.promotion for m in moves):
        t.append("promotion")
    if any(b.is_castling(m) for m in moves):
        t.append("castling")
    if any(b.is_en_passant(m) for m in moves):
        t.append("ep")
    if any(b.gives_check(m) for m in moves):
        t.append("can_check")
    if b.is_game_over(claim_draw=False):
        t.append("terminal")
    return t


def game_record(g):
    plies = pickle.load(gzip.open(g["pkl_file"]))["plies"]
    by_ply = {p["abs_ply"]: p for p in plies}
    moves = g["history_uci"]
    b = chess.Board(g["init_fen"])
    seen = {}
    out = []
    for i in range(len(moves) + 1):
        k = b._transposition_key()
        seen.setdefault(k, 0)
        if i >= g["start_ply"]:
            p = by_ply.get(i, {})
            out.append({
                "ply": i,
                "tags": tags(b, seen),
                "hmc": b.halfmove_clock,
                "mate_distance": p.get("mate_distance"),
                "xc0_mate_distance": p.get("xc0_mate_distance"),
            })
        seen[k] += 1
        if i < len(moves):
            b.push_uci(moves[i])
    return {
        "game_id": g["game_id"], "scenario": g["scenario"],
        "end_reason": g["end_reason"], "result": g["result"],
        "init_fen": g["init_fen"], "moves": list(moves),
        "start_ply": g["start_ply"], "plies": out,
    }


rows = [json.loads(l) for l in open(os.path.join(RUN, "game_index.json"))]
rows = [g for g in rows if g["ts"] >= STICKY_START]
games = []
for reason, n in PICKS.items():
    pool = [g for g in rows if g["end_reason"] == reason
            and g["scenario"] != "paired_validation"]
    games += pool[-n:]
games += [g for g in rows if g["game_id"][:8] in VAL_IDS]

recs = [game_record(g) for g in games]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with gzip.open(OUT, "wb") as f:
    pickle.dump({"source": RUN, "games": recs}, f)

n = sum(len(r["plies"]) for r in recs)
print(f"{len(recs)} games, {n} positions -> {OUT}")
from collections import Counter
c = Counter(t for r in recs for p in r["plies"] for t in p["tags"])
c["sf_mate"] = sum(bool(p["mate_distance"]) for r in recs for p in r["plies"])
c["xc0_proof"] = sum(bool(p["xc0_mate_distance"]) for r in recs for p in r["plies"])
print(dict(sorted(c.items())))
