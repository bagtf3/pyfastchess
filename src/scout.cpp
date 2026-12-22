#include "scout.hpp"
#include "fast_checks.hpp"
#include "mate_tt.hpp"
#include "singleton_registry.hpp"
#include <algorithm>

namespace {

constexpr int kNone = -1;

struct Scout {
    backend::Board b;
    const ScoutLimits& lim;
    MateTT* tt = nullptr;
    uint64_t window_sum = 0;
    uint64_t nodes = 0;
    uint64_t budget = 0;
    bool timed = false;
    std::chrono::steady_clock::time_point deadline;
    bool out = false;        // budget spent: every answer since is "no proof"
    bool finishing = false;  // finish_depth: a limit was hit at limit_nodes
    uint64_t limit_nodes = 0;
    uint16_t mate_move = 0;  // the attacker's first move in a proof
    uint16_t longest = 0;    // the root defender's move with the longest mate

    Scout(const backend::Board& board, const ScoutLimits& l, MateTT* t, uint64_t ws)
        : b(board), lim(l), tt(t), window_sum(ws) {}

    bool push(const chess::Move m, uint64_t& prev_ws) {
        if (!finishing &&
            (nodes >= budget ||
             (timed && nodes && (nodes & (kClockEvery - 1)) == 0 &&
              std::chrono::steady_clock::now() >= deadline))) {
            if (!lim.finish_depth) {
                out = true;
                return false;
            }
            finishing = true;
            limit_nodes = nodes;
        }
        ++nodes;
        prev_ws = window_sum;
        const uint64_t parent_hash = b.hash();
        b.push_packed(m.move());
        window_sum = (b.halfmove_clock() == 0) ? 0ULL : (prev_ws + mix64(parent_hash));
        return true;
    }

    void pop(uint64_t prev_ws) {
        b.unmake();
        window_sum = prev_ws;
    }

    uint64_t cur_proof_sig() const noexcept {
        return compute_proof_sig(window_sum, static_cast<uint8_t>(b.halfmove_clock()));
    }

    // attacker to move: plies to the mate found within `left`, kNone if none
    int attack(int ply, int left) {
        if (left < 1) return kNone;

        const int8_t atk_pov = b.white_to_move() ? 1 : -1;

        uint64_t key = 0;
        uint64_t sig = 0;
        if (tt) {
            key = b.cache_key();
            sig = cur_proof_sig();
            if (const MateTTEntry* e = tt->lookup(key, sig)) {
                if (e->is_proven()) {
                    if (e->lo == atk_pov) {
                        if (e->end_plies <= left && (ply > 0 || e->proof_move != 0)) {
                            tt->note_proof_hit();
                            if (ply == 0) mate_move = e->proof_move;
                            return e->end_plies;
                        }
                    } else {
                        // Proven draw or defender win: attacker cannot force mate.
                        tt->note_proof_hit();
                        return kNone;
                    }
                } else if (e->no_atk_plies >= left) {
                    tt->note_disproof_hit();
                    return kNone;
                }
            }
        }

        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        if (tom.terminal_value) return kNone;

        // Move ordering: check+capture, check, capture, everything else.
        // On the last ply (left == 1) only checks can mate.
        const chess::Board& rb = b.raw_board();
#ifndef SCOUT_REF_CHECK
        const CheckInfo ci(rb);
#endif
        chess::Movelist check_cap, checks, captures, quiet;
        for (const chess::Move m : tom.moves) {
#ifdef SCOUT_REF_CHECK
            const bool chk = rb.givesCheck(m) != chess::CheckType::NO_CHECK;
#else
            const bool chk = ci.gives_check(rb, m);
#endif
            if (chk) {
                if (rb.isCapture(m) || m.typeOf() == chess::Move::PROMOTION)
                    check_cap.add(m);
                else
                    checks.add(m);
            } else if (left == 1) {
                continue;
            } else if (rb.isCapture(m) || m.typeOf() == chess::Move::PROMOTION) {
                captures.add(m);
            } else {
                quiet.add(m);
            }
        }
        for (const chess::Movelist* ml : {&check_cap, &checks, &captures, &quiet}) {
            for (const chess::Move m : *ml) {
                uint64_t prev_ws = 0;
                if (!push(m, prev_ws)) return kNone;
                const int dl = defend(ply + 1, left - 1);
                pop(prev_ws);
                if (out) return kNone;
                if (dl != kNone) {
                    if (ply == 0) mate_move = m.move();
                    if (tt) tt->store_bounds(key, sig, atk_pov, atk_pov,
                                             static_cast<int16_t>(dl + 1), m.move());
                    return dl + 1;
                }
            }
        }
        if (tt && !out) {
            tt->store_disproof(key, sig, /*is_atk=*/true,
                               static_cast<uint8_t>(std::min(left, 255)));
        }
        return kNone;
    }

    // defender to move: plies to the longest mate found when every move is
    // mated within `left`, kNone if some move escapes
    int defend(int ply, int left) {
        if (left < 2) {
            // Leaf checkmate test (left == 0): never probe or store in TT.
#ifdef SCOUT_REF_LEAF
            const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
            // a nonzero terminal is always the side to move mated
            return tom.terminal_value && *tom.terminal_value != 0.0f ? 0 : kNone;
#else
            return is_checkmated(b.raw_board()) ? 0 : kNone;
#endif
        }

        // Attacker is the opponent of the side to move.
        const int8_t atk_pov = b.white_to_move() ? -1 : 1;

        uint64_t key = 0;
        uint64_t sig = 0;
        if (tt) {
            key = b.cache_key();
            sig = cur_proof_sig();
            if (const MateTTEntry* e = tt->lookup(key, sig)) {
                if (e->is_proven()) {
                    if (e->lo == atk_pov) {
                        if (e->end_plies <= left && (ply > 0 || e->proof_move != 0)) {
                            tt->note_proof_hit();
                            if (ply == 0) longest = e->proof_move;
                            return e->end_plies;
                        }
                    } else {
                        // Proven draw or defender win: defender escapes.
                        tt->note_proof_hit();
                        return kNone;
                    }
                } else if (e->no_def_plies >= left) {
                    tt->note_disproof_hit();
                    return kNone;
                }
            }
        }

        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        // a nonzero terminal is always the side to move mated
        if (tom.terminal_value) return *tom.terminal_value != 0.0f ? 0 : kNone;
        int worst = 0;
        uint16_t worst_move = tom.moves[0].move();
        for (const chess::Move m : tom.moves) {
            uint64_t prev_ws = 0;
            if (!push(m, prev_ws)) return kNone;
            const int al = attack(ply + 1, left - 1);
            pop(prev_ws);
            if (out) return kNone;
            if (al == kNone) {
                if (tt) tt->store_disproof(key, sig, /*is_atk=*/false,
                                           static_cast<uint8_t>(std::min(left, 255)));
                return kNone;
            }
            if (al + 1 > worst) {
                worst = al + 1;
                worst_move = m.move();
            }
        }
        if (ply == 0) longest = worst_move;
        if (tt) {
            tt->store_bounds(key, sig, atk_pov, atk_pov,
                             static_cast<int16_t>(worst), worst_move);
        }
        return worst;
    }
};

}  // namespace

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim) {
    return mate_scout(b, lim, &mate_tt(), compute_window_sum(b));
}

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim,
                       MateTT* tt, uint64_t root_window_sum) {
    const auto t0 = std::chrono::steady_clock::now();
    ScoutResult r;
    if (lim.plies <= 0) return r;
    const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
    if (tom.terminal_value) return r;

    Scout s(b, lim, tt, root_window_sum);
    s.budget = lim.nodes > 0 ? static_cast<uint64_t>(lim.nodes) : UINT64_MAX;
    s.timed = lim.time_us > 0;
    s.deadline = t0 + std::chrono::microseconds(lim.time_us);
    for (int d = 1; d <= lim.plies && !s.out; ++d) {
        const int len = d % 2 ? s.attack(0, d) : s.defend(0, d);
        if (!s.out) r.depth_done = d;
        if (len != kNone) {
            r.result = d % 2 ? 1 : -1;
            r.plies = len;
            r.move = d % 2 ? s.mate_move : s.longest;
            break;
        }
        if (s.finishing) break;
    }
    r.nodes = s.nodes;
    r.timed_out = s.out && s.nodes < s.budget;
    r.finished = s.finishing;
    if (s.finishing) r.finish_nodes = s.nodes - s.limit_nodes;
    return r;
}
