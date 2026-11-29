#include "scout.hpp"
#include "mate_tt.hpp"
#include "singleton_registry.hpp"
#include <algorithm>

namespace {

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
    uint16_t mate_move = 0;  // the attacker's first move in a proof
    uint16_t refuter = 0;    // the defender's first move that escaped

    Scout(const backend::Board& board, const ScoutLimits& l, MateTT* t, uint64_t ws)
        : b(board), lim(l), tt(t), window_sum(ws) {}

    bool push(const chess::Move m, uint64_t& prev_ws) {
        if (nodes >= budget ||
            (timed && nodes && (nodes & (kClockEvery - 1)) == 0 &&
             std::chrono::steady_clock::now() >= deadline)) {
            out = true;
            return false;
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

    // attacker to move: true when some move mates within `left` plies
    bool attack(int ply, int left) {
        if (left < 1) return false;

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
                            return true;
                        }
                    } else {
                        // Proven draw or defender win: attacker cannot force mate.
                        tt->note_proof_hit();
                        return false;
                    }
                } else if (e->no_atk_plies >= left) {
                    tt->note_disproof_hit();
                    return false;
                }
            }
        }

        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        if (tom.terminal_value) return false;

        // Move ordering: check+capture, check, capture, everything else.
        // On the last ply (left == 1) only checks can mate.
        const chess::Board& rb = b.raw_board();
        chess::Movelist check_cap, checks, captures, quiet;
        for (const chess::Move m : tom.moves) {
            const bool chk = rb.givesCheck(m) != chess::CheckType::NO_CHECK;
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
                if (!push(m, prev_ws)) return false;
                const bool ok = defend(ply + 1, left - 1);
                pop(prev_ws);
                if (out) return false;
                if (ok) {
                    if (ply == 0) mate_move = m.move();
                    if (tt) tt->store_bounds(key, sig, atk_pov, atk_pov,
                                             static_cast<int16_t>(left), m.move());
                    return true;
                }
            }
        }
        if (tt && !out) {
            tt->store_disproof(key, sig, /*is_atk=*/true,
                               static_cast<uint8_t>(std::min(left, 255)));
        }
        return false;
    }

    // defender to move: true when every move is mated within `left` plies
    bool defend(int ply, int left) {
        if (left < 2) {
            // Leaf checkmate test (left == 0): never probe or store in TT.
            const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
            // a nonzero terminal is always the side to move mated
            return tom.terminal_value && *tom.terminal_value != 0.0f;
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
                        if (e->end_plies <= left) {
                            tt->note_proof_hit();
                            return true;
                        }
                    } else if (ply > 0) {
                        // Proven draw or defender win (at ply == 0 we must set refuter).
                        tt->note_proof_hit();
                        return false;
                    }
                } else if (ply > 0 && e->no_def_plies >= left) {
                    tt->note_disproof_hit();
                    return false;
                }
            }
        }

        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        // a nonzero terminal is always the side to move mated
        if (tom.terminal_value) return *tom.terminal_value != 0.0f;
        for (const chess::Move m : tom.moves) {
            uint64_t prev_ws = 0;
            if (!push(m, prev_ws)) return false;
            const bool ok = attack(ply + 1, left - 1);
            pop(prev_ws);
            if (out) return false;
            if (!ok) {
                if (ply == 0) refuter = m.move();
                if (tt) tt->store_disproof(key, sig, /*is_atk=*/false,
                                           static_cast<uint8_t>(std::min(left, 255)));
                return false;
            }
        }
        // Every legal move is mated within `left` plies.
        // At ply == 0, mate_scout stores the exact `longest` defence move.
        if (tt && ply > 0) {
            tt->store_bounds(key, sig, atk_pov, atk_pov,
                             static_cast<int16_t>(left), tom.moves[0].move());
        }
        return true;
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
    // a loss plays the escape found at d - 2, the longest; at d = 2, any move
    uint16_t longest = tom.moves[0].move();
    for (int d = 1; d <= lim.plies && !s.out; ++d) {
        if (d % 2 ? s.attack(0, d) : s.defend(0, d)) {
            r.result = d % 2 ? 1 : -1;
            r.plies = d;
            r.move = d % 2 ? s.mate_move : longest;
            if (tt && d % 2 == 0) {
                const int8_t atk_pov = b.white_to_move() ? -1 : 1;
                tt->store_bounds(b.cache_key(tom.rep), s.cur_proof_sig(),
                                 atk_pov, atk_pov, static_cast<int16_t>(d), r.move);
            }
            break;
        }
        if (d % 2 == 0) longest = s.refuter;
    }
    r.nodes = s.nodes;
    r.timed_out = s.out && s.nodes < s.budget;
    return r;
}
