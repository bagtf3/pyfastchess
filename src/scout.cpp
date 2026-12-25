#include "scout.hpp"
#include "fast_checks.hpp"
#include "mate_tt.hpp"
#include "singleton_registry.hpp"
#include <algorithm>

namespace {

constexpr int kNone = -1;

#ifndef SCOUT_TT_MIN
#define SCOUT_TT_MIN 1
#endif
#ifndef SCOUT_REPLY
#define SCOUT_REPLY 0
#endif
// shallowest `left` that reads and writes the MateTT
constexpr int kMinTTLeft = SCOUT_TT_MIN;

struct MoveBuf {
    uint16_t m[chess::constants::MAX_MOVES];
    int n = 0;
    void add(chess::Move x) noexcept { m[n++] = x.move(); }
};

bool is_tactical(const chess::Board& b, chess::Move m) noexcept {
    return b.isCapture(m) || m.typeOf() == chess::Move::PROMOTION;
}

struct Scout {
    chess::Board& b;
    MateTT* tt = nullptr;
    uint64_t window_sum = 0;
    uint64_t nodes = 0;
    uint64_t budget = 0;
    bool timed = false;
    std::chrono::steady_clock::time_point deadline;
    bool out = false;        // budget spent: every answer since is "no proof"
    uint16_t mate_move = 0;  // the attacker's first move in a proof
    uint16_t longest = 0;    // the root defender's move with the longest mate
    uint16_t escape[256]{};  // per ply: the last reply that got away

    Scout(chess::Board& board, MateTT* t, uint64_t ws)
        : b(board), tt(t), window_sum(ws) {}

    bool spend() {
        if (nodes >= budget ||
            (timed && nodes && (nodes & (kClockEvery - 1)) == 0 &&
             std::chrono::steady_clock::now() >= deadline)) {
            out = true;
            return false;
        }
        ++nodes;
        return true;
    }

    // left: plies the child is searched to; window_sum only feeds the TT
    void push(chess::Move m, int left) {
        const uint64_t parent_hash = b.hash();
        b.makeMove(m);
        if (left >= kMinTTLeft)
            window_sum = b.halfMoveClock() == 0 ? 0ULL : window_sum + mix64(parent_hash);
    }

    int repeats() const noexcept {
        return b.halfMoveClock() >= 4 ? b.countRepetitions() : 0;
    }

    uint64_t cur_proof_sig() const noexcept {
        return compute_proof_sig(window_sum, static_cast<uint8_t>(b.halfMoveClock()));
    }

    // attacker to move: plies to the mate found within `left`, kNone if none
    int attack(int ply, int left) {
        // a draw on the board is never a win for the attacker
        if (b.isHalfMoveDraw() || b.isInsufficientMaterial()) return kNone;
        const int rep = repeats();
        if (rep >= 2) return kNone;

        const int8_t atk_pov = b.sideToMove() == chess::Color::WHITE ? 1 : -1;
        const bool use_tt = tt && (left >= kMinTTLeft || ply == 0);
        uint64_t key = 0;
        uint64_t sig = 0;
        if (use_tt) {
            key = backend::Board::cache_key(b, rep);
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

        const CheckInfo ci(b);
        uint16_t best = 0;
        const int len = left == 1 ? mate_in_one(ci, best) : search(ci, ply, left, best);
        if (len != kNone) {
            if (ply == 0) mate_move = best;
            if (use_tt)
                tt->store_bounds(key, sig, atk_pov, atk_pov, static_cast<int16_t>(len), best);
        } else if (use_tt && !out) {
            tt->store_disproof(key, sig, /*is_atk=*/true,
                               static_cast<uint8_t>(std::min(left, 255)));
        }
        return len;
    }

    // On the last ply only a check can mate. Capturing checks go first.
    int mate_in_one(const CheckInfo& ci, uint16_t& best) {
        chess::Movelist ml;
        checking_moves(b, ci, ml);
        for (const bool tactical : {true, false}) {
            for (const chess::Move m : ml) {
                if (is_tactical(b, m) != tactical) continue;
                if (!spend()) return kNone;
                b.makeMove(m);
                const bool mated = no_evasion(b);
                b.unmakeMove(m);
                if (mated) {
                    best = m.move();
                    return 1;
                }
            }
        }
        return kNone;
    }

    // Move ordering: check+capture, check, capture, everything else.
    int search(const CheckInfo& ci, int ply, int left, uint16_t& best) {
        chess::Movelist ml;
        chess::movegen::legalmoves(ml, b);
        MoveBuf order[4];
        for (const chess::Move m : ml)
            order[(ci.gives_check(b, m) ? 0 : 2) + (is_tactical(b, m) ? 0 : 1)].add(m);
        for (const MoveBuf& mb : order) {
            for (int i = 0; i < mb.n; ++i) {
                const chess::Move m(mb.m[i]);
                if (!spend()) return kNone;
                const uint64_t ws = window_sum;
                push(m, left - 1);
                const int dl = defend(ply + 1, left - 1);
                b.unmakeMove(m);
                window_sum = ws;
                if (out) return kNone;
                if (dl != kNone) {
                    best = m.move();
                    return dl + 1;
                }
            }
        }
        return kNone;
    }

    // defender to move, left >= 2: plies to the longest mate found when every
    // move is mated within `left`, kNone if some move escapes
    int defend(int ply, int left) {
        if (b.isHalfMoveDraw()) return is_checkmated(b) ? 0 : kNone;
        if (b.isInsufficientMaterial()) return kNone;
        const int rep = repeats();
        if (rep >= 2) return kNone;

        // Attacker is the opponent of the side to move.
        const int8_t atk_pov = b.sideToMove() == chess::Color::WHITE ? -1 : 1;
        const bool use_tt = tt && (left >= kMinTTLeft || ply == 0);
        uint64_t key = 0;
        uint64_t sig = 0;
        if (use_tt) {
            key = backend::Board::cache_key(b, rep);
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

        chess::Movelist ml;
        chess::movegen::legalmoves(ml, b);
        if (ml.empty()) return b.inCheck() ? 0 : kNone;
#if SCOUT_REPLY
        // the reply that last got away at this ply goes first
        for (int i = 1; i < ml.size(); ++i) {
            if (ml[i].move() == escape[ply]) {
                std::swap(ml[0], ml[i]);
                break;
            }
        }
#endif
        int worst = 0;
        uint16_t worst_move = ml[0].move();
        for (const chess::Move m : ml) {
            if (!spend()) return kNone;
            const uint64_t ws = window_sum;
            push(m, left - 1);
            const int al = attack(ply + 1, left - 1);
            b.unmakeMove(m);
            window_sum = ws;
            if (out) return kNone;
            if (al == kNone) {
                escape[ply] = m.move();
                if (use_tt)
                    tt->store_disproof(key, sig, /*is_atk=*/false,
                                       static_cast<uint8_t>(std::min(left, 255)));
                return kNone;
            }
            if (al + 1 > worst) {
                worst = al + 1;
                worst_move = m.move();
            }
        }
        if (ply == 0) longest = worst_move;
        if (use_tt)
            tt->store_bounds(key, sig, atk_pov, atk_pov, static_cast<int16_t>(worst),
                             worst_move);
        return worst;
    }
};

// The scout's own board, kept so a call allocates nothing.
chess::Board& scratch_board(const chess::Board& from) {
    static thread_local chess::Board b;
    b = from;
    b.reservePrevStates(from.prevStatesSize() + 64);
    return b;
}

}  // namespace

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim) {
    return mate_scout(b, lim, &mate_tt(), compute_window_sum(b));
}

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim,
                       MateTT* tt, uint64_t root_window_sum) {
    const auto t0 = std::chrono::steady_clock::now();
    ScoutResult r;
    if (lim.plies <= 0) return r;
    if (b.terminal_or_legal_moves().terminal_value) return r;

    Scout s(scratch_board(b.raw_board()), tt, root_window_sum);
    s.budget = lim.nodes > 0 ? static_cast<uint64_t>(lim.nodes) : UINT64_MAX;
    s.timed = lim.time_us > 0;
    s.deadline = t0 + std::chrono::microseconds(lim.time_us);
    const int d_start = (lim.side < 0) ? 2 : 1;
    const int d_step = (lim.side != 0) ? 2 : 1;
    for (int d = d_start; d <= lim.plies && !s.out; d += d_step) {
        const int len = d % 2 ? s.attack(0, d) : s.defend(0, d);
        if (!s.out) r.depth_done = d;
        if (len != kNone) {
            r.result = d % 2 ? 1 : -1;
            r.plies = len;
            r.move = d % 2 ? s.mate_move : s.longest;
            break;
        }
    }
    r.nodes = s.nodes;
    r.timed_out = s.out && s.nodes < s.budget;
    return r;
}
