#include "scout.hpp"
#include "fast_checks.hpp"
#include "mate_tt.hpp"
#include "singleton_registry.hpp"
#include <algorithm>

#include <cstdio>
#include <cstdlib>

// TEMP switch: 0 = today, 1 = use too-long stored wins, 2 = also look the
// root's children up first. TEMP counters, printed at exit.
static int ttw_mode() {
    static const int m = std::getenv("SCOUT_TTW") ? std::atoi(std::getenv("SCOUT_TTW")) : 0;
    return m;
}
struct TtwCount {
    unsigned long long calls = 0, met = 0, met_lost = 0, plain = 0, composed = 0,
        root_probe = 0, shorter = 0;
    ~TtwCount() {
        if (std::getenv("SCOUT_COUNT"))
            std::fprintf(stderr, "ttw mode=%d calls=%llu met_long_win=%llu "
                         "of_those_no_result=%llu found_within_depth=%llu "
                         "found_from_stored_wins=%llu at_first_look=%llu\n",
                         ttw_mode(), calls, met, met_lost, plain, composed, root_probe);
    }
};
static TtwCount ttw;

namespace {

constexpr int kNone = -1;
constexpr int kMaxPly = 255;

// Shallowest `left` that reads and writes the MateTT below the root: closer
// to the leaves a table access costs more than the search it saves.
constexpr int kMinTTLeft = 3;

struct MoveBuf {
    uint16_t m[chess::constants::MAX_MOVES];
    int n = 0;
    void add(chess::Move x) noexcept { m[n++] = x.move(); }
};

bool is_tactical(const chess::Board& b, chess::Move m) noexcept {
    return b.isCapture(m) || m.typeOf() == chess::Move::PROMOTION;
}

// True only for a legal piece move or single pawn push, no promotion, of the
// side to move, which must not be in check. False means "not known to be legal".
bool legal_quiet(const chess::Board& b, chess::Move m) noexcept {
    using namespace chess;
    if (!m.move() || m.typeOf() != Move::NORMAL) return false;
    const Color us = b.sideToMove();
    const Square from = m.from(), to = m.to();
    const Bitboard t = Bitboard::fromSquare(to);
    const Piece pc = b.at(from);
    if (pc == Piece::NONE || pc.color() != us || (b.us(us) & t)) return false;
    const PieceType pt = pc.type();
    if (pt == PieceType::KING)
        return static_cast<bool>(attacks::king(from) & t) && !b.isAttacked(to, ~us);
    if (pt == PieceType::PAWN) {
        const int step = us == Color::WHITE ? 8 : -8;
        if (to.index() != from.index() + step || (b.occ() & t)) return false;
        if (to.rank() == Rank::RANK_1 || to.rank() == Rank::RANK_8) return false;
    } else {
        const Bitboard reach = pt == PieceType::KNIGHT   ? attacks::knight(from)
                               : pt == PieceType::BISHOP ? attacks::bishop(from, b.occ())
                               : pt == PieceType::ROOK   ? attacks::rook(from, b.occ())
                                                         : attacks::queen(from, b.occ());
        if (!(reach & t)) return false;
    }
    return !(pinned_pieces(b, us, b.kingSq(us)) & Bitboard::fromSquare(from));
}

struct Scout {
    chess::Board& b;
    MateTT* tt = nullptr;
    uint64_t window_sum = 0;
    uint64_t nodes = 0;
    uint64_t by_history = 0;  // draws by history met, in or out of the TT
    uint64_t budget = 0;
    bool timed = false;
    std::chrono::steady_clock::time_point deadline;
    bool out = false;        // budget spent: every answer since is "no proof"
    uint16_t mate_move = 0;  // the attacker's first move in a proof
    bool met_long = false;
    uint16_t longest = 0;    // the root defender's move with the longest mate
    uint16_t escape[kMaxPly + 1]{};  // per ply: the last reply that got away
    uint16_t mater[kMaxPly + 1]{};   // per ply: the last attacking move that mated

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

    bool drawn() const noexcept {
        return b.isHalfMoveDraw() || b.isInsufficientMaterial() || repeats() >= 2;
    }

    int repeats() const noexcept {
        return b.halfMoveClock() >= 4 ? b.countRepetitions() : 0;
    }

    // h0: by_history when the node was entered
    void store_disproof(uint64_t key, uint64_t sig, uint64_t h0, bool is_atk, int left) {
        tt->store_disproof(key, by_history == h0 ? kAnyHistory : sig, is_atk,
                           static_cast<uint8_t>(std::min(left, 255)));
    }

    // a stored disproof to at least `left` plies; e: the entry under this
    // history's own sig, if any
    bool disproved(const MateTTEntry* e, uint64_t key, bool is_atk, int left) {
        auto covers = [&](const MateTTEntry* x) {
            return x && (is_atk ? x->no_atk_plies : x->no_def_plies) >= left;
        };
        if (!covers(tt->lookup(key, kAnyHistory))) {
            if (!covers(e)) return false;
            ++by_history;
        }
        tt->note_disproof_hit();
        return true;
    }

    uint64_t cur_proof_sig() const noexcept {
        return compute_proof_sig(window_sum, static_cast<uint8_t>(b.halfMoveClock()));
    }

    // attacker to move: plies to the mate found within `left`, kNone if none
    int attack(int ply, int left) {
        if (left < kMinTTLeft && ply > 0) {
            uint16_t m = 0;
            const int len = mate_in_one(CheckInfo(b), m);
            // a drawn position only matters if there was a mate to lose
            if (len == kNone || !drawn()) return len;
            ++by_history;
            return kNone;
        }
        // a draw on the board is never a win for the attacker
        if (b.isInsufficientMaterial()) return kNone;
        const uint64_t h0 = by_history;
        const int rep = repeats();
        if (rep >= 2 || b.isHalfMoveDraw()) {
            ++by_history;
            return kNone;
        }

        const int8_t atk_pov = b.sideToMove() == chess::Color::WHITE ? 1 : -1;
        const bool use_tt = tt && (left >= kMinTTLeft || ply == 0);
        uint64_t key = 0;
        uint64_t sig = 0;
        int known = kNone;        // a stored win longer than left
        uint16_t known_move = 0;
        if (use_tt) {
            key = backend::Board::cache_key(b, rep);
            sig = cur_proof_sig();
            const MateTTEntry* e = tt->lookup(key, sig);
            if (e && e->is_proven()) {
                if (e->lo == atk_pov) {
                    if (e->end_plies <= left && (ply > 0 || e->proof_move != 0)) {
                        tt->note_proof_hit();
                        if (ply == 0) mate_move = e->proof_move;
                        return e->end_plies;
                    }
                    met_long = true;
                    if (ttw_mode() && e->proof_move) {
                        known = e->end_plies;
                        known_move = e->proof_move;
                        if (disproved(e, key, /*is_atk=*/true, left)) {
                            if (ply == 0) mate_move = known_move;
                            return known;
                        }
                    }
                } else {
                    // Proven draw or defender win: attacker cannot force mate.
                    tt->note_proof_hit();
                    ++by_history;
                    return kNone;
                }
            } else if (disproved(e, key, /*is_atk=*/true, left)) {
                return kNone;
            }
        }

        const CheckInfo ci(b);
        uint16_t best = 0;
        int len = left == 1 ? mate_in_one(ci, best) : search(ci, ply, left, best);
        if (len != kNone && use_tt)
            tt->store_bounds(key, sig, atk_pov, atk_pov, static_cast<int16_t>(len), best);
        if ((len == kNone || len > left) && use_tt && !out)
            store_disproof(key, sig, h0, /*is_atk=*/true, left);
        if (known != kNone && (len == kNone || known <= len)) {
            len = known;
            best = known_move;
        }
        if (len != kNone && ply == 0) mate_move = best;
        return len;
    }

    // On the last ply only a check can mate.
    int mate_in_one(const CheckInfo& ci, uint16_t& best) {
        chess::Movelist ml;
        checking_moves(b, ci, ml);
        for (const chess::Move m : ml) {
            if (!spend()) return kNone;
            if (mates_by(b, m)) {
                best = m.move();
                return 1;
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
        // the move that last mated at this ply leads its group
        for (MoveBuf& mb : order)
            for (int i = 1; i < mb.n; ++i)
                if (mb.m[i] == mater[ply]) std::swap(mb.m[0], mb.m[i]);
        int won = kNone;
        for (const MoveBuf& mb : order) {
            const bool chk = &mb < order + 2;
            for (int i = 0; i < mb.n; ++i) {
                const chess::Move m(mb.m[i]);
                if (!spend()) return won;
                const uint64_t ws = window_sum;
                push(m, left - 1);
                const int dl = defend(ply + 1, left - 1, chk);
                b.unmakeMove(m);
                window_sum = ws;
                if (dl != kNone && (won == kNone || dl + 1 < won)) {
                    won = dl + 1;
                    best = m.move();
                    if (won <= left) {
                        mater[ply] = best;
                        return won;
                    }
                }
                if (out) return won;
            }
        }
        return won;
    }

    int from_known(int known, uint16_t move, int ply) {
        if (known != kNone && ply == 0) longest = move;
        return known;
    }

    // The root's children in the TT: the win they add up to, kNone if none.
    int first_look(bool atk, uint16_t& move) {
        const int8_t win = (b.sideToMove() == chess::Color::WHITE) == atk ? 1 : -1;
        chess::Movelist ml;
        chess::movegen::legalmoves(ml, b);
        int got = kNone;
        for (const chess::Move m : ml) {
            const uint64_t ws = window_sum;
            push(m, kMinTTLeft);
            const MateTTEntry* e = nullptr;
            if (!drawn())
                e = tt->lookup(backend::Board::cache_key(b, repeats()), cur_proof_sig());
            const int len = e && e->is_proven() && e->lo == win ? e->end_plies + 1 : kNone;
            b.unmakeMove(m);
            window_sum = ws;
            if (len == kNone) {
                if (!atk) return kNone;
                continue;
            }
            if (got == kNone || (atk ? len < got : len > got)) {
                got = len;
                move = m.move();
            }
        }
        return got;
    }

    // defender to move, left >= 2: plies to the longest mate found when every
    // move is mated within `left`, kNone if some move escapes. chk: in check
    int defend(int ply, int left, bool chk) {
        // without the TT the draw rules can wait until a mate needs refuting
        const bool lazy = left < kMinTTLeft && ply > 0;
        const uint64_t h0 = by_history;
        int rep = 0;
        if (!lazy) {
            if (b.isHalfMoveDraw() && is_checkmated(b)) return 0;
            if (b.isInsufficientMaterial()) return kNone;
            rep = repeats();
            if (rep >= 2 || b.isHalfMoveDraw()) {
                ++by_history;
                return kNone;
            }
        }

        // Attacker is the opponent of the side to move.
        const int8_t atk_pov = b.sideToMove() == chess::Color::WHITE ? -1 : 1;
        const bool use_tt = tt && (left >= kMinTTLeft || ply == 0);
        uint64_t key = 0;
        uint64_t sig = 0;
        int known = kNone;        // a stored win longer than left
        uint16_t known_move = 0;
        if (use_tt) {
            key = backend::Board::cache_key(b, rep);
            sig = cur_proof_sig();
            const MateTTEntry* e = tt->lookup(key, sig);
            if (e && e->is_proven()) {
                if (e->lo == atk_pov) {
                    if (e->end_plies <= left && (ply > 0 || e->proof_move != 0)) {
                        tt->note_proof_hit();
                        if (ply == 0) longest = e->proof_move;
                        return e->end_plies;
                    }
                    met_long = true;
                    if (ttw_mode() && e->proof_move) {
                        known = e->end_plies;
                        known_move = e->proof_move;
                        if (disproved(e, key, /*is_atk=*/false, left)) {
                            if (ply == 0) longest = known_move;
                            return known;
                        }
                    }
                } else {
                    // Proven draw or defender win: defender escapes.
                    tt->note_proof_hit();
                    ++by_history;
                    return kNone;
                }
            } else if (disproved(e, key, /*is_atk=*/false, left)) {
                return kNone;
            }
        }

        int worst = 0;
        uint16_t worst_move = 0;
        uint16_t tried = 0;
        // the reply that last got away at this ply goes first, before any
        // other move is generated
        if (!chk && legal_quiet(b, chess::Move(escape[ply]))) {
            tried = escape[ply];
            if (!spend()) return from_known(known, known_move, ply);
            const uint64_t ws = window_sum;
            push(chess::Move(tried), left - 1);
            const int al = attack(ply + 1, left - 1);
            b.unmakeMove(chess::Move(tried));
            window_sum = ws;
            if (out) return from_known(known, known_move, ply);
            if (al == kNone || (al > left - 1 && known != kNone)) {
                if (use_tt) store_disproof(key, sig, h0, /*is_atk=*/false, left);
                return from_known(known, known_move, ply);
            }
            worst = al + 1;
            worst_move = tried;
        }

        chess::Movelist ml;
        chess::movegen::legalmoves(ml, b);
        if (ml.empty()) return b.inCheck() ? 0 : kNone;
        // the reply that last got away at this ply goes first
        for (int i = 1; i < ml.size(); ++i) {
            if (ml[i].move() == escape[ply]) {
                std::swap(ml[0], ml[i]);
                break;
            }
        }
        for (const chess::Move m : ml) {
            if (m.move() == tried) continue;
            if (!spend()) return from_known(known, known_move, ply);
            const uint64_t ws = window_sum;
            push(m, left - 1);
            const int al = attack(ply + 1, left - 1);
            b.unmakeMove(m);
            window_sum = ws;
            if (out) return from_known(known, known_move, ply);
            if (al == kNone || (al > left - 1 && known != kNone)) {
                escape[ply] = m.move();
                if (use_tt) store_disproof(key, sig, h0, /*is_atk=*/false, left);
                return from_known(known, known_move, ply);
            }
            if (al + 1 > worst) {
                worst = al + 1;
                worst_move = m.move();
            }
        }
        if (lazy && drawn()) {
            ++by_history;
            return kNone;
        }
        if (worst > left && use_tt) store_disproof(key, sig, h0, /*is_atk=*/false, left);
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
    // the shortest win put together from stored ones, longer than the depth
    // that found it; returned if no depth finds one of its own
    int won = kNone, won_res = 0;
    uint16_t won_move = 0;
    auto keep = [&](int len, int res, uint16_t mv) {
        if (mv && (won == kNone || len < won)) {
            won = len;
            won_res = res;
            won_move = mv;
        }
    };
    if (ttw_mode() >= 2 && tt && !tt->empty()) {
        for (const int res : {1, -1}) {
            if (lim.side && lim.side != res) continue;
            uint16_t mv = 0;
            const int len = s.first_look(res > 0, mv);
            if (len != kNone) {
                keep(len, res, mv);
                ++ttw.root_probe;
                break;
            }
        }
    }
    const int d_start = (lim.side < 0) ? 2 : 1;
    const int d_step = (lim.side != 0) ? 2 : 1;
    for (int d = d_start; d <= std::min(lim.plies, kMaxPly) && !s.out; d += d_step) {
        if (won != kNone && d >= won) break;  // nothing shorter is left
        const int len = d % 2 ? s.attack(0, d) : s.defend(0, d, b.in_check());
        if (!s.out) r.depth_done = d;
        if (len > d) {
            keep(len, d % 2 ? 1 : -1, d % 2 ? s.mate_move : s.longest);
        } else if (len != kNone) {
            r.result = d % 2 ? 1 : -1;
            r.plies = len;
            r.move = d % 2 ? s.mate_move : s.longest;
            break;
        }
    }
    ++ttw.calls;
    ttw.met += s.met_long;
    ttw.met_lost += s.met_long && !r.result;
    if (r.result) {
        ++ttw.plain;
    } else if (won != kNone) {
        ++ttw.composed;
        r.result = won_res;
        r.plies = won;
        r.move = won_move;
    }
    r.nodes = s.nodes;
    r.timed_out = s.out && s.nodes < s.budget;
    return r;
}
