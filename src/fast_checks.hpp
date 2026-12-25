#pragma once
#include <cstdint>
#include "chess.hpp"

// Exact shortcuts for the mate scout's hot tests. Each agrees with the slow
// path on every legal position; bench/scout/scout_bench.cpp verify checks that.

// Squares strictly between two aligned squares, 0 when not aligned.
struct BetweenTable {
    uint64_t v[64][64]{};
    BetweenTable() {
        using namespace chess;
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                if (i == j) continue;
                const Square a(i), b(j);
                const Bitboard abb = Bitboard::fromSquare(a);
                const Bitboard bbb = Bitboard::fromSquare(b);
                if (attacks::bishop(a, 0ull) & bbb)
                    v[i][j] = (attacks::bishop(a, bbb) & attacks::bishop(b, abb)).getBits();
                else if (attacks::rook(a, 0ull) & bbb)
                    v[i][j] = (attacks::rook(a, bbb) & attacks::rook(b, abb)).getBits();
            }
        }
    }
};
inline const BetweenTable kBetween;

inline chess::Bitboard between(chess::Square a, chess::Square b) noexcept {
    return kBetween.v[a.index()][b.index()];
}

// Check test for the side to move's moves, set up once per position:
// gives_check(b, m) == (b.givesCheck(m) != NO_CHECK). Non-normal moves
// (promotion, en passant, castling) go to givesCheck itself.
struct CheckInfo {
    chess::Bitboard direct[6];  // per moving piece type: squares that check
    chess::Bitboard disc = 0;   // own pieces that alone block an own slider
    chess::Bitboard ray[8];     // squares between the king and that slider
    int disc_sq[8];
    int n_disc = 0;

    explicit CheckInfo(const chess::Board& b) noexcept {
        using namespace chess;
        const Color us = b.sideToMove();
        const Square ksq = b.kingSq(~us);
        const Bitboard occ = b.occ();
        const Bitboard own = b.us(us);
        const Bitboard bishop = attacks::bishop(ksq, occ);
        const Bitboard rook = attacks::rook(ksq, occ);
        direct[static_cast<int>(PieceType::PAWN)] = attacks::pawn(~us, ksq);
        direct[static_cast<int>(PieceType::KNIGHT)] = attacks::knight(ksq);
        direct[static_cast<int>(PieceType::BISHOP)] = bishop;
        direct[static_cast<int>(PieceType::ROOK)] = rook;
        direct[static_cast<int>(PieceType::QUEEN)] = bishop | rook;
        direct[static_cast<int>(PieceType::KING)] = 0ull;

        Bitboard snipers =
            ((attacks::bishop(ksq, 0ull) & b.pieces(PieceType::BISHOP, PieceType::QUEEN)) |
             (attacks::rook(ksq, 0ull) & b.pieces(PieceType::ROOK, PieceType::QUEEN))) &
            own;
        while (snipers) {
            const Bitboard line = between(ksq, snipers.pop());
            const Bitboard blk = line & occ;
            if (blk.count() != 1 || !(blk & own)) continue;
            disc |= blk;
            disc_sq[n_disc] = blk.lsb();
            ray[n_disc++] = line;
        }
    }

    // squares that uncover a check when the blocker on `from` lands there
    chess::Bitboard uncovers(int from) const noexcept {
        int i = 0;
        while (disc_sq[i] != from) ++i;
        return ~ray[i];
    }

    bool gives_check(const chess::Board& b, chess::Move m) const noexcept {
        using namespace chess;
        if (m.typeOf() != Move::NORMAL) return b.givesCheck(m) != CheckType::NO_CHECK;
        const Bitboard to = Bitboard::fromSquare(m.to());
        if (direct[b.at<PieceType>(m.from())] & to) return true;
        if (!(disc & Bitboard::fromSquare(m.from()))) return false;
        return static_cast<bool>(uncovers(m.from().index()) & to);
    }
};

// Own pieces that may not leave the line to their king.
inline chess::Bitboard pinned_pieces(const chess::Board& b, chess::Color us,
                                     chess::Square ksq) noexcept {
    using namespace chess;
    const Bitboard opp = b.us(~us), occ = b.occ();
    Bitboard snipers =
        ((attacks::bishop(ksq, opp) & b.pieces(PieceType::BISHOP, PieceType::QUEEN)) |
         (attacks::rook(ksq, opp) & b.pieces(PieceType::ROOK, PieceType::QUEEN))) &
        opp;
    Bitboard pinned = 0ull;
    while (snipers) {
        const Bitboard blk = between(ksq, snipers.pop()) & occ;
        if (blk.count() == 1) pinned |= blk;
    }
    return pinned;
}

// The enemy pieces checking the king of `us` on ksq.
inline chess::Bitboard checkers_of(const chess::Board& b, chess::Color us,
                                   chess::Square ksq) noexcept {
    using namespace chess;
    const Bitboard occ = b.occ();
    return ((attacks::pawn(us, ksq) & b.pieces(PieceType::PAWN)) |
            (attacks::knight(ksq) & b.pieces(PieceType::KNIGHT)) |
            (attacks::bishop(ksq, occ) & b.pieces(PieceType::BISHOP, PieceType::QUEEN)) |
            (attacks::rook(ksq, occ) & b.pieces(PieceType::ROOK, PieceType::QUEEN))) &
           b.us(~us);
}

// True iff the side to move, known to be in check, has no legal move. That is
// checkmate under every terminal rule: mate outranks the fifty-move rule, too
// little material cannot mate, and a mated position ends the game, so it
// cannot be a repeat.
inline bool no_evasion(const chess::Board& b) noexcept {
    using namespace chess;
    const Color us = b.sideToMove();
    const Color them = ~us;
    const Square ksq = b.kingSq(us);
    const Bitboard own = b.us(us), opp = b.us(them), occ = own | opp;
    const Bitboard diag = b.pieces(PieceType::BISHOP, PieceType::QUEEN);
    const Bitboard orth = b.pieces(PieceType::ROOK, PieceType::QUEEN);
    const Bitboard knights = b.pieces(PieceType::KNIGHT);
    const Bitboard opp_pawns = b.pieces(PieceType::PAWN, them);

    const Bitboard occ_no_king = occ ^ Bitboard::fromSquare(ksq);
    Bitboard esc = attacks::king(ksq) & ~own & ~attacks::king(b.kingSq(them));
    while (esc) {
        const Square s = esc.pop();
        if (attacks::pawn(us, s) & opp_pawns) continue;
        if (attacks::knight(s) & knights & opp) continue;
        if (attacks::bishop(s, occ_no_king) & diag & opp) continue;
        if (attacks::rook(s, occ_no_king) & orth & opp) continue;
        return false;
    }

    const Bitboard checkers = checkers_of(b, us, ksq);
    if (checkers.count() > 1) return true;
    if (b.enpassantSq() != Square::NO_SQ) {
        Movelist ml;
        movegen::legalmoves(ml, b, PieceGenType::PAWN);
        if (!ml.empty()) return false;
    }

    // a pinned piece can neither take the checker nor block another line
    const Square csq = checkers.lsb();
    const Bitboard avail = own & ~pinned_pieces(b, us, ksq);
    const Bitboard pawns = b.pieces(PieceType::PAWN) & avail;
    if (attacks::pawn(them, csq) & pawns) return false;
    const Bitboard block = between(ksq, csq);
    if (block) {
        const uint64_t pw = pawns.getBits(), empty = ~occ.getBits();
        const bool white = us == Color::WHITE;
        const uint64_t one = (white ? pw << 8 : pw >> 8) & empty;
        const uint64_t two = (white ? (one & 0x0000000000FF0000ULL) << 8
                                    : (one & 0x0000FF0000000000ULL) >> 8) & empty;
        if ((one | two) & block.getBits()) return false;
    }
    Bitboard target = block | checkers;
    while (target) {
        const Square t = target.pop();
        if (attacks::knight(t) & knights & avail) return false;
        if (attacks::bishop(t, occ) & diag & avail) return false;
        if (attacks::rook(t, occ) & orth & avail) return false;
    }
    return true;
}

// True iff the side to move is checkmated under the backend's terminal rules.
inline bool is_checkmated(const chess::Board& b) noexcept {
    return b.inCheck() && no_evasion(b);
}

// no_evasion after the checking move m, m not played. Moves whose piece is not
// simply lifted and dropped (pawns, castling) are played on the board.
inline bool mates_by(chess::Board& b, chess::Move m) noexcept {
    using namespace chess;
    const PieceType pt = b.at<PieceType>(m.from());
    if (m.typeOf() != Move::NORMAL || pt == PieceType::PAWN) {
        b.makeMove(m);
        const bool mated = no_evasion(b);
        b.unmakeMove(m);
        return mated;
    }
    const Color them = b.sideToMove();  // the attacker
    const Color us = ~them;
    const Square ksq = b.kingSq(us);
    const Bitboard f = Bitboard::fromSquare(m.from()), t = Bitboard::fromSquare(m.to());
    const Bitboard own = b.us(us) & ~t;
    const Bitboard opp = (b.us(them) ^ f) | t;
    const Bitboard occ = own | opp;
    auto moved = [&](Bitboard set, bool has) {
        return has ? (set & ~f) | t : set & ~t;
    };
    const bool queen = pt == PieceType::QUEEN;
    const Bitboard diag = moved(b.pieces(PieceType::BISHOP, PieceType::QUEEN),
                                queen || pt == PieceType::BISHOP);
    const Bitboard orth = moved(b.pieces(PieceType::ROOK, PieceType::QUEEN),
                                queen || pt == PieceType::ROOK);
    const Bitboard knights = moved(b.pieces(PieceType::KNIGHT), pt == PieceType::KNIGHT);
    const Bitboard all_pawns = b.pieces(PieceType::PAWN) & ~t;
    const Bitboard opp_pawns = all_pawns & opp;
    const Square opp_king = pt == PieceType::KING ? m.to() : b.kingSq(them);

    const Bitboard occ_no_king = occ ^ Bitboard::fromSquare(ksq);
    Bitboard esc = attacks::king(ksq) & ~own & ~attacks::king(opp_king);
    while (esc) {
        const Square s = esc.pop();
        if (attacks::pawn(us, s) & opp_pawns) continue;
        if (attacks::knight(s) & knights & opp) continue;
        if (attacks::bishop(s, occ_no_king) & diag & opp) continue;
        if (attacks::rook(s, occ_no_king) & orth & opp) continue;
        return false;
    }
    const Bitboard checkers =
        ((attacks::pawn(us, ksq) & opp_pawns) | (attacks::knight(ksq) & knights) |
         (attacks::bishop(ksq, occ) & diag) | (attacks::rook(ksq, occ) & orth)) & opp;
    if (checkers.count() > 1) return true;

    Bitboard snipers = ((attacks::bishop(ksq, opp) & diag) |
                        (attacks::rook(ksq, opp) & orth)) & opp;
    Bitboard avail = own;
    while (snipers) {
        const Bitboard blk = between(ksq, snipers.pop()) & occ;
        if (blk.count() == 1) avail &= ~blk;
    }
    const Square csq = checkers.lsb();
    const Bitboard pawns = all_pawns & avail;
    if (attacks::pawn(them, csq) & pawns) return false;
    const Bitboard block = between(ksq, csq);
    if (block) {
        const uint64_t pw = pawns.getBits(), empty = ~occ.getBits();
        const bool white = us == Color::WHITE;
        const uint64_t one = (white ? pw << 8 : pw >> 8) & empty;
        const uint64_t two = (white ? (one & 0x0000000000FF0000ULL) << 8
                                    : (one & 0x0000FF0000000000ULL) >> 8) & empty;
        if ((one | two) & block.getBits()) return false;
    }
    Bitboard target = block | checkers;
    while (target) {
        const Square s = target.pop();
        if (attacks::knight(s) & knights & avail) return false;
        if (attacks::bishop(s, occ) & diag & avail) return false;
        if (attacks::rook(s, occ) & orth & avail) return false;
    }
    return true;
}

// The legal moves that give check, in legalmoves order.
inline void checking_moves(const chess::Board& b, const CheckInfo& ci,
                           chess::Movelist& out) noexcept {
    using namespace chess;
    using PT = PieceType::underlying;
    const Color us = b.sideToMove();
    const bool white = us == Color::WHITE;
    const Square ksq = b.kingSq(us);
    const Bitboard own = b.us(us), occ = b.occ();
    out.clear();

    auto filtered = [&](int types) {
        Movelist ml;
        movegen::legalmoves(ml, b, types);
        for (const Move m : ml)
            if (ci.gives_check(b, m)) out.add(Move(m));
    };

    // the king checks by discovery, or by castling its rook onto a line
    const uint64_t rook_to = white ? 0x28ULL : 0x2800000000000000ULL;
    if (ci.disc.check(ksq.index()) ||
        (b.castlingRights().has(us) &&
         (ci.direct[static_cast<int>(PieceType::ROOK)].getBits() & rook_to)))
        filtered(PieceGenType::KING);

    // pawns: only when one could reach a checking square, uncover a line,
    // promote or take en passant
    const Bitboard pawns = b.pieces(PieceType::PAWN, us);
    const uint64_t pw = pawns.getBits();
    const uint64_t hit = ci.direct[static_cast<int>(PieceType::PAWN)].getBits();
    const uint64_t from1 = white ? hit >> 8 : hit << 8;
    const uint64_t from2 = white ? from1 >> 8 : from1 << 8;
    const uint64_t beside = ((from1 & ~0x0101010101010101ULL) >> 1) |
                            ((from1 & ~0x8080808080808080ULL) << 1);
    const uint64_t seventh = white ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
    if ((pw & (from1 | from2 | beside | seventh)) || (pw & ci.disc.getBits()) ||
        (pw && b.enpassantSq() != Square::NO_SQ))
        filtered(PieceGenType::PAWN);

    // the own king's limits, worked out when the first candidate turns up
    bool ready = false;
    Bitboard pinned = 0ull, allowed = 0ull;
    for (const PT pt : {PT::KNIGHT, PT::BISHOP, PT::ROOK, PT::QUEEN}) {
        Bitboard from_bb = b.pieces(pt, us);
        while (from_bb) {
            const Square from = from_bb.pop();
            const Bitboard fbb = Bitboard::fromSquare(from);
            Bitboard to = pt == PT::KNIGHT   ? attacks::knight(from)
                          : pt == PT::BISHOP ? attacks::bishop(from, occ)
                          : pt == PT::ROOK   ? attacks::rook(from, occ)
                                             : attacks::queen(from, occ);
            Bitboard checks = ci.direct[static_cast<int>(pt)];
            if (ci.disc & fbb) checks |= ci.uncovers(from.index());
            to &= ~own & checks;
            if (!to) continue;
            if (!ready) {
                ready = true;
                pinned = pinned_pieces(b, us, ksq);
                const Bitboard att = checkers_of(b, us, ksq);
                const int n = att.count();
                if (n == 0) allowed = ~0ull;
                if (n == 1) allowed = att | between(ksq, att.lsb());
            }
            to &= allowed;
            const bool pin = static_cast<bool>(pinned & fbb);
            while (to) {
                const Square t = to.pop();
                // a pinned piece stays on the line through its king
                if (pin && !(between(ksq, t) & fbb) &&
                    !(between(ksq, from) & Bitboard::fromSquare(t)))
                    continue;
                out.add(Move::make<Move::NORMAL>(from, t));
            }
        }
    }
}
