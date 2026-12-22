#pragma once
#include "chess.hpp"

// Exact shortcuts for the mate scout's two hot tests. Both agree with the
// slow path on every legal position; bench/scout/scout_bench.cpp verify
// checks that.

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

        const Bitboard kbb = Bitboard::fromSquare(ksq);
        Bitboard diag = attacks::bishop(ksq, 0ull) & own &
                        b.pieces(PieceType::BISHOP, PieceType::QUEEN);
        while (diag) {
            const Square s = diag.pop();
            add(attacks::bishop(ksq, Bitboard::fromSquare(s)) &
                attacks::bishop(s, kbb), occ, own);
        }
        Bitboard orth = attacks::rook(ksq, 0ull) & own &
                        b.pieces(PieceType::ROOK, PieceType::QUEEN);
        while (orth) {
            const Square s = orth.pop();
            add(attacks::rook(ksq, Bitboard::fromSquare(s)) &
                attacks::rook(s, kbb), occ, own);
        }
    }

    void add(chess::Bitboard between, chess::Bitboard occ,
             chess::Bitboard own) noexcept {
        const chess::Bitboard blk = between & occ;
        if (blk.count() != 1 || !(blk & own)) return;
        disc |= blk;
        disc_sq[n_disc] = blk.lsb();
        ray[n_disc++] = between;
    }

    bool gives_check(const chess::Board& b, chess::Move m) const noexcept {
        using namespace chess;
        if (m.typeOf() != Move::NORMAL) return b.givesCheck(m) != CheckType::NO_CHECK;
        const Bitboard to = Bitboard::fromSquare(m.to());
        if (direct[b.at<PieceType>(m.from())] & to) return true;
        if (!(disc & Bitboard::fromSquare(m.from()))) return false;
        const int from = m.from().index();
        int i = 0;
        while (disc_sq[i] != from) ++i;
        return !(ray[i] & to);
    }
};

// True iff the side to move is checkmated under the backend's terminal rules
// (backend::Board::terminal_or_legal_moves: mate outranks the fifty-move
// rule; insufficient material and threefold repetition come before mate).
// King moves are generated first and any one ends the test.
inline bool is_checkmated(const chess::Board& b) noexcept {
    using namespace chess;
    if (!b.inCheck()) return false;
    const bool fifty = b.isHalfMoveDraw();
    if (!fifty && b.isInsufficientMaterial()) return false;
    Movelist ml;
    movegen::legalmoves(ml, b, PieceGenType::KING);
    if (!ml.empty()) return false;
    movegen::legalmoves(ml, b, PieceGenType::PAWN | PieceGenType::KNIGHT |
                                   PieceGenType::BISHOP | PieceGenType::ROOK |
                                   PieceGenType::QUEEN);
    if (!ml.empty()) return false;
    return fifty || b.countRepetitions() < 2;
}
