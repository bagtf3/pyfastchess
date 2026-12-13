#include <sstream>
#include <stdexcept>
#include <tuple>
#include <string>
#include <cstdint>
#include <cctype>
#include <algorithm>
#include <utility>
#include <optional>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <array>
#include "chess.hpp"
#include "backend.hpp"

#ifdef _MSC_VER
  #include <intrin.h>
#endif

// portable ctz for u64
static inline int ctzll_u64(uint64_t x) {
    if (x == 0) return 64;
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

namespace backend {

// ----------------- Helpers -----------------

std::string Board::color_to_char(chess::Color c) {
    return (c == chess::Color::WHITE) ? "w" : "b";
}

std::string backend::Board::reason_to_string(chess::GameResultReason r) {
    switch (r) {
        case chess::GameResultReason::CHECKMATE:             return "checkmate";
        case chess::GameResultReason::STALEMATE:             return "stalemate";
        case chess::GameResultReason::INSUFFICIENT_MATERIAL: return "insufficient_material";
        case chess::GameResultReason::FIFTY_MOVE_RULE:       return "fifty_move_rule";
        case chess::GameResultReason::THREEFOLD_REPETITION:  return "threefold_repetition";
        case chess::GameResultReason::NONE:                  return "none";
    }
    return "none";
}

std::string backend::Board::result_to_string(chess::GameResult g) {
    switch (g) {
        case chess::GameResult::WIN:  return "win";
        case chess::GameResult::LOSE: return "lose";
        case chess::GameResult::DRAW: return "draw";
        case chess::GameResult::NONE: return "none";
    }
    return "none";
}

// ----------------- Ctors -----------------

Board::Board() : board_{} {
    // default constructor of chess::Board is startpos
}

Board::Board(const std::string& fen) : board_{} {
    if (!board_.setFen(fen)) {
        // fallback to start if FEN invalid
        board_ = chess::Board{};
    }
}

// ----------------- Core API -----------------

std::string Board::fen(bool include_counters) const {
    return board_.getFen(include_counters);
}

std::vector<std::string> Board::legal_moves() const {
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, board_);
    std::vector<std::string> out;
    out.reserve(ml.size());
    for (const auto& m : ml) {
        out.emplace_back(chess::uci::moveToUci(m));
    }
    return out;
}

bool Board::push_uci(const std::string& uci) {
    const chess::Move m = chess::uci::uciToMove(board_, uci);
    if (m == chess::Move::NO_MOVE) {
        return false;  // invalid given current position
    }
    ring_save();
    board_.makeMove(m);
    history_.push_back(m);
    ++ply_;
    return true;
}

bool Board::unmake() {
    if (history_.empty()) return false;
    const chess::Move m = history_.back();
    history_.pop_back();
    board_.unmakeMove(m);
    if (ply_) --ply_;
    if (ring_n_) --ring_n_;
    return true;
}

void Board::prepare_for_push(size_t keep_min) {
    const size_t n = board_.prevStatesSize();
    if (n <= keep_min) return;
    // even, or isRepetition's i -= 2 scan flips to the wrong side to move
    const size_t drop = (n - keep_min) & ~size_t(1);
    if (!drop) return;
    board_.trimFront(drop);
    const size_t hdrop = std::min(drop, history_.size());
    history_.erase(history_.begin(),
                   history_.begin() + static_cast<std::ptrdiff_t>(hdrop));
}

std::uint64_t Board::hash() const {
    return board_.hash();
}

std::uint64_t Board::zobrist_full() const {
    return board_.zobrist();
}

// Cache-key salts, one independent value per (repetition, halfmove bucket)
// cell, so no XOR of two cells can line up across the table. Buckets count
// plies: wide while far from the fifty-move draw, one per ply at the end.
// The no-repeat cells of the two lowest buckets stay unsalted, so most
// positions keep their bare zobrist key.
namespace {
constexpr int kHmcBuckets = 11;

constexpr int hmc_bucket(int hmc) {
    return hmc < 80 ? hmc / 20
         : hmc < 90 ? 4
         : hmc < 95 ? 5
         : std::min(hmc, 99) - 89;
}

constexpr std::uint64_t splitmix64(std::uint64_t& s) {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct SaltTable { std::uint64_t v[2][kHmcBuckets]; };

constexpr SaltTable make_salts() {
    SaltTable t{};
    std::uint64_t s = 0x5845524345535331ULL;
    for (int r = 0; r < 2; ++r)
        for (int b = 0; b < kHmcBuckets; ++b)
            t.v[r][b] = (r == 0 && b < 2) ? 0 : splitmix64(s);
    return t;
}

constexpr SaltTable kSalts = make_salts();

constexpr bool salts_distinct() {
    for (int i = 2; i < 2 * kHmcBuckets; ++i) {
        const std::uint64_t a = kSalts.v[i / kHmcBuckets][i % kHmcBuckets];
        if (a == 0) return false;
        for (int j = i + 1; j < 2 * kHmcBuckets; ++j)
            if (a == kSalts.v[j / kHmcBuckets][j % kHmcBuckets]) return false;
    }
    return true;
}
static_assert(salts_distinct(), "cache-key salts must be nonzero and distinct");
static_assert(hmc_bucket(99) == kHmcBuckets - 1, "hmc buckets must end at ply 99");
}  // namespace

std::uint64_t Board::cache_key() const {
    // a repeat needs at least 4 reversible plies
    return cache_key(board_.halfMoveClock() >= 4 ? board_.countRepetitions() : 0);
}

std::uint64_t Board::cache_key(int rep) const {
    const int hmc = static_cast<int>(board_.halfMoveClock());
    return board_.hash() ^ kSalts.v[std::min(rep, 1)][hmc_bucket(hmc)];
}

bool Board::gives_double_attack(const std::string& uci, bool include_king) const {
    using chess::Color;
    using chess::PieceType;
    using chess::Square;

    // Parse and validate the move in the *current* position
    chess::Move mv = chess::uci::uciToMove(board_, uci);
    if (mv == chess::Move::NO_MOVE) return false;

    // Play on a temp board to inspect the *resulting* position
    chess::Board tmp = board_;
    tmp.makeMove(mv);

    // Colors after the move
    Color stm_after   = tmp.sideToMove();           // side to move *after* this move
    Color mover_color = (stm_after == Color::WHITE) ? Color::BLACK : Color::WHITE;
    Color opp_color   = (stm_after == Color::WHITE) ? Color::WHITE : Color::BLACK;

    // Gather bitboards per piece-type for both colors in the *new* position
    uint64_t mover_by_pt[6] = {0}, opp_by_pt[6] = {0};
    for (int pt = 0; pt < 6; ++pt) {
        auto ept = PieceType(static_cast<PieceType::underlying>(pt));
        mover_by_pt[pt] = tmp.pieces(ept, mover_color).getBits();
        opp_by_pt[pt]   = tmp.pieces(ept, opp_color).getBits();
    }

    // Cumulative "lower-than" masks for attacker side (pawn..queen; king excluded)
    uint64_t mover_cm_lower[6] = {0};
    mover_cm_lower[0] = 0ULL;                     // no type lower than a pawn
    for (int pt = 1; pt < 6; ++pt) {
        mover_cm_lower[pt] = mover_cm_lower[pt - 1] | mover_by_pt[pt - 1];
    }

    // Also build cumulative-lower for the opponent (for destination safety check)
    uint64_t opp_cm_lower[6] = {0};
    opp_cm_lower[0] = 0ULL;
    for (int pt = 1; pt < 6; ++pt) {
        opp_cm_lower[pt] = opp_cm_lower[pt - 1] | opp_by_pt[pt - 1];
    }

    auto atk_mask = [&](Color c, int sq_idx) -> uint64_t {
        return chess::attacks::attackers(tmp, c, Square(sq_idx)).getBits();
    };

    auto piece_type_idx = [&](int sq_idx) -> int {
        chess::Piece p = tmp.at(Square(sq_idx));
        if (p.type() == PieceType::NONE) return -1;
        return static_cast<int>(p.type());  // 0..5 -> pawn..king
    };

    // Destination safety: the moved piece at its new square must not be
    // hanging, nor attacked by lower value
    const int to_sq = mv.to().index();
    const int mover_pt = piece_type_idx(to_sq);
    if (mover_pt >= 0 && mover_pt <= 5) {
        uint64_t opp_atk_to   = atk_mask(opp_color,   to_sq);
        uint64_t mover_def_to = atk_mask(mover_color, to_sq);
        bool attacked = (opp_atk_to != 0ULL);
        bool defended = (mover_def_to != 0ULL);
        bool hanging  = attacked && !defended;
        bool att_by_lower = attacked && ((opp_atk_to & opp_cm_lower[mover_pt]) != 0ULL);
        if (hanging || att_by_lower) {
            return false;
        }
    }

    // Build a bitboard of all opponent targets we consider (optionally exclude king)
    uint64_t opp_targets = 0ULL;
    for (int pt = 0; pt < 6; ++pt) {
        if (!include_king && pt == 5) continue;    // skip king unless explicitly requested
        opp_targets |= opp_by_pt[pt];
    }

    // Early out: nothing to attack
    if (opp_targets == 0ULL) return false;

    // Scan enemy pieces; count qualifying victims: (hanging) OR (attacked-by-lower)
    int qualifying = 0;
    uint64_t mask = opp_targets;
    while (mask) {
        int sq = ctzll_u64(mask);
        mask &= mask - 1ULL;

        const int v_pt = piece_type_idx(sq);
        if (v_pt < 0) continue;

        uint64_t mover_atk = atk_mask(mover_color, sq);
        if (!mover_atk) continue;                  // not attacked at all

        uint64_t opp_def  = atk_mask(opp_color, sq);
        bool defended = (opp_def != 0ULL);
        bool hanging  = !defended;

        // attacked-by-lower: any attacker of strictly lower piece-type
        bool att_by_lower = ((mover_atk & mover_cm_lower[v_pt]) != 0ULL);

        if (hanging || att_by_lower) {
            if (++qualifying >= 2) return true;    // found a double attack
        }
    }

    return false;
}

bool Board::is_capture(const std::string& uci) const {
    chess::Move mv = chess::uci::uciToMove(board_, uci);
    if (mv == chess::Move::NO_MOVE) return false;
    return board_.isCapture(mv);
}

bool Board::is_pawn_move(const std::string& uci) const {
    chess::Move mv = chess::uci::uciToMove(board_, uci);
    if (mv == chess::Move::NO_MOVE) return false;
    return board_.at(mv.from()).type() == chess::PieceType::PAWN; // PAWN==0
}

bool Board::would_be_repetition(const std::string& uci, int count) const {
    // count = PRIOR occurrences, same convention as is_repetition() (2 = threefold).
    // Default was previously 3, which required 3 PRIOR occurrences = 4 total --
    // stricter than an actual threefold repetition. Now defaults to 2, matching
    // is_repetition()'s own default.
    chess::Move mv = chess::uci::uciToMove(board_, uci);
    if (mv == chess::Move::NO_MOVE) return false;
    chess::Board tmp = board_;      // cheap copy, keeps this method const
    tmp.makeMove(mv);
    return tmp.isRepetition(count);
}

std::string Board::side_to_move() const {
    return color_to_char(board_.sideToMove());
}

std::string Board::enpassant_sq() const {
    const chess::Square sq = board_.enpassantSq();
    if (sq == chess::Square::NO_SQ) return std::string("-");
    return static_cast<std::string>(sq);
}

std::string Board::castling_rights() const {
    return board_.getCastleString();
}

int Board::halfmove_clock() const {
    return board_.halfMoveClock();
}

int Board::fullmove_number() const {
    return board_.fullMoveNumber();
}

bool Board::is_repetition(int count) const {
    return board_.isRepetition(count);
}

int Board::count_repetitions() const {
    return board_.countRepetitions();
}

bool Board::in_check() const {
    return board_.inCheck();
}

bool Board::gives_check(const std::string& uci) const {
    chess::Move mv = chess::uci::uciToMove(board_, uci);
    if (mv == chess::Move::NO_MOVE) return false;
    chess::CheckType ct = board_.givesCheck(mv);
    return ct != chess::CheckType::NO_CHECK;
}

bool backend::Board::gives_checkmate(const std::string& uci) const {
    chess::Move mv = chess::uci::uciToMove(board_, uci);
    if (mv == chess::Move::NO_MOVE) return false;

    chess::Board tmp = board_;   // cheap copy; keeps method const
    tmp.makeMove(mv);

    auto pr = tmp.isGameOver();  // pair<GameResultReason, GameResult>
    return pr.first == chess::GameResultReason::CHECKMATE;
}

std::pair<std::string, std::string> Board::is_game_over() const {
    auto pr = board_.isGameOver(); // pair<GameResultReason, GameResult>
    return { reason_to_string(pr.first), result_to_string(pr.second) };
}

bool Board::is_terminal() const {
    auto [reason, result] = this->is_game_over();
    return reason != "none";
}

size_t Board::history_size() const { return history_.size(); }

std::vector<std::string> Board::history_uci() const {
    std::vector<std::string> out;
    out.reserve(history_.size());
    for (const auto& m : history_) out.emplace_back(chess::uci::moveToUci(m));
    return out;
}

void Board::clear_history() {
    history_.clear();
    ring_n_ = 0;
}

void Board::ring_save() noexcept {
    uint64_t* s = ring_[ply_ % RING_FRAMES].data();
    for (int pt = 0; pt < 6; ++pt)
        s[pt] = board_.pieces(static_cast<chess::PieceType::underlying>(pt)).getBits();
    s[6] = board_.us(chess::Color::WHITE).getBits();
    s[7] = board_.us(chess::Color::BLACK).getBits();
    if (ring_n_ < RING_FRAMES) ++ring_n_;
}

std::string Board::san(const std::string& uci) const {
    chess::Move move = chess::uci::uciToMove(board_, uci);
    if (move == chess::Move::NO_MOVE) {
        throw std::runtime_error("Invalid UCI string: " + uci);
    }
    return chess::uci::moveToSan(board_, move);
}

int backend::Board::material_count() const {
    static const int piece_values[6] = {1, 3, 3, 5, 9, 0}; // pawn..king
    int sum = 0;

    for (int sq = 0; sq < 64; ++sq) {
        chess::Piece p = board_.at(sq);

        auto t = p.type();
        if (t == chess::PieceType::NONE) continue;  // skip empties

        int type = static_cast<int>(t);
        if (type < 0 || type >= 6) continue;  // safety guard

        int value = piece_values[type];
        if (p.color() == chess::Color::WHITE) sum += value;
        else sum -= value;
    }
    return sum;
}

int Board::piece_count() const {
    int count = 0;
    for (int sq = 0; sq < 64; ++sq) {
        chess::Piece pc = board_.at(sq);
        if (pc.type() != chess::PieceType::NONE) {
            count++;
        }
    }
    return count;
}

int Board::mvvlva(const std::string& uci) const {
    using chess::PieceType;
    using chess::Square;

    // Use move_to_labels to get robust from/to indices (handles castling remap)
    int from_idx = -1, to_idx = -1;
    try {
        auto tup = move_to_labels(uci);
        from_idx = std::get<0>(tup);
        to_idx   = std::get<1>(tup);
    } catch (const std::exception&) {
        // invalid UCI for this position
        return 0;
    }

    // Convert indices to Square (Square underlying enum matches index values)
    Square from_sq = Square(static_cast<Square::underlying>(from_idx));
    Square to_sq   = Square(static_cast<Square::underlying>(to_idx));

    // attacker piece type (0..5 for PAWN..KING)
    const chess::PieceType attacker_pt = board_.at(from_sq).type();
    if (attacker_pt == PieceType::NONE) return 0; // shouldn't happen for legal move
    int attacker = static_cast<int>(attacker_pt) + 1; // -> 1..6

    // victim piece type: follow Python behavior — if target square is empty, treat as pawn (1)
    const chess::PieceType victim_pt = board_.at(to_sq).type();
    int victim;
    if (victim_pt == PieceType::NONE) {
        victim = 1;
    } else {
        victim = static_cast<int>(victim_pt) + 1; // -> 1..6
    }

    static constexpr int MVVLVA[7][7] = {
        {0,   0,   0,   0,   0,   0,   0  },
        {0, 105, 104, 103, 102, 101, 100},
        {0, 205, 204, 203, 202, 201, 200},
        {0, 305, 304, 303, 302, 301, 300},
        {0, 405, 404, 403, 402, 401, 400},
        {0, 505, 504, 503, 502, 501, 500},
        {0, 605, 604, 603, 602, 601, 600}
    };

    if (victim < 0 || victim > 6 || attacker < 0 || attacker > 6) return 0;
    return MVVLVA[victim][attacker];
}

std::tuple<int,int,int,int> Board::move_to_labels(const std::string& uci) const {
  chess::Move m = chess::uci::uciToMove(board_, uci);
  if (m == chess::Move::NO_MOVE) {
      throw std::runtime_error("Invalid UCI for current position: " + uci);
  }

  const int from_idx = m.from().index();

  // Default to the engine's target square (rook square for castling in this lib)
  int to_idx = m.to().index();

  bool remapped = false;

  // 1) Non-960: detect king two-file jump from UCI literal and use that as king target
  if (!board_.chess960() && uci.size() >= 4) {
      chess::Square uci_from(uci.substr(0, 2));
      chess::Square uci_to  (uci.substr(2, 2));
      if (board_.at(m.from()).type() == chess::PieceType::KING &&
          chess::Square::distance(uci_from, uci_to) == 2) {
          to_idx = uci_to.index();  // king's destination in classical castling
          remapped = true;
      }
  }

  // 2) Fallback: if the engine marked this as castling (covers Chess960, odd parsers)
  if (!remapped && m.typeOf() == chess::Move::CASTLING) {
      const bool king_side = m.to() > m.from();  // target rook square H-file => kingside
      const auto color     = board_.sideToMove();
      const auto king_to   = chess::Square::castling_king_square(king_side, color);
      to_idx = king_to.index();
  }

  // piece_idx as before
  const chess::PieceType pt = board_.at(m.from()).type();
  int piece_idx = static_cast<int>(pt); // P..K -> 0..5

  // promo_idx as before (collapsed)
  int promo_idx = 0;
  if (uci.size() > 4) {
      switch (std::tolower(static_cast<unsigned char>(uci[4]))) {
          case 'n': promo_idx = 1; break;
          case 'b': promo_idx = 2; break;
          case 'r': promo_idx = 3; break;
          default:  promo_idx = 0; break; // q or none -> 0
      }
  }
  return {from_idx, to_idx, piece_idx, promo_idx};
}

std::tuple<std::vector<int>, std::vector<int>, std::vector<int>, std::vector<int>>
Board::moves_to_labels(const std::vector<std::string>& ucis) const {
    const size_t N = ucis.size();
    std::vector<int> froms; froms.reserve(N);
    std::vector<int> tos;   tos.reserve(N);
    std::vector<int> pcs;   pcs.reserve(N);
    std::vector<int> pros;  pros.reserve(N);

    for (const auto& u : ucis) {
        auto [f, t, pc, pr] = move_to_labels(u);
        froms.push_back(f);
        tos.push_back(t);
        pcs.push_back(pc);
        pros.push_back(pr);
    }
    return {froms, tos, pcs, pros};
}

// xc0 policy space is a flat 4288-slot intermediate: 64*64 board-move slots plus a
// promotion tail, collapsed by kRemap to the 1858 sometimes-legal domain. The
// layout mimics the 4288 policy scheme used by lc0 (Leela Chess Zero) so that xc0
// and lc0 policy targets live in a shared domain -- credit to lc0 for the encoding.
//
// promo_pair_rank enumerates the valid promotion file-pairs (|from_file - to_file|
// <= 1), from_file outer / to_file inner, giving pair_rank in 0..21. Promotion
// slots are packed contiguously as 4096 + pair_rank*3 + type (q=0, r=1, b=2), so
// after kRemap they occupy the tail of the 1858 domain (board moves fill the head).
static int promo_pair_rank(int from_file, int to_file) {
    int pair_rank = 0;
    for (int ff = 0; ff <= 7; ++ff) {
        const int tf_min = std::max(0, ff - 1);
        const int tf_max = std::min(7, ff + 1);
        if (ff == from_file) {
            for (int tf = tf_min; tf < to_file; ++tf) ++pair_rank;
            return pair_rank;
        }
        pair_rank += (tf_max - tf_min + 1);
    }
    return pair_rank;
}

// Map an STM-POV move to its flat slot in the xc0 4288 policy space. Knight
// promotion and normal moves use the bare from*64+to board slot; queen/rook/bishop
// promotions use the 4096 + pair_rank*3 + type promotion tail. Castling uses the
// bare king-destination slot (e1g1/e1c1) -- xc0 native convention, intentionally
// different from lc0 (which uses king-captures-rook e1h1/e1a1).
//   from_sq, to_sq : STM-POV square indices (0..63), already flipped for black.
//                    For castling, to_sq must be the king destination (g1/c1 etc).
//   promo          : lowercase promo char ('q','r','b','n') or 0/none.
static uint16_t move_to_flat_slot(int from_sq, int to_sq, char promo) {
    if (promo == 'q' || promo == 'r' || promo == 'b') {
        const int type = (promo == 'q') ? 0 : (promo == 'r') ? 1 : 2;
        const int pr   = promo_pair_rank(from_sq % 8, to_sq % 8);
        return static_cast<uint16_t>(4096 + pr * 3 + type);
    }
    // knight promo ('n'), normal move, or castling (king-dest) -> bare board slot
    return static_cast<uint16_t>(from_sq * 64 + to_sq);
}

static const std::array<uint16_t, 4288> kRemap = [](){
    std::array<uint16_t, 4288> r;
    r.fill(0xFFFF);
    auto mask = build_sometimes_legal_mask();
    uint16_t counter = 0;
    for (size_t i = 0; i < 4288; ++i)
        if (mask[i]) r[i] = counter++;
    return r;
}();

std::vector<uint16_t> Board::moves_to_indices(const std::vector<std::string>& ucis) const {
    std::vector<uint16_t> out;
    out.reserve(ucis.size());

    // STM-POV: true if white to move, false if black (we flip squares later)
    const bool stm_white = (board_.sideToMove() == chess::Color::WHITE);

    for (const auto &u : ucis) {
        if (u.size() < 4) {
            throw std::invalid_argument("moves_to_indices: invalid UCI (too short): " + u);
        }

        // move_to_labels should return robust from/to indices on the raw board coords
        auto [from_idx_raw, to_idx_raw, piece_type, promo_char_dummy] = move_to_labels(u);

        // Build chess::Square from raw indices
        chess::Square sf(static_cast<chess::Square::underlying>(from_idx_raw));
        chess::Square st(static_cast<chess::Square::underlying>(to_idx_raw));

        // STM-POV flip first so indices are computed in STM coordinates
        if (!stm_white) {
            sf.flip();
            st.flip();
        }

        const uint16_t from_slot = static_cast<uint16_t>(sf.index()); // 0..63

        // canonical file/rank of destination (after STM flip)
        const int st_index = st.index(); // 0..63
        const int st_file  = st_index % 8;
        const int st_rank  = st_index / 8; // 0..7

        char promo = 0;
        if (u.size() > 4)
            promo = static_cast<char>(std::tolower(static_cast<unsigned char>(u[4])));

        const uint16_t to_slot = static_cast<uint16_t>(st_file + st_rank * 8); // 0..63

        out.push_back(kRemap[move_to_flat_slot(from_slot, to_slot, promo)]);
    }

    return out;
}


// stm is the mated side, so the opponent wins. white-POV.
float Board::mate_value_white_pov() const noexcept {
    return (board_.sideToMove() == chess::Color::WHITE) ? -1.0f : 1.0f;
}


// Policy-space (1858) index for one move. Shared by the string and the packed
// variant below so the two can never drift apart.
static uint16_t policy_idx_for_move(const chess::Move& mv, bool stm_white) {
    chess::Square sf = mv.from();
    chess::Square st = mv.to();  // rook square for castling in this lib

    const bool is_castling = (mv.typeOf() == chess::Move::CASTLING);

    if (!stm_white) {
        sf.flip();
        st.flip();
    }

    const uint16_t from_slot = static_cast<uint16_t>(sf.index()); // 0..63

    // For castling mv.to() is the rook square; compute king destination instead
    // (±2 files from king) to match the xc0 native king-destination convention.
    uint16_t to_slot;
    if (is_castling) {
        const int kf = from_slot % 8;
        const int kr = from_slot / 8;
        const int rf = st.index() % 8;
        to_slot = static_cast<uint16_t>(kr * 8 + (rf > kf ? kf + 2 : kf - 2));
    } else {
        to_slot = static_cast<uint16_t>(st.index());
    }

    // moveToUci appends promotionType(), which is already lowercase, so reading
    // the piece type directly gives the same char the old uci[4] read did.
    char promo = 0;
    if (mv.typeOf() == chess::Move::PROMOTION) {
        switch (mv.promotionType().internal()) {
            case chess::PieceType::underlying::KNIGHT: promo = 'n'; break;
            case chess::PieceType::underlying::BISHOP: promo = 'b'; break;
            case chess::PieceType::underlying::ROOK:   promo = 'r'; break;
            default:                                   promo = 'q'; break;
        }
    }

    return kRemap[move_to_flat_slot(from_slot, to_slot, promo)];
}

uint16_t policy_index(uint16_t packed, bool stm_white) {
    return policy_idx_for_move(chess::Move(packed), stm_white);
}

std::vector<std::pair<std::string, uint16_t>>
Board::pairs_from_moves(const chess::Movelist& ml) const {
    std::vector<std::pair<std::string, uint16_t>> out;

    const bool stm_white = (board_.sideToMove() == chess::Color::WHITE);

    out.reserve(ml.size());

    for (const auto &mv : ml) {
        out.emplace_back(chess::uci::moveToUci(mv), policy_idx_for_move(mv, stm_white));
    }

    return out;
}

std::vector<std::pair<uint16_t, uint16_t>>
Board::packed_pairs_from_moves(const chess::Movelist& ml) const {
    std::vector<std::pair<uint16_t, uint16_t>> out;

    const bool stm_white = (board_.sideToMove() == chess::Color::WHITE);

    out.reserve(ml.size());

    for (const auto &mv : ml) {
        out.emplace_back(mv.move(), policy_idx_for_move(mv, stm_white));
    }

    return out;
}

bool Board::push_packed(uint16_t packed) {
    if (packed == chess::Move::NO_MOVE) return false;
    const chess::Move m(packed);
    ring_save();
    board_.makeMove(m);
    history_.push_back(m);
    ++ply_;
    return true;
}

std::string Board::uci_from_packed(uint16_t packed) {
    return chess::uci::moveToUci(chess::Move(packed));
}

uint16_t Board::packed_from_uci(const std::string& uci) const {
    const chess::Move m = chess::uci::uciToMove(board_, uci);
    return (m == chess::Move::NO_MOVE) ? chess::Move::NO_MOVE
                                       : static_cast<uint16_t>(m.move());
}


LegalMaskandMap Board::legal_move_mask() const {
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, board_);

    LegalMaskandMap out;
    out.uci_idx_pairs = pairs_from_moves(ml);
    return out;
}


TerminalOrMoves Board::terminal_or_legal_moves() const noexcept {
    TerminalOrMoves out;

    // Single movegen hoisted to the top; the checks below then mirror
    // chess::Board::isGameOver() exactly, in its original order.
    chess::movegen::legalmoves(out.moves, board_);
    const bool no_moves = out.moves.empty();

    // Mate outranks the fifty-move rule -- same rule isGameOver() encodes by
    // routing through getHalfMoveDrawType().
    if (board_.isHalfMoveDraw()) {
        out.terminal_value =
            (no_moves && board_.inCheck()) ? mate_value_white_pov() : 0.0f;
        return out;
    }

    if (board_.isInsufficientMaterial()) {
        out.terminal_value = 0.0f;
        return out;
    }

    // one scan serves both the threefold check and the cache-key salt
    out.rep = board_.countRepetitions();
    if (out.rep >= 2) {
        out.terminal_value = 0.0f;
        return out;
    }

    if (no_moves) {
        out.terminal_value =
            board_.inCheck() ? mate_value_white_pov() : 0.0f;  // mate or stalemate
        return out;
    }

    return out;  // game continues; caller expands from out.moves
}


std::vector<uint8_t> build_sometimes_legal_mask() {
    std::vector<uint8_t> mask(TOTAL_MOVE_SPACE, 0);

    // Main region [0, 4096): queen + knight geometry covers every piece type.
    // King moves are a subset of queen. Pawn pushes and captures are subsets of queen.
    for (int from_sq = 0; from_sq < 64; ++from_sq) {
        const int fr = from_sq / 8;
        const int ff = from_sq % 8;
        for (int to_sq = 0; to_sq < 64; ++to_sq) {
            if (from_sq == to_sq) continue;
            const int dr  = to_sq / 8 - fr;
            const int df  = to_sq % 8 - ff;
            const int adr = std::abs(dr);
            const int adf = std::abs(df);
            const bool queen  = (dr == 0) || (df == 0) || (adr == adf);
            const bool knight = (adr == 1 && adf == 2) || (adr == 2 && adf == 1);
            if (queen || knight)
                mask[from_sq * 64 + to_sq] = 1;
        }
    }

    // Promotion tail [4096, 4288): knight promotion is the bare from->to move
    // (already set in the main region), so only queen/rook/bishop live here. Packed
    // contiguously as 4096 + pair_rank*3 + type (q=0, r=1, b=2) over the 22 valid
    // promotion file-pairs (|to_file - from_file| <= 1), 66 slots.
    for (int from_file = 0; from_file < 8; ++from_file) {
        for (int to_file = 0; to_file < 8; ++to_file) {
            if (std::abs(to_file - from_file) <= 1) {
                const int pr = promo_pair_rank(from_file, to_file);
                for (int promo_type = 0; promo_type < 3; ++promo_type)
                    mask[4096 + pr * 3 + promo_type] = 1;
            }
        }
    }

    return mask;
}


int Board::piece_at(int square) const {
    chess::Square s(static_cast<chess::Square::underlying>(square));
    chess::Piece p = board_.at(s);
    if (p.type() == chess::PieceType::NONE) return 0;
    int t = static_cast<int>(p.type()) + 1; // pawn..king -> 1..6
    return (p.color() == chess::Color::WHITE) ? t : -t;
}

int Board::piece_type_at(int square) const {
    chess::Square s(static_cast<chess::Square::underlying>(square));
    chess::Piece p = board_.at(s);
    if (p.type() == chess::PieceType::NONE) return 0;
    return static_cast<int>(p.type()) + 1; // 1..6
}

std::string Board::piece_color_at(int square) const {
    chess::Square s(static_cast<chess::Square::underlying>(square));
    chess::Piece p = board_.at(s);
    if (p.type() == chess::PieceType::NONE) return std::string();
    return (p.color() == chess::Color::WHITE) ? std::string("w") : std::string("b");
}

bool Board::any_queens() const {
    uint64_t wq = board_.pieces(chess::PieceType::QUEEN, chess::Color::WHITE).getBits();
    uint64_t bq = board_.pieces(chess::PieceType::QUEEN, chess::Color::BLACK).getBits();
    return (wq | bq) != 0;
}

// convert chess::Bitboard -> uint64_t using the library accessor
static inline uint64_t bitboard_to_u64(const chess::Bitboard &bb) {
    return bb.getBits();   // chess::Bitboard::getBits() returns std::uint64_t
}

uint64_t Board::attackers_u64(const std::string& color, int square_index) const {
    chess::Color c = (color.size() && (color[0]=='w' || color[0]=='W')) ? chess::Color::WHITE
                                                                          : chess::Color::BLACK;
    chess::Square s(static_cast<int>(square_index));
    chess::Bitboard bb = chess::attacks::attackers(board_, c, s);  // fully-qualified call
    return bitboard_to_u64(bb);
}

std::vector<int> Board::attackers_list(const std::string& color, int square_index) const {
    uint64_t mask = attackers_u64(color, square_index);
    std::vector<int> out;
    while (mask) {
        int idx = ctzll_u64(mask);
        out.push_back(idx);
        mask &= mask - 1ULL;
    }
    return out;
}


std::optional<float>
terminal_value_white_pov(const Board& b) noexcept {
    auto [reason, result] = b.is_game_over();
    if (reason == "none") return std::nullopt;
    if (reason == "checkmate") {
        // winner is the side who just delivered mate; stm is now the loser
        const bool stm_white  = b.white_to_move();
        const bool white_wins = !stm_white;
        return white_wins ? 1.0f : -1.0f;   // white-POV
    }
    // stalemate / repetition / 50mr / insufficient material -> draw
    return 0.0f;
}

std::optional<int>
terminal_value_cp_white_pov(const Board& b, int mate_cp) noexcept {
    auto n = terminal_value_white_pov(b);
    if (!n) return std::nullopt;
    // n ∈ {-1,0,+1}
    return static_cast<int>(*n * mate_cp);
}

namespace {
static inline int frame_cell_from_sq(int sq) {
    // Convert internal square index (0 == a1, 63 == h8) into the
    // (r*8 + c) cell index used by make_frame_14 (r==0 corresponds to top row from FEN)
    int file = sq % 8;           // 0..7 -> a..h
    int rank = sq / 8;           // 0..7 -> rank1..rank8
    int r = 7 - rank;            // r==0 -> rank8 (FEN row0)
    int c = file;
    return r * 8 + c;
}

static void make_frame_14_bitboards(const backend::Board& b, uint8_t out[8*8*14]) {
    // Same output layout as make_frame_14: (r*8 + c)*14 + plane
    std::fill(out, out + 8*8*14, (uint8_t)0);

    // get raw chess board
    const chess::Board &rb = b.raw_board();

    // gather piece bitboards per piece-type and color (pv: pawn..king -> 0..5)
    uint64_t white_by_pt[6] = {0}, black_by_pt[6] = {0};
    for (int pt = 0; pt < 6; ++pt) {
        auto pt_e = chess::PieceType(static_cast<chess::PieceType::underlying>(pt));
        white_by_pt[pt] = rb.pieces(pt_e, chess::Color::WHITE).getBits();
        black_by_pt[pt] = rb.pieces(pt_e, chess::Color::BLACK).getBits();
    }

    // portable ctz (reuse file-local helper if available)
    auto ctzll_local = [](uint64_t x)->int {
#ifdef _MSC_VER
        if (x == 0) return 64;
        unsigned long idx;
        _BitScanForward64(&idx, x);
        return static_cast<int>(idx);
#else
        if (x == 0) return 64;
        return __builtin_ctzll(x);
#endif
    };

    // fill piece planes 0..11 (0..5 = P,N,B,R,Q,K ; 6..11 = p,n,b,r,q,k)
    for (int pt = 0; pt < 6; ++pt) {
        uint64_t w = white_by_pt[pt];
        while (w) {
            int sq = ctzll_local(w);
            w &= w - 1ULL;
            int cell = frame_cell_from_sq(sq);
            out[cell * 14 + pt] = 1;
        }
        uint64_t bb = black_by_pt[pt];
        while (bb) {
            int sq = ctzll_local(bb);
            bb &= bb - 1ULL;
            int cell = frame_cell_from_sq(sq);
            out[cell * 14 + (6 + pt)] = 1;
        }
    }

    // side-to-move plane (index 12) — preserve previous layout (full plane)
    const bool wtm = b.white_to_move();
    uint8_t stm_val = wtm ? 1 : 0;
    for (int cell = 0; cell < 64; ++cell) out[cell * 14 + 12] = stm_val;

    // castling plane (index 13) — preserve quadrant mapping exactly
    std::string cs = b.castling_rights();
    bool wk = cs.find('K') != std::string::npos;
    bool wq = cs.find('Q') != std::string::npos;
    bool bk = cs.find('k') != std::string::npos;
    bool bq = cs.find('q') != std::string::npos;

    for (int rr = 0; rr < 8; ++rr) {
        for (int cc = 0; cc < 8; ++cc) {
            uint8_t v = 0;
            if (rr < 4 && cc < 4)       v = wk ? 1 : 0;
            else if (rr < 4 && cc >= 4) v = wq ? 1 : 0;
            else if (rr >= 4 && cc < 4) v = bk ? 1 : 0;
            else                        v = bq ? 1 : 0;
            out[(rr * 8 + cc) * 14 + 13] = v;
        }
    }
}

static constexpr int BASE = 9;
static constexpr int KING_NO_CASTLE = 6;
static constexpr int KING_KS_ONLY = 7;
static constexpr int KING_QS_ONLY = 8;
static constexpr int KING_BOTH = 9;
static constexpr int EP_POSSIBLE = 19;

// board_to_64_tokens: bitboard-based implementation
static inline int get_king_type_for_color(const backend::Board &b, chess::Color color) {
    // use the raw chess board to access typed castling rights
    const chess::Board &rb = b.raw_board();
    const auto cr = rb.castlingRights(); // typed CastlingRights object

    const bool ks = cr.has(color, chess::Board::CastlingRights::Side::KING_SIDE);
    const bool qs = cr.has(color, chess::Board::CastlingRights::Side::QUEEN_SIDE);

    if (ks && qs) return KING_BOTH;
    if (ks)       return KING_KS_ONLY;
    if (qs)       return KING_QS_ONLY;
    return KING_NO_CASTLE;
}

} // anonymous

// stacked planes builder using bitboards
std::vector<uint8_t> stacked_planes_bytes_bitboards(const Board& b, int num_frames) {
    constexpr int H = 8, W = 8, C = 14;
    int F = (num_frames > 0) ? num_frames : 5;
    std::vector<uint8_t> out((size_t)H * W * C * F);

    // copy board so unmake() is safe
    Board tmp = b;
    std::vector<uint8_t> frame(H * W * C);

    // Fill frames from newest to oldest to match existing stacked_planes_bytes
    for (int f = F - 1; f >= 0; --f) {
        make_frame_14_bitboards(tmp, frame.data());
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                uint8_t* src = frame.data() + (r * W + c) * C;
                uint8_t* dst = out.data() + ((r * W + c) * C * F + f * C);
                std::memcpy(dst, src, C);
            }
        }
        if (!tmp.unmake()) break;
    }
    return out;
}

// board_to_64_tokens: bitboard-based implementation
std::array<int16_t,64> backend::board_to_64_tokens(const backend::Board &board) {
    std::array<int16_t,64> out;
    out.fill(0);

    using Color = chess::Color;
    using PieceType = chess::PieceType;
    using Square = chess::Square;

    const chess::Board &rb = board.raw_board();

    // STM color and quick flag
    const Color stm = rb.sideToMove();
    const bool stm_is_white = (stm == Color::WHITE);

    // compute king-types in STM-as-white semantics
    int wht_king = stm_is_white ? get_king_type_for_color(board, Color::WHITE)
                                : get_king_type_for_color(board, Color::BLACK);
    int blk_king = stm_is_white ? get_king_type_for_color(board, Color::BLACK)
                                : get_king_type_for_color(board, Color::WHITE);

    // EP: cheap accessor (Square or NO_SQ). convert to index and flip if needed.
    Square ep_sq = rb.enpassantSq();
    if (ep_sq != Square::NO_SQ) {
        int ep_idx = ep_sq.index();
        if (!stm_is_white) ep_idx ^= 56;
        out[ep_idx] = EP_POSSIBLE;
    }

    // helper lambda to write a token at a square index (STM flipped if needed)
    auto write_token_at_sq = [&](int sq, int16_t token) {
        const int idx = stm_is_white ? sq : (sq ^ 56);
        out[idx] = token;
    };

    // Iterate piece types and colors using bitboards. This avoids scanning empty squares.
    const std::array<PieceType,6> piece_types = {
        PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
        PieceType::ROOK, PieceType::QUEEN, PieceType::KING
    };

    for (PieceType pt : piece_types) {
        // loop white then black to compute tokens (we need color relative to stm)
        for (Color col : { Color::WHITE, Color::BLACK }) {
            // get bitboard for this piece type and color
            uint64_t bb = rb.pieces(pt, col).getBits();

            while (bb) {
                int sq = ctzll_u64(bb);      // 0..63 index of least-significant bit
                bb &= bb - 1ULL;             // pop lsb

                // token base depends on whether this piece is same color as STM
                const bool same_as_stm = (col == stm);
                const int base = same_as_stm ? 0 : BASE;

                if (pt != chess::PieceType::KING) {
                    // NOTE: chess::PieceType is 0-based in C++; Python uses 1..6.
                    const int piece_val = static_cast<int>(pt) + 1; // map 0..5 -> 1..6
                    const int16_t token = static_cast<int16_t>(base + piece_val);
                    write_token_at_sq(sq, token);
                } else {
                    int king_val = same_as_stm ? wht_king : blk_king;
                    const int16_t token = static_cast<int16_t>(base + king_val);
                    write_token_at_sq(sq, token);
                }
            }
        }
    }

    return out;
}

std::vector<uint8_t> board_to_lc0_features(const Board& b) {
    constexpr int PLANES = 112;
    constexpr int CELLS  = 64;
    std::vector<uint8_t> out(PLANES * CELLS, 0);

    auto fill_plane = [&](int plane, uint8_t val) {
        std::fill(out.data() + plane * CELLS, out.data() + (plane + 1) * CELLS, val);
    };

    auto write_bitboard = [&](int plane, uint64_t bb, bool flip_rank) {
        uint8_t* p = out.data() + plane * CELLS;
        while (bb) {
            int sq   = ctzll_u64(bb);
            bb      &= bb - 1ULL;
            int row  = flip_rank ? (7 - sq / 8) : (sq / 8);
            int col  = sq % 8;
            p[row * 8 + col] = 1;
        }
    };

    const bool stm_is_white = (b.raw_board().sideToMove() == chess::Color::WHITE);
    const bool flip = !stm_is_white;
    const chess::Color stm_col = stm_is_white ? chess::Color::WHITE : chess::Color::BLACK;
    const chess::Color opp_col = stm_is_white ? chess::Color::BLACK : chess::Color::WHITE;

    static const chess::PieceType PIECE_ORDER[6] = {
        chess::PieceType::PAWN,   chess::PieceType::KNIGHT, chess::PieceType::BISHOP,
        chess::PieceType::ROOK,   chess::PieceType::QUEEN,  chess::PieceType::KING
    };

    Board tmp = b;
    for (int frame = 0; frame < 8; ++frame) {
        if (frame > 0 && !tmp.unmake())
            break;

        const chess::Board& rb = tmp.raw_board();
        const int base = frame * 13;

        for (int pt = 0; pt < 6; ++pt) {
            write_bitboard(base + pt,     rb.pieces(PIECE_ORDER[pt], stm_col).getBits(), flip);
            write_bitboard(base + pt + 6, rb.pieces(PIECE_ORDER[pt], opp_col).getBits(), flip);
        }

        fill_plane(base + 12, rb.isRepetition(1) ? 1 : 0);
    }

    // Suffix planes 104..111
    const chess::Board& rb = b.raw_board();
    using CRSide = chess::Board::CastlingRights::Side;
    const auto cr = rb.castlingRights();

    fill_plane(104, cr.has(stm_col, CRSide::QUEEN_SIDE) ? 1 : 0);  // us_ooo
    fill_plane(105, cr.has(stm_col, CRSide::KING_SIDE)  ? 1 : 0);  // us_oo
    fill_plane(106, cr.has(opp_col, CRSide::QUEEN_SIDE) ? 1 : 0);  // them_ooo
    fill_plane(107, cr.has(opp_col, CRSide::KING_SIDE)  ? 1 : 0);  // them_oo
    fill_plane(108, stm_is_white ? 0 : 1);                          // stm (lc0 input_format 1)
    fill_plane(109, static_cast<uint8_t>(rb.halfMoveClock()));       // rule50 raw
    // plane 110 = zeros (already 0)
    fill_plane(111, 1);                                              // ones

    return out;
}

// Slim history-token vocab (bare king, no castling folded into the token). Distinct
// from the 64-token vocab above, which folds castling/EP into wider king/EP tokens.
//   0        empty
//   1..6     us   pawn,knight,bishop,rook,queen,king
//   7..12    them pawn,knight,bishop,rook,queen,king
//   13       en passant square
//   14       pad (frame predates available history)
static constexpr int16_t HT_THEM_BASE = 6;   // them piece = us piece id + 6
static constexpr int16_t HT_EP  = 13;
static constexpr int16_t HT_PAD = 14;

// Write one frame's 64 tokens for board rb into out[0..63], with orientation and
// ownership FROZEN to the current STM (us_col + flip passed in, not recomputed), so
// history frames stay spatially aligned with the current position. Bare king; EP is
// an in-band token on its (flipped) square.
template <class T>
static void write_frame_tokens(const chess::Board& rb, chess::Color us_col,
                               bool flip, T* out) {
    using Color = chess::Color;
    using PieceType = chess::PieceType;
    using Square = chess::Square;

    std::fill(out, out + 64, static_cast<T>(0));   // empty

    static const PieceType PT[6] = {
        PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
        PieceType::ROOK, PieceType::QUEEN, PieceType::KING
    };
    for (int p = 0; p < 6; ++p) {
        for (Color col : { Color::WHITE, Color::BLACK }) {
            const int base = (col == us_col) ? 0 : HT_THEM_BASE;
            const T token = static_cast<T>(base + p + 1);  // 1..6 / 7..12
            uint64_t bb = rb.pieces(PT[p], col).getBits();
            while (bb) {
                int sq = ctzll_u64(bb);
                bb &= bb - 1ULL;
                out[flip ? (sq ^ 56) : sq] = token;
            }
        }
    }

    const Square ep = rb.enpassantSq();
    if (ep != Square::NO_SQ) {
        int idx = ep.index();
        if (flip) idx ^= 56;
        out[idx] = static_cast<T>(HT_EP);
    }
}

// Compact token-based history encoder. Returns a flat int16 buffer:
//   [0 .. K*64)          K frames of 64 tokens (frame 0 = current, 1.. = history),
//                        all in current-STM orientation; missing frames = HT_PAD.
//   [K*64 .. K*64+K)     per-frame repetition flag (0/1): 1 if that frame's position
//                        has occurred at least once before, within the current
//                        irreversible block; 0 for frames outside the block, padded,
//                        or with no prior occurrence.
//   [K*64+K]             castling state 0..15 (us_OO|us_OOO<<1|them_OO<<2|them_OOO<<3)
//   [K*64+K+1]           side to move (0=white, 1=black)
//   [K*64+K+2]           halfmove clock (raw; the model scales by /99)
//
// Boolean, not a count: a position recurring a SECOND prior time (i.e. occurring a
// 3rd time total) is a threefold-repetition draw and is terminal -- in real
// selfplay/tournament play it is short-circuited by is_terminal()/game-over
// adjudication before ever reaching an NN encode, so the network never needs to
// distinguish "twofold" from "threefold" here. This also matches LC0's own
// per-frame repetition plane convention (isRepetition(1)).
//
// Still scoped to the current game/position via the halfmove-clock gate: the
// current irreversible block must hold >= 2 reversible plies (H >= 2), and only
// frames strictly inside the window (f < H) can have a prior occurrence -- frame H
// sits right after the irreversible move (its own hmc 0) and is always 0. This
// skips guaranteed-false is_repetition() calls without dropping any real repeat.
// Frames f..K-1 of b's history, unmaking b one move per frame and pushing
// each move back once the older frames are written.
template <class T>
static void history_frames(Board& b, int f, int K, int H, chess::Color us_col,
                           bool flip, T* out) {
    T* rep = out + static_cast<size_t>(K) * 64;
    write_frame_tokens(b.raw_board(), us_col, flip, out + static_cast<size_t>(f) * 64);
    rep[f] = static_cast<T>((H >= 2 && f < H && b.is_repetition(1)) ? 1 : 0);
    if (f + 1 >= K) return;
    const std::optional<chess::Move> m = b.last_move();
    if (!m || !b.unmake()) {
        std::fill(out + static_cast<size_t>(f + 1) * 64, out + static_cast<size_t>(K) * 64,
                  static_cast<T>(HT_PAD));
        std::fill(rep + f + 1, rep + K, static_cast<T>(0));
        return;
    }
    history_frames(b, f + 1, K, H, us_col, flip, out);
    b.push_packed(m->move());
}

// Writes board_to_history_tokens' K*64 + K + 3 values to out. b ends as it
// started.
template <class T>
static void write_history_tokens(Board& b, int K, T* out) {
    const chess::Board& cur = b.raw_board();
    const bool stm_is_white  = (cur.sideToMove() == chess::Color::WHITE);
    const bool flip          = !stm_is_white;
    const chess::Color us_col  = cur.sideToMove();
    const chess::Color opp_col = stm_is_white ? chess::Color::BLACK : chess::Color::WHITE;
    const int H = static_cast<int>(cur.halfMoveClock());

    using CRSide = chess::Board::CastlingRights::Side;
    const auto crr = cur.castlingRights();
    int cast = 0;
    cast |= crr.has(us_col,  CRSide::KING_SIDE)  ? 1 : 0;   // us   kingside
    cast |= crr.has(us_col,  CRSide::QUEEN_SIDE) ? 2 : 0;   // us   queenside
    cast |= crr.has(opp_col, CRSide::KING_SIDE)  ? 4 : 0;   // them kingside
    cast |= crr.has(opp_col, CRSide::QUEEN_SIDE) ? 8 : 0;   // them queenside

    if (K > 0) history_frames(b, 0, K, H, us_col, flip, out);

    T* meta = out + static_cast<size_t>(K) * 64 + K;
    meta[0] = static_cast<T>(cast);
    meta[1] = static_cast<T>(stm_is_white ? 0 : 1);
    meta[2] = static_cast<T>(H);
}

std::vector<int16_t> board_to_history_tokens(const Board& b, int K) {
    std::vector<int16_t> out(static_cast<size_t>(K) * 64 + K + 3, 0);
    Board tmp = b;
    if (K == HISTORY_K) {
        uint8_t row[HISTORY_WIDTH];
        history_tokens_inplace(tmp, row);
        std::copy(row, row + HISTORY_WIDTH, out.begin());
    } else {
        write_history_tokens(tmp, K, out.data());
    }
    return out;
}

void history_tokens_unmake(Board& b, uint8_t* out) {
    write_history_tokens(b, HISTORY_K, out);
}

namespace {

inline uint64_t bswap64(uint64_t x) {
#if defined(_MSC_VER)
    return _byteswap_uint64(x);
#else
    return __builtin_bswap64(x);
#endif
}

// between: squares strictly between two aligned squares; line: the full line
// through them. Both 0 when the squares are not aligned.
struct LineTables {
    uint64_t between[64][64]{};
    uint64_t line[64][64]{};
    LineTables() {
        for (int a = 0; a < 64; ++a)
            for (int b = 0; b < 64; ++b) {
                const int ra = a >> 3, fa = a & 7, rb = b >> 3, fb = b & 7;
                const int dr = (rb > ra) - (rb < ra), df = (fb > fa) - (fb < fa);
                const bool aligned = a != b && (ra == rb || fa == fb ||
                                                std::abs(rb - ra) == std::abs(fb - fa));
                if (!aligned) continue;
                for (int r = ra + dr, f = fa + df; r != rb || f != fb; r += dr, f += df)
                    between[a][b] |= 1ull << (r * 8 + f);
                for (int s : {1, -1})
                    for (int r = ra, f = fa; r >= 0 && r < 8 && f >= 0 && f < 8;
                         r += s * dr, f += s * df)
                        line[a][b] |= 1ull << (r * 8 + f);
            }
    }
};
const LineTables LINES;

// SPREAD[x]: byte j is 1 where bit j of x is set
struct SpreadTable {
    uint64_t v[256];
    SpreadTable() {
        for (int x = 0; x < 256; ++x) {
            v[x] = 0;
            for (int j = 0; j < 8; ++j)
                if (x >> j & 1) v[x] |= 1ull << (8 * j);
        }
    }
};
const SpreadTable SPREAD;

// Per-square counts held bit-sliced in four bitboards (counts up to 15).
struct SlicedCount {
    uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    void add(uint64_t a) {
        uint64_t c = b0 & a; b0 ^= a; a = c;
        c = b1 & a; b1 ^= a; a = c;
        c = b2 & a; b2 ^= a; a = c;
        b3 ^= a;
    }
    // 64 u8 counts; flip mirrors the ranks
    void write(bool flip, uint8_t* out) const {
        uint64_t p0 = b0, p1 = b1, p2 = b2, p3 = b3;
        if (flip) { p0 = bswap64(p0); p1 = bswap64(p1); p2 = bswap64(p2); p3 = bswap64(p3); }
        for (int r = 0; r < 8; ++r) {
            const int s = 8 * r;
            const uint64_t v = SPREAD.v[(p0 >> s) & 255] | SPREAD.v[(p1 >> s) & 255] << 1 |
                               SPREAD.v[(p2 >> s) & 255] << 2 | SPREAD.v[(p3 >> s) & 255] << 3;
            std::memcpy(out + s, &v, 8);
        }
    }
};

// Pieces of side c pinned to c's king.
uint64_t pinned_pieces(const chess::Board& bd, chess::Color c, int k) {
    using chess::PieceType;
    const chess::Color e = ~c;
    const uint64_t eq = bd.pieces(PieceType::QUEEN, e).getBits();
    const uint64_t erq = bd.pieces(PieceType::ROOK, e).getBits() | eq;
    const uint64_t ebq = bd.pieces(PieceType::BISHOP, e).getBits() | eq;
    uint64_t snipers =
        (chess::attacks::rook(chess::Square(k), 0ull).getBits() & erq) |
        (chess::attacks::bishop(chess::Square(k), 0ull).getBits() & ebq);
    const uint64_t occ = bd.occ().getBits();
    const uint64_t own = bd.us(c).getBits();
    uint64_t pinned = 0;
    while (snipers) {
        const int s = ctzll_u64(snipers);
        snipers &= snipers - 1;
        const uint64_t blk = LINES.between[k][s] & occ;
        if (blk && !(blk & (blk - 1)) && (blk & own)) pinned |= blk;
    }
    return pinned;
}

template <chess::Color::underlying c>
void side_attack_counts(const chess::Board& bd, SlicedCount* ctr) {
    using chess::PieceType;
    using chess::Square;
    using chess::attacks;
    const int k = bd.kingSq(c).index();
    const uint64_t pinned = pinned_pieces(bd, c, k);
    const uint64_t occ = bd.occ().getBits();
    const uint64_t* line = LINES.line[k];

    const uint64_t pawns = bd.pieces(PieceType::PAWN, c).getBits();
    const chess::Bitboard free_pawns(pawns & ~pinned);
    ctr[0].add(attacks::pawnLeftAttacks<c>(free_pawns).getBits());
    ctr[0].add(attacks::pawnRightAttacks<c>(free_pawns).getBits());
    for (uint64_t p = pawns & pinned; p; p &= p - 1) {
        const int sq = ctzll_u64(p);
        ctr[0].add(attacks::pawn(c, Square(sq)).getBits() & line[sq]);
    }

    // a pinned knight never moves along its pin line
    for (uint64_t n = bd.pieces(PieceType::KNIGHT, c).getBits() & ~pinned; n; n &= n - 1)
        ctr[1].add(attacks::knight(Square(ctzll_u64(n))).getBits());

    auto sliders = [&](PieceType pt, int slot) {
        for (uint64_t s = bd.pieces(pt, c).getBits(); s; s &= s - 1) {
            const int sq = ctzll_u64(s);
            uint64_t a = 0;
            if (pt != PieceType::ROOK) a |= attacks::bishop(Square(sq), occ).getBits();
            if (pt != PieceType::BISHOP) a |= attacks::rook(Square(sq), occ).getBits();
            if (pinned >> sq & 1) a &= line[sq];
            ctr[slot].add(a);
        }
    };
    sliders(PieceType::BISHOP, 2);
    sliders(PieceType::ROOK, 3);
    sliders(PieceType::QUEEN, 4);
    ctr[5].add(attacks::king(Square(k)).getBits());
}

constexpr chess::PieceType XC0BPA_PT[6] = {
    chess::PieceType::PAWN, chess::PieceType::KNIGHT, chess::PieceType::BISHOP,
    chess::PieceType::ROOK, chess::PieceType::QUEEN, chess::PieceType::KING
};

// Frames f..HISTORY_K-1 of b's bit planes, unmaking b one move per frame and
// pushing each move back once the older frames are written. Repetition flags
// follow history_frames.
void xc0bpa_frames(Board& b, int f, int H, chess::Color us, bool flip, uint8_t* out,
                uint8_t& rep, uint8_t& present) {
    const chess::Board& rb = b.raw_board();
    uint8_t* fr = out + static_cast<size_t>(f) * 96;
    for (int side = 0; side < 2; ++side) {
        const chess::Color col = side ? ~us : us;
        for (int p = 0; p < 6; ++p) {
            uint64_t bb = rb.pieces(XC0BPA_PT[p], col).getBits();
            if (flip) bb = bswap64(bb);
            std::memcpy(fr + (side * 6 + p) * 8, &bb, 8);
        }
    }
    if (H >= 2 && f < H && b.is_repetition(1)) rep |= static_cast<uint8_t>(1 << f);
    if (f > 0) present |= static_cast<uint8_t>(1 << (f - 1));
    if (f + 1 >= HISTORY_K) return;
    const std::optional<chess::Move> m = b.last_move();
    if (!m || !b.unmake()) {
        std::memset(fr + 96, 0, static_cast<size_t>(HISTORY_K - f - 1) * 96);
        return;
    }
    xc0bpa_frames(b, f + 1, H, us, flip, out, rep, present);
    b.push_packed(m->move());
}

}  // namespace

void attack_counts(const chess::Board& b, uint8_t* out) {
    SlicedCount w[6], k[6];
    side_attack_counts<chess::Color::WHITE>(b, w);
    side_attack_counts<chess::Color::BLACK>(b, k);
    const bool black = b.sideToMove() == chess::Color::BLACK;
    const SlicedCount* us = black ? k : w;
    const SlicedCount* them = black ? w : k;
    for (int p = 0; p < 6; ++p) {
        us[p].write(black, out + p * 64);
        them[p].write(black, out + (6 + p) * 64);
    }
}

void xc0h_attacks_inplace(Board& b, uint8_t* out) {
    history_tokens_inplace(b, out);
    attack_counts(b.raw_board(), out + HISTORY_WIDTH);
}

void xc0bpa_inplace(Board& b, uint8_t* out) {
    const chess::Board& cur = b.raw_board();
    const chess::Color us = cur.sideToMove();
    const bool flip = us == chess::Color::BLACK;
    const int H = static_cast<int>(cur.halfMoveClock());

    using CRSide = chess::Board::CastlingRights::Side;
    const auto cr = cur.castlingRights();
    uint8_t cast = 0;
    cast |= cr.has(us,  CRSide::KING_SIDE)  ? 1 : 0;
    cast |= cr.has(us,  CRSide::QUEEN_SIDE) ? 2 : 0;
    cast |= cr.has(~us, CRSide::KING_SIDE)  ? 4 : 0;
    cast |= cr.has(~us, CRSide::QUEEN_SIDE) ? 8 : 0;
    const chess::Square ep = cur.enpassantSq();
    const uint8_t ep_idx = ep == chess::Square::NO_SQ
        ? 64 : static_cast<uint8_t>(flip ? ep.index() ^ 56 : ep.index());

    attack_counts(cur, out + XC0BPA_PLANES_WIDTH);
    uint8_t rep = 0, present = 0;
    xc0bpa_frames(b, 0, H, us, flip, out, rep, present);

    uint8_t* meta = out + XC0BPA_META;
    meta[0] = static_cast<uint8_t>(std::min(H, 255));
    meta[1] = ep_idx;
    meta[2] = static_cast<uint8_t>(rep | (flip ? 1 << 6 : 0));
    meta[3] = cast;
    meta[4] = present;
}

namespace {

// One xc0h frame from bitboards: 6 piece types, then us, them occupancy.
void ring_frame_tokens(const uint64_t* pc, uint64_t us, uint64_t them, int ep, bool flip,
                       uint8_t* out) {
    const int x = flip ? 56 : 0;
    std::memset(out, 0, 64);
    for (int p = 0; p < 6; ++p) {
        for (uint64_t b = pc[p] & us; b; b &= b - 1)
            out[ctzll_u64(b) ^ x] = static_cast<uint8_t>(p + 1);
        for (uint64_t b = pc[p] & them; b; b &= b - 1)
            out[ctzll_u64(b) ^ x] = static_cast<uint8_t>(p + 1 + HT_THEM_BASE);
    }
    if (ep != 64) out[ep ^ x] = static_cast<uint8_t>(HT_EP);
}

uint64_t cur_piece_bb(const chess::Board& b, int pt) {
    return b.pieces(static_cast<chess::PieceType::underlying>(pt)).getBits();
}

int ep_index(chess::Square ep) {
    return ep == chess::Square::NO_SQ ? 64 : ep.index();
}

}  // namespace

void history_tokens_inplace(Board& b, uint8_t* out) {
    constexpr int K = HISTORY_K;
    const int need = static_cast<int>(std::min<size_t>(K - 1, b.history_size()));
    if (b.ring_frames() < need) {
        history_tokens_unmake(b, out);
        return;
    }
    const chess::Board& cur = b.raw_board();
    const chess::Color us_col = cur.sideToMove();
    const bool white = us_col == chess::Color::WHITE;
    const bool flip = !white;
    const int H = static_cast<int>(cur.halfMoveClock());
    uint8_t* rep = out + K * 64;

    uint64_t pc[6];
    for (int pt = 0; pt < 6; ++pt) pc[pt] = cur_piece_bb(cur, pt);
    ring_frame_tokens(pc, cur.us(us_col).getBits(), cur.them(us_col).getBits(),
                      ep_index(cur.enpassantSq()), flip, out);
    rep[0] = (H >= 2 && cur.isRepetition(1)) ? 1 : 0;
    for (int f = 1; f <= need; ++f) {
        const uint64_t* s = b.ring_frame(f);
        ring_frame_tokens(s, white ? s[6] : s[7], white ? s[7] : s[6],
                          ep_index(cur.enpassantBack(f)), flip, out + f * 64);
        rep[f] = (H >= 2 && f < H && cur.isRepetitionBack(f)) ? 1 : 0;
    }
    if (need + 1 < K) {
        std::memset(out + (need + 1) * 64, HT_PAD, static_cast<size_t>(K - need - 1) * 64);
        std::memset(rep + need + 1, 0, static_cast<size_t>(K - need - 1));
    }

    using CRSide = chess::Board::CastlingRights::Side;
    const auto cr = cur.castlingRights();
    int cast = 0;
    cast |= cr.has(us_col,  CRSide::KING_SIDE)  ? 1 : 0;
    cast |= cr.has(us_col,  CRSide::QUEEN_SIDE) ? 2 : 0;
    cast |= cr.has(~us_col, CRSide::KING_SIDE)  ? 4 : 0;
    cast |= cr.has(~us_col, CRSide::QUEEN_SIDE) ? 8 : 0;
    uint8_t* meta = rep + K;
    meta[0] = static_cast<uint8_t>(cast);
    meta[1] = white ? 0 : 1;
    meta[2] = static_cast<uint8_t>(H);
}

void xc0bpa_ring(Board& b, uint8_t* out) {
    constexpr int K = HISTORY_K;
    const int need = static_cast<int>(std::min<size_t>(K - 1, b.history_size()));
    if (b.ring_frames() < need) {
        xc0bpa_inplace(b, out);
        return;
    }
    const chess::Board& cur = b.raw_board();
    const chess::Color us = cur.sideToMove();
    const bool white = us == chess::Color::WHITE;
    const bool flip = !white;
    const int H = static_cast<int>(cur.halfMoveClock());

    attack_counts(cur, out + XC0BPA_PLANES_WIDTH);
    uint8_t rep = 0, present = 0;
    auto planes = [&](const uint64_t* pc, uint64_t usb, uint64_t themb, uint8_t* fr) {
        for (int p = 0; p < 6; ++p) {
            uint64_t a = pc[p] & usb, t = pc[p] & themb;
            if (flip) { a = bswap64(a); t = bswap64(t); }
            std::memcpy(fr + p * 8, &a, 8);
            std::memcpy(fr + (6 + p) * 8, &t, 8);
        }
    };
    uint64_t pc[6];
    for (int pt = 0; pt < 6; ++pt) pc[pt] = cur_piece_bb(cur, pt);
    planes(pc, cur.us(us).getBits(), cur.them(us).getBits(), out);
    if (H >= 2 && cur.isRepetition(1)) rep |= 1;
    for (int f = 1; f <= need; ++f) {
        const uint64_t* s = b.ring_frame(f);
        planes(s, white ? s[6] : s[7], white ? s[7] : s[6], out + f * 96);
        if (H >= 2 && f < H && cur.isRepetitionBack(f)) rep |= static_cast<uint8_t>(1 << f);
        present |= static_cast<uint8_t>(1 << (f - 1));
    }
    if (need + 1 < K)
        std::memset(out + (need + 1) * 96, 0, static_cast<size_t>(K - need - 1) * 96);

    using CRSide = chess::Board::CastlingRights::Side;
    const auto cr = cur.castlingRights();
    uint8_t cast = 0;
    cast |= cr.has(us,  CRSide::KING_SIDE)  ? 1 : 0;
    cast |= cr.has(us,  CRSide::QUEEN_SIDE) ? 2 : 0;
    cast |= cr.has(~us, CRSide::KING_SIDE)  ? 4 : 0;
    cast |= cr.has(~us, CRSide::QUEEN_SIDE) ? 8 : 0;
    const chess::Square ep = cur.enpassantSq();
    uint8_t* meta = out + XC0BPA_META;
    meta[0] = static_cast<uint8_t>(std::min(H, 255));
    meta[1] = ep == chess::Square::NO_SQ
        ? 64 : static_cast<uint8_t>(flip ? ep.index() ^ 56 : ep.index());
    meta[2] = static_cast<uint8_t>(rep | (flip ? 1 << 6 : 0));
    meta[3] = cast;
    meta[4] = present;
}

size_t leaf_encoding_width(int kind) {
    switch (kind) {
        case ENC_XC0H:  return HISTORY_WIDTH;
        case ENC_XC0HA: return XC0HA_WIDTH;
        case ENC_XC0BPA:   return XC0BPA_WIDTH;
        case ENC_XC0BPA_RING:  return XC0BPA_WIDTH;
        default:        return 0;
    }
}

void encode_leaf_row(int kind, Board& b, uint8_t* out) {
    switch (kind) {
        case ENC_XC0H:  history_tokens_inplace(b, out); break;
        case ENC_XC0HA: xc0h_attacks_inplace(b, out); break;
        case ENC_XC0BPA:   xc0bpa_inplace(b, out); break;
        case ENC_XC0BPA_RING:  xc0bpa_ring(b, out); break;
        default: break;
    }
}

namespace {

using chess::Bitboard;
using chess::Color;
using chess::PieceType;

template <Color::underlying c>
Bitboard attack_map(const chess::Board& bd) {
    const Bitboard occ = bd.occ();
    const Bitboard queens = bd.pieces(PieceType::QUEEN, c);
    const Bitboard pawns = bd.pieces(PieceType::PAWN, c);
    Bitboard knights = bd.pieces(PieceType::KNIGHT, c);
    Bitboard diag = bd.pieces(PieceType::BISHOP, c) | queens;
    Bitboard orth = bd.pieces(PieceType::ROOK, c) | queens;
    Bitboard seen = chess::attacks::pawnLeftAttacks<c>(pawns)
                  | chess::attacks::pawnRightAttacks<c>(pawns);
    while (knights) seen |= chess::attacks::knight(knights.pop());
    while (diag) seen |= chess::attacks::bishop(diag.pop(), occ);
    while (orth) seen |= chess::attacks::rook(orth.pop(), occ);
    return seen | chess::attacks::king(bd.kingSq(c));
}

// [color][square]: files f-1..f+1 on every rank ahead of the pawn
struct PassedMasks {
    std::uint64_t m[2][64]{};
    PassedMasks() {
        for (int sq = 0; sq < 64; ++sq) {
            const int f = sq & 7, r = sq >> 3;
            for (int rr = 0; rr < 8; ++rr)
                for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ++ff) {
                    const std::uint64_t bit = 1ull << (rr * 8 + ff);
                    if (rr > r) m[0][sq] |= bit;
                    if (rr < r) m[1][sq] |= bit;
                }
        }
    }
};
const PassedMasks PASSED;

// color: 0 white, 1 black
int passed_count(Bitboard pawns, Bitboard enemy_pawns, int color) {
    int n = 0;
    while (pawns) {
        const int sq = pawns.pop();
        n += (PASSED.m[color][sq] & enemy_pawns.getBits()) == 0;
    }
    return n;
}

// mean ranks advanced from the start rank, 0 with no pawns
float pawn_depth(Bitboard pawns, bool white) {
    const int n = pawns.count();
    if (!n) return 0.0f;
    int total = 0;
    for (int rel = 2; rel < 7; ++rel) {
        const int rank = white ? rel : 7 - rel;
        total += (rel - 1) * (pawns & Bitboard(0xffull << (8 * rank))).count();
    }
    return static_cast<float>(total) / n;
}

// our-pawn-attacks-their-pawn pairs; legal en passant captures are added
// from the move counts
template <Color::underlying c>
int pawn_tension(const chess::Board& bd) {
    const Bitboard ours = bd.pieces(PieceType::PAWN, c);
    const Bitboard theirs = bd.pieces(PieceType::PAWN, ~Color(c));
    return (chess::attacks::pawnLeftAttacks<c>(ours) & theirs).count()
         + (chess::attacks::pawnRightAttacks<c>(ours) & theirs).count();
}

float ring_fraction(Bitboard ring, Bitboard enemy_attacks) {
    return static_cast<float>((ring & enemy_attacks).count()) / ring.count();
}

MoveCounts count_moves(const chess::Board& bd, const chess::Movelist& moves) {
    const chess::Square ksq = bd.kingSq(bd.sideToMove());
    MoveCounts mc;
    mc.legal = moves.size();
    for (const chess::Move m : moves) {
        const bool capture = bd.isCapture(m);
        mc.captures += capture;
        mc.checks += bd.givesCheck(m) != chess::CheckType::NO_CHECK;
        mc.pawn_pushes += !capture && bd.at<PieceType>(m.from()) == PieceType::PAWN;
        mc.king_moves += m.from() == ksq;
        mc.en_passant += m.typeOf() == chess::Move::ENPASSANT;
    }
    return mc;
}

void state_part(const Board& b, BoardFeatures& f) {
    const chess::Board& bd = b.raw_board();
    f[BF_IN_CHECK] = bd.inCheck();
    f[BF_HMC] = static_cast<float>(bd.halfMoveClock());
    f[BF_REPS] = static_cast<float>(bd.countRepetitions());
    f[BF_FULLMOVE] = static_cast<float>(bd.fullMoveNumber());
    // a capture resets the clock; a pawn move captures only when it leaves its file
    bool last_capture = false;
    if (const auto m = b.last_move(); m && bd.halfMoveClock() == 0) {
        const bool pawn = m->typeOf() == chess::Move::PROMOTION
                       || bd.at<PieceType>(m->to()) == PieceType::PAWN;
        last_capture = !pawn || m->from().file() != m->to().file();
    }
    f[BF_LAST_CAPTURE] = last_capture;
}

void bitboard_part(const chess::Board& bd, BoardFeatures& f) {
    const Color us = bd.sideToMove(), them = ~us;
    const bool white = us == Color::WHITE;
    static constexpr PieceType TYPES[5] = {PieceType::PAWN, PieceType::KNIGHT,
        PieceType::BISHOP, PieceType::ROOK, PieceType::QUEEN};
    for (int i = 0; i < 5; ++i) {
        f[BF_US_P + i] = static_cast<float>(bd.pieces(TYPES[i], us).count());
        f[BF_THEM_P + i] = static_cast<float>(bd.pieces(TYPES[i], them).count());
    }

    const Bitboard white_atk = attack_map<Color::underlying::WHITE>(bd);
    const Bitboard black_atk = attack_map<Color::underlying::BLACK>(bd);
    const Bitboard atk_us = white ? white_atk : black_atk;
    const Bitboard atk_them = white ? black_atk : white_atk;
    f[BF_ATK_US] = static_cast<float>(atk_us.count());
    f[BF_ATK_THEM] = static_cast<float>(atk_them.count());
    f[BF_ATK_BOTH] = static_cast<float>((atk_us & atk_them).count());

    const Bitboard kings = bd.pieces(PieceType::KING);
    const Bitboard ours = bd.us(us) & ~kings, theirs = bd.us(them) & ~kings;
    f[BF_HANGING_US] = static_cast<float>((ours & atk_them & ~atk_us).count());
    f[BF_HANGING_THEM] = static_cast<float>((theirs & atk_us & ~atk_them).count());

    const Bitboard pawns_us = bd.pieces(PieceType::PAWN, us);
    const Bitboard pawns_them = bd.pieces(PieceType::PAWN, them);
    f[BF_PAWN_DEPTH_US] = pawn_depth(pawns_us, white);
    f[BF_PAWN_DEPTH_THEM] = pawn_depth(pawns_them, !white);
    f[BF_PASSED_US] = static_cast<float>(passed_count(pawns_us, pawns_them, !white));
    f[BF_PASSED_THEM] = static_cast<float>(passed_count(pawns_them, pawns_us, white));
    f[BF_PAWN_TENSION] = static_cast<float>(
        white ? pawn_tension<Color::underlying::WHITE>(bd)
              : pawn_tension<Color::underlying::BLACK>(bd));

    f[BF_KING_RING_US] = ring_fraction(chess::attacks::king(bd.kingSq(us)), atk_them);
    f[BF_KING_RING_THEM] = ring_fraction(chess::attacks::king(bd.kingSq(them)), atk_us);

    static constexpr int VALUES[5] = {1, 3, 3, 5, 9};
    int att_us = 0, att_them = 0, def_us = 0, def_them = 0;
    for (int i = 0; i < 5; ++i) {
        const Bitboard mine = bd.pieces(TYPES[i], us);
        const Bitboard yours = bd.pieces(TYPES[i], them);
        att_us += VALUES[i] * (mine & atk_them).count();
        att_them += VALUES[i] * (yours & atk_us).count();
        def_us += VALUES[i] * (mine & atk_us).count();
        def_them += VALUES[i] * (yours & atk_them).count();
    }
    f[BF_ATTACKED_MAT_US] = static_cast<float>(att_us);
    f[BF_ATTACKED_MAT_THEM] = static_cast<float>(att_them);
    f[BF_DEFENDED_MAT_US] = static_cast<float>(def_us);
    f[BF_DEFENDED_MAT_THEM] = static_cast<float>(def_them);
}

// divisor per board feature, putting the selfplay p99 at about 0.5..1
constexpr float BOARD_SCALE[NUM_BOARD_FEATURES] = {
    50, 1, 100, 1,
    64, 8, 8, 16, 8, 1,
    8, 2, 2, 2, 1,
    8, 2, 2, 2, 1,
    48, 48, 32, 4, 4, 20, 20, 39, 39,
    1, 1,
    4, 4, 4, 4, 4,
};

} // namespace

BoardFeatures board_features(const Board& b, const MoveCounts& mc) {
    BoardFeatures f{};
    f[BF_LEGAL] = static_cast<float>(mc.legal);
    f[BF_CAPTURES] = static_cast<float>(mc.captures);
    f[BF_CHECKS] = static_cast<float>(mc.checks);
    f[BF_PAWN_PUSHES] = static_cast<float>(mc.pawn_pushes);
    f[BF_KING_MOVES] = static_cast<float>(mc.king_moves);
    state_part(b, f);
    bitboard_part(b.raw_board(), f);
    f[BF_PAWN_TENSION] += static_cast<float>(mc.en_passant);
    return f;
}

BoardFeatures board_features(const Board& b) {
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, b.raw_board());
    return board_features(b, count_moves(b.raw_board(), moves));
}

void scale_board_features(BoardFeatures& f) {
    for (int i = 0; i < NUM_BOARD_FEATURES; ++i)
        f[i] = std::min(f[i] / BOARD_SCALE[i], FEATURE_CLIP);
}

} // namespace backend
