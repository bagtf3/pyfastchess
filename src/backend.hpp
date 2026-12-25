#pragma once
#include <string>
#include <vector>
#include <array>
#include <tuple>
#include <stdexcept>
#include <cstdint>
#include <optional>
#include "chess.hpp"

namespace backend {

// Policy-space index (1858 domain) of a packed move, side to move's view.
uint16_t policy_index(uint16_t packed, bool stm_white);

class Board;

// Fast bitboard-based variant — same output layout as stacked_planes_bytes,
// but built directly from chess::Bitboard u64s for speed.
std::vector<uint8_t> stacked_planes_bytes_bitboards(const Board& b, int num_frames = 5);

// Return token ids, STM made white. Indexing is 0..63 (a1..h8), int16_t.
std::array<int16_t, 64> board_to_64_tokens(const Board& b);

// Return a flat uint8 mask (length TOTAL_MOVE_SPACE = 4288) where 1 = sometimes-legal.
// Pure geometry: queen + knight reachability for main region, |df|<=1 for underpromos.
// Identical index formula to legal_move_mask() so the two masks are directly comparable.
std::vector<uint8_t> build_sometimes_legal_mask();

// Return LC0-compatible input features as flat uint8 (112 * 8 * 8 = 7168 bytes).
// Layout: 8 history frames * 13 planes (12 piece planes + 1 rep flag) + 8 suffix planes.
// Piece planes within a frame: [0..5] = STM P/N/B/R/Q/K, [6..11] = OPP P/N/B/R/Q/K.
// STM-as-white orientation; ranks flipped for black to move.
// Suffix planes (104..111): us_ooo, us_oo, them_ooo, them_oo, stm, rule50_raw, zeros, ones.
// Matches lc0 input_format 1 (classical): full 0/1 castling planes and a side-to-move
// plane at 108; en passant is not a suffix plane -- it is implicit in the history piece
// planes (recoverable via ep_from_history_planes).
// Plane 109 stores the raw halfmove clock — divide by 99.0 when converting to float32.
std::vector<uint8_t> board_to_lc0_features(const Board& b);

// Compact token-based history encoder. Returns a flat int16 buffer of length
// K*64 + K + 3: K frames of 64 tokens (frame 0 = current, rest = history, all in
// current-STM orientation, missing frames padded), then per-frame repetition
// counts (K), then castling state (0..15), side-to-move, and raw halfmove clock.
std::vector<int16_t> board_to_history_tokens(const Board& b, int K);

// The history length the model is built for; the tree and the forest gather
// encode with it.
constexpr int HISTORY_K = 6;
constexpr size_t HISTORY_WIDTH = static_cast<size_t>(HISTORY_K) * 65 + 3;

// board_to_history_tokens(b, HISTORY_K) as uint8, which holds every value
// (tokens 0..14, flags 0/1, castling 0..15, side 0/1, halfmove clock 0..255),
// written to out. History frames come from b's frame ring and stored states;
// when the ring holds fewer frames than the history, from
// history_tokens_unmake. b ends as it started.
void history_tokens_inplace(Board& b, uint8_t* out);
// The same output, reading history frames by unmaking b in place.
void history_tokens_unmake(Board& b, uint8_t* out);

// Attack counts, current-STM orientation: 12 maps of 64 u8, [us P,N,B,R,Q,K,
// them P,N,B,R,Q,K], each square's count of that side's pieces of that type
// attacking it. Sliders stop at the first piece; a piece pinned to its own
// king attacks only along the pin line.
constexpr size_t ATTACK_WIDTH = 12 * 64;
void attack_counts(const chess::Board& b, uint8_t* out);

// History tokens (HISTORY_WIDTH) then attack_counts (ATTACK_WIDTH).
constexpr size_t XC0HA_WIDTH = HISTORY_WIDTH + ATTACK_WIDTH;
void xc0h_attacks_inplace(Board& b, uint8_t* out);

// xc0-bpa: bit-plane history plus attack counts, all u8.
//   [0, 576)       HISTORY_K frames x 12 bitboards (us P..K, them P..K), current-STM
//                  orientation, 8 bytes each, byte r = rank r, bit f = file f.
//                  A missing frame is all zero.
//   [576, 1344)    attack_counts
//   [1344]         halfmove clock
//   [1345]         en passant square (STM orientation), 64 = none
//   [1346]         bits 0..5 repetition flag per frame, bit 6 side to move (1 = black)
//   [1347]         castling: us_OO | us_OOO<<1 | them_OO<<2 | them_OOO<<3
//   [1348]         bits 0..4: history frames 1..5 present
constexpr size_t XC0BPA_PLANES_WIDTH = static_cast<size_t>(HISTORY_K) * 12 * 8;
constexpr size_t XC0BPA_META = XC0BPA_PLANES_WIDTH + ATTACK_WIDTH;
constexpr size_t XC0BPA_WIDTH = XC0BPA_META + 5;
void xc0bpa_inplace(Board& b, uint8_t* out);

// Leaf row encoders the tree can write during a descent.
enum LeafEncoding : int { ENC_XC0H = 0, ENC_XC0HA = 1, ENC_XC0BPA = 2, ENC_NONE = 3,
                         ENC_XC0BPA_RING = 4 };

// xc0bpa_inplace output, history frames read from b's ring and stored states;
// when the ring holds fewer frames than the history, from xc0bpa_inplace.
void xc0bpa_ring(Board& b, uint8_t* out);
size_t leaf_encoding_width(int kind);
// Writes kind's row for b to out; b ends as it started.
void encode_leaf_row(int kind, Board& b, uint8_t* out);

static constexpr size_t MOVE_TO_BASE = 64;           // base 64 dest squares
static constexpr size_t NUM_UNDERPROMOS = 3;         // LC0 promo region: Q, R, B (knight = bare move)
static constexpr size_t MOVE_TO_WIDTH = MOVE_TO_BASE + NUM_UNDERPROMOS; // 67
static constexpr size_t TOTAL_MOVE_SPACE = 64 * MOVE_TO_WIDTH; // 4288

// Result of the fused terminal-check + movegen. One movegen serves both.
// terminal_value set  -> game over, moves is meaningless.
// terminal_value unset -> game continues, moves holds the raw legal moves so the
// caller can expand without generating them a second time.
struct TerminalOrMoves {
    std::optional<float> terminal_value;   // white-POV: -1, 0, +1
    chess::Movelist moves;
    int rep = 0;   // prior occurrences of the position; 0 or 1 when not terminal
};

struct LegalMaskandMap {
    // compact per-move list: pair<uci_string, stm_pov_idx>
    std::vector<std::pair<std::string, uint16_t>> uci_idx_pairs;

    // optional non-owning pointer to an external read-only lookup that maps
    // exactly the same (uci, idx) pairs. If non-null, lookup() will return this.
    // This pointer is intentionally a raw pointer to avoid copies; it must outlive
    // the LegalMaskandMap user when set.
    const std::vector<std::pair<std::string, uint16_t>>* uci_idx_lookup = nullptr;

    // helper accessor: returns external lookup if set, otherwise the owned vector
    const std::vector<std::pair<std::string, uint16_t>>& lookup() const {
        return uci_idx_lookup ? *uci_idx_lookup : uci_idx_pairs;
    }
};

class Board {
public:
    Board();
    explicit Board(const std::string& fen);

    // Use default copy/move; fast if chess::Board is trivially copyable
    Board(const Board&) = default;
    Board& operator=(const Board&) = default;
    Board clone() const { return *this; }  // helper for pybind

    // Core API
    std::string fen(bool include_counters = true) const;
    std::vector<std::string> legal_moves() const;
    bool push_uci(const std::string& uci);
    bool unmake();

    std::uint64_t hash() const;
    std::uint64_t zobrist_full() const;
    // hash() salted by repetition count and a halfmove-clock bucket, so the
    // caches keep repeated and near-fifty-move positions apart. Pass rep when
    // it is already known (terminal_or_legal_moves) to skip the scan.
    std::uint64_t cache_key() const;
    std::uint64_t cache_key(int rep) const;
    static std::uint64_t cache_key(const chess::Board& b, int rep) noexcept;

    // Prefer this internally. side_to_move() builds a std::string just to
    // report one bit, and it was being called on hot paths to do it.
    bool white_to_move() const noexcept {
        return board_.sideToMove() == chess::Color::WHITE;
    }
    std::string side_to_move() const;
    std::string enpassant_sq() const;
    std::string castling_rights() const;

    int halfmove_clock() const;
    int fullmove_number() const;
    bool is_repetition(int count) const;   // count = PRIOR occurrences (2 = threefold)
    int count_repetitions() const;
    // count = PRIOR occurrences after making uci, same convention as is_repetition()
    // (default 2 = would create a genuine threefold-repetition draw).
    bool would_be_repetition(const std::string& uci, int count = 2) const;

    bool is_capture(const std::string& uci) const;
    bool gives_double_attack(const std::string& uci, bool include_king = false) const;
    bool is_pawn_move(const std::string& uci) const;
    bool in_check() const;
    bool gives_check(const std::string& uci) const;
    bool gives_checkmate(const std::string& uci) const;

    std::pair<std::string, std::string> is_game_over() const;
    bool is_terminal() const;

    size_t history_size() const;
    std::vector<std::string> history_uci() const;
    void clear_history();

    // History frames 1..ring_frames() are held in the ring; an unmake drops
    // the oldest, so after one the ring may hold fewer than the history.
    static constexpr int RING_FRAMES = 5;
    int ring_frames() const noexcept {
        return static_cast<int>(std::min<size_t>(ring_n_, history_.size()));
    }
    // frame f in 1..ring_frames(): 6 piece-type bitboards, white, black
    const uint64_t* ring_frame(int f) const noexcept {
        return ring_[(ply_ - static_cast<size_t>(f)) % RING_FRAMES].data();
    }
    // o's ring, for a board in o's position (the walk board back at the root)
    void copy_ring(const Board& o) noexcept { ring_ = o.ring_; ring_n_ = o.ring_n_; }

    // Plies pushed onto this board. Survives prepare_for_push, unlike
    // history_size(), so it stays valid on trimmed search-tree boards.
    size_t game_ply() const { return ply_; }

    // Drop unreachable position history before the single push this board will
    // ever see. keep_min must cover the repetition scan window and whatever the
    // encoders unmake: max(halfmove_clock() + 2, HISTORY_FLOOR).
    void prepare_for_push(size_t keep_min);

    std::string san(const std::string& uci) const;
    int material_count() const;
    int piece_count() const;
    int mvvlva(const std::string& uci) const;

    // Returns (from_idx, to_idx, piece_idx, promo_idx) using collapsed promo scheme
    std::tuple<int,int,int,int> move_to_labels(const std::string& uci) const;

    // Returns four vectors: from, to, piece, promo (collapsed promo scheme)
    std::tuple<std::vector<int>, std::vector<int>, std::vector<int>, std::vector<int>>
    moves_to_labels(const std::vector<std::string>& ucis) const;

    // Returns a vector of (from*64 + to) indices in STM-POV order for the supplied UCIs.
    std::vector<uint16_t> moves_to_indices(const std::vector<std::string>& ucis) const;

    LegalMaskandMap legal_move_mask() const;

    // Single movegen serving both terminal detection and expansion.
    // Semantics are identical to isGameOver() -> terminal_value_white_pov().
    TerminalOrMoves terminal_or_legal_moves() const noexcept;

    // Format an already-generated movelist into (uci, policy_idx) pairs.
    // Same output as legal_move_mask().uci_idx_pairs, without the movegen.
    std::vector<std::pair<std::string, uint16_t>>
    pairs_from_moves(const chess::Movelist& ml) const;

    // Same, but carrying the packed 16-bit chess::Move instead of a UCI string.
    // The packed move is the complete move identity and feeds makeMove with no
    // parsing, so the search never needs the string form.
    std::vector<std::pair<uint16_t, uint16_t>>
    packed_pairs_from_moves(const chess::Movelist& ml) const;

    // Play an already-packed move. No uciToMove parse, no legal-move search.
    bool push_packed(uint16_t packed);

    // Packed move <-> UCI, for the Python boundary only. uci_from_packed
    // reproduces exactly what pairs_from_moves would have stored, including
    // king-destination castling (moveToUci handles that when chess960 = false).
    static std::string uci_from_packed(uint16_t packed);
    uint16_t packed_from_uci(const std::string& uci) const;

    // returns 0 if empty, 1..6 for white pawn..king, -1..-6 for black pawn..king
    int piece_at(int square) const;
    // convenience: same but returns 0..6 (0 = none, 1..6 pawn..king) and separate color function
    int piece_type_at(int square) const;           // 0..6
    std::string piece_color_at(int square) const;  // "w", "b", or ""
    // fast bitboard check: true if either side has a queen
    bool any_queens() const;
    /// Return attackers of given color on `square`:
    /// - attackers_u64("w", sq) -> uint64_t bitboard of origin squares (LSB = a1)
    /// - attackers_list("w", sq) -> std::vector<int> list of origin square indices 0..63
    uint64_t attackers_u64(const std::string& color, int square) const;
    std::vector<int> attackers_list(const std::string& color, int square) const;
    // expose raw chess board if you want direct access:
    const chess::Board& raw_board() const { return board_; }
    // empty when no move has been pushed or history was cleared
    std::optional<chess::Move> last_move() const {
        if (history_.empty()) return std::nullopt;
        return history_.back();
    }

private:
    float mate_value_white_pov() const noexcept;
    static std::string color_to_char(chess::Color c);
    static std::string reason_to_string(chess::GameResultReason r);
    static std::string result_to_string(chess::GameResult g);

    chess::Board board_{};
    std::vector<chess::Move> history_;
    size_t ply_ = 0;

    // The last RING_FRAMES positions before this one, saved by each push:
    // the 6 piece-type bitboards then white, black occupancy.
    std::array<std::array<uint64_t, 8>, RING_FRAMES> ring_{};
    uint8_t ring_n_ = 0;
    void ring_save() noexcept;
};

// Deepest frame count any encoder unmakes back through (the 8-frame lc0 stack
// at backend.cpp:1010 does 7 unmakes), plus one.
constexpr size_t HISTORY_FLOOR = 9;

// Search-controller root features, STM-POV, raw counts (unscaled).
enum BoardFeature : int {
    // game state
    BF_HMC, BF_REPS, BF_FULLMOVE, BF_LAST_CAPTURE,
    // mobility
    BF_LEGAL, BF_CAPTURES, BF_CHECKS, BF_PAWN_PUSHES, BF_KING_MOVES, BF_IN_CHECK,
    // material
    BF_US_P, BF_US_N, BF_US_B, BF_US_R, BF_US_Q,
    BF_THEM_P, BF_THEM_N, BF_THEM_B, BF_THEM_R, BF_THEM_Q,
    // control
    BF_ATK_US, BF_ATK_THEM, BF_ATK_BOTH, BF_HANGING_US, BF_HANGING_THEM,
    BF_ATTACKED_MAT_US, BF_ATTACKED_MAT_THEM, BF_DEFENDED_MAT_US, BF_DEFENDED_MAT_THEM,
    // king safety
    BF_KING_RING_US, BF_KING_RING_THEM,
    // pawns
    BF_PAWN_DEPTH_US, BF_PAWN_DEPTH_THEM, BF_PASSED_US, BF_PASSED_THEM, BF_PAWN_TENSION,
    NUM_BOARD_FEATURES
};
using BoardFeatures = std::array<float, NUM_BOARD_FEATURES>;

// Upper clip on scaled controller features with no natural bound, so no rare
// position can dominate the input.
constexpr float FEATURE_CLIP = 2.0f;

// The move-list slots of BoardFeatures, counted by whoever holds the moves.
struct MoveCounts {
    int legal = 0, captures = 0, checks = 0, pawn_pushes = 0, king_moves = 0;
    int en_passant = 0;   // legal en passant captures, added into pawn tension
};

// Raw features; the move-list slots come from `mc`.
BoardFeatures board_features(const Board& b, const MoveCounts& mc);
// Generates the legal moves and counts them (givesCheck per move).
BoardFeatures board_features(const Board& b);
// Divide each feature by its fixed scale, into about 0..1, then clip.
void scale_board_features(BoardFeatures& f);

// Normalized: -1 (white losing), 0 (draw), +1 (white winning).
std::optional<float> terminal_value_white_pov(const Board& b) noexcept;

// Centipawn-scaled: returns ±mate_cp or 0 for draws.
std::optional<int>
terminal_value_cp_white_pov(const Board& b, int mate_cp = 32000) noexcept;

} // namespace backend
