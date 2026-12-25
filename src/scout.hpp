#pragma once
#include <chrono>
#include <cstdint>
#include "backend.hpp"

// Mate scout: a full-width proof search with no network for a forced mate
// either way from a position, under the game's own terminal rules
// (terminal_or_legal_moves on the board and its history, so repetitions and
// the fifty-move rule count). Both sides play every legal move; on the
// attacker's last ply (left == 1) only checks are tried, the only moves that
// can mate. Attacker moves are ordered: check+capture, check, capture, quiet.
// Iterative deepening, one ply at a time, alternates the two directions (odd
// depths: the side to move mates; even: it gets mated), or searches only one
// direction when side != 0 (+1 = STM mates, -1 = STM gets mated). One node
// budget and one time limit cover the whole call; a search that runs out of
// either emits only a proof it had already completed. A mate that rests on a
// longer one stored in the MateTT is kept while the search looks for a shorter
// one, and returned if none turns up; its length is then an upper bound and may
// exceed the plies searched. The clock is read every
// kClockEvery nodes.
struct ScoutLimits {
    int nodes = 0;          // positions pushed, over every depth and direction;
                            // 0 = no cap
    int plies = 0;          // max search depth in plies (0 = off)
    int time_us = 0;        // 0 = no time limit
    int side = 0;           // 0 = both, +1 = STM mates (odd d), -1 = STM mated (even d)
};

constexpr uint64_t kClockEvery = 32;

struct ScoutResult {
    int result = 0;         // side-to-move POV: +1 mates, -1 gets mated, 0 none
    int plies = 0;          // plies to mate when result != 0
    int depth_done = 0;     // highest iterative-deepening ply completed
    uint16_t move = 0;      // packed: the mating move, or the longest defence
    uint64_t nodes = 0;
    bool timed_out = false; // the clock ended the search; result may still
                            // hold a stored mate
};

class MateTT;

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim);
ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim,
                       MateTT* tt, uint64_t root_window_sum);
