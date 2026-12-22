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
// depths: the side to move mates; even: it gets mated), so a proof is the
// shortest mate either way. One node budget and one time limit cover the
// whole call; a search that runs out of either emits only a proof it had
// already completed. The clock is read every kClockEvery nodes. With
// finish_depth, the depth under way when a limit is hit instead runs to its
// end with no further node or clock checks, and no deeper depth starts.
struct ScoutLimits {
    int nodes = 0;          // positions pushed, over every depth and direction;
                            // 0 = no cap
    int plies = 0;          // max search depth in plies (0 = off)
    int time_us = 0;        // 0 = no time limit
    bool finish_depth = false;
};

#ifndef SCOUT_CLOCK_EVERY
#define SCOUT_CLOCK_EVERY 32
#endif
constexpr uint64_t kClockEvery = SCOUT_CLOCK_EVERY;

struct ScoutResult {
    int result = 0;         // side-to-move POV: +1 mates, -1 gets mated, 0 none
    int plies = 0;          // plies to mate when result != 0
    int depth_done = 0;     // highest iterative-deepening ply completed
    uint16_t move = 0;      // packed: the mating move, or the longest defence
    uint64_t nodes = 0;
    bool timed_out = false;
    bool finished = false;      // finish_depth ran the depth that hit a limit
    uint64_t finish_nodes = 0;  // nodes searched after the limit was hit
};

class MateTT;

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim);
ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim,
                       MateTT* tt, uint64_t root_window_sum);
