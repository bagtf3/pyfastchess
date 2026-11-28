#pragma once
#include <chrono>
#include <cstdint>
#include "backend.hpp"

// Mate scout: a proof search with no network for a forced mate either way
// from a position, under the game's own terminal rules (terminal_or_legal_moves on
// the board and its history, so repetitions and the fifty-move rule count).
// The defender always plays every legal move. The attacker plays every move
// on the first wide_plies plies, then checks, captures and promotions for
// sparse_plies more; on its last ply only checks, the only moves that can
// mate. Iterative deepening, one ply at a time, alternates the two
// directions (odd depths: the side to move mates; even: it gets mated), so
// a proof is the shortest mate either way under those moves. One node
// budget and one time limit cover the whole call; a search that runs out
// of either emits only a proof it had already completed. The clock is read
// every kClockEvery nodes.
struct ScoutLimits {
    int nodes = 0;          // positions pushed, over every depth and direction;
                            // 0 = no cap
    int wide_plies = 0;
    int sparse_plies = 0;
    int time_us = 0;        // 0 = no time limit
};

constexpr uint64_t kClockEvery = 32;

struct ScoutResult {
    int result = 0;         // side-to-move POV: +1 mates, -1 gets mated, 0 none
    int plies = 0;          // plies to mate when result != 0
    uint16_t move = 0;      // packed: the mating move, or the longest defence
    uint64_t nodes = 0;
    bool timed_out = false;
};

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim);
