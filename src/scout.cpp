#include "scout.hpp"

namespace {

struct Scout {
    backend::Board b;
    const ScoutLimits& lim;
    uint64_t nodes = 0;
    uint64_t budget = 0;
    bool timed = false;
    std::chrono::steady_clock::time_point deadline;
    bool out = false;        // budget spent: every answer since is "no proof"
    uint16_t mate_move = 0;  // the attacker's first move in a proof
    uint16_t refuter = 0;    // the defender's first move that escaped

    Scout(const backend::Board& board, const ScoutLimits& l) : b(board), lim(l) {}

    bool push(const chess::Move m) {
        if (nodes >= budget ||
            (timed && nodes && (nodes & (kClockEvery - 1)) == 0 &&
             std::chrono::steady_clock::now() >= deadline)) {
            out = true;
            return false;
        }
        ++nodes;
        b.push_packed(m.move());
        return true;
    }

    // attacker to move: true when some move mates within `left` plies
    bool attack(int ply, int left) {
        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        if (tom.terminal_value || left < 1) return false;

        // checks, then captures and promotions, then quiet moves on wide plies
        const chess::Board& rb = b.raw_board();
        const bool wide = ply < lim.wide_plies;
        chess::Movelist checks, captures, quiet;
        for (const chess::Move m : tom.moves) {
            if (rb.givesCheck(m) != chess::CheckType::NO_CHECK) checks.add(m);
            else if (left == 1) continue;
            else if (rb.isCapture(m) || m.typeOf() == chess::Move::PROMOTION)
                captures.add(m);
            else if (wide) quiet.add(m);
        }
        for (const chess::Movelist* ml : {&checks, &captures, &quiet}) {
            for (const chess::Move m : *ml) {
                if (!push(m)) return false;
                const bool ok = defend(ply + 1, left - 1);
                b.unmake();
                if (out) return false;
                if (ok) {
                    if (ply == 0) mate_move = m.move();
                    return true;
                }
            }
        }
        return false;
    }

    // defender to move: true when every move is mated within `left` plies
    bool defend(int ply, int left) {
        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        // a nonzero terminal is always the side to move mated
        if (tom.terminal_value) return *tom.terminal_value != 0.0f;
        if (left < 2) return false;
        for (const chess::Move m : tom.moves) {
            if (!push(m)) return false;
            const bool ok = attack(ply + 1, left - 1);
            b.unmake();
            if (out) return false;
            if (!ok) {
                if (ply == 0) refuter = m.move();
                return false;
            }
        }
        return true;
    }
};

}  // namespace

ScoutResult mate_scout(const backend::Board& b, const ScoutLimits& lim) {
    const auto t0 = std::chrono::steady_clock::now();
    ScoutResult r;
    const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
    if (tom.terminal_value) return r;

    Scout s(b, lim);
    s.budget = lim.nodes > 0 ? static_cast<uint64_t>(lim.nodes) : UINT64_MAX;
    s.timed = lim.time_us > 0;
    s.deadline = t0 + std::chrono::microseconds(lim.time_us);
    // a loss plays the escape found at d - 2, the longest; at d = 2, any move
    const int plies = lim.wide_plies + lim.sparse_plies;
    uint16_t longest = tom.moves[0].move();
    for (int d = 1; d <= plies && !s.out; ++d) {
        if (d % 2 ? s.attack(0, d) : s.defend(0, d)) {
            r.result = d % 2 ? 1 : -1;
            r.plies = d;
            r.move = d % 2 ? s.mate_move : longest;
            break;
        }
        if (d % 2 == 0) longest = s.refuter;
    }
    r.nodes = s.nodes;
    r.timed_out = s.out && s.nodes < s.budget;
    return r;
}
