// Mate scout bench over real game lines (bench/data/*_positions.txt: "G <fen>",
// "M <uci moves>", "P <plies>" per game; the position at ply i is the fen plus
// the first i moves, so history, repetitions and the halfmove clock are real).
//
//   scout_bench verify <positions> [walk] [seed]
//       fast_checks.hpp against the slow path: gives_check on every legal
//       move and is_checkmated after every checking move, at each game
//       position and along a random walk of `walk` plies from it, plus a few
//       fifty-move-rule mates
//   scout_bench check <positions> <out> <nodes> <tt> [stride]
//       node-capped scout, no clock: one line per call to <out>, for a diff
//       between builds
//   scout_bench perf <positions> <time_us> <nodes> <tt> <flush> [stride]
//         [finish]
//       timed scout calls, one summary line; finish = 1 sets finish_depth.
//       finished: calls whose limit was hit and whose depth ran to its end;
//       finish_proofs: proofs among them (each found during the finish-out)
//
// tt: cold = MateTT cleared before every call; game = cleared at each new
// game and kept across its positions (in game order).
// flush: 1 = a 32 MB write sweep before every call, outside the timed
// region, so the call starts with cold CPU caches.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#define NOMINMAX
#include <windows.h>
#include "backend.hpp"
#include "fast_checks.hpp"
#include "scout.hpp"
#include "singleton_registry.hpp"

// leaf/check name the toggles of a working-tree build; trust variant for base
#ifdef SCOUT_REF_LEAF
static const char* kLeaf = "ref";
#else
static const char* kLeaf = "fast";
#endif
#ifdef SCOUT_REF_CHECK
static const char* kCheck = "ref";
#else
static const char* kCheck = "fast";
#endif

struct Game {
    std::string fen;
    std::vector<std::string> moves;
    std::vector<int> plies;
};

static std::vector<Game> load_games(const char* path) {
    std::ifstream f(path);
    std::vector<Game> games;
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() < 2) continue;
        std::istringstream ss(line.substr(2));
        if (line[0] == 'G') {
            games.emplace_back();
            games.back().fen = line.substr(2);
        } else if (line[0] == 'M') {
            std::string m;
            while (ss >> m) games.back().moves.push_back(m);
        } else if (line[0] == 'P') {
            int p;
            while (ss >> p) games.back().plies.push_back(p);
        }
    }
    return games;
}

// Calls fn(game_index, ply, board) on every stride-th position, in game order.
template <typename F>
static void for_positions(const std::vector<Game>& games, int stride, F fn) {
    long long k = 0;
    for (size_t g = 0; g < games.size(); ++g) {
        backend::Board b(games[g].fen);
        int at = 0;
        for (int ply : games[g].plies) {
            while (at < ply) b.push_uci(games[g].moves[at++]);
            if (k++ % stride == 0) fn(static_cast<int>(g), ply, b);
        }
    }
}

static uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool slow_mated(const backend::Board& b) {
    const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
    return tom.terminal_value && *tom.terminal_value != 0.0f;
}

struct Verify {
    long long nodes = 0, moves = 0, checks = 0, leaves = 0, mates = 0;
    long long fifty_leaves = 0, bad_check = 0, bad_mate = 0;

    void leaf(const backend::Board& b) {
        ++leaves;
        if (b.raw_board().isHalfMoveDraw()) ++fifty_leaves;
        const bool s = slow_mated(b);
        mates += s;
        if (s != is_checkmated(b.raw_board())) {
            ++bad_mate;
            std::printf("MATE MISMATCH %s\n", b.fen().c_str());
        }
    }

    // every move's check test, and the mate test after each checking move
    void position(backend::Board& b) {
        ++nodes;
        leaf(b);
        const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
        if (tom.terminal_value) return;
        const chess::Board& rb = b.raw_board();
        const CheckInfo ci(rb);
        for (const chess::Move m : tom.moves) {
            ++moves;
            const bool slow = rb.givesCheck(m) != chess::CheckType::NO_CHECK;
            if (slow != ci.gives_check(rb, m)) {
                ++bad_check;
                std::printf("CHECK MISMATCH %s %s\n", b.fen().c_str(),
                            chess::uci::moveToUci(m).c_str());
            }
            if (!slow) continue;
            ++checks;
            b.push_packed(m.move());
            leaf(b);
            b.unmake();
        }
    }
};

static int run_verify(const std::vector<Game>& games, int walk, uint64_t seed) {
    Verify v;
    for_positions(games, 1, [&](int, int, const backend::Board& pos) {
        backend::Board b = pos;
        for (int i = 0; i <= walk; ++i) {
            v.position(b);
            const backend::TerminalOrMoves tom = b.terminal_or_legal_moves();
            if (tom.terminal_value) break;
            const int n = static_cast<int>(tom.moves.size());
            b.push_packed(tom.moves[static_cast<int>(splitmix(seed) % n)].move());
        }
    });
    // fifty-move rule reached by the mating move (mate) and by a check that
    // the king escapes (draw); then the same lines one ply earlier on the clock
    const char* fifty[][2] = {
        {"6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 80", "a1a8"},
        {"6k1/5p1p/8/8/8/8/8/R5K1 w - - 99 80", "a1a8"},
        {"6k1/5ppp/8/8/8/8/8/R5K1 w - - 98 80", "a1a8"},
        {"6k1/5p1p/8/8/8/8/8/R5K1 w - - 98 80", "a1a8"},
    };
    for (auto& f : fifty) {
        backend::Board b(f[0]);
        b.push_uci(f[1]);
        v.leaf(b);
    }
    std::printf("verify walk=%d positions=%lld moves=%lld checks=%lld leaves=%lld "
                "mates=%lld fifty_leaves=%lld check_mismatch=%lld "
                "mate_mismatch=%lld\n",
                walk, v.nodes, v.moves, v.checks, v.leaves, v.mates,
                v.fifty_leaves, v.bad_check, v.bad_mate);
    return (v.bad_check || v.bad_mate) ? 1 : 0;
}

static bool tt_cold(const char* tt) {
    if (!std::strcmp(tt, "cold")) return true;
    if (!std::strcmp(tt, "game")) return false;
    std::fprintf(stderr, "tt must be cold or game\n");
    std::exit(2);
}

static int run_check(const std::vector<Game>& games, const char* out, int nodes,
                     const char* tt, int stride) {
    const bool cold = tt_cold(tt);
    ScoutLimits lim;
    lim.nodes = nodes;
    lim.plies = 32;
    std::FILE* f = std::fopen(out, "w");
    int last_game = -1;
    long long calls = 0, proofs = 0, total_nodes = 0;
    uint64_t h = 1469598103934665603ULL;
    for_positions(games, stride, [&](int g, int ply, const backend::Board& b) {
        if (cold || g != last_game) mate_tt_clear();
        last_game = g;
        const ScoutResult r = mate_scout(b, lim);
        char line[160];
        std::snprintf(line, sizeof line, "%d %d %d %d %u %llu %d\n", g, ply,
                      r.result, r.plies, r.move,
                      static_cast<unsigned long long>(r.nodes), r.depth_done);
        std::fputs(line, f);
        for (const char* c = line; *c; ++c) h = (h ^ static_cast<uint8_t>(*c)) * 1099511628211ULL;
        ++calls;
        proofs += r.result != 0;
        total_nodes += static_cast<long long>(r.nodes);
    });
    std::fclose(f);
    std::printf("check variant=%s leaf=%s check=%s nodes=%d tt=%s calls=%lld proofs=%lld "
                "total_nodes=%lld hash=%016llx\n",
                BENCH_VARIANT, kLeaf, kCheck, nodes, tt, calls, proofs, total_nodes,
                static_cast<unsigned long long>(h));
    return 0;
}

static int run_perf(const std::vector<Game>& games, int time_us, int nodes,
                    const char* tt, bool flush, int stride, bool finish) {
    const bool cold = tt_cold(tt);
    ScoutLimits lim;
    lim.nodes = nodes;
    lim.plies = 32;
    lim.time_us = time_us;
#ifdef BENCH_HAS_FINISH
    lim.finish_depth = finish;
#else
    if (finish) {
        std::fprintf(stderr, "this build has no finish_depth\n");
        std::exit(2);
    }
#endif
    long long finished = 0, finish_nodes = 0, finish_proofs = 0;
    double finished_us = 0.0, finished_max_us = 0.0;
    std::vector<uint64_t> sweep(flush ? (32u << 20) / 8 : 0);
    std::vector<double> us;
    int last_game = -1;
    long long wins = 0, losses = 0, total_nodes = 0, depth = 0, mate_plies = 0;
    long long timeouts = 0;
    for_positions(games, stride, [&](int g, int, const backend::Board& b) {
        if (cold || g != last_game) mate_tt_clear();
        last_game = g;
        for (size_t i = 0; i < sweep.size(); ++i) sweep[i] += i;
        const auto t0 = std::chrono::steady_clock::now();
        const ScoutResult r = mate_scout(b, lim);
        const auto t1 = std::chrono::steady_clock::now();
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        wins += r.result > 0;
        losses += r.result < 0;
        total_nodes += static_cast<long long>(r.nodes);
        depth += r.depth_done;
        if (r.result) mate_plies += r.plies;
        timeouts += r.timed_out;
#ifdef BENCH_HAS_FINISH
        if (r.finished) {
            ++finished;
            finish_nodes += static_cast<long long>(r.finish_nodes);
            finish_proofs += r.result != 0;
            finished_us += us.back();
            finished_max_us = std::max(finished_max_us, us.back());
        }
#endif
    });
    double total = 0.0;
    for (double x : us) total += x;
    std::vector<double> s = us;
    std::sort(s.begin(), s.end());
    auto pct = [&](double q) { return s[static_cast<size_t>(q * (s.size() - 1))]; };
    const double n = static_cast<double>(us.size());
    std::printf("perf variant=%s leaf=%s check=%s clock_every=%llu time_us=%d nodes=%d tt=%s "
                "flush=%d calls=%zu wins=%lld losses=%lld proofs=%lld "
                "mate_plies=%lld total_nodes=%lld total_us=%.0f nodes_per_us=%.4f "
                "mean_us=%.3f p50_us=%.2f p99_us=%.2f max_us=%.1f "
                "mean_depth=%.4f timeouts=%lld finish=%d finished=%lld "
                "finish_nodes=%lld finish_proofs=%lld finished_mean_us=%.2f "
                "finished_max_us=%.1f sweep=%llu\n",
                BENCH_VARIANT, kLeaf, kCheck,
                static_cast<unsigned long long>(kClockEvery),
                time_us, nodes, tt, flush ? 1 : 0, us.size(), wins, losses,
                wins + losses, mate_plies, total_nodes, total,
                total_nodes / total, total / n, pct(0.5), pct(0.99), s.back(),
                depth / n, timeouts, finish ? 1 : 0, finished, finish_nodes,
                finish_proofs, finished ? finished_us / finished : 0.0,
                finished_max_us, static_cast<unsigned long long>(sweep.empty() ? 0 : sweep[1]));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: see the header of scout_bench.cpp\n");
        return 2;
    }
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadAffinityMask(GetCurrentThread(), 1ull << 2);
    const std::string mode = argv[1];
    const std::vector<Game> games = load_games(argv[2]);
    if (mode == "verify")
        return run_verify(games, argc > 3 ? std::atoi(argv[3]) : 8,
                          argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 7);
    if (mode == "check" && argc >= 6)
        return run_check(games, argv[3], std::atoi(argv[4]), argv[5],
                         argc > 6 ? std::atoi(argv[6]) : 1);
    if (mode == "perf" && argc >= 7)
        return run_perf(games, std::atoi(argv[3]), std::atoi(argv[4]), argv[5],
                        std::atoi(argv[6]) != 0, argc > 7 ? std::atoi(argv[7]) : 1,
                        argc > 8 && std::atoi(argv[8]) != 0);
    std::fprintf(stderr, "bad arguments\n");
    return 2;
}
