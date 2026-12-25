// Mate scout gauntlet over bench/data/gauntlet_{mates,live}.txt, one position
// per line: "<group>|<side>|<plies to mate>|<start fen>|<uci moves>".
//
//   gauntlet <mates> <live> [reps] [live_us]
//
// mates: known mates, searched to exactly their length with no clock. Every
//        one must come back with that length.
// nodes: live positions, 256-node cap: speed of a call the size selfplay makes.
// depth: live positions to a fixed depth: cost of the same finished answer,
//        fair to versions that search fewer nodes.
// live:  live positions and mates at live_us of wall clock (0 = skipped).
// Times are thread CPU cycles, average and best of reps per section, so a busy machine
// adds noise but not waiting time. The TT is cleared before every call.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#define NOMINMAX
#include <windows.h>
#include "backend.hpp"
#include "scout.hpp"
#include "singleton_registry.hpp"

struct Pos {
    std::string group;
    int side, plies;
    backend::Board b;
};

static std::vector<Pos> load(const char* path) {
    std::ifstream f(path);
    std::vector<Pos> out;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string group, side, plies, fen, moves, m;
        std::getline(ss, group, '|');
        std::getline(ss, side, '|');
        std::getline(ss, plies, '|');
        std::getline(ss, fen, '|');
        std::getline(ss, moves);
        backend::Board b(fen);
        std::istringstream ms(moves);
        while (ms >> m)
            if (!b.push_uci(m)) std::printf("BAD MOVE %s\n", m.c_str());
        out.push_back({group, std::atoi(side.c_str()), std::atoi(plies.c_str()), b});
    }
    return out;
}

static uint64_t cycles() {
    ULONG64 c = 0;
    QueryThreadCycleTime(GetCurrentThread(), &c);
    return c;
}

struct Run {
    uint64_t cyc = UINT64_MAX, sum = 0, nodes = 0, answers = 0, tree = 0;
    int found = 0, wrong = 0, depth = 0;
};

static void mix(uint64_t& h, uint64_t v) { h = (h ^ v) * 1099511628211ULL; }

template <typename L>
static Run run(const std::vector<Pos>& ps, int reps, L limits) {
    Run best;
    for (int rep = 0; rep < reps; ++rep) {
        Run r;
        r.cyc = 0;
        for (const Pos& p : ps) {
            const ScoutLimits lim = limits(p);
            mate_tt_clear();
            const uint64_t c0 = cycles();
            const ScoutResult s = mate_scout(p.b, lim);
            r.cyc += cycles() - c0;
            r.nodes += s.nodes;
            r.depth += s.depth_done;
            r.found += s.result != 0;
            r.wrong += s.result != 0 && p.plies && (s.plies != p.plies || s.result != p.side);
            mix(r.answers, static_cast<uint64_t>(s.result * 1000 + s.plies));
            mix(r.tree, (s.nodes << 16) ^ s.move);
        }
        r.sum = best.sum + r.cyc;
        r.cyc = std::min(r.cyc, best.cyc);
        best = r;
    }
    return best;
}

static void show(const char* name, const Run& r, size_t n, int reps) {
    // cycles are at the 3.6 GHz base clock
    const double us = r.cyc / 3600.0;
    std::printf("%-12s %-8s calls=%4zu avg_ms=%8.2f best_ms=%8.2f us/call=%8.2f nodes=%9llu Mnps=%6.2f "
                "found=%4d wrong=%d depth=%.2f answers=%08llx tree=%08llx\n",
                BENCH_VARIANT, name, n, r.sum / 3.6e6 / reps, us / 1000.0, us / n,
                static_cast<unsigned long long>(r.nodes), r.nodes / us, r.found, r.wrong,
                static_cast<double>(r.depth) / n,
                static_cast<unsigned long long>(r.answers >> 32),
                static_cast<unsigned long long>(r.tree >> 32));
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
    const int live_us = argc > 4 ? std::atoi(argv[4]) : 0;
    const std::vector<Pos> mates = load(argv[1]), live = load(argv[2]);
    // a file name as the last argument: write each mate's found length, stop
    if (argc > 5) {
        std::ofstream out(argv[5]);
        for (const Pos& p : mates) {
            ScoutLimits l;
            l.plies = p.plies;
            l.side = p.side;
            mate_tt_clear();
            const ScoutResult s = mate_scout(p.b, l);
            out << s.result * s.plies << "\n";
        }
        return 0;
    }
    auto exact = [](const Pos& p) {
        ScoutLimits l;
        l.plies = p.plies;
        l.side = p.side;
        return l;
    };
    const Run m = run(mates, reps, exact);
    show("mates", m, mates.size(), reps);
    if (m.found != static_cast<int>(mates.size()) || m.wrong) {
        std::printf("%s FAIL: a known mate was missed or came back the wrong length\n",
                    BENCH_VARIANT);
        return 1;
    }
    show("nodes", run(live, reps, [](const Pos& p) {
        ScoutLimits l;
        l.plies = 32;
        l.nodes = 256;
        l.side = p.side;
        return l;
    }), live.size(), reps);
    show("depth", run(live, reps, [](const Pos& p) {
        ScoutLimits l;
        l.plies = p.side > 0 ? 3 : 4;
        l.side = p.side;
        return l;
    }), live.size(), reps);
    if (live_us) {
        auto timed = [&](const Pos& p) {
            ScoutLimits l;
            l.plies = 32;
            l.time_us = live_us;
            l.side = p.side;
            return l;
        };
        show("live", run(live, reps, timed), live.size(), reps);
        show("livemate", run(mates, reps, timed), mates.size(), reps);
    }
    return 0;
}
