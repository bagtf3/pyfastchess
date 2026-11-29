// MCTSTree driver over real game lines with a deterministic fake NN.
//
//   mcts_bench check <positions> <out> [reps] [sims]
//     every config x rep: search each position, advance_root along the game
//     line, write every search's output to <out>, with a hash of every NN
//     leaf's key and history tokens, for a diff between builds
//   mcts_bench perf <positions> [reps] [sims] [tree_reuse] [batch]
//     timings, heap and working set over the same loop
//
// <positions>: "G <fen>" / "M <uci moves>" / "P <plies>" per game line; the
// position at ply i is the fen plus the first i moves.
// Builds against any source tree; BENCH_NEW selects the walk-board API and
// BENCH_STAGE2 the leaf tokens written during the descent.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include "backend.hpp"
#include "mcts.hpp"
#include "singleton_registry.hpp"

static std::atomic<long long> heap_live{0}, heap_peak{0}, heap_allocs{0};

#ifndef BENCH_NO_ALLOC_COUNT
void* operator new(size_t n) {
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    const long long live = heap_live.fetch_add(static_cast<long long>(_msize(p))) +
                           static_cast<long long>(_msize(p));
    heap_allocs.fetch_add(1, std::memory_order_relaxed);
    long long pk = heap_peak.load(std::memory_order_relaxed);
    while (live > pk && !heap_peak.compare_exchange_weak(pk, live)) {}
    return p;
}
void operator delete(void* p) noexcept {
    if (!p) return;
    heap_live.fetch_sub(static_cast<long long>(_msize(p)));
    std::free(p);
}
void operator delete(void* p, size_t) noexcept { operator delete(p); }
void* operator new[](size_t n) { return operator new(n); }
void operator delete[](void* p) noexcept { operator delete(p); }
void operator delete[](void* p, size_t) noexcept { operator delete(p); }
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

static uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// WDL (STM-POV) and logits that depend only on key and salt
static void fake_nn(const std::vector<uint64_t>& keys, uint64_t salt) {
    std::vector<std::tuple<uint64_t, WDL, std::vector<float>>> batch;
    batch.reserve(keys.size());
    for (uint64_t k : keys) {
        uint64_t s = k ^ (salt * 0xD1B54A32D192ED03ULL);
        std::vector<float> pol(1858);
        for (float& x : pol) x = static_cast<float>(splitmix(s) >> 40) * (4.0f / 16777216.0f);
        const float w = 0.05f + 0.55f * static_cast<float>(splitmix(s) >> 40) / 16777216.0f;
        const float l = 0.05f + 0.55f * static_cast<float>(splitmix(s) >> 40) / 16777216.0f;
        const float d = std::max(0.0f, 1.0f - w - l);
        const float t = w + d + l;
        batch.emplace_back(k, WDL{w / t, d / t, l / t}, std::move(pol));
    }
    raw_policy_cache().bulk_insert(std::move(batch));
}

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

struct Timers {
    double collect = 0, encode = 0, resolve = 0, advance = 0, nn = 0;
    long long descents = 0, searches = 0, advances = 0, nodes = 0, leaves = 0;
    long long collect_allocs = 0;
    long long freed = 0, freed_nodes = 0;   // heap released by advance_root
    // tree pools: largest held, peak nodes and entries in one tree, block
    // allocations, resets and compactions summed over trees
    size_t pool_max_bytes = 0, pool_peak_bodies = 0, pool_peak_slots = 0;
    size_t pool_block_allocs = 0, pool_block_frees = 0, pool_resets = 0, pool_compactions = 0;
    long long max_tree_heap = 0, max_nodes = 0;
    size_t max_ws = 0;
};

static int encode_sink = 0;
static long long rows_stored = 0, rows_replayed = 0;   // stage 2 leaf rows
constexpr int HIST_K = 6;
constexpr size_t HIST_W = HIST_K * 64 + HIST_K + 3;

// one search: resolve / collect / encode / fake NN until the tree trips.
// Leaves are encoded into one int16 batch, as the forest's history-token
// gather fills its numpy array; tok_hash, when set, folds in each leaf's key
// and tokens (FNV-1a).
static void fnv(uint64_t& h, const void* p, size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
}

static void run_search(MCTSTree& t, int batch, uint64_t salt, Timers& tm,
                       uint64_t* tok_hash = nullptr) {
    std::vector<uint64_t> keys;
    std::vector<int16_t> enc;
    for (int it = 0; it < 100000; ++it) {
        auto t0 = Clock::now();
        t.resolve_inflight();
        auto t1 = Clock::now();
        tm.resolve += secs(t0, t1);
        if (t.es_tripped()) break;
        const long long a0 = heap_allocs.load();
        const CollectResults res = t.collect_many_leaves(batch, 1024);
        auto t2 = Clock::now();
        tm.collect_allocs += heap_allocs.load() - a0;
        tm.collect += secs(t1, t2);
        tm.descents += res.count_new + res.count_cached + res.count_terminal +
                       res.total_blocked;
        keys.clear();
        const std::vector<MCTSNode*> nodes = t.pop_pending_to_inflight();
        enc.resize(nodes.size() * HIST_W);
        for (size_t i = 0; i < nodes.size(); ++i) {
            MCTSNode* n = nodes[i];
            int16_t* dst = enc.data() + i * HIST_W;
#if defined(BENCH_STAGE2)
            if (const uint8_t* row = t.popped_tokens(i); row && n->zobrist) {
                std::copy(row, row + HIST_W, dst);
                ++rows_stored;
            } else {
                ++rows_replayed;
                t.with_board(n, [&](const backend::Board& b) {
                    if (n->zobrist == 0) n->zobrist = t.node_key(b);
                    const auto tok = backend::board_to_history_tokens(b, HIST_K);
                    std::copy(tok.begin(), tok.end(), dst);
                });
            }
#elif defined(BENCH_NEW)
            t.with_board(n, [&](const backend::Board& b) {
                if (n->zobrist == 0) n->zobrist = t.node_key(b);
                const auto tok = backend::board_to_history_tokens(b, HIST_K);
                std::copy(tok.begin(), tok.end(), dst);
            });
#else
            if (n->zobrist == 0) n->zobrist = t.node_key(n->board);
            const auto tok = backend::board_to_history_tokens(n->board, HIST_K);
            std::copy(tok.begin(), tok.end(), dst);
#endif
            keys.push_back(n->zobrist);
        }
        auto t3 = Clock::now();
        if (!enc.empty()) encode_sink += enc[enc.size() / 2];
        if (tok_hash) {
            for (size_t i = 0; i < nodes.size(); ++i) {
                fnv(*tok_hash, &keys[i], sizeof(uint64_t));
                fnv(*tok_hash, enc.data() + i * HIST_W, HIST_W * sizeof(int16_t));
            }
        }
        tm.encode += secs(t2, t3);
        tm.leaves += static_cast<long long>(keys.size());
        if (!keys.empty()) fake_nn(keys, salt);
        tm.nn += secs(t3, Clock::now());
        const size_t got = res.count_new + res.count_cached + res.count_terminal;
        if (got == 0 && !t.es_tripped() && keys.empty()) break;
    }
    auto t0 = Clock::now();
    t.resolve_inflight();
    tm.resolve += secs(t0, Clock::now());
    ++tm.searches;
}

static long long count_nodes(const MCTSNode* n) {
    long long c = 1;
    for (const auto& ce : n->ordered_children)
        if (ce.body) c += count_nodes(n->kid(ce));
    return c;
}

static const backend::Board& root_board_of(MCTSTree& t) {
#ifdef BENCH_NEW
    return t.root_board();
#else
    return t.root()->board;
#endif
}

static void dump(std::ostream& o, MCTSTree& t) {
    char buf[256];
    const MCTSNode* r = t.root();
    std::snprintf(buf, sizeof buf, "root N=%d nd=%d Q=%.9g W=%.9g pw=%.9g pd=%.9g pl=%.9g "
                  "lo=%d hi=%d ep=%d pm=%u term=%d z=%llu stop=%s\n",
                  r->visit_count(), r->s->n_done(), r->s->Q(), r->s->W(), r->s->p_win(), r->s->p_draw(), r->s->p_loss(),
                  r->s->lo(), r->s->hi(), r->s->end_plies, r->proof_move, r->is_terminal,
                  static_cast<unsigned long long>(r->zobrist), t.es_stop_reason().c_str());
    o << buf;
    const auto best = t.best();
    o << "best " << best.first << "\n";
    for (const auto& cd : t.root_child_details()) {
        if (cd.N == 0 && cd.n_done == 0) continue;
        std::snprintf(buf, sizeof buf, " %s N=%d nd=%d Q=%.9g Qe=%.9g Qema=%.9g w=%.9g d=%.9g "
                      "l=%.9g p=%.9g rp=%.9g Qmm=%.9g lo=%d hi=%d ep=%d bN=%d fN=%d vs=%.9g\n",
                      cd.uci.c_str(), cd.N, cd.n_done, cd.Q, cd.Q_eff, cd.Qema, cd.win, cd.draw,
                      cd.loss, cd.prior, cd.raw_prior, cd.Qmm, cd.lo, cd.hi, cd.end_plies,
                      cd.boosted_N, cd.forced_N, cd.visit_share);
        o << buf;
    }
    o << "pv";
    for (const auto& pv : t.principal_variation(24))
        o << " " << pv.uci << ":" << pv.visits;
    o << "\n";
    const auto ds = t.depth_stats();
    std::snprintf(buf, sizeof buf, "depth %.9g %d nodes %lld\n", ds.first, ds.second,
                  count_nodes(r));
    o << buf;
    if (r->children_have_priors) {
        MCTSNode* rr = t.root();
#ifdef BENCH_NEW
        const auto& ctx = rr->search_context_features(root_board_of(t));
#else
        const auto& ctx = rr->search_context_features();
#endif
        o << "ctx";
        for (float x : ctx) { std::snprintf(buf, sizeof buf, " %.9g", x); o << buf; }
        o << "\nchk";
        for (float x : t.search_check_in_features()) {
            std::snprintf(buf, sizeof buf, " %.9g", x);
            o << buf;
        }
        o << "\n";
    }
}

struct Cfg {
    const char* name;
    bool sticky, reuse, qmm;
    float fight_c = 0.0f;
};

// walks every game line in order: a fresh tree at each gap, else advance_root
// along the moves played. dump_to is null in perf mode.
static void run_games(const std::vector<Game>& games, const std::vector<size_t>& order,
                      const SearchParams& base, int batch, uint64_t salt, Timers& tm,
                      std::ostream* dump_to, const char* tag) {
    for (size_t gi : order) {
        const Game& g = games[gi];
        std::unique_ptr<MCTSTree> tree;
        int tree_ply = -1;
        auto harvest = [&]() {
            if (!tree) return;
            const TreePools::Stats ps = tree->pool_stats();
            tm.pool_max_bytes = std::max(tm.pool_max_bytes, ps.bytes());
            tm.pool_peak_bodies = std::max(tm.pool_peak_bodies, ps.peak_bodies);
            tm.pool_peak_slots = std::max(tm.pool_peak_slots, ps.peak_slots);
            tm.pool_block_allocs += ps.body_block_allocs + ps.slot_block_allocs;
            tm.pool_block_frees += ps.block_frees;
            tm.pool_resets += ps.resets;
            tm.pool_compactions += tree->compactions();
        };
        for (int ply : g.plies) {
            if (ply > static_cast<int>(g.moves.size())) break;
            if (!tree || ply != tree_ply) {
                backend::Board b(g.fen);
                for (int i = 0; i < ply; ++i) b.push_uci(g.moves[i]);
                harvest();
                tree.reset();
                tree = std::make_unique<MCTSTree>(b, base);
                tree_ply = ply;
            }
            tree->reset_early_stop();
            uint64_t tok_hash = 1469598103934665603ull;
            run_search(*tree, batch, salt, tm, dump_to ? &tok_hash : nullptr);
            if (dump_to) {
                *dump_to << "S " << tag << " g" << gi << " p" << ply << " "
                         << root_board_of(*tree).fen() << "\n"
                         << "T " << tok_hash << "\n";
                dump(*dump_to, *tree);
            } else {
                const long long h = heap_live.load();
                const long long nn = count_nodes(tree->root());
                tm.nodes += nn;
                tm.max_nodes = std::max(tm.max_nodes, nn);
                tm.max_tree_heap = std::max(tm.max_tree_heap, h);
                PROCESS_MEMORY_COUNTERS pmc{};
                GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
                tm.max_ws = std::max(tm.max_ws, static_cast<size_t>(pmc.WorkingSetSize));
            }
            if (ply >= static_cast<int>(g.moves.size())) break;
            const long long nn = dump_to ? 0 : count_nodes(tree->root());
            const long long h0 = heap_live.load();
            auto t0 = Clock::now();
            const bool ok = tree->advance_root(g.moves[ply]);
            tm.advance += secs(t0, Clock::now());
            tm.freed += h0 - heap_live.load();
            tm.freed_nodes += nn;
            ++tm.advances;
            if (!ok) {
                std::fprintf(stderr, "advance_root failed g%zu p%d\n", gi, ply);
                std::exit(3);
            }
            tree_ply = ply + 1;
        }
        harvest();
    }
}

static std::vector<size_t> shuffled(size_t n, uint64_t seed) {
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    return order;
}

static void clear_caches() {
    priors_cache_clear();
    raw_policy_cache_clear();
#ifdef BENCH_MATE_TT
    mate_tt_clear();
#endif
}

static int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: mcts_bench check|perf <positions> ...\n");
        return 2;
    }
    const std::string mode = argv[1];
    const auto games = load_games(argv[2]);
    size_t npos = 0;
    for (const auto& g : games) npos += g.plies.size();

    if (mode == "check") {
        std::ofstream out(argv[3], std::ios::binary);
        const int reps = argc > 4 ? std::atoi(argv[4]) : 3;
        const int sims = argc > 5 ? std::atoi(argv[5]) : 600;
        const Cfg cfgs[] = {{"plain", false, false, false}, {"sticky", true, false, true},
                            {"reuse", false, true, false}, {"sticky_reuse", true, true, true},
                            {"contempt", true, false, true, 0.3f}};
        Timers tm;
        for (int rep = 0; rep < reps; ++rep) {
            for (const Cfg& c : cfgs) {
                SearchParams p;
                p.sims_max = sims;
                p.dirichlet_eps = 0.0f;
                p.sharp_boost = 0.05f;
                p.sticky_bounds = c.sticky;
                p.tree_reuse = c.reuse;
                p.qmm_force = c.qmm;
                p.contempt_fight_c = c.fight_c;
                clear_caches();
                char tag[64];
                std::snprintf(tag, sizeof tag, "r%d_%s", rep, c.name);
                run_games(games, shuffled(games.size(), 1000 + rep), p, 16, rep, tm, &out, tag);
                std::fprintf(stderr, "%s done\n", tag);
            }
        }
        std::printf("check ok: %zu positions x %d reps x 5 configs, %lld searches\n",
                    npos, reps, tm.searches);
        std::printf("leaf rows: %lld stored, %lld replayed\n", rows_stored, rows_replayed);
        return 0;
    }

    if (mode == "perf") {
        const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
        const int sims = argc > 4 ? std::atoi(argv[4]) : 800;
        const bool reuse = argc > 5 ? std::atoi(argv[5]) != 0 : false;
        const int batch = argc > 6 ? std::atoi(argv[6]) : 16;
        SearchParams p;
        p.sims_max = sims;
        p.dirichlet_eps = 0.0f;
        p.sharp_boost = 0.05f;
        p.tree_reuse = reuse;
        std::printf("sizeof(MCTSNode)=%zu sizeof(Board)=%zu positions=%zu sims=%d reuse=%d "
                    "batch=%d\n", sizeof(MCTSNode), sizeof(backend::Board), npos, sims,
                    reuse ? 1 : 0, batch);
        std::printf("rep wall_s descents_per_s collect_us_per_descent encode_us_per_leaf "
                    "resolve_s advance_ms_per adv_total_s collect_allocs_per_descent "
                    "mean_nodes max_nodes freed_bytes_per_node max_live_heap_MB peak_heap_MB max_ws_MB "
                    "peak_ws_MB leaves leaves_per_s descents_wall_per_s "
                    "collect_plus_encode_us_per_descent\n");
        for (int rep = 0; rep < reps; ++rep) {
            clear_caches();
            heap_peak.store(heap_live.load());
            Timers tm;
            auto t0 = Clock::now();
            run_games(games, shuffled(games.size(), 1000 + rep), p, batch, rep, tm, nullptr, "");
            const double wall = secs(t0, Clock::now()) - tm.nn;
            PROCESS_MEMORY_COUNTERS pmc{};
            GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
            std::printf("%d %.3f %.0f %.3f %.3f %.3f %.4f %.3f %.2f %.0f %lld %.1f %.1f %.1f %.1f %.1f %lld %.0f %.0f %.3f\n",
                        rep, wall, tm.descents / tm.collect,
                        1e6 * tm.collect / tm.descents, 1e6 * tm.encode / tm.leaves,
                        tm.resolve, 1e3 * tm.advance / tm.advances, tm.advance,
                        double(tm.collect_allocs) / tm.descents,
                        double(tm.nodes) / tm.searches, tm.max_nodes,
                        double(tm.freed) / std::max(1LL, tm.freed_nodes),
                        tm.max_tree_heap / 1048576.0, heap_peak.load() / 1048576.0,
                        tm.max_ws / 1048576.0, pmc.PeakWorkingSetSize / 1048576.0,
                        tm.leaves, tm.leaves / wall, tm.descents / wall,
                        1e6 * (tm.collect + tm.encode) / tm.descents);
            std::printf("pool max_tree_MB=%.2f peak_bodies=%zu peak_slots=%zu "
                        "block_allocs=%zu block_frees=%zu block_allocs_per_move=%.4f "
                        "resets=%zu compactions=%zu\n",
                        tm.pool_max_bytes / 1048576.0, tm.pool_peak_bodies, tm.pool_peak_slots,
                        tm.pool_block_allocs, tm.pool_block_frees,
                        double(tm.pool_block_allocs) / std::max(1LL, tm.searches),
                        tm.pool_resets, tm.pool_compactions);
            std::fflush(stdout);
        }
        std::fprintf(stderr, "sink %d\n", encode_sink);
        return 0;
    }
    return 2;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 4;
    }
}
