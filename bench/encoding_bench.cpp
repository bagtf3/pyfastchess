// Leaf encoder bench over real game lines, C++ only.
//
//   encoding_bench iso <positions> [reps]
//     each encoder alone on every position (board built with its full history)
//   encoding_bench tree <positions> [reps] [sims] [max_positions]
//     every k-th position (about max_positions in all) searched as mcts_bench
//     does (fake NN, advance_root across consecutive plies), once per
//     leaf encoding; collect includes the rows the descent writes, gather
//     builds the batch the forest would hand to Python
//
// <positions>: "G <fen>" / "M <uci moves>" / "P <plies>" per game line.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include "backend.hpp"
#include "mcts.hpp"
#include "singleton_registry.hpp"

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

static uint64_t sink = 0;
constexpr size_t LC0_WIDTH = 112 * 64;

enum Kind { K_XC0H, K_LC0, K_XC0HA, K_XC0BPA, K_NONE, K_XC0BPA_RING };
static const char* KIND_NAMES[] = {"xc0h", "lc0", "xc0h_atk", "xc0bpa", "none", "xc0bpa_ring"};
static bool is_ring(Kind k) { return k == K_XC0H || k == K_XC0BPA_RING; }
// treecheck: each ring row against the unmake encoder on the same leaf
static bool g_check = false;
static long long g_checked = 0, g_mismatch = 0;

static size_t row_bytes(Kind k) {
    switch (k) {
        case K_XC0H:  return backend::HISTORY_WIDTH * sizeof(int16_t);
        case K_LC0:   return LC0_WIDTH;
        case K_XC0HA: return backend::XC0HA_WIDTH;
        case K_XC0BPA:   return backend::XC0BPA_WIDTH;
        case K_XC0BPA_RING:  return backend::XC0BPA_WIDTH;
        default:      return 0;
    }
}

static int tree_encoding(Kind k) {
    switch (k) {
        case K_XC0H:  return backend::ENC_XC0H;
        case K_XC0HA: return backend::ENC_XC0HA;
        case K_XC0BPA:   return backend::ENC_XC0BPA;
        case K_XC0BPA_RING:  return backend::ENC_XC0BPA_RING;
        default:      return backend::ENC_NONE;
    }
}

static std::vector<backend::Board> build_positions(const std::vector<Game>& games) {
    std::vector<backend::Board> out;
    for (const Game& g : games) {
        backend::Board b(g.fen);
        size_t next = 0;
        for (int ply : g.plies) {
            if (ply > static_cast<int>(g.moves.size())) break;
            while (static_cast<int>(next) < ply) b.push_uci(g.moves[next++]);
            out.push_back(b);
        }
    }
    return out;
}

static int run_iso(const std::vector<Game>& games, int reps) {
    std::vector<backend::Board> pos = build_positions(games);
    std::printf("positions=%zu\n", pos.size());
    std::vector<uint8_t> buf(std::max(backend::XC0BPA_WIDTH, backend::XC0HA_WIDTH));
    const char* names[] = {"xc0h", "lc0", "xc0h_atk", "xc0bpa", "attacks_only",
                           "xc0h_unmake", "xc0bpa_ring"};
    const size_t bytes[] = {backend::HISTORY_WIDTH, LC0_WIDTH, backend::XC0HA_WIDTH,
                            backend::XC0BPA_WIDTH, backend::ATTACK_WIDTH,
                            backend::HISTORY_WIDTH, backend::XC0BPA_WIDTH};
    {
        std::vector<uint8_t> a(backend::XC0BPA_WIDTH), r(backend::XC0BPA_WIDTH);
        long long bad0 = 0, bad1 = 0;
        for (backend::Board& b : pos) {
            backend::history_tokens_unmake(b, a.data());
            backend::history_tokens_inplace(b, r.data());
            bad0 += std::memcmp(a.data(), r.data(), backend::HISTORY_WIDTH) != 0;
            backend::xc0bpa_inplace(b, a.data());
            backend::xc0bpa_ring(b, r.data());
            bad1 += std::memcmp(a.data(), r.data(), backend::XC0BPA_WIDTH) != 0;
        }
        std::printf("identity: xc0h mismatches=%lld xc0bpa_ring mismatches=%lld of %zu\n",
                    bad0, bad1, pos.size());
    }
    std::printf("rep encoder ns_per_pos bytes_per_pos\n");
    for (int rep = 0; rep < reps; ++rep) {
        for (int e = 0; e < 7; ++e) {
            auto t0 = Clock::now();
            for (backend::Board& b : pos) {
                switch (e) {
                    case 0: backend::history_tokens_inplace(b, buf.data()); break;
                    case 1: { auto v = backend::board_to_lc0_features(b);
                              sink += v[v.size() / 2]; break; }
                    case 2: backend::xc0h_attacks_inplace(b, buf.data()); break;
                    case 3: backend::xc0bpa_inplace(b, buf.data()); break;
                    case 4: backend::attack_counts(b.raw_board(), buf.data()); break;
                    case 5: backend::history_tokens_unmake(b, buf.data()); break;
                    case 6: backend::xc0bpa_ring(b, buf.data()); break;
                }
                sink += buf[sink % buf.size()];
            }
            const double dt = secs(t0, Clock::now());
            std::printf("%d %s %.1f %zu\n", rep, names[e], 1e9 * dt / pos.size(), bytes[e]);
        }
        std::fflush(stdout);
    }
    return 0;
}

struct Timers {
    double collect = 0, gather = 0, resolve = 0, nn = 0, advance = 0;
    long long descents = 0, leaves = 0, stored = 0, replayed = 0;
};

// mbs_schedule {0: 2, 100: 4, 800: 8, 2400: 16} by root visits
static int mbs_for(MCTSTree& t) {
    const int n = t.root()->visit_count();
    return n >= 2400 ? 16 : n >= 800 ? 8 : n >= 100 ? 4 : 2;
}

// one search, the forest's loop: resolve, collect, pop + gather, fake NN
static void run_search(MCTSTree& t, Kind kind, uint64_t salt, Timers& tm,
                       std::vector<uint8_t>& batch) {
    std::vector<uint64_t> keys;
    const size_t rb = row_bytes(kind);
    const size_t w = t.leaf_row_width();
    for (int it = 0; it < 1000000; ++it) {
        auto t0 = Clock::now();
        t.resolve_inflight();
        auto t1 = Clock::now();
        tm.resolve += secs(t0, t1);
        if (t.es_tripped()) break;
        const CollectResults res = t.collect_many_leaves(mbs_for(t), 1000);
        auto t2 = Clock::now();
        tm.collect += secs(t1, t2);
        tm.descents += res.count_new + res.count_cached + res.count_terminal +
                       res.total_blocked;

        keys.clear();
        const std::vector<MCTSNode*> nodes = t.pop_pending_to_inflight();
        batch.resize(nodes.size() * rb);
        for (size_t i = 0; i < nodes.size(); ++i) {
            MCTSNode* n = nodes[i];
            uint8_t* dst = batch.data() + i * rb;
            if (kind == K_XC0H) {
                auto* d16 = reinterpret_cast<int16_t*>(dst);
                if (const uint8_t* row = t.popped_tokens(i); row && n->zobrist) {
                    std::copy(row, row + backend::HISTORY_WIDTH, d16);
                    ++tm.stored;
                } else {
                    ++tm.replayed;
                    t.with_board(n, [&](const backend::Board& b) {
                        if (n->zobrist == 0) n->zobrist = t.node_key(b);
                        const auto tok = backend::board_to_history_tokens(b, backend::HISTORY_K);
                        std::copy(tok.begin(), tok.end(), d16);
                    });
                }
            } else if (kind == K_XC0HA || kind == K_XC0BPA || kind == K_XC0BPA_RING) {
                if (const uint8_t* row = t.popped_row(i); row && n->zobrist) {
                    std::memcpy(dst, row, w);
                    ++tm.stored;
                } else {
                    ++tm.replayed;
                    t.with_board(n, [&](const backend::Board& b) {
                        if (n->zobrist == 0) n->zobrist = t.node_key(b);
                        backend::Board tmp = b;
                        backend::encode_leaf_row(t.leaf_encoding(), tmp, dst);
                    });
                }
            } else {
                t.with_board(n, [&](const backend::Board& b) {
                    if (n->zobrist == 0) n->zobrist = t.node_key(b);
                    if (kind == K_LC0) {
                        const auto f = backend::board_to_lc0_features(b);
                        std::memcpy(dst, f.data(), LC0_WIDTH);
                    }
                });
                ++tm.replayed;
            }
            keys.push_back(n->zobrist);
        }
        if (g_check && is_ring(kind)) {
            const std::vector<MCTSNode*>& ns = nodes;
            for (size_t i = 0; i < ns.size(); ++i) {
                const uint8_t* row = t.popped_row(i);
                if (!row) continue;
                std::vector<uint8_t> ref(w);
                t.with_board(ns[i], [&](const backend::Board& b) {
                    backend::Board tmp = b;
                    if (kind == K_XC0H) backend::history_tokens_unmake(tmp, ref.data());
                    else backend::xc0bpa_inplace(tmp, ref.data());
                });
                ++g_checked;
                g_mismatch += std::memcmp(ref.data(), row, w) != 0;
            }
        }
        auto t3 = Clock::now();
        if (!batch.empty()) sink += batch[batch.size() / 2];
        tm.gather += secs(t2, t3);
        tm.leaves += static_cast<long long>(keys.size());
        if (!keys.empty()) fake_nn(keys, salt);
        tm.nn += secs(t3, Clock::now());
        const size_t got = res.count_new + res.count_cached + res.count_terminal;
        if (got == 0 && !t.es_tripped() && keys.empty()) break;
    }
    auto t0 = Clock::now();
    t.resolve_inflight();
    tm.resolve += secs(t0, Clock::now());
}

static void run_games(const std::vector<Game>& games, const SearchParams& p, Kind kind,
                      uint64_t salt, Timers& tm) {
    std::vector<uint8_t> batch;
    for (const Game& g : games) {
        std::unique_ptr<MCTSTree> tree;
        int tree_ply = -1;
        for (int ply : g.plies) {
            if (ply > static_cast<int>(g.moves.size())) break;
            if (!tree || ply != tree_ply) {
                backend::Board b(g.fen);
                for (int i = 0; i < ply; ++i) b.push_uci(g.moves[i]);
                tree = std::make_unique<MCTSTree>(b, p);
                tree->set_leaf_encoding(tree_encoding(kind));
                tree_ply = ply;
            }
            tree->reset_early_stop();
            run_search(*tree, kind, salt, tm, batch);
            if (ply >= static_cast<int>(g.moves.size())) break;
            auto t0 = Clock::now();
            if (!tree->advance_root(g.moves[ply])) {
                std::fprintf(stderr, "advance_root failed at ply %d\n", ply);
                std::exit(3);
            }
            tm.advance += secs(t0, Clock::now());
            tree_ply = ply + 1;
        }
    }
}

static void clear_caches() {
    priors_cache_clear();
    raw_policy_cache_clear();
    mate_tt_clear();
}

// every k-th ply across all lines, so about max_pos positions remain
static std::vector<Game> thin(const std::vector<Game>& games, size_t max_pos) {
    size_t n = 0;
    for (const Game& g : games) n += g.plies.size();
    const size_t k = std::max<size_t>(1, (n + max_pos - 1) / max_pos);
    std::vector<Game> out;
    size_t i = 0;
    for (const Game& g : games) {
        Game t{g.fen, g.moves, {}};
        for (int p : g.plies)
            if (i++ % k == 0) t.plies.push_back(p);
        if (!t.plies.empty()) out.push_back(std::move(t));
    }
    return out;
}

static int run_tree(const std::vector<Game>& all, int reps, int sims, size_t max_pos) {
    const std::vector<Game> games = thin(all, max_pos);
    size_t npos = 0;
    for (const Game& g : games) npos += g.plies.size();
    SearchParams p;
    p.sims_max = sims;
    p.dirichlet_eps = 0.0f;
    p.sharp_boost = 0.05f;
    p.tree_reuse = false;
    std::printf("sims=%d positions=%zu\n", sims, npos);
    std::printf("rep encoding wall_s collect_us_per_descent gather_us_per_leaf "
                "collect_plus_gather_us_per_leaf leaves descents rows_stored rows_replayed "
                "bytes_per_leaf batch_MB_total\n");
    const Kind order[] = {K_NONE, K_XC0H, K_LC0, K_XC0HA, K_XC0BPA, K_XC0BPA_RING};
    const Kind check_order[] = {K_XC0H, K_XC0BPA_RING};
    const int nk = g_check ? 2 : 6;
    for (int rep = 0; rep < reps; ++rep) {
        for (int r = 0; r < nk; ++r) {
            const Kind kind = g_check ? check_order[r] : order[(r + rep) % nk];
            clear_caches();
            Timers tm;
            auto t0 = Clock::now();
            run_games(games, p, kind, rep, tm);
            const double wall = secs(t0, Clock::now()) - tm.nn;
            std::printf("%d %s %.3f %.3f %.3f %.3f %lld %lld %lld %lld %zu %.1f\n",
                        rep, KIND_NAMES[kind], wall, 1e6 * tm.collect / tm.descents,
                        1e6 * tm.gather / tm.leaves,
                        1e6 * (tm.collect + tm.gather) / tm.leaves, tm.leaves, tm.descents,
                        tm.stored, tm.replayed, row_bytes(kind),
                        double(row_bytes(kind)) * tm.leaves / 1048576.0);
            std::fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "usage: encoding_bench iso|tree <positions> ...\n");
            return 2;
        }
        const std::string mode = argv[1];
        const auto games = load_games(argv[2]);
        const int reps = argc > 3 ? std::atoi(argv[3]) : 3;
        int rc = 2;
        if (mode == "iso") rc = run_iso(games, reps);
        if (mode == "treecheck") {
            g_check = true;
            rc = run_tree(games, 1, argc > 4 ? std::atoi(argv[4]) : 800,
                          argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 1000);
            std::printf("treecheck: %lld ring rows checked, %lld mismatches\n",
                        g_checked, g_mismatch);
        }
        if (mode == "tree")
            rc = run_tree(games, reps, argc > 4 ? std::atoi(argv[4]) : 800,
                          argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 1000);
        std::fprintf(stderr, "sink %llu\n", static_cast<unsigned long long>(sink));
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 4;
    }
}
