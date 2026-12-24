#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>
#include <memory>
#include <string>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <tuple>
#include <optional>
#include <cmath>
#include <memory>
#include <atomic>
#include <cstdint>
#include <limits>
#include <thread>
#include <chrono>
#include "backend.hpp"
#include "controller.hpp"
#include "singleton_registry.hpp"
#include "scout.hpp"

// forward decl so CollectCounts can hold a MCTSNode*
struct MCTSNode;

// Telemetry/return types used by collect_one_leaf_tagged / collect_many_leaves
enum class CollectTag { NEW_LEAF = 0, CACHED = 1, TERMINAL = 2, BLOCKED = 3 };

struct CollectCounts {
    CollectTag tag = CollectTag::NEW_LEAF;
    MCTSNode* leaf = nullptr;       // the leaf node reached
    uint32_t count_must_visit = 0;  // times a node was forced to be selected
    uint32_t count_blocked = 0;     // 1 if this descent was blocked (no priors at selection point)
    uint32_t count_skipped = 0;     // number of children skipped due to early trimming
    uint32_t count_pruned = 0;      // number of children pruned due to visit counts
    uint32_t count_puct = 0;        // times PUCT branch was evaluated during this descent
    uint32_t count_penalty = 0;     // times performance (soft skip) penalty was applied
    uint32_t depth = 0;             // plies from root to the leaf (0 for a blocked descent)
    uint32_t count_sharp = 0;       // selections the sharp boost changed
};

struct CollectResults {
    size_t count_new = 0;
    size_t count_terminal = 0;  // includes count_proven
    size_t count_proven = 0;    // proven nodes used as exact leaves; the game is not over there
    size_t count_cached = 0;

    uint64_t total_must_visit = 0;
    uint64_t total_blocked = 0;

    uint64_t total_skipped = 0;
    uint64_t total_pruned = 0;

    uint64_t total_puct = 0;
    uint64_t total_penalty = 0;

    uint64_t total_depth = 0;   // summed leaf depth over non-blocked descents
    uint64_t total_sharp = 0;
    uint64_t total_scout = 0;         // mate scout calls
    uint64_t total_scout_found = 0;   // of those, proofs (wins + losses)
    uint64_t total_scout_us = 0;      // their summed run time
    uint64_t total_scout_nodes = 0;   // summed nodes searched
    uint64_t total_scout_depth = 0;   // summed completed search depth (plies)
    uint64_t total_scout_hit_ply = 0; // summed mate plies on proofs
    int max_scout_hit_ply = 0;        // deepest mate proof in this batch
};

// Every search parameter, as (type, name, default). Expanded into the
// SearchParams struct here and into get_params / set_params in the bindings,
// so a field is added in this one place.
//
// sharp: while a node's visit count is inside [sharp_lo, sharp_hi], each
//   capture/check child gets an additive prior bonus of
//   sharp_boost * sharp * (1 - N/sharp_M) for N < sharp_M, where sharp is
//   capture + check (0..2).
// qmm: qmm_force sends the next visit at a node to its new Qmm leader whenever
//   the leading move changes (a mate must-visit always takes priority).
//   qmm_gate is the completed backups a non-terminal child needs to join its
//   parent's Qmm (0 and 1 both mean 1).
//   qmm_min_visits is the completed backups a node needs to track its own Qmm.
// spans: EMA span N gives alpha = 2 / (N + 1).
// vscale: scales network values at PUCT selection only (stored stats stay
//   raw; terminals keep full strength). With vscale_gate_q > 0 it applies
//   only while the root's raw |Q| is above vscale_gate_q, else selection
//   runs at 1; 0 applies it always.
// ctrl: the search controller (controller.hpp), at every CTRL_CHECK_EVERY
//   root visits; needs a two-head model. Without it a search stops only at
//   sims_max ("full"). sims_max is
//   rounded up to a check-in and held at ctrl_min_stop or more, and no search
//   stops below ctrl_min_stop. Rules, at each check-in:
//   - ctrl: stability >= ctrl_s_thresh and quality >= ctrl_q_thresh on
//     ctrl_agree_consec straight check-ins with the same leader stops.
//   - lock: visit dominance by root pruning's own rule (prune_slack): the
//     runner-up is further behind than pruning lets it catch up, always true
//     at sims_max unless the two are tied. A lock is rejected when D <
//     ctrl_ext_d_max and quality < ctrl_ext_q0 - max(0, |Q| -
//     ctrl_ext_absq0) * ctrl_ext_slope (|Q|, D: the root's unscaled search
//     value). On the first rejection of a tree, with a rebuild left
//     (ctrl_ext_rebuilds per move), the search stops with "rebuild": the
//     caller calls rebuild_root, which starts the move over on the cache as
//     the first tree left it. With ctrl_rebuild_lock, an accepted lock
//     rebuilds too. A tree still running at ctrl_rebuild_deadline root visits
//     (0 = no deadline) with a rebuild left rebuilds the same way. Else,
//     with an extension left (ctrl_ext_max per move), sims_max rises by
//     ctrl_ext_sims (0 = never) and the ctrl streak restarts. Otherwise it
//     stops. The leader at the first rejected lock is kept in the summary,
//     and the leader the first rebuild threw away in rebuild_track. An
//     extension lowers pruning_factor to ctrl_ext_pruning (when pruning is
//     on and set higher) so the extra sims reach more candidates; the next
//     reset_early_stop puts the move's own value back.
//   ctrl_record keeps every check-in for get_ctrl_record; checkin_break makes
//   collect_many_leaves return at each check-in.
// sticky_bounds: a proven node (lo == hi) is an exact leaf below the root,
//   selection skips proven-lost children, and a proven root plays and sends
//   every visit to its proof_move; the stop rules still end the search.
//   Bounds and proof moves are tracked, and cached, either way.
// scout: the mate scout (scout.hpp) is on when scout_plies > 0 (0 = off;
//   mate_tt() still stores and loads sticky bounds when off). It runs once on
//   a fresh leaf whose parent's |mch| is at least scout_mch_gate (default
//   0.12; 0 = every leaf; the root always qualifies), and skips positions
//   already proven or disproved to scout_plies in mate_tt(). scout_nodes
//   (0 = no cap), scout_plies, and scout_time_us (0 = no cap) are the default
//   ScoutLimits. On non-root leaves with nonzero parent mch_mean, the search
//   is one-sided toward sign(mch) in STM-POV (+1 STM mates, -1 STM gets mated).
//   bounds and its mate_tt() entry; with sticky_bounds the leaf is then
//   exact and never reaches the network, without it the leaf is evaluated as
//   usual and only the bounds are kept.
// cache_priors_start: S > 0 turns on the cache priors override (0 = off). A
//   node checks in at S, 2S, 4S and, from S on, every 100 completed backups
//   to 1000, every 200 to 2000 and every 400 after. An override written at n < 2S blends in at 0.25, below 4S at
//   0.33, else 0.5.
#define SEARCH_PARAMS(X)                                                    \
    X(float, c_puct,                   1.5f)                                \
    X(float, fpu_reduction,            0.1f)                                \
    X(float, pruning_factor,           1.2f)                                \
    X(float, prior_uniform_eps,        0.05f)                               \
    X(float, prior_clip_max,           0.65f)                               \
    X(int,   sims_max,                 800)                                 \
    X(float, dirichlet_eps,            0.0f)                                \
    X(float, dirichlet_alpha,          0.3f)                                \
    X(int,   tree_descent_cap,         1000)                                \
    X(std::vector<int>, tree_resort_thresholds,                             \
      (std::vector<int>{250, 1500, 5000}))                                  \
    X(float, contempt_zero_q,          0.0f)                                \
    X(float, contempt_full_q,          0.5f)                                \
    X(float, contempt_fight_c,         0.0f)                                \
    X(int,   contempt_min_completed,   100)                                 \
    X(float, qema_span,                40.0f)                               \
    X(float, qdelta_span,              100.0f)                              \
    X(int,   recent_visits_span,       400)                                 \
    X(int,   sharp_lo,                 100)                                 \
    X(int,   sharp_hi,                 250)                                 \
    X(float, sharp_M,                  10.0f)                               \
    X(float, sharp_boost,              0.0f)                                \
    X(bool,  ctrl_enable,              false)                               \
    X(int,   ctrl_min_stop,            300)                                 \
    X(float, ctrl_s_thresh,            0.95f)                               \
    X(float, ctrl_q_thresh,            0.98f)                               \
    X(int,   ctrl_agree_consec,        2)                                   \
    X(int,   ctrl_ext_max,             2)                                   \
    X(int,   ctrl_ext_rebuilds,        0)                                   \
    X(int,   ctrl_rebuild_deadline,    800)                                 \
    X(bool,  ctrl_rebuild_lock,        false)                               \
    X(int,   ctrl_ext_sims,            2000)                                \
    X(float, ctrl_ext_d_max,           0.9f)                                \
    X(float, ctrl_ext_q0,              0.7f)                                \
    X(float, ctrl_ext_absq0,           0.6f)                                \
    X(float, ctrl_ext_slope,           0.6666667f)                          \
    X(float, ctrl_ext_pruning,         0.5f)                                \
    X(bool,  ctrl_record,              false)                               \
    X(bool,  checkin_break,            false)                               \
    X(bool,  sticky_bounds,            false)                               \
    X(float, mch_lambda,               1.0f)                                \
    X(float, scout_mch_gate,           0.12f)                               \
    X(int,   scout_nodes,              0)                                   \
    X(int,   scout_plies,              0)                                   \
    X(int,   scout_time_us,            0)                                   \
    X(int,   cache_priors_start,       0)

struct SearchParams {
#define X(type, name, def) type name = def;
    SEARCH_PARAMS(X)
#undef X

    // Derived by MCTSTree::apply_params; outside SEARCH_PARAMS, so set_params
    // can't write them. Surfaced read-only by get_params.
    bool noise_on_ = false;           // dirichlet_eps > 0 and dirichlet_alpha > 0
    bool sharp_on_ = false;           // sharp_boost > 0
    bool contempt_on_ = false;        // contempt_fight_c > 0
    bool pruning_on_ = false;         // pruning_factor > 0
    bool descent_cap_on_ = false;     // tree_descent_cap > 0
    bool scout_on_ = false;           // scout_plies > 0
};

#define SEARCH_FLAGS(X) \
    X(noise_on_) X(sharp_on_) X(contempt_on_) X(pruning_on_) X(descent_cap_on_) \
    X(scout_on_)

// ChildDetail — used for introspection / Python bindings
struct ChildDetail {
    std::string uci;
    int   N = 0;
    float Q = 0.0f;
    float Qema = 0.0f;
    float Qdelta_sign = 0.0f;
    float prior = 0.0f;
    float raw_prior = 0.0f;  // bare NN softmax, before set_search_priors and noise
    float U = 0.0f;
    bool  is_terminal = false;
    float value = 0.0f;
    float win  = 0.0f;   // best child's normalised WDL (white-POV): p_win / N
    float draw = 0.0f;
    float loss = 0.0f;
    float mch  = 0.0f;   // backed-up MCH mean (white-POV): M / n_done
    float nn_mch = 0.0f; // raw NN leaf MCH (white-POV)
    float visit_share = 0.0f;
    int   last_visit = 0;
    int   boosted_N = 0;   // visits the sharp boost decided
    int   n_done = 0;      // completed backups
    float Q_eff = 0.0f;    // Q after contempt (white-POV)
    int   lo = -1;         // proven bounds (white-POV) and plies to the end
    int   hi = 1;
    int   end_plies = 0;
};

struct PVItem {
    std::string uci;
    int   visits;  // child->N
    float P;       // parent's prior for this move
    float Q;       // child->Q (white-POV)
    float mch;     // child->mch_mean (white-POV)
};

// Root-child-only tracking state, stored on MCTSTree and indexed by
// MCTSNode::root_slot (1..N) so interior nodes stay 128 B.
struct RootChildStats {
    float Qema = 0.0f;
    float Qdelta_sign = 0.0f;
    float visit_share = 0.025f;
    int   last_visit = 0;
    int   boosted_N = 0;
};

// Forward decl
class MCTSTree;

// Search-controller input: value (W, D, L, 1 - normed WDL entropy) and
// policy (effective move count, normed policy entropy, top-5 raw priors,
// tactical prior mass) from the root's NN eval, then the scaled
// backend::BoardFeatures.
constexpr int NUM_NN_FEATURES = 12;
constexpr int NUM_SEARCH_CONTEXT_FEATURES = NUM_NN_FEATURES + backend::NUM_BOARD_FEATURES;
using SearchContextFeatures = std::array<float, NUM_SEARCH_CONTEXT_FEATURES>;

// Search-controller input at each check-in: check-in number, root W/D/L, a
// bundle per top-4-by-visits root child (slots 3-4 lead with an exists flag),
// leader stats and the root visit distribution. STM-POV throughout.
constexpr int NUM_CHECK_IN_FEATURES = 64;
using CheckInFeatures = std::array<float, NUM_CHECK_IN_FEATURES>;

// A position's search stats, all white-POV. They live in the position's entry
// in its parent's ordered_children (the tree holds the root's), so selection
// reads a parent's children from one array. Single-threaded per tree. Only
// the sums are stored; n_done, W, Q and the WDL means are derived.
struct NodeStats {
    float W_sum = 0.0f;    // sum of (win - loss), white-POV
    float M_sum = 0.0f;    // sum of MCH in [-1, 1], white-POV (exact +/-1 on mate, 0 on draw)
    float D     = 0.0f;    // sum of draw probability
    uint32_t N  = 0;       // visits, including in-flight descents
    int16_t end_plies = 0; // proof length; plies to the game's end
    uint8_t not_done = 0;  // in-flight descents: visited, not yet backed up
    // sharp:2 (capture + check of the move into this position), lo:2 and hi:2
    // (proven bounds, stored +1), 2 spare
    uint8_t flags = (0 << 2) | (2 << 4);

    int n_done() const noexcept { return static_cast<int>(N) - not_done; }
    float W() const noexcept { return W_sum; }
    float Q() const noexcept {
        const int n = n_done();
        return n > 0 ? W_sum / static_cast<float>(n) : 0.0f;
    }
    float mch_mean() const noexcept {
        const int n = n_done();
        return n > 0 ? M_sum / static_cast<float>(n) : 0.0f;
    }
    float p_draw() const noexcept { return D; }
    float p_win() const noexcept { return std::max(0.0f, 0.5f * (static_cast<float>(n_done()) - D + W_sum)); }
    float p_loss() const noexcept { return std::max(0.0f, 0.5f * (static_cast<float>(n_done()) - D - W_sum)); }

    uint8_t sharp() const noexcept { return flags & 3; }
    void set_sharp(uint8_t v) noexcept { flags = static_cast<uint8_t>((flags & ~3) | (v & 3)); }
    // Proven result bounds (-1/0/+1); proven when lo == hi
    int8_t lo() const noexcept { return static_cast<int8_t>(((flags >> 2) & 3) - 1); }
    int8_t hi() const noexcept { return static_cast<int8_t>(((flags >> 4) & 3) - 1); }
    void set_bounds(int8_t l, int8_t h) noexcept {
        flags = static_cast<uint8_t>((flags & ~0x3C) | ((l + 1) << 2) | ((h + 1) << 4));
    }
    bool is_proven() const noexcept { return lo() == hi(); }
    WDL proven_wdl() const noexcept {
        const int8_t l = lo();
        return l > 0 ? WDL{1.0f, 0.0f, 0.0f}
             : l < 0 ? WDL{0.0f, 0.0f, 1.0f} : WDL{0.0f, 1.0f, 0.0f};
    }
    float proven_mch() const noexcept {
        const int8_t l = lo();
        return l > 0 ? 1.0f : l < 0 ? -1.0f : 0.0f;
    }

    // Q with contempt applied: k is the tree's contempt_k(), times the draw
    // share. Computed when read, never stored. Terminals count: decisive ones
    // carry no draw mass, so only terminal draws (repetition, stalemate,
    // 50-move) pick up the penalty. k == 0 (contempt off) skips the draw term.
    float q_eff(float k) const noexcept {
        const int n = n_done();
        if (n <= 0) return 0.0f;
        if (k == 0.0f) return W_sum / static_cast<float>(n);
        return (W_sum - k * D) / static_cast<float>(n);
    }

    // PUCT's value: Q + mch_lambda * MCH, then contempt.
    // Computed per selection, never stored.
    float select_q(float k, float mch_lambda = 1.0f) const noexcept {
        const int n = n_done();
        if (n <= 0) return 0.0f;
        const float wm = (mch_lambda == 0.0f) ? W_sum : (W_sum + mch_lambda * M_sum);
        if (k == 0.0f) return wm / static_cast<float>(n);
        return (wm - k * D) / static_cast<float>(n);
    }
};
static_assert(sizeof(NodeStats) == 20, "NodeStats packing");

struct TreePools;

struct alignas(64) MCTSNode {
    // --- Priors / children ---
    // Canonical child entry, 32 B: the child's stats, the move, its priors and
    // the child's body id; everything PUCT scans in one array.
    struct ChildEntry {
        NodeStats s;                // the child's stats, created or not
        uint16_t packed_move = 0;   // chess-space; feeds makeMove with no parsing
        f16 prior;                  // search prior (set_search_priors, then root noise)
        f16 raw_prior;              // raw softmax prior
        uint8_t penalty = 0;        // selections left that take the penalty
        uint8_t spare = 0;
        uint32_t body = 0;          // the child's id in the tree's pools; 0 = not created
    };
    static_assert(sizeof(ChildEntry) == 32, "ChildEntry packing");

    // A node's children: one contiguous run in its tree's slot pool.
    struct Children {
        ChildEntry* p = nullptr;
        uint16_t n = 0;
        ChildEntry* begin() const noexcept { return p; }
        ChildEntry* end() const noexcept { return p + n; }
        size_t size() const noexcept { return n; }
        bool empty() const noexcept { return n == 0; }
        ChildEntry& operator[](size_t i) const noexcept { return p[i]; }
    };

    // === Cache line 0 (64 B): hot descent & backup fields ===
    MCTSNode* parent = nullptr;           // 8 B (off 0)
    NodeStats* s = nullptr;               // 8 B (off 8)
    Children ordered_children;            // 16 B (off 16)
    TreePools* pool = nullptr;            // 8 B (off 32)
    uint64_t zobrist = 0;                 // 8 B (off 40)
    uint16_t packed_from_parent = 0;      // 2 B (off 48)
    uint16_t proof_move = 0;              // 2 B (off 50)
    uint16_t must_visit_packed = 0;       // 2 B (off 52)
    uint8_t root_slot = 0;                // 1 B (off 54): 0 = not root child; 1..N = index+1 in tree's root_child_stats_
    uint8_t resort_stage = 0;             // 1 B (off 55): visit-resort thresholds crossed
    bool stm_white = true;                // 1 B (off 56)
    bool is_pending = false;              // 1 B (off 57)
    bool is_inflight = false;             // 1 B (off 58)
    bool is_terminal = false;             // 1 B (off 59)
    bool scouted = false;                 // 1 B (off 60)
    bool is_expanded = false;             // 1 B (off 61)
    bool children_have_priors = false;    // 1 B (off 62)
    bool sharp_tagged = false;            // 1 B (off 63)

    // === Cache line 1 (64 B): cold / expansion / proof fields ===
    uint64_t window_sum = 0;              // 8 B (off 64)
    uint32_t queued_epoch = 0;            // 4 B (off 72)
    f16 nn_win{};                         // 2 B (off 76): NN leaf win, white-POV
    f16 nn_loss{};                        // 2 B (off 78): NN leaf loss, white-POV (draw = max(0, 1-w-l))
    f16 nn_mch{};                         // 2 B (off 80): NN leaf MCH in [-1, 1], white-POV
    uint8_t hmc = 0;                      // 1 B (off 82): halfmove clock
    uint8_t cache_misses = 0;             // 1 B (off 83)

    std::string uci_str() const {
        return packed_from_parent ? backend::Board::uci_from_packed(packed_from_parent)
                                  : std::string();
    }

    float q_eff(float k) const noexcept { return s->q_eff(k); }
    float select_q(float k, float mch_lambda = 1.0f) const noexcept {
        return s->select_q(k, mch_lambda);
    }
    float get_stm_pov() const noexcept { return stm_white ? 1.0f : -1.0f; }

    WDL nn_wdl() const noexcept {
        const float w = float(nn_win);
        const float l = float(nn_loss);
        return WDL{w, std::max(0.0f, 1.0f - w - l), l};
    }
    float nn_mch_val() const noexcept { return float(nn_mch); }
    void set_nn_wdl(const WDL& w) noexcept { nn_win = w.win; nn_loss = w.loss; }
    void set_nn_mch(float m) noexcept { nn_mch = m; }

    bool is_proven() const noexcept { return s->is_proven(); }
    uint64_t proof_sig() const noexcept;
    WDL proven_wdl() const noexcept { return s->proven_wdl(); }
    float proven_mch() const noexcept { return s->proven_mch(); }
    // Tightens the bounds from the children, never loosening; true when they
    // changed.
    bool update_bounds() noexcept;
    // Index of proof_move in ordered_children; -1 when there is none.
    int proven_child() const noexcept;

    // First writer wins.
    void set_must_visit_packed(uint16_t packed) noexcept {
        if (!must_visit_packed) must_visit_packed = packed;
    }

    // Consumes it: returns false and leaves 0 behind if there was nothing set.
    bool take_must_visit_packed(uint16_t& out) noexcept {
        out = must_visit_packed;
        must_visit_packed = 0;
        return out != 0;
    }

    // The child behind an entry; nullptr when not created.
    MCTSNode* kid(const ChildEntry& ce) const noexcept;

    // Points each created child at its entry's stats; after any reorder.
    void relink_children() noexcept;

    // Stable-sorts ordered_children by less(entry a, entry b), then relinks.
    // The permutation is applied in place, cycle by cycle, with no heap use.
    template <class Less> void sort_children(Less less) {
        const size_t n = ordered_children.size();
        assert(n <= 256);   // a position has at most 218 legal moves
        uint16_t perm[256];
        for (size_t i = 0; i < n; ++i) perm[i] = static_cast<uint16_t>(i);
        std::stable_sort(perm, perm + n, [&](uint16_t a, uint16_t b) {
            return less(ordered_children[a], ordered_children[b]);
        });
        // entry j takes the old entry perm[j]
        bool done[256] = {};
        for (size_t i = 0; i < n; ++i) {
            if (done[i] || perm[i] == i) continue;
            const ChildEntry held = ordered_children[i];
            size_t j = i;
            while (true) {
                done[j] = true;
                const size_t k = perm[j];
                if (k == i) {
                    ordered_children[j] = held;
                    break;
                }
                ordered_children[j] = ordered_children[k];
                j = k;
            }
        }
        relink_children();
    }

    // This node's entry in its parent's ordered_children (not for the root).
    ChildEntry& entry_in_parent() const noexcept {
        return *reinterpret_cast<ChildEntry*>(s);
    }

    // Constructors. b is this node's position; a child also takes its
    // parent's position hash.
    MCTSNode(const backend::Board& b,
         MCTSNode* parent_ = nullptr,
         uint16_t packed_from_parent_ = 0,
         uint64_t parent_hash = 0);

    // Pick best child by PUCT; lazily instantiate if missing; return child ptr.
    // walk holds this node's position; a returned child's move is pushed on it.
    // k is the tree's contempt_k(). root_stats is non-null iff this == root_.
    MCTSNode* select_child_lazy_ptr(const SearchParams& p, float k,
                                    CollectCounts* cc, backend::Board& walk,
                                    uint8_t* pick_kind = nullptr,
                                    std::vector<RootChildStats>* root_stats = nullptr);

    // Fill ordered_children[].sharp from b, this node's position. Runs once
    // per node, the first time it enters the sharp window.
    void tag_sharp_children(const chess::Board& b);

    // Controller input with this node, at position board, as the search root.
    // Needs the node expanded with priors; tags the children's sharp flags if
    // not yet done.
    SearchContextFeatures search_context_features(const backend::Board& board);

    int visit_count() const noexcept { return static_cast<int>(s->N); }
    // a descent's visit (+1) or a blocked descent giving it back (-1); both
    // count as in flight until backup
    void add_visit(int delta = 1) noexcept {
        s->N += delta;
        s->not_done = static_cast<uint8_t>(s->not_done + delta);
    }
};

static_assert(sizeof(MCTSNode) == 128, "MCTSNode must be 128 bytes (2 cache lines)");
static_assert(alignof(MCTSNode) == 64, "MCTSNode must be 64-byte aligned");
static_assert(std::is_trivially_destructible_v<MCTSNode>, "pool nodes are never destroyed");
static_assert(offsetof(MCTSNode::ChildEntry, s) == 0, "entry_in_parent");

// A tree's storage: nodes ("bodies") and child entries ("slots") in fixed
// blocks that never move, so pointers into them hold until reset(). A body id
// is (block << kBodyShift) | offset; 0 is never handed out. A node's children
// are one run of slots that never straddles a block. Nothing is freed one at
// a time: reset() makes everything free again and trims blocks beyond what
// the last cycle used plus one spare.
struct TreePools {
    using ChildEntry = MCTSNode::ChildEntry;
    static constexpr uint32_t kBodyShift = 11;
    static constexpr uint32_t kBodyBlock = 1u << kBodyShift;
    static constexpr uint32_t kSlotBlock = 32768;

    MCTSNode* body(uint32_t id) const noexcept {
        return reinterpret_cast<MCTSNode*>(body_blocks_[id >> kBodyShift].get()) +
               (id & (kBodyBlock - 1));
    }
    // An id for a node the caller constructs in place at body(id).
    uint32_t new_body();
    // n consecutive slots, default-initialised.
    ChildEntry* new_run(size_t n);
    void reset();

    // Usage, for tuning block sizes: in use now, blocks held, peaks since the
    // tree was built, and block allocations and frees over its life.
    struct Stats {
        size_t bodies_used = 0, slots_used = 0;
        size_t body_blocks = 0, slot_blocks = 0;
        size_t peak_bodies = 0, peak_slots = 0;
        size_t body_block_allocs = 0, slot_block_allocs = 0, block_frees = 0;
        size_t resets = 0;
        size_t bytes() const noexcept {
            return body_blocks * kBodyBlock * sizeof(MCTSNode) +
                   slot_blocks * kSlotBlock * sizeof(ChildEntry);
        }
    };
    Stats stats() const noexcept;
    size_t bodies_used() const noexcept { return next_body_ - 1; }

private:
    struct alignas(MCTSNode) BodyRaw { unsigned char b[sizeof(MCTSNode)]; };
    std::vector<std::unique_ptr<BodyRaw[]>> body_blocks_;
    std::vector<std::unique_ptr<ChildEntry[]>> slot_blocks_;
    uint32_t next_body_ = 1;
    size_t slot_block_ = 0, slot_off_ = 0, slots_used_ = 0;
    size_t peak_bodies_ = 0, peak_slots_ = 0;
    size_t body_block_allocs_ = 0, slot_block_allocs_ = 0, block_frees_ = 0, resets_ = 0;
};

inline MCTSNode* MCTSNode::kid(const ChildEntry& ce) const noexcept {
    return ce.body ? pool->body(ce.body) : nullptr;
}

// Pops the moves counted in n off b when it goes out of scope.
// Unmakes the n moves pushed on b; with root set, b then takes root's frame
// ring, which the unmakes cut short.
struct WalkUndo {
    backend::Board& b;
    size_t n = 0;
    const backend::Board* root = nullptr;
    ~WalkUndo() {
        if (!n) return;
        for (; n; --n) b.unmake();
        if (root) b.copy_ring(*root);
    }
};

// Single-threaded: every caller holds the GIL, so there are no locks.
struct ProvenPVStep {
    std::string uci;
    bool attacker = false;
    std::vector<std::pair<std::string, int>> co_mates;
};

std::vector<ProvenPVStep> extract_proven_pv(const backend::Board& b, int winner_pov,
                                            uint16_t first_move = 0,
                                            int rem_est = 32, int max_plies = 64);

class MCTSTree {
public:
    MCTSTree(const backend::Board& root_board,
             const SearchParams& params = SearchParams());

    // Stores p and recomputes everything derived from it: the *_on_ flags,
    // the EMA alphas and the early-stop collection start.
    void apply_params(const SearchParams& p);
    const SearchParams& params() const { return params_; }

    // Walk with PUCT+virtual loss to a leaf
    // and return the leaf. Stores the chosen path internally for apply_result().
    MCTSNode* collect_one_leaf();

    // collects many leaves, stores in a pending queue, returns counts
    CollectResults collect_many_leaves(size_t n_new, size_t n_fastpath);

    // Expand 'node' using PriorEntry vec and apply WDL + MCH (white POV).
    void apply_result(
        MCTSNode* node,
        const std::vector<PriorEntry>& move_priors,
        WDL wdl_white_pov, bool cache = true, float mch_white_pov = 0.0f);
    
    // Queue a leaf as pending
    uint64_t queue_pending(MCTSNode* n);
    void resolve_inflight();

    // Raw-cache misses tolerated on an inflight node before it goes back in the
    // queue for a fresh eval instead of being stranded.
    static constexpr int kMaxCacheMisses = 3;
    // cap on descents in flight at once: the root's not_done is a u8
    static constexpr int kMaxInFlight = 255;

    uint64_t requeued_after_miss = 0;

    std::vector<MCTSNode*> pop_pending_to_inflight();

    struct WorkItem {
        MCTSNode* node = nullptr;
        uint32_t epoch = 0;
        int32_t row = -1;   // the leaf's history tokens in enc_rows_; -1 = none
    };

    // History tokens (HISTORY_K) are written for each new leaf during its
    // descent and handed out by popped_tokens after pop_pending_to_inflight.
    // Tokens of the i-th node the last pop returned; null if it has none.
    const uint8_t* popped_tokens(size_t i) const;

    // Which row the descent writes per new leaf (backend::LeafEncoding);
    // popped_tokens serves only ENC_XC0H rows, popped_row any kind.
    void set_leaf_encoding(int kind);
    int leaf_encoding() const { return enc_kind_; }
    size_t leaf_row_width() const { return backend::leaf_encoding_width(enc_kind_); }
    const uint8_t* popped_row(size_t i) const;

    uint32_t epoch() const { return tree_epoch_; }
    uint32_t tree_epoch_ = 1;

    std::vector<WorkItem> pending_nodes_;
    std::vector<WorkItem> inflight_nodes_;
    
    // Best move to play: argmax visits; returns (uci, node*)
    std::pair<std::string, const MCTSNode*> best() const;

    // Accessors
    MCTSNode* root() { return root_; }
    const MCTSNode* root() const { return root_; }
    TreePools::Stats pool_stats() const { return pools_.stats(); }
    const backend::Board& root_board() const { return root_board_; }
    // the contempt factor q_eff and select_q take: zero until latched
    float contempt_k() const {
        return contempt_dir_ * params_.contempt_fight_c * contempt_t_;
    }
    // n's position, rebuilt by replaying its path from the root's board.
    // n must be in this tree.
    backend::Board board_at(const MCTSNode* n) const;

    // Calls fn with n's position: n's path from the root is pushed on the
    // walk board and popped after. n must be in this tree.
    template <class F> void with_board(const MCTSNode* n, F&& fn);

    // Add Dirichlet noise to root priors; uses given eps/alpha directly
    void add_root_dirichlet_noise(float eps = 0.25f, float alpha = 0.1f);
    bool advance_root(const std::string& move_uci);

    std::vector<ChildDetail> root_child_details();
    std::vector<std::pair<std::string, int>> root_child_visits() const;
    std::pair<float,int> depth_stats() const;
    std::vector<PVItem> principal_variation(int max_len = 24, const std::string& start_move = "") const;
    std::vector<ProvenPVStep> proven_pv(int max_plies = 64) const;

    // Cache key for b: zobrist salted by repetition count and halfmove bucket
    // (Board::cache_key), so a repeated position gets its own NN eval instead
    // of the first occurrence's. rep < 0 scans for it.
    uint64_t node_key(const backend::Board& b, int rep = -1) const;
    // Copies a mate_tt() entry's bounds onto node when its proof_sig matches
    // the node's history; returns the entry (or nullptr on miss).
    static const MateTTEntry* load_bounds(MCTSNode* node, uint64_t key);

    // Mate scout cost and results over this tree's life.
    struct ScoutStats {
        uint64_t calls = 0, nodes = 0, wins = 0, losses = 0;
        uint64_t depth_sum = 0, hit_ply_sum = 0;
        int max_hit_ply = 0;
        double us = 0.0;
    };
    const ScoutStats& scout_stats() const { return scout_stats_; }

    // Boost-decided selections this move, bucketed by the depth of the node
    // doing the selecting (0 = root). Last bucket collects everything deeper.
    static constexpr size_t kSharpDepths = 8;
    std::array<uint32_t, kSharpDepths> sharp_by_depth() const { return sharp_by_depth_; }

    // Cache priors this move: (checkpoints reached, top writes, clears)
    std::tuple<uint64_t, uint64_t, uint64_t> cache_priors_stats() const {
        return {cache_priors_checks_, cache_priors_writes_, cache_priors_clears_};
    }

    // Stop state for this move: the "full" budget stop or a controller stop,
    // checked inside collect_many_leaves's own loop so stops land on exact
    // sim counts and can interrupt a mate-lock run.
    void reset_early_stop();
    bool es_tripped() const { return es_tripped_; }
    std::string es_stop_reason() const { return es_stop_reason_; }

    // Controller input for this check-in; advances the leader tracking and
    // the root-child visit snapshot. Needs the root expanded with priors.
    CheckInFeatures search_check_in_features();

    // One search-controller check-in, kept when ctrl_record is on. rule is
    // what the check-in did: CTRL_RULE_*.
    struct CtrlRow {
        CheckInFeatures features;
        float stab = 0.0f, qual = 0.0f;
        int root_n = 0;
        uint16_t leader = 0;     // packed move
        float root_q = 0.0f;     // STM-POV, from the root's unscaled WDL
        uint8_t rule = 0;
    };
    static constexpr uint8_t CTRL_RULE_NONE = 0, CTRL_RULE_CTRL = 1, CTRL_RULE_LOCK = 2,
        CTRL_RULE_EXTEND = 3, CTRL_RULE_REBUILD = 4;
    const std::vector<CtrlRow>& ctrl_rows() const { return ctrl_rows_; }
    const SearchContextFeatures& ctrl_context() const { return ctrl_context_; }

    // One rejected lock: its leader, the heads and the root's unscaled STM
    // Q and D there.
    struct CtrlRejection {
        uint16_t leader = 0;
        float stab = 0.0f, qual = 0.0f, q = 0.0f, d = 0.0f;
    };
    // This search's controller in brief, kept with or without ctrl_record.
    struct CtrlSummary {
        int checkins = 0;
        double us = 0.0;            // time inside check-ins (features + model)
        int sims_max_start = 0;     // sims_max at the first check-in, before extensions
        int ext = 0;                // extensions used
        uint16_t rejected = 0;      // leader at the first rejected lock
        float stab = 0.0f, qual = 0.0f;   // latest check-in
        int ties = 0;               // check-ins whose top two had equal visits
        std::vector<CtrlRejection> rejections;   // one per extension, in order
    };
    const CtrlSummary& ctrl_summary() const { return ctrl_sum_; }
    // Rebuilds this move: how many, the leader the first one threw away,
    // and the root visits of the trees they threw away.
    struct RebuildTrack {
        int n = 0;
        uint16_t rejected = 0;
        int sims = 0;
    };
    const RebuildTrack& rebuild_track() const { return rb_; }
    // After a "rebuild" stop: drops the tree and restarts the move's search
    // at the same root, controller and all.
    void rebuild_root();
    // Median ns of one check-in build plus snapshot, tracking left unchanged.
    double bench_search_check_in_features(int reps);

    struct NNResult {
        float value = 0.0f;
        float mch = 0.0f;
        WDL wdl{};
        std::vector<std::pair<std::string, float>> raw_priors;
        float mass_on_legal = -1.0f;  // -1 if unavailable (raw cache evicted)
    };
    NNResult emulate_nn_result() const;


private:
    TreePools pools_;           // every node and child entry of this tree
    MCTSNode* root_ = nullptr;  // in pools_
    // A fresh root at b in pools_, with stats reset.
    void make_root(const backend::Board& b);
    void start_new_move();
    // Drops the whole tree and starts over at b with an unexpanded root.
    void fresh_root(const backend::Board& b);
    SearchParams params_;
    std::vector<MCTSNode*> last_path_;
    std::vector<uint8_t> last_path_kind_;   // parallel to last_path_: 0=normal, 1=boosted
    backend::Board root_board_;   // the root's position
    NodeStats root_stats_;        // the root's stats (it has no parent entry)
    std::vector<RootChildStats> root_child_stats_;  // indexed by child->root_slot - 1
    // The root's position plus the moves of the descent in progress; back at
    // the root between descents.
    backend::Board walk_;
    std::vector<uint16_t> walk_moves_;   // with_board's path, leaf first
    void check_walk() const;

    // Leaf history tokens, one row of HISTORY_WIDTH per leaf: rows of
    // pending leaves, and the rows the last pop handed out.
    std::vector<uint8_t> enc_rows_;
    std::vector<uint8_t> enc_popped_;
    std::vector<int32_t> popped_rows_;   // per popped node
    // the row the last descent wrote, claimed by queue_pending for that leaf
    MCTSNode* enc_leaf_ = nullptr;
    int32_t enc_leaf_row_ = -1;
    int enc_kind_ = backend::ENC_XC0H;
    std::atomic<uint64_t> orphan_nodes_{0};

    std::array<uint32_t, kSharpDepths> sharp_by_depth_{};

    ScoutStats scout_stats_;
    int batch_scout_max_ply_ = 0;

    uint64_t cache_priors_checks_ = 0;
    uint64_t cache_priors_writes_ = 0;
    uint64_t cache_priors_clears_ = 0;
    void maybe_update_cache_priors(MCTSNode* n);

    // The scout params as ScoutLimits, the default for scout_leaf.
    ScoutLimits scout_limits() const;
    // Runs the scout on a fresh leaf (board is its position) when the gate
    // allows it; a proof sets the node's bounds and its mate_tt() entry.
    void scout_leaf(MCTSNode* node, uint64_t key, const backend::Board& board,
                    const ScoutLimits& lim, const MateTTEntry* tt_entry);

    bool noise_added_ = false;

    // Contempt: decided once per search from the root's Q, then held fixed.
    // The side the root says is winning fights for wins; the other seeks draws.
    float contempt_dir_     = 0.0f;  // white-POV sign of the side the root favours
    float contempt_t_       = 0.0f;  // ramp factor latched from root |Q|
    bool  contempt_latched_ = false;
    bool latch_contempt();

    // EMA alpha / decay from the *_span params, set by apply_params
    float qema_a_ = 0.0f, qema_d_ = 1.0f;
    float qdelta_a_ = 0.0f, qdelta_d_ = 1.0f;
    float vs_alpha_ = 0.0f, vs_decay_ = 1.0f;
    void update_visit_share(RootChildStats& rs, int current_visit, bool with_visit = true) const noexcept;
    RootChildStats& root_stats_of(const MCTSNode* n) noexcept {
        return root_child_stats_[n->root_slot - 1];
    }
    const RootChildStats& root_stats_of(const MCTSNode* n) const noexcept {
        return root_child_stats_[n->root_slot - 1];
    }

    // Stop state (per-instance, reset each move by reset_early_stop --
    // called from Python's advance()/reset_for_new_move())
    bool es_tripped_ = false;
    std::string es_stop_reason_;              // "", "full", "ctrl", "lock"

    // Search-controller tracking across this move's check-ins, reset with
    // the early-stop state.
    struct ControllerTrack {
        int checkins = 0;
        int last_root_n = 0;                                 // root visits, last check-in
        uint16_t leader = 0;
        int leader_run = 0;
        int leader_changes = 0;
        std::vector<uint16_t> leaders;                       // unique, at check-ins
        std::vector<std::pair<uint16_t, int>> last_visits;   // root children, last check-in
    };
    // What one check-in would do to ControllerTrack.
    struct LeaderStep {
        uint16_t leader = 0;
        int run = 0;
        int changes = 0;
        bool is_new = false;
    };
    ControllerTrack ctrl_;
    CheckInFeatures build_check_in_features(LeaderStep& step) const;
    // advances ctrl_ past one check-in
    void commit_check_in(const LeaderStep& step);

    // Search-controller state for this search, reset by reset_early_stop.
    ControllerState ctrl_state_;
    int ctrl_next_boundary_ = CTRL_CHECK_EVERY;
    int ctrl_streak_ = 0;              // straight agreeing check-ins on one leader
    uint16_t ctrl_streak_leader_ = 0;
    int ctrl_ext_ = 0;                 // extensions used this tree
    RebuildTrack rb_;
    uint16_t ctrl_rejected_ = 0;       // leader at the first rejected lock
    float ctrl_pruning_restore_ = -1.0f;  // pruning_factor before an extension; -1 = untouched
    std::vector<CtrlRow> ctrl_rows_;
    CtrlSummary ctrl_sum_;
    SearchContextFeatures ctrl_context_{};
    void ctrl_check_in(int root_n);
    // the search state reset_early_stop and rebuild_root both start over
    void reset_search_state();
    // a lock (or sims_max): accept, extend once, or take the emergency extension
    void ctrl_lock(uint16_t leader, float qual, float q, float d);
    void ctrl_raise_sims_max(int extra);
    // STM-POV root value from the raw WDL sums, so vscale never enters it
    void root_value_unscaled(float& q, float& d) const;
    void ctrl_trip(const char* reason, uint8_t rule);

    // Children ranked for play: most visits, then (ties) STM Q as W / n_done, decayed
    // visit share, prior, then ordered_children order, so there is always one
    // leader. best(), root_child_details, the principal variation, the check-in
    // top-4 slots and the controller's lock all use this order. Returns up
    // to k indices into node's ordered_children.
    std::vector<int> ranked_children(const MCTSNode* node, int k) const;
    void snapshot_root_visits(std::vector<std::pair<uint16_t, int>>& out) const;

    // Backprop WDL + MCH along path (white-POV). Updates W_sum, M_sum, D.
    // Visit increments happen during selection-time; backprop DOES NOT modify N.
    void back_up_along_path(MCTSNode* leaf, WDL wdl, float mch_white);

    // b is node's position
    void expand_with_uniform_priors(MCTSNode* node, const backend::Board& b);
    // Expand from an already-generated movelist (skips a redundant movegen).
    void expand_with_uniform_priors(MCTSNode* node, const backend::Board& b,
                                    const chess::Movelist& ml);
    bool expand_from_cache(MCTSNode* node, const FlatEntry& e,
                           const chess::Movelist& moves, uint64_t key);
    
    // raw softmax priors (f16) over node's children, in movegen order
    std::vector<PriorEntry> build_priors(MCTSNode* node, const RawEntry* re) const;
    // each child's search prior from its raw prior (or base, when given) and
    // this tree's params
    void set_search_priors(MCTSNode::ChildEntry* run, size_t n,
                           const float* base = nullptr) const;

    // Noise internals
    void apply_root_noise(float eps, float alpha);

    // Re-sort a node's children by visit count as it crosses each of
    // tree_resort_thresholds. Tiered so long searches (validation runs at high
    // sim budgets) keep the ordering fresh instead of freezing it at the first.
    void maybe_resort_by_visits(MCTSNode* node);

    CollectCounts collect_one_leaf_tagged();

    // The ordinary 1-by-1 descent from the root.
    CollectCounts descend_and_resolve(MCTSNode* start);

    // A descent that ends BLOCKED gives back its path's visits; collection
    // stops on it.
    void undo_blocked_path();


};

template <class F> void MCTSTree::with_board(const MCTSNode* n, F&& fn) {
    walk_moves_.clear();
    const MCTSNode* cur = n;
    for (; cur && cur->parent; cur = cur->parent) walk_moves_.push_back(cur->packed_from_parent);
    if (cur != root_) throw std::runtime_error("with_board: node is not in this tree");
    WalkUndo undo{walk_, 0, &root_board_};
    for (size_t i = walk_moves_.size(); i-- > 0;) {
        walk_.push_packed(walk_moves_[i]);
        ++undo.n;
    }
    fn(static_cast<const backend::Board&>(walk_));
}

// A node expanded the way a search root holds it: one child per
// (packed move, raw prior) pair and the NN WDL, in pools of its own. For
// tests and benchmarks.
struct ExpandedNode {
    std::unique_ptr<TreePools> pools;
    MCTSNode* node = nullptr;
};
ExpandedNode make_expanded_node(
    const backend::Board& b, const WDL& wdl_white_pov,
    const std::vector<std::pair<uint16_t, float>>& raw_priors);

// Median ns per root for movegen, board_features with its own movegen, and
// search_context_features (sharp flags cleared each call), over random-prior roots.
std::vector<std::pair<std::string, double>>
bench_search_context_features(const std::vector<backend::Board>& boards, int reps);
