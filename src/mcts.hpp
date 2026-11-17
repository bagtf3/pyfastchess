#pragma once
#include <array>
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
#include <mutex>
#include <thread>
#include <chrono>
#include "backend.hpp"
#include "controller.hpp"
#include "singleton_registry.hpp"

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
    size_t count_terminal = 0;
    size_t count_cached = 0;

    uint64_t total_must_visit = 0;
    uint64_t total_blocked = 0;

    uint64_t total_skipped = 0;
    uint64_t total_pruned = 0;

    uint64_t total_puct = 0;
    uint64_t total_penalty = 0;

    uint64_t total_depth = 0;   // summed leaf depth over non-blocked descents
    uint64_t total_sharp = 0;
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
//   parent's Qmm (0 and 1 both mean 1). qmm_gap_block vetoes a tier1/tier2
//   early stop while the leader's STM gap (Qmm - Q) is below -qmm_gap_block.
//   qmm_min_visits is the completed backups a node needs to track its own Qmm.
// es: tiered early stop, checked every es_check_every sims. es_observe_only
//   records would-stop without stopping; es_record_all records every check-in
//   from the first.
// spans: EMA span N gives alpha = 2 / (N + 1).
// vscale: scales network values at PUCT selection only (stored stats stay
//   raw; terminals keep full strength). With vscale_gate_q > 0 it applies
//   only while the root's raw |Q| is above vscale_gate_q, else selection
//   runs at 1; 0 applies it always.
// ctrl: the search controller (controller.hpp), at every CTRL_CHECK_EVERY
//   root visits; needs a two-head model and es_check_every 0. sims_max is
//   rounded up to a check-in and held at ctrl_min_stop or more, and no search
//   stops below ctrl_min_stop. advance_root never reuses a subtree while it
//   is on (not even the forced matelock reuse). Rules, at each check-in:
//   - ctrl: stability >= ctrl_s_thresh and quality >= ctrl_q_thresh on
//     ctrl_agree_consec straight check-ins with the same leader stops.
//   - lock: exact visit dominance (leader N - runner-up N > sims_max - root N,
//     always true at sims_max unless the two are tied). With an extension
//     left (ctrl_ext_max per move), a lock is rejected when D <
//     ctrl_ext_d_max and quality < ctrl_ext_q0 - max(0, |Q| -
//     ctrl_ext_absq0) * ctrl_ext_slope (|Q|, D: the root's unscaled search
//     value): sims_max rises by ctrl_ext_sims (0 = never) and the ctrl
//     streak restarts. Otherwise it stops. The leader at the first rejected
//     lock is kept in the summary. An extension lowers pruning_factor to
//     ctrl_ext_pruning (when pruning is on and set higher) so the extra
//     sims reach more candidates; the next reset_early_stop puts the move's
//     own value back.
//   ctrl_record keeps every check-in for get_ctrl_record; checkin_break makes
//   collect_many_leaves return at each check-in.
#define SEARCH_PARAMS(X)                                                    \
    X(float, c_puct,                   1.5f)                                \
    X(float, fpu_reduction,            0.1f)                                \
    X(float, pruning_factor,           1.2f)                                \
    X(float, vscale,                   0.9f)                                \
    X(float, vscale_gate_q,            0.9f)                                \
    X(float, prior_uniform_eps,        0.05f)                               \
    X(float, prior_clip_max,           0.65f)                               \
    X(int,   sims_min,                 400)                                 \
    X(int,   sims_max,                 800)                                 \
    X(float, dirichlet_eps,            0.0f)                                \
    X(float, dirichlet_alpha,          0.3f)                                \
    X(bool,  tree_reuse,               true)                                \
    X(int,   tree_descent_cap,         1000)                                \
    X(std::vector<int>, tree_resort_thresholds,                             \
      (std::vector<int>{250, 1500, 5000}))                                  \
    X(float, contempt_zero_q,          0.0f)                                \
    X(float, contempt_full_q,          0.5f)                                \
    X(float, contempt_fight_c,         0.0f)                                \
    X(int,   contempt_min_completed,   100)                                 \
    X(float, tempscale_entropy_target, 0.0f)                                \
    X(float, tempscale_trigger_q,      -2.0f)                               \
    X(float, qema_span,                40.0f)                               \
    X(float, qdelta_span,              100.0f)                              \
    X(int,   recent_visits_span,       400)                                 \
    X(int,   sharp_lo,                 100)                                 \
    X(int,   sharp_hi,                 250)                                 \
    X(float, sharp_M,                  10.0f)                               \
    X(float, sharp_boost,              0.0f)                                \
    X(bool,  qmm_force,                false)                               \
    X(int,   qmm_gate,                 0)                                   \
    X(float, qmm_gap_block,            0.0f)                                \
    X(int,   qmm_min_visits,           3)                                   \
    X(int,   es_check_every,           100)                                 \
    X(int,   es_tier1_consec,          3)                                   \
    X(float, es_tier1_jsd_thresh,      0.005f)                              \
    X(int,   es_tier2_consec,          5)                                   \
    X(float, es_tier2_jsd_thresh,      0.0003f)                             \
    X(float, es_tier1_dq12_floor,      -0.25f)                              \
    X(float, es_tier1_qema_veto,       0.2f)                                \
    X(bool,  es_observe_only,          false)                               \
    X(bool,  es_record_all,            false)                               \
    X(int,   rsc_top_n,                5)                                   \
    X(int,   rsc_min_visits,           60)                                  \
    X(float, rsc_visit_share_floor,    0.15f)                               \
    X(float, rsc_margin,               0.05f)                               \
    X(bool,  ctrl_enable,              false)                               \
    X(int,   ctrl_min_stop,            300)                                 \
    X(float, ctrl_s_thresh,            0.95f)                               \
    X(float, ctrl_q_thresh,            0.98f)                               \
    X(int,   ctrl_agree_consec,        2)                                   \
    X(int,   ctrl_ext_max,             2)                                   \
    X(int,   ctrl_ext_sims,            2000)                                \
    X(float, ctrl_ext_d_max,           0.9f)                                \
    X(float, ctrl_ext_q0,              0.7f)                                \
    X(float, ctrl_ext_absq0,           0.6f)                                \
    X(float, ctrl_ext_slope,           0.6666667f)                          \
    X(float, ctrl_ext_pruning,         0.5f)                                \
    X(bool,  ctrl_record,              false)                               \
    X(bool,  checkin_break,            false)

struct SearchParams {
#define X(type, name, def) type name = def;
    SEARCH_PARAMS(X)
#undef X

    // Derived by MCTSTree::apply_params; outside SEARCH_PARAMS, so set_params
    // can't write them. Surfaced read-only by get_params.
    bool noise_on_ = false;           // dirichlet_eps > 0 and dirichlet_alpha > 0
    bool es_on_ = false;              // es_check_every > 0
    bool sharp_on_ = false;           // sharp_boost > 0
    bool contempt_on_ = false;        // contempt_fight_c > 0
    bool qmm_gap_block_on_ = false;   // qmm_gap_block > 0
    bool pruning_on_ = false;         // pruning_factor > 0
    bool descent_cap_on_ = false;     // tree_descent_cap > 0
};

#define SEARCH_FLAGS(X) \
    X(noise_on_) X(es_on_) X(sharp_on_) X(contempt_on_) \
    X(qmm_gap_block_on_) X(pruning_on_) X(descent_cap_on_)

// First gap_block veto of an early stop this move, reset by advance_root.
struct GapBlock {
    int sims = 0;         // root visits at the first veto, 0 if none
    std::string leader;   // most-visited root move at the first veto
};

// ChildDetail — used for introspection / Python bindings
struct ChildDetail {
    std::string uci;
    int   N = 0;
    float Q = 0.0f;
    float Qema = 0.0f;
    float Qdelta_sign = 0.0f;
    float prior = 0.0f;
    float raw_prior = 0.0f;  // bare NN softmax, no noise or fudging
    float U = 0.0f;
    bool  is_terminal = false;
    float value = 0.0f;
    float win  = 0.0f;   // best child's normalised WDL (white-POV): p_win / N
    float draw = 0.0f;
    float loss = 0.0f;
    float visit_share = 0.0f;
    int   last_visit = 0;
    int   boosted_N = 0;   // visits the sharp boost decided
    float Qmm = 0.0f;      // minimax value (white-POV); the mean until Qmm is set
    int   forced_N = 0;    // visits a Qmm new-best force decided
    int   n_done = 0;      // completed backups
    float Q_eff = 0.0f;    // Q after contempt (white-POV)
};

struct PVItem {
    std::string uci;
    int   visits;  // child->N
    float P;       // parent's prior for this move
    float Q;       // child->Q (white-POV)
    float Qmm;     // child's Qmm (white-POV), its mean until Qmm is set
};

// One early-stop checkin. Recorded every es_check_every sims once sims_min
// is reached. top5_* holds the current top-5-by-visits distribution (fewer
// if the root has <5 children), used both as the JSD reference for the
// *next* checkin and directly for tier1/tier2's top-1/2/3 reads. Keyed by
// UCI string, matching ChildDetail -- root_child_details() already builds
// one uci string per child every checkin, so this adds no new allocation
// class, just a handful more short-lived copies.
struct EsCheckinRow {
    int sims = 0;
    double jsd = 0.0;
    int top5_n = 0;
    std::array<std::string, 5> top5_uci{};
    std::array<float, 5>       top5_share{};   // normalized over just these top5
    int delta_12 = 0;
    float dQ12 = 0.0f;    // STM-POV, (Q1-Q2) * flip
    float Q1 = 0.0f;      // white-POV
    float Qema1 = 0.0f;   // white-POV

    const std::string& top_uci()    const { static const std::string e; return top5_n > 0 ? top5_uci[0] : e; }
    const std::string& second_uci() const { static const std::string e; return top5_n > 1 ? top5_uci[1] : e; }
    const std::string& third_uci()  const { static const std::string e; return top5_n > 2 ? top5_uci[2] : e; }
};

// Experiment-only: the full search state at one check-in, kept only while
// es_record_all is on. Counts are totals for the move so far. tier1_fail /
// tier2_fail are the first failing condition of each rule (0 = passed,
// -1 = not evaluated: before sims_min, or a final row off a check-in).
// es_* fields are NaN / -1 when the check-in had fewer than two children.
struct CheckinSnapshot {
    int sims = 0;                 // root visits, in-flight included
    int n_done = 0;               // root completed backups
    int64_t ns = 0;               // since the move started
    // descents this move, by outcome
    uint64_t tot_new = 0, tot_cached = 0, tot_terminal = 0, tot_blocked = 0;
    int inflight = 0;             // leaves queued or awaiting NN eval

    double jsd = std::numeric_limits<double>::quiet_NaN();
    int delta_12 = -1;
    float dQ12 = std::numeric_limits<float>::quiet_NaN();   // STM-POV
    int tier1_fail = -1;
    int tier2_fail = -1;
    bool would_stop = false;
    std::string reason;           // "tier1", "tier2" or ""
    std::string pick;             // the move a stop here plays, when the rules pass
    bool gap_veto = false;        // a would-stop vetoed by qmm_gap_block
    std::string rsc_argmax;

    float root_Q = 0.0f, root_Qmm = 0.0f;    // white-POV
    float root_win = 0.0f, root_draw = 0.0f, root_loss = 0.0f;
    float avg_depth = 0.0f;
    int max_depth = 0;

    std::vector<ChildDetail> children;   // visited root children, by N
    std::vector<float> rcs;              // RSC score per child, NaN if none
    int pv1_len = 0, pv2_len = 0;        // PV plies from the top-2 root children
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

struct MCTSNode {

    // tree links
    MCTSNode* parent = nullptr;

    // Move from parent->this as a packed 16-bit chess::Move. Root has NO_MOVE.
    // Kept packed: it feeds makeMove directly and only becomes a string at the
    // Python boundary, via uci_str().
    uint16_t packed_from_parent = 0;
    std::string uci_str() const {
        return packed_from_parent ? backend::Board::uci_from_packed(packed_from_parent)
                                  : std::string();
    }

    // visits (atomic so selection can bump without lock)
    std::atomic<int> N{0};

    // WDL accumulators and derived Q — all white-POV
    float p_win  = 0.0f;      // cumulative sum of win  probs backpropped through this node
    float p_draw = 0.0f;      // cumulative sum of draw probs backpropped through this node
    float p_loss = 0.0f;      // cumulative sum of loss probs backpropped through this node
    // the same win/loss sums split by the evaluated leaf: network (nt) or
    // terminal (t). Internal: only select_q reads them, to apply vscale.
    float p_win_nt = 0.0f, p_win_t = 0.0f;
    float p_loss_nt = 0.0f, p_loss_t = 0.0f;
    float W      = 0.0f;      // cumulative (win-loss)
    float Q      = 0.0f;      // W / n_done, completed-backup mean; N includes pending descents
    float Q_eff  = 0.0f;      // Q with contempt applied (white-POV)

    // PUCT's value for this node (white-POV): network results scaled by
    // vscale, terminal results at full strength, then contempt. Computed per
    // selection, never stored.
    float select_q(float vscale) const noexcept {
        if (vscale == 1.0f || n_done <= 0) return Q_eff;
        const float v = (vscale * (p_win_nt - p_loss_nt) + (p_win_t - p_loss_t)) /
                        static_cast<float>(n_done);
        return v - (Q - Q_eff);
    }
    float Qema  = 0.0f;       // EMA of Q
    float Qdelta_sign = 0.0f; // sign of last few deltas

    // completed backups; unlike N, never counts in-flight descents
    int n_done = 0;

    // Minimax value (white-POV). Reaches selection only through the qmm_
    // search params.
    // Qmm_second is an upper bound on the runner-up (stale-high is allowed).
    float Qmm = 0.0f;
    float Qmm_second = 0.0f;
    uint16_t Qmm_best_packed = 0;   // owner child's packed move
    bool Qmm_is_set = false;
    int forced_N = 0;              // visits to this node a Qmm force decided


    // visit share tracking
    int last_visit = 0;
    float visit_share = 0.025f;
    int visit_share_span = 400;
    float vs_alpha = 0.0f;
    float vs_decay = 1.0f;

    void update_visit_share(int current_visit, bool with_visit = true);

    // +1.0 if side-to-move is white, -1.0 if side-to-move is black.
    // Stored once to avoid recomputing on hot paths.
    float stm_pov = 0.0f;
    float get_stm_pov() const noexcept { return stm_pov; }

    // state indicators
    bool is_pending = false;
    bool is_inflight = false;
    bool  is_terminal = false;

    mutable std::atomic<int> performance_penalty{0};
    // Must-visit move as a packed chess::Move; 0 = none. One atomic word, so
    // the old write-in-progress state machine and its spin loop are gone.
    std::atomic<uint16_t> must_visit_packed{0};

    // First writer wins, matching the old CAS-from-empty behaviour.
    void set_must_visit_packed(uint16_t packed) noexcept {
        uint16_t expected = 0;
        must_visit_packed.compare_exchange_strong(
            expected, packed, std::memory_order_acq_rel, std::memory_order_relaxed);
    }

    // Consumes it: returns false and leaves 0 behind if there was nothing set.
    bool take_must_visit_packed(uint16_t& out) noexcept {
        out = must_visit_packed.exchange(0, std::memory_order_acq_rel);
        return out != 0;
    }

    // Qmm new-best force, a separate slot so the mate must-visit can always
    // win. Newest leader replaces a pending one.
    std::atomic<uint16_t> qmm_force_packed{0};

    // --- Priors / children ---
    // Canonical child entry: owner of optional child subtree, prior, and UCI string.
    // This is the single source-of-truth for both ordering and the prior values.
    struct ChildEntry {
        uint16_t move_idx = 0xFFFF;         // policy-space index (1858 domain); 0xFFFF = unset
        uint16_t packed_move = 0;           // chess-space; feeds makeMove with no parsing
        uint8_t sharp = 0;                  // capture + check, 0..2; set by tag_sharp_children
        std::unique_ptr<MCTSNode> child;    // nullable; lazy-instantiated child
        float prior = 0.0f;                 // fudged prior (post uniform_eps, floors, clip)
        float raw_prior = 0.0f;             // raw softmax prior (post softmax, pre fudging)

        ChildEntry() = default;
        ChildEntry(uint16_t idx, uint16_t packed, float p = 0.0f, float rp = 0.0f)
            : move_idx(idx), packed_move(packed), child(nullptr), prior(p), raw_prior(rp) {}
    };

    // Authoritative, ordered list of children.
    // - Entries may have child == nullptr (lazy creation).
    // - Order is significant: when priors are present, entries should be sorted by prior
    //   (descending). When priors are absent, expand_with_uniform_priors populates this
    //   in the deterministic order returned by board.legal_moves().
    std::vector<ChildEntry> ordered_children;

    // --- State ---
    backend::Board board;   // exact position at this node
    uint64_t zobrist = 0;   // computed lazily when the node is first selected

    bool is_expanded = false;
    bool children_have_priors = false;
    uint8_t resort_stage = 0;   // how many visit-resort thresholds this node has crossed
    bool sharp_tagged = false;  // ordered_children[].sharp has been filled in
    WDL value{};             // NN leaf WDL (white-POV); set on expansion, never updated by backprop
    int cache_misses = 0;
    int boosted_N = 0;       // visits to this node that the parent's sharp boost decided
    uint32_t queued_epoch = 0;

    // Disallow copying (because we hold unique_ptr children)
    MCTSNode(const MCTSNode&) = delete;
    MCTSNode& operator=(const MCTSNode&) = delete;
    // Allow moves (default is fine)
    MCTSNode(MCTSNode&&) noexcept = default;
    MCTSNode& operator=(MCTSNode&&) noexcept = default;

    // Constructors
    MCTSNode(const backend::Board& b,
         MCTSNode* parent_ = nullptr,
         uint16_t packed_from_parent_ = 0,
         int visit_share_span_ = 400);
    
    // Pick best child by PUCT; lazily instantiate if missing; return child ptr.
    MCTSNode* select_child_lazy_ptr(const SearchParams& p, float vscale, CollectCounts* cc);

    // Fill ordered_children[].sharp from the board. Runs once per node, the
    // first time it enters the sharp window.
    void tag_sharp_children();

    // Controller input with this node as the search root, built on first
    // call and cached. Needs the node expanded with priors; tags the
    // children's sharp flags if not yet done.
    const SearchContextFeatures& search_context_features();
    // cleared when the node becomes the root
    std::unique_ptr<SearchContextFeatures> search_context_cache;

    // safe, convenient accessors for the atomic visit counter
    int visit_count() const noexcept {
        return N.load(std::memory_order_relaxed);
    }

    // increment visits (hot path): uses relaxed ordering
    void add_visit(int delta = 1) noexcept {
        N.fetch_add(delta, std::memory_order_relaxed);
    }
};

class MCTSTree {
public:
    MCTSTree(const backend::Board& root_board,
             const SearchParams& params = SearchParams());

    // Stores p and recomputes everything derived from it: the *_on_ flags,
    // the EMA alphas and the early-stop collection start.
    void apply_params(const SearchParams& p);
    const SearchParams& params() const { return params_; }
    // the vscale selection uses right now: vscale, gated on root |Q|
    float active_vscale() const;

    // Walk with PUCT+virtual loss to a leaf
    // and return the leaf. Stores the chosen path internally for apply_result().
    MCTSNode* collect_one_leaf();

    // collects many leaves, stores in a pending queue, returns counts
    CollectResults collect_many_leaves(size_t n_new, size_t n_fastpath);

    // Expand 'node' using PriorEntry vec and apply WDL (white POV).
    void apply_result(
        MCTSNode* node,
        const std::vector<PriorEntry>& move_priors,
        WDL wdl_white_pov, bool cache=true);
    
    // Queue a leaf as pending
    uint64_t queue_pending(MCTSNode* n);
    void resolve_inflight();

    // Raw-cache misses tolerated on an inflight node before it goes back in the
    // queue for a fresh eval instead of being stranded.
    static constexpr int kMaxCacheMisses = 3;

    uint64_t requeued_after_miss = 0;

    std::vector<MCTSNode*> pop_pending_to_inflight();

    struct WorkItem {
        MCTSNode* node = nullptr;
        uint32_t epoch = 0;
    };

    uint32_t epoch() const { return tree_epoch_; }
    uint32_t tree_epoch_ = 1;

    std::vector<WorkItem> pending_nodes_;
    std::vector<WorkItem> inflight_nodes_;
    
    // Best move to play: argmax visits; returns (uci, node*)
    std::pair<std::string, const MCTSNode*> best() const;

    // Accessors
    MCTSNode* root() { return root_.get(); }
    const MCTSNode* root() const { return root_.get(); }
    
    // Add Dirichlet noise to root priors (thread-safe); uses given eps/alpha directly
    void add_root_dirichlet_noise(float eps = 0.25f, float alpha = 0.1f);
    bool advance_root(const std::string& move_uci);

    std::vector<ChildDetail> root_child_details();
    std::vector<std::pair<std::string, int>> root_child_visits() const;
    std::pair<float,int> depth_stats() const;
    std::vector<PVItem> principal_variation(int max_len = 24, const std::string& start_move = "") const;

    // top_n / min_visits < 0 take rsc_top_n / rsc_min_visits from params
    std::pair<
        std::optional<std::unordered_map<std::string, float>>,
        std::vector<ChildDetail>
    > robust_selection_criteria(int top_n = -1, int min_visits = -1);

    // base up to min(start_cap, sims_max / 2), 2 * base past it;
    // start_cap <= 0 means no cap
    int effective_mbs(int base, int start_cap = 0) const;

    // Cache key for b: zobrist salted by repetition count and halfmove bucket
    // (Board::cache_key), so a repeated position gets its own NN eval instead
    // of the first occurrence's. rep < 0 scans for it.
    uint64_t node_key(const backend::Board& b, int rep = -1) const;

    // Boost-decided selections this move, bucketed by the depth of the node
    // doing the selecting (0 = root). Last bucket collects everything deeper.
    static constexpr size_t kSharpDepths = 8;
    std::array<uint32_t, kSharpDepths> sharp_by_depth() const { return sharp_by_depth_; }

    const GapBlock& gap_block() const { return gap_block_; }

    // Tiered early-stop rule. Evaluated inside collect_many_leaves's own
    // loop (not once per Python tick), so checkins land on exact sim
    // multiples and can interrupt a mate-lock run.
    void reset_early_stop();
    bool es_tripped() const { return es_tripped_; }
    std::string es_stop_reason() const { return es_stop_reason_; }
    const std::vector<EsCheckinRow>& es_debug_rows() const { return es_debug_rows_; }

    // es_record_all snapshots this move. gather_stop_stats first adds a
    // final snapshot when the search has moved past the last check-in.
    const std::vector<CheckinSnapshot>& gather_stop_stats();
    std::optional<CheckinSnapshot> latest_checkin() const;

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
        CTRL_RULE_EXTEND = 3;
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
    // Median ns of one check-in build plus snapshot, tracking left unchanged.
    double bench_search_check_in_features(int reps);

    struct NNResult {
        float value = 0.0f;
        WDL wdl{};
        std::vector<std::pair<std::string, float>> raw_priors;
        float mass_on_legal = -1.0f;  // -1 if unavailable (raw cache evicted)
    };
    NNResult emulate_nn_result() const;


private:
    std::unique_ptr<MCTSNode> root_;
    SearchParams params_;
    std::vector<MCTSNode*> last_path_;
    std::atomic<uint64_t> orphan_nodes_{0};

    std::array<uint32_t, kSharpDepths> sharp_by_depth_{};

    GapBlock gap_block_;
    int qmm_gate_visits() const { return std::max(1, params_.qmm_gate); }
    void on_qmm_new_best(MCTSNode* n);

    bool noise_added_ = false;

    // Contempt: decided once per search from the root's Q, then held fixed.
    // The side the root says is winning fights for wins; the other seeks draws.
    float contempt_dir_     = 0.0f;  // white-POV sign of the side the root favours
    float contempt_t_       = 0.0f;  // ramp factor latched from root |Q|
    bool  contempt_latched_ = false;
    bool latch_contempt_nolock();
    void refresh_contempt_nolock();
    float contempt_q_eff(const MCTSNode* n) const;

    // EMA alpha / decay from the *_span params, set by apply_params
    float qema_a_ = 0.0f, qema_d_ = 1.0f;
    float qdelta_a_ = 0.0f, qdelta_d_ = 1.0f;

    // Tiered early-stop state (per-instance, reset each move by
    // reset_early_stop -- called from Python's advance()/reset_for_new_move())
    bool es_tripped_ = false;
    std::string es_stop_reason_;              // "", "full", "tier1", "tier2"
    int  es_last_check_sims_ = 0;
    // recording starts this early so the window is already full at sims_min
    int  es_collect_start_ = 0;
    std::vector<EsCheckinRow> es_window_;      // capped sliding window
    std::vector<EsCheckinRow> es_debug_rows_;  // uncapped, full-move history

    // es_record_all collection, reset with the early-stop state each move
    static constexpr int kSnapshotPvMax = 64;
    std::vector<CheckinSnapshot> es_snapshots_;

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
    // advances ctrl_ past one check-in; caller holds tree_mutex_ or is the
    // (lock-free) collect loop
    void commit_check_in_nolock(const LeaderStep& step);

    // Search-controller state for this search, reset by reset_early_stop.
    ControllerState ctrl_state_;
    int ctrl_next_boundary_ = CTRL_CHECK_EVERY;
    int ctrl_streak_ = 0;              // straight agreeing check-ins on one leader
    uint16_t ctrl_streak_leader_ = 0;
    int ctrl_ext_ = 0;                 // extensions used this move
    uint16_t ctrl_rejected_ = 0;       // leader at the first rejected lock
    float ctrl_pruning_restore_ = -1.0f;  // pruning_factor before an extension; -1 = untouched
    std::vector<CtrlRow> ctrl_rows_;
    CtrlSummary ctrl_sum_;
    SearchContextFeatures ctrl_context_{};
    void ctrl_check_in_nolock(int root_n);
    // a lock (or sims_max): accept, extend once, or take the emergency extension
    void ctrl_lock_nolock(uint16_t leader, float qual, float q, float d);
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
    uint64_t tot_new_ = 0, tot_cached_ = 0, tot_terminal_ = 0, tot_blocked_ = 0;
    std::chrono::steady_clock::time_point move_start_ = std::chrono::steady_clock::now();
    CheckinSnapshot take_snapshot(
        int sims,
        const std::optional<std::unordered_map<std::string, float>>& rsc,
        const std::vector<ChildDetail>& details);

    void evaluate_early_stop(int sims_done);
    // first failing condition (0 = passed)
    int tier1_check(const std::optional<std::unordered_map<std::string, float>>& rsc,
                    const std::vector<ChildDetail>& details);
    int tier2_check(const std::optional<std::unordered_map<std::string, float>>& rsc,
                    const std::vector<ChildDetail>& details);

    // Backprop WDL along path (white-POV). Updates p_win/p_draw/p_loss and recomputes Q.
    // Visit increments happen during selection-time; backprop DOES NOT modify N.
    void back_up_along_path(MCTSNode* leaf, WDL wdl);           // locks internally
    void back_up_along_path_nolock(MCTSNode* leaf, WDL wdl);    // assumes caller holds tree_mutex_

    void expand_with_uniform_priors_nolock(MCTSNode* node);
    void expand_with_uniform_priors(MCTSNode* node);
    // Expand from an already-generated movelist (skips a redundant movegen).
    void expand_with_uniform_priors(MCTSNode* node, const chess::Movelist& ml);
    void expand_with_priors(MCTSNode* node, const std::vector<PriorEntry>& priors);
    
    void filter_queues_for_new_root(MCTSNode* new_root, uint32_t new_epoch);

    std::vector<PriorEntry>
    build_priors(MCTSNode* node, const RawEntry* re, float q_stm = 0.0f) const;

    // Noise internals (no lock, caller must ensure safety)
    void apply_root_noise_nolock(float eps, float alpha);

    // Re-sort a node's children by visit count as it crosses each of
    // tree_resort_thresholds. Tiered so long searches (validation runs at high
    // sim budgets) keep the ordering fresh instead of freezing it at the first.
    void maybe_resort_by_visits(MCTSNode* node);

    // Qema / Qdelta_sign / visit_share are maintained only at root+1, so a
    // subtree promoted by advance_root arrives with none. Seed them from N, W
    // and Q, which are tracked at every depth. Must run on every reuse.
    void seed_new_root_plus_one();

    CollectCounts collect_one_leaf_tagged();

    // The ordinary 1-by-1 descent from the root.
    CollectCounts descend_and_resolve(MCTSNode* start);

    // Visits taken by descents that ended BLOCKED, given back at the end of the
    // collect_many_leaves call rather than on the spot. Releasing immediately
    // restores the exact N that produced the blocked path, and PUCT is
    // deterministic, so the next descent walks straight back into the node
    // still waiting on the NN. Queued, they act as virtual loss for the rest of
    // the call and selection moves on by itself.
    std::vector<MCTSNode*> blocked_queue_;
    void queue_blocked_path();      // queue last_path_ instead of undoing it
    void release_blocked_queue();   // give the whole queue back

    mutable std::mutex tree_mutex_;

};

// A node expanded the way a search root holds it: one child per
// (packed move, raw prior) pair and the NN WDL. For tests and benchmarks.
std::unique_ptr<MCTSNode> make_expanded_node(
    const backend::Board& b, const WDL& wdl_white_pov,
    const std::vector<std::pair<uint16_t, float>>& raw_priors);

// Median ns per root for movegen, board_features with its own movegen, and
// search_context_features (sharp flags cleared each call), over random-prior roots.
std::vector<std::pair<std::string, double>>
bench_search_context_features(const std::vector<backend::Board>& boards, int reps);
