#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <atomic>
#include <iostream>
#include <random>
#include <iomanip>
#include <cstdio>
#include "mcts.hpp"
#include "backend.hpp"
#include "cache.hpp"
#include "singleton_registry.hpp"

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}


MCTSNode::MCTSNode(
    const backend::Board& b,
    MCTSNode* parent_,
    uint16_t packed_from_parent_,
    uint64_t parent_hash)
    : parent(parent_), packed_from_parent(packed_from_parent_),
      stm_white(b.white_to_move()),
      hmc(static_cast<uint8_t>(b.halfmove_clock()))
{
    zobrist = 0ULL;

    // a sum, not a xor, so a position seen twice counts twice
    if (b.halfmove_clock() == 0) return;
    if (parent) {
        window_sum = parent->window_sum + mix64(parent_hash);
        return;
    }
    window_sum = compute_window_sum(b);
}

uint64_t MCTSNode::proof_sig() const noexcept {
    return compute_proof_sig(window_sum, hmc);
}

backend::Board MCTSTree::board_at(const MCTSNode* n) const {
    std::vector<uint16_t> moves;
    for (; n && n->parent; n = n->parent) moves.push_back(n->packed_from_parent);
    if (n != root_) throw std::runtime_error("board_at: node not in this tree");
    backend::Board b = root_board_;
    for (size_t i = moves.size(); i-- > 0;) b.push_packed(moves[i]);
    return b;
}

void MCTSTree::update_visit_share(RootChildStats& rs, int current_visit, bool with_visit) const noexcept {
    const int k = current_visit - rs.last_visit;

    if (k > 0) {
        rs.visit_share *= std::pow(vs_decay_, static_cast<float>(k));
        rs.last_visit = current_visit;
    }

    if (with_visit) {
        rs.visit_share += vs_alpha_;
        if (k <= 0) {
            rs.last_visit = current_visit;
        }
    }
}

// The visits a root child can still gain under root pruning: one further
// behind the leader than this is pruned, and the controller's lock calls it
// out of the race.
static float prune_slack(const SearchParams& p, int root_n) {
    const float remaining = std::max(10.0f, static_cast<float>(p.sims_max - root_n));
    const float denom = p.pruning_on_ ? p.pruning_factor : 1.0f;
    return remaining < 100.0f ? remaining : remaining / denom;
}

MCTSNode* MCTSNode::select_child_lazy_ptr(const SearchParams& p, float k,
                                          CollectCounts* cc, backend::Board& walk,
                                          uint8_t* pick_kind,
                                          std::vector<RootChildStats>* root_stats)
{
    if (pick_kind) *pick_kind = 0;
    if (ordered_children.empty()) return nullptr;

    const size_t n_child = ordered_children.size();

    auto get_or_create_child = [&](ChildEntry& ce) -> MCTSNode* {
        const uint64_t parent_hash = walk.hash();
        if (!walk.push_packed(ce.packed_move)) return nullptr;
        if (ce.body) return pool->body(ce.body);

        // zobrist stays 0: the tree keys the leaf after its terminal check,
        // which already counts repetitions
        const uint32_t id = pool->new_body();
        MCTSNode* ch = new (pool->body(id)) MCTSNode(walk, this, ce.packed_move, parent_hash);
        ch->pool = pool;
        ch->s = &ce.s;
        if (root_stats) {
            root_stats->emplace_back();
            root_stats->back().visit_share = 0.0f;
            ch->root_slot = static_cast<uint8_t>(root_stats->size());
        }
        ce.body = id;
        return ch;
    };

    // a proven node is selected from only as the root
    if (p.sticky_bounds) {
        const int pc = proven_child();
        if (pc >= 0) return get_or_create_child(ordered_children[pc]);
    }

    const float pov_sign = this->get_stm_pov();

    // forced visit if we found a mate. no PUCT.
    uint16_t forced_packed = 0;
    if (take_must_visit_packed(forced_packed)) {
        for (size_t i = 0; i < n_child; ++i) {
            ChildEntry& ce = ordered_children[i];
            if (ce.packed_move != forced_packed) continue;
            if (p.sticky_bounds && ce.s.is_proven() &&
                ce.s.lo() * pov_sign < 0.0f) {
                break;  // child became proven-lost; skip without forcing
            }
            ++cc->count_must_visit;
            return get_or_create_child(ce);
        }
    }

    const int parent_vis = std::max(1, this->visit_count());
    const int cap = 2 + parent_vis;
    const size_t cap_sz = std::min(n_child, static_cast<size_t>(cap));
    cc->count_skipped += n_child - cap_sz;
    
    const float parentN = static_cast<float>(parent_vis);
    const float u_scale = p.c_puct * std::sqrt(parentN);
    const float parent_q = pov_sign * this->select_q(k, p.mch_lambda);

    const bool sharp_on = p.sharp_on_ &&
                          parent_vis >= p.sharp_lo && parent_vis <= p.sharp_hi;
    if (sharp_on && !sharp_tagged) tag_sharp_children(walk.raw_board());
    const float sharp_u = u_scale * p.sharp_boost;
    const float inv_m = 1.0f / p.sharp_M;

    // winner without the boost, so a boost-decided pick can be counted
    size_t plain_idx = SIZE_MAX;
    float plain_score = -INFINITY;

    bool do_prune = p.pruning_on_ && (cap_sz == n_child) && (parent == nullptr);

    // an entry's stats only take bounds once its child exists
    auto proven_lost = [&](const ChildEntry& ce) {
        return p.sticky_bounds && ce.s.is_proven() && ce.s.lo() * pov_sign < 0.0f;
    };
    bool skipped_lost = false;

    const float budget_slack = do_prune ? prune_slack(p, parent_vis) : 0.0f;

    // init
    MCTSNode* best_child = nullptr;
    size_t best_idx = SIZE_MAX;
    float best_score = -INFINITY;

    int max_visits = -1;
    int max_visits_idx = -1;
    float prune_below = -1.0f;
    
    bool have_seen_any = false;
    int unseen_visits = parent_vis - 1;

    // make sure we're testing at least a few
    int tested = 0;

    // main puct loop. will implement pruning on the fly
    for (size_t i = 0; i < cap_sz; ++i) {
        ChildEntry& ce = ordered_children[i];
        NodeStats& cs = ce.s;
        const MCTSNode* ch = kid(ce);

        const int n_int = cs.N;
        const float n = static_cast<float>(n_int);
        unseen_visits -= n_int;
        if (proven_lost(ce)) {
            skipped_lost = true;
            continue;
        }

        if (ch) have_seen_any = true;
        tested += 1;

        // track the true max unconditionally; only gate the prune decision
        if (n_int > max_visits) {
            max_visits = n_int;
            max_visits_idx = static_cast<int>(i);
        }

        // pruning pass based on visit target and max visits encountered
        // setting a floor to make sure we dont restrict selection too much
        if (do_prune && have_seen_any && tested > 4) {
            prune_below = static_cast<float>(max_visits) - budget_slack;

            // The break skips this child too; include it in the visit bound.
            const int current_and_remaining = n_int + unseen_visits;
            if (static_cast<float>(current_and_remaining) < prune_below) {
                // child i is not evaluated either, so it counts as pruned
                cc->count_pruned += cap_sz - i;
                break;
            }
            if (n < prune_below) {
                ++cc->count_pruned;
                continue;
            }
        }
        
        // if here, we will be doing puct
        ++cc->count_puct;

        const float prior = ce.prior;
        const float q = (cs.n_done() > 0) ? (pov_sign * cs.select_q(k, p.mch_lambda))
            : (parent_q - p.fpu_reduction);
        const float u = u_scale * prior / (1.0f + n);
        float score = q + u;

        if (ce.penalty > 0) {
            score -= static_cast<float>(ce.penalty);
            --ce.penalty;
            ++cc->count_penalty;
        }

        if (sharp_on) {
            if (score > plain_score) {
                plain_score = score;
                plain_idx = i;
            }
            const uint8_t sh = cs.sharp();
            if (sh && n < p.sharp_M)
                score += sharp_u * sh * (1.0f - n * inv_m) / (1.0f + n);
        }

        if (score > best_score) {
            best_score = score;
            best_idx = i;
            best_child = const_cast<MCTSNode*>(ch);
        }
    }

    // every scanned child lost: the first one that is not, past the cap too
    if (best_idx == SIZE_MAX && skipped_lost) {
        for (size_t i = 0; i < n_child; ++i) {
            if (proven_lost(ordered_children[i])) continue;
            const MCTSNode* ch = kid(ordered_children[i]);
            best_idx = i;
            best_child = const_cast<MCTSNode*>(ch);
            break;
        }
    }

    if (best_idx == SIZE_MAX) {
        if (do_prune && max_visits_idx >= 0) {
            best_idx = static_cast<size_t>(max_visits_idx);
        } else {
            return nullptr;
        }
    }

    best_child = get_or_create_child(ordered_children[best_idx]);

    if (sharp_on && best_child && best_idx != plain_idx) {
        if (root_stats && best_child->root_slot > 0)
            ++(*root_stats)[best_child->root_slot - 1].boosted_N;
        ++cc->count_sharp;
        if (pick_kind) *pick_kind = 1;
    }

    return best_child;
}

bool MCTSNode::update_bounds() noexcept {
    if (ordered_children.empty()) return false;

    // side to move's POV; a child not yet created is unbounded
    const int sgn = stm_white ? 1 : -1;
    int best_lo = -1, best_hi = -1;
    int win_plies = std::numeric_limits<int>::max(), max_plies = -1;
    uint16_t win_move = 0, loss_move = 0;
    for (const auto& ce : ordered_children) {
        const bool made = ce.body != 0;
        const NodeStats& cs = ce.s;
        const int clo = made ? (sgn > 0 ? cs.lo() : -cs.hi()) : -1;
        const int chi = made ? (sgn > 0 ? cs.hi() : -cs.lo()) : 1;
        best_lo = std::max(best_lo, clo);
        best_hi = std::max(best_hi, chi);
        if (!made) continue;
        if (clo > 0 && cs.end_plies < win_plies) {
            win_plies = cs.end_plies;
            win_move = ce.packed_move;
        }
        if (cs.end_plies > max_plies) {
            max_plies = cs.end_plies;
            loss_move = ce.packed_move;
        }
    }

    // intersect with the held bounds, which may come from the cache
    NodeStats& st = *s;
    const int8_t nlo = std::max(st.lo(), static_cast<int8_t>(sgn > 0 ? best_lo : -best_hi));
    const int8_t nhi = std::min(st.hi(), static_cast<int8_t>(sgn > 0 ? best_hi : -best_lo));
    if (nlo > nhi) return false;

    // a win takes the shortest proven win; a loss, every child lost, the
    // longest; a held proof of the same result stands unless the children
    // prove a shorter one
    int plies = 0;
    uint16_t mv = 0;
    if (nlo == nhi && nlo != 0) {
        const bool won = sgn * nlo > 0;
        plies = std::numeric_limits<int>::max();
        if (won ? best_lo > 0 : best_hi < 0) {
            plies = 1 + (won ? win_plies : max_plies);
            mv = won ? win_move : loss_move;
        }
        if (st.is_proven() && st.lo() == nlo && proof_move && st.end_plies <= plies) {
            plies = st.end_plies;
            mv = proof_move;
        }
        if (!mv) return false;
    }
    if (nlo == st.lo() && nhi == st.hi() && plies == st.end_plies && mv == proof_move)
        return false;
    st.set_bounds(nlo, nhi);
    st.end_plies = static_cast<int16_t>(plies);
    proof_move = mv;
    return true;
}

int MCTSNode::proven_child() const noexcept {
    if (!is_proven() || s->lo() == 0 || !proof_move) return -1;
    for (size_t i = 0; i < ordered_children.size(); ++i)
        if (ordered_children[i].packed_move == proof_move) return static_cast<int>(i);
    return -1;
}

void MCTSNode::tag_sharp_children(const chess::Board& b) {
    for (auto& ce : ordered_children) {
        const chess::Move m(ce.packed_move);
        ce.s.set_sharp(static_cast<uint8_t>(b.isCapture(m)) +
                       static_cast<uint8_t>(b.givesCheck(m) != chess::CheckType::NO_CHECK));
    }
    sharp_tagged = true;
}

SearchContextFeatures MCTSNode::search_context_features(const backend::Board& board) {
    if (!sharp_tagged) tag_sharp_children(board.raw_board());
    const chess::Board& bd = board.raw_board();
    const chess::Square ksq = bd.kingSq(bd.sideToMove());

    backend::MoveCounts mc;
    mc.legal = static_cast<int>(ordered_children.size());
    float sq = 0.0f, h = 0.0f, tactical = 0.0f;
    float top[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (size_t ci = 0; ci < ordered_children.size(); ++ci) {
        const auto& ce = ordered_children[ci];
        const chess::Move m(ce.packed_move);
        const bool capture = bd.isCapture(m);
        mc.captures += capture;
        mc.checks += ce.s.sharp() - capture;
        mc.pawn_pushes += !capture
            && bd.at<chess::PieceType>(m.from()) == chess::PieceType::PAWN;
        mc.king_moves += m.from() == ksq;
        mc.en_passant += m.typeOf() == chess::Move::ENPASSANT;

        const float p = ce.raw_prior;
        sq += p * p;
        if (p > 0.0f) h -= p * std::log(p);
        if (ce.s.sharp()) tactical += p;
        if (p > top[4]) {
            int j = 4;
            for (; j > 0 && p > top[j - 1]; --j) top[j] = top[j - 1];
            top[j] = p;
        }
    }

    SearchContextFeatures f;
    const bool white = board.white_to_move();
    const WDL val = nn_wdl();
    const float w = white ? val.win : val.loss;
    const float d = val.draw;
    const float l = white ? val.loss : val.win;
    float wdl_h = 0.0f;
    for (const float x : {w, d, l})
        if (x > 0.0f) wdl_h -= x * std::log(x);
    f[0] = w;
    f[1] = d;
    f[2] = l;
    f[3] = 1.0f - wdl_h / std::log(3.0f);
    f[4] = sq > 0.0f ? std::min(1.0f / sq / 64.0f, backend::FEATURE_CLIP) : 0.0f;
    f[5] = mc.legal > 1 ? h / std::log(static_cast<float>(mc.legal)) : 0.0f;
    for (int i = 0; i < 5; ++i) f[6 + i] = top[i];
    f[11] = tactical;

    backend::BoardFeatures bf = backend::board_features(board, mc);
    backend::scale_board_features(bf);
    std::copy(bf.begin(), bf.end(), f.begin() + NUM_NN_FEATURES);
    return f;
}

void MCTSNode::relink_children() noexcept {
    for (auto& ce : ordered_children)
        if (ce.body) pool->body(ce.body)->s = &ce.s;
}

// TreePools

uint32_t TreePools::new_body() {
    const uint32_t id = next_body_++;
    const size_t block = id >> kBodyShift;
    if (block >= body_blocks_.size()) {
        body_blocks_.push_back(std::make_unique<BodyRaw[]>(kBodyBlock));
        ++body_block_allocs_;
    }
    peak_bodies_ = std::max<size_t>(peak_bodies_, next_body_ - 1);
    return id;
}

TreePools::ChildEntry* TreePools::new_run(size_t n) {
    if (n == 0) return nullptr;
    assert(n <= kSlotBlock);
    if (slot_off_ + n > kSlotBlock) {
        ++slot_block_;
        slot_off_ = 0;
    }
    if (slot_block_ >= slot_blocks_.size()) {
        slot_blocks_.push_back(std::make_unique<ChildEntry[]>(kSlotBlock));
        ++slot_block_allocs_;
    }
    ChildEntry* run = slot_blocks_[slot_block_].get() + slot_off_;
    std::fill(run, run + n, ChildEntry{});
    slot_off_ += n;
    slots_used_ += n;
    peak_slots_ = std::max(peak_slots_, slots_used_);
    return run;
}

void TreePools::reset() {
    // keep what this cycle used plus one spare block of each; free the rest
    const size_t bodies_kept = (next_body_ >> kBodyShift) + 2;
    const size_t slots_kept = slot_block_ + 2;
    while (body_blocks_.size() > bodies_kept) { body_blocks_.pop_back(); ++block_frees_; }
    while (slot_blocks_.size() > slots_kept) { slot_blocks_.pop_back(); ++block_frees_; }
    next_body_ = 1;
    slot_block_ = 0;
    slot_off_ = 0;
    slots_used_ = 0;
    ++resets_;
}

TreePools::Stats TreePools::stats() const noexcept {
    Stats st;
    st.bodies_used = next_body_ - 1;
    st.slots_used = slots_used_;
    st.body_blocks = body_blocks_.size();
    st.slot_blocks = slot_blocks_.size();
    st.peak_bodies = peak_bodies_;
    st.peak_slots = peak_slots_;
    st.body_block_allocs = body_block_allocs_;
    st.slot_block_allocs = slot_block_allocs_;
    st.block_frees = block_frees_;
    st.resets = resets_;
    return st;
}

// MCTSTree
// mcts.cpp (constructor)
MCTSTree::MCTSTree(const backend::Board& root_board, const SearchParams& params)
{
    apply_params(params);
    make_root(root_board);
    walk_ = root_board;
}

void MCTSTree::make_root(const backend::Board& b) {
    root_stats_ = NodeStats{};
    root_child_stats_.clear();
    root_ = new (pools_.body(pools_.new_body()))
        MCTSNode(b, nullptr, uint16_t(0));
    root_->pool = &pools_;
    root_->s = &root_stats_;
    root_->zobrist = node_key(b);
    root_board_ = b;
}

// MCTS_WALK_CHECK: the walk board is back at the root after every descent
#if !defined(NDEBUG) && !defined(MCTS_WALK_CHECK)
#define MCTS_WALK_CHECK
#endif

void MCTSTree::check_walk() const {
#ifdef MCTS_WALK_CHECK
    const backend::Board& r = root_board();
    if (walk_.hash() != r.hash() || walk_.history_size() != r.history_size() ||
        walk_.last_move() != r.last_move() ||
        walk_.game_ply() != r.game_ply() || walk_.halfmove_clock() != r.halfmove_clock() ||
        walk_.raw_board().prevStatesSize() != r.raw_board().prevStatesSize())
        throw std::logic_error("walk board did not return to the root");
#endif
}

void MCTSTree::apply_params(const SearchParams& p) {
    if (!(p.sharp_M > 0.0f))
        throw std::invalid_argument("search params: sharp_M must be > 0");
    if (p.scout_nodes < 0 || p.scout_plies < 0 || p.scout_time_us < 0)
        throw std::invalid_argument(
            "search params: scout_nodes, scout_plies and scout_time_us must be >= 0");
    if (p.cache_priors_start < 0)
        throw std::invalid_argument("search params: cache_priors_start must be >= 0");
    if (p.ctrl_enable) {
        if (!controller_model())
            throw std::invalid_argument(
                "search params: ctrl_enable needs a model; call load_search_controller first");
        if (!controller_two_head())
            throw std::invalid_argument(
                "search params: the controller rules need a two-head model (stability)");
        if (p.ctrl_agree_consec < 1 || p.ctrl_min_stop < 1 ||
            p.ctrl_ext_sims < 0 || p.ctrl_ext_rebuilds < 0 ||
            p.ctrl_rebuild_deadline < 0)
            throw std::invalid_argument(
                "search params: ctrl_agree_consec and ctrl_min_stop must be >= 1, "
                "ctrl_ext_sims, ctrl_ext_rebuilds and "
                "ctrl_rebuild_deadline >= 0");
    }

    const bool contempt_changed =
        p.contempt_zero_q != params_.contempt_zero_q ||
        p.contempt_full_q != params_.contempt_full_q ||
        p.contempt_fight_c != params_.contempt_fight_c ||
        p.contempt_min_completed != params_.contempt_min_completed;

    params_ = p;
    SearchParams& q = params_;
    q.mch_lambda = clampf(q.mch_lambda, 0.0f, 1.0f);
    if (q.ctrl_enable) {
        // the stop-or-extend call happens at a check-in, so sims_max is a
        // whole number of them, and never under the earliest stop
        const int step = CTRL_CHECK_EVERY;
        q.sims_max = std::max(q.ctrl_min_stop, (q.sims_max + step - 1) / step * step);
    }
    q.noise_on_ = q.dirichlet_eps > 0.0f && q.dirichlet_alpha > 0.0f;
    q.sharp_on_ = q.sharp_boost > 0.0f;
    q.contempt_on_ = q.contempt_fight_c > 0.0f;
    q.pruning_on_ = q.pruning_factor > 0.0f;
    q.descent_cap_on_ = q.tree_descent_cap > 0;
    q.scout_on_ = q.scout_plies > 0;

    qema_a_ = 2.0f / (q.qema_span + 1.0f);
    qema_d_ = 1.0f - qema_a_;
    qdelta_a_ = 2.0f / (q.qdelta_span + 1.0f);
    qdelta_d_ = 1.0f - qdelta_a_;
    const int vs_span = std::max(1, q.recent_visits_span);
    vs_alpha_ = 2.0f / (static_cast<float>(vs_span) + 1.0f);
    vs_decay_ = 1.0f - vs_alpha_;

    if (contempt_changed && root_) latch_contempt();

    // A raised sims_max resumes a search that stopped "full"
    const int root_n = root_ ? root_->visit_count() : 0;
    if (es_tripped_ && es_stop_reason_ == "full" && root_n < q.sims_max) {
        es_tripped_ = false;
        es_stop_reason_.clear();
    }
}

// Internal variant of collect_one_leaf that reports reason
CollectCounts MCTSTree::collect_one_leaf_tagged() {
    const CollectCounts cc = descend_and_resolve(root_);
    check_walk();
    return cc;
}

// The ordinary 1-by-1 descent from `start`, which is always the root.
CollectCounts MCTSTree::descend_and_resolve(MCTSNode* start) {
    CollectCounts cc;              // per-descent counters (starts zero)
    const float k = contempt_k();

    last_path_.clear();
    last_path_kind_.clear();
    if (last_path_.capacity() < 64) {
        last_path_.reserve(64);
        last_path_kind_.reserve(64);
    }

    // walk_ follows the descent; undo takes it back to the root on return
    WalkUndo undo{walk_, 0, &root_board_};
    enc_leaf_ = nullptr;

    // push start and mark a visit atomically
    MCTSNode* node = start;
    last_path_.push_back(node);
    last_path_kind_.push_back(0);
    node->add_visit();
    maybe_resort_by_visits(node);

    uint32_t cur_epoch = tree_epoch_;

    // descend while expanded and has children; with sticky_bounds a proven
    // node below the start is an exact leaf
    const bool sticky = params_.sticky_bounds;
    while (node->is_expanded && !node->ordered_children.empty() &&
           !(sticky && node != start && node->is_proven())) {
        // If this node is expanded but still missing real priors, it may be an
        // orphan from an epoch bump. Requeue to rescue. (basically never happens)
        if (!node->children_have_priors && node->queued_epoch != cur_epoch) {
            if (!node->is_pending && !node->is_inflight){
                queue_pending(node);
            }
        }

        // No priors yet: give back the path's visits and stop; the caller
        // breaks collection
        if (!node->children_have_priors) {
            undo_blocked_path();
            cc.count_blocked = 1;
            cc.tag = CollectTag::BLOCKED;
            cc.leaf = node;
            return cc;
        }

        // pass &cc so select_child_lazy_ptr increments count_puct
        const uint32_t sharp_before = cc.count_sharp;
        uint8_t pick_kind = 0;
        MCTSNode* child = node->select_child_lazy_ptr(
            params_, k, &cc, walk_, &pick_kind,
            node == root_ ? &root_child_stats_ : nullptr);
        if (cc.count_sharp != sharp_before)
            ++sharp_by_depth_[std::min(last_path_.size() - 1, kSharpDepths - 1)];

        // Selection failed on a node that is expanded and has children, so it
        // does not need expanding. Breaking here would fall through to
        // expand_*, which clears ordered_children and destroys the instantiated
        // subtree while pending_/inflight_ still hold raw pointers into it.
        // Causes seen: every child scoring NaN (NaN comparisons are false, so
        // best_idx never gets set) and push_uci failing in get_or_create_child.
        if (!child) {
            undo_blocked_path();
            cc.count_blocked = 1;
            cc.tag = CollectTag::BLOCKED;
            cc.leaf = node;
            return cc;
        }

        ++undo.n;
        node = child;
        last_path_.push_back(node);
        last_path_kind_.push_back(pick_kind);
        // increment visit for this node immediately (psuedo virtual loss)
        node->add_visit();
        maybe_resort_by_visits(node);
    }

    // set leaf pointer for the caller. last_path_ holds root..leaf, so depth is
    // one less than its size.
    cc.leaf = node;
    cc.depth = static_cast<uint32_t>(last_path_.size() - 1);

    // IMPORTANT terminal checks must go first to catch draws (3fold, 50move)
    // Known terminal — node's nn_wdl and nn_mch hold exact terminal values
    if (node->is_terminal) {
        cc.tag = CollectTag::TERMINAL;
        back_up_along_path(node, node->nn_wdl(), node->nn_mch_val());
        return cc;
    }

    // Proven: backs up its exact result (both WDL and MCH) like a terminal
    if (sticky && node->is_proven()) {
        cc.tag = CollectTag::TERMINAL;
        back_up_along_path(node, node->proven_wdl(), node->proven_mch());
        return cc;
    }

    // Fresh terminal? catches repetition draws and similar.
    // One movegen here; on a priors-cache miss the movelist is reused for
    // expansion below instead of generating a second time.
    backend::TerminalOrMoves tom = walk_.terminal_or_legal_moves();
    if (tom.terminal_value) {
        node->is_terminal = true;
        node->is_expanded = true;
        const float tv_f = *tom.terminal_value;
        WDL twdl;
        float tmch = 0.0f;
        if (tv_f > 0.0f)       { twdl = WDL{1.0f, 0.0f, 0.0f}; tmch =  1.0f; }
        else if (tv_f < 0.0f)  { twdl = WDL{0.0f, 0.0f, 1.0f}; tmch = -1.0f; }
        else                   { twdl = WDL{0.0f, 1.0f, 0.0f}; tmch =  0.0f; }
        node->set_nn_wdl(twdl);
        node->set_nn_mch(tmch);
        if (node->root_slot > 0) root_stats_of(node).Qema = tv_f;
        const int8_t tb = static_cast<int8_t>(tv_f > 0.0f ? 1 : tv_f < 0.0f ? -1 : 0);
        node->s->set_bounds(tb, tb);
        node->s->end_plies = 0;
        cc.tag = CollectTag::TERMINAL;
        back_up_along_path(node, twdl, tmch);
        return cc;
    }
    
    uint64_t key = node->zobrist;
    if (key == 0) {
        key = node_key(walk_, tom.rep);
        node->zobrist = key;
    }

    // Below root with sticky_bounds, check MateTT before FlatCache so an
    // already-proven node never wastes TreePools child slots.
    const MateTTEntry* tte_pre = nullptr;
    if (sticky && node != start) {
        tte_pre = load_bounds(node, key);
        if (node->is_proven()) {
            const WDL pw = node->proven_wdl();
            const float pm = node->proven_mch();
            if (node->root_slot > 0) {
                node->set_nn_wdl(pw);
                node->set_nn_mch(pm);
                root_stats_of(node).Qema = pw.win - pw.loss;
            }
            cc.tag = CollectTag::TERMINAL;
            back_up_along_path(node, pw, pm);
            return cc;
        }
    }

    // Try priors cache fast-path; an entry that does not match this
    // position's legal moves is treated as a miss
    const FlatEntry* pe = priors_cache().lookup(key);
    if (pe && expand_from_cache(node, *pe, tom.moves, key)) {
        const MateTTEntry* tte = tte_pre ? tte_pre : load_bounds(node, key);
        scout_leaf(node, key, walk_, scout_limits(), tte);

        if (node == root_ && params_.noise_on_ && !noise_added_) {
            apply_root_noise(params_.dirichlet_eps, params_.dirichlet_alpha);
            noise_added_ = true;
        }

        // N was already incremented during descent; just backprop the cached
        // value, or with sticky_bounds the exact result of a proven entry.
        const WDL nn_wdl = pe->nn_wdl();
        const float nn_mch = pe->nn_mch_val();
        node->set_nn_wdl(nn_wdl);
        node->set_nn_mch(nn_mch);
        const bool proven_override = sticky && node->is_proven();
        const WDL bu_wdl = proven_override ? node->proven_wdl() : nn_wdl;
        const float bu_mch = proven_override ? node->proven_mch() : nn_mch;
        if (node->root_slot > 0) root_stats_of(node).Qema = bu_wdl.win - bu_wdl.loss;
        back_up_along_path(node, bu_wdl, bu_mch);

        cc.tag = CollectTag::CACHED;
        return cc;
    }

    // if here we need to expand. reuse the movelist from the terminal check.
    expand_with_uniform_priors(node, walk_, tom.moves);
    const MateTTEntry* tte = tte_pre ? tte_pre : load_bounds(node, key);
    scout_leaf(node, key, walk_, scout_limits(), tte);

    // with sticky_bounds a proven leaf below the root is exact:
    // it backs up like a terminal and skips the network
    if (sticky && node != start && node->is_proven()) {
        const WDL pw = node->proven_wdl();
        const float pm = node->proven_mch();
        if (node->root_slot > 0) {
            node->set_nn_wdl(pw);
            node->set_nn_mch(pm);
            root_stats_of(node).Qema = pw.win - pw.loss;
        }
        cc.tag = CollectTag::TERMINAL;
        back_up_along_path(node, pw, pm);
        return cc;
    }

    // Raw cache fast-path (preds already exist; resolve immediately).
    const RawEntry* re = raw_policy_cache().lookup(key);
    if (re && re->has_wdl) {
        // STM flip: raw cache holds STM-POV; flip to white-POV for black nodes
        WDL wdl_white_pov = re->wdl;
        if (!node->stm_white) std::swap(wdl_white_pov.win, wdl_white_pov.loss);
        const float mch_white_pov = node->get_stm_pov() * clampf(re->mch, -1.0f, 1.0f);

        apply_result(node, build_priors(node, re), wdl_white_pov, /*cache=*/true, mch_white_pov);

        node->is_pending = false;
        node->is_inflight = false;
        cc.tag = CollectTag::CACHED;
        return cc;
    }

    // if here, needs full preds, send to GPU. walk_ is at the leaf, so its
    // history tokens are written now for the batch gather.
    cc.tag = CollectTag::NEW_LEAF;
    if (!node->is_pending && enc_kind_ == backend::ENC_XC0H) {
        constexpr size_t w = backend::HISTORY_WIDTH;
        enc_leaf_row_ = static_cast<int32_t>(enc_rows_.size() / w);
        enc_rows_.resize(enc_rows_.size() + w);
        backend::history_tokens_inplace(walk_, enc_rows_.data() + enc_leaf_row_ * w);
        enc_leaf_ = node;
    } else if (!node->is_pending && enc_kind_ != backend::ENC_NONE) {
        const size_t w = leaf_row_width();
        enc_leaf_row_ = static_cast<int32_t>(enc_rows_.size() / w);
        enc_rows_.resize(enc_rows_.size() + w);
        backend::encode_leaf_row(enc_kind_, walk_, enc_rows_.data() + enc_leaf_row_ * w);
        enc_leaf_ = node;
    }
    return cc;
}

// A blocked descent gives back the visits (and boost counts) it took on its path.
void MCTSTree::undo_blocked_path() {
    for (size_t i = 0; i < last_path_.size(); ++i) {
        MCTSNode* n = last_path_[i];
        n->add_visit(-1);
        if (last_path_kind_[i] == 1 && n->root_slot > 0) --root_stats_of(n).boosted_N;
    }
    last_path_.clear();
    last_path_kind_.clear();
}

// Backwards-compatible single collect_one_leaf wrapper (keeps old signature)
MCTSNode* MCTSTree::collect_one_leaf() {
    CollectCounts cc = collect_one_leaf_tagged();
    return cc.leaf;
}

// collect_many_leaves: collect up to `n_new` new leaves (non-terminal,
// non-cached) and stop early if we've applied `n_fastpath` fast-path results
// (cached OR terminal). This method fills pending_nodes_
CollectResults MCTSTree::collect_many_leaves(size_t n_new, size_t n_fastpath) {
    if (es_tripped_) return CollectResults{};  // zero work, zero descents

    size_t new_count = 0;
    size_t cached_count = 0;
    size_t terminal_count = 0;
    size_t proven_count = 0;

    uint64_t total_must_visit = 0;
    uint64_t total_blocked = 0;

    uint64_t total_skipped = 0;
    uint64_t total_pruned = 0;

    uint64_t total_puct = 0;
    uint64_t total_penalty = 0;

    uint64_t total_depth = 0;
    uint64_t total_sharp = 0;
    const ScoutStats scout0 = scout_stats_;
    batch_scout_max_ply_ = 0;

    size_t attempts = 0;
    const size_t descent_cap = params_.descent_cap_on_
        ? static_cast<size_t>(params_.tree_descent_cap) : SIZE_MAX;

    // not_done is a u8: never more in flight than it can count
    while ((new_count < n_new) &&
           (n_fastpath == 0 || (cached_count + terminal_count) < n_fastpath) &&
           (attempts < descent_cap) && root_->s->not_done < kMaxInFlight) {

        // one descent; cc carries per-descent telemetry + tag + leaf pointer
        CollectCounts cc = collect_one_leaf_tagged();
        ++attempts;

        // roll up per-descent counters into batch totals
        total_must_visit += cc.count_must_visit;
        total_blocked += cc.count_blocked;

        total_skipped += cc.count_skipped;
        total_pruned += cc.count_pruned;

        total_puct += cc.count_puct;
        total_penalty += cc.count_penalty;

        total_depth += cc.depth;
        total_sharp += cc.count_sharp;

        // leaf can be null if we hit an unexpected stop condition
        MCTSNode* node = cc.leaf;
        CollectTag tag = cc.tag;

        if (!node) break;

        // Once root is mate-proven (win or loss), stop as soon as proof_move
        // leads in visits (takes <1ms of 1-ply TERMINAL hits if discovered late),
        // keeping best(), details[0], and raw_visits in sync.
        const int proven_pc = (params_.sticky_bounds && root_->is_proven())
            ? root_->proven_child() : -1;
        if (proven_pc >= 0) {
            const auto& kids = root_->ordered_children;
            const int pc_n = static_cast<int>(kids[proven_pc].s.N);
            bool leads = true;
            for (size_t i = 0; i < kids.size(); ++i) {
                if (static_cast<int>(i) != proven_pc &&
                    static_cast<int>(kids[i].s.N) >= pc_n) {
                    leads = false;
                    break;
                }
            }
            if (leads || root_->visit_count() >= params_.sims_max) {
                es_tripped_ = true;
                es_stop_reason_ = "proven";
            }
        } else if (params_.sticky_bounds && !es_tripped_ && root_->ordered_children.size() >= 2) {
            // Only-1-survivor stop: if all legal moves except one are proven-lost,
            // stop once that single surviving move leads in visits.
            const auto& kids = root_->ordered_children;
            const float root_pov = root_->get_stm_pov();
            int surv_idx = -1;
            int n_lost = 0;
            for (size_t i = 0; i < kids.size(); ++i) {
                if (kids[i].s.is_proven() && kids[i].s.lo() * root_pov < 0.0f) {
                    ++n_lost;
                } else {
                    surv_idx = static_cast<int>(i);
                }
            }
            if (n_lost == static_cast<int>(kids.size()) - 1 && surv_idx >= 0) {
                const int surv_n = static_cast<int>(kids[surv_idx].s.N);
                bool leads = true;
                for (size_t i = 0; i < kids.size(); ++i) {
                    if (static_cast<int>(i) != surv_idx &&
                        static_cast<int>(kids[i].s.N) >= surv_n) {
                        leads = false;
                        break;
                    }
                }
                if (leads || root_->visit_count() >= params_.sims_max) {
                    es_tripped_ = true;
                    es_stop_reason_ = "only_survivor";
                }
            }
        }

        // checked every descent (not once per Python tick), so this lands
        // on exact sim counts even through a mate-lock TERMINAL run
        bool at_check_in = false;
        if (!es_tripped_ && proven_pc < 0 && tag != CollectTag::BLOCKED && params_.ctrl_enable) {
            // sims_max is a whole number of check-ins, so the check-in at
            // sims_max makes the stop-or-extend call; the budget check is a
            // backstop
            const int root_n = root_->visit_count();
            if (root_n >= ctrl_next_boundary_) {
                ctrl_next_boundary_ += CTRL_CHECK_EVERY;
                ctrl_check_in(root_n);
                at_check_in = true;
            }
            if (!es_tripped_ && root_n >= params_.sims_max) {
                es_tripped_ = true;
                es_stop_reason_ = "full";
            }
        } else if (tag != CollectTag::BLOCKED) {
            if (root_->visit_count() >= params_.sims_max) {
                es_tripped_ = true;
                es_stop_reason_ = "full";
            }
        }

        // NEW_LEAF: queued for NN eval; CACHED/TERMINAL count toward fastpath
        if (tag == CollectTag::NEW_LEAF) {
            this->queue_pending(node);
            ++new_count;
        } else if (tag == CollectTag::CACHED) {
            ++cached_count;
        } else if (tag == CollectTag::TERMINAL) {
            ++terminal_count;
            if (!node->is_terminal) ++proven_count;
        } else if (tag == CollectTag::BLOCKED) {
            break;
        }

        if (es_tripped_) break;   // exits mid-mate-lock-run if needed
        if (at_check_in && params_.checkin_break) break;
    }

    // pack totals into a POD result for pybind return
    CollectResults res;
    res.count_new = new_count;
    res.count_cached = cached_count;
    res.count_terminal = terminal_count;
    res.count_proven = proven_count;

    res.total_must_visit = total_must_visit;
    res.total_blocked = total_blocked;

    res.total_skipped = total_skipped;
    res.total_pruned = total_pruned;

    res.total_puct = total_puct;
    res.total_penalty = total_penalty;

    res.total_depth = total_depth;
    res.total_sharp = total_sharp;
    res.total_scout = scout_stats_.calls - scout0.calls;
    res.total_scout_us = static_cast<uint64_t>(scout_stats_.us - scout0.us);
    res.total_scout_found = scout_stats_.wins + scout_stats_.losses -
                            scout0.wins - scout0.losses;
    res.total_scout_nodes = scout_stats_.nodes - scout0.nodes;
    res.total_scout_depth = scout_stats_.depth_sum - scout0.depth_sum;
    res.total_scout_hit_ply = scout_stats_.hit_ply_sum - scout0.hit_ply_sum;
    res.max_scout_hit_ply = batch_scout_max_ply_;

    return res;
}

void MCTSTree::apply_result(
    MCTSNode* node,
    const std::vector<PriorEntry>& move_priors,
    WDL wdl_white_pov,
    bool cache,
    float mch_white_pov
) {
    if (!node) return;

    const size_t n = node->ordered_children.size();
    assert(n <= 256);

    // move_priors and ordered_children are both in movegen order --
    // direct indexed assignment, no map needed. Capture move_sig before sorting.
    uint16_t movegen_packed[256];
    for (size_t i = 0; i < n; ++i) {
        movegen_packed[i] = node->ordered_children[i].packed_move;
        node->ordered_children[i].raw_prior = move_priors[i].raw_prior;
    }
    const uint16_t move_sig = flat_move_list_sig(movegen_packed, static_cast<int>(n));
    set_search_priors(node->ordered_children.begin(), n);

    // stable-sort in-place by search prior descending; the priors-cache write
    // below stores the legal-move indexes and raw priors in the same order.
    uint16_t perm[256];
    for (size_t i = 0; i < n; ++i) perm[i] = static_cast<uint16_t>(i);
    std::stable_sort(perm, perm + n, [&](uint16_t a, uint16_t b) {
        return node->ordered_children[a].prior > node->ordered_children[b].prior;
    });
    uint8_t slot_idxs[256];
    float raw_sorted[256];
    for (size_t i = 0; i < n; ++i) {
        slot_idxs[i] = static_cast<uint8_t>(perm[i]);
        raw_sorted[i] = float(node->ordered_children[perm[i]].raw_prior);
    }
    bool done[256] = {};
    for (size_t i = 0; i < n; ++i) {
        if (done[i] || perm[i] == i) continue;
        const MCTSNode::ChildEntry held = node->ordered_children[i];
        size_t j = i;
        while (true) {
            done[j] = true;
            const size_t k = perm[j];
            if (k == i) {
                node->ordered_children[j] = held;
                break;
            }
            node->ordered_children[j] = node->ordered_children[k];
            j = k;
        }
    }
    node->relink_children();

    // rounded as the cache stores it, so a later cache hit matches exactly
    wdl_white_pov = round_f16(wdl_white_pov);
    mch_white_pov = float(f16(clampf(mch_white_pov, -1.0f, 1.0f)));
    node->children_have_priors = true;
    const float q = wdl_white_pov.win - wdl_white_pov.loss;
    node->set_nn_wdl(wdl_white_pov);
    node->set_nn_mch(mch_white_pov);
    if (node->root_slot > 0) root_stats_of(node).Qema = q;

    if (cache) {
        uint64_t key = (node->zobrist != 0) ? node->zobrist : node_key(board_at(node));
        priors_cache().insert(key, wdl_white_pov, mch_white_pov, move_sig,
                              slot_idxs, raw_sorted, static_cast<int>(n));
    }

    // auto-apply Dirichlet noise when root gets its first priors (after cache write)
    if (node == root_ && params_.noise_on_ && !noise_added_) {
        apply_root_noise(params_.dirichlet_eps, params_.dirichlet_alpha);
        noise_added_ = true;
    }

    const bool proven_override = params_.sticky_bounds && node->is_proven();
    back_up_along_path(node,
                       proven_override ? node->proven_wdl() : wdl_white_pov,
                       proven_override ? node->proven_mch() : mch_white_pov);
}

// Accumulates W_sum, M_sum, and D along the path to root.
void MCTSTree::back_up_along_path(MCTSNode* leaf, WDL wdl, float mch_white) {
    if (!leaf) return;

    const bool is_terminal = leaf->is_terminal ||
                             (params_.sticky_bounds && leaf->is_proven());
    bool bounds_live = leaf->is_proven();
    const float v_scalar = wdl.win - wdl.loss;
    MCTSNode* last = nullptr;

    for (MCTSNode* n = leaf; n; n = n->parent) {
        MCTSNode* prev = last;   // the child just finalised, null at the leaf
        last = n;

        // WDL + MCH accumulation always happens, including at root.
        // Capture q_pre before the update for Qdelta_sign below.
        const float q_pre = n->s->Q();
        n->s->D     += wdl.draw;
        n->s->W_sum += v_scalar;
        n->s->M_sum += mch_white;
        assert(n->s->not_done > 0);
        --n->s->not_done;
        if (params_.cache_priors_start > 0) maybe_update_cache_priors(n);
        if (prev && bounds_live) {
            bounds_live = n->update_bounds();
            if (bounds_live && n->zobrist)
                mate_tt().store_bounds(n->zobrist, n->proof_sig(), n->s->lo(),
                                       n->s->hi(), n->s->end_plies, n->proof_move);
        }

        if (n == root_ && !contempt_latched_) latch_contempt();

        MCTSNode* p = n->parent;
        if (!p) continue;  // root: skip parent-dependent updates

        const float pov = p->get_stm_pov();

        // Only root+1 carries these: ChildDetail and controller check-ins read
        // root's children. Crediting visit_share here rather than at selection
        // makes the unit one delivered visit, so a BLOCKED descent credits nothing.
        if (p == root_ && n->root_slot > 0) {
            RootChildStats& rs = root_stats_of(n);
            const float s = ((v_scalar > q_pre) - (v_scalar < q_pre)) * pov;
            rs.Qdelta_sign = rs.Qdelta_sign * qdelta_d_ + qdelta_a_ * s;
            rs.Qema = rs.Qema * qema_d_ + qema_a_ * v_scalar;
            update_visit_share(rs, p->visit_count() - 1, true);
        }

        if (is_terminal && params_.mate_lock) {
            const bool stm_wins = (pov * v_scalar > 0.0f);
            if (stm_wins) {
                p->set_must_visit_packed(n->packed_from_parent);
            } else if (v_scalar != 0.0f) {
                uint8_t& pen = n->entry_in_parent().penalty;
                if (pen < 255) ++pen;
            }
        }
    }

    if (last != root_) {
        std::fprintf(stderr,
            "[MCTS] backprop chain did not end at root: leaf_uci=%s last_uci=%s\n",
            leaf->uci_str().c_str(),
            last ? last->uci_str().c_str() : "<null>"
        );
    }
}

// An override is also written when the pack's deviations sum past this.
constexpr float CACHE_PRIORS_PACK = 0.5f;

// At cache_priors_start S, 2S, 4S and, from S on, every 100 completed
// backups to 1000, every 200 to 2000 and every 400 after, a node with at least FLAT_TOP visited moves takes its
// pack: the visited moves furthest from their raw priors by visit share.
// When its most-visited move differs from its top raw prior, or the pack's
// deviations sum past CACHE_PRIORS_PACK, the cache entry takes the pack's
// legal-move indexes and visit shares; otherwise an override set earlier is cleared.
// Either way only from more backups than the entry's last write or clear.
void MCTSTree::maybe_update_cache_priors(MCTSNode* n) {
    const int nd = n->s->n_done();
    const int s = params_.cache_priors_start;
    const int step = nd <= 1000 ? 100 : nd <= 2000 ? 200 : 400;
    const bool due = nd == s || nd == 2 * s || nd == 4 * s ||
                     (nd >= s && nd % step == 0);
    if (!due) return;
    if (n->is_terminal || n->is_proven() || n->zobrist == 0) return;
    if (!n->children_have_priors || n->ordered_children.size() < 2) return;
    ++cache_priors_checks_;
    const FlatEntry* e = priors_cache().peek(n->zobrist);
    if (!e || e->n_stored == 0) return;
    const uint16_t n16 = static_cast<uint16_t>(std::min(nd, int{UINT16_MAX}));
    if (n16 <= e->prior_n) return;

    // Regenerate movegen order (rare: only at checkpoints) to map packed moves
    // to their uint8_t legal-move index in FlatEntry.
    const backend::Board nb = board_at(n);
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, nb.raw_board());
    const int n_legal = static_cast<int>(ml.size());
    if (e->n_legal != n_legal || e->slot_idx[0] >= n_legal) return;
    uint16_t raw_moves[256];
    for (int i = 0; i < n_legal; ++i) raw_moves[i] = ml[i].move();
    if (e->move_sig != flat_move_list_sig(raw_moves, n_legal)) return;

    const uint16_t raw_top = raw_moves[e->slot_idx[0]];
    int raw_top_n = -1, top_n = 0, total = 0, visited = 0;
    const auto& kids = n->ordered_children;
    for (size_t i = 0; i < kids.size(); ++i) {
        const int v = kids[i].s.n_done();
        total += v;
        top_n = std::max(top_n, v);
        if (v > 0) ++visited;
        if (kids[i].packed_move == raw_top) raw_top_n = v;
    }
    if (visited < FLAT_TOP) return;

    int idx[FLAT_TOP];
    float dev[FLAT_TOP];
    int k = 0;
    for (size_t i = 0; i < kids.size(); ++i) {
        const int v = kids[i].s.n_done();
        if (v == 0) continue;
        const float d = std::abs(v / static_cast<float>(total) -
                                 float(kids[i].raw_prior));
        // insertion into the pack by deviation, first seen wins ties
        int j = std::min(k, FLAT_TOP - 1);
        if (k == FLAT_TOP && d <= dev[j]) continue;
        while (j > 0 && dev[j - 1] < d) {
            idx[j] = idx[j - 1];
            dev[j] = dev[j - 1];
            --j;
        }
        idx[j] = static_cast<int>(i);
        dev[j] = d;
        if (k < FLAT_TOP) ++k;
    }
    float pack = 0.0f;
    for (int j = 0; j < k; ++j) pack += dev[j];

    BlendResult r;
    if (raw_top_n >= top_n && pack <= CACHE_PRIORS_PACK) {
        const bool had = e->has_override();
        r = priors_cache().update_priors(n->zobrist, nd, nullptr, nullptr, 0);
        if (had && r == BlendResult::WRITTEN) ++cache_priors_clears_;
        return;
    }
    uint8_t move_idxs[FLAT_TOP];
    float shares[FLAT_TOP];
    int out_k = 0;
    for (int j = 0; j < k; ++j) {
        const uint16_t pm = kids[idx[j]].packed_move;
        int found = -1;
        for (int m = 0; m < n_legal; ++m) {
            if (ml[m].move() == pm) { found = m; break; }
        }
        if (found < 0) continue;
        move_idxs[out_k] = static_cast<uint8_t>(found);
        shares[out_k] = kids[idx[j]].s.n_done() / static_cast<float>(total);
        ++out_k;
    }
    r = priors_cache().update_priors(n->zobrist, nd, move_idxs, shares, out_k);
    if (r == BlendResult::WRITTEN) ++cache_priors_writes_;
}

// pairs are (packed_move, policy_idx) in movegen order
// A fresh run of n entries for node's children; a run it held before is left
// dead in the pool.
static MCTSNode::ChildEntry* new_children(MCTSNode* node, size_t n) {
    node->ordered_children = {};
    if (n == 0) return nullptr;
    MCTSNode::ChildEntry* run = node->pool->new_run(n);
    node->ordered_children = {run, static_cast<uint16_t>(n)};
    return run;
}

static void fill_uniform_children(
    MCTSNode* node, const std::vector<std::pair<uint16_t, uint16_t>>& pairs) {
    const size_t n = pairs.size();
    MCTSNode::ChildEntry* run = new_children(node, n);
    if (n == 0) {
        node->is_expanded = false;
        return;
    }

    const float u = 1.0f / static_cast<float>(n);
    for (size_t i = 0; i < n; ++i) {
        run[i].packed_move = pairs[i].first;
        run[i].prior = u;
    }

    node->is_expanded = true;
    node->children_have_priors = false;
}

void MCTSTree::expand_with_uniform_priors(MCTSNode* node, const backend::Board& b) {
    if (!node) return;
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, b.raw_board());
    fill_uniform_children(node, b.packed_pairs_from_moves(ml));
}

void MCTSTree::expand_with_uniform_priors(MCTSNode* node, const backend::Board& b,
                                          const chess::Movelist& ml) {
    if (!node) return;
    fill_uniform_children(node, b.packed_pairs_from_moves(ml));
}

// The override's blend weight, by the n its top shares were written at,
// against cache_priors_start s.
static float cache_priors_weight(int n, int s) {
    return n >= 4 * s ? 0.5f : n >= 2 * s ? 0.33f : 0.25f;
}

// The raw priors blended toward the search's composite: the entry's pack
// moves at their visit shares, every other move at its raw prior scaled to
// the rest of the visits. The raw priors themselves are left as they are.
static void cache_priors_base(const FlatEntry& e, const MCTSNode::ChildEntry* run,
                              const uint8_t* run_idx, int n, int start, float* out) {
    float comp[256];
    bool top[256];
    float shares = 0.0f;
    for (int j = 0; j < FLAT_TOP && e.top_idx[j] != FLAT_EMPTY_IDX; ++j)
        shares += e.top_shares[j] / 255.0f;
    float rest_raw = 0.0f;
    int n_rest = 0;
    for (int i = 0; i < n; ++i) {
        top[i] = false;
        for (int j = 0; j < FLAT_TOP && e.top_idx[j] != FLAT_EMPTY_IDX; ++j) {
            if (run_idx[i] == e.top_idx[j]) {
                comp[i] = e.top_shares[j] / 255.0f;
                top[i] = true;
                break;
            }
        }
        if (!top[i]) {
            rest_raw += float(run[i].raw_prior);
            ++n_rest;
        }
    }
    const float left = std::max(0.0f, 1.0f - shares);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (!top[i])
            comp[i] = rest_raw > 0.0f
                ? float(run[i].raw_prior) * left / rest_raw
                : left / static_cast<float>(n_rest);
        sum += comp[i];
    }
    const float w = cache_priors_weight(e.prior_n, start);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < n; ++i)
        out[i] = (1.0f - w) * float(run[i].raw_prior) + w * comp[i] * inv;
}

// Expands a node with no children from its priors-cache entry. The stored
// moves come first, in their cached (prior-sorted) order, then the legal moves
// the entry left out, in movegen order, sharing the tail mass evenly. Returns
// false, expanding nothing, when the entry does not match this position's
// legal-move list signature or count.
bool MCTSTree::expand_from_cache(MCTSNode* node, const FlatEntry& e,
                                 const chess::Movelist& moves, uint64_t key) {
    const int n = static_cast<int>(moves.size());
    const int ns = e.n_stored;
    if (e.n_legal != n || ns != std::min(n, FLAT_K)) {
        priors_cache().note_invariant_fail(key, n, e.n_legal);
        return false;
    }

    uint16_t raw_moves[256];
    for (int i = 0; i < n; ++i) raw_moves[i] = moves[i].move();
    if (e.move_sig != flat_move_list_sig(raw_moves, n)) {
        priors_cache().note_invariant_fail(key, n, e.n_legal);
        return false;
    }

    bool seen[256] = {};
    for (int j = 0; j < ns; ++j) {
        const uint8_t idx = e.slot_idx[j];
        if (idx >= n || seen[idx]) {
            priors_cache().note_invariant_fail(key, n, ns);
            return false;
        }
        seen[idx] = true;
    }

    MCTSNode::ChildEntry* run = new_children(node, static_cast<size_t>(n));
    uint8_t run_idx[256];
    for (int j = 0; j < ns; ++j) {
        const uint8_t idx = e.slot_idx[j];
        run[j].packed_move = raw_moves[idx];
        run[j].raw_prior   = e.slot_prior[j];
        run_idx[j] = idx;
    }
    const int nt = n - ns;
    if (nt > 0) {
        priors_cache().note_trunc_hit();
        const f16 share(e.tail_mass() / static_cast<float>(nt));
        int pos = ns;
        for (int i = 0; i < n; ++i) {
            if (seen[i]) continue;
            run[pos].packed_move = raw_moves[i];
            run[pos].raw_prior   = share;
            run_idx[pos] = static_cast<uint8_t>(i);
            ++pos;
        }
    }
    if (params_.cache_priors_start > 0 && e.has_override()) {
        float base[256];
        cache_priors_base(e, run, run_idx, n, params_.cache_priors_start, base);
        set_search_priors(run, static_cast<size_t>(n), base);
    } else {
        set_search_priors(run, static_cast<size_t>(n));
    }

    node->is_expanded = true;
    node->children_have_priors = true;
    return true;
}

void MCTSTree::apply_root_noise(float eps, float alpha) {
    if (eps <= 0.0f || alpha <= 0.0f) return;

    MCTSNode* r = root_;
    if (!r) return;

    // Scale eps by ply: 1.5x 0-12, full 13-30, half 31-60, none 61+.
    // The ratios and ply splits may be parameterized later.
    const size_t ply = root_board().game_ply();
    if (ply > 60) return;
    if (ply > 30) eps *= 0.5f;
    else if (ply <= 12) eps = std::min(1.5f * eps, 1.0f);

    if (!r->is_expanded) {
        expand_with_uniform_priors(r, root_board());
    }

    const size_t n = r->ordered_children.size();
    if (n == 0) return;

    std::vector<float> pri(n);
    for (size_t i = 0; i < n; ++i) pri[i] = r->ordered_children[i].prior;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::gamma_distribution<float> gdist(alpha, 1.0f);

    std::vector<float> dir(n);
    double dir_sum = 0.0;
    for (size_t i = 0; i < n; ++i) { dir[i] = gdist(gen); dir_sum += dir[i]; }
    if (dir_sum <= 0.0) {
        const float u = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) dir[i] = u;
    } else {
        const float inv = static_cast<float>(1.0 / dir_sum);
        for (size_t i = 0; i < n; ++i) dir[i] *= inv;
    }

    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float pnew = (1.0f - eps) * pri[i] + eps * dir[i];
        if (pnew < 0.0f) pnew = 0.0f;
        pri[i] = pnew;
        s += static_cast<double>(pri[i]);
    }

    if (s > 0.0) {
        const float invs = static_cast<float>(1.0 / s);
        for (size_t i = 0; i < n; ++i) r->ordered_children[i].prior = pri[i] * invs;
    } else {
        const float u = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) r->ordered_children[i].prior = u;
    }

    r->sort_children([](const MCTSNode::ChildEntry& a, const MCTSNode::ChildEntry& b) {
        return a.prior > b.prior;
    });
}

void MCTSTree::maybe_resort_by_visits(MCTSNode* node) {
    if (!node->children_have_priors) return;
    const auto& thresholds = params_.tree_resort_thresholds;
    if (node->resort_stage >= thresholds.size()) return;
    // >= not ==: a BLOCKED descent decrements every node on the path, so visit
    // counts do not step monotonically and an equality test can be missed
    if (node->visit_count() < thresholds[node->resort_stage]) return;
    ++node->resort_stage;
    node->sort_children([](const MCTSNode::ChildEntry& a, const MCTSNode::ChildEntry& b) {
        return a.s.N > b.s.N;
    });
}

void MCTSTree::add_root_dirichlet_noise(float eps, float alpha) {
    if (eps <= 0.0f || alpha <= 0.0f) return;
    apply_root_noise(eps, alpha);
    noise_added_ = true;
}

// Reads the root's Q once enough results have landed and holds the decision
// until the root moves. Until then direction and strength stay zero, so
// selection is neutral, and backprop retries on each root update. Completed
// results are counted from the WDL sums: visit_count includes in-flight sims.
bool MCTSTree::latch_contempt() {
    contempt_dir_ = 0.0f;
    contempt_t_ = 0.0f;
    MCTSNode* r = root_;
    contempt_latched_ = r && r->s->n_done() >= params_.contempt_min_completed;
    if (!contempt_latched_) return false;

    const float q = r->s->Q();
    const float aq = std::abs(q);
    const float zero_q = params_.contempt_zero_q;
    const float full_q = params_.contempt_full_q;
    const float span = full_q - zero_q;
    contempt_t_ = (span > 0.0f)
        ? std::clamp((aq - zero_q) / span, 0.0f, 1.0f)
        : (aq >= full_q ? 1.0f : 0.0f);
    contempt_dir_ = (q > 0.0f) ? 1.0f : (q < 0.0f ? -1.0f : 0.0f);
    return true;
}



std::vector<MCTSNode*> MCTSTree::pop_pending_to_inflight() {
    uint32_t cur_epoch = tree_epoch_;

    std::vector<MCTSNode*> out;
    out.reserve(pending_nodes_.size());
    popped_rows_.clear();

    for (const WorkItem& wi : pending_nodes_) {
        MCTSNode* n = wi.node;
        if (!n) continue;
        n->is_pending = false;

        if (wi.epoch != cur_epoch) continue; //stale
        if (n->children_have_priors) continue; // already resolved
        if (n->is_inflight) continue; // already moved over

        n->is_inflight = true;
        inflight_nodes_.push_back(wi);
        out.push_back(n);
        popped_rows_.push_back(wi.row);
    }

    pending_nodes_.clear();
    enc_popped_.swap(enc_rows_);
    enc_rows_.clear();
    enc_leaf_ = nullptr;
    return out;
}

uint64_t MCTSTree::queue_pending(MCTSNode* n) {
    if (!n) return 0;
    if (n->children_have_priors) return 0;

    n->is_inflight = false;

    // if its already there just pretend we queued it, its fine
    if (n->is_pending) return n->zobrist;

    n->is_pending = true;
    n->queued_epoch = tree_epoch_;
    const int32_t row = n == enc_leaf_ ? enc_leaf_row_ : -1;
    enc_leaf_ = nullptr;
    pending_nodes_.push_back(WorkItem{n, tree_epoch_, row});
    return n->zobrist;
}

const uint8_t* MCTSTree::popped_tokens(size_t i) const {
    if (enc_kind_ != backend::ENC_XC0H) return nullptr;
    if (i >= popped_rows_.size() || popped_rows_[i] < 0) return nullptr;
    return enc_popped_.data() + popped_rows_[i] * backend::HISTORY_WIDTH;
}

const uint8_t* MCTSTree::popped_row(size_t i) const {
    if (i >= popped_rows_.size() || popped_rows_[i] < 0) return nullptr;
    return enc_popped_.data() + popped_rows_[i] * leaf_row_width();
}

void MCTSTree::set_leaf_encoding(int kind) {
    if (backend::leaf_encoding_width(kind) == 0 && kind != backend::ENC_NONE)
        throw std::invalid_argument("set_leaf_encoding: unknown kind");
    if (!pending_nodes_.empty() || !inflight_nodes_.empty())
        throw std::runtime_error("set_leaf_encoding: leaves in flight");
    enc_kind_ = kind;
    enc_rows_.clear();
    enc_popped_.clear();
    popped_rows_.clear();
    enc_leaf_ = nullptr;
}

void MCTSTree::resolve_inflight() {
    if (inflight_nodes_.empty()) return;

    const uint32_t cur_epoch = tree_epoch_;

    size_t i = 0;
    while (i < inflight_nodes_.size()) {
        WorkItem& wi = inflight_nodes_[i];
        
        // stale
        if (wi.epoch != cur_epoch) {
            MCTSNode* n = wi.node;
            if (n) n->is_inflight = false;
            inflight_nodes_[i] = inflight_nodes_.back();
            inflight_nodes_.pop_back();
            continue;
        }

        MCTSNode* node = wi.node;
        if (!node) {
            inflight_nodes_[i] = inflight_nodes_.back();
            inflight_nodes_.pop_back();
            continue;
        }

        // Already resolved? Drop it.
        if (node->children_have_priors) {
            node->is_inflight = false;
            inflight_nodes_[i] = inflight_nodes_.back();
            inflight_nodes_.pop_back();
            continue;
        }

        const uint64_t z = node->zobrist;

        const RawEntry* re = raw_policy_cache().lookup(z);
        if (!re || !re->has_wdl) {
            // The result never landed, or was evicted before we consumed it.
            // Retry a few times, then requeue for a fresh NN eval -- leaving it
            // inflight forever strands the whole subtree as BLOCKED, since
            // nothing else ever puts an inflight node back in the queue.
            node->cache_misses += 1;
            if (node->cache_misses >= kMaxCacheMisses) {
                node->cache_misses = 0;
                node->is_inflight = false;
                queue_pending(node);
                inflight_nodes_[i] = inflight_nodes_.back();
                inflight_nodes_.pop_back();
                ++requeued_after_miss;
                continue;
            }
            ++i;
            continue;
        }

        node->cache_misses = 0;

        // STM flip: raw cache holds STM-POV; flip to white-POV for black nodes
        WDL wdl_white_pov = re->wdl;
        if (!node->stm_white) std::swap(wdl_white_pov.win, wdl_white_pov.loss);
        const float mch_white_pov = node->get_stm_pov() * clampf(re->mch, -1.0f, 1.0f);

        apply_result(node, build_priors(node, re), wdl_white_pov, /*cache=*/true, mch_white_pov);

        node->is_inflight = false;

        inflight_nodes_[i] = inflight_nodes_.back();
        inflight_nodes_.pop_back();
    }
}

std::vector<PriorEntry>
MCTSTree::build_priors(MCTSNode* node, const RawEntry* re) const
{
    if (!node) {
        return {};
    }

    if (!re->has_policy) {
        const uint64_t z = node->zobrist;
        std::stringstream ss;
        ss << "build_priors: missing policy for zobrist=" << z;
        throw std::runtime_error(ss.str());
    }

    if (node->ordered_children.empty()) {
        const uint64_t z = node->zobrist;
        std::stringstream ss;
        ss << "build_priors: no children on node (zobrist=" << z << ")";
        throw std::runtime_error(ss.str());
    }

    // Softmax over legal move logits, in movegen order. Each tree turns these
    // into its search priors at expansion (set_search_priors).
    const auto& policy_vec = re->p_policy;
    const auto& pairs = node->ordered_children;
    const size_t n = pairs.size();
    assert(n <= 256);

    const bool white = node->get_stm_pov() > 0.0f;
    uint16_t idx[256];
    float max_logit = -1e30f;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t mi = backend::policy_index(pairs[i].packed_move, white);
        idx[i] = mi;
        const float logit = policy_vec[mi];
        if (logit > max_logit) max_logit = logit;
    }

    float ex[256];
    float sum_exp = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        ex[i] = std::exp(policy_vec[idx[i]] - max_logit);
        sum_exp += ex[i];
    }
    const float inv = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
    const float u = 1.0f / static_cast<float>(n);

    std::vector<PriorEntry> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = {pairs[i].packed_move, f16(sum_exp > 0.0f ? ex[i] * inv : u)};
    return out;
}

// One blend toward uniform from the raw priors: eps is the larger of
// prior_uniform_eps and the amount needed to pull the top prior down to
// prior_clip_max (only with 5+ moves). Convex, so the priors still sum to 1.
// Both expansion paths (NN result and priors-cache hit) go through here.
void MCTSTree::set_search_priors(MCTSNode::ChildEntry* run, size_t n,
                                 const float* base) const {
    if (n == 0) return;
    auto p = [&](size_t i) { return base ? base[i] : float(run[i].raw_prior); };
    const float k = static_cast<float>(n);
    const float u = 1.0f / k;
    float eps = params_.prior_uniform_eps;
    if (params_.prior_clip_max < 1.0f && k >= 5.0f) {
        float top = 0.0f;
        for (size_t i = 0; i < n; ++i) top = std::max(top, p(i));
        if (top > params_.prior_clip_max && top > u)
            eps = std::max(eps, (top - params_.prior_clip_max) / (top - u));
    }
    const float one_minus = 1.0f - std::max(eps, 0.0f);
    const float eu = std::max(eps, 0.0f) * u;
    for (size_t i = 0; i < n; ++i)
        run[i].prior = one_minus * p(i) + eu;
}


// Per-move search state, cleared once advance_root knows the move is good.
void MCTSTree::start_new_move() {
    last_path_.clear();
    last_path_kind_.clear();
    enc_leaf_ = nullptr;
    noise_added_ = false;
    sharp_by_depth_.fill(0);
}

bool MCTSTree::advance_root(const std::string& mv) {
    if (!root_) return false;
    // Trim here and only here: the walk board copies this board, so one trim
    // per move bounds every position the search reaches.
    backend::Board nb = root_board_;
    nb.prepare_for_push(std::max<size_t>(
        static_cast<size_t>(nb.halfmove_clock()) + 2, backend::HISTORY_FLOOR));
    if (!nb.push_uci(mv)) return false;
    fresh_root(nb);
    return true;
}

// Drops the whole tree and starts over at b with an unexpanded root.
void MCTSTree::fresh_root(const backend::Board& b) {
    start_new_move();
    tree_epoch_ += 1;
    pending_nodes_.clear();
    inflight_nodes_.clear();
    enc_rows_.clear();
    pools_.reset();
    make_root(b);
    walk_ = b;
    latch_contempt();   // fresh root: resets to neutral until warmed up
}

std::vector<std::pair<std::string, int>> MCTSTree::root_child_visits() const {
    const MCTSNode* r = root_;
    std::vector<std::pair<std::string, int>> rows;
    if (!r) return rows;
    rows.reserve(r->ordered_children.size());
    for (const auto& ce : r->ordered_children) {
        const std::string& mv = backend::Board::uci_from_packed(ce.packed_move);
        const MCTSNode* ch = r->kid(ce);
        int nvis = ch ? ch->visit_count() : 0;
        rows.emplace_back(mv, nvis);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b){
        return a.second > b.second;
    });

    return rows;
}

std::pair<std::string, const MCTSNode*> MCTSTree::best() const {
    const MCTSNode* r = root_;
    if (!r || r->ordered_children.empty()) return {"", nullptr};

    if (params_.sticky_bounds) {
        const int pc = r->proven_child();
        if (pc >= 0) {
            const auto& ce = r->ordered_children[pc];
            return { backend::Board::uci_from_packed(ce.packed_move), r->kid(ce) };
        }
    }

    // most visited, ties broken as ranked_children does. The child is
    // nullptr when nothing under the root has been visited yet, so the move
    // comes off the ChildEntry.
    const auto top = ranked_children(root_, 1);
    if (top.empty()) return {"", nullptr};
    const auto& ce = r->ordered_children[top[0]];
    if (ce.packed_move == 0) return {"", nullptr};
    return { backend::Board::uci_from_packed(ce.packed_move), r->kid(ce) };
}

std::vector<ChildDetail> MCTSTree::root_child_details() {
    std::vector<ChildDetail> out;
    MCTSNode* r = root_;
    if (!r) return out;

    int tick = r->visit_count() - 1;

    out.reserve(r->ordered_children.size());
    for (size_t ci = 0; ci < r->ordered_children.size(); ++ci) {
        const auto& ce = r->ordered_children[ci];
        MCTSNode* ch = r->kid(ce);

        ChildDetail cd;
        cd.uci = backend::Board::uci_from_packed(ce.packed_move);
        cd.prior = ce.prior;
        cd.raw_prior = ce.raw_prior;

        if (ch) {
            if (ch->root_slot > 0) {
                RootChildStats& rs = root_stats_of(ch);
                // need to do this first to capture true last visit
                cd.last_visit = rs.last_visit;
                cd.boosted_N = rs.boosted_N;
                update_visit_share(rs, tick, false);
                cd.Qema = rs.Qema;
                cd.Qdelta_sign = rs.Qdelta_sign;
                cd.visit_share = rs.visit_share;
            }
            cd.N = ch->visit_count();
            cd.Q = ch->s->Q();
            cd.is_terminal = ch->is_terminal;
            const WDL val = ch->nn_wdl();
            cd.value = val.win - val.loss;
            // completed backups only; N also counts pending descents
            const float inv = (ch->s->n_done() > 0) ? 1.0f / static_cast<float>(ch->s->n_done()) : 0.0f;
            cd.win  = ch->s->p_win()  * inv;
            cd.draw = ch->s->p_draw() * inv;
            cd.loss = ch->s->p_loss() * inv;
            cd.mch  = ch->s->mch_mean();
            cd.nn_mch = ch->nn_mch_val();
            cd.n_done = ch->s->n_done();
            cd.Q_eff = ch->q_eff(contempt_k());
            cd.lo = ch->s->lo();
            cd.hi = ch->s->hi();
            cd.end_plies = ch->s->end_plies;
        }

        out.push_back(std::move(cd));
    }

    // play order (ranked_children), so details[0] is always the leader
    const auto order = ranked_children(r, static_cast<int>(out.size()));
    std::vector<ChildDetail> ranked;
    ranked.reserve(out.size());
    for (int i : order) ranked.push_back(std::move(out[i]));
    return ranked;
}

std::pair<float,int> MCTSTree::depth_stats() const {
    const MCTSNode* r = root_;
    if (!r) return {0.0f, 0};

    float sum_vd = 0.0f;
    int total_v = 0, dmax = 0;

    // stack of (node, depth)
    std::vector<std::pair<const MCTSNode*, int>> st;
    st.emplace_back(r, 0);
    while (!st.empty()) {
        auto [n, d] = st.back(); st.pop_back();
        if (!n) continue; // skip null placeholders if any

        if (n != r && n->visit_count() > 0) {
            total_v += n->visit_count();
            sum_vd  += static_cast<float>(d) * n->visit_count();
            if (d > dmax) dmax = d;
        }

        // push only non-null children (use ordered_children)
        for (const auto& ce : n->ordered_children) {
            const MCTSNode* ch = n->kid(ce);
            if (ch) st.emplace_back(ch, d + 1);
        }
    }

    float avg = (total_v > 0) ? (sum_vd / total_v) : 0.0f;
    return {avg, dmax};
}

std::vector<ProvenPVStep> extract_proven_pv(const backend::Board& b, int winner_pov,
                                            uint16_t first_move, int rem_est,
                                            int max_plies,
                                            const MCTSNode* start_node) {
    std::vector<ProvenPVStep> out;
    if (winner_pov != 1 && winner_pov != -1) return out;
    const int8_t winner = static_cast<int8_t>(winner_pov);
    backend::Board walk = b;
    uint64_t ws = compute_window_sum(walk);
    int rem = std::max(1, rem_est);
    const MCTSNode* cur = start_node;
    int64_t scout_budget_us = 2000000;  // 2s total fallback across the whole PV

    for (int step = 0; step < max_plies; ++step) {
        const backend::TerminalOrMoves tom = walk.terminal_or_legal_moves();
        if (tom.terminal_value || tom.moves.empty()) break;

        const bool is_atk = (walk.white_to_move() ? 1 : -1) == winner;
        uint16_t mv = (step == 0) ? first_move : 0;

        if (step == 0 && mv != 0 && cur != nullptr) {
            for (const auto& c : cur->ordered_children) {
                if (c.packed_move == mv && c.s.is_proven() && c.s.lo() == winner) {
                    rem = std::max(1, 1 + static_cast<int>(c.s.end_plies));
                    break;
                }
            }
        }
        if (mv == 0 && cur != nullptr && cur->is_proven() && cur->s->lo() == winner) {
            if (cur->proof_move != 0) {
                mv = cur->proof_move;
                rem = std::max(1, static_cast<int>(cur->s->end_plies));
            } else if (!cur->ordered_children.empty()) {
                uint16_t best_mv = 0;
                int best_ep = is_atk ? 1000000 : -1;
                for (const auto& c : cur->ordered_children) {
                    if (!c.s.is_proven() || c.s.lo() != winner) continue;
                    const int ep = std::max(0, static_cast<int>(c.s.end_plies));
                    if (is_atk ? (ep < best_ep) : (ep > best_ep)) {
                        best_ep = ep;
                        best_mv = c.packed_move;
                    }
                }
                if (best_mv != 0) {
                    mv = best_mv;
                    rem = std::max(1, 1 + best_ep);
                }
            }
        }
        if (mv == 0) {
            const uint64_t key = walk.cache_key(tom.rep);
            const uint64_t sig = compute_proof_sig(
                ws, static_cast<uint8_t>(walk.halfmove_clock()));
            if (const MateTTEntry* e = mate_tt().lookup(key, sig)) {
                if (e->is_proven() && e->lo == winner && e->proof_move != 0) {
                    mv = e->proof_move;
                    rem = std::max(1, static_cast<int>(e->end_plies));
                }
            }
        }
        if (mv == 0 && scout_budget_us > 0) {
            ScoutLimits slim;
            slim.nodes = 0;  // no node cap; bounded by remaining time budget
            slim.plies = std::min(max_plies, std::max(4, rem + 4));
            slim.time_us = static_cast<int>(scout_budget_us);
            slim.side = is_atk ? 1 : -1;
            const auto t0 = std::chrono::steady_clock::now();
            const ScoutResult sr = mate_scout(walk, slim, &mate_tt(), ws);
            const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            scout_budget_us = std::max<int64_t>(0, scout_budget_us - dt_us);
            if (sr.result == (is_atk ? 1 : -1) && sr.move != 0) {
                mv = sr.move;
                rem = std::max(1, sr.plies);
            }
        }
        bool legal = false;
        for (const chess::Move lm : tom.moves) {
            if (lm.move() == mv) {
                legal = true;
                break;
            }
        }
        if (!legal) break;

        ProvenPVStep item;
        item.uci = backend::Board::uci_from_packed(mv);
        item.attacker = is_atk;

        if (is_atk) {
            for (const chess::Move lm : tom.moves) {
                int mate_plies = 0;
                if (cur != nullptr) {
                    for (const auto& c : cur->ordered_children) {
                        if (c.packed_move == lm.move() && c.s.is_proven()
                            && c.s.lo() == winner) {
                            mate_plies = 1 + std::max(0, static_cast<int>(c.s.end_plies));
                            break;
                        }
                    }
                }
                const uint64_t prev_ws = ws;
                const uint64_t ph = walk.hash();
                walk.push_packed(lm.move());
                const uint64_t cws = (walk.halfmove_clock() == 0)
                    ? 0ULL : (prev_ws + mix64(ph));
                int tt_plies = 0;
                const backend::TerminalOrMoves ctom = walk.terminal_or_legal_moves();
                if (ctom.terminal_value && *ctom.terminal_value != 0.0f) {
                    tt_plies = 1;
                } else if (!ctom.terminal_value) {
                    const uint64_t ckey = walk.cache_key(ctom.rep);
                    const uint64_t csig = compute_proof_sig(
                        cws, static_cast<uint8_t>(walk.halfmove_clock()));
                    if (const MateTTEntry* ce = mate_tt().lookup(ckey, csig)) {
                        if (ce->is_proven() && ce->lo == winner) {
                            tt_plies = 1 + std::max(0, static_cast<int>(ce->end_plies));
                        }
                    }
                }
                walk.unmake();
                if (tt_plies > 0 && (mate_plies == 0 || tt_plies < mate_plies)) {
                    mate_plies = tt_plies;
                }
                if (mate_plies == 0 && lm.move() == mv) {
                    mate_plies = std::max(1, rem);
                }
                if (mate_plies > 0) {
                    item.co_mates.emplace_back(
                        backend::Board::uci_from_packed(lm.move()), mate_plies);
                }
            }
        }

        if (cur != nullptr) {
            const MCTSNode* next = nullptr;
            for (const auto& c : cur->ordered_children) {
                if (c.packed_move == mv) {
                    next = cur->kid(c);
                    break;
                }
            }
            cur = next;
        }
        const uint64_t ph = walk.hash();
        walk.push_packed(mv);
        ws = (walk.halfmove_clock() == 0) ? 0ULL : (ws + mix64(ph));
        rem = std::max(1, rem - 1);
        out.push_back(std::move(item));
    }
    return out;
}

std::vector<ProvenPVStep> MCTSTree::proven_pv(int max_plies,
                                              const std::string& first_move_uci) const {
    if (!root_ || !root_->is_proven() || root_->s->lo() == 0) {
        return {};
    }
    uint16_t start_mv = root_->proof_move;
    if (!first_move_uci.empty()) {
        start_mv = 0;
        const auto tom = root_board_.terminal_or_legal_moves();
        for (const chess::Move lm : tom.moves) {
            if (backend::Board::uci_from_packed(lm.move()) == first_move_uci) {
                start_mv = lm.move();
                break;
            }
        }
        if (start_mv == 0) return {};
    }
    return extract_proven_pv(
        root_board_, static_cast<int>(root_->s->lo()),
        start_mv, std::max(1, static_cast<int>(root_->s->end_plies)),
        max_plies, root_);
}

std::vector<PVItem> MCTSTree::principal_variation(int max_len, const std::string& start_move) const {
    std::vector<PVItem> pv;
    const MCTSNode* node = root_;
    if (!node || max_len <= 0) return pv;

    pv.reserve(static_cast<size_t>(max_len));

    for (int depth = 0; depth < max_len; ++depth) {
        if (node->ordered_children.empty()) break;

        uint16_t best_idx = NO_MOVE_IDX;
        const MCTSNode* best_ch = nullptr;
        int best_N = -1;
        float best_prior = 0.0f;

        // at depth 0 with a requested start move, pin to that child if visited
        if (depth == 0 && !start_move.empty()) {
            const uint16_t start_packed = root_board().packed_from_uci(start_move);
            for (size_t ci = 0; ci < node->ordered_children.size(); ++ci) {
                const auto& ce = node->ordered_children[ci];
                if (ce.packed_move != start_packed) continue;
                const MCTSNode* ch = node->kid(ce);
                if (!ch) break;
                const int N = ch->visit_count();
                if (N > 0) {
                    best_idx   = backend::policy_index(ce.packed_move, node->get_stm_pov() > 0.0f);
                    best_ch    = ch;
                    best_N     = N;
                    best_prior = ce.prior;
                }
                break;
            }
        } else {
            const auto top = ranked_children(node, 1);
            if (!top.empty()) {
                const auto& ce = node->ordered_children[top[0]];
                if (ce.body) {
                    best_N     = static_cast<int>(ce.s.N);
                    best_idx   = backend::policy_index(ce.packed_move, node->get_stm_pov() > 0.0f);
                    best_ch    = node->kid(ce);
                    best_prior = ce.prior;
                }
            }
        }

        if (best_idx == NO_MOVE_IDX || best_N <= 0 || !best_ch) break;

        pv.push_back(PVItem{backend::Board::uci_from_packed(best_ch->packed_from_parent),
                            best_N, best_prior, best_ch->s->Q(), best_ch->s->mch_mean()});
        node = best_ch;
    }
    return pv;
}

void MCTSTree::reset_early_stop() {
    cache_priors_checks_ = cache_priors_writes_ = cache_priors_clears_ = 0;
    rb_ = RebuildTrack{};
    reset_search_state();
}

void MCTSTree::rebuild_root() {
    rb_.sims += root_->visit_count();
    const backend::Board b = root_board_;
    fresh_root(b);
    reset_search_state();
}

void MCTSTree::reset_search_state() {
    es_tripped_ = false;
    es_stop_reason_.clear();
    ctrl_ = ControllerTrack{};
    ctrl_.last_root_n = root_ ? root_->visit_count() : 0;
    snapshot_root_visits(ctrl_.last_visits);

    // Check-ins land on whole multiples of CTRL_CHECK_EVERY root visits, as
    // in training. An inherited root counts as the check-ins it would have
    // had, so the check-in number agrees with root visits.
    const int inherited = ctrl_.last_root_n;
    ctrl_.checkins = inherited / CTRL_CHECK_EVERY;
    ctrl_next_boundary_ = (ctrl_.checkins + 1) * CTRL_CHECK_EVERY;
    ctrl_state_.reset();
    ctrl_streak_ = 0;
    ctrl_streak_leader_ = 0;
    ctrl_ext_ = 0;
    ctrl_rejected_ = 0;
    if (ctrl_pruning_restore_ >= 0.0f) {
        params_.pruning_factor = ctrl_pruning_restore_;
        ctrl_pruning_restore_ = -1.0f;
    }
    ctrl_rows_.clear();
    ctrl_sum_ = CtrlSummary{};
}

namespace {
// divisors for the check-in counts, and multipliers for the small leader
// Q gaps, tuned on real-NN check-ins
constexpr float CK_CHECKIN = 40.0f;
constexpr float CK_PRIOR_RANK = 10.0f;
constexpr float CK_LEADER_RUN = 25.0f;
// check-in number and leader run grow with the search; their own clip
// keeps a full range out to long searches
constexpr float CK_COUNT_CLIP = 8.0f;
constexpr float CK_LEADER_CHANGES = 5.0f;
constexpr float CK_LEADER_UNIQUE = 4.0f;
constexpr float CK_EFF_VISITED = 8.0f;
constexpr float CK_KL = 3.0f;
constexpr float CK_Q_GAP = 4.0f;
constexpr float CK_Q_GAP2 = 2.0f;
constexpr float CK_PRIOR_FLOOR = 1e-6f;
// contenders: effective count (sum n)^2 / sum n^2 over the completed
// backups of the root moves whose Q is within CK_CONTENDER_Q of the
// leader's, leader included; (count - 1) / CK_CONTENDERS, so a lone
// leader reads 0
constexpr float CK_CONTENDER_Q = 0.02f;
constexpr float CK_CONTENDERS = 5.0f;
}  // namespace

void MCTSTree::snapshot_root_visits(std::vector<std::pair<uint16_t, int>>& out) const {
    out.clear();
    const MCTSNode* r = root_;
    if (!r) return;
    for (const auto& ce : r->ordered_children)
        out.emplace_back(ce.packed_move, static_cast<int>(ce.s.N));
}

CheckInFeatures MCTSTree::build_check_in_features(LeaderStep& step) const {
    CheckInFeatures f{};
    step = LeaderStep{};
    const MCTSNode* r = root_;
    if (!r || r->ordered_children.empty()) return f;
    const auto& kids = r->ordered_children;
    const int n = static_cast<int>(kids.size());
    const chess::Board& bd = root_board().raw_board();
    const bool white = root_board().white_to_move();
    const float flip = white ? 1.0f : -1.0f;

    // the top-4 slots follow the play order (ranked_children)
    int top[4] = {-1, -1, -1, -1};
    int top_n[4] = {-1, -1, -1, -1};
    const auto ranked = ranked_children(root_, 4);
    for (size_t s = 0; s < ranked.size(); ++s) {
        top[s] = ranked[s];
        top_n[s] = static_cast<int>(kids[ranked[s]].s.N);
    }
    long child_total = 0;
    int visited = 0;
    for (int i = 0; i < n; ++i) {
        const int cn = static_cast<int>(kids[i].s.N);
        child_total += cn;
        visited += cn > 0;
    }

    f[0] = (ctrl_.checkins + 1) / CK_CHECKIN;
    const float backed = r->s->p_win() + r->s->p_draw() + r->s->p_loss();
    if (backed > 0.0f) {
        f[1] = (white ? r->s->p_win() : r->s->p_loss()) / backed;
        f[2] = r->s->p_draw() / backed;
        f[3] = (white ? r->s->p_loss() : r->s->p_win()) / backed;
    }

    const float root_n = static_cast<float>(std::max(1, r->visit_count()));
    const int tick = r->visit_count() - 1;
    const float per_gain = 1.0f / static_cast<float>(
        std::max(1, r->visit_count() - ctrl_.last_root_n));
    float share[4] = {}, q[4] = {}, qema[4] = {};
    bool has_q[4] = {};
    int base = 4;
    for (int s = 0; s < 4; ++s) {
        const int width = s < 2 ? 11 : 12;
        if (top[s] < 0) { base += width; continue; }
        float* o = &f[base];
        if (s >= 2) *o++ = 1.0f;
        const auto& ce = kids[top[s]];
        const MCTSNode* c = r->kid(ce);

        int prev = 0;
        for (const auto& [packed, visits] : ctrl_.last_visits)
            if (packed == ce.packed_move) { prev = visits; break; }
        int rank = 1;
        const float rp = ce.raw_prior;
        for (const auto& other : kids) rank += other.raw_prior > rp;
        const chess::Move m(ce.packed_move);
        const bool capture = bd.isCapture(m);

        share[s] = top_n[s] / root_n;
        o[0] = share[s];
        o[2] = (top_n[s] - prev) * per_gain;
        if (c && c->s->n_done() > 0) {
            has_q[s] = true;
            // Same completed-backup mean used by PUCT.
            q[s] = flip * c->s->Q();
            if (c->root_slot > 0) {
                const RootChildStats& rs = root_stats_of(c);
                const int idle = std::max(0, tick - rs.last_visit);
                qema[s] = flip * rs.Qema;
                o[1] = rs.visit_share * std::pow(vs_decay_, static_cast<float>(idle));
                o[6] = rs.Qdelta_sign;   // backup stores it in the root's STM POV
            } else {
                qema[s] = q[s];
            }
            o[3] = q[s];
            o[4] = qema[s];
            o[5] = c->s->p_draw() / static_cast<float>(c->s->n_done());
        }
        o[7] = rp;
        o[8] = rank / CK_PRIOR_RANK;
        o[9] = static_cast<float>(ce.s.sharp() - capture);
        o[10] = capture;
        base += width;
    }

    step.leader = kids[top[0]].packed_move;
    const bool same = ctrl_.checkins > 0 && step.leader == ctrl_.leader;
    step.run = same ? ctrl_.leader_run + 1 : 1;
    step.changes = ctrl_.leader_changes + (ctrl_.checkins > 0 && !same);
    step.is_new = std::find(ctrl_.leaders.begin(), ctrl_.leaders.end(), step.leader)
                  == ctrl_.leaders.end();
    float best_q = q[0], best_qema = qema[0];
    for (int s = 1; s < 4; ++s) {
        if (!has_q[s]) continue;
        best_q = std::max(best_q, q[s]);
        best_qema = std::max(best_qema, qema[s]);
    }
    float* lead = &f[base];
    lead[0] = step.run / CK_LEADER_RUN;
    lead[1] = (q[0] - q[1]) * CK_Q_GAP2;
    lead[2] = (q[0] - best_q) * CK_Q_GAP;
    lead[3] = (q[0] - qema[0]) * CK_Q_GAP;
    double sum_n = 0.0, sum_n2 = 0.0;
    if (has_q[0]) {
        for (int i = 0; i < n; ++i) {
            const int nd = kids[i].s.n_done();
            if (nd <= 0 || flip * kids[i].s.Q() < q[0] - CK_CONTENDER_Q) continue;
            sum_n += nd;
            sum_n2 += static_cast<double>(nd) * nd;
        }
    }
    lead[4] = sum_n2 > 0.0
        ? static_cast<float>((sum_n * sum_n / sum_n2 - 1.0) / CK_CONTENDERS) : 0.0f;
    lead[5] = (qema[0] - best_qema) * CK_Q_GAP;
    lead[6] = share[0] - share[1];
    lead[7] = step.changes / CK_LEADER_CHANGES;
    lead[8] = (ctrl_.leaders.size() + step.is_new) / CK_LEADER_UNIQUE;

    float* dist = lead + 9;
    if (child_total > 0) {
        const float inv_total = 1.0f / static_cast<float>(child_total);
        float h = 0.0f, sq = 0.0f, kl = 0.0f;
        for (size_t ci = 0; ci < kids.size(); ++ci) {
            const auto& ce = kids[ci];
            const int cn = static_cast<int>(ce.s.N);
            if (cn <= 0) continue;
            const float p = cn * inv_total;
            const float lp = std::log(p);
            h -= p * lp;
            sq += p * p;
            kl += p * (lp - std::log(std::max(static_cast<float>(ce.raw_prior), CK_PRIOR_FLOOR)));
        }
        dist[0] = visited > 1 ? h / std::log(static_cast<float>(visited)) : 0.0f;
        dist[1] = 1.0f / sq / CK_EFF_VISITED;
        dist[3] = share[0] + share[1] + share[2];
        dist[4] = kl / CK_KL;
    }
    dist[2] = static_cast<float>(visited) / n;
    for (float& x : f)
        x = std::clamp(x, -backend::FEATURE_CLIP, backend::FEATURE_CLIP);
    f[0] = std::min((ctrl_.checkins + 1) / CK_CHECKIN, CK_COUNT_CLIP);
    lead[0] = std::min(step.run / CK_LEADER_RUN, CK_COUNT_CLIP);
    return f;
}

CheckInFeatures MCTSTree::search_check_in_features() {
    MCTSNode* r = root_;
    if (r && !r->sharp_tagged) r->tag_sharp_children(root_board().raw_board());
    LeaderStep step;
    const CheckInFeatures f = build_check_in_features(step);
    commit_check_in(step);
    return f;
}

void MCTSTree::commit_check_in(const LeaderStep& step) {
    if (step.leader) {
        ctrl_.leader = step.leader;
        ctrl_.leader_run = step.run;
        ctrl_.leader_changes = step.changes;
        if (step.is_new) ctrl_.leaders.push_back(step.leader);
    }
    ctrl_.checkins += 1;
    ctrl_.last_root_n = root_ ? root_->visit_count() : 0;
    snapshot_root_visits(ctrl_.last_visits);
}

// search controller

void MCTSTree::root_value_unscaled(float& q, float& d) const {
    q = d = 0.0f;
    const MCTSNode* r = root_;
    const float backed = r ? r->s->p_win() + r->s->p_draw() + r->s->p_loss() : 0.0f;
    if (backed <= 0.0f) return;
    q = (r->s->p_win() - r->s->p_loss()) / backed * r->get_stm_pov();
    d = r->s->p_draw() / backed;
}

std::vector<int> MCTSTree::ranked_children(const MCTSNode* node, int k) const {
    std::vector<int> out;
    if (!node) return out;
    const auto& kids = node->ordered_children;
    const int n = static_cast<int>(kids.size());
    const float flip = node->get_stm_pov();
    const int tick = node->visit_count() - 1;
    struct Key { int n; float q, share, prior; };
    std::vector<Key> keys(n);
    for (int i = 0; i < n; ++i) {
        const MCTSNode* c = node->kid(kids[i]);
        Key& key = keys[i];
        key.n = c ? c->visit_count() : 0;
        // completed-backup mean W / n_done, side to move's POV; a child with
        // no completed backup has no value yet and ranks below any that do
        key.q = (c && c->s->n_done() > 0) ? flip * c->s->W() / static_cast<float>(c->s->n_done()) : -INFINITY;
        // visit_share decays lazily; bring it to the current tick (root children only)
        if (c && c->root_slot > 0) {
            const RootChildStats& rs = root_stats_of(c);
            key.share = rs.visit_share * std::pow(vs_decay_,
                            static_cast<float>(std::max(0, tick - rs.last_visit)));
        } else {
            key.share = 0.0f;
        }
        key.prior = kids[i].prior;
    }
    auto ahead = [&](int a, int b) {
        const Key& x = keys[a];
        const Key& y = keys[b];
        if (x.n != y.n) return x.n > y.n;
        if (x.q != y.q) return x.q > y.q;
        if (x.share != y.share) return x.share > y.share;
        return x.prior > y.prior;
    };
    out.resize(n);
    for (int i = 0; i < n; ++i) out[i] = i;
    // stable, so a full tie keeps ordered_children order: always one leader
    std::stable_sort(out.begin(), out.end(), ahead);
    out.resize(std::min(k, n));
    return out;
}

void MCTSTree::ctrl_trip(const char* reason, uint8_t rule) {
    es_tripped_ = true;
    es_stop_reason_ = reason;
    if (params_.ctrl_record && !ctrl_rows_.empty()) ctrl_rows_.back().rule = rule;
}

void MCTSTree::ctrl_raise_sims_max(int extra) {
    // sims_max itself, so root pruning, the budget stop and effective_mbs all
    // see the extended budget; Python sets sims_max per move
    const int step = CTRL_CHECK_EVERY;
    params_.sims_max += (extra + step - 1) / step * step;
    // wider root for the extra sims; reset_early_stop restores it
    if (params_.pruning_on_ && params_.pruning_factor > params_.ctrl_ext_pruning) {
        if (ctrl_pruning_restore_ < 0.0f) ctrl_pruning_restore_ = params_.pruning_factor;
        params_.pruning_factor = params_.ctrl_ext_pruning;
    }
}

void MCTSTree::ctrl_lock(uint16_t leader, float qual, float q, float d) {
    // one quality bar per extension; past the last one every lock is accepted
    const auto& q0 = params_.ctrl_ext_q0;
    const float drop =
        std::max(0.0f, std::fabs(q) - params_.ctrl_ext_absq0) * params_.ctrl_ext_slope;
    const bool reject = ctrl_ext_ < static_cast<int>(q0.size()) &&
        d < params_.ctrl_ext_d_max && qual < q0[ctrl_ext_] - drop;
    if ((reject || params_.ctrl_rebuild_lock) && ctrl_ext_ == 0 &&
        rb_.n < params_.ctrl_ext_rebuilds) {
        if (rb_.n++ == 0) rb_.rejected = leader;
        ctrl_trip("rebuild", CTRL_RULE_REBUILD);
        return;
    }
    if (reject && params_.ctrl_ext_sims > 0) {
        if (ctrl_ext_++ == 0) ctrl_rejected_ = leader;
        ctrl_sum_.rejections.push_back({leader, ctrl_sum_.stab, qual, q, d});
        ctrl_streak_ = 0;
        ctrl_streak_leader_ = 0;
        ctrl_raise_sims_max(params_.ctrl_ext_sims);
        if (params_.ctrl_record && !ctrl_rows_.empty())
            ctrl_rows_.back().rule = CTRL_RULE_EXTEND;
        return;
    }
    ctrl_trip("lock", CTRL_RULE_LOCK);
}

void MCTSTree::ctrl_check_in(int root_n) {
    const ControllerModel* model = controller_model();
    if (!model) throw std::runtime_error("search controller: model unloaded mid-search");
    const auto t0 = std::chrono::steady_clock::now();
    MCTSNode* r = root_;
    if (params_.sticky_bounds && r->is_proven() && r->proven_child() >= 0) {
        return;  // never rebuild or extend a proven root; proven-lead stop handles it
    }
    if (!r->sharp_tagged) r->tag_sharp_children(root_board().raw_board());
    if (!ctrl_state_.ready()) {
        ctrl_context_ = r->search_context_features(root_board());
        ctrl_state_.init(*model, ctrl_context_.data());
    }
    LeaderStep step;
    const CheckInFeatures f = build_check_in_features(step);
    commit_check_in(step);
    const auto probs = ctrl_state_.step(*model, f.data());
    const float stab = probs[0], qual = probs[1];
    float q, d;
    root_value_unscaled(q, d);
    ctrl_sum_.us += std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    if (ctrl_sum_.checkins++ == 0) ctrl_sum_.sims_max_start = params_.sims_max;
    ctrl_sum_.stab = stab;
    ctrl_sum_.qual = qual;

    const auto top = ranked_children(root_, 2);
    const auto& kids = r->ordered_children;
    const uint16_t leader = top.empty() ? 0 : kids[top[0]].packed_move;
    auto visits = [&](int i) { return static_cast<int>(kids[i].s.N); };
    const int lead = top.size() < 2 ? (top.empty() ? 0 : visits(top[0]))
                                    : visits(top[0]) - visits(top[1]);
    ctrl_sum_.ties += top.size() == 2 && lead == 0 && visits(top[0]) > 0;
    if (params_.ctrl_record)
        ctrl_rows_.push_back(CtrlRow{f, stab, qual, root_n, leader, q, CTRL_RULE_NONE});

    // agreement streaks count from the first check-in, so the first stop can
    // land on ctrl_min_stop itself
    const bool agree = stab >= params_.ctrl_s_thresh && qual >= params_.ctrl_q_thresh;
    ctrl_streak_ = !agree ? 0 : (leader == ctrl_streak_leader_ ? ctrl_streak_ + 1 : 1);
    ctrl_streak_leader_ = agree ? leader : 0;
    if (root_n < params_.ctrl_min_stop) return;

    if (ctrl_streak_ >= params_.ctrl_agree_consec) {
        ctrl_trip("ctrl", CTRL_RULE_CTRL);
        return;
    }
    // dominance as root pruning sees it; at sims_max every lead counts and a
    // tie is a stop point too
    if (lead > prune_slack(params_, root_n) || root_n >= params_.sims_max) {
        ctrl_lock(leader, qual, q, d);
        ctrl_sum_.ext = ctrl_ext_;
        ctrl_sum_.rejected = ctrl_rejected_;
    }
    if (!es_tripped_ && ctrl_ext_ == 0 && rb_.n < params_.ctrl_ext_rebuilds &&
        params_.ctrl_rebuild_deadline > 0 && root_n >= params_.ctrl_rebuild_deadline) {
        if (rb_.n++ == 0) rb_.rejected = leader;
        ctrl_trip("rebuild", CTRL_RULE_REBUILD);
    }
}

double MCTSTree::bench_search_check_in_features(int reps) {
    MCTSNode* r = root_;
    if (r && !r->sharp_tagged) r->tag_sharp_children(root_board().raw_board());
    std::vector<std::pair<uint16_t, int>> scratch;
    std::vector<double> ns;
    ns.reserve(reps);
    volatile float sink = 0.0f;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        LeaderStep step;
        const CheckInFeatures f = build_check_in_features(step);
        snapshot_root_visits(scratch);
        const auto t1 = std::chrono::steady_clock::now();
        sink = sink + f[63] + static_cast<float>(scratch.size());
        ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
    }
    std::nth_element(ns.begin(), ns.begin() + reps / 2, ns.end());
    return ns[reps / 2];
}

uint64_t MCTSTree::node_key(const backend::Board& b, int rep) const {
    return rep < 0 ? b.cache_key() : b.cache_key(rep);
}

const MateTTEntry* MCTSTree::load_bounds(MCTSNode* node, uint64_t key) {
    if (mate_tt().empty()) return nullptr;
    const MateTTEntry* e = mate_tt().lookup(key, node->proof_sig());
    if (!e) return nullptr;
    if (e->lo != -1 || e->hi != 1) {
        node->s->set_bounds(e->lo, e->hi);
        node->s->end_plies = e->end_plies;
        node->proof_move = e->proof_move;
        if (e->is_proven()) mate_tt().note_proof_hit();
    }
    return e;
}

ScoutLimits MCTSTree::scout_limits() const {
    ScoutLimits lim;
    lim.nodes = params_.scout_nodes;
    lim.plies = params_.scout_plies;
    lim.time_us = params_.scout_time_us;
    return lim;
}

void MCTSTree::scout_leaf(MCTSNode* node, uint64_t key, const backend::Board& board,
                          const ScoutLimits& lim, const MateTTEntry* tt_entry) {
    const SearchParams& p = params_;
    if (!p.scout_on_ || node->scouted || node->is_proven()) return;
    const float pmch = node->parent ? node->parent->s->mch_mean() : 0.0f;
    if (node->parent && p.scout_mch_gate > 0.0f &&
        std::fabs(pmch) < p.scout_mch_gate)
        return;
    node->scouted = true;

    ScoutLimits leaf_lim = lim;
    if (node->parent && pmch != 0.0f) {
        leaf_lim.side = ((pmch > 0.0f) == node->stm_white) ? 1 : -1;
    }

    const int plies = leaf_lim.plies;
    const int max_atk = (plies % 2 == 1) ? plies : (plies - 1);
    const int max_def = (plies % 2 == 0) ? plies : (plies - 1);
    if (tt_entry) {
        const bool atk_covered =
            (leaf_lim.side < 0) || (max_atk < 1) || (tt_entry->no_atk_plies >= max_atk);
        const bool def_covered =
            (leaf_lim.side > 0) || (max_def < 2) || (tt_entry->no_def_plies >= max_def);
        if (atk_covered && def_covered) {
            mate_tt().note_disproof_hit();
            return;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const ScoutResult r = mate_scout(board, leaf_lim, &mate_tt(), node->window_sum);
    ScoutStats& s = scout_stats_;
    s.us += std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    ++s.calls;
    s.nodes += r.nodes;
    s.depth_sum += static_cast<uint64_t>(r.depth_done);
    if (!r.result) return;
    ++(r.result > 0 ? s.wins : s.losses);
    s.hit_ply_sum += static_cast<uint64_t>(r.plies);
    if (r.plies > s.max_hit_ply) s.max_hit_ply = r.plies;
    if (r.plies > batch_scout_max_ply_) batch_scout_max_ply_ = r.plies;

    const int8_t v = static_cast<int8_t>((r.result > 0) == node->stm_white ? 1 : -1);
    node->s->set_bounds(v, v);
    node->s->end_plies = static_cast<int16_t>(r.plies);
    node->proof_move = r.move;
    mate_tt().store_bounds(key, node->proof_sig(), v, v, node->s->end_plies, r.move);
}


MCTSTree::NNResult MCTSTree::emulate_nn_result() const {
    NNResult result;
    const MCTSNode* r = root_;
    if (!r || !r->is_expanded || !r->children_have_priors) return result;

    const WDL wdl = r->nn_wdl();
    result.value = wdl.win - wdl.loss;
    result.mch   = r->nn_mch_val();
    result.wdl   = wdl;
    result.raw_priors.reserve(r->ordered_children.size());
    for (size_t i = 0; i < r->ordered_children.size(); ++i)
        result.raw_priors.emplace_back(
            backend::Board::uci_from_packed(r->ordered_children[i].packed_move),
            r->ordered_children[i].raw_prior);

    // opportunistic mass_on_legal — only computable if raw cache entry still alive
    const RawEntry* re = raw_policy_cache().lookup(r->zobrist);
    if (re && re->has_policy && !r->ordered_children.empty()) {
        const auto& policy_vec = re->p_policy;
        float max_logit = *std::max_element(policy_vec.begin(), policy_vec.end());
        float sum_all = 0.0f, sum_legal = 0.0f;
        for (const float v : policy_vec)
            sum_all += std::exp(v - max_logit);
        const bool white = r->get_stm_pov() > 0.0f;
        for (const auto& ce : r->ordered_children)
            sum_legal += std::exp(policy_vec[backend::policy_index(ce.packed_move, white)] -
                                  max_logit);
        if (sum_all > 0.0f) result.mass_on_legal = sum_legal / sum_all;
    }

    return result;
}

ExpandedNode make_expanded_node(
    const backend::Board& b, const WDL& wdl_white_pov,
    const std::vector<std::pair<uint16_t, float>>& raw_priors) {
    ExpandedNode out;
    out.pools = std::make_unique<TreePools>();
    MCTSNode* node = new (out.pools->body(out.pools->new_body())) MCTSNode(b);
    node->pool = out.pools.get();
    const size_t n = raw_priors.size();
    if (n) {
        MCTSNode::ChildEntry* run = node->pool->new_run(n);
        node->ordered_children = {run, static_cast<uint16_t>(n)};
        for (size_t i = 0; i < n; ++i) {
            run[i].packed_move = raw_priors[i].first;
            run[i].prior = raw_priors[i].second;
            run[i].raw_prior = raw_priors[i].second;
        }
    }
    node->set_nn_wdl(wdl_white_pov);
    node->children_have_priors = true;
    node->is_expanded = true;
    out.node = node;
    return out;
}

std::vector<std::pair<std::string, double>>
bench_search_context_features(const std::vector<backend::Board>& boards, int reps) {
    const size_t n = boards.size();
    std::mt19937 rng(0);
    std::normal_distribution<float> normal(0.0f, 1.5f);
    std::vector<ExpandedNode> roots;
    roots.reserve(n);
    for (const auto& b : boards) {
        chess::Movelist ml;
        chess::movegen::legalmoves(ml, b.raw_board());
        std::vector<std::pair<uint16_t, float>> priors;
        float s = 0.0f;
        for (const chess::Move m : ml) {
            priors.emplace_back(m.move(), std::exp(normal(rng)));
            s += priors.back().second;
        }
        for (auto& pr : priors) pr.second /= s;
        float wdl[3];
        s = 0.0f;
        for (float& v : wdl) s += (v = std::exp(normal(rng)));
        roots.push_back(make_expanded_node(b, {wdl[0] / s, wdl[1] / s, wdl[2] / s}, priors));
    }

    volatile float sink = 0.0f;
    auto time_group = [&](auto&& fn) {
        std::vector<double> per_root;
        per_root.reserve(reps);
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            float acc = 0.0f;
            for (size_t i = 0; i < n; ++i) acc += fn(i);
            const auto t1 = std::chrono::steady_clock::now();
            sink = sink + acc;
            per_root.push_back(
                std::chrono::duration<double, std::nano>(t1 - t0).count() / n);
        }
        std::nth_element(per_root.begin(), per_root.begin() + reps / 2, per_root.end());
        return per_root[reps / 2];
    };

    std::vector<std::pair<std::string, double>> out;
    out.emplace_back("movegen", time_group([&](size_t i) {
        chess::Movelist ml;
        chess::movegen::legalmoves(ml, boards[i].raw_board());
        return static_cast<float>(ml.size());
    }));
    out.emplace_back("board_features_own_movegen", time_group([&](size_t i) {
        return backend::board_features(boards[i])[backend::BF_PASSED_US];
    }));
    out.emplace_back("context_sharp_cached", time_group([&](size_t i) {
        return roots[i].node->search_context_features(boards[i])[20];
    }));
    out.emplace_back("context_sharp_fresh", time_group([&](size_t i) {
        roots[i].node->sharp_tagged = false;
        return roots[i].node->search_context_features(boards[i])[20];
    }));
    return out;
}
