#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <atomic>
#include <mutex>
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
    int visit_share_span_)
    : parent(parent_), packed_from_parent(packed_from_parent_), board(b)
{
    zobrist = 0ULL;
    stm_pov = b.white_to_move() ? 1.0f : -1.0f;

    // set span (guard against junk)
    if (visit_share_span_ < 1) visit_share_span_ = 1;
    visit_share_span = visit_share_span_;

    vs_alpha = 2.0f / (visit_share_span + 1.0f);
    vs_decay = 1.0f - vs_alpha;

    last_visit = 0;
    visit_share = 0.0f;
}

void MCTSNode::update_visit_share(int current_visit, bool with_visit) {
    int k = current_visit - last_visit;

    if (k > 0) {
        visit_share *= std::pow(vs_decay, (float)k);
        last_visit = current_visit;
    }

    if (with_visit) {
        visit_share += vs_alpha;
        if (k <= 0) {
            last_visit = current_visit;
        }
    }
}

MCTSNode* MCTSNode::select_child_lazy_ptr(const SearchParams& p, float vscale,
                                          CollectCounts* cc)
{
    if (ordered_children.empty()) return nullptr;

    const size_t n_child = ordered_children.size();

    auto get_or_create_child = [&](ChildEntry& ce) -> MCTSNode* {
        MCTSNode* ch = ce.child.get();
        if (ch) return ch;

        backend::Board childb = board;
        if (!childb.push_packed(ce.packed_move)) return nullptr;

        // zobrist stays 0: the tree keys the leaf after its terminal check,
        // which already counts repetitions
        auto up = std::make_unique<MCTSNode>(childb, this, ce.packed_move,
                                             p.recent_visits_span);
        const float fpu_adj = p.fpu_reduction * this->get_stm_pov();
        up->Q     = this->Q;
        up->Q_eff = this->Q_eff - fpu_adj;

        ch = up.get();
        ce.child = std::move(up);
        return ch;
    };

    // forced visit if we found a mate. no PUCT. A mate always beats a
    // pending Qmm force, which is dropped.
    uint16_t forced_packed = 0;
    if (take_must_visit_packed(forced_packed)) {
        ++cc->count_must_visit;
        qmm_force_packed.store(0, std::memory_order_release);
        for (size_t i = 0; i < n_child; ++i) {
            ChildEntry& ce = ordered_children[i];
            if (ce.packed_move != forced_packed) continue;
            return get_or_create_child(ce);
        }
    }

    // forced visit to a new Qmm leader
    const uint16_t qmm_packed = qmm_force_packed.exchange(0, std::memory_order_acq_rel);
    if (qmm_packed) {
        for (size_t i = 0; i < n_child; ++i) {
            ChildEntry& ce = ordered_children[i];
            if (ce.packed_move != qmm_packed) continue;
            MCTSNode* ch = get_or_create_child(ce);
            if (ch) ++ch->forced_N;
            return ch;
        }
    }

    const int parent_vis = std::max(1, this->visit_count());
    const int cap = 2 + parent_vis;
    const size_t cap_sz = std::min(n_child, static_cast<size_t>(cap));
    cc->count_skipped += n_child - cap_sz;
    
    const float parentN = static_cast<float>(parent_vis);
    const float u_scale = p.c_puct * std::sqrt(parentN);
    const float pov_sign = this->get_stm_pov();
    const float parent_q = pov_sign * this->select_q(vscale);

    const bool sharp_on = p.sharp_on_ &&
                          parent_vis >= p.sharp_lo && parent_vis <= p.sharp_hi;
    if (sharp_on && !sharp_tagged) tag_sharp_children();
    const float sharp_u = u_scale * p.sharp_boost;
    const float inv_m = 1.0f / p.sharp_M;

    // winner without the boost, so a boost-decided pick can be counted
    size_t plain_idx = SIZE_MAX;
    float plain_score = -INFINITY;

    bool do_prune = p.pruning_on_ && (cap_sz == n_child) && (parent == nullptr);

    // remaining sims to sims_max with a small floor for safety
    const float remaining = do_prune
        ? std::max(10.0f, static_cast<float>(p.sims_max) - parentN) : 0.0f;
    const float denom = p.pruning_on_ ? p.pruning_factor : 1.0f;
    const float budget_slack = (remaining < 100.0f) ? remaining : (remaining / denom);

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
        const ChildEntry& ce = ordered_children[i];
        const MCTSNode* ch = ce.child.get();

        const int n_int = ch ? static_cast<int>(ch->visit_count()) : 0;
        const float n = static_cast<float>(n_int);
        unseen_visits -= n_int;
        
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
        const float q = (ch && ch->n_done > 0) ? (pov_sign * ch->select_q(vscale))
            : (parent_q - p.fpu_reduction);
        const float u = u_scale * prior / (1.0f + n);
        float score = q + u;

        if (ch) {
            int pen = ch->performance_penalty.load();
            if (pen > 0) {
                score -= static_cast<float>(pen);
                ch->performance_penalty.fetch_sub(1);
                ++cc->count_penalty;
            }
        }

        if (sharp_on) {
            if (score > plain_score) {
                plain_score = score;
                plain_idx = i;
            }
            if (ce.sharp && n < p.sharp_M)
                score += sharp_u * ce.sharp * (1.0f - n * inv_m) / (1.0f + n);
        }

        if (score > best_score) {
            best_score = score;
            best_idx = i;
            best_child = const_cast<MCTSNode*>(ch);
        }
    }

    if (best_idx == SIZE_MAX) {
        if (do_prune && max_visits_idx >= 0) {
            best_idx = static_cast<size_t>(max_visits_idx);
            best_child = ordered_children[best_idx].child.get()
                ? const_cast<MCTSNode*>(ordered_children[best_idx].child.get())
                : nullptr;
        } else {
            return nullptr;
        }
    }

    if (!best_child) {
        ChildEntry& ce = ordered_children[best_idx];
        best_child = get_or_create_child(ce);
    }

    if (sharp_on && best_child && best_idx != plain_idx) {
        ++best_child->boosted_N;
        ++cc->count_sharp;
    }

    return best_child;
}

void MCTSNode::tag_sharp_children() {
    const chess::Board& b = board.raw_board();
    for (auto& ce : ordered_children) {
        const chess::Move m(ce.packed_move);
        ce.sharp = static_cast<uint8_t>(b.isCapture(m)) +
                   static_cast<uint8_t>(b.givesCheck(m) != chess::CheckType::NO_CHECK);
    }
    sharp_tagged = true;
}

const SearchContextFeatures& MCTSNode::search_context_features() {
    if (search_context_cache) return *search_context_cache;
    if (!sharp_tagged) tag_sharp_children();
    const chess::Board& bd = board.raw_board();
    const chess::Square ksq = bd.kingSq(bd.sideToMove());

    backend::MoveCounts mc;
    mc.legal = static_cast<int>(ordered_children.size());
    float sq = 0.0f, h = 0.0f, tactical = 0.0f;
    float top[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (const auto& ce : ordered_children) {
        const chess::Move m(ce.packed_move);
        const bool capture = bd.isCapture(m);
        mc.captures += capture;
        mc.checks += ce.sharp - capture;
        mc.pawn_pushes += !capture
            && bd.at<chess::PieceType>(m.from()) == chess::PieceType::PAWN;
        mc.king_moves += m.from() == ksq;
        mc.en_passant += m.typeOf() == chess::Move::ENPASSANT;

        const float p = ce.raw_prior;
        sq += p * p;
        if (p > 0.0f) h -= p * std::log(p);
        if (ce.sharp) tactical += p;
        if (p > top[4]) {
            int j = 4;
            for (; j > 0 && p > top[j - 1]; --j) top[j] = top[j - 1];
            top[j] = p;
        }
    }

    auto out = std::make_unique<SearchContextFeatures>();
    SearchContextFeatures& f = *out;
    const bool white = board.white_to_move();
    const float w = white ? value.win : value.loss;
    const float d = value.draw;
    const float l = white ? value.loss : value.win;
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
    search_context_cache = std::move(out);
    return *search_context_cache;
}

// ------------------------- MCTSTree -------------------------
// mcts.cpp (constructor)
MCTSTree::MCTSTree(const backend::Board& root_board, const SearchParams& params)
{
    apply_params(params);
    root_ = std::make_unique<MCTSNode>(root_board, nullptr, uint16_t(0),
                                       params_.recent_visits_span);
    root_->zobrist = node_key(root_board);
}

void MCTSTree::apply_params(const SearchParams& p) {
    if (!(p.sharp_M > 0.0f))
        throw std::invalid_argument("search params: sharp_M must be > 0");
    if (p.qmm_gate < 0)
        throw std::invalid_argument("search params: qmm_gate must be >= 0");
    if (!(p.qmm_gap_block >= 0.0f))
        throw std::invalid_argument("search params: qmm_gap_block must be >= 0");
    if (p.ctrl_enable) {
        if (!controller_model())
            throw std::invalid_argument(
                "search params: ctrl_enable needs a model; call load_search_controller first");
        if (p.es_check_every > 0)
            throw std::invalid_argument(
                "search params: ctrl_enable needs es_check_every 0 (one stop rule at a time)");
        if (!controller_two_head())
            throw std::invalid_argument(
                "search params: the controller rules need a two-head model (stability)");
        if (p.ctrl_agree_consec < 1 || p.ctrl_min_stop < 1 || p.ctrl_ext_max < 0 ||
            p.ctrl_ext_sims < 0)
            throw std::invalid_argument(
                "search params: ctrl_agree_consec and ctrl_min_stop must be >= 1, "
                "ctrl_ext_max and ctrl_ext_sims >= 0");
    }

    std::lock_guard<std::mutex> g(tree_mutex_);
    const bool contempt_changed =
        p.contempt_zero_q != params_.contempt_zero_q ||
        p.contempt_full_q != params_.contempt_full_q ||
        p.contempt_fight_c != params_.contempt_fight_c ||
        p.contempt_min_completed != params_.contempt_min_completed;

    params_ = p;
    SearchParams& q = params_;
    if (q.ctrl_enable) {
        // the stop-or-extend call happens at a check-in, so sims_max is a
        // whole number of them, and never under the earliest stop
        const int step = CTRL_CHECK_EVERY;
        q.sims_max = std::max(q.ctrl_min_stop, (q.sims_max + step - 1) / step * step);
    }
    q.noise_on_ = q.dirichlet_eps > 0.0f && q.dirichlet_alpha > 0.0f;
    q.es_on_ = q.es_check_every > 0;
    q.sharp_on_ = q.sharp_boost > 0.0f;
    q.contempt_on_ = q.contempt_fight_c > 0.0f;
    q.qmm_gap_block_on_ = q.qmm_gap_block > 0.0f;
    q.pruning_on_ = q.pruning_factor > 0.0f;
    q.descent_cap_on_ = q.tree_descent_cap > 0;

    qema_a_ = 2.0f / (q.qema_span + 1.0f);
    qema_d_ = 1.0f - qema_a_;
    qdelta_a_ = 2.0f / (q.qdelta_span + 1.0f);
    qdelta_d_ = 1.0f - qdelta_a_;

    const int span = std::max(q.es_tier1_consec, q.es_tier2_consec) * q.es_check_every;
    es_collect_start_ = q.es_record_all ? 0 : std::max(0, q.sims_min - span);

    if (contempt_changed && root_) {
        latch_contempt_nolock();
        refresh_contempt_nolock();
    }

    // A raised sims_max resumes a search that stopped "full": the budget
    // stop clears and check-ins carry on from the last whole interval. The
    // full stop fires before that sim's check-in, so record_all takes it here.
    const int root_n = root_ ? root_->visit_count() : 0;
    if (es_tripped_ && es_stop_reason_ == "full" && root_n < q.sims_max) {
        es_tripped_ = false;
        es_stop_reason_.clear();
        if (q.es_check_every > 0)
            es_last_check_sims_ = root_n - root_n % q.es_check_every;
        if (q.es_record_all) {
            auto [rsc, details] = robust_selection_criteria();
            es_snapshots_.push_back(take_snapshot(root_n, rsc, details));
        }
    }
}

// Internal variant of collect_one_leaf that reports reason
CollectCounts MCTSTree::collect_one_leaf_tagged() {
    return descend_and_resolve(root_.get());
}

// The ordinary 1-by-1 descent from `start`, which is always the root.
CollectCounts MCTSTree::descend_and_resolve(MCTSNode* start) {
    CollectCounts cc;              // per-descent counters (starts zero)
    const float vscale = active_vscale();

    last_path_.clear();
    if (last_path_.capacity() < 64) last_path_.reserve(64);

    // push start and mark a visit atomically
    MCTSNode* node = start;
    last_path_.push_back(node);
    node->add_visit();
    maybe_resort_by_visits(node);

    uint32_t cur_epoch = tree_epoch_;

    // descend while expanded and has children (now uses ordered_children)
    while (node->is_expanded && !node->ordered_children.empty()) {
        // If this node is expanded but still missing real priors, it may be an
        // orphan from an epoch bump. Requeue to rescue. (basically never happens)
        if (!node->children_have_priors && node->queued_epoch != cur_epoch) {
            if (!node->is_pending && !node->is_inflight){
                queue_pending(node);
            }
        }

        // No priors yet — hold path visits and stop; caller will break collection
        if (!node->children_have_priors) {
            queue_blocked_path();
            cc.count_blocked = 1;
            cc.tag = CollectTag::BLOCKED;
            cc.leaf = node;
            return cc;
        }

        // pass &cc so select_child_lazy_ptr increments count_puct
        const uint32_t sharp_before = cc.count_sharp;
        MCTSNode* child = node->select_child_lazy_ptr(params_, vscale, &cc);
        if (cc.count_sharp != sharp_before)
            ++sharp_by_depth_[std::min(last_path_.size() - 1, kSharpDepths - 1)];

        // Selection failed on a node that is expanded and has children, so it
        // does not need expanding. Breaking here would fall through to
        // expand_*, which clears ordered_children and destroys the instantiated
        // subtree while pending_/inflight_ still hold raw pointers into it.
        // Causes seen: every child scoring NaN (NaN comparisons are false, so
        // best_idx never gets set) and push_uci failing in get_or_create_child.
        if (!child) {
            queue_blocked_path();
            cc.count_blocked = 1;
            cc.tag = CollectTag::BLOCKED;
            cc.leaf = node;
            return cc;
        }

        node = child;
        last_path_.push_back(node);
        // increment visit for this node immediately (psuedo virtual loss)
        node->add_visit();
        maybe_resort_by_visits(node);
    }

    // set leaf pointer for the caller. last_path_ holds root..leaf, so depth is
    // one less than its size.
    cc.leaf = node;
    cc.depth = static_cast<uint32_t>(last_path_.size() - 1);

    // IMPORTANT terminal checks must go first to catch draws (3fold, 50move)
    // Known terminal — node->value is already WDL, pass directly
    if (node->is_terminal) {
        cc.tag = CollectTag::TERMINAL;
        back_up_along_path(node, node->value);
        return cc;
    }

    // Fresh terminal? catches repetition draws and similar.
    // One movegen here; on a priors-cache miss the movelist is reused for
    // expansion below instead of generating a second time.
    backend::TerminalOrMoves tom = node->board.terminal_or_legal_moves();
    if (tom.terminal_value) {
        node->is_terminal = true;
        node->is_expanded = true;
        const float tv_f = *tom.terminal_value;
        if (tv_f > 0.0f)       node->value = WDL{1.0f, 0.0f, 0.0f};
        else if (tv_f < 0.0f)  node->value = WDL{0.0f, 0.0f, 1.0f};
        else                   node->value = WDL{0.0f, 1.0f, 0.0f};
        node->Qema = tv_f;
        cc.tag = CollectTag::TERMINAL;
        back_up_along_path(node, node->value);
        return cc;
    }
    
    uint64_t key = node->zobrist;
    if (key == 0) {
        key = node_key(node->board, tom.rep);
        node->zobrist = key;
    }

    // Try priors cache fast-path
    if (const CacheEntry* pe = priors_cache().lookup_ptr(key)) {
        // expand with cached priors (placeholders; lazy children)
        // expand_with_priors should set children_have_priors = true
        expand_with_priors(node, pe->priors);

        if (node == root_.get() && params_.noise_on_ && !noise_added_) {
            apply_root_noise_nolock(params_.dirichlet_eps, params_.dirichlet_alpha);
            noise_added_ = true;
        }

        // N was already incremented during descent; just backprop the cached value.
        node->value = pe->wdl;
        node->Qema  = pe->value;   // pe->value = win - loss scalar
        back_up_along_path(node, node->value);

        cc.tag = CollectTag::CACHED;
        return cc;
    }

    // if here we need to expand. reuse the movelist from the terminal check.
    expand_with_uniform_priors(node, tom.moves);

    // Raw cache fast-path (preds already exist; resolve immediately).
    const RawEntry* re = raw_policy_cache().lookup(key);
    if (re && re->has_wdl) {
        // STM flip: raw cache holds STM-POV; flip to white-POV for black nodes
        WDL wdl_white_pov = re->wdl;
        if (node->get_stm_pov() < 0.0f) std::swap(wdl_white_pov.win, wdl_white_pov.loss);

        const float q_stm_fast = re->wdl.win - re->wdl.loss;  // re->wdl is STM-POV
        std::vector<PriorEntry> built_priors = build_priors(node, re, q_stm_fast);
        apply_result(node, built_priors, wdl_white_pov, /*cache=*/true);

        node->is_pending = false;
        node->is_inflight = false;
        cc.tag = CollectTag::CACHED;
        return cc;
    }

    // if here, needs full preds, send to GPU
    cc.tag = CollectTag::NEW_LEAF;
    return cc;
}

// A blocked descent keeps the visits it took; they go on the queue instead of
// being undone. For the rest of the call every node on the dead path carries an
// extra visit, so PUCT's u term steers the next descent elsewhere.
void MCTSTree::queue_blocked_path() {
    blocked_queue_.insert(blocked_queue_.end(),
                          last_path_.begin(), last_path_.end());
    last_path_.clear();
}

// Give the whole queue back. Must run before anything frees nodes, and before
// the caller reads visit counts for a move decision.
void MCTSTree::release_blocked_queue() {
    for (MCTSNode* n : blocked_queue_) n->add_visit(-1);
    blocked_queue_.clear();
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

    uint64_t total_must_visit = 0;
    uint64_t total_blocked = 0;

    uint64_t total_skipped = 0;
    uint64_t total_pruned = 0;

    uint64_t total_puct = 0;
    uint64_t total_penalty = 0;

    uint64_t total_depth = 0;
    uint64_t total_sharp = 0;

    size_t attempts = 0;
    const size_t descent_cap = params_.descent_cap_on_
        ? static_cast<size_t>(params_.tree_descent_cap) : SIZE_MAX;

    if (!blocked_queue_.empty()) release_blocked_queue();  // only if a throw escaped

    while ((new_count < n_new) &&
           (n_fastpath == 0 || (cached_count + terminal_count) < n_fastpath) &&
           (attempts < descent_cap)) {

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

        // move totals for the es_record_all snapshots
        if (tag == CollectTag::NEW_LEAF) ++tot_new_;
        else if (tag == CollectTag::CACHED) ++tot_cached_;
        else if (tag == CollectTag::TERMINAL) ++tot_terminal_;
        else ++tot_blocked_;

        // checked every descent (not once per Python tick), so this lands
        // on exact sim counts even through a mate-lock TERMINAL run
        bool at_check_in = false;
        if (tag != CollectTag::BLOCKED && params_.ctrl_enable) {
            // sims_max is a whole number of check-ins, so the check-in at
            // sims_max makes the stop-or-extend call; the budget check is a
            // backstop
            const int root_n = root_->visit_count();
            if (root_n >= ctrl_next_boundary_) {
                ctrl_next_boundary_ += CTRL_CHECK_EVERY;
                ctrl_check_in_nolock(root_n);
                at_check_in = true;
            }
            if (!es_tripped_ && root_n >= params_.sims_max) {
                es_tripped_ = true;
                es_stop_reason_ = "full";
            }
        } else if (tag != CollectTag::BLOCKED) {
            const int root_n = root_->visit_count();
            if (root_n >= params_.sims_max) {
                es_tripped_ = true;
                es_stop_reason_ = "full";
            } else if (params_.es_on_ && root_n >= es_collect_start_ &&
                       root_n - es_last_check_sims_ >= params_.es_check_every) {
                es_last_check_sims_ = root_n;
                evaluate_early_stop(root_n);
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
        } else if (tag == CollectTag::BLOCKED) {
            break;
        }

        if (es_tripped_) break;   // exits mid-mate-lock-run if needed
        if (at_check_in && params_.checkin_break) break;
    }

    // Every descent that took visits has finished with them. Release before
    // returning so the caller never reads a move decision off held counts.
    release_blocked_queue();

    // pack totals into a POD result for pybind return
    CollectResults res;
    res.count_new = new_count;
    res.count_cached = cached_count;
    res.count_terminal = terminal_count;

    res.total_must_visit = total_must_visit;
    res.total_blocked = total_blocked;

    res.total_skipped = total_skipped;
    res.total_pruned = total_pruned;

    res.total_puct = total_puct;
    res.total_penalty = total_penalty;

    res.total_depth = total_depth;
    res.total_sharp = total_sharp;

    return res;
}

void MCTSTree::apply_result(
    MCTSNode* node,
    const std::vector<PriorEntry>& move_priors,
    WDL wdl_white_pov,
    bool cache
) {
    if (!node) return;

    // move_priors and ordered_children are both in movegen order --
    // direct indexed assignment, no map needed.
    for (size_t i = 0; i < node->ordered_children.size(); ++i) {
        node->ordered_children[i].prior     = move_priors[i].prior;
        node->ordered_children[i].raw_prior = move_priors[i].raw_prior;
    }

    // stable-sort in-place by fudged prior descending
    std::stable_sort(node->ordered_children.begin(), node->ordered_children.end(),
                     [](const MCTSNode::ChildEntry& a, const MCTSNode::ChildEntry& b){
                         return a.prior > b.prior;
                     });

    node->children_have_priors = true;
    const float q = wdl_white_pov.win - wdl_white_pov.loss;
    node->value = wdl_white_pov;
    node->Qema  = q;

    if (cache) {
        CacheEntry e;
        e.wdl   = wdl_white_pov;
        e.value = q;
        e.priors.reserve(node->ordered_children.size());
        for (const auto& ce : node->ordered_children) {
            e.priors.push_back({ce.packed_move, ce.move_idx, ce.prior, ce.raw_prior});
        }

        uint64_t key = (node->zobrist != 0) ? node->zobrist : node_key(node->board);
        priors_cache().insert(key, std::move(e));
    }

    // auto-apply Dirichlet noise when root gets its first priors (after cache write)
    if (node == root_.get() && params_.noise_on_ && !noise_added_) {
        apply_root_noise_nolock(params_.dirichlet_eps, params_.dirichlet_alpha);
        noise_added_ = true;
    }

    back_up_along_path_nolock(node, wdl_white_pov);
}

// Qmm values are white-POV: white to move wants higher, black lower.
static inline bool qmm_better(float stm, float a, float b) {
    return (stm > 0.0f) ? (a > b) : (a < b);
}

// A child's value as its parent's Qmm sees it: the child's own Qmm once set,
// else its mean over completed backups. False until the child has `gate`
// completed backups; terminals are exact and qualify at one.
static inline bool qmm_cand(const MCTSNode* ch, int gate, float& v) {
    if (!ch || ch->n_done < (ch->is_terminal ? 1 : gate)) return false;
    v = ch->Qmm_is_set ? ch->Qmm : ch->W / static_cast<float>(ch->n_done);
    return true;
}

static void qmm_rescan(MCTSNode* p, int gate) {
    const float stm = p->get_stm_pov();
    bool found = false;
    float best = 0.0f;
    float second = -stm * std::numeric_limits<float>::infinity();
    uint16_t best_packed = 0;

    for (const auto& ce : p->ordered_children) {
        float v;
        if (!qmm_cand(ce.child.get(), gate, v)) continue;
        if (!found || qmm_better(stm, v, best)) {
            if (found) second = best;
            best = v;
            best_packed = ce.packed_move;
            found = true;
        } else if (qmm_better(stm, v, second)) {
            second = v;
        }
    }

    p->Qmm_is_set = found;
    if (!found) return;
    p->Qmm = best;
    p->Qmm_second = second;
    p->Qmm_best_packed = best_packed;
}

// Incremental update of p's Qmm after a backup through its child ch.
// Qmm_second is never lowered outside a rescan, so it can only be stale-high;
// an owner that still beats it is therefore still the true best.
// Eligibility only grows, so an ineligible ch cannot change anything.
static void qmm_update(MCTSNode* p, const MCTSNode* ch, int gate, int min_visits) {
    if (p->n_done < min_visits) return;

    float v;
    if (!qmm_cand(ch, gate, v)) return;
    if (!p->Qmm_is_set) {
        qmm_rescan(p, gate);
        return;
    }
    const float stm = p->get_stm_pov();

    if (ch->packed_from_parent == p->Qmm_best_packed) {
        p->Qmm = v;
        if (qmm_better(stm, p->Qmm_second, v)) qmm_rescan(p, gate);
        return;
    }

    if (qmm_better(stm, v, p->Qmm)) {
        p->Qmm_second = p->Qmm;
        p->Qmm = v;
        p->Qmm_best_packed = ch->packed_from_parent;
    } else if (qmm_better(stm, v, p->Qmm_second)) {
        p->Qmm_second = v;
    }
}

// n's Qmm leader just changed to a different move. A pending mate
// must-visit blocks the force; the mate slot for n is always written in the
// child's backprop iteration, before n's own Qmm update.
void MCTSTree::on_qmm_new_best(MCTSNode* n) {
    if (!params_.qmm_force) return;
    if (n->must_visit_packed.load(std::memory_order_acquire)) return;
    n->qmm_force_packed.store(n->Qmm_best_packed, std::memory_order_release);
}

// Public wrapper: acquires the lock and delegates to the nolock variant.
void MCTSTree::back_up_along_path(MCTSNode* leaf, WDL wdl) {
    if (!leaf) return;

    //std::lock_guard<std::mutex> g(tree_mutex_);
    back_up_along_path_nolock(leaf, wdl);
}

// Nolock variant: caller must hold tree_mutex_.
//  Accumulates p_win/p_draw/p_loss and recomputes Q.
void MCTSTree::back_up_along_path_nolock(MCTSNode* leaf, WDL wdl) {
    if (!leaf) return;

    // raw throughout; vscale applies only at selection (select_q). The leaf
    // decides network vs terminal for every node on the path.
    const bool is_terminal = leaf->is_terminal;
    const float v_scalar = wdl.win - wdl.loss;
    MCTSNode* last = nullptr;

    for (MCTSNode* n = leaf; n; n = n->parent) {
        MCTSNode* prev = last;   // the child just finalised, null at the leaf
        last = n;

        // WDL accumulation and Q recompute always happen, including at root.
        // Capture q_pre before the update for Qdelta_sign below.
        const float q_pre = n->Q;
        n->p_win  += wdl.win;
        n->p_draw += wdl.draw;
        n->p_loss += wdl.loss;
        if (is_terminal) {
            n->p_win_t  += wdl.win;
            n->p_loss_t += wdl.loss;
        } else {
            n->p_win_nt  += wdl.win;
            n->p_loss_nt += wdl.loss;
        }
        n->W      += v_scalar;
        ++n->n_done;
        // Pending descents affect U through N, but do not dilute the value mean.
        n->Q = n->W / static_cast<float>(n->n_done);
        if (prev) {
            const uint16_t old_owner = n->Qmm_is_set ? n->Qmm_best_packed : 0;
            qmm_update(n, prev, qmm_gate_visits(), params_.qmm_min_visits);
            if (old_owner && n->Qmm_best_packed != old_owner) on_qmm_new_best(n);
        }

        if (n == root_.get() && !contempt_latched_ && latch_contempt_nolock())
            refresh_contempt_nolock();
        n->Q_eff = contempt_q_eff(n);

        MCTSNode* p = n->parent;
        if (!p) continue;  // root: skip parent-dependent updates

        const float pov = p->get_stm_pov();

        // Only root+1 carries these: ChildDetail is the sole consumer and it
        // reads root's children. Crediting visit_share here rather than at
        // selection makes the unit one delivered visit, so a BLOCKED descent
        // -- which never backs up -- credits nothing.
        if (p == root_.get()) {
            // sign of (v - Q_pre) relative to STM POV
            const float s = ((v_scalar > q_pre) - (v_scalar < q_pre)) * pov;
            n->Qdelta_sign = n->Qdelta_sign * qdelta_d_ + qdelta_a_ * s;
            n->Qema = n->Qema * qema_d_ + qema_a_ * v_scalar;
            n->update_visit_share(p->visit_count() - 1, true);
        }

        if (is_terminal) {
            const bool stm_wins = (pov * v_scalar > 0.0f);
            if (stm_wins) {
                p->set_must_visit_packed(n->packed_from_parent);
            } else if (v_scalar != 0.0f) {
                n->performance_penalty.fetch_add(1);
            }
        }
    }

    if (last != root_.get()) {
        std::fprintf(stderr,
            "[MCTS] backprop chain did not end at root: leaf_uci=%s last_uci=%s\n",
            leaf->uci_str().c_str(),
            last ? last->uci_str().c_str() : "<null>"
        );
    }
}

// pairs are (packed_move, policy_idx) in movegen order
static void fill_uniform_children(
    MCTSNode* node, const std::vector<std::pair<uint16_t, uint16_t>>& pairs) {
    node->ordered_children.clear();

    const size_t n = pairs.size();
    if (n == 0) {
        node->is_expanded = false;
        return;
    }

    const float u = 1.0f / static_cast<float>(n);
    node->ordered_children.reserve(n);
    for (const auto& p : pairs) {
        MCTSNode::ChildEntry ce;
        ce.move_idx    = p.second;
        ce.packed_move = p.first;
        ce.child.reset(nullptr);
        ce.prior = u;
        node->ordered_children.emplace_back(std::move(ce));
    }

    node->is_expanded = true;
    node->children_have_priors = false;
}

void MCTSTree::expand_with_uniform_priors_nolock(MCTSNode* node) {
    if (!node) return;
    chess::Movelist ml;
    chess::movegen::legalmoves(ml, node->board.raw_board());
    fill_uniform_children(node, node->board.packed_pairs_from_moves(ml));
}

void MCTSTree::expand_with_uniform_priors(MCTSNode* node) {
    if (!node) return;
    //std::lock_guard<std::mutex> g(tree_mutex_);
    expand_with_uniform_priors_nolock(node);
}

void MCTSTree::expand_with_uniform_priors(MCTSNode* node,
                                          const chess::Movelist& ml) {
    if (!node) return;
    fill_uniform_children(node, node->board.packed_pairs_from_moves(ml));
}

void MCTSTree::expand_with_priors(MCTSNode* node,
    const std::vector<PriorEntry>& priors) {
    if (!node) return;

    // Always called on a node with no children (priors cache fast-path).
    // Incoming priors are already sorted by prior desc (stored that way in CacheEntry).
    const size_t n = priors.size();

    // clear() to match expand_with_uniform_priors. Free when already empty,
    // which the comment above says is always -- so this only matters if that
    // ever stops being true.
    node->ordered_children.clear();
    node->ordered_children.reserve(n);
    for (const auto& pp : priors) {
        MCTSNode::ChildEntry ce;
        ce.move_idx    = pp.move_idx;
        ce.packed_move = pp.packed_move;
        ce.prior       = pp.prior;
        ce.raw_prior   = pp.raw_prior;
        ce.child.reset(nullptr);
        node->ordered_children.emplace_back(std::move(ce));
    }

    node->is_expanded = true;
    node->children_have_priors = true;
}

void MCTSTree::apply_root_noise_nolock(float eps, float alpha) {
    if (eps <= 0.0f || alpha <= 0.0f) return;

    MCTSNode* r = root_.get();
    if (!r) return;

    // Scale eps by ply: 1.5x 0-12, full 13-30, half 31-60, none 61+.
    // The ratios and ply splits may be parameterized later.
    const size_t ply = r->board.game_ply();
    if (ply > 60) return;
    if (ply > 30) eps *= 0.5f;
    else if (ply <= 12) eps = std::min(1.5f * eps, 1.0f);

    if (!r->is_expanded) {
        expand_with_uniform_priors_nolock(r);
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

    std::stable_sort(r->ordered_children.begin(), r->ordered_children.end(),
                     [](const MCTSNode::ChildEntry& a, const MCTSNode::ChildEntry& b){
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
    std::stable_sort(node->ordered_children.begin(), node->ordered_children.end(),
                     [](const MCTSNode::ChildEntry& a, const MCTSNode::ChildEntry& b) {
                         int na = a.child ? a.child->visit_count() : 0;
                         int nb = b.child ? b.child->visit_count() : 0;
                         return na > nb;
                     });
}

// A promoted subtree carries N, W and Q -- those are maintained at every depth
// because PUCT needs Q_eff -- but no EMA history, since Qema, Qdelta_sign and
// visit_share only accumulate at root+1. Seed them at their natural priors so
// RSC does not read zeros on the first look after an advance. Qema starts at
// the current mean, Qdelta_sign has no trend to report yet, and visit_share
// starts at the empirical share, which is what the EMA estimates anyway.
void MCTSTree::seed_new_root_plus_one() {
    MCTSNode* r = root_.get();
    if (!r) return;

    const int rn = r->visit_count();
    if (rn <= 0) return;
    const float inv = 1.0f / static_cast<float>(rn);

    for (auto& ce : r->ordered_children) {
        MCTSNode* ch = ce.child.get();
        if (!ch) continue;
        ch->Qema = ch->Q;
        ch->Qdelta_sign = 0.0f;
        ch->visit_share = static_cast<float>(ch->visit_count()) * inv;
        // match the tick convention used everywhere else: parent N minus one
        ch->last_visit = rn - 1;
    }
}

void MCTSTree::add_root_dirichlet_noise(float eps, float alpha) {
    if (eps <= 0.0f || alpha <= 0.0f) return;
    std::lock_guard<std::mutex> g(tree_mutex_);
    apply_root_noise_nolock(eps, alpha);
    noise_added_ = true;
}

float MCTSTree::contempt_q_eff(const MCTSNode* n) const {
    const int completed = n->n_done;
    // terminals included: decisive ones carry no draw mass, so only terminal
    // draws (repetition, stalemate, 50-move) pick up the penalty
    if (completed <= 0) return n->Q;
    const float pd = n->p_draw / static_cast<float>(completed);
    return n->Q - contempt_dir_ * params_.contempt_fight_c * contempt_t_ * pd;
}

// Reads the root's Q once enough results have landed and holds the decision
// until the root moves. Until then direction and strength stay zero, so
// selection is neutral, and backprop retries on each root update. Completed
// results are counted from the WDL sums: visit_count includes in-flight sims.
bool MCTSTree::latch_contempt_nolock() {
    contempt_dir_ = 0.0f;
    contempt_t_ = 0.0f;
    MCTSNode* r = root_.get();
    const float completed = r ? r->p_win + r->p_draw + r->p_loss : 0.0f;
    contempt_latched_ = completed >= static_cast<float>(params_.contempt_min_completed);
    if (!contempt_latched_) return false;

    const float q = r->Q;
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

// Restamps every visited node's Q_eff with the current decision, so a reused
// subtree or a settings change does not keep a stale bias.
void MCTSTree::refresh_contempt_nolock() {
    MCTSNode* r = root_.get();
    if (!r) return;
    std::vector<MCTSNode*> stack{r};
    while (!stack.empty()) {
        MCTSNode* n = stack.back();
        stack.pop_back();
        if (n->visit_count() > 0) n->Q_eff = contempt_q_eff(n);
        for (auto& ce : n->ordered_children)
            if (ce.child) stack.push_back(ce.child.get());
    }
}


std::vector<MCTSNode*> MCTSTree::pop_pending_to_inflight() {
    uint32_t cur_epoch = tree_epoch_;

    std::vector<MCTSNode*> out;
    out.reserve(pending_nodes_.size());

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
    }

    pending_nodes_.clear();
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
    pending_nodes_.push_back(WorkItem{n, tree_epoch_});
    return n->zobrist;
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
        if (node->get_stm_pov() < 0.0f) std::swap(wdl_white_pov.win, wdl_white_pov.loss);
        const float q_stm_inf = re->wdl.win - re->wdl.loss;  // re->wdl is STM-POV
        std::vector<PriorEntry> built_priors = build_priors(node, re, q_stm_inf);

        apply_result(node, built_priors, wdl_white_pov, /*cache=*/true);

        node->is_inflight = false;

        inflight_nodes_[i] = inflight_nodes_.back();
        inflight_nodes_.pop_back();
    }
}

std::vector<PriorEntry>
MCTSTree::build_priors(MCTSNode* node, const RawEntry* re, float q_stm) const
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

    // Softmax over legal move logits, then apply uniform_eps + prior_clip_max.
    const auto& policy_vec = re->p_policy;
    const auto& pairs = node->ordered_children;

    std::vector<PriorEntry> built_priors;
    built_priors.reserve(pairs.size());

    float max_logit = -1e30f;
    for (const auto& ce : pairs) {
        const float logit = policy_vec[ce.move_idx];
        if (logit > max_logit) max_logit = logit;
    }

    float sum_exp = 0.0f;
    for (const auto& ce : pairs) {
        const float e = std::exp(policy_vec[ce.move_idx] - max_logit);
        built_priors.push_back({ce.packed_move, ce.move_idx, e, 0.0f});
        sum_exp += e;
    }

    const float k = static_cast<float>(built_priors.size());
    if (sum_exp > 0.0f) {
        const float inv = 1.0f / sum_exp;
        for (auto& mp : built_priors) mp.prior *= inv;
    } else if (k > 0.0f) {
        const float u = 1.0f / k;
        for (auto& mp : built_priors) mp.prior = u;
    }

    // snapshot raw softmax priors before any fudging
    for (auto& mp : built_priors) mp.raw_prior = mp.prior;

    if (k > 0.0f) {
        // Unified uniform_eps + prior_clip_max: one blend toward uniform. eps is
        // the larger of uniform_eps and the amount needed to pull the top mass
        // down to prior_clip_max (only when k >= 5). Convex blend keeps sum = 1.
        const float u = 1.0f / k;
        float eps = params_.prior_uniform_eps;
        if (params_.prior_clip_max < 1.0f && k >= 5.0f) {
            float top = 0.0f;
            for (const auto& mp : built_priors) top = std::max(top, mp.prior);
            if (top > params_.prior_clip_max && top > u)
                eps = std::max(eps, (top - params_.prior_clip_max) / (top - u));
        }
        if (eps > 0.0f) {
            const float one_minus = 1.0f - eps;
            for (auto& mp : built_priors)
                mp.prior = one_minus * mp.prior + eps * u;
        }

        // Prior temperature scaling: sharpen high-entropy distributions toward target
        if (params_.tempscale_entropy_target > 0.0f && k >= 5.0f && q_stm >= params_.tempscale_trigger_q) {
            float H = 0.0f;
            for (const auto& mp : built_priors)
                if (mp.prior > 0.0f) H -= mp.prior * std::log(mp.prior);
            const float log_k = std::log(k);
            const float ne = H / log_k;

            if (ne > params_.tempscale_entropy_target) {
                const float u_ts = 1.0f / k;
                const float one_minus_eps = 1.0f - params_.prior_uniform_eps;
                const size_t sz = built_priors.size();

                std::vector<float> cand(sz);
                float lo = 0.3f, hi = 1.0f, best = 0.75f, best_dist = 1e30f;

                for (int iter = 0; iter < 5; ++iter) {
                    const float mid = (lo + hi) * 0.5f;
                    const float inv_mid = 1.0f / mid;

                    float sum_p = 0.0f;
                    for (size_t j = 0; j < sz; ++j) {
                        cand[j] = std::pow(built_priors[j].raw_prior, inv_mid);
                        sum_p += cand[j];
                    }
                    const float inv_sum = (sum_p > 0.0f) ? 1.0f / sum_p : u_ts;
                    float s2 = 0.0f;
                    for (size_t j = 0; j < sz; ++j) {
                        float p = one_minus_eps * (cand[j] * inv_sum) + params_.prior_uniform_eps * u_ts;
                        p = std::min(p, params_.prior_clip_max);
                        cand[j] = p;
                        s2 += p;
                    }
                    const float inv_s2 = (s2 > 0.0f) ? 1.0f / s2 : u_ts;
                    float H_mid = 0.0f;
                    for (size_t j = 0; j < sz; ++j) {
                        cand[j] *= inv_s2;
                        if (cand[j] > 0.0f) H_mid -= cand[j] * std::log(cand[j]);
                    }
                    const float ne_mid = H_mid / log_k;

                    if (ne_mid < ne) {
                        const float dist = std::abs(ne_mid - params_.tempscale_entropy_target);
                        if (dist < best_dist) { best = mid; best_dist = dist; }
                        if (dist < 0.05f) break;
                    }
                    if (ne_mid < params_.tempscale_entropy_target) lo = mid;
                    else hi = mid;
                }

                // apply best T: same pipeline
                float sum_b = 0.0f;
                const float inv_best = 1.0f / best;
                for (auto& mp : built_priors) {
                    mp.prior = std::pow(mp.raw_prior, inv_best);
                    sum_b += mp.prior;
                }
                const float inv_sum_b = (sum_b > 0.0f) ? 1.0f / sum_b : u_ts;
                float s_final = 0.0f;
                for (auto& mp : built_priors) {
                    mp.prior = one_minus_eps * (mp.prior * inv_sum_b) + params_.prior_uniform_eps * u_ts;
                    mp.prior = std::min(mp.prior, params_.prior_clip_max);
                    s_final += mp.prior;
                }
                const float inv_f = (s_final > 0.0f) ? 1.0f / s_final : u_ts;
                for (auto& mp : built_priors)
                    mp.prior *= inv_f;
            }
        }
    }

    return built_priors;
}


void MCTSTree::filter_queues_for_new_root(MCTSNode* new_root, uint32_t new_epoch) {
    size_t i = 0;
    while (i < pending_nodes_.size()) {
        WorkItem& wi = pending_nodes_[i];
        MCTSNode* n = wi.node;

        bool keep = false;
        if (n) {
            MCTSNode* cur = n;
            while (cur) {
                if (cur == new_root) {
                    keep = true;
                    break;
                }
                cur = cur->parent;
            }
        }

        if (!keep) {
            if (n) n->is_pending = false;
            pending_nodes_[i] = pending_nodes_.back();
            pending_nodes_.pop_back();
            continue;
        }

        wi.epoch = new_epoch;
        n->queued_epoch = new_epoch;
        ++i;
    }

    i = 0;
    while (i < inflight_nodes_.size()) {
        WorkItem& wi = inflight_nodes_[i];
        MCTSNode* n = wi.node;

        bool keep = false;
        if (n) {
            MCTSNode* cur = n;
            while (cur) {
                if (cur == new_root) {
                    keep = true;
                    break;
                }
                cur = cur->parent;
            }
        }

        if (!keep) {
            if (n) n->is_inflight = false;
            inflight_nodes_[i] = inflight_nodes_.back();
            inflight_nodes_.pop_back();
            continue;
        }

        wi.epoch = new_epoch;
        n->queued_epoch = new_epoch;
        ++i;
    }
}

bool MCTSTree::advance_root(const std::string& mv) {
    std::lock_guard<std::mutex> g(tree_mutex_);
    last_path_.clear();
    release_blocked_queue();   // raw node pointers do not survive the promotion
    noise_added_ = false;
    sharp_by_depth_.fill(0);
    gap_block_ = GapBlock{};

    auto old_root = std::move(root_);
    if (!old_root) return false;

    // Try to reuse an existing instantiated subtree.
    // Force reuse when in matelock (|Q| > 0.9) even if tree_reuse is off —
    // restarting cold would throw away a locked mate line. Never with the
    // search controller on: it only knows searches that start from a fresh root.
    bool force_reuse = std::abs(old_root->Q) > 0.9f;
    if (!params_.ctrl_enable && (params_.tree_reuse || force_reuse)) {
        // one parse at the boundary instead of a scan over uci strings
        const uint16_t mv_packed = old_root->board.packed_from_uci(mv);

        for (auto it = old_root->ordered_children.begin();
             it != old_root->ordered_children.end();
             ++it) {
            if (it->packed_move != mv_packed || !it->child) continue;

            auto new_root = std::move(it->child);
            new_root->parent = nullptr;
            old_root->ordered_children.erase(it);

            tree_epoch_ += 1;
            filter_queues_for_new_root(new_root.get(), tree_epoch_);

            root_ = std::move(new_root);
            root_->search_context_cache.reset();
            latch_contempt_nolock();
            refresh_contempt_nolock();

            // promoted children were depth-2 and carry no EMA history
            seed_new_root_plus_one();

            // reused subtree already has priors — apply noise now
            if (root_->children_have_priors && params_.noise_on_) {
                apply_root_noise_nolock(params_.dirichlet_eps, params_.dirichlet_alpha);
                noise_added_ = true;
            }

            return true;
        }
    }

    // No reuse: create a fresh root (old tree will be discarded).
    // Trim here and only here: the whole subtree copies from this board, so one
    // trim per move bounds every node without touching child creation.
    backend::Board nb = old_root->board;
    nb.prepare_for_push(std::max<size_t>(
        static_cast<size_t>(nb.halfmove_clock()) + 2, backend::HISTORY_FLOOR));
    if (!nb.push_uci(mv)) {
        root_ = std::move(old_root);
        return false;
    }

    tree_epoch_ += 1;
    pending_nodes_.clear();
    inflight_nodes_.clear();

    root_ = std::make_unique<MCTSNode>(nb, nullptr, uint16_t(0),
                                       params_.recent_visits_span);
    root_->zobrist = node_key(nb);
    latch_contempt_nolock();   // fresh root: resets to neutral until warmed up
    return true;
}

std::vector<std::pair<std::string, int>> MCTSTree::root_child_visits() const {
    const MCTSNode* r = root_.get();
    std::vector<std::pair<std::string, int>> rows;
    if (!r) return rows;
    rows.reserve(r->ordered_children.size());
    for (const auto& ce : r->ordered_children) {
        const std::string& mv = backend::Board::uci_from_packed(ce.packed_move);
        const MCTSNode* ch = ce.child.get();
        int nvis = ch ? ch->visit_count() : 0;
        rows.emplace_back(mv, nvis);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b){
        return a.second > b.second;
    });

    return rows;
}

std::pair<std::string, const MCTSNode*> MCTSTree::best() const {
    const MCTSNode* r = root_.get();
    if (!r || r->ordered_children.empty()) return {"", nullptr};

    // most visited, ties broken as ranked_children does. The child is
    // nullptr when nothing under the root has been visited yet, so the move
    // comes off the ChildEntry.
    const auto top = ranked_children(root_.get(), 1);
    if (top.empty()) return {"", nullptr};
    const auto& ce = r->ordered_children[top[0]];
    if (ce.move_idx == 0xFFFF) return {"", nullptr};
    return { backend::Board::uci_from_packed(ce.packed_move), ce.child.get() };
}

std::vector<ChildDetail> MCTSTree::root_child_details() {
    std::vector<ChildDetail> out;
    MCTSNode* r = root_.get();
    if (!r) return out;

    int tick = r->visit_count() - 1;

    out.reserve(r->ordered_children.size());
    for (const auto& ce : r->ordered_children) {
        MCTSNode* ch = ce.child.get();

        ChildDetail cd;
        cd.uci = backend::Board::uci_from_packed(ce.packed_move);
        cd.prior = ce.prior;
        cd.raw_prior = ce.raw_prior;

        if (ch) {
            // need to do this first to capture true last visit
            cd.last_visit = ch->last_visit;
            cd.boosted_N = ch->boosted_N;
            ch->update_visit_share(tick, false);
            cd.N = ch->visit_count();
            cd.Q = ch->Q;
            cd.Qema = ch->Qema;
            cd.Qdelta_sign = ch->Qdelta_sign;
            cd.is_terminal = ch->is_terminal;
            cd.value = ch->value.win - ch->value.loss;
            // completed backups only; N also counts pending descents
            const float inv = (ch->n_done > 0) ? 1.0f / static_cast<float>(ch->n_done) : 0.0f;
            cd.win  = ch->p_win  * inv;
            cd.draw = ch->p_draw * inv;
            cd.loss = ch->p_loss * inv;
            cd.visit_share = ch->visit_share;
            // below the gate, report the plain mean
            if (!qmm_cand(ch, qmm_gate_visits(), cd.Qmm)) qmm_cand(ch, 1, cd.Qmm);
            cd.forced_N = ch->forced_N;
            cd.n_done = ch->n_done;
            cd.Q_eff = ch->Q_eff;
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
    const MCTSNode* r = root_.get();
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
            const MCTSNode* ch = ce.child.get();
            if (ch) st.emplace_back(ch, d + 1);
        }
    }

    float avg = (total_v > 0) ? (sum_vd / total_v) : 0.0f;
    return {avg, dmax};
}

std::vector<PVItem> MCTSTree::principal_variation(int max_len, const std::string& start_move) const {
    std::vector<PVItem> pv;
    const MCTSNode* node = root_.get();
    if (!node || max_len <= 0) return pv;

    pv.reserve(static_cast<size_t>(max_len));

    for (int depth = 0; depth < max_len; ++depth) {
        if (node->ordered_children.empty()) break;

        uint16_t best_idx = 0xFFFF;
        const MCTSNode* best_ch = nullptr;
        int best_N = -1;
        float best_prior = 0.0f;

        // at depth 0 with a requested start move, pin to that child if visited
        if (depth == 0 && !start_move.empty()) {
            const uint16_t start_packed = node->board.packed_from_uci(start_move);
            for (const auto& ce : node->ordered_children) {
                if (ce.packed_move != start_packed) continue;
                const MCTSNode* ch = ce.child.get();
                if (!ch) break;
                const int N = ch->visit_count();
                if (N > 0) {
                    best_idx   = ce.move_idx;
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
                if (ce.child) {
                    best_N     = ce.child->visit_count();
                    best_idx   = ce.move_idx;
                    best_ch    = ce.child.get();
                    best_prior = ce.prior;
                }
            }
        }

        if (best_idx == 0xFFFF || best_N <= 0 || !best_ch) break;

        float qmm = best_ch->Q;
        if (!qmm_cand(best_ch, qmm_gate_visits(), qmm)) qmm_cand(best_ch, 1, qmm);
        pv.push_back(PVItem{backend::Board::uci_from_packed(best_ch->packed_from_parent),
                            best_N, best_prior, best_ch->Q, qmm});
        node = best_ch;
    }
    return pv;
}

std::pair<
    std::optional<std::unordered_map<std::string, float>>,
    std::vector<ChildDetail>
> MCTSTree::robust_selection_criteria(int top_n, int min_visits) {
    if (top_n < 0) top_n = params_.rsc_top_n;
    if (min_visits < 0) min_visits = params_.rsc_min_visits;
    std::vector<ChildDetail> details = root_child_details();

    if (details.size() <= 1) {
        return {std::nullopt, std::move(details)};
    }

    if (top_n <= 0) {
        return {std::nullopt, std::move(details)};
    }

    if (min_visits < 0) {
        min_visits = 0;
    }

    const int k = std::min<int>(top_n, static_cast<int>(details.size()));

    std::vector<const ChildDetail*> top;
    top.reserve(k);
    for (int i = 0; i < k; ++i) {
        if (details[i].N >= min_visits) {
            top.push_back(&details[i]);
        }
    }

    if (top.empty()) {
        return {std::nullopt, std::move(details)};
    }

    const MCTSNode* r = root_.get();
    const float flip = (r && r->board.white_to_move()) ? 1.0f : -1.0f;

    auto minmax01 = [](const std::vector<float>& v) {
        std::vector<float> out;
        out.resize(v.size(), 0.5f);

        if (v.empty()) return out;

        float lo = v[0];
        float hi = v[0];
        for (float x : v) {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }

        if (hi <= lo) {
            return out;
        }

        const float inv = 1.0f / (hi - lo);
        for (size_t i = 0; i < v.size(); ++i) {
            out[i] = (v[i] - lo) * inv;
        }

        return out;
    };

    auto to_prob = [](const std::vector<float>& v01) {
        std::vector<float> out;
        out.resize(v01.size(), 0.0f);

        float s = 0.0f;
        for (float x : v01) s += x;

        if (s <= 0.0f) {
            const float invk = 1.0f / static_cast<float>(v01.size());
            for (size_t i = 0; i < v01.size(); ++i) out[i] = invk;
            return out;
        }

        const float inv = 1.0f / s;
        for (size_t i = 0; i < v01.size(); ++i) out[i] = v01[i] * inv;
        return out;
    };

    std::vector<float> v_vis;
    std::vector<float> v_q;
    std::vector<float> v_qe;
    std::vector<float> v_vs;
    std::vector<float> v_ds;

    v_vis.reserve(top.size());
    v_q.reserve(top.size());
    v_qe.reserve(top.size());
    v_vs.reserve(top.size());
    v_ds.reserve(top.size());

    for (const ChildDetail* d : top) {
        v_vis.push_back(static_cast<float>(d->N));
        v_q.push_back(flip * d->Q);
        v_qe.push_back(flip * d->Qema);
        v_vs.push_back(d->visit_share);
        v_ds.push_back(d->Qdelta_sign);
    }

    const std::vector<float> p_vis = to_prob(minmax01(v_vis));
    const std::vector<float> p_q = to_prob(minmax01(v_q));
    const std::vector<float> p_qe = to_prob(minmax01(v_qe));
    const std::vector<float> p_vs = to_prob(minmax01(v_vs));
    const std::vector<float> p_ds = to_prob(minmax01(v_ds));

    const float w = 0.2f;

    std::unordered_map<std::string, float> rsc;
    rsc.reserve(top.size());

    for (size_t i = 0; i < top.size(); ++i) {
        const float score =
            w * p_vis[i] +
            w * p_q[i] +
            w * p_qe[i] +
            w * p_vs[i] +
            w * p_ds[i];

        rsc[top[i]->uci] = score;
    }

    return {std::move(rsc), std::move(details)};
}

// --- tiered early-stop ---

void MCTSTree::reset_early_stop() {
    es_tripped_ = false;
    es_stop_reason_.clear();
    es_last_check_sims_ = 0;
    es_window_.clear();
    es_debug_rows_.clear();
    es_snapshots_.clear();
    tot_new_ = tot_cached_ = tot_terminal_ = tot_blocked_ = 0;
    move_start_ = std::chrono::steady_clock::now();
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
// Q gaps, tuned on real-NN check-ins (search_controller_model.md)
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
}  // namespace

void MCTSTree::snapshot_root_visits(std::vector<std::pair<uint16_t, int>>& out) const {
    out.clear();
    const MCTSNode* r = root_.get();
    if (!r) return;
    for (const auto& ce : r->ordered_children)
        out.emplace_back(ce.packed_move, ce.child ? ce.child->visit_count() : 0);
}

CheckInFeatures MCTSTree::build_check_in_features(LeaderStep& step) const {
    CheckInFeatures f{};
    step = LeaderStep{};
    const MCTSNode* r = root_.get();
    if (!r || r->ordered_children.empty()) return f;
    const auto& kids = r->ordered_children;
    const int n = static_cast<int>(kids.size());
    const chess::Board& bd = r->board.raw_board();
    const bool white = r->board.white_to_move();
    const float flip = white ? 1.0f : -1.0f;

    // the top-4 slots follow the play order (ranked_children)
    int top[4] = {-1, -1, -1, -1};
    int top_n[4] = {-1, -1, -1, -1};
    const auto ranked = ranked_children(root_.get(), 4);
    for (size_t s = 0; s < ranked.size(); ++s) {
        top[s] = ranked[s];
        top_n[s] = kids[ranked[s]].child ? kids[ranked[s]].child->visit_count() : 0;
    }
    long child_total = 0;
    int visited = 0;
    for (int i = 0; i < n; ++i) {
        const int cn = kids[i].child ? kids[i].child->visit_count() : 0;
        child_total += cn;
        visited += cn > 0;
    }

    f[0] = (ctrl_.checkins + 1) / CK_CHECKIN;
    const float backed = r->p_win + r->p_draw + r->p_loss;
    if (backed > 0.0f) {
        f[1] = (white ? r->p_win : r->p_loss) / backed;
        f[2] = r->p_draw / backed;
        f[3] = (white ? r->p_loss : r->p_win) / backed;
    }

    const float root_n = static_cast<float>(std::max(1, r->visit_count()));
    const int tick = r->visit_count() - 1;
    const float per_gain = 1.0f / static_cast<float>(
        std::max(1, r->visit_count() - ctrl_.last_root_n));
    float share[4] = {}, q[4] = {}, qema[4] = {}, qmm[4] = {};
    bool has_q[4] = {};
    int base = 4;
    for (int s = 0; s < 4; ++s) {
        const int width = s < 2 ? 11 : 12;
        if (top[s] < 0) { base += width; continue; }
        float* o = &f[base];
        if (s >= 2) *o++ = 1.0f;
        const auto& ce = kids[top[s]];
        const MCTSNode* c = ce.child.get();

        int prev = 0;
        for (const auto& [packed, visits] : ctrl_.last_visits)
            if (packed == ce.packed_move) { prev = visits; break; }
        int rank = 1;
        for (const auto& other : kids) rank += other.raw_prior > ce.raw_prior;
        const chess::Move m(ce.packed_move);
        const bool capture = bd.isCapture(m);

        share[s] = top_n[s] / root_n;
        o[0] = share[s];
        o[2] = (top_n[s] - prev) * per_gain;
        if (c && c->n_done > 0) {
            // below the gate, the plain mean, as root_child_details reports it
            float qmm_white = 0.0f;
            if (!qmm_cand(c, qmm_gate_visits(), qmm_white)) qmm_cand(c, 1, qmm_white);
            // visit_share decays lazily; bring it to the current tick
            const int idle = std::max(0, tick - c->last_visit);
            has_q[s] = true;
            // Same completed-backup mean used by PUCT.
            q[s] = flip * c->Q;
            qema[s] = flip * c->Qema;
            qmm[s] = flip * qmm_white;
            o[1] = c->visit_share * std::pow(c->vs_decay, static_cast<float>(idle));
            o[3] = q[s];
            o[4] = qema[s];
            o[5] = qmm[s];
            o[6] = c->Qdelta_sign;   // backup stores it in the root's STM POV
        }
        o[7] = ce.raw_prior;
        o[8] = rank / CK_PRIOR_RANK;
        o[9] = static_cast<float>(ce.sharp - capture);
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
    lead[4] = (q[0] - qmm[0]) * CK_Q_GAP;
    lead[5] = (qema[0] - best_qema) * CK_Q_GAP;
    lead[6] = share[0] - share[1];
    lead[7] = step.changes / CK_LEADER_CHANGES;
    lead[8] = (ctrl_.leaders.size() + step.is_new) / CK_LEADER_UNIQUE;

    float* dist = lead + 9;
    if (child_total > 0) {
        const float inv_total = 1.0f / static_cast<float>(child_total);
        float h = 0.0f, sq = 0.0f, kl = 0.0f;
        for (const auto& ce : kids) {
            const int cn = ce.child ? ce.child->visit_count() : 0;
            if (cn <= 0) continue;
            const float p = cn * inv_total;
            const float lp = std::log(p);
            h -= p * lp;
            sq += p * p;
            kl += p * (lp - std::log(std::max(ce.raw_prior, CK_PRIOR_FLOOR)));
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
    std::lock_guard<std::mutex> g(tree_mutex_);
    MCTSNode* r = root_.get();
    if (r && !r->sharp_tagged) r->tag_sharp_children();
    LeaderStep step;
    const CheckInFeatures f = build_check_in_features(step);
    commit_check_in_nolock(step);
    return f;
}

void MCTSTree::commit_check_in_nolock(const LeaderStep& step) {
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

float MCTSTree::active_vscale() const {
    if (params_.vscale_gate_q <= 0.0f) return params_.vscale;
    const MCTSNode* r = root_.get();
    const bool decided = r && r->n_done > 0 && std::fabs(r->Q) > params_.vscale_gate_q;
    return decided ? params_.vscale : 1.0f;
}

// --- search controller ---

void MCTSTree::root_value_unscaled(float& q, float& d) const {
    q = d = 0.0f;
    const MCTSNode* r = root_.get();
    const float backed = r ? r->p_win + r->p_draw + r->p_loss : 0.0f;
    if (backed <= 0.0f) return;
    // p_win/p_loss accumulate raw (white-POV) WDL, so vscale never enters
    q = (r->p_win - r->p_loss) / backed * r->get_stm_pov();
    d = r->p_draw / backed;
}

std::vector<int> MCTSTree::ranked_children(const MCTSNode* node, int k) const {
    std::vector<int> out;
    if (!node) return out;
    const auto& kids = node->ordered_children;
    const int n = static_cast<int>(kids.size());
    const float flip = node->board.white_to_move() ? 1.0f : -1.0f;
    const int tick = node->visit_count() - 1;
    struct Key { int n; float q, share, prior; };
    std::vector<Key> keys(n);
    for (int i = 0; i < n; ++i) {
        const MCTSNode* c = kids[i].child.get();
        Key& key = keys[i];
        key.n = c ? c->visit_count() : 0;
        // completed-backup mean W / n_done, side to move's POV; a child with
        // no completed backup has no value yet and ranks below any that do
        key.q = (c && c->n_done > 0) ? flip * c->W / static_cast<float>(c->n_done) : -INFINITY;
        // visit_share decays lazily; bring it to the current tick
        key.share = c ? c->visit_share * std::pow(c->vs_decay,
                        static_cast<float>(std::max(0, tick - c->last_visit))) : 0.0f;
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

void MCTSTree::ctrl_lock_nolock(uint16_t leader, float qual, float q, float d) {
    const float bar = params_.ctrl_ext_q0 -
        std::max(0.0f, std::fabs(q) - params_.ctrl_ext_absq0) * params_.ctrl_ext_slope;
    if (ctrl_ext_ < params_.ctrl_ext_max && params_.ctrl_ext_sims > 0 &&
        d < params_.ctrl_ext_d_max && qual < bar) {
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

void MCTSTree::ctrl_check_in_nolock(int root_n) {
    const ControllerModel* model = controller_model();
    if (!model) throw std::runtime_error("search controller: model unloaded mid-search");
    const auto t0 = std::chrono::steady_clock::now();
    MCTSNode* r = root_.get();
    if (!r->sharp_tagged) r->tag_sharp_children();
    if (!ctrl_state_.ready()) {
        ctrl_context_ = r->search_context_features();
        ctrl_state_.init(*model, ctrl_context_.data());
    }
    LeaderStep step;
    const CheckInFeatures f = build_check_in_features(step);
    commit_check_in_nolock(step);
    const auto probs = ctrl_state_.step(*model, f.data());
    const float stab = probs[0], qual = probs[1];
    float q, d;
    root_value_unscaled(q, d);
    ctrl_sum_.us += std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    if (ctrl_sum_.checkins++ == 0) ctrl_sum_.sims_max_start = params_.sims_max;
    ctrl_sum_.stab = stab;
    ctrl_sum_.qual = qual;

    const auto top = ranked_children(root_.get(), 2);
    const auto& kids = r->ordered_children;
    const uint16_t leader = top.empty() ? 0 : kids[top[0]].packed_move;
    auto visits = [&](int i) { return kids[i].child ? kids[i].child->visit_count() : 0; };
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
    // exact dominance against sims_max; at sims_max every lead counts and a
    // tie is a stop point too
    if (lead > params_.sims_max - root_n || root_n >= params_.sims_max) {
        ctrl_lock_nolock(leader, qual, q, d);
        ctrl_sum_.ext = ctrl_ext_;
        ctrl_sum_.rejected = ctrl_rejected_;
    }
}

double MCTSTree::bench_search_check_in_features(int reps) {
    std::lock_guard<std::mutex> g(tree_mutex_);
    MCTSNode* r = root_.get();
    if (r && !r->sharp_tagged) r->tag_sharp_children();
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

namespace {
float find_top5_share(const EsCheckinRow& row, const std::string& uci) {
    for (int i = 0; i < row.top5_n; ++i) {
        if (row.top5_uci[i] == uci) return row.top5_share[i];
    }
    return 0.0f;
}
}  // namespace

void MCTSTree::evaluate_early_stop(int sims_done) {
    auto [rsc, details] = robust_selection_criteria();
    if (details.size() < 2) {
        if (params_.es_record_all)
            es_snapshots_.push_back(take_snapshot(sims_done, rsc, details));
        return;
    }

    // details is already sorted by N descending (root_child_details).
    const int top5_n = std::min<int>(5, static_cast<int>(details.size()));
    long total_n = 0;
    for (int i = 0; i < top5_n; ++i) total_n += details[i].N;

    EsCheckinRow row;
    row.sims = sims_done;
    row.top5_n = top5_n;
    for (int i = 0; i < top5_n; ++i) {
        row.top5_uci[i] = details[i].uci;
        row.top5_share[i] = (total_n > 0)
            ? static_cast<float>(details[i].N) / static_cast<float>(total_n)
            : 1.0f / static_cast<float>(top5_n);
    }
    row.delta_12 = details[0].N - details[1].N;

    const MCTSNode* r = root_.get();
    const float flip = (r && r->board.white_to_move()) ? 1.0f : -1.0f;
    row.Q1 = details[0].Q;
    row.Qema1 = details[0].Qema;
    row.dQ12 = flip * (details[0].Q - details[1].Q);

    // JSD reference: previous checkin's top5 (filtered to this checkin's
    // top5 keys, renormalized), or normalized priors over ALL children on
    // the first checkin of this move -- same fallback shape as the deleted
    // Python record_es_check.
    float ref_vals[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ref_total = 0.0f;

    if (es_window_.empty()) {
        float prior_total = 0.0f;
        for (const auto& d : details) prior_total += d.prior;
        for (int i = 0; i < top5_n; ++i) {
            float p = 0.0f;
            for (const auto& d : details) {
                if (d.uci == row.top5_uci[i]) { p = d.prior; break; }
            }
            ref_vals[i] = (prior_total > 0.0f) ? p / prior_total : 0.0f;
            ref_total += ref_vals[i];
        }
    } else {
        const EsCheckinRow& prev = es_window_.back();
        for (int i = 0; i < top5_n; ++i) {
            ref_vals[i] = find_top5_share(prev, row.top5_uci[i]);
            ref_total += ref_vals[i];
        }
    }

    if (ref_total > 0.0f) {
        for (int i = 0; i < top5_n; ++i) ref_vals[i] /= ref_total;
    } else {
        for (int i = 0; i < top5_n; ++i) ref_vals[i] = 1.0f / static_cast<float>(top5_n);
    }

    double jsd = 0.0;
    for (int i = 0; i < top5_n; ++i) {
        const double pi = ref_vals[i];
        const double qi = row.top5_share[i];
        const double mi = 0.5 * (pi + qi);
        if (pi > 0.0) jsd += 0.5 * pi * std::log(pi / mi);
        if (qi > 0.0) jsd += 0.5 * qi * std::log(qi / mi);
    }
    row.jsd = jsd;

    es_window_.push_back(row);
    const size_t cap = static_cast<size_t>(
        std::max(params_.es_tier1_consec, params_.es_tier2_consec));
    if (es_window_.size() > cap) es_window_.erase(es_window_.begin());
    es_debug_rows_.push_back(row);

    // below sims_min the check-in is recorded but not eligible to stop.
    // Selfplay skips tier2 once tier1 passes; snapshots record both.
    int t1 = -1, t2 = -1;
    if (sims_done >= params_.sims_min) {
        t1 = tier1_check(rsc, details);
        if (t1 != 0 || params_.es_record_all) t2 = tier2_check(rsc, details);
    }
    const bool rules_pass = (t1 == 0 || t2 == 0);
    const std::string reason = !rules_pass ? "" : (t1 == 0 ? "tier1" : "tier2");

    // a stop here plays the leader; qmm_gap_block checks it
    std::string pick;
    bool gap_veto = false;
    if (rules_pass) {
        const ChildDetail& pd = details[0];
        pick = pd.uci;
        const float qmm_gap = flip * (pd.Qmm - pd.Q);
        gap_veto = params_.qmm_gap_block_on_ && qmm_gap < -params_.qmm_gap_block;
    }

    if (params_.es_record_all) {
        CheckinSnapshot s = take_snapshot(sims_done, rsc, details);
        s.jsd = row.jsd;
        s.delta_12 = row.delta_12;
        s.dQ12 = row.dQ12;
        s.tier1_fail = t1;
        s.tier2_fail = t2;
        s.would_stop = rules_pass && !gap_veto;
        s.reason = reason;
        s.pick = pick;
        s.gap_veto = gap_veto;
        es_snapshots_.push_back(std::move(s));
    }

    if (!rules_pass) return;
    if (gap_veto) {
        if (!gap_block_.sims) {
            gap_block_.sims = sims_done;
            gap_block_.leader = pick;
        }
        return;
    }
    if (params_.es_observe_only) return;
    es_tripped_ = true;
    es_stop_reason_ = reason;
}

CheckinSnapshot MCTSTree::take_snapshot(
        int sims,
        const std::optional<std::unordered_map<std::string, float>>& rsc,
        const std::vector<ChildDetail>& details) {
    CheckinSnapshot s;
    s.sims = sims;
    s.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - move_start_).count();
    s.tot_new = tot_new_;
    s.tot_cached = tot_cached_;
    s.tot_terminal = tot_terminal_;
    s.tot_blocked = tot_blocked_;
    s.inflight = static_cast<int>(pending_nodes_.size() + inflight_nodes_.size());

    const MCTSNode* r = root_.get();
    if (r) {
        s.n_done = r->n_done;
        s.root_Q = r->Q;
        s.root_Qmm = r->Qmm_is_set ? r->Qmm : r->Q;
        const int nv = r->visit_count();
        const float inv = (nv > 0) ? 1.0f / static_cast<float>(nv) : 0.0f;
        s.root_win = r->p_win * inv;
        s.root_draw = r->p_draw * inv;
        s.root_loss = r->p_loss * inv;
    }
    auto [avg_depth, max_depth] = depth_stats();
    s.avg_depth = avg_depth;
    s.max_depth = max_depth;

    float rsc_max = -std::numeric_limits<float>::infinity();
    for (const auto& d : details) {
        if (d.N <= 0) continue;
        s.children.push_back(d);
        float v = std::numeric_limits<float>::quiet_NaN();
        if (rsc) {
            auto it = rsc->find(d.uci);
            if (it != rsc->end()) {
                v = it->second;
                if (v > rsc_max) { rsc_max = v; s.rsc_argmax = d.uci; }
            }
        }
        s.rcs.push_back(v);
    }

    if (!s.children.empty())
        s.pv1_len = static_cast<int>(
            principal_variation(kSnapshotPvMax, s.children[0].uci).size());
    if (s.children.size() > 1)
        s.pv2_len = static_cast<int>(
            principal_variation(kSnapshotPvMax, s.children[1].uci).size());
    return s;
}

const std::vector<CheckinSnapshot>& MCTSTree::gather_stop_stats() {
    const MCTSNode* r = root_.get();
    if (params_.es_record_all && r) {
        const int sims = r->visit_count();
        if (es_snapshots_.empty() || es_snapshots_.back().sims != sims) {
            auto [rsc, details] = robust_selection_criteria();
            es_snapshots_.push_back(take_snapshot(sims, rsc, details));
        }
    }
    return es_snapshots_;
}

std::optional<CheckinSnapshot> MCTSTree::latest_checkin() const {
    if (es_snapshots_.empty()) return std::nullopt;
    return es_snapshots_.back();
}

// Returns the first failing condition, 0 when every condition passes.
// 8 = not enough check-ins in the window yet.
int MCTSTree::tier1_check(const std::optional<std::unordered_map<std::string, float>>& rsc,
                          const std::vector<ChildDetail>& details) {
    const int n = params_.es_tier1_consec;
    if (static_cast<int>(es_window_.size()) < n) return 8;

    const size_t start = es_window_.size() - static_cast<size_t>(n);
    const std::string top = es_window_.back().top_uci();

    for (size_t i = start; i < es_window_.size(); ++i) {
        const EsCheckinRow& c = es_window_[i];
        if (c.top_uci() != top) return 1;                                   // cond 1
        if (c.jsd > params_.es_tier1_jsd_thresh) return 2;                  // cond 2
        if (i > start && c.jsd > es_window_[i - 1].jsd + 0.0005) return 3;  // cond 3, epsilon tolerance
        if (i > start && c.delta_12 < es_window_[i - 1].delta_12) return 4; // cond 4
    }

    // cond 5, stop-time only: top-visited move is also the RSC argmax,
    // clears the visit-share floor, and beats the runner-up by the margin.
    if (!rsc || details.empty() || details[0].uci != top) return 5;

    const MCTSNode* r5 = root_.get();
    const float flip5 = (r5 && r5->board.white_to_move()) ? 1.0f : -1.0f;

    if (rsc->size() < 2) {
        // A mega-runaway: everything but the leader stayed under
        // rsc_min_visits, so there's nothing to margin-compare against.
        // That's maximum confidence, not missing evidence -- fall back to
        // "has d0's own Q converged with its recent-form Qema" instead.
        if (flip5 * (details[0].Q - details[0].Qema) >= 0.15f) return 5;
    } else {
        std::string rsc_argmax;
        float rsc_max = -std::numeric_limits<float>::infinity();
        for (const auto& kv : *rsc) {
            if (kv.second > rsc_max) { rsc_max = kv.second; rsc_argmax = kv.first; }
        }
        if (rsc_argmax != top) return 5;
        if (details[0].visit_share < params_.rsc_visit_share_floor) return 5;

        std::vector<float> vals;
        vals.reserve(rsc->size());
        for (const auto& kv : *rsc) vals.push_back(kv.second);
        std::sort(vals.begin(), vals.end(), std::greater<float>());
        if ((vals[0] - vals[1]) < params_.rsc_margin) return 5;
    }

    // cond 6, stop-time only
    const EsCheckinRow& last = es_window_.back();
    if (last.dQ12 <= params_.es_tier1_dq12_floor) return 6;

    // cond 7, stop-time only, veto: Qema has recently dropped and Q (the
    // slow, large-N average) hasn't caught up to reflect it yet. STM-POV,
    // same flip convention as the rest of the tree's Q/Qema comparisons.
    const MCTSNode* r = root_.get();
    const float flip = (r && r->board.white_to_move()) ? 1.0f : -1.0f;
    if (flip * (last.Q1 - last.Qema1) >= params_.es_tier1_qema_veto) return 7;

    return 0;
}

// Returns the first failing condition, 0 when every condition passes:
// 1 jsd, 2 top-2 left the top-3, 3 RSC nominee not one of the top-2,
// 4 nominee has the worst Qema, 5 nominee has the worst trend,
// 8 = not enough check-ins in the window yet.
int MCTSTree::tier2_check(const std::optional<std::unordered_map<std::string, float>>& rsc,
                          const std::vector<ChildDetail>& details) {
    const int n = params_.es_tier2_consec;
    if (static_cast<int>(es_window_.size()) < n) return 8;

    const size_t start = es_window_.size() - static_cast<size_t>(n);
    const EsCheckinRow& last = es_window_.back();
    if (last.top5_n < 2) return 8;
    const std::string cur_top1 = last.top_uci();
    const std::string cur_top2 = last.second_uci();

    for (size_t i = start; i < es_window_.size(); ++i) {
        const EsCheckinRow& c = es_window_[i];
        if (c.jsd >= params_.es_tier2_jsd_thresh) return 1;
        bool has1 = false, has2 = false;
        for (int k = 0; k < std::min(3, c.top5_n); ++k) {
            if (c.top5_uci[k] == cur_top1) has1 = true;
            if (c.top5_uci[k] == cur_top2) has2 = true;
        }
        if (!has1 || !has2) return 2;
    }

    if (!rsc || details.size() < 2) return 3;

    std::string nominee;
    float nom_score = -std::numeric_limits<float>::infinity();
    for (const auto& kv : *rsc) {
        if (kv.second > nom_score) { nom_score = kv.second; nominee = kv.first; }
    }
    if (nominee != cur_top1 && nominee != cur_top2) return 3;

    // Nominee must not have the worst Qema or worst trend (Qdelta_sign) of
    // the up-to-rsc_top_n RSC candidates -- guards against quietly locking
    // in a poorly-performing-but-recently-visited move. Qema is white-POV,
    // Qdelta_sign is already STM-POV.
    const MCTSNode* r = root_.get();
    const float flip = (r && r->board.white_to_move()) ? 1.0f : -1.0f;
    const ChildDetail* nom_detail = nullptr;
    float worst_qema = std::numeric_limits<float>::infinity();
    float worst_dq = std::numeric_limits<float>::infinity();
    const int k = std::min<int>(params_.rsc_top_n, static_cast<int>(details.size()));
    for (int i = 0; i < k; ++i) {
        if (details[i].uci == nominee) nom_detail = &details[i];
        worst_qema = std::min(worst_qema, flip * details[i].Qema);
        worst_dq = std::min(worst_dq, details[i].Qdelta_sign);
    }
    if (!nom_detail) return 3;
    if (flip * nom_detail->Qema <= worst_qema) return 4;
    if (nom_detail->Qdelta_sign <= worst_dq) return 5;

    return 0;
}

int MCTSTree::effective_mbs(int base, int start_cap) const {
    std::lock_guard<std::mutex> g(tree_mutex_);
    const int root_n = root_ ? root_->visit_count() : 0;
    float start = 0.5f * static_cast<float>(params_.sims_max);
    if (start_cap > 0) start = std::min(start, static_cast<float>(start_cap));
    return (root_n > start) ? 2 * base : base;
}

uint64_t MCTSTree::node_key(const backend::Board& b, int rep) const {
    return rep < 0 ? b.cache_key() : b.cache_key(rep);
}


MCTSTree::NNResult MCTSTree::emulate_nn_result() const {
    NNResult result;
    std::lock_guard<std::mutex> g(tree_mutex_);
    const MCTSNode* r = root_.get();
    if (!r || !r->is_expanded || !r->children_have_priors) return result;

    result.value = r->value.win - r->value.loss;
    result.wdl   = r->value;
    result.raw_priors.reserve(r->ordered_children.size());
    for (const auto& ce : r->ordered_children)
        result.raw_priors.emplace_back(backend::Board::uci_from_packed(ce.packed_move), ce.raw_prior);

    // opportunistic mass_on_legal — only computable if raw cache entry still alive
    const RawEntry* re = raw_policy_cache().lookup(r->zobrist);
    if (re && re->has_policy && !r->ordered_children.empty()) {
        const auto& policy_vec = re->p_policy;
        float max_logit = *std::max_element(policy_vec.begin(), policy_vec.end());
        float sum_all = 0.0f, sum_legal = 0.0f;
        for (const float v : policy_vec)
            sum_all += std::exp(v - max_logit);
        for (const auto& ce : r->ordered_children)
            sum_legal += std::exp(policy_vec[ce.move_idx] - max_logit);
        if (sum_all > 0.0f) result.mass_on_legal = sum_legal / sum_all;
    }

    return result;
}

std::unique_ptr<MCTSNode> make_expanded_node(
    const backend::Board& b, const WDL& wdl_white_pov,
    const std::vector<std::pair<uint16_t, float>>& raw_priors) {
    auto node = std::make_unique<MCTSNode>(b);
    node->ordered_children.reserve(raw_priors.size());
    for (const auto& [packed, p] : raw_priors)
        node->ordered_children.emplace_back(0xFFFF, packed, p, p);
    node->value = wdl_white_pov;
    node->children_have_priors = true;
    node->is_expanded = true;
    return node;
}

std::vector<std::pair<std::string, double>>
bench_search_context_features(const std::vector<backend::Board>& boards, int reps) {
    const size_t n = boards.size();
    std::mt19937 rng(0);
    std::normal_distribution<float> normal(0.0f, 1.5f);
    std::vector<std::unique_ptr<MCTSNode>> roots;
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
        roots[i]->search_context_cache.reset();
        return roots[i]->search_context_features()[20];
    }));
    out.emplace_back("context_sharp_fresh", time_group([&](size_t i) {
        roots[i]->search_context_cache.reset();
        roots[i]->sharp_tagged = false;
        return roots[i]->search_context_features()[20];
    }));
    out.emplace_back("context_cache_hit", time_group([&](size_t i) {
        return roots[i]->search_context_features()[20];
    }));
    return out;
}
