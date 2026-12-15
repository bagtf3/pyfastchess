#pragma once

#include "cache.hpp"
#include "flat_cache.hpp"
#include "mate_tt.hpp"
#include <array>
#include <memory>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>
#include <tuple>

// Process-global singletons used by MCTS.
//
// priors_cache()      FlatCache, 8-way, two-choice (size in priors_cache()).
//                     Stores the top FLAT_K raw priors + tail mass, the NN WDL
//                     and the search's top-moves override, keyed by the salted
//                     cache key. Persists for the whole session; shared across
//                     all trees in this process. Written by apply_result on
//                     first NN resolution; the override by cache_priors_start.
//
// mate_tt()           Fixed-size 2-way MateTT.
//                     Stores proven bounds and mate_scout disproofs keyed by
//                     full 64-bit cache_key + 64-bit proof_sig. Survives
//                     priors_cache_clear() (retrains) and advance_root.
//
// raw_policy_cache()  RawPolicyCache, deque eviction.
//                     Mailbox for NN inference results: Python writes raw outputs
//                     (1858-float policy + WDL probs STM-POV) here after each batch;
//                     C++ drains it during resolve_inflight / collect_one_leaf_tagged.
//                     Entries are consumed once processed and not retained.
//
// Use these accessors from C++ code. Implementation is in singleton_registry.cpp.

// ---------------- Raw entry + stats ----------------
struct RawEntry {
    // single full policy vector (1858 sometimes-legal domain)
    std::vector<float> p_policy;
    bool has_policy = false;

    // WDL probabilities (softmaxed, STM-POV from Python; flipped to white-POV before priors cache)
    WDL wdl;
    // Mate closeness head output in [-1, 1] (STM-POV from Python; flipped to white-POV before priors cache)
    float mch = 0.0f;
    bool has_wdl = false;

    RawEntry() = default;

    // ctor for full policy vector
    RawEntry(WDL w, std::vector<float>&& policy_vec, float m = 0.0f)
      : p_policy(std::move(policy_vec)), has_policy(true),
        wdl(w), mch(m), has_wdl(true) {}
};


// Stats view
struct RawStats {
    size_t size = 0;
    size_t capacity = 0;
    size_t evictions = 0;
};

struct CacheStats {
    size_t size = 0;
    size_t capacity = 0;
    size_t evictions = 0;
    size_t queries = 0;
    size_t hits = 0;
    size_t trunc_hits = 0;        // hits whose entry left out some legal moves
    size_t invariant_fails = 0;   // hits rejected as misses; should stay 0
};

// ---------------- RawPolicyCache class ----------------
class RawPolicyCache {
public:
    explicit RawPolicyCache(size_t capacity = 72000);

    void bulk_insert(std::vector<std::tuple<uint64_t, WDL, std::vector<float>, float>>&& batch);

    const RawEntry* lookup(uint64_t key) const;
    void erase(uint64_t key);
    void clear();
    RawStats stats() const;
    size_t capacity() const;

private:
    size_t capacity_;
    std::unordered_map<uint64_t, RawEntry> map_;
    std::deque<uint64_t> order_;
    size_t evictions_{0};
    void evict_if_needed();
};

// ---------------- Singletons accessors ----------------
FlatCache& priors_cache();      // flat set-associative priors cache
RawPolicyCache& raw_policy_cache(); // deque-eviction raw mailbox
MateTT& mate_tt();              // 2-way MateTT

// Convenience wrappers for stats/clear (useful to expose to python)
CacheStats priors_cache_stats();
RawStats raw_policy_cache_stats();
MateTTStats mate_tt_stats();

void priors_cache_clear();
void raw_policy_cache_clear();
void mate_tt_clear();
