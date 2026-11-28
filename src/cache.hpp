#pragma once
#include <unordered_map>
#include <list>
#include <mutex>
#include <cstdint>
#include <vector>
#include <string>
#include <immintrin.h>

// WDL lives here because cache.hpp is the base header included by everything.
// Named fields prevent silent win/loss swaps during STM flips.
struct WDL {
    float win  = 0.0f;
    float draw = 0.0f;
    float loss = 0.0f;
};


// IEEE half (F16C), read and written as float. The net predicts in fp16.
struct f16 {
    uint16_t bits = 0;
    f16() = default;
    f16(float x) noexcept
        : bits(static_cast<uint16_t>(_mm_extract_epi16(
              _mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT), 0))) {}
    operator float() const noexcept {
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
    }
};

// unset policy index; fits the 11-bit ChildEntry field
constexpr uint16_t NO_MOVE_IDX = 0x7FF;

struct PriorEntry {
    uint16_t packed_move = 0;    // chess-space; feeds makeMove with no parsing
    uint16_t move_idx = NO_MOVE_IDX;  // policy-space index (1858 domain)
    f16 prior;                   // fudged prior (post uniform_eps, floors, clip)
    f16 raw_prior;               // raw softmax prior (post softmax, pre fudging)
};

// Priors cache entry: fudged priors for all legal moves + NN leaf WDL.
// Written by apply_result (on first NN resolution) and updated periodically
// by maybe_update_priors_cache (visit-derived priors, preserving raw_prior).
// WDL is always the original NN leaf output — never updated with accumulated Q.
struct CacheEntry {
    std::vector<PriorEntry> priors;
    WDL wdl;                  // NN leaf WDL (white-POV); never replaced with accumulated Q
    float value = 0.0f;       // wdl.win - wdl.loss, kept for Qema init and inspection
    int visits = 0;           // node visit count when this entry was last written
    bool has_bounds = false;  // hint: the mate cache may hold bounds for this key
    bool scouted = false;     // the mate scout has run on this position
};
static_assert(sizeof(CacheEntry) == 48, "CacheEntry layout");

// Mate cache entry: bounds (white-POV) and the proving move (packed), valid
// for the history proof_sig names; see MCTSNode.
struct MateEntry {
    uint64_t proof_sig = 0;
    int8_t lo = -1;
    int8_t hi = 1;
    int16_t end_plies = 0;
    uint16_t proof_move = 0;
};

// LRU cache of bounds, keyed like the priors cache. Proofs are exact, so
// entries outlive model reloads and priors-cache evictions.
class MateCache {
public:
    explicit MateCache(size_t max_size);

    // fills `out` and touches LRU; false on a miss
    bool lookup(uint64_t key, MateEntry& out);
    bool contains(uint64_t key) const;
    void insert(uint64_t key, const MateEntry& entry);
    void clear();

    size_t size() const;
    size_t capacity() const;
    size_t evictions() const;
    size_t queries() const;
    size_t hits() const;

private:
    using ListIt = std::list<uint64_t>::iterator;
    size_t max_size_;
    size_t evictions_{0};
    size_t queries_{0};
    size_t hits_{0};
    std::unordered_map<uint64_t, std::pair<MateEntry, ListIt>> map_;
    std::list<uint64_t> order_;  // MRU at back
    mutable std::mutex mutex_;
};

// LRU priors cache: stores processed priors + NN value keyed by zobrist.
// Long-lived across the entire session; 1.2M capacity.
// Fast-path: a hit in collect_one_leaf_tagged expands the node without NN inference.
class Cache {
public:
    explicit Cache(size_t max_size = 1000000);

    // lookup returns true if present and fills `out`. Moves entry to MRU.
    bool lookup(uint64_t key, CacheEntry& out);

    // insert/replace and move to MRU
    void insert(uint64_t key, CacheEntry entry); // pass-by-value, move into map

    // returns pointer to entry & touches LRU; nullptr if miss
    const CacheEntry* lookup_ptr(uint64_t key);

    // sets has_bounds on an existing entry; a miss does nothing
    void set_has_bounds(uint64_t key, bool has_bounds);
    // sets scouted on an existing entry; a miss does nothing
    void set_scouted(uint64_t key);

    // clear cache and reset counters
    void clear();

    // accessors
    size_t size() const;
    size_t capacity() const;
    size_t evictions() const;

    // counters
    size_t queries() const;
    size_t hits() const;

    // returns reference singleton elsewhere (we don't create instance() here)
    // static Cache& instance(); // removed - singletons are created in registry

private:
    using ListIt = std::list<uint64_t>::iterator;
    size_t max_size_;
    size_t evictions_{0};

    // map: key -> (entry, iterator into order_)
    std::unordered_map<uint64_t, std::pair<CacheEntry, ListIt>> map_;
    std::list<uint64_t> order_;  // MRU at back

    // counters (plain for single-threaded)
    size_t queries_{0};
    size_t hits_{0};

    // internal mutex to protect all access
    mutable std::mutex mutex_;

    void touch(ListIt it); // move an existing list iterator to MRU
};
