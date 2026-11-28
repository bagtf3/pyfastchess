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

// Stored proof signature: MCTSNode::proof_sig(), or its low 32 bits with
// PF_PROOF_SIG32.
#ifdef PF_PROOF_SIG32
using ProofSig = uint32_t;
#else
using ProofSig = uint64_t;
#endif

// Priors cache entry: fudged priors for all legal moves + NN leaf WDL, and
// proven bounds. Written by apply_result (on first NN resolution) and by
// backup when bounds change. Empty priors = a bounds-only entry, a priors
// miss for expansion. WDL is always the original NN leaf output.
struct CacheEntry {
    std::vector<PriorEntry> priors;
    WDL wdl;                  // NN leaf WDL (white-POV); never replaced with accumulated Q
    float value = 0.0f;       // wdl.win - wdl.loss, kept for Qema init and inspection
    int visits = 0;           // node visit count when this entry was last written
    // proven bounds (white-POV) and the proving move (packed) for the history
    // proof_sig names; see MCTSNode
    int8_t lo = -1;
    int8_t hi = 1;
    int16_t end_plies = 0;
    uint16_t proof_move = 0;
    bool scouted = false;     // the mate scout has run on this position
    ProofSig proof_sig = 0;
};
#ifdef PF_PROOF_SIG32
static_assert(sizeof(CacheEntry) == 56, "CacheEntry layout");
#else
static_assert(sizeof(CacheEntry) == 64, "CacheEntry layout");
#endif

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

    // stores bounds on the key's entry and touches it; a miss creates a
    // bounds-only entry
    void set_bounds(uint64_t key, uint64_t sig, int8_t lo, int8_t hi,
                    int16_t end_plies, uint16_t proof_move);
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
