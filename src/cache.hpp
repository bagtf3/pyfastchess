#pragma once
#include <unordered_map>
#include <list>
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

// unset policy index
constexpr uint16_t NO_MOVE_IDX = 0x7FF;

// A WDL as the cache stores it: each value rounded through f16.
inline WDL round_f16(const WDL& w) noexcept {
    return WDL{float(f16(w.win)), float(f16(w.draw)), float(f16(w.loss))};
}

struct PriorEntry {
    uint16_t packed_move = 0;    // chess-space; feeds makeMove with no parsing
    f16 raw_prior;               // raw softmax prior; each tree sets its own search priors
};

// Priors cache entry: raw priors for all legal moves, sorted by prior
// descending, + NN leaf WDL. Written by apply_result on first NN resolution.
// The NN WDL is never replaced. The blend is an EMA of search results folded
// in from the tree (update_cache_wdl_every); blend_n is the visit count of its
// last write, 0 = no blend. Proven bounds & scout disproofs live in MateTT.
struct CacheEntry {
    std::vector<PriorEntry> priors;
    f16 nn_win, nn_draw, nn_loss;            // NN leaf WDL (white-POV)
    f16 blend_win, blend_draw, blend_loss;   // blended WDL (white-POV)
    uint16_t blend_n = 0;

    WDL nn_wdl() const noexcept {
        return WDL{float(nn_win), float(nn_draw), float(nn_loss)};
    }
    void set_nn_wdl(const WDL& w) noexcept {
        nn_win = w.win; nn_draw = w.draw; nn_loss = w.loss;
    }
    // the value a fast-path leaf backs up: the blend once written, else the NN
    WDL leaf_wdl() const noexcept {
        if (blend_n == 0) return nn_wdl();
        return WDL{float(blend_win), float(blend_draw), float(blend_loss)};
    }
};
static_assert(sizeof(CacheEntry) == 40, "CacheEntry layout");

enum class BlendResult : uint8_t { MISS, SKIPPED, WRITTEN };

// LRU priors cache: stores processed priors + NN value keyed by zobrist.
// Long-lived across the entire session; capacity set in singleton_registry.
// Single-threaded: every caller holds the GIL, so there are no locks.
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

    // Folds a search result (white-POV WDL backed up over n visits) into the
    // entry's blend: blend += alpha * (search - blend), seeded from the NN WDL.
    // Written only when n beats the last write's n. A hit touches LRU either way.
    BlendResult update_blend(uint64_t key, const WDL& search, uint32_t n, float alpha);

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


    void touch(ListIt it); // move an existing list iterator to MRU
};
