#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "cache.hpp"

// The priors cache (priors_cache()). A flat, preallocated, set-associative
// table: each key lives in one of `ways` slots of its bucket
// (low key bits), or with two_choice in either of two buckets (low bits and
// bits 40+), inserted into the emptier one. When both are full the victim is
// chosen across both: the oldest age stamp, then the lower blend_n.
// Lookup, fill counts and victim choice read only the slot groups' 64-byte
// headers; an entry is touched only once its slot is chosen.
// Entries hold the top FLAT_K raw priors; the left-out mass is spread over
// the other legal moves. clear() bumps a generation; entries of an older
// generation are empty. Key 0 is never stored (the search's "no key").

constexpr int FLAT_K = 41;

struct FlatSlot {
    uint16_t packed_move;
    f16 raw_prior;
};

struct alignas(64) FlatEntry {
    f16 nn_win, nn_draw, nn_loss;            // NN WDL, white-POV
    f16 blend_win, blend_draw, blend_loss;   // search blend, white-POV
    uint16_t blend_n = 0;                    // 0 = no blend; mirrored in the header
    f16 tail_mass;                           // raw prior mass not in slots
    uint8_t n_legal = 0;
    uint8_t n_stored = 0;
    FlatSlot slots[FLAT_K];

    WDL nn_wdl() const noexcept { return WDL{float(nn_win), float(nn_draw), float(nn_loss)}; }
    WDL leaf_wdl() const noexcept {
        if (blend_n == 0) return nn_wdl();
        return WDL{float(blend_win), float(blend_draw), float(blend_loss)};
    }
};
static_assert(sizeof(FlatEntry) == 192, "FlatEntry layout");

// Bookkeeping for 4 consecutive slots in one cache line. A bucket of `ways`
// slots spans ways / 4 groups.
struct alignas(64) FlatGroup {
    uint64_t keys[4];
    uint16_t blend_n[4];
    uint8_t gen[4];
    uint8_t age[4];
};
static_assert(sizeof(FlatGroup) == 64, "FlatGroup layout");

class FlatCache {
public:
    // ways is 4 or 8; capacity rounds up to a power-of-two bucket count
    FlatCache(size_t capacity, int ways, bool two_choice);

    const FlatEntry* lookup(uint64_t key);
    // moves / raw priors sorted by prior, descending; n_legal of them
    void insert(uint64_t key, const WDL& nn, const uint16_t* moves,
                const float* raw_priors, int n_legal);
    BlendResult update_blend(uint64_t key, const WDL& search, uint32_t n, float alpha);
    void clear();

    size_t capacity() const { return n_buckets_ * ways_; }
    size_t size() const { return size_; }
    uint64_t queries() const { return queries_; }
    uint64_t hits() const { return hits_; }
    uint64_t evictions() const { return evictions_; }
    uint64_t trunc_hits() const { return trunc_hits_; }
    uint64_t invariant_fails() const { return invariant_fails_; }

    // Kept by the search, which expands from an entry: a hit whose entry left
    // out legal moves, and a hit rejected because the entry does not match
    // the position's legal moves (warned on stderr the first few times).
    void note_trunc_hit() { ++trunc_hits_; }
    void note_invariant_fail(uint64_t key, int n_legal, int n_entry);

private:
    size_t n_buckets_;
    uint64_t mask_;
    int ways_;
    bool two_choice_;
    std::vector<FlatGroup> groups_;
    std::vector<FlatEntry> entries_;
    uint8_t gen_ = 1;
    uint8_t clock_ = 0;
    uint64_t inserts_ = 0;
    uint64_t tick_every_;
    size_t size_ = 0;
    uint64_t queries_ = 0, hits_ = 0, evictions_ = 0;
    uint64_t trunc_hits_ = 0, invariant_fails_ = 0;

    FlatGroup& group(ptrdiff_t slot) { return groups_[slot >> 2]; }
    const FlatGroup& group(ptrdiff_t slot) const { return groups_[slot >> 2]; }
    size_t bucket1(uint64_t key) const { return static_cast<size_t>(key & mask_); }
    size_t bucket2(uint64_t key) const { return static_cast<size_t>((key >> 40) & mask_); }
    bool live(ptrdiff_t slot) const;
    ptrdiff_t find(size_t b, uint64_t key) const;
    ptrdiff_t find_any(uint64_t key) const;
    int used(size_t b) const;
    ptrdiff_t free_slot(size_t b) const;
    ptrdiff_t oldest(size_t b, ptrdiff_t best) const;
};

// One op stream replayed through the current LRU Cache (impl 0) or a
// FlatCache (impl 1), both fresh local instances, timed in C++. ops:
// CB_PROBE = lookup, then on a hit lay out every legal move's prior as an
// expansion would (flat: fudge from raw, tail moves found by a from/to
// bitset over the legal list), or on a miss build and insert the entry as
// an NN result would; CB_BLEND = update_blend; CB_CLEAR = clear.
constexpr uint8_t CB_PROBE = 0, CB_BLEND = 1, CB_CLEAR = 2;

struct CacheBenchResult {
    double ns = 0.0;
    uint64_t hits = 0, misses = 0, blend_writes = 0, evictions = 0;
    double checksum = 0.0;
};

CacheBenchResult cache_bench(const uint8_t* ops, const uint64_t* keys,
                             const uint8_t* n_legal, size_t n, int impl,
                             size_t capacity, int ways, bool two_choice);
