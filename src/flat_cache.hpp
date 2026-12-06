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

constexpr int FLAT_K = 40;
constexpr int FLAT_TOP = 4;   // most-visited moves kept by update_priors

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
    // A search's most-visited moves and their visit shares (out of 255), set
    // when its top move differs from the top raw prior. prior_n is the n of
    // the last write or clear (0 = none); top_moves[0] == 0 means no override.
    uint16_t prior_n = 0;
    uint16_t top_moves[FLAT_TOP] = {};
    uint8_t top_shares[FLAT_TOP] = {};
    FlatSlot slots[FLAT_K];

    bool has_override() const noexcept { return top_moves[0] != 0; }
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
    // Folds a search result (white-POV WDL backed up over n visits) into the
    // entry's blend: blend += alpha * (search - blend), seeded from the NN WDL.
    // Written only when n beats the last write's n (clamped to u16).
    BlendResult update_blend(uint64_t key, const WDL& search, uint32_t n, float alpha);
    // The entry behind key, or null; no stats, no age touch.
    const FlatEntry* peek(uint64_t key) const;
    // Sets the entry's top-k visited moves and shares, or clears the override
    // when k is 0. Written only when n beats prior_n (clamped to u16).
    BlendResult update_priors(uint64_t key, uint32_t n, const uint16_t* moves,
                              const float* shares, int k);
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
