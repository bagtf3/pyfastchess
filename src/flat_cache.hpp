#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "cache.hpp"

// The priors cache (priors_cache()). A flat, preallocated, set-associative
// table: each key lives in one of `ways` slots of its bucket
// (low key bits), or with two_choice in either of two buckets (low bits and
// bits 40+), inserted into the emptier one. When both are full the victim is
// chosen across both: the oldest age stamp, then the lower prior_n.
// Lookup, fill counts and victim choice read only the slot groups' 64-byte
// headers; an entry is touched only once its slot is chosen.
// Entries hold the top FLAT_K raw priors; the left-out mass is spread over
// the other legal moves. clear() bumps a generation; entries of an older
// generation are empty. Key 0 is never stored (the search's "no key").

constexpr int FLAT_K = 35;
constexpr int FLAT_TOP = 5;            // moves kept by update_priors
constexpr uint8_t FLAT_EMPTY_IDX = 0xFF; // sentinel for unused override slot
// stored visit shares are clamped to [FLAT_SHARE_MIN, FLAT_SHARE_MAX] / 255
constexpr int FLAT_SHARE_MIN = 1;
constexpr int FLAT_SHARE_MAX = 200;

// 16-bit FNV-1a signature over legal moves in movegen order. Verified on every
// cache hit alongside n_legal to guard against Zobrist collisions and stale
// move-index tables.
inline uint16_t flat_move_list_sig(const uint16_t* packed_moves, int n) noexcept {
    uint32_t h = 2166136261u ^ static_cast<uint32_t>(n);
    for (int i = 0; i < n; ++i) {
        h ^= packed_moves[i];
        h *= 16777619u;
    }
    return static_cast<uint16_t>((h >> 16) ^ (h & 0xFFFFu));
}

struct alignas(64) FlatEntry {
    f16 nn_win, nn_loss, nn_mch;             // 6 B: NN W/L and MCH, white-POV (D = max(0, 1 - W - L))
    uint16_t move_sig = 0;                   // 2 B: legal-move list signature in movegen order
    uint16_t prior_n = 0;                    // 2 B: n_done of last override write/clear (0 = none)
    f16 slot_prior[FLAT_K];                  // 70 B: top FLAT_K raw priors, descending
    uint8_t slot_idx[FLAT_K];                // 35 B: legal-move index (0..217) in movegen order
    // A search's override: legal-move indexes and their visit shares (out of
    // 255), set by the search's cache priors check-ins.
    // top_idx[0] == FLAT_EMPTY_IDX means no override.
    uint8_t top_idx[FLAT_TOP] = {FLAT_EMPTY_IDX, FLAT_EMPTY_IDX, FLAT_EMPTY_IDX,
                                 FLAT_EMPTY_IDX, FLAT_EMPTY_IDX};  // 5 B
    uint8_t top_shares[FLAT_TOP] = {};       // 5 B
    uint8_t n_legal = 0;                     // 1 B: total legal moves
    uint8_t n_stored = 0;                    // 1 B: min(n_legal, FLAT_K)
    uint8_t pad_ = 0;                        // 1 B: explicit pad to 128 B

    bool has_override() const noexcept { return top_idx[0] != FLAT_EMPTY_IDX; }
    WDL nn_wdl() const noexcept {
        const float w = float(nn_win);
        const float l = float(nn_loss);
        return WDL{w, std::max(0.0f, 1.0f - w - l), l};
    }
    float nn_mch_val() const noexcept { return float(nn_mch); }
    float tail_mass() const noexcept {
        if (n_legal <= n_stored) return 0.0f;
        float kept = 0.0f;
        for (int j = 0; j < n_stored; ++j) kept += float(slot_prior[j]);
        return std::max(0.0f, 1.0f - kept);
    }
};
static_assert(sizeof(FlatEntry) == 128, "FlatEntry layout");
static_assert(alignof(FlatEntry) == 64, "FlatEntry alignment");

// Bookkeeping for 4 consecutive slots in one cache line. A bucket of `ways`
// slots spans ways / 4 groups.
struct alignas(64) FlatGroup {
    uint64_t keys[4];
    uint16_t prior_n[4];
    uint8_t gen[4];
    uint8_t age[4];
};
static_assert(sizeof(FlatGroup) == 64, "FlatGroup layout");

class FlatCache {
public:
    // ways is 4 or 8; capacity rounds up to a power-of-two bucket count
    FlatCache(size_t capacity, int ways, bool two_choice);

    const FlatEntry* lookup(uint64_t key);
    // slot_idxs / raw_priors sorted by prior, descending; n_legal of them.
    // slot_idxs[j] is the move's index (0..n_legal-1) in movegen order.
    void insert(uint64_t key, const WDL& nn, float nn_mch_white, uint16_t move_sig,
                const uint8_t* slot_idxs, const float* raw_priors, int n_legal);
    // The entry behind key, or null; no stats, no age touch.
    const FlatEntry* peek(uint64_t key) const;
    // Sets the entry's top-k visited move indexes (in movegen order) and shares,
    // or clears the override when k is 0. Written only when n beats prior_n (clamped to u16).
    BlendResult update_priors(uint64_t key, uint32_t n, const uint8_t* move_idxs,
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
