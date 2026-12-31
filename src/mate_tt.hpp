#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <xmmintrin.h>
#include "backend.hpp"

// Shared proof-signature helpers: both MCTSNode and mate_scout use these so
// MateTT entries match identically across tree backups and scout searches.
inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t compute_proof_sig(uint64_t window_sum, uint8_t hmc) noexcept {
    return window_sum + mix64(0xB0D5ULL + hmc);
}

// Stands in for the proof_sig of a disproof that met no draw by history
// (fifty-move or repetition). Other histories can only add draws, and a draw
// never helps the attacker, so it holds for all of them.
constexpr uint64_t kAnyHistory = 0x5A17C0DE0D15B00FULL;

// Reconstruct window_sum from a Board's reversible history (sum of mix64(hash)
// over the last halfmove_clock() positions before b).
uint64_t compute_window_sum(const backend::Board& b);

// One slot in the 2-way set-associative Mate Transposition Table (32 bytes).
// Holds exact white-POV bounds (lo == hi when proven) and per-direction
// scout disproof depths/widths, keyed by full 64-bit cache_key AND full
// 64-bit proof_sig.
struct MateTTEntry {
    uint64_t key = 0;            // full 64-bit board.cache_key()
    uint64_t proof_sig = 0;      // full 64-bit compute_proof_sig(window_sum, hmc)
    int16_t  end_plies = 0;      // plies to mate (upper bound for internal proofs, exact at root)
    uint16_t proof_move = 0;     // packed mating move or longest defence
    int8_t   lo = -1;            // white-POV bounds (-1/0/+1)
    int8_t   hi = 1;
    uint8_t  no_atk_plies = 0;   // max odd depth disproved for STM attacking
    uint8_t  no_def_plies = 0;   // max even depth disproved for STM defending
    uint8_t  gen = 0;            // generation tag (matches MateTT::gen_ when live)
    uint8_t  flags = 0;          // bit 0: MRU hint within 2-way bucket
    uint8_t  pad[6]{};

    bool is_proven() const noexcept { return lo == hi; }
};
static_assert(sizeof(MateTTEntry) == 32, "MateTTEntry must be 32 bytes");

// Two 32-byte slots = 64 bytes = 1 cache line (no cache-line splits).
struct alignas(64) MateTTBucket {
    MateTTEntry slot[2];
};
static_assert(sizeof(MateTTBucket) == 64, "MateTTBucket must be 64 bytes");

struct MateTTStats {
    size_t size = 0;
    size_t capacity = 0;
    size_t evictions = 0;
    size_t queries = 0;
    size_t hits = 0;
    size_t proof_hits = 0;
    size_t disproof_hits = 0;
};

// Fixed-size, single-threaded, lock-free 2-way set-associative MateTT.
// Default: kDefaultBuckets.
// Proof-preserving replacement: a disproof or partial bound never evicts a
// proven entry (lo == hi).
class MateTT {
public:
    static constexpr size_t kDefaultBuckets = 1ULL << 21;  // 2,097,152 buckets = 4,194,304 slots = 128 MB

    explicit MateTT(size_t num_buckets = kDefaultBuckets);

    bool empty() const noexcept { return size_ == 0; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return buckets_.size() * 2; }

    // Exact lookup by (key, proof_sig). Returns nullptr on miss.
    // Fast-path: single cache-line read, no writes, no locks.
    const MateTTEntry* lookup(uint64_t key, uint64_t proof_sig) const noexcept;

    // Starts loading key's bucket, ahead of a lookup.
    void prefetch(uint64_t key) const noexcept {
        _mm_prefetch(reinterpret_cast<const char*>(&buckets_[bucket_index(key)]), _MM_HINT_T0);
    }

    // Inspection lookup by key only (prefers a proven slot if both slots match key).
    const MateTTEntry* lookup_any(uint64_t key) const noexcept;

    // Store proven or tightened bounds. Never weakens an existing proven entry
    // for the same (key, proof_sig); keeps the shorter end_plies for the same
    // proof result.
    void store_bounds(uint64_t key, uint64_t proof_sig,
                      int8_t lo, int8_t hi, int16_t end_plies,
                      uint16_t proof_move) noexcept;

    // Store a completed scout disproof (never call when scout timed out / hit
    // node budget). is_atk=true updates no_atk_plies; false updates no_def_plies.
    void store_disproof(uint64_t key, uint64_t proof_sig,
                        bool is_atk, uint8_t plies) noexcept;

    // Record a hit category (optional telemetry for scout/MCTS).
    void note_proof_hit() const noexcept { ++proof_hits_; }
    void note_disproof_hit() const noexcept { ++disproof_hits_; }

    // O(1) generation-bumped clear (full memset only on 8-bit wraparound).
    void clear() noexcept;

    MateTTStats stats() const noexcept;

private:
    static constexpr uint8_t kFlagMru = 1;

    size_t bucket_index(uint64_t key) const noexcept {
        return static_cast<size_t>(key ^ (key >> 18)) & mask_;
    }

    // Locate matching slot or select a victim slot. Returns nullptr if the
    // bucket holds two proven entries and incoming_proven is false.
    MateTTEntry* select_slot(uint64_t key, uint64_t proof_sig,
                             bool incoming_proven, bool& is_match) noexcept;

    std::vector<MateTTBucket> buckets_;
    size_t mask_ = 0;
    uint8_t gen_ = 1;

    size_t size_ = 0;
    size_t evictions_ = 0;
    mutable size_t queries_ = 0;
    mutable size_t hits_ = 0;
    mutable size_t proof_hits_ = 0;
    mutable size_t disproof_hits_ = 0;
};
