#include "mate_tt.hpp"
#include <cstring>

uint64_t compute_window_sum(const backend::Board& b) {
    const int hmc = b.halfmove_clock();
    if (hmc <= 0) return 0ULL;
    uint64_t sum = 0ULL;
    backend::Board walk = b;
    for (int i = 0; i < hmc && walk.unmake(); ++i)
        sum += mix64(walk.raw_board().hash());
    return sum;
}

MateTT::MateTT(size_t num_buckets) {
    // Round up to a power of two (at least 1).
    size_t n = 1;
    while (n < num_buckets) n <<= 1;
    buckets_.resize(n);
    mask_ = n - 1;
    gen_ = 1;
}

const MateTTEntry* MateTT::lookup(uint64_t key, uint64_t proof_sig) const noexcept {
    ++queries_;
    if (size_ == 0) return nullptr;
    const MateTTBucket& b = buckets_[bucket_index(key)];
    for (int i = 0; i < 2; ++i) {
        const MateTTEntry& e = b.slot[i];
        if (e.gen == gen_ && e.key == key && e.proof_sig == proof_sig) {
            ++hits_;
            return &e;
        }
    }
    return nullptr;
}

const MateTTEntry* MateTT::lookup_any(uint64_t key) const noexcept {
    if (size_ == 0) return nullptr;
    const MateTTBucket& b = buckets_[bucket_index(key)];
    const MateTTEntry* found = nullptr;
    for (int i = 0; i < 2; ++i) {
        const MateTTEntry& e = b.slot[i];
        if (e.gen == gen_ && e.key == key) {
            if (e.is_proven()) return &e;
            if (!found) found = &e;
        }
    }
    return found;
}

MateTTEntry* MateTT::select_slot(uint64_t key, uint64_t proof_sig,
                                 bool incoming_proven, bool& is_match) noexcept {
    MateTTBucket& b = buckets_[bucket_index(key)];

    // 1. Exact match in either slot.
    for (int i = 0; i < 2; ++i) {
        MateTTEntry& e = b.slot[i];
        if (e.gen == gen_ && e.key == key && e.proof_sig == proof_sig) {
            is_match = true;
            b.slot[i].flags |= kFlagMru;
            b.slot[1 - i].flags &= ~kFlagMru;
            return &e;
        }
    }

    is_match = false;

    // 2. Empty (stale-generation) slot.
    for (int i = 0; i < 2; ++i) {
        if (b.slot[i].gen != gen_) {
            ++size_;
            b.slot[i] = MateTTEntry{};
            b.slot[i].key = key;
            b.slot[i].proof_sig = proof_sig;
            b.slot[i].gen = gen_;
            b.slot[i].flags = kFlagMru;
            b.slot[1 - i].flags &= ~kFlagMru;
            return &b.slot[i];
        }
    }

    // 3. Both slots occupied: proof-preserving replacement.
    const bool p0 = b.slot[0].is_proven();
    const bool p1 = b.slot[1].is_proven();
    int victim = -1;
    if (!incoming_proven && p0 && p1) {
        // Never evict a proven mate for a disproof or partial bound.
        return nullptr;
    } else if (p0 && !p1) {
        victim = 1;
    } else if (!p0 && p1) {
        victim = 0;
    } else {
        // Equal priority: evict the non-MRU slot.
        victim = (b.slot[0].flags & kFlagMru) ? 1 : 0;
    }

    ++evictions_;
    b.slot[victim] = MateTTEntry{};
    b.slot[victim].key = key;
    b.slot[victim].proof_sig = proof_sig;
    b.slot[victim].gen = gen_;
    b.slot[victim].flags = kFlagMru;
    b.slot[1 - victim].flags &= ~kFlagMru;
    return &b.slot[victim];
}

void MateTT::store_bounds(uint64_t key, uint64_t proof_sig,
                          int8_t lo, int8_t hi, int16_t end_plies,
                          uint16_t proof_move) noexcept {
    const bool incoming_proven = (lo == hi);
    bool is_match = false;
    MateTTEntry* e = select_slot(key, proof_sig, incoming_proven, is_match);
    if (!e) return;

    if (is_match) {
        // Never weaken an existing proof with an unproven bound.
        if (e->is_proven() && !incoming_proven) return;
        // Same proven result: keep the shorter mate (or fill in a missing proof_move).
        if (e->is_proven() && incoming_proven && e->lo == lo) {
            if (end_plies < e->end_plies ||
                (end_plies == e->end_plies && !e->proof_move && proof_move)) {
                e->end_plies = end_plies;
                if (proof_move) e->proof_move = proof_move;
            }
            return;
        }
        // Tighten unproven bounds if neither is proven.
        if (!e->is_proven() && !incoming_proven) {
            const int8_t nlo = lo > e->lo ? lo : e->lo;
            const int8_t nhi = hi < e->hi ? hi : e->hi;
            if (nlo > nhi) return;
            e->lo = nlo;
            e->hi = nhi;
            return;
        }
    }

    e->lo = lo;
    e->hi = hi;
    e->end_plies = end_plies;
    e->proof_move = proof_move;
}

void MateTT::store_disproof(uint64_t key, uint64_t proof_sig,
                            bool is_atk, uint8_t plies) noexcept {
    bool is_match = false;
    MateTTEntry* e = select_slot(key, proof_sig, /*incoming_proven=*/false, is_match);
    if (!e) return;

    uint8_t& cur_p = is_atk ? e->no_atk_plies : e->no_def_plies;
    if (plies > cur_p) cur_p = plies;
}

void MateTT::clear() noexcept {
    size_ = 0;
    evictions_ = 0;
    queries_ = 0;
    hits_ = 0;
    proof_hits_ = 0;
    disproof_hits_ = 0;
    if (++gen_ == 0) {
        gen_ = 1;
        std::memset(buckets_.data(), 0, buckets_.size() * sizeof(MateTTBucket));
    }
}

MateTTStats MateTT::stats() const noexcept {
    MateTTStats s;
    s.size = size_;
    s.capacity = buckets_.size() * 2;
    s.evictions = evictions_;
    s.queries = queries_;
    s.hits = hits_;
    s.proof_hits = proof_hits_;
    s.disproof_hits = disproof_hits_;
    return s;
}
