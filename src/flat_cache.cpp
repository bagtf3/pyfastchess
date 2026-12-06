#include "flat_cache.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

FlatCache::FlatCache(size_t capacity, int ways, bool two_choice)
    : ways_(ways), two_choice_(two_choice) {
    if (ways != 4 && ways != 8)
        throw std::invalid_argument("FlatCache: ways must be 4 or 8");
    if (capacity == 0)
        throw std::invalid_argument("FlatCache: capacity must be > 0");
    const size_t want = (capacity + ways - 1) / ways;
    n_buckets_ = 1;
    while (n_buckets_ < want) n_buckets_ <<= 1;
    // bucket2 draws on key bits 40-63
    if (n_buckets_ > (size_t{1} << 24))
        throw std::invalid_argument("FlatCache: at most 2^24 buckets");
    mask_ = n_buckets_ - 1;
    groups_.assign(this->capacity() / 4, FlatGroup{});
    entries_.resize(this->capacity());
    tick_every_ = std::max<uint64_t>(1, this->capacity() / 64);
}

bool FlatCache::live(ptrdiff_t slot) const {
    const FlatGroup& g = group(slot);
    return g.keys[slot & 3] != 0 && g.gen[slot & 3] == gen_;
}

ptrdiff_t FlatCache::find(size_t b, uint64_t key) const {
    const ptrdiff_t base = static_cast<ptrdiff_t>(b) * ways_;
    for (int w = 0; w < ways_; ++w) {
        const ptrdiff_t s = base + w;
        const FlatGroup& g = group(s);
        if (g.keys[s & 3] == key && g.gen[s & 3] == gen_) return s;
    }
    return -1;
}

ptrdiff_t FlatCache::find_any(uint64_t key) const {
    const ptrdiff_t s = find(bucket1(key), key);
    if (s >= 0 || !two_choice_) return s;
    return find(bucket2(key), key);
}

int FlatCache::used(size_t b) const {
    const ptrdiff_t base = static_cast<ptrdiff_t>(b) * ways_;
    int u = 0;
    for (int w = 0; w < ways_; ++w) u += live(base + w);
    return u;
}

ptrdiff_t FlatCache::free_slot(size_t b) const {
    const ptrdiff_t base = static_cast<ptrdiff_t>(b) * ways_;
    for (int w = 0; w < ways_; ++w)
        if (!live(base + w)) return base + w;
    return -1;
}

// the better victim of `best` and bucket b's slots: oldest, then lower blend_n
ptrdiff_t FlatCache::oldest(size_t b, ptrdiff_t best) const {
    const ptrdiff_t base = static_cast<ptrdiff_t>(b) * ways_;
    for (int w = 0; w < ways_; ++w) {
        const ptrdiff_t s = base + w;
        if (best < 0) { best = s; continue; }
        const FlatGroup& g = group(s);
        const FlatGroup& gb = group(best);
        const int a = static_cast<uint8_t>(clock_ - g.age[s & 3]);
        const int ab = static_cast<uint8_t>(clock_ - gb.age[best & 3]);
        if (a > ab || (a == ab && g.blend_n[s & 3] < gb.blend_n[best & 3])) best = s;
    }
    return best;
}

const FlatEntry* FlatCache::lookup(uint64_t key) {
    ++queries_;
    if (key == 0) return nullptr;
    const ptrdiff_t s = find_any(key);
    if (s < 0) return nullptr;
    ++hits_;
    group(s).age[s & 3] = clock_;
    return &entries_[s];
}

void FlatCache::insert(uint64_t key, const WDL& nn, const uint16_t* moves,
                       const float* raw_priors, int n_legal) {
    if (key == 0) return;
    ptrdiff_t s = find_any(key);
    if (s < 0) {
        const size_t b1 = bucket1(key);
        size_t b = b1;
        size_t b2 = b1;
        if (two_choice_) {
            b2 = bucket2(key);
            if (used(b2) < used(b1)) b = b2;
        }
        s = free_slot(b);
        if (s < 0) {
            // the emptier bucket is full, so with two_choice both are
            s = oldest(b1, -1);
            if (two_choice_ && b2 != b1) s = oldest(b2, s);
            ++evictions_;
        } else {
            ++size_;
        }
    }

    FlatGroup& g = group(s);
    g.keys[s & 3] = key;
    g.gen[s & 3] = gen_;
    g.age[s & 3] = clock_;
    g.blend_n[s & 3] = 0;

    FlatEntry& e = entries_[s];
    e.nn_win = nn.win; e.nn_draw = nn.draw; e.nn_loss = nn.loss;
    e.blend_n = 0;
    e.prior_n = 0;
    e.top_moves[0] = 0;
    e.n_legal = static_cast<uint8_t>(n_legal);
    const int k = std::min(n_legal, FLAT_K);
    e.n_stored = static_cast<uint8_t>(k);
    float kept = 0.0f;
    for (int j = 0; j < k; ++j) {
        e.slots[j].packed_move = moves[j];
        e.slots[j].raw_prior = raw_priors[j];
        kept += raw_priors[j];
    }
    e.tail_mass = n_legal > k ? std::max(0.0f, 1.0f - kept) : 0.0f;
    if (++inserts_ % tick_every_ == 0) ++clock_;
}

BlendResult FlatCache::update_blend(uint64_t key, const WDL& search, uint32_t n,
                                    float alpha) {
    if (key == 0) return BlendResult::MISS;
    const ptrdiff_t s = find_any(key);
    if (s < 0) return BlendResult::MISS;
    FlatGroup& g = group(s);
    g.age[s & 3] = clock_;
    const uint16_t n16 = static_cast<uint16_t>(std::min<uint32_t>(n, UINT16_MAX));
    if (n16 <= g.blend_n[s & 3]) return BlendResult::SKIPPED;
    FlatEntry& e = entries_[s];
    const WDL cur = e.leaf_wdl();
    e.blend_win  = cur.win  + alpha * (search.win  - cur.win);
    e.blend_draw = cur.draw + alpha * (search.draw - cur.draw);
    e.blend_loss = cur.loss + alpha * (search.loss - cur.loss);
    e.blend_n = n16;
    g.blend_n[s & 3] = n16;
    return BlendResult::WRITTEN;
}

const FlatEntry* FlatCache::peek(uint64_t key) const {
    if (key == 0) return nullptr;
    const ptrdiff_t s = find_any(key);
    return s < 0 ? nullptr : &entries_[s];
}

BlendResult FlatCache::update_priors(uint64_t key, uint32_t n, const uint16_t* moves,
                                     const float* shares, int k) {
    if (key == 0) return BlendResult::MISS;
    const ptrdiff_t s = find_any(key);
    if (s < 0) return BlendResult::MISS;
    group(s).age[s & 3] = clock_;
    FlatEntry& e = entries_[s];
    const uint16_t n16 = static_cast<uint16_t>(std::min<uint32_t>(n, UINT16_MAX));
    if (n16 <= e.prior_n) return BlendResult::SKIPPED;
    e.prior_n = n16;
    k = std::min(k, FLAT_TOP);
    // floored, so the four never sum past 255
    for (int j = 0; j < FLAT_TOP; ++j) {
        e.top_moves[j] = j < k ? moves[j] : 0;
        e.top_shares[j] = j < k ? static_cast<uint8_t>(
            std::clamp(shares[j], 0.0f, 1.0f) * 255.0f) : 0;
    }
    return BlendResult::WRITTEN;
}

void FlatCache::clear() {
    if (++gen_ == 0) {
        for (FlatGroup& g : groups_) g = FlatGroup{};
        gen_ = 1;
    }
    clock_ = 0;
    inserts_ = 0;
    size_ = 0;
    queries_ = hits_ = evictions_ = 0;
    trunc_hits_ = 0;
}

void FlatCache::note_invariant_fail(uint64_t key, int n_legal, int n_entry) {
    // never reset by clear(): any nonzero count is a bug worth seeing
    if (++invariant_fails_ <= 10)
        std::fprintf(stderr, "[priors_cache] entry/position mismatch: key=%llx legal=%d "
                     "entry=%d (treated as a miss)\n",
                     static_cast<unsigned long long>(key), n_legal, n_entry);
}
