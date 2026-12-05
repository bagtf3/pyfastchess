#include "flat_cache.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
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

namespace {

// packed move type bits 14-15 (chess::Move::PROMOTION == 1 << 14)
constexpr uint16_t PACKED_PROMOTION = 1;
constexpr float BENCH_UNIFORM_EPS = 0.05f;
constexpr float BENCH_CLIP_MAX = 0.65f;

// Per legal-move count: priors sorted descending (Zipf-like), their moves,
// and the same moves in a shuffled "movegen" order.
struct PriorTable {
    std::vector<std::vector<float>> p;
    std::vector<uint16_t> moves;
    std::vector<std::vector<uint16_t>> legal;
    PriorTable() : p(256), moves(256), legal(256) {
        for (int j = 0; j < 256; ++j) moves[j] = static_cast<uint16_t>(j + 1);
        std::mt19937 rng(7);
        for (int n = 1; n < 256; ++n) {
            p[n].resize(n);
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += (p[n][j] = 1.0f / std::pow(j + 1.0f, 1.3f));
            for (int j = 0; j < n; ++j) p[n][j] /= s;
            legal[n].assign(moves.begin(), moves.begin() + n);
            std::shuffle(legal[n].begin(), legal[n].end(), rng);
        }
    }
};

WDL fake_wdl(uint64_t key) {
    const float w = static_cast<float>(key & 0xFF) / 512.0f;
    const float l = static_cast<float>((key >> 8) & 0xFF) / 512.0f;
    return WDL{w, 1.0f - w - l, l};
}

WDL fake_search(uint64_t key) {
    const float w = static_cast<float>((key >> 16) & 0xFF) / 512.0f;
    const float l = static_cast<float>((key >> 24) & 0xFF) / 512.0f;
    return WDL{w, 1.0f - w - l, l};
}

// build_priors' blend toward uniform; the top raw prior is slot 0
double flat_expand(const FlatEntry& e, const std::vector<uint16_t>& legal_moves,
                   uint64_t* seen) {
    const int nl = e.n_legal, ns = e.n_stored;
    const float u = 1.0f / nl;
    float eps = BENCH_UNIFORM_EPS;
    const float top = float(e.slots[0].raw_prior);
    if (nl >= 5 && top > BENCH_CLIP_MAX && top > u)
        eps = std::max(eps, (top - BENCH_CLIP_MAX) / (top - u));
    const float om = 1.0f - eps, eu = eps * u;
    double sum = 0.0;
    for (int j = 0; j < ns; ++j) sum += om * float(e.slots[j].raw_prior) + eu;
    if (nl > ns) {
        // tail moves: legal moves not in a slot. A from/to bitset, except
        // promotions (several share a from/to), which match exactly.
        for (int j = 0; j < ns; ++j) {
            const uint16_t m = e.slots[j].packed_move & 0xFFF;
            seen[m >> 6] |= uint64_t{1} << (m & 63);
        }
        const float tail = om * (float(e.tail_mass) / (nl - ns)) + eu;
        for (uint16_t mv : legal_moves) {
            bool stored;
            if ((mv >> 14) == PACKED_PROMOTION) {
                stored = false;
                for (int j = 0; j < ns && !stored; ++j) stored = e.slots[j].packed_move == mv;
            } else {
                const uint16_t m = mv & 0xFFF;
                stored = seen[m >> 6] >> (m & 63) & 1;
            }
            if (!stored) sum += tail;
        }
        for (int j = 0; j < ns; ++j) seen[(e.slots[j].packed_move & 0xFFF) >> 6] = 0;
    }
    return sum;
}

}  // namespace

CacheBenchResult cache_bench(const uint8_t* ops, const uint64_t* keys,
                             const uint8_t* n_legal, size_t n, int impl,
                             size_t capacity, int ways, bool two_choice) {
    static const PriorTable table;
    constexpr float alpha = 0.4f;
    CacheBenchResult r;
    std::unique_ptr<Cache> lru;
    std::unique_ptr<FlatCache> flat;
    if (impl == 0) lru = std::make_unique<Cache>(capacity);
    else flat = std::make_unique<FlatCache>(capacity, ways, two_choice);
    uint64_t seen[64] = {};

    double sum = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n; ++i) {
        const uint64_t key = keys[i];
        const int nl = std::max<int>(1, n_legal[i]);
        if (ops[i] == CB_CLEAR) {
            if (lru) lru->clear(); else flat->clear();
            continue;
        }
        if (ops[i] == CB_BLEND) {
            const uint32_t bn = static_cast<uint32_t>(100 * (i % 20 + 1));
            const BlendResult b = lru ? lru->update_blend(key, fake_search(key), bn, alpha)
                                      : flat->update_blend(key, fake_search(key), bn, alpha);
            r.blend_writes += (b == BlendResult::WRITTEN);
            continue;
        }
        if (lru) {
            const CacheEntry* e = lru->lookup_ptr(key);
            if (e) {
                ++r.hits;
                for (const PriorEntry& pe : e->priors) sum += float(pe.raw_prior);
                sum += e->leaf_wdl().win;
            } else {
                ++r.misses;
                CacheEntry ce;
                ce.set_nn_wdl(fake_wdl(key));
                ce.priors.resize(nl);
                const std::vector<float>& p = table.p[nl];
                for (int j = 0; j < nl; ++j) {
                    ce.priors[j].packed_move = table.moves[j];
                    ce.priors[j].raw_prior = p[j];
                }
                lru->insert(key, std::move(ce));
            }
        } else {
            const FlatEntry* e = flat->lookup(key);
            if (e) {
                ++r.hits;
                sum += flat_expand(*e, table.legal[e->n_legal], seen);
                sum += e->leaf_wdl().win;
            } else {
                ++r.misses;
                flat->insert(key, fake_wdl(key), table.moves.data(), table.p[nl].data(), nl);
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    r.ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    r.evictions = lru ? lru->evictions() : flat->evictions();
    r.checksum = sum;
    return r;
}
