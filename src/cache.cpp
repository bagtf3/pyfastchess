#include "cache.hpp"
#include <algorithm>
#include <stdexcept>

Cache::Cache(size_t max_size) : max_size_(max_size) {
    map_.reserve(max_size_);
}

bool Cache::lookup(uint64_t key, CacheEntry& out) {
    std::lock_guard<std::mutex> g(mutex_);
    ++queries_;

    auto it = map_.find(key);
    if (it == map_.end()) return false;

    // copy entry out
    out = it->second.first;

    // move to MRU
    touch(it->second.second);

    ++hits_;
    return true;
}

const CacheEntry* Cache::lookup_ptr(uint64_t key) {
    std::lock_guard<std::mutex> g(mutex_);
    ++queries_;

    auto it = map_.find(key);
    if (it == map_.end()) {
        return nullptr;
    }

    // a bounds-only entry is a priors miss
    if (!it->second.first.priors.empty()) ++hits_;

    // move to MRU end in place — splice relinks the existing list node,
    // no alloc/free, and the stored iterator stays valid (same node).
    order_.splice(order_.end(), order_, it->second.second);

    // return pointer to stored entry (safe while holding lock in caller?
    //  NOTE: caller should not hold pointer across unlocked region)
    return &it->second.first;
}

void Cache::insert(uint64_t key, CacheEntry entry) {
    std::lock_guard<std::mutex> g(mutex_);
    auto it = map_.find(key);
    if (it != map_.end()) {
        // replace existing entry (move assignment), keeping its bounds
        CacheEntry& old = it->second.first;
        entry.lo = old.lo;
        entry.hi = old.hi;
        entry.end_plies = old.end_plies;
        entry.proof_move = old.proof_move;
        entry.proof_sig = old.proof_sig;
        entry.scouted = entry.scouted || old.scouted;
        old = std::move(entry);
        touch(it->second.second);
        return;
    }
    order_.push_back(key);
    // move the entry into the map to avoid copying priors buffer
    map_[key] = { std::move(entry), std::prev(order_.end()) };

    if (map_.size() > max_size_) {
        uint64_t old_key = order_.front();
        order_.pop_front();
        map_.erase(old_key);
        ++evictions_;
    }
}

void Cache::set_bounds(uint64_t key, uint64_t sig, int8_t lo, int8_t hi,
                       int16_t end_plies, uint16_t proof_move) {
    std::lock_guard<std::mutex> g(mutex_);
    auto it = map_.find(key);
    if (it == map_.end()) {
        order_.push_back(key);
        it = map_.emplace(key, std::make_pair(CacheEntry{},
                                              std::prev(order_.end()))).first;
        if (map_.size() > max_size_) {
            uint64_t old_key = order_.front();
            order_.pop_front();
            map_.erase(old_key);
            ++evictions_;
        }
    } else {
        touch(it->second.second);
    }
    CacheEntry& e = it->second.first;
    // a weaker bound from a tree that has not seen the proof keeps the proof
    if (e.lo == e.hi && lo != hi && e.proof_sig == static_cast<ProofSig>(sig)) return;
    e.lo = lo;
    e.hi = hi;
    e.end_plies = end_plies;
    e.proof_move = proof_move;
    e.proof_sig = static_cast<ProofSig>(sig);
}

void Cache::set_scouted(uint64_t key) {
    std::lock_guard<std::mutex> g(mutex_);
    auto it = map_.find(key);
    if (it != map_.end()) it->second.first.scouted = true;
}

void Cache::clear() {
    std::lock_guard<std::mutex> g(mutex_);
    map_.clear();
    order_.clear();
    evictions_ = 0;
    queries_ = 0;
    hits_ = 0;
}

void Cache::touch(ListIt it) {
    // caller must hold mutex_.
    // Splice relinks the existing list node in place — no alloc/free,
    // no second hash lookup, and the iterator stored in map_ stays valid.
    order_.splice(order_.end(), order_, it);
}

size_t Cache::size() const {
    std::lock_guard<std::mutex> g(mutex_);
    return map_.size();
}

size_t Cache::capacity() const { return max_size_; }

size_t Cache::evictions() const { std::lock_guard<std::mutex> g(mutex_); return evictions_; }
size_t Cache::queries() const { std::lock_guard<std::mutex> g(mutex_); return queries_; }
size_t Cache::hits() const { std::lock_guard<std::mutex> g(mutex_); return hits_; }
