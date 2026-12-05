#pragma once
#include <cstdint>
#include <vector>
#include <immintrin.h>

// Base types shared by the caches and the tree. WDL lives here because
// cache.hpp is the base header included by everything.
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

// A WDL as the priors cache stores it: each value rounded through f16.
inline WDL round_f16(const WDL& w) noexcept {
    return WDL{float(f16(w.win)), float(f16(w.draw)), float(f16(w.loss))};
}

// One move's raw softmax prior; each tree sets its own search priors from it.
struct PriorEntry {
    uint16_t packed_move = 0;    // chess-space; feeds makeMove with no parsing
    f16 raw_prior;
};

enum class BlendResult : uint8_t { MISS, SKIPPED, WRITTEN };
