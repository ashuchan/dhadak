#ifndef DHADAK_STRUM_DIRECTION_HPP
#define DHADAK_STRUM_DIRECTION_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak::strum {

struct DirectionPriorState {
    bool has_prev = false;
    int32_t prev_sign = 0;  // +1 = D, -1 = U
    double prev_beat_position = 0.0;
};

struct DirectionResult {
    int32_t detected = DHADAK_STROKE_DIRECTION_UNKNOWN;
    double dir_conf = 0.0;
};

void reset_direction_prior(DirectionPriorState& prior) noexcept;

// Note: expected_direction is intentionally NOT a parameter (zero label leakage).
DirectionResult detect_stroke_direction(
    const float* samples,
    size_t count,
    const dhadak_instrument_profile_t& profile,
    double min_f0_hz,
    double max_f0_hz,
    double onset_raw_ms,
    double eff_end_raw_ms,
    bool slot_abstained,
    bool is_extra,
    double beat_position,
    DirectionPriorState& prior
);

}  // namespace dhadak::strum

#endif  // DHADAK_STRUM_DIRECTION_HPP
