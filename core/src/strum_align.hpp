#ifndef DHADAK_STRUM_ALIGN_HPP
#define DHADAK_STRUM_ALIGN_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "dhadak/tutorcore.h"

namespace dhadak::strum {

inline constexpr double kHalfWindowMs =
    0.5 * static_cast<double>(DHADAK_DSP_WINDOW_SIZE) * 1000.0 /
    static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
inline constexpr size_t kMaxDetectedOnsets = 128U;

struct DetectedOnset {
    double raw_ms = 0.0;
    double novelty = 0.0;
};

struct AlignedEvent {
    uint32_t slot = 0U;
    int32_t is_extra = 0;
    int32_t is_missed = 0;
    size_t onset_index = 0U;
    double onset_raw_ms = 0.0;
    double onset_grid_ms = 0.0;
    double expected_grid_ms = 0.0;
    double onset_err_ms = 0.0;
    double novelty = 0.0;
};

double slot_expected_time_ms(
    double bar_start_ms,
    double target_bpm,
    double swing_ratio,
    double beat_position,
    int32_t subdivision
) noexcept;

double min_inter_slot_ms(const std::vector<double>& expected_grid_ms) noexcept;

std::vector<DetectedOnset> detect_bar_onsets_ms(
    const float* samples,
    size_t count,
    const std::vector<dhadak_hop_features_t>& hops,
    uint32_t hop_ms,
    double min_gap_ms,
    uint32_t expected_slot_count
);

std::vector<AlignedEvent> align_onsets_to_slots(
    const std::vector<double>& expected_grid_ms,
    const std::vector<DetectedOnset>& onsets,
    double loopback_offset_ms
);

dhadak_timing_drift_t compute_timing_drift(
    const std::vector<AlignedEvent>& events,
    const dhadak_expected_slot_t* expected_slots,
    const std::vector<int32_t>& expected_slot_abstained
);

bool compute_chord_switch_delay_ms(
    const dhadak_strum_bar_request_t& request,
    uint32_t string_count,
    const std::vector<AlignedEvent>& events,
    const std::vector<int32_t>& expected_slot_abstained,
    double& out_delay_ms
);

}  // namespace dhadak::strum

#endif  // DHADAK_STRUM_ALIGN_HPP
