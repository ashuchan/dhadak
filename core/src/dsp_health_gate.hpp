#ifndef DHADAK_DSP_HEALTH_GATE_HPP
#define DHADAK_DSP_HEALTH_GATE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "dhadak/tutorcore.h"
#include "dsp_features.hpp"

namespace dhadak::dsp {

struct BarSliceStats {
    double rms_dbfs = 0.0;
    double peak_abs = 0.0;
    bool clipped = false;
};

dhadak_abstain_reason_t classify_bar_slice_abstain(const BarSliceStats& stats) noexcept;

dhadak_status_t evaluate_bar_health_from_features(
    const BarSliceStats& stats,
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<InternalHopAux>& aux,
    double tuning_offset_cents_max,
    dhadak_bar_health_t* out_result
);

dhadak_status_t evaluate_slot_health_from_features(
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<InternalHopAux>& aux,
    double slot_start_ms,
    double slot_end_ms,
    dhadak_slot_health_t* out_result
);

dhadak_status_t evaluate_bar_health(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double tuning_offset_cents_max,
    dhadak_bar_health_t* out_result
);

dhadak_status_t evaluate_slot_health(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double slot_start_ms,
    double slot_end_ms,
    dhadak_slot_health_t* out_result
);

const char* abstain_reason_message(int32_t reason) noexcept;
const char* slot_abstain_reason_message(int32_t reason) noexcept;

}  // namespace dhadak::dsp

#endif  // DHADAK_DSP_HEALTH_GATE_HPP
