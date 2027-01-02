#ifndef DHADAK_DSP_HEALTH_GATE_HPP
#define DHADAK_DSP_HEALTH_GATE_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak::dsp {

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
