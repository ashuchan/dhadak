#ifndef DHADAK_STRUM_SCORER_HPP
#define DHADAK_STRUM_SCORER_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak::strum {

dhadak_status_t score_bar(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    const dhadak_strum_bar_request_t* request,
    dhadak_telemetry_frame_t* out_frame
);

const char* loopback_source_name(int32_t source) noexcept;
const char* abstain_reason_name(int32_t reason) noexcept;
const char* slot_abstain_reason_name(int32_t reason) noexcept;
const char* timing_drift_label_name(int32_t label) noexcept;
const char* stroke_label_name(int32_t label) noexcept;
const char* stroke_articulation_name(int32_t articulation) noexcept;

}  // namespace dhadak::strum

#endif  // DHADAK_STRUM_SCORER_HPP
