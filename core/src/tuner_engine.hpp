#ifndef DHADAK_TUNER_ENGINE_HPP
#define DHADAK_TUNER_ENGINE_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak {

// Header-inline so native tests exercise exact boundaries without widening the DLL ABI.
inline dhadak_tuner_status_t classify_cents(double cents, int32_t& out_is_detuned) noexcept {
    const double abs_cents = std::fabs(cents);
    if (abs_cents <= DHADAK_TUNER_IN_TUNE_CENTS) {
        out_is_detuned = 0;
        return DHADAK_TUNER_STATUS_IN_TUNE;
    }
    if (abs_cents > DHADAK_TUNER_DETUNED_CENTS) {
        out_is_detuned = 1;
        return DHADAK_TUNER_STATUS_DETUNED;
    }
    out_is_detuned = 0;
    return (cents < 0.0) ? DHADAK_TUNER_STATUS_FLAT : DHADAK_TUNER_STATUS_SHARP;
}

dhadak_status_t tuner_detect_pitch(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    double* out_freq_hz,
    double* out_confidence
);

dhadak_status_t tuner_evaluate(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_tune_result_t* out_result
);

const char* tuner_status_message(int32_t status) noexcept;

}  // namespace dhadak

#endif  // DHADAK_TUNER_ENGINE_HPP
