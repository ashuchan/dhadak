#ifndef DHADAK_LOOPBACK_ESTIMATOR_HPP
#define DHADAK_LOOPBACK_ESTIMATOR_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak {

// Estimates non-negative loopback delay (ms) between render reference and captured mic audio
// using exact normalized cross-correlation (with mean-subtracted envelope coarse search on
// long signals). Deterministic and strictly in-memory.
dhadak_status_t estimate_loopback_offset_ms(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    uint32_t sample_rate_hz,
    double max_delay_ms,
    double* out_offset_ms
);

}  // namespace dhadak

#endif  // DHADAK_LOOPBACK_ESTIMATOR_HPP
