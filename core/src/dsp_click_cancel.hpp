#ifndef DHADAK_DSP_CLICK_CANCEL_HPP
#define DHADAK_DSP_CLICK_CANCEL_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak::dsp {

// Deterministic linear FIR reference-driven metronome click canceller.
// Uses M > 4*L + 2-fold block-interleaved CV (block=L=48) to prevent short-window
// and harmonic overfitting. Strictly volatile RAM (zero AGC, zero noise gate).
dhadak_status_t cancel_clicks(
    const float* mic_samples,
    size_t mic_count,
    const float* ref_samples,
    size_t ref_count,
    uint32_t sample_rate_hz,
    int32_t delay_samples,
    float* out_samples,
    dhadak_click_cancel_stats_t* out_stats
);

}  // namespace dhadak::dsp

#endif  // DHADAK_DSP_CLICK_CANCEL_HPP
