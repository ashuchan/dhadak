#ifndef DHADAK_DSP_FEATURES_HPP
#define DHADAK_DSP_FEATURES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dhadak/tutorcore.h"
#include "dsp_fft.hpp"

namespace dhadak::dsp {

struct InternalHopAux {
    double flatness_100_6000 = 0.0;
    double flatness_300_3400 = 0.0;
    double speech_band_ratio = 0.0;
    double inband_snr_db_65_6000 = 0.0;
    std::array<float, kBand65_6000Count> mag_65_6000{};
};

dhadak_status_t extract_hop_features_internal(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    std::vector<dhadak_hop_features_t>& out_hops,
    std::vector<InternalHopAux>* out_aux
);

dhadak_status_t extract_features_c(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    dhadak_hop_features_t* out_hops,
    size_t max_hops,
    size_t* out_hop_count
);

dhadak_status_t detect_onsets_c(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double* out_onset_ms,
    size_t max_onsets,
    size_t* out_onset_count
);

}  // namespace dhadak::dsp

#endif  // DHADAK_DSP_FEATURES_HPP
