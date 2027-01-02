#ifndef DHADAK_STRUM_CHORD_HPP
#define DHADAK_STRUM_CHORD_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dhadak/tutorcore.h"

namespace dhadak::strum {

struct ChordEvalResult {
    double chroma_cos_sim = 0.0;
    int32_t best_voicing_index = -1;
    double min_active_f0_hz = 82.41;
    double max_active_f0_hz = 329.63;
    uint32_t strings_missing_count = 0U;
    std::array<uint32_t, DHADAK_MAX_STRINGS> strings_missing{};
    uint32_t extra_open_strings_count = 0U;
    std::array<uint32_t, DHADAK_MAX_STRINGS> extra_open_strings{};
};

ChordEvalResult evaluate_slot_chord(
    const float* samples,
    size_t count,
    const dhadak_instrument_profile_t& profile,
    const dhadak_chord_voicing_t& chord,
    double onset_raw_ms,
    double slot_start_raw_ms,
    double slot_end_raw_ms,
    double eff_end_raw_ms,
    const std::vector<dhadak_hop_features_t>& hops,
    bool skip_string_diagnostics
);

}  // namespace dhadak::strum

#endif  // DHADAK_STRUM_CHORD_HPP
