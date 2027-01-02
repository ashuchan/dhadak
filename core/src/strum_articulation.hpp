#ifndef DHADAK_STRUM_ARTICULATION_HPP
#define DHADAK_STRUM_ARTICULATION_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "dhadak/tutorcore.h"
#include "dsp_features.hpp"

namespace dhadak::strum {

struct ArticulationEvalResult {
    int32_t articulation = DHADAK_STROKE_ART_CLEAN;
    int32_t detected_override = DHADAK_STROKE_NONE;
    double dir_conf_override = 0.0;
    int32_t cleared_transient_noise = 0;
};

ArticulationEvalResult evaluate_slot_articulation(
    const float* samples,
    size_t count,
    const dhadak_instrument_profile_t& profile,
    const dhadak_expected_slot_t& slot,
    const dhadak_slot_health_t& slot_health,
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<dsp::InternalHopAux>& aux,
    int32_t best_voicing_index,
    double onset_raw_ms,
    double onset_err_ms,
    double eff_end_raw_ms,
    double slot_end_raw_ms,
    bool is_missed,
    bool is_extra
);

double compute_bar_median_active_rms_dbfs(const std::vector<double>& active_rms_dbfs);

int32_t evaluate_accent_ok(
    int32_t accent_level,
    double rms_rel_db,
    bool all_slots_strong,
    bool eligible
) noexcept;

}  // namespace dhadak::strum

#endif  // DHADAK_STRUM_ARTICULATION_HPP
