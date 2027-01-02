#include "strum_articulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dsp_fft.hpp"
#include "instrument_profile.hpp"
#include "strum_align.hpp"

namespace dhadak::strum {
namespace {

inline constexpr double kSamplesPerMs = dsp::kSampleRateHz * 0.001;
inline constexpr double kFrame2Ms = 2.0;
inline constexpr double kBurstRmsFloorDb = -45.0;
inline constexpr double kBurstFlatnessMin = 0.25;
inline constexpr double kBurstMaxChroma = 0.35;
inline constexpr double kBuzzRattleThreshold = 0.015;
// Effective decay time constants (ms) matching prior paired tau/exp guards:
// tau_ms is already clamped to [1.0, 10000.0] in compute_decay_metrics(), so for
// delta_ms > 0 each single tau threshold is strictly equivalent to the old pair.
inline constexpr double kChuckMaxTauMs = 85.0;
inline constexpr double kPalmMuteMaxTauMs = 180.0;
inline constexpr double kDeadMaxTauMs = 101.0;

bool is_chuck_decay(double tau_ms) noexcept {
    return tau_ms < kChuckMaxTauMs;
}

double slice_rms_linear(const float* samples, size_t count, double start_ms, double end_ms) noexcept {
    if (samples == nullptr || count == 0U || end_ms <= start_ms) {
        return 0.0;
    }
    const size_t lo =
        std::min(count, static_cast<size_t>(std::max(0.0, std::floor(start_ms * kSamplesPerMs))));
    const size_t hi =
        std::min(count, static_cast<size_t>(std::max(0.0, std::floor(end_ms * kSamplesPerMs))));
    if (hi <= lo) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (size_t i = lo; i < hi; ++i) {
        const double v = static_cast<double>(samples[i]);
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq / static_cast<double>(hi - lo));
}

bool compute_decay_metrics(
    const float* samples,
    size_t count,
    double onset_raw_ms,
    double eff_end_raw_ms,
    double& out_t_peak_ms,
    double& out_peak_dbfs,
    double& out_tau_ms,
    double& out_sustain_ratio,
    double& out_delta_ms
) noexcept {
    const double peak_end_ms = std::min(eff_end_raw_ms, onset_raw_ms + 80.0);
    if (peak_end_ms <= onset_raw_ms + kFrame2Ms) {
        return false;
    }
    double best_rms = 0.0;
    double best_t = onset_raw_ms;
    for (double t = onset_raw_ms; t + kFrame2Ms <= peak_end_ms + 1e-6; t += kFrame2Ms) {
        const double r = slice_rms_linear(samples, count, t, t + kFrame2Ms);
        if (r > best_rms) {
            best_rms = r;
            best_t = t;
        }
    }
    out_t_peak_ms = best_t;
    out_peak_dbfs = dsp::compute_rms_dbfs(best_rms);

    const double avail_ms = eff_end_raw_ms - out_t_peak_ms;
    if (avail_ms < 60.0) {
        return false;
    }
    double early_lo = out_t_peak_ms;
    double early_hi = out_t_peak_ms + 30.0;
    double late_lo = out_t_peak_ms + 0.50 * std::min(avail_ms, 160.0);
    double late_hi = out_t_peak_ms + std::min(avail_ms, 180.0);
    if (avail_ms < 100.0) {
        early_hi = out_t_peak_ms + 20.0;
        late_lo = out_t_peak_ms + 0.55 * avail_ms;
        late_hi = eff_end_raw_ms;
    }
    const double early_rms = slice_rms_linear(samples, count, early_lo, early_hi);
    const double late_rms = slice_rms_linear(samples, count, late_lo, late_hi);
    if (early_rms <= 1e-6) {
        return false;
    }
    out_sustain_ratio = late_rms / early_rms;
    out_delta_ms = 0.5 * (late_lo + late_hi) - 0.5 * (early_lo + early_hi);
    if (out_sustain_ratio <= 1e-6 || out_sustain_ratio >= 0.9999) {
        out_tau_ms = (out_sustain_ratio <= 1e-6) ? 1.0 : 10000.0;
    } else {
        out_tau_ms = std::min(10000.0, -out_delta_ms / std::log(out_sustain_ratio));
    }
    return true;
}

bool has_secondary_broadband_burst(
    const float* samples,
    size_t count,
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<dsp::InternalHopAux>& aux,
    double onset_raw_ms,
    double t_peak_raw_ms,
    double peak_dbfs,
    double eff_end_raw_ms
) noexcept {
    const double check_start_ms = onset_raw_ms + 90.0;
    if (check_start_ms >= eff_end_raw_ms) {
        return false;
    }

    // Align to each hop's leading edge so the initial attack peak is excluded past check_start_ms.
    bool has_post_peak_hop = false;
    double min_prev_post_peak_hop_db = 0.0;
    for (size_t t = 0U; t < hops.size(); ++t) {
        const double hop_start_ms = hops[t].timestamp_ms - kHalfWindowMs;
        if (hop_start_ms < t_peak_raw_ms || hop_start_ms >= eff_end_raw_ms) {
            continue;
        }
        if (hop_start_ms >= check_start_ms) {
            double max_chroma = 0.0;
            for (const double c : hops[t].harmonic_chroma) {
                max_chroma = std::max(max_chroma, c);
            }
            const bool flat_noise = hops[t].rms_dbfs >= kBurstRmsFloorDb &&
                                    aux[t].flatness_100_6000 >= kBurstFlatnessMin &&
                                    max_chroma < kBurstMaxChroma;
            const bool rerise =
                has_post_peak_hop && (hops[t].rms_dbfs >= min_prev_post_peak_hop_db + 4.0);
            if (flat_noise && (rerise || hops[t].is_onset != 0)) {
                return true;
            }
        }
        if (!has_post_peak_hop || hops[t].rms_dbfs < min_prev_post_peak_hop_db) {
            min_prev_post_peak_hop_db = hops[t].rms_dbfs;
            has_post_peak_hop = true;
        }
    }

    // 2 ms frame guard catches knocks under hop_ms = 50 and second pops after decay.
    bool has_post_peak_2ms = false;
    double min_prev_post_peak_2ms_db = 0.0;
    const double loud_thresh_db = std::max(-38.0, peak_dbfs - 6.0);
    for (double t = t_peak_raw_ms; t + kFrame2Ms <= eff_end_raw_ms + 1e-6; t += kFrame2Ms) {
        const double frame_db =
            dsp::compute_rms_dbfs(slice_rms_linear(samples, count, t, t + kFrame2Ms));
        if (t >= check_start_ms) {
            const bool loud = frame_db >= loud_thresh_db;
            const bool rerise =
                has_post_peak_2ms && frame_db >= kBurstRmsFloorDb &&
                frame_db >= min_prev_post_peak_2ms_db + 6.0;
            if (loud || rerise) {
                return true;
            }
        }
        if (!has_post_peak_2ms || frame_db < min_prev_post_peak_2ms_db) {
            min_prev_post_peak_2ms_db = frame_db;
            has_post_peak_2ms = true;
        }
    }
    return false;
}

bool passes_chuck_transient_clear(
    const float* samples,
    size_t count,
    const dhadak_expected_slot_t& slot,
    const dhadak_slot_health_t& slot_health,
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<dsp::InternalHopAux>& aux,
    double onset_raw_ms,
    double onset_err_ms,
    double eff_end_raw_ms,
    double slot_end_raw_ms,
    double t_peak_raw_ms,
    double peak_dbfs,
    double tau_ms
) noexcept {
    if (slot.gesture != DHADAK_GESTURE_CHUCK ||
        slot_health.slot_abstain_reason != DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE ||
        std::fabs(onset_err_ms) > 40.0) {
        return false;
    }
    if (peak_dbfs < kBurstRmsFloorDb) {
        return false;
    }
    const double active_thr_db = peak_dbfs - 15.0;
    const double scan_end_ms = std::min(eff_end_raw_ms, onset_raw_ms + 120.0);
    double dur_ms = 0.0;
    for (double t = onset_raw_ms; t + kFrame2Ms <= scan_end_ms + 1e-6; t += kFrame2Ms) {
        const double f_db =
            dsp::compute_rms_dbfs(slice_rms_linear(samples, count, t, t + kFrame2Ms));
        if (f_db >= active_thr_db) {
            dur_ms += kFrame2Ms;
        }
    }
    // 84 ms allows the 2 ms attack ramp + 2 ms white-noise jitter on tau = 45 ms (77.7 ms -15 dB).
    if (dur_ms > 84.0 || !is_chuck_decay(tau_ms)) {
        return false;
    }
    // Scan the full expected slot so a later extra knock onset cannot hide a secondary burst.
    if (has_secondary_broadband_burst(
            samples, count, hops, aux, onset_raw_ms, t_peak_raw_ms, peak_dbfs, slot_end_raw_ms
        )) {
        return false;
    }
    // 6: Sharp-attack percussive shape (rejects symmetric 80 ms cough bursts peaking at +40 ms).
    if (t_peak_raw_ms - onset_raw_ms > 20.0) {
        return false;
    }
    const double head_rms =
        slice_rms_linear(samples, count, onset_raw_ms, std::min(eff_end_raw_ms, t_peak_raw_ms + 15.0));
    const double tail_lo = t_peak_raw_ms + 25.0;
    const double tail_hi = std::min(eff_end_raw_ms, t_peak_raw_ms + 55.0);
    if (tail_hi > tail_lo && head_rms > 1e-6) {
        const double tail_rms = slice_rms_linear(samples, count, tail_lo, tail_hi);
        if (tail_rms > 0.65 * head_rms) {
            return false;
        }
    }
    return true;
}

double compute_chord_notched_rattle(
    const dsp::InternalHopAux& aux,
    const dhadak_instrument_profile_t& profile,
    const dhadak_chord_voicing_t& chord,
    int32_t best_voicing_index
) noexcept {
    constexpr size_t lo_off = dsp::kBin2000 - dsp::kBin65;
    constexpr size_t hi_off = dsp::kBin6000 - dsp::kBin65;
    constexpr size_t total_bins = hi_off - lo_off + 1U;
    std::array<bool, total_bins> masked{};

    if (best_voicing_index >= 0 &&
        best_voicing_index < static_cast<int32_t>(std::min(chord.voicing_count, DHADAK_MAX_VOICINGS))) {
        const int32_t* frets = chord.frets[best_voicing_index];
        for (uint32_t s = 0U; s < profile.string_count; ++s) {
            if (frets[s] < 0) {
                continue;
            }
            const double f0 = dhadak::midi_to_freq_hz(profile.midi_tuning[s] + profile.capo_fret + frets[s]);
            if (f0 < 50.0) {
                continue;
            }
            const double bins_per_f0 = f0 / dsp::kBinHz;
            // Match U3 dsp_string_check notch widths and cap k <= 8 so high phantom harmonics of
            // low bass strings (E2 H33/H51) do not erase 2.7/4.2 kHz metallic fret buzz.
            const long long half_w = (bins_per_f0 >= 10.0) ? 2 : ((bins_per_f0 >= 6.0) ? 1 : 0);
            const int k_max = std::min(8, static_cast<int>(std::floor(6500.0 / f0)));
            for (int k = 1; k <= k_max; ++k) {
                const long long center = std::llround((static_cast<double>(k) * f0) / dsp::kBinHz);
                const long long lo = std::max<long long>(dsp::kBin2000, center - half_w);
                const long long hi = std::min<long long>(dsp::kBin6000, center + half_w);
                for (long long b = lo; b <= hi; ++b) {
                    masked[static_cast<size_t>(b) - dsp::kBin2000] = true;
                }
            }
        }
    }

    double total_65_6000 = 0.0;
    for (size_t i = 0U; i < dsp::kBand65_6000Count; ++i) {
        const double m = static_cast<double>(aux.mag_65_6000[i]);
        total_65_6000 += m * m;
    }
    if (total_65_6000 <= dsp::kPowerFloor) {
        return 0.0;
    }
    double unmasked_power = 0.0;
    size_t unmasked_bins = 0U;
    for (size_t i = 0U; i < total_bins; ++i) {
        if (!masked[i]) {
            const double m = static_cast<double>(aux.mag_65_6000[lo_off + i]);
            unmasked_power += m * m;
            ++unmasked_bins;
        }
    }
    if (unmasked_bins == 0U) {
        return 0.0;
    }
    return (unmasked_power * (static_cast<double>(total_bins) / static_cast<double>(unmasked_bins))) /
           total_65_6000;
}

}  // namespace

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
) {
    ArticulationEvalResult out{};
    if (is_missed) {
        out.articulation = DHADAK_STROKE_ART_MISSED;
        return out;
    }

    double t_peak_ms = onset_raw_ms;
    double peak_dbfs = -120.0;
    double tau_ms = 0.0;
    double sustain_ratio = 1.0;
    double delta_ms = 0.0;
    const bool has_decay = compute_decay_metrics(
        samples, count, onset_raw_ms, eff_end_raw_ms, t_peak_ms, peak_dbfs, tau_ms, sustain_ratio,
        delta_ms
    );

    // Re-evaluate TRANSIENT_NOISE on GESTURE_CHUCK slots before abstaining so a crisp
    // percussive chuck is not discarded as noise.
    if (!is_extra && has_decay &&
        passes_chuck_transient_clear(
            samples, count, slot, slot_health, hops, aux, onset_raw_ms, onset_err_ms,
            eff_end_raw_ms, slot_end_raw_ms, t_peak_ms, peak_dbfs, tau_ms
        )) {
        out.cleared_transient_noise = 1;
        out.articulation = DHADAK_STROKE_ART_CHUCK;
        out.detected_override = DHADAK_STROKE_CHUCK;
        out.dir_conf_override = std::clamp(1.0 - tau_ms / 170.0, 0.5, 1.0);
        return out;
    }

    if (slot_health.slot_abstain_reason != DHADAK_SLOT_ABSTAIN_NONE || slot_health.hop_count == 0U) {
        out.articulation = DHADAK_STROKE_ART_ABSTAIN;
        return out;
    }

    const double avail_ms = eff_end_raw_ms - t_peak_ms;
    if (avail_ms < 20.0) {
        out.articulation = DHADAK_STROKE_ART_ABSTAIN;
        return out;
    }
    if (!has_decay) {
        if (!is_extra &&
            (slot.gesture == DHADAK_GESTURE_CHUCK || slot.gesture == DHADAK_GESTURE_PALM_MUTE)) {
            out.articulation = DHADAK_STROKE_ART_ABSTAIN;
        } else {
            out.articulation = DHADAK_STROKE_ART_CLEAN;
        }
        return out;
    }

    if (!is_extra && slot.gesture == DHADAK_GESTURE_CHUCK) {
        if (is_chuck_decay(tau_ms)) {
            out.articulation = DHADAK_STROKE_ART_CHUCK;
            out.detected_override = DHADAK_STROKE_CHUCK;
            out.dir_conf_override = std::clamp(1.0 - tau_ms / 170.0, 0.5, 1.0);
            return out;
        }
        out.articulation = DHADAK_STROKE_ART_CLEAN;
        return out;
    }
    if (!is_extra && slot.gesture == DHADAK_GESTURE_PALM_MUTE) {
        if (tau_ms < kPalmMuteMaxTauMs) {
            out.articulation = DHADAK_STROKE_ART_PALM_MUTE;
            out.detected_override = DHADAK_STROKE_PALM_MUTE;
            out.dir_conf_override = std::clamp(1.0 - tau_ms / 360.0, 0.5, 1.0);
            return out;
        }
        out.articulation = DHADAK_STROKE_ART_CLEAN;
        return out;
    }

    if (tau_ms < kDeadMaxTauMs) {
        out.articulation = DHADAK_STROKE_ART_DEAD;
        return out;
    }

    // Voicing-harmonic-notched 2-6 kHz rattle check inside [t_peak + 30, t_peak + 200] ms.
    const double r_lo = std::min(eff_end_raw_ms, t_peak_ms + 30.0);
    const double r_hi = std::min(eff_end_raw_ms, t_peak_ms + 200.0);
    if (r_hi - r_lo >= 30.0) {
        std::vector<double> rattle_vals;
        for (size_t t = 0U; t < hops.size(); ++t) {
            const double ts = hops[t].timestamp_ms;
            if (ts >= r_lo && ts <= r_hi && hops[t].rms_dbfs >= dsp::kMinActiveRmsDbfs) {
                rattle_vals.push_back(
                    compute_chord_notched_rattle(aux[t], profile, slot.chord, best_voicing_index)
                );
            }
        }
        if (!rattle_vals.empty() && dsp::median_inplace(rattle_vals) >= kBuzzRattleThreshold) {
            out.articulation = DHADAK_STROKE_ART_BUZZ;
            return out;
        }
    }
    out.articulation = DHADAK_STROKE_ART_CLEAN;
    return out;
}

double compute_bar_median_active_rms_dbfs(const std::vector<double>& active_rms_dbfs) {
    if (active_rms_dbfs.empty()) {
        return 0.0;
    }
    std::vector<double> copy = active_rms_dbfs;
    return dsp::median_inplace(copy);
}

int32_t evaluate_accent_ok(
    int32_t accent_level,
    double rms_rel_db,
    bool all_slots_strong,
    bool eligible
) noexcept {
    if (!eligible) {
        return 0;
    }
    switch (accent_level) {
        case DHADAK_ACCENT_STRONG:
            return (rms_rel_db >= (all_slots_strong ? -3.0 : 1.5)) ? 1 : 0;
        case DHADAK_ACCENT_NORMAL:
            return (rms_rel_db >= -4.5 && rms_rel_db <= 4.5) ? 1 : 0;
        case DHADAK_ACCENT_LIGHT:
            return (rms_rel_db <= -1.0) ? 1 : 0;
        case DHADAK_ACCENT_GHOST:
            return (rms_rel_db <= -3.5) ? 1 : 0;
        default:
            return 0;
    }
}

}  // namespace dhadak::strum
