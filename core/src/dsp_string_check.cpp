#include "dsp_string_check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "dsp_features.hpp"
#include "dsp_fft.hpp"
#include "instrument_profile.hpp"
#include "tuner_engine.hpp"

namespace dhadak::dsp {

namespace {

constexpr double kMinSnrDb = 10.0;
constexpr double kSilentPeakAbs = 0.003;
constexpr double kMinTotalHarmonicSalience = 0.25;
constexpr double kBuzzRattleThreshold = 0.015;
constexpr double kMaxDecayTauMs = 10000.0;
constexpr double kPitchLpCutoffHz = 1500.0;
constexpr double kButterworthQ = 0.70710678118654752440;

void apply_biquad_lowpass(std::vector<float>& buf, double cutoff_hz) noexcept {
    const double omega = 2.0 * kPi * cutoff_hz / kSampleRateHz;
    const double cos_w = std::cos(omega);
    const double alpha = std::sin(omega) / (2.0 * kButterworthQ);
    const double a0 = 1.0 + alpha;
    const double b0 = ((1.0 - cos_w) * 0.5) / a0;
    const double b1 = (1.0 - cos_w) / a0;
    const double b2 = b0;
    const double a1 = (-2.0 * cos_w) / a0;
    const double a2 = (1.0 - alpha) / a0;

    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;
    for (float& s : buf) {
        const double x0 = static_cast<double>(s);
        const double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        s = static_cast<float>(y0);
    }
}

void build_pitch_lowpass_copy(const float* samples, size_t count, std::vector<float>& out_lp) {
    out_lp.assign(samples, samples + count);
    // 4th-order Linkwitz-Riley LP (-6 dB at 1500 Hz, -24 dB/oct) removes 2-6 kHz fret rattle
    // while preserving fundamentals and H2-H5.
    apply_biquad_lowpass(out_lp, kPitchLpCutoffHz);
    apply_biquad_lowpass(out_lp, kPitchLpCutoffHz);
}

void reset_to_abstain(
    dhadak_string_check_result_t& res,
    double expected_tau_ms,
    dhadak_abstain_reason_t reason
) noexcept {
    res = dhadak_string_check_result_t{};
    res.classification = DHADAK_ARTICULATION_ABSTAIN;
    res.abstain_reason = reason;
    res.expected_tau_ms = expected_tau_ms;
    res.matched_string_index = -1;
}

void compute_harmonic_salience(
    const InternalHopAux& aux,
    double target_freq_hz,
    double& out_f1_sal,
    double& out_upper_ratio,
    double& out_total_sal
) noexcept {
    std::array<bool, kBand65_6000Count> mask_h1{};
    std::array<bool, kBand65_6000Count> mask_h2_5{};
    double total_power = 0.0;
    for (size_t i = 0U; i < kBand65_6000Count; ++i) {
        const double m = static_cast<double>(aux.mag_65_6000[i]);
        total_power += m * m;
    }
    if (total_power <= kPowerFloor) {
        out_f1_sal = 0.0;
        out_upper_ratio = 0.0;
        out_total_sal = 0.0;
        return;
    }
    for (int k = 1; k <= 5; ++k) {
        const long long raw_bin = std::llround((static_cast<double>(k) * target_freq_hz) / kBinHz);
        if (raw_bin < static_cast<long long>(kBin65) - 2 ||
            raw_bin > static_cast<long long>(kBin6000) + 2) {
            continue;
        }
        // Clamp ±2-bin spans strictly inside [3, 256] so ratios never exceed 1.0.
        const long long lo = std::max(static_cast<long long>(kBin65), raw_bin - 2);
        const long long hi = std::min(static_cast<long long>(kBin6000), raw_bin + 2);
        for (long long b = lo; b <= hi; ++b) {
            const size_t off = static_cast<size_t>(b) - kBin65;
            if (k == 1) {
                mask_h1[off] = true;
            } else {
                mask_h2_5[off] = true;
            }
        }
    }
    double p_h1 = 0.0;
    double p_h2_5 = 0.0;
    double p_union = 0.0;
    for (size_t i = 0U; i < kBand65_6000Count; ++i) {
        const double m = static_cast<double>(aux.mag_65_6000[i]);
        const double p = m * m;
        if (mask_h1[i]) {
            p_h1 += p;
        }
        if (mask_h2_5[i]) {
            p_h2_5 += p;
        }
        if (mask_h1[i] || mask_h2_5[i]) {
            p_union += p;
        }
    }
    out_f1_sal = p_h1 / total_power;
    out_upper_ratio = (p_union > kPowerFloor) ? (p_h2_5 / p_union) : 0.0;
    out_total_sal = p_union / total_power;
}

double compute_notched_rattle_ratio(
    const InternalHopAux& aux,
    double target_freq_hz
) noexcept {
    constexpr size_t lo_off = kBin2000 - kBin65;
    constexpr size_t hi_off = kBin6000 - kBin65;
    constexpr size_t total_bins = hi_off - lo_off + 1U;
    std::array<bool, total_bins> masked{};

    const double bins_per_f0 = target_freq_hz / kBinHz;
    // E2/A2 (< 6 bins/f0) use ±0 notch; Hann shoulders & B3 2730/4190 Hz collision tracked for Stage 2.
    const long long half_width = (bins_per_f0 >= 10.0) ? 2 : ((bins_per_f0 >= 6.0) ? 1 : 0);
    const int k_max = static_cast<int>(std::floor(6500.0 / target_freq_hz));
    for (int k = 1; k <= k_max; ++k) {
        const long long center = std::llround((static_cast<double>(k) * target_freq_hz) / kBinHz);
        if (center < static_cast<long long>(kBin2000) - half_width ||
            center > static_cast<long long>(kBin6000) + half_width) {
            continue;
        }
        const long long lo = std::max(static_cast<long long>(kBin2000), center - half_width);
        const long long hi = std::min(static_cast<long long>(kBin6000), center + half_width);
        for (long long b = lo; b <= hi; ++b) {
            masked[static_cast<size_t>(b) - kBin2000] = true;
        }
    }

    double total_65_6000 = 0.0;
    for (size_t i = 0U; i < kBand65_6000Count; ++i) {
        const double m = static_cast<double>(aux.mag_65_6000[i]);
        total_65_6000 += m * m;
    }
    if (total_65_6000 <= kPowerFloor) {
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
    const double scaled_rattle =
        unmasked_power * (static_cast<double>(total_bins) / static_cast<double>(unmasked_bins));
    return scaled_rattle / total_65_6000;
}

}  // namespace

dhadak_status_t check_string(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_string_check_result_t* out_result
) {
    if (out_result == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_result = dhadak_string_check_result_t{};
    const dhadak_status_t v_prof = dhadak::validate_instrument_profile(profile);
    if (v_prof != DHADAK_STATUS_OK) {
        return v_prof;
    }
    if (target_string_index < -1 ||
        target_string_index >= static_cast<int32_t>(profile->string_count)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t v_buf =
        validate_audio_buffer(samples, count, sample_rate_hz, DHADAK_DSP_STRING_CHECK_MIN_SAMPLES);
    if (v_buf != DHADAK_STATUS_OK) {
        return v_buf;
    }

    const double initial_expected_tau_ms =
        (target_string_index >= 0) ? profile->decay_tau_ms[target_string_index] : 0.0;
    double full_rms = 0.0;
    double full_dbfs = 0.0;
    double full_peak = 0.0;
    bool full_clip = false;
    compute_slice_stats(samples, 0U, count, full_rms, full_dbfs, full_peak, full_clip);
    if (full_dbfs < kMinActiveRmsDbfs || full_peak < kSilentPeakAbs) {
        reset_to_abstain(*out_result, initial_expected_tau_ms, DHADAK_ABSTAIN_SILENT);
        return DHADAK_STATUS_OK;
    }
    if (full_clip) {
        reset_to_abstain(*out_result, initial_expected_tau_ms, DHADAK_ABSTAIN_CLIPPING);
        return DHADAK_STATUS_OK;
    }

    std::vector<dhadak_hop_features_t> hops;
    std::vector<InternalHopAux> aux;
    const dhadak_status_t f_status = extract_hop_features_internal(
        samples, count, sample_rate_hz, DHADAK_DSP_DEFAULT_HOP_MS, hops, &aux
    );
    if (f_status != DHADAK_STATUS_OK) {
        return f_status;
    }

    size_t peak_idx = 0U;
    double peak_rms_dbfs = -120.0;
    std::vector<double> active_snrs;
    for (size_t t = 0U; t < hops.size(); ++t) {
        if (hops[t].rms_dbfs > peak_rms_dbfs) {
            peak_rms_dbfs = hops[t].rms_dbfs;
            peak_idx = t;
        }
        if (hops[t].rms_dbfs > kMinActiveRmsDbfs) {
            active_snrs.push_back(hops[t].snr_db_estimate);
        }
    }

    // Measure decay slope from peak_idx forward on active hops.
    std::vector<size_t> decay_hops;
    const double decay_floor_db = std::max(kMinActiveRmsDbfs, peak_rms_dbfs - 35.0);
    for (size_t t = peak_idx; t < hops.size(); ++t) {
        if (hops[t].rms_dbfs >= decay_floor_db) {
            decay_hops.push_back(t);
        }
    }
    if (decay_hops.size() < 2U) {
        reset_to_abstain(*out_result, initial_expected_tau_ms, DHADAK_ABSTAIN_LOW_CONFIDENCE);
        return DHADAK_STATUS_OK;
    }

    const double snr_db = active_snrs.empty() ? 0.0 : median_inplace(active_snrs);
    if (snr_db < kMinSnrDb) {
        reset_to_abstain(*out_result, initial_expected_tau_ms, DHADAK_ABSTAIN_LOW_SNR);
        return DHADAK_STATUS_OK;
    }

    // Verify exact pitch & string identity via U2 tuner_evaluate on a 1.5 kHz LP copy so
    // fret rattle (2-6 kHz) cannot bias CMNDF while octave/harmonic wrong strings are rejected.
    std::vector<float> lp_samples;
    build_pitch_lowpass_copy(samples, count, lp_samples);
    dhadak_tune_result_t tune_res{};
    const dhadak_status_t t_status = dhadak::tuner_evaluate(
        lp_samples.data(), count, sample_rate_hz, profile, target_string_index, &tune_res
    );
    if (t_status != DHADAK_STATUS_OK) {
        return t_status;
    }
    if (tune_res.status == DHADAK_TUNER_STATUS_ABSTAIN) {
        const dhadak_abstain_reason_t reason =
            (tune_res.abstain_reason == DHADAK_TUNER_ABSTAIN_SILENT)
                ? DHADAK_ABSTAIN_SILENT
                : DHADAK_ABSTAIN_LOW_CONFIDENCE;
        reset_to_abstain(*out_result, initial_expected_tau_ms, reason);
        return DHADAK_STATUS_OK;
    }
    if (tune_res.status == DHADAK_TUNER_STATUS_DETUNED || tune_res.matched_string_index < 0 ||
        tune_res.matched_string_index >= static_cast<int32_t>(profile->string_count)) {
        reset_to_abstain(*out_result, initial_expected_tau_ms, DHADAK_ABSTAIN_LOW_CONFIDENCE);
        return DHADAK_STATUS_OK;
    }
    const uint32_t resolved_idx = static_cast<uint32_t>(tune_res.matched_string_index);
    const double expected_tau_ms = profile->decay_tau_ms[resolved_idx];
    const double target_freq_hz = tune_res.target_freq_hz;

    double f1_sal = 0.0;
    double upper_ratio = 0.0;
    double total_sal = 0.0;
    compute_harmonic_salience(aux[peak_idx], target_freq_hz, f1_sal, upper_ratio, total_sal);
    if (total_sal < kMinTotalHarmonicSalience) {
        reset_to_abstain(*out_result, expected_tau_ms, DHADAK_ABSTAIN_LOW_CONFIDENCE);
        return DHADAK_STATUS_OK;
    }

    double xm = 0.0;
    double ym = 0.0;
    for (const size_t t : decay_hops) {
        xm += hops[t].timestamp_ms;
        ym += std::log(std::max(kRmsFloor, hops[t].rms_energy));
    }
    xm /= static_cast<double>(decay_hops.size());
    ym /= static_cast<double>(decay_hops.size());
    double num = 0.0;
    double den = 0.0;
    for (const size_t t : decay_hops) {
        const double dx = hops[t].timestamp_ms - xm;
        num += dx * (std::log(std::max(kRmsFloor, hops[t].rms_energy)) - ym);
        den += dx * dx;
    }
    const double slope = (den > 1e-9) ? (num / den) : 0.0;
    const double measured_tau_ms =
        (slope < -1e-4) ? std::min(kMaxDecayTauMs, -1.0 / slope) : kMaxDecayTauMs;
    const double decay_ratio = measured_tau_ms / expected_tau_ms;
    if (!std::isfinite(decay_ratio)) {
        reset_to_abstain(*out_result, expected_tau_ms, DHADAK_ABSTAIN_LOW_CONFIDENCE);
        return DHADAK_STATUS_OK;
    }

    out_result->expected_tau_ms = expected_tau_ms;
    out_result->measured_tau_ms = measured_tau_ms;
    out_result->decay_ratio = decay_ratio;
    out_result->fundamental_salience = f1_sal;
    out_result->upper_harmonic_ratio = upper_ratio;
    out_result->abstain_reason = DHADAK_ABSTAIN_NONE;
    out_result->matched_string_index = static_cast<int32_t>(resolved_idx);

    if (decay_ratio < 0.08 || (decay_ratio < 0.25 && measured_tau_ms < 120.0) ||
        (upper_ratio < 0.04 && decay_ratio < 0.55)) {
        out_result->classification = DHADAK_ARTICULATION_DEAD;
        out_result->confidence =
            std::clamp(0.5 + 0.5 * std::clamp(1.0 - decay_ratio / 0.55, 0.0, 1.0), 0.5, 1.0);
        return DHADAK_STATUS_OK;
    }

    // Early sustain window [peak_t + 30 ms, peak_t + 200 ms] excludes 5 ms attack transients.
    const double peak_t = hops[peak_idx].timestamp_ms;
    const double sustain_floor = std::max(kMinActiveRmsDbfs, peak_rms_dbfs - 25.0);
    std::vector<double> rattle_vals;
    for (size_t t = 0U; t < hops.size(); ++t) {
        const double ts = hops[t].timestamp_ms;
        if (ts >= peak_t + 30.0 && ts <= peak_t + 200.0 && hops[t].rms_dbfs >= sustain_floor) {
            rattle_vals.push_back(compute_notched_rattle_ratio(aux[t], target_freq_hz));
        }
    }
    if (rattle_vals.empty()) {
        reset_to_abstain(*out_result, expected_tau_ms, DHADAK_ABSTAIN_LOW_CONFIDENCE);
        return DHADAK_STATUS_OK;
    }
    const double rattle_ratio = median_inplace(rattle_vals);
    out_result->rattle_ratio_2_6khz = rattle_ratio;

    if (rattle_ratio >= kBuzzRattleThreshold) {
        out_result->classification = DHADAK_ARTICULATION_BUZZ;
        out_result->confidence = std::clamp(
            0.5 + 0.5 * std::clamp((rattle_ratio - kBuzzRattleThreshold) / 0.06, 0.0, 1.0),
            0.5,
            1.0
        );
        return DHADAK_STATUS_OK;
    }

    out_result->classification = DHADAK_ARTICULATION_CLEAN;
    const double snr_f = std::clamp((snr_db - kMinSnrDb) / 25.0, 0.0, 1.0);
    const double sal_f = std::clamp(total_sal, 0.0, 1.0);
    const double clean_f = std::clamp(1.0 - rattle_ratio / kBuzzRattleThreshold, 0.0, 1.0);
    out_result->confidence = std::clamp(0.4 * snr_f + 0.3 * sal_f + 0.3 * clean_f, 0.0, 1.0);
    return DHADAK_STATUS_OK;
}

const char* articulation_message(int32_t articulation) noexcept {
    switch (articulation) {
        case DHADAK_ARTICULATION_CLEAN:
            return "clean";
        case DHADAK_ARTICULATION_BUZZ:
            return "fret buzz detected";
        case DHADAK_ARTICULATION_DEAD:
            return "muted or dead string";
        case DHADAK_ARTICULATION_ABSTAIN:
            return "string check abstained";
        default:
            return "unknown articulation";
    }
}

}  // namespace dhadak::dsp
