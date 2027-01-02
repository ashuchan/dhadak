#include "dsp_health_gate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>

#include "dsp_features.hpp"
#include "dsp_fft.hpp"

namespace dhadak::dsp {

namespace {

constexpr double kMinSnrDb = 10.0;
constexpr double kSilentPeakAbs = 0.003;
constexpr double kReverbFloorMult = 7.0;
constexpr double kReverbMinFloor = 1e-8;
constexpr double kReverbLofThreshold = 14.0;
constexpr double kReverbValleyDynThreshold = 2.0;
constexpr double kReverbValleyRt60ThresholdMs = 650.0;
constexpr double kMaxRt60Ms = 15000.0;
constexpr double kDryRt60CapMs = 450.0;
constexpr double kSlotBurstRmsFloor = -45.0;
constexpr double kSlotBurstFlatness = 0.25;
constexpr double kSlotBurstMaxChroma = 0.35;
constexpr double kSlotSpeechMinRms = -48.0;
constexpr double kSlotSpeechBandRatio = 0.78;
constexpr double kSlotSpeechMaxStability = 0.65;
constexpr double kSlotSpeechFlatness = 0.14;

struct WideBand {
    size_t lo_off;  // offset inside mag_65_6000 (k - 3)
    size_t hi_off;  // inclusive offset inside mag_65_6000
};

constexpr std::array<WideBand, 4U> kWideBands = {{
    {0U, 10U},    // bins [3, 13]   -> 11 bins
    {11U, 39U},   // bins [14, 42]  -> 29 bins
    {40U, 107U},  // bins [43, 110] -> 68 bins ([1007.8, 2578.1] Hz)
    {108U, 253U}, // bins [111, 256]-> 146 bins
}};

void compute_reverb_metrics(
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<InternalHopAux>& aux,
    const std::vector<size_t>& active_hops,
    double& out_lof_wb,
    double& out_v_d2_act,
    double& out_valley_rt60_ms,
    bool& out_has_smear,
    double& out_cue_strength
) {
    const size_t n_hops = hops.size();
    std::vector<size_t> floor_hops;
    if (!active_hops.empty()) {
        floor_hops = active_hops;
    } else {
        floor_hops.reserve(n_hops);
        for (size_t t = 0U; t < n_hops; ++t) {
            floor_hops.push_back(t);
        }
    }

    // Reused scratch buffers allocated once outside hop/segment loops.
    std::vector<double> bin_scratch(kBand65_6000Count, 0.0);
    std::vector<double> hop_q_scratch(n_hops, 0.0);
    std::array<double, kBand65_6000Count> nf{};

    for (const auto& band : kWideBands) {
        const size_t b_len = band.hi_off - band.lo_off + 1U;
        for (size_t i = 0U; i < floor_hops.size(); ++i) {
            const auto& mag = aux[floor_hops[i]].mag_65_6000;
            for (size_t k = 0U; k < b_len; ++k) {
                bin_scratch[k] = static_cast<double>(mag[band.lo_off + k]);
            }
            hop_q_scratch[i] = q25_inplace(std::span<double>(bin_scratch.data(), b_len));
        }
        const double b_med =
            median_inplace(std::span<double>(hop_q_scratch.data(), floor_hops.size()));
        const double floor_val = std::max(kReverbMinFloor, kReverbFloorMult * b_med);
        for (size_t off = band.lo_off; off <= band.hi_off; ++off) {
            nf[off] = floor_val;
        }
    }

    std::vector<double> log_wb(n_hops, 0.0);
    for (size_t t = 1U; t < n_hops; ++t) {
        const auto& mt = aux[t].mag_65_6000;
        const auto& mp = aux[t - 1U].mag_65_6000;
        double acc = 0.0;
        for (size_t off = 0U; off < kBand65_6000Count; ++off) {
            const double cur = std::max(static_cast<double>(mt[off]), nf[off]);
            const double prev = std::max(static_cast<double>(mp[off]), nf[off]);
            const double d = std::log(cur / prev);
            if (d > 0.0) {
                acc += d;
            }
        }
        log_wb[t] = acc;
    }

    const auto& vb2_band = kWideBands[2];
    const size_t vb2_len = vb2_band.hi_off - vb2_band.lo_off + 1U;
    std::vector<double> vb2_all(n_hops, 0.0);
    std::vector<double> vb2_db(n_hops, -180.0);
    for (size_t t = 0U; t < n_hops; ++t) {
        const auto& mag = aux[t].mag_65_6000;
        for (size_t k = 0U; k < vb2_len; ++k) {
            bin_scratch[k] = static_cast<double>(mag[vb2_band.lo_off + k]);
        }
        const double q = q25_inplace(std::span<double>(bin_scratch.data(), vb2_len));
        vb2_all[t] = q;
        vb2_db[t] = 20.0 * std::log10(std::max(1e-9, q));
    }

    std::vector<double> vb2_sel;
    if (active_hops.size() >= 4U) {
        vb2_sel.reserve(active_hops.size());
        for (const size_t t : active_hops) {
            vb2_sel.push_back(vb2_all[t]);
        }
    } else {
        vb2_sel = vb2_all;
    }
    const double p90 = pct_idx_inplace(vb2_sel, 0.9);
    const double p10 = pct_idx_inplace(vb2_sel, 0.1);
    out_v_d2_act = p90 / std::max(1e-9, p10);

    constexpr double kFluxBreakMin = 0.15;
    constexpr double kFluxBreakMaxFrac = 0.42;
    constexpr double kFluxBreakMinGapMs = 75.0;
    double max_flux = 0.0;
    for (const auto& hop : hops) {
        max_flux = std::max(max_flux, hop.spectral_flux);
    }
    const double flux_break_thr = std::max(kFluxBreakMin, kFluxBreakMaxFrac * max_flux);

    std::vector<size_t> onsets;
    for (size_t t = 0U; t < n_hops; ++t) {
        if (hops[t].is_onset != 0) {
            onsets.push_back(t);
        }
    }
    // Split dense re-attack bars (e.g., 120 BPM 16ths) whose rapid attacks can evade
    // U3's adaptive is_onset threshold, so decay/tail-flux windows do not span new strums.
    std::vector<size_t> extra_breaks;
    for (size_t t = 1U; t < n_hops; ++t) {
        const double f = hops[t].spectral_flux;
        const bool is_local_peak =
            (f >= flux_break_thr) && (f >= hops[t - 1U].spectral_flux) &&
            (t + 1U >= n_hops || f >= hops[t + 1U].spectral_flux);
        if (!is_local_peak) {
            continue;
        }
        const double ts = hops[t].timestamp_ms;
        bool too_close = false;
        for (const size_t existing : onsets) {
            if (std::fabs(ts - hops[existing].timestamp_ms) < kFluxBreakMinGapMs) {
                too_close = true;
                break;
            }
        }
        if (!too_close && !extra_breaks.empty() &&
            (ts - hops[extra_breaks.back()].timestamp_ms) < kFluxBreakMinGapMs) {
            too_close = true;
        }
        if (!too_close) {
            extra_breaks.push_back(t);
        }
    }
    if (!extra_breaks.empty()) {
        onsets.insert(onsets.end(), extra_breaks.begin(), extra_breaks.end());
        std::sort(onsets.begin(), onsets.end());
    }
    if (onsets.empty()) {
        size_t best_t = 0U;
        for (size_t t = 1U; t < n_hops; ++t) {
            if (hops[t].rms_dbfs > hops[best_t].rms_dbfs) {
                best_t = t;
            }
        }
        onsets.push_back(best_t);
    }

    std::vector<double> seg_vrt;
    std::vector<double> seg_lof;
    std::vector<double> tail_flux_scratch;
    std::vector<size_t> seg_hops;
    std::vector<size_t> v_sub;
    bool zero_atk_flux = false;

    for (size_t si = 0U; si < onsets.size(); ++si) {
        const double st_ms = hops[onsets[si]].timestamp_ms;
        const double end_ms =
            (si + 1U < onsets.size()) ? (hops[onsets[si + 1U]].timestamp_ms - 30.0)
                                      : (hops.back().timestamp_ms + 1.0);
        seg_hops.clear();
        double seg_peak = -120.0;
        for (size_t t = 0U; t < n_hops; ++t) {
            const double ts = hops[t].timestamp_ms;
            if (ts >= st_ms && ts < end_ms && hops[t].rms_dbfs > kMinActiveRmsDbfs) {
                seg_hops.push_back(t);
                if (hops[t].rms_dbfs > seg_peak) {
                    seg_peak = hops[t].rms_dbfs;
                }
            }
        }
        if (seg_hops.empty()) {
            continue;
        }

        // Room-tail valley decay OLS slope in wide band 2 ([1007.8, 2578.1] Hz).
        bool has_v_atk = false;
        size_t vpk_t = 0U;
        double vpk_db = -1e9;
        for (const size_t t : seg_hops) {
            if (hops[t].timestamp_ms <= st_ms + 160.0 && vb2_db[t] > vpk_db) {
                has_v_atk = true;
                vpk_db = vb2_db[t];
                vpk_t = t;
            }
        }
        if (has_v_atk) {
            v_sub.clear();
            const double v_cap_ms = std::min(end_ms, st_ms + 420.0);
            for (const size_t t : seg_hops) {
                if (t >= vpk_t && hops[t].timestamp_ms < v_cap_ms && vb2_db[t] >= vpk_db - 35.0) {
                    v_sub.push_back(t);
                }
            }
            if (v_sub.size() >= 4U) {
                double xm = 0.0;
                double ym = 0.0;
                for (const size_t t : v_sub) {
                    xm += hops[t].timestamp_ms;
                    ym += vb2_db[t];
                }
                xm /= static_cast<double>(v_sub.size());
                ym /= static_cast<double>(v_sub.size());
                double num = 0.0;
                double den = 0.0;
                for (const size_t t : v_sub) {
                    const double dx = hops[t].timestamp_ms - xm;
                    num += dx * (vb2_db[t] - ym);
                    den += dx * dx;
                }
                if (den > 1e-9) {
                    const double sl = num / den;
                    seg_vrt.push_back(
                        (std::isfinite(sl) && sl < -1e-6) ? std::min(kMaxRt60Ms, -60.0 / sl)
                                                          : kMaxRt60Ms
                    );
                }
            }
        }

        // Late-tail band-clamped log-flux ratio [st+180, min(end_ms, st+380)).
        bool has_atk = false;
        double max_atk = 0.0;
        for (size_t t = 0U; t < n_hops; ++t) {
            const double ts = hops[t].timestamp_ms;
            if (ts >= st_ms - 40.0 && ts <= st_ms + 40.0) {
                has_atk = true;
                if (log_wb[t] > max_atk) {
                    max_atk = log_wb[t];
                }
            }
        }
        tail_flux_scratch.clear();
        const double t_cap_ms = std::min(end_ms, st_ms + 380.0);
        const double tail_rms_floor = std::max(kMinActiveRmsDbfs, seg_peak - 25.0);
        for (size_t t = 0U; t < n_hops; ++t) {
            const double ts = hops[t].timestamp_ms;
            if (ts >= st_ms + 180.0 && ts < t_cap_ms && hops[t].rms_dbfs >= tail_rms_floor) {
                tail_flux_scratch.push_back(log_wb[t]);
            }
        }
        if (has_atk && tail_flux_scratch.size() >= 4U) {
            if (max_atk <= 1e-9) {
                zero_atk_flux = true;
                break;
            }
            const double med_tail = median_inplace(tail_flux_scratch);
            seg_lof.push_back(max_atk / std::max(1e-9, med_tail));
        }
    }

    out_valley_rt60_ms = seg_vrt.empty() ? 0.0 : median_inplace(seg_vrt);
    if (zero_atk_flux || seg_lof.empty()) {
        // Fail closed toward dry on flat/constant signals where attack log-flux is 0.
        out_lof_wb = 999.0;
        out_has_smear = false;
        out_cue_strength = 0.0;
        return;
    }
    out_lof_wb = median_inplace(seg_lof);
    out_has_smear =
        (out_lof_wb < kReverbLofThreshold) && (out_v_d2_act >= kReverbValleyDynThreshold);
    out_cue_strength = std::clamp(
        (kReverbLofThreshold / std::max(1e-9, out_lof_wb)) *
            std::min(1.0, out_v_d2_act / kReverbValleyDynThreshold),
        0.0,
        1.0
    );
}

}  // namespace

dhadak_abstain_reason_t classify_bar_slice_abstain(const BarSliceStats& stats) noexcept {
    if (stats.rms_dbfs < kMinActiveRmsDbfs || stats.peak_abs < kSilentPeakAbs) {
        return DHADAK_ABSTAIN_SILENT;
    }
    if (stats.clipped) {
        return DHADAK_ABSTAIN_CLIPPING;
    }
    return DHADAK_ABSTAIN_NONE;
}

dhadak_status_t evaluate_bar_health_from_features(
    const BarSliceStats& stats,
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<InternalHopAux>& aux,
    double tuning_offset_cents_max,
    dhadak_bar_health_t* out_result
) {
    if (out_result == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_result = dhadak_bar_health_t{};
    if (!std::isfinite(tuning_offset_cents_max) || tuning_offset_cents_max < 0.0) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    out_result->rms_dbfs = stats.rms_dbfs;
    out_result->peak_abs = stats.peak_abs;
    out_result->clipping_flag = stats.clipped ? 1 : 0;
    out_result->tuning_offset_cents_max = tuning_offset_cents_max;

    const dhadak_abstain_reason_t slice_abstain = classify_bar_slice_abstain(stats);
    if (slice_abstain != DHADAK_ABSTAIN_NONE) {
        out_result->abstain_reason = slice_abstain;
        return DHADAK_STATUS_OK;
    }

    std::vector<double> rms_vals;
    rms_vals.reserve(hops.size());
    std::vector<size_t> active_hops;
    for (size_t t = 0U; t < hops.size(); ++t) {
        rms_vals.push_back(hops[t].rms_dbfs);
        if (hops[t].rms_dbfs > kMinActiveRmsDbfs) {
            active_hops.push_back(t);
        }
    }
    const double p75 = pct_idx_inplace(rms_vals, 0.75);
    const double p90 = pct_idx_inplace(rms_vals, 0.90);
    const double p10 = pct_idx_inplace(rms_vals, 0.10);
    const double snr_floor_db = std::max(kMinActiveRmsDbfs, p75 - 10.0);

    std::vector<double> snr_vals;
    std::vector<double> inband_snr_vals;
    std::vector<double> flat_vals;
    for (size_t t = 0U; t < hops.size(); ++t) {
        if (hops[t].rms_dbfs >= snr_floor_db) {
            snr_vals.push_back(hops[t].snr_db_estimate);
            inband_snr_vals.push_back(aux[t].inband_snr_db_65_6000);
            flat_vals.push_back(aux[t].flatness_100_6000);
        }
    }
    if (snr_vals.empty()) {
        for (const size_t t : active_hops) {
            snr_vals.push_back(hops[t].snr_db_estimate);
            inband_snr_vals.push_back(aux[t].inband_snr_db_65_6000);
            flat_vals.push_back(aux[t].flatness_100_6000);
        }
    }

    double snr_db = snr_vals.empty() ? 0.0 : median_inplace(snr_vals);
    if (!flat_vals.empty() && (p90 - p10) < 4.0 && median_inplace(flat_vals) >= 0.45) {
        snr_db = std::min(snr_db, median_inplace(inband_snr_vals));
    }
    out_result->snr_db = snr_db;

    if (snr_db < kMinSnrDb) {
        out_result->abstain_reason = DHADAK_ABSTAIN_LOW_SNR;
        return DHADAK_STATUS_OK;
    }

    double lof_wb = 999.0;
    double v_d2_act = 0.0;
    double valley_rt60_ms = 0.0;
    bool has_room_smear = false;
    double cue_strength = 0.0;
    compute_reverb_metrics(
        hops, aux, active_hops, lof_wb, v_d2_act, valley_rt60_ms, has_room_smear, cue_strength
    );
    out_result->rt60_proxy_ms =
        has_room_smear ? valley_rt60_ms : std::min(valley_rt60_ms * cue_strength, kDryRt60CapMs);

    if (has_room_smear && valley_rt60_ms > kReverbValleyRt60ThresholdMs) {
        out_result->abstain_reason = DHADAK_ABSTAIN_HIGH_REVERB;
        return DHADAK_STATUS_OK;
    }
    if (tuning_offset_cents_max > DHADAK_TUNER_DETUNED_CENTS) {
        out_result->abstain_reason = DHADAK_ABSTAIN_DETUNED;
        return DHADAK_STATUS_OK;
    }

    const double snr_factor = std::clamp((snr_db - kMinSnrDb) / 25.0, 0.0, 1.0);
    const double tune_factor =
        std::clamp(1.0 - tuning_offset_cents_max / DHADAK_TUNER_DETUNED_CENTS, 0.0, 1.0);
    out_result->abstain_reason = DHADAK_ABSTAIN_NONE;
    out_result->confidence =
        std::clamp(0.5 * snr_factor + 0.3 * tune_factor + 0.2 * (1.0 - cue_strength), 0.0, 1.0);
    return DHADAK_STATUS_OK;
}

dhadak_status_t evaluate_bar_health(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double tuning_offset_cents_max,
    dhadak_bar_health_t* out_result
) {
    if (out_result == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_result = dhadak_bar_health_t{};
    if (!std::isfinite(tuning_offset_cents_max) || tuning_offset_cents_max < 0.0) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (!is_valid_hop_ms(hop_ms)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t v_status =
        validate_audio_buffer(samples, count, sample_rate_hz, kWindowSize);
    if (v_status != DHADAK_STATUS_OK) {
        return v_status;
    }

    double full_rms = 0.0;
    BarSliceStats stats{};
    compute_slice_stats(
        samples, 0U, count, full_rms, stats.rms_dbfs, stats.peak_abs, stats.clipped
    );

    const dhadak_abstain_reason_t slice_abstain = classify_bar_slice_abstain(stats);
    if (slice_abstain != DHADAK_ABSTAIN_NONE) {
        out_result->rms_dbfs = stats.rms_dbfs;
        out_result->peak_abs = stats.peak_abs;
        out_result->clipping_flag = stats.clipped ? 1 : 0;
        out_result->tuning_offset_cents_max = tuning_offset_cents_max;
        out_result->abstain_reason = slice_abstain;
        return DHADAK_STATUS_OK;
    }

    std::vector<dhadak_hop_features_t> hops;
    std::vector<InternalHopAux> aux;
    const dhadak_status_t f_status =
        extract_hop_features_internal(samples, count, sample_rate_hz, hop_ms, hops, &aux);
    if (f_status != DHADAK_STATUS_OK) {
        *out_result = dhadak_bar_health_t{};
        return f_status;
    }
    return evaluate_bar_health_from_features(stats, hops, aux, tuning_offset_cents_max, out_result);
}

dhadak_status_t evaluate_slot_health_from_features(
    const std::vector<dhadak_hop_features_t>& hops,
    const std::vector<InternalHopAux>& aux,
    double slot_start_ms,
    double slot_end_ms,
    dhadak_slot_health_t* out_result
) {
    if (out_result == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_result = dhadak_slot_health_t{};
    if (!std::isfinite(slot_start_ms) || !std::isfinite(slot_end_ms) ||
        slot_start_ms < 0.0 || slot_end_ms <= slot_start_ms) {
        return DHADAK_STATUS_INVALID_ARG;
    }

    out_result->slot_start_ms = slot_start_ms;
    out_result->slot_end_ms = slot_end_ms;

    std::vector<size_t> slot_hops;
    double sum_rms_sq = 0.0;
    double max_rms_dbfs = -120.0;
    for (size_t t = 0U; t < hops.size(); ++t) {
        const double ts = hops[t].timestamp_ms;
        if (ts >= slot_start_ms && ts < slot_end_ms) {
            slot_hops.push_back(t);
            sum_rms_sq += hops[t].rms_energy * hops[t].rms_energy;
            if (hops[t].rms_dbfs > max_rms_dbfs) {
                max_rms_dbfs = hops[t].rms_dbfs;
            }
        }
    }
    out_result->hop_count = static_cast<uint32_t>(slot_hops.size());
    if (slot_hops.empty() || max_rms_dbfs < kMinActiveRmsDbfs) {
        out_result->slot_abstain_reason = DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE;
        out_result->rms_dbfs = slot_hops.empty() ? 0.0 : max_rms_dbfs;
        return DHADAK_STATUS_OK;
    }

    const double slot_rms = std::sqrt(sum_rms_sq / static_cast<double>(slot_hops.size()));
    out_result->rms_dbfs = compute_rms_dbfs(slot_rms);

    std::vector<double> slot_rms_vals;
    std::vector<double> active_snrs;
    std::vector<double> active_flats;
    slot_rms_vals.reserve(slot_hops.size());
    for (const size_t t : slot_hops) {
        slot_rms_vals.push_back(hops[t].rms_dbfs);
        if (hops[t].rms_dbfs > kMinActiveRmsDbfs) {
            active_snrs.push_back(hops[t].snr_db_estimate);
            active_flats.push_back(aux[t].flatness_100_6000);
        }
    }
    const double slot_med_rms = median_inplace(slot_rms_vals);
    out_result->snr_db = active_snrs.empty() ? 0.0 : median_inplace(active_snrs);
    out_result->spectral_flatness = active_flats.empty() ? 0.0 : median_inplace(active_flats);

    // 2. TRANSIENT_NOISE (evaluated before SNR gate so broadband coughs/knocks emit TRANSIENT_NOISE).
    size_t cur_run = 0U;
    double cur_peak_flat = 0.0;
    double cur_peak_rms = -120.0;
    bool burst_found = false;
    double burst_flat = 0.0;
    auto flush_burst = [&]() noexcept {
        if (cur_run >= 2U && (cur_run < slot_hops.size() || cur_peak_rms >= slot_med_rms + 3.0)) {
            burst_found = true;
            burst_flat = std::max(burst_flat, cur_peak_flat);
        }
        cur_run = 0U;
        cur_peak_flat = 0.0;
        cur_peak_rms = -120.0;
    };
    for (const size_t t : slot_hops) {
        double max_chroma = 0.0;
        for (const double c : hops[t].harmonic_chroma) {
            if (c > max_chroma) {
                max_chroma = c;
            }
        }
        const bool is_flat_hop = hops[t].rms_dbfs >= kSlotBurstRmsFloor &&
                                 aux[t].flatness_100_6000 >= kSlotBurstFlatness &&
                                 max_chroma < kSlotBurstMaxChroma;
        if (is_flat_hop) {
            ++cur_run;
            cur_peak_flat = std::max(cur_peak_flat, aux[t].flatness_100_6000);
            cur_peak_rms = std::max(cur_peak_rms, hops[t].rms_dbfs);
        } else {
            flush_burst();
        }
    }
    flush_burst();
    if (burst_found) {
        out_result->spectral_flatness = burst_flat;
        out_result->slot_abstain_reason = DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE;
        return DHADAK_STATUS_OK;
    }

    // 3. SPEECH_BLEED on post-attack active hops.
    std::vector<double> speech_ratios;
    std::vector<double> speech_flats;
    std::vector<double> chroma_sims;
    size_t prev_post_idx = slot_hops.size() + 1U;
    for (size_t i = 0U; i < slot_hops.size(); ++i) {
        const size_t t = slot_hops[i];
        const bool is_attack = (hops[t].is_onset != 0) || (t > 0U && hops[t - 1U].is_onset != 0);
        if (is_attack || hops[t].rms_dbfs < kSlotSpeechMinRms) {
            continue;
        }
        speech_ratios.push_back(aux[t].speech_band_ratio);
        speech_flats.push_back(aux[t].flatness_300_3400);
        if (prev_post_idx < slot_hops.size() && slot_hops[prev_post_idx] + 1U == t) {
            chroma_sims.push_back(
                cosine_similarity_12(hops[slot_hops[prev_post_idx]].harmonic_chroma, hops[t].harmonic_chroma)
            );
        }
        prev_post_idx = i;
    }
    if (!speech_ratios.empty()) {
        out_result->speech_band_ratio = median_inplace(speech_ratios);
    }
    if (!chroma_sims.empty()) {
        out_result->chroma_stability = median_inplace(chroma_sims);
    }
    if (speech_ratios.size() >= 3U && chroma_sims.size() >= 2U) {
        const double med_speech_flat = median_inplace(speech_flats);
        if (out_result->speech_band_ratio >= kSlotSpeechBandRatio &&
            (out_result->chroma_stability < kSlotSpeechMaxStability ||
             med_speech_flat >= kSlotSpeechFlatness)) {
            out_result->slot_abstain_reason = DHADAK_SLOT_ABSTAIN_SPEECH_BLEED;
            return DHADAK_STATUS_OK;
        }
    }

    if (out_result->snr_db < kMinSnrDb) {
        out_result->slot_abstain_reason = DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE;
        return DHADAK_STATUS_OK;
    }

    const double snr_factor = std::clamp((out_result->snr_db - kMinSnrDb) / 25.0, 0.0, 1.0);
    const double flat_factor = std::clamp(1.0 - out_result->spectral_flatness / 0.25, 0.0, 1.0);
    out_result->slot_abstain_reason = DHADAK_SLOT_ABSTAIN_NONE;
    out_result->confidence = std::clamp(0.6 * snr_factor + 0.4 * flat_factor, 0.0, 1.0);
    return DHADAK_STATUS_OK;
}

dhadak_status_t evaluate_slot_health(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double slot_start_ms,
    double slot_end_ms,
    dhadak_slot_health_t* out_result
) {
    if (out_result == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_result = dhadak_slot_health_t{};
    if (!std::isfinite(slot_start_ms) || !std::isfinite(slot_end_ms) ||
        slot_start_ms < 0.0 || slot_end_ms <= slot_start_ms) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (!is_valid_hop_ms(hop_ms)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t v_status =
        validate_audio_buffer(samples, count, sample_rate_hz, kWindowSize);
    if (v_status != DHADAK_STATUS_OK) {
        return v_status;
    }

    std::vector<dhadak_hop_features_t> hops;
    std::vector<InternalHopAux> aux;
    const dhadak_status_t f_status =
        extract_hop_features_internal(samples, count, sample_rate_hz, hop_ms, hops, &aux);
    if (f_status != DHADAK_STATUS_OK) {
        *out_result = dhadak_slot_health_t{};
        return f_status;
    }
    return evaluate_slot_health_from_features(hops, aux, slot_start_ms, slot_end_ms, out_result);
}

const char* abstain_reason_message(int32_t reason) noexcept {
    switch (reason) {
        case DHADAK_ABSTAIN_NONE:
            return "ok";
        case DHADAK_ABSTAIN_SILENT:
            return "audio too quiet or silent";
        case DHADAK_ABSTAIN_CLIPPING:
            return "audio clipping detected";
        case DHADAK_ABSTAIN_LOW_SNR:
            return "signal-to-noise ratio below minimum";
        case DHADAK_ABSTAIN_HIGH_REVERB:
            return "room reverberation too high";
        case DHADAK_ABSTAIN_DETUNED:
            return "instrument detuned beyond tolerance";
        case DHADAK_ABSTAIN_WRONG_INSTRUMENT:
            return "unexpected instrument timbre";
        case DHADAK_ABSTAIN_AMP_COMPRESSED:
            return "input appears heavily compressed";
        case DHADAK_ABSTAIN_BT_HFP_DEGRADED:
            return "bluetooth hands-free low-bandwidth input";
        case DHADAK_ABSTAIN_LOW_CONFIDENCE:
            return "low analysis confidence";
        default:
            return "unknown abstain reason";
    }
}

const char* slot_abstain_reason_message(int32_t reason) noexcept {
    switch (reason) {
        case DHADAK_SLOT_ABSTAIN_NONE:
            return "ok";
        case DHADAK_SLOT_ABSTAIN_SPEECH_BLEED:
            return "speech bleed detected in slot";
        case DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE:
            return "transient noise detected in slot";
        case DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE:
            return "low slot confidence";
        default:
            return "unknown slot abstain reason";
    }
}

}  // namespace dhadak::dsp
