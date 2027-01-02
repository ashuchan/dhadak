#include "strum_align.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "dsp_fft.hpp"

namespace dhadak::strum {
namespace {

inline constexpr size_t kEnvStrideSamples = static_cast<size_t>(DHADAK_NATIVE_SAMPLE_RATE_HZ / 500U);
inline constexpr size_t kEnvWinSamples = 2U * kEnvStrideSamples;
inline constexpr double kEnvStrideMs = 2.0;
inline constexpr double kMinOnsetRmsDbfs = -50.0;
inline constexpr double kMinNoveltyFloor = 0.003;
inline constexpr double kNoveltyP95Frac = 0.12;
// Exceeds max in-band match cost (err / band_ms <= 1.0) so an in-band onset always
// matches instead of splitting into a miss + extra (cost 2.50).
inline constexpr double kMissExtraCost = 1.25;

enum class AlignOp : uint8_t {
    kNone = 0U,
    kMatch = 1U,
    kMiss = 2U,
    kExtra = 3U,
};

struct ChordKey {
    uint32_t pitch_class_mask = 0U;
    std::vector<std::array<int32_t, DHADAK_MAX_STRINGS>> voicings;

    bool operator==(const ChordKey& other) const noexcept {
        return pitch_class_mask == other.pitch_class_mask && voicings == other.voicings;
    }
};

// Sort and deduplicate voicings so reordered or duplicated voicing lists for the same
// chord do not report a false chord-switch transition.
ChordKey make_canonical_chord_key(const dhadak_chord_voicing_t& chord, uint32_t string_count) {
    ChordKey key{};
    key.pitch_class_mask = chord.pitch_class_mask;
    const uint32_t v_count = std::min(chord.voicing_count, DHADAK_MAX_VOICINGS);
    key.voicings.reserve(v_count);
    for (uint32_t v = 0U; v < v_count; ++v) {
        std::array<int32_t, DHADAK_MAX_STRINGS> tuple{};
        for (uint32_t s = 0U; s < string_count; ++s) {
            tuple[s] = chord.frets[v][s];
        }
        key.voicings.push_back(tuple);
    }
    std::sort(key.voicings.begin(), key.voicings.end());
    key.voicings.erase(
        std::unique(key.voicings.begin(), key.voicings.end()), key.voicings.end()
    );
    return key;
}

double interp_quantile_sorted(const std::vector<double>& sorted, double q) noexcept {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1U) {
        return sorted[0];
    }
    const double pos = q * static_cast<double>(sorted.size() - 1U);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(sorted.size() - 1U, lo + 1U);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

dhadak_timing_drift_label_t classify_drift(
    double mean_ms,
    double slope_ms_per_beat,
    double iqr_ms
) noexcept {
    if (mean_ms <= -30.0) {
        return DHADAK_DRIFT_RUSHING;
    }
    if (mean_ms >= 30.0) {
        return DHADAK_DRIFT_DRAGGING;
    }
    if (iqr_ms >= 35.0) {
        return DHADAK_DRIFT_UNEVEN_GROOVE;
    }
    if (mean_ms < -10.0 || (slope_ms_per_beat <= -4.0 && mean_ms <= 0.0)) {
        return DHADAK_DRIFT_SLIGHT_RUSH;
    }
    if (mean_ms > 10.0 || (slope_ms_per_beat >= 4.0 && mean_ms >= 0.0)) {
        return DHADAK_DRIFT_SLIGHT_DRAG;
    }
    return DHADAK_DRIFT_ON_TIME;
}

size_t find_nearest_slot(
    const std::vector<double>& expected_grid_ms,
    double onset_grid_ms
) noexcept {
    size_t best_slot = 0U;
    double best_dist = std::fabs(onset_grid_ms - expected_grid_ms[0]);
    for (size_t i = 1U; i < expected_grid_ms.size(); ++i) {
        const double dist = std::fabs(onset_grid_ms - expected_grid_ms[i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_slot = i;
        }
    }
    return best_slot;
}

void compute_2ms_envelopes(
    const float* samples,
    size_t count,
    std::vector<double>& out_rms_2ms,
    std::vector<double>& out_hf_2ms
) {
    const size_t n_frames = (count + kEnvStrideSamples - 1U) / kEnvStrideSamples;
    out_rms_2ms.assign(n_frames, 0.0);
    out_hf_2ms.assign(n_frames, 0.0);
    for (size_t k = 0U; k < n_frames; ++k) {
        const size_t start = k * kEnvStrideSamples;
        const size_t end = std::min(count, start + kEnvWinSamples);
        const size_t len = end - start;
        double sum_sq = 0.0;
        double hf_sq = 0.0;
        size_t hf_cnt = 0U;
        for (size_t i = start; i < end; ++i) {
            const double s = static_cast<double>(samples[i]);
            sum_sq += s * s;
            if (i > 0U) {
                const double d = s - static_cast<double>(samples[i - 1U]);
                hf_sq += d * d;
                ++hf_cnt;
            }
        }
        out_rms_2ms[k] = std::sqrt(sum_sq / static_cast<double>(std::max<size_t>(1U, len)));
        out_hf_2ms[k] = (hf_cnt > 0U) ? std::sqrt(hf_sq / static_cast<double>(hf_cnt)) : 0.0;
    }
}

// Backtrack from the local energy peak rather than scanning forward so brief pre-attack
// noise ripples inside [win_lo_ms, win_hi_ms) cannot pin the onset early.
double refine_onset_ms(
    const std::vector<double>& rms_2ms,
    const std::vector<double>& hf_2ms,
    double win_lo_ms,
    double win_hi_ms,
    double fallback_ms
) noexcept {
    const size_t n_frames = rms_2ms.size();
    const size_t k_lo =
        std::min(n_frames, static_cast<size_t>(std::max(0.0, std::floor(win_lo_ms / kEnvStrideMs))));
    const size_t k_hi =
        std::min(n_frames, static_cast<size_t>(std::max(0.0, std::ceil(win_hi_ms / kEnvStrideMs))));
    if (k_hi <= k_lo) {
        return fallback_ms;
    }
    double max_r = rms_2ms[k_lo];
    size_t k_max = k_lo;
    for (size_t k = k_lo; k < k_hi; ++k) {
        if (rms_2ms[k] > max_r) {
            max_r = rms_2ms[k];
            k_max = k;
        }
    }
    // Baseline is the minimum strictly before k_max (never after the peak) so a
    // declining chord tail at k_lo cannot cause premature early backtracking.
    double min_pre = rms_2ms[k_lo];
    for (size_t k = k_lo; k <= k_max; ++k) {
        min_pre = std::min(min_pre, rms_2ms[k]);
    }
    const size_t pre_lo = (k_lo > 4U) ? (k_lo - 4U) : 0U;
    if (k_lo > pre_lo) {
        double pre_r = 0.0;
        for (size_t p = pre_lo; p < k_lo; ++p) {
            pre_r += rms_2ms[p];
        }
        min_pre = std::min(min_pre, pre_r / static_cast<double>(k_lo - pre_lo));
    }
    const double rise = max_r - min_pre;
    if (rise >= 0.005) {
        const double thr_r = min_pre + 0.12 * rise;
        size_t bt = k_max;
        while (bt > k_lo && rms_2ms[bt - 1U] >= thr_r) {
            --bt;
        }
        return static_cast<double>(bt) * kEnvStrideMs;
    }
    double best_hf_jump = 0.0;
    size_t best_k = n_frames;
    for (size_t k = k_lo; k < k_hi; ++k) {
        const double prev_hf = (k == 0U) ? 0.0 : hf_2ms[k - 1U];
        const double jump = hf_2ms[k] - prev_hf;
        if (jump > best_hf_jump) {
            best_hf_jump = jump;
            best_k = k;
        }
    }
    return (best_k < n_frames) ? (static_cast<double>(best_k) * kEnvStrideMs) : fallback_ms;
}

}  // namespace

double slot_expected_time_ms(
    double bar_start_ms,
    double target_bpm,
    double swing_ratio,
    double beat_position,
    int32_t subdivision
) noexcept {
    const double beat_dur_ms = 60000.0 / target_bpm;
    const double whole = std::floor(beat_position + 1e-9);
    const double frac = std::max(0.0, beat_position - whole);
    double eff_frac = frac;
    if (subdivision == DHADAK_SUBDIV_EIGHTH && std::fabs(frac - 0.5) < 1e-3) {
        eff_frac = swing_ratio;
    } else if (subdivision == DHADAK_SUBDIV_SIXTEENTH) {
        if (std::fabs(frac - 0.25) < 1e-3) {
            eff_frac = 0.5 * swing_ratio;
        } else if (std::fabs(frac - 0.75) < 1e-3) {
            eff_frac = 0.5 + 0.5 * swing_ratio;
        }
    }
    return bar_start_ms + (whole + eff_frac) * beat_dur_ms;
}

double min_inter_slot_ms(const std::vector<double>& expected_grid_ms) noexcept {
    if (expected_grid_ms.size() <= 1U) {
        return 0.0;
    }
    double best = expected_grid_ms[1] - expected_grid_ms[0];
    for (size_t i = 2U; i < expected_grid_ms.size(); ++i) {
        best = std::min(best, expected_grid_ms[i] - expected_grid_ms[i - 1U]);
    }
    return best;
}

std::vector<DetectedOnset> detect_bar_onsets_ms(
    const float* samples,
    size_t count,
    const std::vector<dhadak_hop_features_t>& hops,
    uint32_t hop_ms,
    double min_gap_ms,
    uint32_t expected_slot_count
) {
    std::vector<DetectedOnset> onsets;
    if (samples == nullptr || count == 0U) {
        return onsets;
    }
    std::vector<double> rms_2ms;
    std::vector<double> hf_2ms;
    compute_2ms_envelopes(samples, count, rms_2ms, hf_2ms);
    const size_t n_frames = rms_2ms.size();

    const double buf_dur_ms =
        static_cast<double>(count) * 1000.0 / static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
    const double hop_len_ms = static_cast<double>(hop_ms);
    const double refractory_ms =
        (expected_slot_count <= 1U) ? 90.0 : std::clamp(0.45 * min_gap_ms, 50.0, 90.0);

    auto push_if_spaced = [&](double raw_ms, double novelty) {
        for (auto& existing : onsets) {
            if (std::fabs(raw_ms - existing.raw_ms) < refractory_ms) {
                if (novelty > existing.novelty) {
                    existing = {raw_ms, novelty};
                }
                return;
            }
        }
        onsets.push_back({raw_ms, novelty});
    };

    // 1. Scale-invariant hop spectral-flux onsets (phase-beat invariant on ringing chord tails).
    if (!hops.empty()) {
        std::vector<double> fluxes;
        fluxes.reserve(hops.size());
        double max_flux = 0.0;
        for (const auto& hop : hops) {
            fluxes.push_back(hop.spectral_flux);
            max_flux = std::max(max_flux, hop.spectral_flux);
        }
        std::vector<double> scratch = fluxes;
        const double med_flux = dsp::median_inplace(scratch);
        for (double& v : scratch) {
            v = std::fabs(v - med_flux);
        }
        const double mad_flux = dsp::median_inplace(scratch);
        const double flux_thr =
            std::max({0.015, 0.22 * max_flux, 2.5 * med_flux + 5.0 * mad_flux});

        // Warmup check for bar-start strums starting at t=0..40 ms where hops[0].spectral_flux == 0.
        if (hops[0].rms_dbfs >= kMinOnsetRmsDbfs) {
            const double win0_end = std::min(buf_dur_ms, 2.0 * kHalfWindowMs);
            const double raw0 = refine_onset_ms(rms_2ms, hf_2ms, 0.0, win0_end, 0.0);
            push_if_spaced(raw0, std::max(kMinNoveltyFloor, max_flux * 0.1));
        }

        double last_hop_onset_ms = onsets.empty() ? -1e9 : onsets.back().raw_ms;
        for (size_t t = 1U; t < hops.size(); ++t) {
            const auto& hop = hops[t];
            const bool audible =
                (hop.rms_dbfs >= kMinOnsetRmsDbfs) ||
                (t + 1U < hops.size() && hops[t + 1U].rms_dbfs >= kMinOnsetRmsDbfs);
            if (!audible) {
                continue;
            }
            // Reject low-novelty spectral-flux bumps caused by decaying/released chord tails
            // (falling RMS) unless the flux peak is strong enough to signal a real re-attack.
            const bool flux_not_decay =
                (hop.spectral_flux >= 0.35 * max_flux) ||
                (hop.rms_dbfs >= hops[t - 1U].rms_dbfs - 0.5);
            const bool flux_peak = (hop.spectral_flux > flux_thr) &&
                                   (hop.spectral_flux >= hops[t - 1U].spectral_flux) &&
                                   flux_not_decay;
            const bool u3_onset = (hop.is_onset != 0);
            if (!flux_peak && !u3_onset) {
                continue;
            }
            const double hop_start_ms = std::max(0.0, hop.timestamp_ms - kHalfWindowMs);
            const double hop_end_ms = std::min(buf_dur_ms, hop.timestamp_ms + kHalfWindowMs);
            if (hop.timestamp_ms - last_hop_onset_ms < refractory_ms) {
                continue;
            }
            // Also skip secondary hops still inside an already-accepted strum attack window.
            if (!onsets.empty() && hop_start_ms - onsets.back().raw_ms < refractory_ms) {
                continue;
            }
            // Expand slightly left of hop_start_ms so leading-edge strums rising before the
            // hop boundary still resolve to their true attack.
            const double ref_lo = std::max(0.0, hop_start_ms - 4.0);
            const double ref_hi = std::min(buf_dur_ms, std::max(hop_end_ms, hop_start_ms + hop_len_ms));
            const double raw_ms = refine_onset_ms(rms_2ms, hf_2ms, ref_lo, ref_hi, hop.timestamp_ms);
            const double nov_val = std::max(kMinNoveltyFloor, hop.spectral_flux);
            push_if_spaced(raw_ms, nov_val);
            last_hop_onset_ms = raw_ms;
        }
    }

    // 2. Broadband percussive burst catch (hf_2ms jump) for chucks/knocks whose diffuse white-noise
    //    spectrum may sit under the harmonic chord's spectral-flux threshold.
    constexpr size_t kPreHfFrames = 8U;
    double last_hf_onset_ms = -1e9;
    for (size_t k = 1U; k < n_frames; ++k) {
        const size_t p_lo = (k > kPreHfFrames) ? (k - kPreHfFrames) : 0U;
        double pre_hf = 0.0;
        for (size_t p = p_lo; p < k; ++p) {
            pre_hf += hf_2ms[p];
        }
        pre_hf /= static_cast<double>(k - p_lo);
        const size_t post_hi = std::min(n_frames, k + 4U);
        double post_hf = 0.0;
        for (size_t p = k; p < post_hi; ++p) {
            post_hf += hf_2ms[p];
        }
        post_hf /= static_cast<double>(post_hi - k);
        const double jump = post_hf - pre_hf;
        const bool is_hf_burst =
            post_hf >= 0.015 && jump >= 0.012 && post_hf >= 3.5 * std::max(1e-5, pre_hf);
        if (!is_hf_burst) {
            continue;
        }
        const double t_ms = static_cast<double>(k) * kEnvStrideMs;
        if (t_ms - last_hf_onset_ms < refractory_ms) {
            continue;
        }
        // Refine to the first frame reaching 25% of the jump to avoid early/late bias.
        size_t bt = k;
        while (bt > p_lo && hf_2ms[bt - 1U] >= pre_hf + 0.25 * jump) {
            --bt;
        }
        push_if_spaced(static_cast<double>(bt) * kEnvStrideMs, std::max(kNoveltyP95Frac, jump));
        last_hf_onset_ms = t_ms;
    }

    // Trim lowest-novelty onsets before chronological sorting to avoid an extra full sort.
    if (onsets.size() > kMaxDetectedOnsets) {
        std::sort(onsets.begin(), onsets.end(), [](const DetectedOnset& a, const DetectedOnset& b) {
            if (a.novelty != b.novelty) {
                return a.novelty > b.novelty;
            }
            return a.raw_ms < b.raw_ms;
        });
        onsets.resize(kMaxDetectedOnsets);
    }
    std::sort(onsets.begin(), onsets.end(), [](const DetectedOnset& a, const DetectedOnset& b) {
        return a.raw_ms < b.raw_ms;
    });
    return onsets;
}

std::vector<AlignedEvent> align_onsets_to_slots(
    const std::vector<double>& expected_grid_ms,
    const std::vector<DetectedOnset>& onsets,
    double loopback_offset_ms
) {
    const size_t m = expected_grid_ms.size();
    const size_t n = onsets.size();
    std::vector<double> onsets_grid_ms(n, 0.0);
    for (size_t j = 0U; j < n; ++j) {
        onsets_grid_ms[j] = onsets[j].raw_ms - loopback_offset_ms;
    }

    const double gap_ms = min_inter_slot_ms(expected_grid_ms);
    const double band_ms = (m <= 1U) ? 180.0 : std::clamp(0.45 * gap_ms, 40.0, 180.0);
    const long long band_w =
        std::max<long long>(4, std::llabs(static_cast<long long>(m) - static_cast<long long>(n)) + 4);

    constexpr double kInf = std::numeric_limits<double>::infinity();
    const size_t cols = n + 1U;
    std::vector<double> dp((m + 1U) * cols, kInf);
    std::vector<AlignOp> op((m + 1U) * cols, AlignOp::kNone);
    auto idx = [cols](size_t i, size_t j) noexcept { return i * cols + j; };

    dp[idx(0U, 0U)] = 0.0;
    for (size_t i = 1U; i <= m; ++i) {
        dp[idx(i, 0U)] = dp[idx(i - 1U, 0U)] + kMissExtraCost;
        op[idx(i, 0U)] = AlignOp::kMiss;
    }
    for (size_t j = 1U; j <= n; ++j) {
        dp[idx(0U, j)] = dp[idx(0U, j - 1U)] + kMissExtraCost;
        op[idx(0U, j)] = AlignOp::kExtra;
    }

    for (size_t i = 1U; i <= m; ++i) {
        for (size_t j = 1U; j <= n; ++j) {
            const long long scaled_j = static_cast<long long>(
                std::llround(static_cast<double>(j) * static_cast<double>(m) / static_cast<double>(n))
            );
            const double miss_cost = dp[idx(i - 1U, j)] + kMissExtraCost;
            const double extra_cost = dp[idx(i, j - 1U)] + kMissExtraCost;
            double best = miss_cost;
            AlignOp best_op = AlignOp::kMiss;
            if (extra_cost < best) {
                best = extra_cost;
                best_op = AlignOp::kExtra;
            }
            if (std::llabs(static_cast<long long>(i) - scaled_j) <= band_w) {
                const double err = std::fabs(onsets_grid_ms[j - 1U] - expected_grid_ms[i - 1U]);
                if (err <= band_ms) {
                    const double match_cost = dp[idx(i - 1U, j - 1U)] + (err / band_ms);
                    if (match_cost <= best) {
                        best = match_cost;
                        best_op = AlignOp::kMatch;
                    }
                }
            }
            dp[idx(i, j)] = best;
            op[idx(i, j)] = best_op;
        }
    }

    std::vector<AlignedEvent> expected_events;
    std::vector<AlignedEvent> extra_events;
    expected_events.reserve(m);
    size_t i = m;
    size_t j = n;
    while (i > 0U || j > 0U) {
        const AlignOp step = op[idx(i, j)];
        if (step == AlignOp::kMatch) {
            AlignedEvent ev{};
            ev.slot = static_cast<uint32_t>(i - 1U);
            ev.onset_index = j - 1U;
            ev.onset_raw_ms = onsets[j - 1U].raw_ms;
            ev.onset_grid_ms = onsets_grid_ms[j - 1U];
            ev.expected_grid_ms = expected_grid_ms[i - 1U];
            ev.onset_err_ms = ev.onset_grid_ms - ev.expected_grid_ms;
            ev.novelty = onsets[j - 1U].novelty;
            expected_events.push_back(ev);
            --i;
            --j;
        } else if (step == AlignOp::kMiss) {
            AlignedEvent ev{};
            ev.slot = static_cast<uint32_t>(i - 1U);
            ev.is_missed = 1;
            ev.expected_grid_ms = expected_grid_ms[i - 1U];
            expected_events.push_back(ev);
            --i;
        } else {
            const size_t nearest = find_nearest_slot(expected_grid_ms, onsets_grid_ms[j - 1U]);
            AlignedEvent ev{};
            ev.slot = static_cast<uint32_t>(nearest);
            ev.is_extra = 1;
            ev.onset_index = j - 1U;
            ev.onset_raw_ms = onsets[j - 1U].raw_ms;
            ev.onset_grid_ms = onsets_grid_ms[j - 1U];
            ev.expected_grid_ms = expected_grid_ms[nearest];
            ev.onset_err_ms = ev.onset_grid_ms - ev.expected_grid_ms;
            ev.novelty = onsets[j - 1U].novelty;
            extra_events.push_back(ev);
            --j;
        }
    }

    // Retain all M <= 32 expected slot events; trim lowest-novelty extras if M + E > 64.
    const size_t max_extras = (m < DHADAK_MAX_STROKE_EVENTS) ? (DHADAK_MAX_STROKE_EVENTS - m) : 0U;
    if (extra_events.size() > max_extras) {
        std::sort(
            extra_events.begin(),
            extra_events.end(),
            [](const AlignedEvent& a, const AlignedEvent& b) {
                if (a.novelty != b.novelty) {
                    return a.novelty > b.novelty;
                }
                const double da = std::fabs(a.onset_err_ms);
                const double db = std::fabs(b.onset_err_ms);
                if (da != db) {
                    return da < db;
                }
                return a.onset_grid_ms < b.onset_grid_ms;
            }
        );
        extra_events.resize(max_extras);
    }

    std::vector<AlignedEvent> combined;
    combined.reserve(expected_events.size() + extra_events.size());
    combined.insert(combined.end(), expected_events.begin(), expected_events.end());
    combined.insert(combined.end(), extra_events.begin(), extra_events.end());
    std::sort(combined.begin(), combined.end(), [](const AlignedEvent& a, const AlignedEvent& b) {
        if (a.slot != b.slot) {
            return a.slot < b.slot;
        }
        if (a.is_extra != b.is_extra) {
            return a.is_extra < b.is_extra;
        }
        if (a.onset_grid_ms != b.onset_grid_ms) {
            return a.onset_grid_ms < b.onset_grid_ms;
        }
        return a.onset_index < b.onset_index;
    });
    return combined;
}

dhadak_timing_drift_t compute_timing_drift(
    const std::vector<AlignedEvent>& events,
    const dhadak_expected_slot_t* expected_slots,
    const std::vector<int32_t>& expected_slot_abstained
) {
    dhadak_timing_drift_t out{};
    out.label = DHADAK_DRIFT_ON_TIME;
    std::vector<double> errs;
    std::vector<double> beats;
    for (const auto& ev : events) {
        if (ev.is_extra != 0 || ev.is_missed != 0) {
            continue;
        }
        if (expected_slot_abstained[ev.slot] != DHADAK_SLOT_ABSTAIN_NONE) {
            continue;
        }
        errs.push_back(ev.onset_err_ms);
        beats.push_back(expected_slots[ev.slot].beat_position);
    }
    if (errs.empty()) {
        return out;
    }
    const size_t n = errs.size();
    out.matched_count = static_cast<uint32_t>(n);

    double sum_e = 0.0;
    double sum_b = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        sum_e += errs[i];
        sum_b += beats[i];
    }
    const double mean_e = sum_e / static_cast<double>(n);
    const double mean_b = sum_b / static_cast<double>(n);
    out.mean_ms = mean_e;

    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        const double db = beats[i] - mean_b;
        num += db * (errs[i] - mean_e);
        den += db * db;
    }
    if (n < 2U || den <= 1e-9) {
        out.slope_ms_per_beat = 0.0;
    } else {
        out.slope_ms_per_beat = num / den;
    }

    std::sort(errs.begin(), errs.end());
    out.iqr_ms = interp_quantile_sorted(errs, 0.75) - interp_quantile_sorted(errs, 0.25);
    out.label = classify_drift(out.mean_ms, out.slope_ms_per_beat, out.iqr_ms);
    return out;
}

bool compute_chord_switch_delay_ms(
    const dhadak_strum_bar_request_t& request,
    uint32_t string_count,
    const std::vector<AlignedEvent>& events,
    const std::vector<int32_t>& expected_slot_abstained,
    double& out_delay_ms
) {
    out_delay_ms = 0.0;
    std::vector<ChordKey> slot_keys;
    slot_keys.reserve(request.expected_slot_count);
    for (uint32_t s = 0U; s < request.expected_slot_count; ++s) {
        slot_keys.push_back(make_canonical_chord_key(request.expected_slots[s].chord, string_count));
    }
    const bool has_prev = (request.has_prev_chord == 1);
    const ChordKey prev_key =
        has_prev ? make_canonical_chord_key(request.prev_chord, string_count) : ChordKey{};

    double sum_delay = 0.0;
    size_t delay_count = 0U;
    for (const auto& ev : events) {
        if (ev.is_extra != 0 || ev.is_missed != 0) {
            continue;
        }
        if (expected_slot_abstained[ev.slot] != DHADAK_SLOT_ABSTAIN_NONE) {
            continue;
        }
        bool is_transition = false;
        if (ev.slot == 0U) {
            is_transition = has_prev && (slot_keys[0] != prev_key);
        } else {
            is_transition = (slot_keys[ev.slot] != slot_keys[ev.slot - 1U]);
        }
        if (is_transition) {
            sum_delay += std::max(0.0, ev.onset_err_ms);
            ++delay_count;
        }
    }
    if (delay_count == 0U) {
        return false;
    }
    out_delay_ms = sum_delay / static_cast<double>(delay_count);
    return true;
}

}  // namespace dhadak::strum
