#include "strum_chord.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dsp_fft.hpp"
#include "instrument_profile.hpp"

namespace dhadak::strum {
namespace {

inline constexpr double kSamplesPerMs = dsp::kSampleRateHz * 0.001;
inline constexpr double kMinProbeWinSec = 0.050;
inline constexpr double kMinSidebandHz = 50.0;

struct HannWindow {
    std::vector<double> weights;
    double sum = 0.0;
};

// Precompute the Hann weights once per slot so all active, harmonic, stray, and sideband
// Goertzel probes share one cosine pass instead of calling std::cos() per sample per probe.
HannWindow build_hann_window(size_t len) {
    HannWindow win{};
    win.weights.resize(len);
    const double inv_len = 1.0 / static_cast<double>(len);
    double sum = 0.0;
    for (size_t n = 0U; n < len; ++n) {
        const double w = 0.5 - 0.5 * std::cos(2.0 * dsp::kPi * static_cast<double>(n) * inv_len);
        win.weights[n] = w;
        sum += w;
    }
    win.sum = sum;
    return win;
}

// Hann-windowed single-frequency Goertzel normalized so amplitude-A sinusoid yields magnitude ~A.
double goertzel_hann_mag(
    const float* samples,
    size_t start_idx,
    const HannWindow& win,
    double freq_hz
) noexcept {
    const size_t len = win.weights.size();
    if (len < 16U || win.sum <= 1e-9 || freq_hz <= 0.0 || freq_hz >= 0.5 * dsp::kSampleRateHz) {
        return 0.0;
    }
    const double omega = 2.0 * dsp::kPi * freq_hz / dsp::kSampleRateHz;
    const double coeff = 2.0 * std::cos(omega);
    double q1 = 0.0;
    double q2 = 0.0;
    for (size_t n = 0U; n < len; ++n) {
        const double x = static_cast<double>(samples[start_idx + n]) * win.weights[n];
        const double q0 = coeff * q1 - q2 + x;
        q2 = q1;
        q1 = q0;
    }
    const double power = std::max(0.0, q1 * q1 + q2 * q2 - coeff * q1 * q2);
    return 2.0 * std::sqrt(power) / win.sum;
}

void build_mask_template(uint32_t mask, double out_tpl[DHADAK_DSP_CHROMA_BINS]) noexcept {
    for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
        out_tpl[c] = ((mask & (1U << c)) != 0U) ? 1.0 : 0.0;
    }
}

void build_voicing_template(
    const dhadak_instrument_profile_t& profile,
    const int32_t* frets,
    double out_tpl[DHADAK_DSP_CHROMA_BINS]
) noexcept {
    for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
        out_tpl[c] = 0.0;
    }
    for (uint32_t s = 0U; s < profile.string_count; ++s) {
        const int32_t fret = frets[s];
        if (fret < 0) {
            continue;
        }
        const int32_t sounding_midi = profile.midi_tuning[s] + profile.capo_fret + fret;
        const int32_t pc = ((sounding_midi % 12) + 12) % 12;
        out_tpl[pc] += 1.0;
    }
}

void compute_slot_chroma(
    const std::vector<dhadak_hop_features_t>& hops,
    double onset_raw_ms,
    double slot_start_raw_ms,
    double slot_end_raw_ms,
    double eff_end_raw_ms,
    double out_chroma[DHADAK_DSP_CHROMA_BINS]
) noexcept {
    for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
        out_chroma[c] = 0.0;
    }
    auto accumulate = [&](double lo_ms, double hi_ms) noexcept -> double {
        double weight_sum = 0.0;
        for (const auto& hop : hops) {
            if (hop.timestamp_ms >= lo_ms && hop.timestamp_ms < hi_ms &&
                hop.rms_dbfs >= dsp::kMinActiveRmsDbfs) {
                const double w = std::max(1e-6, hop.rms_energy);
                for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
                    out_chroma[c] += w * hop.harmonic_chroma[c];
                }
                weight_sum += w;
            }
        }
        return weight_sum;
    };

    double total_w = accumulate(onset_raw_ms + 10.0, eff_end_raw_ms);
    if (total_w <= 0.0) {
        total_w = accumulate(slot_start_raw_ms, slot_end_raw_ms);
    }
    if (total_w > 0.0) {
        for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
            out_chroma[c] /= total_w;
        }
    }
}

bool collides_with_active_harmonic(
    double freq_hz,
    double clearance_hz,
    const std::array<double, DHADAK_MAX_STRINGS>& active_freqs,
    size_t active_count
) noexcept {
    for (size_t i = 0U; i < active_count; ++i) {
        const double f = active_freqs[i];
        for (int h = 1; h <= 3; ++h) {
            if (std::fabs(freq_hz - static_cast<double>(h) * f) < clearance_hz) {
                return true;
            }
        }
    }
    return false;
}

double probe_sideband_floor(
    const float* samples,
    size_t start_idx,
    const HannWindow& win,
    double f0_hz,
    double t_win_s,
    const std::array<double, DHADAK_MAX_STRINGS>& active_freqs,
    size_t active_count,
    double fallback_floor
) noexcept {
    const double clearance_hz = 2.5 / t_win_s;
    const double guard_hz = std::max(0.15 * f0_hz, clearance_hz);
    const double f_lo = f0_hz - guard_hz;
    const double f_hi = f0_hz + guard_hz;

    double sum = 0.0;
    size_t used = 0U;
    if (f_lo >= kMinSidebandHz &&
        !collides_with_active_harmonic(f_lo, clearance_hz, active_freqs, active_count)) {
        sum += goertzel_hann_mag(samples, start_idx, win, f_lo);
        ++used;
    }
    if (f_hi < 0.48 * dsp::kSampleRateHz &&
        !collides_with_active_harmonic(f_hi, clearance_hz, active_freqs, active_count)) {
        sum += goertzel_hann_mag(samples, start_idx, win, f_hi);
        ++used;
    }
    return (used > 0U) ? (sum / static_cast<double>(used)) : fallback_floor;
}

double predicted_bleed_mag(
    double target_freq_hz,
    const std::array<double, DHADAK_MAX_STRINGS>& active_freqs,
    const std::array<double, DHADAK_MAX_STRINGS>& active_mags,
    size_t active_count,
    double rolloff_db_oct,
    int max_harmonic
) noexcept {
    // Coherent amplitude sum bounds worst-case in-phase harmonic interference (e.g., B2 H2 + E2 H3 at B3).
    double bleed_amp = 0.0;
    for (size_t j = 0U; j < active_count; ++j) {
        const double fj = active_freqs[j];
        if (fj >= target_freq_hz * 0.96) {
            continue;
        }
        for (int k = 2; k <= max_harmonic; ++k) {
            const double hk = static_cast<double>(k) * fj;
            if (std::fabs(target_freq_hz - hk) <= 0.03 * target_freq_hz) {
                const double gain = std::pow(2.0, rolloff_db_oct * std::log2(static_cast<double>(k)) / 6.0);
                bleed_amp += active_mags[j] * gain;
                break;
            }
        }
    }
    return bleed_amp;
}

void compute_active_f0_bounds(
    const dhadak_instrument_profile_t& profile,
    const int32_t* frets_or_null,
    double& out_min_f0,
    double& out_max_f0
) noexcept {
    double min_f = 1e9;
    double max_f = 0.0;
    for (uint32_t s = 0U; s < profile.string_count; ++s) {
        if (frets_or_null != nullptr && frets_or_null[s] < 0) {
            continue;
        }
        const int32_t fret = (frets_or_null != nullptr) ? frets_or_null[s] : 0;
        const double f = dhadak::midi_to_freq_hz(profile.midi_tuning[s] + profile.capo_fret + fret);
        min_f = std::min(min_f, f);
        max_f = std::max(max_f, f);
    }
    if (max_f <= 0.0) {
        out_min_f0 = 82.41;
        out_max_f0 = 329.63;
        return;
    }
    out_min_f0 = min_f;
    out_max_f0 = max_f;
}

void detect_stray_open_strings(
    const float* samples,
    size_t start_idx,
    const HannWindow& win,
    double t_win_s,
    const dhadak_instrument_profile_t& profile,
    const dhadak_chord_voicing_t& chord,
    const int32_t* frets,
    int32_t min_active_midi,
    const std::array<double, DHADAK_MAX_STRINGS>& active_freqs,
    size_t active_count,
    double med_active_mag,
    double fallback_floor,
    ChordEvalResult& res
) noexcept {
    for (uint32_t s = 0U; s < profile.string_count; ++s) {
        if (frets[s] >= 0) {
            continue;
        }
        const int32_t open_midi = profile.midi_tuning[s] + profile.capo_fret;
        const int32_t pc = ((open_midi % 12) + 12) % 12;
        const bool is_stray_candidate =
            (open_midi < min_active_midi) || ((chord.pitch_class_mask & (1U << pc)) == 0U);
        if (!is_stray_candidate) {
            continue;
        }
        const double f_open = dhadak::midi_to_freq_hz(open_midi);
        const double mag = goertzel_hann_mag(samples, start_idx, win, f_open);
        const double sb_floor = probe_sideband_floor(
            samples, start_idx, win, f_open, t_win_s, active_freqs, active_count, fallback_floor
        );
        if (mag > 0.005 && mag > std::max(3.0 * sb_floor, 0.28 * med_active_mag)) {
            res.extra_open_strings[res.extra_open_strings_count++] = s;
        }
    }
}

void detect_missing_strings(
    const float* samples,
    size_t start_idx,
    const HannWindow& win,
    double t_win_s,
    const dhadak_instrument_profile_t& profile,
    const std::array<double, DHADAK_MAX_STRINGS>& active_freqs,
    const std::array<double, DHADAK_MAX_STRINGS>& active_mags,
    const std::array<double, DHADAK_MAX_STRINGS>& active_h2_mags,
    const std::array<uint32_t, DHADAK_MAX_STRINGS>& active_strings,
    size_t active_count,
    double med_active_mag,
    double fallback_floor,
    ChordEvalResult& res
) noexcept {
    // Require >= 3 active strings so a single missing string cannot drag down the median reference.
    if (active_count < 3U) {
        return;
    }
    // Clamp rolloff at -6 dB/oct so bright picks on steeper-rolloff profiles (e.g., nylon)
    // do not under-predict harmonic bleed and trigger false missing-string flags.
    constexpr double kHeavyH2BleedFrac = 0.70;
    constexpr double kMissingH3Frac = 0.08;
    const double eff_rolloff = std::max(profile.harmonic_rolloff_db_oct, -6.0);
    for (size_t i = 0U; i < active_count; ++i) {
        const double f0 = active_freqs[i];
        const double mag = active_mags[i];
        const double h2_mag = active_h2_mags[i];
        const double sb_floor = probe_sideband_floor(
            samples, start_idx, win, f0, t_win_s, active_freqs, active_count, fallback_floor
        );
        const double bleed_f0 = predicted_bleed_mag(
            f0, active_freqs, active_mags, active_count, eff_rolloff, 4
        );
        const double bleed_h2 = predicted_bleed_mag(
            2.0 * f0, active_freqs, active_mags, active_count, eff_rolloff, 6
        );
        const bool f0_weak =
            (bleed_f0 > 1e-4)
                ? (mag <= std::max(1.05 * bleed_f0, 0.22 * med_active_mag))
                : (mag <= std::max(2.5 * sb_floor, 0.22 * med_active_mag));
        const bool h2_weak =
            (bleed_h2 > 1e-4)
                ? (h2_mag <= std::max(1.05 * bleed_h2, 0.14 * med_active_mag))
                : (h2_mag <= 0.14 * med_active_mag);
        // When another active string's harmonic can mask f0, require H2 to drop too.
        // When lower-string harmonics heavily mask both f0 and H2 (e.g., D4 in G
        // (3,2,0,0,3,3) or B3 in Em), destructive interference can hide the active
        // string at f0/H2, so confirm absence via H3 as well.
        if (f0_weak && (bleed_f0 <= 1e-4 || h2_weak)) {
            if (bleed_f0 > 1e-4 && bleed_h2 >= kHeavyH2BleedFrac * med_active_mag) {
                const double h3_mag = goertzel_hann_mag(samples, start_idx, win, 3.0 * f0);
                if (h3_mag > kMissingH3Frac * med_active_mag) {
                    continue;
                }
            }
            res.strings_missing[res.strings_missing_count++] = active_strings[i];
        }
    }
}

}  // namespace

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
) {
    ChordEvalResult res{};
    double slot_chroma[DHADAK_DSP_CHROMA_BINS]{};
    compute_slot_chroma(hops, onset_raw_ms, slot_start_raw_ms, slot_end_raw_ms, eff_end_raw_ms, slot_chroma);

    const uint32_t v_count = std::min(chord.voicing_count, DHADAK_MAX_VOICINGS);
    if (v_count == 0U) {
        double tpl[DHADAK_DSP_CHROMA_BINS]{};
        build_mask_template(chord.pitch_class_mask, tpl);
        res.chroma_cos_sim = dsp::cosine_similarity_12(slot_chroma, tpl);
        compute_active_f0_bounds(profile, nullptr, res.min_active_f0_hz, res.max_active_f0_hz);
        return res;
    }

    double best_sim = -1.0;
    int32_t best_v = 0;
    for (uint32_t v = 0U; v < v_count; ++v) {
        double tpl[DHADAK_DSP_CHROMA_BINS]{};
        build_voicing_template(profile, chord.frets[v], tpl);
        const double sim = dsp::cosine_similarity_12(slot_chroma, tpl);
        if (sim > best_sim) {
            best_sim = sim;
            best_v = static_cast<int32_t>(v);
        }
    }
    res.best_voicing_index = best_v;
    res.chroma_cos_sim = std::max(0.0, best_sim);
    const int32_t* frets = chord.frets[best_v];
    compute_active_f0_bounds(profile, frets, res.min_active_f0_hz, res.max_active_f0_hz);

    if (skip_string_diagnostics || samples == nullptr || count == 0U) {
        return res;
    }

    const double span_ms = eff_end_raw_ms - onset_raw_ms;
    const double win_start_ms = onset_raw_ms + ((span_ms < 60.0) ? 10.0 : 30.0);
    const double win_end_ms = std::min(eff_end_raw_ms, onset_raw_ms + 220.0);
    const double t_win_s = (win_end_ms - win_start_ms) * 0.001;
    if (t_win_s < kMinProbeWinSec) {
        return res;
    }

    const size_t start_idx =
        std::min(count, static_cast<size_t>(std::max(0.0, std::floor(win_start_ms * kSamplesPerMs))));
    const size_t end_idx =
        std::min(count, static_cast<size_t>(std::max(0.0, std::floor(win_end_ms * kSamplesPerMs))));
    if (end_idx <= start_idx + 16U) {
        return res;
    }
    const HannWindow hann_win = build_hann_window(end_idx - start_idx);

    std::array<double, DHADAK_MAX_STRINGS> active_freqs{};
    std::array<double, DHADAK_MAX_STRINGS> active_mags{};
    std::array<double, DHADAK_MAX_STRINGS> active_h2_mags{};
    std::array<uint32_t, DHADAK_MAX_STRINGS> active_strings{};
    std::array<double, DHADAK_MAX_STRINGS> mag_scratch{};
    size_t active_count = 0U;
    int32_t min_active_midi = DHADAK_MAX_MIDI_PITCH + 1;

    for (uint32_t s = 0U; s < profile.string_count; ++s) {
        const int32_t fret = frets[s];
        if (fret < 0) {
            continue;
        }
        const int32_t midi = profile.midi_tuning[s] + profile.capo_fret + fret;
        min_active_midi = std::min(min_active_midi, midi);
        const double f0 = dhadak::midi_to_freq_hz(midi);
        const double mag = goertzel_hann_mag(samples, start_idx, hann_win, f0);
        active_freqs[active_count] = f0;
        active_mags[active_count] = mag;
        active_h2_mags[active_count] = goertzel_hann_mag(samples, start_idx, hann_win, 2.0 * f0);
        active_strings[active_count] = s;
        mag_scratch[active_count] = mag;
        ++active_count;
    }
    if (active_count == 0U) {
        return res;
    }
    const double med_active_mag =
        dsp::median_inplace(std::span<double>(mag_scratch.data(), active_count));
    if (med_active_mag <= 1e-4) {
        return res;
    }
    const double fallback_floor = 0.15 * med_active_mag;

    detect_stray_open_strings(
        samples, start_idx, hann_win, t_win_s, profile, chord, frets, min_active_midi,
        active_freqs, active_count, med_active_mag, fallback_floor, res
    );
    detect_missing_strings(
        samples, start_idx, hann_win, t_win_s, profile, active_freqs, active_mags, active_h2_mags,
        active_strings, active_count, med_active_mag, fallback_floor, res
    );
    return res;
}

}  // namespace dhadak::strum
