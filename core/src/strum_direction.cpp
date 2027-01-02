#include "strum_direction.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dsp_fft.hpp"

namespace dhadak::strum {
namespace {

inline constexpr double kButterworthQ = 0.70710678118654752440;
inline constexpr size_t kMsSamples = static_cast<size_t>(DHADAK_NATIVE_SAMPLE_RATE_HZ / 1000U);
inline constexpr double kSamplesPerMs = dsp::kSampleRateHz * 0.001;
inline constexpr double kMaxSupportedMinF0Hz = 2400.0;

void apply_biquad(std::vector<double>& buf, double cutoff_hz, bool highpass) noexcept {
    const double omega = 2.0 * dsp::kPi * cutoff_hz / dsp::kSampleRateHz;
    const double cos_w = std::cos(omega);
    const double alpha = std::sin(omega) / (2.0 * kButterworthQ);
    const double a0 = 1.0 + alpha;
    const double b0 = (highpass ? ((1.0 + cos_w) * 0.5) : ((1.0 - cos_w) * 0.5)) / a0;
    const double b1 = (highpass ? -(1.0 + cos_w) : (1.0 - cos_w)) / a0;
    const double b2 = b0;
    const double a1 = (-2.0 * cos_w) / a0;
    const double a2 = (1.0 - alpha) / a0;

    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;
    for (double& s : buf) {
        const double x0 = s;
        const double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        s = y0;
    }
}

void apply_biquad_zero_phase(std::vector<double>& buf, double cutoff_hz, bool highpass) {
    // Forward-backward filtering eliminates narrow low-band (~73-132 Hz) group delay
    // so micro-arrival lag and attack brightness shift have zero filter phase bias.
    apply_biquad(buf, cutoff_hz, highpass);
    std::reverse(buf.begin(), buf.end());
    apply_biquad(buf, cutoff_hz, highpass);
    std::reverse(buf.begin(), buf.end());
}

std::vector<double> compute_1ms_rms(const std::vector<double>& buf) {
    const size_t n_ms = buf.size() / kMsSamples;
    std::vector<double> env(n_ms, 0.0);
    for (size_t m = 0U; m < n_ms; ++m) {
        double sum_sq = 0.0;
        const size_t base = m * kMsSamples;
        for (size_t i = 0U; i < kMsSamples; ++i) {
            const double v = buf[base + i];
            sum_sq += v * v;
        }
        env[m] = std::sqrt(sum_sq / static_cast<double>(kMsSamples));
    }
    return env;
}

double slice_median(const std::vector<double>& env, size_t lo, size_t hi) {
    if (hi <= lo || lo >= env.size()) {
        return 0.0;
    }
    const size_t clamped_hi = std::min(hi, env.size());
    std::vector<double> copy(env.begin() + static_cast<ptrdiff_t>(lo),
                             env.begin() + static_cast<ptrdiff_t>(clamped_hi));
    return dsp::median_inplace(copy);
}

double slice_mean_net(const std::vector<double>& env, size_t lo, size_t hi, double floor_val) noexcept {
    if (hi <= lo || lo >= env.size()) {
        return 0.0;
    }
    const size_t clamped_hi = std::min(hi, env.size());
    double sum = 0.0;
    for (size_t k = lo; k < clamped_hi; ++k) {
        sum += std::max(0.0, env[k] - floor_val);
    }
    return sum / static_cast<double>(clamped_hi - lo);
}

size_t ms_to_env_idx(double rel_ms, size_t env_len) noexcept {
    if (rel_ms <= 0.0) {
        return 0U;
    }
    return std::min(env_len, static_cast<size_t>(std::floor(rel_ms)));
}

}  // namespace

void reset_direction_prior(DirectionPriorState& prior) noexcept {
    prior.has_prev = false;
    prior.prev_sign = 0;
    prior.prev_beat_position = 0.0;
}

DirectionResult detect_stroke_direction(
    const float* samples,
    size_t count,
    const dhadak_instrument_profile_t& profile,
    double min_f0_hz,
    double max_f0_hz,
    double onset_raw_ms,
    double eff_end_raw_ms,
    bool slot_abstained,
    bool is_extra,
    double beat_position,
    DirectionPriorState& prior
) {
    auto abstain_unknown = [&](double conf = 0.0) noexcept -> DirectionResult {
        if (!is_extra) {
            reset_direction_prior(prior);
        }
        return {DHADAK_STROKE_DIRECTION_UNKNOWN, conf};
    };

    // Abstain on re-entrant tuning, abstained slots, or extreme MIDI >= 110 (min_f0 > 2400 Hz).
    if (profile.is_reentrant != 0 || slot_abstained || samples == nullptr || count == 0U ||
        min_f0_hz > kMaxSupportedMinF0Hz) {
        return abstain_unknown();
    }

    const double buf_dur_ms = static_cast<double>(count) * 1000.0 / dsp::kSampleRateHz;
    const double win_start_ms = std::max(0.0, onset_raw_ms - 45.0);
    const double win_end_ms = std::min({buf_dur_ms, eff_end_raw_ms, onset_raw_ms + 75.0});
    if (win_end_ms - win_start_ms < 20.0) {
        return abstain_unknown();
    }

    const size_t start_idx =
        std::min(count, static_cast<size_t>(std::floor(win_start_ms * kSamplesPerMs)));
    const size_t end_idx =
        std::min(count, static_cast<size_t>(std::floor(win_end_ms * kSamplesPerMs)));
    if (end_idx <= start_idx + 2U * kMsSamples) {
        return abstain_unknown();
    }

    const double safe_min_f0 = std::max(60.0, min_f0_hz);
    const double safe_max_f0 = std::max(safe_min_f0, max_f0_hz);
    const double low_lo = std::clamp(0.75 * safe_min_f0, 55.0, 2200.0);
    const double low_hi = std::clamp(1.35 * safe_min_f0, low_lo + 40.0, 3200.0);
    // Place high_lo above 3.0 * min_f0 so the bass string's H3 does not trigger the high band.
    const double high_lo = std::clamp(std::max(550.0, 3.2 * safe_min_f0), low_hi + 80.0, 6000.0);
    const double high_hi =
        std::clamp(std::min(4500.0, std::max(1800.0, 5.5 * safe_max_f0)), high_lo + 200.0, 10000.0);

    std::vector<double> low_buf(end_idx - start_idx, 0.0);
    std::vector<double> high_buf(end_idx - start_idx, 0.0);
    for (size_t i = 0U; i < low_buf.size(); ++i) {
        const double s = static_cast<double>(samples[start_idx + i]);
        low_buf[i] = s;
        high_buf[i] = s;
    }
    apply_biquad_zero_phase(low_buf, low_lo, true);
    apply_biquad_zero_phase(low_buf, low_hi, false);
    apply_biquad_zero_phase(high_buf, high_lo, true);
    apply_biquad_zero_phase(high_buf, high_hi, false);

    const std::vector<double> env_low = compute_1ms_rms(low_buf);
    const std::vector<double> env_high = compute_1ms_rms(high_buf);
    const size_t n_ms = env_low.size();
    if (n_ms < 10U) {
        return abstain_unknown();
    }

    const double floor_low =
        (onset_raw_ms < 10.0)
            ? 0.0
            : slice_median(env_low, 0U, ms_to_env_idx(onset_raw_ms - 5.0 - win_start_ms, n_ms));
    const double floor_high =
        (onset_raw_ms < 10.0)
            ? 0.0
            : slice_median(env_high, 0U, ms_to_env_idx(onset_raw_ms - 5.0 - win_start_ms, n_ms));

    const size_t pk_lo = ms_to_env_idx(std::max(win_start_ms, onset_raw_ms - 8.0) - win_start_ms, n_ms);
    const size_t pk_hi = ms_to_env_idx(std::min(win_end_ms, onset_raw_ms + 60.0) - win_start_ms, n_ms);
    double peak_low = 0.0;
    double peak_high = 0.0;
    for (size_t k = pk_lo; k < pk_hi; ++k) {
        peak_low = std::max(peak_low, env_low[k]);
        peak_high = std::max(peak_high, env_high[k]);
    }
    const double rise_low = peak_low - floor_low;
    const double rise_high = peak_high - floor_high;
    if (rise_low < std::max(1e-4, 0.08 * peak_low) ||
        rise_high < std::max(1e-4, 0.08 * peak_high)) {
        return abstain_unknown();
    }

    const double thr_low = floor_low + 0.25 * rise_low;
    const double thr_high = floor_high + 0.25 * rise_high;
    size_t k_low = pk_hi;
    size_t k_high = pk_hi;
    for (size_t k = pk_lo; k < pk_hi; ++k) {
        if (k_low == pk_hi && env_low[k] >= thr_low) {
            k_low = k;
        }
        if (k_high == pk_hi && env_high[k] >= thr_high) {
            k_high = k;
        }
    }
    if (k_low == pk_hi || k_high == pk_hi) {
        return abstain_unknown();
    }

    // Cue 1: micro-arrival lag (+ = bass arrived before treble -> Down).
    const double lag_ms = static_cast<double>(k_high) - static_cast<double>(k_low);
    const double s_lag = std::clamp(lag_ms / 20.0, -1.0, 1.0);

    // Cue 2: baseline-subtracted attack brightness shift (+ = brightens late -> Down).
    const double t0_rel_ms = static_cast<double>(std::min(k_low, k_high));
    const double t0_abs_ms = win_start_ms + t0_rel_ms;
    double delta_bright = 0.0;
    double s_tilt = 0.0;
    if (win_end_ms >= t0_abs_ms + 25.0) {
        const size_t e_lo = ms_to_env_idx(t0_rel_ms, n_ms);
        const size_t e_hi = ms_to_env_idx(t0_rel_ms + 15.0, n_ms);
        const size_t l_lo = ms_to_env_idx(t0_rel_ms + 20.0, n_ms);
        const size_t l_hi = ms_to_env_idx(std::min(win_end_ms - win_start_ms, t0_rel_ms + 55.0), n_ms);
        const double low_e = slice_mean_net(env_low, e_lo, e_hi, floor_low);
        const double high_e = slice_mean_net(env_high, e_lo, e_hi, floor_high);
        const double low_l = slice_mean_net(env_low, l_lo, l_hi, floor_low);
        const double high_l = slice_mean_net(env_high, l_lo, l_hi, floor_high);
        const double tot_e = low_e + high_e;
        const double tot_l = low_l + high_l;
        if (tot_e > 1e-6 && tot_l > 1e-6) {
            delta_bright = (high_l / tot_l) - (high_e / tot_e);
            s_tilt = std::clamp(delta_bright / 0.25, -1.0, 1.0);
        }
    }

    // Cue 3: alternating wrist-motion prior strictly from previous detected D/U stroke.
    double s_prior = 0.0;
    if (!is_extra && prior.has_prev) {
        const double delta_beats = beat_position - prior.prev_beat_position;
        if (delta_beats <= 0.0 || delta_beats > 1.15) {
            reset_direction_prior(prior);
        } else if (delta_beats >= 0.40 && delta_beats <= 0.65) {
            s_prior = static_cast<double>(-prior.prev_sign);
        } else if (delta_beats >= 0.85 && delta_beats <= 1.15) {
            s_prior = static_cast<double>(prior.prev_sign);
        }
    }

    const double score = 0.55 * s_lag + 0.35 * s_tilt + 0.10 * s_prior;
    const bool cues_conflict =
        std::fabs(s_lag) >= 0.25 && std::fabs(s_tilt) >= 0.25 && (s_lag * s_tilt < 0.0);
    const bool cues_ambiguous = std::fabs(lag_ms) < 3.0 && std::fabs(delta_bright) < 0.06;

    if (cues_conflict || cues_ambiguous || std::fabs(score) < 0.35) {
        return abstain_unknown(std::clamp(0.5 * std::fabs(score), 0.0, 0.49));
    }

    const bool is_down = (score > 0.0);
    if (!is_extra) {
        prior.has_prev = true;
        prior.prev_sign = is_down ? 1 : -1;
        prior.prev_beat_position = beat_position;
    }
    return {
        is_down ? DHADAK_STROKE_DOWN : DHADAK_STROKE_UP,
        std::clamp(0.5 + 0.5 * std::fabs(score), 0.5, 1.0),
    };
}

}  // namespace dhadak::strum
