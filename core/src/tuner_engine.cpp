#include "tuner_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "instrument_profile.hpp"

namespace dhadak {
namespace {

static_assert(
    sizeof(dhadak_tune_result_t) == 72U,
    "dhadak_tune_result_t layout must remain 72 bytes exact"
);

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kWindowMaxLen = 4096U;
constexpr size_t kRmsBlockSize = 512U;
constexpr size_t kMinLag = 40U;       // 1200.0 Hz at 48 kHz.
constexpr size_t kMaxLag = 801U;      // Accumulate through 801 so tau=800 has tau+1 in bounds.
constexpr size_t kSearchMaxLag = kMaxLag - 1U;  // 800 -> 60.0 Hz at 48 kHz.
constexpr size_t kHarmonicCount = 5U;
constexpr double kMinFreqHz = 60.0;
constexpr double kMaxFreqHz = 1200.0;

static_assert(
    DHADAK_TUNER_MIN_SAMPLES > kMaxLag,
    "DHADAK_TUNER_MIN_SAMPLES must exceed kMaxLag so CMNDF integration length stays positive"
);
static_assert(
    kMinLag * 1200U == DHADAK_NATIVE_SAMPLE_RATE_HZ &&
        kSearchMaxLag * 60U == DHADAK_NATIVE_SAMPLE_RATE_HZ,
    "CMNDF lag bounds assume the native 48 kHz sample rate"
);
constexpr double kSilenceRmsThreshold = 1e-3;  // -60 dBFS.
constexpr double kYinAbsThreshold = 0.15;
constexpr double kYinFallbackThreshold = 0.30;
constexpr double kMinHarmonicTotal = 0.35;
constexpr double kMinConfidence = 0.55;
constexpr double kSubharmonicNonSharedRatio = 0.03;

struct WindowData {
    bool is_silent = false;
    std::vector<double> centered;
    std::vector<double> windowed;
    double hann_sum = 0.0;
    double hann_sq_sum = 0.0;
    double weighted_energy = 0.0;
};

struct PitchEstimate {
    dhadak_tuner_abstain_reason_t abstain_reason = DHADAK_TUNER_ABSTAIN_NONE;
    double freq_hz = 0.0;
    double confidence = 0.0;
    double fundamental_salience = 0.0;
    double harmonic_salience = 0.0;
};

struct PitchCandidate {
    size_t best_lag = 0U;
    double best_tau = 0.0;
    double best_cmndf = 1.0;
    double freq_hz = 0.0;
    double fundamental_salience = 0.0;
    double harmonic_salience = 0.0;
};

struct HannWindowTable {
    std::array<double, kWindowMaxLen> weights{};
    double sum = 0.0;
    double sq_sum = 0.0;
};

const HannWindowTable& get_full_hann_window() noexcept {
    static const HannWindowTable table = []() noexcept {
        HannWindowTable t{};
        const double inv_len = 1.0 / static_cast<double>(kWindowMaxLen);
        for (size_t i = 0U; i < kWindowMaxLen; ++i) {
            const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) * inv_len));
            t.weights[i] = w;
            t.sum += w;
            t.sq_sum += w * w;
        }
        return t;
    }();
    return table;
}

// Single pass validates finiteness over the full buffer (including outside the peak window) while
// locating the highest-energy RMS block.
bool find_peak_block_offset(const float* samples, size_t count, size_t& out_offset) noexcept {
    size_t best_offset = 0U;
    double best_mean_sq = -1.0;
    for (size_t offset = 0U; offset < count;) {
        const size_t block_len = std::min(count - offset, kRmsBlockSize);
        double sq_sum = 0.0;
        for (size_t i = 0U; i < block_len; ++i) {
            const float raw = samples[offset + i];
            if (!std::isfinite(raw)) {
                return false;
            }
            const double x = static_cast<double>(raw);
            sq_sum += x * x;
        }
        const double mean_sq = sq_sum / static_cast<double>(block_len);
        if (mean_sq > best_mean_sq) {
            best_mean_sq = mean_sq;
            best_offset = offset;
        }
        offset += block_len;
    }
    out_offset = best_offset;
    return true;
}

void apply_hann_window(WindowData& data) {
    const size_t win_len = data.centered.size();
    data.windowed.resize(win_len);
    if (win_len == kWindowMaxLen) {
        const HannWindowTable& hann = get_full_hann_window();
        for (size_t i = 0U; i < win_len; ++i) {
            const double y = data.centered[i] * hann.weights[i];
            data.windowed[i] = y;
            data.weighted_energy += y * y;
        }
        data.hann_sum = hann.sum;
        data.hann_sq_sum = hann.sq_sum;
        return;
    }

    const double inv_len = 1.0 / static_cast<double>(win_len);
    for (size_t i = 0U; i < win_len; ++i) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) * inv_len));
        const double y = data.centered[i] * w;
        data.windowed[i] = y;
        data.hann_sum += w;
        data.hann_sq_sum += w * w;
        data.weighted_energy += y * y;
    }
}

WindowData select_peak_window(const float* samples, size_t count, size_t best_offset) {
    WindowData data{};
    const size_t win_len = std::min(count, kWindowMaxLen);
    const size_t win_start = std::min(best_offset, count - win_len);
    double mean = 0.0;
    for (size_t i = 0U; i < win_len; ++i) {
        mean += static_cast<double>(samples[win_start + i]);
    }
    mean /= static_cast<double>(win_len);

    data.centered.resize(win_len);
    double centered_sq_sum = 0.0;
    for (size_t i = 0U; i < win_len; ++i) {
        const double v = static_cast<double>(samples[win_start + i]) - mean;
        data.centered[i] = v;
        centered_sq_sum += v * v;
    }
    const double win_rms = std::sqrt(centered_sq_sum / static_cast<double>(win_len));
    if (win_rms < kSilenceRmsThreshold) {
        data.is_silent = true;
        return data;
    }

    apply_hann_window(data);
    return data;
}

std::vector<double> compute_cmndf(const std::vector<double>& centered) {
    const size_t integration_len = centered.size() - kMaxLag;
    std::vector<double> cmndf(kMaxLag + 1U, 1.0);
    double running_sum = 0.0;

    // Accumulate from tau=1..kMaxLag so high/capoed pitches (tau=40..80) normalize properly.
    for (size_t tau = 1U; tau <= kMaxLag; ++tau) {
        double diff_sum = 0.0;
        for (size_t j = 0U; j < integration_len; ++j) {
            const double diff = centered[j] - centered[j + tau];
            diff_sum += diff * diff;
        }
        running_sum += diff_sum;
        cmndf[tau] = (running_sum > 0.0) ? (diff_sum * static_cast<double>(tau) / running_sum) : 1.0;
    }
    return cmndf;
}

bool find_best_cmndf_candidate(const std::vector<double>& cmndf, size_t& out_lag) noexcept {
    // Scan the entire contiguous dip below kYinAbsThreshold rather than stopping on the first
    // non-decreasing noise ripple, which otherwise locks onto the falling left shoulder and
    // biases wide low-frequency dips sharp.
    for (size_t tau = kMinLag; tau <= kSearchMaxLag; ++tau) {
        if (cmndf[tau] < kYinAbsThreshold) {
            size_t best_lag = tau;
            double best_val = cmndf[tau];
            while (++tau <= kSearchMaxLag && cmndf[tau] < kYinAbsThreshold) {
                if (cmndf[tau] < best_val) {
                    best_val = cmndf[tau];
                    best_lag = tau;
                }
            }
            out_lag = best_lag;
            return true;
        }
    }
    size_t min_lag = kMinLag;
    double min_val = cmndf[kMinLag];
    for (size_t tau = kMinLag + 1U; tau <= kSearchMaxLag; ++tau) {
        if (cmndf[tau] < min_val) {
            min_val = cmndf[tau];
            min_lag = tau;
        }
    }
    if (min_val < kYinFallbackThreshold) {
        out_lag = min_lag;
        return true;
    }
    return false;
}

double parabolic_interpolate(const std::vector<double>& cmndf, size_t lag) noexcept {
    const double alpha = cmndf[lag - 1U];
    const double beta = cmndf[lag];
    const double gamma = cmndf[lag + 1U];
    const double denom = 2.0 * (alpha - 2.0 * beta + gamma);
    if (std::fabs(denom) <= 1e-12) {
        return static_cast<double>(lag);
    }
    const double shift = std::clamp((alpha - gamma) / denom, -0.5, 0.5);
    return static_cast<double>(lag) + shift;
}

double compute_goertzel_fraction(const WindowData& win, double freq_hz, double sample_rate_hz) noexcept {
    if (win.weighted_energy <= 1e-18 || freq_hz <= 0.0 || freq_hz >= DHADAK_MAX_ANALYSIS_FREQ_HZ) {
        return 0.0;
    }
    const double omega = 2.0 * kPi * freq_hz / sample_rate_hz;
    const double coeff = 2.0 * std::cos(omega);
    double s_prev = 0.0;
    double s_prev2 = 0.0;
    for (double sample : win.windowed) {
        const double s = sample + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    const double mag_sq = std::max(0.0, s_prev * s_prev + s_prev2 * s_prev2 - coeff * s_prev * s_prev2);
    const double norm_denom = win.hann_sum * win.hann_sum * win.weighted_energy;
    if (norm_denom <= 0.0) {
        return 0.0;
    }
    return std::clamp(2.0 * mag_sq * win.hann_sq_sum / norm_denom, 0.0, 1.0);
}

std::array<double, kHarmonicCount> evaluate_harmonics(
    const WindowData& win,
    double f0_hz,
    double sample_rate_hz
) noexcept {
    std::array<double, kHarmonicCount> powers{};
    for (size_t k = 0U; k < kHarmonicCount; ++k) {
        powers[k] = compute_goertzel_fraction(win, f0_hz * static_cast<double>(k + 1U), sample_rate_hz);
    }
    return powers;
}

void assign_salience(
    PitchCandidate& cand,
    const std::array<double, kHarmonicCount>& powers
) noexcept {
    cand.fundamental_salience = powers[0];
    double harmonic_sum = 0.0;
    for (size_t k = 1U; k < kHarmonicCount; ++k) {
        harmonic_sum += powers[k];
    }
    cand.harmonic_salience = std::clamp(harmonic_sum, 0.0, 1.0);
}

void verify_subharmonics(
    const WindowData& win,
    const std::vector<double>& cmndf,
    double sample_rate_hz,
    PitchCandidate& cand
) noexcept {
    // Iteratively descend divisors {2, 3, 4} to rescue missing-fundamental 2*f0, 3*f0, and 4*f0 picks.
    while (cand.freq_hz * 0.5 >= kMinFreqHz) {
        bool accepted = false;
        for (int m : {2, 3, 4}) {
            const double approx_sub_freq = cand.freq_hz / static_cast<double>(m);
            if (approx_sub_freq < kMinFreqHz) {
                continue;
            }
            const auto center = static_cast<size_t>(std::llround(sample_rate_hz / approx_sub_freq));
            const size_t lo = (center > kMinLag + 3U) ? (center - 3U) : kMinLag;
            const size_t hi = std::min(kSearchMaxLag, center + 3U);

            size_t sub_lag = lo;
            double sub_cmndf = cmndf[lo];
            for (size_t lag = lo + 1U; lag <= hi; ++lag) {
                if (cmndf[lag] < sub_cmndf) {
                    sub_cmndf = cmndf[lag];
                    sub_lag = lag;
                }
            }
            const double cmndf_limit = std::min(kYinFallbackThreshold, cand.best_cmndf * 1.25 + 0.05);
            if (sub_cmndf > cmndf_limit) {
                continue;
            }

            const double refined_tau = parabolic_interpolate(cmndf, sub_lag);
            const double refined_freq = sample_rate_hz / refined_tau;
            if (refined_freq < kMinFreqHz || refined_freq > kMaxFreqHz) {
                continue;
            }

            const auto sub_powers = evaluate_harmonics(win, refined_freq, sample_rate_hz);
            double sub_total = 0.0;
            double sub_non_shared = 0.0;
            for (size_t k = 1U; k <= kHarmonicCount; ++k) {
                const double pk = sub_powers[k - 1U];
                sub_total += pk;
                // Only harmonics not divisible by m distinguish true f/m from an alias of f.
                if (k % static_cast<size_t>(m) != 0U) {
                    sub_non_shared += pk;
                }
            }
            if (sub_total <= 1e-9 || (sub_non_shared / sub_total) < kSubharmonicNonSharedRatio) {
                continue;
            }

            // Recompute candidate state immediately so subsequent iterations and confidence stay consistent.
            cand.best_lag = sub_lag;
            cand.best_tau = refined_tau;
            cand.best_cmndf = sub_cmndf;
            cand.freq_hz = refined_freq;
            assign_salience(cand, sub_powers);
            accepted = true;
            break;
        }
        if (!accepted) {
            break;
        }
    }
}

PitchEstimate estimate_pitch_internal(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    size_t best_offset
) {
    PitchEstimate est{};
    const WindowData win = select_peak_window(samples, count, best_offset);
    if (win.is_silent) {
        est.abstain_reason = DHADAK_TUNER_ABSTAIN_SILENT;
        return est;
    }

    const std::vector<double> cmndf = compute_cmndf(win.centered);
    size_t best_lag = 0U;
    if (!find_best_cmndf_candidate(cmndf, best_lag)) {
        est.abstain_reason = DHADAK_TUNER_ABSTAIN_LOW_CONFIDENCE;
        return est;
    }

    const double sr = static_cast<double>(sample_rate_hz);
    PitchCandidate cand{};
    cand.best_lag = best_lag;
    cand.best_tau = parabolic_interpolate(cmndf, best_lag);
    cand.best_cmndf = cmndf[best_lag];
    cand.freq_hz = sr / cand.best_tau;
    assign_salience(cand, evaluate_harmonics(win, cand.freq_hz, sr));

    verify_subharmonics(win, cmndf, sr, cand);

    const double periodicity = std::clamp(1.0 - cand.best_cmndf, 0.0, 1.0);
    const double total_harmonic = std::clamp(cand.fundamental_salience + cand.harmonic_salience, 0.0, 1.0);
    const double confidence = std::clamp(0.6 * periodicity + 0.4 * total_harmonic, 0.0, 1.0);
    if (total_harmonic < kMinHarmonicTotal || confidence < kMinConfidence ||
        cand.freq_hz < kMinFreqHz || cand.freq_hz > kMaxFreqHz) {
        est.abstain_reason = DHADAK_TUNER_ABSTAIN_LOW_CONFIDENCE;
        return est;
    }

    est.abstain_reason = DHADAK_TUNER_ABSTAIN_NONE;
    est.freq_hz = cand.freq_hz;
    est.confidence = confidence;
    est.fundamental_salience = cand.fundamental_salience;
    est.harmonic_salience = cand.harmonic_salience;
    return est;
}

void write_abstain_result(dhadak_tune_result_t* out_result, dhadak_tuner_abstain_reason_t reason) noexcept {
    *out_result = dhadak_tune_result_t{};
    out_result->status = static_cast<int32_t>(DHADAK_TUNER_STATUS_ABSTAIN);
    out_result->abstain_reason = static_cast<int32_t>(reason);
    out_result->matched_string_index = -1;
}

}  // namespace

dhadak_status_t tuner_detect_pitch(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    double* out_freq_hz,
    double* out_confidence
) {
    if (out_freq_hz != nullptr) {
        *out_freq_hz = 0.0;
    }
    if (out_confidence != nullptr) {
        *out_confidence = 0.0;
    }
    if (samples == nullptr || out_freq_hz == nullptr || out_confidence == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (sample_rate_hz != DHADAK_NATIVE_SAMPLE_RATE_HZ) {
        return DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE;
    }
    size_t best_offset = 0U;
    if (count < DHADAK_TUNER_MIN_SAMPLES || !find_peak_block_offset(samples, count, best_offset)) {
        return DHADAK_STATUS_INVALID_ARG;
    }

    const PitchEstimate est = estimate_pitch_internal(samples, count, sample_rate_hz, best_offset);
    if (est.abstain_reason != DHADAK_TUNER_ABSTAIN_NONE) {
        *out_freq_hz = 0.0;
        *out_confidence = 0.0;
        return DHADAK_STATUS_OK;
    }
    *out_freq_hz = est.freq_hz;
    *out_confidence = est.confidence;
    return DHADAK_STATUS_OK;
}

dhadak_status_t tuner_evaluate(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_tune_result_t* out_result
) {
    if (out_result != nullptr) {
        *out_result = dhadak_tune_result_t{};
    }
    if (samples == nullptr || profile == nullptr || out_result == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (sample_rate_hz != DHADAK_NATIVE_SAMPLE_RATE_HZ) {
        return DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE;
    }
    const dhadak_status_t profile_status = validate_instrument_profile(profile);
    if (profile_status != DHADAK_STATUS_OK) {
        return profile_status;
    }
    if (target_string_index < -1 ||
        target_string_index >= static_cast<int32_t>(profile->string_count)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    size_t best_offset = 0U;
    if (count < DHADAK_TUNER_MIN_SAMPLES || !find_peak_block_offset(samples, count, best_offset)) {
        return DHADAK_STATUS_INVALID_ARG;
    }

    const PitchEstimate est = estimate_pitch_internal(samples, count, sample_rate_hz, best_offset);
    if (est.abstain_reason != DHADAK_TUNER_ABSTAIN_NONE) {
        write_abstain_result(out_result, est.abstain_reason);
        return DHADAK_STATUS_OK;
    }

    const uint32_t start_idx =
        (target_string_index >= 0) ? static_cast<uint32_t>(target_string_index) : 0U;
    const uint32_t end_idx =
        (target_string_index >= 0) ? (start_idx + 1U) : profile->string_count;

    int32_t chosen_idx = static_cast<int32_t>(start_idx);
    int32_t chosen_midi = 0;
    double chosen_freq = 0.0;
    double chosen_cents = 0.0;
    double best_abs_cents = 0.0;

    // Strict `<` breaks unison ties in favor of the lowest string_index.
    for (uint32_t i = start_idx; i < end_idx; ++i) {
        const int32_t midi = profile->midi_tuning[i] + profile->capo_fret;
        const double target_freq = midi_to_freq_hz(midi);
        const double cents = 1200.0 * std::log2(est.freq_hz / target_freq);
        const double abs_cents = std::fabs(cents);
        if (i == start_idx || abs_cents < best_abs_cents) {
            best_abs_cents = abs_cents;
            chosen_idx = static_cast<int32_t>(i);
            chosen_midi = midi;
            chosen_freq = target_freq;
            chosen_cents = cents;
        }
    }

    int32_t is_detuned = 0;
    const dhadak_tuner_status_t status = classify_cents(chosen_cents, is_detuned);
    out_result->status = static_cast<int32_t>(status);
    out_result->abstain_reason = static_cast<int32_t>(DHADAK_TUNER_ABSTAIN_NONE);
    out_result->has_pitch = 1;
    out_result->matched_string_index = chosen_idx;
    out_result->target_midi = chosen_midi;
    out_result->is_detuned = is_detuned;
    out_result->target_freq_hz = chosen_freq;
    out_result->detected_freq_hz = est.freq_hz;
    out_result->cents_offset = chosen_cents;
    out_result->confidence = est.confidence;
    out_result->fundamental_salience = est.fundamental_salience;
    out_result->harmonic_salience = est.harmonic_salience;
    return DHADAK_STATUS_OK;
}

const char* tuner_status_message(int32_t status) noexcept {
    switch (status) {
        case static_cast<int32_t>(DHADAK_TUNER_STATUS_IN_TUNE):
            return "in tune";
        case static_cast<int32_t>(DHADAK_TUNER_STATUS_FLAT):
            return "flat";
        case static_cast<int32_t>(DHADAK_TUNER_STATUS_SHARP):
            return "sharp";
        case static_cast<int32_t>(DHADAK_TUNER_STATUS_DETUNED):
            return "detuned";
        case static_cast<int32_t>(DHADAK_TUNER_STATUS_ABSTAIN):
            return "abstain";
        default:
            return "unknown tuner status";
    }
}

}  // namespace dhadak
