#include "loopback_estimator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace dhadak {
namespace {

constexpr double kMinEnergy = 1e-12;
constexpr size_t kExactWorkLimit = 4'000'000U;
constexpr size_t kDownsampleFactor = 8U;
constexpr size_t kRefineRadius = 64U;
// Minimum peak separation prevents a single broad lobe from consuming all top-peak slots.
constexpr size_t kMinPeakSeparationBins = 8U;
constexpr size_t kTopPeakCount = 5U;

bool validate_signal(const float* samples, size_t count) noexcept {
    double energy = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(samples[i]);
        if (!std::isfinite(v)) {
            return false;
        }
        energy += v * v;
    }
    return std::isfinite(energy) && energy >= kMinEnergy;
}

template <typename RefFn, typename MicFn>
bool compute_ncc(
    RefFn&& ref_at,
    size_t ref_count,
    MicFn&& mic_at,
    size_t mic_count,
    size_t lag,
    size_t min_overlap,
    size_t stride,
    double& out_score
) noexcept {
    if (lag >= mic_count) {
        return false;
    }
    const size_t overlap = std::min(ref_count, mic_count - lag);
    if (overlap < min_overlap) {
        return false;
    }
    double dot = 0.0;
    double ref_e = 0.0;
    double mic_e = 0.0;
    for (size_t i = 0; i < overlap; i += stride) {
        const double r = ref_at(i);
        const double m = mic_at(i + lag);
        dot += r * m;
        ref_e += r * r;
        mic_e += m * m;
    }
    if (ref_e < kMinEnergy || mic_e < kMinEnergy) {
        return false;
    }
    const double score = dot / std::sqrt(ref_e * mic_e);
    if (!std::isfinite(score)) {
        return false;
    }
    out_score = score;
    return true;
}

std::vector<double> build_centered_envelope(const float* samples, size_t count, double& out_energy) {
    const size_t bins = std::max<size_t>(1U, (count + kDownsampleFactor - 1U) / kDownsampleFactor);
    std::vector<double> env(bins, 0.0);
    double sum = 0.0;
    for (size_t b = 0; b < bins; ++b) {
        const size_t start = b * kDownsampleFactor;
        const size_t end = std::min(count, start + kDownsampleFactor);
        double acc = 0.0;
        for (size_t i = start; i < end; ++i) {
            acc += std::fabs(static_cast<double>(samples[i]));
        }
        env[b] = acc / static_cast<double>(end - start);
        sum += env[b];
    }
    const double mean = sum / static_cast<double>(bins);
    double energy = 0.0;
    for (double& v : env) {
        v -= mean;
        energy += v * v;
    }
    out_energy = energy;
    return env;
}

struct LagScore {
    size_t lag{0U};
    double score{-2.0};
};

void record_top_lag(
    std::array<LagScore, kTopPeakCount>& top,
    size_t& used,
    size_t lag,
    double score
) noexcept {
    for (size_t i = 0; i < used; ++i) {
        const size_t dist = (top[i].lag > lag) ? (top[i].lag - lag) : (lag - top[i].lag);
        if (dist < kMinPeakSeparationBins) {
            if (score > top[i].score) {
                top[i] = {lag, score};
            }
            return;
        }
    }
    if (used < kTopPeakCount) {
        top[used++] = {lag, score};
        return;
    }
    size_t worst_idx = 0U;
    for (size_t i = 1; i < kTopPeakCount; ++i) {
        if (top[i].score < top[worst_idx].score) {
            worst_idx = i;
        }
    }
    if (score > top[worst_idx].score) {
        top[worst_idx] = {lag, score};
    }
}

void search_best_lag(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    size_t lo,
    size_t hi,
    size_t min_overlap,
    bool& found,
    size_t& best_lag,
    double& best_score
) noexcept {
    auto ref_at = [ref_samples](size_t i) noexcept { return static_cast<double>(ref_samples[i]); };
    auto mic_at = [mic_samples](size_t i) noexcept { return static_cast<double>(mic_samples[i]); };
    for (size_t lag = lo; lag <= hi; ++lag) {
        double score = 0.0;
        if (compute_ncc(ref_at, ref_count, mic_at, mic_count, lag, min_overlap, 1U, score) &&
            (!found || score > best_score)) {
            found = true;
            best_score = score;
            best_lag = lag;
        }
    }
}

size_t find_coarse_candidates(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    size_t effective_max_lag,
    size_t min_overlap,
    std::array<LagScore, kTopPeakCount>& top
) {
    double ref_env_e = 0.0;
    double mic_env_e = 0.0;
    const std::vector<double> ref_env = build_centered_envelope(ref_samples, ref_count, ref_env_e);
    const std::vector<double> mic_env = build_centered_envelope(mic_samples, mic_count, mic_env_e);
    size_t top_count = 0U;

    if (ref_env_e >= kMinEnergy && mic_env_e >= kMinEnergy) {
        auto ref_e_at = [&ref_env](size_t i) noexcept { return ref_env[i]; };
        auto mic_e_at = [&mic_env](size_t i) noexcept { return mic_env[i]; };
        const size_t min_ov_env =
            std::max<size_t>(1U, std::min(ref_env.size(), mic_env.size()) / 2U);
        const size_t max_lag_env =
            std::min(effective_max_lag / kDownsampleFactor, mic_env.size() - min_ov_env);
        for (size_t lag_e = 0; lag_e <= max_lag_env; ++lag_e) {
            double score = 0.0;
            if (compute_ncc(
                    ref_e_at, ref_env.size(), mic_e_at, mic_env.size(), lag_e, min_ov_env, 1U, score
                )) {
                record_top_lag(top, top_count, lag_e, score);
            }
        }
    } else {
        // Constant-amplitude steady tone fallback: strided signed waveform NCC.
        auto ref_at = [ref_samples](size_t i) noexcept {
            return static_cast<double>(ref_samples[i]);
        };
        auto mic_at = [mic_samples](size_t i) noexcept {
            return static_cast<double>(mic_samples[i]);
        };
        const size_t max_lag_bin = effective_max_lag / kDownsampleFactor;
        for (size_t lag_b = 0; lag_b <= max_lag_bin; ++lag_b) {
            const size_t lag = lag_b * kDownsampleFactor;
            double score = 0.0;
            if (compute_ncc(
                    ref_at, ref_count, mic_at, mic_count, lag, min_overlap, kDownsampleFactor, score
                )) {
                record_top_lag(top, top_count, lag_b, score);
            }
        }
    }
    return top_count;
}

bool refine_around_candidates(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    size_t effective_max_lag,
    size_t min_overlap,
    const std::array<LagScore, kTopPeakCount>& coarse,
    size_t coarse_count,
    size_t& out_best_lag,
    double& out_best_score
) noexcept {
    bool found = false;
    double best_score = -2.0;
    size_t best_lag = 0U;
    for (size_t c = 0; c < coarse_count; ++c) {
        const size_t center = coarse[c].lag * kDownsampleFactor;
        const size_t lo = (center > kRefineRadius) ? (center - kRefineRadius) : 0U;
        const size_t hi = std::min(effective_max_lag, center + kRefineRadius);
        search_best_lag(
            ref_samples, ref_count, mic_samples, mic_count, lo, hi, min_overlap, found, best_lag,
            best_score
        );
    }
    if (found) {
        out_best_lag = best_lag;
        out_best_score = best_score;
    }
    return found;
}

}  // namespace

dhadak_status_t estimate_loopback_offset_ms(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    uint32_t sample_rate_hz,
    double max_delay_ms,
    double* out_offset_ms
) {
    if (out_offset_ms != nullptr) {
        *out_offset_ms = 0.0;
    }
    if (ref_samples == nullptr || mic_samples == nullptr || out_offset_ms == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (sample_rate_hz != DHADAK_NATIVE_SAMPLE_RATE_HZ) {
        return DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE;
    }
    if (ref_count == 0U || mic_count < 2U || !std::isfinite(max_delay_ms) || max_delay_ms <= 0.0) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (!validate_signal(ref_samples, ref_count) || !validate_signal(mic_samples, mic_count)) {
        return DHADAK_STATUS_INVALID_ARG;
    }

    const double max_lag_d = max_delay_ms * (static_cast<double>(sample_rate_hz) / 1000.0);
    const double max_allowed_d = static_cast<double>(mic_count - 1U);
    const double clamped_lag_d = std::clamp(max_lag_d, 0.0, max_allowed_d);
    const size_t max_lag = static_cast<size_t>(std::llround(clamped_lag_d));
    // Require >= 50% overlap so short tail alignments cannot spuriously score NCC = +1.0.
    const size_t min_overlap = std::max<size_t>(1U, std::min(ref_count, mic_count) / 2U);
    const size_t effective_max_lag = std::min(max_lag, mic_count - min_overlap);

    size_t best_lag = 0U;
    double best_score = -2.0;
    bool found = false;

    if (ref_count <= kExactWorkLimit / (effective_max_lag + 1U)) {
        search_best_lag(
            ref_samples, ref_count, mic_samples, mic_count, 0U, effective_max_lag, min_overlap,
            found, best_lag, best_score
        );
    } else {
        std::array<LagScore, kTopPeakCount> top{};
        const size_t top_count = find_coarse_candidates(
            ref_samples, ref_count, mic_samples, mic_count, effective_max_lag, min_overlap, top
        );
        found = refine_around_candidates(
            ref_samples, ref_count, mic_samples, mic_count, effective_max_lag, min_overlap, top,
            top_count, best_lag, best_score
        );
    }

    if (!found || !std::isfinite(best_score) || best_score <= 0.0) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_offset_ms = (static_cast<double>(best_lag) * 1000.0) / static_cast<double>(sample_rate_hz);
    return DHADAK_STATUS_OK;
}

}  // namespace dhadak
