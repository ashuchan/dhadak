#include "dsp_click_cancel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "dsp_fft.hpp"

namespace dhadak::dsp {

namespace {

constexpr size_t kMaxTaps = DHADAK_DSP_CLICK_FILTER_TAPS;
constexpr size_t kPreMarginSamples = 8U;
constexpr double kMaxLoopbackDelayMs = 300.0;
constexpr double kEnergyFloor = 1e-12;
constexpr double kHpRatioThreshold = 0.01;
constexpr double kRidgeFactor = 0.005;
constexpr double kMinR2 = 0.25;
constexpr double kMinCvR2 = 0.30;
constexpr double kMinPivot = 1e-12;
constexpr double kMaxClickActiveFraction = 0.35;
constexpr size_t kSparsityMinRefCount = 2048U;
constexpr double kSparsityAmpFloorFrac = 0.01;
constexpr double kMinOverlapEnergyFrac = 0.25;
constexpr size_t kCoarseLagStep = 4U;
constexpr size_t kNarrowSupportMaxSamples = 256U;
constexpr size_t kFineRefineRadius = 8U;
constexpr size_t kMinPeakSeparation = 128U;
constexpr size_t kTopLagPeaks = 3U;

bool intervals_overlap(
    const float* a,
    size_t a_count,
    const float* b,
    size_t b_count,
    bool& out_overflow
) noexcept {
    if (a == nullptr || b == nullptr || a_count == 0U || b_count == 0U) {
        return false;
    }
    constexpr size_t kMaxFloats = std::numeric_limits<size_t>::max() / sizeof(float);
    if (a_count > kMaxFloats || b_count > kMaxFloats) {
        out_overflow = true;
        return true;
    }
    const size_t a_bytes = a_count * sizeof(float);
    const size_t b_bytes = b_count * sizeof(float);
    const auto a_start = reinterpret_cast<std::uintptr_t>(a);
    const auto b_start = reinterpret_cast<std::uintptr_t>(b);
    constexpr auto kMaxPtr = std::numeric_limits<std::uintptr_t>::max();
    if (a_start > kMaxPtr - a_bytes || b_start > kMaxPtr - b_bytes) {
        out_overflow = true;
        return true;
    }
    return a_start < (b_start + b_bytes) && b_start < (a_start + a_bytes);
}

void zero_out_if_disjoint(
    float* out_samples,
    size_t mic_count,
    const float* mic_samples,
    const float* ref_samples,
    size_t ref_count,
    dhadak_click_cancel_stats_t* out_stats
) noexcept {
    if (out_stats != nullptr) {
        *out_stats = dhadak_click_cancel_stats_t{};
    }
    if (out_samples == nullptr) {
        return;
    }
    bool overflow = false;
    const bool ov_mic = intervals_overlap(out_samples, mic_count, mic_samples, mic_count, overflow);
    const bool ov_ref = intervals_overlap(out_samples, mic_count, ref_samples, ref_count, overflow);
    if (!overflow && !ov_mic && !ov_ref) {
        std::fill_n(out_samples, mic_count, 0.0F);
    }
}

void passthrough(
    const float* mic_samples,
    size_t mic_count,
    float* out_samples,
    int32_t ref_active,
    dhadak_click_cancel_stats_t* out_stats
) noexcept {
    if (out_samples != mic_samples) {
        std::copy_n(mic_samples, mic_count, out_samples);
    }
    if (out_stats != nullptr) {
        *out_stats = dhadak_click_cancel_stats_t{};
        out_stats->ref_energy_active = ref_active;
    }
}

void compute_hp_diff(const float* src, size_t count, std::vector<float>& out_hp) {
    out_hp.resize(count);
    if (count == 0U) {
        return;
    }
    out_hp[0] = 0.0F;
    for (size_t i = 1U; i < count; ++i) {
        out_hp[i] = src[i] - src[i - 1U];
    }
}

double compute_energy(const float* src, size_t count) noexcept {
    double e = 0.0;
    for (size_t i = 0U; i < count; ++i) {
        const double v = static_cast<double>(src[i]);
        e += v * v;
    }
    return e;
}

bool solve_cholesky_ridge(
    const std::vector<double>& r_sym,
    const std::vector<double>& p,
    size_t taps,
    std::vector<double>& out_w
) {
    double diag_sum = 0.0;
    for (size_t i = 0U; i < taps; ++i) {
        diag_sum += r_sym[i * taps + i];
    }
    const double lambda = kRidgeFactor * (diag_sum / static_cast<double>(taps) + 1e-9);
    std::vector<double> l_mat(taps * taps, 0.0);
    for (size_t i = 0U; i < taps; ++i) {
        for (size_t j = 0U; j <= i; ++j) {
            double s = r_sym[i * taps + j] + ((i == j) ? lambda : 0.0);
            for (size_t k = 0U; k < j; ++k) {
                s -= l_mat[i * taps + k] * l_mat[j * taps + k];
            }
            if (i == j) {
                if (!std::isfinite(s) || s <= kMinPivot) {
                    return false;
                }
                l_mat[i * taps + j] = std::sqrt(s);
            } else {
                l_mat[i * taps + j] = s / l_mat[j * taps + j];
            }
        }
    }
    std::vector<double> y(taps, 0.0);
    for (size_t i = 0U; i < taps; ++i) {
        double s = p[i];
        for (size_t k = 0U; k < i; ++k) {
            s -= l_mat[i * taps + k] * y[k];
        }
        y[i] = s / l_mat[i * taps + i];
    }
    out_w.assign(taps, 0.0);
    for (size_t step = 0U; step < taps; ++step) {
        const size_t i = taps - 1U - step;
        double s = y[i];
        for (size_t k = i + 1U; k < taps; ++k) {
            s -= l_mat[k * taps + i] * out_w[k];
        }
        const double val = s / l_mat[i * taps + i];
        if (!std::isfinite(val)) {
            return false;
        }
        out_w[i] = val;
    }
    return true;
}

struct FitCandidate {
    bool accepted = false;
    size_t base_delay = 0U;
    double r2 = 0.0;
    double cv_r2 = -1e9;
    double reduction_db = 0.0;
    std::vector<double> weights;
};

FitCandidate evaluate_candidate(
    const float* mic_raw,
    const float* ref_raw,
    const float* y_solve,
    const float* x_solve,
    size_t mic_count,
    size_t ref_count,
    size_t base_delay,
    size_t taps
) {
    FitCandidate cand{};
    cand.base_delay = base_delay;
    if (base_delay >= mic_count || taps == 0U) {
        return cand;
    }
    const size_t m_lo = base_delay;
    const size_t m_hi = base_delay + std::min(ref_count, mic_count - base_delay);
    if (m_lo >= m_hi) {
        return cand;
    }
    const size_t span_hi = m_hi + std::min(mic_count - m_hi, taps - 1U);

    // Collect active sample indices A where any tap k in [0, taps) sees |ref_aligned[n-k]| >= 1e-12.
    std::vector<size_t> active_idx;
    active_idx.reserve(span_hi - m_lo);
    for (size_t n = m_lo; n < span_hi; ++n) {
        bool any_active = false;
        const size_t k_max = std::min(taps, n - m_lo + 1U);
        for (size_t k = 0U; k < k_max; ++k) {
            const size_t m = n - k;
            if (m < m_hi && std::fabs(static_cast<double>(ref_raw[m - base_delay])) >= kEnergyFloor) {
                any_active = true;
                break;
            }
        }
        if (any_active) {
            active_idx.push_back(n);
        }
    }
    const size_t m_count = active_idx.size();
    if (m_count <= 4U * taps) {
        return cand;
    }

    // Single-pass upper-triangle block-interleaved accumulation (block = taps = 48).
    // Sparse metronome clicks (M ~ 2488) cost ~2.9M MACs (<2 ms); dense 2.2 s refs (~124M MACs)
    // remain linear in M and strictly off Thread 1.
    const size_t mat_len = taps * taps;
    std::vector<double> r0(mat_len, 0.0);
    std::vector<double> r1(mat_len, 0.0);
    std::vector<double> p0(taps, 0.0);
    std::vector<double> p1(taps, 0.0);
    double e_y0 = 0.0;
    double e_y1 = 0.0;
    double e_mic_a = 0.0;
    std::array<double, kMaxTaps> row{};
    std::array<size_t, kMaxTaps> nz{};

    for (size_t pos = 0U; pos < m_count; ++pos) {
        const size_t n = active_idx[pos];
        const bool fold1 = ((pos / taps) & 1U) == 1U;
        auto& r_fold = fold1 ? r1 : r0;
        auto& p_fold = fold1 ? p1 : p0;
        const double y_val = static_cast<double>(y_solve[n]);
        const double mic_val = static_cast<double>(mic_raw[n]);
        e_mic_a += mic_val * mic_val;
        if (fold1) {
            e_y1 += y_val * y_val;
        } else {
            e_y0 += y_val * y_val;
        }

        size_t nz_count = 0U;
        const size_t k_max = std::min(taps, n - m_lo + 1U);
        for (size_t k = 0U; k < k_max; ++k) {
            const size_t m = n - k;
            if (m < m_hi) {
                const double xv = static_cast<double>(x_solve[m - base_delay]);
                if (xv != 0.0) {
                    row[k] = xv;
                    nz[nz_count++] = k;
                }
            }
        }
        for (size_t a = 0U; a < nz_count; ++a) {
            const size_t i = nz[a];
            const double xi = row[i];
            p_fold[i] += xi * y_val;
            for (size_t b = a; b < nz_count; ++b) {
                const size_t j = nz[b];
                r_fold[i * taps + j] += xi * row[j];
            }
        }
    }

    const double e_target_a = e_y0 + e_y1;
    if (e_target_a < kEnergyFloor || e_mic_a < kEnergyFloor || e_y0 < kEnergyFloor ||
        e_y1 < kEnergyFloor) {
        return cand;
    }

    std::vector<double> r_full(mat_len, 0.0);
    std::vector<double> p_full(taps, 0.0);
    for (size_t i = 0U; i < taps; ++i) {
        p_full[i] = p0[i] + p1[i];
        for (size_t j = i; j < taps; ++j) {
            const double idx_u = r0[i * taps + j];
            const double idx_v = r1[i * taps + j];
            r0[j * taps + i] = idx_u;
            r1[j * taps + i] = idx_v;
            const double full_v = idx_u + idx_v;
            r_full[i * taps + j] = full_v;
            r_full[j * taps + i] = full_v;
        }
    }

    std::vector<double> w_full;
    std::vector<double> w0;
    std::vector<double> w1;
    if (!solve_cholesky_ridge(r_full, p_full, taps, w_full) ||
        !solve_cholesky_ridge(r0, p0, taps, w0) || !solve_cholesky_ridge(r1, p1, taps, w1)) {
        return cand;
    }

    double e_err_full = 0.0;
    double e_err_0_from_1 = 0.0;
    double e_err_1_from_0 = 0.0;
    double e_out_a = 0.0;
    for (size_t pos = 0U; pos < m_count; ++pos) {
        const size_t n = active_idx[pos];
        const bool fold1 = ((pos / taps) & 1U) == 1U;
        double pred_full = 0.0;
        double pred_cv = 0.0;
        double pred_raw = 0.0;
        const size_t k_max = std::min(taps, n - m_lo + 1U);
        for (size_t k = 0U; k < k_max; ++k) {
            const size_t m = n - k;
            if (m < m_hi) {
                const size_t r_idx = m - base_delay;
                const double xs = static_cast<double>(x_solve[r_idx]);
                const double xr = static_cast<double>(ref_raw[r_idx]);
                pred_full += w_full[k] * xs;
                pred_cv += (fold1 ? w0[k] : w1[k]) * xs;
                pred_raw += w_full[k] * xr;
            }
        }
        const double ef = static_cast<double>(y_solve[n]) - pred_full;
        const double ec = static_cast<double>(y_solve[n]) - pred_cv;
        const double eo = static_cast<double>(mic_raw[n]) - pred_raw;
        e_err_full += ef * ef;
        if (fold1) {
            e_err_1_from_0 += ec * ec;
        } else {
            e_err_0_from_1 += ec * ec;
        }
        e_out_a += eo * eo;
    }

    const double r2 = (e_target_a - e_err_full) / e_target_a;
    const double cv_r2_1 = (e_y1 - e_err_1_from_0) / e_y1;
    const double cv_r2_0 = (e_y0 - e_err_0_from_1) / e_y0;
    const double cv_r2 = std::min(cv_r2_0, cv_r2_1);

    if (!std::isfinite(r2) || !std::isfinite(cv_r2) || !std::isfinite(e_out_a)) {
        return cand;
    }
    if (r2 >= kMinR2 && cv_r2 >= kMinCvR2 && e_out_a < e_mic_a) {
        cand.accepted = true;
        cand.r2 = r2;
        cand.cv_r2 = cv_r2;
        cand.reduction_db = 10.0 * std::log10(e_mic_a / std::max(1e-18, e_out_a));
        cand.weights = std::move(w_full);
    }
    return cand;
}

struct SparseSample {
    size_t idx = 0U;
    double val = 0.0;
};

struct LagPeak {
    size_t lag = 0U;
    double score = -1.0;
};

bool is_dense_reference(const float* ref, size_t ref_count, size_t taps) noexcept {
    if (ref_count < kSparsityMinRefCount) {
        return false;
    }
    double ref_peak = 0.0;
    for (size_t i = 0U; i < ref_count; ++i) {
        const double av = std::fabs(static_cast<double>(ref[i]));
        if (av > ref_peak) {
            ref_peak = av;
        }
    }
    const double amp_thresh = std::max(kEnergyFloor, kSparsityAmpFloorFrac * ref_peak);
    size_t active_count = 0U;
    for (size_t i = 0U; i < ref_count; ++i) {
        if (std::fabs(static_cast<double>(ref[i])) >= amp_thresh) {
            ++active_count;
        }
    }
    return active_count > 4U * taps &&
           static_cast<double>(active_count) >
               kMaxClickActiveFraction * static_cast<double>(ref_count);
}

void record_top_lag_peak(
    std::array<LagPeak, kTopLagPeaks>& top,
    size_t& used,
    size_t lag,
    double score
) noexcept {
    for (size_t i = 0U; i < used; ++i) {
        const size_t dist = (top[i].lag > lag) ? (top[i].lag - lag) : (lag - top[i].lag);
        if (dist < kMinPeakSeparation) {
            if (score > top[i].score) {
                top[i] = {lag, score};
            }
            return;
        }
    }
    if (used < kTopLagPeaks) {
        top[used++] = {lag, score};
        return;
    }
    size_t worst = 0U;
    for (size_t i = 1U; i < kTopLagPeaks; ++i) {
        if (top[i].score < top[worst].score) {
            worst = i;
        }
    }
    if (score > top[worst].score) {
        top[worst] = {lag, score};
    }
}

bool should_use_unit_lag_step(const std::vector<SparseSample>& nz) noexcept {
    if (nz.size() <= kNarrowSupportMaxSamples) {
        return true;
    }
    size_t sign_flips = 0U;
    for (size_t k = 1U; k < nz.size(); ++k) {
        if (nz[k].idx <= nz[k - 1U].idx + 2U && (nz[k].val > 0.0) != (nz[k - 1U].val > 0.0)) {
            ++sign_flips;
        }
    }
    return sign_flips * 3U >= nz.size();
}

// Sparse HP-diff NCC replaces dhadak::estimate_loopback_offset_ms because unfiltered envelope
// correlation is swamped by loud guitar strums over quiet click bleed.
size_t estimate_sparse_delay_samples(
    const float* ref,
    size_t ref_count,
    const float* mic,
    size_t mic_count,
    size_t max_lag,
    std::array<size_t, kTopLagPeaks>& out_lags
) {
    out_lags.fill(0U);
    if (ref_count == 0U || mic_count < 2U) {
        return 0U;
    }
    double ref_peak = 0.0;
    for (size_t i = 0U; i < ref_count; ++i) {
        const double av = std::fabs(static_cast<double>(ref[i]));
        if (av > ref_peak) {
            ref_peak = av;
        }
    }
    const double amp_thresh = std::max(kEnergyFloor, kSparsityAmpFloorFrac * ref_peak);
    std::vector<SparseSample> nz;
    double full_e = 0.0;
    for (size_t i = 0U; i < ref_count; ++i) {
        const double v = static_cast<double>(ref[i]);
        if (std::fabs(v) >= amp_thresh) {
            nz.push_back({i, v});
            full_e += v * v;
        }
    }
    if (nz.empty() || full_e < kEnergyFloor) {
        return 0U;
    }

    // Choose stride coprime with 2, 3, and 5 to avoid aliasing against click tone periods.
    size_t idx_stride = (nz.size() <= 512U) ? 1U : std::max<size_t>(1U, nz.size() / 384U);
    while (idx_stride > 1U &&
           (idx_stride % 2U == 0U || idx_stride % 3U == 0U || idx_stride % 5U == 0U)) {
        ++idx_stride;
    }
    double coarse_total_e = 0.0;
    for (size_t k = 0U; k < nz.size(); k += idx_stride) {
        coarse_total_e += nz[k].val * nz[k].val;
    }
    const double min_coarse_e = kMinOverlapEnergyFrac * coarse_total_e;
    const double min_full_e = kMinOverlapEnergyFrac * full_e;
    const size_t effective_max_lag = std::min(max_lag, mic_count - 1U);
    // Use lag step 1 for ultra-narrow spikes or HF bursts (e.g., 12/24 kHz) to prevent aliasing.
    const size_t coarse_lag_step = should_use_unit_lag_step(nz) ? 1U : kCoarseLagStep;

    std::array<LagPeak, kTopLagPeaks> top{};
    size_t top_count = 0U;
    for (size_t lag = 0U; lag <= effective_max_lag; lag += coarse_lag_step) {
        double dot = 0.0;
        double ov_e = 0.0;
        double mic_e = 0.0;
        for (size_t k = 0U; k < nz.size(); k += idx_stride) {
            if (nz[k].idx >= mic_count || lag >= mic_count - nz[k].idx) {
                break;
            }
            const double rv = nz[k].val;
            const double mv = static_cast<double>(mic[nz[k].idx + lag]);
            dot += rv * mv;
            ov_e += rv * rv;
            mic_e += mv * mv;
        }
        if (ov_e >= min_coarse_e && ov_e > kEnergyFloor && mic_e > kEnergyFloor) {
            const double score = std::fabs(dot) / std::sqrt(ov_e * mic_e);
            if (std::isfinite(score)) {
                record_top_lag_peak(top, top_count, lag, score);
            }
        }
    }
    if (top_count == 0U) {
        return 0U;
    }

    std::array<LagPeak, kTopLagPeaks> refined{};
    size_t refined_count = 0U;
    if (coarse_lag_step == 1U && idx_stride == 1U) {
        refined = top;
        refined_count = top_count;
    } else {
        for (size_t p = 0U; p < top_count; ++p) {
            const size_t center = top[p].lag;
            const size_t lo = (center > kFineRefineRadius) ? (center - kFineRefineRadius) : 0U;
            const size_t hi = std::min(effective_max_lag, center + kFineRefineRadius);
            bool found = false;
            size_t best_lag = center;
            double best_score = -1.0;
            for (size_t lag = lo; lag <= hi; ++lag) {
                double dot = 0.0;
                double ov_e = 0.0;
                double mic_e = 0.0;
                for (const auto& s : nz) {
                    if (s.idx >= mic_count || lag >= mic_count - s.idx) {
                        break;
                    }
                    const double mv = static_cast<double>(mic[s.idx + lag]);
                    dot += s.val * mv;
                    ov_e += s.val * s.val;
                    mic_e += mv * mv;
                }
                if (ov_e >= min_full_e && ov_e > kEnergyFloor && mic_e > kEnergyFloor) {
                    const double score = std::fabs(dot) / std::sqrt(ov_e * mic_e);
                    if (std::isfinite(score) && (!found || score > best_score)) {
                        found = true;
                        best_score = score;
                        best_lag = lag;
                    }
                }
            }
            if (found) {
                record_top_lag_peak(refined, refined_count, best_lag, best_score);
            }
        }
    }
    std::sort(
        refined.begin(),
        refined.begin() + static_cast<std::ptrdiff_t>(refined_count),
        [](const LagPeak& a, const LagPeak& b) noexcept { return a.score > b.score; }
    );
    for (size_t p = 0U; p < refined_count; ++p) {
        out_lags[p] = refined[p].lag;
    }
    return refined_count;
}

}  // namespace

dhadak_status_t cancel_clicks(
    const float* mic_samples,
    size_t mic_count,
    const float* ref_samples,
    size_t ref_count,
    uint32_t sample_rate_hz,
    int32_t delay_samples,
    float* out_samples,
    dhadak_click_cancel_stats_t* out_stats
) {
    if (out_stats != nullptr) {
        *out_stats = dhadak_click_cancel_stats_t{};
    }
    if (sample_rate_hz != DHADAK_NATIVE_SAMPLE_RATE_HZ) {
        zero_out_if_disjoint(out_samples, mic_count, mic_samples, ref_samples, ref_count, out_stats);
        return DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE;
    }
    if (out_samples == nullptr || mic_samples == nullptr || ref_samples == nullptr ||
        mic_count == 0U || ref_count == 0U || delay_samples < -1 ||
        (delay_samples >= 0 && static_cast<size_t>(delay_samples) >= mic_count)) {
        zero_out_if_disjoint(out_samples, mic_count, mic_samples, ref_samples, ref_count, out_stats);
        return DHADAK_STATUS_INVALID_ARG;
    }

    bool overflow = false;
    const bool ov_ref = intervals_overlap(out_samples, mic_count, ref_samples, ref_count, overflow);
    const bool ov_mic_partial =
        (out_samples != mic_samples) &&
        intervals_overlap(out_samples, mic_count, mic_samples, mic_count, overflow);
    if (overflow || ov_ref || ov_mic_partial) {
        zero_out_if_disjoint(out_samples, mic_count, mic_samples, ref_samples, ref_count, out_stats);
        return DHADAK_STATUS_INVALID_ARG;
    }

    const dhadak_status_t vm = validate_audio_buffer(mic_samples, mic_count, sample_rate_hz, 1U);
    if (vm != DHADAK_STATUS_OK) {
        zero_out_if_disjoint(out_samples, mic_count, mic_samples, ref_samples, ref_count, out_stats);
        return vm;
    }
    const dhadak_status_t vr = validate_audio_buffer(ref_samples, ref_count, sample_rate_hz, 1U);
    if (vr != DHADAK_STATUS_OK) {
        zero_out_if_disjoint(out_samples, mic_count, mic_samples, ref_samples, ref_count, out_stats);
        return vr;
    }

    const double ref_energy = compute_energy(ref_samples, ref_count);
    if (ref_energy < kEnergyFloor) {
        passthrough(mic_samples, mic_count, out_samples, 0, out_stats);
        return DHADAK_STATUS_OK;
    }
    if (delay_samples == -1 && mic_count < 2U) {
        passthrough(mic_samples, mic_count, out_samples, 1, out_stats);
        return DHADAK_STATUS_OK;
    }

    const size_t taps = std::min(kMaxTaps, mic_count);
    // Reject dense continuous references (e.g., backing tracks / steady noise) before O(M*L^2) work.
    if (is_dense_reference(ref_samples, ref_count, taps)) {
        passthrough(mic_samples, mic_count, out_samples, 1, out_stats);
        return DHADAK_STATUS_OK;
    }

    std::vector<float> hp_mic;
    std::vector<float> hp_ref;
    bool hp_ready = false;
    if (mic_count >= 2U) {
        compute_hp_diff(ref_samples, ref_count, hp_ref);
        if (compute_energy(hp_ref.data(), ref_count) >= kHpRatioThreshold * ref_energy) {
            compute_hp_diff(mic_samples, mic_count, hp_mic);
            hp_ready = true;
        }
    }

    const float* y_sig = hp_ready ? hp_mic.data() : mic_samples;
    const float* x_sig = hp_ready ? hp_ref.data() : ref_samples;

    FitCandidate best{};
    if (delay_samples >= 0) {
        const size_t base_delay =
            (static_cast<size_t>(delay_samples) > kPreMarginSamples)
                ? (static_cast<size_t>(delay_samples) - kPreMarginSamples)
                : 0U;
        best = evaluate_candidate(
            mic_samples, ref_samples, y_sig, x_sig, mic_count, ref_count, base_delay, taps
        );
    } else {
        const size_t max_lag =
            static_cast<size_t>(std::llround(kMaxLoopbackDelayMs * (kSampleRateHz / 1000.0)));
        std::array<size_t, kTopLagPeaks> est_lags{};
        const size_t est_count =
            estimate_sparse_delay_samples(x_sig, ref_count, y_sig, mic_count, max_lag, est_lags);
        for (size_t p = 0U; p < est_count; ++p) {
            const size_t est_lag = est_lags[p];
            const size_t base_delay =
                (est_lag > kPreMarginSamples) ? (est_lag - kPreMarginSamples) : 0U;
            FitCandidate cand = evaluate_candidate(
                mic_samples, ref_samples, y_sig, x_sig, mic_count, ref_count, base_delay, taps
            );
            if (cand.accepted &&
                (!best.accepted || cand.cv_r2 > best.cv_r2 ||
                 (cand.cv_r2 == best.cv_r2 && cand.reduction_db > best.reduction_db))) {
                best = std::move(cand);
            }
        }
    }

    if (!best.accepted) {
        passthrough(mic_samples, mic_count, out_samples, 1, out_stats);
        return DHADAK_STATUS_OK;
    }

    const size_t m_lo = best.base_delay;
    const size_t m_hi = best.base_delay + std::min(ref_count, mic_count - best.base_delay);
    for (size_t n = 0U; n < mic_count; ++n) {
        double y = static_cast<double>(mic_samples[n]);
        if (n >= m_lo) {
            const size_t k_max = std::min(taps, n - m_lo + 1U);
            double pred = 0.0;
            for (size_t k = 0U; k < k_max; ++k) {
                const size_t m = n - k;
                if (m < m_hi) {
                    pred += best.weights[k] * static_cast<double>(ref_samples[m - best.base_delay]);
                }
            }
            if (pred != 0.0) {
                y -= pred;
            }
        }
        out_samples[n] = static_cast<float>(y);
    }

    size_t peak_tap = 0U;
    double peak_abs = 0.0;
    for (size_t k = 0U; k < taps; ++k) {
        const double aw = std::fabs(best.weights[k]);
        if (aw > peak_abs) {
            peak_abs = aw;
            peak_tap = k;
        }
    }
    if (out_stats != nullptr) {
        out_stats->ref_energy_active = 1;
        out_stats->filter_applied = 1;
        out_stats->estimated_delay_ms =
            static_cast<double>(best.base_delay + peak_tap) * 1000.0 / kSampleRateHz;
        out_stats->estimated_reduction_db = std::max(0.0, best.reduction_db);
    }
    return DHADAK_STATUS_OK;
}

}  // namespace dhadak::dsp
