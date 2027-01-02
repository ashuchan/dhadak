#include "dsp_fft.hpp"

#include <algorithm>
#include <cmath>

namespace dhadak::dsp {

namespace {

constexpr double kLn2 = 0.69314718055994530942;

const std::array<double, kWindowSize>& build_hann_table(double& out_sum) noexcept {
    static const struct Table {
        std::array<double, kWindowSize> w{};
        double sum = 0.0;
        Table() noexcept {
            for (size_t i = 0U; i < kWindowSize; ++i) {
                const double v =
                    0.5 - 0.5 * std::cos((2.0 * kPi * static_cast<double>(i)) /
                                         static_cast<double>(kWindowSize));
                w[i] = v;
                sum += v;
            }
        }
    } table{};
    out_sum = table.sum;
    return table.w;
}

void radix2_fft_inplace(
    std::array<double, kWindowSize>& re,
    std::array<double, kWindowSize>& im
) noexcept {
    size_t j = 0U;
    for (size_t i = 1U; i < kWindowSize; ++i) {
        size_t bit = kWindowSize >> 1U;
        while ((j & bit) != 0U) {
            j ^= bit;
            bit >>= 1U;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2U; len <= kWindowSize; len <<= 1U) {
        const size_t half = len >> 1U;
        const double angle = -2.0 * kPi / static_cast<double>(len);
        const double wlen_re = std::cos(angle);
        const double wlen_im = std::sin(angle);
        for (size_t i = 0U; i < kWindowSize; i += len) {
            double wr = 1.0;
            double wi = 0.0;
            for (size_t k = 0U; k < half; ++k) {
                const size_t idx_u = i + k;
                const size_t idx_v = idx_u + half;
                const double ur = re[idx_u];
                const double ui = im[idx_u];
                const double vr = re[idx_v] * wr - im[idx_v] * wi;
                const double vi = re[idx_v] * wi + im[idx_v] * wr;
                re[idx_u] = ur + vr;
                im[idx_u] = ui + vi;
                re[idx_v] = ur - vr;
                im[idx_v] = ui - vi;
                const double next_wr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
            }
        }
    }
}

}  // namespace

bool is_valid_hop_ms(uint32_t hop_ms) noexcept {
    return hop_ms >= DHADAK_DSP_MIN_HOP_MS && hop_ms <= DHADAK_DSP_MAX_HOP_MS;
}

size_t expected_hop_count(size_t sample_count, uint32_t hop_ms) noexcept {
    if (!is_valid_hop_ms(hop_ms) || sample_count < kWindowSize) {
        return 0U;
    }
    const size_t hop_samples = static_cast<size_t>(hop_ms) * (DHADAK_NATIVE_SAMPLE_RATE_HZ / 1000U);
    return 1U + (sample_count - kWindowSize) / hop_samples;
}

dhadak_status_t validate_audio_buffer(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    size_t min_count
) noexcept {
    if (sample_rate_hz != DHADAK_NATIVE_SAMPLE_RATE_HZ) {
        return DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE;
    }
    if (samples == nullptr || count < min_count) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    // Check full buffer including any trailing partial window beyond the last hop frame.
    for (size_t i = 0U; i < count; ++i) {
        if (!std::isfinite(samples[i])) {
            return DHADAK_STATUS_INVALID_ARG;
        }
    }
    return DHADAK_STATUS_OK;
}

const std::array<double, kWindowSize>& hann_window() noexcept {
    double unused_sum = 0.0;
    return build_hann_table(unused_sum);
}

double hann_window_sum() noexcept {
    double sum = 0.0;
    (void)build_hann_table(sum);
    return sum;
}

void compute_fft_magnitude(
    const float* samples,
    size_t start,
    std::array<double, kWindowSize>& re,
    std::array<double, kWindowSize>& im,
    std::array<double, kHalfBins>& out_mag,
    std::array<double, kHalfBins>& out_power
) noexcept {
    const auto& win = hann_window();
    const double sum = hann_window_sum();
    for (size_t i = 0U; i < kWindowSize; ++i) {
        re[i] = static_cast<double>(samples[start + i]) * win[i];
        im[i] = 0.0;
    }
    radix2_fft_inplace(re, im);

    const double inv_sum = 1.0 / sum;
    const double inv_half_sum = 2.0 * inv_sum;
    const double dc = std::hypot(re[0], im[0]) * inv_sum;
    out_mag[0] = dc;
    out_power[0] = dc * dc;
    const size_t nyq = kWindowSize / 2U;
    const double nyq_m = std::hypot(re[nyq], im[nyq]) * inv_sum;
    out_mag[nyq] = nyq_m;
    out_power[nyq] = nyq_m * nyq_m;
    for (size_t k = 1U; k < nyq; ++k) {
        const double m = std::hypot(re[k], im[k]) * inv_half_sum;
        out_mag[k] = m;
        out_power[k] = m * m;
    }
}

double compute_rms_dbfs(double rms) noexcept {
    if (rms < kRmsFloor) {
        return kMinRmsDbfs;
    }
    return std::max(kMinRmsDbfs, 20.0 * std::log10(rms));
}

void compute_slice_stats(
    const float* samples,
    size_t start,
    size_t length,
    double& out_rms,
    double& out_dbfs,
    double& out_peak_abs,
    bool& out_clipped
) noexcept {
    if (length == 0U) {
        out_rms = 0.0;
        out_dbfs = kMinRmsDbfs;
        out_peak_abs = 0.0;
        out_clipped = false;
        return;
    }
    double sum_sq = 0.0;
    double peak = 0.0;
    size_t run = 0U;
    size_t max_run = 0U;
    size_t clipped_count = 0U;
    for (size_t i = 0U; i < length; ++i) {
        const double v = static_cast<double>(samples[start + i]);
        const double av = std::fabs(v);
        sum_sq += v * v;
        if (av > peak) {
            peak = av;
        }
        if (av >= kClipThreshold) {
            ++clipped_count;
            ++run;
            if (run > max_run) {
                max_run = run;
            }
        } else {
            run = 0U;
        }
    }
    out_rms = std::sqrt(sum_sq / static_cast<double>(length));
    out_dbfs = compute_rms_dbfs(out_rms);
    out_peak_abs = peak;
    const double frac = static_cast<double>(clipped_count) / static_cast<double>(length);
    out_clipped = (max_run >= kClipRunLength) || (frac >= kClipFractionThreshold);
}

bool is_slice_clipped(const float* samples, size_t start, size_t length) noexcept {
    double rms = 0.0;
    double dbfs = 0.0;
    double peak = 0.0;
    bool clipped = false;
    compute_slice_stats(samples, start, length, rms, dbfs, peak, clipped);
    return clipped;
}

double compute_spectral_flatness(
    std::span<const double> power,
    size_t lo_bin,
    size_t hi_bin
) noexcept {
    if (lo_bin > hi_bin || hi_bin >= power.size()) {
        return 0.0;
    }
    const size_t n = hi_bin - lo_bin + 1U;
    double total = 0.0;
    double log_sum = 0.0;
    for (size_t k = lo_bin; k <= hi_bin; ++k) {
        const double p = power[k];
        total += p;
        log_sum += std::log(std::max(p, kPowerFloor));
    }
    // Ultra-quiet tones around -157 dBFS cannot reach callers past the -55 dBFS SILENT gate.
    if (total <= kPowerFloor * static_cast<double>(n)) {
        return 0.0;
    }
    const double geo_mean = std::exp(log_sum / static_cast<double>(n));
    const double arith_mean = total / static_cast<double>(n);
    return std::min(1.0, geo_mean / arith_mean);
}

double estimate_snr_db_rayleigh(
    std::span<const double> power,
    size_t lo_bin,
    size_t hi_bin,
    std::span<double> scratch
) noexcept {
    if (lo_bin > hi_bin || hi_bin >= power.size()) {
        return 0.0;
    }
    const size_t n = hi_bin - lo_bin + 1U;
    if (scratch.size() < n) {
        return 0.0;
    }
    double total = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        const double p = power[lo_bin + i];
        scratch[i] = p;
        total += p;
    }
    const double med = median_inplace(scratch.first(n));
    const double est_noise = (med / kLn2) * static_cast<double>(n);
    if (!std::isfinite(est_noise) || est_noise <= kPowerFloor) {
        return (total > kPowerFloor) ? 80.0 : 0.0;
    }
    const double sig = std::max(0.0, total - est_noise);
    if (sig <= kPowerFloor) {
        return 0.0;
    }
    return std::clamp(10.0 * std::log10(sig / est_noise), 0.0, 80.0);
}

double estimate_snr_db_subband_rayleigh(
    std::span<const double> power,
    std::span<double> scratch
) noexcept {
    // Octave sub-bands [1.5-3k, 3-6k, 6-12k, 12-24k) Hz; bins >= 3 kHz avoid chord crowding.
    // Excludes DC (bin 0) and Nyquist (bin 1024) so DC offset/anti-alias guard energy never skews SNR.
    if (power.size() < kWindowSize / 2U || scratch.size() < 512U) {
        return 0.0;
    }
    auto band_sigma = [&](size_t lo, size_t hi) noexcept -> double {
        const size_t n = hi - lo + 1U;
        for (size_t i = 0U; i < n; ++i) {
            scratch[i] = power[lo + i];
        }
        return median_inplace(scratch.first(n)) / kLn2;
    };
    const double s0 = band_sigma(64U, 127U);
    const double s1 = band_sigma(128U, 255U);
    const double s2 = band_sigma(256U, 511U);
    const double s3 = band_sigma(512U, 1023U);

    double total = 0.0;
    for (size_t k = 1U; k <= 1023U; ++k) {
        total += power[k];
    }
    if (std::max({s0, s1, s2, s3}) <= kPowerFloor) {
        return (total > kPowerFloor) ? 80.0 : 0.0;
    }

    double est_noise = 0.0;
    constexpr double kMinOctaveDecayRatio = 0.125;  // 9 dB/oct max (6 dB brown + Rayleigh margin).
    constexpr double kRefBin1 = 180.67;            // sqrt(128 * 255)
    constexpr double kRefBin2 = 361.68;            // sqrt(256 * 511)
    const bool valid_12 =
        (s1 > kPowerFloor && s2 > kPowerFloor && s2 >= kMinOctaveDecayRatio * s1);
    const bool valid_23 =
        (s2 > kPowerFloor && s3 > kPowerFloor && s3 >= kMinOctaveDecayRatio * s2);
    const bool full_band_ols = valid_12 && valid_23;

    if (full_band_ols) {
        // 3-point OLS in log2 space across [3-6k, 6-12k, 12-24k) (x = -1, 0, +1).
        // When all three upper octaves follow a smooth power law (no LP cutoff), allow alpha up
        // to 2.0 so 1/f^2 brown noise fails closed to LOW_SNR while clean chords stay >> 10 dB.
        const double l1 = std::log2(s1);
        const double l2 = std::log2(s2);
        const double l3 = std::log2(s3);
        if (std::isfinite(l1) && std::isfinite(l2) && std::isfinite(l3)) {
            const double alpha = std::clamp(0.5 * (l1 - l3), 0.0, 2.0);
            const double s_ref = std::exp2((l1 + l2 + l3) / 3.0);
            const double c_med = kRefBin2 + 21.8 * std::min(1.0, alpha);
            for (size_t k = 1U; k <= 127U; ++k) {
                est_noise += s_ref * std::pow(c_med / static_cast<double>(k), alpha);
            }
            est_noise += s1 * 128.0 + s2 * 256.0 + s3 * 512.0;
        }
    } else if (valid_12) {
        // s3 rolled off or dithered: 2-point slope from [3-6k, 6-12k) anchored to s1.
        const double alpha = std::clamp(std::log2(s1) - std::log2(s2), 0.0, 1.05);
        for (size_t k = 1U; k <= 127U; ++k) {
            est_noise += s1 * std::pow(kRefBin1 / static_cast<double>(k), alpha);
        }
        est_noise += s1 * 128.0 + s2 * 256.0 + s3 * 512.0;
    } else if (s0 > kPowerFloor && s1 > kPowerFloor) {
        // Upper bands [6-24k) collapsed: 2-point slope from [1.5-3k, 3-6k) anchored to s1.
        const double alpha = std::clamp(std::log2(s0) - std::log2(s1), 0.0, 1.05);
        for (size_t k = 1U; k <= 127U; ++k) {
            est_noise += s1 * std::pow(kRefBin1 / static_cast<double>(k), alpha);
        }
        est_noise += s1 * 128.0 + s2 * 256.0 + s3 * 512.0;
    } else {
        // Band-limited fallback when 3-6 kHz is also absent (e.g., LP <= 3 kHz or pure high hiss).
        const double low_floor =
            (s0 > kPowerFloor) ? s0 : ((s1 > kPowerFloor) ? s1 : 0.0);
        est_noise = low_floor * 63.0 + s0 * 64.0 + s1 * 128.0 + s2 * 256.0 + s3 * 512.0;
    }

    if (!std::isfinite(est_noise) || est_noise <= kPowerFloor) {
        return (total > kPowerFloor) ? 80.0 : 0.0;
    }
    const double sig = std::max(0.0, total - est_noise);
    if (sig <= kPowerFloor) {
        return 0.0;
    }
    double snr_db = std::clamp(10.0 * std::log10(sig / est_noise), 0.0, 80.0);
    if (!full_band_ols) {
        // Cross-check in-band Rayleigh SNR when high bands collapse or hit dither.
        snr_db = std::min(snr_db, estimate_snr_db_rayleigh(power, kBin65, kBin6000, scratch));
    }
    return snr_db;
}

double median_inplace(std::span<double> values) noexcept {
    if (values.empty()) {
        return 0.0;
    }
    const size_t n = values.size();
    const size_t mid = n / 2U;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
    if ((n & 1U) == 1U) {
        return values[mid];
    }
    const double hi_mid = values[mid];
    const double lo_mid = *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo_mid + hi_mid);
}

double q25_inplace(std::span<double> values) noexcept {
    if (values.empty()) {
        return 0.0;
    }
    const size_t idx = values.size() / 4U;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx), values.end());
    return values[idx];
}

double pct_idx_inplace(std::span<double> values, double frac) noexcept {
    if (values.empty()) {
        return 0.0;
    }
    const size_t idx = static_cast<size_t>(frac * static_cast<double>(values.size() - 1U));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx), values.end());
    return values[idx];
}

double cosine_similarity_12(
    const double a[DHADAK_DSP_CHROMA_BINS],
    const double b[DHADAK_DSP_CHROMA_BINS]
) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0U; i < DHADAK_DSP_CHROMA_BINS; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const double denom = std::sqrt(na * nb);
    return (denom <= 1e-12) ? 0.0 : std::clamp(dot / denom, 0.0, 1.0);
}

}  // namespace dhadak::dsp
