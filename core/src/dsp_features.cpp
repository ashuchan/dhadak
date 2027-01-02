#include "dsp_features.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace dhadak::dsp {

namespace {

constexpr double kMinOnsetFlux = 0.15;
constexpr size_t kOnsetHistoryWindow = 15U;
constexpr size_t kWarmupHops = 3U;
constexpr double kMedianScale = 2.5;
constexpr double kMadScale = 5.0;
constexpr double kMinOnsetRmsDbfs = -50.0;
constexpr double kRefractoryMs = 90.0;
constexpr size_t kDecayWindowHops = 6U;
constexpr double kMaxDecayTauMs = 10000.0;

struct OctaveBand {
    size_t lo;
    size_t hi_excl;
};

constexpr std::array<OctaveBand, 6U> kTiltBands = {{
    {4U, 8U},     // [90, 180) Hz
    {8U, 16U},    // [180, 360) Hz
    {16U, 31U},   // [360, 720) Hz
    {31U, 62U},   // [720, 1440) Hz
    {62U, 123U},  // [1440, 2880) Hz
    {123U, 257U}, // [2880, 6000) Hz
}};

double compute_centroid(const std::array<double, kHalfBins>& mag) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (size_t k = kBin65; k <= kBin12000; ++k) {
        const double f = static_cast<double>(k) * kBinHz;
        num += f * mag[k];
        den += mag[k];
    }
    return (den <= 1e-12) ? 0.0 : (num / den);
}

double compute_spectral_tilt_db_oct(const std::array<double, kHalfBins>& mag) noexcept {
    double global_peak = 0.0;
    for (size_t k = kTiltBands.front().lo; k < kTiltBands.back().hi_excl; ++k) {
        if (mag[k] > global_peak) {
            global_peak = mag[k];
        }
    }
    const double thresh = std::max(1e-5, 0.01 * global_peak);
    std::array<double, 6U> xs{};
    std::array<double, 6U> ys{};
    size_t n = 0U;
    for (const auto& band : kTiltBands) {
        double b_peak = 0.0;
        size_t b_bin = band.lo;
        for (size_t k = band.lo; k < band.hi_excl; ++k) {
            if (mag[k] > b_peak) {
                b_peak = mag[k];
                b_bin = k;
            }
        }
        if (b_peak >= thresh) {
            xs[n] = std::log2(static_cast<double>(b_bin) * kBinHz);
            ys[n] = 20.0 * std::log10(b_peak);
            ++n;
        }
    }
    if (n < 2U) {
        return 0.0;
    }
    double xm = 0.0;
    double ym = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        xm += xs[i];
        ym += ys[i];
    }
    xm /= static_cast<double>(n);
    ym /= static_cast<double>(n);
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        const double dx = xs[i] - xm;
        num += dx * (ys[i] - ym);
        den += dx * dx;
    }
    return (den <= 1e-6) ? 0.0 : (num / den);
}

void compute_harmonic_chroma(
    const std::array<double, kHalfBins>& mag,
    double out_chroma[DHADAK_DSP_CHROMA_BINS]
) noexcept {
    for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
        out_chroma[c] = 0.0;
    }
    double max_mag = 0.0;
    for (size_t k = kBin65; k <= kBin4200; ++k) {
        if (mag[k] > max_mag) {
            max_mag = mag[k];
        }
    }
    const double thresh = std::max(1e-5, 0.01 * max_mag);
    double total = 0.0;
    for (size_t k = kBin65; k <= kBin4200; ++k) {
        if (mag[k] < thresh || mag[k] < mag[k - 1U] || mag[k] < mag[k + 1U]) {
            continue;
        }
        const double a = std::log(std::max(1e-12, mag[k - 1U]));
        const double b = std::log(std::max(1e-12, mag[k]));
        const double c = std::log(std::max(1e-12, mag[k + 1U]));
        const double denom = a - 2.0 * b + c;
        const double delta = (std::fabs(denom) > 1e-12)
                                 ? std::clamp(0.5 * (a - c) / denom, -0.5, 0.5)
                                 : 0.0;
        const double freq = (static_cast<double>(k) + delta) * kBinHz;
        if (freq <= 0.0) {
            continue;
        }
        const double midi = 69.0 + 12.0 * std::log2(freq / 440.0);
        double pc = std::fmod(midi, 12.0);
        if (pc < 0.0) {
            pc += 12.0;
        }
        const size_t lo = static_cast<size_t>(std::floor(pc)) % DHADAK_DSP_CHROMA_BINS;
        const size_t hi = (lo + 1U) % DHADAK_DSP_CHROMA_BINS;
        const double frac = pc - std::floor(pc);
        const double w = mag[k] * mag[k];
        out_chroma[lo] += w * (1.0 - frac);
        out_chroma[hi] += w * frac;
        total += w;
    }
    if (total <= 1e-12) {
        for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
            out_chroma[c] = 0.0;
        }
        return;
    }
    for (size_t c = 0U; c < DHADAK_DSP_CHROMA_BINS; ++c) {
        out_chroma[c] /= total;
    }
}

double band_energy(const std::array<double, kHalfBins>& power, size_t lo, size_t hi) noexcept {
    double sum = 0.0;
    for (size_t k = lo; k <= hi; ++k) {
        sum += power[k];
    }
    return sum;
}

void detect_causal_onsets(std::vector<dhadak_hop_features_t>& hops) noexcept {
    std::array<double, kOnsetHistoryWindow> hist{};
    std::array<double, kOnsetHistoryWindow> dev{};
    double prev_thr = kMinOnsetFlux;
    double last_onset_ms = -1e9;
    for (size_t t = 0U; t < hops.size(); ++t) {
        if (t < kWarmupHops || hops[t].rms_dbfs <= kMinOnsetRmsDbfs) {
            hops[t].is_onset = 0;
            prev_thr = kMinOnsetFlux;
            continue;
        }
        const size_t h_start = (t > kOnsetHistoryWindow) ? (t - kOnsetHistoryWindow) : 1U;
        const size_t h_len = t - h_start;
        for (size_t i = 0U; i < h_len; ++i) {
            hist[i] = hops[h_start + i].spectral_flux;
        }
        const double med = median_inplace(std::span<double>(hist.data(), h_len));
        for (size_t i = 0U; i < h_len; ++i) {
            dev[i] = std::fabs(hops[h_start + i].spectral_flux - med);
        }
        const double mad = median_inplace(std::span<double>(dev.data(), h_len));
        const double thr = std::max(kMinOnsetFlux, kMedianScale * med + kMadScale * mad);
        const double f_cur = hops[t].spectral_flux;
        const double f_prev = hops[t - 1U].spectral_flux;
        const bool rising = (f_cur > f_prev) || (f_prev <= prev_thr);
        const bool spaced = (hops[t].timestamp_ms - last_onset_ms) >= kRefractoryMs;
        if (f_cur > thr && rising && spaced) {
            hops[t].is_onset = 1;
            last_onset_ms = hops[t].timestamp_ms;
        } else {
            hops[t].is_onset = 0;
        }
        prev_thr = thr;
    }
}

void compute_decay_proxies(std::vector<dhadak_hop_features_t>& hops) noexcept {
    std::array<double, kDecayWindowHops> ts_buf{};
    std::array<double, kDecayWindowHops> log_buf{};
    size_t head = 0U;
    size_t len = 0U;
    for (auto& hop : hops) {
        if (hop.is_onset != 0 || hop.rms_dbfs <= kMinActiveRmsDbfs) {
            head = 0U;
            len = 0U;
            hop.decay_tau_ms_proxy = 0.0;
            continue;
        }
        ts_buf[head] = hop.timestamp_ms;
        log_buf[head] = std::log(std::max(kRmsFloor, hop.rms_energy));
        head = (head + 1U) % kDecayWindowHops;
        if (len < kDecayWindowHops) {
            ++len;
        }
        if (len < 2U) {
            hop.decay_tau_ms_proxy = 0.0;
            continue;
        }
        double xm = 0.0;
        double ym = 0.0;
        for (size_t i = 0U; i < len; ++i) {
            xm += ts_buf[i];
            ym += log_buf[i];
        }
        xm /= static_cast<double>(len);
        ym /= static_cast<double>(len);
        double num = 0.0;
        double den = 0.0;
        for (size_t i = 0U; i < len; ++i) {
            const double dx = ts_buf[i] - xm;
            num += dx * (log_buf[i] - ym);
            den += dx * dx;
        }
        const double slope = (den > 1e-9) ? (num / den) : 0.0;
        hop.decay_tau_ms_proxy = (slope < -1e-4) ? std::min(kMaxDecayTauMs, -1.0 / slope) : 0.0;
    }
}

void zero_hops(dhadak_hop_features_t* out_hops, size_t max_hops, size_t* out_count) noexcept {
    if (out_count != nullptr) {
        *out_count = 0U;
    }
    if (out_hops != nullptr) {
        for (size_t i = 0U; i < max_hops; ++i) {
            out_hops[i] = dhadak_hop_features_t{};
        }
    }
}

void zero_doubles(double* out_vals, size_t max_vals, size_t* out_count) noexcept {
    if (out_count != nullptr) {
        *out_count = 0U;
    }
    if (out_vals != nullptr) {
        for (size_t i = 0U; i < max_vals; ++i) {
            out_vals[i] = 0.0;
        }
    }
}

}  // namespace

dhadak_status_t extract_hop_features_internal(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    std::vector<dhadak_hop_features_t>& out_hops,
    std::vector<InternalHopAux>* out_aux
) {
    out_hops.clear();
    if (out_aux != nullptr) {
        out_aux->clear();
    }
    if (!is_valid_hop_ms(hop_ms)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t v_status = validate_audio_buffer(samples, count, sample_rate_hz, 1U);
    if (v_status != DHADAK_STATUS_OK) {
        return v_status;
    }
    const size_t n_hops = expected_hop_count(count, hop_ms);
    if (n_hops == 0U) {
        return DHADAK_STATUS_OK;
    }
    const size_t hop_samples = static_cast<size_t>(hop_ms) * (DHADAK_NATIVE_SAMPLE_RATE_HZ / 1000U);

    out_hops.resize(n_hops);
    if (out_aux != nullptr) {
        out_aux->resize(n_hops);
    }

    // Single allocation outside hop loop (zero per-hop heap allocations).
    std::array<double, kWindowSize> re{};
    std::array<double, kWindowSize> im{};
    std::array<double, kHalfBins> mag{};
    std::array<double, kHalfBins> prev_mag{};
    std::array<double, kHalfBins> power{};
    std::array<double, kHalfBins> snr_scratch{};

    for (size_t t = 0U; t < n_hops; ++t) {
        const size_t start = t * hop_samples;
        dhadak_hop_features_t& hop = out_hops[t];
        hop = dhadak_hop_features_t{};
        hop.frame_index = static_cast<uint64_t>(t);
        hop.timestamp_ms =
            static_cast<double>(start + kWindowSize / 2U) * 1000.0 / kSampleRateHz;

        bool clipped = false;
        // Clamp slice_len to remaining samples: for hop_ms in [43, 50], hop_samples (2064..2400)
        // exceeds kWindowSize (2048), so expected_hop_count only guarantees start + kWindowSize <= count.
        const size_t slice_len = std::min(hop_samples, count - start);
        compute_slice_stats(
            samples, start, slice_len, hop.rms_energy, hop.rms_dbfs, hop.peak_abs, clipped
        );
        hop.is_clipped = clipped ? 1 : 0;

        compute_fft_magnitude(samples, start, re, im, mag, power);

        if (t >= 1U) {
            double flux = 0.0;
            for (size_t k = kBin65; k <= kBin6000; ++k) {
                const double diff = mag[k] - prev_mag[k];
                if (diff > 0.0) {
                    flux += diff;
                }
            }
            hop.spectral_flux = flux;
            hop.onset_strength = flux;
        }
        prev_mag = mag;

        const double total_65_6000 = band_energy(power, kBin65, kBin6000);
        const double total_65_12000 = band_energy(power, kBin65, kBin12000);
        const double e_2_6k = band_energy(power, kBin2000, kBin6000);
        const double e_300_3400 = band_energy(power, kBin300, kBin3400);
        const double flat_2_6k = compute_spectral_flatness(power, kBin2000, kBin6000);

        if (hop.rms_dbfs > kMinActiveRmsDbfs && total_65_6000 > kPowerFloor) {
            hop.spectral_centroid_hz = compute_centroid(mag);
            hop.spectral_tilt_db_oct = compute_spectral_tilt_db_oct(mag);
            compute_harmonic_chroma(mag, hop.harmonic_chroma);
            hop.rattle_energy_2_6khz =
                (e_2_6k / total_65_6000) * std::clamp(flat_2_6k * 5.0, 0.0, 1.0);
        }
        hop.snr_db_estimate = estimate_snr_db_subband_rayleigh(power, snr_scratch);

        if (out_aux != nullptr) {
            InternalHopAux& aux = (*out_aux)[t];
            aux.flatness_100_6000 = compute_spectral_flatness(power, kBin100, kBin6000);
            aux.flatness_300_3400 = compute_spectral_flatness(power, kBin300, kBin3400);
            aux.speech_band_ratio =
                (total_65_12000 > kPowerFloor) ? (e_300_3400 / total_65_12000) : 0.0;
            aux.inband_snr_db_65_6000 =
                estimate_snr_db_rayleigh(power, kBin65, kBin6000, snr_scratch);
            for (size_t i = 0U; i < kBand65_6000Count; ++i) {
                aux.mag_65_6000[i] = static_cast<float>(mag[kBin65 + i]);
            }
        }
    }

    detect_causal_onsets(out_hops);
    compute_decay_proxies(out_hops);
    return DHADAK_STATUS_OK;
}

dhadak_status_t extract_features_c(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    dhadak_hop_features_t* out_hops,
    size_t max_hops,
    size_t* out_hop_count
) {
    if (out_hops == nullptr || out_hop_count == nullptr) {
        zero_hops(out_hops, max_hops, out_hop_count);
        return DHADAK_STATUS_INVALID_ARG;
    }
    std::vector<dhadak_hop_features_t> hops;
    const dhadak_status_t status =
        extract_hop_features_internal(samples, count, sample_rate_hz, hop_ms, hops, nullptr);
    if (status != DHADAK_STATUS_OK) {
        zero_hops(out_hops, max_hops, out_hop_count);
        return status;
    }
    if (hops.size() > max_hops) {
        zero_hops(out_hops, max_hops, out_hop_count);
        return DHADAK_STATUS_BUFFER_FULL;
    }
    for (size_t i = 0U; i < hops.size(); ++i) {
        out_hops[i] = hops[i];
    }
    *out_hop_count = hops.size();
    return DHADAK_STATUS_OK;
}

dhadak_status_t detect_onsets_c(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double* out_onset_ms,
    size_t max_onsets,
    size_t* out_onset_count
) {
    if (out_onset_ms == nullptr || out_onset_count == nullptr) {
        zero_doubles(out_onset_ms, max_onsets, out_onset_count);
        return DHADAK_STATUS_INVALID_ARG;
    }
    std::vector<dhadak_hop_features_t> hops;
    const dhadak_status_t status =
        extract_hop_features_internal(samples, count, sample_rate_hz, hop_ms, hops, nullptr);
    if (status != DHADAK_STATUS_OK) {
        zero_doubles(out_onset_ms, max_onsets, out_onset_count);
        return status;
    }
    size_t found = 0U;
    for (const auto& hop : hops) {
        if (hop.is_onset != 0) {
            ++found;
        }
    }
    if (found > max_onsets) {
        zero_doubles(out_onset_ms, max_onsets, out_onset_count);
        return DHADAK_STATUS_BUFFER_FULL;
    }
    size_t write_idx = 0U;
    for (const auto& hop : hops) {
        if (hop.is_onset != 0) {
            out_onset_ms[write_idx++] = hop.timestamp_ms;
        }
    }
    *out_onset_count = write_idx;
    return DHADAK_STATUS_OK;
}

}  // namespace dhadak::dsp
