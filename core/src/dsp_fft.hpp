#ifndef DHADAK_DSP_FFT_HPP
#define DHADAK_DSP_FFT_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "dhadak/tutorcore.h"

namespace dhadak::dsp {

inline constexpr size_t kWindowSize = DHADAK_DSP_WINDOW_SIZE;
inline constexpr size_t kHalfBins = kWindowSize / 2U + 1U;
inline constexpr double kSampleRateHz = static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
inline constexpr double kBinHz = kSampleRateHz / static_cast<double>(kWindowSize);
inline constexpr double kMinActiveRmsDbfs = -55.0;
inline constexpr double kRmsFloor = 1e-6;
inline constexpr double kMinRmsDbfs = -120.0;
inline constexpr double kPowerFloor = 1e-18;
inline constexpr double kClipThreshold = 0.995;
inline constexpr size_t kClipRunLength = 4U;
inline constexpr double kClipFractionThreshold = 0.002;
inline constexpr double kPi = 3.14159265358979323846;

inline constexpr size_t kBin65 = 3U;     // ceil(65.0 / 23.4375)
inline constexpr size_t kBin100 = 5U;    // ceil(100.0 / 23.4375)
inline constexpr size_t kBin300 = 13U;   // ceil(300.0 / 23.4375)
inline constexpr size_t kBin2000 = 86U;  // ceil(2000.0 / 23.4375)
inline constexpr size_t kBin3400 = 145U; // floor(3400.0 / 23.4375)
inline constexpr size_t kBin4200 = 179U; // floor(4200.0 / 23.4375)
inline constexpr size_t kBin6000 = 256U; // floor(6000.0 / 23.4375)
inline constexpr size_t kBin12000 = 512U; // floor(12000.0 / 23.4375)
inline constexpr size_t kBand65_6000Count = kBin6000 - kBin65 + 1U;
static_assert(
    kWindowSize == 2048U && DHADAK_NATIVE_SAMPLE_RATE_HZ == 48000U,
    "Hardcoded kBin* indices assume 2048-sample FFT at 48 kHz"
);

bool is_valid_hop_ms(uint32_t hop_ms) noexcept;
size_t expected_hop_count(size_t sample_count, uint32_t hop_ms) noexcept;

dhadak_status_t validate_audio_buffer(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    size_t min_count
) noexcept;

const std::array<double, kWindowSize>& hann_window() noexcept;
double hann_window_sum() noexcept;

void compute_fft_magnitude(
    const float* samples,
    size_t start,
    std::array<double, kWindowSize>& re,
    std::array<double, kWindowSize>& im,
    std::array<double, kHalfBins>& out_mag,
    std::array<double, kHalfBins>& out_power
) noexcept;

double compute_rms_dbfs(double rms) noexcept;
void compute_slice_stats(
    const float* samples,
    size_t start,
    size_t length,
    double& out_rms,
    double& out_dbfs,
    double& out_peak_abs,
    bool& out_clipped
) noexcept;
bool is_slice_clipped(const float* samples, size_t start, size_t length) noexcept;

double compute_spectral_flatness(
    std::span<const double> power,
    size_t lo_bin,
    size_t hi_bin
) noexcept;

double estimate_snr_db_rayleigh(
    std::span<const double> power,
    size_t lo_bin,
    size_t hi_bin,
    std::span<double> scratch
) noexcept;

double estimate_snr_db_subband_rayleigh(
    std::span<const double> power,
    std::span<double> scratch
) noexcept;

double median_inplace(std::span<double> values) noexcept;
double q25_inplace(std::span<double> values) noexcept;
double pct_idx_inplace(std::span<double> values, double frac) noexcept;
double cosine_similarity_12(
    const double a[DHADAK_DSP_CHROMA_BINS],
    const double b[DHADAK_DSP_CHROMA_BINS]
) noexcept;

}  // namespace dhadak::dsp

#endif  // DHADAK_DSP_FFT_HPP
