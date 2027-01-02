"""Unit tests for the U3 streaming DSP, health gate, click cancel, and string check facade."""

from __future__ import annotations

import ctypes
import math
import random
from array import array

import pytest

import dhadak
from dhadak.audio_capture import DhadakAudioError, DhadakStatus
from dhadak.dsp import (
    DSP_CHROMA_BINS,
    DSP_CLICK_FILTER_TAPS,
    DSP_DEFAULT_HOP_MS,
    DSP_MAX_HOP_MS,
    DSP_MIN_HOP_MS,
    DSP_STRING_CHECK_MIN_SAMPLES,
    DSP_WINDOW_SIZE,
    AbstainReason,
    Articulation,
    SlotAbstainReason,
    _CBarHealth,
    _CClickCancelStats,
    _CHopFeatures,
    _CSlotHealth,
    _CStringCheckResult,
    abstain_reason_message,
    articulation_message,
    cancel_clicks,
    check_string,
    detect_onsets,
    evaluate_bar_health,
    evaluate_slot_health,
    expected_hop_count,
    extract_hop_features,
    slot_abstain_reason_message,
)
from dhadak.instrument_profile import get_seed_profile
from tests.fixtures.audio_synth import (
    _radix2_fft_inplace,
    add_fft_pink_noise,
    add_pink_noise,
    generate_cough_knock_burst,
    generate_metronome_click_track,
    generate_reverberant_bar,
    generate_speech_bleed_burst,
    generate_string_pluck,
    generate_strum_bar,
)

_EM_FREQS = (82.41, 123.47, 164.81, 196.00, 246.94, 329.63)
_FOUR_BEATS = (0.20, 0.65, 1.10, 1.55)
_FOUR_DIRS = ("D", "U", "D", "U")


def _midi_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _mix_arrays(a: array, b: array, *, gain_b: float = 1.0, delay_samples: int = 0) -> array:
    out = array("f", a)
    for i in range(delay_samples, len(out)):
        src_idx = i - delay_samples
        if src_idx >= len(b):
            break
        out[i] = max(-1.0, min(1.0, out[i] + gain_b * b[src_idx]))
    return out


def _rms_slice(samples: array, start: int, end: int) -> float:
    window = samples[start:end]
    return math.sqrt(sum(x * x for x in window) / max(1, len(window)))


def _butter4_lp(samples: array, cutoff_hz: float, sample_rate: int = 48_000) -> array:
    buf = [float(x) for x in samples]
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cw = math.cos(w0)
    sw = math.sin(w0)
    for q in (0.541196100146197, 1.3065629648763766):
        alpha = sw / (2.0 * q)
        a0 = 1.0 + alpha
        b0 = ((1.0 - cw) * 0.5) / a0
        b1 = (1.0 - cw) / a0
        b2 = b0
        a1 = (-2.0 * cw) / a0
        a2 = (1.0 - alpha) / a0
        x1 = x2 = y1 = y2 = 0.0
        for i, x in enumerate(buf):
            y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2, x1 = x1, x
            y2, y1 = y1, y
            buf[i] = y
    return array("f", buf)


def _brickwall_lp(samples: array, cutoff_hz: float, sample_rate: int = 48_000) -> array:
    fft_n = 4096
    hop = 2048
    win = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / fft_n) for i in range(fft_n)]
    n = len(samples)
    acc = [0.0] * (n + fft_n)
    max_bin = int(cutoff_hz * fft_n / sample_rate)
    for start in range(0, n, hop):
        re = [0.0] * fft_n
        im = [0.0] * fft_n
        for i in range(fft_n):
            src_i = start + i
            re[i] = (float(samples[src_i]) if src_i < n else 0.0) * win[i]
        _radix2_fft_inplace(re, im, inverse=False)
        for k in range(max_bin + 1, fft_n - max_bin):
            re[k] = 0.0
            im[k] = 0.0
        _radix2_fft_inplace(re, im, inverse=True)
        for i in range(fft_n):
            acc[start + i] += re[i]
    return array("f", acc[:n])


def _mix_noise_at_snr(dry: array, noise: array, snr_db: float, *, dither_amp: float = 0.0) -> array:
    dry_rms = _rms_slice(dry, 0, len(dry))
    noise_rms = _rms_slice(noise, 0, len(noise))
    gain = (dry_rms / (10.0 ** (snr_db / 20.0))) / max(1e-18, noise_rms)
    rng = random.Random(909)
    out = array("f", [0.0]) * len(dry)
    for i in range(len(dry)):
        d = rng.uniform(-dither_amp, dither_amp) if dither_amp > 0.0 else 0.0
        out[i] = max(-1.0, min(1.0, dry[i] + gain * noise[i] + d))
    return out


@pytest.mark.unit
def test_u3_abi_layout_and_public_exports() -> None:
    assert ctypes.sizeof(_CHopFeatures) == 200
    assert _CHopFeatures.frame_index.offset == 0
    assert _CHopFeatures.timestamp_ms.offset == 8
    assert _CHopFeatures.rms_energy.offset == 16
    assert _CHopFeatures.rms_dbfs.offset == 24
    assert _CHopFeatures.peak_abs.offset == 32
    assert _CHopFeatures.onset_strength.offset == 40
    assert _CHopFeatures.spectral_flux.offset == 48
    assert _CHopFeatures.spectral_centroid_hz.offset == 56
    assert _CHopFeatures.spectral_tilt_db_oct.offset == 64
    assert _CHopFeatures.harmonic_chroma.offset == 72
    assert _CHopFeatures.decay_tau_ms_proxy.offset == 168
    assert _CHopFeatures.rattle_energy_2_6khz.offset == 176
    assert _CHopFeatures.snr_db_estimate.offset == 184
    assert _CHopFeatures.is_clipped.offset == 192
    assert _CHopFeatures.is_onset.offset == 196

    assert ctypes.sizeof(_CBarHealth) == 56
    assert _CBarHealth.abstain_reason.offset == 0
    assert _CBarHealth.clipping_flag.offset == 4
    assert _CBarHealth.snr_db.offset == 8
    assert _CBarHealth.rms_dbfs.offset == 16
    assert _CBarHealth.peak_abs.offset == 24
    assert _CBarHealth.rt60_proxy_ms.offset == 32
    assert _CBarHealth.tuning_offset_cents_max.offset == 40
    assert _CBarHealth.confidence.offset == 48

    assert ctypes.sizeof(_CSlotHealth) == 72
    assert _CSlotHealth.slot_abstain_reason.offset == 0
    assert _CSlotHealth.hop_count.offset == 4
    assert _CSlotHealth.slot_start_ms.offset == 8
    assert _CSlotHealth.slot_end_ms.offset == 16
    assert _CSlotHealth.rms_dbfs.offset == 24
    assert _CSlotHealth.snr_db.offset == 32
    assert _CSlotHealth.spectral_flatness.offset == 40
    assert _CSlotHealth.speech_band_ratio.offset == 48
    assert _CSlotHealth.chroma_stability.offset == 56
    assert _CSlotHealth.confidence.offset == 64

    assert ctypes.sizeof(_CClickCancelStats) == 24
    assert _CClickCancelStats.ref_energy_active.offset == 0
    assert _CClickCancelStats.filter_applied.offset == 4
    assert _CClickCancelStats.estimated_delay_ms.offset == 8
    assert _CClickCancelStats.estimated_reduction_db.offset == 16

    assert ctypes.sizeof(_CStringCheckResult) == 72
    assert _CStringCheckResult.classification.offset == 0
    assert _CStringCheckResult.abstain_reason.offset == 4
    assert _CStringCheckResult.expected_tau_ms.offset == 8
    assert _CStringCheckResult.measured_tau_ms.offset == 16
    assert _CStringCheckResult.decay_ratio.offset == 24
    assert _CStringCheckResult.rattle_ratio_2_6khz.offset == 32
    assert _CStringCheckResult.fundamental_salience.offset == 40
    assert _CStringCheckResult.upper_harmonic_ratio.offset == 48
    assert _CStringCheckResult.confidence.offset == 56
    assert _CStringCheckResult.matched_string_index.offset == 64
    assert _CStringCheckResult.reserved.offset == 68

    assert (DSP_WINDOW_SIZE, DSP_MIN_HOP_MS, DSP_DEFAULT_HOP_MS, DSP_MAX_HOP_MS) == (
        2048,
        20,
        20,
        50,
    )
    assert (DSP_CHROMA_BINS, DSP_STRING_CHECK_MIN_SAMPLES, DSP_CLICK_FILTER_TAPS) == (12, 6000, 48)
    expected_exports = {
        "AbstainReason",
        "Articulation",
        "BarHealthResult",
        "ClickCancelResult",
        "DSP_CHROMA_BINS",
        "DSP_CLICK_FILTER_TAPS",
        "DSP_DEFAULT_HOP_MS",
        "DSP_MAX_HOP_MS",
        "DSP_MIN_HOP_MS",
        "DSP_STRING_CHECK_MIN_SAMPLES",
        "DSP_WINDOW_SIZE",
        "HopFeatures",
        "SlotAbstainReason",
        "SlotHealthResult",
        "StringCheckResult",
        "abstain_reason_message",
        "articulation_message",
        "cancel_clicks",
        "check_string",
        "detect_onsets",
        "evaluate_bar_health",
        "evaluate_slot_health",
        "expected_hop_count",
        "extract_hop_features",
        "slot_abstain_reason_message",
    }
    assert expected_exports.issubset(set(dhadak.__all__))
    assert SlotAbstainReason.SLOT_LOW_CONFIDENCE == 3


@pytest.mark.unit
def test_u3_validation_and_zero_capacity_paths() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    short = array("f", [0.0]) * 512
    long_sig = generate_string_pluck(110.0, 0.25, seed=1)

    assert expected_hop_count(0) == 0
    assert expected_hop_count(2047, 20) == 0
    assert expected_hop_count(96_000, 20) == 98
    assert extract_hop_features(short, hop_ms=20) == ()
    assert detect_onsets(short, hop_ms=20) == ()

    with pytest.raises(TypeError):
        extract_hop_features(long_sig, hop_ms=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extract_hop_features(long_sig, hop_ms=19)
    with pytest.raises(ValueError):
        extract_hop_features(long_sig, hop_ms=51)
    with pytest.raises(ValueError):
        evaluate_bar_health(long_sig, tuning_offset_cents_max=-0.1)
    with pytest.raises(ValueError):
        evaluate_bar_health(long_sig, tuning_offset_cents_max=float("nan"))
    with pytest.raises(ValueError):
        evaluate_slot_health(long_sig, -1.0, 100.0)
    with pytest.raises(ValueError):
        evaluate_slot_health(long_sig, 100.0, 100.0)
    with pytest.raises(ValueError):
        evaluate_slot_health(long_sig, 100.0, float("inf"))
    with pytest.raises(ValueError):
        cancel_clicks(long_sig, long_sig, delay_samples=-2)
    with pytest.raises(TypeError):
        check_string(long_sig, "not-a-profile", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_string(long_sig, guitar, -2)
    with pytest.raises(ValueError):
        check_string(long_sig, guitar, 6)
    with pytest.raises(TypeError):
        abstain_reason_message(True)

    with pytest.raises(DhadakAudioError) as exc_sr:
        evaluate_bar_health(long_sig, sample_rate_hz=44_100)
    assert exc_sr.value.status == DhadakStatus.UNSUPPORTED_SAMPLE_RATE

    bad_nan = array("f", long_sig)
    bad_nan[-1] = float("nan")
    with pytest.raises(DhadakAudioError) as exc_nan:
        extract_hop_features(bad_nan)
    assert exc_nan.value.status == DhadakStatus.INVALID_ARG

    with pytest.raises(DhadakAudioError) as exc_empty:
        cancel_clicks(array("f"), array("f"))
    assert exc_empty.value.status == DhadakStatus.INVALID_ARG

    for code in AbstainReason:
        assert abstain_reason_message(code)
    assert abstain_reason_message(999) == "unknown abstain reason"
    for code in SlotAbstainReason:
        assert slot_abstain_reason_message(code)
    assert slot_abstain_reason_message(-5) == "unknown slot abstain reason"
    for code in Articulation:
        assert articulation_message(code)
    assert articulation_message(77) == "unknown articulation"


@pytest.mark.unit
def test_u3_features_and_five_seed_onset_mae() -> None:
    bar = generate_strum_bar(_EM_FREQS, _FOUR_BEATS, _FOUR_DIRS, duration_s=2.0, seed=10)
    hops = extract_hop_features(bar, hop_ms=20)
    assert len(hops) == expected_hop_count(len(bar), 20)
    assert all(len(h.harmonic_chroma) == 12 for h in hops)
    assert any(h.is_onset for h in hops)
    assert any(h.spectral_centroid_hz > 100.0 for h in hops)
    assert any(h.decay_tau_ms_proxy > 0.0 for h in hops)

    err_20_clean: list[float] = []
    err_20_noisy: list[float] = []
    err_25_clean: list[float] = []
    for seed in range(5):
        var_beats = tuple(b + 0.004 * seed for b in _FOUR_BEATS)
        var_bar = generate_strum_bar(
            _EM_FREQS, var_beats, _FOUR_DIRS, duration_s=2.0, seed=10 + seed
        )
        on20 = detect_onsets(var_bar, hop_ms=20)
        assert len(on20) == 4
        err_20_clean.extend(abs(o - b * 1000.0) for o, b in zip(on20, var_beats, strict=True))

        noisy = generate_strum_bar(
            _EM_FREQS, var_beats, _FOUR_DIRS, duration_s=2.0, noise_snr_db=15.0, seed=20 + seed
        )
        on20n = detect_onsets(noisy, hop_ms=20)
        assert len(on20n) == 4
        err_20_noisy.extend(abs(o - b * 1000.0) for o, b in zip(on20n, var_beats, strict=True))

        on25 = detect_onsets(var_bar, hop_ms=25)
        assert len(on25) == 4
        err_25_clean.extend(abs(o - b * 1000.0) for o, b in zip(on25, var_beats, strict=True))

    assert sum(err_20_clean) / len(err_20_clean) <= 25.0
    assert sum(err_20_noisy) / len(err_20_noisy) <= 25.0
    assert sum(err_25_clean) / len(err_25_clean) <= 25.0


@pytest.mark.unit
def test_u3_large_hop_boundary_no_heap_overread() -> None:
    # Regression guard for Pass 1 Blocker: hop_ms in [43, 50] has hop_samples (2064..2400) > 2048.
    for hop_ms in (43, 50):
        zero_min = array("f", [0.0]) * 2048
        hops_min = extract_hop_features(zero_min, hop_ms=hop_ms)
        assert len(hops_min) == 1
        assert hops_min[0].rms_energy == 0.0
        assert hops_min[0].peak_abs == 0.0
        assert hops_min[0].is_clipped is False
        assert detect_onsets(zero_min, hop_ms=hop_ms) == ()
        assert evaluate_bar_health(zero_min, hop_ms=hop_ms).abstain_reason == AbstainReason.SILENT
        assert (
            evaluate_slot_health(zero_min, 0.0, 200.0, hop_ms=hop_ms).slot_abstain_reason
            == SlotAbstainReason.SLOT_LOW_CONFIDENCE
        )

        zero_tail = array("f", [0.0]) * 47_800
        hops_tail = extract_hop_features(zero_tail, hop_ms=hop_ms)
        assert len(hops_tail) == expected_hop_count(len(zero_tail), hop_ms)
        assert hops_tail[-1].rms_energy == 0.0
        assert hops_tail[-1].peak_abs == 0.0
        assert hops_tail[-1].is_clipped is False
        assert detect_onsets(zero_tail, hop_ms=hop_ms) == ()
        assert evaluate_bar_health(zero_tail, hop_ms=hop_ms).abstain_reason == AbstainReason.SILENT
        assert (
            evaluate_slot_health(zero_tail, 0.0, 1000.0, hop_ms=hop_ms).slot_abstain_reason
            == SlotAbstainReason.SLOT_LOW_CONFIDENCE
        )


@pytest.mark.unit
def test_u3_bar_health_reverb_scale_invariance_and_slot_health() -> None:
    dry_bar = generate_strum_bar(_EM_FREQS, _FOUR_BEATS, _FOUR_DIRS, duration_s=2.0, seed=4)
    clean_res = evaluate_bar_health(dry_bar)
    assert clean_res.abstain_reason == AbstainReason.NONE
    assert clean_res.confidence > 0.5
    assert clean_res.rt60_proxy_ms <= 450.0

    # Dry + Kellet pink & FFT pink remain NONE (zero false HIGH_REVERB).
    pink_bar = add_pink_noise(dry_bar, 15.0, seed=5)
    assert evaluate_bar_health(pink_bar).abstain_reason == AbstainReason.NONE
    fft_pink_bar = add_fft_pink_noise(dry_bar, 15.0, seed=6)
    assert evaluate_bar_health(fft_pink_bar).abstain_reason == AbstainReason.NONE

    # Quiet mic gain=0.3 preserves dry classification.
    quiet_pink = array("f", [s * 0.3 for s in pink_bar])
    assert evaluate_bar_health(quiet_pink).abstain_reason == AbstainReason.NONE

    # Sub-band Rayleigh SNR separates >= 12 dB white/pink (NONE) from 5 & 8 dB (LOW_SNR / slot).
    for snr_db in (12.0, 15.0):
        w_ok = generate_strum_bar(
            _EM_FREQS, _FOUR_BEATS, _FOUR_DIRS, duration_s=2.0, noise_snr_db=snr_db, seed=4
        )
        assert evaluate_bar_health(w_ok).abstain_reason == AbstainReason.NONE
        assert evaluate_slot_health(w_ok, 200.0, 600.0).slot_abstain_reason == (
            SlotAbstainReason.NONE
        )
        kp_ok = add_pink_noise(dry_bar, snr_db, seed=5)
        assert evaluate_bar_health(kp_ok).abstain_reason == AbstainReason.NONE
        assert evaluate_slot_health(kp_ok, 200.0, 600.0).slot_abstain_reason == (
            SlotAbstainReason.NONE
        )
        fp_ok = add_fft_pink_noise(dry_bar, snr_db, seed=6)
        assert evaluate_bar_health(fp_ok).abstain_reason == AbstainReason.NONE
        assert evaluate_slot_health(fp_ok, 200.0, 600.0).slot_abstain_reason == (
            SlotAbstainReason.NONE
        )
    for snr_db in (5.0, 8.0):
        w_lo = generate_strum_bar(
            _EM_FREQS, _FOUR_BEATS, _FOUR_DIRS, duration_s=2.0, noise_snr_db=snr_db, seed=4
        )
        assert evaluate_bar_health(w_lo).abstain_reason == AbstainReason.LOW_SNR
        assert evaluate_slot_health(w_lo, 200.0, 600.0).slot_abstain_reason == (
            SlotAbstainReason.SLOT_LOW_CONFIDENCE
        )
        kp_lo = add_pink_noise(dry_bar, snr_db, seed=5)
        assert evaluate_bar_health(kp_lo).abstain_reason == AbstainReason.LOW_SNR
        assert evaluate_slot_health(kp_lo, 200.0, 600.0).slot_abstain_reason == (
            SlotAbstainReason.SLOT_LOW_CONFIDENCE
        )
        fp_lo = add_fft_pink_noise(dry_bar, snr_db, seed=6)
        assert evaluate_bar_health(fp_lo).abstain_reason == AbstainReason.LOW_SNR
        assert evaluate_slot_health(fp_lo, 200.0, 600.0).slot_abstain_reason == (
            SlotAbstainReason.SLOT_LOW_CONFIDENCE
        )

    # Band-limited and dithered 5 dB colored/white noise must report LOW_SNR (no OLS fail-open),
    # while dry LP guitar remains NONE.
    dry_lp75 = _butter4_lp(dry_bar, 7500.0)
    assert evaluate_bar_health(dry_lp75).abstain_reason == AbstainReason.NONE
    raw_pink = add_pink_noise(array("f", [0.0]) * len(dry_bar), 0.0, seed=5)
    rng_w = random.Random(6)
    raw_white = array("f", [rng_w.gauss(0.0, 1.0) for _ in range(len(dry_bar))])
    for noise_lp in (
        _butter4_lp(raw_pink, 7500.0),
        _brickwall_lp(raw_pink, 10_000.0),
        _brickwall_lp(raw_white, 5500.0),
    ):
        for dither in (0.0, 1e-7):
            noisy_bl = _mix_noise_at_snr(dry_bar, noise_lp, 5.0, dither_amp=dither)
            bl_res = evaluate_bar_health(noisy_bl)
            assert bl_res.abstain_reason == AbstainReason.LOW_SNR
            assert bl_res.snr_db < 10.0

    # Pure 1/f^2 brown noise (cumulative white sum) must also report LOW_SNR.
    rng_b = random.Random(17)
    brown_acc = 0.0
    brown_raw = array("f", [0.0]) * len(dry_bar)
    for i in range(len(dry_bar)):
        brown_acc = 0.999 * brown_acc + rng_b.gauss(0.0, 1.0)
        brown_raw[i] = brown_acc
    b_rms = math.sqrt(sum(s * s for s in brown_raw) / len(brown_raw))
    brown_bar = array("f", [max(-1.0, min(1.0, s * 0.2 / b_rms)) for s in brown_raw])
    brown_res = evaluate_bar_health(brown_bar)
    assert brown_res.abstain_reason == AbstainReason.LOW_SNR
    assert brown_res.snr_db < 10.0

    # Flat constant-amplitude sine exercises max_atk <= 1e-9 fail-closed-to-dry guard.
    flat_sine = array(
        "f", [0.4 * math.sin(2.0 * math.pi * 220.0 * i / 48_000.0) for i in range(48_000)]
    )
    assert evaluate_bar_health(flat_sine).abstain_reason == AbstainReason.NONE

    # Dry 0.35 s room vs reverberant 1.6 s dense & FDN rooms.
    rm035 = generate_reverberant_bar(dry_bar, 0.35, drr_db=3.0, mode="dense", seed=7)
    assert evaluate_bar_health(rm035).abstain_reason == AbstainReason.NONE
    wet_dense = generate_reverberant_bar(dry_bar, 1.6, drr_db=3.0, mode="dense", seed=7)
    wet_dense_res = evaluate_bar_health(wet_dense)
    assert wet_dense_res.abstain_reason == AbstainReason.HIGH_REVERB
    assert wet_dense_res.rt60_proxy_ms > 650.0
    wet_fdn = generate_reverberant_bar(dry_bar, 1.6, drr_db=3.0, mode="fdn", seed=7)
    assert evaluate_bar_health(wet_fdn).abstain_reason == AbstainReason.HIGH_REVERB

    # Precedence: SILENT -> CLIPPING -> LOW_SNR -> DETUNED.
    assert evaluate_bar_health(array("f", [0.0]) * 48_000).abstain_reason == AbstainReason.SILENT
    clipped = generate_strum_bar(_EM_FREQS, _FOUR_BEATS, _FOUR_DIRS, clip=True, seed=4)
    assert evaluate_bar_health(clipped).abstain_reason == AbstainReason.CLIPPING
    noisy_5db = generate_strum_bar(
        _EM_FREQS, _FOUR_BEATS, _FOUR_DIRS, duration_s=2.0, noise_snr_db=5.0, seed=4
    )
    low_snr_res = evaluate_bar_health(noisy_5db)
    assert low_snr_res.abstain_reason == AbstainReason.LOW_SNR
    assert low_snr_res.snr_db < 10.0
    assert evaluate_bar_health(dry_bar, tuning_offset_cents_max=20.0).abstain_reason == (
        AbstainReason.NONE
    )
    assert evaluate_bar_health(dry_bar, tuning_offset_cents_max=20.1).abstain_reason == (
        AbstainReason.DETUNED
    )

    # Slot health: clean, cough/knock burst, speech bleed, silent slot, and empty slot.
    assert evaluate_slot_health(dry_bar, 200.0, 600.0).slot_abstain_reason == SlotAbstainReason.NONE
    cough = generate_cough_knock_burst(2.0, burst_start_s=1.10, burst_dur_s=0.08, seed=12)
    with_cough = _mix_arrays(dry_bar, cough)
    assert (
        evaluate_slot_health(with_cough, 1050.0, 1450.0).slot_abstain_reason
        == SlotAbstainReason.TRANSIENT_NOISE
    )
    speech = generate_speech_bleed_burst(0.5, seed=15)
    assert (
        evaluate_slot_health(speech, 50.0, 450.0).slot_abstain_reason
        == SlotAbstainReason.SPEECH_BLEED
    )
    silent_slot = evaluate_slot_health(array("f", [0.0]) * 48_000, 100.0, 400.0)
    assert silent_slot.slot_abstain_reason == SlotAbstainReason.SLOT_LOW_CONFIDENCE
    assert silent_slot.hop_count > 0
    empty_slot = evaluate_slot_health(dry_bar, 5000.0, 5500.0)
    assert empty_slot.slot_abstain_reason == SlotAbstainReason.SLOT_LOW_CONFIDENCE
    assert empty_slot.hop_count == 0 and empty_slot.rms_dbfs == 0.0


@pytest.mark.unit
def test_u3_click_cancel_true_and_false_positive_guards() -> None:
    guitar = generate_strum_bar(_EM_FREQS, (0.20, 0.70, 1.20, 1.70), _FOUR_DIRS, duration_s=2.2)

    # 4-click and 2-click cancel >= 15 dB residual click energy; soft 0.15 click buried beneath
    # loud guitar cancels >= 12 dB (ridge + guitar bleed floor) with < 0.5 dB sustain change.
    for times, amp, gain_b, min_red_db in (
        ((0.10, 0.60, 1.10, 1.60), 0.85, 0.55, 15.0),
        ((0.10, 1.10), 0.85, 0.55, 15.0),
        ((0.10, 0.60, 1.10, 1.60), 0.15, 1.0, 12.0),
        ((0.10, 0.60, 1.10, 1.60), 0.85, 0.15, 12.0),
    ):
        ref = generate_metronome_click_track(times, duration_s=2.2, amplitude=amp)
        mic = _mix_arrays(guitar, ref, gain_b=gain_b, delay_samples=1200)
        res = cancel_clicks(mic, ref)
        assert res.ref_energy_active is True
        assert res.filter_applied is True
        assert res.estimated_reduction_db > 0.0
        e_before = 0.0
        e_after = 0.0
        for t0 in times:
            start_i = int(round(t0 * 48_000.0)) + 1200
            for i in range(start_i, min(len(guitar), start_i + 576)):
                e_before += (mic[i] - guitar[i]) ** 2
                e_after += (res.samples[i] - guitar[i]) ** 2
        true_red_db = 10.0 * math.log10(e_before / max(1e-18, e_after))
        assert true_red_db >= min_red_db
        # Guitar component inside active overlapping click windows stays within < 0.5 dB.
        for t0 in times:
            start_i = int(round(t0 * 48_000.0)) + 1200
            end_i = min(len(guitar), start_i + 576)
            guitar_rms = _rms_slice(guitar, start_i, end_i)
            out_rms = _rms_slice(res.samples, start_i, end_i)
            if guitar_rms > 1e-3:
                assert abs(20.0 * math.log10(max(1e-12, out_rms) / guitar_rms)) < 0.5

    # Classical nylon E2 sustain (tau ~ 1111 ms) overlapping 4 clicks at 120 BPM (period > 300 ms
    # auto-align search window) stays preserved (< 0.5 dB active-window delta, < 5% tau shift).
    nylon = get_seed_profile("guitar_classical_nylon")
    nylon_e2 = generate_string_pluck(_midi_freq(40), 2.2, mode="clean", decay_rate=0.9, seed=17)
    nylon_times = (0.10, 0.60, 1.10, 1.60)
    nylon_ref = generate_metronome_click_track(nylon_times, duration_s=2.2, amplitude=0.85)
    nylon_mic = _mix_arrays(nylon_e2, nylon_ref, gain_b=0.5, delay_samples=1200)
    nylon_res = cancel_clicks(nylon_mic, nylon_ref)
    assert nylon_res.filter_applied is True
    ne_before = 0.0
    ne_after = 0.0
    for t0 in nylon_times:
        start_i = int(round(t0 * 48_000.0)) + 1200
        end_i = min(len(nylon_e2), start_i + 576)
        for i in range(start_i, end_i):
            ne_before += (nylon_mic[i] - nylon_e2[i]) ** 2
            ne_after += (nylon_res.samples[i] - nylon_e2[i]) ** 2
        g_rms = _rms_slice(nylon_e2, start_i, end_i)
        c_rms = _rms_slice(nylon_res.samples, start_i, end_i)
        assert abs(20.0 * math.log10(max(1e-12, c_rms) / max(1e-12, g_rms))) < 0.5
    assert 10.0 * math.log10(ne_before / max(1e-18, ne_after)) >= 15.0
    clean_chk = check_string(nylon_e2, nylon, 0)
    cancel_chk = check_string(nylon_res.samples, nylon, 0)
    assert clean_chk.classification == Articulation.CLEAN
    assert cancel_chk.classification == Articulation.CLEAN
    assert (
        abs(cancel_chk.measured_tau_ms - clean_chk.measured_tau_ms) / clean_chk.measured_tau_ms
        < 0.05
    )

    # Quiet click bleed (gain=0.15) cancels cleanly when loopback delay is known explicitly.
    quiet_ref = generate_metronome_click_track((0.10, 0.60, 1.10, 1.60), duration_s=2.2)
    quiet_mic = _mix_arrays(guitar, quiet_ref, gain_b=0.15, delay_samples=1200)
    quiet_res = cancel_clicks(quiet_mic, quiet_ref, delay_samples=1200)
    assert quiet_res.filter_applied is True and quiet_res.estimated_reduction_db > 0.0
    q_before = 0.0
    q_after = 0.0
    for t0 in (0.10, 0.60, 1.10, 1.60):
        start_i = int(round(t0 * 48_000.0)) + 1200
        for i in range(start_i, min(len(guitar), start_i + 576)):
            q_before += (quiet_mic[i] - guitar[i]) ** 2
            q_after += (quiet_res.samples[i] - guitar[i]) ** 2
    assert 10.0 * math.log10(q_before / max(1e-18, q_after)) >= 12.0
    q_tail_before = _rms_slice(quiet_mic, 40_000, 48_000)
    q_tail_after = _rms_slice(quiet_res.samples, 40_000, 48_000)
    assert abs(20.0 * math.log10(max(1e-12, q_tail_after) / max(1e-12, q_tail_before))) < 0.5

    # Dense continuous backing-track sine guard exits early without O(M*L^2) fitting.
    dense_sine = array(
        "f", [0.4 * math.sin(2.0 * math.pi * 220.0 * i / 48_000.0) for i in range(24_000)]
    )
    dense_res = cancel_clicks(dense_sine, dense_sine)
    assert dense_res.ref_energy_active is True and dense_res.filter_applied is False

    # 1-click (M=622 samples) cancels cleanly.
    ref1 = generate_metronome_click_track((0.10,), duration_s=1.0)
    mic1 = _mix_arrays(array("f", [0.0]) * 48_000, ref1, gain_b=0.5, delay_samples=480)
    res1 = cancel_clicks(mic1, ref1, delay_samples=480)
    assert res1.filter_applied is True and res1.estimated_reduction_db >= 15.0

    # False-positive guards: impulse (M=48 <= 192), short ref (M=197), short click50 vs Em,
    # and uncorrelated pink noise vs Em.
    impulse_ref = array("f", [0.0]) * 4096
    impulse_ref[200] = 0.8
    assert cancel_clicks(guitar[:4096], impulse_ref, delay_samples=0).filter_applied is False
    short_ref = array("f", [0.0]) * 4096
    for i in range(150):
        short_ref[200 + i] = 0.5
    assert cancel_clicks(guitar[:4096], short_ref, delay_samples=0).filter_applied is False
    click50_ref = generate_metronome_click_track(
        (0.10,), duration_s=2.2, click_dur_s=0.001, decay_tau_s=0.001
    )
    assert cancel_clicks(guitar, click50_ref).filter_applied is False
    pink_ref = add_pink_noise(array("f", [0.0]) * len(guitar), 0.0, seed=707)
    assert cancel_clicks(guitar, pink_ref, delay_samples=0).filter_applied is False

    # Non-multiple-of-4 ultra-narrow spike clicks (delay=1202) and 24 kHz Nyquist bursts
    # (delay=1201) must not alias past coarse lag stepping.
    spike_ref = array("f", [0.0]) * len(guitar)
    for t0 in (0.10, 0.45, 0.80, 1.15, 1.50):
        spike_ref[int(round(t0 * 48_000.0))] = 0.85
    spike_mic = _mix_arrays(guitar, spike_ref, gain_b=0.55, delay_samples=1202)
    assert cancel_clicks(spike_mic, spike_ref).filter_applied is True

    nyq_ref = array("f", [0.0]) * len(guitar)
    for t0 in (0.10, 0.60, 1.10, 1.60):
        base = int(round(t0 * 48_000.0))
        for k in range(16):
            nyq_ref[base + k] = 0.85 if (k % 2 == 0) else -0.85
    nyq_mic = _mix_arrays(guitar, nyq_ref, gain_b=0.55, delay_samples=1201)
    assert cancel_clicks(nyq_mic, nyq_ref).filter_applied is True

    # Non-periodic 12 kHz Hann clicks (64 samples = 1.33 ms) at delay=1201 recover exact
    # 25.021 ms lag without aliasing.
    hann_ref = array("f", [0.0]) * 48_000
    for t0 in (0.10, 0.37, 0.69, 0.91):
        base = int(round(t0 * 48_000.0))
        for k in range(64):
            win = 0.5 - 0.5 * math.cos(2.0 * math.pi * k / 63.0)
            hann_ref[base + k] = 0.8 * math.sin(2.0 * math.pi * 12_000.0 * k / 48_000.0) * win
    hann_mic = _mix_arrays(array("f", [0.0]) * 48_000, hann_ref, gain_b=0.5, delay_samples=1201)
    hann_res = cancel_clicks(hann_mic, hann_ref)
    assert hann_res.filter_applied is True
    assert abs(hann_res.estimated_delay_ms - (1201.0 / 48.0)) <= 0.5
    assert hann_res.estimated_reduction_db >= 15.0

    # Loud beat-0 1200 Hz transient distractor at lag=7200 must not hide the valid 4-click track
    # (gain=0.15, delay=1200) during auto-align.
    dist_ref = generate_metronome_click_track((0.10, 0.60, 1.10, 1.60), duration_s=2.2)
    dist_mic = _mix_arrays(guitar, dist_ref, gain_b=0.15, delay_samples=1200)
    dist_off = int(round(0.10 * 48_000.0)) + 7200
    for k in range(576):
        dt = k / 48_000.0
        burst = 0.9 * math.sin(2.0 * math.pi * 1200.0 * dt) * math.exp(-dt / 0.004)
        dist_mic[dist_off + k] = max(-1.0, min(1.0, dist_mic[dist_off + k] + burst))
    dist_res = cancel_clicks(dist_mic, dist_ref)
    assert dist_res.filter_applied is True
    assert abs(dist_res.estimated_delay_ms - 25.0) <= 1.0
    de_before = 0.0
    de_after = 0.0
    for t0 in (0.10, 0.60, 1.10, 1.60):
        start_i = int(round(t0 * 48_000.0)) + 1200
        for i in range(start_i, min(len(guitar), start_i + 576)):
            de_before += (dist_mic[i] - guitar[i]) ** 2
            de_after += (dist_res.samples[i] - guitar[i]) ** 2
    assert 10.0 * math.log10(de_before / max(1e-18, de_after)) >= 12.0


@pytest.mark.unit
def test_u3_check_string_all_strings_buzz_dead_and_abstain() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    high_g = get_seed_profile("uke_concert_high_g_reentrant")

    # Clean all 6 guitar strings + 3 non-overlapping uke strings + missing fundamental + noisy E2.
    for idx, midi in enumerate(guitar.midi_tuning):
        sig = generate_string_pluck(_midi_freq(midi), 0.4, mode="clean", seed=50 + idx)
        res = check_string(sig, guitar, idx)
        assert res.classification == Articulation.CLEAN
        assert res.abstain_reason == AbstainReason.NONE

    for idx, midi in enumerate(high_g.midi_tuning):
        sig = generate_string_pluck(_midi_freq(midi), 0.4, mode="clean", seed=80 + idx)
        assert check_string(sig, high_g, idx).classification == Articulation.CLEAN

    miss_e2 = generate_string_pluck(_midi_freq(40), 0.4, missing_fundamental=True, seed=99)
    assert check_string(miss_e2, guitar, 0).classification == Articulation.CLEAN
    # Optional string_index=-1 auto-match resolves missing-fundamental E2 and buzzing B3.
    auto_miss = check_string(miss_e2, guitar)
    assert auto_miss.classification == Articulation.CLEAN
    assert auto_miss.expected_tau_ms == guitar.decay_tau_ms[0]
    assert auto_miss.matched_string_index == 0

    # Wrong-string / octave / harmonic pitches (E3, B3, E4, G#4) abstain when checking E2 (0).
    for wrong_midi in (52, 59, 64, 68):
        wrong_sig = generate_string_pluck(_midi_freq(wrong_midi), 0.4, mode="clean", seed=91)
        wrong_res = check_string(wrong_sig, guitar, string_index=0)
        assert wrong_res.classification == Articulation.ABSTAIN
        assert wrong_res.abstain_reason == AbstainReason.LOW_CONFIDENCE
        assert wrong_res.expected_tau_ms == guitar.decay_tau_ms[0]
        assert wrong_res.measured_tau_ms == 0.0 and wrong_res.confidence == 0.0
        assert wrong_res.matched_string_index == -1

    noisy_e2 = add_pink_noise(
        generate_string_pluck(_midi_freq(40), 0.4, mode="clean", seed=98), 15.0, seed=98
    )
    assert check_string(noisy_e2, guitar, 0).classification == Articulation.CLEAN

    # BUZZ across non-colliding guitar strings + B3 (buzz_tone_hz=2850) + uke G4.
    for idx in (0, 1, 2, 3, 5):
        sig = generate_string_pluck(
            _midi_freq(guitar.midi_tuning[idx]), 0.4, mode="buzz", seed=120 + idx
        )
        res = check_string(sig, guitar, idx)
        assert res.classification == Articulation.BUZZ
        assert res.rattle_ratio_2_6khz >= 0.015

    b3_buzz = generate_string_pluck(_midi_freq(59), 0.4, mode="buzz", buzz_tone_hz=2850.0, seed=130)
    assert check_string(b3_buzz, guitar, 4).classification == Articulation.BUZZ
    e4_buzz = generate_string_pluck(_midi_freq(64), 0.4, mode="buzz", seed=47)
    e4_auto = check_string(e4_buzz, guitar, -1)
    assert e4_auto.classification == Articulation.BUZZ and e4_auto.matched_string_index == 5
    uke_buzz = generate_string_pluck(_midi_freq(67), 0.4, mode="buzz", seed=131)
    assert check_string(uke_buzz, high_g, 0).classification == Articulation.BUZZ

    # DEAD (fast decay, intermediate decay < 120 ms, and missing upper harmonics) + ABSTAIN paths.
    nylon = get_seed_profile("guitar_classical_nylon")
    dead_e2 = generate_string_pluck(_midi_freq(40), 0.4, mode="dead", seed=140)
    assert check_string(dead_e2, guitar, 0).classification == Articulation.DEAD

    inter_dead = generate_string_pluck(_midi_freq(40), 0.4, mode="clean", decay_rate=10.0, seed=141)
    inter_res = check_string(inter_dead, nylon, 0)
    assert inter_res.classification == Articulation.DEAD
    assert 0.08 <= inter_res.decay_ratio < 0.25 and inter_res.measured_tau_ms < 120.0

    pure_f0 = array(
        "f",
        [
            0.7
            * math.sin(2.0 * math.pi * _midi_freq(40) * (i / 48_000.0))
            * math.exp(-2.0 * (i / 48_000.0))
            for i in range(19_200)
        ],
    )
    miss_harm_res = check_string(pure_f0, guitar, 0)
    assert miss_harm_res.classification == Articulation.DEAD
    assert miss_harm_res.upper_harmonic_ratio < 0.04 and miss_harm_res.decay_ratio < 0.55

    sil_res = check_string(array("f", [0.0]) * 12_000, guitar, 0)
    assert sil_res.classification == Articulation.ABSTAIN
    assert sil_res.abstain_reason == AbstainReason.SILENT
    assert sil_res.expected_tau_ms == guitar.decay_tau_ms[0]
    assert sil_res.measured_tau_ms == 0.0 and sil_res.confidence == 0.0

    clip_res = check_string(array("f", [0.999]) * 12_000, guitar, 0)
    assert clip_res.classification == Articulation.ABSTAIN
    assert clip_res.abstain_reason == AbstainReason.CLIPPING
    assert clip_res.expected_tau_ms == guitar.decay_tau_ms[0] and clip_res.confidence == 0.0

    white_noise = generate_cough_knock_burst(0.4, burst_start_s=0.0, burst_dur_s=0.4, seed=142)
    snr_res = check_string(white_noise, guitar, 0)
    assert snr_res.classification == Articulation.ABSTAIN
    assert snr_res.abstain_reason == AbstainReason.LOW_SNR
    assert snr_res.expected_tau_ms == guitar.decay_tau_ms[0] and snr_res.confidence == 0.0

    wrong_pitch = generate_string_pluck(_midi_freq(73), 0.4, mode="clean", seed=143)
    conf_res = check_string(wrong_pitch, guitar, 0)
    assert conf_res.classification == Articulation.ABSTAIN
    assert conf_res.abstain_reason == AbstainReason.LOW_CONFIDENCE
    assert conf_res.expected_tau_ms == guitar.decay_tau_ms[0] and conf_res.confidence == 0.0
