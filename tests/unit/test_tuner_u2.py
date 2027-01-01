"""Unit tests for the U2 missing-fundamental tuner facade and highpass_biquad fixture."""

from __future__ import annotations

import ctypes
import math
import random
from array import array

import pytest

import dhadak
from dhadak.audio_capture import DhadakAudioError, DhadakStatus, resolve_tutorcore_path
from dhadak.instrument_profile import get_seed_profile
from dhadak.tuner import (
    TUNER_MIN_SAMPLES,
    TunerAbstainReason,
    TuneResult,
    TunerStatus,
    _CTuneResult,
    detect_pitch,
    evaluate_tuning,
    tuner_status_message,
)
from tests.fixtures.audio_synth import generate_string_pluck, highpass_biquad

# Independent reference frequencies (Hz, A4 = 440.0 Hz equal temperament).
_REF_HZ: dict[int, float] = {
    38: 73.41619197935188,  # D2
    40: 82.40688922821750,  # E2
    45: 110.0,  # A2
    50: 146.83238395870380,  # D3
    55: 195.99771799087463,  # G3
    59: 246.94165062806206,  # B3
    60: 261.62556530059862,  # C4
    64: 329.62755691286992,  # E4
    67: 391.99543598174927,  # G4
    69: 440.0,  # A4
    84: 1046.5022612023945,  # C6
}


def _midi_freq(midi: int) -> float:
    return _REF_HZ.get(midi, 440.0 * (2.0 ** ((midi - 69) / 12.0)))


def _cents(measured: float, target: float) -> float:
    return 1200.0 * math.log2(measured / target)


def _assert_in_tune(
    res: TuneResult,
    *,
    expected_index: int,
    expected_midi: int,
    expected_freq_hz: float,
) -> None:
    assert res.status == TunerStatus.IN_TUNE
    assert res.abstain_reason == TunerAbstainReason.NONE
    assert res.has_pitch is True
    assert res.is_detuned is False
    assert res.matched_string_index == expected_index
    assert res.target_midi == expected_midi
    assert res.cents_offset is not None and abs(res.cents_offset) <= 5.0
    assert res.detected_freq_hz is not None
    assert abs(_cents(res.detected_freq_hz, expected_freq_hz)) <= 5.0


@pytest.mark.unit
def test_tuner_struct_size_and_reexports() -> None:
    assert ctypes.sizeof(_CTuneResult) == 72
    assert dhadak.evaluate_tuning is evaluate_tuning
    assert dhadak.detect_pitch is detect_pitch


@pytest.mark.unit
def test_open_strings_missing_fundamental_hpf_and_capo() -> None:
    lib_path = resolve_tutorcore_path()
    guitar = get_seed_profile("guitar_steel_standard", library_path=lib_path)
    nylon = get_seed_profile("guitar_classical_nylon", library_path=lib_path)
    drop_d = get_seed_profile("guitar_drop_d", library_path=lib_path)
    high_g = get_seed_profile("uke_concert_high_g_reentrant", library_path=lib_path)
    low_g = get_seed_profile("uke_concert_low_g", library_path=lib_path)

    for idx, midi in enumerate(guitar.midi_tuning):
        sig = generate_string_pluck(_midi_freq(midi), 0.25, seed=100 + idx)
        _assert_in_tune(
            evaluate_tuning(sig, guitar, library_path=lib_path),
            expected_index=idx,
            expected_midi=midi,
            expected_freq_hz=_midi_freq(midi),
        )

    for idx, midi in enumerate(nylon.midi_tuning):
        sig = generate_string_pluck(_midi_freq(midi), 0.25, seed=150 + idx)
        _assert_in_tune(
            evaluate_tuning(sig, nylon, library_path=lib_path),
            expected_index=idx,
            expected_midi=midi,
            expected_freq_hz=_midi_freq(midi),
        )

    # Auto-match Drop-D, high-G ukulele, and low-G ukulele open strings.
    drop_sig = generate_string_pluck(_midi_freq(38), 0.25, seed=200)
    _assert_in_tune(
        evaluate_tuning(drop_sig, drop_d, library_path=lib_path),
        expected_index=0,
        expected_midi=38,
        expected_freq_hz=_REF_HZ[38],
    )
    for profile in (high_g, low_g):
        for idx, midi in enumerate(profile.midi_tuning):
            sig = generate_string_pluck(_midi_freq(midi), 0.25, seed=210 + midi)
            _assert_in_tune(
                evaluate_tuning(sig, profile, library_path=lib_path),
                expected_index=idx,
                expected_midi=midi,
                expected_freq_hz=_midi_freq(midi),
            )

    # Missing fundamental and true 2nd-order Butterworth HPF (120 Hz) for E2 and D2.
    for profile, midi in ((guitar, 40), (drop_d, 38)):
        miss = generate_string_pluck(_midi_freq(midi), 0.25, missing_fundamental=True, seed=300)
        _assert_in_tune(
            evaluate_tuning(miss, profile),
            expected_index=0,
            expected_midi=midi,
            expected_freq_hz=_midi_freq(midi),
        )

        clean = generate_string_pluck(_midi_freq(midi), 0.25, seed=400)
        filtered = highpass_biquad(clean, 120.0)
        _assert_in_tune(
            evaluate_tuning(filtered, profile),
            expected_index=0,
            expected_midi=midi,
            expected_freq_hz=_midi_freq(midi),
        )

    # Minimum buffer length (3072 samples) and leading-silence peak-block selection.
    min_e2 = generate_string_pluck(_REF_HZ[40], TUNER_MIN_SAMPLES / 48_000.0, seed=450)
    assert len(min_e2) == TUNER_MIN_SAMPLES
    _assert_in_tune(
        evaluate_tuning(min_e2, guitar),
        expected_index=0,
        expected_midi=40,
        expected_freq_hz=_REF_HZ[40],
    )
    delayed_e2 = array("f", [0.0]) * 4096
    delayed_e2.extend(generate_string_pluck(_REF_HZ[40], 4096 / 48_000.0, seed=451))
    _assert_in_tune(
        evaluate_tuning(delayed_e2, guitar),
        expected_index=0,
        expected_midi=40,
        expected_freq_hz=_REF_HZ[40],
    )

    # Left-handed string_index = 0 orientation matches E2 (guitar) and G4 (high-G uke).
    left_guitar = guitar.with_overrides(handedness="left", library_path=lib_path)
    left_high_g = high_g.with_overrides(handedness="left", library_path=lib_path)
    _assert_in_tune(
        evaluate_tuning(generate_string_pluck(_REF_HZ[40], 0.25, seed=460), left_guitar),
        expected_index=0,
        expected_midi=40,
        expected_freq_hz=_REF_HZ[40],
    )
    _assert_in_tune(
        evaluate_tuning(generate_string_pluck(_REF_HZ[67], 0.25, seed=461), left_high_g),
        expected_index=0,
        expected_midi=67,
        expected_freq_hz=_REF_HZ[67],
    )

    # Capo 2, 5 (guitar + high-G/low-G uke) and capo 15 (high-G uke A4 -> C6 = 1046.50 Hz).
    for capo in (2, 5):
        for base_profile in (guitar, high_g, low_g):
            capo_profile = base_profile.with_overrides(capo_fret=capo)
            for idx, midi in enumerate(capo_profile.midi_tuning):
                target_hz = _midi_freq(midi + capo)
                sig = generate_string_pluck(target_hz, 0.25, seed=500 + capo + idx)
                _assert_in_tune(
                    evaluate_tuning(sig, capo_profile),
                    expected_index=idx,
                    expected_midi=midi + capo,
                    expected_freq_hz=target_hz,
                )

    capo15 = high_g.with_overrides(capo_fret=15)
    c6 = generate_string_pluck(_REF_HZ[84], 0.25, seed=600)
    _assert_in_tune(
        evaluate_tuning(c6, capo15),
        expected_index=3,
        expected_midi=84,
        expected_freq_hz=_REF_HZ[84],
    )


@pytest.mark.unit
def test_classification_detect_pitch_abstain_and_errors() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    a2 = _midi_freq(45)

    freq, conf = detect_pitch(generate_string_pluck(a2, 0.25, seed=1))
    assert freq is not None and abs(_cents(freq, a2)) <= 5.0
    assert conf >= 0.55

    for offset, expected, detuned in (
        (-12.0, TunerStatus.FLAT, False),
        (12.0, TunerStatus.SHARP, False),
        (-25.0, TunerStatus.DETUNED, True),
        (25.0, TunerStatus.DETUNED, True),
    ):
        sig = generate_string_pluck(a2 * (2.0 ** (offset / 1200.0)), 0.25, seed=2)
        res = evaluate_tuning(sig, guitar, string_index=1)
        assert res.status == expected
        assert res.is_detuned is detuned
        assert res.cents_offset is not None and abs(res.cents_offset - offset) <= 3.0

    silence = array("f", [0.0]) * 4096
    assert detect_pitch(silence) == (None, 0.0)
    res_sil = evaluate_tuning(silence, guitar)
    assert res_sil.status == TunerStatus.ABSTAIN
    assert res_sil.abstain_reason == TunerAbstainReason.SILENT
    assert res_sil.has_pitch is False
    assert res_sil.matched_string_index is None
    assert res_sil.target_midi is None
    assert res_sil.target_freq_hz is None
    assert res_sil.detected_freq_hz is None
    assert res_sil.cents_offset is None
    assert res_sil.confidence == 0.0
    assert res_sil.fundamental_salience == 0.0
    assert res_sil.harmonic_salience == 0.0
    assert res_sil.is_detuned is False

    rng = random.Random(42)
    noise = array("f", [rng.uniform(-0.8, 0.8) for _ in range(4096)])
    res_noise = evaluate_tuning(noise, guitar)
    assert res_noise.status == TunerStatus.ABSTAIN
    assert res_noise.abstain_reason == TunerAbstainReason.LOW_CONFIDENCE

    # Pre-ctypes & C ABI error guards (including silent buffer + invalid string_index).
    with pytest.raises(TypeError):
        evaluate_tuning(silence, "not_a_profile")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_tuning(silence, guitar, string_index=-2)
    with pytest.raises(ValueError):
        evaluate_tuning(silence, guitar, string_index=2**32)
    with pytest.raises(ValueError):
        evaluate_tuning(silence, guitar, sample_rate_hz=2**32)
    with pytest.raises(DhadakAudioError) as exc_sr:
        detect_pitch(silence, sample_rate_hz=44_100)
    assert exc_sr.value.status == DhadakStatus.UNSUPPORTED_SAMPLE_RATE
    with pytest.raises(DhadakAudioError) as exc_eval_sr:
        evaluate_tuning(silence, guitar, sample_rate_hz=44_100)
    assert exc_eval_sr.value.status == DhadakStatus.UNSUPPORTED_SAMPLE_RATE
    with pytest.raises(DhadakAudioError) as exc_short:
        evaluate_tuning(array("f", [0.0]) * (TUNER_MIN_SAMPLES - 1), guitar)
    assert exc_short.value.status == DhadakStatus.INVALID_ARG
    nan_buf = generate_string_pluck(a2, 0.25, seed=3)
    nan_buf[-1] = float("nan")
    with pytest.raises(DhadakAudioError) as exc_nan:
        detect_pitch(nan_buf)
    assert exc_nan.value.status == DhadakStatus.INVALID_ARG
    with pytest.raises(DhadakAudioError) as exc_eval_nan:
        evaluate_tuning(nan_buf, guitar)
    assert exc_eval_nan.value.status == DhadakStatus.INVALID_ARG
    inf_buf = generate_string_pluck(a2, 0.25, seed=4)
    inf_buf[10] = float("-inf")
    with pytest.raises(DhadakAudioError) as exc_eval_inf:
        evaluate_tuning(inf_buf, guitar)
    assert exc_eval_inf.value.status == DhadakStatus.INVALID_ARG

    for st in TunerStatus:
        assert len(tuner_status_message(st)) > 0
    assert tuner_status_message(-1) == "unknown tuner status"
    assert tuner_status_message(99) == "unknown tuner status"
    with pytest.raises(TypeError):
        tuner_status_message(True)  # type: ignore[arg-type]


@pytest.mark.unit
def test_highpass_biquad_validation_and_attenuation() -> None:
    def rms(buf: array) -> float:
        return math.sqrt(sum(s * s for s in buf) / len(buf))

    low = generate_string_pluck(73.42, 0.25, seed=7)
    high = generate_string_pluck(220.0, 0.25, seed=8)
    assert rms(highpass_biquad(low, 120.0)) < rms(low)
    assert rms(highpass_biquad(high, 120.0)) > 0.7 * rms(high)

    with pytest.raises(TypeError):
        highpass_biquad(b"abc", 120.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        highpass_biquad(low, 120.0, sample_rate=0)
    with pytest.raises(ValueError):
        highpass_biquad(low, 120.0, sample_rate=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        highpass_biquad(low, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        highpass_biquad(low, 0.0)
    with pytest.raises(ValueError):
        highpass_biquad(low, float("nan"))
    with pytest.raises(ValueError):
        highpass_biquad(low, 24_000.0)
    with pytest.raises(ValueError):
        highpass_biquad(low, 120.0, q=0.0)


def _add_white_noise(samples: array, snr_db: float, seed: int) -> array:
    rng = random.Random(seed)
    signal_rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    return array(
        "f",
        (max(-1.0, min(1.0, s + rng.gauss(0.0, noise_rms))) for s in samples),
    )


@pytest.mark.unit
def test_low_strings_noisy_snr_valley_scan_regression() -> None:
    """Guard Major M1: noisy E2/D2 plucks (12-15 dB SNR) must not lock onto a shoulder ripple."""
    lib_path = resolve_tutorcore_path()
    guitar = get_seed_profile("guitar_steel_standard", library_path=lib_path)
    drop_d = get_seed_profile("guitar_drop_d", library_path=lib_path)

    # All 10 seeds at 15 dB SNR (E2 clean, D2 clean, E2 HPF 120 Hz) and D2 12 dB SNR stay <= 5c.
    strict_cases = (
        (guitar, 40, 15.0, False),
        (drop_d, 38, 15.0, False),
        (drop_d, 38, 12.0, False),
        (guitar, 40, 15.0, True),
    )
    for profile, midi, snr_db, use_hpf in strict_cases:
        target_hz = _REF_HZ[midi]
        for seed in range(10):
            sig = generate_string_pluck(target_hz, 0.25, seed=1000 + seed)
            if use_hpf:
                sig = highpass_biquad(sig, 120.0)
            noisy = _add_white_noise(sig, snr_db, 5000 + seed)
            _assert_in_tune(
                evaluate_tuning(noisy, profile, library_path=lib_path),
                expected_index=0,
                expected_midi=midi,
                expected_freq_hz=target_hz,
            )

    # E2 at 12 dB SNR: eliminate systematic sharp bias and false DETUNED across 10 seeds.
    e2_hz = _REF_HZ[40]
    e2_errors: list[float] = []
    for seed in range(10):
        sig = generate_string_pluck(e2_hz, 0.25, seed=1000 + seed)
        noisy = _add_white_noise(sig, 12.0, 5000 + seed)
        res = evaluate_tuning(noisy, guitar, library_path=lib_path)
        assert res.has_pitch is True
        assert res.is_detuned is False
        assert res.matched_string_index == 0
        assert res.target_midi == 40
        assert res.detected_freq_hz is not None
        e2_errors.append(_cents(res.detected_freq_hz, e2_hz))
    assert abs(sum(e2_errors) / len(e2_errors)) <= 3.0
    # Seeds 0, 1, 2, 8 previously halted early on the falling shoulder (+10c..+19c sharp).
    for caught_seed in (0, 1, 2, 8):
        assert abs(e2_errors[caught_seed]) <= 5.0
