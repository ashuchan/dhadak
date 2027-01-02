"""Unit tests for deterministic synthetic audio fixtures and the privacy disk-write sentinel."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from tests.fixtures.audio_synth import (
    add_fft_pink_noise,
    add_pink_noise,
    generate_cough_knock_burst,
    generate_metronome_click_track,
    generate_reverberant_bar,
    generate_speech_bleed_burst,
    generate_string_pluck,
    generate_strum_bar,
)
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written


def _rms(samples: list[float]) -> float:
    return math.sqrt(sum(s * s for s in samples) / max(1, len(samples)))


def _goertzel_mag(samples: list[float], freq_hz: float, sample_rate: int = 48_000) -> float:
    k = int(0.5 + (len(samples) * freq_hz) / sample_rate)
    omega = (2.0 * math.pi * k) / len(samples)
    coeff = 2.0 * math.cos(omega)
    q0 = q1 = q2 = 0.0
    for s in samples:
        q0 = coeff * q1 - q2 + s
        q2 = q1
        q1 = q0
    return math.sqrt(q1 * q1 + q2 * q2 - q1 * q2 * coeff)


@pytest.mark.unit
def test_generate_string_pluck_is_deterministic_and_bounded() -> None:
    a = generate_string_pluck(110.0, 0.25, seed=7)
    b = generate_string_pluck(110.0, 0.25, seed=7)
    assert len(a) == 12_000
    assert list(a) == list(b)
    assert max(abs(x) for x in a) <= 0.86


@pytest.mark.unit
def test_buzz_has_more_high_freq_energy_and_dead_decays_faster() -> None:
    clean = list(generate_string_pluck(110.0, 0.3, mode="clean", seed=3))
    buzz = list(generate_string_pluck(110.0, 0.3, mode="buzz", seed=3))
    dead = list(generate_string_pluck(110.0, 0.3, mode="dead", seed=3))

    assert _goertzel_mag(buzz, 2730.0) > _goertzel_mag(clean, 2730.0) * 5.0
    tail_start = int(0.15 * 48_000)
    assert _rms(dead[tail_start:]) < _rms(clean[tail_start:]) * 0.25


@pytest.mark.unit
def test_missing_fundamental_keeps_harmonics_stronger_than_base_pitch() -> None:
    sig = list(generate_string_pluck(82.41, 0.25, missing_fundamental=True, seed=1))
    base_mag = _goertzel_mag(sig, 82.41)
    second_mag = _goertzel_mag(sig, 164.82)
    assert second_mag > base_mag * 5.0


@pytest.mark.unit
def test_generate_string_pluck_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="positive"):
        generate_string_pluck(0.0, 0.2)
    with pytest.raises(ValueError, match="Unsupported pluck mode"):
        generate_string_pluck(110.0, 0.2, mode="twang")


@pytest.mark.unit
def test_generate_strum_bar_noise_clip_and_validation() -> None:
    freqs = (82.41, 110.0, 146.83, 196.0, 246.94, 329.63)
    bar = generate_strum_bar(freqs, (0.1, 0.6), ("D", "U"), duration_s=1.0, noise_snr_db=15.0)
    assert len(bar) == 48_000
    assert all(math.isfinite(s) and abs(s) <= 1.0 for s in bar)

    unclipped = generate_strum_bar(freqs, (0.1,), ("D",), duration_s=0.4, clip=False, seed=5)
    clipped = generate_strum_bar(freqs, (0.1,), ("D",), duration_s=0.4, clip=True, seed=5)
    assert any(abs(s) == 1.0 for s in clipped)
    # Regression check: clip gain (2.2x) is applied once post-mix, not compounded per string.
    expected_clipped = [max(-1.0, min(1.0, s * 2.2)) for s in unclipped]
    assert all(
        math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
        for actual, expected in zip(clipped, expected_clipped, strict=True)
    )

    with pytest.raises(ValueError, match="empty"):
        generate_strum_bar((), (), ())
    with pytest.raises(ValueError, match="equal length"):
        generate_strum_bar(freqs, (0.1,), ("D", "U"))
    with pytest.raises(ValueError, match="direction"):
        generate_strum_bar(freqs, (0.1,), ("X",))


@pytest.mark.unit
def test_privacy_sentinel_allows_clean_dir_and_catches_raw_wav(tmp_path: Path) -> None:
    with assert_no_raw_media_written(tmp_path):
        (tmp_path / "notes.txt").write_text("metadata only", encoding="utf-8")

    with pytest.raises(AssertionError, match="leaked.wav"):
        with assert_no_raw_media_written(tmp_path):
            (tmp_path / "leaked.wav").write_bytes(b"RIFF")


@pytest.mark.unit
def test_u3_fixture_extensions_and_backward_compatibility() -> None:
    base_pluck = generate_string_pluck(246.94, 0.2, mode="buzz", seed=11)
    default_pluck = generate_string_pluck(246.94, 0.2, mode="buzz", buzz_tone_hz=2730.0, seed=11)
    shifted_pluck = generate_string_pluck(246.94, 0.2, mode="buzz", buzz_tone_hz=2850.0, seed=11)
    assert list(base_pluck) == list(default_pluck)
    assert _goertzel_mag(list(shifted_pluck), 2850.0) > _goertzel_mag(list(base_pluck), 2850.0)

    fast_decay = list(generate_string_pluck(110.0, 0.3, decay_rate=18.0, seed=2))
    slow_decay = list(generate_string_pluck(110.0, 0.3, decay_rate=2.0, seed=2))
    assert _rms(fast_decay[12_000:]) < _rms(slow_decay[12_000:]) * 0.2

    freqs = (82.41, 110.0, 146.83, 196.0, 246.94, 329.63)
    bar_default = generate_strum_bar(freqs, (0.05,), ("D",), duration_s=0.8, seed=4)
    bar_explicit = generate_strum_bar(
        freqs, (0.05,), ("D",), duration_s=0.8, pluck_dur_s=0.6, seed=4
    )
    assert list(bar_default) == list(bar_explicit)

    pink = add_pink_noise(bar_default, 15.0, seed=3)
    fft_pink = add_fft_pink_noise(bar_default, 15.0, seed=3)
    assert len(pink) == len(bar_default) and len(fft_pink) == len(bar_default)
    assert all(math.isfinite(x) and abs(x) <= 1.0 for x in pink)
    assert all(math.isfinite(x) and abs(x) <= 1.0 for x in fft_pink)

    clicks = generate_metronome_click_track((0.1, 0.6), duration_s=1.0)
    assert len(clicks) == 48_000
    assert max(abs(clicks[i]) for i in range(4_800, 5_376)) > 0.5
    assert max(abs(clicks[i]) for i in range(10_000, 20_000)) == 0.0

    wet_dense = generate_reverberant_bar(bar_default, 0.4, drr_db=3.0, mode="dense", seed=7)
    wet_fdn = generate_reverberant_bar(bar_default, 0.4, drr_db=3.0, mode="fdn", seed=7)
    assert len(wet_dense) == len(bar_default) and len(wet_fdn) == len(bar_default)
    assert max(abs(x) for x in wet_dense) <= 0.96
    assert max(abs(x) for x in wet_fdn) <= 0.96

    cough = generate_cough_knock_burst(0.25, burst_start_s=0.05, burst_dur_s=0.08, seed=9)
    speech = generate_speech_bleed_burst(0.3, seed=9)
    assert max(abs(x) for x in cough) > 0.5
    assert _rms(list(speech)) > 0.1

    with pytest.raises(ValueError, match="mode"):
        generate_reverberant_bar(bar_default, 0.5, mode="plate")
    with pytest.raises(ValueError, match="Nyquist"):
        generate_metronome_click_track((0.1,), freq_hz=25_000.0)
    with pytest.raises(ValueError, match="Nyquist"):
        generate_string_pluck(110.0, 0.1, buzz_tone_hz=25_000.0)
