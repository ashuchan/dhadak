"""Unit tests for deterministic synthetic audio fixtures and the privacy disk-write sentinel."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from tests.fixtures.audio_synth import generate_string_pluck, generate_strum_bar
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
