"""Cross-module integration tests for the U1 RB_MIC -> U2 tuner engine pipeline."""

from __future__ import annotations

import math
from array import array
from pathlib import Path

import pytest

from dhadak.audio_capture import AudioCaptureSession, DhadakAudioError, DhadakStatus
from dhadak.instrument_profile import InstrumentProfile, get_seed_profile
from dhadak.tuner import TunerAbstainReason, TunerStatus, evaluate_tuning
from tests.fixtures.audio_synth import generate_string_pluck, highpass_biquad
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
_STREAM_BLOCK_SAMPLES = 512


def _midi_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _cents(measured: float, target: float) -> float:
    return 1200.0 * math.log2(measured / target)


def _roundtrip_rb_mic_and_evaluate(
    samples: array,
    profile: InstrumentProfile,
    *,
    expected_index: int,
    expected_midi: int,
    chunk_size: int | None = None,
) -> None:
    with AudioCaptureSession(ring_capacity=16_384) as session:
        if chunk_size is None:
            session.push_mic(samples, start_timestamp_frame=0)
        else:
            for offset in range(0, len(samples), chunk_size):
                session.push_mic(
                    samples[offset : offset + chunk_size],
                    start_timestamp_frame=offset,
                )
        captured, first_ts = session.pop_mic(session.mic_size)
        assert first_ts == 0
        assert len(captured) == len(samples)
        result = evaluate_tuning(captured, profile)
        assert result.status == TunerStatus.IN_TUNE
        assert result.abstain_reason == TunerAbstainReason.NONE
        assert result.has_pitch is True
        assert result.is_detuned is False
        assert result.matched_string_index == expected_index
        assert result.target_midi == expected_midi
        assert result.cents_offset is not None and abs(result.cents_offset) <= 5.0
        assert result.detected_freq_hz is not None
        assert abs(_cents(result.detected_freq_hz, _midi_freq(expected_midi))) <= 5.0
    assert session.is_wiped is True


@pytest.mark.integration
def test_u1_rb_mic_to_u2_tuner_pipeline_zero_raw_media_writes(tmp_path: Path) -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    nylon = get_seed_profile("guitar_classical_nylon")
    drop_d = get_seed_profile("guitar_drop_d")
    high_g = get_seed_profile("uke_concert_high_g_reentrant")
    low_g = get_seed_profile("uke_concert_low_g")

    with (
        assert_no_raw_media_written(tmp_path),
        assert_no_raw_media_written(REPO_ROOT),
    ):
        for idx, midi in enumerate(guitar.midi_tuning):
            pluck = generate_string_pluck(_midi_freq(midi), 0.25, seed=1000 + idx)
            _roundtrip_rb_mic_and_evaluate(
                pluck,
                guitar,
                expected_index=idx,
                expected_midi=midi,
                chunk_size=_STREAM_BLOCK_SAMPLES if idx == 0 else None,
            )

        for profile, midi in ((guitar, 40), (nylon, 40), (drop_d, 38)):
            miss = generate_string_pluck(
                _midi_freq(midi), 0.25, missing_fundamental=True, seed=2000 + midi
            )
            _roundtrip_rb_mic_and_evaluate(miss, profile, expected_index=0, expected_midi=midi)

            hpf = highpass_biquad(
                generate_string_pluck(_midi_freq(midi), 0.25, seed=3000 + midi),
                120.0,
            )
            _roundtrip_rb_mic_and_evaluate(
                hpf,
                profile,
                expected_index=0,
                expected_midi=midi,
                chunk_size=_STREAM_BLOCK_SAMPLES,
            )

        for profile in (high_g, low_g):
            for idx, midi in enumerate(profile.midi_tuning):
                pluck = generate_string_pluck(_midi_freq(midi), 0.25, seed=4000 + midi)
                _roundtrip_rb_mic_and_evaluate(
                    pluck, profile, expected_index=idx, expected_midi=midi
                )

        # Capo 2 and 5 across guitar, Drop-D, high-G uke, and low-G uke (0 false DETUNED).
        for capo in (2, 5):
            for base_profile in (guitar, drop_d, high_g, low_g):
                capo_profile = base_profile.with_overrides(capo_fret=capo)
                for idx, midi in enumerate(capo_profile.midi_tuning):
                    pluck = generate_string_pluck(
                        _midi_freq(midi + capo), 0.25, seed=5000 + capo * 10 + idx
                    )
                    _roundtrip_rb_mic_and_evaluate(
                        pluck, capo_profile, expected_index=idx, expected_midi=midi + capo
                    )

        # Left-handed orientation keeps string_index = 0 as top physical string (E2 / G4).
        _roundtrip_rb_mic_and_evaluate(
            generate_string_pluck(_midi_freq(40), 0.25, seed=5800),
            guitar.with_overrides(handedness="left"),
            expected_index=0,
            expected_midi=40,
        )
        _roundtrip_rb_mic_and_evaluate(
            generate_string_pluck(_midi_freq(67), 0.25, seed=5801),
            high_g.with_overrides(handedness="left"),
            expected_index=0,
            expected_midi=67,
        )

        capo15_uke = high_g.with_overrides(capo_fret=15)
        c6_pluck = generate_string_pluck(_midi_freq(84), 0.25, seed=6000)
        _roundtrip_rb_mic_and_evaluate(c6_pluck, capo15_uke, expected_index=3, expected_midi=84)

        # Abstention and fail-closed error paths through RB_MIC also write zero raw media files.
        with AudioCaptureSession(ring_capacity=8_192) as session:
            silence = array("f", [0.0]) * 4096
            session.push_mic(silence, start_timestamp_frame=0)
            captured, _ = session.pop_mic(session.mic_size)
            abstain_res = evaluate_tuning(captured, guitar)
            assert abstain_res.status == TunerStatus.ABSTAIN
            assert abstain_res.abstain_reason == TunerAbstainReason.SILENT
            with pytest.raises(DhadakAudioError) as exc_sr:
                evaluate_tuning(captured, guitar, sample_rate_hz=44_100)
            assert exc_sr.value.status == DhadakStatus.UNSUPPORTED_SAMPLE_RATE
        assert session.is_wiped is True
