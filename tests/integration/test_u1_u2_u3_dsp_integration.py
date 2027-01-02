"""Cross-module integration tests for the U1 -> U2 -> U3 streaming DSP pipeline."""

from __future__ import annotations

import math
from array import array
from pathlib import Path

import pytest

from dhadak.audio_capture import AudioCaptureSession
from dhadak.dsp import (
    AbstainReason,
    Articulation,
    SlotAbstainReason,
    cancel_clicks,
    check_string,
    detect_onsets,
    evaluate_bar_health,
    evaluate_slot_health,
    extract_hop_features,
)
from dhadak.instrument_profile import get_seed_profile
from dhadak.tuner import TunerStatus, evaluate_tuning
from tests.fixtures.audio_synth import (
    generate_cough_knock_burst,
    generate_metronome_click_track,
    generate_speech_bleed_burst,
    generate_string_pluck,
    generate_strum_bar,
)
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
_EM_FREQS = (82.41, 123.47, 164.81, 196.00, 246.94, 329.63)


def _midi_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _mix_delayed(base: array, ref: array, *, gain: float, delay_samples: int) -> array:
    out = array("f", base)
    for i in range(delay_samples, len(out)):
        src = i - delay_samples
        if src >= len(ref):
            break
        out[i] = max(-1.0, min(1.0, out[i] + gain * ref[src]))
    return out


@pytest.mark.integration
def test_u1_u2_u3_end_to_end_pipeline_zero_raw_media_writes(tmp_path: Path) -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    high_g = get_seed_profile("uke_concert_high_g_reentrant")

    with (
        assert_no_raw_media_written(tmp_path),
        assert_no_raw_media_written(REPO_ROOT),
    ):
        # 1. U1 RB_MIC + RB_REF -> U3 cancel_clicks -> features/onsets/bar health.
        beats = (0.20, 0.70, 1.20, 1.70)
        guitar_bar = generate_strum_bar(_EM_FREQS, beats, ("D", "U", "D", "U"), duration_s=2.2)
        ref_clicks = generate_metronome_click_track((0.10, 0.60, 1.10, 1.60), duration_s=2.2)
        mic_mix = _mix_delayed(guitar_bar, ref_clicks, gain=0.55, delay_samples=1200)

        with AudioCaptureSession(ring_capacity=131_072) as session:
            session.push_mic(mic_mix, start_timestamp_frame=0)
            session.push_ref(ref_clicks, start_timestamp_frame=0)
            mic_cap, mic_ts = session.pop_mic(session.mic_size)
            ref_cap, ref_ts = session.pop_ref(session.ref_size)
        assert session.is_wiped is True
        assert mic_ts == 0 and ref_ts == 0

        cancelled = cancel_clicks(mic_cap, ref_cap)
        assert cancelled.ref_energy_active is True
        assert cancelled.filter_applied is True
        assert cancelled.estimated_reduction_db > 0.0
        e_before = 0.0
        e_after = 0.0
        for t0 in (0.10, 0.60, 1.10, 1.60):
            start_i = int(round(t0 * 48_000.0)) + 1200
            for i in range(start_i, min(len(guitar_bar), start_i + 576)):
                e_before += (mic_cap[i] - guitar_bar[i]) ** 2
                e_after += (cancelled.samples[i] - guitar_bar[i]) ** 2
        assert 10.0 * math.log10(e_before / max(1e-18, e_after)) >= 15.0

        hops = extract_hop_features(cancelled.samples, hop_ms=20)
        onsets = detect_onsets(cancelled.samples, hop_ms=20)
        health = evaluate_bar_health(cancelled.samples, hop_ms=20)
        assert len(hops) > 90
        assert len(onsets) == 4
        mae_ms = sum(abs(o - b * 1000.0) for o, b in zip(onsets, beats, strict=True)) / len(beats)
        assert mae_ms <= 25.0
        assert health.abstain_reason == AbstainReason.NONE

        # 2. U1 RB_MIC + U2 InstrumentProfile + tuner -> U3 check_string & DETUNED bar health.
        detuned_e2 = generate_string_pluck(_midi_freq(40) * (2.0 ** (28.0 / 1200.0)), 0.4, seed=7)
        with AudioCaptureSession(ring_capacity=32_768) as session:
            session.push_mic(detuned_e2, start_timestamp_frame=0)
            captured_det, _ = session.pop_mic(session.mic_size)
        assert session.is_wiped is True

        tune_res = evaluate_tuning(captured_det, guitar)
        assert tune_res.status == TunerStatus.DETUNED
        assert tune_res.cents_offset is not None
        det_health = evaluate_bar_health(
            guitar_bar, tuning_offset_cents_max=abs(tune_res.cents_offset)
        )
        assert det_health.abstain_reason == AbstainReason.DETUNED

        clean_e2 = generate_string_pluck(_midi_freq(40), 0.4, mode="clean", seed=6)
        buzz_e2 = generate_string_pluck(_midi_freq(40), 0.4, mode="buzz", seed=8)
        dead_e2 = generate_string_pluck(_midi_freq(40), 0.4, mode="dead", seed=9)
        dead_no_harm = array(
            "f",
            [
                0.7
                * math.sin(2.0 * math.pi * _midi_freq(40) * (i / 48_000.0))
                * math.exp(-2.0 * (i / 48_000.0))
                for i in range(19_200)
            ],
        )
        for pluck, expected_art in (
            (clean_e2, Articulation.CLEAN),
            (buzz_e2, Articulation.BUZZ),
            (dead_e2, Articulation.DEAD),
            (dead_no_harm, Articulation.DEAD),
        ):
            with AudioCaptureSession(ring_capacity=32_768) as session:
                session.push_mic(pluck, start_timestamp_frame=0)
                captured_pluck, _ = session.pop_mic(session.mic_size)
            assert session.is_wiped is True
            result = check_string(captured_pluck, guitar, 0)
            assert result.classification == expected_art

        # 3. Isolated cough/knock burst affects ONLY that slot; bar health stays NONE.
        cough = generate_cough_knock_burst(2.2, burst_start_s=1.22, burst_dur_s=0.08, seed=19)
        cough_bar = _mix_delayed(guitar_bar, cough, gain=1.0, delay_samples=0)
        assert evaluate_bar_health(cough_bar).abstain_reason == AbstainReason.NONE
        assert (
            evaluate_slot_health(cough_bar, 200.0, 600.0).slot_abstain_reason
            == SlotAbstainReason.NONE
        )
        assert (
            evaluate_slot_health(cough_bar, 1180.0, 1580.0).slot_abstain_reason
            == SlotAbstainReason.TRANSIENT_NOISE
        )

        # 4. Speech bleed slot abstains; high-G re-entrant ukulele chord switch stays NONE.
        speech = generate_speech_bleed_burst(0.5, seed=21)
        assert (
            evaluate_slot_health(speech, 50.0, 450.0).slot_abstain_reason
            == SlotAbstainReason.SPEECH_BLEED
        )

        c_uke = tuple(_midi_freq(m) for m in (67, 60, 64, 72))
        f_uke = tuple(_midi_freq(m) for m in (69, 60, 65, 69))
        uke_bar = array("f", [0.0]) * 48_000
        seg1 = generate_strum_bar(c_uke, (0.05,), ("D",), duration_s=0.5, seed=30)
        seg2 = generate_strum_bar(f_uke, (0.05,), ("D",), duration_s=0.5, seed=31)
        uke_bar[:24_000] = seg1
        uke_bar[24_000:] = seg2
        assert all(math.isfinite(x) for x in uke_bar)
        assert (
            evaluate_slot_health(uke_bar, 50.0, 900.0).slot_abstain_reason == SlotAbstainReason.NONE
        )
        assert high_g.is_reentrant is True
