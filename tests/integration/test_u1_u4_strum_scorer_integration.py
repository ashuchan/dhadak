"""Integration test: U1 -> U2 -> U3 -> U4 4-bar guitar strum session."""

from __future__ import annotations

from array import array
from pathlib import Path

import pytest

from dhadak.audio_capture import (
    NATIVE_SAMPLE_RATE_HZ,
    AudioCaptureSession,
    LoopbackSource,
    estimate_loopback_offset_ms,
)
from dhadak.dsp import AbstainReason, SlotAbstainReason, cancel_clicks, evaluate_bar_health
from dhadak.instrument_profile import get_seed_profile
from dhadak.strum_scorer import (
    OPEN_GUITAR_CHORD_VOICINGS,
    ExpectedSlot,
    StrumBarRequest,
    score_strum_bar_json,
)
from dhadak.telemetry_schema import (
    AccentLevel,
    GestureType,
    StrokeArticulation,
    StrokeLabel,
    Subdivision,
    from_json,
    validate_telemetry_json,
)
from dhadak.tuner import evaluate_tuning
from tests.fixtures.audio_synth import (
    generate_chord_strum,
    generate_cough_knock_burst,
    generate_metronome_click_track,
    generate_mute_burst,
    generate_string_pluck,
)
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
TUNING = (40, 45, 50, 55, 59, 64)


def _mix(dst: array, src: array, delay_samples: int = 0, gain: float = 1.0) -> None:
    limit = min(len(dst), delay_samples + len(src))
    for i in range(max(0, delay_samples), limit):
        dst[i] = max(-1.0, min(1.0, dst[i] + src[i - delay_samples] * gain))


def _slots_for(
    chords: list[str],
    dirs: list[StrokeLabel],
    gestures: list[GestureType] | None = None,
) -> tuple[ExpectedSlot, ...]:
    out: list[ExpectedSlot] = []
    for i, (cname, d) in enumerate(zip(chords, dirs, strict=True)):
        out.append(
            ExpectedSlot(
                beat_position=float(i),
                chord=OPEN_GUITAR_CHORD_VOICINGS[cname],
                subdivision=Subdivision.QUARTER,
                expected_direction=d,
                gesture=GestureType.STRUM if gestures is None else gestures[i],
                accent=AccentLevel.STRONG if i == 0 else AccentLevel.NORMAL,
            )
        )
    return tuple(out)


@pytest.mark.integration
def test_u1_to_u4_four_bar_guitar_strum_pipeline(tmp_path: Path) -> None:
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        guitar = get_seed_profile("guitar_steel_standard")
        # U2 inline tuning check on clean E2 string supplies tuning_offset_cents_max.
        e2 = generate_string_pluck(82.406889, 0.5, sample_rate=NATIVE_SAMPLE_RATE_HZ, seed=1)
        tune = evaluate_tuning(e2, guitar, string_index=0)
        tuning_cents = max(0.0, abs(tune.cents_offset))

        # U1 dual SPSC session captures a 2.5 s bar ref/mic with 60 ms loopback delay.
        dur_s = 2.5
        delay_ms = 60.0
        delay_samples = int(round(delay_ms * 48.0))
        ref_clicks = generate_metronome_click_track(
            [0.0, 0.5, 1.0, 1.5], duration_s=dur_s, amplitude=0.6
        )
        n_samples = len(ref_clicks)
        # Calibrate loopback offset with an aperiodic chirp-safe click burst through RB_REF/RB_MIC.
        cal_ref = generate_metronome_click_track(
            [0.0, 0.11, 0.29, 0.67], duration_s=1.2, amplitude=0.6
        )
        cal_mic = array("f", [0.0]) * len(cal_ref)
        _mix(cal_mic, cal_ref, delay_samples=delay_samples, gain=0.8)
        with AudioCaptureSession(
            ring_capacity=131_072, loopback_source=LoopbackSource.CHIRP_SAFE_DB
        ) as cal_sess:
            cal_sess.push_ref(cal_ref, 0)
            cal_sess.push_mic(cal_mic, 0)
            p_cal_ref, _ = cal_sess.pop_ref(len(cal_ref))
            p_cal_mic, _ = cal_sess.pop_mic(len(cal_mic))
        calibrated_loop_ms = estimate_loopback_offset_ms(p_cal_ref, p_cal_mic)
        assert abs(calibrated_loop_ms - delay_ms) <= 2.0

        def build_captured_bar(guitar_audio: array, ref_gain: float = 0.25) -> tuple[array, float]:
            mic = array("f", [0.0]) * n_samples
            _mix(mic, ref_clicks, delay_samples=delay_samples, gain=ref_gain)
            _mix(mic, guitar_audio, delay_samples=delay_samples, gain=1.0)
            with AudioCaptureSession(
                ring_capacity=262_144, loopback_source=LoopbackSource.CHIRP_SAFE_DB
            ) as sess:
                sess.push_ref(ref_clicks, 0)
                sess.push_mic(mic, 0)
                popped_ref, _ = sess.pop_ref(n_samples)
                popped_mic, _ = sess.pop_mic(n_samples)
            cleaned = cancel_clicks(
                popped_mic, popped_ref, delay_samples=int(round(calibrated_loop_ms * 48.0))
            )
            return cleaned.samples, calibrated_loop_ms

        def synth_bar(items: list[tuple[str, float, str]]) -> array:
            buf = array("f", [0.0]) * n_samples
            for idx, (cname, t_s, direction) in enumerate(items):
                frets = OPEN_GUITAR_CHORD_VOICINGS[cname].valid_voicings[0]
                _mix(
                    buf,
                    generate_chord_strum(
                        TUNING,
                        frets,
                        onset_s=t_s,
                        direction=direction,
                        duration_s=dur_s,
                        pluck_dur_s=0.45,
                        seed=idx,
                    ),
                )
            return buf

        # Bar 0: Em single chord -> chord_switch_delay_ms is None.
        bar0_audio, loop0 = build_captured_bar(
            synth_bar([("Em", 0.0, "D"), ("Em", 0.5, "U"), ("Em", 1.0, "D"), ("Em", 1.5, "U")])
        )
        bh0 = evaluate_bar_health(bar0_audio, tuning_offset_cents_max=tuning_cents)
        assert bh0.abstain_reason == AbstainReason.NONE
        req0 = StrumBarRequest(
            exercise_id="int_4bar_001",
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=2000.0,
            loopback_offset_ms=loop0,
            tuning_offset_cents_max=tuning_cents,
            expected_slots=_slots_for(
                ["Em", "Em", "Em", "Em"],
                [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP],
            ),
        )
        j0 = score_strum_bar_json(bar0_audio, guitar, req0)
        validate_telemetry_json(j0)
        f0 = from_json(j0)
        assert f0.chord_switch_delay_ms is None
        assert f0.wrist_vision_summary is None
        assert abs(f0.timing_drift.mean_ms) <= 15.0

        # Bar 1: Em -> G switch (+30 ms delay on beat 0) -> non-null chord_switch_delay_ms.
        bar1_audio, loop1 = build_captured_bar(
            synth_bar([("G", 0.03, "D"), ("G", 0.5, "U"), ("G", 1.0, "D"), ("G", 1.5, "U")])
        )
        req1 = StrumBarRequest(
            exercise_id="int_4bar_001",
            bar_index=1,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=2000.0,
            loopback_offset_ms=loop1,
            tuning_offset_cents_max=tuning_cents,
            prev_chord=OPEN_GUITAR_CHORD_VOICINGS["Em"],
            expected_slots=_slots_for(
                ["G", "G", "G", "G"],
                [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP],
            ),
        )
        j1 = score_strum_bar_json(bar1_audio, guitar, req1)
        validate_telemetry_json(j1)
        f1 = from_json(j1)
        assert f1.abstain_reason == AbstainReason.NONE
        assert f1.wrist_vision_summary is None
        assert f1.chord_switch_delay_ms is not None and 15.0 <= f1.chord_switch_delay_ms <= 50.0
        assert f1.stroke_events[0].detected == StrokeLabel.DOWN
        assert f1.stroke_events[1].detected == StrokeLabel.UP

        # Bar 2: G -> C switch with missed slot 1, rewarded chuck slot 2, cough slot 3.
        b2_raw = synth_bar([("C", 0.0, "D")])
        _mix(
            b2_raw,
            generate_mute_burst(
                dur_s, onset_s=1.0, kind="chuck", tau_ms=30.0, peak_dbfs=-10.0, seed=5
            ),
        )
        _mix(
            b2_raw,
            generate_cough_knock_burst(
                dur_s, burst_start_s=1.55, burst_dur_s=0.08, amplitude=0.55, seed=8
            ),
        )
        # Bar 2 uses faint speaker bleed (0.03) so the intentionally missed slot 1 stays silent.
        bar2_audio, loop2 = build_captured_bar(b2_raw, ref_gain=0.03)
        req2 = StrumBarRequest(
            exercise_id="int_4bar_001",
            bar_index=2,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=2000.0,
            loopback_offset_ms=loop2,
            tuning_offset_cents_max=tuning_cents,
            prev_chord=OPEN_GUITAR_CHORD_VOICINGS["G"],
            expected_slots=_slots_for(
                ["C", "C", "C", "C"],
                [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.CHUCK, StrokeLabel.UP],
                gestures=[
                    GestureType.STRUM,
                    GestureType.STRUM,
                    GestureType.CHUCK,
                    GestureType.STRUM,
                ],
            ),
        )
        j2 = score_strum_bar_json(bar2_audio, guitar, req2)
        validate_telemetry_json(j2)
        f2 = from_json(j2)
        assert f2.abstain_reason == AbstainReason.NONE
        assert f2.wrist_vision_summary is None
        assert f2.chord_switch_delay_ms is not None
        assert f2.stroke_events[0].detected == StrokeLabel.DOWN
        assert f2.stroke_events[1].detected == StrokeLabel.MISSED
        assert f2.stroke_events[2].detected == StrokeLabel.CHUCK
        assert f2.stroke_events[2].articulation == StrokeArticulation.CHUCK
        assert f2.stroke_events[2].slot_abstain_reason == SlotAbstainReason.NONE
        assert f2.stroke_events[3].slot_abstain_reason == SlotAbstainReason.TRANSIENT_NOISE

        # Bar 3: C -> D switch with stray open E2 hit -> extra_open_strings contains 0.
        b3_raw = array("f", [0.0]) * n_samples
        d_frets = OPEN_GUITAR_CHORD_VOICINGS["D"].valid_voicings[0]
        _mix(
            b3_raw,
            generate_chord_strum(
                TUNING,
                d_frets,
                onset_s=0.0,
                direction="D",
                duration_s=dur_s,
                stray_open_strings=(0,),
                seed=11,
            ),
        )
        _mix(
            b3_raw,
            generate_chord_strum(
                TUNING, d_frets, onset_s=0.5, direction="U", duration_s=dur_s, seed=12
            ),
        )
        bar3_audio, loop3 = build_captured_bar(b3_raw)
        req3 = StrumBarRequest(
            exercise_id="int_4bar_001",
            bar_index=3,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=2000.0,
            loopback_offset_ms=loop3,
            tuning_offset_cents_max=tuning_cents,
            prev_chord=OPEN_GUITAR_CHORD_VOICINGS["C"],
            expected_slots=_slots_for(["D", "D"], [StrokeLabel.DOWN, StrokeLabel.UP]),
        )
        j3 = score_strum_bar_json(bar3_audio, guitar, req3)
        validate_telemetry_json(j3)
        f3 = from_json(j3)
        assert f3.abstain_reason == AbstainReason.NONE
        assert f3.wrist_vision_summary is None
        assert f3.chord_switch_delay_ms is not None
        assert 0 in f3.stroke_events[0].extra_open_strings
        assert f3.stroke_events[0].strings_missing == ()
        assert f3.stroke_events[1].extra_open_strings == ()
