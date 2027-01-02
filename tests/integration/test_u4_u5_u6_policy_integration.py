"""Integration tests: real U1-U4 audio scoring + U5 15-drill DAG + U6 policy engine."""

from __future__ import annotations

from array import array
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import dhadak
from dhadak.audio_capture import NATIVE_SAMPLE_RATE_HZ, LoopbackSource
from dhadak.diagnosis_aggregator import AggregatorConfig, FaultKind, aggregate_diagnosis
from dhadak.drill_catalog import load_starter_drill, load_starter_drills
from dhadak.dsp import AbstainReason
from dhadak.instrument_profile import get_seed_profile
from dhadak.pedagogy_policy import (
    DrillGraph,
    LadderAction,
    evaluate_policy,
    initial_ladder_state,
)
from dhadak.playability_validator import event_to_chord_voicing
from dhadak.strum_scorer import ExpectedSlot, StrumBarRequest, score_strum_bar_json
from dhadak.tab_json_schema import TabLesson
from dhadak.telemetry_schema import (
    AccentLevel,
    DiagnosticTelemetryFrame,
    GestureType,
    StrokeLabel,
    Subdivision,
    from_json,
)
from tests.fixtures.audio_synth import generate_chord_strum, generate_mute_burst
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
_GESTURE_MAP = {
    "strum": GestureType.STRUM,
    "chuck": GestureType.CHUCK,
    "palm_mute": GestureType.PALM_MUTE,
}
_ACCENT_MAP = {
    "strong": AccentLevel.STRONG,
    "normal": AccentLevel.NORMAL,
    "light": AccentLevel.LIGHT,
    "ghost": AccentLevel.GHOST,
}
_ACCENT_GAIN = {
    "strong": 1.0,
    "normal": 0.55,
    "light": 0.30,
    "ghost": 0.25,
}
_CHUCK_DRILL_GAINS = {
    "strong": 1.0,
    "normal": 0.70,
    "light": 0.55,
    "ghost": 0.45,
}


def _mix(dst: array, src: array, gain: float = 1.0) -> None:
    for i in range(min(len(dst), len(src))):
        dst[i] = max(-1.0, min(1.0, dst[i] + src[i] * gain))


def _lesson_to_request(
    lesson: TabLesson,
    profile_id: str,
    *,
    bar_index: int,
    bpm: float,
) -> tuple[StrumBarRequest, float]:
    beat_dur_ms = 60_000.0 / bpm
    bar_dur_ms = beat_dur_ms * lesson.meter.num
    slots: list[ExpectedSlot] = []
    for ev in lesson.events:
        beat_pos = float(ev.beat_slot) - 1.0
        frac = round(beat_pos % 1.0, 2)
        subdiv = Subdivision.QUARTER if frac == 0.0 else Subdivision.EIGHTH
        if ev.gesture.type == "chuck":
            chord = event_to_chord_voicing(lesson.events[0], profile_id, capo_fret=0)
            direction = StrokeLabel.CHUCK
        else:
            chord = event_to_chord_voicing(ev, profile_id, capo_fret=0)
            direction = StrokeLabel.DOWN if ev.gesture.direction == "down" else StrokeLabel.UP
        slots.append(
            ExpectedSlot(
                beat_position=beat_pos,
                chord=chord,
                subdivision=subdiv,
                expected_direction=direction,
                gesture=_GESTURE_MAP[ev.gesture.type],
                accent=_ACCENT_MAP[ev.accent],
            )
        )
    req = StrumBarRequest(
        exercise_id=lesson.lesson_id,
        bar_index=bar_index,
        meter_num=lesson.meter.num,
        meter_den=lesson.meter.den,
        target_bpm=bpm,
        bar_start_ms=0.0,
        bar_duration_ms=bar_dur_ms,
        swing_ratio=lesson.meter.swing_ratio,
        loopback_offset_ms=0.0,
        loopback_source=LoopbackSource.CHIRP_SAFE_DB,
        tuning_offset_cents_max=1.5,
        expected_slots=tuple(slots),
    )
    return req, bar_dur_ms / 1000.0


def _synth_lesson_bar(
    lesson: TabLesson,
    midi_tuning: tuple[int, ...],
    bpm: float,
    *,
    profile_id: str = "guitar_steel_standard",
    delay_from_slot: int | None = None,
    delay_s: float = 0.0,
    stray_open_slot: int | None = None,
    stray_strings: tuple[int, ...] = (),
    accent_gains: dict[str, float] | None = None,
) -> tuple[array, StrumBarRequest]:
    req, bar_dur_s = _lesson_to_request(lesson, profile_id, bar_index=0, bpm=bpm)
    dur_s = bar_dur_s + 0.6
    n_samples = int(round(dur_s * NATIVE_SAMPLE_RATE_HZ))
    buf = array("f", [0.0]) * n_samples
    beat_s = 60.0 / bpm
    gains = _ACCENT_GAIN if accent_gains is None else accent_gains
    for idx, ev in enumerate(lesson.events):
        onset_s = (float(ev.beat_slot) - 1.0) * beat_s
        if delay_from_slot is not None and idx >= delay_from_slot:
            onset_s += delay_s
        accent_gain = gains[ev.accent]
        if ev.gesture.type == "chuck":
            seg = generate_mute_burst(dur_s, onset_s=onset_s, kind="chuck", seed=idx + 10)
        else:
            frets = ev.voicings_for(profile_id)[0]
            direction = "D" if ev.gesture.direction == "down" else "U"
            extra = (
                stray_strings if (stray_open_slot is not None and idx == stray_open_slot) else ()
            )
            seg = generate_chord_strum(
                midi_tuning,
                frets,
                onset_s=onset_s,
                direction=direction,
                duration_s=dur_s,
                pluck_dur_s=max(0.25, min(0.35, beat_s * 0.8)),
                gain=accent_gain,
                stray_open_strings=extra,
                seed=idx + 1,
            )
        _mix(buf, seg, gain=accent_gain if ev.gesture.type == "chuck" else 1.0)
    return buf, req


def _score_frame(
    audio: array,
    profile: dhadak.InstrumentProfile,
    req: StrumBarRequest,
) -> DiagnosticTelemetryFrame:
    return from_json(
        score_strum_bar_json(audio, profile, req, sample_rate_hz=NATIVE_SAMPLE_RATE_HZ)
    )


@pytest.mark.integration
def test_u4_u5_u6_full_pipeline_progression_abstention_recovery_and_fatigue(
    tmp_path: Path,
) -> None:
    with assert_no_raw_media_written(REPO_ROOT), assert_no_raw_media_written(tmp_path):
        steel = get_seed_profile("guitar_steel_standard")
        drills = load_starter_drills()
        graph = DrillGraph(drills)
        assert len(graph.lessons) == 15
        assert len(graph.topo_order) == 15
        assert graph.topo_order[0] == "guitar_open_em_g_intro"
        assert graph.topo_order[1] == "guitar_open_c_am_intro"

        em_g = load_starter_drill("guitar_open_em_g_intro")
        c_am = load_starter_drill("guitar_open_c_am_intro")
        chuck_drill = load_starter_drill("guitar_pop_44_chuck_backbeat")

        state = initial_ladder_state(graph)
        assert state.current_exercise_id == "guitar_open_em_g_intro"
        assert state.current_bpm == 60.0

        # Synthesize a real clean Em->G bar scored by libtutorcore U4.
        clean_audio, clean_req = _synth_lesson_bar(em_g, steel.midi_tuning, 60.0)
        clean_frame = _score_frame(clean_audio, steel, clean_req)
        assert clean_frame.abstain_reason == AbstainReason.NONE
        clean_summary = aggregate_diagnosis([clean_frame], lesson=em_g)
        assert clean_summary.is_clean_rep is True

        nudge_count = 0

        # 1) Abstention mid-streak (real silent bar scored by U4) preserves clean_streak.
        d1 = evaluate_policy(clean_summary, state, graph, elapsed_seconds=100.0)
        nudge_count += int(d1.fatigue_break_nudge)
        assert d1.ladder_action == LadderAction.CLEAN_PROGRESS
        assert d1.next_state.clean_streak == 1

        silent_audio = array("f", [0.0]) * len(clean_audio)
        silent_frame = _score_frame(silent_audio, steel, clean_req)
        assert silent_frame.abstain_reason == AbstainReason.SILENT
        silent_summary = aggregate_diagnosis([silent_frame], lesson=em_g)
        assert silent_summary.all_abstained is True
        d_abs = evaluate_policy(silent_summary, d1.next_state, graph, elapsed_seconds=10.0)
        nudge_count += int(d_abs.fatigue_break_nudge)
        assert d_abs.ladder_action == LadderAction.PAUSE_ABSTAIN
        assert d_abs.abstain_reason == AbstainReason.SILENT
        assert d_abs.next_state.clean_streak == 1
        assert d_abs.next_state.fail_streak == 0
        assert d_abs.next_state.completed_exercise_ids == frozenset()

        # Mixed real 2-bar window (silent + clean) ignores the silent bar.
        mixed_summary = aggregate_diagnosis([silent_frame, clean_frame], lesson=em_g)
        assert mixed_summary.is_clean_rep is True
        assert mixed_summary.scored_bar_count == 1
        assert mixed_summary.abstained_bar_count == 1

        # 2) Complete mastery streak -> +5% BPM, then from ceiling advance to C/Am drill.
        d2 = evaluate_policy(clean_summary, d_abs.next_state, graph, elapsed_seconds=100.0)
        nudge_count += int(d2.fatigue_break_nudge)
        d3 = evaluate_policy(clean_summary, d2.next_state, graph, elapsed_seconds=100.0)
        nudge_count += int(d3.fatigue_break_nudge)
        assert d3.ladder_action == LadderAction.SPEED_UP
        assert d3.target_bpm == 63.0

        # Advance BPM to ceiling (75.0) and complete Em/G to unlock topo[1] (C/Am).
        cur = d3.next_state
        while cur.current_exercise_id == "guitar_open_em_g_intro":
            step = evaluate_policy(clean_summary, cur, graph, elapsed_seconds=5.0)
            nudge_count += int(step.fatigue_break_nudge)
            cur = step.next_state
            if cur.current_exercise_id != "guitar_open_em_g_intro":
                assert step.ladder_action == LadderAction.ADVANCE_DRILL
        assert cur.current_exercise_id == "guitar_open_c_am_intro"
        assert graph.prerequisites_satisfied(cur.current_exercise_id, cur.completed_exercise_ids)
        assert cur.current_bpm == 60.0

        # 3) Real fault bar on C/Am (stray open E2 string 0 on C chord) -> simplify (-15% & tier-1).
        stray_audio, stray_req = _synth_lesson_bar(
            c_am,
            steel.midi_tuning,
            60.0,
            stray_open_slot=0,
            stray_strings=(0,),
        )
        stray_frame = _score_frame(stray_audio, steel, stray_req)
        assert stray_frame.abstain_reason == AbstainReason.NONE
        stray_summary = aggregate_diagnosis([stray_frame], lesson=c_am)
        assert FaultKind.ARTICULATION_BUZZ in stray_summary.detected_faults
        buzz_anchors = stray_summary.anchors_for(FaultKind.ARTICULATION_BUZZ)
        assert buzz_anchors.string_cue == "string 1"
        with pytest.raises(FrozenInstanceError):
            buzz_anchors.string_cue = "string 2"  # type: ignore[misc]

        f_state = cur
        for _ in range(3):
            f_dir = evaluate_policy(stray_summary, f_state, graph, elapsed_seconds=200.0)
            nudge_count += int(f_dir.fatigue_break_nudge)
            f_state = f_dir.next_state
        assert f_dir.ladder_action == LadderAction.SIMPLIFY
        assert f_dir.target_bpm == 51.0
        assert f_dir.simplification_tier == "simple_strum"
        # Fatigue break nudge fired exactly once across >= 900.0 s in the simulation above.
        assert nudge_count == 1
        assert f_state.fatigue_nudged is True
        assert f_state.active_practice_seconds >= 900.0
        d_post = evaluate_policy(stray_summary, f_state, graph, elapsed_seconds=30.0)
        assert d_post.fatigue_break_nudge is False

        # 4) Slow chord switch on real Em/G bar anchors switched-to "G" (never opening "Em").
        slow_emg_audio, slow_emg_req = _synth_lesson_bar(
            em_g, steel.midi_tuning, 60.0, delay_from_slot=2, delay_s=0.17
        )
        slow_emg_frame = _score_frame(slow_emg_audio, steel, slow_emg_req)
        assert slow_emg_frame.chord_switch_delay_ms is not None
        assert slow_emg_frame.chord_switch_delay_ms > 150.0
        slow_emg_sum = aggregate_diagnosis(
            [slow_emg_frame],
            lesson=em_g,
            config=AggregatorConfig(chord_switch_threshold_ms=150.0),
        )
        assert FaultKind.CHORD_SWITCH in slow_emg_sum.detected_faults
        assert slow_emg_sum.anchors_for(FaultKind.CHORD_SWITCH).chord == "G"

        # 5) Slow chord switch on real pop chuck drill anchors "C" (skipping percussive CHUCK).
        slow_chuck_audio, slow_chuck_req = _synth_lesson_bar(
            chuck_drill,
            steel.midi_tuning,
            60.0,
            delay_from_slot=4,
            delay_s=0.17,
            accent_gains=_CHUCK_DRILL_GAINS,
        )
        slow_chuck_frame = _score_frame(slow_chuck_audio, steel, slow_chuck_req)
        assert slow_chuck_frame.abstain_reason == AbstainReason.NONE
        assert slow_chuck_frame.chord_switch_delay_ms is not None
        assert slow_chuck_frame.chord_switch_delay_ms > 150.0
        slow_chuck_sum = aggregate_diagnosis([slow_chuck_frame], lesson=chuck_drill)
        assert FaultKind.CHORD_SWITCH in slow_chuck_sum.detected_faults
        assert slow_chuck_sum.anchors_for(FaultKind.CHORD_SWITCH).chord == "C"


@pytest.mark.integration
def test_package_reexports_u6_public_api() -> None:
    expected_u6_exports = (
        "AggregatorConfig",
        "DEFAULT_BPM_ADVANCE_FACTOR",
        "DEFAULT_BPM_SIMPLIFY_FACTOR",
        "DEFAULT_CHORD_SWITCH_THRESHOLD_MS",
        "DEFAULT_FATIGUE_THRESHOLD_SECONDS",
        "DEFAULT_MAX_SPEED_FACTOR",
        "DEFAULT_MIN_DIRECTION_CONFIDENCE",
        "DEFAULT_MIN_SPEED_FACTOR",
        "DiagnosisSummary",
        "DrillGraph",
        "FAULT_PRIORITY_ORDER",
        "FactualAnchors",
        "FaultKind",
        "LadderAction",
        "LadderState",
        "MASTERY_STREAK_TARGET",
        "MAX_FATIGUE_THRESHOLD_SECONDS",
        "MAX_WINDOW_BARS",
        "MIN_FATIGUE_THRESHOLD_SECONDS",
        "MIN_WINDOW_BARS",
        "PolicyConfig",
        "PolicyDirective",
        "SIMPLIFY_STREAK_TARGET",
        "aggregate_diagnosis",
        "evaluate_policy",
        "initial_ladder_state",
    )
    for name in expected_u6_exports:
        assert hasattr(dhadak, name), f"missing dhadak.{name}"
        assert name in dhadak.__all__, f"missing {name} in dhadak.__all__"
    assert dhadak.__all__ == sorted(dhadak.__all__)
