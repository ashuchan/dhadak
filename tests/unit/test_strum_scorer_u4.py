"""Unit tests for Issue #4 [U4]: bar-end chord, rhythm, direction & telemetry v1.1 scorer."""

from __future__ import annotations

import copy
import ctypes
import json
import math
from array import array

import pytest

import dhadak
from dhadak.audio_capture import LoopbackSource
from dhadak.dsp import AbstainReason, SlotAbstainReason
from dhadak.instrument_profile import get_seed_profile, with_overrides
from dhadak.strum_scorer import (
    OPEN_GUITAR_CHORD_VOICINGS,
    ChordVoicing,
    ExpectedSlot,
    StrumBarRequest,
    _CChordVoicing,
    _CExpectedSlot,
    _CStrokeEvent,
    _CStrumBarRequest,
    _CTelemetryFrame,
    _CTimingDrift,
    abstain_reason_name,
    loopback_source_name,
    score_strum_bar,
    score_strum_bar_json,
    slot_abstain_reason_name,
    stroke_articulation_name,
    stroke_label_name,
    timing_drift_label_name,
)
from dhadak.telemetry_schema import (
    ABSTAIN_REASON_TO_STR,
    LOOPBACK_SOURCE_TO_STR,
    SLOT_ABSTAIN_REASON_TO_STR,
    STROKE_ARTICULATION_TO_STR,
    STROKE_LABEL_TO_STR,
    TIMING_DRIFT_TO_STR,
    AccentLevel,
    DiagnosticTelemetryFrame,
    GestureType,
    StrokeArticulation,
    StrokeEvent,
    StrokeLabel,
    Subdivision,
    TimingDrift,
    TimingDriftLabel,
    VisualStroke,
    WristVisionSummary,
    from_dict,
    from_json,
    validate_telemetry_dict,
    validate_telemetry_json,
)
from tests.fixtures.audio_synth import (
    DEFAULT_SAMPLE_RATE,
    add_fft_pink_noise,
    generate_chord_strum,
    generate_cough_knock_burst,
    generate_mute_burst,
    generate_speech_bleed_burst,
    generate_string_pluck,
)


def _mix(dst: array, src: array, offset_s: float = 0.0, gain: float = 1.0) -> None:
    off = int(round(offset_s * DEFAULT_SAMPLE_RATE))
    limit = min(len(dst), off + len(src))
    for i in range(max(0, off), limit):
        dst[i] = max(-1.0, min(1.0, dst[i] + src[i - off] * gain))


def _make_bar_audio(
    chord_frets: tuple[int, ...],
    times_s: list[float],
    directions: list[str],
    *,
    duration_s: float = 2.4,
    capo_fret: int = 0,
    gains: list[float] | None = None,
    spread_s: float = 0.008,
    fade_out_s: float = 0.0,
    pluck_dur_s: float = 0.55,
    omitted_strings: tuple[int, ...] = (),
    stray_open_strings: tuple[int, ...] = (),
    string_modes: tuple[str, ...] | None = None,
    rolloff_db_oct: float | None = None,
) -> array:
    buf = array("f", [0.0]) * int(round(duration_s * DEFAULT_SAMPLE_RATE))
    tuning = (40, 45, 50, 55, 59, 64)
    for idx, (t_s, direction) in enumerate(zip(times_s, directions, strict=True)):
        gain = 1.0 if gains is None else gains[idx]
        strum = generate_chord_strum(
            tuning,
            chord_frets,
            capo_fret=capo_fret,
            onset_s=t_s,
            direction=direction,
            duration_s=duration_s,
            pluck_dur_s=pluck_dur_s,
            spread_s=spread_s,
            fade_out_s=fade_out_s,
            gain=gain,
            omitted_strings=omitted_strings,
            stray_open_strings=stray_open_strings,
            string_modes=string_modes,
            rolloff_db_oct=rolloff_db_oct,
            seed=idx * 17,
        )
        _mix(buf, strum)
    return buf


def _slots(
    chord: ChordVoicing,
    beats: list[float],
    dirs: list[StrokeLabel],
    *,
    subdiv: Subdivision = Subdivision.QUARTER,
    gestures: list[GestureType] | None = None,
    accents: list[AccentLevel] | None = None,
) -> tuple[ExpectedSlot, ...]:
    out: list[ExpectedSlot] = []
    for i, (b, d) in enumerate(zip(beats, dirs, strict=True)):
        out.append(
            ExpectedSlot(
                beat_position=b,
                chord=chord,
                subdivision=subdiv,
                expected_direction=d,
                gesture=GestureType.STRUM if gestures is None else gestures[i],
                accent=AccentLevel.NORMAL if accents is None else accents[i],
            )
        )
    return tuple(out)


def _sample_valid_dict() -> dict:
    return {
        "schema_version": "1.1.0",
        "instrument_profile_id": "guitar_steel_standard",
        "exercise_id": "guitar_open_001",
        "bar_index": 0,
        "meter": "4/4",
        "target_bpm": 120.0,
        "swing_ratio": 0.50,
        "capo_fret": 0,
        "loopback_offset_ms": 118.4,
        "loopback_source": "chirp_safe_db",
        "snr_db": 28.0,
        "clipping_flag": False,
        "rt60_proxy_ms": 120.0,
        "tuning_offset_cents_max": 3.0,
        "confidence": 0.91,
        "abstain_reason": None,
        "timing_drift": {
            "mean_ms": -12.0,
            "slope_ms_per_beat": -2.5,
            "iqr_ms": 8.0,
            "label": "slight_rush",
        },
        "chord_switch_delay_ms": None,
        "stroke_events": [
            {
                "slot": 0,
                "expected": "D",
                "detected": "D",
                "dir_conf": 0.9,
                "onset_err_ms": -2.0,
                "rms_rel_db": 0.0,
                "accent_ok": True,
                "articulation": "clean",
                "strings_missing": [],
                "extra_open_strings": [],
                "slot_abstain_reason": None,
            }
        ],
        "wrist_vision_summary": None,
    }


@pytest.mark.unit
def test_c_abi_struct_sizes_and_zero_enum_drift() -> None:
    assert ctypes.sizeof(_CChordVoicing) == 392
    assert ctypes.sizeof(_CExpectedSlot) == 416
    assert ctypes.sizeof(_CStrumBarRequest) == 13848
    assert ctypes.sizeof(_CTimingDrift) == 32
    assert ctypes.sizeof(_CStrokeEvent) == 168
    assert ctypes.sizeof(_CTelemetryFrame) == 11040

    for src in LoopbackSource:
        assert loopback_source_name(src) == LOOPBACK_SOURCE_TO_STR[src]
    assert loopback_source_name(99) is None

    for reason in AbstainReason:
        native = abstain_reason_name(reason)
        if reason == AbstainReason.NONE:
            assert native == "NONE" and ABSTAIN_REASON_TO_STR[reason] is None
        else:
            assert native == ABSTAIN_REASON_TO_STR[reason]
    assert abstain_reason_name(-1) is None

    for s_reason in SlotAbstainReason:
        native = slot_abstain_reason_name(s_reason)
        if s_reason == SlotAbstainReason.NONE:
            assert native == "NONE" and SLOT_ABSTAIN_REASON_TO_STR[s_reason] is None
        else:
            assert native == SLOT_ABSTAIN_REASON_TO_STR[s_reason]
    assert slot_abstain_reason_name(99) is None

    for lbl in TimingDriftLabel:
        assert timing_drift_label_name(lbl) == TIMING_DRIFT_TO_STR[lbl]
    assert timing_drift_label_name(99) is None

    for sl in StrokeLabel:
        assert stroke_label_name(sl) == STROKE_LABEL_TO_STR[sl]
    assert stroke_label_name(99) is None

    for art in StrokeArticulation:
        assert stroke_articulation_name(art) == STROKE_ARTICULATION_TO_STR[art]
    assert stroke_articulation_name(99) is None

    assert dhadak.score_strum_bar is score_strum_bar


@pytest.mark.unit
@pytest.mark.parametrize("chord_name", ["Em", "G", "C", "D", "Am", "A", "E"])
def test_open_chords_clean_and_direction(chord_name: str) -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    chord = OPEN_GUITAR_CHORD_VOICINGS[chord_name]
    frets = chord.valid_voicings[0]
    buf = _make_bar_audio(frets, [0.0, 0.5], ["D", "U"], duration_s=1.2, pluck_dur_s=0.35)
    req = StrumBarRequest(
        exercise_id=f"open_{chord_name}",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1000.0,
        expected_slots=_slots(
            chord,
            [0.0, 1.0],
            [StrokeLabel.DOWN, StrokeLabel.UP],
        ),
    )
    frame = score_strum_bar(buf, guitar, req)
    assert frame.abstain_reason == AbstainReason.NONE
    assert frame.chord_switch_delay_ms is None
    assert frame.wrist_vision_summary is None
    assert len(frame.stroke_events) == 2
    assert frame.stroke_events[0].detected == StrokeLabel.DOWN
    assert frame.stroke_events[1].detected == StrokeLabel.UP
    assert all(ev.articulation == StrokeArticulation.CLEAN for ev in frame.stroke_events)
    assert all(ev.strings_missing == () for ev in frame.stroke_events)
    assert all(ev.extra_open_strings == () for ev in frame.stroke_events)
    payload = frame.to_json()
    parsed = validate_telemetry_json(payload)
    assert len(parsed) == 20
    assert len(parsed["stroke_events"][0]) == 11


@pytest.mark.unit
def test_g_alt_voicing_clean_down_and_up() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    g_dual = OPEN_GUITAR_CHORD_VOICINGS["G"]
    g_alt_frets = g_dual.valid_voicings[1]
    assert g_alt_frets == (3, 2, 0, 0, 3, 3)
    g_alt_only = ChordVoicing(g_dual.pitch_class_mask, (g_alt_frets,))
    buf = _make_bar_audio(g_alt_frets, [0.0, 0.5], ["D", "U"], duration_s=1.2, pluck_dur_s=0.35)
    for chord in (g_dual, g_alt_only):
        req = StrumBarRequest(
            exercise_id="g_alt_clean",
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=1000.0,
            expected_slots=_slots(chord, [0.0, 1.0], [StrokeLabel.DOWN, StrokeLabel.UP]),
        )
        frame = score_strum_bar(buf, guitar, req)
        assert frame.abstain_reason == AbstainReason.NONE
        assert len(frame.stroke_events) == 2
        assert [ev.detected for ev in frame.stroke_events] == [StrokeLabel.DOWN, StrokeLabel.UP]
        assert all(ev.articulation == StrokeArticulation.CLEAN for ev in frame.stroke_events)
        assert all(ev.strings_missing == () for ev in frame.stroke_events)
        assert all(ev.extra_open_strings == () for ev in frame.stroke_events)


@pytest.mark.unit
def test_sixteenth_note_straight_swung_and_natural_tails() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    em = OPEN_GUITAR_CHORD_VOICINGS["Em"]
    beats = [0.0, 0.25, 0.5, 0.75]
    expected_dirs = [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP]

    # Dry 120 BPM straight & swung 16th-note bars with natural 0.45 s ringing tails must not
    # trigger false-positive HIGH_REVERB or phantom release onsets.
    for ex_id, swing in (("s16_120_ring", 0.50), ("sw16_120_ring", 0.67)):
        beat_s = 60.0 / 120.0
        times_s = [0.0, 0.5 * swing * beat_s, 0.5 * beat_s, (0.5 + 0.5 * swing) * beat_s]
        buf = _make_bar_audio(
            em.valid_voicings[0],
            times_s,
            ["D", "U", "D", "U"],
            duration_s=2.2,
            pluck_dur_s=0.45,
        )
        req = StrumBarRequest(
            exercise_id=ex_id,
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            swing_ratio=swing,
            bar_start_ms=0.0,
            bar_duration_ms=2000.0,
            expected_slots=_slots(em, beats, expected_dirs, subdiv=Subdivision.SIXTEENTH),
        )
        frame = score_strum_bar(buf, guitar, req)
        assert frame.abstain_reason == AbstainReason.NONE
        assert frame.rt60_proxy_ms <= 450.0
        assert len(frame.stroke_events) == 4
        assert all(abs(ev.onset_err_ms) <= 30.0 for ev in frame.stroke_events)

    # Short-pluck straight & swung 16th-note bars with 10 ms release fade achieve exact 4 events,
    # exact D/U/D/U directions, and tight timing alignment.
    for ex_id, bpm, swing, pluck_dur_s, max_err_ms in (
        ("s16_120_fade", 120.0, 0.50, 0.075, 20.0),
        ("sw16_120_fade", 120.0, 0.67, 0.075, 20.0),
        ("s16_80_fade", 80.0, 0.50, 0.16, 30.0),
    ):
        beat_s = 60.0 / bpm
        times_s = [0.0, 0.5 * swing * beat_s, 0.5 * beat_s, (0.5 + 0.5 * swing) * beat_s]
        buf = _make_bar_audio(
            em.valid_voicings[0],
            times_s,
            ["D", "U", "D", "U"],
            duration_s=2.2,
            pluck_dur_s=pluck_dur_s,
            fade_out_s=0.010,
        )
        req = StrumBarRequest(
            exercise_id=ex_id,
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=bpm,
            swing_ratio=swing,
            bar_start_ms=0.0,
            bar_duration_ms=2000.0,
            expected_slots=_slots(em, beats, expected_dirs, subdiv=Subdivision.SIXTEENTH),
        )
        frame = score_strum_bar(buf, guitar, req)
        assert frame.abstain_reason == AbstainReason.NONE
        assert len(frame.stroke_events) == 4
        assert [ev.detected for ev in frame.stroke_events] == expected_dirs
        assert all(abs(ev.onset_err_ms) <= max_err_ms for ev in frame.stroke_events)


@pytest.mark.unit
def test_missing_strings_stray_bass_capo_and_nylon() -> None:
    steel = get_seed_profile("guitar_steel_standard")
    nylon = get_seed_profile("guitar_classical_nylon")
    em = OPEN_GUITAR_CHORD_VOICINGS["Em"]
    d_chord = OPEN_GUITAR_CHORD_VOICINGS["D"]

    # Em missing B3 (idx 4) and E4 (idx 5) on both steel and nylon profiles.
    for prof, rolloff in ((steel, -6.0), (nylon, -10.5)):
        for omit in ((4,), (5,)):
            buf = _make_bar_audio(
                em.valid_voicings[0],
                [0.05],
                ["D"],
                duration_s=0.9,
                omitted_strings=omit,
                rolloff_db_oct=rolloff,
            )
            req = StrumBarRequest(
                exercise_id="miss_str",
                bar_index=0,
                meter_num=4,
                meter_den=4,
                target_bpm=120.0,
                bar_start_ms=0.0,
                bar_duration_ms=800.0,
                expected_slots=_slots(em, [0.0], [StrokeLabel.DOWN]),
            )
            frame = score_strum_bar(buf, prof, req)
            assert omit[0] in frame.stroke_events[0].strings_missing
            assert frame.stroke_events[0].extra_open_strings == ()

    # Stray open E2 (0) and A2 (1) on D chord (where strings 0 and 1 are muted -1).
    stray_buf = _make_bar_audio(
        d_chord.valid_voicings[0],
        [0.05],
        ["D"],
        duration_s=0.9,
        stray_open_strings=(0, 1),
    )
    d_req = StrumBarRequest(
        exercise_id="stray_bass",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=800.0,
        expected_slots=_slots(d_chord, [0.0], [StrokeLabel.DOWN]),
    )
    stray_frame = score_strum_bar(stray_buf, steel, d_req)
    assert 0 in stray_frame.stroke_events[0].extra_open_strings
    assert 1 in stray_frame.stroke_events[0].extra_open_strings
    assert stray_frame.stroke_events[0].strings_missing == ()

    # Capo fret 5 + left-handed orientation.
    capo5 = with_overrides(steel, capo_fret=5, handedness="left")
    capo_buf = _make_bar_audio(
        d_chord.valid_voicings[0], [0.05], ["D"], duration_s=0.9, capo_fret=5
    )
    capo_frame = score_strum_bar(capo_buf, capo5, d_req)
    assert capo_frame.abstain_reason == AbstainReason.NONE
    assert capo_frame.capo_fret == 5
    assert capo_frame.stroke_events[0].detected == StrokeLabel.DOWN
    assert capo_frame.stroke_events[0].articulation == StrokeArticulation.CLEAN
    assert capo_frame.stroke_events[0].strings_missing == ()
    assert capo_frame.stroke_events[0].extra_open_strings == ()

    # Pitch-class-mask-only chord (no explicit voicings) succeeds cleanly.
    mask_only = ChordVoicing(em.pitch_class_mask, ())
    mask_buf = _make_bar_audio(em.valid_voicings[0], [0.0], ["D"], duration_s=0.9)
    mask_req = StrumBarRequest(
        exercise_id="mask_only",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=800.0,
        expected_slots=_slots(mask_only, [0.0], [StrokeLabel.DOWN]),
    )
    mask_frame = score_strum_bar(mask_buf, steel, mask_req)
    assert mask_frame.abstain_reason == AbstainReason.NONE
    assert mask_frame.stroke_events[0].detected == StrokeLabel.DOWN
    assert mask_frame.stroke_events[0].strings_missing == ()
    assert mask_frame.stroke_events[0].extra_open_strings == ()

    # Completely wrong chord voicing (D played when Em is expected) lowers confidence
    # and reports missing chord strings.
    clean_em_buf = _make_bar_audio(
        em.valid_voicings[0], [0.0, 0.5], ["D", "U"], duration_s=1.2, pluck_dur_s=0.35
    )
    wrong_chord_buf = _make_bar_audio(
        d_chord.valid_voicings[0], [0.0, 0.5], ["D", "U"], duration_s=1.2, pluck_dur_s=0.35
    )
    em_expect_req = StrumBarRequest(
        exercise_id="wrong_chord",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1000.0,
        expected_slots=_slots(em, [0.0, 1.0], [StrokeLabel.DOWN, StrokeLabel.UP]),
    )
    clean_em_frame = score_strum_bar(clean_em_buf, steel, em_expect_req)
    wrong_chord_frame = score_strum_bar(wrong_chord_buf, steel, em_expect_req)
    assert clean_em_frame.abstain_reason == AbstainReason.NONE
    assert wrong_chord_frame.abstain_reason == AbstainReason.NONE
    assert wrong_chord_frame.confidence < clean_em_frame.confidence
    assert 0 in wrong_chord_frame.stroke_events[0].strings_missing
    assert 1 in wrong_chord_frame.stroke_events[0].strings_missing
    assert wrong_chord_frame.stroke_events[1].strings_missing != ()


@pytest.mark.unit
def test_loopback_no_double_subtraction_and_all_drift_labels() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    em = OPEN_GUITAR_CHORD_VOICINGS["Em"]
    loop_ms = 118.4

    def run_offsets(offsets_ms: list[float], loopback: float = 100.0) -> DiagnosticTelemetryFrame:
        times = [(0.5 * i) + (loopback + offsets_ms[i]) * 0.001 for i in range(len(offsets_ms))]
        buf = _make_bar_audio(
            em.valid_voicings[0],
            times,
            ["D" if i % 2 == 0 else "U" for i in range(len(offsets_ms))],
            duration_s=2.6,
        )
        req = StrumBarRequest(
            exercise_id="drift_test",
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=2100.0,
            loopback_offset_ms=loopback,
            expected_slots=_slots(
                em,
                [float(i) for i in range(len(offsets_ms))],
                [
                    StrokeLabel.DOWN if i % 2 == 0 else StrokeLabel.UP
                    for i in range(len(offsets_ms))
                ],
            ),
        )
        return score_strum_bar(buf, guitar, req)

    on_time = run_offsets([0.0, 0.0, 0.0, 0.0], loopback=loop_ms)
    assert on_time.loopback_offset_ms == pytest.approx(loop_ms)
    assert abs(on_time.timing_drift.mean_ms) <= 10.0
    assert on_time.timing_drift.label == TimingDriftLabel.ON_TIME

    assert (
        run_offsets([-18.0, -18.0, -18.0, -18.0]).timing_drift.label == TimingDriftLabel.SLIGHT_RUSH
    )
    assert run_offsets([-45.0, -45.0, -45.0, -45.0]).timing_drift.label == TimingDriftLabel.RUSHING
    assert run_offsets([18.0, 18.0, 18.0, 18.0]).timing_drift.label == TimingDriftLabel.SLIGHT_DRAG
    assert run_offsets([45.0, 45.0, 45.0, 45.0]).timing_drift.label == TimingDriftLabel.DRAGGING
    assert (
        run_offsets([-28.0, 28.0, -28.0, 28.0]).timing_drift.label == TimingDriftLabel.UNEVEN_GROOVE
    )

    decel = run_offsets([-30.0, -10.0, 10.0, 30.0])
    assert decel.timing_drift.slope_ms_per_beat > 15.0
    assert decel.timing_drift.iqr_ms >= 20.0

    accel = run_offsets([0.0, -10.0, -20.0, -30.0])
    assert accel.timing_drift.slope_ms_per_beat < -5.0


@pytest.mark.unit
def test_rhythm_meters_swing_missed_extra_and_accents() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    em = OPEN_GUITAR_CHORD_VOICINGS["Em"]

    # 4/4 swung 8ths (swing_ratio = 0.67), 3/4, 6/8, 12/8, triplet.
    swing = 0.67
    sw_beats = [0.0, 0.5, 1.0, 1.5]
    sw_times = [0.0, 0.5 * swing, 0.5, 0.5 * (1.0 + swing)]
    sw_buf = _make_bar_audio(
        em.valid_voicings[0], sw_times, ["D", "U", "D", "U"], duration_s=1.8, pluck_dur_s=0.18
    )
    sw_req = StrumBarRequest(
        exercise_id="swing_8th",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        swing_ratio=swing,
        bar_start_ms=0.0,
        bar_duration_ms=1400.0,
        expected_slots=_slots(
            em,
            sw_beats,
            [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP],
            subdiv=Subdivision.EIGHTH,
        ),
    )
    sw_frame = score_strum_bar(sw_buf, guitar, sw_req)
    assert len(sw_frame.stroke_events) == 4
    # Slot 2 may abstain to DIRECTION_UNKNOWN under the overlapping swung slot-1 tail,
    # so assert no wrong-direction guess and verify tight timing alignment.
    assert all(
        ev.detected in (ev.expected, StrokeLabel.DIRECTION_UNKNOWN) for ev in sw_frame.stroke_events
    )
    assert sw_frame.stroke_events[0].detected == StrokeLabel.DOWN
    assert sw_frame.stroke_events[1].detected == StrokeLabel.UP
    assert sw_frame.stroke_events[3].detected == StrokeLabel.UP
    assert all(abs(ev.onset_err_ms) <= 15.0 for ev in sw_frame.stroke_events)
    assert sw_frame.timing_drift.label == TimingDriftLabel.ON_TIME

    # Missed slot 1 + extra hit at 1.25s + distance-invariant relative accents (4/4).
    ma_buf = _make_bar_audio(
        em.valid_voicings[0],
        [0.0, 1.0, 1.25, 1.5],
        ["D", "D", "U", "U"],
        gains=[1.0, 0.5, 0.5, 0.25],
        duration_s=2.2,
        pluck_dur_s=0.22,
    )
    ma_req = StrumBarRequest(
        exercise_id="miss_extra_acc",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=2000.0,
        expected_slots=_slots(
            em,
            [0.0, 1.0, 2.0, 3.0],
            [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP],
            accents=[AccentLevel.STRONG, AccentLevel.NORMAL, AccentLevel.NORMAL, AccentLevel.LIGHT],
        ),
    )
    ma_frame = score_strum_bar(ma_buf, guitar, ma_req)
    assert any(ev.slot == 1 and ev.detected == StrokeLabel.MISSED for ev in ma_frame.stroke_events)
    assert any(ev.expected == StrokeLabel.NONE for ev in ma_frame.stroke_events)
    assert ma_frame.stroke_events[0].accent_ok is True

    # 0.25x global distance scaling preserves relative rms_rel_db and accent_ok across active slots.
    quiet_buf = array("f", [s * 0.25 for s in ma_buf])
    quiet_frame = score_strum_bar(quiet_buf, guitar, ma_req)
    ma_active = [ev for ev in ma_frame.stroke_events if ev.expected != StrokeLabel.NONE]
    q_active = [ev for ev in quiet_frame.stroke_events if ev.expected != StrokeLabel.NONE]
    assert len(ma_active) == len(q_active)
    for ev_ref, ev_q in zip(ma_active, q_active, strict=True):
        if ev_ref.detected != StrokeLabel.MISSED:
            assert ev_q.rms_rel_db == pytest.approx(ev_ref.rms_rel_db, abs=0.5)
            assert ev_q.accent_ok == ev_ref.accent_ok

    # Explicit GHOST/STRONG positive and inverted negative checks on a clean 4-beat bar.
    acc_buf = _make_bar_audio(
        em.valid_voicings[0],
        [0.0, 0.5, 1.0, 1.5],
        ["D", "U", "D", "U"],
        gains=[1.0, 0.5, 0.5, 0.3],
        duration_s=2.2,
        pluck_dur_s=0.35,
    )
    acc_req = StrumBarRequest(
        exercise_id="ghost_ok",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=2000.0,
        expected_slots=_slots(
            em,
            [0.0, 1.0, 2.0, 3.0],
            [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP],
            accents=[AccentLevel.STRONG, AccentLevel.NORMAL, AccentLevel.NORMAL, AccentLevel.GHOST],
        ),
    )
    acc_frame = score_strum_bar(acc_buf, guitar, acc_req)
    assert len(acc_frame.stroke_events) == 4
    assert all(ev.accent_ok is True for ev in acc_frame.stroke_events)

    inv_req = StrumBarRequest(
        exercise_id="ghost_and_fail",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=2000.0,
        expected_slots=_slots(
            em,
            [0.0, 1.0, 2.0, 3.0],
            [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN, StrokeLabel.UP],
            accents=[AccentLevel.GHOST, AccentLevel.NORMAL, AccentLevel.NORMAL, AccentLevel.STRONG],
        ),
    )
    inv_frame = score_strum_bar(acc_buf, guitar, inv_req)
    assert inv_frame.stroke_events[0].accent_ok is False
    assert inv_frame.stroke_events[3].accent_ok is False

    # 3/4, 6/8 & 12/8 grids accepted cleanly with all expected slots matched.
    waltz_buf = _make_bar_audio(
        em.valid_voicings[0], [0.0, 0.5, 1.0], ["D", "U", "D"], duration_s=1.8, pluck_dur_s=0.35
    )
    waltz_req = StrumBarRequest(
        exercise_id="waltz_3_4",
        bar_index=0,
        meter_num=3,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1600.0,
        expected_slots=_slots(
            em, [0.0, 1.0, 2.0], [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN]
        ),
    )
    waltz_frame = score_strum_bar(waltz_buf, guitar, waltz_req)
    assert waltz_frame.meter == "3/4"
    assert [ev.detected for ev in waltz_frame.stroke_events] == [
        StrokeLabel.DOWN,
        StrokeLabel.UP,
        StrokeLabel.DOWN,
    ]

    tri_buf = _make_bar_audio(
        em.valid_voicings[0],
        [0.0, 0.5 / 3.0, 1.0 / 3.0],
        ["D", "U", "D"],
        duration_s=1.0,
        pluck_dur_s=0.14,
    )
    for m_num, m_den in ((6, 8), (12, 8)):
        tri_req = StrumBarRequest(
            exercise_id=f"triplet_{m_num}_{m_den}",
            bar_index=0,
            meter_num=m_num,
            meter_den=m_den,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=800.0,
            expected_slots=_slots(
                em,
                [0.0, 1.0 / 3.0, 2.0 / 3.0],
                [StrokeLabel.DOWN, StrokeLabel.UP, StrokeLabel.DOWN],
                subdiv=Subdivision.TRIPLET,
            ),
        )
        tri_frame = score_strum_bar(tri_buf, guitar, tri_req)
        assert tri_frame.meter == f"{m_num}/{m_den}"
        assert len(tri_frame.stroke_events) == 3
        assert [ev.detected for ev in tri_frame.stroke_events] == [
            StrokeLabel.DOWN,
            StrokeLabel.UP,
            StrokeLabel.DOWN,
        ]


@pytest.mark.unit
def test_direction_unknown_chuck_palm_mute_dead_buzz_and_abstain() -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    em = OPEN_GUITAR_CHORD_VOICINGS["Em"]

    # Simultaneous hit (spread_s=0.0) -> direction_unknown; wrong-direction U on expected D.
    sim_buf = _make_bar_audio(em.valid_voicings[0], [0.05], ["D"], duration_s=0.8, spread_s=0.0)
    sim_req = StrumBarRequest(
        exercise_id="dir_unk",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=700.0,
        expected_slots=_slots(em, [0.0], [StrokeLabel.DOWN]),
    )
    assert (
        score_strum_bar(sim_buf, guitar, sim_req).stroke_events[0].detected
        == StrokeLabel.DIRECTION_UNKNOWN
    )

    wrong_dir = _make_bar_audio(em.valid_voicings[0], [0.05], ["U"], duration_s=0.8)
    assert score_strum_bar(wrong_dir, guitar, sim_req).stroke_events[0].detected == StrokeLabel.UP

    # Conflicting direction cues (bass arrives early, treble decays fast -> negative brightness
    # shift) and re-entrant high-G ukulele must abstain with direction_unknown.
    conf_buf = array("f", [0.0]) * int(round(0.8 * DEFAULT_SAMPLE_RATE))
    for freq, t0, decay, g in (
        (82.41, 0.050, 0.8, 0.14),
        (110.0, 0.052, 0.8, 0.12),
        (164.81, 0.054, 0.8, 0.10),
        (329.63, 0.058, 75.0, 0.22),
        (493.88, 0.058, 75.0, 0.22),
        (659.25, 0.058, 75.0, 0.22),
    ):
        _mix(conf_buf, generate_string_pluck(freq, 0.5, decay_rate=decay, seed=1), t0, g)
    conf_ev = score_strum_bar(conf_buf, guitar, sim_req).stroke_events[0]
    assert conf_ev.detected == StrokeLabel.DIRECTION_UNKNOWN
    assert conf_ev.dir_conf < 0.5

    uke = get_seed_profile("uke_concert_high_g_reentrant")
    uke_buf = array("f", [0.0]) * int(round(1.0 * DEFAULT_SAMPLE_RATE))
    _mix(
        uke_buf,
        generate_chord_strum(
            (67, 60, 64, 69), (0, 0, 0, 3), onset_s=0.05, direction="D", duration_s=1.0, seed=1
        ),
    )
    uke_req = StrumBarRequest(
        exercise_id="uke_dir_unk",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=800.0,
        expected_slots=_slots(
            ChordVoicing((1 << 0) | (1 << 4) | (1 << 7), ((0, 0, 0, 3),)),
            [0.0],
            [StrokeLabel.DOWN],
        ),
    )
    assert (
        score_strum_bar(uke_buf, uke, uke_req).stroke_events[0].detected
        == StrokeLabel.DIRECTION_UNKNOWN
    )

    # Chuck + palm_mute rewarded; ringing chords on mute slots remain CLEAN.
    cm_buf = _make_bar_audio(em.valid_voicings[0], [0.0], ["D"], duration_s=2.2, pluck_dur_s=0.4)
    _mix(
        cm_buf,
        generate_mute_burst(2.2, onset_s=0.5, kind="chuck", tau_ms=30.0, peak_dbfs=-12.0, seed=1),
    )
    _mix(
        cm_buf,
        generate_mute_burst(
            2.2, onset_s=1.0, kind="palm_mute", tau_ms=95.0, peak_dbfs=-8.0, seed=2
        ),
    )
    cm_req = StrumBarRequest(
        exercise_id="mute_ok",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1600.0,
        expected_slots=_slots(
            em,
            [0.0, 1.0, 2.0],
            [StrokeLabel.DOWN, StrokeLabel.CHUCK, StrokeLabel.PALM_MUTE],
            gestures=[GestureType.STRUM, GestureType.CHUCK, GestureType.PALM_MUTE],
        ),
    )
    cm_frame = score_strum_bar(cm_buf, guitar, cm_req)
    assert cm_frame.stroke_events[1].detected == StrokeLabel.CHUCK
    assert cm_frame.stroke_events[1].articulation == StrokeArticulation.CHUCK
    assert cm_frame.stroke_events[1].slot_abstain_reason == SlotAbstainReason.NONE
    assert cm_frame.stroke_events[1].dir_conf >= 0.5
    assert cm_frame.stroke_events[2].detected == StrokeLabel.PALM_MUTE
    assert cm_frame.stroke_events[2].articulation == StrokeArticulation.PALM_MUTE
    assert cm_frame.stroke_events[2].slot_abstain_reason == SlotAbstainReason.NONE
    assert cm_frame.stroke_events[2].dir_conf >= 0.5

    ring_buf = _make_bar_audio(
        em.valid_voicings[0], [0.0, 0.5], ["D", "D"], duration_s=1.6, pluck_dur_s=0.45
    )
    ring_mute_req = StrumBarRequest(
        exercise_id="ring_on_mute",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1100.0,
        expected_slots=_slots(
            em,
            [0.0, 1.0],
            [StrokeLabel.CHUCK, StrokeLabel.PALM_MUTE],
            gestures=[GestureType.CHUCK, GestureType.PALM_MUTE],
        ),
    )
    ring_frame = score_strum_bar(ring_buf, guitar, ring_mute_req)
    assert all(ev.articulation == StrokeArticulation.CLEAN for ev in ring_frame.stroke_events)

    # Secondary cough after chuck stays TRANSIENT_NOISE.
    _mix(
        cm_buf,
        generate_cough_knock_burst(
            2.2, burst_start_s=0.61, burst_dur_s=0.05, amplitude=0.08, seed=3
        ),
    )
    cm_bad = score_strum_bar(cm_buf, guitar, cm_req)
    assert cm_bad.stroke_events[1].slot_abstain_reason == SlotAbstainReason.TRANSIENT_NOISE

    # Clean chuck at 0.50 s followed by slightly rushed (-15 ms) next Em beat MUST reward CHUCK.
    rushed_buf = _make_bar_audio(
        em.valid_voicings[0], [0.0, 0.985], ["D", "D"], duration_s=1.8, pluck_dur_s=0.42
    )
    _mix(
        rushed_buf,
        generate_mute_burst(1.8, onset_s=0.5, kind="chuck", tau_ms=30.0, peak_dbfs=-12.0, seed=4),
    )
    rushed_req = StrumBarRequest(
        exercise_id="chuck_rushed_next",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1500.0,
        expected_slots=_slots(
            em,
            [0.0, 1.0, 2.0],
            [StrokeLabel.DOWN, StrokeLabel.CHUCK, StrokeLabel.DOWN],
            gestures=[GestureType.STRUM, GestureType.CHUCK, GestureType.STRUM],
        ),
    )
    rushed_frame = score_strum_bar(rushed_buf, guitar, rushed_req)
    assert rushed_frame.stroke_events[1].detected == StrokeLabel.CHUCK
    assert rushed_frame.stroke_events[1].articulation == StrokeArticulation.CHUCK
    assert rushed_frame.stroke_events[1].slot_abstain_reason == SlotAbstainReason.NONE
    assert rushed_frame.stroke_events[2].onset_err_ms < -5.0

    # Accidental dead & buzz on normal strum slots.
    dead_buf = _make_bar_audio(
        em.valid_voicings[0],
        [0.05],
        ["D"],
        duration_s=0.8,
        string_modes=("dead", "dead", "dead", "dead", "dead", "dead"),
    )
    assert (
        score_strum_bar(dead_buf, guitar, sim_req).stroke_events[0].articulation
        == StrokeArticulation.DEAD
    )

    buzz_buf = _make_bar_audio(
        em.valid_voicings[0],
        [0.05],
        ["D"],
        duration_s=0.8,
        string_modes=("buzz", "buzz", "buzz", "buzz", "buzz", "buzz"),
    )
    assert (
        score_strum_bar(buzz_buf, guitar, sim_req).stroke_events[0].articulation
        == StrokeArticulation.BUZZ
    )

    # Speech bleed preserved in slot; LOW_SNR bar abstains.
    sb_buf = _make_bar_audio(em.valid_voicings[0], [0.0], ["D"], duration_s=1.2)
    _mix(sb_buf, generate_speech_bleed_burst(0.55, amplitude=0.5, seed=7), offset_s=0.5)
    sb_req = StrumBarRequest(
        exercise_id="speech_slot",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1100.0,
        expected_slots=_slots(em, [0.0, 1.0], [StrokeLabel.DOWN, StrokeLabel.UP]),
    )
    sb_frame = score_strum_bar(sb_buf, guitar, sb_req)
    assert sb_frame.abstain_reason == AbstainReason.NONE
    assert sb_frame.stroke_events[1].slot_abstain_reason == SlotAbstainReason.SPEECH_BLEED

    noisy = add_fft_pink_noise(array("f", [0.0]) * 48000, snr_db=0.0, seed=9)
    assert score_strum_bar(noisy, guitar, sim_req).abstain_reason == AbstainReason.LOW_SNR
    noisy_parsed = validate_telemetry_json(score_strum_bar_json(noisy, guitar, sim_req))
    assert noisy_parsed["abstain_reason"] == "LOW_SNR"
    assert noisy_parsed["stroke_events"] == []


@pytest.mark.unit
def test_telemetry_schema_validator_positive_and_negative() -> None:
    base = _sample_valid_dict()
    validate_telemetry_dict(base)
    raw = json.dumps(base)
    assert from_json(raw).to_dict() == base
    assert DiagnosticTelemetryFrame.from_dict(base).to_dict() == base
    assert DiagnosticTelemetryFrame.from_json(raw).to_dict() == base

    # Boundary values: loopback_offset_ms = 30000.0, tuning_offset_cents_max = 1200.0.
    boundary = copy.deepcopy(base)
    boundary["loopback_offset_ms"] = 30_000.0
    boundary["tuning_offset_cents_max"] = 1200.0
    boundary["abstain_reason"] = "DETUNED"
    validate_telemetry_dict(boundary)

    # Valid pose_plus_flow and luma_flow_only vision summaries.
    pose = copy.deepcopy(base)
    pose["wrist_vision_summary"] = {
        "burst_id": "vb_001",
        "vision_active": True,
        "vision_mode": "pose_plus_flow",
        "bar_indices": [0, 1],
        "fps_actual": 60.0,
        "pose_fps_actual": 24.0,
        "visual_strokes": [{"bar_index": 0, "slot": 0, "detected": "D", "dir_conf": 0.9}],
        "pendulum_continuity_score": 0.88,
        "wrist_flex_vs_translation_ratio": 0.72,
        "vision_confidence": 0.9,
        "vision_abstain_reason": None,
    }
    assert from_dict(pose).to_dict() == pose

    luma = copy.deepcopy(pose)
    luma["wrist_vision_summary"]["vision_mode"] = "luma_flow_only"
    luma["wrist_vision_summary"]["pendulum_continuity_score"] = None
    luma["wrist_vision_summary"]["wrist_flex_vs_translation_ratio"] = None
    luma["wrist_vision_summary"]["vision_abstain_reason"] = "VISION_LOW_LIGHT"
    assert from_dict(luma).to_dict() == luma

    # Negative JSON parsing: NaN, Infinity, duplicate key, malformed JSON, non-str, non-dict root.
    with pytest.raises(ValueError):
        validate_telemetry_json(raw.replace("120.0", "NaN", 1))
    with pytest.raises(ValueError):
        validate_telemetry_json(raw.replace("120.0", "Infinity", 1))
    with pytest.raises(ValueError):
        validate_telemetry_json('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="invalid telemetry JSON"):
        validate_telemetry_json("{bad")
    with pytest.raises(TypeError):
        validate_telemetry_json(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an object"):
        validate_telemetry_json("[]")

    # Negative dict checks covering bounds, enums, regex, bool-as-int, vision contracts.
    mutations: list[tuple[str, object]] = [
        ("schema_version", "1.0.0"),
        ("instrument_profile_id", "bad/id"),
        ("exercise_id", ""),
        ("bar_index", True),
        ("meter", "4/4\n"),
        ("meter", "33/4"),
        ("meter", "4/3"),
        ("target_bpm", 301.0),
        ("swing_ratio", 0.70),
        ("loopback_offset_ms", 30_000.01),
        ("tuning_offset_cents_max", 1200.01),
        ("confidence", 1.1),
        ("abstain_reason", "NOT_AN_ENUM"),
        ("clipping_flag", 1),
        ("extra_key", 123),
    ]
    for key, val in mutations:
        bad = copy.deepcopy(base)
        bad[key] = val
        with pytest.raises((TypeError, ValueError)):
            validate_telemetry_dict(bad)

    bad_dup = copy.deepcopy(base)
    bad_dup["stroke_events"][0]["strings_missing"] = [0, 0]
    with pytest.raises(ValueError):
        validate_telemetry_dict(bad_dup)

    bad_vis_off = copy.deepcopy(pose)
    bad_vis_off["wrist_vision_summary"]["vision_active"] = False
    bad_vis_off["wrist_vision_summary"]["vision_abstain_reason"] = "VISION_OCCLUDED"
    with pytest.raises(ValueError):
        validate_telemetry_dict(bad_vis_off)

    bad_luma = copy.deepcopy(luma)
    bad_luma["wrist_vision_summary"]["pendulum_continuity_score"] = 0.5
    with pytest.raises(ValueError):
        validate_telemetry_dict(bad_luma)

    bad_vs_det = copy.deepcopy(pose)
    bad_vs_det["wrist_vision_summary"]["visual_strokes"][0]["detected"] = "missed"
    with pytest.raises(ValueError):
        validate_telemetry_dict(bad_vs_det)

    bad_bi = copy.deepcopy(pose)
    bad_bi["wrist_vision_summary"]["bar_indices"] = [True]
    with pytest.raises(TypeError):
        validate_telemetry_dict(bad_bi)

    # Exercise VisualStroke + WristVisionSummary + dataclass round-trips directly.
    vs = VisualStroke(bar_index=0, slot=0, detected="U", dir_conf=0.8)
    wvs = WristVisionSummary(
        burst_id="vb_2",
        vision_active=False,
        vision_mode="pose_plus_flow",
        bar_indices=(0,),
        fps_actual=30.0,
        pose_fps_actual=15.0,
        visual_strokes=(vs,),
        pendulum_continuity_score=None,
        wrist_flex_vs_translation_ratio=None,
        vision_confidence=0.5,
        vision_abstain_reason=None,
    )
    frame_obj = DiagnosticTelemetryFrame(
        schema_version="1.1.0",
        instrument_profile_id="guitar_steel_standard",
        exercise_id="rt_01",
        bar_index=0,
        meter="4/4",
        target_bpm=100.0,
        swing_ratio=0.50,
        capo_fret=0,
        loopback_offset_ms=0.0,
        loopback_source=LoopbackSource.OS_LATENCY_FALLBACK,
        snr_db=20.0,
        clipping_flag=False,
        rt60_proxy_ms=100.0,
        tuning_offset_cents_max=0.0,
        confidence=0.8,
        abstain_reason=AbstainReason.NONE,
        timing_drift=TimingDrift(0.0, 0.0, 0.0, TimingDriftLabel.ON_TIME),
        chord_switch_delay_ms=12.0,
        stroke_events=(
            StrokeEvent(
                slot=0,
                expected=StrokeLabel.DOWN,
                detected=StrokeLabel.DOWN,
                dir_conf=0.9,
                onset_err_ms=0.0,
                rms_rel_db=0.0,
                accent_ok=True,
                articulation=StrokeArticulation.CLEAN,
                strings_missing=(),
                extra_open_strings=(),
                slot_abstain_reason=SlotAbstainReason.NONE,
            ),
        ),
        wrist_vision_summary=wvs,
    )
    assert frame_obj.to_dict()["wrist_vision_summary"]["vision_active"] is False
    assert math.isfinite(frame_obj.confidence)


@pytest.mark.unit
def test_facade_validation_branches() -> None:
    em = OPEN_GUITAR_CHORD_VOICINGS["Em"]
    with pytest.raises(ValueError):
        ChordVoicing(0, ())
    with pytest.raises(ValueError):
        ChordVoicing(em.pitch_class_mask, ((0,) * 6,) * 9)
    with pytest.raises(ValueError):
        ChordVoicing(em.pitch_class_mask, ((0,) * 13,))
    with pytest.raises(ValueError):
        ExpectedSlot(-1.0, em)
    with pytest.raises(TypeError):
        ExpectedSlot(0.0, "not_chord")  # type: ignore[arg-type]
    slots = _slots(em, [0.0], [StrokeLabel.DOWN])
    for kwargs in (
        {"meter_den": 3},
        {"target_bpm": 10.0},
        {"swing_ratio": 0.4},
        {"bar_start_ms": -1.0},
        {"bar_duration_ms": 0.0},
        {"loopback_offset_ms": 31_000.0},
        {"tuning_offset_cents_max": 1201.0},
        {"expected_slots": ()},
    ):
        base = {
            "exercise_id": "ok",
            "bar_index": 0,
            "meter_num": 4,
            "meter_den": 4,
            "target_bpm": 120.0,
            "bar_start_ms": 0.0,
            "bar_duration_ms": 1000.0,
            "expected_slots": slots,
        }
        base.update(kwargs)
        with pytest.raises(ValueError):
            StrumBarRequest(**base)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StrumBarRequest(
            exercise_id="ok",
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=1000.0,
            expected_slots=slots,
            prev_chord="bad",  # type: ignore[arg-type]
        )
    guitar = get_seed_profile("guitar_steel_standard")
    req = StrumBarRequest(
        exercise_id="ok",
        bar_index=0,
        meter_num=4,
        meter_den=4,
        target_bpm=120.0,
        bar_start_ms=0.0,
        bar_duration_ms=1000.0,
        expected_slots=slots,
    )
    with pytest.raises(TypeError):
        score_strum_bar(array("f", [0.0] * 4096), guitar, "not_req")  # type: ignore[arg-type]
    assert req.bar_index == 0

    # Voicing length mismatch against profile.string_count fails closed (short & long, slot & prev).
    uke = get_seed_profile("uke_concert_high_g_reentrant")
    short_chord = ChordVoicing(em.pitch_class_mask, ((0, 2, 2, 0),))
    long_chord = ChordVoicing(em.pitch_class_mask, ((0, 2, 2, 0, 0, 0),))
    buf_min = array("f", [0.0] * 4096)
    for prof, bad_chord, prev_chord in (
        (guitar, short_chord, None),
        (guitar, em, short_chord),
        (uke, long_chord, None),
        (uke, ChordVoicing(em.pitch_class_mask, ((0, 0, 0, 3),)), long_chord),
    ):
        bad_req = StrumBarRequest(
            exercise_id="voicing_len",
            bar_index=0,
            meter_num=4,
            meter_den=4,
            target_bpm=120.0,
            bar_start_ms=0.0,
            bar_duration_ms=1000.0,
            expected_slots=_slots(bad_chord, [0.0], [StrokeLabel.DOWN]),
            prev_chord=prev_chord,
        )
        with pytest.raises(ValueError, match="string_count"):
            score_strum_bar(buf_min, prof, bad_req)

    # Extra defensive schema & ctypes array-bound error branches for 100% coverage.
    from dhadak.strum_scorer import _decode_c_str, _from_c_frame

    raw_frame = _CTelemetryFrame()
    raw_frame.stroke_event_count = 65
    with pytest.raises(ValueError, match="stroke_event_count"):
        _from_c_frame(raw_frame)
    raw_frame.stroke_event_count = 1
    raw_frame.stroke_events[0].strings_missing_count = 13
    with pytest.raises(ValueError, match="strings_missing_count"):
        _from_c_frame(raw_frame)
    raw_frame.stroke_events[0].strings_missing_count = 0
    raw_frame.stroke_events[0].extra_open_strings_count = 13
    with pytest.raises(ValueError, match="extra_open_strings_count"):
        _from_c_frame(raw_frame)
    raw_frame.schema_version = b"X" * 16
    with pytest.raises(ValueError):
        _decode_c_str(raw_frame, "schema_version", 16)

    base = _sample_valid_dict()
    for bad_obj in (123, "not_dict"):
        with pytest.raises(TypeError):
            validate_telemetry_dict(bad_obj)  # type: ignore[arg-type]
    for k, v in (
        ("schema_version", 110),
        ("meter", 44),
        ("timing_drift", "bad"),
        ("stroke_events", "bad"),
        ("stroke_events", [base["stroke_events"][0]] * 65),
        ("stroke_events", ["bad"]),
        ("wrist_vision_summary", "bad"),
    ):
        d = copy.deepcopy(base)
        d[k] = v
        with pytest.raises((TypeError, ValueError)):
            validate_telemetry_dict(d)
    for k, v in (("strings_missing", "01"), ("strings_missing", list(range(13)))):
        d = copy.deepcopy(base)
        d["stroke_events"][0][k] = v
        with pytest.raises((TypeError, ValueError)):
            validate_telemetry_dict(d)
    d_vis = copy.deepcopy(base)
    d_vis["wrist_vision_summary"] = {
        "burst_id": "vb_x",
        "vision_active": True,
        "vision_mode": "pose_plus_flow",
        "bar_indices": "01",
        "fps_actual": 30.0,
        "pose_fps_actual": 15.0,
        "visual_strokes": [],
        "pendulum_continuity_score": 0.5,
        "wrist_flex_vs_translation_ratio": 0.5,
        "vision_confidence": 0.5,
        "vision_abstain_reason": None,
    }
    with pytest.raises(TypeError):
        validate_telemetry_dict(d_vis)
    d_vis["wrist_vision_summary"]["bar_indices"] = [0]
    d_vis["wrist_vision_summary"]["visual_strokes"] = "bad"
    with pytest.raises(TypeError):
        validate_telemetry_dict(d_vis)
    d_vis["wrist_vision_summary"]["visual_strokes"] = ["bad"]
    with pytest.raises(TypeError):
        validate_telemetry_dict(d_vis)
    d_vis["wrist_vision_summary"]["visual_strokes"] = []
    d_vis["wrist_vision_summary"]["pendulum_continuity_score"] = None
    d_vis["wrist_vision_summary"]["wrist_flex_vs_translation_ratio"] = None
    validate_telemetry_dict(d_vis)
    # _require_str_choice non-str branch.
    d_bad_str = copy.deepcopy(base)
    d_bad_str["loopback_source"] = 123
    with pytest.raises(TypeError):
        validate_telemetry_dict(d_bad_str)
