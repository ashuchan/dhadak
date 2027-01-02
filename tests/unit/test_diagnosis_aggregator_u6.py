"""Unit tests for U6 deterministic Diagnosis Aggregator (pure stdlib)."""

from __future__ import annotations

from typing import Any

import pytest

from dhadak import telemetry_schema
from dhadak.audio_capture import LoopbackSource
from dhadak.diagnosis_aggregator import (
    DEFAULT_CHORD_SWITCH_THRESHOLD_MS,
    DEFAULT_MIN_DIRECTION_CONFIDENCE,
    FAULT_PRIORITY_ORDER,
    MAX_WINDOW_BARS,
    MIN_WINDOW_BARS,
    AggregatorConfig,
    DiagnosisSummary,
    FactualAnchors,
    FaultKind,
    aggregate_diagnosis,
)
from dhadak.drill_catalog import load_starter_drill
from dhadak.dsp import AbstainReason, SlotAbstainReason
from dhadak.tab_json_events import TabGesture, TabMeter
from dhadak.tab_json_license import compute_contour_hash
from dhadak.tab_json_schema import TAB_IR_VERSION, TabEvent, TabLesson, TabProvenance
from dhadak.telemetry_schema import (
    TELEMETRY_SCHEMA_VERSION,
    DiagnosticTelemetryFrame,
    StrokeArticulation,
    StrokeEvent,
    StrokeLabel,
    TimingDrift,
    TimingDriftLabel,
    VisualStroke,
    WristVisionSummary,
)
from dhadak.tuner import TUNER_DETUNED_CENTS

_NON_DETUNED_BAR_ABSTAINS = (
    AbstainReason.SILENT,
    AbstainReason.CLIPPING,
    AbstainReason.LOW_SNR,
    AbstainReason.HIGH_REVERB,
    AbstainReason.WRONG_INSTRUMENT,
    AbstainReason.AMP_COMPRESSED,
    AbstainReason.BT_HFP_DEGRADED,
    AbstainReason.LOW_CONFIDENCE,
)


def _ev(
    slot: int = 0,
    *,
    expected: StrokeLabel = StrokeLabel.DOWN,
    detected: StrokeLabel = StrokeLabel.DOWN,
    dir_conf: float = 0.9,
    onset_err_ms: float = 0.0,
    rms_rel_db: float = 0.0,
    accent_ok: bool = True,
    articulation: StrokeArticulation = StrokeArticulation.CLEAN,
    strings_missing: tuple[int, ...] = (),
    extra_open_strings: tuple[int, ...] = (),
    slot_abstain_reason: SlotAbstainReason = SlotAbstainReason.NONE,
) -> StrokeEvent:
    return StrokeEvent(
        slot=slot,
        expected=expected,
        detected=detected,
        dir_conf=dir_conf,
        onset_err_ms=onset_err_ms,
        rms_rel_db=rms_rel_db,
        accent_ok=accent_ok,
        articulation=articulation,
        strings_missing=strings_missing,
        extra_open_strings=extra_open_strings,
        slot_abstain_reason=slot_abstain_reason,
    )


def _frame(
    *,
    exercise_id: str = "guitar_open_em_g_intro",
    profile_id: str = "guitar_steel_standard",
    bar_index: int = 0,
    tuning_offset_cents_max: float = 2.0,
    abstain_reason: AbstainReason = AbstainReason.NONE,
    drift_label: TimingDriftLabel = TimingDriftLabel.ON_TIME,
    chord_switch_delay_ms: float | None = None,
    events: tuple[StrokeEvent, ...] | None = None,
    vision: WristVisionSummary | None = None,
) -> DiagnosticTelemetryFrame:
    stroke_events = (_ev(0),) if events is None else events
    return DiagnosticTelemetryFrame(
        schema_version=TELEMETRY_SCHEMA_VERSION,
        instrument_profile_id=profile_id,
        exercise_id=exercise_id,
        bar_index=bar_index,
        meter="4/4",
        target_bpm=60.0,
        swing_ratio=0.5,
        capo_fret=0,
        loopback_offset_ms=25.0,
        loopback_source=LoopbackSource.CHIRP_SAFE_DB,
        snr_db=30.0,
        clipping_flag=False,
        rt60_proxy_ms=120.0,
        tuning_offset_cents_max=tuning_offset_cents_max,
        confidence=0.95,
        abstain_reason=abstain_reason,
        timing_drift=TimingDrift(0.0, 0.0, 5.0, drift_label),
        chord_switch_delay_ms=chord_switch_delay_ms,
        stroke_events=stroke_events,
        wrist_vision_summary=vision,
    )


def _synthetic_lesson(
    lesson_id: str,
    chords: list[tuple[str, str, tuple[int, ...], str]],
    *,
    profile_ids: tuple[str, ...] = ("guitar_steel_standard",),
) -> TabLesson:
    events: list[TabEvent] = []
    for beat_slot, symbol, pcs, gtype in chords:
        if gtype == "chuck":
            voicing = (-1, -1, -1, -1, -1, -1)
            gesture = TabGesture(type="chuck", direction="down")
        else:
            voicing = (0, 2, 2, 0, 0, 0)
            gesture = TabGesture(type="strum", direction="down")
        events.append(
            TabEvent(
                beat_slot=beat_slot,
                chord_symbol=symbol,
                pitch_class_set=pcs,
                valid_voicings=tuple((pid, (voicing,)) for pid in profile_ids),
                gesture=gesture,
                composite=None,
                accent="normal",
            )
        )
    digest = compute_contour_hash([ev.to_dict() for ev in events])
    return TabLesson(
        ir_version=TAB_IR_VERSION,
        lesson_id=lesson_id,
        title="Synthetic Test Lesson",
        genre="pop_strumming",
        target_age_band="adult",
        provenance_id="proc_test_v1",
        provenance=TabProvenance(
            source_type="procedural_generator",
            author_or_generator="unit_test",
            origin_ref="procedural://test/u6",
            created_or_published_date="2027-01-02",
            attribution="Test.",
            arrangement_verified=True,
            contour_anti_memorization_hash=digest,
        ),
        license="ORIGINAL_PROCEDURAL",
        prerequisites=(),
        instrument_profile_ids=profile_ids,
        meter=TabMeter(num=4, den=4, accent_beats=(1,), swing_ratio=0.5),
        target_bpm=60.0,
        simplification_tiers=("simple", "full"),
        events=tuple(events),
    )


def _vision_summary(mode: str = "pose_plus_flow") -> WristVisionSummary:
    return WristVisionSummary(
        burst_id="burst_01",
        vision_active=True,
        vision_mode=mode,
        bar_indices=(0,),
        fps_actual=30.0,
        pose_fps_actual=30.0 if mode == "pose_plus_flow" else 0.0,
        visual_strokes=(VisualStroke(bar_index=0, slot=0, detected="D", dir_conf=0.88),),
        pendulum_continuity_score=0.9 if mode == "pose_plus_flow" else None,
        wrist_flex_vs_translation_ratio=0.7 if mode == "pose_plus_flow" else None,
        vision_confidence=0.92,
        vision_abstain_reason=None,
    )


def _summary_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "exercise_id": "guitar_open_em_g_intro",
        "instrument_profile_id": "guitar_steel_standard",
        "window_bar_count": 1,
        "scored_bar_count": 1,
        "abstained_bar_count": 0,
        "bar_indices": (0,),
        "scorable_event_count": 1,
        "abstained_event_count": 0,
        "detected_faults": (FaultKind.NONE,),
        "abstain_reason": AbstainReason.NONE,
        "retune_required": False,
        "all_abstained": False,
        "is_clean_rep": True,
        "has_playing_fault": False,
        "pain_stop": False,
        "wrist_vision_present": False,
        "factual_anchors": FactualAnchors(),
        "anchors_by_fault": (),
    }
    base.update(overrides)
    return base


@pytest.mark.unit
def test_window_sizes_and_bar_indices_ordering() -> None:
    assert (MIN_WINDOW_BARS, MAX_WINDOW_BARS) == (1, 3)
    assert FAULT_PRIORITY_ORDER == (
        FaultKind.PAIN_STOP,
        FaultKind.RETUNE,
        FaultKind.ABSTAIN,
        FaultKind.PULSE_TIMING,
        FaultKind.CHORD_SWITCH,
        FaultKind.STROKE_DIRECTION,
        FaultKind.ARTICULATION_BUZZ,
        FaultKind.ACCENT,
    )
    for count in (1, 2, 3):
        frames = [_frame(bar_index=i) for i in range(count)]
        summary = aggregate_diagnosis(frames)
        assert summary.window_bar_count == count
        assert summary.scored_bar_count == count
        assert summary.abstained_bar_count == 0
        assert summary.is_clean_rep is True
        assert summary.detected_faults == (FaultKind.NONE,)
        assert summary.factual_anchors == FactualAnchors()

    # Repeated/non-monotonic caller order is preserved verbatim.
    looped = aggregate_diagnosis([_frame(bar_index=2), _frame(bar_index=0), _frame(bar_index=0)])
    assert looped.bar_indices == (2, 0, 0)

    # _require_id_field parity: punctuation valid for telemetry IDs is accepted.
    punct = aggregate_diagnosis([_frame(exercise_id="ex.1-a_2", profile_id="prof.1-b_3")])
    assert punct.exercise_id == "ex.1-a_2"
    assert punct.instrument_profile_id == "prof.1-b_3"


@pytest.mark.unit
def test_window_and_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="frames length must be in"):
        aggregate_diagnosis([])
    with pytest.raises(ValueError, match="frames length must be in"):
        aggregate_diagnosis([_frame(bar_index=i) for i in range(4)])

    for bad_seq in ("abc", b"abc", bytearray(b"abc"), (_frame() for _ in range(1))):
        with pytest.raises(TypeError, match="frames must be"):
            aggregate_diagnosis(bad_seq)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="DiagnosticTelemetryFrame"):
        aggregate_diagnosis(["not-a-frame"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="exercise_id"):
        aggregate_diagnosis([_frame(exercise_id="ex_a"), _frame(exercise_id="ex_b")])
    with pytest.raises(ValueError, match="instrument_profile_id"):
        aggregate_diagnosis([_frame(profile_id="p_a"), _frame(profile_id="p_b")])

    lesson = load_starter_drill("guitar_open_em_g_intro")
    with pytest.raises(ValueError, match="lesson.lesson_id"):
        aggregate_diagnosis([_frame(exercise_id="guitar_open_c_am_intro")], lesson=lesson)
    with pytest.raises(TypeError, match="lesson must be a TabLesson"):
        aggregate_diagnosis([_frame()], lesson="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="config must be an AggregatorConfig"):
        aggregate_diagnosis([_frame()], config="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pain_stop must be a bool"):
        aggregate_diagnosis([_frame()], pain_stop=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exercise_id"):
        aggregate_diagnosis([_frame(exercise_id="bad id")])


@pytest.mark.unit
def test_tampered_frame_structure_and_enum_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    cases: list[tuple[str, str, Any]] = [
        ("frame", "loopback_source", 0),
        ("frame", "abstain_reason", 0),
        ("frame", "timing_drift", None),
        ("drift", "label", 0),
        ("frame", "stroke_events", "not-events"),
        ("frame", "stroke_events", ("not-event",)),
        ("event", "expected", 1),
        ("event", "detected", 1),
        ("event", "articulation", 0),
        ("event", "slot_abstain_reason", 0),
        ("frame", "wrist_vision_summary", "bad"),
        ("vision", "visual_strokes", "bad"),
        ("vision", "visual_strokes", ("bad",)),
    ]
    for target, attr, value in cases:
        ev = _ev(0)
        vision = _vision_summary()
        frame = _frame(events=(ev,), vision=vision)
        if target == "frame":
            object.__setattr__(frame, attr, value)
        elif target == "drift":
            object.__setattr__(frame.timing_drift, attr, value)
        elif target == "event":
            object.__setattr__(ev, attr, value)
        else:
            object.__setattr__(vision, attr, value)
        with pytest.raises(TypeError):
            aggregate_diagnosis([frame])

    # Out-of-range/unmapped enum lookup raises KeyError in to_dict -> converted to ValueError.
    monkeypatch.delitem(telemetry_schema.ABSTAIN_REASON_TO_STR, AbstainReason.LOW_CONFIDENCE)
    with pytest.raises(ValueError, match="invalid enum value"):
        aggregate_diagnosis([_frame(abstain_reason=AbstainReason.LOW_CONFIDENCE)])

    # Non-finite values are rejected via frame.to_dict().
    nan_frame = _frame()
    object.__setattr__(nan_frame, "snr_db", float("nan"))
    with pytest.raises(ValueError, match="finite"):
        aggregate_diagnosis([nan_frame])


@pytest.mark.unit
def test_aggregator_config_and_factual_anchors_validation() -> None:
    cfg = AggregatorConfig()
    assert cfg.chord_switch_threshold_ms == DEFAULT_CHORD_SWITCH_THRESHOLD_MS
    assert cfg.min_direction_confidence == DEFAULT_MIN_DIRECTION_CONFIDENCE
    assert cfg.detuned_cents_threshold == TUNER_DETUNED_CENTS

    for bad_switch in (0.0, -5.0, 30_001.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            AggregatorConfig(chord_switch_threshold_ms=bad_switch)
    with pytest.raises(TypeError):
        AggregatorConfig(chord_switch_threshold_ms=True)  # type: ignore[arg-type]

    for bad_conf in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            AggregatorConfig(min_direction_confidence=bad_conf)
    with pytest.raises(TypeError):
        AggregatorConfig(min_direction_confidence=False)  # type: ignore[arg-type]

    for bad_cents in (0.0, -1.0, 1201.0, float("inf")):
        with pytest.raises(ValueError):
            AggregatorConfig(detuned_cents_threshold=bad_cents)

    valid = FactualAnchors(chord="G", direction="down", count=2, string_cue="strings 1 and 2")
    assert valid.direction == "down"
    assert FactualAnchors(direction="up").direction == "up"
    with pytest.raises(TypeError, match="direction"):
        FactualAnchors(direction=1)  # type: ignore[arg-type]
    for bad_dir in ("D", "U", "left", ""):
        with pytest.raises(ValueError, match="direction"):
            FactualAnchors(direction=bad_dir)
    with pytest.raises(TypeError, match="count"):
        FactualAnchors(count=True)  # type: ignore[arg-type]
    for bad_count in (0, -2, 10_001):
        with pytest.raises(ValueError, match="count"):
            FactualAnchors(count=bad_count)
    with pytest.raises(ValueError, match="forbidden asset"):
        FactualAnchors(chord="IDMT-SMT-Guitar")
    with pytest.raises(ValueError, match="control"):
        FactualAnchors(string_cue="string 1\n")


@pytest.mark.unit
def test_diagnosis_summary_invariants_and_anchors_for() -> None:
    s_clean = DiagnosisSummary(**_summary_kwargs())
    assert s_clean.anchors_for(FaultKind.PULSE_TIMING) == FactualAnchors()
    with pytest.raises(TypeError, match="FaultKind"):
        s_clean.anchors_for("pulse")  # type: ignore[arg-type]

    pulse_anchor = FactualAnchors(chord="Em", count=1)
    s_pulse = DiagnosisSummary(
        **_summary_kwargs(
            detected_faults=(FaultKind.PULSE_TIMING,),
            is_clean_rep=False,
            has_playing_fault=True,
            factual_anchors=pulse_anchor,
            anchors_by_fault=((FaultKind.PULSE_TIMING, pulse_anchor),),
        )
    )
    assert s_pulse.anchors_for(FaultKind.PULSE_TIMING) == pulse_anchor

    invalid_cases: list[tuple[dict[str, Any], type[Exception]]] = [
        ({"scored_bar_count": 0, "abstained_bar_count": 0}, ValueError),
        ({"bar_indices": [0]}, TypeError),
        ({"bar_indices": (0, 1)}, ValueError),
        ({"bar_indices": (True,)}, TypeError),
        ({"scorable_event_count": True}, TypeError),
        ({"scorable_event_count": -1}, ValueError),
        ({"abstain_reason": 0}, TypeError),
        ({"factual_anchors": "bad"}, TypeError),
        ({"detected_faults": [FaultKind.NONE]}, TypeError),
        ({"detected_faults": ()}, ValueError),
        ({"detected_faults": (0,)}, TypeError),
        (
            {"detected_faults": (FaultKind.NONE, FaultKind.ACCENT), "is_clean_rep": False},
            ValueError,
        ),
        (
            {
                "detected_faults": (FaultKind.ACCENT, FaultKind.PULSE_TIMING),
                "is_clean_rep": False,
                "has_playing_fault": True,
            },
            ValueError,
        ),
        (
            {
                "detected_faults": (FaultKind.ACCENT, FaultKind.ACCENT),
                "is_clean_rep": False,
                "has_playing_fault": True,
            },
            ValueError,
        ),
        ({"has_playing_fault": True}, ValueError),
        ({"pain_stop": True}, ValueError),
        ({"retune_required": True}, ValueError),
        ({"all_abstained": True}, ValueError),
        (
            {
                "detected_faults": (FaultKind.RETUNE, FaultKind.ABSTAIN),
                "retune_required": True,
                "all_abstained": True,
                "is_clean_rep": False,
                "abstain_reason": AbstainReason.DETUNED,
            },
            ValueError,
        ),
        ({"is_clean_rep": False}, ValueError),
        ({"abstain_reason": AbstainReason.SILENT}, ValueError),
        (
            {
                "detected_faults": (FaultKind.RETUNE,),
                "retune_required": True,
                "is_clean_rep": False,
                "abstain_reason": AbstainReason.NONE,
            },
            ValueError,
        ),
        (
            {
                "detected_faults": (FaultKind.ABSTAIN,),
                "all_abstained": True,
                "is_clean_rep": False,
                "abstain_reason": AbstainReason.DETUNED,
            },
            ValueError,
        ),
        ({"anchors_by_fault": []}, TypeError),
        ({"anchors_by_fault": (("bad",),)}, ValueError),
        ({"anchors_by_fault": ((0, FactualAnchors()),)}, TypeError),
        ({"anchors_by_fault": ((FaultKind.PULSE_TIMING, "bad"),)}, TypeError),
        (
            {
                "detected_faults": (FaultKind.PULSE_TIMING,),
                "is_clean_rep": False,
                "has_playing_fault": True,
                "anchors_by_fault": (
                    (FaultKind.PULSE_TIMING, pulse_anchor),
                    (FaultKind.PULSE_TIMING, pulse_anchor),
                ),
                "factual_anchors": pulse_anchor,
            },
            ValueError,
        ),
        (
            {
                "detected_faults": (FaultKind.RETUNE,),
                "retune_required": True,
                "is_clean_rep": False,
                "abstain_reason": AbstainReason.DETUNED,
                "anchors_by_fault": ((FaultKind.RETUNE, FactualAnchors()),),
            },
            ValueError,
        ),
        ({"anchors_by_fault": ((FaultKind.ACCENT, FactualAnchors()),)}, ValueError),
        ({"factual_anchors": FactualAnchors(count=1)}, ValueError),
    ]
    for overrides, exc_type in invalid_cases:
        with pytest.raises(exc_type):
            DiagnosisSummary(**_summary_kwargs(**overrides))


@pytest.mark.unit
@pytest.mark.parametrize("reason", _NON_DETUNED_BAR_ABSTAINS)
def test_non_detuned_bar_abstentions_ignored_when_mixed_and_preserve_reason_alone(
    reason: AbstainReason,
) -> None:
    # Stale high tuning offset on a non-detuned abstained bar must not trigger RETUNE.
    abstained = _frame(abstain_reason=reason, tuning_offset_cents_max=80.0, bar_index=0)
    solo = aggregate_diagnosis([abstained])
    assert solo.all_abstained is True
    assert solo.retune_required is False
    assert solo.abstain_reason == reason
    assert solo.detected_faults == (FaultKind.ABSTAIN,)
    assert solo.scored_bar_count == 0
    assert solo.abstained_bar_count == 1

    mixed = aggregate_diagnosis([abstained, _frame(bar_index=1)])
    assert mixed.all_abstained is False
    assert mixed.is_clean_rep is True
    assert mixed.abstain_reason == AbstainReason.NONE
    assert mixed.scored_bar_count == 1
    assert mixed.abstained_bar_count == 1


@pytest.mark.unit
def test_retune_slot_abstention_mixed_window_and_extra_strum_exclusion() -> None:
    detuned_enum = aggregate_diagnosis([_frame(abstain_reason=AbstainReason.DETUNED)])
    assert detuned_enum.retune_required is True
    assert detuned_enum.abstain_reason == AbstainReason.DETUNED
    assert detuned_enum.detected_faults == (FaultKind.RETUNE,)

    # Exact threshold stays scored/clean; strictly above triggers RETUNE.
    at_thresh = aggregate_diagnosis([_frame(tuning_offset_cents_max=TUNER_DETUNED_CENTS)])
    assert at_thresh.is_clean_rep is True
    above_thresh = aggregate_diagnosis([_frame(tuning_offset_cents_max=TUNER_DETUNED_CENTS + 0.1)])
    assert above_thresh.retune_required is True
    assert above_thresh.abstain_reason == AbstainReason.DETUNED

    # DETUNED + playing fault keeps both in priority order with isolated fault anchors.
    mixed_retune = aggregate_diagnosis(
        [
            _frame(abstain_reason=AbstainReason.DETUNED, bar_index=0),
            _frame(
                bar_index=1,
                events=(_ev(0, expected=StrokeLabel.DOWN, detected=StrokeLabel.UP),),
            ),
        ]
    )
    assert mixed_retune.detected_faults == (FaultKind.RETUNE, FaultKind.STROKE_DIRECTION)
    assert mixed_retune.all_abstained is False
    assert mixed_retune.has_playing_fault is True
    assert mixed_retune.factual_anchors == FactualAnchors()
    assert mixed_retune.anchors_for(FaultKind.STROKE_DIRECTION) == FactualAnchors(
        direction="down", count=1
    )

    # Mixed SILENT + slot-abstained scored bar reports LOW_CONFIDENCE.
    slot_abstained = _frame(
        bar_index=1,
        events=(
            _ev(0, slot_abstain_reason=SlotAbstainReason.SPEECH_BLEED),
            _ev(1, slot_abstain_reason=SlotAbstainReason.TRANSIENT_NOISE),
            _ev(2, slot_abstain_reason=SlotAbstainReason.SLOT_LOW_CONFIDENCE),
            _ev(3, articulation=StrokeArticulation.ABSTAIN),
        ),
    )
    mixed_abs = aggregate_diagnosis([_frame(abstain_reason=AbstainReason.SILENT), slot_abstained])
    assert mixed_abs.all_abstained is True
    assert mixed_abs.abstain_reason == AbstainReason.LOW_CONFIDENCE
    assert mixed_abs.abstained_event_count == 4
    assert mixed_abs.scorable_event_count == 0

    # Mixed SILENT + DETUNED bar escalates to RETUNE (never ABSTAIN).
    silent_detuned = aggregate_diagnosis(
        [
            _frame(abstain_reason=AbstainReason.SILENT, bar_index=0),
            _frame(abstain_reason=AbstainReason.DETUNED, bar_index=1),
        ]
    )
    assert silent_detuned.retune_required is True
    assert silent_detuned.all_abstained is False
    assert silent_detuned.scored_bar_count == 0
    assert silent_detuned.abstained_bar_count == 2
    assert silent_detuned.abstain_reason == AbstainReason.DETUNED
    assert silent_detuned.detected_faults == (FaultKind.RETUNE,)

    # Multiple non-detuned abstained bars preserve the latest reason.
    two_abs = aggregate_diagnosis(
        [
            _frame(abstain_reason=AbstainReason.SILENT, bar_index=0),
            _frame(abstain_reason=AbstainReason.LOW_SNR, bar_index=1),
        ]
    )
    assert two_abs.all_abstained is True
    assert two_abs.abstain_reason == AbstainReason.LOW_SNR

    # Custom detuned_cents_threshold uses strict '>' boundary.
    custom_cents = AggregatorConfig(detuned_cents_threshold=25.0)
    assert (
        aggregate_diagnosis(
            [_frame(tuning_offset_cents_max=25.0)], config=custom_cents
        ).is_clean_rep
        is True
    )
    assert aggregate_diagnosis(
        [_frame(tuning_offset_cents_max=25.1)], config=custom_cents
    ).detected_faults == (FaultKind.RETUNE,)

    # Empty stroke_events with no bar-level fault is abstained; with drift or switch is faulty.
    empty_clean = aggregate_diagnosis([_frame(events=())])
    assert empty_clean.all_abstained is True
    assert empty_clean.abstain_reason == AbstainReason.LOW_CONFIDENCE

    empty_drift = aggregate_diagnosis([_frame(events=(), drift_label=TimingDriftLabel.RUSHING)])
    assert empty_drift.all_abstained is False
    assert empty_drift.detected_faults == (FaultKind.PULSE_TIMING,)
    assert empty_drift.factual_anchors == FactualAnchors(count=1)

    empty_switch = aggregate_diagnosis([_frame(events=(), chord_switch_delay_ms=180.0)])
    assert empty_switch.all_abstained is False
    assert empty_switch.detected_faults == (FaultKind.CHORD_SWITCH,)
    assert empty_switch.factual_anchors == FactualAnchors(count=1)

    # Extra strums (expected == NONE) are excluded even when accent_ok=False and BUZZ/DEAD.
    extras = (
        _ev(
            0,
            expected=StrokeLabel.NONE,
            detected=StrokeLabel.DOWN,
            accent_ok=False,
            articulation=StrokeArticulation.BUZZ,
            extra_open_strings=(0,),
        ),
        _ev(
            1,
            expected=StrokeLabel.NONE,
            detected=StrokeLabel.UP,
            accent_ok=False,
            articulation=StrokeArticulation.DEAD,
        ),
    )
    clean_with_extras = aggregate_diagnosis([_frame(events=(*extras, _ev(2)))])
    assert clean_with_extras.is_clean_rep is True
    assert clean_with_extras.scorable_event_count == 1
    assert clean_with_extras.abstained_event_count == 0

    abstained_with_extras = aggregate_diagnosis(
        [
            _frame(
                events=(
                    *extras,
                    _ev(2, slot_abstain_reason=SlotAbstainReason.TRANSIENT_NOISE),
                )
            )
        ]
    )
    assert abstained_with_extras.all_abstained is True
    assert abstained_with_extras.scorable_event_count == 0
    assert abstained_with_extras.abstained_event_count == 1


@pytest.mark.unit
def test_all_fault_detectors_and_percussive_rules() -> None:
    em_g = load_starter_drill("guitar_open_em_g_intro")

    # PAIN_STOP overrides RETUNE and playing faults.
    pain = aggregate_diagnosis(
        [
            _frame(abstain_reason=AbstainReason.DETUNED, bar_index=0),
            _frame(
                bar_index=1,
                drift_label=TimingDriftLabel.DRAGGING,
                events=(_ev(0, accent_ok=False),),
            ),
        ],
        pain_stop=True,
    )
    assert pain.pain_stop is True
    assert pain.detected_faults == (
        FaultKind.PAIN_STOP,
        FaultKind.RETUNE,
        FaultKind.PULSE_TIMING,
        FaultKind.ACCENT,
    )
    assert pain.factual_anchors == FactualAnchors()

    # All non-ON_TIME drift labels trigger PULSE_TIMING.
    for drift in (
        TimingDriftLabel.SLIGHT_RUSH,
        TimingDriftLabel.RUSHING,
        TimingDriftLabel.SLIGHT_DRAG,
        TimingDriftLabel.DRAGGING,
        TimingDriftLabel.UNEVEN_GROOVE,
    ):
        res = aggregate_diagnosis([_frame(drift_label=drift)])
        assert res.detected_faults == (FaultKind.PULSE_TIMING,)
        assert res.factual_anchors == FactualAnchors(chord=None, count=1)

    # Missed event short-circuits direction/buzz/accent detectors.
    missed = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.DOWN,
                        detected=StrokeLabel.MISSED,
                        accent_ok=False,
                        articulation=StrokeArticulation.BUZZ,
                        strings_missing=(0,),
                    ),
                    _ev(
                        2,
                        expected=StrokeLabel.DOWN,
                        detected=StrokeLabel.DOWN,
                        accent_ok=True,
                        articulation=StrokeArticulation.MISSED,
                    ),
                )
            )
        ],
        lesson=em_g,
    )
    assert missed.detected_faults == (FaultKind.PULSE_TIMING,)
    assert missed.factual_anchors == FactualAnchors(chord="Em", count=2)

    # Bar drift followed by missed event still captures the missed event's chord anchor.
    drift_plus_missed = aggregate_diagnosis(
        [
            _frame(
                drift_label=TimingDriftLabel.SLIGHT_RUSH,
                events=(_ev(2, detected=StrokeLabel.MISSED),),
            )
        ],
        lesson=em_g,
    )
    assert drift_plus_missed.detected_faults == (FaultKind.PULSE_TIMING,)
    assert drift_plus_missed.factual_anchors == FactualAnchors(chord="G", count=2)

    # CHORD_SWITCH threshold boundary.
    assert aggregate_diagnosis([_frame(chord_switch_delay_ms=None)]).is_clean_rep is True
    assert aggregate_diagnosis([_frame(chord_switch_delay_ms=150.0)]).is_clean_rep is True
    delayed = aggregate_diagnosis([_frame(chord_switch_delay_ms=150.1)], lesson=em_g)
    assert delayed.detected_faults == (FaultKind.CHORD_SWITCH,)
    assert delayed.factual_anchors == FactualAnchors(chord="G", count=1)

    # STROKE_DIRECTION respects min_direction_confidence (>= boundary) and ignores UNKNOWN.
    low_conf = aggregate_diagnosis(
        [
            _frame(
                events=(_ev(0, expected=StrokeLabel.UP, detected=StrokeLabel.DOWN, dir_conf=0.64),)
            )
        ]
    )
    assert low_conf.is_clean_rep is True
    at_conf = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.UP,
                        detected=StrokeLabel.DOWN,
                        dir_conf=DEFAULT_MIN_DIRECTION_CONFIDENCE,
                    ),
                )
            )
        ]
    )
    assert at_conf.detected_faults == (FaultKind.STROKE_DIRECTION,)
    custom_cfg = aggregate_diagnosis(
        [
            _frame(
                events=(_ev(0, expected=StrokeLabel.UP, detected=StrokeLabel.DOWN, dir_conf=0.70),)
            )
        ],
        config=AggregatorConfig(min_direction_confidence=0.75),
    )
    assert custom_cfg.is_clean_rep is True
    unknown_dir = aggregate_diagnosis(
        [
            _frame(
                events=(_ev(0, expected=StrokeLabel.DOWN, detected=StrokeLabel.DIRECTION_UNKNOWN),)
            )
        ]
    )
    assert unknown_dir.is_clean_rep is True
    wrong_dir = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(0, expected=StrokeLabel.UP, detected=StrokeLabel.DOWN, dir_conf=0.75),
                    _ev(2, expected=StrokeLabel.DOWN, detected=StrokeLabel.UP, dir_conf=0.80),
                )
            )
        ],
        lesson=em_g,
    )
    assert wrong_dir.detected_faults == (FaultKind.STROKE_DIRECTION,)
    assert wrong_dir.factual_anchors == FactualAnchors(chord="Em", direction="up", count=2)

    # Intentional CHUCK/PALM_MUTE matched events do not trigger direction or string-list buzz.
    matched_percussive = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.CHUCK,
                        detected=StrokeLabel.CHUCK,
                        articulation=StrokeArticulation.CHUCK,
                        strings_missing=(0, 1),
                        extra_open_strings=(2,),
                    ),
                    _ev(
                        1,
                        expected=StrokeLabel.PALM_MUTE,
                        detected=StrokeLabel.PALM_MUTE,
                        articulation=StrokeArticulation.PALM_MUTE,
                        strings_missing=(0,),
                    ),
                    # Open-strummed CHUCK/PALM_MUTE emitting CLEAN is intentionally not mislabeled.
                    _ev(
                        2,
                        expected=StrokeLabel.CHUCK,
                        detected=StrokeLabel.DOWN,
                        articulation=StrokeArticulation.CLEAN,
                    ),
                    _ev(
                        3,
                        expected=StrokeLabel.PALM_MUTE,
                        detected=StrokeLabel.UP,
                        articulation=StrokeArticulation.CLEAN,
                    ),
                )
            )
        ]
    )
    assert matched_percussive.is_clean_rep is True

    # Explicit BUZZ on matched percussive, unmatched percussive missing strings, and bad accent
    # still surface their respective faults.
    perc_buzz = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.CHUCK,
                        detected=StrokeLabel.CHUCK,
                        articulation=StrokeArticulation.BUZZ,
                    ),
                )
            )
        ]
    )
    assert perc_buzz.detected_faults == (FaultKind.ARTICULATION_BUZZ,)

    unmatched_perc_missing = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.CHUCK,
                        detected=StrokeLabel.DOWN,
                        strings_missing=(0,),
                    ),
                )
            )
        ]
    )
    assert unmatched_perc_missing.detected_faults == (FaultKind.ARTICULATION_BUZZ,)
    assert unmatched_perc_missing.factual_anchors.string_cue == "string 1"

    perc_bad_accent = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.CHUCK,
                        detected=StrokeLabel.CHUCK,
                        articulation=StrokeArticulation.CHUCK,
                        accent_ok=False,
                    ),
                )
            )
        ]
    )
    assert perc_bad_accent.detected_faults == (FaultKind.ACCENT,)

    # ARTICULATION_BUZZ: 1, 2, and 3+ strings union + DEAD without string indices.
    buzz_one = aggregate_diagnosis([_frame(events=(_ev(0, strings_missing=(0,)),))], lesson=em_g)
    assert buzz_one.factual_anchors == FactualAnchors(chord="Em", count=1, string_cue="string 1")
    buzz_two = aggregate_diagnosis(
        [_frame(events=(_ev(0, extra_open_strings=(1, 0)),))],
        lesson=em_g,
    )
    assert buzz_two.factual_anchors == FactualAnchors(
        chord="Em", count=1, string_cue="strings 1 and 2"
    )
    buzz_three = aggregate_diagnosis(
        [
            _frame(
                events=(
                    _ev(0, articulation=StrokeArticulation.BUZZ, strings_missing=(0, 2)),
                    _ev(2, articulation=StrokeArticulation.DEAD, extra_open_strings=(5, 2)),
                )
            )
        ],
        lesson=em_g,
    )
    assert buzz_three.factual_anchors == FactualAnchors(
        chord="Em", count=2, string_cue="strings 1, 3, and 6"
    )
    dead_only = aggregate_diagnosis(
        [_frame(events=(_ev(0, articulation=StrokeArticulation.DEAD),))]
    )
    assert dead_only.detected_faults == (FaultKind.ARTICULATION_BUZZ,)
    assert dead_only.factual_anchors == FactualAnchors(count=1, string_cue=None)

    accent = aggregate_diagnosis([_frame(events=(_ev(2, accent_ok=False),))], lesson=em_g)
    assert accent.detected_faults == (FaultKind.ACCENT,)
    assert accent.factual_anchors == FactualAnchors(chord="G", count=1)


@pytest.mark.unit
def test_chord_switch_resolution_anchors_isolation_and_vision() -> None:
    c_am = load_starter_drill("guitar_open_c_am_intro")
    chuck = load_starter_drill("guitar_pop_44_chuck_backbeat")

    assert (
        aggregate_diagnosis(
            [_frame(exercise_id=c_am.lesson_id, chord_switch_delay_ms=200.0)], lesson=c_am
        ).factual_anchors.chord
        == "Am"
    )
    # Skips percussive CHUCK at slot 2 and resolves harmonic transition G -> C at slot 4.
    assert (
        aggregate_diagnosis(
            [_frame(exercise_id=chuck.lesson_id, chord_switch_delay_ms=200.0)], lesson=chuck
        ).factual_anchors.chord
        == "C"
    )
    # Percussive and out-of-range event slots return chord=None.
    perc_accent = aggregate_diagnosis(
        [
            _frame(
                exercise_id=chuck.lesson_id,
                events=(_ev(2, accent_ok=False), _ev(31, accent_ok=False)),
            )
        ],
        lesson=chuck,
    )
    assert perc_accent.factual_anchors == FactualAnchors(chord=None, count=2)

    # Synthetic 3-chord bar: Em -> G (slot 1) -> D (slot 2).
    three_chord = _synthetic_lesson(
        "syn_3chord",
        [
            ("1.0", "Em", (4, 7, 11), "strum"),
            ("2.0", "G", (2, 7, 11), "strum"),
            ("3.0", "D", (2, 6, 9), "strum"),
        ],
    )
    # Largest positive onset_err_ms picks slot 2 (D); abstained/missed/extra ignored.
    pick_d = aggregate_diagnosis(
        [
            _frame(
                exercise_id="syn_3chord",
                chord_switch_delay_ms=220.0,
                events=(
                    _ev(1, onset_err_ms=25.0),
                    _ev(2, onset_err_ms=140.0),
                ),
            )
        ],
        lesson=three_chord,
    )
    assert pick_d.factual_anchors.chord == "D"

    fallback_first = aggregate_diagnosis(
        [
            _frame(
                exercise_id="syn_3chord",
                chord_switch_delay_ms=220.0,
                events=(
                    _ev(1, slot_abstain_reason=SlotAbstainReason.SPEECH_BLEED, onset_err_ms=200.0),
                    _ev(2, detected=StrokeLabel.MISSED, onset_err_ms=250.0),
                ),
            )
        ],
        lesson=three_chord,
    )
    assert fallback_first.anchors_for(FaultKind.CHORD_SWITCH).chord == "G"
    assert fallback_first.detected_faults == (FaultKind.PULSE_TIMING, FaultKind.CHORD_SWITCH)

    # Non-transition event ignored; earlier slot with larger error wins over later smaller error.
    pick_g_tie = aggregate_diagnosis(
        [
            _frame(
                exercise_id="syn_3chord",
                chord_switch_delay_ms=220.0,
                events=(
                    _ev(0, onset_err_ms=300.0),
                    _ev(1, onset_err_ms=100.0),
                    _ev(2, onset_err_ms=100.0),
                ),
            ),
            _frame(
                exercise_id="syn_3chord",
                bar_index=1,
                chord_switch_delay_ms=230.0,
                events=(_ev(1, onset_err_ms=20.0), _ev(2, onset_err_ms=180.0)),
            ),
        ],
        lesson=three_chord,
    )
    assert pick_g_tie.anchors_for(FaultKind.CHORD_SWITCH) == FactualAnchors(chord="G", count=2)

    # Single-chord bar falls back to first harmonic event; all-percussive returns None.
    single_chord = _synthetic_lesson("syn_1chord", [("1.0", "Em", (4, 7, 11), "strum")])
    assert (
        aggregate_diagnosis(
            [_frame(exercise_id="syn_1chord", chord_switch_delay_ms=200.0)], lesson=single_chord
        ).factual_anchors.chord
        == "Em"
    )
    # Profile not in lesson.instrument_profile_ids uses fallback cross-profile key cleanly.
    assert (
        aggregate_diagnosis(
            [
                _frame(
                    exercise_id="syn_3chord",
                    profile_id="other_profile",
                    chord_switch_delay_ms=200.0,
                )
            ],
            lesson=three_chord,
        ).factual_anchors.chord
        == "G"
    )
    only_perc = _synthetic_lesson("syn_perc", [("1.0", "CHUCK", (), "chuck")])
    assert (
        aggregate_diagnosis(
            [_frame(exercise_id="syn_perc", chord_switch_delay_ms=200.0)], lesson=only_perc
        ).factual_anchors.chord
        is None
    )
    assert (
        aggregate_diagnosis(
            [_frame(chord_switch_delay_ms=200.0)], lesson=None
        ).factual_anchors.chord
        is None
    )

    # Multi-fault anchor isolation + v1.1 wrist_vision_summary compatibility.
    em_g = load_starter_drill("guitar_open_em_g_intro")
    multi = aggregate_diagnosis(
        [
            _frame(
                chord_switch_delay_ms=210.0,
                events=(
                    _ev(
                        0,
                        expected=StrokeLabel.UP,
                        detected=StrokeLabel.DOWN,
                        articulation=StrokeArticulation.BUZZ,
                        strings_missing=(0,),
                        accent_ok=False,
                    ),
                ),
                vision=_vision_summary("pose_plus_flow"),
            ),
            _frame(
                bar_index=1,
                vision=WristVisionSummary(
                    burst_id="burst_02",
                    vision_active=True,
                    vision_mode="luma_flow_only",
                    bar_indices=(1,),
                    fps_actual=30.0,
                    pose_fps_actual=0.0,
                    visual_strokes=(),
                    pendulum_continuity_score=None,
                    wrist_flex_vs_translation_ratio=None,
                    vision_confidence=0.9,
                    vision_abstain_reason=None,
                ),
            ),
        ],
        lesson=em_g,
    )
    assert multi.wrist_vision_present is True
    assert multi.detected_faults == (
        FaultKind.CHORD_SWITCH,
        FaultKind.STROKE_DIRECTION,
        FaultKind.ARTICULATION_BUZZ,
        FaultKind.ACCENT,
    )
    assert multi.factual_anchors == FactualAnchors(chord="G", count=1)
    assert multi.anchors_for(FaultKind.STROKE_DIRECTION) == FactualAnchors(
        chord="Em", direction="up", count=1
    )
    assert multi.anchors_for(FaultKind.ARTICULATION_BUZZ) == FactualAnchors(
        chord="Em", count=1, string_cue="string 1"
    )
    assert multi.anchors_for(FaultKind.ACCENT) == FactualAnchors(chord="Em", count=1)
    assert multi.anchors_for(FaultKind.RETUNE) == FactualAnchors()

    # Abstained v1.1 wrist_vision_summary is tolerated without crashing.
    abstained_vision = WristVisionSummary(
        burst_id="burst_03",
        vision_active=True,
        vision_mode="pose_plus_flow",
        bar_indices=(0,),
        fps_actual=30.0,
        pose_fps_actual=0.0,
        visual_strokes=(),
        pendulum_continuity_score=None,
        wrist_flex_vs_translation_ratio=None,
        vision_confidence=0.2,
        vision_abstain_reason="VISION_OCCLUDED",
    )
    with_abs_vision = aggregate_diagnosis([_frame(vision=abstained_vision)], lesson=em_g)
    assert with_abs_vision.wrist_vision_present is True
    assert with_abs_vision.is_clean_rep is True

    # Determinism across repeated calls.
    assert aggregate_diagnosis([_frame(vision=abstained_vision)], lesson=em_g) == with_abs_vision
