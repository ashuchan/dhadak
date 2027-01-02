"""Deterministic U6 diagnosis aggregator for 1-3 bar telemetry windows.

Pure Python 3.11+ stdlib only (zero external runtime dependencies).
Deterministic, zero clock calls, zero RNG/UUIDs, and strictly volatile-RAM-only:
never writes raw media or telemetry payloads to disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from dhadak.audio_capture import LoopbackSource
from dhadak.dsp import AbstainReason, SlotAbstainReason
from dhadak.instrument_profile import _require_sequence, _require_strict_int
from dhadak.tab_json_license import require_clean_str
from dhadak.tab_json_schema import TabEvent, TabLesson
from dhadak.telemetry_schema import (
    MAX_BAR_DURATION_MS,
    MAX_TUNING_OFFSET_CENTS,
    DiagnosticTelemetryFrame,
    StrokeArticulation,
    StrokeEvent,
    StrokeLabel,
    TimingDrift,
    TimingDriftLabel,
    VisualStroke,
    WristVisionSummary,
    _require_bool,
    _require_bounded_float,
    _require_id_field,
)
from dhadak.tuner import TUNER_DETUNED_CENTS

MIN_WINDOW_BARS = 1
MAX_WINDOW_BARS = 3
DEFAULT_CHORD_SWITCH_THRESHOLD_MS = 150.0
# core/src/strum_direction.cpp:259,271 abstains below |score| < 0.35, so emitted D/U events
# satisfy dir_conf >= 0.5 + 0.5 * 0.35 = 0.675; 0.65 keeps all emitted U4 calls eligible
# while remaining configurable (e.g., 0.75 for ADR-0001 §3.A vision tie-breaking).
DEFAULT_MIN_DIRECTION_CONFIDENCE = 0.65

_UINT32_MAX = 0xFFFF_FFFF
_MAX_ANCHOR_COUNT = 10_000
_ALLOWED_ANCHOR_DIRECTIONS = frozenset({"down", "up"})
_STROKE_DIRECTION_NAMES: dict[StrokeLabel, str] = {
    StrokeLabel.DOWN: "down",
    StrokeLabel.UP: "up",
}
_PERCUSSIVE_LABELS = frozenset({StrokeLabel.CHUCK, StrokeLabel.PALM_MUTE})
_BUZZ_OR_DEAD = frozenset({StrokeArticulation.BUZZ, StrokeArticulation.DEAD})


class FaultKind(IntEnum):
    """Canonical U6 fault categories ordered by One-Thing Rule priority."""

    NONE = 0
    PAIN_STOP = 1
    RETUNE = 2
    ABSTAIN = 3
    PULSE_TIMING = 4
    CHORD_SWITCH = 5
    STROKE_DIRECTION = 6
    ARTICULATION_BUZZ = 7
    ACCENT = 8


FAULT_PRIORITY_ORDER: tuple[FaultKind, ...] = (
    FaultKind.PAIN_STOP,
    FaultKind.RETUNE,
    FaultKind.ABSTAIN,
    FaultKind.PULSE_TIMING,
    FaultKind.CHORD_SWITCH,
    FaultKind.STROKE_DIRECTION,
    FaultKind.ARTICULATION_BUZZ,
    FaultKind.ACCENT,
)
_FAULT_PRIORITY_INDEX: dict[FaultKind, int] = {
    fault: idx for idx, fault in enumerate(FAULT_PRIORITY_ORDER)
}
_PLAYING_FAULTS: frozenset[FaultKind] = frozenset(
    {
        FaultKind.PULSE_TIMING,
        FaultKind.CHORD_SWITCH,
        FaultKind.STROKE_DIRECTION,
        FaultKind.ARTICULATION_BUZZ,
        FaultKind.ACCENT,
    }
)


def _require_nonneg_strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _require_positive_bounded_float(value: Any, name: str, upper: float) -> float:
    num = _require_bounded_float(value, name, 0.0, upper)
    if num <= 0.0:
        raise ValueError(f"{name} must be in (0.0, {upper}], got {num}")
    return num


@dataclass(frozen=True)
class AggregatorConfig:
    """Validated thresholds controlling U6 fault aggregation."""

    chord_switch_threshold_ms: float = DEFAULT_CHORD_SWITCH_THRESHOLD_MS
    min_direction_confidence: float = DEFAULT_MIN_DIRECTION_CONFIDENCE
    detuned_cents_threshold: float = TUNER_DETUNED_CENTS

    def __post_init__(self) -> None:
        switch_ms = _require_positive_bounded_float(
            self.chord_switch_threshold_ms,
            "chord_switch_threshold_ms",
            MAX_BAR_DURATION_MS,
        )
        min_dir_conf = _require_bounded_float(
            self.min_direction_confidence,
            "min_direction_confidence",
            0.0,
            1.0,
        )
        detuned_cents = _require_positive_bounded_float(
            self.detuned_cents_threshold,
            "detuned_cents_threshold",
            MAX_TUNING_OFFSET_CENTS,
        )
        object.__setattr__(self, "chord_switch_threshold_ms", switch_ms)
        object.__setattr__(self, "min_direction_confidence", min_dir_conf)
        object.__setattr__(self, "detuned_cents_threshold", detuned_cents)


@dataclass(frozen=True)
class FactualAnchors:
    """Immutable, jargon-free factual anchors extracted for U7 ELI5 coaching."""

    chord: str | None = None
    direction: str | None = None
    count: int | None = None
    string_cue: str | None = None

    def __post_init__(self) -> None:
        chord = (
            None if self.chord is None else require_clean_str(self.chord, "factual_anchors.chord")
        )
        direction = self.direction
        if direction is not None:
            if not isinstance(direction, str):
                raise TypeError(
                    "factual_anchors.direction must be 'down', 'up', or None, "
                    f"got {type(direction).__name__}"
                )
            if direction not in _ALLOWED_ANCHOR_DIRECTIONS:
                raise ValueError(
                    "factual_anchors.direction must be one of ['down', 'up'] or None, "
                    f"got {direction!r}"
                )
        count = (
            None
            if self.count is None
            else _require_strict_int(self.count, "factual_anchors.count", 1, _MAX_ANCHOR_COUNT)
        )
        string_cue = (
            None
            if self.string_cue is None
            else require_clean_str(self.string_cue, "factual_anchors.string_cue")
        )
        object.__setattr__(self, "chord", chord)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "string_cue", string_cue)


def _validate_detected_faults(detected_faults: Any) -> tuple[FaultKind, ...]:
    if not isinstance(detected_faults, tuple):
        raise TypeError(
            f"detected_faults must be a tuple of FaultKind, got {type(detected_faults).__name__}"
        )
    if not detected_faults:
        raise ValueError("detected_faults must be non-empty")
    for i, item in enumerate(detected_faults):
        if not isinstance(item, FaultKind):
            raise TypeError(f"detected_faults[{i}] must be a FaultKind, got {type(item).__name__}")
    if detected_faults == (FaultKind.NONE,):
        return detected_faults
    prev_idx = -1
    for i, fault in enumerate(detected_faults):
        if fault == FaultKind.NONE:
            raise ValueError("FaultKind.NONE must not be combined with other faults")
        cur_idx = _FAULT_PRIORITY_INDEX[fault]
        if cur_idx <= prev_idx:
            raise ValueError(
                "detected_faults must be unique and sorted in FAULT_PRIORITY_ORDER "
                f"(error at index {i}: {fault.name})"
            )
        prev_idx = cur_idx
    return detected_faults


def _validate_anchors_by_fault(
    anchors_by_fault: Any,
    detected_set: frozenset[FaultKind],
) -> dict[FaultKind, FactualAnchors]:
    if not isinstance(anchors_by_fault, tuple):
        raise TypeError(
            "anchors_by_fault must be a tuple of (FaultKind, FactualAnchors) pairs, "
            f"got {type(anchors_by_fault).__name__}"
        )
    anchor_map: dict[FaultKind, FactualAnchors] = {}
    for i, entry in enumerate(anchors_by_fault):
        if not isinstance(entry, tuple) or len(entry) != 2:
            detail = f"len={len(entry)}" if isinstance(entry, tuple) else type(entry).__name__
            raise ValueError(
                f"anchors_by_fault[{i}] must be a 2-tuple (FaultKind, FactualAnchors), got {detail}"
            )
        fault, anchors = entry
        if not isinstance(fault, FaultKind):
            raise TypeError(
                f"anchors_by_fault[{i}][0] must be a FaultKind, got {type(fault).__name__}"
            )
        if not isinstance(anchors, FactualAnchors):
            raise TypeError(
                f"anchors_by_fault[{i}][1] must be a FactualAnchors, got {type(anchors).__name__}"
            )
        if fault in anchor_map:
            raise ValueError(f"anchors_by_fault contains duplicate fault key {fault.name}")
        if fault not in _PLAYING_FAULTS:
            raise ValueError(f"anchors_by_fault key {fault.name} must be a playing fault")
        if fault not in detected_set:
            raise ValueError(f"anchors_by_fault key {fault.name} is not present in detected_faults")
        anchor_map[fault] = anchors
    return anchor_map


@dataclass(frozen=True)
class DiagnosisSummary:
    """Immutable aggregated summary over 1-3 DiagnosticTelemetryFrame v1.1 bars.

    `bar_indices` preserves caller order and permits repeated/non-monotonic indices
    (for example `(0, 0)` when looping a single drill bar).
    """

    exercise_id: str
    instrument_profile_id: str
    window_bar_count: int
    scored_bar_count: int
    abstained_bar_count: int
    bar_indices: tuple[int, ...]
    scorable_event_count: int
    abstained_event_count: int
    detected_faults: tuple[FaultKind, ...]
    abstain_reason: AbstainReason
    retune_required: bool
    all_abstained: bool
    is_clean_rep: bool
    has_playing_fault: bool
    pain_stop: bool
    wrist_vision_present: bool
    factual_anchors: FactualAnchors
    anchors_by_fault: tuple[tuple[FaultKind, FactualAnchors], ...] = ()

    def __post_init__(self) -> None:
        _require_id_field(self.exercise_id, "exercise_id")
        _require_id_field(self.instrument_profile_id, "instrument_profile_id")
        win_count = _require_strict_int(
            self.window_bar_count, "window_bar_count", MIN_WINDOW_BARS, MAX_WINDOW_BARS
        )
        scored_count = _require_strict_int(self.scored_bar_count, "scored_bar_count", 0, win_count)
        abstained_count = _require_strict_int(
            self.abstained_bar_count, "abstained_bar_count", 0, win_count
        )
        if scored_count + abstained_count != win_count:
            raise ValueError(
                f"scored_bar_count ({scored_count}) + abstained_bar_count ({abstained_count}) "
                f"must equal window_bar_count ({win_count})"
            )
        if not isinstance(self.bar_indices, tuple):
            raise TypeError(
                f"bar_indices must be a tuple of ints, got {type(self.bar_indices).__name__}"
            )
        if len(self.bar_indices) != win_count:
            raise ValueError(
                f"bar_indices length ({len(self.bar_indices)}) must equal "
                f"window_bar_count ({win_count})"
            )
        for i, bar_idx in enumerate(self.bar_indices):
            _require_strict_int(bar_idx, f"bar_indices[{i}]", 0, _UINT32_MAX)
        _require_nonneg_strict_int(self.scorable_event_count, "scorable_event_count")
        _require_nonneg_strict_int(self.abstained_event_count, "abstained_event_count")
        if not isinstance(self.abstain_reason, AbstainReason):
            raise TypeError(
                f"abstain_reason must be an AbstainReason, got {type(self.abstain_reason).__name__}"
            )
        retune_req = _require_bool(self.retune_required, "retune_required")
        all_abs = _require_bool(self.all_abstained, "all_abstained")
        is_clean = _require_bool(self.is_clean_rep, "is_clean_rep")
        has_playing = _require_bool(self.has_playing_fault, "has_playing_fault")
        pain = _require_bool(self.pain_stop, "pain_stop")
        _require_bool(self.wrist_vision_present, "wrist_vision_present")
        if not isinstance(self.factual_anchors, FactualAnchors):
            raise TypeError(
                "factual_anchors must be a FactualAnchors, "
                f"got {type(self.factual_anchors).__name__}"
            )

        faults = _validate_detected_faults(self.detected_faults)
        fault_set = frozenset(faults)
        fault_names = tuple(f.name for f in faults)
        if has_playing != any(f in _PLAYING_FAULTS for f in faults):
            raise ValueError(
                f"has_playing_fault ({has_playing}) does not match detected_faults {fault_names}"
            )
        if pain != (FaultKind.PAIN_STOP in fault_set):
            raise ValueError(f"pain_stop ({pain}) does not match detected_faults {fault_names}")
        if retune_req != (FaultKind.RETUNE in fault_set):
            raise ValueError(
                f"retune_required ({retune_req}) does not match detected_faults {fault_names}"
            )
        if all_abs != (FaultKind.ABSTAIN in fault_set):
            raise ValueError(
                f"all_abstained ({all_abs}) does not match detected_faults {fault_names}"
            )
        if retune_req and all_abs:
            raise ValueError("retune_required and all_abstained cannot both be True")
        if is_clean != (faults == (FaultKind.NONE,)):
            raise ValueError(
                f"is_clean_rep ({is_clean}) does not match detected_faults {fault_names}"
            )
        if is_clean and (scored_count == 0 or self.abstain_reason != AbstainReason.NONE):
            raise ValueError(
                "clean rep requires scored_bar_count > 0 and abstain_reason == AbstainReason.NONE "
                f"(got scored_bar_count={scored_count}, abstain_reason={self.abstain_reason.name})"
            )
        if retune_req and self.abstain_reason != AbstainReason.DETUNED:
            raise ValueError(
                "retune_required requires abstain_reason == AbstainReason.DETUNED, "
                f"got {self.abstain_reason.name}"
            )
        if all_abs and self.abstain_reason in (AbstainReason.NONE, AbstainReason.DETUNED):
            raise ValueError(
                "all_abstained requires abstain_reason outside (NONE, DETUNED), "
                f"got {self.abstain_reason.name}"
            )

        anchor_map = _validate_anchors_by_fault(self.anchors_by_fault, fault_set)
        expected_primary_anchors = anchor_map.get(faults[0], FactualAnchors())
        if self.factual_anchors != expected_primary_anchors:
            raise ValueError(
                f"factual_anchors must match anchors_for({faults[0].name}): "
                f"expected {expected_primary_anchors!r}, got {self.factual_anchors!r}"
            )

    def anchors_for(self, fault: FaultKind) -> FactualAnchors:
        """Return isolated factual anchors recorded for `fault` (or empty anchors)."""
        if not isinstance(fault, FaultKind):
            raise TypeError(f"fault must be a FaultKind, got {type(fault).__name__}")
        for entry_fault, anchors in self.anchors_by_fault:
            if entry_fault == fault:
                return anchors
        return FactualAnchors()


def _validate_frame_structure(frame: Any, index: int) -> None:
    ctx = f"frames[{index}]"
    if not isinstance(frame, DiagnosticTelemetryFrame):
        raise TypeError(f"{ctx} must be a DiagnosticTelemetryFrame, got {type(frame).__name__}")
    if not isinstance(frame.loopback_source, LoopbackSource):
        raise TypeError(
            f"{ctx}.loopback_source must be a LoopbackSource, "
            f"got {type(frame.loopback_source).__name__}"
        )
    if not isinstance(frame.abstain_reason, AbstainReason):
        raise TypeError(
            f"{ctx}.abstain_reason must be an AbstainReason, "
            f"got {type(frame.abstain_reason).__name__}"
        )
    if not isinstance(frame.timing_drift, TimingDrift):
        raise TypeError(
            f"{ctx}.timing_drift must be a TimingDrift, got {type(frame.timing_drift).__name__}"
        )
    if not isinstance(frame.timing_drift.label, TimingDriftLabel):
        raise TypeError(
            f"{ctx}.timing_drift.label must be a TimingDriftLabel, "
            f"got {type(frame.timing_drift.label).__name__}"
        )
    events = _require_sequence(
        frame.stroke_events, f"{ctx}.stroke_events", "a sequence of StrokeEvent"
    )
    for ev_idx, ev in enumerate(events):
        ev_ctx = f"{ctx}.stroke_events[{ev_idx}]"
        if not isinstance(ev, StrokeEvent):
            raise TypeError(f"{ev_ctx} must be a StrokeEvent, got {type(ev).__name__}")
        if not isinstance(ev.expected, StrokeLabel):
            raise TypeError(
                f"{ev_ctx}.expected must be a StrokeLabel, got {type(ev.expected).__name__}"
            )
        if not isinstance(ev.detected, StrokeLabel):
            raise TypeError(
                f"{ev_ctx}.detected must be a StrokeLabel, got {type(ev.detected).__name__}"
            )
        if not isinstance(ev.articulation, StrokeArticulation):
            raise TypeError(
                f"{ev_ctx}.articulation must be a StrokeArticulation, "
                f"got {type(ev.articulation).__name__}"
            )
        if not isinstance(ev.slot_abstain_reason, SlotAbstainReason):
            raise TypeError(
                f"{ev_ctx}.slot_abstain_reason must be a SlotAbstainReason, "
                f"got {type(ev.slot_abstain_reason).__name__}"
            )
    vision = frame.wrist_vision_summary
    if vision is not None:
        if not isinstance(vision, WristVisionSummary):
            raise TypeError(
                f"{ctx}.wrist_vision_summary must be a WristVisionSummary or None, "
                f"got {type(vision).__name__}"
            )
        visual_strokes = _require_sequence(
            vision.visual_strokes,
            f"{ctx}.wrist_vision_summary.visual_strokes",
            "a sequence of VisualStroke",
        )
        for vs_idx, vs in enumerate(visual_strokes):
            if not isinstance(vs, VisualStroke):
                raise TypeError(
                    f"{ctx}.wrist_vision_summary.visual_strokes[{vs_idx}] must be a "
                    f"VisualStroke, got {type(vs).__name__}"
                )
    # Run to_dict() for its validate_telemetry_dict pass so numeric bounds, finiteness, and
    # enum mappings are enforced even if a frozen frame was mutated via object.__setattr__.
    try:
        frame.to_dict()
    except KeyError as exc:
        raise ValueError(f"{ctx} contains invalid enum value: {exc}") from exc


def _format_string_cue(string_indices: set[int]) -> str | None:
    if not string_indices:
        return None
    # Convert 0-based internal indices to 1-based player-facing top-down string numbers.
    ordered = sorted(idx + 1 for idx in string_indices)
    if len(ordered) == 1:
        return f"string {ordered[0]}"
    if len(ordered) == 2:
        return f"strings {ordered[0]} and {ordered[1]}"
    return f"strings {', '.join(str(num) for num in ordered[:-1])}, and {ordered[-1]}"


def _event_chord_symbol(slot: int, lesson: TabLesson | None) -> str | None:
    if lesson is None or not (0 <= slot < len(lesson.events)):
        return None
    ev = lesson.events[slot]
    return ev.chord_symbol if ev.pitch_class_set else None


def _harmonic_event_key(event: TabEvent, profile_id: str, use_profile_key: bool) -> Any:
    pcs = frozenset(event.pitch_class_set)
    if use_profile_key:
        return (pcs, frozenset(event.voicings_for(profile_id)))
    return (pcs, tuple(sorted((pid, frozenset(v)) for pid, v in event.valid_voicings)))


def _is_event_abstained(ev: StrokeEvent) -> bool:
    return (
        ev.slot_abstain_reason != SlotAbstainReason.NONE
        or ev.articulation == StrokeArticulation.ABSTAIN
    )


def _is_event_missed(ev: StrokeEvent) -> bool:
    return ev.detected == StrokeLabel.MISSED or ev.articulation == StrokeArticulation.MISSED


def _resolve_chord_switch_anchor(
    frame: DiagnosticTelemetryFrame,
    lesson: TabLesson | None,
) -> str | None:
    if lesson is None:
        return None
    harmonic_indices = [idx for idx, ev in enumerate(lesson.events) if ev.pitch_class_set]
    if not harmonic_indices:
        return None
    # When the frame's profile isn't declared on the lesson, fall back to comparing all
    # declared voicings across profiles so transitions still resolve deterministically.
    use_profile = frame.instrument_profile_id in lesson.instrument_profile_ids
    transitions: list[int] = []
    prev_key: Any = None
    for idx in harmonic_indices:
        key = _harmonic_event_key(lesson.events[idx], frame.instrument_profile_id, use_profile)
        if prev_key is not None and key != prev_key:
            transitions.append(idx)
        prev_key = key
    if not transitions:
        # Preserve a concrete chord cue when switch delay fires on a single-chord bar.
        return lesson.events[harmonic_indices[0]].chord_symbol
    if len(transitions) == 1:
        return lesson.events[transitions[0]].chord_symbol

    transition_set = frozenset(transitions)
    best_slot: int | None = None
    best_key: tuple[float, int] | None = None
    for ev in frame.stroke_events:
        if ev.slot not in transition_set:
            continue
        if ev.expected == StrokeLabel.NONE or _is_event_abstained(ev) or _is_event_missed(ev):
            continue
        # Break equal onset-delay ties toward the earliest transition slot in the bar.
        cand_key = (max(0.0, ev.onset_err_ms), -ev.slot)
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_slot = ev.slot
    target_idx = transitions[0] if best_slot is None else best_slot
    return lesson.events[target_idx].chord_symbol


@dataclass
class _FaultAccumulator:
    pulse_count: int = 0
    pulse_missed_seen: bool = False
    pulse_chord: str | None = None
    switch_count: int = 0
    switch_chord: str | None = None
    direction_count: int = 0
    direction_expected: str | None = None
    direction_chord: str | None = None
    buzz_count: int = 0
    buzz_chord: str | None = None
    buzz_strings: set[int] | None = None
    accent_count: int = 0
    accent_chord: str | None = None

    def record_bar_drift(self) -> None:
        self.pulse_count += 1

    def record_missed(self, chord: str | None) -> None:
        if not self.pulse_missed_seen:
            self.pulse_missed_seen = True
            self.pulse_chord = chord
        self.pulse_count += 1

    def record_chord_switch(self, chord: str | None) -> None:
        if self.switch_count == 0:
            self.switch_chord = chord
        self.switch_count += 1

    def record_direction(self, direction: str, chord: str | None) -> None:
        if self.direction_count == 0:
            self.direction_expected = direction
            self.direction_chord = chord
        self.direction_count += 1

    def record_buzz(self, chord: str | None, strings: Sequence[int]) -> None:
        if self.buzz_strings is None:
            self.buzz_strings = set()
        if self.buzz_count == 0:
            self.buzz_chord = chord
        self.buzz_strings.update(strings)
        self.buzz_count += 1

    def record_accent(self, chord: str | None) -> None:
        if self.accent_count == 0:
            self.accent_chord = chord
        self.accent_count += 1

    def build_anchors(self) -> dict[FaultKind, FactualAnchors]:
        anchors: dict[FaultKind, FactualAnchors] = {}
        if self.pulse_count > 0:
            anchors[FaultKind.PULSE_TIMING] = FactualAnchors(
                chord=self.pulse_chord,
                count=self.pulse_count,
            )
        if self.switch_count > 0:
            anchors[FaultKind.CHORD_SWITCH] = FactualAnchors(
                chord=self.switch_chord,
                count=self.switch_count,
            )
        if self.direction_count > 0:
            anchors[FaultKind.STROKE_DIRECTION] = FactualAnchors(
                chord=self.direction_chord,
                direction=self.direction_expected,
                count=self.direction_count,
            )
        if self.buzz_count > 0:
            string_cue = (
                None if self.buzz_strings is None else _format_string_cue(self.buzz_strings)
            )
            anchors[FaultKind.ARTICULATION_BUZZ] = FactualAnchors(
                chord=self.buzz_chord,
                count=self.buzz_count,
                string_cue=string_cue,
            )
        if self.accent_count > 0:
            anchors[FaultKind.ACCENT] = FactualAnchors(
                chord=self.accent_chord,
                count=self.accent_count,
            )
        return anchors


def _process_scored_event(
    ev: StrokeEvent,
    cfg: AggregatorConfig,
    lesson: TabLesson | None,
    acc: _FaultAccumulator,
) -> tuple[bool, bool]:
    # Extra strums (expected == NONE) have no is_extra flag in v1.1 telemetry and U4 forces
    # accent_ok=False with empty string lists; skip them before counting or fault detection.
    if ev.expected == StrokeLabel.NONE:
        return (False, False)
    if _is_event_abstained(ev):
        return (False, True)

    chord = _event_chord_symbol(ev.slot, lesson)
    if _is_event_missed(ev):
        acc.record_missed(chord)
        return (True, False)

    # Open-strummed CHUCK/PALM_MUTE emits articulation=CLEAN in U4 (strum_articulation.cpp:365-384);
    # Stage 1 intentionally avoids mislabeling that as wrong direction or fret buzz.
    if (
        ev.expected in _STROKE_DIRECTION_NAMES
        and ev.detected in _STROKE_DIRECTION_NAMES
        and ev.detected != ev.expected
        and ev.dir_conf >= cfg.min_direction_confidence
    ):
        acc.record_direction(_STROKE_DIRECTION_NAMES[ev.expected], chord)

    matched_percussive = ev.expected in _PERCUSSIVE_LABELS and ev.detected == ev.expected
    bad_strings = (*ev.strings_missing, *ev.extra_open_strings)
    if ev.articulation in _BUZZ_OR_DEAD or (not matched_percussive and bool(bad_strings)):
        acc.record_buzz(chord, bad_strings)

    if not ev.accent_ok:
        acc.record_accent(chord)

    return (True, False)


def _validate_window_inputs(
    frames: Sequence[DiagnosticTelemetryFrame],
    config: AggregatorConfig | None,
    lesson: TabLesson | None,
    pain_stop: bool,
) -> tuple[tuple[DiagnosticTelemetryFrame, ...], AggregatorConfig, bool]:
    seq = _require_sequence(
        frames,
        "frames",
        f"a sequence of {MIN_WINDOW_BARS}-{MAX_WINDOW_BARS} DiagnosticTelemetryFrame",
    )
    if not (MIN_WINDOW_BARS <= len(seq) <= MAX_WINDOW_BARS):
        raise ValueError(
            f"frames length must be in [{MIN_WINDOW_BARS}, {MAX_WINDOW_BARS}], got {len(seq)}"
        )
    # Snapshot before validation so checks inspect the exact immutable tuple returned below.
    frame_tuple = tuple(seq)
    for idx, frame in enumerate(frame_tuple):
        _validate_frame_structure(frame, idx)

    exercise_id = frame_tuple[0].exercise_id
    profile_id = frame_tuple[0].instrument_profile_id
    for idx, frame in enumerate(frame_tuple[1:], start=1):
        if frame.exercise_id != exercise_id:
            raise ValueError(
                f"frames[{idx}].exercise_id ({frame.exercise_id!r}) does not match "
                f"frames[0].exercise_id ({exercise_id!r})"
            )
        if frame.instrument_profile_id != profile_id:
            raise ValueError(
                f"frames[{idx}].instrument_profile_id ({frame.instrument_profile_id!r}) does not "
                f"match frames[0].instrument_profile_id ({profile_id!r})"
            )

    if config is None:
        cfg = AggregatorConfig()
    elif isinstance(config, AggregatorConfig):
        cfg = config
    else:
        raise TypeError(f"config must be an AggregatorConfig or None, got {type(config).__name__}")

    if lesson is not None:
        if not isinstance(lesson, TabLesson):
            raise TypeError(f"lesson must be a TabLesson or None, got {type(lesson).__name__}")
        if lesson.lesson_id != exercise_id:
            raise ValueError(
                f"lesson.lesson_id ({lesson.lesson_id!r}) does not match "
                f"frames[0].exercise_id ({exercise_id!r})"
            )

    pain = _require_bool(pain_stop, "pain_stop")
    return (frame_tuple, cfg, pain)


def aggregate_diagnosis(
    frames: Sequence[DiagnosticTelemetryFrame],
    *,
    config: AggregatorConfig | None = None,
    lesson: TabLesson | None = None,
    pain_stop: bool = False,
) -> DiagnosisSummary:
    """Aggregate 1-3 validated DiagnosticTelemetryFrame v1.1 bars into a DiagnosisSummary."""
    frame_tuple, cfg, pain = _validate_window_inputs(frames, config, lesson, pain_stop)

    scored_bar_count = 0
    abstained_bar_count = 0
    scorable_event_count = 0
    abstained_event_count = 0
    retune_required = False
    last_bar_abstain_reason = AbstainReason.NONE
    acc = _FaultAccumulator()

    for frame in frame_tuple:
        if frame.abstain_reason == AbstainReason.DETUNED:
            retune_required = True
            abstained_bar_count += 1
            continue
        # Short-circuit non-DETUNED bar abstentions before checking tuning_offset_cents_max so
        # stale tuning readings on silent/noisy bars never falsely trigger RETUNE.
        if frame.abstain_reason != AbstainReason.NONE:
            abstained_bar_count += 1
            last_bar_abstain_reason = frame.abstain_reason
            continue
        if frame.tuning_offset_cents_max > cfg.detuned_cents_threshold:
            retune_required = True
            abstained_bar_count += 1
            continue

        scored_bar_count += 1
        if frame.timing_drift.label != TimingDriftLabel.ON_TIME:
            acc.record_bar_drift()
        if (
            frame.chord_switch_delay_ms is not None
            and frame.chord_switch_delay_ms > cfg.chord_switch_threshold_ms
        ):
            # record_chord_switch retains only the first delayed switch chord in the window.
            switch_chord = (
                _resolve_chord_switch_anchor(frame, lesson) if acc.switch_count == 0 else None
            )
            acc.record_chord_switch(switch_chord)

        for ev in frame.stroke_events:
            is_scorable, is_abstained = _process_scored_event(ev, cfg, lesson, acc)
            if is_scorable:
                scorable_event_count += 1
            elif is_abstained:
                abstained_event_count += 1

    playing_anchors = acc.build_anchors()
    has_bar_level_fault = (
        FaultKind.PULSE_TIMING in playing_anchors or FaultKind.CHORD_SWITCH in playing_anchors
    )
    all_abstained = (not retune_required) and (
        scored_bar_count == 0 or (scorable_event_count == 0 and not has_bar_level_fault)
    )

    if retune_required:
        window_abstain = AbstainReason.DETUNED
    elif scored_bar_count == 0:
        window_abstain = last_bar_abstain_reason
    elif all_abstained:
        # Mixed windows (e.g., SILENT bar + slot-abstained scored bar) report LOW_CONFIDENCE
        # rather than blaming SILENT for the non-silent bar.
        window_abstain = AbstainReason.LOW_CONFIDENCE
    else:
        window_abstain = AbstainReason.NONE

    active_faults: set[FaultKind] = set(playing_anchors.keys())
    if pain:
        active_faults.add(FaultKind.PAIN_STOP)
    if retune_required:
        active_faults.add(FaultKind.RETUNE)
    if all_abstained:
        active_faults.add(FaultKind.ABSTAIN)

    detected_faults = (
        tuple(f for f in FAULT_PRIORITY_ORDER if f in active_faults)
        if active_faults
        else (FaultKind.NONE,)
    )
    anchors_by_fault = tuple(
        (fault, playing_anchors[fault]) for fault in detected_faults if fault in _PLAYING_FAULTS
    )
    primary_anchors = playing_anchors.get(detected_faults[0], FactualAnchors())

    return DiagnosisSummary(
        exercise_id=frame_tuple[0].exercise_id,
        instrument_profile_id=frame_tuple[0].instrument_profile_id,
        window_bar_count=len(frame_tuple),
        scored_bar_count=scored_bar_count,
        abstained_bar_count=abstained_bar_count,
        bar_indices=tuple(frame.bar_index for frame in frame_tuple),
        scorable_event_count=scorable_event_count,
        abstained_event_count=abstained_event_count,
        detected_faults=detected_faults,
        abstain_reason=window_abstain,
        retune_required=retune_required,
        all_abstained=all_abstained,
        is_clean_rep=detected_faults == (FaultKind.NONE,),
        has_playing_fault=bool(playing_anchors),
        pain_stop=pain,
        wrist_vision_present=any(f.wrist_vision_summary is not None for f in frame_tuple),
        factual_anchors=primary_anchors,
        anchors_by_fault=anchors_by_fault,
    )


__all__ = [
    "AggregatorConfig",
    "DEFAULT_CHORD_SWITCH_THRESHOLD_MS",
    "DEFAULT_MIN_DIRECTION_CONFIDENCE",
    "DiagnosisSummary",
    "FAULT_PRIORITY_ORDER",
    "FactualAnchors",
    "FaultKind",
    "MAX_WINDOW_BARS",
    "MIN_WINDOW_BARS",
    "aggregate_diagnosis",
]
