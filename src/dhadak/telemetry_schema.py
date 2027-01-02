"""Strictly typed DiagnosticTelemetryFrame v1.1 schema, serializer, and validator.

Pure Python 3.11+ stdlib only (no external jsonschema dependency).
Matches ADR-0001 Appendix C and libtutorcore C ABI enums verbatim.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from dhadak.audio_capture import LoopbackSource
from dhadak.dsp import AbstainReason, SlotAbstainReason
from dhadak.instrument_profile import (
    _require_finite_float,
    _require_profile_id,
    _require_strict_int,
)

TELEMETRY_SCHEMA_VERSION = "1.1.0"
MAX_VOICINGS = 8
MAX_EXPECTED_SLOTS = 32
MAX_STROKE_EVENTS = 64
MAX_STRINGS = 12
SWING_RATIO_MIN = 0.50
SWING_RATIO_MAX = 0.67
MIN_TARGET_BPM = 20.0
MAX_TARGET_BPM = 300.0
MAX_BAR_DURATION_MS = 30_000.0
MAX_LOOPBACK_OFFSET_MS = 30_000.0
MAX_TUNING_OFFSET_CENTS = 1200.0

_UINT32_MAX = 0xFFFF_FFFF
_METER_RE = re.compile(r"([1-9][0-9]*)/(1|2|4|8|16|32)")


class TimingDriftLabel(IntEnum):
    """Timing drift classification labels matching dhadak_timing_drift_label_t."""

    ON_TIME = 0
    SLIGHT_RUSH = 1
    RUSHING = 2
    SLIGHT_DRAG = 3
    DRAGGING = 4
    UNEVEN_GROOVE = 5


class StrokeLabel(IntEnum):
    """Expected/detected stroke labels matching dhadak_stroke_label_t."""

    NONE = 0
    DOWN = 1
    UP = 2
    DIRECTION_UNKNOWN = 3
    MISSED = 4
    CHUCK = 5
    PALM_MUTE = 6


class GestureType(IntEnum):
    """Expected slot gesture types matching dhadak_gesture_type_t."""

    STRUM = 0
    CHUCK = 1
    PALM_MUTE = 2


class AccentLevel(IntEnum):
    """Expected slot accent strengths matching dhadak_accent_level_t."""

    STRONG = 0
    NORMAL = 1
    LIGHT = 2
    GHOST = 3


class Subdivision(IntEnum):
    """Rhythmic subdivision types matching dhadak_subdivision_t."""

    QUARTER = 0
    EIGHTH = 1
    SIXTEENTH = 2
    TRIPLET = 3


class StrokeArticulation(IntEnum):
    """Per-stroke articulation labels matching dhadak_stroke_articulation_t."""

    CLEAN = 0
    BUZZ = 1
    DEAD = 2
    ABSTAIN = 3
    CHUCK = 4
    PALM_MUTE = 5
    MISSED = 6


LOOPBACK_SOURCE_TO_STR: dict[LoopbackSource, str] = {
    LoopbackSource.CHIRP_SAFE_DB: "chirp_safe_db",
    LoopbackSource.DRIVER_REPORTED_USB_DI: "driver_reported_usb_di",
    LoopbackSource.OS_LATENCY_FALLBACK: "os_latency_fallback",
}
STR_TO_LOOPBACK_SOURCE: dict[str, LoopbackSource] = {
    v: k for k, v in LOOPBACK_SOURCE_TO_STR.items()
}

ABSTAIN_REASON_TO_STR: dict[AbstainReason, str | None] = {
    AbstainReason.NONE: None,
    AbstainReason.SILENT: "SILENT",
    AbstainReason.CLIPPING: "CLIPPING",
    AbstainReason.LOW_SNR: "LOW_SNR",
    AbstainReason.HIGH_REVERB: "HIGH_REVERB",
    AbstainReason.DETUNED: "DETUNED",
    AbstainReason.WRONG_INSTRUMENT: "WRONG_INSTRUMENT",
    AbstainReason.AMP_COMPRESSED: "AMP_COMPRESSED",
    AbstainReason.BT_HFP_DEGRADED: "BT_HFP_DEGRADED",
    AbstainReason.LOW_CONFIDENCE: "LOW_CONFIDENCE",
}
STR_TO_ABSTAIN_REASON: dict[str, AbstainReason] = {
    v: k for k, v in ABSTAIN_REASON_TO_STR.items() if v is not None
}

SLOT_ABSTAIN_REASON_TO_STR: dict[SlotAbstainReason, str | None] = {
    SlotAbstainReason.NONE: None,
    SlotAbstainReason.SPEECH_BLEED: "SPEECH_BLEED",
    SlotAbstainReason.TRANSIENT_NOISE: "TRANSIENT_NOISE",
    SlotAbstainReason.SLOT_LOW_CONFIDENCE: "SLOT_LOW_CONFIDENCE",
}
STR_TO_SLOT_ABSTAIN_REASON: dict[str, SlotAbstainReason] = {
    v: k for k, v in SLOT_ABSTAIN_REASON_TO_STR.items() if v is not None
}

TIMING_DRIFT_TO_STR: dict[TimingDriftLabel, str] = {
    TimingDriftLabel.ON_TIME: "on_time",
    TimingDriftLabel.SLIGHT_RUSH: "slight_rush",
    TimingDriftLabel.RUSHING: "rushing",
    TimingDriftLabel.SLIGHT_DRAG: "slight_drag",
    TimingDriftLabel.DRAGGING: "dragging",
    TimingDriftLabel.UNEVEN_GROOVE: "uneven_groove",
}
STR_TO_TIMING_DRIFT: dict[str, TimingDriftLabel] = {v: k for k, v in TIMING_DRIFT_TO_STR.items()}

STROKE_LABEL_TO_STR: dict[StrokeLabel, str] = {
    StrokeLabel.NONE: "none",
    StrokeLabel.DOWN: "D",
    StrokeLabel.UP: "U",
    StrokeLabel.DIRECTION_UNKNOWN: "direction_unknown",
    StrokeLabel.MISSED: "missed",
    StrokeLabel.CHUCK: "chuck",
    StrokeLabel.PALM_MUTE: "palm_mute",
}
STR_TO_STROKE_LABEL: dict[str, StrokeLabel] = {v: k for k, v in STROKE_LABEL_TO_STR.items()}

STROKE_ARTICULATION_TO_STR: dict[StrokeArticulation, str] = {
    StrokeArticulation.CLEAN: "clean",
    StrokeArticulation.BUZZ: "buzz",
    StrokeArticulation.DEAD: "dead",
    StrokeArticulation.ABSTAIN: "abstain",
    StrokeArticulation.CHUCK: "chuck",
    StrokeArticulation.PALM_MUTE: "palm_mute",
    StrokeArticulation.MISSED: "missed",
}
STR_TO_STROKE_ARTICULATION: dict[str, StrokeArticulation] = {
    v: k for k, v in STROKE_ARTICULATION_TO_STR.items()
}

VISION_MODES = frozenset({"pose_plus_flow", "luma_flow_only"})
VISUAL_STROKE_LABELS = frozenset({"D", "U", "direction_unknown"})
VISION_ABSTAIN_REASONS = frozenset(
    {
        "VISION_OCCLUDED",
        "VISION_LOW_LIGHT",
        "VISION_OUT_OF_FRAME",
        "VISION_MOTION_BLUR",
        "VISION_SYNC_UNAVAILABLE",
        "VISION_DEVICE_UNSUPPORTED",
    }
)

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "instrument_profile_id",
        "exercise_id",
        "bar_index",
        "meter",
        "target_bpm",
        "swing_ratio",
        "capo_fret",
        "loopback_offset_ms",
        "loopback_source",
        "snr_db",
        "clipping_flag",
        "rt60_proxy_ms",
        "tuning_offset_cents_max",
        "confidence",
        "abstain_reason",
        "timing_drift",
        "chord_switch_delay_ms",
        "stroke_events",
        "wrist_vision_summary",
    }
)
_DRIFT_KEYS = frozenset({"mean_ms", "slope_ms_per_beat", "iqr_ms", "label"})
_STROKE_EVENT_KEYS = frozenset(
    {
        "slot",
        "expected",
        "detected",
        "dir_conf",
        "onset_err_ms",
        "rms_rel_db",
        "accent_ok",
        "articulation",
        "strings_missing",
        "extra_open_strings",
        "slot_abstain_reason",
    }
)
_VISION_SUMMARY_KEYS = frozenset(
    {
        "burst_id",
        "vision_active",
        "vision_mode",
        "bar_indices",
        "fps_actual",
        "pose_fps_actual",
        "visual_strokes",
        "pendulum_continuity_score",
        "wrist_flex_vs_translation_ratio",
        "vision_confidence",
        "vision_abstain_reason",
    }
)
_VISUAL_STROKE_KEYS = frozenset({"bar_index", "slot", "detected", "dir_conf"})


def _check_exact_keys(mapping: Mapping[str, Any], expected: frozenset[str], ctx: str) -> None:
    keys = set(mapping.keys())
    missing = sorted(expected - keys)
    extra = sorted(str(k) for k in (keys - expected))
    if missing or extra:
        raise ValueError(f"invalid {ctx} keys (missing={missing}, extra={extra})")


def _require_bounded_float(value: Any, name: str, lo: float, hi: float) -> float:
    num = _require_finite_float(value, name)
    if num < lo or num > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {num}")
    return num


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_str_choice(value: Any, name: str, allowed: frozenset[str] | Mapping[str, Any]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


def _require_meter(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"meter must be a str, got {type(value).__name__}")
    match = _METER_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"meter must match N/D with D in {{1,2,4,8,16,32}}, got {value!r}")
    num = int(match.group(1))
    if not (1 <= num <= 32):
        raise ValueError(f"meter numerator must be in [1, 32], got {num}")
    return value


def _require_id_field(value: Any, name: str) -> str:
    try:
        return _require_profile_id(value)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{name}: {exc}") from exc


def _require_unique_string_indices(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of ints, got {type(value).__name__}")
    if len(value) > MAX_STRINGS:
        raise ValueError(f"{name} length {len(value)} exceeds MAX_STRINGS ({MAX_STRINGS})")
    out: list[int] = []
    seen: set[int] = set()
    for i, item in enumerate(value):
        idx = _require_strict_int(item, f"{name}[{i}]", 0, MAX_STRINGS - 1)
        if idx in seen:
            raise ValueError(f"{name} contains duplicate string index {idx}")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key not allowed: {key!r}")
        out[key] = val
    return out


@dataclass(frozen=True)
class TimingDrift:
    """Post-loopback timing drift summary for one bar."""

    mean_ms: float
    slope_ms_per_beat: float
    iqr_ms: float
    label: TimingDriftLabel

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_ms": self.mean_ms,
            "slope_ms_per_beat": self.slope_ms_per_beat,
            "iqr_ms": self.iqr_ms,
            "label": TIMING_DRIFT_TO_STR[self.label],
        }


@dataclass(frozen=True)
class StrokeEvent:
    """One aligned expected, missed, or extra strum event inside a bar."""

    slot: int
    expected: StrokeLabel
    detected: StrokeLabel
    dir_conf: float
    onset_err_ms: float
    rms_rel_db: float
    accent_ok: bool
    articulation: StrokeArticulation
    strings_missing: tuple[int, ...]
    extra_open_strings: tuple[int, ...]
    slot_abstain_reason: SlotAbstainReason

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "expected": STROKE_LABEL_TO_STR[self.expected],
            "detected": STROKE_LABEL_TO_STR[self.detected],
            "dir_conf": self.dir_conf,
            "onset_err_ms": self.onset_err_ms,
            "rms_rel_db": self.rms_rel_db,
            "accent_ok": self.accent_ok,
            "articulation": STROKE_ARTICULATION_TO_STR[self.articulation],
            "strings_missing": list(self.strings_missing),
            "extra_open_strings": list(self.extra_open_strings),
            "slot_abstain_reason": SLOT_ABSTAIN_REASON_TO_STR[self.slot_abstain_reason],
        }


@dataclass(frozen=True)
class VisualStroke:
    """One camera-derived wrist stroke observation in v1.1 telemetry."""

    bar_index: int
    slot: int
    detected: str
    dir_conf: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bar_index": self.bar_index,
            "slot": self.slot,
            "detected": self.detected,
            "dir_conf": self.dir_conf,
        }


@dataclass(frozen=True)
class WristVisionSummary:
    """Optional v1.1 wrist vision summary attached when camera burst is active."""

    burst_id: str
    vision_active: bool
    vision_mode: str
    bar_indices: tuple[int, ...]
    fps_actual: float
    pose_fps_actual: float
    visual_strokes: tuple[VisualStroke, ...]
    pendulum_continuity_score: float | None
    wrist_flex_vs_translation_ratio: float | None
    vision_confidence: float
    vision_abstain_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_id": self.burst_id,
            "vision_active": self.vision_active,
            "vision_mode": self.vision_mode,
            "bar_indices": list(self.bar_indices),
            "fps_actual": self.fps_actual,
            "pose_fps_actual": self.pose_fps_actual,
            "visual_strokes": [vs.to_dict() for vs in self.visual_strokes],
            "pendulum_continuity_score": self.pendulum_continuity_score,
            "wrist_flex_vs_translation_ratio": self.wrist_flex_vs_translation_ratio,
            "vision_confidence": self.vision_confidence,
            "vision_abstain_reason": self.vision_abstain_reason,
        }


@dataclass(frozen=True)
class DiagnosticTelemetryFrame:
    """Validated DiagnosticTelemetryFrame v1.1 matching ADR-0001 Appendix C."""

    schema_version: str
    instrument_profile_id: str
    exercise_id: str
    bar_index: int
    meter: str
    target_bpm: float
    swing_ratio: float
    capo_fret: int
    loopback_offset_ms: float
    loopback_source: LoopbackSource
    snr_db: float
    clipping_flag: bool
    rt60_proxy_ms: float
    tuning_offset_cents_max: float
    confidence: float
    abstain_reason: AbstainReason
    timing_drift: TimingDrift
    chord_switch_delay_ms: float | None
    stroke_events: tuple[StrokeEvent, ...]
    wrist_vision_summary: WristVisionSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize strictly the 20 top-level and 11 stroke_event Appendix C keys."""
        data = {
            "schema_version": self.schema_version,
            "instrument_profile_id": self.instrument_profile_id,
            "exercise_id": self.exercise_id,
            "bar_index": self.bar_index,
            "meter": self.meter,
            "target_bpm": self.target_bpm,
            "swing_ratio": self.swing_ratio,
            "capo_fret": self.capo_fret,
            "loopback_offset_ms": self.loopback_offset_ms,
            "loopback_source": LOOPBACK_SOURCE_TO_STR[self.loopback_source],
            "snr_db": self.snr_db,
            "clipping_flag": self.clipping_flag,
            "rt60_proxy_ms": self.rt60_proxy_ms,
            "tuning_offset_cents_max": self.tuning_offset_cents_max,
            "confidence": self.confidence,
            "abstain_reason": ABSTAIN_REASON_TO_STR[self.abstain_reason],
            "timing_drift": self.timing_drift.to_dict(),
            "chord_switch_delay_ms": self.chord_switch_delay_ms,
            "stroke_events": [ev.to_dict() for ev in self.stroke_events],
            "wrist_vision_summary": (
                None if self.wrist_vision_summary is None else self.wrist_vision_summary.to_dict()
            ),
        }
        validate_telemetry_dict(data)
        return data

    def to_json(self) -> str:
        """Serialize to strict JSON rejecting NaN/Infinity tokens."""
        return json.dumps(self.to_dict(), allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> DiagnosticTelemetryFrame:
        return from_dict(mapping)

    @classmethod
    def from_json(cls, payload: str) -> DiagnosticTelemetryFrame:
        return from_json(payload)


def _validate_timing_drift(raw: Any) -> TimingDrift:
    if not isinstance(raw, Mapping):
        raise TypeError(f"timing_drift must be a Mapping, got {type(raw).__name__}")
    _check_exact_keys(raw, _DRIFT_KEYS, "timing_drift")
    mean_ms = _require_bounded_float(raw["mean_ms"], "timing_drift.mean_ms", -30_000.0, 30_000.0)
    slope = _require_bounded_float(
        raw["slope_ms_per_beat"], "timing_drift.slope_ms_per_beat", -30_000.0, 30_000.0
    )
    iqr_ms = _require_bounded_float(raw["iqr_ms"], "timing_drift.iqr_ms", 0.0, 30_000.0)
    label_str = _require_str_choice(raw["label"], "timing_drift.label", STR_TO_TIMING_DRIFT)
    return TimingDrift(
        mean_ms=mean_ms,
        slope_ms_per_beat=slope,
        iqr_ms=iqr_ms,
        label=STR_TO_TIMING_DRIFT[label_str],
    )


def _validate_stroke_event(raw: Any, index: int) -> StrokeEvent:
    ctx = f"stroke_events[{index}]"
    if not isinstance(raw, Mapping):
        raise TypeError(f"{ctx} must be a Mapping, got {type(raw).__name__}")
    _check_exact_keys(raw, _STROKE_EVENT_KEYS, ctx)
    slot = _require_strict_int(raw["slot"], f"{ctx}.slot", 0, MAX_EXPECTED_SLOTS - 1)
    expected_str = _require_str_choice(raw["expected"], f"{ctx}.expected", STR_TO_STROKE_LABEL)
    detected_str = _require_str_choice(raw["detected"], f"{ctx}.detected", STR_TO_STROKE_LABEL)
    dir_conf = _require_bounded_float(raw["dir_conf"], f"{ctx}.dir_conf", 0.0, 1.0)
    onset_err_ms = _require_bounded_float(
        raw["onset_err_ms"], f"{ctx}.onset_err_ms", -30_000.0, 30_000.0
    )
    rms_rel_db = _require_bounded_float(raw["rms_rel_db"], f"{ctx}.rms_rel_db", -120.0, 60.0)
    accent_ok = _require_bool(raw["accent_ok"], f"{ctx}.accent_ok")
    art_str = _require_str_choice(
        raw["articulation"], f"{ctx}.articulation", STR_TO_STROKE_ARTICULATION
    )
    missing = _require_unique_string_indices(raw["strings_missing"], f"{ctx}.strings_missing")
    extra_open = _require_unique_string_indices(
        raw["extra_open_strings"], f"{ctx}.extra_open_strings"
    )
    raw_abstain = raw["slot_abstain_reason"]
    if raw_abstain is None:
        slot_abstain = SlotAbstainReason.NONE
    else:
        abstain_str = _require_str_choice(
            raw_abstain, f"{ctx}.slot_abstain_reason", STR_TO_SLOT_ABSTAIN_REASON
        )
        slot_abstain = STR_TO_SLOT_ABSTAIN_REASON[abstain_str]
    return StrokeEvent(
        slot=slot,
        expected=STR_TO_STROKE_LABEL[expected_str],
        detected=STR_TO_STROKE_LABEL[detected_str],
        dir_conf=dir_conf,
        onset_err_ms=onset_err_ms,
        rms_rel_db=rms_rel_db,
        accent_ok=accent_ok,
        articulation=STR_TO_STROKE_ARTICULATION[art_str],
        strings_missing=missing,
        extra_open_strings=extra_open,
        slot_abstain_reason=slot_abstain,
    )


def _validate_wrist_vision_summary(raw: Any) -> WristVisionSummary | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError(f"wrist_vision_summary must be a Mapping or None, got {type(raw).__name__}")
    _check_exact_keys(raw, _VISION_SUMMARY_KEYS, "wrist_vision_summary")
    burst_id = _require_id_field(raw["burst_id"], "wrist_vision_summary.burst_id")
    vision_active = _require_bool(raw["vision_active"], "wrist_vision_summary.vision_active")
    vision_mode = _require_str_choice(
        raw["vision_mode"], "wrist_vision_summary.vision_mode", VISION_MODES
    )
    raw_indices = raw["bar_indices"]
    if isinstance(raw_indices, (str, bytes, bytearray)) or not isinstance(raw_indices, Sequence):
        raise TypeError(
            "wrist_vision_summary.bar_indices must be a sequence of ints, "
            f"got {type(raw_indices).__name__}"
        )
    bar_indices = tuple(
        _require_strict_int(item, f"wrist_vision_summary.bar_indices[{i}]", 0, _UINT32_MAX)
        for i, item in enumerate(raw_indices)
    )
    fps_actual = _require_bounded_float(
        raw["fps_actual"], "wrist_vision_summary.fps_actual", 0.0, 240.0
    )
    pose_fps_actual = _require_bounded_float(
        raw["pose_fps_actual"], "wrist_vision_summary.pose_fps_actual", 0.0, 240.0
    )
    raw_vs = raw["visual_strokes"]
    if isinstance(raw_vs, (str, bytes, bytearray)) or not isinstance(raw_vs, Sequence):
        raise TypeError(
            f"wrist_vision_summary.visual_strokes must be a sequence, got {type(raw_vs).__name__}"
        )
    visual_strokes: list[VisualStroke] = []
    for i, item in enumerate(raw_vs):
        vctx = f"wrist_vision_summary.visual_strokes[{i}]"
        if not isinstance(item, Mapping):
            raise TypeError(f"{vctx} must be a Mapping, got {type(item).__name__}")
        _check_exact_keys(item, _VISUAL_STROKE_KEYS, vctx)
        visual_strokes.append(
            VisualStroke(
                bar_index=_require_strict_int(
                    item["bar_index"], f"{vctx}.bar_index", 0, _UINT32_MAX
                ),
                slot=_require_strict_int(item["slot"], f"{vctx}.slot", 0, MAX_EXPECTED_SLOTS - 1),
                detected=_require_str_choice(
                    item["detected"], f"{vctx}.detected", VISUAL_STROKE_LABELS
                ),
                dir_conf=_require_bounded_float(item["dir_conf"], f"{vctx}.dir_conf", 0.0, 1.0),
            )
        )
    raw_pend = raw["pendulum_continuity_score"]
    raw_flex = raw["wrist_flex_vs_translation_ratio"]
    if vision_mode == "luma_flow_only":
        if raw_pend is not None or raw_flex is not None:
            raise ValueError(
                "pendulum_continuity_score and wrist_flex_vs_translation_ratio "
                "must be null when vision_mode == 'luma_flow_only'"
            )
        pendulum = None
        flex_ratio = None
    else:
        pendulum = (
            None
            if raw_pend is None
            else _require_bounded_float(
                raw_pend, "wrist_vision_summary.pendulum_continuity_score", 0.0, 1.0
            )
        )
        flex_ratio = (
            None
            if raw_flex is None
            else _require_bounded_float(
                raw_flex, "wrist_vision_summary.wrist_flex_vs_translation_ratio", 0.0, 1.0
            )
        )
    vision_conf = _require_bounded_float(
        raw["vision_confidence"], "wrist_vision_summary.vision_confidence", 0.0, 1.0
    )
    raw_v_abstain = raw["vision_abstain_reason"]
    if raw_v_abstain is None:
        v_abstain: str | None = None
    else:
        if not vision_active:
            raise ValueError("vision_abstain_reason must be null when vision_active is false")
        v_abstain = _require_str_choice(
            raw_v_abstain, "wrist_vision_summary.vision_abstain_reason", VISION_ABSTAIN_REASONS
        )
    return WristVisionSummary(
        burst_id=burst_id,
        vision_active=vision_active,
        vision_mode=vision_mode,
        bar_indices=bar_indices,
        fps_actual=fps_actual,
        pose_fps_actual=pose_fps_actual,
        visual_strokes=tuple(visual_strokes),
        pendulum_continuity_score=pendulum,
        wrist_flex_vs_translation_ratio=flex_ratio,
        vision_confidence=vision_conf,
        vision_abstain_reason=v_abstain,
    )


def validate_telemetry_dict(data: Mapping[str, Any]) -> None:
    """Validate a raw DiagnosticTelemetryFrame v1.1 mapping, raising TypeError/ValueError."""
    _ = from_dict(data)


def from_dict(mapping: Mapping[str, Any]) -> DiagnosticTelemetryFrame:
    """Parse and strictly validate a DiagnosticTelemetryFrame v1.1 mapping."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"telemetry frame must be a Mapping, got {type(mapping).__name__}")
    _check_exact_keys(mapping, _TOP_LEVEL_KEYS, "telemetry frame")

    schema_version = mapping["schema_version"]
    if not isinstance(schema_version, str):
        raise TypeError(f"schema_version must be a str, got {type(schema_version).__name__}")
    if schema_version != TELEMETRY_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {TELEMETRY_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    profile_id = _require_id_field(mapping["instrument_profile_id"], "instrument_profile_id")
    exercise_id = _require_id_field(mapping["exercise_id"], "exercise_id")
    bar_index = _require_strict_int(mapping["bar_index"], "bar_index", 0, _UINT32_MAX)
    meter = _require_meter(mapping["meter"])
    target_bpm = _require_bounded_float(
        mapping["target_bpm"], "target_bpm", MIN_TARGET_BPM, MAX_TARGET_BPM
    )
    swing_ratio = _require_bounded_float(
        mapping["swing_ratio"], "swing_ratio", SWING_RATIO_MIN, SWING_RATIO_MAX
    )
    capo_fret = _require_strict_int(mapping["capo_fret"], "capo_fret", 0, 127)
    loopback_offset_ms = _require_bounded_float(
        mapping["loopback_offset_ms"], "loopback_offset_ms", 0.0, MAX_LOOPBACK_OFFSET_MS
    )
    loopback_str = _require_str_choice(
        mapping["loopback_source"], "loopback_source", STR_TO_LOOPBACK_SOURCE
    )
    snr_db = _require_bounded_float(mapping["snr_db"], "snr_db", -120.0, 120.0)
    clipping_flag = _require_bool(mapping["clipping_flag"], "clipping_flag")
    rt60_proxy_ms = _require_bounded_float(mapping["rt60_proxy_ms"], "rt60_proxy_ms", 0.0, 15_000.0)
    tuning_cents = _require_bounded_float(
        mapping["tuning_offset_cents_max"],
        "tuning_offset_cents_max",
        0.0,
        MAX_TUNING_OFFSET_CENTS,
    )
    confidence = _require_bounded_float(mapping["confidence"], "confidence", 0.0, 1.0)
    raw_abstain = mapping["abstain_reason"]
    if raw_abstain is None:
        abstain_reason = AbstainReason.NONE
    else:
        abstain_str = _require_str_choice(raw_abstain, "abstain_reason", STR_TO_ABSTAIN_REASON)
        abstain_reason = STR_TO_ABSTAIN_REASON[abstain_str]

    timing_drift = _validate_timing_drift(mapping["timing_drift"])
    raw_switch = mapping["chord_switch_delay_ms"]
    switch_delay = (
        None
        if raw_switch is None
        else _require_bounded_float(raw_switch, "chord_switch_delay_ms", 0.0, 30_000.0)
    )

    raw_events = mapping["stroke_events"]
    if isinstance(raw_events, (str, bytes, bytearray)) or not isinstance(raw_events, Sequence):
        raise TypeError(f"stroke_events must be a sequence, got {type(raw_events).__name__}")
    if len(raw_events) > MAX_STROKE_EVENTS:
        raise ValueError(
            f"stroke_events length {len(raw_events)} exceeds "
            f"MAX_STROKE_EVENTS ({MAX_STROKE_EVENTS})"
        )
    events = tuple(_validate_stroke_event(ev, i) for i, ev in enumerate(raw_events))
    vision = _validate_wrist_vision_summary(mapping["wrist_vision_summary"])

    return DiagnosticTelemetryFrame(
        schema_version=schema_version,
        instrument_profile_id=profile_id,
        exercise_id=exercise_id,
        bar_index=bar_index,
        meter=meter,
        target_bpm=target_bpm,
        swing_ratio=swing_ratio,
        capo_fret=capo_fret,
        loopback_offset_ms=loopback_offset_ms,
        loopback_source=STR_TO_LOOPBACK_SOURCE[loopback_str],
        snr_db=snr_db,
        clipping_flag=clipping_flag,
        rt60_proxy_ms=rt60_proxy_ms,
        tuning_offset_cents_max=tuning_cents,
        confidence=confidence,
        abstain_reason=abstain_reason,
        timing_drift=timing_drift,
        chord_switch_delay_ms=switch_delay,
        stroke_events=events,
        wrist_vision_summary=vision,
    )


def _parse_telemetry_json(payload: str) -> dict[str, Any]:
    if not isinstance(payload, str):
        raise TypeError(f"payload must be a str, got {type(payload).__name__}")
    try:
        parsed = json.loads(
            payload,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid telemetry JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"telemetry JSON root must be an object, got {type(parsed).__name__}")
    return parsed


def validate_telemetry_json(payload: str) -> dict[str, Any]:
    """Parse and validate a strict DiagnosticTelemetryFrame v1.1 JSON string."""
    parsed = _parse_telemetry_json(payload)
    validate_telemetry_dict(parsed)
    return parsed


def from_json(payload: str) -> DiagnosticTelemetryFrame:
    """Deserialize and strictly validate a DiagnosticTelemetryFrame v1.1 JSON string."""
    return from_dict(_parse_telemetry_json(payload))
