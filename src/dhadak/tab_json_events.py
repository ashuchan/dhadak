"""Meter, beat-slot, voicing, gesture, and composite parsers for Tab-JSON IR v1.

Pure Python 3.11+ stdlib only. Reuses U2/U4 bounds and enums verbatim so IR v1
never drifts from libtutorcore or DiagnosticTelemetryFrame v1.1.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from dhadak.instrument_profile import (
    MAX_MIDI_PITCH,
    MAX_STRINGS,
    _require_sequence,
    _require_strict_int,
)
from dhadak.strum_scorer import _VALID_METER_DENS
from dhadak.tab_json_license import require_clean_str, require_tab_id
from dhadak.telemetry_schema import (
    SWING_RATIO_MAX,
    SWING_RATIO_MIN,
    AccentLevel,
    _check_exact_keys,
    _require_bounded_float,
    _require_str_choice,
)

GESTURE_TYPES = frozenset({"strum", "pluck", "chuck", "palm_mute", "rasgueado", "golpe"})
PERCUSSIVE_GESTURE_TYPES = frozenset({"chuck", "golpe", "palm_mute"})
_DIRECTION_GESTURE_TYPES = frozenset({"strum", "chuck", "palm_mute"})
STROKE_DIRECTIONS = frozenset({"down", "up"})
FLAMENCO_FINGERS = frozenset({"p", "i", "m", "a", "c"})
ACCENT_LEVELS = frozenset(level.name.lower() for level in AccentLevel)

_MAX_METER_NUM = 32
MAX_VOICINGS_PER_PROFILE = 16
MAX_RASGUEADO_SPAN_MS = 500.0
MAX_RASGUEADO_FINGERS = 6
MIN_RASGUEADO_FINGERS = 2

_METER_KEYS = frozenset({"num", "den", "accent_beats", "swing_ratio"})
_COMPOSITE_KEYS = frozenset({"simultaneous", "tap_zone"})
_DIRECTION_GESTURE_KEYS = frozenset({"type", "direction"})
_PLUCK_GESTURE_KEYS = frozenset({"type", "string_index"})
_RASGUEADO_GESTURE_KEYS = frozenset({"type", "fingers", "direction", "span_ms_range"})
_GOLPE_GESTURE_KEYS = frozenset({"type", "tap_zone"})
_BEAT_SLOT_RE = re.compile(r"[1-9][0-9]?\.[0-9]{1,6}")


@dataclass(frozen=True)
class TabMeter:
    """Time signature, accented beats, and swing ratio for a Tab-JSON lesson."""

    num: int
    den: int
    accent_beats: tuple[int, ...]
    swing_ratio: float

    def __post_init__(self) -> None:
        num = _require_strict_int(self.num, "meter.num", 1, _MAX_METER_NUM)
        den = _require_strict_int(self.den, "meter.den", 1, 32)
        if den not in _VALID_METER_DENS:
            raise ValueError(f"meter.den must be one of {sorted(_VALID_METER_DENS)}, got {den}")
        raw_accents = _require_sequence(
            self.accent_beats, "meter.accent_beats", "a non-empty sequence of ints"
        )
        if not raw_accents:
            raise ValueError("meter.accent_beats must be non-empty")
        accents: list[int] = []
        seen: set[int] = set()
        for i, beat in enumerate(raw_accents):
            val = _require_strict_int(beat, f"meter.accent_beats[{i}]", 1, num)
            if val in seen:
                raise ValueError(f"meter.accent_beats contains duplicate beat {val}")
            seen.add(val)
            accents.append(val)
        swing = _require_bounded_float(
            self.swing_ratio, "meter.swing_ratio", SWING_RATIO_MIN, SWING_RATIO_MAX
        )
        object.__setattr__(self, "num", num)
        object.__setattr__(self, "den", den)
        object.__setattr__(self, "accent_beats", tuple(accents))
        object.__setattr__(self, "swing_ratio", swing)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num": self.num,
            "den": self.den,
            "accent_beats": list(self.accent_beats),
            "swing_ratio": self.swing_ratio,
        }


def _validate_rasgueado_fields(
    fingers_raw: Any, direction_raw: Any, span_raw: Any
) -> tuple[tuple[str, ...], str, tuple[float, float]]:
    seq = _require_sequence(fingers_raw, "gesture.fingers", "a sequence of finger codes")
    if not (MIN_RASGUEADO_FINGERS <= len(seq) <= MAX_RASGUEADO_FINGERS):
        raise ValueError(
            f"gesture.fingers length must be in [{MIN_RASGUEADO_FINGERS}, "
            f"{MAX_RASGUEADO_FINGERS}], got {len(seq)}"
        )
    # Duplicate tokens (e.g. ["i", "i"]) are intentionally allowed for rapid repeated strokes.
    fingers = tuple(
        _require_str_choice(f, f"gesture.fingers[{i}]", FLAMENCO_FINGERS) for i, f in enumerate(seq)
    )
    direction = _require_str_choice(direction_raw, "gesture.direction", STROKE_DIRECTIONS)
    span_seq = _require_sequence(span_raw, "gesture.span_ms_range", "a 2-element sequence")
    if len(span_seq) != 2:
        raise ValueError(f"gesture.span_ms_range must have length 2, got {len(span_seq)}")
    lo = _require_bounded_float(span_seq[0], "gesture.span_ms_range[0]", 0.0, MAX_RASGUEADO_SPAN_MS)
    hi = _require_bounded_float(span_seq[1], "gesture.span_ms_range[1]", 0.0, MAX_RASGUEADO_SPAN_MS)
    if lo <= 0.0 or lo > hi:
        raise ValueError(
            f"gesture.span_ms_range must satisfy 0 < min <= max <= {MAX_RASGUEADO_SPAN_MS}, "
            f"got ({lo}, {hi})"
        )
    return fingers, direction, (lo, hi)


@dataclass(frozen=True)
class TabGesture:
    """Validated technique primitive for a Tab-JSON event."""

    type: str
    direction: str | None = None
    fingers: tuple[str, ...] | None = None
    span_ms_range: tuple[float, float] | None = None
    string_index: int | None = None
    tap_zone: str | None = None

    def __post_init__(self) -> None:
        gtype = _require_str_choice(self.type, "gesture.type", GESTURE_TYPES)
        if gtype in _DIRECTION_GESTURE_TYPES:
            if any(
                val is not None
                for val in (self.fingers, self.span_ms_range, self.string_index, self.tap_zone)
            ):
                raise ValueError(f"gesture type {gtype!r} accepts only 'type' and 'direction'")
            direction = _require_str_choice(self.direction, "gesture.direction", STROKE_DIRECTIONS)
            object.__setattr__(self, "direction", direction)
        elif gtype == "pluck":
            if any(
                val is not None
                for val in (self.direction, self.fingers, self.span_ms_range, self.tap_zone)
            ):
                raise ValueError("gesture type 'pluck' accepts only 'type' and 'string_index'")
            idx = _require_strict_int(self.string_index, "gesture.string_index", 0, MAX_STRINGS - 1)
            object.__setattr__(self, "string_index", idx)
        elif gtype == "rasgueado":
            if self.string_index is not None or self.tap_zone is not None:
                raise ValueError(
                    "gesture type 'rasgueado' does not accept 'string_index' or 'tap_zone'"
                )
            fingers, direction, span = _validate_rasgueado_fields(
                self.fingers, self.direction, self.span_ms_range
            )
            object.__setattr__(self, "fingers", fingers)
            object.__setattr__(self, "direction", direction)
            object.__setattr__(self, "span_ms_range", span)
        else:
            if any(
                val is not None
                for val in (self.direction, self.fingers, self.span_ms_range, self.string_index)
            ):
                raise ValueError("gesture type 'golpe' accepts only 'type' and 'tap_zone'")
            zone = require_clean_str(self.tap_zone, "gesture.tap_zone")
            object.__setattr__(self, "tap_zone", zone)
        object.__setattr__(self, "type", gtype)

    def to_dict(self) -> dict[str, Any]:
        if self.type in _DIRECTION_GESTURE_TYPES:
            return {"type": self.type, "direction": self.direction}
        if self.type == "pluck":
            return {"type": self.type, "string_index": self.string_index}
        if self.type == "rasgueado":
            return {
                "type": self.type,
                "fingers": list(self.fingers or ()),
                "direction": self.direction,
                "span_ms_range": list(self.span_ms_range or ()),
            }
        return {"type": self.type, "tap_zone": self.tap_zone}


@dataclass(frozen=True)
class TabComposite:
    """Simultaneous percussive golpe overlay paired with a non-golpe event."""

    simultaneous: str
    tap_zone: str

    def __post_init__(self) -> None:
        sim = _require_str_choice(self.simultaneous, "composite.simultaneous", frozenset({"golpe"}))
        zone = require_clean_str(self.tap_zone, "composite.tap_zone")
        object.__setattr__(self, "simultaneous", sim)
        object.__setattr__(self, "tap_zone", zone)

    def to_dict(self) -> dict[str, str]:
        return {"simultaneous": self.simultaneous, "tap_zone": self.tap_zone}


def parse_meter(raw: Any) -> TabMeter:
    if not isinstance(raw, Mapping):
        raise TypeError(f"meter must be a Mapping, got {type(raw).__name__}")
    _check_exact_keys(raw, _METER_KEYS, "meter")
    return TabMeter(
        num=raw["num"],
        den=raw["den"],
        accent_beats=raw["accent_beats"],
        swing_ratio=raw["swing_ratio"],
    )


def parse_gesture(raw: Any, ctx: str = "gesture") -> TabGesture:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{ctx} must be a Mapping, got {type(raw).__name__}")
    if "type" not in raw:
        raise ValueError(f"invalid {ctx} keys (missing=['type'])")
    gtype = _require_str_choice(raw["type"], f"{ctx}.type", GESTURE_TYPES)
    if gtype in _DIRECTION_GESTURE_TYPES:
        _check_exact_keys(raw, _DIRECTION_GESTURE_KEYS, f"{ctx}({gtype})")
        return TabGesture(type=gtype, direction=raw["direction"])
    if gtype == "pluck":
        _check_exact_keys(raw, _PLUCK_GESTURE_KEYS, f"{ctx}(pluck)")
        return TabGesture(type=gtype, string_index=raw["string_index"])
    if gtype == "rasgueado":
        _check_exact_keys(raw, _RASGUEADO_GESTURE_KEYS, f"{ctx}(rasgueado)")
        return TabGesture(
            type=gtype,
            fingers=raw["fingers"],
            direction=raw["direction"],
            span_ms_range=raw["span_ms_range"],
        )
    _check_exact_keys(raw, _GOLPE_GESTURE_KEYS, f"{ctx}(golpe)")
    return TabGesture(type=gtype, tap_zone=raw["tap_zone"])


def parse_composite(raw: Any, gesture_type: str, ctx: str = "composite") -> TabComposite | None:
    if raw is None:
        return None
    if gesture_type == "golpe":
        raise ValueError(f"{ctx} must be null when gesture.type is 'golpe'")
    if not isinstance(raw, Mapping):
        raise TypeError(f"{ctx} must be a Mapping or None, got {type(raw).__name__}")
    _check_exact_keys(raw, _COMPOSITE_KEYS, ctx)
    return TabComposite(simultaneous=raw["simultaneous"], tap_zone=raw["tap_zone"])


def parse_beat_slot(value: Any, meter_num: int, ctx: str) -> str:
    """Validate a strict bounded decimal beat_slot string in [1.0, meter_num + 1.0)."""
    if not isinstance(value, str):
        raise TypeError(f"{ctx} must be a str, got {type(value).__name__}")
    # Regex caps length before Decimal parsing to prevent CPU DoS on overlong numeric strings.
    if _BEAT_SLOT_RE.fullmatch(value) is None:
        raise ValueError(f"{ctx} must match strict decimal format (e.g. '1.0'), got {value!r}")
    beat = Decimal(value)
    upper = Decimal(meter_num + 1)
    if not (Decimal(1) <= beat < upper):
        raise ValueError(f"{ctx} must be in [1.0, {meter_num + 1}.0), got {value!r}")
    return value


def parse_pitch_class_set(value: Any, gesture_type: str, ctx: str) -> tuple[int, ...]:
    """Validate unique pitch classes in 0..11; empty allowed only for percussive gestures."""
    seq = _require_sequence(value, ctx, "a sequence of pitch-class ints")
    if not seq and gesture_type not in PERCUSSIVE_GESTURE_TYPES:
        raise ValueError(f"{ctx} must be non-empty for non-percussive gesture {gesture_type!r}")
    out: list[int] = []
    seen: set[int] = set()
    for i, item in enumerate(seq):
        pc = _require_strict_int(item, f"{ctx}[{i}]", 0, 11)
        if pc in seen:
            raise ValueError(f"{ctx} contains duplicate pitch class {pc}")
        seen.add(pc)
        out.append(pc)
    return tuple(out)


def _parse_profile_voicings(
    profile_id: str,
    raw_list: Any,
    ctx: str,
) -> tuple[tuple[int, ...], ...]:
    seq = _require_sequence(raw_list, f"{ctx}[{profile_id}]", "a non-empty sequence of voicings")
    if not (1 <= len(seq) <= MAX_VOICINGS_PER_PROFILE):
        raise ValueError(
            f"{ctx}[{profile_id}] count must be in [1, {MAX_VOICINGS_PER_PROFILE}], got {len(seq)}"
        )
    voicings: list[tuple[int, ...]] = []
    seen_voicings: set[tuple[int, ...]] = set()
    expected_len: int | None = None
    for v_idx, raw_voicing in enumerate(seq):
        v_ctx = f"{ctx}[{profile_id}][{v_idx}]"
        fret_seq = _require_sequence(raw_voicing, v_ctx, "a sequence of integer frets")
        if not (1 <= len(fret_seq) <= MAX_STRINGS):
            raise ValueError(f"{v_ctx} length must be in [1, {MAX_STRINGS}], got {len(fret_seq)}")
        voicing = tuple(
            _require_strict_int(fret, f"{v_ctx}[{s_idx}]", -1, MAX_MIDI_PITCH)
            for s_idx, fret in enumerate(fret_seq)
        )
        if expected_len is None:
            expected_len = len(voicing)
        elif len(voicing) != expected_len:
            raise ValueError(
                f"{v_ctx} string count ({len(voicing)}) does not match earlier voicing "
                f"string count ({expected_len})"
            )
        if voicing in seen_voicings:
            raise ValueError(f"{ctx}[{profile_id}] contains duplicate voicing {voicing}")
        seen_voicings.add(voicing)
        voicings.append(voicing)
    return tuple(voicings)


def parse_valid_voicings(
    value: Any,
    declared_profile_ids: frozenset[str],
    ctx: str,
) -> tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]:
    """Validate profile-keyed fret voicing sets and return canonically sorted immutable tuples."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{ctx} must be a Mapping, got {type(value).__name__}")
    # Validate keys first so malformed or forbidden-asset extra keys report their specific error.
    validated_keys = {require_tab_id(k, f"{ctx} key") for k in value}
    missing = sorted(declared_profile_ids - validated_keys)
    extra = sorted(validated_keys - declared_profile_ids)
    if missing or extra:
        raise ValueError(f"invalid {ctx} profile keys (missing={missing}, extra={extra})")
    return tuple(
        (profile_id, _parse_profile_voicings(profile_id, value[profile_id], ctx))
        for profile_id in sorted(declared_profile_ids)
    )
