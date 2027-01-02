"""Canonical Tab-JSON IR v1 frozen dataclasses, strict parser, serializer, and validator.

Pure Python 3.11+ stdlib only (no external runtime dependencies).
Matches ADR-0001 Appendix B and curriculum metadata requirements fail-closed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from dhadak.instrument_profile import _require_sequence
from dhadak.tab_json_events import (
    _MAX_METER_NUM,
    ACCENT_LEVELS,
    TabComposite,
    TabGesture,
    TabMeter,
    parse_beat_slot,
    parse_composite,
    parse_gesture,
    parse_meter,
    parse_pitch_class_set,
    parse_valid_voicings,
)
from dhadak.tab_json_license import (
    require_clean_str,
    require_tab_id,
    validate_license,
    validate_provenance,
)
from dhadak.telemetry_schema import (
    MAX_TARGET_BPM,
    MIN_TARGET_BPM,
    _check_exact_keys,
    _reject_constant,
    _reject_duplicate_keys,
    _require_bounded_float,
    _require_str_choice,
)

TAB_IR_VERSION = "1.0.0"

GENRES = frozenset(
    {
        "pop_strumming",
        "spanish_flamenco",
        "classical",
        "blues",
        "fingerstyle",
        "island_ukulele",
    }
)

AGE_BANDS = frozenset({"6-8", "9-12", "13-17", "adult"})

MAX_TAB_JSON_BYTES = 262_144
MAX_TAB_EVENTS = 256
MAX_PREREQUISITES = 64
MAX_PROFILE_MAPPINGS = 16
MAX_SIMPLIFICATION_TIERS = 8

_TOP_LEVEL_KEYS = frozenset(
    {
        "ir_version",
        "lesson_id",
        "title",
        "genre",
        "target_age_band",
        "provenance_id",
        "provenance",
        "license",
        "prerequisites",
        "instrument_profile_ids",
        "meter",
        "target_bpm",
        "simplification_tiers",
        "events",
    }
)

_EVENT_KEYS = frozenset(
    {
        "beat_slot",
        "chord_symbol",
        "pitch_class_set",
        "valid_voicings",
        "gesture",
        "composite",
        "accent",
    }
)

VoicingEntry = tuple[str, tuple[tuple[int, ...], ...]]


@dataclass(frozen=True)
class TabProvenance:
    """Validated provenance and anti-memorization metadata for a Tab-JSON lesson."""

    source_type: str
    author_or_generator: str
    origin_ref: str
    created_or_published_date: str
    attribution: str
    arrangement_verified: bool
    contour_anti_memorization_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "author_or_generator": self.author_or_generator,
            "origin_ref": self.origin_ref,
            "created_or_published_date": self.created_or_published_date,
            "attribution": self.attribution,
            "arrangement_verified": self.arrangement_verified,
            "contour_anti_memorization_hash": self.contour_anti_memorization_hash,
        }


def _normalize_voicing_entries(raw: Any, ctx: str) -> tuple[VoicingEntry, ...]:
    seq = _require_sequence(raw, ctx, "a sequence of (profile_id, voicings) pairs")
    if not seq:
        raise ValueError(f"{ctx} must be non-empty")
    as_map: dict[str, Any] = {}
    for i, entry in enumerate(seq):
        pair = _require_sequence(entry, f"{ctx}[{i}]", "a 2-element (profile_id, voicings) pair")
        if len(pair) != 2:
            raise ValueError(f"{ctx}[{i}] must have length 2, got {len(pair)}")
        pid = require_tab_id(pair[0], f"{ctx}[{i}][0]")
        if pid in as_map:
            raise ValueError(f"{ctx} contains duplicate profile_id {pid!r}")
        as_map[pid] = pair[1]
    return parse_valid_voicings(as_map, frozenset(as_map), ctx)


@dataclass(frozen=True)
class TabEvent:
    """One immutable, validated Tab-JSON IR v1 event entry."""

    beat_slot: str
    chord_symbol: str
    pitch_class_set: tuple[int, ...]
    valid_voicings: tuple[VoicingEntry, ...]
    gesture: TabGesture
    composite: TabComposite | None
    accent: str

    def __post_init__(self) -> None:
        if not isinstance(self.gesture, TabGesture):
            raise TypeError(
                f"event.gesture must be a TabGesture, got {type(self.gesture).__name__}"
            )
        if self.composite is not None:
            if not isinstance(self.composite, TabComposite):
                raise TypeError(
                    "event.composite must be a TabComposite or None, "
                    f"got {type(self.composite).__name__}"
                )
            if self.gesture.type == "golpe":
                raise ValueError("event.composite must be null when gesture.type is 'golpe'")
        # Standalone TabEvent has no parent meter; TabLesson tightens this to meter.num.
        beat_slot = parse_beat_slot(self.beat_slot, _MAX_METER_NUM, "event.beat_slot")
        chord_symbol = require_clean_str(self.chord_symbol, "event.chord_symbol")
        pcs = parse_pitch_class_set(
            self.pitch_class_set, self.gesture.type, "event.pitch_class_set"
        )
        voicings = _normalize_voicing_entries(self.valid_voicings, "event.valid_voicings")
        accent = _require_str_choice(self.accent, "event.accent", ACCENT_LEVELS)
        object.__setattr__(self, "beat_slot", beat_slot)
        object.__setattr__(self, "chord_symbol", chord_symbol)
        object.__setattr__(self, "pitch_class_set", pcs)
        object.__setattr__(self, "valid_voicings", voicings)
        object.__setattr__(self, "accent", accent)

    def voicings_for(self, profile_id: str) -> tuple[tuple[int, ...], ...]:
        """Return validated fret voicings for `profile_id`, raising KeyError if absent."""
        valid_id = require_tab_id(profile_id, "profile_id")
        for pid, voicings in self.valid_voicings:
            if pid == valid_id:
                return voicings
        raise KeyError(f"profile_id {valid_id!r} not present in event.valid_voicings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "beat_slot": self.beat_slot,
            "chord_symbol": self.chord_symbol,
            "pitch_class_set": list(self.pitch_class_set),
            "valid_voicings": {
                pid: [list(v) for v in voicings] for pid, voicings in self.valid_voicings
            },
            "gesture": self.gesture.to_dict(),
            "composite": None if self.composite is None else self.composite.to_dict(),
            "accent": self.accent,
        }


def _require_unique_ids(
    raw: Any,
    field_name: str,
    *,
    min_len: int,
    max_len: int,
) -> tuple[str, ...]:
    seq = _require_sequence(raw, field_name, "a sequence of identifier strings")
    if not (min_len <= len(seq) <= max_len):
        raise ValueError(f"{field_name} length must be in [{min_len}, {max_len}], got {len(seq)}")
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(seq):
        valid = require_tab_id(item, f"{field_name}[{i}]")
        if valid in seen:
            raise ValueError(f"{field_name} contains duplicate identifier {valid!r}")
        seen.add(valid)
        out.append(valid)
    return tuple(out)


def _require_simplification_tiers(raw: Any) -> tuple[str, ...]:
    seq = _require_sequence(
        raw, "simplification_tiers", "a sequence of at least 2 unique tier strings"
    )
    if not (2 <= len(seq) <= MAX_SIMPLIFICATION_TIERS):
        raise ValueError(
            f"simplification_tiers length must be in [2, {MAX_SIMPLIFICATION_TIERS}], "
            f"got {len(seq)}"
        )
    out: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(seq):
        tier = require_clean_str(item, f"simplification_tiers[{i}]")
        if tier in seen:
            raise ValueError(f"simplification_tiers contains duplicate tier {tier!r}")
        seen.add(tier)
        out.append(tier)
    return tuple(out)


def _validate_lesson_events(
    events: Sequence[TabEvent],
    meter_num: int,
    declared_profile_ids: frozenset[str],
) -> tuple[TabEvent, ...]:
    if not (1 <= len(events) <= MAX_TAB_EVENTS):
        raise ValueError(f"events length must be in [1, {MAX_TAB_EVENTS}], got {len(events)}")
    prev_beat: Decimal | None = None
    out: list[TabEvent] = []
    for i, ev in enumerate(events):
        if not isinstance(ev, TabEvent):
            raise TypeError(f"events[{i}] must be a TabEvent, got {type(ev).__name__}")
        beat_str = parse_beat_slot(ev.beat_slot, meter_num, f"events[{i}].beat_slot")
        beat = Decimal(beat_str)
        if prev_beat is not None and beat < prev_beat:
            raise ValueError(
                f"events[{i}].beat_slot ({beat_str}) must be non-decreasing (previous={prev_beat})"
            )
        prev_beat = beat
        ev_pids = {pid for pid, _ in ev.valid_voicings}
        missing = sorted(declared_profile_ids - ev_pids)
        extra = sorted(ev_pids - declared_profile_ids)
        if missing or extra:
            raise ValueError(
                f"invalid events[{i}].valid_voicings profile keys "
                f"(missing={missing}, extra={extra})"
            )
        out.append(ev)
    return tuple(out)


@dataclass(frozen=True)
class TabLesson:
    """Validated immutable Tab-JSON IR v1 lesson matching ADR-0001 Appendix B."""

    ir_version: str
    lesson_id: str
    title: str
    genre: str
    target_age_band: str
    provenance_id: str
    provenance: TabProvenance
    license: str
    prerequisites: tuple[str, ...]
    instrument_profile_ids: tuple[str, ...]
    meter: TabMeter
    target_bpm: float
    simplification_tiers: tuple[str, ...]
    events: tuple[TabEvent, ...]

    def __post_init__(self) -> None:
        ir_version = require_clean_str(self.ir_version, "ir_version")
        if ir_version != TAB_IR_VERSION:
            raise ValueError(f"ir_version must be {TAB_IR_VERSION!r}, got {ir_version!r}")
        lesson_id = require_tab_id(self.lesson_id, "lesson_id")
        title = require_clean_str(self.title, "title")
        genre = _require_str_choice(self.genre, "genre", GENRES)
        age_band = _require_str_choice(self.target_age_band, "target_age_band", AGE_BANDS)
        provenance_id = require_tab_id(self.provenance_id, "provenance_id")
        license_id = validate_license(self.license)
        if not isinstance(self.provenance, TabProvenance):
            raise TypeError(
                f"provenance must be a TabProvenance, got {type(self.provenance).__name__}"
            )
        validate_provenance(self.provenance.to_dict(), license_id)
        prereqs = _require_unique_ids(
            self.prerequisites, "prerequisites", min_len=0, max_len=MAX_PREREQUISITES
        )
        if lesson_id in prereqs:
            raise ValueError(f"lesson {lesson_id!r} must not list itself in prerequisites")
        profile_ids = _require_unique_ids(
            self.instrument_profile_ids,
            "instrument_profile_ids",
            min_len=1,
            max_len=MAX_PROFILE_MAPPINGS,
        )
        if not isinstance(self.meter, TabMeter):
            raise TypeError(f"meter must be a TabMeter, got {type(self.meter).__name__}")
        bpm = _require_bounded_float(self.target_bpm, "target_bpm", MIN_TARGET_BPM, MAX_TARGET_BPM)
        tiers = _require_simplification_tiers(self.simplification_tiers)
        raw_events = _require_sequence(self.events, "events", "a non-empty sequence of TabEvent")
        events = _validate_lesson_events(raw_events, self.meter.num, frozenset(profile_ids))

        object.__setattr__(self, "ir_version", ir_version)
        object.__setattr__(self, "lesson_id", lesson_id)
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "genre", genre)
        object.__setattr__(self, "target_age_band", age_band)
        object.__setattr__(self, "provenance_id", provenance_id)
        object.__setattr__(self, "license", license_id)
        object.__setattr__(self, "prerequisites", prereqs)
        object.__setattr__(self, "instrument_profile_ids", profile_ids)
        object.__setattr__(self, "target_bpm", bpm)
        object.__setattr__(self, "simplification_tiers", tiers)
        object.__setattr__(self, "events", events)

    def to_dict(self) -> dict[str, Any]:
        """Serialize strictly the 14 canonical Tab-JSON IR v1 keys."""
        data = {
            "ir_version": self.ir_version,
            "lesson_id": self.lesson_id,
            "title": self.title,
            "genre": self.genre,
            "target_age_band": self.target_age_band,
            "provenance_id": self.provenance_id,
            "provenance": self.provenance.to_dict(),
            "license": self.license,
            "prerequisites": list(self.prerequisites),
            "instrument_profile_ids": list(self.instrument_profile_ids),
            "meter": self.meter.to_dict(),
            "target_bpm": self.target_bpm,
            "simplification_tiers": list(self.simplification_tiers),
            "events": [ev.to_dict() for ev in self.events],
        }
        # Re-validate on export (mirroring DiagnosticTelemetryFrame.to_dict) to fail closed
        # even if a caller bypassed immutability via object.__setattr__.
        validate_tab_lesson_dict(data)
        return data

    def to_json(self) -> str:
        """Serialize to strict JSON rejecting NaN/Infinity constants."""
        return json.dumps(self.to_dict(), allow_nan=False, separators=(",", ":"))


def _parse_event(
    raw: Any,
    index: int,
    meter_num: int,
    declared_profile_ids: frozenset[str],
) -> TabEvent:
    ctx = f"events[{index}]"
    if not isinstance(raw, Mapping):
        raise TypeError(f"{ctx} must be a Mapping, got {type(raw).__name__}")
    _check_exact_keys(raw, _EVENT_KEYS, ctx)
    gesture = parse_gesture(raw["gesture"], f"{ctx}.gesture")
    composite = parse_composite(raw["composite"], gesture.type, f"{ctx}.composite")
    beat_slot = parse_beat_slot(raw["beat_slot"], meter_num, f"{ctx}.beat_slot")
    chord_symbol = require_clean_str(raw["chord_symbol"], f"{ctx}.chord_symbol")
    pcs = parse_pitch_class_set(raw["pitch_class_set"], gesture.type, f"{ctx}.pitch_class_set")
    voicings = parse_valid_voicings(
        raw["valid_voicings"], declared_profile_ids, f"{ctx}.valid_voicings"
    )
    accent = _require_str_choice(raw["accent"], f"{ctx}.accent", ACCENT_LEVELS)
    return TabEvent(
        beat_slot=beat_slot,
        chord_symbol=chord_symbol,
        pitch_class_set=pcs,
        valid_voicings=voicings,
        gesture=gesture,
        composite=composite,
        accent=accent,
    )


def tab_lesson_from_dict(mapping: Mapping[str, Any]) -> TabLesson:
    """Parse and strictly validate a Tab-JSON IR v1 lesson mapping."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"tab lesson must be a Mapping, got {type(mapping).__name__}")
    _check_exact_keys(mapping, _TOP_LEVEL_KEYS, "tab lesson")

    # validate_provenance validates license first, preserving license-before-provenance errors.
    prov_dict = validate_provenance(mapping["provenance"], mapping["license"])
    license_id = mapping["license"]
    provenance = TabProvenance(**prov_dict)
    profile_ids = _require_unique_ids(
        mapping["instrument_profile_ids"],
        "instrument_profile_ids",
        min_len=1,
        max_len=MAX_PROFILE_MAPPINGS,
    )
    meter = parse_meter(mapping["meter"])
    raw_events = _require_sequence(mapping["events"], "events", "a non-empty sequence of events")
    if not (1 <= len(raw_events) <= MAX_TAB_EVENTS):
        raise ValueError(f"events length must be in [1, {MAX_TAB_EVENTS}], got {len(raw_events)}")
    declared = frozenset(profile_ids)
    events = tuple(_parse_event(ev, i, meter.num, declared) for i, ev in enumerate(raw_events))

    return TabLesson(
        ir_version=mapping["ir_version"],
        lesson_id=mapping["lesson_id"],
        title=mapping["title"],
        genre=mapping["genre"],
        target_age_band=mapping["target_age_band"],
        provenance_id=mapping["provenance_id"],
        provenance=provenance,
        license=license_id,
        prerequisites=mapping["prerequisites"],
        instrument_profile_ids=profile_ids,
        meter=meter,
        target_bpm=mapping["target_bpm"],
        simplification_tiers=mapping["simplification_tiers"],
        events=events,
    )


def _parse_tab_json(payload: str) -> dict[str, Any]:
    if not isinstance(payload, str):
        raise TypeError(f"payload must be a str, got {type(payload).__name__}")
    byte_len = len(payload.encode("utf-8"))
    if byte_len > MAX_TAB_JSON_BYTES:
        raise ValueError(
            f"Tab-JSON payload ({byte_len} bytes) exceeds MAX_TAB_JSON_BYTES ({MAX_TAB_JSON_BYTES})"
        )
    try:
        parsed = json.loads(
            payload,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid Tab-JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Tab-JSON root must be an object, got {type(parsed).__name__}")
    return parsed


def validate_tab_lesson_dict(data: Mapping[str, Any]) -> None:
    """Validate a raw Tab-JSON IR v1 mapping, raising TypeError or ValueError."""
    _ = tab_lesson_from_dict(data)


def validate_tab_lesson_json(payload: str) -> dict[str, Any]:
    """Parse and strictly validate a Tab-JSON IR v1 JSON string."""
    parsed = _parse_tab_json(payload)
    validate_tab_lesson_dict(parsed)
    return parsed


def tab_lesson_from_json(payload: str) -> TabLesson:
    """Deserialize and strictly validate a Tab-JSON IR v1 JSON string."""
    return tab_lesson_from_dict(_parse_tab_json(payload))


__all__ = [
    "AGE_BANDS",
    "GENRES",
    "MAX_PREREQUISITES",
    "MAX_PROFILE_MAPPINGS",
    "MAX_SIMPLIFICATION_TIERS",
    "MAX_TAB_EVENTS",
    "MAX_TAB_JSON_BYTES",
    "TAB_IR_VERSION",
    "TabEvent",
    "TabLesson",
    "TabProvenance",
    "tab_lesson_from_dict",
    "tab_lesson_from_json",
    "validate_tab_lesson_dict",
    "validate_tab_lesson_json",
]
