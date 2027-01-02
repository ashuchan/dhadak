"""Unit tests for Tab-JSON IR v1 schema, codecs, provenance, and IP allowlist gate."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from dhadak.tab_json_events import (
    MAX_RASGUEADO_SPAN_MS,
    MAX_VOICINGS_PER_PROFILE,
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
    ALLOWED_LICENSES,
    LICENSE_TO_SOURCE_TYPE,
    MAX_FREE_TEXT_LEN,
    compute_contour_hash,
    require_clean_str,
    require_tab_id,
    scan_forbidden_assets,
    validate_license,
    validate_provenance,
)
from dhadak.tab_json_schema import (
    MAX_PREREQUISITES,
    MAX_PROFILE_MAPPINGS,
    MAX_SIMPLIFICATION_TIERS,
    MAX_TAB_EVENTS,
    MAX_TAB_JSON_BYTES,
    TAB_IR_VERSION,
    TabEvent,
    TabLesson,
    TabProvenance,
    tab_lesson_from_dict,
    tab_lesson_from_json,
    validate_tab_lesson_dict,
    validate_tab_lesson_json,
)

STEEL = "guitar_steel_standard"
NYLON = "guitar_classical_nylon"


def _make_events(profiles: list[str] | None = None) -> list[dict[str, Any]]:
    pids = profiles or [STEEL, NYLON]
    return [
        {
            "beat_slot": "1.0",
            "chord_symbol": "E",
            "pitch_class_set": [4, 8, 11],
            "valid_voicings": {pid: [[0, 2, 2, 1, 0, 0]] for pid in pids},
            "gesture": {"type": "strum", "direction": "down"},
            "composite": None,
            "accent": "strong",
        },
        {
            "beat_slot": "1.0",
            "chord_symbol": "Em",
            "pitch_class_set": [4, 7, 11],
            "valid_voicings": {pid: [[0, 2, 2, 0, 0, 0]] for pid in pids},
            "gesture": {"type": "pluck", "string_index": 0},
            "composite": None,
            "accent": "normal",
        },
        {
            "beat_slot": "2.0",
            "chord_symbol": "CHUCK",
            "pitch_class_set": [],
            "valid_voicings": {pid: [[-1, -1, -1, -1, -1, -1]] for pid in pids},
            "gesture": {"type": "chuck", "direction": "down"},
            "composite": None,
            "accent": "light",
        },
        {
            "beat_slot": "2.5",
            "chord_symbol": "PM",
            "pitch_class_set": [],
            "valid_voicings": {pid: [[-1, -1, -1, -1, -1, -1]] for pid in pids},
            "gesture": {"type": "palm_mute", "direction": "up"},
            "composite": None,
            "accent": "ghost",
        },
        {
            "beat_slot": "3.0",
            "chord_symbol": "E",
            "pitch_class_set": [4, 8, 11],
            "valid_voicings": {pid: [[0, 2, 2, 1, 0, 0]] for pid in pids},
            "gesture": {
                "type": "rasgueado",
                "fingers": ["a", "m", "i", "i"],
                "direction": "down",
                "span_ms_range": [25.0, 65.0],
            },
            "composite": {"simultaneous": "golpe", "tap_zone": "lower_pickguard"},
            "accent": "strong",
        },
        {
            "beat_slot": "4.0",
            "chord_symbol": "GOLPE",
            "pitch_class_set": [],
            "valid_voicings": {pid: [[-1, -1, -1, -1, -1, -1]] for pid in pids},
            "gesture": {"type": "golpe", "tap_zone": "upper_body"},
            "composite": None,
            "accent": "strong",
        },
    ]


def _make_lesson_dict(
    *,
    license_id: str = "ORIGINAL_PROCEDURAL",
    attribution: str = "Original procedural exercise.",
    arrangement_verified: bool = True,
    events: list[dict[str, Any]] | None = None,
    profiles: list[str] | None = None,
    meter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pids = profiles or [STEEL, NYLON]
    ev_list = events if events is not None else _make_events(pids)
    return {
        "ir_version": TAB_IR_VERSION,
        "lesson_id": "test_lesson_001",
        "title": "Test Multi-Gesture Lesson",
        "genre": "spanish_flamenco",
        "target_age_band": "9-12",
        "provenance_id": "proc_gen_test_v1",
        "provenance": {
            "source_type": LICENSE_TO_SOURCE_TYPE[license_id],
            "author_or_generator": "dhadak_unit_test",
            "origin_ref": "procedural://dhadak/test_lesson_001",
            "created_or_published_date": "2027-01-02",
            "attribution": attribution,
            "arrangement_verified": arrangement_verified,
            "contour_anti_memorization_hash": compute_contour_hash(ev_list),
        },
        "license": license_id,
        "prerequisites": [],
        "instrument_profile_ids": pids,
        "meter": meter
        if meter is not None
        else {"num": 4, "den": 4, "accent_beats": [1, 3], "swing_ratio": 0.5},
        "target_bpm": 90.0,
        "simplification_tiers": ["core_pulse", "simple_strum", "full_pattern"],
        "events": ev_list,
    }


@pytest.mark.unit
def test_round_trip_all_gestures_accents_and_meters() -> None:
    raw = _make_lesson_dict()
    lesson = tab_lesson_from_dict(raw)
    assert lesson.to_dict() == raw
    assert tab_lesson_from_json(lesson.to_json()) == lesson
    assert validate_tab_lesson_json(lesson.to_json()) == raw
    validate_tab_lesson_dict(raw)

    # Order-independent valid_voicings equality & hashing
    raw_reversed = copy.deepcopy(raw)
    for ev in raw_reversed["events"]:
        ev["valid_voicings"] = {
            NYLON: ev["valid_voicings"][NYLON],
            STEEL: ev["valid_voicings"][STEEL],
        }
    lesson_rev = tab_lesson_from_dict(raw_reversed)
    assert lesson_rev == lesson
    assert hash(lesson_rev) == hash(lesson)
    assert lesson.events[0].voicings_for(STEEL) == ((0, 2, 2, 1, 0, 0),)
    with pytest.raises(KeyError):
        lesson.events[0].voicings_for("unknown_profile")

    # 6/8 and 12/8 flamenco compas meters
    m68 = _make_lesson_dict(meter={"num": 6, "den": 8, "accent_beats": [1, 4], "swing_ratio": 0.5})
    assert tab_lesson_from_dict(m68).meter.num == 6
    m128 = _make_lesson_dict(
        meter={"num": 12, "den": 8, "accent_beats": [3, 6, 8, 10, 12], "swing_ratio": 0.67}
    )
    assert tab_lesson_from_dict(m128).meter.accent_beats == (3, 6, 8, 10, 12)


@pytest.mark.unit
def test_compute_contour_hash_determinism_and_sensitivity() -> None:
    ev_a = [
        {"beat_slot": "1.0", "pitch_class_set": [4, 7, 11], "gesture": {"type": "strum"}},
        {"beat_slot": "2.0", "pitch_class_set": [0, 4, 9], "gesture": {"type": "pluck"}},
    ]
    ev_perm = [
        {"beat_slot": "1.0", "pitch_class_set": [11, 4, 7], "gesture": {"type": "strum"}},
        {"beat_slot": "2.0", "pitch_class_set": [9, 4, 0], "gesture": {"type": "pluck"}},
    ]
    h_base = compute_contour_hash(ev_a)
    assert h_base == "sha256:d32aaf526d9ed01542be58566fa0fa280f62fd297d62c4e3507468302bf7ca21"
    assert compute_contour_hash(ev_perm) == h_base

    ev_beat = copy.deepcopy(ev_a)
    ev_beat[0]["beat_slot"] = "1.5"
    assert compute_contour_hash(ev_beat) != h_base

    ev_pc = copy.deepcopy(ev_a)
    ev_pc[0]["pitch_class_set"] = [4, 8, 11]
    assert compute_contour_hash(ev_pc) != h_base

    ev_gesture = copy.deepcopy(ev_a)
    ev_gesture[0]["gesture"]["type"] = "rasgueado"
    assert compute_contour_hash(ev_gesture) != h_base


@pytest.mark.unit
def test_strict_json_and_top_level_schema_rejections() -> None:
    with pytest.raises(TypeError):
        tab_lesson_from_json(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tab_lesson_from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MAX_TAB_JSON_BYTES"):
        tab_lesson_from_json(" " * (MAX_TAB_JSON_BYTES + 1))
    # Multi-byte UTF-8: fewer chars than MAX_TAB_JSON_BYTES, but UTF-8 byte length exceeds limit.
    utf8_over = "é" * (MAX_TAB_JSON_BYTES // 2 + 1)
    assert len(utf8_over) < MAX_TAB_JSON_BYTES
    with pytest.raises(ValueError, match="MAX_TAB_JSON_BYTES"):
        tab_lesson_from_json(utf8_over)
    with pytest.raises(ValueError, match="invalid Tab-JSON"):
        tab_lesson_from_json("{bad json")
    with pytest.raises(ValueError, match="root must be an object"):
        tab_lesson_from_json("[1, 2, 3]")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        tab_lesson_from_json('{"ir_version":"1.0.0","ir_version":"1.0.0"}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        tab_lesson_from_json('{"meter":{"num":4,"num":4}}')
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="non-finite JSON constant"):
            tab_lesson_from_json(f'{{"target_bpm": {token}}}')

    base = _make_lesson_dict()
    missing = copy.deepcopy(base)
    del missing["title"]
    with pytest.raises(ValueError, match="missing="):
        tab_lesson_from_dict(missing)

    extra = copy.deepcopy(base)
    extra["unexpected"] = 1
    with pytest.raises(ValueError, match="extra="):
        tab_lesson_from_dict(extra)

    bad_ver = copy.deepcopy(base)
    bad_ver["ir_version"] = "2.0.0"
    with pytest.raises(ValueError, match="ir_version"):
        tab_lesson_from_dict(bad_ver)

    bad_self = copy.deepcopy(base)
    bad_self["prerequisites"] = ["test_lesson_001"]
    with pytest.raises(ValueError, match="must not list itself"):
        tab_lesson_from_dict(bad_self)

    dup_prereq = copy.deepcopy(base)
    dup_prereq["prerequisites"] = ["other_a", "other_a"]
    with pytest.raises(ValueError, match="duplicate identifier"):
        tab_lesson_from_dict(dup_prereq)

    too_many_prereqs = copy.deepcopy(base)
    too_many_prereqs["prerequisites"] = [f"p_{i}" for i in range(MAX_PREREQUISITES + 1)]
    with pytest.raises(ValueError, match="prerequisites length"):
        tab_lesson_from_dict(too_many_prereqs)

    too_many_profiles = copy.deepcopy(base)
    too_many_profiles["instrument_profile_ids"] = [
        f"prof_{i}" for i in range(MAX_PROFILE_MAPPINGS + 1)
    ]
    with pytest.raises(ValueError, match="instrument_profile_ids length"):
        tab_lesson_from_dict(too_many_profiles)

    empty_events = copy.deepcopy(base)
    empty_events["events"] = []
    with pytest.raises(ValueError, match="events length"):
        tab_lesson_from_dict(empty_events)

    too_many_events = copy.deepcopy(base)
    too_many_events["events"] = [base["events"][0]] * (MAX_TAB_EVENTS + 1)
    with pytest.raises(ValueError, match="events length"):
        tab_lesson_from_dict(too_many_events)

    for bad_tiers in (["only_one"], ["a"] * (MAX_SIMPLIFICATION_TIERS + 1), ["a", "a"]):
        t = copy.deepcopy(base)
        t["simplification_tiers"] = bad_tiers
        with pytest.raises(ValueError, match="simplification_tiers"):
            tab_lesson_from_dict(t)

    for bad_bpm in (19.9, 300.1, float("nan"), float("inf")):
        b = copy.deepcopy(base)
        b["target_bpm"] = bad_bpm
        with pytest.raises(ValueError, match="target_bpm"):
            tab_lesson_from_dict(b)
    for bool_bpm in (True, False):
        b = copy.deepcopy(base)
        b["target_bpm"] = bool_bpm
        with pytest.raises(TypeError, match="target_bpm"):
            tab_lesson_from_dict(b)
    for edge_bpm in (20.0, 300.0):
        b = copy.deepcopy(base)
        b["target_bpm"] = edge_bpm
        assert tab_lesson_from_dict(b).target_bpm == edge_bpm

    # Exact MAX_TAB_EVENTS boundary passes; non-decreasing equal beats allowed.
    max_ev = copy.deepcopy(base)
    max_ev["events"] = [copy.deepcopy(base["events"][0]) for _ in range(MAX_TAB_EVENTS)]
    assert len(tab_lesson_from_dict(max_ev).events) == MAX_TAB_EVENTS

    # Exact 63-char lesson_id boundary passes.
    max_id = "l" * 63
    edge_id = copy.deepcopy(base)
    edge_id["lesson_id"] = max_id
    assert tab_lesson_from_dict(edge_id).lesson_id == max_id

    # Missing/extra keys inside events are rejected.
    ev_missing = copy.deepcopy(base)
    del ev_missing["events"][0]["accent"]
    with pytest.raises(ValueError, match="missing="):
        tab_lesson_from_dict(ev_missing)
    ev_extra = copy.deepcopy(base)
    ev_extra["events"][0]["extra_field"] = 1
    with pytest.raises(ValueError, match="extra="):
        tab_lesson_from_dict(ev_extra)

    # Export re-validates fail-closed if immutability is bypassed.
    mutated = tab_lesson_from_dict(base)
    object.__setattr__(mutated, "target_bpm", float("nan"))
    with pytest.raises(ValueError, match="target_bpm"):
        mutated.to_dict()
    with pytest.raises(ValueError, match="target_bpm"):
        mutated.to_json()

    dec_order = copy.deepcopy(base)
    dec_order["events"][0]["beat_slot"] = "3.0"
    dec_order["events"][1]["beat_slot"] = "2.0"
    with pytest.raises(ValueError, match="non-decreasing"):
        tab_lesson_from_dict(dec_order)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_id",
    [".", "..", "foo.", "bad id", "a" * 64, "has\nnewline", "has\x00nul", ""],
)
def test_require_tab_id_rejections(bad_id: str) -> None:
    with pytest.raises(ValueError):
        require_tab_id(bad_id, "lesson_id")


@pytest.mark.unit
def test_require_clean_str_and_scan_forbidden_assets_edges() -> None:
    with pytest.raises(TypeError):
        scan_forbidden_assets(42, "field")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        require_clean_str(42, "field")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_len"):
        require_clean_str("a" * (MAX_FREE_TEXT_LEN + 1), "field")
    assert len(require_clean_str("a" * MAX_FREE_TEXT_LEN, "field")) == MAX_FREE_TEXT_LEN
    with pytest.raises(ValueError, match="control characters"):
        require_clean_str("hello\nworld", "field")
    with pytest.raises(ValueError, match="control characters"):
        require_clean_str("hello\x7fworld", "field")
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        require_clean_str(" trimmed ", "field")
    with pytest.raises(ValueError, match="non-empty"):
        require_clean_str("", "field")
    assert require_clean_str("", "field", allow_empty=True) == ""


@pytest.mark.unit
def test_meter_beat_slot_gesture_composite_voicing_edge_cases() -> None:
    with pytest.raises(TypeError):
        parse_meter("4/4")
    for bad_meter in (
        {"num": 0, "den": 4, "accent_beats": [1], "swing_ratio": 0.5},
        {"num": 4, "den": 3, "accent_beats": [1], "swing_ratio": 0.5},
        {"num": 4, "den": 4, "accent_beats": [], "swing_ratio": 0.5},
        {"num": 4, "den": 4, "accent_beats": [1, 1], "swing_ratio": 0.5},
        {"num": 4, "den": 4, "accent_beats": [5], "swing_ratio": 0.5},
        {"num": 4, "den": 4, "accent_beats": [1], "swing_ratio": 0.49},
        {"num": 4, "den": 4, "accent_beats": [1], "swing_ratio": 0.68},
    ):
        with pytest.raises(ValueError):
            parse_meter(bad_meter)

    for valid_den in (1, 2, 4, 8, 16, 32):
        assert (
            parse_meter({"num": 1, "den": valid_den, "accent_beats": [1], "swing_ratio": 0.50}).den
            == valid_den
        )
    assert parse_meter({"num": 32, "den": 8, "accent_beats": [32], "swing_ratio": 0.67}).num == 32
    for bool_meter in (
        {"num": True, "den": 4, "accent_beats": [1], "swing_ratio": 0.5},
        {"num": 4, "den": True, "accent_beats": [1], "swing_ratio": 0.5},
        {"num": 4, "den": 4, "accent_beats": [True], "swing_ratio": 0.5},
        {"num": 4, "den": 4, "accent_beats": [1], "swing_ratio": False},
    ):
        with pytest.raises(TypeError):
            parse_meter(bool_meter)

    with pytest.raises(TypeError):
        parse_beat_slot(1.0, 4, "beat_slot")
    assert parse_beat_slot("1.0", 4, "beat_slot") == "1.0"
    assert parse_beat_slot("1.000000", 4, "beat_slot") == "1.000000"
    assert parse_beat_slot("4.999999", 4, "beat_slot") == "4.999999"
    assert parse_beat_slot("32.999999", 32, "beat_slot") == "32.999999"
    for bad_slot in (
        "1",
        "0.5",
        "01.0",
        "1.",
        ".5",
        "1.0e0",
        "1.0000000",
        "100.0",
        "5.0",
        "1." + "0" * 50000,
    ):
        with pytest.raises(ValueError):
            parse_beat_slot(bad_slot, 4, "beat_slot")
    with pytest.raises(ValueError):
        parse_beat_slot("33.0", 32, "beat_slot")

    for non_perc in ("strum", "pluck", "rasgueado"):
        with pytest.raises(ValueError, match="non-empty"):
            parse_pitch_class_set([], non_perc, "pcs")
    for perc in ("chuck", "palm_mute", "golpe"):
        assert parse_pitch_class_set([], perc, "pcs") == ()
        assert parse_pitch_class_set([4, 7], perc, "pcs") == (4, 7)
    with pytest.raises(ValueError, match="duplicate"):
        parse_pitch_class_set([4, 4], "strum", "pcs")
    with pytest.raises(ValueError):
        parse_pitch_class_set([-1], "strum", "pcs")
    with pytest.raises(ValueError):
        parse_pitch_class_set([12], "strum", "pcs")
    with pytest.raises(TypeError):
        parse_pitch_class_set("47", "strum", "pcs")
    with pytest.raises(TypeError):
        parse_pitch_class_set([True], "strum", "pcs")

    with pytest.raises(TypeError):
        parse_gesture("strum")
    with pytest.raises(ValueError, match="missing="):
        parse_gesture({})
    with pytest.raises(ValueError, match="extra="):
        parse_gesture({"type": "strum", "direction": "down", "tap_zone": "body"})
    assert parse_gesture({"type": "pluck", "string_index": 11}).string_index == 11
    with pytest.raises(ValueError):
        parse_gesture({"type": "pluck", "string_index": -1})
    with pytest.raises(ValueError):
        parse_gesture({"type": "pluck", "string_index": 12})
    with pytest.raises(TypeError):
        parse_gesture({"type": "pluck", "string_index": True})
    edge_rasg = parse_gesture(
        {
            "type": "rasgueado",
            "fingers": ["p", "i", "m", "a", "c", "i"],
            "direction": "up",
            "span_ms_range": [40, 40],
        }
    )
    assert edge_rasg.span_ms_range == (40.0, 40.0)
    assert parse_gesture(
        {
            "type": "rasgueado",
            "fingers": ["a", "i"],
            "direction": "down",
            "span_ms_range": [10.0, MAX_RASGUEADO_SPAN_MS],
        }
    ).span_ms_range == (10.0, MAX_RASGUEADO_SPAN_MS)
    with pytest.raises(ValueError, match="length"):
        parse_gesture(
            {"type": "rasgueado", "fingers": ["i"], "direction": "down", "span_ms_range": [20, 40]}
        )
    with pytest.raises(ValueError, match="length"):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["p", "i", "m", "a", "c", "i", "a"],
                "direction": "down",
                "span_ms_range": [20, 40],
            }
        )
    with pytest.raises(ValueError, match="fingers\\[0\\]"):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["x", "i"],
                "direction": "down",
                "span_ms_range": [20, 40],
            }
        )
    with pytest.raises(TypeError):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["a", "i"],
                "direction": "down",
                "span_ms_range": [True, 40],
            }
        )
    with pytest.raises(ValueError, match="finite"):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["a", "i"],
                "direction": "down",
                "span_ms_range": [10.0, float("nan")],
            }
        )
    with pytest.raises(ValueError, match="length 2"):
        parse_gesture(
            {"type": "rasgueado", "fingers": ["a", "i"], "direction": "down", "span_ms_range": [20]}
        )
    with pytest.raises(ValueError, match="span_ms_range"):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["a", "i"],
                "direction": "down",
                "span_ms_range": [0.0, 40.0],
            }
        )
    with pytest.raises(ValueError, match="span_ms_range"):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["a", "i"],
                "direction": "down",
                "span_ms_range": [60.0, 40.0],
            }
        )
    with pytest.raises(ValueError, match="span_ms_range"):
        parse_gesture(
            {
                "type": "rasgueado",
                "fingers": ["a", "i"],
                "direction": "down",
                "span_ms_range": [10.0, MAX_RASGUEADO_SPAN_MS + 1.0],
            }
        )

    assert parse_composite(None, "strum") is None
    with pytest.raises(ValueError, match="golpe"):
        parse_composite({"simultaneous": "golpe", "tap_zone": "body"}, "golpe")
    with pytest.raises(TypeError):
        parse_composite("bad", "strum")
    with pytest.raises(ValueError):
        parse_composite({"simultaneous": "chuck", "tap_zone": "body"}, "strum")

    with pytest.raises(TypeError):
        parse_valid_voicings([], frozenset({STEEL}), "vv")
    with pytest.raises(ValueError, match="missing="):
        parse_valid_voicings({}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError, match="extra="):
        parse_valid_voicings({STEEL: [[0]], NYLON: [[0]]}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError, match="count"):
        parse_valid_voicings({STEEL: []}, frozenset({STEEL}), "vv")
    assert (
        len(
            parse_valid_voicings(
                {STEEL: [[i] for i in range(MAX_VOICINGS_PER_PROFILE)]}, frozenset({STEEL}), "vv"
            )[0][1]
        )
        == MAX_VOICINGS_PER_PROFILE
    )
    with pytest.raises(ValueError, match="forbidden asset"):
        parse_valid_voicings({"idmt_smt_guitar": [[0]]}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError, match="count"):
        parse_valid_voicings(
            {STEEL: [[i] for i in range(MAX_VOICINGS_PER_PROFILE + 1)]}, frozenset({STEEL}), "vv"
        )
    with pytest.raises(ValueError, match="length"):
        parse_valid_voicings({STEEL: [[]]}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError, match="string count"):
        parse_valid_voicings({STEEL: [[0, 1], [0, 1, 2]]}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError, match="duplicate voicing"):
        parse_valid_voicings({STEEL: [[0, 1], [0, 1]]}, frozenset({STEEL}), "vv")
    with pytest.raises(TypeError):
        parse_valid_voicings({STEEL: [[True, 0]]}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError):
        parse_valid_voicings({STEEL: [[-2, 0]]}, frozenset({STEEL}), "vv")
    with pytest.raises(ValueError):
        parse_valid_voicings({STEEL: [[128, 0]]}, frozenset({STEEL}), "vv")


@pytest.mark.unit
def test_direct_dataclass_post_init_invariants() -> None:
    with pytest.raises(ValueError, match="only 'type' and 'direction'"):
        TabGesture(type="strum", direction="down", tap_zone="x")
    with pytest.raises(ValueError, match="only 'type' and 'string_index'"):
        TabGesture(type="pluck", string_index=0, direction="down")
    with pytest.raises(ValueError, match="does not accept"):
        TabGesture(
            type="rasgueado",
            fingers=("a", "i"),
            direction="down",
            span_ms_range=(20.0, 40.0),
            tap_zone="x",
        )
    with pytest.raises(ValueError, match="only 'type' and 'tap_zone'"):
        TabGesture(type="golpe", tap_zone="body", direction="down")

    g = TabGesture(type="strum", direction="down")
    c = TabComposite(simultaneous="golpe", tap_zone="body")
    with pytest.raises(TypeError):
        TabEvent("1.0", "E", (4,), ((STEEL, ((0,),)),), "bad", None, "strong")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TabEvent("1.0", "E", (4,), ((STEEL, ((0,),)),), g, "bad", "strong")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="golpe"):
        TabEvent(
            "1.0",
            "G",
            (),
            ((STEEL, ((-1,),)),),
            TabGesture(type="golpe", tap_zone="b"),
            c,
            "strong",
        )
    with pytest.raises(ValueError, match="non-empty"):
        TabEvent("1.0", "E", (4,), (), g, None, "strong")
    with pytest.raises(ValueError, match="length 2"):
        TabEvent("1.0", "E", (4,), ((STEEL,),), g, None, "strong")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate profile_id"):
        TabEvent("1.0", "E", (4,), ((STEEL, ((0,),)), (STEEL, ((1,),))), g, None, "strong")

    valid_ev = TabEvent(
        "1.0", "E", (4, 8, 11), ((STEEL, ((0, 2, 2, 1, 0, 0),)),), g, None, "strong"
    )
    valid_prov = TabProvenance(
        "procedural_generator",
        "gen",
        "ref",
        "2027-01-02",
        "attr",
        True,
        compute_contour_hash([valid_ev.to_dict()]),
    )
    valid_meter = TabMeter(4, 4, (1, 3), 0.5)
    with pytest.raises(TypeError):
        TabLesson(
            TAB_IR_VERSION,
            "id_1",
            "Title",
            "pop_strumming",
            "6-8",
            "prov_1",
            "bad",  # type: ignore[arg-type]
            "ORIGINAL_PROCEDURAL",
            (),
            (STEEL,),
            valid_meter,
            80.0,
            ("a", "b"),
            (valid_ev,),
        )
    with pytest.raises(TypeError):
        TabLesson(
            TAB_IR_VERSION,
            "id_1",
            "Title",
            "pop_strumming",
            "6-8",
            "prov_1",
            valid_prov,
            "ORIGINAL_PROCEDURAL",
            (),
            (STEEL,),
            "bad",  # type: ignore[arg-type]
            80.0,
            ("a", "b"),
            (valid_ev,),
        )
    with pytest.raises(TypeError):
        TabLesson(
            TAB_IR_VERSION,
            "id_1",
            "Title",
            "pop_strumming",
            "6-8",
            "prov_1",
            valid_prov,
            "ORIGINAL_PROCEDURAL",
            (),
            (STEEL,),
            valid_meter,
            80.0,
            ("a", "b"),
            ("bad",),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="valid_voicings profile keys"):
        TabLesson(
            TAB_IR_VERSION,
            "id_1",
            "Title",
            "pop_strumming",
            "6-8",
            "prov_1",
            valid_prov,
            "ORIGINAL_PROCEDURAL",
            (),
            (STEEL, NYLON),
            valid_meter,
            80.0,
            ("a", "b"),
            (valid_ev,),
        )
    with pytest.raises(ValueError, match="events length"):
        TabLesson(
            TAB_IR_VERSION,
            "id_1",
            "Title",
            "pop_strumming",
            "6-8",
            "prov_1",
            valid_prov,
            "ORIGINAL_PROCEDURAL",
            (),
            (STEEL,),
            valid_meter,
            80.0,
            ("a", "b"),
            (),
        )
    with pytest.raises(TypeError):
        tab_lesson_from_dict(_make_lesson_dict() | {"events": ["bad"]})


@pytest.mark.unit
def test_ip_license_provenance_bijection_and_forbidden_assets() -> None:
    for lic in sorted(ALLOWED_LICENSES):
        assert validate_license(lic) == lic
        raw = _make_lesson_dict(
            license_id=lic,
            attribution="Credit required." if lic == "CC-BY-4.0" else "",
            arrangement_verified=(lic == "PUBLIC_DOMAIN"),
        )
        assert tab_lesson_from_dict(raw).license == lic

    with pytest.raises(TypeError):
        validate_license(None)
    for bad_lic, expected_tokens in (
        ("CC-BY-NC-ND-4.0", r"\['NC', 'ND'\]"),
        ("CC-BY-NC-4.0", r"\['NC'\]"),
        ("CC-BY-SA-4.0", r"\['SA'\]"),
        ("CC-BY-ND-4.0", r"\['ND'\]"),
        ("CC-BY-NC-SA-4.0", r"\['NC', 'SA'\]"),
        ("cc by nc 4.0", r"\['NC'\]"),
        ("\uff23\uff23-\uff22\uff39-\uff2e\uff23-4.0", r"\['NC'\]"),
        ("GPL-SHAREALIKE", r"\['SHAREALIKE'\]"),
        ("CC-BY-NONCOMMERCIAL", r"\['NONCOMMERCIAL'\]"),
        ("CC-BY-NODERIVS", r"\['NODERIVS'\]"),
        ("CC-BY-NODERIVATIVES", r"\['NODERIVATIVES'\]"),
        ("MIT", r"license must be one of"),
        ("PROPRIETARY", r"license must be one of"),
    ):
        with pytest.raises(ValueError, match=expected_tokens):
            validate_license(bad_lic)

    with pytest.raises(TypeError):
        validate_provenance("bad", "ORIGINAL_PROCEDURAL")
    bad_arr_bool = _make_lesson_dict()["provenance"]
    bad_arr_bool["arrangement_verified"] = 1
    with pytest.raises(TypeError, match="arrangement_verified"):
        validate_provenance(bad_arr_bool, "ORIGINAL_PROCEDURAL")
    bad_src = _make_lesson_dict()["provenance"]
    bad_src["source_type"] = "unknown_source"
    with pytest.raises(ValueError, match="source_type"):
        validate_provenance(bad_src, "ORIGINAL_PROCEDURAL")

    mismatch = _make_lesson_dict()["provenance"]
    mismatch["source_type"] = "procedural_generator"
    with pytest.raises(ValueError, match="does not match license"):
        validate_provenance(mismatch, "PUBLIC_DOMAIN")

    pd_unverified = _make_lesson_dict(license_id="PUBLIC_DOMAIN", arrangement_verified=False)
    with pytest.raises(ValueError, match="arrangement_verified"):
        tab_lesson_from_dict(pd_unverified)

    cc_no_attr = _make_lesson_dict(license_id="CC-BY-4.0", attribution="")
    with pytest.raises(ValueError, match="non-empty"):
        tab_lesson_from_dict(cc_no_attr)

    for bad_date in ("20270101", "2027-02-30", "january 2027"):
        d = _make_lesson_dict()["provenance"]
        d["created_or_published_date"] = bad_date
        with pytest.raises(ValueError, match="created_or_published_date"):
            validate_provenance(d, "ORIGINAL_PROCEDURAL")

    for bad_hash in ("sha256:abcd", "sha256:" + "0" * 64 + "\n", "md5:" + "0" * 32):
        h = _make_lesson_dict()["provenance"]
        h["contour_anti_memorization_hash"] = bad_hash
        with pytest.raises(ValueError, match="contour_anti_memorization_hash"):
            validate_provenance(h, "ORIGINAL_PROCEDURAL")

    # Full-field forbidden-asset sweep (NFKC + zero-width space + separator variants)
    bad_assets = (
        "idmt_smt_guitar",
        "IDMT SMT Guitar",
        "\uff29\uff24\uff2d\uff34\uff0d\uff33\uff2d\uff34\uff0d\uff27\uff55\uff49\uff54\uff41\uff52",
        "idmt\u200bsmtguitar",
        "qwen2_5_3b",
        "QWEN 2.5 3B",
        "\uff31\uff57\uff45\uff4e\uff12\uff0e\uff15\uff0d\uff13\uff22",
    )
    for token in bad_assets:
        with pytest.raises(ValueError, match="forbidden asset"):
            scan_forbidden_assets(token, "field")

    # Verify full-document wiring catches forbidden assets in nested fields too.
    for path in (
        ("lesson_id",),
        ("provenance_id",),
        ("title",),
        ("license",),
        ("prerequisites", 0),
        ("instrument_profile_ids", 0),
        ("simplification_tiers", 0),
        ("provenance", "author_or_generator"),
        ("provenance", "origin_ref"),
        ("provenance", "attribution"),
        ("events", 0, "chord_symbol"),
        ("events", 5, "gesture", "tap_zone"),
        ("events", 4, "composite", "tap_zone"),
    ):
        poisoned = _make_lesson_dict()
        value = (
            "idmt_smt_guitar"
            if path[0] in ("lesson_id", "provenance_id", "prerequisites", "instrument_profile_ids")
            else "IDMT SMT Guitar"
        )
        target: Any = poisoned
        if path == ("prerequisites", 0):
            target["prerequisites"] = [value]
        elif path == ("instrument_profile_ids", 0):
            target["instrument_profile_ids"] = [value, NYLON]
            for ev in target["events"]:
                ev["valid_voicings"][value] = ev["valid_voicings"].pop(STEEL)
        else:
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
        with pytest.raises(ValueError, match="forbidden asset"):
            tab_lesson_from_dict(poisoned)

    # Also verify Qwen2.5-3B is caught in provenance and event metadata fields.
    qwen_poisoned = _make_lesson_dict()
    qwen_poisoned["provenance"]["origin_ref"] = "hf://Qwen/Qwen2.5-3B"
    with pytest.raises(ValueError, match="Qwen2.5-3B"):
        tab_lesson_from_dict(qwen_poisoned)
