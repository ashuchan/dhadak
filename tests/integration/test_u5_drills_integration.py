"""Integration tests loading all 15 starter drills against real libtutorcore profiles."""

from __future__ import annotations

from collections import deque
from decimal import Decimal
from pathlib import Path

import pytest

import dhadak
from dhadak.drill_catalog import STARTER_DRILL_COUNT, load_starter_drill, load_starter_drills
from dhadak.instrument_profile import get_seed_profile, with_overrides
from dhadak.playability_validator import (
    event_to_chord_voicing,
    validate_drill_catalog,
    validate_voicing_playability,
)
from dhadak.strum_scorer import OPEN_GUITAR_CHORD_VOICINGS, ChordVoicing
from dhadak.tab_json_events import TabGesture
from dhadak.tab_json_license import compute_contour_hash
from dhadak.tab_json_schema import TabEvent, tab_lesson_from_json, validate_tab_lesson_json
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_all_15_starter_drills_validate_against_real_profiles_and_dag(tmp_path: Path) -> None:
    with assert_no_raw_media_written(REPO_ROOT), assert_no_raw_media_written(tmp_path):
        drills = load_starter_drills()
        assert len(drills) == STARTER_DRILL_COUNT == 15

        # Validate every raw JSON file on disk (no duplicate keys, NaN/Infinity, stem match).
        drills_dir = REPO_ROOT / "src" / "dhadak" / "data" / "drills"
        raw_files = sorted(drills_dir.glob("*.json"))
        assert len(raw_files) == 15
        for raw_file in raw_files:
            parsed = validate_tab_lesson_json(raw_file.read_text(encoding="utf-8"))
            assert parsed["lesson_id"] == raw_file.stem

        steel = get_seed_profile("guitar_steel_standard")
        nylon = get_seed_profile("guitar_classical_nylon")
        profiles = {steel.profile_id: steel, nylon.profile_id: nylon}

        topo_order = validate_drill_catalog(drills, profiles)
        assert len(topo_order) == 15
        pos = {lid: i for i, lid in enumerate(topo_order)}
        by_id = {d.lesson_id: d for d in drills}

        # Every drill round-trips cleanly and satisfies provenance, tier, and ordering invariants.
        for drill in drills:
            assert load_starter_drill(drill.lesson_id) == drill
            assert tab_lesson_from_json(drill.to_json()) == drill
            assert len(drill.simplification_tiers) >= 2
            assert drill.license == "ORIGINAL_PROCEDURAL"
            assert drill.provenance.source_type == "procedural_generator"
            expected_hash = compute_contour_hash([ev.to_dict() for ev in drill.events])
            assert drill.provenance.contour_anti_memorization_hash == expected_hash
            beats = [Decimal(ev.beat_slot) for ev in drill.events]
            assert beats == sorted(beats)
            assert all(Decimal(1) <= b < Decimal(drill.meter.num + 1) for b in beats)
            for prereq in drill.prerequisites:
                assert pos[prereq] < pos[drill.lesson_id]

        with pytest.raises(KeyError):
            load_starter_drill("GUITAR_OPEN_EM_G_INTRO")

        # Confirm single connected DAG rooted at guitar_open_em_g_intro.
        root_id = "guitar_open_em_g_intro"
        assert by_id[root_id].prerequisites == ()
        dependents: dict[str, list[str]] = {lid: [] for lid in by_id}
        for drill in drills:
            for prereq in drill.prerequisites:
                dependents[prereq].append(drill.lesson_id)
        visited: set[str] = {root_id}
        queue: deque[str] = deque([root_id])
        while queue:
            cur = queue.popleft()
            for nxt in dependents[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        assert visited == set(by_id)

        # Confirm coverage of all 5 Issue #5 categories and key techniques.
        chord_symbols = {ev.chord_symbol for d in drills for ev in d.events}
        gesture_types = {ev.gesture.type for d in drills for ev in d.events}
        accents = {ev.accent for d in drills for ev in d.events}
        assert {"Em", "G", "C", "D", "Am", "E"}.issubset(chord_symbols)
        assert {"strum", "pluck", "chuck", "palm_mute", "rasgueado", "golpe"} == gesture_types
        assert {"strong", "normal", "light", "ghost"} == accents
        assert any(ev.composite is not None for d in drills for ev in d.events)

        compas = by_id["guitar_spanish_compas_12_intro"]
        assert (compas.meter.num, compas.meter.den) == (12, 8)
        assert compas.meter.accent_beats == (3, 6, 8, 10, 12)

        # Verify all 5 Issue #5 categories have dedicated drills and full profile/provenance info.
        open_ids = {d.lesson_id for d in drills if d.lesson_id.startswith("guitar_open_")}
        pluck_ids = {d.lesson_id for d in drills if d.lesson_id.startswith("guitar_pluck_check_")}
        switch_ids = {d.lesson_id for d in drills if d.lesson_id.startswith("guitar_switch_")}
        pop_ids = {d.lesson_id for d in drills if d.lesson_id.startswith("guitar_pop_44_")}
        spanish_ids = {d.lesson_id for d in drills if d.lesson_id.startswith("guitar_spanish_")}
        assert (
            len(open_ids),
            len(pluck_ids),
            len(switch_ids),
            len(pop_ids),
            len(spanish_ids),
        ) == (3, 3, 3, 3, 3)
        assert {ev.gesture.string_index for ev in by_id["guitar_pluck_check_em_all6"].events} == {
            0,
            1,
            2,
            3,
            4,
            5,
        }
        for lid in spanish_ids:
            assert "guitar_classical_nylon" in by_id[lid].instrument_profile_ids
        for lid in pop_ids:
            assert "guitar_steel_standard" in by_id[lid].instrument_profile_ids


@pytest.mark.integration
def test_u4_open_chord_interop_and_capo_boundary(tmp_path: Path) -> None:
    with assert_no_raw_media_written(REPO_ROOT), assert_no_raw_media_written(tmp_path):
        drills = load_starter_drills()
        matched_chords: set[str] = set()
        for drill in drills:
            if "guitar_steel_standard" not in drill.instrument_profile_ids:
                continue
            for ev in drill.events:
                if ev.chord_symbol in OPEN_GUITAR_CHORD_VOICINGS:
                    converted = event_to_chord_voicing(ev, "guitar_steel_standard")
                    assert converted == OPEN_GUITAR_CHORD_VOICINGS[ev.chord_symbol]
                    matched_chords.add(ev.chord_symbol)
        assert matched_chords == {"Em", "G", "C", "D", "Am", "E"}

        steel = get_seed_profile("guitar_steel_standard")
        nylon = get_seed_profile("guitar_classical_nylon")
        capo2 = with_overrides(steel, capo_fret=2)
        with pytest.raises(ValueError, match="behind nut/capo"):
            validate_drill_catalog(
                [load_starter_drill("guitar_open_em_g_intro")],
                {capo2.profile_id: capo2, nylon.profile_id: nylon},
            )

        fsharp_m_ev = TabEvent(
            "1.0",
            "F#m",
            (6, 9, 1),
            ((capo2.profile_id, ((2, 4, 4, 2, 2, 2),)),),
            TabGesture(type="strum", direction="down"),
            None,
            "strong",
        )
        validate_voicing_playability(
            (2, 4, 4, 2, 2, 2), capo2, "adult", fsharp_m_ev.pitch_class_set
        )
        u4_chord = event_to_chord_voicing(fsharp_m_ev, capo2.profile_id, capo_fret=capo2.capo_fret)
        assert u4_chord == ChordVoicing((1 << 6) | (1 << 9) | (1 << 1), ((0, 2, 2, 0, 0, 0),))
        sounding = {
            (capo2.midi_tuning[s] + capo2.capo_fret + f) % 12
            for s, f in enumerate(u4_chord.valid_voicings[0])
            if f >= 0
        }
        assert sounding == {6, 9, 1}

        # Verify cross-instrument re-entrant 4-string ukulele interop (ADR-0001 Appendix B).
        uke = get_seed_profile("uke_concert_high_g_reentrant")
        for voicing in ((4, 4, 4, 7), (1, 4, 0, 2)):
            validate_voicing_playability(voicing, uke, "9-12", (4, 8, 11))
            with pytest.raises(ValueError, match="exclusive_delta=3, inclusive_slots=4"):
                validate_voicing_playability(voicing, uke, "6-8", (4, 8, 11))


@pytest.mark.integration
def test_package_reexports_u5_public_api() -> None:
    expected_u5_exports = (
        "AGE_BANDS",
        "AGE_BAND_SPAN_LIMITS",
        "ALLOWED_LICENSES",
        "GENRES",
        "GESTURE_TYPES",
        "LICENSE_TO_SOURCE_TYPE",
        "MAX_FRETTING_FINGERS",
        "STARTER_DRILL_COUNT",
        "TAB_IR_VERSION",
        "TabComposite",
        "TabEvent",
        "TabGesture",
        "TabLesson",
        "TabMeter",
        "TabProvenance",
        "compute_contour_hash",
        "compute_fret_span",
        "count_fretting_fingers",
        "event_to_chord_voicing",
        "load_starter_drill",
        "load_starter_drills",
        "tab_lesson_from_dict",
        "tab_lesson_from_json",
        "validate_drill_catalog",
        "validate_lesson_playability",
        "validate_license",
        "validate_prerequisite_dag",
        "validate_provenance",
        "validate_tab_lesson_dict",
        "validate_tab_lesson_json",
        "validate_voicing_playability",
    )
    for name in expected_u5_exports:
        assert hasattr(dhadak, name), f"missing dhadak.{name}"
        assert name in dhadak.__all__, f"missing {name} in dhadak.__all__"
