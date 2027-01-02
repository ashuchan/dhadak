"""Unit tests for biomechanical playability, capo adapter, DAG validator, and loader."""

from __future__ import annotations

from pathlib import Path

import pytest

import dhadak.drill_catalog as drill_catalog
from dhadak.drill_catalog import load_starter_drill, load_starter_drills
from dhadak.instrument_profile import MAX_STRINGS, InstrumentProfile
from dhadak.playability_validator import (
    compute_fret_span,
    count_fretting_fingers,
    event_to_chord_voicing,
    validate_drill_catalog,
    validate_lesson_playability,
    validate_prerequisite_dag,
    validate_voicing_playability,
)
from dhadak.strum_scorer import ChordVoicing
from dhadak.tab_json_events import TabGesture, TabMeter
from dhadak.tab_json_license import compute_contour_hash
from dhadak.tab_json_schema import TAB_IR_VERSION, TabEvent, TabLesson, TabProvenance
from dhadak.telemetry_schema import MAX_VOICINGS


def _guitar_profile(
    profile_id: str = "guitar_steel_standard",
    *,
    tuning: tuple[int, ...] = (40, 45, 50, 55, 59, 64),
    fret_range: tuple[int, int] = (0, 20),
    capo_fret: int = 0,
) -> InstrumentProfile:
    return InstrumentProfile(
        schema_version="1.0.0",
        profile_id=profile_id,
        family="guitar",
        string_count=len(tuning),
        midi_tuning=tuning,
        is_reentrant=False,
        reentrant_string_indices=(),
        scale_length_mm=648.0,
        fret_range=fret_range,
        capo_fret=capo_fret,
        handedness="right",
        string_material="steel",
        input_path="builtin_mic",
        decay_tau_ms=tuple(1400.0 for _ in tuning),
        harmonic_rolloff_db_oct=-12.0,
        attack_transient_band_hz=(2500.0, 11000.0),
    )


def _make_lesson(
    lesson_id: str,
    *,
    prereqs: tuple[str, ...] = (),
    age_band: str = "9-12",
    profiles: tuple[str, ...] = ("guitar_steel_standard",),
    events: tuple[TabEvent, ...] | None = None,
) -> TabLesson:
    ev_tuple = events or (
        TabEvent(
            beat_slot="1.0",
            chord_symbol="Em",
            pitch_class_set=(4, 7, 11),
            valid_voicings=tuple((pid, ((0, 2, 2, 0, 0, 0),)) for pid in profiles),
            gesture=TabGesture(type="strum", direction="down"),
            composite=None,
            accent="strong",
        ),
    )
    prov = TabProvenance(
        source_type="procedural_generator",
        author_or_generator="unit_test",
        origin_ref=f"procedural://test/{lesson_id}",
        created_or_published_date="2027-01-02",
        attribution="",
        arrangement_verified=True,
        contour_anti_memorization_hash=compute_contour_hash([e.to_dict() for e in ev_tuple]),
    )
    return TabLesson(
        ir_version=TAB_IR_VERSION,
        lesson_id=lesson_id,
        title=f"Lesson {lesson_id}",
        genre="pop_strumming",
        target_age_band=age_band,
        provenance_id="prov_unit",
        provenance=prov,
        license="ORIGINAL_PROCEDURAL",
        prerequisites=prereqs,
        instrument_profile_ids=profiles,
        meter=TabMeter(4, 4, (1, 3), 0.5),
        target_bpm=80.0,
        simplification_tiers=("core_pulse", "full_pattern"),
        events=ev_tuple,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("voicing", "nut_fret", "expected"),
    [
        ((0, 0, 0, 0, 0, 0), 0, 0),
        ((-1, -1, -1, -1, -1, -1), 0, 0),
        ((0, 2, 2, 0, 0, 0), 0, 1),  # Em mini-barre
        ((-1, -1, 0, 2, 3, 2), 0, 2),  # D half-barre
        ((-1, 0, 2, 2, 2, 0), 0, 1),  # A mini-barre
        ((3, 2, 0, 0, 0, 3), 0, 3),  # G 3-finger
        ((3, 2, 0, 0, 3, 3), 0, 4),  # G 4-finger
        ((-1, 3, 2, 0, 1, 0), 0, 3),  # C
        ((-1, 0, 2, 2, 1, 0), 0, 3),  # Am
        ((0, 2, 2, 1, 0, 0), 0, 3),  # E
        ((1, 3, 3, 2, 1, 1), 0, 4),  # F full barre
        ((-1, 2, 4, 4, 3, 2), 0, 4),  # Bm barre
        ((1, 3, 3, 1, 1, 1), 0, 3),  # Fm barre
        ((1, 1, 3, 3, 3, 0), 0, 4),  # partial barre
        ((2, 2, 2, 2, 2, 2), 0, 1),  # flat barre
        ((1, 0, 1, 0, 1, 1), 0, 4),  # 4 non-contiguous at lowest fret -> 4 separate fingers
        ((1, 1, 0, 3, 3, 3), 0, 4),  # contiguous mini-barre [0, 1] + 3 higher = 4
        ((1, 1, 2, 3, 4, 5), 0, 5),  # valid mini-barre + 4 higher = 5 (>4)
        ((1, 3, 0, 2, 1, 1), 0, 5),  # broken by open string
        ((2, 2, 0, 2, 2, 2), 0, 5),  # broken by open string
        ((1, 0, 1, 1, 1, 1), 0, 5),  # broken by open string
        ((1, -1, 3, 2, 1, 1), 0, 5),  # broken by muted string
        ((1, 2, 3, 4, 5, -1), 0, 5),  # 5 distinct frets
        ((1, 3, 4, 3, 2, 1), 0, 5),  # 5-finger stretch
        ((2, 4, 4, 3, 2, 2), 2, 3),  # capo 2 E-shape
        ((2, 4, 4, 2, 2, 2), 2, 1),  # capo 2 Em-shape mini-barre
        ((3, 2, 3, 3, 3, 3), 2, 5),  # capo 2 broken barre at fret 3
    ],
)
def test_count_fretting_fingers_barre_matrix(
    voicing: tuple[int, ...], nut_fret: int, expected: int
) -> None:
    assert count_fretting_fingers(voicing, nut_fret=nut_fret) == expected


@pytest.mark.unit
def test_standalone_voicing_guards_on_finger_and_span_helpers() -> None:
    for fn in (count_fretting_fingers, compute_fret_span):
        with pytest.raises(ValueError, match="length"):
            fn(())
        with pytest.raises(ValueError, match="length"):
            fn((0,) * (MAX_STRINGS + 1))
        with pytest.raises(TypeError):
            fn("022000")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fn(b"022000")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fn((True, 0, 0, 0, 0, 0))
        with pytest.raises(TypeError):
            fn((0, 0, 0, 0, 0, 0), nut_fret=False)
        with pytest.raises(ValueError):
            fn((0, 0, 0, 0, 0, 0), nut_fret=-1)
        with pytest.raises(ValueError):
            fn((-2, 0, 0, 0, 0, 0))
        with pytest.raises(ValueError):
            fn((128, 0, 0, 0, 0, 0))
        with pytest.raises(ValueError, match="behind nut/capo"):
            fn((1, 2, 2, 2, 2, 2), nut_fret=2)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "age_band",
        "pass_voicing",
        "pass_pcs",
        "pass_span",
        "fail_voicing",
        "fail_pcs",
        "fail_span",
        "limit_pair",
    ),
    [
        (
            "6-8",
            (-1, 3, 2, 0, 1, 0),
            (0, 4, 7),
            (2, 3),
            (4, 3, 2, 1, 0, 0),
            (0, 4, 8, 11),
            (3, 4),
            (2, 3),
        ),
        (
            "9-12",
            (1, 2, 4, 0, 0, 0),
            (4, 5, 6, 7, 11),
            (3, 4),
            (1, 2, 5, 0, 0, 0),
            (4, 5, 7, 11),
            (4, 5),
            (3, 4),
        ),
        (
            "13-17",
            (1, 2, 4, 0, 0, 0),
            (4, 5, 6, 7, 11),
            (3, 4),
            (1, 2, 5, 0, 0, 0),
            (4, 5, 7, 11),
            (4, 5),
            (3, 4),
        ),
        (
            "adult",
            (1, 2, 5, 0, 0, 0),
            (4, 5, 7, 11),
            (4, 5),
            (1, 2, 6, 0, 0, 0),
            (4, 5, 7, 8, 11),
            (5, 6),
            (4, 5),
        ),
    ],
)
def test_age_band_fret_span_exact_boundaries(
    age_band: str,
    pass_voicing: tuple[int, ...],
    pass_pcs: tuple[int, ...],
    pass_span: tuple[int, int],
    fail_voicing: tuple[int, ...],
    fail_pcs: tuple[int, ...],
    fail_span: tuple[int, int],
    limit_pair: tuple[int, int],
) -> None:
    profile = _guitar_profile()
    assert compute_fret_span(pass_voicing) == pass_span
    assert compute_fret_span(fail_voicing) == fail_span
    assert compute_fret_span((0, 0, 0, 0, 0, 0)) == (0, 0)
    assert compute_fret_span((0, 2, 2, 0, 0, 0)) == (0, 1)
    assert compute_fret_span((2, 2, 2, 2, 2, 2), nut_fret=2) == (0, 0)
    assert compute_fret_span((2, 5, 4, 2, 3, 2), nut_fret=2) == (2, 3)

    validate_voicing_playability(pass_voicing, profile, age_band, pass_pcs)
    expected_err = (
        rf"exclusive_delta={fail_span[0]}, inclusive_slots={fail_span[1]}.*"
        rf"max_exclusive_delta={limit_pair[0]}, max_inclusive_slots={limit_pair[1]}"
    )
    with pytest.raises(ValueError, match=expected_err):
        validate_voicing_playability(fail_voicing, profile, age_band, fail_pcs)


@pytest.mark.unit
def test_validate_voicing_and_lesson_playability_errors() -> None:
    std = _guitar_profile()
    with pytest.raises(TypeError):
        validate_voicing_playability((0, 2, 2, 0, 0, 0), "not_profile", "adult", (4, 7, 11))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_age_band"):
        validate_voicing_playability((0, 2, 2, 0, 0, 0), std, "invalid", (4, 7, 11))
    with pytest.raises(ValueError, match="string count"):
        validate_voicing_playability((0, 2, 2, 0), std, "adult", (4, 7, 11))
    with pytest.raises(ValueError, match="fret_range"):
        validate_voicing_playability((0, 2, 2, 0, 0, 21), std, "adult", (4, 7, 11))

    floor_prof = _guitar_profile(fret_range=(2, 12))
    with pytest.raises(ValueError, match="fret_range"):
        validate_voicing_playability((0, 2, 2, 0, 0, 2), floor_prof, "adult", (4, 7, 11))

    capo2 = _guitar_profile(capo_fret=2)
    with pytest.raises(ValueError, match="behind nut/capo"):
        validate_voicing_playability((0, 4, 4, 2, 2, 2), capo2, "adult", (4, 6, 9, 1))
    validate_voicing_playability((-1, 4, 4, 2, 2, 2), capo2, "adult", (1, 6, 9))
    # Capo fret is excluded from active span (frets 3..5 => delta=2, slots=3 passes 6-8).
    validate_voicing_playability((2, 5, 4, 2, 3, 2), capo2, "6-8", (2, 6, 9))
    with pytest.raises(ValueError, match="exclusive_delta=3, inclusive_slots=4"):
        validate_voicing_playability((2, 6, 4, 2, 3, 2), capo2, "6-8", (2, 3, 6, 9))

    # Percussive empty pitch-class set accepts all-muted voicing and rejects unmuted strings.
    validate_voicing_playability((-1, -1, -1, -1, -1, -1), std, "6-8", ())
    with pytest.raises(ValueError, match="pitch classes"):
        validate_voicing_playability((0, -1, -1, -1, -1, -1), std, "6-8", ())

    high_prof = _guitar_profile(tuning=(120, 120, 120, 120, 120, 120), fret_range=(0, 12))
    with pytest.raises(ValueError, match="sounding MIDI"):
        validate_voicing_playability((8, -1, -1, -1, -1, -1), high_prof, "adult", (8,))

    with pytest.raises(ValueError, match="pitch classes"):
        validate_voicing_playability((0, 2, 2, 0, 0, 0), std, "adult", (0, 4, 7))
    drop_d = _guitar_profile(tuning=(38, 45, 50, 55, 59, 64))
    with pytest.raises(ValueError, match="pitch classes"):
        validate_voicing_playability((0, 2, 2, 0, 0, 0), drop_d, "adult", (4, 7, 11))

    with pytest.raises(ValueError, match="5 fretting fingers"):
        validate_voicing_playability((1, 3, 0, 2, 1, 1), std, "adult", (5, 0, 2, 9, 0, 5))

    # Lesson-level checks
    lesson = _make_lesson("l_ok")
    with pytest.raises(TypeError):
        validate_lesson_playability("not_lesson", {std.profile_id: std})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown instrument profile"):
        validate_lesson_playability(lesson, {})

    pluck_muted = _make_lesson(
        "l_pluck_muted",
        events=(
            TabEvent(
                "1.0",
                "D",
                (2, 6, 9),
                ((std.profile_id, ((-1, -1, 0, 2, 3, 2),)),),
                TabGesture(type="pluck", string_index=0),
                None,
                "strong",
            ),
        ),
    )
    with pytest.raises(ValueError, match="muted string_index"):
        validate_lesson_playability(pluck_muted, {std.profile_id: std})

    pluck_oob = _make_lesson(
        "l_pluck_oob",
        events=(
            TabEvent(
                "1.0",
                "Em",
                (4, 7, 11),
                ((std.profile_id, ((0, 2, 2, 0, 0, 0),)),),
                TabGesture(type="pluck", string_index=6),
                None,
                "strong",
            ),
        ),
    )
    with pytest.raises(ValueError, match="out of range"):
        validate_lesson_playability(pluck_oob, {std.profile_id: std})

    assert validate_drill_catalog([lesson], {std.profile_id: std}) == ("l_ok",)
    with pytest.raises(ValueError, match="muted string_index"):
        validate_drill_catalog([pluck_muted], {std.profile_id: std})

    cy_a = _make_lesson("cy_a")
    cy_b = _make_lesson("cy_b")
    object.__setattr__(cy_a, "prerequisites", ("cy_b",))
    object.__setattr__(cy_b, "prerequisites", ("cy_a",))
    with pytest.raises(ValueError, match="cy_a -> cy_b -> cy_a"):
        validate_drill_catalog([cy_a, cy_b], {std.profile_id: std})


@pytest.mark.unit
def test_event_to_chord_voicing_capo_and_max_voicings() -> None:
    std_id = "guitar_steel_standard"
    fsharp_m = TabEvent(
        "1.0",
        "F#m",
        (6, 9, 1),
        ((std_id, ((2, 4, 4, 2, 2, 2),)),),
        TabGesture(type="strum", direction="down"),
        None,
        "strong",
    )
    converted = event_to_chord_voicing(fsharp_m, std_id, capo_fret=2)
    expected_mask = (1 << 6) | (1 << 9) | (1 << 1)
    assert expected_mask == 578
    assert converted == ChordVoicing(expected_mask, ((0, 2, 2, 0, 0, 0),))

    muted_ev = TabEvent(
        "1.0",
        "A",
        (9, 1, 4),
        ((std_id, ((-1, 2, 4, 4, 4, 2),)),),
        TabGesture(type="strum", direction="down"),
        None,
        "strong",
    )
    assert event_to_chord_voicing(muted_ev, std_id, capo_fret=2).valid_voicings == (
        (-1, 0, 2, 2, 2, 0),
    )

    with pytest.raises(TypeError):
        event_to_chord_voicing("bad", std_id)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        event_to_chord_voicing(fsharp_m, std_id, capo_fret=True)
    with pytest.raises(ValueError):
        event_to_chord_voicing(fsharp_m, std_id, capo_fret=-1)
    with pytest.raises(ValueError):
        event_to_chord_voicing(fsharp_m, std_id, capo_fret=128)
    with pytest.raises(ValueError, match="behind capo_fret"):
        event_to_chord_voicing(fsharp_m, std_id, capo_fret=3)
    with pytest.raises(ValueError, match="not present"):
        event_to_chord_voicing(fsharp_m, "other_profile")

    perc_ev = TabEvent(
        "1.0",
        "CHUCK",
        (),
        ((std_id, ((-1, -1, -1, -1, -1, -1),)),),
        TabGesture(type="chuck", direction="down"),
        None,
        "strong",
    )
    with pytest.raises(ValueError, match="empty pitch_class_set"):
        event_to_chord_voicing(perc_ev, std_id)

    exact_max = tuple((0, 0, 0, 0, 0, i) for i in range(MAX_VOICINGS))
    exact_ev = TabEvent(
        "1.0",
        "X",
        (0,),
        ((std_id, exact_max),),
        TabGesture(type="strum", direction="down"),
        None,
        "strong",
    )
    assert len(event_to_chord_voicing(exact_ev, std_id).valid_voicings) == MAX_VOICINGS

    many_voicings = tuple((0, 0, 0, 0, 0, i) for i in range(MAX_VOICINGS + 1))
    too_many = TabEvent(
        "1.0",
        "X",
        (0,),
        ((std_id, many_voicings),),
        TabGesture(type="strum", direction="down"),
        None,
        "strong",
    )
    with pytest.raises(ValueError, match=f"MAX_VOICINGS = {MAX_VOICINGS}"):
        event_to_chord_voicing(too_many, std_id)


@pytest.mark.unit
def test_prerequisite_dag_ordering_and_failures() -> None:
    assert validate_prerequisite_dag(()) == ()
    with pytest.raises(TypeError):
        validate_prerequisite_dag(["not_lesson"])  # type: ignore[list-item]

    root = _make_lesson("a")
    assert validate_prerequisite_dag([root]) == ("a",)

    # Diamond DAG + disconnected root z
    b = _make_lesson("b", prereqs=("a",))
    c = _make_lesson("c", prereqs=("a",))
    d = _make_lesson("d", prereqs=("b", "c"))
    z = _make_lesson("z")
    assert validate_prerequisite_dag([d, c, z, b, root]) == ("a", "b", "c", "d", "z")

    with pytest.raises(ValueError, match="duplicate lesson_id"):
        validate_prerequisite_dag([root, root])

    missing = _make_lesson("m", prereqs=("nope",))
    with pytest.raises(ValueError, match="missing prerequisite"):
        validate_prerequisite_dag([missing])

    # Direct bypass tests defense-in-depth inside validate_prerequisite_dag.
    self_loop = _make_lesson("s")
    object.__setattr__(self_loop, "prerequisites", ("s",))
    with pytest.raises(ValueError, match="self-loop"):
        validate_prerequisite_dag([self_loop])

    dup_p = _make_lesson("dp")
    object.__setattr__(dup_p, "prerequisites", ("a", "a"))
    with pytest.raises(ValueError, match="duplicate prerequisite"):
        validate_prerequisite_dag([root, dup_p])

    n1 = _make_lesson("n1")
    n2 = _make_lesson("n2")
    object.__setattr__(n1, "prerequisites", ("n2",))
    object.__setattr__(n2, "prerequisites", ("n1",))
    with pytest.raises(ValueError, match="n1 -> n2 -> n1"):
        validate_prerequisite_dag([n1, n2])

    x1 = _make_lesson("x1")
    x2 = _make_lesson("x2")
    x3 = _make_lesson("x3")
    object.__setattr__(x1, "prerequisites", ("x2",))
    object.__setattr__(x2, "prerequisites", ("x3",))
    object.__setattr__(x3, "prerequisites", ("x1",))
    with pytest.raises(ValueError, match="x1 -> x2 -> x3 -> x1"):
        validate_prerequisite_dag([x1, x2, x3])

    # Cycle reachable from an acyclic root reports only the cycle segment (no prefix node).
    entry = _make_lesson("r", prereqs=("a_cy",))
    a_cy = _make_lesson("a_cy")
    b_cy = _make_lesson("b_cy")
    object.__setattr__(a_cy, "prerequisites", ("b_cy",))
    object.__setattr__(b_cy, "prerequisites", ("a_cy",))
    with pytest.raises(ValueError, match=r"detected: a_cy -> b_cy -> a_cy$"):
        validate_prerequisite_dag([entry, a_cy, b_cy])

    # Cycle in a second disconnected component is still caught.
    with pytest.raises(ValueError, match=r"detected: a_cy -> b_cy -> a_cy$"):
        validate_prerequisite_dag([root, a_cy, b_cy])


@pytest.mark.unit
def test_drill_loader_negative_and_case_sensitive_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(TypeError):
        load_starter_drill(123)  # type: ignore[arg-type]
    for bad_id in (".", "..", "foo.", "bad/id", "idmt_smt_guitar"):
        with pytest.raises(ValueError):
            load_starter_drill(bad_id)
    with pytest.raises(KeyError):
        load_starter_drill("nonexistent_drill_xyz")
    with pytest.raises(KeyError):
        load_starter_drill("GUITAR_OPEN_EM_G_INTRO")
    assert len(load_starter_drills(validate_dag=False)) == 15

    # Verify fail-closed filesystem guards on real temp files behind resources.files boundary.
    drills_dir = tmp_path / "data" / "drills"
    drills_dir.mkdir(parents=True)
    monkeypatch.setattr(drill_catalog.resources, "files", lambda _pkg: tmp_path)

    (drills_dir / "stray.txt").write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected entry"):
        load_starter_drills()
    (drills_dir / "stray.txt").unlink()

    (drills_dir / "subdir").mkdir()
    with pytest.raises(ValueError, match="unexpected entry"):
        load_starter_drills()
    (drills_dir / "subdir").rmdir()

    sample_json = _make_lesson("declared_id").to_json()
    (drills_dir / "wrong_stem.json").write_text(sample_json, encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched lesson_id"):
        load_starter_drill("wrong_stem")
    with pytest.raises(ValueError, match="mismatched lesson_id"):
        load_starter_drills()
    (drills_dir / "wrong_stem.json").unlink()

    (drills_dir / "declared_id.json").write_text(sample_json, encoding="utf-8")
    with pytest.raises(ValueError, match="expected 15 starter drills"):
        load_starter_drills()
    (drills_dir / "declared_id.json").unlink()

    for idx in range(16):
        lid = f"extra_{idx:02d}"
        (drills_dir / f"{lid}.json").write_text(_make_lesson(lid).to_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 15 starter drills"):
        load_starter_drills()
