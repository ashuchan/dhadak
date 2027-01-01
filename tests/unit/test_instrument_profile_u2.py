"""Unit tests for InstrumentProfile v1 Python facade and native libtutorcore contract."""

from __future__ import annotations

import ctypes
import math
from typing import Any

import pytest

import dhadak
from dhadak.audio_capture import DhadakAudioError, DhadakStatus, resolve_tutorcore_path
from dhadak.instrument_profile import (
    InstrumentProfile,
    _CInstrumentProfile,
    _decode_c_ascii_field,
    _from_c_profile,
    _to_c_profile,
    get_seed_profile,
    list_seed_profile_ids,
    validate_profile,
    with_overrides,
)

EXPECTED_UKE_HIGH_G_DICT: dict[str, Any] = {
    "schema_version": "1.0.0",
    "profile_id": "uke_concert_high_g_reentrant",
    "family": "ukulele",
    "string_count": 4,
    "midi_tuning": [67, 60, 64, 69],
    "is_reentrant": True,
    "reentrant_string_indices": [0],
    "scale_length_mm": 380.0,
    "fret_range": [0, 15],
    "capo_fret": 0,
    "handedness": "right",
    "string_material": "fluorocarbon",
    "input_path": "builtin_mic",
    "decay_tau_ms": [280.0, 360.0, 310.0, 260.0],
    "harmonic_rolloff_db_oct": -9.5,
    "attack_transient_band_hz": [2500.0, 11000.0],
}


@pytest.mark.unit
def test_c_struct_size_and_reexports() -> None:
    assert ctypes.sizeof(_CInstrumentProfile) == 344
    assert dhadak.InstrumentProfile is InstrumentProfile
    assert dhadak.get_seed_profile is get_seed_profile


@pytest.mark.unit
def test_seed_catalog_and_adr_appendix_a_exact_match() -> None:
    lib_path = resolve_tutorcore_path()
    seed_ids = list_seed_profile_ids(library_path=lib_path)
    assert seed_ids == (
        "guitar_steel_standard",
        "guitar_classical_nylon",
        "guitar_drop_d",
        "uke_concert_high_g_reentrant",
        "uke_concert_low_g",
    )

    for seed_id in seed_ids:
        profile = get_seed_profile(seed_id, library_path=lib_path)
        validate_profile(profile, library_path=lib_path)
        round_tripped = InstrumentProfile.from_dict(profile.to_dict())
        assert round_tripped == profile
        assert _from_c_profile(_to_c_profile(profile)) == profile

    steel = get_seed_profile("guitar_steel_standard")
    assert steel.family == "guitar"
    assert steel.string_count == 6
    assert steel.midi_tuning == (40, 45, 50, 55, 59, 64)
    assert steel.is_reentrant is False
    assert steel.reentrant_string_indices == ()
    assert steel.string_material == "steel"

    nylon = get_seed_profile("guitar_classical_nylon")
    assert nylon.family == "guitar"
    assert nylon.string_count == 6
    assert nylon.midi_tuning == (40, 45, 50, 55, 59, 64)
    assert nylon.is_reentrant is False
    assert nylon.reentrant_string_indices == ()
    assert nylon.string_material == "nylon"
    assert nylon.scale_length_mm == 650.0

    high_g = get_seed_profile("uke_concert_high_g_reentrant")
    assert high_g.to_dict() == EXPECTED_UKE_HIGH_G_DICT
    assert high_g.target_midi(0) == 67  # Top physical string facing eyes is G4 (re-entrant).

    low_g = get_seed_profile("uke_concert_low_g")
    assert low_g.midi_tuning == (55, 60, 64, 69)
    assert low_g.is_reentrant is False
    assert low_g.reentrant_string_indices == ()

    drop_d = get_seed_profile("guitar_drop_d")
    assert drop_d.midi_tuning == (38, 45, 50, 55, 59, 64)
    assert drop_d.target_midi(0) == 38

    with pytest.raises(DhadakAudioError) as exc_info:
        get_seed_profile("does_not_exist")
    assert exc_info.value.status == DhadakStatus.INVALID_ARG


@pytest.mark.unit
def test_overrides_and_handedness_do_not_mutate_seed() -> None:
    lib_path = resolve_tutorcore_path()
    guitar = get_seed_profile("guitar_steel_standard")
    capo2_left = guitar.with_overrides(capo_fret=2, handedness="left", library_path=lib_path)
    assert guitar.capo_fret == 0
    assert guitar.handedness == "right"
    assert capo2_left.capo_fret == 2
    assert capo2_left.handedness == "left"
    assert capo2_left.midi_tuning == (40, 45, 50, 55, 59, 64)
    assert capo2_left.target_midi(0, library_path=lib_path) == 42
    # Independent literal for F#2 (MIDI 42, A4=440 equal temperament).
    assert math.isclose(
        capo2_left.target_freq_hz(0, library_path=lib_path),
        92.4986056779086,
        rel_tol=1e-12,
    )

    high_g = get_seed_profile("uke_concert_high_g_reentrant", library_path=lib_path)
    high_g_left = high_g.with_overrides(handedness="left", library_path=lib_path)
    assert high_g.handedness == "right"
    assert high_g_left.handedness == "left"
    assert high_g_left.target_midi(0, library_path=lib_path) == 67

    same_copy = with_overrides(guitar)
    assert same_copy == guitar

    with pytest.raises(TypeError):
        with_overrides("not_a_profile")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        with_overrides(guitar, capo_fret=-1)
    with pytest.raises(ValueError):
        with_overrides(guitar, handedness="ambidextrous")
    with pytest.raises(DhadakAudioError) as exc_info:
        with_overrides(guitar, capo_fret=21)
    assert exc_info.value.status == DhadakStatus.INVALID_ARG

    with pytest.raises(ValueError):
        guitar.target_pitch(-1)
    with pytest.raises(ValueError):
        guitar.target_pitch(6)
    with pytest.raises(TypeError):
        guitar.target_pitch(True)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"schema_version": 1}, TypeError),
        ({"schema_version": "1.0.0" + "x" * 16}, ValueError),
        ({"schema_version": "2.0.0"}, ValueError),
        ({"profile_id": 123}, TypeError),
        ({"profile_id": "bad\n"}, ValueError),
        ({"profile_id": "café"}, ValueError),
        ({"profile_id": "a" * 64}, ValueError),
        ({"family": 0}, TypeError),
        ({"family": "banjo"}, ValueError),
        ({"string_count": True}, TypeError),
        ({"string_count": 0}, ValueError),
        ({"string_count": 13}, ValueError),
        ({"midi_tuning": "67,60,64,69"}, TypeError),
        ({"midi_tuning": [60] * 13}, ValueError),
        ({"midi_tuning": [60, 64, 69]}, ValueError),
        ({"midi_tuning": [True, 60, 64, 69]}, TypeError),
        ({"midi_tuning": [-1, 60, 64, 69]}, ValueError),
        ({"midi_tuning": [67, 60, 64, 128]}, ValueError),
        ({"is_reentrant": 1}, TypeError),
        ({"is_reentrant": False, "reentrant_string_indices": [0]}, ValueError),
        ({"is_reentrant": True, "reentrant_string_indices": []}, ValueError),
        ({"is_reentrant": True, "reentrant_string_indices": [0, 0]}, ValueError),
        ({"is_reentrant": True, "reentrant_string_indices": [4]}, ValueError),
        ({"scale_length_mm": True}, TypeError),
        ({"scale_length_mm": float("nan")}, ValueError),
        ({"scale_length_mm": float("inf")}, ValueError),
        ({"scale_length_mm": -10.0}, ValueError),
        ({"scale_length_mm": 0.0}, ValueError),
        ({"fret_range": "0,15"}, TypeError),
        ({"fret_range": [0]}, ValueError),
        ({"fret_range": [-1, 15]}, ValueError),
        ({"fret_range": [5, 5]}, ValueError),
        ({"fret_range": [10, 5]}, ValueError),
        ({"fret_range": [0, 2**31]}, ValueError),
        ({"fret_range": [2**31, 2**31 + 1]}, ValueError),
        ({"capo_fret": -1}, ValueError),
        ({"capo_fret": 2**32}, ValueError),
        ({"capo_fret": 16}, ValueError),
        ({"midi_tuning": [120, 60, 64, 69], "capo_fret": 8}, ValueError),
        ({"handedness": "ambidextrous"}, ValueError),
        ({"string_material": "plastic"}, ValueError),
        ({"input_path": "bluetooth"}, ValueError),
        ({"decay_tau_ms": b"1234"}, TypeError),
        ({"decay_tau_ms": [100.0] * 13}, ValueError),
        ({"decay_tau_ms": [100.0, 200.0, 300.0]}, ValueError),
        ({"decay_tau_ms": [-10.0, 360.0, 310.0, 260.0]}, ValueError),
        ({"decay_tau_ms": [0.0, 360.0, 310.0, 260.0]}, ValueError),
        ({"decay_tau_ms": [float("nan"), 360.0, 310.0, 260.0]}, ValueError),
        ({"decay_tau_ms": [float("inf"), 360.0, 310.0, 260.0]}, ValueError),
        ({"harmonic_rolloff_db_oct": 0.1}, ValueError),
        ({"harmonic_rolloff_db_oct": float("nan")}, ValueError),
        ({"attack_transient_band_hz": [2500.0]}, ValueError),
        ({"attack_transient_band_hz": [0.0, 11000.0]}, ValueError),
        ({"attack_transient_band_hz": [float("nan"), 11000.0]}, ValueError),
        ({"attack_transient_band_hz": [11000.0, 2500.0]}, ValueError),
        ({"attack_transient_band_hz": [2500.0, 24001.0]}, ValueError),
        ({"attack_transient_band_hz": [2500.0, float("inf")]}, ValueError),
    ],
)
def test_from_dict_rejects_invalid_fields(
    overrides: dict[str, Any], exc_type: type[Exception]
) -> None:
    payload = dict(EXPECTED_UKE_HIGH_G_DICT)
    payload.update(overrides)
    with pytest.raises(exc_type):
        InstrumentProfile.from_dict(payload)


@pytest.mark.unit
def test_from_dict_structure_and_c_decode_guards() -> None:
    with pytest.raises(TypeError):
        InstrumentProfile.from_dict([("schema_version", "1.0.0")])  # type: ignore[arg-type]

    missing = dict(EXPECTED_UKE_HIGH_G_DICT)
    missing.pop("input_path")
    with pytest.raises(ValueError, match="missing"):
        InstrumentProfile.from_dict(missing)

    extra = dict(EXPECTED_UKE_HIGH_G_DICT)
    extra["unexpected"] = 1
    with pytest.raises(ValueError, match="unexpected"):
        InstrumentProfile.from_dict(extra)

    with pytest.raises(TypeError):
        _to_c_profile("not_a_profile")  # type: ignore[arg-type]

    c_prof = _CInstrumentProfile()
    ctypes.memset(ctypes.addressof(c_prof), ord("A"), 16)
    with pytest.raises(ValueError, match="missing NUL terminator"):
        _decode_c_ascii_field(c_prof, "schema_version", 16)

    c_bad_ascii = _CInstrumentProfile()
    ctypes.memmove(ctypes.addressof(c_bad_ascii), b"\xff\x00", 2)
    with pytest.raises(UnicodeDecodeError):
        _decode_c_ascii_field(c_bad_ascii, "schema_version", 16)


@pytest.mark.unit
def test_valid_boundary_values_pass_python_and_native_validators() -> None:
    payload = dict(EXPECTED_UKE_HIGH_G_DICT)
    payload.update(
        {
            "midi_tuning": [120, 60, 64, 69],
            "capo_fret": 7,  # Sounding MIDI 127 is the exact upper boundary.
            "harmonic_rolloff_db_oct": 0.0,
            "attack_transient_band_hz": [0.001, 24_000.0],
        }
    )
    profile = InstrumentProfile.from_dict(payload)
    validate_profile(profile)
    assert profile.target_midi(0) == 127
