"""Versioned InstrumentProfile v1 contract and libtutorcore ctypes facade.

String indexing convention (ADR-0001 §4 Minor 8 & Appendix A):
`string_index = 0` is always the top physical string facing the player's eyes
(E2 on right-handed guitar, G4 on high-G ukulele; assumes standard lefty-strung
orientation when `handedness == "left"`). `midi_tuning` stores uncapoed open
MIDI pitches; sounding pitch equals `midi_tuning[i] + capo_fret`.
"""

from __future__ import annotations

import ctypes
import math
import re
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from dhadak.audio_capture import _load_library

INSTRUMENT_SCHEMA_VERSION = "1.0.0"
MAX_SCHEMA_VERSION_LEN = 16
MAX_PROFILE_ID_LEN = 64
MAX_STRINGS = 12
MAX_MIDI_PITCH = 127
MAX_ANALYSIS_FREQ_HZ = 24_000.0

_INT32_MAX = 0x7FFF_FFFF
_SCHEMA_VERSION_MAX_BYTES = MAX_SCHEMA_VERSION_LEN - 1
_PROFILE_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,63}")

_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "profile_id",
        "family",
        "string_count",
        "midi_tuning",
        "is_reentrant",
        "reentrant_string_indices",
        "scale_length_mm",
        "fret_range",
        "capo_fret",
        "handedness",
        "string_material",
        "input_path",
        "decay_tau_ms",
        "harmonic_rolloff_db_oct",
        "attack_transient_band_hz",
    }
)


class InstrumentFamily(IntEnum):
    """Instrument family codes matching dhadak_instrument_family_t."""

    GUITAR = 0
    UKULELE = 1


class Handedness(IntEnum):
    """Handedness codes matching dhadak_handedness_t."""

    RIGHT = 0
    LEFT = 1


class StringMaterial(IntEnum):
    """String material codes matching dhadak_string_material_t."""

    STEEL = 0
    NYLON = 1
    FLUOROCARBON = 2
    WOUND_NYLON = 3
    NICKEL_WOUND = 4


class InputPath(IntEnum):
    """Audio input path codes matching dhadak_input_path_t."""

    BUILTIN_MIC = 0
    USB_DI = 1
    ELECTRIC_AMP_MIC = 2
    UNPLUGGED_ELECTRIC = 3


_FAMILY_TO_ENUM = {"guitar": InstrumentFamily.GUITAR, "ukulele": InstrumentFamily.UKULELE}
_ENUM_TO_FAMILY = {v: k for k, v in _FAMILY_TO_ENUM.items()}

_HANDEDNESS_TO_ENUM = {"right": Handedness.RIGHT, "left": Handedness.LEFT}
_ENUM_TO_HANDEDNESS = {v: k for k, v in _HANDEDNESS_TO_ENUM.items()}

_MATERIAL_TO_ENUM = {
    "steel": StringMaterial.STEEL,
    "nylon": StringMaterial.NYLON,
    "fluorocarbon": StringMaterial.FLUOROCARBON,
    "wound_nylon": StringMaterial.WOUND_NYLON,
    "nickel_wound": StringMaterial.NICKEL_WOUND,
}
_ENUM_TO_MATERIAL = {v: k for k, v in _MATERIAL_TO_ENUM.items()}

_INPUT_PATH_TO_ENUM = {
    "builtin_mic": InputPath.BUILTIN_MIC,
    "usb_di": InputPath.USB_DI,
    "electric_amp_mic": InputPath.ELECTRIC_AMP_MIC,
    "unplugged_electric": InputPath.UNPLUGGED_ELECTRIC,
}
_ENUM_TO_INPUT_PATH = {v: k for k, v in _INPUT_PATH_TO_ENUM.items()}


class _CInstrumentProfile(ctypes.Structure):
    """Exact ctypes mirror of dhadak_instrument_profile_t (344 bytes)."""

    _fields_ = [
        ("schema_version", ctypes.c_char * MAX_SCHEMA_VERSION_LEN),
        ("profile_id", ctypes.c_char * MAX_PROFILE_ID_LEN),
        ("family", ctypes.c_int32),
        ("string_count", ctypes.c_uint32),
        ("midi_tuning", ctypes.c_int32 * MAX_STRINGS),
        ("is_reentrant", ctypes.c_int32),
        ("reentrant_count", ctypes.c_uint32),
        ("reentrant_string_indices", ctypes.c_uint32 * MAX_STRINGS),
        ("scale_length_mm", ctypes.c_double),
        ("fret_range_min", ctypes.c_int32),
        ("fret_range_max", ctypes.c_int32),
        ("capo_fret", ctypes.c_int32),
        ("handedness", ctypes.c_int32),
        ("string_material", ctypes.c_int32),
        ("input_path", ctypes.c_int32),
        ("decay_tau_ms", ctypes.c_double * MAX_STRINGS),
        ("harmonic_rolloff_db_oct", ctypes.c_double),
        ("attack_transient_low_hz", ctypes.c_double),
        ("attack_transient_high_hz", ctypes.c_double),
    ]


_BOUND_PROFILE_LIBS: weakref.WeakSet[Any] = weakref.WeakSet()
_BIND_PROFILE_LOCK = threading.Lock()


def _bind_profile_signatures(core: Any) -> Any:
    with _BIND_PROFILE_LOCK:
        if core not in _BOUND_PROFILE_LIBS:
            lib = core.lib
            c_profile_p = ctypes.POINTER(_CInstrumentProfile)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            c_double_p = ctypes.POINTER(ctypes.c_double)

            lib.dhadak_instrument_profile_validate.argtypes = [c_profile_p]
            lib.dhadak_instrument_profile_validate.restype = ctypes.c_int

            lib.dhadak_instrument_profile_get_seed.argtypes = [ctypes.c_char_p, c_profile_p]
            lib.dhadak_instrument_profile_get_seed.restype = ctypes.c_int

            lib.dhadak_instrument_profile_seed_count.argtypes = []
            lib.dhadak_instrument_profile_seed_count.restype = ctypes.c_size_t

            lib.dhadak_instrument_profile_seed_id.argtypes = [ctypes.c_size_t]
            lib.dhadak_instrument_profile_seed_id.restype = ctypes.c_char_p

            lib.dhadak_instrument_profile_with_overrides.argtypes = [
                c_profile_p,
                ctypes.c_int32,
                ctypes.c_int32,
                c_profile_p,
            ]
            lib.dhadak_instrument_profile_with_overrides.restype = ctypes.c_int

            lib.dhadak_instrument_profile_target_pitch.argtypes = [
                c_profile_p,
                ctypes.c_uint32,
                c_i32_p,
                c_double_p,
            ]
            lib.dhadak_instrument_profile_target_pitch.restype = ctypes.c_int

            _BOUND_PROFILE_LIBS.add(core)
    return core


def _require_strict_int(value: Any, name: str, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if value < min_val or value > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {value}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number (not bool), got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value}")
    return result


def _require_enum_str(value: Any, name: str, mapping: Mapping[str, Any]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if value not in mapping:
        allowed = ", ".join(sorted(mapping))
        raise ValueError(f"{name} must be one of ({allowed}), got {value!r}")
    return value


def _require_schema_version(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"schema_version must be a str, got {type(value).__name__}")
    byte_len = len(value.encode("utf-8"))
    if byte_len > _SCHEMA_VERSION_MAX_BYTES:
        raise ValueError(
            f"schema_version exceeds {_SCHEMA_VERSION_MAX_BYTES} UTF-8 bytes, got {byte_len}"
        )
    if value != INSTRUMENT_SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {INSTRUMENT_SCHEMA_VERSION!r}, got {value!r}")
    return value


def _require_profile_id(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"profile_id must be a str, got {type(value).__name__}")
    if _PROFILE_ID_RE.fullmatch(value) is None:
        raise ValueError(f"profile_id must match [A-Za-z0-9_.-]{{1,63}}, got {value!r}")
    return value


def _require_sequence(value: Any, name: str, expected: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be {expected}, got {type(value).__name__}")
    return value


def _parse_int_seq(value: Any, name: str, min_val: int, max_val: int) -> tuple[int, ...]:
    seq = _require_sequence(value, name, "a sequence of ints")
    if len(seq) > MAX_STRINGS:
        raise ValueError(f"{name} length {len(seq)} exceeds MAX_STRINGS ({MAX_STRINGS})")
    return tuple(
        _require_strict_int(item, f"{name}[{i}]", min_val, max_val) for i, item in enumerate(seq)
    )


def _parse_float_seq(value: Any, name: str) -> tuple[float, ...]:
    seq = _require_sequence(value, name, "a sequence of floats")
    if len(seq) > MAX_STRINGS:
        raise ValueError(f"{name} length {len(seq)} exceeds MAX_STRINGS ({MAX_STRINGS})")
    out: list[float] = []
    for i, item in enumerate(seq):
        num = _require_finite_float(item, f"{name}[{i}]")
        if num <= 0.0:
            raise ValueError(f"{name}[{i}] must be > 0, got {num}")
        out.append(num)
    return tuple(out)


def _parse_pair(value: Any, name: str) -> tuple[Any, Any]:
    seq = _require_sequence(value, name, "a 2-element sequence")
    if len(seq) != 2:
        raise ValueError(f"{name} must have length 2, got {len(seq)}")
    return (seq[0], seq[1])


def _decode_c_ascii_field(c_struct: _CInstrumentProfile, field_name: str, max_len: int) -> str:
    # Read raw fixed-width bytes because ctypes c_char[] attribute access stops at NUL and cannot
    # distinguish a missing terminator from a full field.
    offset = getattr(_CInstrumentProfile, field_name).offset
    raw = ctypes.string_at(ctypes.addressof(c_struct) + offset, max_len)
    nul_idx = raw.find(b"\x00")
    if nul_idx < 0:
        raise ValueError(f"native profile field {field_name!r} is missing NUL terminator")
    return raw[:nul_idx].decode("ascii")


def _to_c_profile(profile: InstrumentProfile) -> _CInstrumentProfile:
    if not isinstance(profile, InstrumentProfile):
        raise TypeError(f"profile must be an InstrumentProfile, got {type(profile).__name__}")
    c_prof = _CInstrumentProfile()
    c_prof.schema_version = profile.schema_version.encode("ascii")
    c_prof.profile_id = profile.profile_id.encode("ascii")
    c_prof.family = int(_FAMILY_TO_ENUM[profile.family])
    c_prof.string_count = profile.string_count
    for i, midi in enumerate(profile.midi_tuning):
        c_prof.midi_tuning[i] = midi
    c_prof.is_reentrant = 1 if profile.is_reentrant else 0
    c_prof.reentrant_count = len(profile.reentrant_string_indices)
    for i, idx in enumerate(profile.reentrant_string_indices):
        c_prof.reentrant_string_indices[i] = idx
    c_prof.scale_length_mm = profile.scale_length_mm
    c_prof.fret_range_min = profile.fret_range[0]
    c_prof.fret_range_max = profile.fret_range[1]
    c_prof.capo_fret = profile.capo_fret
    c_prof.handedness = int(_HANDEDNESS_TO_ENUM[profile.handedness])
    c_prof.string_material = int(_MATERIAL_TO_ENUM[profile.string_material])
    c_prof.input_path = int(_INPUT_PATH_TO_ENUM[profile.input_path])
    for i, tau_ms in enumerate(profile.decay_tau_ms):
        c_prof.decay_tau_ms[i] = tau_ms
    c_prof.harmonic_rolloff_db_oct = profile.harmonic_rolloff_db_oct
    c_prof.attack_transient_low_hz = profile.attack_transient_band_hz[0]
    c_prof.attack_transient_high_hz = profile.attack_transient_band_hz[1]
    return c_prof


def _from_c_profile(c_prof: _CInstrumentProfile) -> InstrumentProfile:
    schema_version = _decode_c_ascii_field(c_prof, "schema_version", MAX_SCHEMA_VERSION_LEN)
    profile_id = _decode_c_ascii_field(c_prof, "profile_id", MAX_PROFILE_ID_LEN)
    string_count = int(c_prof.string_count)
    reentrant_count = int(c_prof.reentrant_count)
    return InstrumentProfile(
        schema_version=schema_version,
        profile_id=profile_id,
        family=_ENUM_TO_FAMILY[InstrumentFamily(c_prof.family)],
        string_count=string_count,
        midi_tuning=tuple(int(c_prof.midi_tuning[i]) for i in range(string_count)),
        is_reentrant=bool(c_prof.is_reentrant),
        reentrant_string_indices=tuple(
            int(c_prof.reentrant_string_indices[i]) for i in range(reentrant_count)
        ),
        scale_length_mm=float(c_prof.scale_length_mm),
        fret_range=(int(c_prof.fret_range_min), int(c_prof.fret_range_max)),
        capo_fret=int(c_prof.capo_fret),
        handedness=_ENUM_TO_HANDEDNESS[Handedness(c_prof.handedness)],
        string_material=_ENUM_TO_MATERIAL[StringMaterial(c_prof.string_material)],
        input_path=_ENUM_TO_INPUT_PATH[InputPath(c_prof.input_path)],
        decay_tau_ms=tuple(float(c_prof.decay_tau_ms[i]) for i in range(string_count)),
        harmonic_rolloff_db_oct=float(c_prof.harmonic_rolloff_db_oct),
        attack_transient_band_hz=(
            float(c_prof.attack_transient_low_hz),
            float(c_prof.attack_transient_high_hz),
        ),
    )


@dataclass(frozen=True)
class InstrumentProfile:
    """Validated immutable InstrumentProfile v1 matching ADR-0001 Appendix A."""

    schema_version: str
    profile_id: str
    family: str
    string_count: int
    midi_tuning: tuple[int, ...]
    is_reentrant: bool
    reentrant_string_indices: tuple[int, ...]
    scale_length_mm: float
    fret_range: tuple[int, int]
    capo_fret: int
    handedness: str
    string_material: str
    input_path: str
    decay_tau_ms: tuple[float, ...]
    harmonic_rolloff_db_oct: float
    attack_transient_band_hz: tuple[float, float]

    def __post_init__(self) -> None:
        schema_version = _require_schema_version(self.schema_version)
        profile_id = _require_profile_id(self.profile_id)
        family = _require_enum_str(self.family, "family", _FAMILY_TO_ENUM)
        string_count = _require_strict_int(self.string_count, "string_count", 1, MAX_STRINGS)
        midi_tuning = _parse_int_seq(self.midi_tuning, "midi_tuning", 0, MAX_MIDI_PITCH)
        if len(midi_tuning) != string_count:
            raise ValueError(
                f"midi_tuning length ({len(midi_tuning)}) must equal string_count ({string_count})"
            )
        if not isinstance(self.is_reentrant, bool):
            raise TypeError(f"is_reentrant must be a bool, got {type(self.is_reentrant).__name__}")
        reentrant_indices = _parse_int_seq(
            self.reentrant_string_indices,
            "reentrant_string_indices",
            0,
            string_count - 1,
        )
        if not self.is_reentrant and reentrant_indices:
            raise ValueError("reentrant_string_indices must be empty when is_reentrant is False")
        if self.is_reentrant and not reentrant_indices:
            raise ValueError("reentrant_string_indices must be non-empty when is_reentrant is True")
        if len(set(reentrant_indices)) != len(reentrant_indices):
            raise ValueError(
                f"reentrant_string_indices must not contain duplicates, got {reentrant_indices}"
            )

        scale_length_mm = _require_finite_float(self.scale_length_mm, "scale_length_mm")
        if scale_length_mm <= 0.0:
            raise ValueError(f"scale_length_mm must be > 0, got {scale_length_mm}")

        raw_min, raw_max = _parse_pair(self.fret_range, "fret_range")
        fret_min = _require_strict_int(raw_min, "fret_range[0]", 0, _INT32_MAX)
        fret_max = _require_strict_int(raw_max, "fret_range[1]", 0, _INT32_MAX)
        if fret_max <= fret_min:
            raise ValueError(f"fret_range max ({fret_max}) must exceed min ({fret_min})")

        capo_fret = _require_strict_int(self.capo_fret, "capo_fret", 0, _INT32_MAX)
        if capo_fret > fret_max:
            raise ValueError(f"capo_fret ({capo_fret}) must be <= fret_range[1] ({fret_max})")
        for i, midi in enumerate(midi_tuning):
            if capo_fret > MAX_MIDI_PITCH - midi:
                raise ValueError(
                    f"sounding MIDI for string {i} ({midi} + {capo_fret}) exceeds {MAX_MIDI_PITCH}"
                )

        handedness = _require_enum_str(self.handedness, "handedness", _HANDEDNESS_TO_ENUM)
        string_material = _require_enum_str(
            self.string_material, "string_material", _MATERIAL_TO_ENUM
        )
        input_path = _require_enum_str(self.input_path, "input_path", _INPUT_PATH_TO_ENUM)

        decay_tau_ms = _parse_float_seq(self.decay_tau_ms, "decay_tau_ms")
        if len(decay_tau_ms) != string_count:
            raise ValueError(
                f"decay_tau_ms length ({len(decay_tau_ms)}) "
                f"must equal string_count ({string_count})"
            )

        harmonic_rolloff = _require_finite_float(
            self.harmonic_rolloff_db_oct, "harmonic_rolloff_db_oct"
        )
        if harmonic_rolloff > 0.0:
            raise ValueError(f"harmonic_rolloff_db_oct must be <= 0, got {harmonic_rolloff}")

        raw_lo, raw_hi = _parse_pair(self.attack_transient_band_hz, "attack_transient_band_hz")
        low_hz = _require_finite_float(raw_lo, "attack_transient_band_hz[0]")
        high_hz = _require_finite_float(raw_hi, "attack_transient_band_hz[1]")
        if not (0.0 < low_hz < high_hz <= MAX_ANALYSIS_FREQ_HZ):
            raise ValueError(
                "attack_transient_band_hz must satisfy 0 < low < high <= "
                f"{MAX_ANALYSIS_FREQ_HZ}, got ({low_hz}, {high_hz})"
            )

        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "profile_id", profile_id)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "string_count", string_count)
        object.__setattr__(self, "midi_tuning", midi_tuning)
        object.__setattr__(self, "reentrant_string_indices", reentrant_indices)
        object.__setattr__(self, "scale_length_mm", scale_length_mm)
        object.__setattr__(self, "fret_range", (fret_min, fret_max))
        object.__setattr__(self, "capo_fret", capo_fret)
        object.__setattr__(self, "handedness", handedness)
        object.__setattr__(self, "string_material", string_material)
        object.__setattr__(self, "input_path", input_path)
        object.__setattr__(self, "decay_tau_ms", decay_tau_ms)
        object.__setattr__(self, "harmonic_rolloff_db_oct", harmonic_rolloff)
        object.__setattr__(self, "attack_transient_band_hz", (low_hz, high_hz))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this profile to a JSON-compatible dict matching ADR-0001 Appendix A."""
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "family": self.family,
            "string_count": self.string_count,
            "midi_tuning": list(self.midi_tuning),
            "is_reentrant": self.is_reentrant,
            "reentrant_string_indices": list(self.reentrant_string_indices),
            "scale_length_mm": self.scale_length_mm,
            "fret_range": list(self.fret_range),
            "capo_fret": self.capo_fret,
            "handedness": self.handedness,
            "string_material": self.string_material,
            "input_path": self.input_path,
            "decay_tau_ms": list(self.decay_tau_ms),
            "harmonic_rolloff_db_oct": self.harmonic_rolloff_db_oct,
            "attack_transient_band_hz": list(self.attack_transient_band_hz),
        }

    @classmethod
    def from_dict(cls, mapping: Mapping[str, Any]) -> InstrumentProfile:
        """Deserialize and strictly validate an InstrumentProfile v1 mapping."""
        if not isinstance(mapping, Mapping):
            raise TypeError(f"mapping must be a Mapping, got {type(mapping).__name__}")
        keys = set(mapping.keys())
        missing = sorted(_REQUIRED_KEYS - keys)
        unexpected = sorted(str(k) for k in (keys - _REQUIRED_KEYS))
        if missing or unexpected:
            raise ValueError(
                f"invalid InstrumentProfile keys (missing={missing}, unexpected={unexpected})"
            )
        return cls(
            schema_version=mapping["schema_version"],
            profile_id=mapping["profile_id"],
            family=mapping["family"],
            string_count=mapping["string_count"],
            midi_tuning=mapping["midi_tuning"],
            is_reentrant=mapping["is_reentrant"],
            reentrant_string_indices=mapping["reentrant_string_indices"],
            scale_length_mm=mapping["scale_length_mm"],
            fret_range=mapping["fret_range"],
            capo_fret=mapping["capo_fret"],
            handedness=mapping["handedness"],
            string_material=mapping["string_material"],
            input_path=mapping["input_path"],
            decay_tau_ms=mapping["decay_tau_ms"],
            harmonic_rolloff_db_oct=mapping["harmonic_rolloff_db_oct"],
            attack_transient_band_hz=mapping["attack_transient_band_hz"],
        )

    def with_overrides(
        self,
        *,
        capo_fret: int | None = None,
        handedness: str | None = None,
        library_path: Path | None = None,
    ) -> InstrumentProfile:
        """Return a validated copy with capo_fret/handedness overrides via libtutorcore."""
        return with_overrides(
            self,
            capo_fret=capo_fret,
            handedness=handedness,
            library_path=library_path,
        )

    def target_pitch(
        self,
        string_index: int,
        *,
        library_path: Path | None = None,
    ) -> tuple[int, float]:
        """Compute capo-aware (sounding_midi, target_freq_hz) for one string index."""
        idx = _require_strict_int(string_index, "string_index", 0, self.string_count - 1)
        core = _bind_profile_signatures(_load_library(library_path))
        c_prof = _to_c_profile(self)
        out_midi = ctypes.c_int32(0)
        out_freq = ctypes.c_double(0.0)
        code = core.lib.dhadak_instrument_profile_target_pitch(
            ctypes.byref(c_prof),
            idx,
            ctypes.byref(out_midi),
            ctypes.byref(out_freq),
        )
        core.check_status(
            code,
            context=(
                f"dhadak_instrument_profile_target_pitch(id={self.profile_id}, "
                f"idx={idx}, capo={self.capo_fret})"
            ),
        )
        return (int(out_midi.value), float(out_freq.value))

    def target_midi(self, string_index: int, *, library_path: Path | None = None) -> int:
        """Return capo-aware sounding MIDI pitch for one string index."""
        return self.target_pitch(string_index, library_path=library_path)[0]

    def target_freq_hz(self, string_index: int, *, library_path: Path | None = None) -> float:
        """Return capo-aware target frequency in Hz for one string index."""
        return self.target_pitch(string_index, library_path=library_path)[1]


def list_seed_profile_ids(*, library_path: Path | None = None) -> tuple[str, ...]:
    """Return the seeded InstrumentProfile IDs exported by libtutorcore."""
    core = _bind_profile_signatures(_load_library(library_path))
    count = int(core.lib.dhadak_instrument_profile_seed_count())
    ids: list[str] = []
    for idx in range(count):
        raw = core.lib.dhadak_instrument_profile_seed_id(idx)
        if raw is None:
            continue
        ids.append(raw.decode("ascii"))
    return tuple(ids)


def get_seed_profile(profile_id: str, *, library_path: Path | None = None) -> InstrumentProfile:
    """Fetch a seeded InstrumentProfile v1 from libtutorcore."""
    valid_id = _require_profile_id(profile_id)
    core = _bind_profile_signatures(_load_library(library_path))
    c_prof = _CInstrumentProfile()
    code = core.lib.dhadak_instrument_profile_get_seed(
        valid_id.encode("ascii"),
        ctypes.byref(c_prof),
    )
    core.check_status(code, context=f"dhadak_instrument_profile_get_seed(id={valid_id})")
    return _from_c_profile(c_prof)


def validate_profile(profile: InstrumentProfile, *, library_path: Path | None = None) -> None:
    """Validate an InstrumentProfile v1 against the native C++20 validator."""
    core = _bind_profile_signatures(_load_library(library_path))
    c_prof = _to_c_profile(profile)
    code = core.lib.dhadak_instrument_profile_validate(ctypes.byref(c_prof))
    core.check_status(
        code,
        context=f"dhadak_instrument_profile_validate(id={profile.profile_id})",
    )


def with_overrides(
    profile: InstrumentProfile,
    *,
    capo_fret: int | None = None,
    handedness: str | None = None,
    library_path: Path | None = None,
) -> InstrumentProfile:
    """Return a validated copy of `profile` with capo_fret/handedness overrides applied."""
    if not isinstance(profile, InstrumentProfile):
        raise TypeError(f"profile must be an InstrumentProfile, got {type(profile).__name__}")
    eff_capo = (
        profile.capo_fret
        if capo_fret is None
        else _require_strict_int(capo_fret, "capo_fret", 0, _INT32_MAX)
    )
    eff_hand = (
        profile.handedness
        if handedness is None
        else _require_enum_str(handedness, "handedness", _HANDEDNESS_TO_ENUM)
    )
    core = _bind_profile_signatures(_load_library(library_path))
    c_base = _to_c_profile(profile)
    c_out = _CInstrumentProfile()
    code = core.lib.dhadak_instrument_profile_with_overrides(
        ctypes.byref(c_base),
        eff_capo,
        int(_HANDEDNESS_TO_ENUM[eff_hand]),
        ctypes.byref(c_out),
    )
    core.check_status(
        code,
        context=(
            f"dhadak_instrument_profile_with_overrides(id={profile.profile_id}, "
            f"capo={eff_capo}, handedness={eff_hand})"
        ),
    )
    return _from_c_profile(c_out)
