"""Thin typed ctypes facade over the libtutorcore missing-fundamental tuner engine.

Strictly in-memory (48 kHz only): never writes raw PCM audio to disk.
"""

from __future__ import annotations

import ctypes
import threading
import weakref
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from dhadak.audio_capture import (
    NATIVE_SAMPLE_RATE_HZ,
    _load_library,
    _to_c_float_buffer,
    _validate_uint,
)
from dhadak.instrument_profile import (
    _INT32_MAX,
    InstrumentProfile,
    _CInstrumentProfile,
    _require_strict_int,
    _to_c_profile,
)

TUNER_MIN_SAMPLES = 3072
TUNER_IN_TUNE_CENTS = 5.0
TUNER_DETUNED_CENTS = 20.0
_UINT32_MAX = 0xFFFF_FFFF
_INT32_MIN = -0x8000_0000


class TunerStatus(IntEnum):
    """Tuning verdict codes matching dhadak_tuner_status_t."""

    IN_TUNE = 0
    FLAT = 1
    SHARP = 2
    DETUNED = 3
    ABSTAIN = 4


class TunerAbstainReason(IntEnum):
    """Abstention reason codes matching dhadak_tuner_abstain_reason_t."""

    NONE = 0
    SILENT = 1
    LOW_CONFIDENCE = 2


class _CTuneResult(ctypes.Structure):
    """Exact ctypes mirror of dhadak_tune_result_t (72 bytes)."""

    _fields_ = [
        ("status", ctypes.c_int32),
        ("abstain_reason", ctypes.c_int32),
        ("has_pitch", ctypes.c_int32),
        ("matched_string_index", ctypes.c_int32),
        ("target_midi", ctypes.c_int32),
        ("is_detuned", ctypes.c_int32),
        ("target_freq_hz", ctypes.c_double),
        ("detected_freq_hz", ctypes.c_double),
        ("cents_offset", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("fundamental_salience", ctypes.c_double),
        ("harmonic_salience", ctypes.c_double),
    ]


@dataclass(frozen=True)
class TuneResult:
    """Result of evaluating one monophonic buffer against an InstrumentProfile."""

    status: TunerStatus
    abstain_reason: TunerAbstainReason
    has_pitch: bool
    matched_string_index: int | None
    target_midi: int | None
    target_freq_hz: float | None
    detected_freq_hz: float | None
    cents_offset: float | None
    confidence: float
    fundamental_salience: float
    harmonic_salience: float
    is_detuned: bool


_BOUND_TUNER_LIBS: weakref.WeakSet[Any] = weakref.WeakSet()
_BIND_TUNER_LOCK = threading.Lock()


def _bind_tuner_signatures(core: Any) -> Any:
    with _BIND_TUNER_LOCK:
        if core not in _BOUND_TUNER_LIBS:
            lib = core.lib
            c_float_p = ctypes.POINTER(ctypes.c_float)
            c_double_p = ctypes.POINTER(ctypes.c_double)
            c_profile_p = ctypes.POINTER(_CInstrumentProfile)
            c_result_p = ctypes.POINTER(_CTuneResult)

            lib.dhadak_tuner_detect_pitch.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                c_double_p,
                c_double_p,
            ]
            lib.dhadak_tuner_detect_pitch.restype = ctypes.c_int

            lib.dhadak_tuner_evaluate.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                c_profile_p,
                ctypes.c_int32,
                c_result_p,
            ]
            lib.dhadak_tuner_evaluate.restype = ctypes.c_int

            lib.dhadak_tuner_status_message.argtypes = [ctypes.c_int32]
            lib.dhadak_tuner_status_message.restype = ctypes.c_char_p

            _BOUND_TUNER_LIBS.add(core)
    return core


def detect_pitch(
    samples: array | Sequence[float],
    *,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> tuple[float | None, float]:
    """Detect monophonic fundamental frequency (Hz) and confidence strictly in RAM.

    Returns `(None, 0.0)` when the engine abstains on silence or low-confidence noise.
    """
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    # Keep `_owner` bound across the C call so the ctypes buffer view stays valid.
    c_buf, _owner, count = _to_c_float_buffer(samples)
    core = _bind_tuner_signatures(_load_library(library_path))
    out_freq = ctypes.c_double(0.0)
    out_conf = ctypes.c_double(0.0)
    code = core.lib.dhadak_tuner_detect_pitch(
        c_buf,
        count,
        sr,
        ctypes.byref(out_freq),
        ctypes.byref(out_conf),
    )
    core.check_status(
        code,
        context=f"dhadak_tuner_detect_pitch(count={count}, sample_rate_hz={sr})",
    )
    if out_freq.value == 0.0:
        return (None, 0.0)
    return (float(out_freq.value), float(out_conf.value))


def evaluate_tuning(
    samples: array | Sequence[float],
    profile: InstrumentProfile,
    *,
    string_index: int | None = None,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> TuneResult:
    """Evaluate a monophonic pluck buffer against an InstrumentProfile v1.

    Pass `string_index=None` (default) to auto-match the nearest sounding string.
    """
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    if not isinstance(profile, InstrumentProfile):
        raise TypeError(f"profile must be an InstrumentProfile, got {type(profile).__name__}")
    target_idx = (
        -1
        if string_index is None
        else _require_strict_int(string_index, "string_index", -1, profile.string_count - 1)
    )
    # Keep `_owner` bound across the C call so the ctypes buffer view stays valid.
    c_buf, _owner, count = _to_c_float_buffer(samples)
    c_prof = _to_c_profile(profile)
    c_result = _CTuneResult()

    core = _bind_tuner_signatures(_load_library(library_path))
    code = core.lib.dhadak_tuner_evaluate(
        c_buf,
        count,
        sr,
        ctypes.byref(c_prof),
        target_idx,
        ctypes.byref(c_result),
    )
    core.check_status(
        code,
        context=(
            f"dhadak_tuner_evaluate(count={count}, sample_rate_hz={sr}, "
            f"id={profile.profile_id}, capo={profile.capo_fret}, string_index={target_idx})"
        ),
    )

    status = TunerStatus(c_result.status)
    reason = TunerAbstainReason(c_result.abstain_reason)
    if status == TunerStatus.ABSTAIN:
        return TuneResult(
            status=status,
            abstain_reason=reason,
            has_pitch=False,
            matched_string_index=None,
            target_midi=None,
            target_freq_hz=None,
            detected_freq_hz=None,
            cents_offset=None,
            confidence=0.0,
            fundamental_salience=0.0,
            harmonic_salience=0.0,
            is_detuned=False,
        )
    return TuneResult(
        status=status,
        abstain_reason=reason,
        has_pitch=bool(c_result.has_pitch),
        matched_string_index=int(c_result.matched_string_index),
        target_midi=int(c_result.target_midi),
        target_freq_hz=float(c_result.target_freq_hz),
        detected_freq_hz=float(c_result.detected_freq_hz),
        cents_offset=float(c_result.cents_offset),
        confidence=float(c_result.confidence),
        fundamental_salience=float(c_result.fundamental_salience),
        harmonic_salience=float(c_result.harmonic_salience),
        is_detuned=bool(c_result.is_detuned),
    )


def tuner_status_message(
    status: TunerStatus | int,
    *,
    library_path: Path | None = None,
) -> str:
    """Return the human-readable status message for a TunerStatus code."""
    raw = _require_strict_int(status, "status", _INT32_MIN, _INT32_MAX)
    core = _bind_tuner_signatures(_load_library(library_path))
    msg = core.lib.dhadak_tuner_status_message(raw)
    return msg.decode("utf-8", errors="replace") if msg else ""
