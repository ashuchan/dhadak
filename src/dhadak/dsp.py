"""Thin typed ctypes facade over the libtutorcore U3 streaming DSP engine.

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
    _require_finite_float,
    _require_strict_int,
    _to_c_profile,
)

DSP_WINDOW_SIZE = 2048
DSP_MIN_HOP_MS = 20
DSP_DEFAULT_HOP_MS = 20
DSP_MAX_HOP_MS = 50
DSP_CHROMA_BINS = 12
DSP_STRING_CHECK_MIN_SAMPLES = 6000
DSP_CLICK_FILTER_TAPS = 48

_UINT32_MAX = 0xFFFF_FFFF
_INT32_MIN = -0x8000_0000


class AbstainReason(IntEnum):
    """Bar-level abstention reason codes matching ADR-0001 Appendix C."""

    NONE = 0
    SILENT = 1
    CLIPPING = 2
    LOW_SNR = 3
    HIGH_REVERB = 4
    DETUNED = 5
    WRONG_INSTRUMENT = 6
    AMP_COMPRESSED = 7
    BT_HFP_DEGRADED = 8
    LOW_CONFIDENCE = 9


class SlotAbstainReason(IntEnum):
    """Per-slot abstention reason codes matching ADR-0001 Appendix C."""

    NONE = 0
    SPEECH_BLEED = 1
    TRANSIENT_NOISE = 2
    SLOT_LOW_CONFIDENCE = 3


class Articulation(IntEnum):
    """String-by-string diagnostic articulation labels."""

    CLEAN = 0
    BUZZ = 1
    DEAD = 2
    ABSTAIN = 3


class _CHopFeatures(ctypes.Structure):
    """Exact ctypes mirror of dhadak_hop_features_t (200 bytes)."""

    _fields_ = [
        ("frame_index", ctypes.c_uint64),
        ("timestamp_ms", ctypes.c_double),
        ("rms_energy", ctypes.c_double),
        ("rms_dbfs", ctypes.c_double),
        ("peak_abs", ctypes.c_double),
        ("onset_strength", ctypes.c_double),
        ("spectral_flux", ctypes.c_double),
        ("spectral_centroid_hz", ctypes.c_double),
        ("spectral_tilt_db_oct", ctypes.c_double),
        ("harmonic_chroma", ctypes.c_double * DSP_CHROMA_BINS),
        ("decay_tau_ms_proxy", ctypes.c_double),
        ("rattle_energy_2_6khz", ctypes.c_double),
        ("snr_db_estimate", ctypes.c_double),
        ("is_clipped", ctypes.c_int32),
        ("is_onset", ctypes.c_int32),
    ]


class _CBarHealth(ctypes.Structure):
    """Exact ctypes mirror of dhadak_bar_health_t (56 bytes)."""

    _fields_ = [
        ("abstain_reason", ctypes.c_int32),
        ("clipping_flag", ctypes.c_int32),
        ("snr_db", ctypes.c_double),
        ("rms_dbfs", ctypes.c_double),
        ("peak_abs", ctypes.c_double),
        ("rt60_proxy_ms", ctypes.c_double),
        ("tuning_offset_cents_max", ctypes.c_double),
        ("confidence", ctypes.c_double),
    ]


class _CSlotHealth(ctypes.Structure):
    """Exact ctypes mirror of dhadak_slot_health_t (72 bytes)."""

    _fields_ = [
        ("slot_abstain_reason", ctypes.c_int32),
        ("hop_count", ctypes.c_uint32),
        ("slot_start_ms", ctypes.c_double),
        ("slot_end_ms", ctypes.c_double),
        ("rms_dbfs", ctypes.c_double),
        ("snr_db", ctypes.c_double),
        ("spectral_flatness", ctypes.c_double),
        ("speech_band_ratio", ctypes.c_double),
        ("chroma_stability", ctypes.c_double),
        ("confidence", ctypes.c_double),
    ]


class _CClickCancelStats(ctypes.Structure):
    """Exact ctypes mirror of dhadak_click_cancel_stats_t (24 bytes)."""

    _fields_ = [
        ("ref_energy_active", ctypes.c_int32),
        ("filter_applied", ctypes.c_int32),
        ("estimated_delay_ms", ctypes.c_double),
        ("estimated_reduction_db", ctypes.c_double),
    ]


class _CStringCheckResult(ctypes.Structure):
    """Exact ctypes mirror of dhadak_string_check_result_t (72 bytes)."""

    _fields_ = [
        ("classification", ctypes.c_int32),
        ("abstain_reason", ctypes.c_int32),
        ("expected_tau_ms", ctypes.c_double),
        ("measured_tau_ms", ctypes.c_double),
        ("decay_ratio", ctypes.c_double),
        ("rattle_ratio_2_6khz", ctypes.c_double),
        ("fundamental_salience", ctypes.c_double),
        ("upper_harmonic_ratio", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("matched_string_index", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class HopFeatures:
    """Features extracted for one 20-50 ms streaming DSP hop."""

    frame_index: int
    timestamp_ms: float
    rms_energy: float
    rms_dbfs: float
    peak_abs: float
    onset_strength: float
    spectral_flux: float
    spectral_centroid_hz: float
    spectral_tilt_db_oct: float
    harmonic_chroma: tuple[float, ...]
    decay_tau_ms_proxy: float
    rattle_energy_2_6khz: float
    snr_db_estimate: float
    is_clipped: bool
    is_onset: bool


@dataclass(frozen=True)
class BarHealthResult:
    """Bar-level audio health and abstention gate verdict."""

    abstain_reason: AbstainReason
    clipping_flag: bool
    snr_db: float
    rms_dbfs: float
    peak_abs: float
    rt60_proxy_ms: float
    tuning_offset_cents_max: float
    confidence: float


@dataclass(frozen=True)
class SlotHealthResult:
    """Per-slot bleed and transient-noise gate verdict."""

    slot_abstain_reason: SlotAbstainReason
    hop_count: int
    slot_start_ms: float
    slot_end_ms: float
    rms_dbfs: float
    snr_db: float
    spectral_flatness: float
    speech_band_ratio: float
    chroma_stability: float
    confidence: float


@dataclass(frozen=True)
class ClickCancelResult:
    """Output audio and diagnostics from linear reference click cancellation."""

    samples: array
    ref_energy_active: bool
    filter_applied: bool
    estimated_delay_ms: float
    estimated_reduction_db: float


@dataclass(frozen=True)
class StringCheckResult:
    """Diagnostic articulation result for a single plucked string."""

    classification: Articulation
    abstain_reason: AbstainReason
    expected_tau_ms: float
    measured_tau_ms: float
    decay_ratio: float
    rattle_ratio_2_6khz: float
    fundamental_salience: float
    upper_harmonic_ratio: float
    confidence: float
    matched_string_index: int = -1


_BOUND_DSP_LIBS: weakref.WeakSet[Any] = weakref.WeakSet()
_BIND_DSP_LOCK = threading.Lock()


def _bind_dsp_signatures(core: Any) -> Any:
    with _BIND_DSP_LOCK:
        if core not in _BOUND_DSP_LIBS:
            lib = core.lib
            c_float_p = ctypes.POINTER(ctypes.c_float)
            c_double_p = ctypes.POINTER(ctypes.c_double)
            c_size_p = ctypes.POINTER(ctypes.c_size_t)
            c_hop_p = ctypes.POINTER(_CHopFeatures)
            c_bar_p = ctypes.POINTER(_CBarHealth)
            c_slot_p = ctypes.POINTER(_CSlotHealth)
            c_click_p = ctypes.POINTER(_CClickCancelStats)
            c_str_p = ctypes.POINTER(_CStringCheckResult)
            c_prof_p = ctypes.POINTER(_CInstrumentProfile)

            lib.dhadak_dsp_expected_hop_count.argtypes = [ctypes.c_size_t, ctypes.c_uint32]
            lib.dhadak_dsp_expected_hop_count.restype = ctypes.c_size_t

            lib.dhadak_dsp_extract_features.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_uint32,
                c_hop_p,
                ctypes.c_size_t,
                c_size_p,
            ]
            lib.dhadak_dsp_extract_features.restype = ctypes.c_int

            lib.dhadak_dsp_detect_onsets.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_uint32,
                c_double_p,
                ctypes.c_size_t,
                c_size_p,
            ]
            lib.dhadak_dsp_detect_onsets.restype = ctypes.c_int

            lib.dhadak_dsp_evaluate_bar_health.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_double,
                c_bar_p,
            ]
            lib.dhadak_dsp_evaluate_bar_health.restype = ctypes.c_int

            lib.dhadak_dsp_evaluate_slot_health.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.c_double,
                c_slot_p,
            ]
            lib.dhadak_dsp_evaluate_slot_health.restype = ctypes.c_int

            lib.dhadak_dsp_cancel_clicks.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_int32,
                c_float_p,
                c_click_p,
            ]
            lib.dhadak_dsp_cancel_clicks.restype = ctypes.c_int

            lib.dhadak_dsp_check_string.argtypes = [
                c_float_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                c_prof_p,
                ctypes.c_int32,
                c_str_p,
            ]
            lib.dhadak_dsp_check_string.restype = ctypes.c_int

            for name in (
                "dhadak_abstain_reason_message",
                "dhadak_slot_abstain_reason_message",
                "dhadak_articulation_message",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_int32]
                fn.restype = ctypes.c_char_p

            _BOUND_DSP_LIBS.add(core)
    return core


def _validate_hop_ms(hop_ms: int) -> int:
    return _require_strict_int(hop_ms, "hop_ms", DSP_MIN_HOP_MS, DSP_MAX_HOP_MS)


def expected_hop_count(
    sample_count: int,
    hop_ms: int = DSP_DEFAULT_HOP_MS,
    *,
    library_path: Path | None = None,
) -> int:
    """Return the exact number of hops libtutorcore will emit for sample_count and hop_ms."""
    count = _require_strict_int(sample_count, "sample_count", 0, _INT32_MAX)
    hop = _validate_uint(hop_ms, "hop_ms", _UINT32_MAX)
    core = _bind_dsp_signatures(_load_library(library_path))
    return int(core.lib.dhadak_dsp_expected_hop_count(count, hop))


def extract_hop_features(
    samples: array | Sequence[float],
    *,
    hop_ms: int = DSP_DEFAULT_HOP_MS,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> tuple[HopFeatures, ...]:
    """Extract hop-level DSP features strictly in RAM at 48 kHz."""
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    hop = _validate_hop_ms(hop_ms)
    # Keep `_owner` bound across the C call so the ctypes buffer view stays valid.
    c_buf, _owner, count = _to_c_float_buffer(samples)
    core = _bind_dsp_signatures(_load_library(library_path))
    n_hops = int(core.lib.dhadak_dsp_expected_hop_count(count, hop))
    # Always pass a non-NULL buffer even when capacity is 0 so C++ validates uniformly.
    out_buf = (_CHopFeatures * n_hops)()
    out_count = ctypes.c_size_t(0)
    code = core.lib.dhadak_dsp_extract_features(
        c_buf,
        count,
        sr,
        hop,
        out_buf,
        n_hops,
        ctypes.byref(out_count),
    )
    core.check_status(
        code,
        context=f"dhadak_dsp_extract_features(count={count}, sr={sr}, hop_ms={hop})",
    )
    results: list[HopFeatures] = []
    for i in range(int(out_count.value)):
        item = out_buf[i]
        results.append(
            HopFeatures(
                frame_index=int(item.frame_index),
                timestamp_ms=float(item.timestamp_ms),
                rms_energy=float(item.rms_energy),
                rms_dbfs=float(item.rms_dbfs),
                peak_abs=float(item.peak_abs),
                onset_strength=float(item.onset_strength),
                spectral_flux=float(item.spectral_flux),
                spectral_centroid_hz=float(item.spectral_centroid_hz),
                spectral_tilt_db_oct=float(item.spectral_tilt_db_oct),
                harmonic_chroma=tuple(
                    float(item.harmonic_chroma[c]) for c in range(DSP_CHROMA_BINS)
                ),
                decay_tau_ms_proxy=float(item.decay_tau_ms_proxy),
                rattle_energy_2_6khz=float(item.rattle_energy_2_6khz),
                snr_db_estimate=float(item.snr_db_estimate),
                is_clipped=bool(item.is_clipped),
                is_onset=bool(item.is_onset),
            )
        )
    return tuple(results)


def detect_onsets(
    samples: array | Sequence[float],
    *,
    hop_ms: int = DSP_DEFAULT_HOP_MS,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> tuple[float, ...]:
    """Detect strum/note onset timestamps (ms) strictly in RAM at 48 kHz."""
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    hop = _validate_hop_ms(hop_ms)
    c_buf, _owner, count = _to_c_float_buffer(samples)
    core = _bind_dsp_signatures(_load_library(library_path))
    max_onsets = int(core.lib.dhadak_dsp_expected_hop_count(count, hop))
    out_buf = (ctypes.c_double * max_onsets)()
    out_count = ctypes.c_size_t(0)
    code = core.lib.dhadak_dsp_detect_onsets(
        c_buf,
        count,
        sr,
        hop,
        out_buf,
        max_onsets,
        ctypes.byref(out_count),
    )
    core.check_status(
        code,
        context=f"dhadak_dsp_detect_onsets(count={count}, sr={sr}, hop_ms={hop})",
    )
    return tuple(float(out_buf[i]) for i in range(int(out_count.value)))


def evaluate_bar_health(
    samples: array | Sequence[float],
    *,
    hop_ms: int = DSP_DEFAULT_HOP_MS,
    tuning_offset_cents_max: float = 0.0,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> BarHealthResult:
    """Evaluate bar-level health and emit ADR-0001 abstention reasons."""
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    hop = _validate_hop_ms(hop_ms)
    cents = _require_finite_float(tuning_offset_cents_max, "tuning_offset_cents_max")
    if cents < 0.0:
        raise ValueError(f"tuning_offset_cents_max must be >= 0, got {cents}")
    c_buf, _owner, count = _to_c_float_buffer(samples)
    core = _bind_dsp_signatures(_load_library(library_path))
    c_res = _CBarHealth()
    code = core.lib.dhadak_dsp_evaluate_bar_health(
        c_buf,
        count,
        sr,
        hop,
        cents,
        ctypes.byref(c_res),
    )
    core.check_status(
        code,
        context=f"dhadak_dsp_evaluate_bar_health(count={count}, sr={sr}, hop_ms={hop})",
    )
    return BarHealthResult(
        abstain_reason=AbstainReason(c_res.abstain_reason),
        clipping_flag=bool(c_res.clipping_flag),
        snr_db=float(c_res.snr_db),
        rms_dbfs=float(c_res.rms_dbfs),
        peak_abs=float(c_res.peak_abs),
        rt60_proxy_ms=float(c_res.rt60_proxy_ms),
        tuning_offset_cents_max=float(c_res.tuning_offset_cents_max),
        confidence=float(c_res.confidence),
    )


def evaluate_slot_health(
    samples: array | Sequence[float],
    slot_start_ms: float,
    slot_end_ms: float,
    *,
    hop_ms: int = DSP_DEFAULT_HOP_MS,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> SlotHealthResult:
    """Evaluate one beat-slot window [slot_start_ms, slot_end_ms) for bleed/noise."""
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    hop = _validate_hop_ms(hop_ms)
    start_ms = _require_finite_float(slot_start_ms, "slot_start_ms")
    end_ms = _require_finite_float(slot_end_ms, "slot_end_ms")
    if start_ms < 0.0 or end_ms <= start_ms:
        raise ValueError(f"slot bounds must satisfy 0 <= start < end, got ({start_ms}, {end_ms})")
    c_buf, _owner, count = _to_c_float_buffer(samples)
    core = _bind_dsp_signatures(_load_library(library_path))
    c_res = _CSlotHealth()
    code = core.lib.dhadak_dsp_evaluate_slot_health(
        c_buf,
        count,
        sr,
        hop,
        start_ms,
        end_ms,
        ctypes.byref(c_res),
    )
    core.check_status(
        code,
        context=(
            f"dhadak_dsp_evaluate_slot_health(count={count}, sr={sr}, slot=[{start_ms}, {end_ms}))"
        ),
    )
    return SlotHealthResult(
        slot_abstain_reason=SlotAbstainReason(c_res.slot_abstain_reason),
        hop_count=int(c_res.hop_count),
        slot_start_ms=float(c_res.slot_start_ms),
        slot_end_ms=float(c_res.slot_end_ms),
        rms_dbfs=float(c_res.rms_dbfs),
        snr_db=float(c_res.snr_db),
        spectral_flatness=float(c_res.spectral_flatness),
        speech_band_ratio=float(c_res.speech_band_ratio),
        chroma_stability=float(c_res.chroma_stability),
        confidence=float(c_res.confidence),
    )


def cancel_clicks(
    mic_samples: array | Sequence[float],
    ref_samples: array | Sequence[float],
    *,
    delay_samples: int = -1,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> ClickCancelResult:
    """Apply deterministic linear FIR metronome click cancellation driven by RB_REF."""
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    delay = _require_strict_int(delay_samples, "delay_samples", -1, _INT32_MAX)
    mic_buf, _mic_owner, mic_count = _to_c_float_buffer(mic_samples)
    ref_buf, _ref_owner, ref_count = _to_c_float_buffer(ref_samples)
    out = array("f", [0.0]) * mic_count
    c_out = (ctypes.c_float * mic_count).from_buffer(out) if mic_count > 0 else None
    c_stats = _CClickCancelStats()

    core = _bind_dsp_signatures(_load_library(library_path))
    code = core.lib.dhadak_dsp_cancel_clicks(
        mic_buf,
        mic_count,
        ref_buf,
        ref_count,
        sr,
        delay,
        c_out,
        ctypes.byref(c_stats),
    )
    del c_out
    core.check_status(
        code,
        context=f"dhadak_dsp_cancel_clicks(mic={mic_count}, ref={ref_count}, delay={delay})",
    )
    return ClickCancelResult(
        samples=out,
        ref_energy_active=bool(c_stats.ref_energy_active),
        filter_applied=bool(c_stats.filter_applied),
        estimated_delay_ms=float(c_stats.estimated_delay_ms),
        estimated_reduction_db=float(c_stats.estimated_reduction_db),
    )


def check_string(
    samples: array | Sequence[float],
    profile: InstrumentProfile,
    string_index: int = -1,
    *,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> StringCheckResult:
    """Classify one plucked string as CLEAN, BUZZ, DEAD, or ABSTAIN.

    Pass `string_index=-1` (default) to auto-match the nearest sounding string.
    """
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    if not isinstance(profile, InstrumentProfile):
        raise TypeError(f"profile must be an InstrumentProfile, got {type(profile).__name__}")
    idx = _require_strict_int(string_index, "string_index", -1, profile.string_count - 1)
    c_buf, _owner, count = _to_c_float_buffer(samples)
    c_prof = _to_c_profile(profile)
    c_res = _CStringCheckResult()

    core = _bind_dsp_signatures(_load_library(library_path))
    code = core.lib.dhadak_dsp_check_string(
        c_buf,
        count,
        sr,
        ctypes.byref(c_prof),
        idx,
        ctypes.byref(c_res),
    )
    core.check_status(
        code,
        context=f"dhadak_dsp_check_string(count={count}, id={profile.profile_id}, idx={idx})",
    )
    return StringCheckResult(
        classification=Articulation(c_res.classification),
        abstain_reason=AbstainReason(c_res.abstain_reason),
        expected_tau_ms=float(c_res.expected_tau_ms),
        measured_tau_ms=float(c_res.measured_tau_ms),
        decay_ratio=float(c_res.decay_ratio),
        rattle_ratio_2_6khz=float(c_res.rattle_ratio_2_6khz),
        fundamental_salience=float(c_res.fundamental_salience),
        upper_harmonic_ratio=float(c_res.upper_harmonic_ratio),
        confidence=float(c_res.confidence),
        matched_string_index=int(c_res.matched_string_index),
    )


def _decode_message(fn_name: str, code: int, library_path: Path | None) -> str:
    raw = _require_strict_int(code, "code", _INT32_MIN, _INT32_MAX)
    core = _bind_dsp_signatures(_load_library(library_path))
    msg = getattr(core.lib, fn_name)(raw)
    return msg.decode("utf-8", errors="replace") if msg else ""


def abstain_reason_message(
    reason: AbstainReason | int,
    *,
    library_path: Path | None = None,
) -> str:
    """Return human-readable message for a bar-level AbstainReason code."""
    return _decode_message("dhadak_abstain_reason_message", reason, library_path)


def slot_abstain_reason_message(
    reason: SlotAbstainReason | int,
    *,
    library_path: Path | None = None,
) -> str:
    """Return human-readable message for a SlotAbstainReason code."""
    return _decode_message("dhadak_slot_abstain_reason_message", reason, library_path)


def articulation_message(
    articulation: Articulation | int,
    *,
    library_path: Path | None = None,
) -> str:
    """Return human-readable message for an Articulation code."""
    return _decode_message("dhadak_articulation_message", articulation, library_path)
