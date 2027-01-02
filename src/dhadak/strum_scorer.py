"""Thin typed ctypes facade over the libtutorcore U4 bar-end strum scorer.

Strictly in-memory (48 kHz only): never writes raw PCM audio to disk.
"""

from __future__ import annotations

import ctypes
import threading
import weakref
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dhadak.audio_capture import (
    NATIVE_SAMPLE_RATE_HZ,
    LoopbackSource,
    _load_library,
    _to_c_float_buffer,
    _validate_uint,
)
from dhadak.dsp import (
    DSP_DEFAULT_HOP_MS,
    DSP_MAX_HOP_MS,
    DSP_MIN_HOP_MS,
    AbstainReason,
    SlotAbstainReason,
)
from dhadak.instrument_profile import (
    _INT32_MAX,
    MAX_PROFILE_ID_LEN,
    MAX_SCHEMA_VERSION_LEN,
    MAX_STRINGS,
    InstrumentProfile,
    _CInstrumentProfile,
    _require_finite_float,
    _require_strict_int,
    _to_c_profile,
)
from dhadak.telemetry_schema import (
    MAX_BAR_DURATION_MS,
    MAX_EXPECTED_SLOTS,
    MAX_LOOPBACK_OFFSET_MS,
    MAX_STROKE_EVENTS,
    MAX_TARGET_BPM,
    MAX_TUNING_OFFSET_CENTS,
    MAX_VOICINGS,
    MIN_TARGET_BPM,
    SWING_RATIO_MAX,
    SWING_RATIO_MIN,
    AccentLevel,
    DiagnosticTelemetryFrame,
    GestureType,
    StrokeArticulation,
    StrokeEvent,
    StrokeLabel,
    Subdivision,
    TimingDrift,
    TimingDriftLabel,
    _require_id_field,
)

MAX_EXERCISE_ID_LEN = 64
MAX_METER_LEN = 16
_UINT32_MAX = 0xFFFF_FFFF
_INT32_MIN = -0x8000_0000
_VALID_METER_DENS = frozenset({1, 2, 4, 8, 16, 32})


class _CChordVoicing(ctypes.Structure):
    """Exact ctypes mirror of dhadak_chord_voicing_t (392 bytes)."""

    _fields_ = [
        ("pitch_class_mask", ctypes.c_uint32),
        ("voicing_count", ctypes.c_uint32),
        ("frets", (ctypes.c_int32 * MAX_STRINGS) * MAX_VOICINGS),
    ]


class _CExpectedSlot(ctypes.Structure):
    """Exact ctypes mirror of dhadak_expected_slot_t (416 bytes)."""

    _fields_ = [
        ("beat_position", ctypes.c_double),
        ("subdivision", ctypes.c_int32),
        ("expected_direction", ctypes.c_int32),
        ("gesture", ctypes.c_int32),
        ("accent", ctypes.c_int32),
        ("chord", _CChordVoicing),
    ]


class _CStrumBarRequest(ctypes.Structure):
    """Exact ctypes mirror of dhadak_strum_bar_request_t (13848 bytes)."""

    _fields_ = [
        ("exercise_id", ctypes.c_char * MAX_EXERCISE_ID_LEN),
        ("bar_index", ctypes.c_uint32),
        ("meter_num", ctypes.c_uint32),
        ("meter_den", ctypes.c_uint32),
        ("hop_ms", ctypes.c_uint32),
        ("target_bpm", ctypes.c_double),
        ("swing_ratio", ctypes.c_double),
        ("bar_start_ms", ctypes.c_double),
        ("bar_duration_ms", ctypes.c_double),
        ("loopback_offset_ms", ctypes.c_double),
        ("loopback_source", ctypes.c_int32),
        ("has_prev_chord", ctypes.c_int32),
        ("tuning_offset_cents_max", ctypes.c_double),
        ("prev_chord", _CChordVoicing),
        ("expected_slot_count", ctypes.c_uint32),
        ("_reserved", ctypes.c_uint32),
        ("expected_slots", _CExpectedSlot * MAX_EXPECTED_SLOTS),
    ]


class _CTimingDrift(ctypes.Structure):
    """Exact ctypes mirror of dhadak_timing_drift_t (32 bytes)."""

    _fields_ = [
        ("mean_ms", ctypes.c_double),
        ("slope_ms_per_beat", ctypes.c_double),
        ("iqr_ms", ctypes.c_double),
        ("label", ctypes.c_int32),
        ("matched_count", ctypes.c_uint32),
    ]


class _CStrokeEvent(ctypes.Structure):
    """Exact ctypes mirror of dhadak_stroke_event_t (168 bytes)."""

    _fields_ = [
        ("slot", ctypes.c_uint32),
        ("expected", ctypes.c_int32),
        ("detected", ctypes.c_int32),
        ("accent_ok", ctypes.c_int32),
        ("dir_conf", ctypes.c_double),
        ("onset_err_ms", ctypes.c_double),
        ("rms_rel_db", ctypes.c_double),
        ("articulation", ctypes.c_int32),
        ("slot_abstain_reason", ctypes.c_int32),
        ("strings_missing_count", ctypes.c_uint32),
        ("extra_open_strings_count", ctypes.c_uint32),
        ("strings_missing", ctypes.c_uint32 * MAX_STRINGS),
        ("extra_open_strings", ctypes.c_uint32 * MAX_STRINGS),
        ("is_extra", ctypes.c_int32),
        ("_reserved", ctypes.c_uint32),
        ("onset_grid_ms", ctypes.c_double),
    ]


class _CTelemetryFrame(ctypes.Structure):
    """Exact ctypes mirror of dhadak_telemetry_frame_t (11040 bytes)."""

    _fields_ = [
        ("schema_version", ctypes.c_char * MAX_SCHEMA_VERSION_LEN),
        ("instrument_profile_id", ctypes.c_char * MAX_PROFILE_ID_LEN),
        ("exercise_id", ctypes.c_char * MAX_EXERCISE_ID_LEN),
        ("meter", ctypes.c_char * MAX_METER_LEN),
        ("bar_index", ctypes.c_uint32),
        ("capo_fret", ctypes.c_int32),
        ("target_bpm", ctypes.c_double),
        ("swing_ratio", ctypes.c_double),
        ("loopback_offset_ms", ctypes.c_double),
        ("loopback_source", ctypes.c_int32),
        ("clipping_flag", ctypes.c_int32),
        ("snr_db", ctypes.c_double),
        ("rt60_proxy_ms", ctypes.c_double),
        ("tuning_offset_cents_max", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("abstain_reason", ctypes.c_int32),
        ("has_chord_switch_delay", ctypes.c_int32),
        ("chord_switch_delay_ms", ctypes.c_double),
        ("timing_drift", _CTimingDrift),
        ("has_wrist_vision_summary", ctypes.c_int32),
        ("stroke_event_count", ctypes.c_uint32),
        ("stroke_events", _CStrokeEvent * MAX_STROKE_EVENTS),
    ]


@dataclass(frozen=True)
class ChordVoicing:
    """Expected chord pitch-class mask and optional valid fret voicings."""

    pitch_class_mask: int
    valid_voicings: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        mask = _require_strict_int(self.pitch_class_mask, "pitch_class_mask", 1, 0x0FFF)
        if len(self.valid_voicings) > MAX_VOICINGS:
            raise ValueError(
                f"valid_voicings length {len(self.valid_voicings)} exceeds {MAX_VOICINGS}"
            )
        parsed: list[tuple[int, ...]] = []
        for v_idx, voicing in enumerate(self.valid_voicings):
            if len(voicing) > MAX_STRINGS:
                raise ValueError(f"valid_voicings[{v_idx}] exceeds MAX_STRINGS ({MAX_STRINGS})")
            parsed.append(
                tuple(
                    _require_strict_int(f, f"valid_voicings[{v_idx}][{s}]", -1, 127)
                    for s, f in enumerate(voicing)
                )
            )
        object.__setattr__(self, "pitch_class_mask", mask)
        object.__setattr__(self, "valid_voicings", tuple(parsed))


@dataclass(frozen=True)
class ExpectedSlot:
    """Expected beat-grid slot specification inside one bar."""

    beat_position: float
    chord: ChordVoicing
    subdivision: Subdivision = Subdivision.QUARTER
    expected_direction: StrokeLabel = StrokeLabel.DOWN
    gesture: GestureType = GestureType.STRUM
    accent: AccentLevel = AccentLevel.NORMAL

    def __post_init__(self) -> None:
        beat = _require_finite_float(self.beat_position, "beat_position")
        if beat < 0.0:
            raise ValueError(f"beat_position must be >= 0, got {beat}")
        if not isinstance(self.chord, ChordVoicing):
            raise TypeError(f"chord must be a ChordVoicing, got {type(self.chord).__name__}")
        object.__setattr__(self, "beat_position", beat)
        object.__setattr__(self, "subdivision", Subdivision(self.subdivision))
        object.__setattr__(self, "expected_direction", StrokeLabel(self.expected_direction))
        object.__setattr__(self, "gesture", GestureType(self.gesture))
        object.__setattr__(self, "accent", AccentLevel(self.accent))


@dataclass(frozen=True)
class StrumBarRequest:
    """Input metadata and expected beat-grid slots for scoring one bar."""

    exercise_id: str
    bar_index: int
    meter_num: int
    meter_den: int
    target_bpm: float
    bar_start_ms: float
    bar_duration_ms: float
    expected_slots: tuple[ExpectedSlot, ...]
    hop_ms: int = DSP_DEFAULT_HOP_MS
    swing_ratio: float = 0.50
    loopback_offset_ms: float = 0.0
    loopback_source: LoopbackSource = LoopbackSource.CHIRP_SAFE_DB
    tuning_offset_cents_max: float = 0.0
    prev_chord: ChordVoicing | None = None

    def __post_init__(self) -> None:
        ex_id = _require_id_field(self.exercise_id, "exercise_id")
        bar_idx = _require_strict_int(self.bar_index, "bar_index", 0, _UINT32_MAX)
        m_num = _require_strict_int(self.meter_num, "meter_num", 1, 32)
        m_den = _require_strict_int(self.meter_den, "meter_den", 1, 32)
        if m_den not in _VALID_METER_DENS:
            raise ValueError(f"meter_den must be one of {sorted(_VALID_METER_DENS)}, got {m_den}")
        hop = _require_strict_int(self.hop_ms, "hop_ms", DSP_MIN_HOP_MS, DSP_MAX_HOP_MS)
        bpm = _require_finite_float(self.target_bpm, "target_bpm")
        if not (MIN_TARGET_BPM <= bpm <= MAX_TARGET_BPM):
            raise ValueError(
                f"target_bpm must be in [{MIN_TARGET_BPM}, {MAX_TARGET_BPM}], got {bpm}"
            )
        swing = _require_finite_float(self.swing_ratio, "swing_ratio")
        if not (SWING_RATIO_MIN <= swing <= SWING_RATIO_MAX):
            raise ValueError(
                f"swing_ratio must be in [{SWING_RATIO_MIN}, {SWING_RATIO_MAX}], got {swing}"
            )
        start = _require_finite_float(self.bar_start_ms, "bar_start_ms")
        dur = _require_finite_float(self.bar_duration_ms, "bar_duration_ms")
        if start < 0.0:
            raise ValueError(f"bar_start_ms must be >= 0, got {start}")
        if not (0.0 < dur <= MAX_BAR_DURATION_MS):
            raise ValueError(f"bar_duration_ms must be in (0, {MAX_BAR_DURATION_MS}], got {dur}")
        loop_ms = _require_finite_float(self.loopback_offset_ms, "loopback_offset_ms")
        if not (0.0 <= loop_ms <= MAX_LOOPBACK_OFFSET_MS):
            raise ValueError(
                f"loopback_offset_ms must be in [0, {MAX_LOOPBACK_OFFSET_MS}], got {loop_ms}"
            )
        cents = _require_finite_float(self.tuning_offset_cents_max, "tuning_offset_cents_max")
        if not (0.0 <= cents <= MAX_TUNING_OFFSET_CENTS):
            raise ValueError(
                f"tuning_offset_cents_max must be in [0, {MAX_TUNING_OFFSET_CENTS}], got {cents}"
            )
        if not (1 <= len(self.expected_slots) <= MAX_EXPECTED_SLOTS):
            raise ValueError(
                f"expected_slots length must be in [1, {MAX_EXPECTED_SLOTS}], "
                f"got {len(self.expected_slots)}"
            )
        if self.prev_chord is not None and not isinstance(self.prev_chord, ChordVoicing):
            raise TypeError(
                f"prev_chord must be a ChordVoicing or None, got {type(self.prev_chord).__name__}"
            )
        object.__setattr__(self, "exercise_id", ex_id)
        object.__setattr__(self, "bar_index", bar_idx)
        object.__setattr__(self, "meter_num", m_num)
        object.__setattr__(self, "meter_den", m_den)
        object.__setattr__(self, "hop_ms", hop)
        object.__setattr__(self, "target_bpm", bpm)
        object.__setattr__(self, "swing_ratio", swing)
        object.__setattr__(self, "bar_start_ms", start)
        object.__setattr__(self, "bar_duration_ms", dur)
        object.__setattr__(self, "loopback_offset_ms", loop_ms)
        object.__setattr__(self, "loopback_source", LoopbackSource(self.loopback_source))
        object.__setattr__(self, "tuning_offset_cents_max", cents)
        object.__setattr__(self, "expected_slots", tuple(self.expected_slots))


def _pc_mask(frets: tuple[int, ...], tuning: tuple[int, ...] = (40, 45, 50, 55, 59, 64)) -> int:
    mask = 0
    for midi, fret in zip(tuning, frets, strict=True):
        if fret >= 0:
            mask |= 1 << ((midi + fret) % 12)
    return mask


OPEN_GUITAR_CHORD_VOICINGS: dict[str, ChordVoicing] = {
    "Em": ChordVoicing(_pc_mask((0, 2, 2, 0, 0, 0)), ((0, 2, 2, 0, 0, 0),)),
    "G": ChordVoicing(
        _pc_mask((3, 2, 0, 0, 0, 3)),
        ((3, 2, 0, 0, 0, 3), (3, 2, 0, 0, 3, 3)),
    ),
    "C": ChordVoicing(_pc_mask((-1, 3, 2, 0, 1, 0)), ((-1, 3, 2, 0, 1, 0),)),
    "D": ChordVoicing(_pc_mask((-1, -1, 0, 2, 3, 2)), ((-1, -1, 0, 2, 3, 2),)),
    "Am": ChordVoicing(_pc_mask((-1, 0, 2, 2, 1, 0)), ((-1, 0, 2, 2, 1, 0),)),
    "A": ChordVoicing(_pc_mask((-1, 0, 2, 2, 2, 0)), ((-1, 0, 2, 2, 2, 0),)),
    "E": ChordVoicing(_pc_mask((0, 2, 2, 1, 0, 0)), ((0, 2, 2, 1, 0, 0),)),
}

_BOUND_STRUM_LIBS: weakref.WeakSet[Any] = weakref.WeakSet()
_BIND_STRUM_LOCK = threading.Lock()


def _bind_strum_signatures(core: Any) -> Any:
    with _BIND_STRUM_LOCK:
        if core not in _BOUND_STRUM_LIBS:
            lib = core.lib
            lib.dhadak_strum_score_bar.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.POINTER(_CInstrumentProfile),
                ctypes.POINTER(_CStrumBarRequest),
                ctypes.POINTER(_CTelemetryFrame),
            ]
            lib.dhadak_strum_score_bar.restype = ctypes.c_int

            for fn_name in (
                "dhadak_loopback_source_name",
                "dhadak_abstain_reason_name",
                "dhadak_slot_abstain_reason_name",
                "dhadak_timing_drift_label_name",
                "dhadak_stroke_label_name",
                "dhadak_stroke_articulation_name",
            ):
                fn = getattr(lib, fn_name)
                fn.argtypes = [ctypes.c_int32]
                fn.restype = ctypes.c_char_p
            _BOUND_STRUM_LIBS.add(core)
    return core


def _fill_c_chord(c_chord: _CChordVoicing, chord: ChordVoicing) -> None:
    c_chord.pitch_class_mask = chord.pitch_class_mask
    c_chord.voicing_count = len(chord.valid_voicings)
    for v_idx, voicing in enumerate(chord.valid_voicings):
        for s_idx, fret in enumerate(voicing):
            c_chord.frets[v_idx][s_idx] = fret


def _validate_chord_for_profile(
    chord: ChordVoicing, profile: InstrumentProfile, context: str
) -> None:
    expected = profile.string_count
    for v_idx, voicing in enumerate(chord.valid_voicings):
        if len(voicing) != expected:
            raise ValueError(
                f"{context}.valid_voicings[{v_idx}] length {len(voicing)} must match "
                f"profile '{profile.profile_id}' string_count ({expected})"
            )


def _to_c_request(request: StrumBarRequest, profile: InstrumentProfile) -> _CStrumBarRequest:
    if not isinstance(request, StrumBarRequest):
        raise TypeError(f"request must be a StrumBarRequest, got {type(request).__name__}")
    c_req = _CStrumBarRequest()
    c_req.exercise_id = request.exercise_id.encode("ascii")
    c_req.bar_index = request.bar_index
    c_req.meter_num = request.meter_num
    c_req.meter_den = request.meter_den
    c_req.hop_ms = request.hop_ms
    c_req.target_bpm = request.target_bpm
    c_req.swing_ratio = request.swing_ratio
    c_req.bar_start_ms = request.bar_start_ms
    c_req.bar_duration_ms = request.bar_duration_ms
    c_req.loopback_offset_ms = request.loopback_offset_ms
    c_req.loopback_source = int(request.loopback_source)
    c_req.tuning_offset_cents_max = request.tuning_offset_cents_max
    if request.prev_chord is not None:
        _validate_chord_for_profile(request.prev_chord, profile, "prev_chord")
        c_req.has_prev_chord = 1
        _fill_c_chord(c_req.prev_chord, request.prev_chord)
    c_req.expected_slot_count = len(request.expected_slots)
    for i, slot in enumerate(request.expected_slots):
        _validate_chord_for_profile(slot.chord, profile, f"expected_slots[{i}].chord")
        c_slot = c_req.expected_slots[i]
        c_slot.beat_position = slot.beat_position
        c_slot.subdivision = int(slot.subdivision)
        c_slot.expected_direction = int(slot.expected_direction)
        c_slot.gesture = int(slot.gesture)
        c_slot.accent = int(slot.accent)
        _fill_c_chord(c_slot.chord, slot.chord)
    return c_req


def _decode_c_str(struct_obj: ctypes.Structure, field_name: str, max_len: int) -> str:
    offset = getattr(type(struct_obj), field_name).offset
    raw = ctypes.string_at(ctypes.addressof(struct_obj) + offset, max_len)
    nul_idx = raw.find(b"\x00")
    if nul_idx < 0:
        raise ValueError(f"native telemetry field {field_name!r} is missing NUL terminator")
    return raw[:nul_idx].decode("ascii")


def _from_c_frame(c_frame: _CTelemetryFrame) -> DiagnosticTelemetryFrame:
    events: list[StrokeEvent] = []
    n_events = int(c_frame.stroke_event_count)
    if n_events > MAX_STROKE_EVENTS:
        raise ValueError(
            f"native telemetry stroke_event_count {n_events} exceeds "
            f"MAX_STROKE_EVENTS ({MAX_STROKE_EVENTS})"
        )
    for i in range(n_events):
        ev = c_frame.stroke_events[i]
        missing_count = int(ev.strings_missing_count)
        extra_count = int(ev.extra_open_strings_count)
        if missing_count > MAX_STRINGS:
            raise ValueError(
                f"native telemetry stroke_events[{i}].strings_missing_count {missing_count} "
                f"exceeds MAX_STRINGS ({MAX_STRINGS})"
            )
        if extra_count > MAX_STRINGS:
            raise ValueError(
                f"native telemetry stroke_events[{i}].extra_open_strings_count {extra_count} "
                f"exceeds MAX_STRINGS ({MAX_STRINGS})"
            )
        missing = tuple(int(ev.strings_missing[k]) for k in range(missing_count))
        extra_open = tuple(int(ev.extra_open_strings[k]) for k in range(extra_count))
        events.append(
            StrokeEvent(
                slot=int(ev.slot),
                expected=StrokeLabel(ev.expected),
                detected=StrokeLabel(ev.detected),
                dir_conf=float(ev.dir_conf),
                onset_err_ms=float(ev.onset_err_ms),
                rms_rel_db=float(ev.rms_rel_db),
                accent_ok=bool(ev.accent_ok),
                articulation=StrokeArticulation(ev.articulation),
                strings_missing=missing,
                extra_open_strings=extra_open,
                slot_abstain_reason=SlotAbstainReason(ev.slot_abstain_reason),
            )
        )
    drift = TimingDrift(
        mean_ms=float(c_frame.timing_drift.mean_ms),
        slope_ms_per_beat=float(c_frame.timing_drift.slope_ms_per_beat),
        iqr_ms=float(c_frame.timing_drift.iqr_ms),
        label=TimingDriftLabel(c_frame.timing_drift.label),
    )
    switch_delay = (
        float(c_frame.chord_switch_delay_ms) if c_frame.has_chord_switch_delay != 0 else None
    )
    return DiagnosticTelemetryFrame(
        schema_version=_decode_c_str(c_frame, "schema_version", MAX_SCHEMA_VERSION_LEN),
        instrument_profile_id=_decode_c_str(c_frame, "instrument_profile_id", MAX_PROFILE_ID_LEN),
        exercise_id=_decode_c_str(c_frame, "exercise_id", MAX_EXERCISE_ID_LEN),
        bar_index=int(c_frame.bar_index),
        meter=_decode_c_str(c_frame, "meter", MAX_METER_LEN),
        target_bpm=float(c_frame.target_bpm),
        swing_ratio=float(c_frame.swing_ratio),
        capo_fret=int(c_frame.capo_fret),
        loopback_offset_ms=float(c_frame.loopback_offset_ms),
        loopback_source=LoopbackSource(c_frame.loopback_source),
        snr_db=float(c_frame.snr_db),
        clipping_flag=bool(c_frame.clipping_flag),
        rt60_proxy_ms=float(c_frame.rt60_proxy_ms),
        tuning_offset_cents_max=float(c_frame.tuning_offset_cents_max),
        confidence=float(c_frame.confidence),
        abstain_reason=AbstainReason(c_frame.abstain_reason),
        timing_drift=drift,
        chord_switch_delay_ms=switch_delay,
        stroke_events=tuple(events),
        wrist_vision_summary=None,
    )


def score_strum_bar(
    samples: array | Sequence[float],
    profile: InstrumentProfile,
    request: StrumBarRequest,
    *,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> DiagnosticTelemetryFrame:
    """Score one bar of 48 kHz guitar strumming and return DiagnosticTelemetryFrame v1.1."""
    sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
    c_prof = _to_c_profile(profile)
    c_req = _to_c_request(request, profile)
    # Keep `_owner` bound across the C call so the ctypes buffer view stays valid.
    c_buf, _owner, count = _to_c_float_buffer(samples)
    c_out = _CTelemetryFrame()
    core = _bind_strum_signatures(_load_library(library_path))
    code = core.lib.dhadak_strum_score_bar(
        c_buf,
        count,
        sr,
        ctypes.byref(c_prof),
        ctypes.byref(c_req),
        ctypes.byref(c_out),
    )
    core.check_status(
        code,
        context=(
            f"dhadak_strum_score_bar(exercise={request.exercise_id}, bar={request.bar_index}, "
            f"samples={count}, sr={sr}, hop_ms={request.hop_ms}, "
            f"slots={len(request.expected_slots)})"
        ),
    )
    return _from_c_frame(c_out)


def score_strum_bar_json(
    samples: array | Sequence[float],
    profile: InstrumentProfile,
    request: StrumBarRequest,
    *,
    sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
    library_path: Path | None = None,
) -> str:
    """Score one bar and return strictly validated DiagnosticTelemetryFrame v1.1 JSON."""
    return score_strum_bar(
        samples,
        profile,
        request,
        sample_rate_hz=sample_rate_hz,
        library_path=library_path,
    ).to_json()


def _lookup_name(fn_name: str, code: int, library_path: Path | None) -> str | None:
    raw = _require_strict_int(code, f"{fn_name}.code", _INT32_MIN, _INT32_MAX)
    core = _bind_strum_signatures(_load_library(library_path))
    msg = getattr(core.lib, fn_name)(raw)
    return msg.decode("ascii") if msg is not None else None


def loopback_source_name(
    source: LoopbackSource | int, *, library_path: Path | None = None
) -> str | None:
    return _lookup_name("dhadak_loopback_source_name", source, library_path)


def abstain_reason_name(
    reason: AbstainReason | int, *, library_path: Path | None = None
) -> str | None:
    return _lookup_name("dhadak_abstain_reason_name", reason, library_path)


def slot_abstain_reason_name(
    reason: SlotAbstainReason | int, *, library_path: Path | None = None
) -> str | None:
    return _lookup_name("dhadak_slot_abstain_reason_name", reason, library_path)


def timing_drift_label_name(
    label: TimingDriftLabel | int, *, library_path: Path | None = None
) -> str | None:
    return _lookup_name("dhadak_timing_drift_label_name", label, library_path)


def stroke_label_name(label: StrokeLabel | int, *, library_path: Path | None = None) -> str | None:
    return _lookup_name("dhadak_stroke_label_name", label, library_path)


def stroke_articulation_name(
    articulation: StrokeArticulation | int, *, library_path: Path | None = None
) -> str | None:
    return _lookup_name("dhadak_stroke_articulation_name", articulation, library_path)
