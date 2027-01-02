"""Thread-safe volatile-RAM PracticeSession orchestrating U1-U7 and feedback logging.

Never writes raw PCM audio to disk. Mutable float32 `array('f')` scratch buffers are
zero-wiped via `ctypes.memset` in `finally`; immutable CPython `bytes`/`str` objects
created by upstream transport decoding cannot be zeroed and have references dropped
immediately.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import secrets
import threading
from array import array
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from dhadak.audio_capture import (
    DEFAULT_RING_CAPACITY,
    NATIVE_SAMPLE_RATE_HZ,
    AudioCaptureSession,
    DhadakAudioError,
    DhadakStatus,
)
from dhadak.coach_renderer import CoachCandidateProvider, CoachRenderer, RenderedCoaching
from dhadak.diagnosis_aggregator import (
    MAX_WINDOW_BARS,
    AggregatorConfig,
    FactualAnchors,
    FaultKind,
    aggregate_diagnosis,
)
from dhadak.drill_catalog import load_starter_drills
from dhadak.dsp import (
    DSP_STRING_CHECK_MIN_SAMPLES,
    DSP_WINDOW_SIZE,
    AbstainReason,
    Articulation,
    SlotAbstainReason,
    check_string,
)
from dhadak.feedback_log import FeedbackEntry, FeedbackLogger, bucket_snr_db
from dhadak.instrument_profile import (
    InstrumentProfile,
    _require_finite_float,
    _require_strict_int,
    get_seed_profile,
)
from dhadak.pedagogy_policy import (
    DrillGraph,
    LadderAction,
    LadderState,
    PolicyConfig,
    PolicyDirective,
    _compute_directive_id,
    evaluate_policy,
    initial_ladder_state,
)
from dhadak.playability_validator import event_to_chord_voicing
from dhadak.practice_view_models import (
    build_beat_pulse_vm,
    build_chord_diagram_vm,
    build_coach_card_vm,
    build_feedback_vm,
    build_string_check_vm,
    build_strum_hit_strip_vm,
    build_tuner_bar_vm,
    safe_drill_title,
)
from dhadak.strum_scorer import ChordVoicing, ExpectedSlot, StrumBarRequest, score_strum_bar
from dhadak.tab_json_schema import TabEvent, TabLesson
from dhadak.telemetry_schema import (
    MAX_BAR_DURATION_MS,
    MIN_TARGET_BPM,
    AccentLevel,
    DiagnosticTelemetryFrame,
    GestureType,
    StrokeArticulation,
    StrokeLabel,
    Subdivision,
    TimingDriftLabel,
    _require_bool,
    _require_str_choice,
)
from dhadak.tuner import TUNER_MIN_SAMPLES, TuneResult, evaluate_tuning

ALLOWED_PRACTICE_PROFILE_IDS = ("guitar_steel_standard", "guitar_classical_nylon")
MIN_CAPO_FRET = 0
MAX_CAPO_FRET = 7
MAX_AUDIO_SECONDS = 20.0
MAX_AUDIO_SAMPLES = NATIVE_SAMPLE_RATE_HZ * 20
MIN_BAR_AUDIO_SAMPLES = DSP_WINDOW_SIZE

_LOGGER = logging.getLogger(__name__)
_ALLOWED_HANDEDNESS = frozenset({"right", "left"})
_ACCENT_TO_ENUM = {
    "strong": AccentLevel.STRONG,
    "normal": AccentLevel.NORMAL,
    "light": AccentLevel.LIGHT,
    "ghost": AccentLevel.GHOST,
}


class SessionConflictError(RuntimeError):
    """Raised when an action conflicts with current session state (mapped to HTTP 409)."""


def _zero_wipe_f32_array(buf: array) -> None:
    if len(buf) > 0:
        addr, count = buf.buffer_info()
        ctypes.memset(addr, 0, count * buf.itemsize)


def _drill_seed(lesson_id: str) -> int:
    return int.from_bytes(hashlib.sha256(lesson_id.encode("utf-8")).digest()[:4], "big")


def _copy_valid_pcm(
    samples: array | Sequence[float],
    *,
    sample_rate_hz: int,
    min_samples: int,
) -> array:
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise TypeError(
            f"sample_rate_hz must be an int (not bool), got {type(sample_rate_hz).__name__}"
        )
    if sample_rate_hz != NATIVE_SAMPLE_RATE_HZ:
        raise ValueError(f"sample_rate_hz must be {NATIVE_SAMPLE_RATE_HZ}, got {sample_rate_hz}")
    if isinstance(samples, (str, bytes, bytearray)):
        raise TypeError(f"samples must be a float array or sequence, got {type(samples).__name__}")
    if isinstance(samples, array):
        if samples.typecode != "f":
            raise TypeError(f"samples array must have typecode 'f', got {samples.typecode!r}")
        if not (min_samples <= len(samples) <= MAX_AUDIO_SAMPLES):
            raise ValueError(
                f"sample count {len(samples)} must be in [{min_samples}, {MAX_AUDIO_SAMPLES}]"
            )
        buf = array("f", samples)
    else:
        if not (min_samples <= len(samples) <= MAX_AUDIO_SAMPLES):
            raise ValueError(
                f"sample count {len(samples)} must be in [{min_samples}, {MAX_AUDIO_SAMPLES}]"
            )
        buf = array("f")
        try:
            for item in samples:
                buf.append(_require_finite_float(item, "sample"))
        except Exception:
            _zero_wipe_f32_array(buf)
            raise
    # C-level float64 sum catches all float32 NaN/inf without overflow (960k * FLT_MAX << DBL_MAX).
    if not math.isfinite(sum(buf)):
        _zero_wipe_f32_array(buf)
        raise ValueError("samples must contain only finite float32 values")
    return buf


def _prerequisite_closure(graph: DrillGraph, exercise_id: str) -> frozenset[str]:
    root = graph.get_lesson(exercise_id)
    needed: set[str] = set()
    stack = list(root.prerequisites)
    while stack:
        pid = stack.pop()
        if pid in needed:
            continue
        needed.add(pid)
        stack.extend(graph.get_lesson(pid).prerequisites)
    return frozenset(needed)


def resolve_voicing_profile_id(
    lesson: TabLesson,
    profile: InstrumentProfile,
    *,
    library_path: Path | None = None,
) -> str:
    """Resolve the lesson voicing key matching `profile`, failing closed on tuning mismatch."""
    if profile.profile_id in lesson.instrument_profile_ids:
        return profile.profile_id
    fallback_id = lesson.instrument_profile_ids[0]
    fallback = get_seed_profile(fallback_id, library_path=library_path)
    if fallback.string_count != profile.string_count or fallback.midi_tuning != profile.midi_tuning:
        raise ValueError(
            f"profile {profile.profile_id!r} tuning does not match lesson {lesson.lesson_id!r} "
            f"fallback profile {fallback_id!r}"
        )
    return fallback_id


def _beat_slot_to_position_and_subdivision(
    beat_slot: str,
    meter_num: int,
) -> tuple[Decimal, float, Subdivision]:
    beat_dec = Decimal(beat_slot) - Decimal(1)
    if not (Decimal(0) <= beat_dec < Decimal(meter_num)):
        raise ValueError(f"beat_slot {beat_slot!r} outside meter numerator {meter_num}")
    frac_dec = beat_dec - Decimal(int(beat_dec))
    if frac_dec == Decimal(0):
        subdiv = Subdivision.QUARTER
    elif abs(frac_dec - Decimal("0.5")) < Decimal("0.001"):
        subdiv = Subdivision.EIGHTH
    elif abs(frac_dec - Decimal("0.25")) < Decimal("0.001") or abs(
        frac_dec - Decimal("0.75")
    ) < Decimal("0.001"):
        subdiv = Subdivision.SIXTEENTH
    else:
        subdiv = Subdivision.TRIPLET
    return (beat_dec, float(beat_dec), subdiv)


def _expected_grid_ms(
    beat_pos: float,
    subdiv: Subdivision,
    current_bpm: float,
    swing_ratio: float,
) -> float:
    beat_dur_ms = 60_000.0 / current_bpm
    whole = float(int(beat_pos + 1e-9))
    frac = max(0.0, beat_pos - whole)
    eff_frac = frac
    if subdiv == Subdivision.EIGHTH and abs(frac - 0.5) < 1e-3:
        eff_frac = swing_ratio
    elif subdiv == Subdivision.SIXTEENTH:
        if abs(frac - 0.25) < 1e-3:
            eff_frac = 0.5 * swing_ratio
        elif abs(frac - 0.75) < 1e-3:
            eff_frac = 0.5 + 0.5 * swing_ratio
    return (whole + eff_frac) * beat_dur_ms


def _lesson_uses_open_shapes_below_capo(
    lesson: TabLesson,
    voicing_profile_id: str,
    capo_fret: int,
) -> bool:
    if capo_fret == 0:
        return False
    return any(
        0 <= fret < capo_fret
        for ev in lesson.events
        if ev.pitch_class_set
        for voicing in ev.voicings_for(voicing_profile_id)
        for fret in voicing
    )


def _convert_event_voicing(
    event: TabEvent,
    voicing_profile_id: str,
    profile: InstrumentProfile,
    *,
    transpose_open_shapes: bool | None = None,
) -> ChordVoicing:
    raw_voicings = event.voicings_for(voicing_profile_id)
    has_below_capo = (
        any(0 <= fret < profile.capo_fret for voicing in raw_voicings for fret in voicing)
        if transpose_open_shapes is None
        else transpose_open_shapes
    )
    if profile.capo_fret == 0 or not has_below_capo:
        voicing = event_to_chord_voicing(event, voicing_profile_id, capo_fret=profile.capo_fret)
    else:
        base = event_to_chord_voicing(event, voicing_profile_id, capo_fret=0)
        shift = profile.capo_fret % 12
        shifted_mask = sum(
            1 << ((pc + shift) % 12) for pc in range(12) if (base.pitch_class_mask >> pc) & 1
        )
        voicing = ChordVoicing(shifted_mask, base.valid_voicings)

    for rel_voicing in voicing.valid_voicings:
        for fret in rel_voicing:
            if fret >= 0 and fret + profile.capo_fret > profile.fret_range[1]:
                raise ValueError(
                    f"voicing fret {fret} (+ capo {profile.capo_fret}) exceeds profile "
                    f"{profile.profile_id!r} max fret {profile.fret_range[1]}"
                )
    return voicing


def _gesture_to_slot_enums(event: TabEvent) -> tuple[GestureType, StrokeLabel]:
    # U4 scores rasgueado and pluck attacks on the strum timing/chord path; only percussive
    # hits switch GestureType away from STRUM.
    gtype = event.gesture.type
    if gtype in ("chuck", "golpe"):
        return (GestureType.CHUCK, StrokeLabel.CHUCK)
    if gtype == "palm_mute":
        return (GestureType.PALM_MUTE, StrokeLabel.PALM_MUTE)
    label = StrokeLabel.UP if event.gesture.direction == "up" else StrokeLabel.DOWN
    return (GestureType.STRUM, label)


def _extract_window_coaching_hints(
    candidate_window: Sequence[DiagnosticTelemetryFrame],
    fallback_frame: DiagnosticTelemetryFrame,
    *,
    detuned_cents_threshold: float | None = None,
) -> tuple[TimingDriftLabel, bool, bool]:
    """Derive renderer hints from scored window frames so copy matches aggregate diagnosis."""
    detuned_limit = (
        AggregatorConfig().detuned_cents_threshold
        if detuned_cents_threshold is None
        else detuned_cents_threshold
    )
    scored_frames = [
        f
        for f in candidate_window
        if f.abstain_reason == AbstainReason.NONE and f.tuning_offset_cents_max <= detuned_limit
    ]
    timing_drift = fallback_frame.timing_drift.label
    for f in reversed(scored_frames):
        if f.timing_drift.label != TimingDriftLabel.ON_TIME:
            timing_drift = f.timing_drift.label
            break
    is_missed = False
    is_dead = False
    latest_art_checked = False
    for f in reversed(scored_frames):
        non_abstained = [
            ev
            for ev in f.stroke_events
            if ev.expected != StrokeLabel.NONE
            and ev.slot_abstain_reason == SlotAbstainReason.NONE
            and ev.articulation != StrokeArticulation.ABSTAIN
        ]
        if any(
            ev.detected == StrokeLabel.MISSED or ev.articulation == StrokeArticulation.MISSED
            for ev in non_abstained
        ):
            is_missed = True
        if not latest_art_checked:
            if any(ev.articulation == StrokeArticulation.DEAD for ev in non_abstained):
                is_dead = True
                latest_art_checked = True
            elif any(ev.articulation == StrokeArticulation.BUZZ for ev in non_abstained):
                latest_art_checked = True
    return (timing_drift, is_missed, is_dead)


def lesson_to_strum_request(
    lesson: TabLesson,
    profile: InstrumentProfile,
    *,
    bar_index: int,
    current_bpm: float,
    loopback_offset_ms: float = 0.0,
    tuning_offset_cents_max: float = 0.0,
    prev_chord: ChordVoicing | None = None,
    library_path: Path | None = None,
) -> StrumBarRequest:
    """Convert one U5 `TabLesson` into a capo-aware U4 `StrumBarRequest`."""
    voicing_profile_id = resolve_voicing_profile_id(lesson, profile, library_path=library_path)
    bpm = _require_finite_float(current_bpm, "current_bpm")
    # Match core/src/strum_align.cpp:216: beat duration is 60_000 / bpm, never scaled by 4/den.
    bar_duration_ms = lesson.meter.num * (60_000.0 / bpm)
    if not (0.0 < bar_duration_ms <= MAX_BAR_DURATION_MS):
        raise ValueError(f"bar_duration_ms out of bounds: {bar_duration_ms}")

    transpose_open = _lesson_uses_open_shapes_below_capo(
        lesson, voicing_profile_id, profile.capo_fret
    )
    harmonic_chords: dict[int, ChordVoicing] = {}
    first_harmonic: ChordVoicing | None = None
    for idx, ev in enumerate(lesson.events):
        if ev.pitch_class_set:
            converted = _convert_event_voicing(
                ev, voicing_profile_id, profile, transpose_open_shapes=transpose_open
            )
            harmonic_chords[idx] = converted
            if first_harmonic is None:
                first_harmonic = converted
    if first_harmonic is None:
        raise ValueError(f"lesson {lesson.lesson_id!r} has no harmonic chord events")

    slots: list[ExpectedSlot] = []
    prev_beat_dec: Decimal | None = None
    prev_beat_pos: float | None = None
    last_harmonic = first_harmonic
    for idx, ev in enumerate(lesson.events):
        beat_dec, beat_pos, subdiv = _beat_slot_to_position_and_subdivision(
            ev.beat_slot, lesson.meter.num
        )
        if prev_beat_dec is not None and beat_dec <= prev_beat_dec:
            raise ValueError(f"non-increasing beat_slot {ev.beat_slot!r}")
        if prev_beat_pos is not None and beat_pos <= prev_beat_pos:
            raise ValueError(f"non-increasing beat_position {beat_pos}")
        t_grid = _expected_grid_ms(beat_pos, subdiv, bpm, lesson.meter.swing_ratio)
        if t_grid >= bar_duration_ms:
            raise ValueError(
                f"beat_slot {ev.beat_slot!r} grid time {t_grid:.2f} ms >= bar {bar_duration_ms:.2f}"
            )
        prev_beat_dec = beat_dec
        prev_beat_pos = beat_pos
        if idx in harmonic_chords:
            chord = harmonic_chords[idx]
            last_harmonic = chord
        else:
            chord = last_harmonic
        gesture, direction = _gesture_to_slot_enums(ev)
        slots.append(
            ExpectedSlot(
                beat_position=beat_pos,
                chord=chord,
                subdivision=subdiv,
                expected_direction=direction,
                gesture=gesture,
                accent=_ACCENT_TO_ENUM[ev.accent],
            )
        )

    return StrumBarRequest(
        exercise_id=lesson.lesson_id,
        bar_index=bar_index,
        meter_num=lesson.meter.num,
        meter_den=lesson.meter.den,
        target_bpm=bpm,
        bar_start_ms=0.0,
        bar_duration_ms=bar_duration_ms,
        expected_slots=tuple(slots),
        swing_ratio=lesson.meter.swing_ratio,
        loopback_offset_ms=loopback_offset_ms,
        tuning_offset_cents_max=tuning_offset_cents_max,
        prev_chord=prev_chord,
    )


def _make_status_directive(
    action: LadderAction,
    prev_state: LadderState,
    next_state: LadderState,
    lesson: TabLesson,
) -> PolicyDirective:
    anchors = FactualAnchors()
    tier = lesson.simplification_tiers[next_state.simplification_tier_index]
    directive_id = _compute_directive_id(
        state=prev_state,
        next_state=next_state,
        primary_fault=FaultKind.NONE,
        detected_faults=(FaultKind.NONE,),
        ladder_action=action,
        simplification_tier=tier,
        abstain_reason=AbstainReason.NONE,
        retune_required=False,
        pause_session=False,
        fatigue_break_nudge=False,
        factual_anchors=anchors,
    )
    return PolicyDirective(
        directive_id=directive_id,
        primary_fault=FaultKind.NONE,
        exercise_id=next_state.current_exercise_id,
        simplification_tier=tier,
        target_bpm=next_state.current_bpm,
        factual_anchors=anchors,
        abstain_reason=AbstainReason.NONE,
        retune_required=False,
        pause_session=False,
        fatigue_break_nudge=False,
        ladder_action=action,
        detected_faults=(FaultKind.NONE,),
        next_state=next_state,
    )


class PracticeSession:
    """Thread-safe volatile-RAM session wiring U1-U7 and Appendix G feedback logging.

    ``telemetry_observer`` is strictly for local developer diagnostic and tuning sessions
    (it receives ``coach_text``, ``rejected_verifier_layers``, and
    ``rejected_verifier_reasons``) and MUST NEVER be wired to production Appendix G
    feedback export or remote upload paths.
    """

    def __init__(
        self,
        *,
        feedback_dir: Path,
        profile_id: str = "guitar_steel_standard",
        capo_fret: int = 0,
        handedness: str = "right",
        exercise_id: str | None = None,
        coach_provider: CoachCandidateProvider | None = None,
        library_path: Path | None = None,
        aggregator_config: AggregatorConfig | None = None,
        policy_config: PolicyConfig | None = None,
        telemetry_observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if aggregator_config is not None and not isinstance(aggregator_config, AggregatorConfig):
            raise TypeError(
                "aggregator_config must be an AggregatorConfig or None, "
                f"got {type(aggregator_config).__name__}"
            )
        if policy_config is not None and not isinstance(policy_config, PolicyConfig):
            raise TypeError(
                f"policy_config must be a PolicyConfig or None, got {type(policy_config).__name__}"
            )
        if telemetry_observer is not None and not callable(telemetry_observer):
            raise TypeError(
                "telemetry_observer must be callable or None, "
                f"got {type(telemetry_observer).__name__}"
            )
        self._library_path = library_path
        self._aggregator_config = (
            AggregatorConfig() if aggregator_config is None else aggregator_config
        )
        self._policy_config = PolicyConfig() if policy_config is None else policy_config
        self._telemetry_observer = telemetry_observer
        self._lock = threading.RLock()
        self._graph = DrillGraph(load_starter_drills())
        self._profile = self._build_profile(profile_id, capo_fret, handedness)
        completed = (
            frozenset() if exercise_id is None else _prerequisite_closure(self._graph, exercise_id)
        )
        self._state = initial_ladder_state(
            self._graph, exercise_id=exercise_id, completed_exercise_ids=completed
        )
        lesson = self._graph.get_lesson(self._state.current_exercise_id)
        self._renderer = CoachRenderer(
            provider=coach_provider,
            drill_graph=self._graph,
            default_age_band=lesson.target_age_band,
        )
        self._feedback_logger = FeedbackLogger(feedback_dir, session_id=f"s_{secrets.token_hex(8)}")
        self._capture: AudioCaptureSession | None = None
        self._capture_timestamp_frame = 0
        self._mic_state = "stopped"
        self._listen_only_mode = True
        self._mic_generation = 0
        self._state_generation = 0
        self._bar_window: deque[DiagnosticTelemetryFrame] = deque(maxlen=MAX_WINDOW_BARS)
        self._bar_index = 0
        self._prev_chord: ChordVoicing | None = None
        self._last_tune_result: TuneResult | None = None
        self._string_checks: dict[int, Any] = {}
        self._string_check_prompt_active = False
        self._last_frame: DiagnosticTelemetryFrame | None = None
        self._last_scored_lesson: TabLesson | None = None
        self._last_feedback_meta: dict[str, Any] | None = None
        self._scored_bar_seq = 0
        self._last_scored_seq: int | None = None
        self._last_logged_seq: int | None = None
        self._last_directive = _make_status_directive(
            LadderAction.HOLD, self._state, self._state, lesson
        )
        self._last_coaching = self._render_status_tip(lesson, self._last_directive)

    def _build_profile(self, profile_id: str, capo_fret: int, handedness: str) -> InstrumentProfile:
        valid_id = _require_str_choice(
            profile_id, "profile_id", frozenset(ALLOWED_PRACTICE_PROFILE_IDS)
        )
        valid_capo = _require_strict_int(capo_fret, "capo_fret", MIN_CAPO_FRET, MAX_CAPO_FRET)
        valid_hand = _require_str_choice(handedness, "handedness", _ALLOWED_HANDEDNESS)
        base = get_seed_profile(valid_id, library_path=self._library_path)
        return base.with_overrides(
            capo_fret=valid_capo, handedness=valid_hand, library_path=self._library_path
        )

    def _render_status_tip(self, lesson: TabLesson, directive: PolicyDirective) -> RenderedCoaching:
        return self._renderer.render(
            directive,
            bar_index=self._bar_index,
            drill_seed=_drill_seed(lesson.lesson_id),
            age_band=lesson.target_age_band,
        )

    def _close_capture_locked(self, *, revoke: bool) -> None:
        capture = self._capture
        self._capture = None
        self._capture_timestamp_frame = 0
        if capture is None:
            return
        try:
            if revoke:
                capture.revoke_permission()
            else:
                capture.stop()
        finally:
            capture.close()

    def _pass_through_capture_locked(self, capture: AudioCaptureSession, pcm: array) -> None:
        total = len(pcm)
        offset = 0
        while offset < total:
            end = min(total, offset + DEFAULT_RING_CAPACITY)
            chunk = pcm if (offset == 0 and end == total) else pcm[offset:end]
            popped: array | None = None
            try:
                capture.push_mic(chunk, self._capture_timestamp_frame)
                self._capture_timestamp_frame += len(chunk)
                popped, _ = capture.pop_mic(len(chunk))
                _ = len(popped)
            finally:
                if popped is not None:
                    _zero_wipe_f32_array(popped)
                if chunk is not pcm:
                    _zero_wipe_f32_array(chunk)
            offset = end

    def _reset_bar_window_locked(
        self,
        *,
        clear_scored: bool,
        clear_feedback_meta: bool = True,
        clear_string_checks: bool,
        prompt_active: bool | None = None,
    ) -> None:
        self._bar_window.clear()
        self._bar_index = 0
        self._prev_chord = None
        if clear_scored:
            self._last_frame = None
            self._last_scored_lesson = None
            if clear_feedback_meta:
                self._last_feedback_meta = None
                self._last_scored_seq = None
        if clear_string_checks:
            self._string_checks.clear()
        if prompt_active is not None:
            self._string_check_prompt_active = prompt_active

    @property
    def is_listening(self) -> bool:
        """Return True iff live microphone capture is currently active."""
        with self._lock:
            return self._mic_state == "listening" and self._capture is not None

    def _emit_telemetry(self, payload: dict[str, Any]) -> None:
        """Invoke the local-only diagnostic observer outside lock after PCM zero-wipe.

        NEVER wire observer output (which includes coaching text and verifier failure
        reasons) to production Appendix G feedback export or remote upload paths.
        """
        observer = self._telemetry_observer
        if observer is None:
            return
        try:
            observer(payload)
        except Exception as exc:
            _LOGGER.warning("telemetry_observer failed: %s", type(exc).__name__)

    def _speed_floor_and_can_simplify(self, lesson: TabLesson) -> tuple[float, bool]:
        speed_floor = round(
            max(lesson.target_bpm * self._policy_config.min_speed_factor, MIN_TARGET_BPM), 2
        )
        can_simplify = (
            self._state.current_bpm > speed_floor or self._state.simplification_tier_index > 0
        )
        return (speed_floor, can_simplify)

    def _verify_active_audio_locked(self) -> tuple[int, int, AudioCaptureSession]:
        if self._mic_state != "listening" or self._capture is None:
            raise DhadakAudioError(
                DhadakStatus.NOT_ACTIVE,
                f"microphone capture is not active (mic_state={self._mic_state})",
            )
        return (self._mic_generation, self._state_generation, self._capture)

    def _assert_generations_locked(self, expected_mic: int, expected_state: int) -> None:
        if (
            self._mic_state != "listening"
            or self._mic_generation != expected_mic
            or self._state_generation != expected_state
        ):
            raise DhadakAudioError(
                DhadakStatus.NOT_ACTIVE,
                f"session changed during processing (mic_state={self._mic_state}, "
                f"mic_gen={self._mic_generation}/{expected_mic}, "
                f"state_gen={self._state_generation}/{expected_state})",
            )

    def start_mic(self, *, permission_granted: bool = True) -> dict[str, Any]:
        """Start volatile-RAM mic capture or switch fail-closed to listen-only when denied."""
        granted = _require_bool(permission_granted, "permission_granted")
        with self._lock:
            self._mic_generation += 1
            self._close_capture_locked(revoke=False)
            self._string_checks.clear()
            if not granted:
                try:
                    capture = AudioCaptureSession(
                        permission_granted=False, library_path=self._library_path
                    )
                    capture.close()
                except DhadakAudioError as exc:
                    if exc.status != DhadakStatus.PERMISSION_DENIED:
                        raise
                self._mic_state = "denied"
                self._listen_only_mode = True
                return self.snapshot()

            self._capture = AudioCaptureSession(
                ring_capacity=DEFAULT_RING_CAPACITY,
                permission_granted=True,
                library_path=self._library_path,
            )
            self._capture_timestamp_frame = 0
            self._mic_state = "listening"
            self._listen_only_mode = False
            return self.snapshot()

    def _stop_mic_locked(self, *, mic_state: str, revoke: bool) -> None:
        self._mic_generation += 1
        self._close_capture_locked(revoke=revoke)
        self._string_checks.clear()
        self._mic_state = mic_state
        self._listen_only_mode = True

    def stop_mic(self) -> dict[str, Any]:
        """Stop mic capture, zero-wipe native ring buffers, and switch to listen-only."""
        with self._lock:
            self._stop_mic_locked(mic_state="stopped", revoke=False)
            return self.snapshot()

    def revoke_mic(self) -> dict[str, Any]:
        """Revoke mic permission immediately and fail closed into listen-only mode."""
        with self._lock:
            self._stop_mic_locked(mic_state="revoked", revoke=True)
            return self.snapshot()

    def page_hide(self) -> dict[str, Any]:
        """Instant teardown hook for pagehide/beforeunload/visibilitychange."""
        return self.stop_mic()

    def close(self) -> None:
        """Close native capture handles idempotently without rebuilding UI snapshots."""
        with self._lock:
            self._stop_mic_locked(mic_state="stopped", revoke=False)

    def update_profile(
        self,
        *,
        profile_id: str | None = None,
        capo_fret: int | None = None,
        handedness: str | None = None,
    ) -> dict[str, Any]:
        """Update profile/capo/handedness, resetting stale windows on acoustic changes."""
        with self._lock:
            next_id = self._profile.profile_id if profile_id is None else profile_id
            next_capo = self._profile.capo_fret if capo_fret is None else capo_fret
            next_hand = self._profile.handedness if handedness is None else handedness
            # Validate before equality check so bool values (False == 0, True == 1) never no-op.
            candidate = self._build_profile(next_id, next_capo, next_hand)
            if (
                candidate.profile_id == self._profile.profile_id
                and candidate.capo_fret == self._profile.capo_fret
                and candidate.handedness == self._profile.handedness
            ):
                return self.snapshot()

            lesson = self._graph.get_lesson(self._state.current_exercise_id)
            acoustic_changed = (
                candidate.profile_id != self._profile.profile_id
                or candidate.capo_fret != self._profile.capo_fret
            )
            if acoustic_changed:
                try:
                    voicing_profile_id = resolve_voicing_profile_id(
                        lesson, candidate, library_path=self._library_path
                    )
                    transpose_open = _lesson_uses_open_shapes_below_capo(
                        lesson, voicing_profile_id, candidate.capo_fret
                    )
                    for ev in lesson.events:
                        if ev.pitch_class_set:
                            _convert_event_voicing(
                                ev,
                                voicing_profile_id,
                                candidate,
                                transpose_open_shapes=transpose_open,
                            )
                except ValueError as exc:
                    raise SessionConflictError(str(exc)) from exc

            self._profile = candidate
            self._state_generation += 1
            self._last_tune_result = None
            self._string_checks.clear()
            if acoustic_changed:
                self._state = replace(self._state, clean_streak=0, fail_streak=0)
                self._reset_bar_window_locked(
                    clear_scored=True, clear_string_checks=False, prompt_active=False
                )
                self._last_directive = _make_status_directive(
                    LadderAction.HOLD, self._state, self._state, lesson
                )
                self._last_coaching = self._render_status_tip(lesson, self._last_directive)
            return self.snapshot()

    def evaluate_tuner_audio(
        self,
        samples: array | Sequence[float],
        *,
        sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
        string_index: int | None = None,
    ) -> dict[str, Any]:
        """Run U1 capture passthrough and U2 capo-aware tuner on volatile 48 kHz PCM."""
        with self._lock:
            self._verify_active_audio_locked()
        buf = _copy_valid_pcm(samples, sample_rate_hz=sample_rate_hz, min_samples=TUNER_MIN_SAMPLES)
        try:
            with self._lock:
                mic_gen, state_gen, capture = self._verify_active_audio_locked()
                profile = self._profile
                target_idx = (
                    None
                    if string_index is None
                    else _require_strict_int(
                        string_index, "string_index", -1, profile.string_count - 1
                    )
                )
                self._pass_through_capture_locked(capture, buf)
            result = evaluate_tuning(
                buf,
                profile,
                string_index=target_idx,
                sample_rate_hz=sample_rate_hz,
                library_path=self._library_path,
            )
            with self._lock:
                self._assert_generations_locked(mic_gen, state_gen)
                self._last_tune_result = result
                telemetry = {
                    "event": "tuner",
                    "profile_id": profile.profile_id,
                    "capo_fret": profile.capo_fret,
                    "handedness": profile.handedness,
                    "status": result.status.name,
                    "abstain_reason": result.abstain_reason.name,
                    "has_pitch": result.has_pitch,
                    "matched_string_index": result.matched_string_index,
                    "target_midi": result.target_midi,
                    "target_freq_hz": result.target_freq_hz,
                    "detected_freq_hz": result.detected_freq_hz,
                    "cents_offset": result.cents_offset,
                    "confidence": result.confidence,
                    "fundamental_salience": result.fundamental_salience,
                    "harmonic_salience": result.harmonic_salience,
                    "is_detuned": result.is_detuned,
                }
                snap = self.snapshot()
        finally:
            _zero_wipe_f32_array(buf)
        self._emit_telemetry(telemetry)
        return snap

    def check_string_audio(
        self,
        samples: array | Sequence[float],
        *,
        sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
        string_index: int = -1,
    ) -> dict[str, Any]:
        """Run U1 capture passthrough and U3 single-string articulation check."""
        with self._lock:
            self._verify_active_audio_locked()
        buf = _copy_valid_pcm(
            samples, sample_rate_hz=sample_rate_hz, min_samples=DSP_STRING_CHECK_MIN_SAMPLES
        )
        try:
            with self._lock:
                mic_gen, state_gen, capture = self._verify_active_audio_locked()
                profile = self._profile
                idx = _require_strict_int(
                    string_index, "string_index", -1, profile.string_count - 1
                )
                self._pass_through_capture_locked(capture, buf)
            result = check_string(
                buf,
                profile,
                string_index=idx,
                sample_rate_hz=sample_rate_hz,
                library_path=self._library_path,
            )
            # Reuse U3's 1.5 kHz LP-matched string index directly (single pass, buzz-safe).
            if idx < 0:
                matched = result.matched_string_index
                resolved_idx: int | None = (
                    matched
                    if result.classification != Articulation.ABSTAIN
                    and 0 <= matched < profile.string_count
                    else None
                )
            else:
                resolved_idx = idx
            with self._lock:
                self._assert_generations_locked(mic_gen, state_gen)
                if resolved_idx is not None:
                    self._string_checks[resolved_idx] = result
                telemetry = {
                    "event": "string_check",
                    "profile_id": profile.profile_id,
                    "capo_fret": profile.capo_fret,
                    "requested_string_index": idx,
                    "resolved_string_index": resolved_idx,
                    "matched_string_index": result.matched_string_index,
                    "classification": result.classification.name,
                    "abstain_reason": result.abstain_reason.name,
                    "expected_tau_ms": result.expected_tau_ms,
                    "measured_tau_ms": result.measured_tau_ms,
                    "decay_ratio": result.decay_ratio,
                    "rattle_ratio_2_6khz": result.rattle_ratio_2_6khz,
                    "fundamental_salience": result.fundamental_salience,
                    "upper_harmonic_ratio": result.upper_harmonic_ratio,
                    "confidence": result.confidence,
                }
                snap = self.snapshot()
        finally:
            _zero_wipe_f32_array(buf)
        self._emit_telemetry(telemetry)
        return snap

    def score_bar_audio(
        self,
        samples: array | Sequence[float],
        *,
        sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
        loopback_offset_ms: float = 0.0,
        tuning_offset_cents_max: float = 0.0,
        pain_stop: bool = False,
        elapsed_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Score one bar end-to-end through U1 -> U4 -> U6 -> U7 strictly in RAM."""
        with self._lock:
            self._verify_active_audio_locked()
        loop_ms = _require_finite_float(loopback_offset_ms, "loopback_offset_ms")
        cents = _require_finite_float(tuning_offset_cents_max, "tuning_offset_cents_max")
        elapsed = _require_finite_float(elapsed_seconds, "elapsed_seconds")
        if elapsed < 0.0:
            raise ValueError(f"elapsed_seconds must be >= 0.0, got {elapsed}")
        pain = _require_bool(pain_stop, "pain_stop")
        buf = _copy_valid_pcm(
            samples, sample_rate_hz=sample_rate_hz, min_samples=MIN_BAR_AUDIO_SAMPLES
        )
        try:
            with self._lock:
                mic_gen, state_gen, capture = self._verify_active_audio_locked()
                if not math.isfinite(self._state.active_practice_seconds + elapsed):
                    raise ValueError("elapsed_seconds overflows active_practice_seconds")
                profile = self._profile
                lesson = self._graph.get_lesson(self._state.current_exercise_id)
                bar_idx = self._bar_index
                state = self._state
                request = lesson_to_strum_request(
                    lesson,
                    profile,
                    bar_index=bar_idx,
                    current_bpm=state.current_bpm,
                    loopback_offset_ms=loop_ms,
                    tuning_offset_cents_max=cents,
                    prev_chord=self._prev_chord,
                    library_path=self._library_path,
                )
                self._pass_through_capture_locked(capture, buf)

            frame = score_strum_bar(
                buf,
                profile,
                request,
                sample_rate_hz=sample_rate_hz,
                library_path=self._library_path,
            )

            with self._lock:
                self._assert_generations_locked(mic_gen, state_gen)
                if self._state.step_index != state.step_index or self._bar_index != bar_idx:
                    raise SessionConflictError("session changed during bar scoring")
                # Compute over a local candidate window so any failure leaves session state intact.
                candidate_window = (*self._bar_window, frame)[-MAX_WINDOW_BARS:]
                summary = aggregate_diagnosis(
                    candidate_window,
                    lesson=lesson,
                    config=self._aggregator_config,
                    pain_stop=pain,
                )
                directive = evaluate_policy(
                    summary,
                    state,
                    self._graph,
                    config=self._policy_config,
                    elapsed_seconds=elapsed,
                    pain_stop=pain,
                )
                timing_drift, is_missed, is_dead = _extract_window_coaching_hints(
                    candidate_window,
                    frame,
                    detuned_cents_threshold=self._aggregator_config.detuned_cents_threshold,
                )
                non_abstained = [
                    ev
                    for ev in frame.stroke_events
                    if ev.expected != StrokeLabel.NONE
                    and ev.slot_abstain_reason == SlotAbstainReason.NONE
                    and ev.articulation != StrokeArticulation.ABSTAIN
                ]
                has_mud = FaultKind.ARTICULATION_BUZZ in summary.detected_faults or any(
                    ev.articulation in (StrokeArticulation.BUZZ, StrokeArticulation.DEAD)
                    for ev in non_abstained
                )
                tip_lesson = self._graph.get_lesson(directive.exercise_id)
                coaching = self._renderer.render(
                    directive,
                    bar_index=frame.bar_index,
                    drill_seed=_drill_seed(tip_lesson.lesson_id),
                    age_band=tip_lesson.target_age_band,
                    timing_drift=timing_drift,
                    is_missed_strum=is_missed,
                    is_dead_string=is_dead,
                )
                snr_bucket = bucket_snr_db(frame.snr_db, abstain_reason=frame.abstain_reason)
                # Snapshot local-only diagnostic telemetry before any ADVANCE_DRILL/SIMPLIFY reset.
                telemetry = {
                    "event": "bar_scored",
                    "exercise_id": frame.exercise_id,
                    "bar_index": frame.bar_index,
                    "scored_bpm": state.current_bpm,
                    "next_bpm": directive.target_bpm,
                    "next_exercise_id": directive.exercise_id,
                    "simplification_tier": directive.simplification_tier,
                    "profile_id": frame.instrument_profile_id,
                    "capo_fret": frame.capo_fret,
                    "bar_abstain_reason": frame.abstain_reason.name,
                    "window_abstain_reason": directive.abstain_reason.name,
                    "snr_db": frame.snr_db,
                    "snr_bucket": snr_bucket,
                    "clipping_flag": frame.clipping_flag,
                    "rt60_proxy_ms": frame.rt60_proxy_ms,
                    "frame_confidence": frame.confidence,
                    "tuning_offset_cents_max": frame.tuning_offset_cents_max,
                    "loopback_offset_ms": frame.loopback_offset_ms,
                    "timing_drift_label": frame.timing_drift.label.name,
                    "timing_drift_mean_ms": frame.timing_drift.mean_ms,
                    "timing_drift_slope_ms_per_beat": frame.timing_drift.slope_ms_per_beat,
                    "timing_drift_iqr_ms": frame.timing_drift.iqr_ms,
                    "chord_switch_delay_ms": frame.chord_switch_delay_ms,
                    "stroke_events": [
                        {
                            "slot": ev.slot,
                            "expected": ev.expected.name,
                            "detected": ev.detected.name,
                            "onset_err_ms": ev.onset_err_ms,
                            "rms_rel_db": ev.rms_rel_db,
                            "dir_conf": ev.dir_conf,
                            "accent_ok": ev.accent_ok,
                            "articulation": ev.articulation.name,
                            "strings_missing": list(ev.strings_missing),
                            "extra_open_strings": list(ev.extra_open_strings),
                            "slot_abstain_reason": ev.slot_abstain_reason.name,
                        }
                        for ev in frame.stroke_events
                    ],
                    "primary_fault": directive.primary_fault.name,
                    "detected_faults": [f.name for f in directive.detected_faults],
                    "ladder_action": directive.ladder_action.name,
                    "clean_streak": directive.next_state.clean_streak,
                    "fail_streak": directive.next_state.fail_streak,
                    "coach_situation": coaching.situation.name,
                    "coach_source": coaching.source,
                    "used_fallback": coaching.used_fallback,
                    "fallback_reason": coaching.fallback_reason,
                    "ai_badge_required": coaching.ai_badge_required,
                    "coach_text": coaching.text,
                    "verifier_passed": coaching.verification.passed,
                    "verifier_failed_layers": list(coaching.verification.failed_layers),
                    "verifier_reasons": list(coaching.verification.reasons),
                    "rejected_verifier_layers": (
                        []
                        if coaching.rejected_verification is None
                        else list(coaching.rejected_verification.failed_layers)
                    ),
                    "rejected_verifier_reasons": (
                        []
                        if coaching.rejected_verification is None
                        else list(coaching.rejected_verification.reasons)
                    ),
                }
                self._bar_window.append(frame)
                # Anchor Appendix G metadata to the just-scored frame before any ADVANCE reset.
                self._last_feedback_meta = {
                    "exercise_id": frame.exercise_id,
                    "bar_index": frame.bar_index,
                    "fault_enum": directive.primary_fault.name,
                    "profile_id": frame.instrument_profile_id,
                    "snr_bucket": snr_bucket,
                    "abstain_enum": frame.abstain_reason.name,
                }
                self._scored_bar_seq += 1
                self._last_scored_seq = self._scored_bar_seq
                self._last_frame = frame
                self._last_scored_lesson = lesson
                self._state = directive.next_state
                self._last_directive = directive
                self._last_coaching = coaching

                if directive.ladder_action == LadderAction.ADVANCE_DRILL:
                    self._state_generation += 1
                    self._reset_bar_window_locked(
                        clear_scored=True,
                        clear_feedback_meta=False,
                        clear_string_checks=True,
                        prompt_active=False,
                    )
                elif directive.ladder_action == LadderAction.SIMPLIFY:
                    self._reset_bar_window_locked(
                        clear_scored=False, clear_string_checks=False, prompt_active=has_mud
                    )
                elif directive.ladder_action in (
                    LadderAction.PAUSE_PAIN_STOP,
                    LadderAction.PAUSE_RETUNE,
                    LadderAction.PAUSE_ABSTAIN,
                ):
                    self._bar_index = frame.bar_index + 1
                    self._string_check_prompt_active = False
                else:
                    self._bar_index = frame.bar_index + 1
                    self._prev_chord = request.expected_slots[-1].chord
                    self._string_check_prompt_active = has_mud
                snap = self.snapshot()
        finally:
            _zero_wipe_f32_array(buf)
        self._emit_telemetry(telemetry)
        return snap

    def simplify_drill(self) -> dict[str, Any]:
        """Step tempo/tier down manually (or emit clean HOLD at the floor) via CoachRenderer."""
        with self._lock:
            lesson = self._graph.get_lesson(self._state.current_exercise_id)
            speed_floor, can_simplify = self._speed_floor_and_can_simplify(lesson)
            prev_state = self._state
            if can_simplify:
                next_bpm = (
                    max(
                        round(prev_state.current_bpm * self._policy_config.bpm_simplify_factor, 2),
                        speed_floor,
                    )
                    if prev_state.current_bpm > speed_floor
                    else prev_state.current_bpm
                )
                next_tier = max(0, prev_state.simplification_tier_index - 1)
                self._state = replace(
                    prev_state,
                    current_bpm=next_bpm,
                    simplification_tier_index=next_tier,
                    clean_streak=0,
                    fail_streak=0,
                    step_index=prev_state.step_index + 1,
                )
                self._reset_bar_window_locked(clear_scored=False, clear_string_checks=False)
                self._state_generation += 1
                action = LadderAction.SIMPLIFY
            else:
                action = LadderAction.HOLD
            self._last_directive = _make_status_directive(action, prev_state, self._state, lesson)
            self._last_coaching = self._render_status_tip(lesson, self._last_directive)
            return self.snapshot()

    def next_drill(self) -> dict[str, Any]:
        """Advance to the next unlocked drill in the 15-drill DAG, handling exhaustion cleanly."""
        with self._lock:
            prev_state = self._state
            next_completed = prev_state.completed_exercise_ids | {prev_state.current_exercise_id}
            nxt_id = self._graph.next_unlocked_drill(prev_state.current_exercise_id, next_completed)
            if nxt_id is None:
                if prev_state.current_exercise_id in prev_state.completed_exercise_ids:
                    return self.snapshot()
                self._state = replace(
                    prev_state,
                    completed_exercise_ids=next_completed,
                    step_index=prev_state.step_index + 1,
                )
                lesson = self._graph.get_lesson(self._state.current_exercise_id)
                self._state_generation += 1
                self._last_directive = _make_status_directive(
                    LadderAction.HOLD, prev_state, self._state, lesson
                )
                self._last_coaching = self._render_status_tip(lesson, self._last_directive)
                return self.snapshot()

            nxt_lesson = self._graph.get_lesson(nxt_id)
            self._state = replace(
                prev_state,
                current_exercise_id=nxt_id,
                current_bpm=nxt_lesson.target_bpm,
                simplification_tier_index=len(nxt_lesson.simplification_tiers) - 1,
                clean_streak=0,
                fail_streak=0,
                completed_exercise_ids=next_completed,
                step_index=prev_state.step_index + 1,
            )
            self._reset_bar_window_locked(
                clear_scored=True, clear_string_checks=True, prompt_active=False
            )
            self._state_generation += 1
            self._last_directive = _make_status_directive(
                LadderAction.HOLD, prev_state, self._state, nxt_lesson
            )
            self._last_coaching = self._render_status_tip(nxt_lesson, self._last_directive)
            return self.snapshot()

    def record_played_it_right(self) -> dict[str, Any]:
        """Log one Appendix G feedback entry for the latest scored bar (deduped, <= 5/session)."""
        with self._lock:
            if self._last_feedback_meta is None or self._last_scored_seq is None:
                raise SessionConflictError(
                    f"play a bar before marking it right "
                    f"(exercise_id={self._state.current_exercise_id!r})"
                )
            if self._last_scored_seq == self._last_logged_seq:
                raise SessionConflictError(
                    f"this bar was already marked right (bar_seq={self._last_scored_seq})"
                )
            try:
                self._feedback_logger.record(FeedbackEntry(**self._last_feedback_meta))
            except ValueError as exc:
                raise SessionConflictError(str(exc)) from exc
            self._last_logged_seq = self._last_scored_seq
            telemetry = {"event": "played_it_right", **self._last_feedback_meta}
            snap = self.snapshot()
        self._emit_telemetry(telemetry)
        return snap

    def _build_chord_vms(self, lesson: TabLesson) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        voicing_profile_id = resolve_voicing_profile_id(
            lesson, self._profile, library_path=self._library_path
        )
        transpose_open = _lesson_uses_open_shapes_below_capo(
            lesson, voicing_profile_id, self._profile.capo_fret
        )
        diagrams: list[dict[str, Any]] = []
        seen: set[str] = set()
        for ev in lesson.events:
            if not ev.pitch_class_set or ev.chord_symbol in seen:
                continue
            seen.add(ev.chord_symbol)
            converted = _convert_event_voicing(
                ev, voicing_profile_id, self._profile, transpose_open_shapes=transpose_open
            )
            diagrams.append(
                build_chord_diagram_vm(
                    ev.chord_symbol,
                    converted.valid_voicings[0],
                    capo_fret=self._profile.capo_fret,
                    handedness=self._profile.handedness,
                )
            )
        if not diagrams:
            fallback = build_chord_diagram_vm(
                lesson.events[0].chord_symbol,
                None,
                capo_fret=self._profile.capo_fret,
                handedness=self._profile.handedness,
            )
            return (fallback, [fallback])
        return (diagrams[0], diagrams)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable, zero-PCM, jargon-free snapshot of the current UI state."""
        with self._lock:
            lesson = self._graph.get_lesson(self._state.current_exercise_id)
            primary_chord, all_chords = self._build_chord_vms(lesson)
            completed_plus_cur = self._state.completed_exercise_ids | {lesson.lesson_id}
            has_next = (
                self._graph.next_unlocked_drill(lesson.lesson_id, completed_plus_cur) is not None
            )
            _, can_simplify = self._speed_floor_and_can_simplify(lesson)
            already_logged = (
                self._last_scored_seq is not None and self._last_scored_seq == self._last_logged_seq
            )
            hit_lesson = (
                self._last_scored_lesson if self._last_scored_lesson is not None else lesson
            )
            return {
                "mic_state": self._mic_state,
                "listen_only_mode": self._listen_only_mode,
                "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ,
                "profile_id": self._profile.profile_id,
                "available_profiles": list(ALLOWED_PRACTICE_PROFILE_IDS),
                "capo_fret": self._profile.capo_fret,
                "handedness": self._profile.handedness,
                "exercise_id": lesson.lesson_id,
                "drill_title": safe_drill_title(lesson),
                "bar_index": self._bar_index,
                "has_next_drill": has_next,
                "can_simplify": can_simplify,
                "tuner": build_tuner_bar_vm(self._profile, self._last_tune_result),
                "beat_pulse": build_beat_pulse_vm(lesson, self._state.current_bpm),
                "chord_diagram": primary_chord,
                "chord_diagrams": all_chords,
                "hit_strip": build_strum_hit_strip_vm(self._last_frame, hit_lesson),
                "coach_card": build_coach_card_vm(
                    self._last_coaching,
                    self._last_directive,
                    has_next_drill=has_next,
                    can_simplify=can_simplify,
                ),
                "string_check": build_string_check_vm(
                    self._profile,
                    self._string_checks,
                    prompt_active=self._string_check_prompt_active,
                ),
                "feedback": build_feedback_vm(
                    self._feedback_logger,
                    already_logged=already_logged,
                    has_scored_bar=self._last_feedback_meta is not None,
                ),
            }


__all__ = [
    "ALLOWED_PRACTICE_PROFILE_IDS",
    "MAX_AUDIO_SAMPLES",
    "MAX_AUDIO_SECONDS",
    "MAX_CAPO_FRET",
    "MIN_BAR_AUDIO_SAMPLES",
    "MIN_CAPO_FRET",
    "PracticeSession",
    "SessionConflictError",
    "lesson_to_strum_request",
    "resolve_voicing_profile_id",
]
