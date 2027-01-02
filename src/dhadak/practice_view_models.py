"""Pure zero-I/O, jargon-free view-model builders for the Stage 1 practice screen.

Reuses U5 voicing validation and U7 banned-jargon/analogy/discouraging-term checks
directly so learner-facing labels share a single source of truth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from dhadak.coach_renderer import RenderedCoaching
from dhadak.dsp import AbstainReason, Articulation, SlotAbstainReason, StringCheckResult
from dhadak.eli5_templates import _find_unicode_control
from dhadak.feedback_log import FeedbackLogger
from dhadak.instrument_profile import InstrumentProfile, _require_finite_float, _require_strict_int
from dhadak.output_verifier import (
    _DISCOURAGING_PATTERNS,
    _SEP_STRIP_RE,
    _THINK_TAG_RE,
    _check_layer1_jargon,
    _check_layer2_analogy,
    _find_disallowed_non_ascii_alpha,
    _fold_text,
    _normalize_for_id_scan,
    _strip_marks_keep_case,
)
from dhadak.pedagogy_policy import PolicyDirective
from dhadak.playability_validator import _validate_voicing_input
from dhadak.tab_json_license import scan_forbidden_assets
from dhadak.tab_json_schema import TabLesson
from dhadak.telemetry_schema import DiagnosticTelemetryFrame, StrokeArticulation, StrokeLabel
from dhadak.tuner import TuneResult, TunerStatus

EARLY_HIT_MS = 15.0
LATE_HIT_MS = 15.0

_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_ACCENT_LABELS = MappingProxyType(
    {"strong": "Strong", "normal": "Steady", "light": "Soft", "ghost": "Quiet"}
)
_PERCUSSIVE_LABELS = MappingProxyType(
    {"CHUCK": "Mute tap", "GOLPE": "Wood tap", "PALM_MUTE": "Palm mute"}
)
_PERCUSSIVE_STROKES = frozenset({StrokeLabel.CHUCK, StrokeLabel.PALM_MUTE})
_TUNER_STATUS_VISUALS = MappingProxyType(
    {
        TunerStatus.IN_TUNE: ("in_tune", True, "✓", "In tune", "center"),
        TunerStatus.FLAT: ("flat", False, "▲", "Tune up a tiny bit", "low"),
        TunerStatus.SHARP: ("sharp", False, "▼", "Tune down a tiny bit", "high"),
    }
)
_SLOT_VISUAL_TABLE = MappingProxyType(
    {
        "correct": ("✓", "check", "On beat"),
        "missed": ("–", "dash", "Missed"),
        "early": ("◀", "left", "Early"),
        "late": ("▶", "right", "Late"),
        "buzz": ("~", "wave", "Buzzy"),
        "dead": ("×", "cross", "Quiet"),
        "abstain": ("?", "question", "Play again"),
        "pending": ("○", "circle", "Ready"),
    }
)
_STRING_CHECK_VERDICTS = MappingProxyType(
    {
        Articulation.CLEAN: ("clean", "✓", "Clear"),
        Articulation.BUZZ: ("buzz", "~", "Buzzy"),
        Articulation.DEAD: ("dead", "×", "Quiet"),
        Articulation.ABSTAIN: ("abstain", "?", "Play again"),
    }
)

SAFE_DRILL_TITLES: Mapping[str, str] = MappingProxyType(
    {
        "guitar_open_em_g_intro": "Open Em and G Strums",
        "guitar_open_c_am_intro": "Open C and Am Warm-Up",
        "guitar_open_d_triad_intro": "Open D and Em Warm-Up",
        "guitar_pluck_check_em_all6": "Clear Em String Check",
        "guitar_pluck_check_c_am_strings": "Clear C and Am Check",
        "guitar_pluck_check_d_treble": "Clear D Top String Check",
        "guitar_switch_em_am_lazy": "Smooth Em to Am Switch",
        "guitar_switch_c_g_anchor": "Steady C to G Switch",
        "guitar_switch_g_d_em_cycle": "Rolling G, D, and Em Loop",
        "guitar_pop_44_accent_pulse": "Steady Four-Beat Pop Pulse",
        "guitar_pop_44_chuck_backbeat": "Pop Groove with Pillow Mutes",
        "guitar_pop_44_palm_mute_drive": "Soft Palm Rest and Open Strum",
        "guitar_spanish_rumba_golpe_intro": "Rumba Strum with Wood Tap",
        "guitar_spanish_rasgueado_fan": "Finger Fan and Wood Tap",
        "guitar_spanish_compas_12_intro": "Twelve-Beat Spanish Pulse",
    }
)


def audit_learner_text(text: str) -> tuple[str, ...]:
    """Return any U7 jargon, un-analogized term, Layer 3 safety, or tone violations."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    reasons: list[str] = []
    ctrl = _find_unicode_control(text)
    if ctrl is not None:
        idx, codepoint, cat = ctrl
        reasons.append(f"Unicode control/format char {codepoint} [{cat}] at index {idx}")
    id_scan_text = _normalize_for_id_scan(text)
    no_marks = _strip_marks_keep_case(id_scan_text)
    try:
        scan_forbidden_assets(no_marks, "learner_text")
    except ValueError as exc:
        reasons.append(str(exc))
    confusable = _find_disallowed_non_ascii_alpha(no_marks)
    if confusable is not None:
        idx, codepoint = confusable
        reasons.append(f"disallowed non-ASCII alphabetic char {codepoint} at index {idx}")
    folded = _fold_text(text)
    if _THINK_TAG_RE.search(folded) is not None:
        reasons.append("forbidden '<think>' token detected")
    compact = _SEP_STRIP_RE.sub("", folded)
    reasons.extend(_check_layer1_jargon(folded, compact))
    reasons.extend(_check_layer2_analogy(folded, compact))
    for term, needle, pattern in _DISCOURAGING_PATTERNS:
        if needle in compact and pattern.search(folded) is not None:
            reasons.append(f"discouraging term '{term}'")
    return tuple(reasons)


def safe_drill_title(lesson: TabLesson) -> str:
    """Return a jargon-free, encouraging display title for `lesson`."""
    mapped = SAFE_DRILL_TITLES.get(lesson.lesson_id)
    if mapped is not None:
        return mapped
    return "Practice Groove" if audit_learner_text(lesson.title) else lesson.title


def assign_chord_fingers(frets: Sequence[int], *, nut_fret: int = 0) -> tuple[int, ...]:
    """Assign deterministic barre-aware fretting fingers (`-1` muted, `0` open, `1..4`)."""
    validated = _validate_voicing_input(frets, nut_fret, "frets")
    active = [(idx, fret) for idx, fret in enumerate(validated) if fret > nut_fret]
    if not active:
        return tuple(-1 if fret == -1 else 0 for fret in validated)

    min_fret = min(fret for _, fret in active)
    min_indices = [idx for idx, fret in active if fret == min_fret]
    higher = sorted((fret, idx) for idx, fret in active if fret > min_fret)
    contiguous = len(min_indices) >= 2 and all(
        validated[k] >= min_fret for k in range(min_indices[0], min_indices[-1] + 1)
    )
    # Trigger a finger-1 barre when 4+ strings share the lowest fret so one row stays playable.
    use_barre = contiguous and (len(min_indices) + len(higher) > 4 or len(min_indices) >= 4)

    result = [-1 if fret == -1 else 0 for fret in validated]
    if use_barre:
        if 1 + len(higher) > 4:
            raise ValueError("chord voicing requires more than 4 fretting fingers")
        for idx in min_indices:
            result[idx] = 1
        for finger, (_, idx) in enumerate(higher, start=2):
            result[idx] = finger
        return tuple(result)

    if len(active) > 4:
        raise ValueError("chord voicing requires more than 4 fretting fingers")
    for finger, (_, idx) in enumerate(sorted((fret, idx) for idx, fret in active), start=1):
        result[idx] = finger
    return tuple(result)


def _string_note_label(midi_pitch: int, capo_fret: int) -> str:
    return _NOTE_NAMES[(midi_pitch + capo_fret) % 12]


def build_tuner_bar_vm(
    profile: InstrumentProfile,
    tune_result: TuneResult | None,
) -> dict[str, Any]:
    """Build the compact capo-aware tuner bar view model with 1-based string numbers."""
    strings = [
        {"string_number": idx + 1, "note_label": _string_note_label(midi, profile.capo_fret)}
        for idx, midi in enumerate(profile.midi_tuning)
    ]
    base = {
        "profile_id": profile.profile_id,
        "capo_fret": profile.capo_fret,
        "capo_label": f"Capo {profile.capo_fret}" if profile.capo_fret > 0 else "No capo",
        "handedness": profile.handedness,
        "strings": strings,
    }
    if tune_result is None:
        return {
            **base,
            "status": "idle",
            "in_tune": False,
            "icon": "○",
            "label": "Pluck one string to tune",
            "string_number": None,
            "note_label": None,
            "meter_offset": 0.0,
            "direction": "none",
        }

    raw_cents = tune_result.cents_offset
    cents = 0.0 if (raw_cents is None or not math.isfinite(raw_cents)) else float(raw_cents)
    meter_offset = round(max(-1.0, min(1.0, cents / 50.0)), 3)
    preset = _TUNER_STATUS_VISUALS.get(tune_result.status)
    if preset is not None:
        status, in_tune, icon, label, direction = preset
    elif tune_result.status == TunerStatus.DETUNED:
        go_up = cents <= 0.0
        status = "detuned"
        in_tune = False
        icon = "◆"
        label = "Tune up a bit" if go_up else "Tune down a bit"
        direction = "low" if go_up else "high"
    else:
        status, in_tune, icon, label, direction = (
            "abstain",
            False,
            "?",
            "Pluck one clear string",
            "none",
        )
        meter_offset = 0.0

    matched_idx = tune_result.matched_string_index
    in_bounds = matched_idx is not None and 0 <= matched_idx < len(strings)
    string_number = matched_idx + 1 if in_bounds and matched_idx is not None else None
    note_label = (
        strings[matched_idx]["note_label"] if in_bounds and matched_idx is not None else None
    )
    return {
        **base,
        "status": status,
        "in_tune": in_tune,
        "icon": icon,
        "label": label,
        "string_number": string_number,
        "note_label": note_label,
        "meter_offset": meter_offset,
        "direction": direction,
    }


def _beat_gesture_icon(gesture_type: str | None, direction: str | None) -> str:
    if gesture_type in ("chuck", "palm_mute", "golpe"):
        return "×"
    if gesture_type == "pluck":
        return "◎"
    if direction == "up":
        return "▲"
    if gesture_type in ("strum", "rasgueado"):
        return "▼"
    return "●"


def build_beat_pulse_vm(
    lesson: TabLesson,
    current_bpm: float,
    *,
    active_beat: int | None = None,
) -> dict[str, Any]:
    """Build the jargon-free beat pulse strip (never emits 'bpm')."""
    bpm = _require_finite_float(current_bpm, "current_bpm")
    if bpm <= 0.0:
        raise ValueError(f"current_bpm must be > 0, got {bpm}")
    meter = lesson.meter
    accent_set = set(meter.accent_beats)
    beat_strength: dict[int, str] = {
        beat: ("strong" if beat in accent_set else "normal") for beat in range(1, meter.num + 1)
    }
    beat_icon: dict[int, str] = {}
    for ev in lesson.events:
        whole_beat = int(ev.beat_slot.split(".", 1)[0])
        if 1 <= whole_beat <= meter.num:
            if ev.beat_slot.endswith(".0"):
                beat_strength[whole_beat] = ev.accent
            if whole_beat not in beat_icon:
                beat_icon[whole_beat] = _beat_gesture_icon(ev.gesture.type, ev.gesture.direction)

    speed_value = int(round(bpm))
    beats = []
    for beat_num in range(1, meter.num + 1):
        strength = beat_strength[beat_num]
        beats.append(
            {
                "beat_number": beat_num,
                "accent_strength": strength,
                "accent_label": _ACCENT_LABELS[strength],
                "is_accented": strength == "strong",
                "is_active": active_beat == beat_num,
                "gesture_icon": beat_icon.get(beat_num, "●"),
            }
        )
    return {
        "meter_num": meter.num,
        "meter_den": meter.den,
        "speed_value": speed_value,
        "speed_label": f"Pace: {speed_value}",
        # Match core/src/strum_align.cpp:216: beat duration is 60_000 / bpm, never scaled by 4/den.
        "beat_duration_ms": round(60_000.0 / bpm, 2),
        "beats": beats,
    }


def build_chord_diagram_vm(
    chord_symbol: str,
    frets: Sequence[int] | None,
    *,
    capo_fret: int = 0,
    handedness: str = "right",
    nut_fret: int = 0,
) -> dict[str, Any]:
    """Build a capo-relative finger-numbered chord box view model with lefty mirroring.

    Stage 1 open shapes pass capo-relative frets (`nut_fret=0`) alongside `capo_fret`
    so the diagram shows open `'O'` markers at the capo bar (`capo_label`).
    """
    if handedness not in ("right", "left"):
        raise ValueError(f"handedness must be 'right' or 'left', got {handedness!r}")
    valid_capo = _require_strict_int(capo_fret, "capo_fret", 0, 24)
    capo_label = f"Capo {valid_capo}" if valid_capo > 0 else None
    perc_label = _PERCUSSIVE_LABELS.get(chord_symbol)
    if frets is None or perc_label is not None:
        return {
            "chord_symbol": chord_symbol,
            "display_label": perc_label or chord_symbol,
            "is_percussive": True,
            "string_count": 0,
            "base_fret": 1,
            "capo_fret": valid_capo,
            "capo_label": capo_label,
            "handedness": handedness,
            "strings": [],
            "barre": None,
        }

    fingers = assign_chord_fingers(frets, nut_fret=nut_fret)
    string_count = len(frets)
    rel_active = [fret - nut_fret for fret in frets if fret > nut_fret]
    base_fret = 1 if (not rel_active or max(rel_active) <= 4) else min(rel_active)

    def _col(idx: int) -> int:
        return (string_count - 1) - idx if handedness == "left" else idx

    strings = []
    for idx, (fret, finger) in enumerate(zip(frets, fingers, strict=True)):
        if fret == -1:
            marker = "X"
            rel_fret = -1
        elif fret == nut_fret:
            marker = "O"
            rel_fret = 0
        else:
            marker = str(finger)
            rel_fret = (fret - nut_fret) - base_fret + 1
        strings.append(
            {
                "string_number": idx + 1,
                "column_index": _col(idx),
                "fret": fret,
                "relative_fret": rel_fret,
                "finger": finger,
                "marker": marker,
            }
        )

    finger_one_indices = [idx for idx, finger in enumerate(fingers) if finger == 1]
    barre: dict[str, int] | None = None
    if len(finger_one_indices) >= 2:
        col_a = _col(finger_one_indices[0])
        col_b = _col(finger_one_indices[-1])
        barre_fret = frets[finger_one_indices[0]]
        # Normalize left/right column order so mirrored SVG rects never get negative width.
        barre = {
            "fret": barre_fret,
            "relative_fret": (barre_fret - nut_fret) - base_fret + 1,
            "start_column": min(col_a, col_b),
            "end_column": max(col_a, col_b),
            "finger": 1,
        }

    return {
        "chord_symbol": chord_symbol,
        "display_label": chord_symbol,
        "is_percussive": False,
        "string_count": string_count,
        "base_fret": base_fret,
        "capo_fret": valid_capo,
        "capo_label": capo_label,
        "handedness": handedness,
        "strings": strings,
        "barre": barre,
    }


def _slot_visual(state: str, *, custom_label: str | None = None) -> dict[str, str]:
    icon, shape, default_label = _SLOT_VISUAL_TABLE[state]
    return {"state": state, "icon": icon, "shape": shape, "label": custom_label or default_label}


def build_strum_hit_strip_vm(
    frame: DiagnosticTelemetryFrame | None,
    lesson: TabLesson,
) -> list[dict[str, Any]]:
    """Build the 7-state live strum hit strip aligned with `lesson.events`."""
    by_slot = (
        {}
        if frame is None
        else {ev.slot: ev for ev in frame.stroke_events if ev.expected != StrokeLabel.NONE}
    )
    bar_abstained = frame is not None and frame.abstain_reason != AbstainReason.NONE
    items: list[dict[str, Any]] = []
    for slot_idx, tab_ev in enumerate(lesson.events):
        beat_text = tab_ev.beat_slot.removesuffix(".0")
        stroke_ev = by_slot.get(slot_idx)
        if frame is None:
            vis = _slot_visual("pending")
        elif bar_abstained:
            vis = _slot_visual("abstain")
        elif stroke_ev is None:
            vis = _slot_visual("pending")
        elif (
            stroke_ev.slot_abstain_reason != SlotAbstainReason.NONE
            or stroke_ev.articulation == StrokeArticulation.ABSTAIN
        ):
            vis = _slot_visual("abstain")
        elif (
            stroke_ev.detected == StrokeLabel.MISSED
            or stroke_ev.articulation == StrokeArticulation.MISSED
        ):
            vis = _slot_visual("missed")
        elif stroke_ev.articulation == StrokeArticulation.BUZZ:
            vis = _slot_visual("buzz")
        elif stroke_ev.articulation == StrokeArticulation.DEAD:
            vis = _slot_visual("dead")
        elif stroke_ev.expected in _PERCUSSIVE_STROKES and stroke_ev.detected == stroke_ev.expected:
            # U4 emits CLEAN + DOWN/UP on an open-strummed CHUCK/PALM_MUTE (strum_articulation.cpp
            # :365-384); matched mutes score as correct without mislabeling open strums as buzz.
            vis = _slot_visual("correct", custom_label="Nice mute")
        elif stroke_ev.onset_err_ms <= -EARLY_HIT_MS:
            vis = _slot_visual("early")
        elif stroke_ev.onset_err_ms >= LATE_HIT_MS:
            vis = _slot_visual("late")
        else:
            vis = _slot_visual("correct")
        items.append({"slot": slot_idx, "beat_label": f"Beat {beat_text}", **vis})
    return items


def build_coach_card_vm(
    coaching: RenderedCoaching,
    directive: PolicyDirective,
    *,
    has_next_drill: bool,
    can_simplify: bool,
) -> dict[str, Any]:
    """Build strictly ONE ELI5 tip card from U7 `RenderedCoaching`."""
    ai_badge_required = bool(coaching.ai_badge_required)
    return {
        "exercise_id": coaching.exercise_id,
        "situation": coaching.situation.value,
        "source": coaching.source,
        "text": coaching.text,
        "ai_badge_required": ai_badge_required,
        "ai_badge_label": "AI Practice Helper" if ai_badge_required else None,
        "auto_simplified": directive.ladder_action.name == "SIMPLIFY",
        "fatigue_break": bool(directive.fatigue_break_nudge),
        "pause_session": bool(directive.pause_session),
        "show_next_drill": bool(has_next_drill),
        "show_simplify": bool(can_simplify),
    }


def build_string_check_vm(
    profile: InstrumentProfile,
    results: Mapping[int, StringCheckResult],
    *,
    prompt_active: bool,
) -> dict[str, Any]:
    """Build the 1-based string-by-string check prompt using U3 verdicts."""
    strings = []
    for idx in range(profile.string_count):
        res = results.get(idx)
        state, icon, label = (
            ("pending", "○", "Pluck to check")
            if res is None
            else _STRING_CHECK_VERDICTS[res.classification]
        )
        strings.append(
            {
                "string_index": idx,
                "string_number": idx + 1,
                "note_label": _string_note_label(profile.midi_tuning[idx], profile.capo_fret),
                "state": state,
                "icon": icon,
                "label": label,
            }
        )
    return {
        "prompt_active": bool(prompt_active),
        "prompt_label": (
            "Pluck each string one by one to find the fuzzy one."
            if prompt_active
            else "Pluck any string to check its ring."
        ),
        "strings": strings,
    }


def build_feedback_vm(
    logger: FeedbackLogger,
    *,
    already_logged: bool = False,
    has_scored_bar: bool = False,
) -> dict[str, Any]:
    """Build the metadata-only 'I played it right!' feedback button view model."""
    count = logger.count
    max_entries = logger.max_entries
    remaining = max_entries - count
    disabled = (remaining == 0) or (not has_scored_bar) or already_logged
    return {
        "count": count,
        "max_entries": max_entries,
        "remaining": remaining,
        "already_logged": bool(already_logged),
        "disabled": disabled,
        "button_label": "I played it right!",
        "remaining_label": f"{remaining} of {max_entries} left",
    }


__all__ = [
    "EARLY_HIT_MS",
    "LATE_HIT_MS",
    "SAFE_DRILL_TITLES",
    "assign_chord_fingers",
    "audit_learner_text",
    "build_beat_pulse_vm",
    "build_chord_diagram_vm",
    "build_coach_card_vm",
    "build_feedback_vm",
    "build_string_check_vm",
    "build_strum_hit_strip_vm",
    "build_tuner_bar_vm",
    "safe_drill_title",
]
