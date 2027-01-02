"""Human-authored ELI5 template bank, rotation, situation mapper, and slot injector.

Pure Python 3.11+ stdlib only (zero external dependencies, zero disk/network I/O,
zero clock calls, zero RNG/UUIDs — outputs are 100% deterministic).

U6 conventions:
- ``FactualAnchors.string_cue`` uses 1-based top-down indexing ("string 1" = low E2
  on a right-handed guitar).
- ``diagnosis_aggregator._event_chord_symbol`` emits ``chord=None`` for percussive
  ``CHUCK``/``GOLPE`` events (empty ``pitch_class_set``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from dhadak.diagnosis_aggregator import (
    _ALLOWED_ANCHOR_DIRECTIONS,
    _MAX_ANCHOR_COUNT,
    FactualAnchors,
    FaultKind,
    _require_nonneg_strict_int,
)
from dhadak.dsp import AbstainReason
from dhadak.instrument_profile import _require_strict_int
from dhadak.pedagogy_policy import LadderAction, PolicyDirective
from dhadak.tab_json_license import MAX_FREE_TEXT_LEN, require_clean_str, scan_forbidden_assets
from dhadak.telemetry_schema import TimingDriftLabel, _require_bool

ALLOWED_SLOTS: frozenset[str] = frozenset(
    {"action_cue", "chord", "direction", "count", "string_cue"}
)
MIN_VARIANTS_PER_SITUATION = 5
MAX_VARIANTS_PER_SITUATION = 8
VARIANTS_PER_SITUATION = 6
MAX_TEMPLATE_LEN = MAX_FREE_TEXT_LEN

_MAX_ACTION_CUE_LEN = 120
_UNICODE_CONTROL_CATEGORIES = frozenset({"Cc", "Cf"})
_SLOT_RE = re.compile(r"\{([^{}]*)\}")
_MISSING_COUNT_CLAUSE_RE = re.compile(r"\s+(?:Count|Seen|Found|Total):\s*\{count\}[.!?]")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s[.,!?;:]")
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_LITERAL_NONE_RE = re.compile(r"\bNone\b")


class CoachingSituation(StrEnum):
    """Canonical Stage 1 ELI5 coaching situations."""

    RETUNE = "retune"
    ABSTAIN = "abstain"
    MISSED_STRUM = "missed_strum"
    RUSHING = "rushing"
    DRAGGING = "dragging"
    WRONG_DIRECTION = "wrong_direction"
    BUZZ = "buzz"
    DEAD_STRING = "dead_string"
    CHOPPY_PAUSE = "choppy_pause"
    CHORD_SWITCH = "chord_switch"
    ACCENT = "accent"
    MASTERY_WIN = "mastery_win"
    CLEAN_PROGRESS = "clean_progress"
    AUTO_SIMPLIFY = "auto_simplify"
    PAIN_BREAK = "pain_break"
    FATIGUE_BREAK = "fatigue_break"
    HOLD = "hold"


SLOT_FREE_SITUATIONS: frozenset[CoachingSituation] = frozenset(
    {
        CoachingSituation.RETUNE,
        CoachingSituation.ABSTAIN,
        CoachingSituation.MASTERY_WIN,
        CoachingSituation.CLEAN_PROGRESS,
        CoachingSituation.AUTO_SIMPLIFY,
        CoachingSituation.PAIN_BREAK,
        CoachingSituation.FATIGUE_BREAK,
        CoachingSituation.HOLD,
    }
)

_VALID_SITUATIONS_BY_FAULT: Mapping[FaultKind, frozenset[CoachingSituation]] = MappingProxyType(
    {
        FaultKind.PULSE_TIMING: frozenset(
            {
                CoachingSituation.MISSED_STRUM,
                CoachingSituation.RUSHING,
                CoachingSituation.DRAGGING,
                CoachingSituation.CHOPPY_PAUSE,
            }
        ),
        FaultKind.CHORD_SWITCH: frozenset({CoachingSituation.CHORD_SWITCH}),
        FaultKind.STROKE_DIRECTION: frozenset({CoachingSituation.WRONG_DIRECTION}),
        FaultKind.ARTICULATION_BUZZ: frozenset(
            {CoachingSituation.BUZZ, CoachingSituation.DEAD_STRING}
        ),
        FaultKind.ACCENT: frozenset({CoachingSituation.ACCENT}),
    }
)

# 6 human-authored, warm, encouraging variants per situation (102 total).
# BUZZ/DEAD_STRING keep body <= 8 words so even a 6-string cue fits <= 18 words on "6-8".
TEMPLATE_BANK: Mapping[CoachingSituation, tuple[str, ...]] = MappingProxyType(
    {
        CoachingSituation.RETUNE: (
            "Your strings sound sleepy! Let's tune them, then play.",
            "Quick tune check first! Fresh strings make happy songs.",
            "Let's tune each string gently, then start our jam.",
            "Time for a quick tune! Bright strings sound sweet.",
            "Hold on for a tiny tune. Then we play!",
            "One quick tune check, and your song will shine!",
        ),
        CoachingSituation.ABSTAIN: (
            "Too quiet to hear clearly. Strum closer and try!",
            "I missed that take. Give a clear, cozy strum!",
            "Let's make the room quiet and play that bar.",
            "Ready when you are! Play loud, clear, and proud.",
            "Hard to catch that sound. One more clear bar!",
            "Take a breath and play closer to the mic.",
        ),
        CoachingSituation.MISSED_STRUM: (
            "Keep your hand swinging on {chord}. Count: {count}.",
            "Stay with the steady beat on {chord}. Seen: {count}.",
            "Let every beat sing on {chord}. Found: {count}.",
            "Keep swinging smoothly through {chord}. Count: {count}.",
            "Follow each steady beat on {chord}. Total: {count}.",
            "Ride the groove on {chord}. Seen: {count}.",
        ),
        CoachingSituation.RUSHING: (
            "Easy, speedy hands on {chord}, wait gently. Count: {count}.",
            "Breathe and relax on {chord}, feel the beat. Seen: {count}.",
            "Eager hands on {chord}, cruise calmly. Total: {count}.",
            "Chill with the beat on {chord}, easy pace. Found: {count}.",
            "Calm breath on {chord}, stay relaxed. Count: {count}.",
            "Match the steady clock on {chord}, easy swing. Seen: {count}.",
        ),
        CoachingSituation.DRAGGING: (
            "Give {chord} a peppy bounce, ride the beat. Count: {count}.",
            "Float lightly through {chord}, catch the pulse. Seen: {count}.",
            "Keep {chord} light, springy, and bright. Total: {count}.",
            "Hop onto the beat for {chord}! Found: {count}.",
            "Let {chord} roll briskly with fresh swing. Count: {count}.",
            "Brighten the groove on {chord}, peppy pulse. Seen: {count}.",
        ),
        CoachingSituation.WRONG_DIRECTION: (
            "Brush {direction} on {chord}, smooth and easy. Count: {count}.",
            "Swing {direction} for {chord}, loose wrist. Seen: {count}.",
            "Guide your hand {direction} on {chord}! Total: {count}.",
            "Sweep {direction} across {chord}, easy wave. Found: {count}.",
            "Let {chord} flow {direction} with calm beats. Count: {count}.",
            "Aim {direction} on {chord}, gentle swing. Seen: {count}.",
        ),
        CoachingSituation.BUZZ: (
            "Buzzy mosquito sound on {chord}, {string_cue}. Count: {count}.",
            "Press near shiny metal line on {chord}, {string_cue}. Seen: {count}.",
            "Slide near shiny metal on {chord}, {string_cue}. Total: {count}.",
            "Gentle firm tip on {chord}, {string_cue}. Found: {count}.",
            "Tame mosquito hum on {chord}, {string_cue}. Count: {count}.",
            "Clear shiny line on {chord}, {string_cue}. Seen: {count}.",
        ),
        CoachingSituation.DEAD_STRING: (
            "Let {string_cue} sing on {chord}, tall curve! Count: {count}.",
            "Give {string_cue} space on {chord}, soft curl! Seen: {count}.",
            "Wake sleepy {string_cue} on {chord}, tip press! Total: {count}.",
            "Open {string_cue} on {chord}, light curve! Found: {count}.",
            "Free {string_cue} on {chord}, arch tall! Count: {count}.",
            "Help {string_cue} ring on {chord}, tall tips! Seen: {count}.",
        ),
        CoachingSituation.CHOPPY_PAUSE: (
            "Keep your hand waving smoothly on {chord}. Count: {count}.",
            "Flow right through {chord} like water. Seen: {count}.",
            "Loose wrist swing keeps {chord} gliding! Total: {count}.",
            "Glide across {chord} with smooth waves. Found: {count}.",
            "Link each beat on {chord} gently. Count: {count}.",
            "Stay loose and flowy on {chord}. Seen: {count}.",
        ),
        CoachingSituation.CHORD_SWITCH: (
            "Practice a smooth hand hop to {chord}. Count: {count}.",
            "Peek ahead and glide to {chord}! Seen: {count}.",
            "Move all fingers together to {chord}. Total: {count}.",
            "Early little hop lands on {chord}! Found: {count}.",
            "Soft calm jump reaches {chord} easily. Count: {count}.",
            "Walk your hand smoothly to {chord}! Seen: {count}.",
        ),
        CoachingSituation.ACCENT: (
            "Give {chord} a stronger beat push! Count: {count}.",
            "Let {chord} pop a bit more! Seen: {count}.",
            "Paint {chord} louder, then soften others. Total: {count}.",
            "Add a happy bounce on {chord}! Found: {count}.",
            "Make {chord} shine out bright! Count: {count}.",
            "Push gently harder on {chord}. Seen: {count}.",
        ),
        CoachingSituation.MASTERY_WIN: (
            "Woohoo, you nailed it! Time for the next step!",
            "High five, rockstar! You crushed that groove!",
            "Gold star take! Your hands moved like magic!",
            "Great song! That steady beat felt bright!",
            "You did it! Ready for a fun new step?",
            "Super playing! Your rhythm sounds bright and happy!",
        ),
        CoachingSituation.CLEAN_PROGRESS: (
            "Nice clean bar! Keep riding that smooth groove.",
            "Sounding great! One more steady bar like that.",
            "Awesome flow! Your hands are finding the groove.",
            "Lovely tone! Keep that easy swing going.",
            "Way to go! Each bar sounds even clearer.",
            "Sweet rhythm! You are building a strong beat.",
        ),
        CoachingSituation.AUTO_SIMPLIFY: (
            "Let's make this gentler so it feels cozy!",
            "Tricky spot! Let's slow our pace with ease.",
            "Let's break it tiny and build back strong!",
            "Easy mode time! Relaxed hands learn super fast.",
            "Let's enjoy a calmer pace for this bar!",
            "Smaller steps make big smiles. Let's try easy!",
        ),
        CoachingSituation.PAIN_BREAK: (
            "Stop and rest your hand. Tell a grown-up.",
            "Pause right here and rest gently. Tell a grown-up.",
            "Hands need a rest right now. Tell a grown-up.",
            "Take a break and rest. Tell a grown-up.",
            "Time to rest your fingers. Tell a grown-up.",
            "Pause the song and rest. Tell a grown-up.",
        ),
        CoachingSituation.FATIGUE_BREAK: (
            "Great practicing! Sip water and stretch your hands.",
            "Stretch break time! Shake your fingers out loose.",
            "You worked hard! Take a cozy quick break.",
            "Time to wiggle those fingers and rest briefly!",
            "Nice focus today! Sip water and stretch soft.",
            "Rest your wrists for a minute. Great job!",
        ),
        CoachingSituation.HOLD: (
            "Steady as she goes! Keep that relaxed groove.",
            "You are doing fine! Enjoy one more bar.",
            "Keep playing easy and listen to each ring.",
            "Nice patience! Stay cozy with the steady beat.",
            "All good here! Keep your wrist loose and soft.",
            "Stay right in this groove. Sounds fun!",
        ),
    }
)


def _find_unicode_control(text: str) -> tuple[int, str, str] | None:
    """Return ``(index, 'U+XXXX', category)`` for the first Cc/Cf char, else None."""
    if type(text) is not str:
        raise TypeError(f"text must be an exact str, got {type(text).__name__}")
    # For ASCII, not isprintable() matches Cc/Cf exactly (no Cf code points exist below 0x80).
    if text.isascii() and text.isprintable():
        return None
    for idx, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if cat in _UNICODE_CONTROL_CATEGORIES:
            return (idx, f"U+{ord(ch):04X}", cat)
    return None


def _require_safe_text(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = False,
    max_len: int = MAX_TEMPLATE_LEN,
) -> str:
    """Validate exact ``str`` via ``require_clean_str`` plus reject Unicode Cc/Cf (C1 & bidi)."""
    if type(value) is not str:
        raise TypeError(f"{field_name} must be an exact str, got {type(value).__name__}")
    cleaned = require_clean_str(value, field_name, allow_empty=allow_empty, max_len=max_len)
    ctrl = _find_unicode_control(cleaned)
    if ctrl is not None:
        idx, codepoint, cat = ctrl
        raise ValueError(
            f"{field_name} must not contain Unicode control/format chars "
            f"(found {codepoint} [{cat}] at index {idx})"
        )
    return cleaned


@dataclass(frozen=True)
class TemplateSelection:
    """Immutable result of selecting and slot-injecting one ELI5 template."""

    situation: CoachingSituation
    variant_index: int
    template: str
    rendered_text: str


def _default_action_cue(situation: CoachingSituation | None, direction: str | None) -> str:
    if direction is not None:
        return f"strum {direction}"
    if situation is not None:
        return _DEFAULT_ACTION_CUES.get(situation, "keep a steady beat")
    return "keep a steady beat"


_DEFAULT_ACTION_CUES: Mapping[CoachingSituation, str] = MappingProxyType(
    {
        CoachingSituation.BUZZ: "press near the shiny metal line",
        CoachingSituation.DEAD_STRING: "curve your fingers gently",
        CoachingSituation.CHORD_SWITCH: "hop smoothly to the shape",
        CoachingSituation.ACCENT: "give that beat a gentle push",
        CoachingSituation.RETUNE: "tune your strings first",
        CoachingSituation.PAIN_BREAK: "rest your hand",
        CoachingSituation.FATIGUE_BREAK: "take a short break",
    }
)

_TIMING_DRIFT_SITUATIONS: Mapping[TimingDriftLabel, CoachingSituation] = MappingProxyType(
    {
        TimingDriftLabel.RUSHING: CoachingSituation.RUSHING,
        TimingDriftLabel.SLIGHT_RUSH: CoachingSituation.RUSHING,
        TimingDriftLabel.DRAGGING: CoachingSituation.DRAGGING,
        TimingDriftLabel.SLIGHT_DRAG: CoachingSituation.DRAGGING,
        TimingDriftLabel.UNEVEN_GROOVE: CoachingSituation.CHOPPY_PAUSE,
    }
)


def _require_slot_value(value: Any, field_name: str, *, max_len: int = MAX_FREE_TEXT_LEN) -> str:
    cleaned = _require_safe_text(value, field_name, max_len=max_len)
    if "{" in cleaned or "}" in cleaned:
        raise ValueError(f"{field_name} must not contain brace characters")
    return cleaned


def _validate_anchors_for_injection(anchors: Any) -> FactualAnchors:
    if not isinstance(anchors, FactualAnchors):
        raise TypeError(f"anchors must be a FactualAnchors, got {type(anchors).__name__}")
    # Re-validate fields in case a caller bypassed frozen dataclass via object.__setattr__.
    if anchors.chord is not None:
        _require_slot_value(anchors.chord, "anchors.chord")
    if anchors.string_cue is not None:
        _require_slot_value(anchors.string_cue, "anchors.string_cue")
    if anchors.direction is not None:
        if type(anchors.direction) is not str:
            raise TypeError(
                "anchors.direction must be 'down', 'up', or None, "
                f"got {type(anchors.direction).__name__}"
            )
        if anchors.direction not in _ALLOWED_ANCHOR_DIRECTIONS:
            raise ValueError(
                f"anchors.direction must be one of {sorted(_ALLOWED_ANCHOR_DIRECTIONS)}, "
                f"got {anchors.direction!r}"
            )
    if anchors.count is not None:
        _require_strict_int(anchors.count, "anchors.count", 1, _MAX_ANCHOR_COUNT)
    return anchors


def resolve_situation(
    directive: PolicyDirective,
    *,
    situation: CoachingSituation | None = None,
    timing_drift: TimingDriftLabel | None = None,
    is_missed_strum: bool = False,
    is_dead_string: bool = False,
    is_choppy_pause: bool = False,
) -> CoachingSituation:
    """Deterministically map a U6 ``PolicyDirective`` to a Stage 1 ``CoachingSituation``.

    Safety and session-state gates cannot be overridden by an explicit ``situation`` hint.
    Playing-fault hints must match ``directive.primary_fault`` or ``ValueError`` is raised.
    """
    if not isinstance(directive, PolicyDirective):
        raise TypeError(f"directive must be a PolicyDirective, got {type(directive).__name__}")
    if situation is not None and not isinstance(situation, CoachingSituation):
        raise TypeError(
            f"situation must be a CoachingSituation or None, got {type(situation).__name__}"
        )
    if timing_drift is not None and not isinstance(timing_drift, TimingDriftLabel):
        raise TypeError(
            f"timing_drift must be a TimingDriftLabel or None, got {type(timing_drift).__name__}"
        )
    missed = _require_bool(is_missed_strum, "is_missed_strum")
    dead = _require_bool(is_dead_string, "is_dead_string")
    choppy = _require_bool(is_choppy_pause, "is_choppy_pause")

    fault = directive.primary_fault
    action = directive.ladder_action

    # Safety/session gates outrank hints and playing faults (pain > retune > abstain > fatigue).
    if (
        directive.pause_session
        or fault == FaultKind.PAIN_STOP
        or action == LadderAction.PAUSE_PAIN_STOP
    ):
        return CoachingSituation.PAIN_BREAK
    if (
        directive.retune_required
        or fault == FaultKind.RETUNE
        or action == LadderAction.PAUSE_RETUNE
        or directive.abstain_reason == AbstainReason.DETUNED
    ):
        return CoachingSituation.RETUNE
    if (
        fault == FaultKind.ABSTAIN
        or action == LadderAction.PAUSE_ABSTAIN
        or directive.abstain_reason != AbstainReason.NONE
    ):
        return CoachingSituation.ABSTAIN
    if directive.fatigue_break_nudge:
        return CoachingSituation.FATIGUE_BREAK
    if action == LadderAction.SIMPLIFY:
        return CoachingSituation.AUTO_SIMPLIFY
    if action in (LadderAction.SPEED_UP, LadderAction.ADVANCE_DRILL):
        return CoachingSituation.MASTERY_WIN
    if action == LadderAction.CLEAN_PROGRESS:
        return CoachingSituation.CLEAN_PROGRESS
    if fault == FaultKind.NONE:
        return CoachingSituation.HOLD

    # Safety, abstain, and NONE faults returned above, so fault is a playing fault.
    if situation is not None:
        valid_hints = _VALID_SITUATIONS_BY_FAULT.get(fault)
        if valid_hints is None:
            raise ValueError(f"unsupported primary_fault: {fault!r}")
        if situation not in valid_hints:
            raise ValueError(
                f"situation hint {situation.value!r} is incompatible with "
                f"primary_fault {fault.name} (allowed: {sorted(s.value for s in valid_hints)})"
            )
        return situation

    if fault == FaultKind.PULSE_TIMING:
        if missed:
            return CoachingSituation.MISSED_STRUM
        if choppy:
            return CoachingSituation.CHOPPY_PAUSE
        if timing_drift is not None:
            return _TIMING_DRIFT_SITUATIONS.get(timing_drift, CoachingSituation.MISSED_STRUM)
        return CoachingSituation.MISSED_STRUM
    if fault == FaultKind.CHORD_SWITCH:
        return CoachingSituation.CHORD_SWITCH
    if fault == FaultKind.STROKE_DIRECTION:
        return CoachingSituation.WRONG_DIRECTION
    if fault == FaultKind.ARTICULATION_BUZZ:
        return CoachingSituation.DEAD_STRING if dead else CoachingSituation.BUZZ
    if fault == FaultKind.ACCENT:
        return CoachingSituation.ACCENT
    raise ValueError(f"unsupported primary_fault: {fault!r}")


def select_template(
    situation: CoachingSituation,
    bar_index: int,
    drill_seed: int,
) -> tuple[int, str]:
    """Deterministically rotate template variants by ``(bar_index + drill_seed) % n``."""
    if not isinstance(situation, CoachingSituation):
        raise TypeError(f"situation must be a CoachingSituation, got {type(situation).__name__}")
    bar = _require_nonneg_strict_int(bar_index, "bar_index")
    seed = _require_nonneg_strict_int(drill_seed, "drill_seed")
    variants = TEMPLATE_BANK[situation]
    idx = (bar + seed) % len(variants)
    return (idx, variants[idx])


def inject_prose_slots(
    template: str,
    anchors: FactualAnchors,
    *,
    action_cue: str | None = None,
    situation: CoachingSituation | None = None,
) -> str:
    """Safely inject allowlisted factual anchors without ever invoking ``str.format``."""
    cleaned_template = _require_safe_text(template, "template", max_len=MAX_TEMPLATE_LEN)
    checked_anchors = _validate_anchors_for_injection(anchors)
    if situation is not None and not isinstance(situation, CoachingSituation):
        raise TypeError(
            f"situation must be a CoachingSituation or None, got {type(situation).__name__}"
        )
    # Validate action_cue even if unused so malformed or forbidden cues cannot slip through.
    checked_action_cue = (
        None
        if action_cue is None
        else _require_slot_value(action_cue, "action_cue", max_len=_MAX_ACTION_CUE_LEN)
    )

    count_clause_removed = False
    if checked_anchors.count is None and "{count}" in cleaned_template:
        # Check repeated whitespace before stripping so "a  Count: {count}." fails consistently.
        if _MULTI_SPACE_RE.search(cleaned_template) is not None:
            raise ValueError("rendered prose contains repeated whitespace")
        # Drop explicit trailing count sentences when no occurrence count exists so templates
        # never emit awkward "Count: again." prose while generic "Check {count}!" still works.
        # _MISSING_COUNT_CLAUSE_RE requires leading whitespace and input is stripped, so non-empty.
        stripped = _MISSING_COUNT_CLAUSE_RE.sub("", cleaned_template)
        if stripped != cleaned_template:
            cleaned_template = stripped
            count_clause_removed = True

    open_count = cleaned_template.count("{")
    close_count = cleaned_template.count("}")
    substituted = open_count != 0 or close_count != 0
    if not substituted:
        rendered = cleaned_template
    else:
        values = {
            "chord": "this chord" if checked_anchors.chord is None else checked_anchors.chord,
            "direction": (
                "steady" if checked_anchors.direction is None else checked_anchors.direction
            ),
            "count": "again" if checked_anchors.count is None else str(checked_anchors.count),
            "string_cue": (
                "that string" if checked_anchors.string_cue is None else checked_anchors.string_cue
            ),
            "action_cue": (
                _default_action_cue(situation, checked_anchors.direction)
                if checked_action_cue is None
                else checked_action_cue
            ),
        }
        matched_slots = 0

        def _replace(match: re.Match[str]) -> str:
            nonlocal matched_slots
            slot_name = match.group(1)
            if slot_name not in ALLOWED_SLOTS:
                raise ValueError(f"unsupported or unsafe placeholder '{{{slot_name}}}'")
            matched_slots += 1
            return values[slot_name]

        # Single-pass substitution prevents injected values from ever being re-scanned as slots.
        rendered = _SLOT_RE.sub(_replace, cleaned_template)
        # Each _SLOT_RE match consumes one '{' and one '}', so equal counts rule out stray braces.
        if open_count != matched_slots or close_count != matched_slots:
            raise ValueError("template contains unmatched or nested brace characters")

    if len(rendered) > MAX_TEMPLATE_LEN:
        raise ValueError(
            f"rendered prose length {len(rendered)} exceeds MAX_TEMPLATE_LEN ({MAX_TEMPLATE_LEN})"
        )
    if substituted or count_clause_removed:
        scan_forbidden_assets(rendered, "rendered_text")
    if _MULTI_SPACE_RE.search(rendered) is not None:
        raise ValueError("rendered prose contains repeated whitespace")
    punct_match = _SPACE_BEFORE_PUNCT_RE.search(rendered)
    if punct_match is not None:
        raise ValueError(
            f"rendered prose contains whitespace before punctuation ({punct_match.group(0)!r})"
        )
    if _EMPTY_PARENS_RE.search(rendered) is not None:
        raise ValueError("rendered prose contains empty parentheses")
    if _LITERAL_NONE_RE.search(rendered) is not None:
        raise ValueError("rendered prose must not contain literal 'None'")
    return rendered


def render_template(
    situation: CoachingSituation,
    anchors: FactualAnchors,
    *,
    bar_index: int,
    drill_seed: int,
    action_cue: str | None = None,
) -> TemplateSelection:
    """Select and slot-inject one deterministic ELI5 coaching template."""
    idx, template = select_template(situation, bar_index, drill_seed)
    rendered = inject_prose_slots(template, anchors, action_cue=action_cue, situation=situation)
    return TemplateSelection(
        situation=situation,
        variant_index=idx,
        template=template,
        rendered_text=rendered,
    )


__all__ = [
    "ALLOWED_SLOTS",
    "CoachingSituation",
    "MAX_TEMPLATE_LEN",
    "MAX_VARIANTS_PER_SITUATION",
    "MIN_VARIANTS_PER_SITUATION",
    "SLOT_FREE_SITUATIONS",
    "TEMPLATE_BANK",
    "TemplateSelection",
    "VARIANTS_PER_SITUATION",
    "inject_prose_slots",
    "render_template",
    "resolve_situation",
    "select_template",
]
