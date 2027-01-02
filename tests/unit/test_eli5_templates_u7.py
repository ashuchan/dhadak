"""Unit tests for U7 ELI5 template bank, rotation, situation mapper, and slot injector."""

from __future__ import annotations

import re
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from dhadak.diagnosis_aggregator import FactualAnchors, FaultKind
from dhadak.dsp import AbstainReason
from dhadak.eli5_templates import (
    ALLOWED_SLOTS,
    MAX_VARIANTS_PER_SITUATION,
    MIN_VARIANTS_PER_SITUATION,
    SLOT_FREE_SITUATIONS,
    TEMPLATE_BANK,
    VARIANTS_PER_SITUATION,
    CoachingSituation,
    TemplateSelection,
    _find_unicode_control,
    inject_prose_slots,
    render_template,
    resolve_situation,
    select_template,
)
from dhadak.output_verifier import verify_coaching_output
from dhadak.pedagogy_policy import LadderAction, LadderState, PolicyDirective
from dhadak.tab_json_schema import AGE_BANDS
from dhadak.telemetry_schema import TimingDriftLabel

_EXERCISE_ID = "guitar_open_em_g_intro"
# Superset of all 6 harmonic chords across the 15 starter drills (Am, C, D, E, Em, G).
_HARMONIC_CHORDS = ("A", "Am", "C", "D", "E", "Em", "G")
_PLACEHOLDER_RE = re.compile(r"\{[a-z_]+\}")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")


def _make_directive(
    *,
    primary_fault: FaultKind = FaultKind.NONE,
    anchors: FactualAnchors | None = None,
    abstain_reason: AbstainReason = AbstainReason.NONE,
    retune_required: bool = False,
    pause_session: bool = False,
    fatigue_break_nudge: bool = False,
    ladder_action: LadderAction = LadderAction.HOLD,
    exercise_id: str = _EXERCISE_ID,
) -> PolicyDirective:
    resolved_anchors = FactualAnchors() if anchors is None else anchors
    detected = (primary_fault,)
    return PolicyDirective(
        directive_id="dir_0123456789abcdef",
        primary_fault=primary_fault,
        exercise_id=exercise_id,
        simplification_tier="full_strum",
        target_bpm=60.0,
        factual_anchors=resolved_anchors,
        abstain_reason=abstain_reason,
        retune_required=retune_required,
        pause_session=pause_session,
        fatigue_break_nudge=fatigue_break_nudge,
        ladder_action=ladder_action,
        detected_faults=detected,
        next_state=LadderState(
            current_exercise_id=exercise_id,
            current_bpm=60.0,
            simplification_tier_index=0,
        ),
    )


def _fault_for_situation(situation: CoachingSituation) -> tuple[FaultKind, LadderAction]:
    if situation in (
        CoachingSituation.MISSED_STRUM,
        CoachingSituation.RUSHING,
        CoachingSituation.DRAGGING,
        CoachingSituation.CHOPPY_PAUSE,
    ):
        return (FaultKind.PULSE_TIMING, LadderAction.FAIL_RECORDED)
    if situation == CoachingSituation.CHORD_SWITCH:
        return (FaultKind.CHORD_SWITCH, LadderAction.FAIL_RECORDED)
    if situation == CoachingSituation.WRONG_DIRECTION:
        return (FaultKind.STROKE_DIRECTION, LadderAction.FAIL_RECORDED)
    if situation in (CoachingSituation.BUZZ, CoachingSituation.DEAD_STRING):
        return (FaultKind.ARTICULATION_BUZZ, LadderAction.FAIL_RECORDED)
    if situation == CoachingSituation.ACCENT:
        return (FaultKind.ACCENT, LadderAction.FAIL_RECORDED)
    return (FaultKind.NONE, LadderAction.HOLD)


@pytest.mark.unit
def test_template_bank_structure_immutability_and_constants() -> None:
    assert isinstance(TEMPLATE_BANK, MappingProxyType)
    assert frozenset(TEMPLATE_BANK) == frozenset(CoachingSituation)
    assert len(TEMPLATE_BANK) == 17
    assert ALLOWED_SLOTS == frozenset({"action_cue", "chord", "direction", "count", "string_cue"})
    assert SLOT_FREE_SITUATIONS == frozenset(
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
    assert MIN_VARIANTS_PER_SITUATION == 5
    assert MAX_VARIANTS_PER_SITUATION == 8
    assert VARIANTS_PER_SITUATION == 6

    _POSITIONAL_COUNT_RE = re.compile(r"\b(?:catch|grab|fill|try|spot)\b[^.!?]*\{count\}", re.I)
    _COUNT_FALLBACK_ARTIFACT_RE = re.compile(r"\b(?:count|seen|found|total):\s*again\b", re.I)

    for situation, variants in TEMPLATE_BANK.items():
        assert isinstance(variants, tuple)
        assert MIN_VARIANTS_PER_SITUATION <= len(variants) <= MAX_VARIANTS_PER_SITUATION
        assert len(variants) == VARIANTS_PER_SITUATION
        assert len(set(variants)) == len(variants), f"duplicate variant in {situation}"
        for text in variants:
            if situation in SLOT_FREE_SITUATIONS:
                assert "{" not in text and "}" not in text, (
                    f"unexpected slot in {situation}: {text}"
                )
            else:
                assert _POSITIONAL_COUNT_RE.search(text) is None, (
                    f"positional {{count}} wording in {situation}: {text}"
                )
                assert "{count}" in text
                rendered_no_count = inject_prose_slots(text, FactualAnchors(), situation=situation)
                assert _COUNT_FALLBACK_ARTIFACT_RE.search(rendered_no_count) is None, (
                    f"awkward count=None fallback in {situation}: {rendered_no_count}"
                )
                assert "again" not in rendered_no_count.lower(), (
                    f"unexpected 'again' fallback in {situation}: {rendered_no_count}"
                )
            if situation in (CoachingSituation.BUZZ, CoachingSituation.DEAD_STRING):
                body = _PLACEHOLDER_RE.sub("", text)
                assert len(_WORD_RE.findall(body)) <= 8, f"body >8 words in {situation}: {text}"

    with pytest.raises(TypeError):
        TEMPLATE_BANK[CoachingSituation.HOLD] = ("x",)  # type: ignore[index]


@pytest.mark.unit
def test_all_102_variants_pass_verifier_across_all_age_bands_and_anchors() -> None:
    anchor_cases = (
        FactualAnchors(),
        FactualAnchors(chord="G"),
        FactualAnchors(count=1),
        FactualAnchors(direction="down"),
        FactualAnchors(direction="up"),
        FactualAnchors(string_cue="string 1"),
        FactualAnchors(chord="Am", count=2),
        FactualAnchors(chord="C", direction="down", count=3),
        FactualAnchors(chord="D", direction="up", count=12),
        FactualAnchors(chord="E", string_cue="strings 1 and 2", count=2),
        FactualAnchors(chord="Em", string_cue="strings 1, 2, and 3", count=3),
        FactualAnchors(chord="G", string_cue="strings 1, 2, 3, 4, 5, and 6", count=12),
    )

    checked = 0
    for situation, variants in TEMPLATE_BANK.items():
        fault, action = _fault_for_situation(situation)
        require_anchors = situation not in SLOT_FREE_SITUATIONS
        for variant_idx, template in enumerate(variants):
            # Avoid ambiguous direction/string mismatches for situations without those slots.
            relevant_cases = [
                a
                for a in anchor_cases
                if (situation == CoachingSituation.WRONG_DIRECTION or a.direction is None)
                and (
                    situation in (CoachingSituation.BUZZ, CoachingSituation.DEAD_STRING)
                    or a.string_cue is None
                )
            ]
            # Also confirm all 7 harmonic chords pass on every playing-fault variant.
            if require_anchors:
                directions = (
                    ("down", "up") if situation == CoachingSituation.WRONG_DIRECTION else (None,)
                )
                for direction in directions:
                    for chord in _HARMONIC_CHORDS:
                        relevant_cases.append(
                            FactualAnchors(
                                chord=chord,
                                direction=direction,
                                count=2,
                                string_cue=(
                                    "string 1"
                                    if situation
                                    in (CoachingSituation.BUZZ, CoachingSituation.DEAD_STRING)
                                    else None
                                ),
                            )
                        )
            for anchors in relevant_cases:
                rendered = inject_prose_slots(template, anchors, situation=situation)
                directive = _make_directive(
                    primary_fault=fault,
                    anchors=anchors,
                    ladder_action=action,
                )
                for band in sorted(AGE_BANDS):
                    verdict = verify_coaching_output(
                        rendered,
                        directive,
                        age_band=band,
                        require_anchors=require_anchors,
                    )
                    assert verdict.passed, (
                        f"{situation.value}[{variant_idx}] band={band} anchors={anchors} "
                        f"text={rendered!r} failed={verdict.reasons}"
                    )
            checked += 1
    assert checked == 102


@pytest.mark.unit
def test_deterministic_rotation_and_template_selection_immutability() -> None:
    seen_indices: set[int] = set()
    seen_texts: list[str] = []
    for bar_idx in range(6):
        idx, text = select_template(CoachingSituation.CLEAN_PROGRESS, bar_idx, drill_seed=0)
        seen_indices.add(idx)
        seen_texts.append(text)
    assert seen_indices == {0, 1, 2, 3, 4, 5}
    assert len(set(seen_texts)) == 6

    idx_a, text_a = select_template(CoachingSituation.RUSHING, bar_index=4, drill_seed=7)
    idx_b, text_b = select_template(CoachingSituation.RUSHING, bar_index=4, drill_seed=7)
    assert (idx_a, text_a) == (idx_b, text_b)
    assert idx_a == (4 + 7) % 6

    idx_shift, _ = select_template(CoachingSituation.RUSHING, bar_index=4, drill_seed=8)
    assert idx_shift == (idx_a + 1) % 6

    big_idx, big_text = select_template(CoachingSituation.HOLD, 10**12, 10**12 + 3)
    assert big_idx == (2 * 10**12 + 3) % 6
    assert big_text == TEMPLATE_BANK[CoachingSituation.HOLD][big_idx]

    sel = render_template(
        CoachingSituation.BUZZ,
        FactualAnchors(chord="C", string_cue="string 1", count=2),
        bar_index=0,
        drill_seed=0,
    )
    assert isinstance(sel, TemplateSelection)
    assert sel.variant_index == 0
    assert "C" in sel.rendered_text
    with pytest.raises(FrozenInstanceError):
        sel.rendered_text = "mutated"  # type: ignore[misc]


@pytest.mark.unit
@pytest.mark.parametrize("bad_index", [True, False, -1, 1.5, "0", None])
def test_select_template_rejects_invalid_indices(bad_index: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        select_template(CoachingSituation.HOLD, bad_index, 0)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        select_template(CoachingSituation.HOLD, 0, bad_index)  # type: ignore[arg-type]


@pytest.mark.unit
def test_select_template_rejects_invalid_situation() -> None:
    with pytest.raises(TypeError, match="CoachingSituation"):
        select_template("hold", 0, 0)  # type: ignore[arg-type]


@pytest.mark.unit
def test_resolve_situation_gates_defaults_hints_and_errors() -> None:
    # Un-overrideable safety/session gates even when caller passes a hint.
    assert (
        resolve_situation(
            _make_directive(pause_session=True, primary_fault=FaultKind.PULSE_TIMING),
            situation=CoachingSituation.RUSHING,
        )
        == CoachingSituation.PAIN_BREAK
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PAIN_STOP),
            situation=CoachingSituation.HOLD,
        )
        == CoachingSituation.PAIN_BREAK
    )
    assert (
        resolve_situation(
            _make_directive(ladder_action=LadderAction.PAUSE_PAIN_STOP),
            situation=CoachingSituation.HOLD,
        )
        == CoachingSituation.PAIN_BREAK
    )
    assert (
        resolve_situation(
            _make_directive(retune_required=True, primary_fault=FaultKind.PULSE_TIMING),
            situation=CoachingSituation.RUSHING,
        )
        == CoachingSituation.RETUNE
    )
    assert (
        resolve_situation(
            _make_directive(abstain_reason=AbstainReason.DETUNED),
            situation=CoachingSituation.HOLD,
        )
        == CoachingSituation.RETUNE
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.RETUNE),
        )
        == CoachingSituation.RETUNE
    )
    assert (
        resolve_situation(
            _make_directive(ladder_action=LadderAction.PAUSE_RETUNE),
        )
        == CoachingSituation.RETUNE
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.ABSTAIN, abstain_reason=AbstainReason.SILENT),
            situation=CoachingSituation.HOLD,
        )
        == CoachingSituation.ABSTAIN
    )
    assert (
        resolve_situation(
            _make_directive(ladder_action=LadderAction.PAUSE_ABSTAIN),
        )
        == CoachingSituation.ABSTAIN
    )
    assert (
        resolve_situation(
            _make_directive(abstain_reason=AbstainReason.LOW_SNR),
        )
        == CoachingSituation.ABSTAIN
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING, fatigue_break_nudge=True),
            situation=CoachingSituation.RUSHING,
        )
        == CoachingSituation.FATIGUE_BREAK
    )
    assert (
        resolve_situation(
            _make_directive(
                primary_fault=FaultKind.ARTICULATION_BUZZ,
                ladder_action=LadderAction.SIMPLIFY,
            ),
            situation=CoachingSituation.BUZZ,
        )
        == CoachingSituation.AUTO_SIMPLIFY
    )
    assert (
        resolve_situation(_make_directive(ladder_action=LadderAction.SPEED_UP))
        == CoachingSituation.MASTERY_WIN
    )
    assert (
        resolve_situation(_make_directive(ladder_action=LadderAction.ADVANCE_DRILL))
        == CoachingSituation.MASTERY_WIN
    )
    assert (
        resolve_situation(_make_directive(ladder_action=LadderAction.CLEAN_PROGRESS))
        == CoachingSituation.CLEAN_PROGRESS
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.NONE, ladder_action=LadderAction.HOLD)
        )
        == CoachingSituation.HOLD
    )

    # Playing faults at ladder floor (LadderAction.HOLD) still map to fault situations.
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING, ladder_action=LadderAction.HOLD),
            is_missed_strum=True,
        )
        == CoachingSituation.MISSED_STRUM
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            is_missed_strum=True,
            is_choppy_pause=True,
            timing_drift=TimingDriftLabel.DRAGGING,
        )
        == CoachingSituation.MISSED_STRUM
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            timing_drift=TimingDriftLabel.ON_TIME,
        )
        == CoachingSituation.MISSED_STRUM
    )
    assert (
        resolve_situation(
            _make_directive(
                primary_fault=FaultKind.NONE, ladder_action=LadderAction.CLEAN_PROGRESS
            ),
            situation=CoachingSituation.MASTERY_WIN,
        )
        == CoachingSituation.CLEAN_PROGRESS
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            is_choppy_pause=True,
        )
        == CoachingSituation.CHOPPY_PAUSE
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            timing_drift=TimingDriftLabel.RUSHING,
        )
        == CoachingSituation.RUSHING
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            timing_drift=TimingDriftLabel.SLIGHT_RUSH,
        )
        == CoachingSituation.RUSHING
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            timing_drift=TimingDriftLabel.DRAGGING,
        )
        == CoachingSituation.DRAGGING
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            timing_drift=TimingDriftLabel.SLIGHT_DRAG,
        )
        == CoachingSituation.DRAGGING
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            timing_drift=TimingDriftLabel.UNEVEN_GROOVE,
        )
        == CoachingSituation.CHOPPY_PAUSE
    )
    assert (
        resolve_situation(_make_directive(primary_fault=FaultKind.PULSE_TIMING))
        == CoachingSituation.MISSED_STRUM
    )
    assert (
        resolve_situation(_make_directive(primary_fault=FaultKind.CHORD_SWITCH))
        == CoachingSituation.CHORD_SWITCH
    )
    assert (
        resolve_situation(_make_directive(primary_fault=FaultKind.STROKE_DIRECTION))
        == CoachingSituation.WRONG_DIRECTION
    )
    assert (
        resolve_situation(
            _make_directive(
                primary_fault=FaultKind.ARTICULATION_BUZZ,
                ladder_action=LadderAction.HOLD,
            ),
            is_dead_string=False,
        )
        == CoachingSituation.BUZZ
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.ARTICULATION_BUZZ),
            is_dead_string=True,
        )
        == CoachingSituation.DEAD_STRING
    )
    assert (
        resolve_situation(_make_directive(primary_fault=FaultKind.ACCENT))
        == CoachingSituation.ACCENT
    )

    # Adjacent-pair safety/session gate dominance.
    assert (
        resolve_situation(
            _make_directive(
                pause_session=True,
                retune_required=True,
                abstain_reason=AbstainReason.DETUNED,
            )
        )
        == CoachingSituation.PAIN_BREAK
    )
    assert (
        resolve_situation(
            _make_directive(
                retune_required=True,
                primary_fault=FaultKind.ABSTAIN,
                abstain_reason=AbstainReason.SILENT,
            )
        )
        == CoachingSituation.RETUNE
    )
    assert (
        resolve_situation(
            _make_directive(
                primary_fault=FaultKind.ABSTAIN,
                abstain_reason=AbstainReason.SILENT,
                fatigue_break_nudge=True,
            )
        )
        == CoachingSituation.ABSTAIN
    )
    assert (
        resolve_situation(
            _make_directive(
                primary_fault=FaultKind.PULSE_TIMING,
                ladder_action=LadderAction.SIMPLIFY,
                fatigue_break_nudge=True,
            )
        )
        == CoachingSituation.FATIGUE_BREAK
    )

    # Unsupported primary_fault fails closed instead of defaulting to ACCENT or raising KeyError.
    bogus_dir = _make_directive(primary_fault=FaultKind.ACCENT)
    object.__setattr__(bogus_dir, "primary_fault", 999)
    with pytest.raises(ValueError, match="unsupported primary_fault"):
        resolve_situation(bogus_dir)
    with pytest.raises(ValueError, match="unsupported primary_fault"):
        resolve_situation(bogus_dir, situation=CoachingSituation.HOLD)

    # Compatible explicit hints take precedence over drift/boolean flags.
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            situation=CoachingSituation.RUSHING,
            timing_drift=TimingDriftLabel.DRAGGING,
            is_missed_strum=True,
        )
        == CoachingSituation.RUSHING
    )
    assert (
        resolve_situation(
            _make_directive(primary_fault=FaultKind.ARTICULATION_BUZZ),
            situation=CoachingSituation.DEAD_STRING,
            is_dead_string=False,
        )
        == CoachingSituation.DEAD_STRING
    )

    # Incompatible explicit hints fail loudly with ValueError.
    with pytest.raises(ValueError, match="incompatible"):
        resolve_situation(
            _make_directive(primary_fault=FaultKind.STROKE_DIRECTION),
            situation=CoachingSituation.HOLD,
        )
    with pytest.raises(ValueError, match="incompatible"):
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            situation=CoachingSituation.MASTERY_WIN,
        )
    with pytest.raises(ValueError, match="incompatible"):
        resolve_situation(
            _make_directive(primary_fault=FaultKind.PULSE_TIMING),
            situation=CoachingSituation.WRONG_DIRECTION,
        )

    # Strict type checks.
    with pytest.raises(TypeError, match="PolicyDirective"):
        resolve_situation("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CoachingSituation"):
        resolve_situation(_make_directive(), situation="hold")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TimingDriftLabel"):
        resolve_situation(_make_directive(), timing_drift="rushing")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is_missed_strum"):
        resolve_situation(_make_directive(), is_missed_strum=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is_dead_string"):
        resolve_situation(_make_directive(), is_dead_string="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is_choppy_pause"):
        resolve_situation(_make_directive(), is_choppy_pause=0)  # type: ignore[arg-type]


@pytest.mark.unit
def test_inject_prose_slots_all_slots_fallbacks_and_single_pass() -> None:
    anchors = FactualAnchors(chord="Em", direction="down", count=2, string_cue="string 1")
    text = inject_prose_slots(
        "On {chord}, {action_cue} {direction} for {string_cue}. Count: {count}.",
        anchors,
        action_cue="brush softly",
        situation=CoachingSituation.WRONG_DIRECTION,
    )
    assert text == "On Em, brush softly down for string 1. Count: 2."

    # Default action_cue per situation and direction without opposite-direction leak.
    for sit, expected_frag in (
        (CoachingSituation.BUZZ, "shiny metal line"),
        (CoachingSituation.DEAD_STRING, "curve your fingers"),
        (CoachingSituation.CHORD_SWITCH, "hop smoothly"),
        (CoachingSituation.ACCENT, "gentle push"),
        (CoachingSituation.RETUNE, "tune your strings"),
        (CoachingSituation.PAIN_BREAK, "rest your hand"),
        (CoachingSituation.FATIGUE_BREAK, "short break"),
        (CoachingSituation.HOLD, "steady beat"),
    ):
        out = inject_prose_slots("{action_cue}.", FactualAnchors(), situation=sit)
        assert expected_frag in out
    assert inject_prose_slots("{action_cue}.", FactualAnchors(direction="up")) == "strum up."
    assert inject_prose_slots("{action_cue}.", FactualAnchors(direction="down")) == "strum down."
    max_cue = "a" * 120
    assert (
        inject_prose_slots("{action_cue}.", FactualAnchors(), action_cue=max_cue) == f"{max_cue}."
    )
    for bad_cue in ("", " soft ", "a" * 121):
        with pytest.raises(ValueError):
            inject_prose_slots("{action_cue}.", FactualAnchors(), action_cue=bad_cue)
    for bad_tmpl in ("", "x" * 513):
        with pytest.raises(ValueError):
            inject_prose_slots(bad_tmpl, FactualAnchors())
    # Post-substitution cap blocks repeated-slot amplification and combined oversized anchors.
    with pytest.raises(ValueError, match="MAX_TEMPLATE_LEN"):
        inject_prose_slots("{chord} " * 63 + "{chord}", FactualAnchors(chord="G" * 512))
    with pytest.raises(ValueError, match="MAX_TEMPLATE_LEN"):
        inject_prose_slots(
            TEMPLATE_BANK[CoachingSituation.BUZZ][0],
            FactualAnchors(chord="G" * 300, string_cue="s" * 300, count=1),
        )
    # Cross-slot forbidden-asset concatenation is blocked even in standalone calls.
    with pytest.raises(ValueError, match="forbidden"):
        inject_prose_slots("IDMT-{chord}-Guitar", FactualAnchors(chord="SMT"))
    with pytest.raises(ValueError, match="forbidden"):
        inject_prose_slots("Qwen{count}-3B", FactualAnchors(count=25))
    # Deleting a sole {count} clause must still re-scan for newly adjacent forbidden tokens.
    with pytest.raises(ValueError, match="forbidden"):
        inject_prose_slots("IDMT- Count: {count}. SMT-Guitar", FactualAnchors())
    with pytest.raises(ValueError, match="forbidden"):
        inject_prose_slots("Qwen Count: {count}. 2.5-3B", FactualAnchors())
    # Repeated whitespace before a stripped count clause fails consistently across count=None/1.
    with pytest.raises(ValueError, match="repeated whitespace"):
        inject_prose_slots("Keep going.  Count: {count}.", FactualAnchors())
    # Printable non-ASCII musical accidentals pass control check.
    assert inject_prose_slots("Play {chord}!", FactualAnchors(chord="C\u266f")) == "Play C\u266f!"
    assert inject_prose_slots("Play {chord}!", FactualAnchors(chord="B\u266d")) == "Play B\u266d!"
    with pytest.raises(ValueError, match="repeated whitespace"):
        inject_prose_slots("Keep\u00a0\u00a0steady!", FactualAnchors())

    # Percussive chord=None and missing optional anchors emit natural fallbacks (no "None").
    fallback = inject_prose_slots(
        "Try {direction} on {chord}, {string_cue}. Check {count}!",
        FactualAnchors(),
    )
    assert fallback == "Try steady on this chord, that string. Check again!"
    assert "None" not in fallback
    assert inject_prose_slots("Count: {count}.", FactualAnchors()) == "Count: again."

    # Single-pass substitution rejects braces inside slot values so re-scanning is impossible.
    with pytest.raises(ValueError, match="brace"):
        inject_prose_slots(
            "On {chord}.",
            FactualAnchors(chord="{count}"),
        )
    with pytest.raises(ValueError, match="brace"):
        inject_prose_slots(
            "On {string_cue}.",
            FactualAnchors(string_cue="string }1"),
        )
    with pytest.raises(ValueError, match="brace"):
        inject_prose_slots(
            "Good job.",
            FactualAnchors(),
            action_cue="try {chord}",
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_template",
    [
        "Try {unknown_slot}.",
        "Try {chord:>5}.",
        "Try {chord!r}.",
        "Try {0.__class__}.",
        "Try {__globals__}.",
        "Try {}.",
        "Try {{chord}}.",
        "Try {chord.",
        "Try chord}.",
        "Double  space.",
        "Bad space !",
        "Empty () parens.",
        "Literal None value.",
        "Control\x00char.",
        "C1\u0085control.",
        "C1\u009bcontrol.",
        "Zero\u200bwidth.",
        "Bidi\u202eoverride.",
        "BOM\ufeffhere.",
        "Soft\u00adhyphen.",
        "Forbidden IDMT-SMT-Guitar!",
        "Forbidden \uff31wen2.5-3B!",
    ],
)
def test_inject_prose_slots_rejects_unsafe_templates(bad_template: str) -> None:
    with pytest.raises(ValueError):
        inject_prose_slots(bad_template, FactualAnchors(chord="G", count=1))


@pytest.mark.unit
def test_inject_prose_slots_validates_mutated_anchors_and_types() -> None:
    for field_name, bad_value in (
        ("chord", ""),
        ("chord", " G "),
        ("chord", "x" * 513),
        ("chord", "bad\x00"),
        ("chord", "bad\u202e"),
        ("chord", "IDMT-SMT-Guitar"),
        ("string_cue", ""),
        ("string_cue", "s\u200b1"),
        ("direction", "left"),
        ("count", 0),
        ("count", True),
    ):
        anchors = FactualAnchors()
        object.__setattr__(anchors, field_name, bad_value)
        with pytest.raises((TypeError, ValueError)):
            inject_prose_slots("Good beat.", anchors)

    anchors_dir_type = FactualAnchors()
    object.__setattr__(anchors_dir_type, "direction", 123)
    with pytest.raises(TypeError, match="anchors.direction"):
        inject_prose_slots("Good beat.", anchors_dir_type)

    with pytest.raises(TypeError, match="FactualAnchors"):
        inject_prose_slots("Good beat.", {"chord": "G"})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="template"):
        inject_prose_slots(123, FactualAnchors())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="action_cue"):
        inject_prose_slots("Good beat.", FactualAnchors(), action_cue=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CoachingSituation"):
        inject_prose_slots("Good beat.", FactualAnchors(), situation="hold")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="control"):
        inject_prose_slots("Good beat.", FactualAnchors(), action_cue="bad\u202ecue")
    with pytest.raises(ValueError, match="forbidden"):
        inject_prose_slots("Good beat.", FactualAnchors(), action_cue="Qwen2.5-3B")

    class _FakeAsciiStr(str):
        def isascii(self) -> bool:
            return True

        def isprintable(self) -> bool:
            return True

        def count(self, sub: str, *args: object) -> int:
            return 0

    with pytest.raises(TypeError, match="exact str"):
        inject_prose_slots(_FakeAsciiStr("Hello\u202e{unknown}"), FactualAnchors())
    bad_dir_sub = FactualAnchors()
    object.__setattr__(bad_dir_sub, "direction", _FakeAsciiStr("down"))
    with pytest.raises(TypeError, match="anchors.direction"):
        inject_prose_slots("Good beat.", bad_dir_sub)
    with pytest.raises(TypeError, match="exact str"):
        _find_unicode_control(_FakeAsciiStr("ok"))
