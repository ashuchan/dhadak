"""Unit tests for U7 5-layer deterministic anti-jargon, readability, and polarity verifier."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dhadak.diagnosis_aggregator import FactualAnchors, FaultKind
from dhadak.dsp import AbstainReason
from dhadak.output_verifier import (
    AGE_BAND_READABILITY_LIMITS,
    DISCOURAGING_TERMS,
    MAX_CANDIDATE_CHARS,
    PHYSICAL_ANALOGY_MAP,
    ReadabilityLimit,
    VerificationResult,
    VerifierLayer,
    compute_flesch_kincaid_grade,
    verify_coaching_output,
)
from dhadak.pedagogy_policy import LadderAction, LadderState, PolicyDirective
from dhadak.tab_json_schema import AGE_BANDS

_EX_ID = "guitar_open_em_g_intro"
_OTHER_ID = "guitar_open_c_am_intro"


def _make_directive(
    *,
    exercise_id: str = _EX_ID,
    anchors: FactualAnchors | None = None,
    primary_fault: FaultKind = FaultKind.PULSE_TIMING,
) -> PolicyDirective:
    return PolicyDirective(
        directive_id="dir_fedcba9876543210",
        primary_fault=primary_fault,
        exercise_id=exercise_id,
        simplification_tier="full_strum",
        target_bpm=60.0,
        factual_anchors=FactualAnchors() if anchors is None else anchors,
        abstain_reason=AbstainReason.NONE,
        retune_required=False,
        pause_session=False,
        fatigue_break_nudge=False,
        ladder_action=LadderAction.FAIL_RECORDED,
        detected_faults=(primary_fault,),
        next_state=LadderState(
            current_exercise_id=exercise_id,
            current_bpm=60.0,
            simplification_tier_index=0,
        ),
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "jargon_phrase",
    [
        "Keep 90 bpm!",
        "Keep 90bpm steady!",
        "Keep b.p.m. steady!",
        "Keep b-p-m steady!",
        "Keep b/p/m steady!",
        "Keep b'p'm steady!",
        "Keep b'pm steady!",
        "Keep 100 b/p/m!",
        "Keep b p m steady!",
        "Keep b\u2011p\u2011m steady!",
        "Keep b\u200bp\u200bm steady!",
        "Try \uff42\uff50\uff4d now!",
        "Play a 16th note!",
        "Play a 16\u200bth note!",
        "Play a 16'th note!",
        "Play 16thnote!",
        "Play 16thnotes!",
        "Play 16 th notes!",
        "Play sixteenth notes!",
        "Play s\u0131xteenth notes!",
        "Play sixteenthnote!",
        "Play an 8th note!",
        "Play 8thnote!",
        "Play eighth notes!",
        "Use rasg. here!",
        "Use r.a.s.g. here!",
        "Use r'a's'g here!",
        "Try rasgueado now!",
        "Watch your syncopation!",
        "That sounded syncopated!",
        "Try re-entrant tuning!",
        "Try re entrant tuning!",
        "Try re\u2011entrant tuning!",
        "Try reentrant tuning!",
        "Play an inversion!",
        "Play an invers\u0131on!",
        "Play inverted chords!",
        "Invert the chord!",
        "Try inverts!",
        "Feel the comp\u00e1s!",
        "Feel the compa\u0301s!",
        "Feel the compas!",
        "Count two compases!",
        "Play an arpeggio!",
        "Play arpegg\u0131o!",
        "Play arpeggiated notes!",
        "Try arpeggiation now!",
        "Use a barre shape!",
        "Try barr\u00e9 chords!",
        "Try barr\u00e9s there!",
        "Try barring there!",
        "Sharp by 10 cents!",
        "Sharp by cents's!",
        "Sharp by 10 cents's!",
        "Sharp by 10 c'ents!",
        "Sharp by 10cents!",
        "Try +15cents now!",
        "Check optical flow!",
        "Check opt\u0131cal flow!",
        "Check optical\u2011flow!",
        "Try opticalflow now!",
        "Check optical!",
        "Track your landmark!",
        "Track each keypoint!",
        "Try keypo\u0131nt!",
        "Keep the pendulum!",
        "Fix that ratio!",
        "Fix rat\u0131o!",
        "Hold 30 fps!",
        "Hold 30 f'ps!",
        "Hold 30fps now!",
        "Hold f-p-s high!",
        "Fix frame rate!",
        "Fix frame_rate!",
        "Fix framerate!",
        "Watch wrist flexion!",
        "Watch wrist flex\u0131on!",
        "Try translation now!",
        "Try translat\u0131on!",
        "Try translating hands!",
        "Try translators now!",
        # Bounded edit-distance-1 typos (insert, delete, substitute, adjacent transpose).
        "Try rasguead!",  # delete
        "Try rasgueadox!",  # insert
        "Try rasgueadx!",  # substitute
        "Try rasguedao!",  # transpose
        "Try syncopaton!",  # delete
        "Try syncopatino!",  # transpose
        "Try arpeggo!",  # delete
        "Try keypont!",  # delete
        "Try landmrak!",  # transpose
        "Try pendulm!",  # delete
        "Try flexon!",  # delete
        "Try optcal!",  # delete
        "Try xptical!",  # suffix-indexed substitute at index 0
        "Try re-entrnat!",  # 2-token fusion transpose
        "Try re entrnat!",  # 2-token space fusion
        "Try translaton!",  # delete
    ],
)
def test_layer1_rejects_jargon_evasions_and_typos(jargon_phrase: str) -> None:
    res = verify_coaching_output(jargon_phrase, _make_directive(), require_anchors=False)
    assert not res.passed
    assert VerifierLayer.JARGON.value in res.failed_layers


@pytest.mark.unit
@pytest.mark.parametrize(
    "plain_phrase",
    [
        "Keep a steady beat and pulse!",
        "Loose hand, loose wrist, happy string.",
        "Nice chord on the shiny metal line!",
        "Strum down like a soft wave.",
        "Flick like a fan with a hinge.",
        "Buzzy mosquito sound on the beat!",
        "Aim for the center celebration duration!",
        "Count eight, eights, compass, ration, patios!",
        "A bearing feels calm and bright.",
        "Try re play and re chord!",
        "Try a blue cue on table!",
        "Try optional play today!",
        "A cent's worth of calm!",
    ],
)
def test_layer1_avoids_false_positives_on_plain_eli5_words(plain_phrase: str) -> None:
    res = verify_coaching_output(plain_phrase, _make_directive(), require_anchors=False)
    assert VerifierLayer.JARGON.value not in res.failed_layers, res.reasons


@pytest.mark.unit
def test_accents_passes_layer1_but_fails_layer2() -> None:
    res = verify_coaching_output(
        "Play nice accents today!",
        _make_directive(),
        require_anchors=False,
    )
    assert not res.passed
    assert VerifierLayer.JARGON.value not in res.failed_layers
    assert VerifierLayer.ANALOGY.value in res.failed_layers


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw_term",
    [
        "fret wire",
        "fret'wire",
        "fret wires",
        "fret\u2011wire",
        "fret buzz",
        "fret'buzz",
        "fret buzzes",
        "rasgueado",
        "rasgueados",
        "wrist flexion",
        "wrist flexions",
        "wrist translation",
        "wrist translations",
        "dead string",
        "dead str\u0131ng",
        "dead strings",
        "golpe",
        "golpes",
        "chuck",
        "chucks",
        "chucking",
        "accent",
        "accents",
        "accented",
        "pulse drift",
        "pulse drifts",
        "chord switch",
        "chord'switch",
        "chord sw\u0131tch",
        "chord switches",
        "chord switching",
    ],
)
def test_layer2_rejects_raw_analogy_terms_even_with_analogy(raw_term: str) -> None:
    # Even pairing the raw term with its friendly analogy still fails Layer 2.
    text = f"Try {raw_term} shiny metal line!"
    res = verify_coaching_output(text, _make_directive(), require_anchors=False)
    assert not res.passed
    assert VerifierLayer.ANALOGY.value in res.failed_layers


@pytest.mark.unit
def test_layer2_allows_plain_buzz_pulse_and_neutral_analogy() -> None:
    assert PHYSICAL_ANALOGY_MAP["accent"] == "stronger beat push"
    assert "down" not in PHYSICAL_ANALOGY_MAP["accent"]
    assert "up" not in PHYSICAL_ANALOGY_MAP["accent"]
    res = verify_coaching_output(
        "Soft buzz on that pulse! Stronger beat push.",
        _make_directive(),
        require_anchors=False,
    )
    assert res.passed, res.reasons


@pytest.mark.unit
def test_layer3_readability_limits_fk_tone_think_controls_and_assets() -> None:
    assert frozenset(AGE_BAND_READABILITY_LIMITS) == AGE_BANDS
    assert "messy" in DISCOURAGING_TERMS

    # Exact word-count boundaries across all 4 age bands.
    for band, expected_max in (("6-8", 18), ("9-12", 24), ("13-17", 28), ("adult", 32)):
        ok_text = " ".join(["go"] * expected_max) + "."
        too_long = " ".join(["go"] * (expected_max + 1)) + "."
        assert verify_coaching_output(
            ok_text, _make_directive(), age_band=band, require_anchors=False
        ).passed
        res_over = verify_coaching_output(
            too_long, _make_directive(), age_band=band, require_anchors=False
        )
        assert not res_over.passed
        assert VerifierLayer.READABILITY_TONE.value in res_over.failed_layers

    # Sentence cap (2 passes, >2 fails, incl. NFKC-invariant ideographic full stop U+3002).
    assert verify_coaching_output("One! Two!", _make_directive(), require_anchors=False).passed
    res_sent = verify_coaching_output("One! Two! Three!", _make_directive(), require_anchors=False)
    assert VerifierLayer.READABILITY_TONE.value in res_sent.failed_layers
    res_cjk_sent = verify_coaching_output(
        "One\u3002Two\u3002Three\u3002", _make_directive(), require_anchors=False
    )
    assert VerifierLayer.READABILITY_TONE.value in res_cjk_sent.failed_layers

    # Exact Flesch-Kincaid grade tiering across all 4 age bands (5.0 / 7.0 / 9.0 / 10.0).
    fk_tiers = (
        ("Keep steady rhythm patterns on each bright bar.", "6-8", None),
        ("Practice smooth steady finger motions on every bar.", "9-12", "6-8"),
        ("Practice smooth steady playing together every single day.", "13-17", "9-12"),
        ("Practice gentle steady playing together every morning bar.", "adult", "13-17"),
    )
    for phrase, pass_band, fail_band in fk_tiers:
        assert verify_coaching_output(
            phrase, _make_directive(), age_band=pass_band, require_anchors=False
        ).passed
        if fail_band is not None:
            res_band = verify_coaching_output(
                phrase, _make_directive(), age_band=fail_band, require_anchors=False
            )
            assert VerifierLayer.READABILITY_TONE.value in res_band.failed_layers

    # Flesch-Kincaid grade calculation and floor >= 0.0.
    assert compute_flesch_kincaid_grade("") == 0.0
    assert compute_flesch_kincaid_grade("... !!") == 0.0
    assert compute_flesch_kincaid_grade("Go!") == 0.0
    assert compute_flesch_kincaid_grade("G C Em") == 0.0
    assert compute_flesch_kincaid_grade("12") == 0.0
    assert math.isclose(compute_flesch_kincaid_grade("blue table"), 2.89, abs_tol=1e-2)
    # Use multi-syllable prefixes so hyphen/apostrophe tokenization stays above the 0.0 clamp.
    grown_hyphen = compute_flesch_kincaid_grade("music melody grown-up")
    assert math.isclose(grown_hyphen, 6.62, abs_tol=1e-2)
    assert grown_hyphen == compute_flesch_kincaid_grade("music melody grown up")
    contraction_fk = compute_flesch_kincaid_grade("music melody don't")
    assert math.isclose(contraction_fk, 9.18, abs_tol=1e-2)
    assert contraction_fk == compute_flesch_kincaid_grade("music melody run")
    hard = "Simultaneously recalibrating extraordinary biomechanical articulation exercises."
    assert compute_flesch_kincaid_grade(hard) > 10.0
    res_fk = verify_coaching_output(
        hard, _make_directive(), age_band="adult", require_anchors=False
    )
    assert VerifierLayer.READABILITY_TONE.value in res_fk.failed_layers

    # Empty / punctuation-only / oversized fast-fail.
    for bad in ("", "!!! ...", "a " * (MAX_CANDIDATE_CHARS // 2 + 10)):
        res = verify_coaching_output(bad, _make_directive(), require_anchors=False)
        assert VerifierLayer.READABILITY_TONE.value in res.failed_layers

    # Discouraging tone, <think> (incl. truncated), braces, controls, bidi, forbidden assets.
    for bad_text in (
        "That sounded bad today!",
        "You are messy on that beat.",
        "Stop messing up that beat.",
        "No quitting now.",
        "You are an id\u0131ot!",
        "You will fa\u0131l!",
        "That was terr\u0131ble!",
        "Please give up now.",
        "You will never learn this.",
        "You are tone\u2011deaf!",
        "<think>secret</think> Play G!",
        "<th\u0131nk>secret</think> Play G!",
        "Play G! <think",
        "Play G! </think",
        "Play <\u200bthink> G!",
        "Play {chord} now!",
        "Play G} now!",
        "Play\x00G now!",
        "Play\x1cG now!",
        "Play\nguitar now!",
        "Play\u0085G now!",
        "Play\u200bG now!",
        "Play\u202eG now!",
        "Play\u2066G now!",
        "Play\ufeffG now!",
        "Play\u00adG now!",
        "Try IDMT-SMT-Guitar today!",
        "Try \u00cdDMT-SMT-Guitar today!",
        "Try Qwen2.5-3B today!",
        "Try Qw\u00e9n2.5-3B today!",
        "Try Qwe\u0301n2.5-3B today!",
    ):
        res = verify_coaching_output(bad_text, _make_directive(), require_anchors=False)
        assert not res.passed, f"expected fail for {bad_text!r}"
        assert VerifierLayer.READABILITY_TONE.value in res.failed_layers

    # Verify non-ASCII diacritic forbidden assets still fail on prevalidated=True fast path.
    from dhadak.output_verifier import _verify_coaching_output_checked

    for pre_bad in ("Try Qw\u00e9n2.5-3B today!", "Try \u00cdDMT-SMT-Guitar today!"):
        res_pre = _verify_coaching_output_checked(
            pre_bad,
            _make_directive(),
            candidate_exercise_id=None,
            age_band="6-8",
            allowed_ids=None,
            require_anchors=False,
            prevalidated=True,
        )
        assert not res_pre.passed
        assert VerifierLayer.READABILITY_TONE.value in res_pre.failed_layers


@pytest.mark.unit
def test_layer4_exercise_id_allowlist_and_token_scan() -> None:
    allowed = frozenset({_EX_ID, _OTHER_ID, "drill-two"})
    directive = _make_directive(exercise_id=_EX_ID)

    # Exact verbatim match and trailing sentence period pass.
    assert verify_coaching_output(
        f"Play {_EX_ID}.",
        directive,
        candidate_exercise_id=_EX_ID,
        allowed_exercise_ids=allowed,
        require_anchors=False,
    ).passed

    # Mismatched, missing-from-allowlist, and malformed candidate_exercise_id fail Layer 4 cleanly.
    for bad_id in (_OTHER_ID, "guitar_unknown_id", "", "bad id!", 123):
        res = verify_coaching_output(
            "Keep playing nice!",
            directive,
            candidate_exercise_id=bad_id,  # type: ignore[arg-type]
            allowed_exercise_ids=allowed,
            require_anchors=False,
        )
        assert not res.passed
        assert VerifierLayer.EXERCISE_ID.value in res.failed_layers

    # Foreign/suffixed/case-shifted/obfuscated IDs in prose fail Layer 4.
    for prose in (
        f"Try {_EX_ID}-alt!",
        f"Try {_EX_ID}.v2!",
        f"Try {_EX_ID.upper()}!",
        f"Try {_OTHER_ID}!",
        "Try guitar\uff3fopen_c_am_intro!",
        "Try drill-two!",
        "Try drill-two.",
        "Try drill-two..",
        "Try drill-two...",
        "Try drill-two.. Next!",
        "Try drill-two..next!",
        "Try drill-two...next!",
        "Try .drill-two!",
        "Try ...drill-two!",
        "Try ..drill-two!",
        "Try dr\u0131ll-two!",
        "Try dr\u0130ll-two!",
        "Try DR\u0130LL-TWO!",
        "Try DRILL-TWO!",
        "Try guitar\u200b_open_c_am_intro!",
    ):
        res = verify_coaching_output(
            prose,
            directive,
            allowed_exercise_ids=allowed,
            require_anchors=False,
        )
        assert not res.passed, f"expected Layer 4 fail for {prose!r}"
        assert VerifierLayer.EXERCISE_ID.value in res.failed_layers

    # Non-underscore directive IDs also reject altered, case-shifted, and Turkish-I variants.
    assert verify_coaching_output(
        "Play drill-two.",
        _make_directive(exercise_id="drill-two"),
        allowed_exercise_ids=allowed,
        require_anchors=False,
    ).passed
    for altered_non_underscore in (
        "Try DRILL-TWO!",
        "Try dr\u0131ll-two!",
        "Try drill-two.v2!",
        "Try .drill-two!",
        "Try drill-two..",
    ):
        res_alt = verify_coaching_output(
            altered_non_underscore,
            _make_directive(exercise_id="drill-two"),
            allowed_exercise_ids=allowed,
            require_anchors=False,
        )
        assert VerifierLayer.EXERCISE_ID.value in res_alt.failed_layers, altered_non_underscore

    # Directive ID absent from allowed_exercise_ids fails Layer 4; non-boundary substring passes.
    res_not_allowed = verify_coaching_output(
        "Keep playing nice!",
        directive,
        allowed_exercise_ids=frozenset({_OTHER_ID}),
        require_anchors=False,
    )
    assert VerifierLayer.EXERCISE_ID.value in res_not_allowed.failed_layers
    assert verify_coaching_output(
        "Keep xdrill-twoy nice!",
        directive,
        allowed_exercise_ids=allowed,
        require_anchors=False,
    ).passed
    # Single-ID allowlist (only directive_exercise_id) skips foreign-ID alternation cleanly.
    assert verify_coaching_output(
        "Keep playing nice!",
        directive,
        allowed_exercise_ids=frozenset({_EX_ID}),
        require_anchors=False,
    ).passed
    # Prefix-overlapping allowed IDs remain valid when the full directive ID is emitted.
    assert verify_coaching_output(
        "Play foo-bar-2.",
        _make_directive(exercise_id="foo-bar-2"),
        allowed_exercise_ids=frozenset({"foo-bar", "foo-bar-2"}),
        require_anchors=False,
    ).passed
    assert verify_coaching_output(
        "Play foo-bar.v2.",
        _make_directive(exercise_id="foo-bar.v2"),
        allowed_exercise_ids=frozenset({"foo-bar", "foo-bar.v2"}),
        require_anchors=False,
    ).passed
    assert verify_coaching_output(
        "Play foo-bar..v2.",
        _make_directive(exercise_id="foo-bar..v2"),
        allowed_exercise_ids=frozenset({"foo-bar", "foo-bar..v2", "v2"}),
        require_anchors=False,
    ).passed
    assert verify_coaching_output(
        "Play foo..bar.",
        _make_directive(exercise_id="foo..bar"),
        allowed_exercise_ids=frozenset({"foo..bar", "bar"}),
        require_anchors=False,
    ).passed
    from dhadak.output_verifier import _verify_coaching_output_checked

    for foreign_joined, target_id, allowed_set in (
        ("Play v2.drill-two!", _EX_ID, allowed),
        ("Try c-d.a-b!", "a-b", frozenset({"a-b", "c-d"})),
        ("Try c-d.Next!", "a-b", frozenset({"a-b", "c-d"})),
        ("Try x.b.c", "a-b", frozenset({"a-b", "b.c"})),
        ("Try b.c.x", "a-b", frozenset({"a-b", "b.c"})),
        ("Play b.c.Nice", "a-b", frozenset({"a-b", "b.c"})),
        ("Play x.a.b", "a.b", frozenset({"a.b", "c-d"})),
        ("Play a.b...", _EX_ID, frozenset({_EX_ID, "a.b"})),
        ("Play foo..bar!", "a-b", frozenset({"a-b", "foo..bar"})),
        ("Play foo-bar..v2!", "a-b", frozenset({"a-b", "foo-bar..v2"})),
        ("Play foo..bar..", "foo..bar", frozenset({"foo..bar"})),
        ("Play foo-bar..v2..", "foo-bar..v2", frozenset({"foo-bar..v2"})),
        ("Play .foo..bar", "foo..bar", frozenset({"foo..bar"})),
        ("Play foo..bar.Nice", "a-b", frozenset({"a-b", "foo..bar"})),
        ("Play foo..bar.y!", "foo..bar", frozenset({"foo..bar"})),
        ("Play x.foo..bar!", "foo..bar", frozenset({"foo..bar"})),
        ("Play foo-bar..v2.y!", "foo-bar..v2", frozenset({"foo-bar..v2"})),
    ):
        target_dir = _make_directive(exercise_id=target_id)
        for res in (
            verify_coaching_output(
                foreign_joined,
                target_dir,
                allowed_exercise_ids=allowed_set,
                require_anchors=False,
            ),
            _verify_coaching_output_checked(
                foreign_joined,
                target_dir,
                candidate_exercise_id=None,
                age_band="6-8",
                allowed_ids=allowed_set,
                require_anchors=False,
                prevalidated=True,
            ),
        ):
            assert VerifierLayer.EXERCISE_ID.value in res.failed_layers, (foreign_joined, res)
    for benign_dotted, allowed_set in (
        ("Play a.b nice!", frozenset({"a-b", "c-d"})),
        ("Play a.b nice!", frozenset({"a-b", "b.c"})),
        ("Play a..b nice!", frozenset({"a-b", "a.b"})),
    ):
        assert verify_coaching_output(
            benign_dotted,
            _make_directive(exercise_id="a-b"),
            allowed_exercise_ids=allowed_set,
            require_anchors=False,
        ).passed


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "target_id", "allowed_set"),
    [
        ("Try dr\u00edll-two!", "a-b", frozenset({"a-b", "drill-two"})),
        ("Try drill-tw\u00f3!", "a-b", frozenset({"a-b", "drill-two"})),
        ("Try drill-two\u0301!", "a-b", frozenset({"a-b", "drill-two"})),
        ("Try g_1\u0301!", "g_1", frozenset({"g_1"})),
        ("Try \u0301g_1!", "g_1", frozenset({"g_1"})),
        ("Try g_1\u00e9!", "g_1", frozenset({"g_1", "g_1e"})),
        ("Play a-b\u0130!", "a-b", frozenset({"a-b", "a-bi"})),
        ("Play a-b\u0131!", "a-b", frozenset({"a-b", "a-bi"})),
        ("Play \u0130a-b!", "a-b", frozenset({"a-b", "ia-b"})),
        ("Play \u0131a-b!", "a-b", frozenset({"a-b", "ia-b"})),
        ("Play g_1\u0130!", "g_1", frozenset({"g_1", "g_1i"})),
        ("Play g_1\u0131!", "g_1", frozenset({"g_1", "g_1i"})),
        ("Try \u0130g_1!", "g_1", frozenset({"g_1"})),
        ("Try dr\u0131ll-two!", "drill-two", frozenset({"drill-two"})),
        ("Try DR\u0130LL-TWO!", "drill-two", frozenset({"drill-two"})),
        (
            f"Play {_EX_ID}\u0130!",
            _EX_ID,
            frozenset({_EX_ID, f"{_EX_ID}i"}),
        ),
        (
            f"Play {_EX_ID}\u0131!",
            _EX_ID,
            frozenset({_EX_ID, f"{_EX_ID}i"}),
        ),
    ],
)
def test_layer4_rejects_diacritic_and_turkish_i_adjacent_ids(
    text: str,
    target_id: str,
    allowed_set: frozenset[str],
) -> None:
    from dhadak.output_verifier import _verify_coaching_output_checked

    directive = _make_directive(exercise_id=target_id)
    for prevalidated in (False, True):
        res = (
            _verify_coaching_output_checked(
                text,
                directive,
                candidate_exercise_id=None,
                age_band="6-8",
                allowed_ids=allowed_set,
                require_anchors=False,
                prevalidated=True,
            )
            if prevalidated
            else verify_coaching_output(
                text,
                directive,
                allowed_exercise_ids=allowed_set,
                require_anchors=False,
            )
        )
        assert not res.passed, (text, prevalidated, res)
        assert VerifierLayer.EXERCISE_ID.value in res.failed_layers, (text, prevalidated, res)


@pytest.mark.unit
@pytest.mark.parametrize(
    "negated",
    [
        "Don't strum down!",
        "Don\u2019t strum down!",
        "Don\u200b't strum down!",
        "Do not strum down!",
        "Doesn't strum down!",
        "Isn't a down strum!",
        "\u0131sn't a down strum!",
        "Aren't up today!",
        "Wouldn't strum down!",
        "Cannot strum down!",
        "Without strumming down!",
        "Never strum down!",
        "Avoid strumming down!",
        "Stop strumming down!",
        "Stop-strumming down!",
        "Stop just strumming down!",
        "Stop only strumming down!",
        "Stop really strumming down!",
        "Stop ever strumming down!",
        "Stop trying to strum down!",
        "Stop the down strum!",
        "Brush down! No downstrumming!",
        "Brush down! Stop downstrumming!",
        "Brush down! Not downstrumming!",
        "Brush down! No more downstrumming!",
        "Brush up! No upstrumming!",
        "Brush up! Stop upstrumming!",
        "Brush up! Not upstrumming!",
        "Not down!",
        "Not-down!",
        "Not just down!",
        "Not really down!",
        "Try not to strum down!",
        "Make sure not to brush down!",
        "Not a downstroke!",
        "No-down!",
        "No upstroke!",
        "No brushing down!",
        "No playing down!",
        "No move down!",
        "No hitting down!",
        "No pressing down!",
        "No swinging down!",
        "No more brushing down!",
        "No more down strums!",
        "No extra up strums!",
        "No longer strum down!",
        "No need to strum down!",
        "Skip down!",
        "Hold off on down!",
        "Up instead of down!",
        "Down instead of up!",
        "Rather than down!",
        "Opposite of down!",
    ],
)
def test_layer5_rejects_negation_traps_with_and_without_direction(negated: str) -> None:
    for anchors in (FactualAnchors(), FactualAnchors(direction="down")):
        res = verify_coaching_output(
            negated,
            _make_directive(anchors=anchors),
            require_anchors=False,
        )
        assert not res.passed
        assert VerifierLayer.POLARITY_ANCHORS.value in res.failed_layers


@pytest.mark.unit
def test_layer5_direction_conflicts_grown_up_and_verbatim_anchor_checks() -> None:
    # PAIN_BREAK grown-up variants pass Layer 5.
    for text in (
        "Stop and rest your hand. Tell a grown-up.",
        "Rest now. Tell your grown-ups!",
        "Rest now. Tell a grown\u2011up!",
    ):
        res = verify_coaching_output(
            text,
            _make_directive(anchors=FactualAnchors(direction="down")),
            require_anchors=False,
        )
        assert res.passed, res.reasons

    # Opposite direction conflicts fail Layer 5.
    for anchors, text in (
        (FactualAnchors(direction="down"), "Brush down and up!"),
        (FactualAnchors(direction="down"), "Brush down, try upward!"),
        (FactualAnchors(direction="down"), "Brush down, nice upstroke!"),
        (FactualAnchors(direction="down"), "Brush down, try an upstrum!"),
        (FactualAnchors(direction="down"), "Brush down, try upstrums!"),
        (FactualAnchors(direction="down"), "Brush down, try upstrumming!"),
        (FactualAnchors(direction="up"), "Brush up and down!"),
        (FactualAnchors(direction="up"), "Brush up, try downward!"),
        (FactualAnchors(direction="up"), "Brush up, nice downstroke!"),
        (FactualAnchors(direction="up"), "Brush up, try a downstrum!"),
        (FactualAnchors(direction="up"), "Brush up, try downstrums!"),
        (FactualAnchors(direction="up"), "Brush up, try downstrumming!"),
    ):
        res = verify_coaching_output(text, _make_directive(anchors=anchors), require_anchors=True)
        assert VerifierLayer.POLARITY_ANCHORS.value in res.failed_layers

    # Encouraging phrases resembling negation action stems do not false-positive Layer 5.
    for safe_phrase in (
        "No pressure, enjoy the beat!",
        "No gold star needed yet!",
        "No upbeat rush, stay calm!",
        "No movie magic needed here!",
        "Not upset at all, keep playing!",
    ):
        res_safe = verify_coaching_output(safe_phrase, _make_directive(), require_anchors=False)
        assert VerifierLayer.POLARITY_ANCHORS.value not in res_safe.failed_layers, res_safe.reasons

    # Verbatim anti-spoofing anchor checks on raw text.
    spoof_cases = (
        (FactualAnchors(chord="A"), "Take a calm breath!"),
        (FactualAnchors(chord="A"), "Play Am today!"),
        (FactualAnchors(chord="C"), "Clap on the beat!"),
        (FactualAnchors(chord="C"), "Play C/G now!"),
        (FactualAnchors(chord="C"), "Play C\u2215G now!"),
        (FactualAnchors(chord="C"), "Play C\u2044G now!"),
        (FactualAnchors(chord="C"), "Play C+ now!"),
        (FactualAnchors(chord="C"), "Play C\u00b0 now!"),
        (FactualAnchors(chord="C"), "Play C\u00f8 now!"),
        (FactualAnchors(chord="C"), "Play C\u00d8 now!"),
        (FactualAnchors(chord="C"), "Play C\u0394 now!"),
        (FactualAnchors(chord="C"), "Play C\u2206 now!"),
        (FactualAnchors(chord="C"), "Play C\uff03 now!"),
        (FactualAnchors(chord="C"), "Play C\uff0fG now!"),
        (FactualAnchors(chord="C"), "Play C\u266e now!"),
        (FactualAnchors(chord="C"), "Play C\u266f now!"),
        (FactualAnchors(chord="C"), "Play C\u266d now!"),
        (FactualAnchors(chord="B"), "Play B\u266d now!"),
        (FactualAnchors(chord="G"), "Play G\uff17 now!"),
        (FactualAnchors(chord="G"), "Play G\uff4d now!"),
        (FactualAnchors(count=2), "Play 2\uff10 times!"),
        (FactualAnchors(chord="Em"), "Play Em7 now!"),
        (FactualAnchors(chord="Em"), "Play E\u200bm now!"),
        (FactualAnchors(count=1), "Play 12 times!"),
        (FactualAnchors(string_cue="string 2", count=2), "Check string 2 now!"),
        (FactualAnchors(string_cue="string 1"), "Check str\u0131ng 1!"),
        (FactualAnchors(string_cue="string 1"), "Check str\u0130ng 1!"),
        (FactualAnchors(chord="G6", count=6), "Play G6 smoothly!"),
        (FactualAnchors(direction="down"), "Use a downstroke!"),
        (FactualAnchors(string_cue="string 1"), "Check that string!"),
    )
    for anchors, text in spoof_cases:
        res = verify_coaching_output(text, _make_directive(anchors=anchors), require_anchors=True)
        assert VerifierLayer.POLARITY_ANCHORS.value in res.failed_layers, (
            f"expected missing anchor for {anchors} in {text!r}"
        )

    # Positive verbatim anchor checks (case-insensitive direction, exact count, exact chord case).
    assert verify_coaching_output(
        "Brush DOWN on A! Count: 2.",
        _make_directive(anchors=FactualAnchors(chord="A", direction="down", count=2)),
        require_anchors=True,
    ).passed
    assert (
        VerifierLayer.POLARITY_ANCHORS.value
        in verify_coaching_output(
            "Brush down on a! Count: 2.",
            _make_directive(anchors=FactualAnchors(chord="A", direction="down", count=2)),
            require_anchors=True,
        ).failed_layers
    )

    # Valid chord-adjacent prose still passes ("C + G", "C!", "C-shape").
    for ok_chord_text in ("Play C + G!", "Play C!", "Try a C-shape!"):
        assert verify_coaching_output(
            ok_chord_text,
            _make_directive(anchors=FactualAnchors(chord="C")),
            require_anchors=True,
        ).passed

    # Exact-str enforcement blocks spoofed str subclasses on direct API calls.
    class _SpoofId(str):
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            return other == _EX_ID or str.__eq__(self, other)

        def __ne__(self, other: object) -> bool:
            return False

    res_spoof_id = verify_coaching_output(
        "Keep playing nice!",
        _make_directive(),
        candidate_exercise_id=_SpoofId(_OTHER_ID),
        allowed_exercise_ids=frozenset({_EX_ID, _OTHER_ID}),
        require_anchors=False,
    )
    assert VerifierLayer.EXERCISE_ID.value in res_spoof_id.failed_layers
    res_spoof_exact = verify_coaching_output(
        "Keep playing nice!",
        _make_directive(),
        candidate_exercise_id=_SpoofId(_EX_ID),
        allowed_exercise_ids=frozenset({_EX_ID, _OTHER_ID}),
        require_anchors=False,
    )
    assert VerifierLayer.EXERCISE_ID.value in res_spoof_exact.failed_layers
    with pytest.raises(TypeError, match="exact str"):
        verify_coaching_output(
            "Good.",
            _make_directive(),
            allowed_exercise_ids=frozenset({_SpoofId(_EX_ID)}),
        )
    with pytest.raises(TypeError, match="exact str"):
        verify_coaching_output(_SpoofId("Good."), _make_directive())
    with pytest.raises(TypeError, match="exact str"):
        compute_flesch_kincaid_grade(_SpoofId("Good."))

    # require_anchors=False skips missing anchor checks while keeping negation traps.
    assert verify_coaching_output(
        "Keep a steady beat!",
        _make_directive(anchors=FactualAnchors(chord="G", count=2)),
        require_anchors=False,
    ).passed


@pytest.mark.unit
def test_compound_failure_ordering_invariants_and_caller_contracts() -> None:
    directive = _make_directive(anchors=FactualAnchors(chord="G", direction="down", count=2))
    text = f"Keep b\u200bp\u200bm, raw golpe, you are ba\u200bd, try {_OTHER_ID}, don't strum up!"
    res = verify_coaching_output(
        text,
        directive,
        allowed_exercise_ids=frozenset({_EX_ID, _OTHER_ID}),
        require_anchors=True,
    )
    assert not res.passed
    assert res.failed_layers == (
        VerifierLayer.JARGON.value,
        VerifierLayer.ANALOGY.value,
        VerifierLayer.READABILITY_TONE.value,
        VerifierLayer.EXERCISE_ID.value,
        VerifierLayer.POLARITY_ANCHORS.value,
    )

    # VerificationResult and ReadabilityLimit invariants.
    lim = ReadabilityLimit(max_words=18, max_sentences=2, max_fk_grade=5.0)
    assert lim.max_words == 18
    with pytest.raises(ValueError, match="max_words"):
        ReadabilityLimit(max_words=0, max_sentences=2, max_fk_grade=5.0)
    with pytest.raises(ValueError, match="max_words"):
        ReadabilityLimit(max_words=65, max_sentences=2, max_fk_grade=5.0)
    with pytest.raises(ValueError, match="max_sentences"):
        ReadabilityLimit(max_words=18, max_sentences=0, max_fk_grade=5.0)
    with pytest.raises(ValueError, match="max_sentences"):
        ReadabilityLimit(max_words=18, max_sentences=5, max_fk_grade=5.0)
    with pytest.raises(ValueError, match="max_fk_grade"):
        ReadabilityLimit(max_words=18, max_sentences=2, max_fk_grade=0.5)
    with pytest.raises(ValueError, match="max_fk_grade"):
        ReadabilityLimit(max_words=18, max_sentences=2, max_fk_grade=20.1)
    with pytest.raises(ValueError, match="passed"):
        VerificationResult(passed=True, failed_layers=(VerifierLayer.JARGON.value,), reasons=("x",))
    with pytest.raises(ValueError, match="reasons"):
        VerificationResult(passed=False, failed_layers=(VerifierLayer.JARGON.value,), reasons=())
    with pytest.raises(TypeError, match="tuple"):
        VerificationResult(passed=True, failed_layers=[], reasons=())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tuple"):
        VerificationResult(passed=True, failed_layers=(), reasons=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="layer"):
        VerificationResult(passed=False, failed_layers=("bogus",), reasons=("x",))
    with pytest.raises(ValueError, match="non-empty"):
        VerificationResult(passed=False, failed_layers=(VerifierLayer.JARGON.value,), reasons=("",))

    # Caller contract errors.
    with pytest.raises(TypeError, match="str"):
        verify_coaching_output(123, directive)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PolicyDirective"):
        verify_coaching_output("Good.", "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="str"):
        compute_flesch_kincaid_grade(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allowed_exercise_ids"):
        verify_coaching_output("Good.", directive, allowed_exercise_ids=[_EX_ID])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allowed_exercise_ids item"):
        verify_coaching_output("Good.", directive, allowed_exercise_ids=frozenset({"bad id!"}))
    with pytest.raises(ValueError, match="age_band"):
        verify_coaching_output("Good.", directive, age_band="toddler")


_CHILD_DIRECTIVE_SETUP = """
import math, sys, time
from dhadak.diagnosis_aggregator import FactualAnchors, FaultKind
from dhadak.dsp import AbstainReason
from dhadak.output_verifier import (
    MAX_CANDIDATE_CHARS,
    VerifierLayer,
    _verify_coaching_output_checked,
    verify_coaching_output,
)
from dhadak.pedagogy_policy import LadderAction, LadderState, PolicyDirective

assert sys.gettrace() is None
if hasattr(sys, "monitoring"):
    assert sys.monitoring.get_tool(sys.monitoring.COVERAGE_ID) is None
ex_id = "guitar_open_em_g_intro"
directive = PolicyDirective(
    directive_id="dir_fedcba9876543210",
    primary_fault=FaultKind.PULSE_TIMING,
    exercise_id=ex_id,
    simplification_tier="full_strum",
    target_bpm=60.0,
    factual_anchors=FactualAnchors(),
    abstain_reason=AbstainReason.NONE,
    retune_required=False,
    pause_session=False,
    fatigue_break_nudge=False,
    ladder_action=LadderAction.FAIL_RECORDED,
    detected_faults=(FaultKind.PULSE_TIMING,),
    next_state=LadderState(
        current_exercise_id=ex_id,
        current_bpm=60.0,
        simplification_tier_index=0,
    ),
)
"""


def _run_uninstrumented_python(script: str) -> None:
    """Execute a timing script in a clean child interpreter without coverage tracing."""
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COV_", "COVERAGE_"))}
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    proc = subprocess.run(
        [sys.executable, "-B", "-"],
        input=script,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"uninstrumented perf check failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "anchors", "require_anchors", "allowed_ids"),
    [
        ("D\u043en't strum down!", FactualAnchors(direction="down"), True, None),
        ("Keep 90 b\u0440m!", FactualAnchors(), False, None),
        ("That sounded b\u0430d!", FactualAnchors(), False, None),
        ("<th\u0456nk>secret</th\u0456nk> Play G!", FactualAnchors(), False, None),
        ("Try IDMT-SMT-Gu\u0456tar!", FactualAnchors(), False, None),
        ("Brush down, try u\u0440!", FactualAnchors(direction="down"), True, None),
        ("Try dr\u0456ll-two!", FactualAnchors(), False, frozenset({_EX_ID, "drill-two"})),
        ("Play C\u03b47!", FactualAnchors(), False, None),
    ],
)
def test_layer3_rejects_cross_script_confusables(
    text: str,
    anchors: FactualAnchors,
    require_anchors: bool,
    allowed_ids: frozenset[str] | None,
) -> None:
    from dhadak.output_verifier import _verify_coaching_output_checked

    directive = _make_directive(anchors=anchors)
    for res in (
        verify_coaching_output(
            text,
            directive,
            allowed_exercise_ids=allowed_ids,
            require_anchors=require_anchors,
        ),
        _verify_coaching_output_checked(
            text,
            directive,
            candidate_exercise_id=None,
            age_band="6-8",
            allowed_ids=allowed_ids,
            require_anchors=require_anchors,
            prevalidated=True,
        ),
    ):
        assert not res.passed
        assert VerifierLayer.READABILITY_TONE.value in res.failed_layers
        assert any("disallowed non-ASCII alphabetic char" in r for r in res.reasons), res.reasons


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "Play C\u00f87!",
        "Play C\u00d87!",
        "Play C\u03947!",
        "Play C\u22067!",
        "Keep a nice e\u0301asy beat!",
        "Play \uff27 now!",
        "Let\u2019s play \u0130n time!",
        "Keep \u017fmooth \u212aeys!",
    ],
)
def test_layer3_allows_chord_quality_and_folded_latin_chars(text: str) -> None:
    from dhadak.output_verifier import _verify_coaching_output_checked

    directive = _make_directive()
    for res in (
        verify_coaching_output(text, directive, require_anchors=False),
        _verify_coaching_output_checked(
            text,
            directive,
            candidate_exercise_id=None,
            age_band="6-8",
            allowed_ids=None,
            require_anchors=False,
            prevalidated=True,
        ),
    ):
        assert VerifierLayer.READABILITY_TONE.value not in res.failed_layers
        assert res.passed


@pytest.mark.unit
def test_think_tag_regex_linear_under_5ms_p95() -> None:
    directive = _make_directive()
    payloads = ("<" + (" " * 510) + "x", "<" + (" " * 255) + "/" + (" " * 254) + "x")
    for payload in payloads:
        assert len(payload) == MAX_CANDIDATE_CHARS
        assert verify_coaching_output(payload, directive, require_anchors=False).passed

    _run_uninstrumented_python(
        _CHILD_DIRECTIVE_SETUP
        + """
for payload in ("<" + (" " * 510) + "x", "<" + (" " * 255) + "/" + (" " * 254) + "x"):
    assert len(payload) == MAX_CANDIDATE_CHARS
    for _ in range(5):
        assert verify_coaching_output(payload, directive, require_anchors=False).passed
    latencies_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        res = verify_coaching_output(payload, directive, require_anchors=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.passed
    latencies_ms.sort()
    p95_idx = math.ceil(0.95 * len(latencies_ms)) - 1
    assert latencies_ms[p95_idx] < 5.0, f"ReDoS p95 {latencies_ms[p95_idx]:.3f} ms >= 5 ms"
"""
    )


@pytest.mark.unit
def test_layer4_1000_ids_non_ascii_curly_apostrophe_and_fuzzy_stem_label() -> None:
    from dhadak.output_verifier import _build_layer4_matcher, _verify_coaching_output_checked

    # Verify canonical stem label in fuzzy diagnostics (not echoing typo as stem).
    fuzzy_res = verify_coaching_output("Try rasguedao!", _make_directive(), require_anchors=False)
    assert not fuzzy_res.passed
    assert any("~= 'rasgueado'" in r for r in fuzzy_res.reasons), fuzzy_res.reasons

    # Verify deterministic correctness and cache hits under coverage across 4 1,000-ID catalogs.
    catalogs = (
        frozenset({_EX_ID, *(f"drill_{i:04d}" for i in range(999))}),
        frozenset({_EX_ID, *(f"a{i % 26}_{i:04d}" for i in range(999))}),
        frozenset({_EX_ID, *(f"d{i}_" + ("x" * ((i % 35) + 1)) for i in range(999))}),
        frozenset({_EX_ID, *(f"song_{i:04d}_" + ("a" * 40) for i in range(999))}),
    )
    directive = _make_directive()
    text = ("don\u2019t rush e\u0301xamples syndicaton " * 20)[:MAX_CANDIDATE_CHARS]
    for many_ids in catalogs:
        before_hits = _build_layer4_matcher.cache_info().hits
        for _ in range(3):
            res = _verify_coaching_output_checked(
                text,
                directive,
                candidate_exercise_id=None,
                age_band="6-8",
                allowed_ids=many_ids,
                require_anchors=False,
            )
            assert not res.passed
            assert VerifierLayer.JARGON.value not in res.failed_layers
            assert VerifierLayer.EXERCISE_ID.value not in res.failed_layers
            assert VerifierLayer.POLARITY_ANCHORS.value in res.failed_layers
        assert _build_layer4_matcher.cache_info().hits >= before_hits + 2

    # Run strict wall-clock cold/p95 SLA checks uninstrumented (decoupled from --cov-branch).
    _run_uninstrumented_python(
        _CHILD_DIRECTIVE_SETUP
        + """
text = ("don\\u2019t rush e\\u0301xamples syndicaton " * 20)[:MAX_CANDIDATE_CHARS]
# Warm regex/module internals on an unrelated tiny catalog before timing cold 1,000-ID builds.
_verify_coaching_output_checked(
    text,
    directive,
    candidate_exercise_id=None,
    age_band="6-8",
    allowed_ids=frozenset({ex_id, "warmup_id"}),
    require_anchors=False,
)
catalogs = (
    frozenset({ex_id, *(f"drill_{i:04d}" for i in range(999))}),
    frozenset({ex_id, *(f"a{i % 26}_{i:04d}" for i in range(999))}),
    frozenset({ex_id, *(f"d{i}_" + ("x" * ((i % 35) + 1)) for i in range(999))}),
    frozenset({ex_id, *(f"song_{i:04d}_" + ("a" * 40) for i in range(999))}),
)
for many_ids in catalogs:
    t_cold = time.perf_counter()
    warm = _verify_coaching_output_checked(
        text,
        directive,
        candidate_exercise_id=None,
        age_band="6-8",
        allowed_ids=many_ids,
        require_anchors=False,
    )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    assert cold_ms < 25.0, f"Layer 4 cold build too slow: {cold_ms:.2f} ms"
    assert not warm.passed
    assert VerifierLayer.JARGON.value not in warm.failed_layers
    assert VerifierLayer.EXERCISE_ID.value not in warm.failed_layers
    assert VerifierLayer.POLARITY_ANCHORS.value in warm.failed_layers
    latencies_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        res = _verify_coaching_output_checked(
            text,
            directive,
            candidate_exercise_id=None,
            age_band="6-8",
            allowed_ids=many_ids,
            require_anchors=False,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert not res.passed
        assert VerifierLayer.JARGON.value not in res.failed_layers
        assert VerifierLayer.EXERCISE_ID.value not in res.failed_layers
        assert VerifierLayer.POLARITY_ANCHORS.value in res.failed_layers
    latencies_ms.sort()
    p95_idx = math.ceil(0.95 * len(latencies_ms)) - 1
    assert latencies_ms[p95_idx] < 5.0, (
        f"Layer 4 1000-ID non-ASCII p95 {latencies_ms[p95_idx]:.3f} ms >= 5 ms"
    )
"""
    )
