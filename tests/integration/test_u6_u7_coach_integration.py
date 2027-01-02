"""Integration tests: real U4/U5/U6 -> U7 CoachRenderer, latency, provider, privacy, exports."""

from __future__ import annotations

import math
import time
from array import array
from pathlib import Path

import pytest

import dhadak
from dhadak.audio_capture import NATIVE_SAMPLE_RATE_HZ, LoopbackSource
from dhadak.coach_renderer import CoachingCandidate, CoachRenderer, RenderedCoaching
from dhadak.diagnosis_aggregator import (
    AggregatorConfig,
    FactualAnchors,
    FaultKind,
    _event_chord_symbol,
    aggregate_diagnosis,
)
from dhadak.drill_catalog import load_starter_drill, load_starter_drills
from dhadak.dsp import AbstainReason
from dhadak.eli5_templates import CoachingSituation
from dhadak.instrument_profile import get_seed_profile
from dhadak.output_verifier import MAX_CANDIDATE_CHARS, VerificationResult, VerifierLayer
from dhadak.pedagogy_policy import (
    DrillGraph,
    LadderAction,
    PolicyDirective,
    evaluate_policy,
    initial_ladder_state,
)
from dhadak.playability_validator import event_to_chord_voicing
from dhadak.strum_scorer import ExpectedSlot, StrumBarRequest, score_strum_bar_json
from dhadak.tab_json_schema import TabLesson
from dhadak.telemetry_schema import (
    AccentLevel,
    DiagnosticTelemetryFrame,
    GestureType,
    StrokeLabel,
    Subdivision,
    TimingDriftLabel,
    from_json,
)
from tests.fixtures.audio_synth import generate_chord_strum, generate_mute_burst
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
_GESTURE_MAP = {
    "strum": GestureType.STRUM,
    "chuck": GestureType.CHUCK,
    "palm_mute": GestureType.PALM_MUTE,
}
_ACCENT_MAP = {
    "strong": AccentLevel.STRONG,
    "normal": AccentLevel.NORMAL,
    "light": AccentLevel.LIGHT,
    "ghost": AccentLevel.GHOST,
}
_ACCENT_GAIN = {"strong": 1.0, "normal": 0.55, "light": 0.30, "ghost": 0.25}


class _StubProvider:
    def __init__(self, outcome: object, *, raise_exc: Exception | None = None) -> None:
        self._outcome = outcome
        self._raise_exc = raise_exc

    def propose_candidate(
        self,
        directive: PolicyDirective,
        situation: CoachingSituation,
        *,
        age_band: str,
        bar_index: int,
        drill_seed: int,
    ) -> CoachingCandidate | None:
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._outcome  # type: ignore[return-value]


def _mix(dst: array, src: array, gain: float = 1.0) -> None:
    for i in range(min(len(dst), len(src))):
        dst[i] = max(-1.0, min(1.0, dst[i] + src[i] * gain))


def _synth_and_score(
    lesson: TabLesson,
    profile_id: str,
    *,
    bpm: float = 60.0,
    delay_from_slot: int | None = None,
    delay_s: float = 0.0,
    stray_open_slot: int | None = None,
    stray_strings: tuple[int, ...] = (),
    tuning_offset_cents_max: float = 1.5,
    silence: bool = False,
) -> DiagnosticTelemetryFrame:
    profile = get_seed_profile(profile_id)
    beat_dur_ms = 60_000.0 / bpm
    bar_dur_ms = beat_dur_ms * lesson.meter.num
    dur_s = bar_dur_ms / 1000.0 + 0.6
    n_samples = int(round(dur_s * NATIVE_SAMPLE_RATE_HZ))
    buf = array("f", [0.0]) * n_samples
    beat_s = 60.0 / bpm
    slots: list[ExpectedSlot] = []

    for idx, ev in enumerate(lesson.events):
        beat_pos = float(ev.beat_slot) - 1.0
        subdiv = Subdivision.QUARTER if round(beat_pos % 1.0, 2) == 0.0 else Subdivision.EIGHTH
        if ev.gesture.type in ("chuck", "golpe"):
            chord = event_to_chord_voicing(lesson.events[0], profile_id, capo_fret=0)
            direction = StrokeLabel.CHUCK
            gesture = GestureType.CHUCK
        else:
            chord = event_to_chord_voicing(ev, profile_id, capo_fret=0)
            direction = StrokeLabel.DOWN if ev.gesture.direction == "down" else StrokeLabel.UP
            gesture = _GESTURE_MAP[ev.gesture.type]
        slots.append(
            ExpectedSlot(
                beat_position=beat_pos,
                chord=chord,
                subdivision=subdiv,
                expected_direction=direction,
                gesture=gesture,
                accent=_ACCENT_MAP[ev.accent],
            )
        )
        if silence:
            continue
        onset_s = beat_pos * beat_s + (
            delay_s if delay_from_slot is not None and idx >= delay_from_slot else 0.0
        )
        if ev.gesture.type in ("chuck", "golpe"):
            seg = generate_mute_burst(dur_s, onset_s=onset_s, kind="chuck", seed=idx + 10)
            _mix(buf, seg, gain=_ACCENT_GAIN[ev.accent])
        else:
            frets = ev.voicings_for(profile_id)[0]
            extra = stray_strings if stray_open_slot is not None and idx == stray_open_slot else ()
            seg = generate_chord_strum(
                profile.midi_tuning,
                frets,
                onset_s=onset_s,
                direction="D" if ev.gesture.direction == "down" else "U",
                duration_s=dur_s,
                pluck_dur_s=max(0.25, min(0.35, beat_s * 0.8)),
                gain=_ACCENT_GAIN[ev.accent],
                stray_open_strings=extra,
                seed=idx + 1,
            )
            _mix(buf, seg, gain=1.0)

    req = StrumBarRequest(
        exercise_id=lesson.lesson_id,
        bar_index=0,
        meter_num=lesson.meter.num,
        meter_den=lesson.meter.den,
        target_bpm=bpm,
        bar_start_ms=0.0,
        bar_duration_ms=bar_dur_ms,
        swing_ratio=lesson.meter.swing_ratio,
        loopback_offset_ms=0.0,
        loopback_source=LoopbackSource.CHIRP_SAFE_DB,
        tuning_offset_cents_max=tuning_offset_cents_max,
        expected_slots=tuple(slots),
    )
    return from_json(score_strum_bar_json(buf, profile, req, sample_rate_hz=NATIVE_SAMPLE_RATE_HZ))


def _make_playing_directive(
    exercise_id: str,
    fault: FaultKind,
    anchors: FactualAnchors,
    *,
    completed_exercise_ids: frozenset[str] = frozenset(),
    action: LadderAction = LadderAction.FAIL_RECORDED,
    fatigue_break_nudge: bool = False,
) -> PolicyDirective:
    state = initial_ladder_state(
        DrillGraph(load_starter_drills()),
        exercise_id=exercise_id,
        completed_exercise_ids=completed_exercise_ids,
    )
    return PolicyDirective(
        directive_id="dir_0011223344556677",
        primary_fault=fault,
        exercise_id=exercise_id,
        simplification_tier="full_strum",
        target_bpm=60.0,
        factual_anchors=anchors,
        abstain_reason=AbstainReason.NONE,
        retune_required=False,
        pause_session=False,
        fatigue_break_nudge=fatigue_break_nudge,
        ladder_action=action,
        detected_faults=(fault,),
        next_state=state,
    )


@pytest.mark.integration
def test_u4_u5_u6_u7_end_to_end_template_rendering_and_privacy(tmp_path: Path) -> None:
    with assert_no_raw_media_written(REPO_ROOT), assert_no_raw_media_written(tmp_path):
        drills = load_starter_drills()
        graph = DrillGraph(drills)
        renderer = CoachRenderer(drill_graph=graph, default_age_band="6-8")
        em_g = load_starter_drill("guitar_open_em_g_intro")
        c_am = load_starter_drill("guitar_open_c_am_intro")
        state = initial_ladder_state(graph)

        # Clean rep -> CLEAN_PROGRESS, then streak 3 -> SPEED_UP -> MASTERY_WIN.
        clean_frame = _synth_and_score(em_g, "guitar_steel_standard")
        clean_sum = aggregate_diagnosis([clean_frame], lesson=em_g)
        d1 = evaluate_policy(clean_sum, state, graph, elapsed_seconds=10.0)
        r1 = renderer.render(d1, bar_index=0, drill_seed=1)
        assert r1.situation == CoachingSituation.CLEAN_PROGRESS
        assert r1.source == "template"
        assert r1.used_fallback is False
        assert r1.ai_badge_required is False
        assert r1.verification.passed is True

        d2 = evaluate_policy(clean_sum, d1.next_state, graph, elapsed_seconds=10.0)
        d3 = evaluate_policy(clean_sum, d2.next_state, graph, elapsed_seconds=10.0)
        assert d3.ladder_action == LadderAction.SPEED_UP
        r3 = renderer.render(d3, bar_index=2, drill_seed=1)
        assert r3.situation == CoachingSituation.MASTERY_WIN

        # SILENT abstain -> ABSTAIN.
        silent_frame = _synth_and_score(em_g, "guitar_steel_standard", silence=True)
        d_abs = evaluate_policy(aggregate_diagnosis([silent_frame], lesson=em_g), state, graph)
        assert (
            renderer.render(d_abs, bar_index=0, drill_seed=0).situation == CoachingSituation.ABSTAIN
        )

        # DETUNED -> RETUNE.
        detuned_frame = _synth_and_score(
            em_g, "guitar_steel_standard", tuning_offset_cents_max=30.0
        )
        d_ret = evaluate_policy(aggregate_diagnosis([detuned_frame], lesson=em_g), state, graph)
        assert (
            renderer.render(d_ret, bar_index=0, drill_seed=0).situation == CoachingSituation.RETUNE
        )

        # PAIN_STOP -> PAIN_BREAK.
        d_pain = evaluate_policy(clean_sum, state, graph, pain_stop=True)
        r_pain = renderer.render(d_pain, bar_index=0, drill_seed=0)
        assert r_pain.situation == CoachingSituation.PAIN_BREAK
        assert "grown-up" in r_pain.text

        # Fatigue break nudge -> FATIGUE_BREAK (even on playing fault, no RuntimeError).
        d_fat = evaluate_policy(clean_sum, state, graph, elapsed_seconds=900.0)
        assert (
            renderer.render(d_fat, bar_index=0, drill_seed=0).situation
            == CoachingSituation.FATIGUE_BREAK
        )
        d_fat_fault = _make_playing_directive(
            em_g.lesson_id,
            FaultKind.ARTICULATION_BUZZ,
            FactualAnchors(chord="Em", string_cue="string 1", count=1),
            fatigue_break_nudge=True,
        )
        assert (
            renderer.render(d_fat_fault, bar_index=0, drill_seed=0).situation
            == CoachingSituation.FATIGUE_BREAK
        )

        # Stray open string on C/Am -> BUZZ with "string 1", and 3rd fail -> AUTO_SIMPLIFY.
        c_state = initial_ladder_state(
            graph,
            exercise_id="guitar_open_c_am_intro",
            completed_exercise_ids=frozenset({"guitar_open_em_g_intro"}),
        )
        stray_frame = _synth_and_score(
            c_am,
            "guitar_steel_standard",
            stray_open_slot=0,
            stray_strings=(0,),
        )
        stray_sum = aggregate_diagnosis([stray_frame], lesson=c_am)
        d_b1 = evaluate_policy(stray_sum, c_state, graph)
        r_b1 = renderer.render(d_b1, bar_index=0, drill_seed=0)
        assert r_b1.situation == CoachingSituation.BUZZ
        assert "string 1" in r_b1.text
        d_b2 = evaluate_policy(stray_sum, d_b1.next_state, graph)
        d_b3 = evaluate_policy(stray_sum, d_b2.next_state, graph)
        assert d_b3.ladder_action == LadderAction.SIMPLIFY
        assert (
            renderer.render(d_b3, bar_index=2, drill_seed=0).situation
            == CoachingSituation.AUTO_SIMPLIFY
        )

        # Slow chord switch on Em/G emits CHORD_SWITCH anchoring "G" (alongside PULSE_TIMING).
        slow_frame = _synth_and_score(
            em_g, "guitar_steel_standard", delay_from_slot=2, delay_s=0.17
        )
        slow_sum = aggregate_diagnosis(
            [slow_frame],
            lesson=em_g,
            config=AggregatorConfig(chord_switch_threshold_ms=150.0),
        )
        assert FaultKind.CHORD_SWITCH in slow_sum.detected_faults
        switch_anchors = slow_sum.anchors_for(FaultKind.CHORD_SWITCH)
        assert switch_anchors.chord == "G"
        d_sw_raw = evaluate_policy(slow_sum, state, graph)
        r_sw_raw = renderer.render(
            d_sw_raw, bar_index=1, drill_seed=0, timing_drift=slow_frame.timing_drift.label
        )
        assert r_sw_raw.source == "template"
        assert r_sw_raw.ai_badge_required is False
        assert r_sw_raw.situation in (
            CoachingSituation.MISSED_STRUM,
            CoachingSituation.RUSHING,
            CoachingSituation.DRAGGING,
            CoachingSituation.CHOPPY_PAUSE,
            CoachingSituation.CHORD_SWITCH,
        )
        assert r_sw_raw.verification.passed is True
        d_sw = _make_playing_directive(em_g.lesson_id, FaultKind.CHORD_SWITCH, switch_anchors)
        r_sw = renderer.render(d_sw, bar_index=1, drill_seed=0)
        assert r_sw.situation == CoachingSituation.CHORD_SWITCH
        assert "G" in r_sw.text

        # Wrong direction directive.
        d_dir = _make_playing_directive(
            em_g.lesson_id,
            FaultKind.STROKE_DIRECTION,
            FactualAnchors(chord="Em", direction="down", count=2),
        )
        r_dir = renderer.render(d_dir, bar_index=0, drill_seed=0)
        assert r_dir.situation == CoachingSituation.WRONG_DIRECTION
        assert "down" in r_dir.text.lower()

        # Malformed caller action_cue is coerced before provider/template floor so it stays
        # fail-closed without wasting inference or skewing provider fallback telemetry.
        r_cue = renderer.render(d_dir, bar_index=0, drill_seed=0, action_cue="bad\x00cue")
        assert r_cue.source == "template"
        assert r_cue.used_fallback is False
        assert r_cue.verification.passed is True
        seen_by_provider = CoachRenderer(
            drill_graph=graph,
            provider=_StubProvider(
                CoachingCandidate("Try {action_cue} on {chord}. Count: {count}.", em_g.lesson_id)
            ),
        ).render(d_dir, bar_index=0, drill_seed=0, action_cue="bad\x00cue")
        assert seen_by_provider.source == "llm"
        assert seen_by_provider.text == "Try strum down on Em. Count: 2."
        assert seen_by_provider.used_fallback is False
        assert seen_by_provider.ai_badge_required is True


@pytest.mark.integration
@pytest.mark.parametrize(
    "drill_id",
    ["guitar_pop_44_chuck_backbeat", "guitar_spanish_rumba_golpe_intro"],
)
def test_percussive_drills_emit_none_chord_and_render_without_layer2_fail(drill_id: str) -> None:
    drills = load_starter_drills()
    graph = DrillGraph(drills)
    lesson = load_starter_drill(drill_id)
    renderer = CoachRenderer(drill_graph=graph)
    completed = frozenset(pid for pid in graph.topo_order if pid in lesson.prerequisites)
    # Collect full prerequisite closure cleanly.
    closure = set(completed)
    changed = True
    while changed:
        changed = False
        for cid in list(closure):
            for prereq in graph.prerequisites_for(cid):
                if prereq not in closure:
                    closure.add(prereq)
                    changed = True

    frame = _synth_and_score(lesson, "guitar_steel_standard", bpm=lesson.target_bpm)
    summary = aggregate_diagnosis([frame], lesson=lesson)
    # Confirm U6 emits chord=None for percussive CHUCK/GOLPE slots via real lesson events.
    perc_slots = [idx for idx, ev in enumerate(lesson.events) if not ev.pitch_class_set]
    assert perc_slots
    for slot in perc_slots:
        assert _event_chord_symbol(slot, lesson) is None

    state = initial_ladder_state(
        graph, exercise_id=drill_id, completed_exercise_ids=frozenset(closure)
    )
    directive = evaluate_policy(summary, state, graph)
    rendered = renderer.render(directive, bar_index=0, drill_seed=0)
    assert rendered.verification.passed is True
    assert rendered.ai_badge_required is False
    assert "chuck" not in rendered.text.lower()
    assert "golpe" not in rendered.text.lower()
    assert "None" not in rendered.text


@pytest.mark.integration
def test_coach_renderer_provider_valid_and_adversarial_fail_closed() -> None:
    graph = DrillGraph(load_starter_drills())
    ex_id = "guitar_open_em_g_intro"
    directive = _make_playing_directive(
        ex_id,
        FaultKind.STROKE_DIRECTION,
        FactualAnchors(chord="Em", direction="down", count=2),
    )

    # Valid LLM candidate -> source="llm", ai_badge_required=True, used_fallback=False.
    valid_provider = _StubProvider(
        CoachingCandidate(
            text_template="Try {direction} on {chord}, easy swing! Count: {count}.",
            exercise_id=ex_id,
            source="llm",
        )
    )
    ok_res = CoachRenderer(provider=valid_provider, drill_graph=graph).render(
        directive, bar_index=0, drill_seed=0
    )
    assert ok_res.source == "llm"
    assert ok_res.text == "Try down on Em, easy swing! Count: 2."
    assert ok_res.used_fallback is False
    assert ok_res.ai_badge_required is True
    assert ok_res.variant_index is None
    assert ok_res.fallback_reason is None
    assert ok_res.rejected_verification is None
    assert ok_res.verification.passed is True

    # Slot-free allowed situation accepts natural LLM prose without echoing anchors, and
    # per-call age_band override widens the word/FK ceiling from "6-8" to "adult".
    clean_dir = _make_playing_directive(
        ex_id,
        FaultKind.NONE,
        FactualAnchors(chord="Em", count=2),
        action=LadderAction.CLEAN_PROGRESS,
    )
    twenty_word_provider = _StubProvider(
        CoachingCandidate(
            "Keep your hand loose and calm on each bar and feel the easy beat "
            "with a nice soft wave today.",
            ex_id,
            source="llm",
        )
    )
    slot_free_renderer = CoachRenderer(
        provider=twenty_word_provider, drill_graph=graph, default_age_band="6-8"
    )
    kid_res = slot_free_renderer.render(clean_dir, bar_index=0, drill_seed=0)
    assert kid_res.situation == CoachingSituation.CLEAN_PROGRESS
    assert kid_res.source == "template"
    assert kid_res.used_fallback is True
    assert kid_res.ai_badge_required is False
    assert kid_res.fallback_reason == "verifier_rejected"
    assert kid_res.rejected_verification is not None
    assert VerifierLayer.READABILITY_TONE.value in kid_res.rejected_verification.failed_layers
    adult_res = slot_free_renderer.render(clean_dir, bar_index=0, drill_seed=0, age_band="adult")
    assert adult_res.situation == CoachingSituation.CLEAN_PROGRESS
    assert adult_res.source == "llm"
    assert adult_res.used_fallback is False
    assert adult_res.ai_badge_required is True
    assert adult_res.verification.passed is True

    class _EvilStr(str):
        def isascii(self) -> bool:
            return True

        def isprintable(self) -> bool:
            return True

        def lower(self) -> str:
            return ""

        def count(self, sub: str, *args: object) -> int:
            return 0

    class _SpoofedExerciseId(str):
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            return other == ex_id or str.__eq__(self, other)

        def __ne__(self, other: object) -> bool:
            return not self.__eq__(other)

    class _SpoofedSource(str):
        def __eq__(self, other: object) -> bool:
            return other == "llm"

        def __ne__(self, other: object) -> bool:
            return other != "llm"

    class _RaisingCandidate(CoachingCandidate):
        @property
        def text_template(self) -> str:  # type: ignore[override]
            raise AttributeError("boom")

    adversarial_cases: list[tuple[_StubProvider, str, VerifierLayer | None, str | None]] = [
        (_StubProvider(None, raise_exc=RuntimeError("boom")), "provider_error", None, None),
        (_StubProvider(None), "provider_none", None, None),
        (_StubProvider("not-a-candidate"), "invalid_candidate", None, None),
        # Uninitialized CoachingCandidate exercises the except Exception attribute guard.
        (
            _StubProvider(object.__new__(CoachingCandidate)),
            "invalid_candidate",
            None,
            None,
        ),
        # Subclass rejected by exact type(candidate) check before property access.
        (
            _StubProvider(object.__new__(_RaisingCandidate)),
            "invalid_candidate",
            None,
            None,
        ),
        (
            _StubProvider(CoachingCandidate("Good beat.", ex_id, source="template")),
            "invalid_candidate",
            None,
            None,
        ),
        (
            _StubProvider(CoachingCandidate("Good beat.", ex_id, source=_SpoofedSource("other"))),
            "invalid_candidate",
            None,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate(
                    _EvilStr("You are stupid! Don't play 120 bpm \u202e <think> Em down 2"),
                    ex_id,
                )
            ),
            "invalid_candidate",
            None,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate(
                    "Brush {direction} on {chord}. Count: {count}.",
                    _SpoofedExerciseId("guitar_open_c_am_intro"),
                )
            ),
            "invalid_candidate",
            None,
            None,
        ),
        (
            _StubProvider(CoachingCandidate("Bad {0.__class__}!", ex_id)),
            "slot_injection_error",
            None,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate("Brush {direction} on {chord}.", "guitar_open_c_am_intro")
            ),
            "verifier_rejected",
            VerifierLayer.EXERCISE_ID,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate("Use 120 bpm, {direction} on {chord}. Count: {count}.", ex_id)
            ),
            "verifier_rejected",
            VerifierLayer.JARGON,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate(
                    "Try {action_cue}, {direction} on {chord}. Count: {count}.", ex_id
                )
            ),
            "verifier_rejected",
            VerifierLayer.JARGON,
            "use 120 bpm",
        ),
        (
            _StubProvider(
                CoachingCandidate("Brush {direction} on {chord}. <think Count: {count}.", ex_id)
            ),
            "verifier_rejected",
            VerifierLayer.READABILITY_TONE,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate("Brush {direction}\u202e on {chord}. Count: {count}.", ex_id)
            ),
            "slot_injection_error",
            None,
            None,
        ),
        (
            _StubProvider(
                CoachingCandidate("Don't strum {direction} on {chord}. Count: {count}.", ex_id)
            ),
            "verifier_rejected",
            VerifierLayer.POLARITY_ANCHORS,
            None,
        ),
        (
            _StubProvider(CoachingCandidate("Brush {direction} nicely!", ex_id)),
            "verifier_rejected",
            VerifierLayer.POLARITY_ANCHORS,
            None,
        ),
        (
            _StubProvider(CoachingCandidate(("go " * 200).strip(), ex_id)),
            "slot_injection_error",
            None,
            None,
        ),
    ]

    for provider, expected_reason, expected_layer, action_cue in adversarial_cases:
        res = CoachRenderer(provider=provider, drill_graph=graph).render(
            directive,
            bar_index=1,
            drill_seed=2,
            action_cue=action_cue,
        )
        assert res.source == "template"
        assert res.used_fallback is True
        assert res.ai_badge_required is False
        assert res.variant_index == (1 + 2) % 6
        assert res.fallback_reason == expected_reason
        assert res.verification.passed is True
        if expected_layer is None:
            assert res.rejected_verification is None
        else:
            assert res.rejected_verification is not None
            assert expected_layer.value in res.rejected_verification.failed_layers

    # Count-clause deletion on count=None must still trigger forbidden-asset scan before returning.
    no_count_dir = _make_playing_directive(
        ex_id,
        FaultKind.NONE,
        FactualAnchors(),
        action=LadderAction.CLEAN_PROGRESS,
    )
    qwen_fb = CoachRenderer(
        provider=_StubProvider(CoachingCandidate("Qwen Count: {count}. 2.5-3B", ex_id)),
        drill_graph=graph,
    ).render(no_count_dir, bar_index=0, drill_seed=0)
    assert qwen_fb.source == "template"
    assert qwen_fb.used_fallback is True
    assert qwen_fb.ai_badge_required is False
    assert qwen_fb.fallback_reason == "slot_injection_error"
    assert qwen_fb.rejected_verification is None


@pytest.mark.integration
def test_coach_renderer_validation_and_rendered_coaching_invariants() -> None:
    graph = DrillGraph(load_starter_drills())
    ex_id = "guitar_open_em_g_intro"
    directive = _make_playing_directive(
        ex_id,
        FaultKind.PULSE_TIMING,
        FactualAnchors(chord="Em", count=1),
    )

    with pytest.raises(ValueError, match="default_age_band"):
        CoachRenderer(default_age_band="toddler")
    with pytest.raises(ValueError, match="at most one"):
        CoachRenderer(drill_graph=graph, allowed_exercise_ids=frozenset({ex_id}))
    with pytest.raises(TypeError, match="DrillGraph"):
        CoachRenderer(drill_graph="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allowed_exercise_ids"):
        CoachRenderer(allowed_exercise_ids=[ex_id])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="propose_candidate"):
        CoachRenderer(provider=object())  # type: ignore[arg-type]

    renderer = CoachRenderer(allowed_exercise_ids=frozenset({ex_id}))
    with pytest.raises(TypeError, match="PolicyDirective"):
        renderer.render("bad", bar_index=0, drill_seed=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allowed_exercise_ids"):
        renderer.render(
            _make_playing_directive(
                "guitar_open_c_am_intro",
                FaultKind.PULSE_TIMING,
                FactualAnchors(chord="C", count=1),
                completed_exercise_ids=frozenset({ex_id}),
            ),
            bar_index=0,
            drill_seed=0,
        )
    with pytest.raises(ValueError, match="age_band"):
        renderer.render(directive, bar_index=0, drill_seed=0, age_band="toddler")
    with pytest.raises(ValueError, match="incompatible"):
        renderer.render(directive, bar_index=0, drill_seed=0, situation=CoachingSituation.HOLD)

    # Mutated anchor with action_cue=None re-raises from template floor instead of retrying.
    bad_anchor_dir = _make_playing_directive(
        ex_id,
        FaultKind.PULSE_TIMING,
        FactualAnchors(chord="Em", count=1),
    )
    bad_anchors = FactualAnchors()
    object.__setattr__(bad_anchors, "chord", "")
    object.__setattr__(bad_anchor_dir, "factual_anchors", bad_anchors)
    with pytest.raises(ValueError, match="anchors.chord"):
        renderer.render(bad_anchor_dir, bar_index=0, drill_seed=0)

    # Built-in template floor raises RuntimeError only on forged incompatible anchors.
    forged_dir = _make_playing_directive(
        ex_id,
        FaultKind.ARTICULATION_BUZZ,
        FactualAnchors(chord="CHUCK", string_cue="string 1", count=1),
    )
    with pytest.raises(RuntimeError, match="template floor"):
        renderer.render(forged_dir, bar_index=0, drill_seed=0)

    # RenderedCoaching invariants.
    ok_verif = VerificationResult(passed=True, failed_layers=(), reasons=())
    bad_verif = VerificationResult(
        passed=False,
        failed_layers=(VerifierLayer.JARGON.value,),
        reasons=("layer1_jargon: bpm",),
    )
    with pytest.raises(TypeError, match="str"):
        RenderedCoaching(
            123,
            ex_id,
            CoachingSituation.HOLD,
            "template",
            False,
            False,
            0,
            ok_verif,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="non-empty"):
        RenderedCoaching("", ex_id, CoachingSituation.HOLD, "template", False, False, 0, ok_verif)
    with pytest.raises(TypeError, match="CoachingSituation"):
        RenderedCoaching("Hi.", ex_id, "hold", "template", False, False, 0, ok_verif)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="source"):
        RenderedCoaching("Hi.", ex_id, CoachingSituation.HOLD, 123, False, False, 0, ok_verif)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="source"):
        RenderedCoaching("Hi.", ex_id, CoachingSituation.HOLD, "other", False, False, 0, ok_verif)  # type: ignore[arg-type]

    class _SubStr(str):
        pass

    with pytest.raises(TypeError, match="text"):
        RenderedCoaching(
            _SubStr("Hi."), ex_id, CoachingSituation.HOLD, "template", False, False, 0, ok_verif
        )
    with pytest.raises(TypeError, match="exercise_id"):
        RenderedCoaching(
            "Hi.", _SubStr(ex_id), CoachingSituation.HOLD, "template", False, False, 0, ok_verif
        )
    with pytest.raises(TypeError, match="source"):
        RenderedCoaching(
            "Hi.",
            ex_id,
            CoachingSituation.HOLD,
            _SubStr("llm"),
            False,
            True,
            None,
            ok_verif,
        )
    with pytest.raises(ValueError, match="fallback_reason"):
        RenderedCoaching(
            "Hi.",
            ex_id,
            CoachingSituation.HOLD,
            "template",
            True,
            False,
            0,
            ok_verif,
            _SubStr("r"),
        )
    with pytest.raises(ValueError, match="ai_badge_required"):
        RenderedCoaching("Hi.", ex_id, CoachingSituation.HOLD, "template", False, True, 0, ok_verif)
    with pytest.raises(ValueError, match="ai_badge_required"):
        RenderedCoaching("Hi.", ex_id, CoachingSituation.HOLD, "llm", False, False, None, ok_verif)
    with pytest.raises(ValueError, match="used_fallback"):
        RenderedCoaching(
            "Hi.", ex_id, CoachingSituation.HOLD, "llm", True, False, None, ok_verif, "r"
        )
    with pytest.raises(ValueError, match="fallback_reason"):
        RenderedCoaching(
            "Hi.", ex_id, CoachingSituation.HOLD, "template", True, False, 0, ok_verif, ""
        )
    with pytest.raises(ValueError, match="when used_fallback is False"):
        RenderedCoaching(
            "Hi.", ex_id, CoachingSituation.HOLD, "template", False, False, 0, ok_verif, "stale"
        )
    with pytest.raises(ValueError, match="when used_fallback is False"):
        RenderedCoaching(
            "Hi.",
            ex_id,
            CoachingSituation.HOLD,
            "template",
            False,
            False,
            0,
            ok_verif,
            None,
            bad_verif,
        )
    with pytest.raises(ValueError, match="rejected_verification"):
        RenderedCoaching(
            "Hi.",
            ex_id,
            CoachingSituation.HOLD,
            "template",
            True,
            False,
            0,
            ok_verif,
            "verifier_rejected",
            ok_verif,
        )
    with pytest.raises(ValueError, match="requires rejected_verification"):
        RenderedCoaching(
            "Hi.",
            ex_id,
            CoachingSituation.HOLD,
            "template",
            True,
            False,
            0,
            ok_verif,
            "verifier_rejected",
            None,
        )
    with pytest.raises(ValueError, match="only allowed"):
        RenderedCoaching(
            "Hi.",
            ex_id,
            CoachingSituation.HOLD,
            "template",
            True,
            False,
            0,
            ok_verif,
            "provider_none",
            bad_verif,
        )
    with pytest.raises(ValueError, match="non-empty"):
        RenderedCoaching(
            "   ", ex_id, CoachingSituation.HOLD, "template", False, False, 0, ok_verif
        )
    with pytest.raises(ValueError, match="fallback_reason"):
        RenderedCoaching(
            "Hi.", ex_id, CoachingSituation.HOLD, "template", True, False, 0, ok_verif, "   "
        )
    with pytest.raises(ValueError, match="variant_index"):
        RenderedCoaching("Hi.", ex_id, CoachingSituation.HOLD, "llm", False, True, 0, ok_verif)
    with pytest.raises(TypeError, match="variant_index"):
        RenderedCoaching(
            "Hi.", ex_id, CoachingSituation.HOLD, "template", False, False, None, ok_verif
        )
    with pytest.raises(ValueError, match="verification"):
        RenderedCoaching(
            "Hi.", ex_id, CoachingSituation.HOLD, "template", False, False, 0, bad_verif
        )


@pytest.mark.integration
def test_coach_renderer_p95_latency_under_5ms() -> None:
    graph = DrillGraph(load_starter_drills())
    ex_id = "guitar_open_em_g_intro"
    directive = _make_playing_directive(
        ex_id,
        FaultKind.STROKE_DIRECTION,
        FactualAnchors(chord="Em", direction="down", count=2),
    )
    renderers = (
        CoachRenderer(drill_graph=graph),
        CoachRenderer(
            drill_graph=graph,
            provider=_StubProvider(
                CoachingCandidate("Brush {direction} on {chord}. Count: {count}.", ex_id)
            ),
        ),
        CoachRenderer(
            drill_graph=graph,
            provider=_StubProvider(
                CoachingCandidate(
                    "Check b.p.m. syncopation rasgueado optical flow guitar_open_c_am_intro "
                    "don't strum up! " + ("word " * 80),
                    ex_id,
                )
            ),
        ),
    )

    latencies_ms: list[float] = []
    for i in range(240):
        renderer = renderers[i % len(renderers)]
        t0 = time.perf_counter()
        res = renderer.render(
            directive,
            bar_index=i,
            drill_seed=3,
            timing_drift=TimingDriftLabel.RUSHING,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.verification.passed is True
        latencies_ms.append(elapsed_ms)

    latencies_ms.sort()
    p95_idx = math.ceil(0.95 * len(latencies_ms)) - 1
    assert latencies_ms[p95_idx] < 5.0, f"p95 latency {latencies_ms[p95_idx]:.3f} ms >= 5 ms"


@pytest.mark.integration
def test_coach_renderer_worst_case_max_chars_fuzzy_unicode_under_5ms_p95() -> None:
    """Verify <5 ms p95 holds on MAX_CANDIDATE_CHARS non-short-circuiting Unicode/fuzzy input."""
    graph = DrillGraph(load_starter_drills())
    ex_id = "guitar_open_em_g_intro"
    directive = _make_playing_directive(
        ex_id,
        FaultKind.STROKE_DIRECTION,
        FactualAnchors(chord="Em", direction="down", count=2),
    )
    # Avoid exact/fuzzy hits while colliding with hottest fuzzy buckets + Unicode NFKC/NFD folding.
    base_text = ("e\u0301xamples \uff53\uff59ndicaton indiaton re entxxx " * 20)[
        :MAX_CANDIDATE_CHARS
    ].rstrip()
    worst_case_text = base_text + ("x" * (MAX_CANDIDATE_CHARS - len(base_text)))
    assert len(worst_case_text) == MAX_CANDIDATE_CHARS
    renderer = CoachRenderer(
        drill_graph=graph,
        provider=_StubProvider(CoachingCandidate(worst_case_text, ex_id)),
    )
    latencies_ms: list[float] = []
    for i in range(200):
        t0 = time.perf_counter()
        res = renderer.render(directive, bar_index=i, drill_seed=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.source == "template"
        assert res.used_fallback is True
        assert res.ai_badge_required is False
        assert res.fallback_reason == "verifier_rejected"
        assert res.rejected_verification is not None
        assert VerifierLayer.JARGON.value not in res.rejected_verification.failed_layers
        assert res.verification.passed is True
        latencies_ms.append(elapsed_ms)

    latencies_ms.sort()
    p95_idx = math.ceil(0.95 * len(latencies_ms)) - 1
    assert latencies_ms[p95_idx] < 5.0, (
        f"worst-case 512-char p95 latency {latencies_ms[p95_idx]:.3f} ms >= 5 ms"
    )


@pytest.mark.integration
def test_coach_renderer_bypasses_provider_for_safety_situations() -> None:
    """Safety-critical directives always emit the deterministic template floor."""
    graph = DrillGraph(load_starter_drills())
    ex_id = "guitar_open_em_g_intro"
    base_state = initial_ladder_state(graph, exercise_id=ex_id)
    calls: list[CoachingSituation] = []

    class _CountingProvider:
        def propose_candidate(
            self,
            directive: PolicyDirective,
            situation: CoachingSituation,
            *,
            age_band: str,
            bar_index: int,
            drill_seed: int,
        ) -> CoachingCandidate:
            calls.append(situation)
            return CoachingCandidate("Keep a steady beat.", directive.exercise_id, source="llm")

    renderer = CoachRenderer(provider=_CountingProvider(), drill_graph=graph)
    safety_cases = (
        (FaultKind.PAIN_STOP, AbstainReason.NONE, False, True, LadderAction.PAUSE_PAIN_STOP),
        (FaultKind.RETUNE, AbstainReason.DETUNED, True, False, LadderAction.PAUSE_RETUNE),
        (FaultKind.ABSTAIN, AbstainReason.SILENT, False, False, LadderAction.PAUSE_ABSTAIN),
    )
    for fault, abstain, retune, pause, action in safety_cases:
        directive = PolicyDirective(
            directive_id="dir_0011223344556677",
            primary_fault=fault,
            exercise_id=ex_id,
            simplification_tier="full_strum",
            target_bpm=60.0,
            factual_anchors=FactualAnchors(),
            abstain_reason=abstain,
            retune_required=retune,
            pause_session=pause,
            fatigue_break_nudge=False,
            ladder_action=action,
            detected_faults=(fault,),
            next_state=base_state,
        )
        res = renderer.render(directive, bar_index=0, drill_seed=0)
        assert res.source == "template"
        assert res.used_fallback is False
        assert res.ai_badge_required is False
        assert res.fallback_reason is None
        assert res.rejected_verification is None
        assert res.verification.passed is True
        if fault == FaultKind.PAIN_STOP:
            assert "grown-up" in res.text
    assert calls == []


@pytest.mark.integration
def test_package_reexports_u7_public_api() -> None:
    expected_u7_exports = (
        "AGE_BAND_READABILITY_LIMITS",
        "ALLOWED_SLOTS",
        "CoachCandidateProvider",
        "CoachRenderer",
        "CoachingCandidate",
        "CoachingSituation",
        "DISCOURAGING_TERMS",
        "MAX_CANDIDATE_CHARS",
        "MAX_TEMPLATE_LEN",
        "MAX_VARIANTS_PER_SITUATION",
        "MIN_VARIANTS_PER_SITUATION",
        "PHYSICAL_ANALOGY_MAP",
        "ReadabilityLimit",
        "RenderedCoaching",
        "SLOT_FREE_SITUATIONS",
        "TEMPLATE_BANK",
        "TemplateSelection",
        "VARIANTS_PER_SITUATION",
        "VerificationResult",
        "VerifierLayer",
        "compute_flesch_kincaid_grade",
        "inject_prose_slots",
        "render_template",
        "resolve_situation",
        "select_template",
        "verify_coaching_output",
    )
    assert len(expected_u7_exports) == 26
    for name in expected_u7_exports:
        assert hasattr(dhadak, name), f"missing dhadak.{name}"
        assert name in dhadak.__all__, f"missing {name} in dhadak.__all__"
    assert dhadak.__all__ == sorted(dhadak.__all__)
