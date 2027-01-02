"""Unit tests for U6 deterministic Pedagogy Policy Engine (pure stdlib)."""

from __future__ import annotations

import itertools

import pytest

from dhadak.diagnosis_aggregator import (
    FAULT_PRIORITY_ORDER,
    DiagnosisSummary,
    FactualAnchors,
    FaultKind,
)
from dhadak.dsp import AbstainReason
from dhadak.pedagogy_policy import (
    DEFAULT_FATIGUE_THRESHOLD_SECONDS,
    DrillGraph,
    LadderAction,
    LadderState,
    PolicyConfig,
    evaluate_policy,
    initial_ladder_state,
)
from dhadak.tab_json_events import TabGesture, TabMeter
from dhadak.tab_json_license import compute_contour_hash
from dhadak.tab_json_schema import TAB_IR_VERSION, TabEvent, TabLesson, TabProvenance

_PLAYING_FAULTS = frozenset(
    {
        FaultKind.PULSE_TIMING,
        FaultKind.CHORD_SWITCH,
        FaultKind.STROKE_DIRECTION,
        FaultKind.ARTICULATION_BUZZ,
        FaultKind.ACCENT,
    }
)


def _make_lesson(
    lesson_id: str,
    *,
    prerequisites: tuple[str, ...] = (),
    target_bpm: float = 60.0,
    tiers: tuple[str, ...] = ("core_pulse", "simple_strum", "full_pattern"),
) -> TabLesson:
    ev = TabEvent(
        beat_slot="1.0",
        chord_symbol="Em",
        pitch_class_set=(4, 7, 11),
        valid_voicings=(("guitar_steel_standard", ((0, 2, 2, 0, 0, 0),)),),
        gesture=TabGesture(type="strum", direction="down"),
        composite=None,
        accent="strong",
    )
    digest = compute_contour_hash([ev.to_dict()])
    return TabLesson(
        ir_version=TAB_IR_VERSION,
        lesson_id=lesson_id,
        title=f"Lesson {lesson_id}",
        genre="pop_strumming",
        target_age_band="adult",
        provenance_id="proc_test_v1",
        provenance=TabProvenance(
            source_type="procedural_generator",
            author_or_generator="unit_test",
            origin_ref=f"procedural://test/{lesson_id}",
            created_or_published_date="2027-01-02",
            attribution="Test.",
            arrangement_verified=True,
            contour_anti_memorization_hash=digest,
        ),
        license="ORIGINAL_PROCEDURAL",
        prerequisites=prerequisites,
        instrument_profile_ids=("guitar_steel_standard",),
        meter=TabMeter(num=4, den=4, accent_beats=(1,), swing_ratio=0.5),
        target_bpm=target_bpm,
        simplification_tiers=tiers,
        events=(ev,),
    )


def _make_summary(
    faults: tuple[FaultKind, ...] = (FaultKind.NONE,),
    *,
    exercise_id: str = "drill_a",
    abstain_reason: AbstainReason | None = None,
    anchors_by_fault: tuple[tuple[FaultKind, FactualAnchors], ...] | None = None,
) -> DiagnosisSummary:
    fault_set = frozenset(faults)
    pain = FaultKind.PAIN_STOP in fault_set
    retune = FaultKind.RETUNE in fault_set
    all_abs = FaultKind.ABSTAIN in fault_set
    has_playing = any(f in _PLAYING_FAULTS for f in faults)
    is_clean = faults == (FaultKind.NONE,)
    if abstain_reason is None:
        if retune:
            reason = AbstainReason.DETUNED
        elif all_abs:
            reason = AbstainReason.LOW_SNR
        else:
            reason = AbstainReason.NONE
    else:
        reason = abstain_reason
    if anchors_by_fault is None:
        pairs = tuple(
            (f, FactualAnchors(chord="Em", count=f.value)) for f in faults if f in _PLAYING_FAULTS
        )
    else:
        pairs = anchors_by_fault
    anchor_map = dict(pairs)
    primary_anchor = anchor_map.get(faults[0], FactualAnchors())
    return DiagnosisSummary(
        exercise_id=exercise_id,
        instrument_profile_id="guitar_steel_standard",
        window_bar_count=1,
        scored_bar_count=0 if (all_abs or (retune and not has_playing)) else 1,
        abstained_bar_count=1 if (all_abs or (retune and not has_playing)) else 0,
        bar_indices=(0,),
        scorable_event_count=0 if (all_abs or (retune and not has_playing)) else 1,
        abstained_event_count=1 if (all_abs or (retune and not has_playing)) else 0,
        detected_faults=faults,
        abstain_reason=reason,
        retune_required=retune,
        all_abstained=all_abs,
        is_clean_rep=is_clean,
        has_playing_fault=has_playing,
        pain_stop=pain,
        wrist_vision_present=False,
        factual_anchors=primary_anchor,
        anchors_by_fault=pairs,
    )


def _three_drill_graph(
    *,
    bpm_a: float = 60.0,
    bpm_b: float = 70.0,
    bpm_c: float = 80.0,
) -> DrillGraph:
    return DrillGraph(
        (
            _make_lesson("drill_c", prerequisites=("drill_b",), target_bpm=bpm_c),
            _make_lesson("drill_a", target_bpm=bpm_a),
            _make_lesson("drill_b", prerequisites=("drill_a",), target_bpm=bpm_b),
        )
    )


_EXPECTED_PRIORITY_ORDER: tuple[FaultKind, ...] = (
    FaultKind.PAIN_STOP,
    FaultKind.RETUNE,
    FaultKind.ABSTAIN,
    FaultKind.PULSE_TIMING,
    FaultKind.CHORD_SWITCH,
    FaultKind.STROKE_DIRECTION,
    FaultKind.ARTICULATION_BUZZ,
    FaultKind.ACCENT,
)


@pytest.mark.unit
def test_exhaustive_compound_fault_priority_matrix() -> None:
    assert FAULT_PRIORITY_ORDER == _EXPECTED_PRIORITY_ORDER
    graph = _three_drill_graph()
    state = initial_ladder_state(graph)

    for high, low in itertools.combinations(_EXPECTED_PRIORITY_ORDER, 2):
        # RETUNE and ABSTAIN cannot coexist in DiagnosisSummary by invariant.
        if {high, low} == {FaultKind.RETUNE, FaultKind.ABSTAIN}:
            continue
        summary = _make_summary((high, low))
        directive = evaluate_policy(summary, state, graph)
        assert directive.primary_fault == high
        assert directive.detected_faults == (high, low)
        assert directive.factual_anchors == summary.anchors_for(high)
        assert directive.next_state.step_index == state.step_index + 1


@pytest.mark.unit
def test_pain_stop_overrides_all_and_defers_fatigue_nudge() -> None:
    graph = _three_drill_graph()
    state = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        clean_streak=2,
        fail_streak=0,
        active_practice_seconds=890.0,
        fatigue_nudged=False,
        step_index=4,
    )

    # Policy-level pain_stop over a clean summary never emits (PAIN_STOP, NONE).
    d_clean = evaluate_policy(
        _make_summary((FaultKind.NONE,)), state, graph, elapsed_seconds=20.0, pain_stop=True
    )
    assert d_clean.primary_fault == FaultKind.PAIN_STOP
    assert d_clean.detected_faults == (FaultKind.PAIN_STOP,)
    assert d_clean.pause_session is True
    assert d_clean.retune_required is False
    assert d_clean.abstain_reason == AbstainReason.NONE
    assert d_clean.ladder_action == LadderAction.PAUSE_PAIN_STOP
    assert d_clean.fatigue_break_nudge is False
    assert d_clean.next_state.fatigue_nudged is False
    assert d_clean.next_state.clean_streak == 2
    assert d_clean.next_state.fail_streak == 0
    assert d_clean.next_state.step_index == 5

    # On resume, fatigue nudge is NOT lost and fires once.
    d_resume = evaluate_policy(
        _make_summary((FaultKind.NONE,)), d_clean.next_state, graph, elapsed_seconds=0.0
    )
    assert d_resume.fatigue_break_nudge is True
    assert d_resume.next_state.fatigue_nudged is True

    # Summary-level pain_stop overriding RETUNE + playing faults keeps clean audit order.
    d_retune = evaluate_policy(
        _make_summary((FaultKind.PAIN_STOP, FaultKind.RETUNE, FaultKind.ACCENT)),
        state,
        graph,
    )
    assert d_retune.primary_fault == FaultKind.PAIN_STOP
    assert d_retune.detected_faults == (FaultKind.PAIN_STOP, FaultKind.RETUNE, FaultKind.ACCENT)
    assert d_retune.pause_session is True
    assert d_retune.retune_required is False
    assert d_retune.abstain_reason == AbstainReason.NONE
    assert d_retune.factual_anchors == FactualAnchors()

    # Policy-level pain_stop overrides ABSTAIN cleanly without losing streaks.
    d_abs = evaluate_policy(
        _make_summary((FaultKind.ABSTAIN,), abstain_reason=AbstainReason.LOW_SNR),
        state,
        graph,
        pain_stop=True,
    )
    assert d_abs.primary_fault == FaultKind.PAIN_STOP
    assert d_abs.detected_faults == (FaultKind.PAIN_STOP, FaultKind.ABSTAIN)
    assert d_abs.pause_session is True
    assert d_abs.retune_required is False
    assert d_abs.abstain_reason == AbstainReason.NONE
    assert d_abs.next_state.clean_streak == 2
    assert d_abs.next_state.fail_streak == 0


@pytest.mark.unit
def test_mastery_ladder_speed_up_cap_and_drill_advancement() -> None:
    graph = _three_drill_graph(bpm_a=60.0, bpm_b=70.0, bpm_c=290.0)
    state = initial_ladder_state(graph)
    assert state.current_exercise_id == "drill_a"
    assert state.simplification_tier_index == 2

    # Clean rep resets an existing fail_streak.
    dirty_state = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        clean_streak=0,
        fail_streak=2,
    )
    d1 = evaluate_policy(_make_summary(), dirty_state, graph)
    assert d1.ladder_action == LadderAction.CLEAN_PROGRESS
    assert d1.next_state.clean_streak == 1
    assert d1.next_state.fail_streak == 0

    d2 = evaluate_policy(_make_summary(), d1.next_state, graph)
    assert d2.ladder_action == LadderAction.CLEAN_PROGRESS
    assert d2.next_state.clean_streak == 2

    d3 = evaluate_policy(_make_summary(), d2.next_state, graph)
    assert d3.ladder_action == LadderAction.SPEED_UP
    assert d3.target_bpm == 63.0
    assert d3.next_state.clean_streak == 0
    assert d3.exercise_id == "drill_a"

    # Non-final speed-ceiling clamp (74.0 * 1.05 = 77.7 -> clamped to lesson ceiling 75.0).
    near_lesson_cap = LadderState(
        current_exercise_id="drill_a",
        current_bpm=74.0,
        simplification_tier_index=2,
        clean_streak=2,
    )
    clamped = evaluate_policy(_make_summary(), near_lesson_cap, graph)
    assert clamped.ladder_action == LadderAction.SPEED_UP
    assert clamped.target_bpm == 75.0

    # At speed ceiling (75.0 BPM for 60 * 1.25), 3 clean reps complete drill_a and unlock drill_b.
    at_ceiling = LadderState(
        current_exercise_id="drill_a",
        current_bpm=75.0,
        simplification_tier_index=1,
        clean_streak=2,
    )
    adv = evaluate_policy(_make_summary(), at_ceiling, graph)
    assert adv.ladder_action == LadderAction.ADVANCE_DRILL
    assert adv.exercise_id == "drill_b"
    assert adv.target_bpm == 70.0
    assert adv.simplification_tier == "full_pattern"
    assert adv.next_state.completed_exercise_ids == frozenset({"drill_a"})

    # Speed ceiling also clamps cleanly to MAX_TARGET_BPM = 300.0 and holds on final drill.
    final_near_cap = LadderState(
        current_exercise_id="drill_c",
        current_bpm=295.0,
        simplification_tier_index=2,
        clean_streak=2,
        completed_exercise_ids=frozenset({"drill_a", "drill_b"}),
    )
    capped = evaluate_policy(
        _make_summary(exercise_id="drill_c"),
        final_near_cap,
        graph,
    )
    assert capped.ladder_action == LadderAction.SPEED_UP
    assert capped.target_bpm == 300.0

    final_at_cap = LadderState(
        current_exercise_id="drill_c",
        current_bpm=300.0,
        simplification_tier_index=2,
        clean_streak=2,
        completed_exercise_ids=frozenset({"drill_a", "drill_b"}),
    )
    hold = evaluate_policy(_make_summary(exercise_id="drill_c"), final_at_cap, graph)
    assert hold.ladder_action == LadderAction.HOLD
    assert hold.exercise_id == "drill_c"
    assert hold.target_bpm == 300.0
    assert hold.next_state.completed_exercise_ids == frozenset({"drill_a", "drill_b", "drill_c"})


@pytest.mark.unit
def test_frustration_recovery_and_floor_hold() -> None:
    graph = _three_drill_graph(bpm_a=60.0)
    state = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        clean_streak=2,
        fail_streak=0,
    )
    fail_sum = _make_summary((FaultKind.STROKE_DIRECTION,))
    d1 = evaluate_policy(fail_sum, state, graph)
    assert d1.ladder_action == LadderAction.FAIL_RECORDED
    assert d1.next_state.clean_streak == 0
    assert d1.next_state.fail_streak == 1

    d2 = evaluate_policy(fail_sum, d1.next_state, graph)
    assert d2.ladder_action == LadderAction.FAIL_RECORDED
    assert d2.next_state.fail_streak == 2

    d3 = evaluate_policy(fail_sum, d2.next_state, graph)
    assert d3.ladder_action == LadderAction.SIMPLIFY
    assert d3.target_bpm == 51.0
    assert d3.simplification_tier == "simple_strum"
    assert d3.next_state.fail_streak == 0

    # At BPM floor (30.0) with tier > 0, tier still simplifies.
    floor_tier1 = LadderState(
        current_exercise_id="drill_a",
        current_bpm=30.0,
        simplification_tier_index=1,
        fail_streak=2,
    )
    d_tier = evaluate_policy(fail_sum, floor_tier1, graph)
    assert d_tier.ladder_action == LadderAction.SIMPLIFY
    assert d_tier.target_bpm == 30.0
    assert d_tier.simplification_tier == "core_pulse"

    # At tier 0 above floor, BPM still drops and clamps to floor.
    tier0_above = LadderState(
        current_exercise_id="drill_a",
        current_bpm=32.0,
        simplification_tier_index=0,
        fail_streak=2,
    )
    d_bpm = evaluate_policy(fail_sum, tier0_above, graph)
    assert d_bpm.ladder_action == LadderAction.SIMPLIFY
    assert d_bpm.target_bpm == 30.0
    assert d_bpm.simplification_tier == "core_pulse"

    # At floor and tier 0, HOLD cleanly without underflow.
    d_hold = evaluate_policy(
        fail_sum,
        LadderState(
            current_exercise_id="drill_a",
            current_bpm=30.0,
            simplification_tier_index=0,
            fail_streak=2,
        ),
        graph,
    )
    assert d_hold.ladder_action == LadderAction.HOLD
    assert d_hold.target_bpm == 30.0
    assert d_hold.simplification_tier == "core_pulse"

    # If current_bpm is already below speed_floor (e.g. 50.0 < 120.0 * 0.50), do not raise BPM.
    high_bpm_graph = _three_drill_graph(bpm_a=120.0)
    below_floor = LadderState(
        current_exercise_id="drill_a",
        current_bpm=50.0,
        simplification_tier_index=1,
        fail_streak=2,
    )
    d_below = evaluate_policy(fail_sum, below_floor, high_bpm_graph)
    assert d_below.ladder_action == LadderAction.SIMPLIFY
    assert d_below.target_bpm == 50.0
    assert d_below.simplification_tier == "core_pulse"


@pytest.mark.unit
@pytest.mark.parametrize(
    "reason",
    [
        AbstainReason.SILENT,
        AbstainReason.LOW_SNR,
        AbstainReason.CLIPPING,
        AbstainReason.HIGH_REVERB,
        AbstainReason.WRONG_INSTRUMENT,
        AbstainReason.AMP_COMPRESSED,
        AbstainReason.BT_HFP_DEGRADED,
        AbstainReason.LOW_CONFIDENCE,
    ],
)
def test_abstentions_and_retune_never_break_streaks(reason: AbstainReason) -> None:
    graph = _three_drill_graph()
    state = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        clean_streak=2,
        fail_streak=2,
        step_index=7,
    )
    d_abs = evaluate_policy(
        _make_summary((FaultKind.ABSTAIN,), abstain_reason=reason), state, graph
    )
    assert d_abs.primary_fault == FaultKind.ABSTAIN
    assert d_abs.abstain_reason == reason
    assert d_abs.retune_required is False
    assert d_abs.pause_session is False
    assert d_abs.ladder_action == LadderAction.PAUSE_ABSTAIN
    assert d_abs.next_state.clean_streak == 2
    assert d_abs.next_state.fail_streak == 2
    assert d_abs.next_state.step_index == 8

    d_retune = evaluate_policy(_make_summary((FaultKind.RETUNE,)), d_abs.next_state, graph)
    assert d_retune.primary_fault == FaultKind.RETUNE
    assert d_retune.retune_required is True
    assert d_retune.abstain_reason == AbstainReason.DETUNED
    assert d_retune.ladder_action == LadderAction.PAUSE_RETUNE
    assert d_retune.next_state.clean_streak == 2
    assert d_retune.next_state.fail_streak == 2
    assert d_retune.next_state.step_index == 9


@pytest.mark.unit
def test_fatigue_nudge_threshold_and_bounds() -> None:
    graph = _three_drill_graph()
    state = initial_ladder_state(graph)
    assert DEFAULT_FATIGUE_THRESHOLD_SECONDS == 900.0

    d1 = evaluate_policy(_make_summary(), state, graph, elapsed_seconds=899.5)
    assert d1.fatigue_break_nudge is False
    assert d1.next_state.fatigue_nudged is False

    d2 = evaluate_policy(_make_summary(), d1.next_state, graph, elapsed_seconds=0.5)
    assert d2.fatigue_break_nudge is True
    assert d2.next_state.fatigue_nudged is True

    d3 = evaluate_policy(_make_summary(), d2.next_state, graph, elapsed_seconds=300.0)
    assert d3.fatigue_break_nudge is False
    assert d3.next_state.fatigue_nudged is True

    cfg_1200 = PolicyConfig(fatigue_threshold_seconds=1200.0)
    d_custom = evaluate_policy(
        _make_summary(), state, graph, elapsed_seconds=1100.0, config=cfg_1200
    )
    assert d_custom.fatigue_break_nudge is False
    d_custom2 = evaluate_policy(
        _make_summary(), d_custom.next_state, graph, elapsed_seconds=100.0, config=cfg_1200
    )
    assert d_custom2.fatigue_break_nudge is True

    # Jumping straight past threshold with a playing fault or ABSTAIN keeps fault priority intact.
    d_jump_fault = evaluate_policy(
        _make_summary((FaultKind.PULSE_TIMING,)), state, graph, elapsed_seconds=950.0
    )
    assert d_jump_fault.primary_fault == FaultKind.PULSE_TIMING
    assert d_jump_fault.fatigue_break_nudge is True
    assert d_jump_fault.next_state.fatigue_nudged is True

    d_jump_abs = evaluate_policy(
        _make_summary((FaultKind.ABSTAIN,), abstain_reason=AbstainReason.SILENT),
        state,
        graph,
        elapsed_seconds=950.0,
    )
    assert d_jump_abs.primary_fault == FaultKind.ABSTAIN
    assert d_jump_abs.fatigue_break_nudge is True
    assert d_jump_abs.next_state.clean_streak == state.clean_streak
    assert d_jump_abs.next_state.fail_streak == state.fail_streak

    for bad_thresh in (899.9, 1200.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            PolicyConfig(fatigue_threshold_seconds=bad_thresh)
    with pytest.raises(TypeError):
        PolicyConfig(mastery_streak_target=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PolicyConfig(mastery_streak_target=0)
    with pytest.raises(ValueError):
        PolicyConfig(mastery_streak_target=21)
    with pytest.raises(TypeError):
        PolicyConfig(simplify_streak_target=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PolicyConfig(simplify_streak_target=0)
    with pytest.raises(ValueError):
        PolicyConfig(simplify_streak_target=21)
    for bad_adv in (1.0, 1.51, float("nan")):
        with pytest.raises(ValueError):
            PolicyConfig(bpm_advance_factor=bad_adv)
    for bad_simp in (0.49, 1.0, float("nan")):
        with pytest.raises(ValueError):
            PolicyConfig(bpm_simplify_factor=bad_simp)
    for bad_max_spd in (0.99, 3.01, float("inf")):
        with pytest.raises(ValueError):
            PolicyConfig(max_speed_factor=bad_max_spd)
    for bad_min_spd in (0.24, 1.01, float("nan")):
        with pytest.raises(ValueError):
            PolicyConfig(min_speed_factor=bad_min_spd)
    with pytest.raises(ValueError):
        evaluate_policy(_make_summary(), state, graph, elapsed_seconds=-1.0)
    with pytest.raises(ValueError):
        evaluate_policy(_make_summary(), state, graph, elapsed_seconds=float("nan"))
    with pytest.raises(TypeError):
        evaluate_policy(_make_summary(), state, graph, elapsed_seconds=True)  # type: ignore[arg-type]

    huge_state = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        active_practice_seconds=1e308,
    )
    with pytest.raises(ValueError, match="overflowed"):
        evaluate_policy(_make_summary(), huge_state, graph, elapsed_seconds=1e308)


@pytest.mark.unit
def test_dag_validation_wraparound_and_preconditions() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        DrillGraph(())
    for bad_lessons in ("abc", b"abc", (_make_lesson("a") for _ in range(1))):
        with pytest.raises(TypeError, match="lessons must be"):
            DrillGraph(bad_lessons)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cycle"):
        DrillGraph(
            (
                _make_lesson("a", prerequisites=("b",)),
                _make_lesson("b", prerequisites=("a",)),
            )
        )
    with pytest.raises(ValueError, match="missing prerequisite"):
        DrillGraph((_make_lesson("b", prerequisites=("a",)),))

    # Branching graph verifies wrap-around in next_unlocked_drill.
    branch_graph = DrillGraph(
        (
            _make_lesson("alpha"),
            _make_lesson("beta", prerequisites=("alpha",)),
            _make_lesson("gamma"),
        )
    )
    assert branch_graph.contains("alpha") is True
    assert branch_graph.contains("missing") is False
    assert branch_graph.contains(123) is False  # type: ignore[arg-type]
    assert branch_graph.prerequisites_for("alpha") == ()
    assert branch_graph.prerequisites_for("beta") == ("alpha",)
    assert branch_graph.prerequisites_satisfied("beta", frozenset()) is False
    assert branch_graph.prerequisites_satisfied("beta", frozenset({"alpha"})) is True
    assert branch_graph.next_unlocked_drill("gamma", frozenset({"gamma"})) == "alpha"

    # Diamond DAG: d must stay locked until BOTH b and c are completed.
    diamond = DrillGraph(
        (
            _make_lesson("a"),
            _make_lesson("b", prerequisites=("a",)),
            _make_lesson("c", prerequisites=("a",)),
            _make_lesson("d", prerequisites=("b", "c")),
        )
    )
    assert diamond.prerequisites_for("d") == ("b", "c")
    assert diamond.prerequisites_satisfied("d", frozenset({"a", "b"})) is False
    assert diamond.next_unlocked_drill("b", frozenset({"a", "b"})) == "c"
    assert diamond.prerequisites_satisfied("d", frozenset({"a", "b", "c"})) is True
    assert diamond.next_unlocked_drill("c", frozenset({"a", "b", "c"})) == "d"

    with pytest.raises(ValueError, match="unknown exercise_id"):
        branch_graph.get_lesson("missing")
    with pytest.raises(ValueError, match="unknown exercise_id"):
        branch_graph.prerequisites_for("missing")
    with pytest.raises(ValueError, match="unknown exercise_id"):
        branch_graph.prerequisites_satisfied("missing", frozenset())
    with pytest.raises(TypeError, match="completed_exercise_ids"):
        branch_graph.validate_completed_set(["alpha"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="completed_exercise_ids"):
        branch_graph.prerequisites_satisfied("beta", ["alpha"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing prerequisite"):
        branch_graph.validate_completed_set(frozenset({"beta"}))
    with pytest.raises(ValueError, match="unknown exercise_id"):
        branch_graph.validate_completed_set(frozenset({"missing"}))
    with pytest.raises(ValueError, match="completed_exercise_ids item"):
        branch_graph.validate_completed_set(frozenset({"bad id"}))

    with pytest.raises(TypeError, match="graph must be a DrillGraph"):
        initial_ladder_state("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="all drills in DrillGraph are already completed"):
        initial_ladder_state(
            branch_graph, completed_exercise_ids=frozenset({"alpha", "beta", "gamma"})
        )
    with pytest.raises(ValueError, match="unsatisfied prerequisite"):
        initial_ladder_state(branch_graph, exercise_id="beta")
    st_custom = initial_ladder_state(
        branch_graph,
        exercise_id="beta",
        completed_exercise_ids=frozenset({"alpha"}),
        simplification_tier_index=0,
    )
    assert st_custom.simplification_tier_index == 0

    with pytest.raises(ValueError, match="must be in"):
        initial_ladder_state(branch_graph, simplification_tier_index=9)
    with pytest.raises(TypeError, match="int \\(not bool\\)"):
        initial_ladder_state(branch_graph, simplification_tier_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown exercise_id"):
        initial_ladder_state(branch_graph, exercise_id="missing")

    with pytest.raises(TypeError, match="summary must be a DiagnosisSummary"):
        evaluate_policy("bad", st_custom, branch_graph)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="state must be a LadderState"):
        evaluate_policy(_make_summary(exercise_id="beta"), "bad", branch_graph)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="graph must be a DrillGraph"):
        evaluate_policy(_make_summary(exercise_id="beta"), st_custom, "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="config must be a PolicyConfig"):
        evaluate_policy(
            _make_summary(exercise_id="beta"),
            st_custom,
            branch_graph,
            config="bad",  # type: ignore[arg-type]
        )

    skipped_state = LadderState(
        current_exercise_id="beta",
        current_bpm=60.0,
        simplification_tier_index=0,
        completed_exercise_ids=frozenset(),
    )
    with pytest.raises(ValueError, match="unsatisfied prerequisite"):
        evaluate_policy(_make_summary(exercise_id="beta"), skipped_state, branch_graph)

    with pytest.raises(ValueError, match="does not match state.current_exercise_id"):
        evaluate_policy(_make_summary(exercise_id="alpha"), st_custom, branch_graph)

    bad_tier_state = LadderState(
        current_exercise_id="beta",
        current_bpm=60.0,
        simplification_tier_index=5,
        completed_exercise_ids=frozenset({"alpha"}),
    )
    with pytest.raises(ValueError, match="simplification_tier_index"):
        evaluate_policy(_make_summary(exercise_id="beta"), bad_tier_state, branch_graph)

    with pytest.raises(TypeError, match="completed_exercise_ids must be a frozenset"):
        LadderState(
            current_exercise_id="alpha",
            current_bpm=60.0,
            simplification_tier_index=0,
            completed_exercise_ids={"alpha"},  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="int \\(not bool\\)"):
        LadderState(current_exercise_id="alpha", current_bpm=60.0, simplification_tier_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        LadderState(current_exercise_id="alpha", current_bpm=60.0, simplification_tier_index=-1)
    with pytest.raises(ValueError, match=">= 0.0"):
        LadderState(
            current_exercise_id="alpha",
            current_bpm=60.0,
            simplification_tier_index=0,
            active_practice_seconds=-0.5,
        )


@pytest.mark.unit
def test_policy_directive_determinism_across_frozenset_order() -> None:
    graph = _three_drill_graph()
    sum_c = _make_summary((FaultKind.PULSE_TIMING,), exercise_id="drill_c")
    s1 = LadderState(
        current_exercise_id="drill_c",
        current_bpm=80.0,
        simplification_tier_index=2,
        completed_exercise_ids=frozenset(["drill_a", "drill_b"]),
    )
    s2 = LadderState(
        current_exercise_id="drill_c",
        current_bpm=80.0,
        simplification_tier_index=2,
        completed_exercise_ids=frozenset(["drill_b", "drill_a"]),
    )
    d1 = evaluate_policy(sum_c, s1, graph, elapsed_seconds=12.5)
    d2 = evaluate_policy(sum_c, s2, graph, elapsed_seconds=12.5)
    assert d1 == d2
    assert d1.directive_id == d2.directive_id
    assert d1.directive_id.startswith("dir_")
    assert len(d1.directive_id) == 20


@pytest.mark.unit
def test_streak_targets_trigger_when_exceeded_mid_session() -> None:
    graph = _three_drill_graph(bpm_a=60.0)
    lowered_cfg = PolicyConfig(mastery_streak_target=2, simplify_streak_target=2)

    over_clean = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        clean_streak=2,
    )
    d_up = evaluate_policy(_make_summary(), over_clean, graph, config=lowered_cfg)
    assert d_up.ladder_action == LadderAction.SPEED_UP
    assert d_up.target_bpm == 63.0
    assert d_up.next_state.clean_streak == 0

    over_fail = LadderState(
        current_exercise_id="drill_a",
        current_bpm=60.0,
        simplification_tier_index=2,
        fail_streak=2,
    )
    d_down = evaluate_policy(
        _make_summary((FaultKind.STROKE_DIRECTION,)), over_fail, graph, config=lowered_cfg
    )
    assert d_down.ladder_action == LadderAction.SIMPLIFY
    assert d_down.target_bpm == 51.0
    assert d_down.simplification_tier == "simple_strum"
    assert d_down.next_state.fail_streak == 0
