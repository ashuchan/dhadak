"""Deterministic U6 pedagogy policy engine, DAG guard, and adaptive ladder FSM.

Pure Python 3.11+ stdlib only (zero external runtime dependencies).
Deterministic, zero clock calls (`elapsed_seconds` is supplied explicitly), zero RNG/UUIDs,
and strictly volatile-RAM-only: never writes raw media or session state to disk.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from dhadak.diagnosis_aggregator import (
    FAULT_PRIORITY_ORDER,
    DiagnosisSummary,
    FactualAnchors,
    FaultKind,
    _require_nonneg_strict_int,
)
from dhadak.dsp import AbstainReason
from dhadak.instrument_profile import _require_finite_float, _require_sequence, _require_strict_int
from dhadak.playability_validator import validate_prerequisite_dag
from dhadak.tab_json_license import require_tab_id
from dhadak.tab_json_schema import TabLesson
from dhadak.telemetry_schema import (
    MAX_TARGET_BPM,
    MIN_TARGET_BPM,
    _require_bool,
    _require_bounded_float,
)

MASTERY_STREAK_TARGET = 3
SIMPLIFY_STREAK_TARGET = 3
DEFAULT_BPM_ADVANCE_FACTOR = 1.05
DEFAULT_BPM_SIMPLIFY_FACTOR = 0.85
DEFAULT_MAX_SPEED_FACTOR = 1.25
DEFAULT_MIN_SPEED_FACTOR = 0.50
DEFAULT_FATIGUE_THRESHOLD_SECONDS = 900.0
MIN_FATIGUE_THRESHOLD_SECONDS = 900.0
MAX_FATIGUE_THRESHOLD_SECONDS = 1200.0


class LadderAction(IntEnum):
    """Deterministic adaptive-ladder transition codes."""

    HOLD = 0
    PAUSE_PAIN_STOP = 1
    PAUSE_RETUNE = 2
    PAUSE_ABSTAIN = 3
    CLEAN_PROGRESS = 4
    SPEED_UP = 5
    ADVANCE_DRILL = 6
    FAIL_RECORDED = 7
    SIMPLIFY = 8


def _require_nonneg_finite_float(value: Any, name: str) -> float:
    num = _require_finite_float(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {num}")
    return num


@dataclass(frozen=True)
class PolicyConfig:
    """Validated parameters governing the adaptive pedagogy ladder and fatigue nudge."""

    mastery_streak_target: int = MASTERY_STREAK_TARGET
    simplify_streak_target: int = SIMPLIFY_STREAK_TARGET
    bpm_advance_factor: float = DEFAULT_BPM_ADVANCE_FACTOR
    bpm_simplify_factor: float = DEFAULT_BPM_SIMPLIFY_FACTOR
    max_speed_factor: float = DEFAULT_MAX_SPEED_FACTOR
    min_speed_factor: float = DEFAULT_MIN_SPEED_FACTOR
    fatigue_threshold_seconds: float = DEFAULT_FATIGUE_THRESHOLD_SECONDS

    def __post_init__(self) -> None:
        mastery = _require_strict_int(self.mastery_streak_target, "mastery_streak_target", 1, 20)
        simplify = _require_strict_int(self.simplify_streak_target, "simplify_streak_target", 1, 20)
        adv_factor = _require_bounded_float(
            self.bpm_advance_factor, "bpm_advance_factor", 1.01, 1.50
        )
        simp_factor = _require_bounded_float(
            self.bpm_simplify_factor, "bpm_simplify_factor", 0.50, 0.99
        )
        max_factor = _require_bounded_float(self.max_speed_factor, "max_speed_factor", 1.0, 3.0)
        min_factor = _require_bounded_float(self.min_speed_factor, "min_speed_factor", 0.25, 1.0)
        fatigue_s = _require_bounded_float(
            self.fatigue_threshold_seconds,
            "fatigue_threshold_seconds",
            MIN_FATIGUE_THRESHOLD_SECONDS,
            MAX_FATIGUE_THRESHOLD_SECONDS,
        )
        object.__setattr__(self, "mastery_streak_target", mastery)
        object.__setattr__(self, "simplify_streak_target", simplify)
        object.__setattr__(self, "bpm_advance_factor", adv_factor)
        object.__setattr__(self, "bpm_simplify_factor", simp_factor)
        object.__setattr__(self, "max_speed_factor", max_factor)
        object.__setattr__(self, "min_speed_factor", min_factor)
        object.__setattr__(self, "fatigue_threshold_seconds", fatigue_s)


@dataclass(frozen=True)
class DrillGraph:
    """Validated immutable prerequisite DAG ordered lexicographically topologically.

    Stores tuples only for deep immutability, hashability, and picklability; linear scans
    are negligible for Stage 1's 15 drills. `MappingProxyType` is a Stage 2+ option only if
    the catalog grows into the thousands.
    """

    lessons: tuple[TabLesson, ...]
    topo_order: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        seq = _require_sequence(self.lessons, "lessons", "a non-empty sequence of TabLesson")
        # Guard empty sequences explicitly because validate_prerequisite_dag(()) returns ().
        if not seq:
            raise ValueError("lessons must be non-empty")
        topo_order = validate_prerequisite_dag(seq)
        by_id = {lesson.lesson_id: lesson for lesson in seq}
        ordered = tuple(by_id[lid] for lid in topo_order)
        object.__setattr__(self, "lessons", ordered)
        object.__setattr__(self, "topo_order", topo_order)

    def contains(self, exercise_id: str) -> bool:
        """Return True iff `exercise_id` exists in this graph."""
        if not isinstance(exercise_id, str):
            return False
        return exercise_id in self.topo_order

    def get_lesson(self, exercise_id: str) -> TabLesson:
        """Return the TabLesson for `exercise_id`, failing closed if invalid or unknown."""
        valid_id = require_tab_id(exercise_id, "exercise_id")
        for lesson in self.lessons:
            if lesson.lesson_id == valid_id:
                return lesson
        raise ValueError(f"unknown exercise_id not present in DrillGraph: {valid_id!r}")

    def prerequisites_for(self, exercise_id: str) -> tuple[str, ...]:
        """Return direct prerequisite IDs for `exercise_id`."""
        return self.get_lesson(exercise_id).prerequisites

    def validate_completed_set(self, completed_ids: AbstractSet[str]) -> frozenset[str]:
        """Verify completed IDs exist in graph and are prerequisite-closed."""
        if not isinstance(completed_ids, AbstractSet):
            raise TypeError(
                "completed_exercise_ids must be a set or frozenset of str, "
                f"got {type(completed_ids).__name__}"
            )
        checked = frozenset(
            require_tab_id(cid, "completed_exercise_ids item") for cid in completed_ids
        )
        # Index once instead of calling get_lesson (which re-runs require_tab_id + linear scan).
        by_id = {lesson.lesson_id: lesson for lesson in self.lessons}
        for cid in sorted(checked):
            lesson = by_id.get(cid)
            if lesson is None:
                raise ValueError(f"unknown exercise_id not present in DrillGraph: {cid!r}")
            missing = [prereq for prereq in lesson.prerequisites if prereq not in checked]
            if missing:
                raise ValueError(
                    f"completed exercise {cid!r} is missing prerequisite(s): {missing}"
                )
        return checked

    def prerequisites_satisfied(self, exercise_id: str, completed_ids: AbstractSet[str]) -> bool:
        """Return True iff all direct prerequisites for `exercise_id` are in `completed_ids`."""
        lesson = self.get_lesson(exercise_id)
        if not isinstance(completed_ids, AbstractSet):
            raise TypeError(
                "completed_exercise_ids must be a set or frozenset of str, "
                f"got {type(completed_ids).__name__}"
            )
        return all(prereq in completed_ids for prereq in lesson.prerequisites)

    def next_unlocked_drill(
        self,
        current_id: str,
        completed_ids: AbstractSet[str],
    ) -> str | None:
        """Return the next uncompleted unlocked drill in topo order after `current_id`."""
        valid_id = self.get_lesson(current_id).lesson_id
        checked_completed = self.validate_completed_set(completed_ids)
        cur_pos = self.topo_order.index(valid_id)
        # self.lessons matches self.topo_order by __post_init__, avoiding repeated ID checks.
        for lesson in (*self.lessons[cur_pos + 1 :], *self.lessons[:cur_pos]):
            if lesson.lesson_id not in checked_completed and all(
                prereq in checked_completed for prereq in lesson.prerequisites
            ):
                return lesson.lesson_id
        return None


@dataclass(frozen=True)
class LadderState:
    """Immutable state for the adaptive pedagogy ladder FSM.

    Stage 1 uses `fatigue_nudged: bool` for a single non-double-firing threshold nudge;
    recurring interval tracking ("every 15-20 minutes") is a Stage 2 follow-up.
    """

    current_exercise_id: str
    current_bpm: float
    simplification_tier_index: int
    clean_streak: int = 0
    fail_streak: int = 0
    completed_exercise_ids: frozenset[str] = frozenset()
    active_practice_seconds: float = 0.0
    fatigue_nudged: bool = False
    step_index: int = 0

    def __post_init__(self) -> None:
        exercise_id = require_tab_id(self.current_exercise_id, "current_exercise_id")
        bpm = _require_bounded_float(
            self.current_bpm, "current_bpm", MIN_TARGET_BPM, MAX_TARGET_BPM
        )
        tier_idx = _require_nonneg_strict_int(
            self.simplification_tier_index, "simplification_tier_index"
        )
        clean = _require_nonneg_strict_int(self.clean_streak, "clean_streak")
        fail = _require_nonneg_strict_int(self.fail_streak, "fail_streak")
        if not isinstance(self.completed_exercise_ids, frozenset):
            raise TypeError(
                "completed_exercise_ids must be a frozenset of str, "
                f"got {type(self.completed_exercise_ids).__name__}"
            )
        completed = frozenset(
            require_tab_id(cid, "completed_exercise_ids item")
            for cid in self.completed_exercise_ids
        )
        active_s = _require_nonneg_finite_float(
            self.active_practice_seconds, "active_practice_seconds"
        )
        nudged = _require_bool(self.fatigue_nudged, "fatigue_nudged")
        step_idx = _require_nonneg_strict_int(self.step_index, "step_index")

        object.__setattr__(self, "current_exercise_id", exercise_id)
        object.__setattr__(self, "current_bpm", bpm)
        object.__setattr__(self, "simplification_tier_index", tier_idx)
        object.__setattr__(self, "clean_streak", clean)
        object.__setattr__(self, "fail_streak", fail)
        object.__setattr__(self, "completed_exercise_ids", completed)
        object.__setattr__(self, "active_practice_seconds", active_s)
        object.__setattr__(self, "fatigue_nudged", nudged)
        object.__setattr__(self, "step_index", step_idx)


@dataclass(frozen=True)
class PolicyDirective:
    """Immutable One-Thing Rule directive emitted for U7 ELI5 coaching."""

    directive_id: str
    primary_fault: FaultKind
    exercise_id: str
    simplification_tier: str
    target_bpm: float
    factual_anchors: FactualAnchors
    abstain_reason: AbstainReason
    retune_required: bool
    pause_session: bool
    fatigue_break_nudge: bool
    ladder_action: LadderAction
    detected_faults: tuple[FaultKind, ...]
    next_state: LadderState


def initial_ladder_state(
    graph: DrillGraph,
    *,
    exercise_id: str | None = None,
    completed_exercise_ids: AbstractSet[str] = frozenset(),
    simplification_tier_index: int | None = None,
) -> LadderState:
    """Construct a prerequisite-valid starting LadderState from `graph`."""
    if not isinstance(graph, DrillGraph):
        raise TypeError(f"graph must be a DrillGraph, got {type(graph).__name__}")
    completed = graph.validate_completed_set(completed_exercise_ids)

    if exercise_id is None:
        lesson: TabLesson | None = None
        for cand in graph.lessons:
            if cand.lesson_id not in completed and all(
                prereq in completed for prereq in cand.prerequisites
            ):
                lesson = cand
                break
        if lesson is None:
            raise ValueError(
                f"all drills in DrillGraph are already completed "
                f"({len(completed)}/{len(graph.lessons)})"
            )
    else:
        lesson = graph.get_lesson(exercise_id)
        missing = [p for p in lesson.prerequisites if p not in completed]
        if missing:
            raise ValueError(
                f"exercise {lesson.lesson_id!r} has unsatisfied prerequisite(s): {missing}"
            )

    max_tier = len(lesson.simplification_tiers) - 1
    tier_idx = (
        max_tier
        if simplification_tier_index is None
        else _require_strict_int(
            simplification_tier_index, "simplification_tier_index", 0, max_tier
        )
    )
    return LadderState(
        current_exercise_id=lesson.lesson_id,
        current_bpm=lesson.target_bpm,
        simplification_tier_index=tier_idx,
        completed_exercise_ids=completed,
    )


def _arbitrate_faults(
    summary: DiagnosisSummary,
    effective_pain_stop: bool,
) -> tuple[FaultKind, tuple[FaultKind, ...]]:
    if effective_pain_stop:
        if summary.detected_faults == (FaultKind.NONE,):
            return (FaultKind.PAIN_STOP, (FaultKind.PAIN_STOP,))
        # Strip PAIN_STOP/NONE so policy-level pain_stop never emits duplicates
        # or invalid (PAIN_STOP, NONE).
        rest = tuple(
            f for f in summary.detected_faults if f not in (FaultKind.PAIN_STOP, FaultKind.NONE)
        )
        return (FaultKind.PAIN_STOP, (FaultKind.PAIN_STOP, *rest))
    # Scan FAULT_PRIORITY_ORDER defensively rather than trusting summary.detected_faults[0].
    for fault in FAULT_PRIORITY_ORDER:
        if fault in summary.detected_faults:
            return (fault, summary.detected_faults)
    return (FaultKind.NONE, summary.detected_faults)


def _compute_directive_id(
    state: LadderState,
    next_state: LadderState,
    primary_fault: FaultKind,
    detected_faults: tuple[FaultKind, ...],
    ladder_action: LadderAction,
    simplification_tier: str,
    abstain_reason: AbstainReason,
    retune_required: bool,
    pause_session: bool,
    fatigue_break_nudge: bool,
    factual_anchors: FactualAnchors,
) -> str:
    payload = {
        "step_index": state.step_index,
        "next_step_index": next_state.step_index,
        "exercise_id": state.current_exercise_id,
        "next_exercise_id": next_state.current_exercise_id,
        "primary_fault": int(primary_fault),
        "detected_faults": [int(f) for f in detected_faults],
        "ladder_action": int(ladder_action),
        "target_bpm": next_state.current_bpm,
        "simplification_tier": simplification_tier,
        "abstain_reason": int(abstain_reason),
        "retune_required": retune_required,
        "pause_session": pause_session,
        "fatigue_break_nudge": fatigue_break_nudge,
        "active_practice_seconds": next_state.active_practice_seconds,
        "clean_streak": next_state.clean_streak,
        "fail_streak": next_state.fail_streak,
        "completed_before": sorted(state.completed_exercise_ids),
        "completed_after": sorted(next_state.completed_exercise_ids),
        "factual_anchors": {
            "chord": factual_anchors.chord,
            "direction": factual_anchors.direction,
            "count": factual_anchors.count,
            "string_cue": factual_anchors.string_cue,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return f"dir_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _validate_policy_preconditions(
    summary: DiagnosisSummary,
    state: LadderState,
    graph: DrillGraph,
    elapsed_seconds: float,
    config: PolicyConfig | None,
    pain_stop: bool,
) -> tuple[PolicyConfig, TabLesson, float, bool]:
    if not isinstance(summary, DiagnosisSummary):
        raise TypeError(f"summary must be a DiagnosisSummary, got {type(summary).__name__}")
    if not isinstance(state, LadderState):
        raise TypeError(f"state must be a LadderState, got {type(state).__name__}")
    if not isinstance(graph, DrillGraph):
        raise TypeError(f"graph must be a DrillGraph, got {type(graph).__name__}")
    if config is None:
        cfg = PolicyConfig()
    elif isinstance(config, PolicyConfig):
        cfg = config
    else:
        raise TypeError(f"config must be a PolicyConfig or None, got {type(config).__name__}")

    elapsed = _require_nonneg_finite_float(elapsed_seconds, "elapsed_seconds")
    next_active = state.active_practice_seconds + elapsed
    if not math.isfinite(next_active):
        raise ValueError(
            f"state.active_practice_seconds ({state.active_practice_seconds}) + "
            f"elapsed_seconds ({elapsed}) overflowed float range"
        )

    graph.validate_completed_set(state.completed_exercise_ids)
    current_lesson = graph.get_lesson(state.current_exercise_id)
    missing = [p for p in current_lesson.prerequisites if p not in state.completed_exercise_ids]
    if missing:
        raise ValueError(
            f"current exercise {state.current_exercise_id!r} has unsatisfied "
            f"prerequisite(s): {missing}"
        )
    if summary.exercise_id != state.current_exercise_id:
        raise ValueError(
            f"summary.exercise_id ({summary.exercise_id!r}) does not match "
            f"state.current_exercise_id ({state.current_exercise_id!r})"
        )
    max_tier = len(current_lesson.simplification_tiers) - 1
    if not (0 <= state.simplification_tier_index <= max_tier):
        raise ValueError(
            f"state.simplification_tier_index ({state.simplification_tier_index}) out of range "
            f"[0, {max_tier}] for exercise {state.current_exercise_id!r}"
        )

    pain_flag = _require_bool(pain_stop, "pain_stop")
    return (cfg, current_lesson, next_active, summary.pain_stop or pain_flag)


def evaluate_policy(
    summary: DiagnosisSummary,
    state: LadderState,
    graph: DrillGraph,
    *,
    elapsed_seconds: float = 0.0,
    config: PolicyConfig | None = None,
    pain_stop: bool = False,
) -> PolicyDirective:
    """Apply the One-Thing Rule, DAG guard, and adaptive ladder FSM to one DiagnosisSummary."""
    cfg, current_lesson, next_active, effective_pain_stop = _validate_policy_preconditions(
        summary, state, graph, elapsed_seconds, config, pain_stop
    )
    primary_fault, detected_faults = _arbitrate_faults(summary, effective_pain_stop)

    if effective_pain_stop:
        # Defer the break nudge without latching fatigue_nudged so it still fires on resume.
        fatigue_nudge = False
        next_fatigue_nudged = state.fatigue_nudged
    else:
        fatigue_nudge = (not state.fatigue_nudged) and next_active >= cfg.fatigue_threshold_seconds
        next_fatigue_nudged = state.fatigue_nudged or fatigue_nudge

    next_exercise_id = state.current_exercise_id
    next_lesson = current_lesson
    next_bpm = state.current_bpm
    next_tier_idx = state.simplification_tier_index
    next_clean = state.clean_streak
    next_fail = state.fail_streak
    next_completed = state.completed_exercise_ids
    pause_session = False
    retune_required = False
    abstain_reason = AbstainReason.NONE

    if primary_fault == FaultKind.PAIN_STOP:
        ladder_action = LadderAction.PAUSE_PAIN_STOP
        pause_session = True
    elif primary_fault == FaultKind.RETUNE:
        ladder_action = LadderAction.PAUSE_RETUNE
        retune_required = True
        abstain_reason = AbstainReason.DETUNED
    elif primary_fault == FaultKind.ABSTAIN:
        ladder_action = LadderAction.PAUSE_ABSTAIN
        abstain_reason = summary.abstain_reason
    elif primary_fault == FaultKind.NONE:
        next_fail = 0
        next_clean = state.clean_streak + 1
        if next_clean >= cfg.mastery_streak_target:
            next_clean = 0
            speed_ceiling = round(
                min(current_lesson.target_bpm * cfg.max_speed_factor, MAX_TARGET_BPM), 2
            )
            if state.current_bpm < speed_ceiling:
                # Under validated bounds (MIN_TARGET_BPM=20, factor>=1.01), rounding never stalls.
                next_bpm = min(round(state.current_bpm * cfg.bpm_advance_factor, 2), speed_ceiling)
                ladder_action = LadderAction.SPEED_UP
            else:
                next_completed = state.completed_exercise_ids | {state.current_exercise_id}
                nxt_id = graph.next_unlocked_drill(state.current_exercise_id, next_completed)
                if nxt_id is not None:
                    nxt_lesson = graph.get_lesson(nxt_id)
                    next_exercise_id = nxt_id
                    next_lesson = nxt_lesson
                    next_bpm = nxt_lesson.target_bpm
                    # Start newly unlocked drills at their full target tier
                    # (matching initial_ladder_state).
                    next_tier_idx = len(nxt_lesson.simplification_tiers) - 1
                    ladder_action = LadderAction.ADVANCE_DRILL
                else:
                    ladder_action = LadderAction.HOLD
        else:
            ladder_action = LadderAction.CLEAN_PROGRESS
    else:
        next_clean = 0
        next_fail = state.fail_streak + 1
        if next_fail >= cfg.simplify_streak_target:
            next_fail = 0
            speed_floor = round(
                max(current_lesson.target_bpm * cfg.min_speed_factor, MIN_TARGET_BPM), 2
            )
            if state.current_bpm > speed_floor or state.simplification_tier_index > 0:
                if state.current_bpm > speed_floor:
                    next_bpm = max(
                        round(state.current_bpm * cfg.bpm_simplify_factor, 2), speed_floor
                    )
                if state.simplification_tier_index > 0:
                    next_tier_idx = state.simplification_tier_index - 1
                ladder_action = LadderAction.SIMPLIFY
            else:
                ladder_action = LadderAction.HOLD
        else:
            ladder_action = LadderAction.FAIL_RECORDED

    next_state = LadderState(
        current_exercise_id=next_exercise_id,
        current_bpm=next_bpm,
        simplification_tier_index=next_tier_idx,
        clean_streak=next_clean,
        fail_streak=next_fail,
        completed_exercise_ids=next_completed,
        active_practice_seconds=next_active,
        fatigue_nudged=next_fatigue_nudged,
        step_index=state.step_index + 1,
    )
    simplification_tier = next_lesson.simplification_tiers[next_state.simplification_tier_index]
    factual_anchors = summary.anchors_for(primary_fault)
    directive_id = _compute_directive_id(
        state=state,
        next_state=next_state,
        primary_fault=primary_fault,
        detected_faults=detected_faults,
        ladder_action=ladder_action,
        simplification_tier=simplification_tier,
        abstain_reason=abstain_reason,
        retune_required=retune_required,
        pause_session=pause_session,
        fatigue_break_nudge=fatigue_nudge,
        factual_anchors=factual_anchors,
    )

    return PolicyDirective(
        directive_id=directive_id,
        primary_fault=primary_fault,
        exercise_id=next_state.current_exercise_id,
        simplification_tier=simplification_tier,
        target_bpm=next_state.current_bpm,
        factual_anchors=factual_anchors,
        abstain_reason=abstain_reason,
        retune_required=retune_required,
        pause_session=pause_session,
        fatigue_break_nudge=fatigue_nudge,
        ladder_action=ladder_action,
        detected_faults=detected_faults,
        next_state=next_state,
    )


__all__ = [
    "DEFAULT_BPM_ADVANCE_FACTOR",
    "DEFAULT_BPM_SIMPLIFY_FACTOR",
    "DEFAULT_FATIGUE_THRESHOLD_SECONDS",
    "DEFAULT_MAX_SPEED_FACTOR",
    "DEFAULT_MIN_SPEED_FACTOR",
    "DrillGraph",
    "LadderAction",
    "LadderState",
    "MASTERY_STREAK_TARGET",
    "MAX_FATIGUE_THRESHOLD_SECONDS",
    "MIN_FATIGUE_THRESHOLD_SECONDS",
    "PolicyConfig",
    "PolicyDirective",
    "SIMPLIFY_STREAK_TARGET",
    "evaluate_policy",
    "initial_ladder_state",
]
