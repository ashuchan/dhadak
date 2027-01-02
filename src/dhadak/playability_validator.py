"""Deterministic biomechanical playability validator, U4 capo adapter, and DAG checker.

Coordinate System Contract (critical U5 <-> U4 boundary):
- U5 `Tab-JSON IR v1` stores **absolute neck frets**: `0` is the uncapoed open string,
  `-1` is muted, and with a capo every unmuted string satisfies `fret >= profile.capo_fret`
  (`sounding_midi = profile.midi_tuning[s] + fret`).
- U4 / `libtutorcore` (`core/src/strum_chord.cpp`) stores **capo-relative frets**:
  `sounding_midi = profile.midi_tuning[s] + profile.capo_fret + rel_fret`.
- `event_to_chord_voicing(..., capo_fret=...)` performs the explicit subtraction
  (`rel_fret = abs_fret - capo_fret`, keeping `-1` muted) and enforces U4's `MAX_VOICINGS = 8`.

Age-Band Hand-Span Contract (ADR-0001 §4 Minor 5):
- `exclusive_delta = max_fret - min_fret` across actively fretted strings (`fret > nut_fret`).
- `inclusive_slots = exclusive_delta + 1` (0 when no strings are actively fretted).
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dhadak.instrument_profile import (
    MAX_MIDI_PITCH,
    MAX_STRINGS,
    InstrumentProfile,
    _require_sequence,
    _require_strict_int,
)
from dhadak.strum_scorer import ChordVoicing
from dhadak.tab_json_schema import TabEvent, TabLesson
from dhadak.telemetry_schema import MAX_VOICINGS

MAX_FRETTING_FINGERS = 4


@dataclass(frozen=True)
class FretSpanLimit:
    """Inclusive and exclusive fret-span limits for one learner age band."""

    max_exclusive_delta: int
    max_inclusive_slots: int


AGE_BAND_SPAN_LIMITS: dict[str, FretSpanLimit] = {
    "6-8": FretSpanLimit(max_exclusive_delta=2, max_inclusive_slots=3),
    "9-12": FretSpanLimit(max_exclusive_delta=3, max_inclusive_slots=4),
    "13-17": FretSpanLimit(max_exclusive_delta=3, max_inclusive_slots=4),
    "adult": FretSpanLimit(max_exclusive_delta=4, max_inclusive_slots=5),
}


def _validate_voicing_input(voicing: Sequence[int], nut_fret: int, ctx: str) -> tuple[int, ...]:
    nut = _require_strict_int(nut_fret, "nut_fret", 0, MAX_MIDI_PITCH)
    seq = _require_sequence(voicing, ctx, "a sequence of integer frets")
    if not (1 <= len(seq) <= MAX_STRINGS):
        raise ValueError(f"{ctx} length must be in [1, {MAX_STRINGS}], got {len(seq)}")
    frets = tuple(
        _require_strict_int(fret, f"{ctx}[{i}]", -1, MAX_MIDI_PITCH) for i, fret in enumerate(seq)
    )
    for i, fret in enumerate(frets):
        if 0 <= fret < nut:
            raise ValueError(f"{ctx}[{i}] fret ({fret}) is behind nut/capo fret ({nut})")
    return frets


def _count_fretting_fingers_validated(frets: tuple[int, ...], nut_fret: int) -> int:
    active = [(idx, fret) for idx, fret in enumerate(frets) if fret > nut_fret]
    if not active:
        return 0
    min_fret = min(fret for _, fret in active)
    min_indices = [idx for idx, fret in active if fret == min_fret]
    higher_count = len(active) - len(min_indices)
    if len(min_indices) == 1:
        return 1 + higher_count
    contiguous = all(frets[k] >= min_fret for k in range(min_indices[0], min_indices[-1] + 1))
    barre_fingers = 1 if contiguous else len(min_indices)
    return barre_fingers + higher_count


def count_fretting_fingers(voicing: Sequence[int], *, nut_fret: int = 0) -> int:
    """Return the deterministic minimum straight-barre fretting finger count.

    Computes a sound lower bound for a 4-finger fretting hand: one straight barre across
    contiguous non-muted/non-open strings at the lowest active fret (`> nut_fret`) counts
    as 1 finger; if any intervening string drops below that fret (open, capoed, or muted),
    each string at the lowest fret counts separately so broken barres fail closed above 4.
    """
    frets = _validate_voicing_input(voicing, nut_fret, "voicing")
    return _count_fretting_fingers_validated(frets, nut_fret)


def _compute_fret_span_validated(frets: tuple[int, ...], nut_fret: int) -> tuple[int, int]:
    active = [fret for fret in frets if fret > nut_fret]
    if not active:
        return (0, 0)
    exclusive_delta = max(active) - min(active)
    return (exclusive_delta, exclusive_delta + 1)


def compute_fret_span(voicing: Sequence[int], *, nut_fret: int = 0) -> tuple[int, int]:
    """Return `(exclusive_delta, inclusive_slots)` over strings fretted above `nut_fret`."""
    frets = _validate_voicing_input(voicing, nut_fret, "voicing")
    return _compute_fret_span_validated(frets, nut_fret)


def validate_voicing_playability(
    voicing: Sequence[int],
    profile: InstrumentProfile,
    target_age_band: str,
    expected_pitch_classes: Sequence[int],
    *,
    context: str = "voicing",
) -> None:
    """Verify voicing geometry, capo/fret bounds, pitch classes, fingers, and age span."""
    if not isinstance(profile, InstrumentProfile):
        raise TypeError(f"profile must be an InstrumentProfile, got {type(profile).__name__}")
    if target_age_band not in AGE_BAND_SPAN_LIMITS:
        raise ValueError(
            f"target_age_band must be one of {sorted(AGE_BAND_SPAN_LIMITS)}, "
            f"got {target_age_band!r}"
        )
    frets = _validate_voicing_input(voicing, profile.capo_fret, context)
    if len(frets) != profile.string_count:
        raise ValueError(
            f"{context} string count ({len(frets)}) must match profile "
            f"{profile.profile_id!r} string_count ({profile.string_count})"
        )

    fret_lo, fret_hi = profile.fret_range
    sounding_pcs: set[int] = set()
    for i, fret in enumerate(frets):
        if fret == -1:
            continue
        if fret < fret_lo or fret > fret_hi:
            raise ValueError(
                f"{context}[{i}] fret ({fret}) outside profile {profile.profile_id!r} "
                f"fret_range [{fret_lo}, {fret_hi}]"
            )
        sounding_midi = profile.midi_tuning[i] + fret
        if sounding_midi > MAX_MIDI_PITCH:
            raise ValueError(
                f"{context}[{i}] sounding MIDI ({sounding_midi}) exceeds {MAX_MIDI_PITCH}"
            )
        sounding_pcs.add(sounding_midi % 12)

    expected_set = frozenset(expected_pitch_classes)
    if sounding_pcs != expected_set:
        raise ValueError(
            f"{context} sounding pitch classes {sorted(sounding_pcs)} do not match "
            f"expected {sorted(expected_set)} for profile {profile.profile_id!r} "
            f"(missing={sorted(expected_set - sounding_pcs)}, "
            f"extra={sorted(sounding_pcs - expected_set)})"
        )

    fingers = _count_fretting_fingers_validated(frets, profile.capo_fret)
    if fingers > MAX_FRETTING_FINGERS:
        raise ValueError(
            f"{context} requires {fingers} fretting fingers (max {MAX_FRETTING_FINGERS})"
        )

    delta, slots = _compute_fret_span_validated(frets, profile.capo_fret)
    limit = AGE_BAND_SPAN_LIMITS[target_age_band]
    if delta > limit.max_exclusive_delta or slots > limit.max_inclusive_slots:
        raise ValueError(
            f"{context} fret span (exclusive_delta={delta}, inclusive_slots={slots}) exceeds "
            f"age band {target_age_band!r} limit "
            f"(max_exclusive_delta={limit.max_exclusive_delta}, "
            f"max_inclusive_slots={limit.max_inclusive_slots})"
        )


def validate_lesson_playability(
    lesson: TabLesson,
    profiles: Mapping[str, InstrumentProfile],
) -> None:
    """Validate every event voicing and pluck target in `lesson` against `profiles`."""
    if not isinstance(lesson, TabLesson):
        raise TypeError(f"lesson must be a TabLesson, got {type(lesson).__name__}")
    for pid in lesson.instrument_profile_ids:
        if pid not in profiles:
            raise ValueError(
                f"lesson {lesson.lesson_id!r} references unknown instrument profile {pid!r}"
            )
    for ev_idx, ev in enumerate(lesson.events):
        for pid in lesson.instrument_profile_ids:
            profile = profiles[pid]
            voicings = ev.voicings_for(pid)
            pluck_idx: int | None = None
            if ev.gesture.type == "pluck":
                # Type narrowing only; TabGesture.__post_init__ guarantees non-None for pluck.
                assert ev.gesture.string_index is not None
                pluck_idx = ev.gesture.string_index
                if pluck_idx >= profile.string_count:
                    raise ValueError(
                        f"{lesson.lesson_id}.events[{ev_idx}].gesture.string_index "
                        f"({pluck_idx}) out of range for profile {pid!r} "
                        f"string_count ({profile.string_count})"
                    )
            for v_idx, voicing in enumerate(voicings):
                ctx = f"{lesson.lesson_id}.events[{ev_idx}].valid_voicings[{pid}][{v_idx}]"
                validate_voicing_playability(
                    voicing,
                    profile,
                    lesson.target_age_band,
                    ev.pitch_class_set,
                    context=ctx,
                )
                if pluck_idx is not None and voicing[pluck_idx] < 0:
                    raise ValueError(f"{ctx} cannot pluck muted string_index ({pluck_idx})")


def event_to_chord_voicing(
    event: TabEvent,
    profile_id: str,
    *,
    capo_fret: int = 0,
) -> ChordVoicing:
    """Convert one U5 absolute-fret TabEvent into a U4 capo-relative ChordVoicing."""
    if not isinstance(event, TabEvent):
        raise TypeError(f"event must be a TabEvent, got {type(event).__name__}")
    capo = _require_strict_int(capo_fret, "capo_fret", 0, MAX_MIDI_PITCH)
    if not event.pitch_class_set:
        raise ValueError(
            f"cannot convert percussive event ({event.gesture.type!r}) with empty "
            "pitch_class_set to ChordVoicing"
        )
    try:
        voicings = event.voicings_for(profile_id)
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc
    if len(voicings) > MAX_VOICINGS:
        raise ValueError(
            f"profile {profile_id!r} has {len(voicings)} voicings, exceeding "
            f"U4 MAX_VOICINGS = {MAX_VOICINGS}"
        )
    converted: list[tuple[int, ...]] = []
    for v_idx, voicing in enumerate(voicings):
        rel: list[int] = []
        for s_idx, fret in enumerate(voicing):
            if fret == -1:
                rel.append(-1)
                continue
            if fret < capo:
                raise ValueError(
                    f"event {event.chord_symbol!r} voicing[{v_idx}][{s_idx}] fret ({fret}) is "
                    f"behind capo_fret ({capo}) for profile {profile_id!r}"
                )
            rel.append(fret - capo)
        converted.append(tuple(rel))
    mask = sum(1 << pc for pc in event.pitch_class_set)
    return ChordVoicing(mask, tuple(converted))


def _detect_prerequisite_cycle(
    sorted_ids: Sequence[str],
    sorted_prereqs: Mapping[str, tuple[str, ...]],
) -> None:
    # Iterative 3-color DFS avoids Python recursion limits and reports the exact cycle path.
    color: dict[str, int] = dict.fromkeys(sorted_ids, 0)
    for start in sorted_ids:
        if color[start] != 0:
            continue
        color[start] = 1
        stack: list[tuple[str, int]] = [(start, 0)]
        path: list[str] = [start]
        path_index: dict[str, int] = {start: 0}
        while stack:
            node, idx = stack[-1]
            prereqs = sorted_prereqs[node]
            if idx >= len(prereqs):
                stack.pop()
                path.pop()
                del path_index[node]
                color[node] = 2
                continue
            stack[-1] = (node, idx + 1)
            nxt = prereqs[idx]
            if color[nxt] == 1:
                cycle = [*path[path_index[nxt] :], nxt]
                raise ValueError(f"prerequisite DAG cycle detected: {' -> '.join(cycle)}")
            if color[nxt] == 0:
                color[nxt] = 1
                path_index[nxt] = len(path)
                path.append(nxt)
                stack.append((nxt, 0))


def _lexicographic_topo_sort(
    sorted_ids: Sequence[str],
    sorted_prereqs: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    in_degree = {lid: len(sorted_prereqs[lid]) for lid in sorted_ids}
    dependents: dict[str, list[str]] = {lid: [] for lid in sorted_ids}
    for lid in sorted_ids:
        for prereq in sorted_prereqs[lid]:
            dependents[prereq].append(lid)

    heap = [lid for lid in sorted_ids if in_degree[lid] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        node = heapq.heappop(heap)
        order.append(node)
        for dep in dependents[node]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                heapq.heappush(heap, dep)
    return tuple(order)


def validate_prerequisite_dag(lessons: Sequence[TabLesson]) -> tuple[str, ...]:
    """Validate prerequisite DAG integrity and return deterministic lexicographic topo order."""
    by_id: dict[str, TabLesson] = {}
    for lesson in lessons:
        if not isinstance(lesson, TabLesson):
            raise TypeError(f"lessons must contain TabLesson items, got {type(lesson).__name__}")
        if lesson.lesson_id in by_id:
            raise ValueError(f"duplicate lesson_id in catalog: {lesson.lesson_id!r}")
        by_id[lesson.lesson_id] = lesson

    sorted_ids = sorted(by_id)
    sorted_prereqs: dict[str, tuple[str, ...]] = {}
    for lid in sorted_ids:
        raw_prereqs = by_id[lid].prerequisites
        seen: set[str] = set()
        for prereq in raw_prereqs:
            if prereq in seen:
                raise ValueError(f"lesson {lid!r} contains duplicate prerequisite {prereq!r}")
            seen.add(prereq)
            if prereq == lid:
                raise ValueError(f"lesson {lid!r} has a self-loop prerequisite")
            if prereq not in by_id:
                raise ValueError(f"lesson {lid!r} references missing prerequisite {prereq!r}")
        sorted_prereqs[lid] = tuple(sorted(raw_prereqs))

    # Run DFS for exact cycle diagnostics before Kahn's min-heap emits deterministic topo order.
    _detect_prerequisite_cycle(sorted_ids, sorted_prereqs)
    return _lexicographic_topo_sort(sorted_ids, sorted_prereqs)


def validate_drill_catalog(
    lessons: Sequence[TabLesson],
    profiles: Mapping[str, InstrumentProfile],
) -> tuple[str, ...]:
    """Validate playability for every lesson and acyclicity across the prerequisite DAG."""
    for lesson in lessons:
        validate_lesson_playability(lesson, profiles)
    return validate_prerequisite_dag(lessons)
