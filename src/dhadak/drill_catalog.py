"""Cross-platform safe loader for the 15 original Stage 1 starter guitar drills.

Reads strictly from `src/dhadak/data/drills/` using exact case-sensitive lookup and
explicit UTF-8 decoding so Windows NTFS and Linux CI behave identically.
"""

from __future__ import annotations

from importlib import resources
from typing import Any

from dhadak.playability_validator import validate_prerequisite_dag
from dhadak.tab_json_license import require_tab_id
from dhadak.tab_json_schema import TabLesson, tab_lesson_from_json

STARTER_DRILL_COUNT = 15


def _discover_drill_entries() -> dict[str, Any]:
    drills_dir = resources.files("dhadak").joinpath("data", "drills")
    entries: dict[str, Any] = {}
    for entry in sorted(drills_dir.iterdir(), key=lambda item: item.name):
        # Fail closed on stray files or subdirectories so unvalidated assets cannot sit in drills/.
        if not entry.is_file() or not entry.name.endswith(".json"):
            raise ValueError(f"unexpected entry in data/drills: {entry.name!r}")
        entries[entry.name[:-5]] = entry
    return entries


def _load_drill_entry(stem: str, entry: Any) -> TabLesson:
    lesson = tab_lesson_from_json(entry.read_text(encoding="utf-8"))
    if lesson.lesson_id != stem:
        raise ValueError(
            f"drill file {stem!r}.json declares mismatched lesson_id {lesson.lesson_id!r}"
        )
    return lesson


def load_starter_drill(lesson_id: str) -> TabLesson:
    """Load and validate one starter drill by exact case-sensitive `lesson_id`."""
    valid_id = require_tab_id(lesson_id, "lesson_id")
    entries = _discover_drill_entries()
    entry = entries.get(valid_id)
    if entry is None:
        raise KeyError(
            f"starter drill {valid_id!r} not found among {len(entries)} starter drills "
            "(exact case-sensitive match)"
        )
    return _load_drill_entry(valid_id, entry)


def load_starter_drills(*, validate_dag: bool = True) -> tuple[TabLesson, ...]:
    """Load all 15 starter guitar drills in sorted lesson-stem order."""
    entries = _discover_drill_entries()
    lessons = [_load_drill_entry(stem, entry) for stem, entry in sorted(entries.items())]
    if len(lessons) != STARTER_DRILL_COUNT:
        raise ValueError(f"expected {STARTER_DRILL_COUNT} starter drills, found {len(lessons)}")
    if validate_dag:
        validate_prerequisite_dag(lessons)
    return tuple(lessons)
