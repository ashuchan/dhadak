"""Semi-automated live acoustic guitar smoke-test harness for Dhadak Stage 1.

Launches the hardened loopback practice UI, captures strictly non-audio telemetry
metadata in volatile RAM, supports live AggregatorConfig/PolicyConfig/ELI5 template
overrides (verified by the 5-layer output verifier), and writes metadata-only
JSON/Markdown diagnostic reports with heuristic tuning hints.

Pure Python 3.11+ stdlib only; acyclic tests -> scripts -> src dependency order.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import secrets
import statistics
import subprocess
import sys
import threading
import webbrowser
from array import array
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(SRC_DIR))

from dhadak.coach_renderer import CoachingCandidate  # noqa: E402
from dhadak.diagnosis_aggregator import AggregatorConfig  # noqa: E402
from dhadak.drill_catalog import load_starter_drills  # noqa: E402
from dhadak.eli5_templates import CoachingSituation  # noqa: E402
from dhadak.feedback_log import _assert_no_link_ancestors  # noqa: E402
from dhadak.instrument_profile import _require_finite_float, _require_strict_int  # noqa: E402
from dhadak.pedagogy_policy import DrillGraph, PolicyConfig  # noqa: E402
from dhadak.practice_server import DEFAULT_HOST, DEFAULT_PORT, create_practice_server  # noqa: E402
from dhadak.practice_session import (  # noqa: E402
    ALLOWED_PRACTICE_PROFILE_IDS,
    MAX_CAPO_FRET,
    MIN_CAPO_FRET,
    PracticeSession,
)
from dhadak.telemetry_schema import (  # noqa: E402
    _reject_constant,
    _reject_duplicate_keys,
    _require_str_choice,
)
from scripts.run_tests import scan_raw_media_leaks  # noqa: E402

DEFAULT_MAX_EVENTS = 10_000
_MAX_DEPTH = 32
_FORBIDDEN_AUDIO_TOKENS = ("pcm", "samples", "audio", "wav", "waveform")
_ALLOWED_HANDEDNESS = frozenset({"right", "left"})
_SAFETY_TEMPLATE_ONLY = frozenset(
    {
        CoachingSituation.PAIN_BREAK.value,
        CoachingSituation.RETUNE.value,
        CoachingSituation.ABSTAIN.value,
    }
)
_CONFIG_KEYS = frozenset(
    {
        "profile_id",
        "capo_fret",
        "handedness",
        "exercise_id",
        "aggregator",
        "policy",
        "template_overrides",
    }
)
_AGG_KEYS = frozenset(f.name for f in fields(AggregatorConfig))
_POL_KEYS = frozenset(f.name for f in fields(PolicyConfig))
_SITUATIONS_BY_VALUE = {s.value: s for s in CoachingSituation}
_SHORT_CIRCUIT_ABSTAINS = frozenset({"SILENT", "CLIPPING"})
_NO_RT60_ABSTAINS = frozenset({"SILENT", "CLIPPING", "LOW_SNR"})
_VALID_STRING_CLASSES = frozenset({"CLEAN", "BUZZ", "DEAD"})
_DIRECTIONAL_EXPECTED = frozenset({"DOWN", "UP"})

CHECKLIST_STEPS: tuple[tuple[str, str], ...] = (
    ("tune_strings", "Pluck open strings (E2-E4) until >=1 pitched tuner reading lands."),
    ("clean_bar", "Play a steady clean bar (no abstention, primary_fault == NONE)."),
    ("string_check", "Run a single-string check classifying CLEAN, BUZZ, or DEAD."),
    ("tempo_bar", "Play a rushing or dragging bar to verify tempo-drift detection."),
    ("abstain_check", "Record a quiet or noisy bar to verify fail-closed abstention."),
    ("feedback_override", 'Click "I played it right!" once after a scored bar.'),
)


@dataclass(frozen=True)
class SmokeConfig:
    """Validated live smoke-test session configuration and optional copy overrides."""

    profile_id: str = "guitar_steel_standard"
    capo_fret: int = 0
    handedness: str = "right"
    exercise_id: str | None = None
    aggregator: AggregatorConfig = field(default_factory=AggregatorConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    template_overrides: dict[CoachingSituation, str] = field(default_factory=dict)


def sample_smoke_config_dict() -> dict[str, Any]:
    """Return a starter JSON-serializable tuning configuration matching defaults."""
    return {
        "profile_id": "guitar_steel_standard",
        "capo_fret": 0,
        "handedness": "right",
        "exercise_id": None,
        "aggregator": asdict(AggregatorConfig()),
        "policy": asdict(PolicyConfig()),
        "template_overrides": {},
    }


def _parse_json_obj(raw_text: str, ctx: str) -> dict[str, Any]:
    data = json.loads(
        raw_text, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys
    )
    if not isinstance(data, dict):
        raise ValueError(f"{ctx} must be a JSON object, got {type(data).__name__}")
    return data


def _require_subset_dict(raw: Any, allowed: frozenset[str], ctx: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{ctx} must be a JSON object, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ValueError(f"unknown {ctx} keys: {unknown}")
    return raw


def load_smoke_config(path: Path) -> SmokeConfig:
    """Load and strictly validate a live smoke-test configuration JSON file."""
    data = _require_subset_dict(
        _parse_json_obj(path.read_text(encoding="utf-8"), "smoke config"),
        _CONFIG_KEYS,
        "smoke config",
    )
    profile_id = _require_str_choice(
        data.get("profile_id", "guitar_steel_standard"),
        "profile_id",
        frozenset(ALLOWED_PRACTICE_PROFILE_IDS),
    )
    capo_fret = _require_strict_int(
        data.get("capo_fret", 0), "capo_fret", MIN_CAPO_FRET, MAX_CAPO_FRET
    )
    handedness = _require_str_choice(
        data.get("handedness", "right"), "handedness", _ALLOWED_HANDEDNESS
    )
    exercise_id = data.get("exercise_id")
    if exercise_id is not None:
        if not isinstance(exercise_id, str) or not exercise_id.strip():
            raise ValueError("exercise_id must be a non-empty string or null")
        known_ids = {lesson.lesson_id for lesson in DrillGraph(load_starter_drills()).lessons}
        if exercise_id not in known_ids:
            raise ValueError(f"unknown exercise_id: {exercise_id!r}")

    aggregator = AggregatorConfig(
        **_require_subset_dict(data.get("aggregator", {}), _AGG_KEYS, "aggregator")
    )
    policy = PolicyConfig(**_require_subset_dict(data.get("policy", {}), _POL_KEYS, "policy"))

    raw_overrides = data.get("template_overrides", {})
    if not isinstance(raw_overrides, dict):
        raise ValueError(
            f"template_overrides must be a JSON object, got {type(raw_overrides).__name__}"
        )
    overrides: dict[CoachingSituation, str] = {}
    for key, val in raw_overrides.items():
        if not isinstance(key, str) or key not in _SITUATIONS_BY_VALUE:
            raise ValueError(f"unknown CoachingSituation override key: {key!r}")
        if key in _SAFETY_TEMPLATE_ONLY:
            raise ValueError(
                f"template_overrides cannot override safety situation {key!r}; "
                "CoachRenderer enforces built-in safety templates."
            )
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"template_overrides[{key!r}] must be a non-empty string")
        overrides[_SITUATIONS_BY_VALUE[key]] = val

    return SmokeConfig(
        profile_id, capo_fret, handedness, exercise_id, aggregator, policy, overrides
    )


class OverrideCoachProvider:
    """Routes configured ELI5 overrides through CoachRenderer's 5-layer verifier."""

    def __init__(self, overrides: Mapping[CoachingSituation, str]) -> None:
        self._overrides = dict(overrides)

    def propose_candidate(
        self,
        directive: Any,
        situation: CoachingSituation,
        *,
        age_band: str,
        bar_index: int,
        drill_seed: int,
    ) -> CoachingCandidate | None:
        del age_band, bar_index, drill_seed
        template = self._overrides.get(situation)
        if template is None:
            return None
        return CoachingCandidate(
            text_template=template, exercise_id=directive.exercise_id, source="llm"
        )


def _validate_and_copy_telemetry(obj: Any, *, depth: int = 0) -> Any:
    """Recursively reject raw-audio keys, binary buffers, non-finite floats, and non-JSON types."""
    if depth > _MAX_DEPTH:
        raise ValueError(f"telemetry nesting depth exceeded {_MAX_DEPTH}")
    if obj is None or type(obj) in (bool, int, str):
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            raise ValueError(f"non-finite telemetry float rejected: {obj!r}")
        return obj
    if isinstance(obj, (bytes, bytearray, memoryview, array)):
        raise ValueError(f"binary/buffer telemetry value rejected: {type(obj).__name__}")
    if isinstance(obj, dict):
        copied: dict[str, Any] = {}
        for key, value in obj.items():
            if type(key) is not str:
                raise TypeError(f"telemetry dict key must be str, got {type(key).__name__}")
            key_lower = key.lower()
            if any(token in key_lower for token in _FORBIDDEN_AUDIO_TOKENS):
                raise ValueError(f"forbidden raw-audio telemetry key rejected: {key!r}")
            copied[key] = _validate_and_copy_telemetry(value, depth=depth + 1)
        return copied
    if isinstance(obj, (list, tuple)):
        return [_validate_and_copy_telemetry(item, depth=depth + 1) for item in obj]
    raise TypeError(f"unsupported telemetry value type: {type(obj).__name__}")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class SmokeTelemetryRecorder:
    """Thread-safe bounded RAM recorder accepting strictly validated non-audio metadata."""

    def __init__(self, *, max_events: int = DEFAULT_MAX_EVENTS) -> None:
        self._max_events = _require_strict_int(max_events, "max_events", 1, 100_000)
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._truncated_events = 0

    def record(self, event: dict[str, Any]) -> None:
        """Validate payload before enforcing max_events so leaks never slip past."""
        if not isinstance(event, dict):
            raise TypeError(f"telemetry event must be a dict, got {type(event).__name__}")
        sanitized = _validate_and_copy_telemetry(event)
        sanitized["utc_iso"] = _utc_now_iso()
        with self._lock:
            if len(self._events) >= self._max_events:
                self._truncated_events += 1
                return
            self._events.append(sanitized)

    def snapshot(self) -> tuple[list[dict[str, Any]], int]:
        """Return a deep-copied snapshot of retained events and truncation count."""
        with self._lock:
            return (copy.deepcopy(self._events), self._truncated_events)


def evaluate_checklist(events: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Evaluate the 6-step live acoustic guitar smoke-test checklist from events."""
    pitched_strings: set[int] = set()
    tuner_n = clean_n = string_n = tempo_n = abstain_n = fb_n = 0

    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        kind = ev.get("event")
        if kind == "tuner" and ev.get("has_pitch") is True:
            tuner_n += 1
            idx = ev.get("matched_string_index")
            if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
                pitched_strings.add(idx)
        elif kind == "bar_scored":
            if ev.get("bar_abstain_reason") == "NONE":
                if ev.get("primary_fault") == "NONE":
                    clean_n += 1
                if ev.get("timing_drift_label") not in (None, "ON_TIME") or (
                    ev.get("primary_fault") == "PULSE_TIMING"
                ):
                    tempo_n += 1
            else:
                abstain_n += 1
        elif kind == "string_check" and ev.get("classification") in _VALID_STRING_CLASSES:
            string_n += 1
        elif kind == "played_it_right":
            fb_n += 1

    return {
        "tune_strings": {
            "passed": tuner_n >= 1,
            "count": tuner_n,
            "distinct_strings": sorted(pitched_strings),
        },
        "clean_bar": {"passed": clean_n >= 1, "count": clean_n},
        "string_check": {"passed": string_n >= 1, "count": string_n},
        "tempo_bar": {"passed": tempo_n >= 1, "count": tempo_n},
        "abstain_check": {"passed": abstain_n >= 1, "count": abstain_n},
        "feedback_override": {"passed": fb_n >= 1, "count": fb_n},
    }


def _stats(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": round(min(values), 3),
        "median": round(statistics.median(values), 3),
        "max": round(max(values), 3),
    }


def _is_fin(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def _build_suggestions(
    snrs: Sequence[float],
    bar_abstains: Counter[str],
    onset_mae: float | None,
    dir_unk_rate: float | None,
    missing_rate: float | None,
    override_rejections: Sequence[dict[str, Any]],
    paired_overrides: Sequence[dict[str, Any]],
) -> list[str]:
    hints: list[str] = []
    if snrs and (med := statistics.median(snrs)) < 12.0:
        hints.append(
            f"Low room SNR (median {med:.1f} dB): move mic closer to sound hole or review "
            "core/src/dsp_health_gate.cpp."
        )
    if bar_abstains.get("HIGH_REVERB", 0) > 0:
        hints.append(
            "HIGH_REVERB observed: test in a softer room or tune Stage 2 RT60 envelope in "
            "core/src/dsp_health_gate.cpp."
        )
    if onset_mae is not None and onset_mae > 25.0:
        hints.append(
            f"Onset MAE {onset_mae:.1f} ms > 25 ms: check mic timing and core/src/strum_align.cpp."
        )
    if dir_unk_rate is not None and dir_unk_rate > 0.25:
        hints.append(
            f"DIRECTION_UNKNOWN rate {dir_unk_rate:.0%}: tune aggregator.min_direction_confidence "
            "or core/src/strum_direction.cpp."
        )
    if missing_rate is not None and missing_rate > 0.30:
        hints.append(
            f"High missing-string rate ({missing_rate:.0%}): inspect "
            "core/src/dsp_string_check.cpp, core/src/strum_articulation.cpp, and "
            "core/src/strum_chord.cpp."
        )
    if override_rejections:
        hints.append(
            f"{len(override_rejections)} template_overrides fell back (verifier/slot/provider); "
            "inspect rejected layers/reasons before editing src/dhadak/eli5_templates.py."
        )
    if paired_overrides:
        hints.append(
            f"{len(paired_overrides)} 'I played it right!' override(s): inspect paired bars to "
            "tune AggregatorConfig/PolicyConfig."
        )
    return hints or ["No threshold anomalies flagged; confirm against manual ear check."]


def analyze_smoke_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Compute filtered room/DSP/coaching metrics and actionable tuning hints."""
    events = report.get("events", [])
    if not isinstance(events, list):
        raise ValueError(f"smoke report 'events' must be a list, got {type(events).__name__}")
    counts: Counter[str] = Counter()
    bar_abstains: Counter[str] = Counter()
    win_abstains: Counter[str] = Counter()
    snrs: list[float] = []
    rt60s: list[float] = []
    confs: list[float] = []
    cents_abs: list[float] = []
    drifts: list[float] = []
    switches: list[float] = []
    onsets_abs: list[float] = []
    dir_confs: list[float] = []
    elig = miss = extra = dir_elig = dir_unk = override_ok = 0
    rejections: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    last_bar: dict[tuple[Any, Any], Mapping[str, Any]] = {}

    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        kind = str(ev.get("event", "unknown"))
        counts[kind] += 1
        if kind == "tuner" and ev.get("has_pitch") is True and _is_fin(ev.get("cents_offset")):
            cents_abs.append(abs(float(ev["cents_offset"])))
        elif kind == "bar_scored":
            last_bar[(ev.get("exercise_id"), ev.get("bar_index"))] = ev
            bar_ab = str(ev.get("bar_abstain_reason", "NONE"))
            bar_abstains[bar_ab] += 1
            win_abstains[str(ev.get("window_abstain_reason", "NONE"))] += 1
            # C++ leaves snr=0 on SILENT/CLIPPING, rt60=0 on LOW_SNR, and conf=0 on abstentions.
            if bar_ab not in _SHORT_CIRCUIT_ABSTAINS and _is_fin(ev.get("snr_db")):
                snrs.append(float(ev["snr_db"]))
            if bar_ab not in _NO_RT60_ABSTAINS and _is_fin(ev.get("rt60_proxy_ms")):
                rt60s.append(float(ev["rt60_proxy_ms"]))
            if bar_ab == "NONE" and _is_fin(ev.get("frame_confidence")):
                confs.append(float(ev["frame_confidence"]))
            if bar_ab == "NONE":
                if _is_fin(ev.get("timing_drift_mean_ms")):
                    drifts.append(float(ev["timing_drift_mean_ms"]))
                if _is_fin(ev.get("chord_switch_delay_ms")):
                    switches.append(float(ev["chord_switch_delay_ms"]))
                for slot in ev.get("stroke_events", []):
                    if not isinstance(slot, Mapping):
                        continue
                    exp, det = slot.get("expected"), slot.get("detected")
                    if (
                        exp == "NONE"
                        or det in ("NONE", "MISSED")
                        or slot.get("slot_abstain_reason") != "NONE"
                    ):
                        continue
                    elig += 1
                    if _is_fin(slot.get("onset_err_ms")):
                        onsets_abs.append(abs(float(slot["onset_err_ms"])))
                    miss += int(bool(slot.get("strings_missing")))
                    extra += int(bool(slot.get("extra_open_strings")))
                    if exp in _DIRECTIONAL_EXPECTED:
                        dir_elig += 1
                        if det == "DIRECTION_UNKNOWN":
                            dir_unk += 1
                        elif _is_fin(slot.get("dir_conf")):
                            dir_confs.append(float(slot["dir_conf"]))
            fb_reason = ev.get("fallback_reason")
            if ev.get("coach_source") == "llm" and not ev.get("used_fallback"):
                override_ok += 1
            elif ev.get("used_fallback") is True and fb_reason not in (None, "provider_none"):
                rejections.append(
                    {
                        "exercise_id": ev.get("exercise_id"),
                        "bar_index": ev.get("bar_index"),
                        "situation": ev.get("coach_situation"),
                        "fallback_reason": fb_reason,
                        "layers": list(ev.get("rejected_verifier_layers", [])),
                        "reasons": list(ev.get("rejected_verifier_reasons", [])),
                    }
                )
        elif kind == "played_it_right":
            matched = last_bar.get((ev.get("exercise_id"), ev.get("bar_index")))
            paired.append(
                {
                    "feedback": dict(ev),
                    "matched_bar": None
                    if matched is None
                    else {
                        "bar_abstain_reason": matched.get("bar_abstain_reason"),
                        "primary_fault": matched.get("primary_fault"),
                        "snr_db": matched.get("snr_db"),
                        "timing_drift_label": matched.get("timing_drift_label"),
                        "coach_text": matched.get("coach_text"),
                    },
                }
            )

    dir_unk_rate = _ratio(dir_unk, dir_elig)
    miss_rate = _ratio(miss, elig)
    onset_mae = round(statistics.fmean(onsets_abs), 3) if onsets_abs else None
    return {
        "event_counts": dict(counts),
        "truncated_events": int(report.get("truncated_events", 0)),
        "checklist": evaluate_checklist(events),
        "bar_abstain_breakdown": dict(bar_abstains),
        "window_abstain_breakdown": dict(win_abstains),
        "snr_db": _stats(snrs),
        "rt60_proxy_ms": _stats(rt60s),
        "frame_confidence": _stats(confs),
        "tuner_abs_cents": _stats(cents_abs),
        "timing_drift_mean_ms": _stats(drifts),
        "chord_switch_delay_ms": _stats(switches),
        "onset_err_abs_ms": _stats(onsets_abs),
        "onset_mae_ms": onset_mae,
        "dir_conf": _stats(dir_confs),
        "direction_unknown_rate": dir_unk_rate,
        "missing_string_slot_rate": miss_rate,
        "extra_open_string_slot_rate": _ratio(extra, elig),
        "override_accepted_count": override_ok,
        "override_rejections": rejections,
        "played_it_right_overrides": paired,
        "tuning_suggestions": _build_suggestions(
            snrs, bar_abstains, onset_mae, dir_unk_rate, miss_rate, rejections, paired
        ),
    }


def render_markdown_report(
    report: Mapping[str, Any], *, analysis: Mapping[str, Any] | None = None
) -> str:
    """Render a concise human-readable Markdown summary for a live smoke session."""
    a = analyze_smoke_report(report) if analysis is None else analysis
    cfg = report.get("config", {})
    lines = [
        "# Dhadak Live Acoustic Guitar Smoke Report",
        "",
        f"- **Profile:** `{cfg.get('profile_id', 'unknown')}` (capo `{cfg.get('capo_fret', 0)}`, "
        f"handedness `{cfg.get('handedness', 'right')}`)",
        f"- **Raw-media leaks:** `{len(report.get('raw_media_leaks', []))}`",
        f"- **Events retained:** `{sum(a['event_counts'].values())}` "
        f"(truncated: `{a['truncated_events']}`)",
        "",
        "## 6-Step Checklist",
        "",
        "| Step | Status | Count | Description |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for key, desc in CHECKLIST_STEPS:
        row = a["checklist"][key]
        lines.append(
            f"| `{key}` | {'PASS' if row['passed'] else 'PENDING'} | {row['count']} | {desc} |"
        )
    lines.extend(
        [
            "",
            "## Key Signal & Coaching Metrics",
            "",
            f"- **SNR (dB, excl. SILENT/CLIPPING):** `{a['snr_db']}`",
            f"- **RT60 proxy (ms):** `{a['rt60_proxy_ms']}`",
            f"- **Frame confidence:** `{a['frame_confidence']}`",
            f"- **Tuner |cents|:** `{a['tuner_abs_cents']}`",
            f"- **Onset MAE (ms):** `{a['onset_mae_ms']}` (`{a['onset_err_abs_ms']}`)",
            f"- **Direction confidence / UNKNOWN rate:** `{a['dir_conf']}` / "
            f"`{a['direction_unknown_rate']}`",
            f"- **Missing / extra open string slot rates:** "
            f"`{a['missing_string_slot_rate']}` / `{a['extra_open_string_slot_rate']}`",
            f"- **Overrides accepted / rejected:** `{a['override_accepted_count']}` / "
            f"`{len(a['override_rejections'])}`",
            "",
            "## Tuning Suggestions",
            "",
            *(f"- {hint}" for hint in a["tuning_suggestions"]),
        ]
    )
    return "\n".join(lines) + "\n"


def _write_text_safely(path: Path, content: str, *, exclusive: bool = False) -> None:
    _assert_no_link_ancestors(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _default_output_dir(repo_root: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return repo_root / "build" / "live_smoke" / f"{stamp}_{secrets.token_hex(2)}"


def run_live_session(
    config: SmokeConfig,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    output_dir: Path | None = None,
    open_browser: bool = True,
    build_core: bool = True,
    duration_seconds: float | None = None,
    repo_root: Path = REPO_ROOT,
) -> tuple[int, Path]:
    """Run one loopback live guitar smoke session and emit JSON + Markdown reports."""
    if duration_seconds is not None:
        duration_seconds = _require_finite_float(duration_seconds, "duration_seconds")
        if duration_seconds <= 0.0:
            raise ValueError(f"duration_seconds must be > 0.0, got {duration_seconds}")
    if build_core:
        proc = subprocess.run(
            [sys.executable, "-B", str(repo_root / "scripts" / "build_core.py")],
            cwd=str(repo_root),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"scripts/build_core.py failed with exit code {proc.returncode}")

    # Check symlinks/junctions before resolve() so links are never silently followed.
    raw_out_dir = _default_output_dir(repo_root) if output_dir is None else output_dir
    _assert_no_link_ancestors(raw_out_dir)
    out_dir = raw_out_dir.resolve()
    feedback_dir = out_dir / "feedback"
    _assert_no_link_ancestors(feedback_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recorder = SmokeTelemetryRecorder()
    provider = (
        OverrideCoachProvider(config.template_overrides) if config.template_overrides else None
    )
    session = PracticeSession(
        feedback_dir=feedback_dir,
        profile_id=config.profile_id,
        capo_fret=config.capo_fret,
        handedness=config.handedness,
        exercise_id=config.exercise_id,
        coach_provider=provider,
        aggregator_config=config.aggregator,
        policy_config=config.policy,
        telemetry_observer=recorder.record,
    )
    try:
        server = create_practice_server(session, host=host, port=port, owns_session=True)
    except Exception:
        session.close()
        raise
    url = f"{server.expected_origin}/"
    timer: threading.Timer | None = None
    try:
        print(f"[dhadak-live-smoke] UI ready at {url}")
        for idx, (key, desc) in enumerate(CHECKLIST_STEPS, start=1):
            print(f"  {idx}. [{key}] {desc}")
        print("[dhadak-live-smoke] Press Ctrl+C when finished to write the diagnostic report.")
        if open_browser:
            try:
                webbrowser.open(url)
            except (webbrowser.Error, OSError) as exc:
                print(f"[dhadak-live-smoke] Could not open browser: {exc}", file=sys.stderr)
        poll_interval = 0.5 if duration_seconds is None else min(0.5, duration_seconds)
        if duration_seconds is not None:
            timer = threading.Timer(duration_seconds, server.shutdown)
            timer.daemon = True
            timer.start()
        try:
            server.serve_forever(poll_interval=poll_interval)
        except KeyboardInterrupt:
            pass
    finally:
        if timer is not None:
            timer.cancel()
            if timer.is_alive():
                timer.join(timeout=1.0)
        server.server_close()

    events, truncated = recorder.snapshot()
    repo_leaks = scan_raw_media_leaks(repo_root)
    if out_dir.is_relative_to(repo_root.resolve()):
        leaks = sorted(set(repo_leaks))
    else:
        leaks = sorted(set(repo_leaks) | set(scan_raw_media_leaks(out_dir)))
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": _utc_now_iso(),
        "config": {
            "profile_id": config.profile_id,
            "capo_fret": config.capo_fret,
            "handedness": config.handedness,
            "exercise_id": config.exercise_id,
            "aggregator": asdict(config.aggregator),
            "policy": asdict(config.policy),
            "template_overrides": {k.value: v for k, v in config.template_overrides.items()},
        },
        "truncated_events": truncated,
        "raw_media_leaks": leaks,
        "events": events,
    }
    analysis = analyze_smoke_report(report)
    report["analysis"] = analysis
    md_path = out_dir / "smoke_report.md"
    _write_text_safely(
        out_dir / "smoke_report.json", json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    _write_text_safely(md_path, render_markdown_report(report, analysis=analysis))

    print(
        f"[dhadak-live-smoke] status={'FAIL' if leaks else 'PASS'} events={len(events)} "
        f"truncated={truncated} leaks={len(leaks)} report={md_path}"
    )
    if leaks:
        print(f"FAIL: raw media leak(s) detected: {', '.join(leaks)}", file=sys.stderr)
        return (1, out_dir)
    return (0, out_dir)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the live acoustic guitar smoke-test harness."""
    p = argparse.ArgumentParser(description="Run Dhadak's live acoustic guitar smoke test.")
    p.add_argument("--config", type=Path, default=None, help="Optional tuning config JSON.")
    p.add_argument("--init-config", type=Path, default=None, help="Write starter config JSON.")
    p.add_argument("--force", action="store_true", help="Allow overwriting --init-config.")
    p.add_argument("--print-sample-config", action="store_true", help="Print sample JSON config.")
    p.add_argument("--analyze", type=Path, default=None, help="Analyze an existing JSON report.")
    p.add_argument("--host", default=DEFAULT_HOST, help="Loopback IP ('127.0.0.1' or '::1').")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (0 for auto).")
    p.add_argument("--output-dir", type=Path, default=None, help="Report output directory.")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    p.add_argument("--no-build", action="store_true", help="Skip scripts/build_core.py.")
    p.add_argument("--duration-seconds", type=float, default=None, help="Auto-stop timeout (s).")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for live acoustic guitar smoke testing and report analysis."""
    args = parse_args(argv)
    if args.print_sample_config:
        print(json.dumps(sample_smoke_config_dict(), indent=2, allow_nan=False))
        return 0
    if args.init_config is not None:
        payload = json.dumps(sample_smoke_config_dict(), indent=2, allow_nan=False) + "\n"
        _write_text_safely(args.init_config, payload, exclusive=not args.force)
        print(f"[dhadak-live-smoke] wrote starter config: {args.init_config}")
        return 0
    if args.analyze is not None:
        loaded = _parse_json_obj(args.analyze.read_text(encoding="utf-8"), "smoke report")
        print(render_markdown_report(loaded), end="")
        return 0
    config = SmokeConfig() if args.config is None else load_smoke_config(args.config)
    code, _ = run_live_session(
        config,
        host=args.host,
        port=args.port,
        output_dir=args.output_dir,
        open_browser=not args.no_browser,
        build_core=not args.no_build,
        duration_seconds=args.duration_seconds,
    )
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
