"""Standalone pure-stdlib 30-minute Stage 1 soak and privacy verification runner.

Deliberately NOT wired into `scripts/run_tests.py --suite gate` so CI stays fast.
Does not import from `tests/` to preserve acyclic `tests -> scripts -> src` dependencies.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import random
import shutil
import sys
import tempfile
import tracemalloc
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(SRC_DIR))

from dhadak.audio_capture import (  # noqa: E402
    DEFAULT_RING_CAPACITY,
    NATIVE_SAMPLE_RATE_HZ,
    AudioCaptureSession,
    LoopbackSource,
)
from dhadak.drill_catalog import load_starter_drill  # noqa: E402
from dhadak.feedback_log import FEEDBACK_KEYS  # noqa: E402
from dhadak.practice_session import PracticeSession  # noqa: E402
from dhadak.practice_view_models import audit_learner_text  # noqa: E402
from dhadak.tab_json_schema import TabLesson  # noqa: E402
from scripts.run_tests import scan_raw_media_leaks  # noqa: E402

DEFAULT_DURATION_MINUTES = 30.0
DEFAULT_BLOCK_SAMPLES = 4_800
DEFAULT_SESSION_CYCLES = 180
DEFAULT_MAX_HEAP_GROWTH_MB = 16.0
DEFAULT_WARMUP_CYCLES = 8
SCENARIO_KINDS = ("clean", "buzz", "dead", "rushing", "dragging", "noisy", "silence", "chuck")
_EM_G_EXERCISE_ID = "guitar_open_em_g_intro"
_CHUCK_EXERCISE_ID = "guitar_pop_44_chuck_backbeat"
_STD_TUNING = (40, 45, 50, 55, 59, 64)
_DEFAULT_ACCENT_GAINS = {"strong": 1.0, "normal": 0.55, "light": 0.30, "ghost": 0.25}
# Balanced so the 30 ms chuck bursts meet DHADAK_ACCENT_STRONG relative to the bar median.
_CHUCK_ACCENT_GAINS = {"strong": 0.85, "normal": 0.55, "light": 0.40, "ghost": 0.25}
_HARMONIC_WEIGHTS = (1.0, 0.55, 0.30, 0.18, 0.10)
_STRUM_SPREAD_S = 0.008
_MAX_DURATION_MINUTES = 1_440.0
_MAX_SESSION_CYCLES = 100_000
_STRING_CHECK_FREQS_HZ = (82.41, 110.0, 146.83, 196.0, 246.94, 329.63)
_STRING_CHECK_MODES = ("clean", "buzz", "dead")


@dataclass(frozen=True)
class _ScenarioExpectation:
    expected_bpm: int
    situation: str
    exact_states: tuple[str, ...] | None = None
    required_state: str | None = None
    abstain_enum: str | None = None
    mute_slots: tuple[int, ...] = ()


_SCENARIO_EXPECTATIONS: Mapping[str, _ScenarioExpectation] = {
    "clean": _ScenarioExpectation(60, "clean_progress", exact_states=("correct",) * 4),
    "buzz": _ScenarioExpectation(60, "buzz", required_state="buzz"),
    "dead": _ScenarioExpectation(60, "dead_string", required_state="dead"),
    "rushing": _ScenarioExpectation(
        60, "rushing", exact_states=("correct", "early", "early", "early")
    ),
    "dragging": _ScenarioExpectation(
        60, "dragging", exact_states=("correct", "late", "late", "late")
    ),
    "noisy": _ScenarioExpectation(
        60, "abstain", exact_states=("abstain",) * 4, abstain_enum="LOW_SNR"
    ),
    "silence": _ScenarioExpectation(
        60, "abstain", exact_states=("abstain",) * 4, abstain_enum="SILENT"
    ),
    "chuck": _ScenarioExpectation(
        86, "clean_progress", exact_states=("correct",) * 8, mute_slots=(2, 6)
    ),
}


@dataclass(frozen=True)
class PhaseAResult:
    """Dual lock-free SPSC ring-buffer soak metrics."""

    passed: bool
    blocks_processed: int
    samples_per_stream: int
    simulated_seconds: float
    dropped_mic: int
    dropped_ref: int
    mic_size_end: int
    ref_size_end: int
    is_wiped: bool
    errors: tuple[str, ...]


@dataclass(frozen=True)
class PhaseBResult:
    """Full U1-U8 PracticeSession soak metrics (CPython heap via tracemalloc only)."""

    passed: bool
    cycles_completed: int
    warmup_cycles: int
    heap_baseline_bytes: int
    heap_end_bytes: int
    heap_growth_mb: float
    max_heap_growth_mb: float
    jargon_leaks: int
    ai_badge_violations: int
    tuner_failures: int
    verdict_failures: int
    teardown_failures: int
    errors: tuple[str, ...]


@dataclass(frozen=True)
class SoakReport:
    """Combined JSON-serializable report for the Stage 1 soak runner."""

    passed: bool
    phase_a: PhaseAResult
    phase_b: PhaseBResult
    raw_media_leaks_repo: tuple[str, ...]
    raw_media_leaks_temp: tuple[str, ...]


def _validate_positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return result


def _validate_int_range(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if not (lo <= value <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def _validate_duration_minutes(value: object) -> float:
    result = _validate_positive_finite(value, "duration_minutes")
    if result > _MAX_DURATION_MINUTES:
        raise ValueError(f"duration_minutes must be <= {_MAX_DURATION_MINUTES:g}, got {result}")
    return result


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _require_sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence, got {type(value).__name__}")
    return value


def _midi_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _grid_time_s(beat_slot: str, bpm: float, swing_ratio: float) -> float:
    """Return expected slot onset (s), matching slot_expected_time_ms in strum_align.cpp."""
    beat_pos = float(Decimal(beat_slot) - Decimal(1))
    beat_dur_ms = 60_000.0 / bpm
    whole = float(int(beat_pos + 1e-9))
    frac = max(0.0, beat_pos - whole)
    if abs(frac - 0.5) < 1e-3:
        eff_frac = swing_ratio
    elif abs(frac - 0.25) < 1e-3:
        eff_frac = 0.5 * swing_ratio
    elif abs(frac - 0.75) < 1e-3:
        eff_frac = 0.5 + 0.5 * swing_ratio
    else:
        eff_frac = frac
    return (whole + eff_frac) * beat_dur_ms / 1000.0


def _synth_pluck(
    freq_hz: float,
    duration_s: float,
    *,
    decay: float = 3.0,
    buzz: bool = False,
    rattle_a_hz: float = 2730.0,
    rattle_b_hz: float = 4190.0,
    seed: int = 0,
) -> array:
    n_samples = int(round(duration_s * NATIVE_SAMPLE_RATE_HZ))
    attack_len = max(1, int(0.004 * NATIVE_SAMPLE_RATE_HZ))
    nyquist = NATIVE_SAMPLE_RATE_HZ * 0.5
    rng = random.Random(seed)
    out = array("f", [0.0]) * n_samples
    peak = 0.0
    for i in range(n_samples):
        t = i / NATIVE_SAMPLE_RATE_HZ
        env = min(1.0, i / attack_len) * math.exp(-decay * t)
        val = 0.0
        for h_idx, weight in enumerate(_HARMONIC_WEIGHTS, start=1):
            hf = freq_hz * h_idx
            if hf >= nyquist:
                break
            val += weight * math.sin(2.0 * math.pi * hf * t)
        if buzz:
            val += (
                0.55 * math.sin(2.0 * math.pi * rattle_a_hz * t + 0.3 * rng.random())
                + 0.45 * math.sin(2.0 * math.pi * rattle_b_hz * t + 0.3 * rng.random())
                + 0.25 * (2.0 * rng.random() - 1.0)
            )
        sample = val * env
        out[i] = sample
        if abs(sample) > peak:
            peak = abs(sample)
    if peak > 0.0:
        scale = 0.85 / peak
        for i in range(n_samples):
            out[i] *= scale
    return out


def _mix_into(dst: array, src: array, *, offset_samples: int = 0, gain: float = 1.0) -> None:
    limit = min(len(dst), offset_samples + len(src))
    for i in range(max(0, offset_samples), limit):
        dst[i] = max(-0.9, min(0.9, dst[i] + src[i - offset_samples] * gain))


def _synth_chuck_burst(
    duration_s: float,
    onset_s: float,
    *,
    tau_ms: float = 30.0,
    peak_dbfs: float = -2.0,
    seed: int = 0,
) -> array:
    """Synthesize a sharp-attack percussive chuck burst strictly in RAM."""
    n_samples = int(round(duration_s * NATIVE_SAMPLE_RATE_HZ))
    buf = array("f", [0.0]) * n_samples
    start_idx = int(round(onset_s * NATIVE_SAMPLE_RATE_HZ))
    tau_s = tau_ms * 0.001
    attack_len = max(1, int(0.002 * NATIVE_SAMPLE_RATE_HZ))
    rng = random.Random(seed)
    raw: list[float] = []
    peak = 0.0
    for i in range(max(0, n_samples - start_idx)):
        t = i / NATIVE_SAMPLE_RATE_HZ
        env = min(1.0, i / attack_len) * math.exp(-t / tau_s)
        if i > attack_len and env < 1e-6:
            break
        val = env * (0.95 * rng.uniform(-1.0, 1.0) + 0.05 * math.sin(2.0 * math.pi * 1800.0 * t))
        raw.append(val)
        if abs(val) > peak:
            peak = abs(val)
    if peak > 0.0:
        scale = min(0.9, 10.0 ** (peak_dbfs / 20.0)) / peak
        for i, val in enumerate(raw):
            buf[start_idx + i] = val * scale
    return buf


def _add_pink_noise(samples: array, snr_db: float, *, seed: int = 0) -> array:
    """Mix Kellet 7-pole pink noise in RAM, clamping to [-0.9, 0.9] to trigger LOW_SNR not CLIP.

    Intentionally kept local (instead of importing tests/fixtures/audio_synth.py) to preserve
    the acyclic tests -> scripts -> src dependency direction.
    """
    n = len(samples)
    if n == 0:
        return array("f")
    rng = random.Random(seed)
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    noise = [0.0] * n
    for i in range(n):
        white = rng.gauss(0.0, 1.0)
        b0 = 0.99886 * b0 + white * 0.0555179
        b1 = 0.99332 * b1 + white * 0.0750759
        b2 = 0.96900 * b2 + white * 0.1538520
        b3 = 0.86650 * b3 + white * 0.3104856
        b4 = 0.55000 * b4 + white * 0.5329522
        b5 = -0.7616 * b5 - white * 0.0168980
        noise[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362
        b6 = white * 0.115926
    sig_rms = math.sqrt(sum(s * s for s in samples) / n)
    noise_rms = math.sqrt(sum(x * x for x in noise) / n)
    target_rms = sig_rms / (10.0 ** (snr_db / 20.0)) if sig_rms > 0.0 else 0.01
    scale = (target_rms / noise_rms) if noise_rms > 1e-12 else 0.0
    out = array("f", [0.0]) * n
    # Clamp to [-0.9, 0.9] so noisy bars trigger LOW_SNR instead of CLIPPING.
    for i in range(n):
        out[i] = max(-0.9, min(0.9, samples[i] + noise[i] * scale))
    return out


def _synth_lesson_bar(
    lesson: TabLesson,
    *,
    onset_offsets_s: Sequence[float] | None = None,
    mode: str = "clean",
    accent_gains: Mapping[str, float] | None = None,
    pluck_dur_s: float = 0.7,
    chuck_peak_dbfs: float = -2.0,
    seed: int = 0,
) -> array:
    bpm = lesson.target_bpm
    duration_s = lesson.meter.num * (60.0 / bpm)
    n_samples = int(round(duration_s * NATIVE_SAMPLE_RATE_HZ))
    buf = array("f", [0.0]) * n_samples
    gains = _DEFAULT_ACCENT_GAINS if accent_gains is None else accent_gains
    decay = {"clean": 3.0, "buzz": 4.0, "dead": 22.0}[mode]
    for idx, ev in enumerate(lesson.events):
        offset_s = 0.0 if onset_offsets_s is None else onset_offsets_s[idx]
        onset_s = max(
            0.0,
            _grid_time_s(ev.beat_slot, bpm, lesson.meter.swing_ratio) + offset_s,
        )
        if ev.gesture.type == "chuck":
            seg = _synth_chuck_burst(
                duration_s, onset_s, tau_ms=30.0, peak_dbfs=chuck_peak_dbfs, seed=seed + idx * 17
            )
            _mix_into(buf, seg, gain=1.0)
            continue
        frets = ev.voicings_for("guitar_steel_standard")[0]
        active = [
            (s_idx, _midi_freq(open_midi + fret))
            for s_idx, (open_midi, fret) in enumerate(zip(_STD_TUNING, frets, strict=True))
            if fret >= 0
        ]
        # Intentional difference vs audio_synth.py: buzz omits extra exp(-2.5*t) decay so rattle
        # stays prominent across short soak plucks; _mix_into clamps to [-0.9, 0.9] to avoid clip.
        if not active:
            continue
        if ev.gesture.direction == "up":
            active.reverse()
        per_string_gain = gains[ev.accent] / len(active)
        p_dur = min(pluck_dur_s, max(0.05, duration_s - onset_s))
        for order_idx, (s_idx, freq_hz) in enumerate(active):
            # Stagger per-string rattle freqs to avoid pi-phase cancellation across 8 ms spread.
            pluck = _synth_pluck(
                freq_hz,
                p_dur,
                decay=decay,
                buzz=(mode == "buzz"),
                rattle_a_hz=2730.0 + s_idx * 173.0,
                rattle_b_hz=4190.0 + s_idx * 191.0,
                seed=seed + idx * 17 + s_idx * 31,
            )
            start_idx = int(round((onset_s + order_idx * _STRUM_SPREAD_S) * NATIVE_SAMPLE_RATE_HZ))
            _mix_into(buf, pluck, offset_samples=start_idx, gain=per_string_gain)
    return buf


def _build_soak_fixtures(block_samples: int) -> dict[str, array]:
    """Precompute a small volatile-RAM fixture bank so Phase B measures steady-state memory."""
    block_pcm = array(
        "f",
        (
            0.25 * math.sin(2.0 * math.pi * 220.0 * (i / NATIVE_SAMPLE_RATE_HZ))
            for i in range(block_samples)
        ),
    )
    em_g = load_starter_drill(_EM_G_EXERCISE_ID)
    chuck_drill = load_starter_drill(_CHUCK_EXERCISE_ID)
    clean_bar = _synth_lesson_bar(em_g, seed=1)
    fixtures: dict[str, array] = {
        "block": block_pcm,
        "tune_e2": _synth_pluck(82.41, 0.35, seed=2),
        "clean": clean_bar,
        "buzz": _synth_lesson_bar(em_g, mode="buzz", seed=6),
        "dead": _synth_lesson_bar(em_g, mode="dead", seed=7),
        "rushing": _synth_lesson_bar(em_g, onset_offsets_s=(0.0, -0.08, -0.12, -0.16), seed=8),
        "dragging": _synth_lesson_bar(em_g, onset_offsets_s=(0.0, 0.08, 0.12, 0.16), seed=9),
        "noisy": _add_pink_noise(clean_bar, 3.0, seed=10),
        "silence": array("f", [0.0]) * (NATIVE_SAMPLE_RATE_HZ * 2),
        "chuck": _synth_lesson_bar(
            chuck_drill,
            accent_gains=_CHUCK_ACCENT_GAINS,
            pluck_dur_s=0.30,
            chuck_peak_dbfs=-2.0,
            seed=11,
        ),
    }
    for s_idx, freq_hz in enumerate(_STRING_CHECK_FREQS_HZ):
        mode = _STRING_CHECK_MODES[s_idx % len(_STRING_CHECK_MODES)]
        # Stagger rattle freqs to match _synth_lesson_bar and avoid the documented Stage 2
        # B3 harmonic-notch collision at 2730/4190 Hz (core/src/dsp_string_check.cpp:140).
        fixtures[f"str_{s_idx}"] = _synth_pluck(
            freq_hz,
            0.35,
            decay=22.0 if mode == "dead" else (4.0 if mode == "buzz" else 3.0),
            buzz=(mode == "buzz"),
            rattle_a_hz=2730.0 + s_idx * 173.0,
            rattle_b_hz=4190.0 + s_idx * 191.0,
            seed=100 + s_idx,
        )
    return fixtures


def run_phase_a_ring_buffer_soak(
    *,
    duration_minutes: float,
    block_samples: int,
    block_pcm: array,
) -> PhaseAResult:
    """Push/pop simulated duration sequentially through dual RB_MIC + RB_REF and verify wipe.

    Runs single-threaded push-then-pop with two alternating blocks to catch stale-read replay;
    concurrent producer/consumer SPSC stress is covered separately by CI `ci-tsan` / U1 tests.
    """
    dur_min = _validate_duration_minutes(duration_minutes)
    blk = _validate_int_range(block_samples, "block_samples", 1, DEFAULT_RING_CAPACITY)
    if len(block_pcm) != blk:
        raise ValueError(f"len(block_pcm) ({len(block_pcm)}) must equal block_samples ({blk})")
    block_alt = array("f", (-sample for sample in block_pcm))
    num_blocks = max(1, int(round(dur_min * 60.0 * NATIVE_SAMPLE_RATE_HZ / blk)))
    errors: list[str] = []
    blocks_done = 0
    mic_samples_total = 0
    ref_samples_total = 0
    dropped_mic = 0
    dropped_ref = 0
    mic_size_end = 0
    ref_size_end = 0
    is_wiped = False

    with AudioCaptureSession(
        ring_capacity=DEFAULT_RING_CAPACITY,
        loopback_source=LoopbackSource.CHIRP_SAFE_DB,
    ) as session:
        ts = 0
        for idx in range(num_blocks):
            expected_block = block_pcm if idx % 2 == 0 else block_alt
            session.push_mic(expected_block, ts)
            session.push_ref(expected_block, ts)
            mic_out, mic_ts = session.pop_mic(blk)
            ref_out, ref_ts = session.pop_ref(blk)
            blocks_done += 1
            mic_samples_total += len(mic_out)
            ref_samples_total += len(ref_out)
            if mic_ts != ts or ref_ts != ts:
                errors.append(
                    f"timestamp mismatch at block {idx}: mic={mic_ts} ref={ref_ts} exp={ts}"
                )
                break
            if len(mic_out) != blk or len(ref_out) != blk:
                errors.append(f"short pop at block {idx}: mic={len(mic_out)} ref={len(ref_out)}")
                break
            if mic_out != expected_block or ref_out != expected_block:
                errors.append(f"sample mismatch at block {idx}")
                break
            ts += blk

        dropped_mic = session.dropped_mic
        dropped_ref = session.dropped_ref
        mic_size_end = session.mic_size
        ref_size_end = session.ref_size
        if dropped_mic != 0 or dropped_ref != 0:
            errors.append(f"non-zero drops: mic={dropped_mic} ref={dropped_ref}")
        if mic_size_end != 0 or ref_size_end != 0:
            errors.append(f"buffers not drained: mic={mic_size_end} ref={ref_size_end}")
        # Verify C++ zero-wipe BEFORE context exit; post-close is_wiped short-circuits to True.
        session.stop()
        if session.is_active:
            errors.append("session remained active after stop()")
        is_wiped = session.is_wiped
        if not is_wiped:
            errors.append("live session.is_wiped returned False after stop()")

    samples_per_stream = min(mic_samples_total, ref_samples_total)
    return PhaseAResult(
        passed=not errors,
        blocks_processed=blocks_done,
        samples_per_stream=samples_per_stream,
        simulated_seconds=samples_per_stream / NATIVE_SAMPLE_RATE_HZ,
        dropped_mic=dropped_mic,
        dropped_ref=dropped_ref,
        mic_size_end=mic_size_end,
        ref_size_end=ref_size_end,
        is_wiped=is_wiped,
        errors=tuple(errors),
    )


def _collect_snapshot_jargon_leaks(snap: Mapping[str, object]) -> list[str]:
    coach_card = _require_mapping(snap["coach_card"], "coach_card")
    tuner = _require_mapping(snap["tuner"], "tuner")
    chord_diagram = _require_mapping(snap["chord_diagram"], "chord_diagram")
    fields: list[tuple[str, str]] = [
        ("coach_card.text", str(coach_card["text"])),
        ("drill_title", str(snap["drill_title"])),
        ("tuner.label", str(tuner["label"])),
        ("chord_diagram.display_label", str(chord_diagram["display_label"])),
    ]
    hit_strip = _require_sequence(snap["hit_strip"], "hit_strip")
    for idx, raw_item in enumerate(hit_strip):
        item = _require_mapping(raw_item, f"hit_strip[{idx}]")
        fields.append((f"hit_strip[{idx}].label", str(item["label"])))
    findings: list[str] = []
    for field, text in fields:
        issues = audit_learner_text(text)
        if issues:
            findings.append(f"{field}={text!r} ({', '.join(issues)})")
    return findings


def _verify_bar_verdict(
    kind: str,
    snap: Mapping[str, object],
    abstain_enum: str | None,
) -> list[str]:
    exp = _SCENARIO_EXPECTATIONS[kind]
    hit_strip = _require_sequence(snap["hit_strip"], "hit_strip")
    coach_card = _require_mapping(snap["coach_card"], "coach_card")
    beat_pulse = _require_mapping(snap["beat_pulse"], "beat_pulse")
    parsed_strip = [_require_mapping(item, f"hit_strip[{i}]") for i, item in enumerate(hit_strip)]
    states = tuple(str(item["state"]) for item in parsed_strip)
    situation = str(coach_card["situation"])
    speed_value = beat_pulse["speed_value"]
    issues: list[str] = []
    if speed_value != exp.expected_bpm:
        issues.append(f"speed={speed_value} != {exp.expected_bpm}")
    if exp.exact_states is not None and states != exp.exact_states:
        issues.append(f"states={list(states)} != {list(exp.exact_states)}")
    if exp.required_state is not None and exp.required_state not in states:
        issues.append(f"{exp.required_state!r} missing from states={list(states)}")
    if situation != exp.situation:
        issues.append(f"situation={situation!r} != {exp.situation!r}")
    if exp.abstain_enum is not None and abstain_enum != exp.abstain_enum:
        issues.append(f"abstain_enum={abstain_enum!r} != {exp.abstain_enum!r}")
    for slot_idx in exp.mute_slots:
        label = parsed_strip[slot_idx]["label"] if slot_idx < len(parsed_strip) else None
        if label != "Nice mute":
            issues.append(f"hit_strip[{slot_idx}].label={label!r} != 'Nice mute'")
    return issues


def _record_and_read_abstain_enum(session: PracticeSession, cycle_fb_dir: Path) -> str | None:
    session.record_played_it_right()
    files = sorted(cycle_fb_dir.glob("feedback_*.json"))
    if len(files) != 1:
        return None
    records = json.loads(files[0].read_text(encoding="utf-8"))
    if len(records) != 1 or not isinstance(records[0], dict):
        return None
    if set(records[0].keys()) != FEEDBACK_KEYS:
        return None
    return str(records[0]["abstain_enum"])


def run_phase_b_session_soak(
    *,
    session_cycles: int,
    max_heap_growth_mb: float,
    fixtures: Mapping[str, array],
    feedback_dir: Path,
) -> PhaseBResult:
    """Run U1-U8 PracticeSession cycles checking invariants and CPython heap growth only.

    Uses a fresh PracticeSession per cycle to stress init/close/module-global lifecycle without
    auto-simplify locking em_g at 30.0 BPM or polluting rolling windows (a single long-lived
    multi-bar rolling-window soak is out of scope for this cycle runner). Abstention cycles also
    verify the public Appendix G JSON feedback path and remove their temporary cycle directory.

    Note: `tracemalloc` measures CPython allocations only; native C++ heap leaks are
    covered separately by CI `ci-asan-ubsan`.
    """
    cycles = _validate_int_range(session_cycles, "session_cycles", 1, _MAX_SESSION_CYCLES)
    heap_limit = _validate_positive_finite(max_heap_growth_mb, "max_heap_growth_mb")
    warmup = min(DEFAULT_WARMUP_CYCLES, max(0, cycles - 1))
    errors: list[str] = []
    jargon_leaks = 0
    ai_badge_violations = 0
    tuner_failures = 0
    verdict_failures = 0
    teardown_failures = 0
    baseline_bytes = 0
    end_bytes = 0

    tracemalloc.start()
    try:
        for cycle in range(cycles):
            if cycle == warmup:
                gc.collect()
                baseline_bytes = tracemalloc.get_traced_memory()[0]

            kind = SCENARIO_KINDS[cycle % len(SCENARIO_KINDS)]
            ex_id = _CHUCK_EXERCISE_ID if kind == "chuck" else _EM_G_EXERCISE_ID
            exp = _SCENARIO_EXPECTATIONS[kind]
            cycle_fb_dir = feedback_dir / f"{ex_id}_{cycle}"
            try:
                with contextlib.closing(
                    PracticeSession(feedback_dir=cycle_fb_dir, exercise_id=ex_id)
                ) as session:
                    session.start_mic(permission_granted=True)
                    if not session.is_listening:
                        teardown_failures += 1
                        errors.append(f"cycle {cycle}: is_listening False after start_mic")
                        continue
                    tune_snap = session.evaluate_tuner_audio(fixtures["tune_e2"])
                    if not tune_snap["tuner"]["in_tune"]:
                        tuner_failures += 1
                        errors.append(f"cycle {cycle}: tuner failed on clean E2")
                    bar_snap = session.score_bar_audio(fixtures[kind])
                    if bar_snap["coach_card"]["ai_badge_required"] is not False:
                        ai_badge_violations += 1
                        errors.append(f"cycle {cycle}: ai_badge_required was not False")
                    abstain_enum = (
                        _record_and_read_abstain_enum(session, cycle_fb_dir)
                        if exp.abstain_enum is not None
                        else None
                    )
                    verdict_issues = _verify_bar_verdict(kind, bar_snap, abstain_enum)
                    if verdict_issues:
                        verdict_failures += len(verdict_issues)
                        errors.append(
                            f"cycle {cycle}: {kind} verdict mismatch: {', '.join(verdict_issues)}"
                        )
                    findings = _collect_snapshot_jargon_leaks(bar_snap)
                    if findings:
                        jargon_leaks += len(findings)
                        errors.append(
                            f"cycle {cycle}: {len(findings)} jargon leak(s) on {kind}: "
                            f"{'; '.join(findings)}"
                        )

                    str_idx = cycle % len(_STRING_CHECK_FREQS_HZ)
                    str_mode = _STRING_CHECK_MODES[str_idx % len(_STRING_CHECK_MODES)]
                    sc_snap = session.check_string_audio(
                        fixtures[f"str_{str_idx}"], string_index=str_idx
                    )
                    str_entry = sc_snap["string_check"]["strings"][str_idx]
                    if str_entry["state"] != str_mode:
                        verdict_failures += 1
                        errors.append(
                            f"cycle {cycle}: string_check[{str_idx}] expected {str_mode!r}, "
                            f"got {str_entry['state']!r}"
                        )
                    for field_name, text in (
                        ("string_check.prompt_label", sc_snap["string_check"]["prompt_label"]),
                        (f"string_check.strings[{str_idx}].label", str_entry["label"]),
                    ):
                        sc_issues = audit_learner_text(text)
                        if sc_issues:
                            jargon_leaks += 1
                            errors.append(
                                f"cycle {cycle}: jargon leak in {field_name}={text!r} "
                                f"({', '.join(sc_issues)})"
                            )

                    if cycle % 2 == 0:
                        session.page_hide()
                    else:
                        session.revoke_mic()
                    if session.is_listening:
                        teardown_failures += 1
                        errors.append(f"cycle {cycle}: is_listening True after teardown")
            finally:
                if cycle_fb_dir.exists():
                    shutil.rmtree(cycle_fb_dir, ignore_errors=True)

        gc.collect()
        end_bytes = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    heap_growth_mb = (end_bytes - baseline_bytes) / (1024 * 1024)
    if heap_growth_mb > heap_limit:
        errors.append(f"CPython heap growth {heap_growth_mb:.2f} MB exceeded {heap_limit:.2f} MB")

    return PhaseBResult(
        passed=not errors,
        cycles_completed=cycles,
        warmup_cycles=warmup,
        heap_baseline_bytes=baseline_bytes,
        heap_end_bytes=end_bytes,
        heap_growth_mb=round(heap_growth_mb, 4),
        max_heap_growth_mb=heap_limit,
        jargon_leaks=jargon_leaks,
        ai_badge_violations=ai_badge_violations,
        tuner_failures=tuner_failures,
        verdict_failures=verdict_failures,
        teardown_failures=teardown_failures,
        errors=tuple(errors),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Stage 1 soak runner."""
    parser = argparse.ArgumentParser(description="Run Dhadak Stage 1 soak and privacy checks.")
    parser.add_argument("--duration-minutes", type=float, default=DEFAULT_DURATION_MINUTES)
    parser.add_argument("--block-samples", type=int, default=DEFAULT_BLOCK_SAMPLES)
    parser.add_argument("--session-cycles", type=int, default=DEFAULT_SESSION_CYCLES)
    parser.add_argument("--max-heap-growth-mb", type=float, default=DEFAULT_MAX_HEAP_GROWTH_MB)
    parser.add_argument("--json-report", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Phase A + Phase B soak checks and fail closed on any leak or invariant breach."""
    args = parse_args(argv)
    dur_min = _validate_duration_minutes(args.duration_minutes)
    blk = _validate_int_range(args.block_samples, "block_samples", 1, DEFAULT_RING_CAPACITY)
    cycles = _validate_int_range(args.session_cycles, "session_cycles", 1, _MAX_SESSION_CYCLES)
    heap_limit = _validate_positive_finite(args.max_heap_growth_mb, "max_heap_growth_mb")
    repo_root = args.repo_root.resolve()

    before_repo_leaks = scan_raw_media_leaks(repo_root)
    fixtures = _build_soak_fixtures(blk)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        phase_a = run_phase_a_ring_buffer_soak(
            duration_minutes=dur_min,
            block_samples=blk,
            block_pcm=fixtures["block"],
        )
        phase_b = run_phase_b_session_soak(
            session_cycles=cycles,
            max_heap_growth_mb=heap_limit,
            fixtures=fixtures,
            feedback_dir=tmp_path / "feedback",
        )
        temp_leaks = tuple(scan_raw_media_leaks(tmp_path))

    after_repo_leaks = scan_raw_media_leaks(repo_root)
    repo_leaks = tuple(sorted(set(before_repo_leaks) | set(after_repo_leaks)))
    passed = phase_a.passed and phase_b.passed and not repo_leaks and not temp_leaks
    report = SoakReport(
        passed=passed,
        phase_a=phase_a,
        phase_b=phase_b,
        raw_media_leaks_repo=repo_leaks,
        raw_media_leaks_temp=temp_leaks,
    )
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")

    if not passed:
        for err in (*phase_a.errors, *phase_b.errors):
            print(f"[dhadak-soak] error: {err}", file=sys.stderr)
        for label, leaks in (("repo", repo_leaks), ("temp", temp_leaks)):
            if leaks:
                print(f"[dhadak-soak] {label} raw-media leaks: {', '.join(leaks)}", file=sys.stderr)
    status = "PASS" if passed else "FAIL"
    print(
        f"[dhadak-soak] status={status} blocks={phase_a.blocks_processed} "
        f"samples={phase_a.samples_per_stream} cycles={phase_b.cycles_completed} "
        f"heap_growth_mb={phase_b.heap_growth_mb:.2f} "
        f"repo_leaks={len(repo_leaks)} temp_leaks={len(temp_leaks)}"
    )
    return 0 if passed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
