"""Unit tests covering validation, invariants, and fail-closed paths of run_stage1_soak.py."""

from __future__ import annotations

import contextlib
import json
import math
from array import array
from pathlib import Path
from typing import Any

import pytest

from dhadak.audio_capture import DEFAULT_RING_CAPACITY, AudioCaptureSession
from dhadak.practice_session import PracticeSession
from scripts import run_stage1_soak as soak


@pytest.mark.unit
def test_soak_main_smoke_and_json_report(tmp_path: Path) -> None:
    report_path = tmp_path / "reports" / "soak.json"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    rc = soak.main(
        [
            "--duration-minutes",
            "0.005",
            "--block-samples",
            "480",
            "--session-cycles",
            "10",
            "--max-heap-growth-mb",
            "32",
            "--json-report",
            str(report_path),
            "--repo-root",
            str(repo_dir),
        ]
    )
    assert rc == 0
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["phase_a"]["blocks_processed"] == 30
    assert data["phase_a"]["samples_per_stream"] == 14_400
    assert data["phase_a"]["dropped_mic"] == 0
    assert data["phase_a"]["dropped_ref"] == 0
    assert data["phase_a"]["is_wiped"] is True
    assert data["phase_b"]["cycles_completed"] == 10
    assert data["phase_b"]["warmup_cycles"] == soak.DEFAULT_WARMUP_CYCLES
    assert data["phase_b"]["jargon_leaks"] == 0
    assert data["phase_b"]["ai_badge_violations"] == 0
    assert data["phase_b"]["tuner_failures"] == 0
    assert data["phase_b"]["verdict_failures"] == 0
    assert data["phase_b"]["teardown_failures"] == 0
    assert data["phase_b"]["heap_growth_mb"] <= data["phase_b"]["max_heap_growth_mb"]
    assert data["raw_media_leaks_repo"] == []
    assert data["raw_media_leaks_temp"] == []


@pytest.mark.unit
def test_soak_short_warmup_boundary(tmp_path: Path) -> None:
    fixtures = soak._build_soak_fixtures(256)
    res = soak.run_phase_b_session_soak(
        session_cycles=2,
        max_heap_growth_mb=32.0,
        fixtures=fixtures,
        feedback_dir=tmp_path / "fb",
    )
    assert res.passed is True
    assert res.cycles_completed == 2
    assert res.warmup_cycles == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_value,exc_type",
    [
        (True, TypeError),
        ("1", TypeError),
        (0.0, ValueError),
        (-1.0, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
    ],
)
def test_validate_positive_finite_rejects_bad_values(
    bad_value: object, exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        soak._validate_positive_finite(bad_value, "metric")


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_value,exc_type",
    [
        (False, TypeError),
        (1.5, TypeError),
        (0, ValueError),
        (DEFAULT_RING_CAPACITY + 1, ValueError),
    ],
)
def test_validate_int_range_rejects_bad_values(
    bad_value: object, exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        soak._validate_int_range(bad_value, "block_samples", 1, DEFAULT_RING_CAPACITY)


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv",
    [
        ["--duration-minutes", "0"],
        ["--duration-minutes", "nan"],
        ["--duration-minutes", "inf"],
        ["--duration-minutes", "1441"],
        ["--duration-minutes", "1e308"],
        ["--block-samples", "0"],
        ["--block-samples", str(DEFAULT_RING_CAPACITY + 1)],
        ["--session-cycles", "0"],
        ["--max-heap-growth-mb", "-1"],
    ],
)
def test_soak_main_rejects_invalid_cli_args(argv: list[str]) -> None:
    with pytest.raises(ValueError):
        soak.main(argv)


@pytest.mark.unit
def test_soak_main_fails_closed_on_repo_raw_media_leak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "leak.wav").write_bytes(b"fake")
    report_path = tmp_path / "report.json"
    rc = soak.main(
        [
            "--duration-minutes",
            "0.001",
            "--block-samples",
            "480",
            "--session-cycles",
            "2",
            "--json-report",
            str(report_path),
            "--repo-root",
            str(repo_dir),
        ]
    )
    assert rc == 1
    assert "leak.wav" in capsys.readouterr().err
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["raw_media_leaks_repo"] == ["leak.wav"]


@pytest.mark.unit
def test_soak_main_logs_phase_errors_without_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    monkeypatch.setattr(AudioCaptureSession, "dropped_mic", property(lambda self: 1))
    rc = soak.main(
        [
            "--duration-minutes",
            "0.001",
            "--block-samples",
            "480",
            "--session-cycles",
            "1",
            "--repo-root",
            str(repo_dir),
        ]
    )
    assert rc == 1
    assert "non-zero drops: mic=1 ref=0" in capsys.readouterr().err


@pytest.mark.unit
def test_phase_a_fails_closed_on_integrity_drop_and_wipe_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blk = 64
    block_pcm = array("f", [0.25] * blk)

    # 1. Timestamp mismatch.
    orig_pop_mic = AudioCaptureSession.pop_mic
    monkeypatch.setattr(AudioCaptureSession, "pop_mic", lambda self, n: (array("f", block_pcm), 9))
    r_ts = soak.run_phase_a_ring_buffer_soak(
        duration_minutes=0.0001, block_samples=blk, block_pcm=block_pcm
    )
    assert not r_ts.passed
    assert any("timestamp mismatch" in e for e in r_ts.errors)

    # 2. Short pop.
    monkeypatch.setattr(
        AudioCaptureSession, "pop_mic", lambda self, n: (array("f", [0.25] * (blk - 1)), 0)
    )
    r_short = soak.run_phase_a_ring_buffer_soak(
        duration_minutes=0.0001, block_samples=blk, block_pcm=block_pcm
    )
    assert not r_short.passed
    assert any("short pop" in e for e in r_short.errors)

    # 3. Endpoint mismatch caught by full-block equality check.
    bad_end = array("f", [0.25] * blk)
    bad_end[-1] = -0.5
    monkeypatch.setattr(AudioCaptureSession, "pop_mic", lambda self, n: (bad_end, 0))
    r_end = soak.run_phase_a_ring_buffer_soak(
        duration_minutes=0.0001, block_samples=blk, block_pcm=block_pcm
    )
    assert not r_end.passed
    assert any("sample mismatch" in e for e in r_end.errors)

    # 4. Mid-block sample mismatch.
    bad_mid = array("f", [0.25] * blk)
    bad_mid[blk // 2] = -0.5
    monkeypatch.setattr(AudioCaptureSession, "pop_mic", lambda self, n: (bad_mid, 0))
    r_mid = soak.run_phase_a_ring_buffer_soak(
        duration_minutes=0.0001, block_samples=blk, block_pcm=block_pcm
    )
    assert not r_mid.passed
    assert any("sample mismatch" in e for e in r_mid.errors)

    # 5. Non-zero drop, non-drained buffer, still active, and is_wiped False.
    monkeypatch.setattr(AudioCaptureSession, "pop_mic", orig_pop_mic)
    monkeypatch.setattr(AudioCaptureSession, "dropped_mic", property(lambda self: 1))
    monkeypatch.setattr(AudioCaptureSession, "mic_size", property(lambda self: 4))
    monkeypatch.setattr(AudioCaptureSession, "is_active", property(lambda self: True))
    monkeypatch.setattr(AudioCaptureSession, "is_wiped", property(lambda self: False))
    r_wipe = soak.run_phase_a_ring_buffer_soak(
        duration_minutes=0.0001, block_samples=blk, block_pcm=block_pcm
    )
    assert not r_wipe.passed
    assert r_wipe.is_wiped is False
    assert any("non-zero drops" in e for e in r_wipe.errors)
    assert any("buffers not drained" in e for e in r_wipe.errors)
    assert any("remained active" in e for e in r_wipe.errors)
    assert any("is_wiped returned False" in e for e in r_wipe.errors)


@pytest.mark.unit
def test_phase_b_fails_closed_on_heap_jargon_badge_tuner_and_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixtures = soak._build_soak_fixtures(256)

    # Heap growth exceeding threshold.
    calls = iter(((1024, 1024), (1024 + 2 * 1024 * 1024, 2 * 1024 * 1024)))
    monkeypatch.setattr(soak.tracemalloc, "get_traced_memory", lambda: next(calls))
    r_heap = soak.run_phase_b_session_soak(
        session_cycles=2,
        max_heap_growth_mb=0.5,
        fixtures=fixtures,
        feedback_dir=tmp_path / "heap_fb",
    )
    assert not r_heap.passed
    assert any("heap growth" in e for e in r_heap.errors)

    # Boundary faults on snapshot/teardown checks.
    monkeypatch.undo()
    orig_score = PracticeSession.score_bar_audio
    orig_tune = PracticeSession.evaluate_tuner_audio
    orig_check = PracticeSession.check_string_audio

    def _bad_score(self: PracticeSession, *args: Any, **kwargs: Any) -> dict[str, Any]:
        snap = orig_score(self, *args, **kwargs)
        snap["coach_card"]["ai_badge_required"] = True
        snap["coach_card"]["text"] = "Great 120 bpm tempo!"
        snap["coach_card"]["situation"] = "dragging"
        snap["beat_pulse"]["speed_value"] = 30
        snap["hit_strip"][0]["state"] = "late"
        return snap

    def _bad_tune(self: PracticeSession, *args: Any, **kwargs: Any) -> dict[str, Any]:
        snap = orig_tune(self, *args, **kwargs)
        snap["tuner"]["in_tune"] = False
        return snap

    def _bad_check(self: PracticeSession, *args: Any, **kwargs: Any) -> dict[str, Any]:
        snap = orig_check(self, *args, **kwargs)
        snap["string_check"]["prompt_label"] = "Check bpm cents!"
        snap["string_check"]["strings"][0]["state"] = "buzz"
        snap["string_check"]["strings"][0]["label"] = "Fix bpm"
        return snap

    monkeypatch.setattr(PracticeSession, "score_bar_audio", _bad_score)
    monkeypatch.setattr(PracticeSession, "evaluate_tuner_audio", _bad_tune)
    monkeypatch.setattr(PracticeSession, "check_string_audio", _bad_check)
    monkeypatch.setattr(PracticeSession, "page_hide", lambda self: {})
    r_faults = soak.run_phase_b_session_soak(
        session_cycles=1,
        max_heap_growth_mb=32.0,
        fixtures=fixtures,
        feedback_dir=tmp_path / "fault_fb",
    )
    assert not r_faults.passed
    assert r_faults.ai_badge_violations == 1
    assert r_faults.jargon_leaks == 3
    assert any("coach_card.text=" in e for e in r_faults.errors)
    assert any("string_check.prompt_label=" in e for e in r_faults.errors)
    assert any("string_check.strings[0].label=" in e for e in r_faults.errors)
    assert r_faults.tuner_failures == 1
    assert r_faults.verdict_failures == 4
    assert r_faults.teardown_failures == 1


@pytest.mark.unit
def test_phase_b_verify_bar_verdict_and_grid_time_edge_branches() -> None:
    # Exercise 16th-note swing grid branches matching core/src/strum_align.cpp.
    assert soak._grid_time_s("1.0", 60.0, 0.52) == pytest.approx(0.0)
    assert soak._grid_time_s("1.25", 60.0, 0.52) == pytest.approx(0.26)
    assert soak._grid_time_s("1.5", 60.0, 0.52) == pytest.approx(0.52)
    assert soak._grid_time_s("1.75", 60.0, 0.52) == pytest.approx(0.76)

    buzz_issues = soak._verify_bar_verdict(
        "buzz",
        {
            "hit_strip": [{"state": "correct"}] * 4,
            "coach_card": {"situation": "buzz"},
            "beat_pulse": {"speed_value": 60},
        },
        None,
    )
    assert buzz_issues == [
        "'buzz' missing from states=['correct', 'correct', 'correct', 'correct']"
    ]

    noisy_issues = soak._verify_bar_verdict(
        "noisy",
        {
            "hit_strip": [{"state": "abstain"}] * 4,
            "coach_card": {"situation": "abstain"},
            "beat_pulse": {"speed_value": 60},
        },
        "CLIPPING",
    )
    assert noisy_issues == ["abstain_enum='CLIPPING' != 'LOW_SNR'"]

    chuck_issues = soak._verify_bar_verdict(
        "chuck",
        {
            "hit_strip": [{"state": "correct", "label": "On beat"}] * 4,
            "coach_card": {"situation": "clean_progress"},
            "beat_pulse": {"speed_value": 86},
        },
        None,
    )
    assert any("hit_strip[2].label='On beat'" in e for e in chuck_issues)
    assert any("hit_strip[6].label=None" in e for e in chuck_issues)


@pytest.mark.unit
def test_soak_additional_guards_and_unstarted_mic_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="len\\(block_pcm\\)"):
        soak.run_phase_a_ring_buffer_soak(
            duration_minutes=0.0001,
            block_samples=64,
            block_pcm=array("f", [0.1] * 32),
        )
    with pytest.raises(TypeError, match="must be a mapping"):
        soak._collect_snapshot_jargon_leaks({"coach_card": "not-a-dict"})
    with pytest.raises(TypeError, match="must be a sequence"):
        soak._verify_bar_verdict(
            "clean",
            {"hit_strip": "not-a-list", "coach_card": {}, "beat_pulse": {}},
            None,
        )

    assert len(soak._add_pink_noise(array("f"), 3.0)) == 0

    # Stale-read replay of block 0 on block 1 must be caught by alternating blocks.
    blk = 64
    block_pcm = array("f", [0.25] * blk)
    seen = {"mic": 0, "ref": 0}

    def _stale_pop_mic(self: AudioCaptureSession, n: int) -> tuple[array, int]:
        ts = seen["mic"]
        seen["mic"] += n
        return (array("f", block_pcm), ts)

    def _stale_pop_ref(self: AudioCaptureSession, n: int) -> tuple[array, int]:
        ts = seen["ref"]
        seen["ref"] += n
        return (array("f", block_pcm), ts)

    monkeypatch.setattr(AudioCaptureSession, "pop_mic", _stale_pop_mic)
    monkeypatch.setattr(AudioCaptureSession, "pop_ref", _stale_pop_ref)
    # 0.00004 min * 60 * 48000 / 64 = 1.8 -> 2 blocks.
    r_stale = soak.run_phase_a_ring_buffer_soak(
        duration_minutes=0.00004,
        block_samples=blk,
        block_pcm=block_pcm,
    )
    assert not r_stale.passed
    assert any("sample mismatch at block 1" in e for e in r_stale.errors)
    monkeypatch.undo()

    # Verify _record_and_read_abstain_enum fails closed on malformed feedback JSON.
    bad_fb = tmp_path / "bad_fb"
    fixtures = soak._build_soak_fixtures(256)
    monkeypatch.setattr(PracticeSession, "record_played_it_right", lambda self: {})
    with contextlib.closing(PracticeSession(feedback_dir=bad_fb)) as bad_sess:
        assert soak._record_and_read_abstain_enum(bad_sess, bad_fb) is None
        bad_fb.mkdir(parents=True, exist_ok=True)
        (bad_fb / "feedback_test.json").write_text(json.dumps([{"wrong": 1}]), encoding="utf-8")
        assert soak._record_and_read_abstain_enum(bad_sess, bad_fb) is None
        (bad_fb / "feedback_test.json").write_text(json.dumps(["bad"]), encoding="utf-8")
        assert soak._record_and_read_abstain_enum(bad_sess, bad_fb) is None

    monkeypatch.setattr(PracticeSession, "is_listening", property(lambda self: False))
    r_unstarted = soak.run_phase_b_session_soak(
        session_cycles=1,
        max_heap_growth_mb=32.0,
        fixtures=fixtures,
        feedback_dir=tmp_path / "unstarted_fb",
    )
    assert not r_unstarted.passed
    assert r_unstarted.teardown_failures == 1
    assert any("is_listening False after start_mic" in e for e in r_unstarted.errors)
