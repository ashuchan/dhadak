"""Unit and real loopback integration tests for scripts/run_live_guitar_smoke.py."""

from __future__ import annotations

import base64
import json
import math
import threading
import urllib.request
from array import array
from pathlib import Path
from typing import Any

import pytest

import scripts.run_live_guitar_smoke as smoke
from dhadak.eli5_templates import CoachingSituation
from dhadak.practice_session import PracticeSession
from tests.fixtures.audio_synth import generate_chord_strum, generate_string_pluck
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

pytestmark = pytest.mark.unit


def _make_bar_ev(
    *,
    exercise_id: str = "guitar_open_em_g_intro",
    bar_index: int = 0,
    bar_abstain: str = "NONE",
    window_abstain: str = "NONE",
    snr_db: float = 18.0,
    rt60_ms: float = 220.0,
    frame_conf: float = 0.9,
    drift_label: str = "ON_TIME",
    drift_mean_ms: float = 2.0,
    switch_ms: float | None = 80.0,
    primary_fault: str = "NONE",
    slots: list[dict[str, Any]] | None = None,
    coach_source: str = "template",
    used_fallback: bool = False,
    fallback_reason: str | None = None,
    rejected_layers: list[str] | None = None,
    rejected_reasons: list[str] | None = None,
) -> dict[str, Any]:
    default_slots = [
        {
            "slot": 0,
            "expected": "DOWN",
            "detected": "DOWN",
            "onset_err_ms": 10.0,
            "rms_rel_db": 0.0,
            "dir_conf": 0.9,
            "accent_ok": True,
            "articulation": "CLEAN",
            "strings_missing": [],
            "extra_open_strings": [],
            "slot_abstain_reason": "NONE",
        }
    ]
    return {
        "event": "bar_scored",
        "exercise_id": exercise_id,
        "bar_index": bar_index,
        "bar_abstain_reason": bar_abstain,
        "window_abstain_reason": window_abstain,
        "snr_db": snr_db,
        "rt60_proxy_ms": rt60_ms,
        "frame_confidence": frame_conf,
        "timing_drift_label": drift_label,
        "timing_drift_mean_ms": drift_mean_ms,
        "chord_switch_delay_ms": switch_ms,
        "primary_fault": primary_fault,
        "coach_situation": "RUSHING",
        "coach_source": coach_source,
        "used_fallback": used_fallback,
        "fallback_reason": fallback_reason,
        "rejected_verifier_layers": rejected_layers or [],
        "rejected_verifier_reasons": rejected_reasons or [],
        "coach_text": "Keep a steady beat.",
        "stroke_events": default_slots if slots is None else slots,
    }


def test_config_validation_and_cli_helpers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert smoke.main(["--print-sample-config"]) == 0
    sample = json.loads(capsys.readouterr().out)
    assert set(sample.keys()) == smoke._CONFIG_KEYS

    cfg_path = tmp_path / "cfg.json"
    assert smoke.main(["--init-config", str(cfg_path)]) == 0
    assert cfg_path.is_file()
    with pytest.raises(FileExistsError):
        smoke.main(["--init-config", str(cfg_path)])
    assert smoke.main(["--init-config", str(cfg_path), "--force"]) == 0

    full_cfg = {
        **sample,
        "exercise_id": "guitar_open_em_g_intro",
        "aggregator": {"detuned_cents_threshold": 15.0},
        "policy": {"bpm_simplify_factor": 0.80},
        "template_overrides": {"rushing": "Ease back a tiny bit like a gentle swing."},
    }
    cfg_path.write_text(json.dumps(full_cfg), encoding="utf-8")
    loaded = smoke.load_smoke_config(cfg_path)
    assert loaded.exercise_id == "guitar_open_em_g_intro"
    assert loaded.aggregator.detuned_cents_threshold == 15.0
    assert loaded.policy.bpm_simplify_factor == 0.80
    assert loaded.template_overrides == {
        CoachingSituation.RUSHING: "Ease back a tiny bit like a gentle swing."
    }

    bad_cases = [
        ("[]", "JSON object"),
        ('{"unknown": 1}', "unknown smoke config keys"),
        ('{"aggregator": 1}', "aggregator must be a JSON object"),
        ('{"aggregator": {"bogus": 1}}', "unknown aggregator keys"),
        ('{"exercise_id": ""}', "non-empty string"),
        ('{"exercise_id": "no_such_drill"}', "unknown exercise_id"),
        ('{"template_overrides": 1}', "template_overrides must be a JSON object"),
        ('{"template_overrides": {"bogus": "hi"}}', "unknown CoachingSituation"),
        ('{"template_overrides": {"pain_break": "hi"}}', "safety situation"),
        ('{"template_overrides": {"retune": "hi"}}', "safety situation"),
        ('{"template_overrides": {"abstain": "hi"}}', "safety situation"),
        ('{"template_overrides": {"rushing": "   "}}', "non-empty string"),
        ('{"capo_fret": 0, "capo_fret": 1}', "duplicate JSON key"),
        ('{"aggregator": {"detuned_cents_threshold": NaN}}', "non-finite"),
    ]
    for raw, match in bad_cases:
        cfg_path.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            smoke.load_smoke_config(cfg_path)


def test_override_coach_provider_accept_and_reject(tmp_path: Path) -> None:
    # Accepted override emits source='llm', used_fallback=False, ai_badge_required=True.
    ok_provider = smoke.OverrideCoachProvider(
        {CoachingSituation.HOLD: "Keep your hand soft and play when you feel ready."}
    )
    session = PracticeSession(feedback_dir=tmp_path / "ok_fb", coach_provider=ok_provider)
    try:
        snap = session.snapshot()
        assert snap["coach_card"]["ai_badge_required"] is True
        assert "hand soft" in snap["coach_card"]["text"]
    finally:
        session.close()

    # Unmapped situation returns None cleanly.
    assert (
        ok_provider.propose_candidate(
            type("D", (), {"exercise_id": "guitar_open_em_g_intro"})(),
            CoachingSituation.RUSHING,
            age_band="child_6_8",
            bar_index=0,
            drill_seed=0,
        )
        is None
    )

    # Jargon/forbidden override fails closed to deterministic built-in template floor.
    bad_provider = smoke.OverrideCoachProvider(
        {CoachingSituation.HOLD: "Your syncopated arpeggio timbre is terrible and wrong."}
    )
    events: list[dict[str, Any]] = []
    session2 = PracticeSession(
        feedback_dir=tmp_path / "bad_fb",
        coach_provider=bad_provider,
        telemetry_observer=events.append,
    )
    try:
        snap2 = session2.snapshot()
        assert snap2["coach_card"]["ai_badge_required"] is False
    finally:
        session2.close()


def test_telemetry_recorder_validation_cap_and_defensive_copy() -> None:
    rec = smoke.SmokeTelemetryRecorder(max_events=2)
    with pytest.raises(TypeError, match="must be a dict"):
        rec.record("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="forbidden raw-audio"):
        rec.record({"nested": [{"pcm_f32_b64": "AAAA"}]})
    with pytest.raises(ValueError, match="binary/buffer"):
        rec.record({"blob": b"123"})
    with pytest.raises(ValueError, match="binary/buffer"):
        rec.record({"arr": array("f", [0.1])})
    with pytest.raises(ValueError, match="non-finite"):
        rec.record({"val": math.nan})
    with pytest.raises(TypeError, match="unsupported telemetry value type"):
        rec.record({"obj": object()})
    with pytest.raises(TypeError, match="dict key must be str"):
        rec.record({1: "x"})  # type: ignore[dict-item]

    deep: Any = "leaf"
    for _ in range(35):
        deep = [deep]
    with pytest.raises(ValueError, match="nesting depth"):
        rec.record({"deep": deep})

    mutable = {"event": "tuner", "nested": ["a"], "has_pitch": True, "matched_string_index": 0}
    rec.record(mutable)
    mutable["nested"].append("mutated")
    rec.record({"event": "played_it_right"})
    # Validate-before-cap: forbidden key still raises even after max_events is reached.
    with pytest.raises(ValueError, match="forbidden raw-audio"):
        rec.record({"raw_audio": 1})
    rec.record({"event": "string_check", "classification": "CLEAN"})
    ev_list, truncated = rec.snapshot()
    assert len(ev_list) == 2
    assert truncated == 1
    assert ev_list[0]["nested"] == ["a"]
    # Mutating returned snapshot must not affect recorder's internal state.
    ev_list[0]["nested"].append("snap-mutated")
    assert rec.snapshot()[0][0]["nested"] == ["a"]


def test_analyze_smoke_report_filters_and_suggestions() -> None:
    events: list[dict[str, Any]] = [
        "not-a-mapping",  # type: ignore[list-item]
        {"event": "tuner", "has_pitch": True, "cents_offset": -3.0, "matched_string_index": 0},
        {"event": "tuner", "has_pitch": True, "cents_offset": 5.0, "matched_string_index": True},
        {"event": "string_check", "classification": "BUZZ"},
        # Short-circuit SILENT/LOW_SNR/HIGH_REVERB/DETUNED must NOT pollute zero-init stats.
        _make_bar_ev(
            bar_index=0,
            bar_abstain="SILENT",
            snr_db=0.0,
            rt60_ms=0.0,
            frame_conf=0.0,
            drift_mean_ms=0.0,
        ),
        _make_bar_ev(
            bar_index=0,
            bar_abstain="LOW_SNR",
            snr_db=8.0,
            rt60_ms=0.0,
            frame_conf=0.0,
            drift_mean_ms=0.0,
        ),
        _make_bar_ev(
            bar_index=0,
            bar_abstain="DETUNED",
            snr_db=14.0,
            rt60_ms=300.0,
            frame_conf=0.0,
            drift_mean_ms=0.0,
        ),
        # HIGH_REVERB bar keeps rt60_ms=900.0, excludes zero-initialized frame_conf=0.0.
        _make_bar_ev(
            bar_index=1,
            bar_abstain="HIGH_REVERB",
            snr_db=9.0,
            rt60_ms=900.0,
            frame_conf=0.0,
            drift_mean_ms=40.0,
            primary_fault="PULSE_TIMING",
        ),
        _make_bar_ev(
            bar_index=2,
            bar_abstain="NONE",
            snr_db=9.0,
            drift_label=None,  # type: ignore[arg-type]
            drift_mean_ms=25.0,
            primary_fault="PULSE_TIMING",
            used_fallback=True,
            fallback_reason="verifier_rejected",
            rejected_layers=["jargon"],
            rejected_reasons=["banned word"],
            slots=[
                "bad-slot",  # type: ignore[list-item]
                {"expected": "NONE", "detected": "DOWN", "slot_abstain_reason": "NONE"},
                # MISSED slot with zero onset/dir_conf must be excluded from all slot stats.
                {
                    "expected": "DOWN",
                    "detected": "MISSED",
                    "onset_err_ms": 0.0,
                    "dir_conf": 0.0,
                    "strings_missing": [],
                    "extra_open_strings": [],
                    "slot_abstain_reason": "NONE",
                },
                {
                    "expected": "DOWN",
                    "detected": "DIRECTION_UNKNOWN",
                    "onset_err_ms": 90.0,
                    "dir_conf": 0.2,
                    "strings_missing": [5],
                    "extra_open_strings": [],
                    "slot_abstain_reason": "NONE",
                },
                {
                    "expected": "UP",
                    "detected": "DIRECTION_UNKNOWN",
                    "onset_err_ms": 50.0,
                    "dir_conf": 0.2,
                    "strings_missing": [4],
                    "extra_open_strings": [],
                    "slot_abstain_reason": "NONE",
                },
            ],
        ),
        # Non-overridden provider_none must NOT count as override rejection.
        _make_bar_ev(
            bar_index=3,
            bar_abstain="NONE",
            snr_db=10.0,
            used_fallback=True,
            fallback_reason="provider_none",
        ),
        # Accepted custom override.
        _make_bar_ev(
            bar_index=4,
            bar_abstain="NONE",
            snr_db=10.0,
            coach_source="llm",
            used_fallback=False,
        ),
        # Reset bar_index=2 (e.g. after simplify) — feedback pairs with MOST RECENT preceding.
        _make_bar_ev(
            bar_index=2,
            bar_abstain="NONE",
            snr_db=11.0,
            primary_fault="NONE",
            drift_label="ON_TIME",
        ),
        {
            "event": "played_it_right",
            "exercise_id": "guitar_open_em_g_intro",
            "bar_index": 2,
        },
        # Orphan feedback handled gracefully.
        {
            "event": "played_it_right",
            "exercise_id": "guitar_open_em_g_intro",
            "bar_index": 99,
        },
    ]
    report = {"config": {}, "raw_media_leaks": [], "truncated_events": 0, "events": events}
    analysis = smoke.analyze_smoke_report(report)
    assert analysis["snr_db"]["min"] == 8.0
    assert analysis["rt60_proxy_ms"]["min"] == 220.0
    assert analysis["rt60_proxy_ms"]["max"] == 900.0
    assert analysis["frame_confidence"]["min"] == 0.9
    assert analysis["tuner_abs_cents"]["median"] == 4.0
    assert analysis["onset_mae_ms"] == 34.0
    assert analysis["dir_conf"]["min"] == 0.9
    assert analysis["direction_unknown_rate"] == 0.4
    assert analysis["missing_string_slot_rate"] == 0.4
    assert analysis["override_accepted_count"] == 1
    assert len(analysis["override_rejections"]) == 1
    assert analysis["played_it_right_overrides"][0]["matched_bar"]["snr_db"] == 11.0
    assert analysis["played_it_right_overrides"][1]["matched_bar"] is None
    assert all(step["passed"] for step in analysis["checklist"].values())
    assert len(analysis["tuning_suggestions"]) >= 6

    md = smoke.render_markdown_report(report)
    assert "# Dhadak Live Acoustic Guitar Smoke Report" in md
    assert "| `tune_strings` | PASS |" in md

    # Non-list events fails closed with ValueError.
    with pytest.raises(ValueError, match="must be a list"):
        smoke.analyze_smoke_report({"events": None})

    # timing_drift_label=None with primary_fault='NONE' does NOT count as tempo_bar.
    cl_none = smoke.evaluate_checklist(
        [_make_bar_ev(drift_label=None, primary_fault="NONE")]  # type: ignore[arg-type]
    )
    assert cl_none["tempo_bar"]["passed"] is False

    # Empty report emits clean fallback hint with no zero-division.
    empty = smoke.analyze_smoke_report({"events": []})
    assert empty["onset_mae_ms"] is None
    assert empty["snr_db"]["median"] is None
    assert "No threshold anomalies flagged" in empty["tuning_suggestions"][0]


def test_run_live_session_http_roundtrip_and_cli_analyze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "smoke_out"
    with pytest.raises(ValueError, match="duration_seconds"):
        smoke.run_live_session(
            smoke.SmokeConfig(), output_dir=out_dir, build_core=False, duration_seconds=0.0
        )

    # Exercise build_core failure path.
    monkeypatch.setattr(
        smoke.subprocess, "run", lambda *_a, **_k: type("P", (), {"returncode": 2})()
    )
    with pytest.raises(RuntimeError, match="build_core.py failed"):
        smoke.run_live_session(
            smoke.SmokeConfig(), output_dir=out_dir, build_core=True, open_browser=False
        )

    # Exercise create_practice_server failure closing PracticeSession cleanly.
    closed_flag: list[bool] = []
    orig_session_cls = smoke.PracticeSession

    def _tracked_session(*args: Any, **kwargs: Any) -> Any:
        s = orig_session_cls(*args, **kwargs)
        orig_close = s.close

        def _mark_close() -> None:
            closed_flag.append(True)
            orig_close()

        s.close = _mark_close  # type: ignore[method-assign]
        return s

    monkeypatch.setattr(smoke, "PracticeSession", _tracked_session)
    with monkeypatch.context() as mp:
        mp.setattr(
            smoke,
            "create_practice_server",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError("port busy")),
        )
        with pytest.raises(OSError, match="port busy"):
            smoke.run_live_session(
                smoke.SmokeConfig(),
                output_dir=tmp_path / "srv_fail",
                open_browser=False,
                build_core=False,
            )
    assert closed_flag == [True]
    monkeypatch.setattr(smoke, "PracticeSession", orig_session_cls)

    # Exercise real zero-mock loopback HTTP round-trip on an ephemeral port.
    ready_event = threading.Event()
    ready_url: list[str] = []
    client_errors: list[BaseException] = []
    orig_create = smoke.create_practice_server

    def _capture_server(*args: Any, **kwargs: Any) -> Any:
        srv = orig_create(*args, **kwargs)
        ready_url.append(srv.expected_origin)
        ready_event.set()
        return srv

    monkeypatch.setattr(smoke, "create_practice_server", _capture_server)
    monkeypatch.setattr(
        smoke.webbrowser,
        "open",
        lambda _u: (_ for _ in ()).throw(smoke.webbrowser.Error("headless")),
    )

    def _drive_client() -> None:
        try:
            assert ready_event.wait(timeout=5.0)
            base = ready_url[0]

            def _post(path: str, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}{path}",
                    data=data,
                    headers={"Content-Type": "application/json", "Origin": base},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    assert resp.status == 200

            pluck = generate_string_pluck(82.41, duration_s=0.2)
            bar = generate_chord_strum((40, 45, 50, 55, 59, 64), (0, 2, 2, 0, 0, 0), duration_s=2.0)
            _post("/api/session/start", {"permission_granted": True})
            _post(
                "/api/tune",
                {
                    "pcm_f32_b64": base64.b64encode(pluck.tobytes()).decode("ascii"),
                    "sample_rate_hz": 48_000,
                },
            )
            _post(
                "/api/check-string",
                {
                    "pcm_f32_b64": base64.b64encode(pluck.tobytes()).decode("ascii"),
                    "sample_rate_hz": 48_000,
                    "string_index": 0,
                },
            )
            _post(
                "/api/score-bar",
                {
                    "pcm_f32_b64": base64.b64encode(bar.tobytes()).decode("ascii"),
                    "sample_rate_hz": 48_000,
                },
            )
            _post("/api/feedback", {})
            _post("/api/session/stop", {})
        except BaseException as exc:
            client_errors.append(exc)

    client_thread = threading.Thread(target=_drive_client, daemon=True)
    client_thread.start()
    with assert_no_raw_media_written(out_dir):
        code, actual_dir = smoke.run_live_session(
            smoke.SmokeConfig(),
            port=0,
            output_dir=out_dir,
            open_browser=True,
            build_core=False,
            duration_seconds=3.0,
        )
    client_thread.join(timeout=5.0)
    assert not client_errors, f"HTTP client errors: {client_errors!r}"
    assert code == 0
    report_json = actual_dir / "smoke_report.json"
    assert report_json.is_file()
    assert (actual_dir / "smoke_report.md").is_file()
    loaded = json.loads(report_json.read_text(encoding="utf-8"))
    assert loaded["analysis"]["event_counts"]["tuner"] == 1
    assert loaded["analysis"]["event_counts"]["string_check"] == 1
    assert loaded["analysis"]["event_counts"]["bar_scored"] == 1
    assert loaded["analysis"]["event_counts"]["played_it_right"] == 1
    assert loaded["raw_media_leaks"] == []

    # --analyze CLI renders the saved JSON cleanly.
    assert smoke.main(["--analyze", str(report_json)]) == 0
    assert "Dhadak Live Acoustic Guitar Smoke Report" in capsys.readouterr().out

    # Fail-closed on raw-media leak inside output_dir.
    leak_dir = tmp_path / "leak_out"
    leak_dir.mkdir()
    (leak_dir / "stray.wav").write_bytes(b"RIFF")
    leak_code, _ = smoke.run_live_session(
        smoke.SmokeConfig(),
        port=0,
        output_dir=leak_dir,
        open_browser=False,
        build_core=False,
        duration_seconds=0.1,
    )
    assert leak_code == 1
    assert (
        smoke.main(
            [
                "--port",
                "0",
                "--output-dir",
                str(tmp_path / "cli_run"),
                "--no-browser",
                "--no-build",
                "--duration-seconds",
                "0.1",
            ]
        )
        == 0
    )
