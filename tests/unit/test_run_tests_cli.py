"""Unit tests for scripts/run_tests.py cross-platform test and privacy runner."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import run_tests


@pytest.mark.unit
def test_detect_coverage_targets_scripts_only_and_with_src(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "tool.py").write_text("x = 1\n", encoding="utf-8")
    assert run_tests.detect_coverage_targets(tmp_path) == ["scripts"]

    (tmp_path / "src" / "dhadak").mkdir(parents=True)
    (tmp_path / "src" / "dhadak" / "__init__.py").write_text("", encoding="utf-8")
    assert run_tests.detect_coverage_targets(tmp_path) == ["scripts", "src"]


@pytest.mark.unit
def test_scan_raw_media_leaks_skips_ignored_dirs_and_respects_allowlist(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "ignored.wav").write_bytes(b"x")
    (tmp_path / "ok.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "allowed").mkdir()
    (tmp_path / "allowed" / "demo.wav").write_bytes(b"x")
    (tmp_path / "bad.mp4").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "clip.pcm").write_bytes(b"x")

    assert run_tests.scan_raw_media_leaks(tmp_path, allowlist_prefixes=("allowed/",)) == [
        "bad.mp4",
        "sub/clip.pcm",
    ]


@pytest.mark.unit
def test_build_suite_commands_covers_all_suites_and_rejects_unknown() -> None:
    gate_cmds = run_tests.build_suite_commands("gate", "py", ["scripts", "src"], 90.0, False)
    assert [name for name, _ in gate_cmds] == ["ruff-check", "ruff-format", "pytest-all"]
    assert "--cov-fail-under=90" in gate_cmds[2][1]
    assert "--cov-branch" in gate_cmds[2][1]

    gate_with_core = run_tests.build_suite_commands(
        "gate", "py", ["scripts", "src"], 90.0, False, build_core_command=["py", "-B", "build.py"]
    )
    assert [name for name, _ in gate_with_core] == [
        "ruff-check",
        "ruff-format",
        "build-core",
        "pytest-all",
    ]
    all_with_core = run_tests.build_suite_commands(
        "all", "py", ["scripts"], 90.0, False, build_core_command=["py", "-B", "build.py"]
    )
    assert [name for name, _ in all_with_core] == ["build-core", "pytest-all"]
    unit_with_core = run_tests.build_suite_commands(
        "unit", "py", ["scripts"], 90.0, False, build_core_command=["py", "-B", "build.py"]
    )
    assert [name for name, _ in unit_with_core] == ["pytest-unit"]

    no_lint = run_tests.build_suite_commands("gate", "py", ["scripts"], 92.5, True)
    assert [name for name, _ in no_lint] == ["pytest-all"]
    assert "--cov-fail-under=92.5" in no_lint[0][1]

    unit_cmds = run_tests.build_suite_commands("unit", "py", [], 90.0, False)
    assert unit_cmds[0][0] == "pytest-unit"
    assert "-m" in unit_cmds[0][1] and "unit" in unit_cmds[0][1]

    int_cmds = run_tests.build_suite_commands("integration", "py", ["scripts"], 90.0, False)
    assert int_cmds[0][0] == "pytest-integration"
    assert "--cov" not in int_cmds[0][1]

    e2e_cmds = run_tests.build_suite_commands("e2e", "py", ["scripts"], 90.0, False)
    assert e2e_cmds[0][0] == "pytest-e2e"

    with pytest.raises(ValueError, match="Unsupported suite"):
        run_tests.build_suite_commands("bogus", "py", [], 90.0, False)


@pytest.mark.unit
def test_main_writes_report_and_fails_closed_on_step_error_or_leak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    report_path = tmp_path / "out" / "report.json"

    with patch.object(run_tests.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
        rc = run_tests.main(
            [
                "--suite",
                "gate",
                "--repo-root",
                str(tmp_path),
                "--json-report",
                str(report_path),
            ]
        )
    assert rc == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["raw_media_leaks"] == []
    assert "status=PASS" in capsys.readouterr().out

    # Step failure short-circuits remaining steps and returns non-zero.
    with patch.object(
        run_tests.subprocess, "run", return_value=subprocess.CompletedProcess([], 2)
    ) as mock_fail:
        rc_fail = run_tests.main(["--suite", "gate", "--repo-root", str(tmp_path)])
    assert rc_fail == 1
    assert mock_fail.call_count == 1

    # Missing executable fails closed with structured non-zero result and still scans leaks.
    with patch.object(run_tests.subprocess, "run", side_effect=FileNotFoundError("ruff")):
        rc_missing = run_tests.main(["--suite", "gate", "--repo-root", str(tmp_path)])
    assert rc_missing == 1
    assert "executable not found" in capsys.readouterr().err

    # Raw media leak fails closed even if all commands exit 0.
    (tmp_path / "capture.wav").write_bytes(b"RIFF")
    with patch.object(run_tests.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
        rc_leak = run_tests.main(["--suite", "unit", "--repo-root", str(tmp_path)])
    assert rc_leak == 1
    assert "capture.wav" in capsys.readouterr().err

    # Auto-detects core/CMakeLists.txt + scripts/build_core.py for gate suite.
    (tmp_path / "capture.wav").unlink()
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\n", "utf-8"
    )
    (tmp_path / "scripts" / "build_core.py").write_text("print('ok')\n", encoding="utf-8")
    core_report = tmp_path / "out" / "core_report.json"
    with patch.object(run_tests.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
        rc_core = run_tests.main(
            ["--suite", "gate", "--repo-root", str(tmp_path), "--json-report", str(core_report)]
        )
    assert rc_core == 0
    core_payload = json.loads(core_report.read_text(encoding="utf-8"))
    assert [step["name"] for step in core_payload["steps"]] == [
        "ruff-check",
        "ruff-format",
        "build-core",
        "pytest-all",
    ]
