"""Black-box end-to-end tests executing scripts/run_tests.py as a real subprocess."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "run_tests.py"


@pytest.mark.e2e
def test_e2e_runner_passes_unit_suite_and_writes_json_report(tmp_path: Path) -> None:
    report_path = tmp_path / "unit_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNNER),
            "--suite",
            "unit",
            "--skip-lint",
            "--json-report",
            str(report_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["suite"] == "unit"
    assert report["passed"] is True
    assert report["raw_media_leaks"] == []
    assert any(
        step["name"] == "pytest-unit" and step["returncode"] == 0 for step in report["steps"]
    )


@pytest.mark.e2e
def test_e2e_runner_fails_closed_when_raw_audio_file_appears(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_ok.py").write_text(
        "import pytest\n@pytest.mark.e2e\ndef test_ok():\n    assert True\n",
        encoding="utf-8",
    )
    (tmp_path / "accidental_recording.wav").write_bytes(b"RIFF")
    report_path = tmp_path / "leak_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNNER),
            "--suite",
            "e2e",
            "--repo-root",
            str(tmp_path),
            "--json-report",
            str(report_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["raw_media_leaks"] == ["accidental_recording.wav"]
