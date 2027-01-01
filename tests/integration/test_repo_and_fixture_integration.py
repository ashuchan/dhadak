"""Integration tests checking real cross-file contracts and synthetic audio privacy wiring."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import pytest

from tests.fixtures.audio_synth import generate_strum_bar
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_repo_docs_config_and_pytest_markers_stay_aligned() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    marker_names = {entry.split(":", 1)[0].strip() for entry in markers}
    assert {"unit", "integration", "e2e", "soak"}.issubset(marker_names)
    assert pyproject["tool"]["coverage"]["run"]["branch"] is True

    guard_cfg = json.loads(
        (REPO_ROOT / ".agents" / "guard_config.json").read_text(encoding="utf-8")
    )
    plugins_cfg = json.loads((REPO_ROOT / ".agents" / "plugins.json").read_text(encoding="utf-8"))
    assert "scripts/" in guard_cfg["source_path_prefixes"]
    assert any("agent-kit" in e.get("include_only", []) for e in plugins_cfg["entries"])

    strategy_text = (REPO_ROOT / "docs" / "testing-strategy.md").read_text(encoding="utf-8")
    for issue_ref in ("#1", "#2", "#3", "#4", "#5", "#6", "#7", "#8", "Stage 1 Gate"):
        assert issue_ref in strategy_text


@pytest.mark.integration
def test_four_bar_synthetic_guitar_session_runs_in_memory_without_disk_writes(
    tmp_path: Path,
) -> None:
    standard_guitar = (82.41, 110.0, 146.83, 196.0, 246.94, 329.63)
    total_frames = 0
    with assert_no_raw_media_written(tmp_path):
        for bar_idx in range(4):
            bar = generate_strum_bar(
                standard_guitar,
                beat_times_s=(0.0, 0.5, 1.0, 1.5),
                direction_seq=("D", "U", "D", "U"),
                duration_s=2.0,
                sample_rate=48_000,
                noise_snr_db=22.0,
                seed=bar_idx,
            )
            assert len(bar) == 96_000
            assert all(math.isfinite(s) and -1.0 <= s <= 1.0 for s in bar)
            total_frames += len(bar)
    assert total_frames == 384_000
