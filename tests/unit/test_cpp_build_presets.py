"""Unit tests validating CMakePresets.json, devcontainer, CI workflows, and CI helper."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import run_ci_cpp_checks

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_PRESETS = frozenset(
    {"dev-fast", "ci-asan-ubsan", "ci-tsan", "ci-coverage", "release-mobile"}
)


@pytest.mark.unit
def test_cmake_presets_version_references_and_conditions() -> None:
    presets_path = REPO_ROOT / "CMakePresets.json"
    assert presets_path.is_file(), "Missing root CMakePresets.json"
    data = json.loads(presets_path.read_text(encoding="utf-8"))
    assert data["version"] == 6
    min_req = data["cmakeMinimumRequired"]
    assert (min_req["major"], min_req["minor"]) >= (3, 25)

    all_configure = {p["name"]: p for p in data["configurePresets"]}
    configure_names = {name for name, p in all_configure.items() if not p.get("hidden")}
    build_names = {p["name"] for p in data["buildPresets"]}
    assert REQUIRED_PRESETS.issubset(configure_names)
    assert REQUIRED_PRESETS.issubset(build_names)

    for preset in data["configurePresets"]:
        inherits = preset.get("inherits")
        if isinstance(inherits, str):
            assert inherits in all_configure
        elif isinstance(inherits, list):
            for parent in inherits:
                assert parent in all_configure

    for build_preset in data["buildPresets"]:
        assert build_preset["configurePreset"] in all_configure

    assert all_configure["ci-asan-ubsan"]["cacheVariables"]["DHADAK_ENABLE_SANITIZERS"] == "ON"
    assert all_configure["ci-tsan"]["cacheVariables"]["DHADAK_ENABLE_TSAN"] == "ON"
    assert all_configure["ci-coverage"]["cacheVariables"]["DHADAK_ENABLE_COVERAGE"] == "ON"
    assert all_configure["linux-ci-base"]["condition"]["rhs"] == "Linux"
    assert "CMAKE_CXX_COMPILER_LAUNCHER" not in all_configure["base"]["cacheVariables"]


@pytest.mark.unit
def test_devcontainer_and_ci_workflows_contracts() -> None:
    dockerfile = REPO_ROOT / ".devcontainer" / "Dockerfile"
    devcontainer = REPO_ROOT / ".devcontainer" / "devcontainer.json"
    dev_image_wf = REPO_ROOT / ".github" / "workflows" / "dev-image.yml"
    root_cmake = REPO_ROOT / "CMakeLists.txt"
    ci_wf = REPO_ROOT / ".github" / "workflows" / "ci.yml"

    for path in (dockerfile, devcontainer, dev_image_wf, root_cmake, ci_wf):
        assert path.is_file(), f"Missing {path.relative_to(REPO_ROOT)}"

    df_text = dockerfile.read_text(encoding="utf-8")
    for tool in ("ccache", "clang", "cmake", "gcovr", "lld", "ninja-build", "ruff==0.15.15"):
        assert tool in df_text

    dc_data = json.loads(devcontainer.read_text(encoding="utf-8"))
    assert dc_data["build"]["dockerfile"] == "Dockerfile"

    ci_text = ci_wf.read_text(encoding="utf-8")
    assert "actions/checkout@v7" in ci_text
    assert "--cap-add=SYS_PTRACE" in ci_text
    assert '--user "$(id -u):$(id -g)"' in ci_text
    assert (
        "${{ secrets.GITHUB_TOKEN }}" not in ci_text.split("GHCR_TOKEN:", 1)[1].split("run:", 1)[1]
    )
    assert "run_ci_cpp_checks.py" in ci_text

    dev_wf_text = dev_image_wf.read_text(encoding="utf-8")
    assert "github.event_name != 'pull_request'" in dev_wf_text


@pytest.mark.unit
def test_run_ci_cpp_checks_without_and_with_core(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cmds_no_core = run_ci_cpp_checks.build_ci_commands(tmp_path, "py")
    assert [c.argv for c in cmds_no_core] == [
        ["py", "-B", "scripts/run_tests.py", "--suite", "gate"]
    ]

    with patch.object(
        run_ci_cpp_checks.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
    ):
        assert run_ci_cpp_checks.main(["--repo-root", str(tmp_path)]) == 0

    core_cmake = tmp_path / "core" / "CMakeLists.txt"
    core_cmake.parent.mkdir()
    core_cmake.write_text('option(DHADAK_ENABLE_SANITIZERS "" OFF)\n', encoding="utf-8")
    assert run_ci_cpp_checks.main(["--repo-root", str(tmp_path)]) == 1
    assert "DHADAK_ENABLE_TSAN" in capsys.readouterr().err

    core_cmake.write_text(
        "\n".join(run_ci_cpp_checks.REQUIRED_CORE_OPTIONS) + "\n", encoding="utf-8"
    )
    cmds_with_core = run_ci_cpp_checks.build_ci_commands(tmp_path, "py")
    assert any("ci-tsan" in c.argv for c in cmds_with_core)
    cov_pytest = [c for c in cmds_with_core if "pytest" in c.argv and c.env_overrides]
    assert len(cov_pytest) == 1
    assert "DHADAK_TUTORCORE_PATH" in cov_pytest[0].env_overrides
    assert cov_pytest[0].env_overrides["DHADAK_TUTORCORE_PATH"].endswith("libtutorcore.so")

    gcovr_cmd = [c.argv for c in cmds_with_core if "gcovr" in c.argv][0]
    for flag in (
        "--exclude-throw-branches",
        "--exclude-unreachable-branches",
    ):
        assert flag in gcovr_cmd
    assert "--branches" not in gcovr_cmd
    txt_idx = gcovr_cmd.index("--txt-metric")
    assert gcovr_cmd[txt_idx + 1] == "branch"
    line_idx = gcovr_cmd.index("--fail-under-line")
    assert gcovr_cmd[line_idx + 1] == "90"
    branch_idx = gcovr_cmd.index("--fail-under-branch")
    assert gcovr_cmd[branch_idx + 1] == "80"

    with patch.object(
        run_ci_cpp_checks.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
    ) as mock_ok:
        assert run_ci_cpp_checks.main(["--repo-root", str(tmp_path)]) == 0
    assert any(
        call.kwargs.get("env") and "DHADAK_TUTORCORE_PATH" in call.kwargs["env"]
        for call in mock_ok.call_args_list
    )

    with patch.object(
        run_ci_cpp_checks.subprocess, "run", return_value=subprocess.CompletedProcess([], 3)
    ) as mock_run:
        assert run_ci_cpp_checks.main(["--repo-root", str(tmp_path)]) == 3
    assert mock_run.call_count == 1
