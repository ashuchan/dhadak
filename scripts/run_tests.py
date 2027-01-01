"""Cross-platform test, coverage, lint, and raw-media leak gate runner for Dhadak.

When `core/CMakeLists.txt` and `scripts/build_core.py` exist, `--suite gate` and
`--suite all` build and execute `tutorcore_tests` via `scripts/build_core.py` before
running pytest so ctypes bindings always load a freshly built library.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

RAW_MEDIA_EXTENSIONS = frozenset(
    {".wav", ".pcm", ".mp3", ".mp4", ".mov", ".m4a", ".aac", ".ogg", ".flac"}
)
SKIP_SCAN_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache"})
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class StepResult:
    """Outcome of a single runner step."""

    name: str
    command: list[str]
    returncode: int


def detect_coverage_targets(repo_root: Path) -> list[str]:
    """Return measurable Python package directories containing at least one .py file."""
    targets: list[str] = []
    for candidate in ("scripts", "src"):
        path = repo_root / candidate
        if path.is_dir() and any(path.rglob("*.py")):
            targets.append(candidate)
    return targets


def scan_raw_media_leaks(repo_root: Path, allowlist_prefixes: Sequence[str] = ()) -> list[str]:
    """Return relative paths of any raw audio/video files present outside allowlist prefixes."""
    normalized_allow = tuple(p.replace("\\", "/").lstrip("./") for p in allowlist_prefixes)
    leaks: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_SCAN_DIRS]
        base = Path(dirpath)
        for filename in filenames:
            path = base / filename
            if path.suffix.lower() not in RAW_MEDIA_EXTENSIONS:
                continue
            rel_posix = path.relative_to(repo_root).as_posix()
            if any(rel_posix.startswith(prefix) for prefix in normalized_allow):
                continue
            leaks.append(rel_posix)
    return sorted(leaks)


def build_suite_commands(
    suite: str,
    python_executable: str,
    coverage_targets: Sequence[str],
    cov_min: float,
    skip_lint: bool,
    build_core_command: Sequence[str] | None = None,
) -> list[tuple[str, list[str]]]:
    """Build ordered (step_name, argv) tuples for the requested test suite."""
    steps: list[tuple[str, list[str]]] = []
    if suite == "gate" and not skip_lint:
        steps.append(("ruff-check", ["ruff", "check", "."]))
        steps.append(("ruff-format", ["ruff", "format", "--check", "."]))

    if suite in ("all", "gate") and build_core_command is not None:
        steps.append(("build-core", list(build_core_command)))

    pytest_base = [python_executable, "-B", "-m", "pytest", "-v"]
    cov_args: list[str] = []
    for target in coverage_targets:
        cov_args.extend(["--cov", target])
    if cov_args:
        cov_args.extend(["--cov-branch", f"--cov-fail-under={cov_min:g}"])

    if suite == "unit":
        steps.append(("pytest-unit", [*pytest_base, "-m", "unit", *cov_args]))
    elif suite == "integration":
        steps.append(("pytest-integration", [*pytest_base, "-m", "integration"]))
    elif suite == "e2e":
        steps.append(("pytest-e2e", [*pytest_base, "-m", "e2e"]))
    elif suite in ("all", "gate"):
        steps.append(("pytest-all", [*pytest_base, *cov_args]))
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    return steps


def _execute_step(name: str, command: list[str], cwd: Path) -> StepResult:
    try:
        proc = subprocess.run(command, cwd=str(cwd), check=False)
        returncode = proc.returncode
    except FileNotFoundError:
        print(f"FAIL: executable not found for step '{name}': {command[0]}", file=sys.stderr)
        returncode = 127
    return StepResult(name=name, command=command, returncode=returncode)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Dhadak test runner."""
    parser = argparse.ArgumentParser(description="Run Dhadak test suites and privacy gates.")
    parser.add_argument(
        "--suite",
        choices=("unit", "integration", "e2e", "all", "gate"),
        default="gate",
        help="Which test suite to execute (default: gate).",
    )
    parser.add_argument(
        "--cov-min",
        type=float,
        default=90.0,
        help="Minimum required line/branch coverage percentage (default: 90.0).",
    )
    parser.add_argument(
        "--skip-lint",
        action="store_true",
        help="Skip ruff check when running the gate suite.",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write a structured JSON summary report.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory to run against.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute configured checks, enforce zero raw-media leaks, and emit optional JSON report."""
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    coverage_targets = detect_coverage_targets(repo_root)
    build_core_script = repo_root / "scripts" / "build_core.py"
    build_core_command: list[str] | None = None
    if (repo_root / "core" / "CMakeLists.txt").is_file() and build_core_script.is_file():
        build_core_command = [sys.executable, "-B", str(build_core_script)]
    commands = build_suite_commands(
        suite=args.suite,
        python_executable=sys.executable,
        coverage_targets=coverage_targets,
        cov_min=args.cov_min,
        skip_lint=args.skip_lint,
        build_core_command=build_core_command,
    )

    step_results: list[StepResult] = []
    for name, command in commands:
        result = _execute_step(name, command, cwd=repo_root)
        step_results.append(result)
        if result.returncode != 0:
            break

    leaks = scan_raw_media_leaks(repo_root)
    passed = all(step.returncode == 0 for step in step_results) and not leaks

    report = {
        "suite": args.suite,
        "passed": passed,
        "coverage_targets": coverage_targets,
        "cov_min": args.cov_min,
        "steps": [asdict(step) for step in step_results],
        "raw_media_leaks": leaks,
    }
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if leaks:
        print(f"FAIL: raw media leak(s) detected: {', '.join(leaks)}", file=sys.stderr)
    status_label = "PASS" if passed else "FAIL"
    print(f"[dhadak-tests] suite={args.suite} status={status_label} leaks={len(leaks)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
