"""Shared CI helper running Python gate plus C++20 sanitizer and coverage presets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REQUIRED_CORE_OPTIONS = ("DHADAK_ENABLE_SANITIZERS", "DHADAK_ENABLE_TSAN", "DHADAK_ENABLE_COVERAGE")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def verify_core_cmake_options(core_cmake: Path) -> list[str]:
    """Return missing required sanitizer/coverage options in core/CMakeLists.txt."""
    text = core_cmake.read_text(encoding="utf-8")
    return [opt for opt in REQUIRED_CORE_OPTIONS if opt not in text]


def build_ci_commands(repo_root: Path, python_executable: str) -> list[list[str]]:
    """Build ordered CI command argv lists for Python + optional C++20 presets."""
    commands: list[list[str]] = [
        [python_executable, "-B", "scripts/run_tests.py", "--suite", "gate"]
    ]
    core_cmake = repo_root / "core" / "CMakeLists.txt"
    if not core_cmake.is_file():
        return commands

    for preset in ("ci-asan-ubsan", "ci-tsan", "ci-coverage"):
        commands.append(["cmake", "--preset", preset])
        commands.append(["cmake", "--build", "--preset", preset])
        commands.append([f"./build/{preset}/core/tutorcore_tests"])

    commands.append(
        [
            "gcovr",
            "--root",
            ".",
            "--filter",
            "^core/src/",
            "--object-directory",
            "build/ci-coverage",
            "--fail-under-line",
            "90",
            "--fail-under-branch",
            "90",
        ]
    )
    return commands


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run unified Dhadak Python + C++20 CI checks.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    core_cmake = repo_root / "core" / "CMakeLists.txt"
    if core_cmake.is_file():
        missing = verify_core_cmake_options(core_cmake)
        if missing:
            print(
                f"FAIL: core/CMakeLists.txt missing required option(s): {', '.join(missing)}",
                file=sys.stderr,
            )
            return 1

    for cmd in build_ci_commands(repo_root, sys.executable):
        proc = subprocess.run(cmd, cwd=str(repo_root), check=False)
        if proc.returncode != 0:
            print(f"FAIL: command exited {proc.returncode}: {' '.join(cmd)}", file=sys.stderr)
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
