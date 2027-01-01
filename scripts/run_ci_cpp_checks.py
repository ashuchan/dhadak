"""Shared CI helper running Python gate plus C++20 sanitizer and coverage presets."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

REQUIRED_CORE_OPTIONS = ("DHADAK_ENABLE_SANITIZERS", "DHADAK_ENABLE_TSAN", "DHADAK_ENABLE_COVERAGE")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CommandSpec:
    """Subprocess invocation with optional environment overrides."""

    argv: list[str]
    env_overrides: dict[str, str] | None = None


def verify_core_cmake_options(core_cmake: Path) -> list[str]:
    """Return missing required sanitizer/coverage options in core/CMakeLists.txt."""
    text = core_cmake.read_text(encoding="utf-8")
    return [opt for opt in REQUIRED_CORE_OPTIONS if opt not in text]


def build_ci_commands(repo_root: Path, python_executable: str) -> list[CommandSpec]:
    """Build ordered CI command specs for Python + optional C++20 presets."""
    commands: list[CommandSpec] = [
        CommandSpec([python_executable, "-B", "scripts/run_tests.py", "--suite", "gate"])
    ]
    core_cmake = repo_root / "core" / "CMakeLists.txt"
    if not core_cmake.is_file():
        return commands

    for preset in ("ci-asan-ubsan", "ci-tsan", "ci-coverage"):
        commands.append(CommandSpec(["cmake", "--preset", preset]))
        commands.append(CommandSpec(["cmake", "--build", "--preset", preset]))
        commands.append(CommandSpec([f"./build/{preset}/core/tutorcore_tests"]))

    cov_lib = str((repo_root / "build" / "ci-coverage" / "core" / "libtutorcore.so").resolve())
    # Exercise C ABI error/guard branches from Python ctypes tests so .gcda reflects full usage.
    commands.append(
        CommandSpec(
            [python_executable, "-B", "-m", "pytest", "-m", "unit or integration"],
            env_overrides={"DHADAK_TUTORCORE_PATH": cov_lib},
        )
    )
    commands.append(
        CommandSpec(
            [
                "gcovr",
                "--root",
                ".",
                "--filter",
                "^core/src/",
                "--object-directory",
                "build/ci-coverage",
                "--exclude-throw-branches",
                "--exclude-unreachable-branches",
                "--txt-metric",
                "branch",
                "--fail-under-line",
                "90",
                "--fail-under-branch",
                "80",
            ]
        )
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

    for spec in build_ci_commands(repo_root, sys.executable):
        env = None
        if spec.env_overrides:
            env = {**os.environ, **spec.env_overrides}
        proc = subprocess.run(spec.argv, cwd=str(repo_root), env=env, check=False)
        if proc.returncode != 0:
            print(
                f"FAIL: command exited {proc.returncode}: {' '.join(spec.argv)}",
                file=sys.stderr,
            )
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
