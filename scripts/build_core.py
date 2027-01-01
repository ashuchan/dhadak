"""Cross-platform build helper for the C++20 libtutorcore shared library and tests."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
# Reject cmd.exe metacharacters to prevent variable expansion or quote breakout in .cmd shims.
_WINDOWS_CMD_FORBIDDEN = frozenset('\r\n"%!^&|<>')


def expected_library_name(platform_name: str | None = None) -> str:
    """Return the expected tutorcore shared library filename for the target platform."""
    plat = (sys.platform if platform_name is None else platform_name).lower()
    if plat.startswith("win"):
        return "tutorcore.dll"
    if plat == "darwin":
        return "libtutorcore.dylib"
    return "libtutorcore.so"


def resolve_cmake_command(
    which_fn: Callable[[str], str | None] = shutil.which,
    find_spec_fn: Callable[[str], object] = importlib.util.find_spec,
    python_exe: str | None = None,
) -> list[str]:
    """Resolve cmake CLI command, falling back to `python -B -m cmake`."""
    found = which_fn("cmake")
    if found:
        return [found]
    if find_spec_fn("cmake") is not None:
        return [python_exe or sys.executable, "-B", "-m", "cmake"]
    raise RuntimeError(
        "CMake not found on PATH or as an importable Python package. "
        "Install cmake (system package or `pip install cmake`)."
    )


def _validate_windows_cmd_token(token: str) -> None:
    if not token:
        raise ValueError("Windows wrapper token must not be empty.")
    bad = sorted(ch for ch in token if ch in _WINDOWS_CMD_FORBIDDEN)
    if bad:
        raise ValueError(
            f"Unsupported cmd.exe metacharacter(s) {bad!r} in wrapper token: {token!r}"
        )


def _format_wrapper_script(
    python_exe: str,
    extra_args: Sequence[str],
    is_windows: bool,
) -> str:
    """Format a safe single-executable shim invoking `python_exe` with `extra_args`."""
    tokens = [python_exe, *extra_args]
    if is_windows:
        for tok in tokens:
            _validate_windows_cmd_token(tok)
        quoted = " ".join(f'"{tok}"' for tok in tokens)
        return f"@echo off\r\n{quoted} %*\r\n"
    quoted = " ".join(shlex.quote(tok) for tok in tokens)
    return f'#!/usr/bin/env sh\nexec {quoted} "$@"\n'


def _write_wrapper(
    path: Path,
    python_exe: str,
    extra_args: Sequence[str],
    is_windows: bool,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _format_wrapper_script(python_exe, extra_args, is_windows=is_windows)
    newline = "" if is_windows else "\n"
    with path.open("w", encoding="utf-8", newline=newline) as fh:
        fh.write(content)
    if not is_windows:
        path.chmod(0o755)
    return path


def resolve_ninja_executable(
    wrapper_dir: Path,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    import_module_fn: Callable[[str], object] = importlib.import_module,
    is_windows: bool | None = None,
    python_exe: str | None = None,
) -> Path:
    """Resolve a single-executable Ninja path for `-DCMAKE_MAKE_PROGRAM`."""
    win = sys.platform.startswith("win") if is_windows is None else is_windows
    found = which_fn("ninja")
    if found:
        return Path(found)
    try:
        ninja_mod = import_module_fn("ninja")
    except ModuleNotFoundError:
        raise RuntimeError(
            "Ninja not found on PATH or as an importable Python package. "
            "Install ninja-build (system package or `pip install ninja`)."
        ) from None
    bin_dir = getattr(ninja_mod, "BIN_DIR", None)
    if bin_dir:
        candidate = Path(str(bin_dir)) / ("ninja.exe" if win else "ninja")
        if candidate.is_file():
            return candidate
    shim = wrapper_dir / ("ninja.cmd" if win else "ninja.sh")
    return _write_wrapper(shim, python_exe or sys.executable, ["-B", "-m", "ninja"], win)


def write_zig_wrappers(
    wrapper_dir: Path,
    python_exe: str | None = None,
    is_windows: bool | None = None,
) -> tuple[Path, Path]:
    """Create CMake-compatible C and C++ wrapper scripts delegating to `python -B -m ziglang`."""
    win = sys.platform.startswith("win") if is_windows is None else is_windows
    exe = python_exe or sys.executable
    ext = ".cmd" if win else ".sh"
    cc_path = _write_wrapper(wrapper_dir / f"zig-cc{ext}", exe, ["-B", "-m", "ziglang", "cc"], win)
    cxx_path = _write_wrapper(
        wrapper_dir / f"zig-cxx{ext}", exe, ["-B", "-m", "ziglang", "c++"], win
    )
    return cc_path, cxx_path


def detect_compilers(
    wrapper_dir: Path,
    explicit_cxx: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    find_spec_fn: Callable[[str], object] = importlib.util.find_spec,
    is_windows: bool | None = None,
    python_exe: str | None = None,
) -> tuple[Path | None, Path] | None:
    """Select C/C++ compiler overrides, or return None to let CMake use the system default."""
    if explicit_cxx:
        return (None, Path(explicit_cxx))
    active_env = os.environ if env is None else env
    env_cxx = active_env.get("CXX", "").strip()
    if env_cxx:
        return (None, Path(env_cxx))
    for candidate in ("g++", "clang++", "cl"):
        if which_fn(candidate):
            return None
    if find_spec_fn("ziglang") is not None:
        return write_zig_wrappers(wrapper_dir, python_exe=python_exe, is_windows=is_windows)
    raise RuntimeError(
        "No C++20 compiler found (checked --compiler, CXX, g++, clang++, cl, and ziglang)."
    )


def build_configure_command(
    cmake_cmd: Sequence[str],
    source_dir: Path,
    build_dir: Path,
    ninja_exe: Path,
    *,
    build_type: str = "Release",
    sanitizers: bool = False,
    compilers: tuple[Path | None, Path] | None = None,
) -> list[str]:
    """Construct the CMake configure argv using Ninja and explicit single-path tools."""
    cmd = [
        *cmake_cmd,
        "-S",
        source_dir.as_posix(),
        "-B",
        build_dir.as_posix(),
        "-G",
        "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja_exe.as_posix()}",
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DDHADAK_ENABLE_SANITIZERS={'ON' if sanitizers else 'OFF'}",
    ]
    if compilers is not None:
        cc_path, cxx_path = compilers
        if cc_path is not None:
            cmd.append(f"-DCMAKE_C_COMPILER={cc_path.as_posix()}")
        cmd.append(f"-DCMAKE_CXX_COMPILER={cxx_path.as_posix()}")
    return cmd


def build_compile_command(cmake_cmd: Sequence[str], build_dir: Path) -> list[str]:
    """Construct the CMake build argv for the configured build directory."""
    return [*cmake_cmd, "--build", build_dir.as_posix()]


def find_test_executable(build_dir: Path, platform_name: str | None = None) -> Path:
    """Return the path to the built `tutorcore_tests` executable."""
    plat = (sys.platform if platform_name is None else platform_name).lower()
    exe_name = "tutorcore_tests.exe" if plat.startswith("win") else "tutorcore_tests"
    return build_dir / exe_name


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for scripts/build_core.py."""
    parser = argparse.ArgumentParser(description="Build and test the Dhadak C++20 tutorcore lib.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--source-dir", type=Path, default=Path("core"))
    parser.add_argument("--build-dir", type=Path, default=Path("build/tutorcore"))
    parser.add_argument("--wrapper-dir", type=Path, default=Path("build/zig_wrappers"))
    parser.add_argument("--build-type", default=None)
    parser.add_argument("--sanitizers", action="store_true")
    parser.add_argument("--compiler", default=None)
    parser.add_argument("--skip-tests", action="store_true")
    return parser.parse_args(argv)


def _resolve_relative(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path)


def main(argv: Sequence[str] | None = None) -> int:
    """Configure, compile, and optionally execute native C++20 tutorcore tests."""
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    source_dir = _resolve_relative(repo_root, args.source_dir).resolve()
    build_dir = _resolve_relative(repo_root, args.build_dir).resolve()
    wrapper_dir = _resolve_relative(repo_root, args.wrapper_dir).resolve()
    build_type = args.build_type or ("RelWithDebInfo" if args.sanitizers else "Release")

    try:
        cmake_cmd = resolve_cmake_command()
        ninja_exe = resolve_ninja_executable(wrapper_dir)
        compilers = detect_compilers(wrapper_dir, explicit_cxx=args.compiler)
    except (RuntimeError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    configure_cmd = build_configure_command(
        cmake_cmd=cmake_cmd,
        source_dir=source_dir,
        build_dir=build_dir,
        ninja_exe=ninja_exe,
        build_type=build_type,
        sanitizers=args.sanitizers,
        compilers=compilers,
    )
    compile_cmd = build_compile_command(cmake_cmd, build_dir)

    for label, cmd, cwd in (
        ("configure", configure_cmd, repo_root),
        ("build", compile_cmd, repo_root),
    ):
        proc = subprocess.run(cmd, cwd=str(cwd), check=False)
        if proc.returncode != 0:
            print(
                f"FAIL: tutorcore {label} exited with {proc.returncode} (build_dir={build_dir})",
                file=sys.stderr,
            )
            return proc.returncode

    if not args.skip_tests:
        test_exe = find_test_executable(build_dir)
        if not test_exe.is_file():
            print(
                f"FAIL: test executable missing: {test_exe} (build_dir={build_dir})",
                file=sys.stderr,
            )
            return 1
        proc = subprocess.run([str(test_exe)], cwd=str(build_dir), check=False)
        if proc.returncode != 0:
            print(
                f"FAIL: tutorcore_tests exited with {proc.returncode} (build_dir={build_dir})",
                file=sys.stderr,
            )
            return proc.returncode

    lib_path = build_dir / expected_library_name()
    print(f"[dhadak-core] built={lib_path} build_type={build_type} sanitizers={args.sanitizers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
