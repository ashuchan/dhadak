"""Unit tests for the U1 Python ctypes facade and cross-platform build_core helper."""

from __future__ import annotations

import math
import subprocess
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dhadak import (
    DEFAULT_RING_CAPACITY,
    MAX_RING_CAPACITY,
    NATIVE_SAMPLE_RATE_HZ,
    AudioCaptureSession,
    DhadakAudioError,
    DhadakStatus,
    LoopbackSource,
    estimate_loopback_offset_ms,
    resolve_tutorcore_path,
)
from dhadak.audio_capture import _library_filename, _to_c_float_buffer
from scripts import build_core


@pytest.mark.unit
def test_library_filename_and_resolve_tutorcore_path(tmp_path: Path) -> None:
    assert _library_filename("win32") == "tutorcore.dll"
    assert _library_filename("darwin") == "libtutorcore.dylib"
    assert _library_filename("linux") == "libtutorcore.so"

    override = tmp_path / "custom.dll"
    override.write_bytes(b"stub")
    assert (
        resolve_tutorcore_path(tmp_path, env={"DHADAK_TUTORCORE_PATH": str(override)}) == override
    )

    with pytest.raises(FileNotFoundError, match="DHADAK_TUTORCORE_PATH"):
        resolve_tutorcore_path(tmp_path, env={"DHADAK_TUTORCORE_PATH": str(tmp_path / "nope.so")})

    lib_name = _library_filename()
    with pytest.raises(FileNotFoundError, match="tutorcore shared library not found"):
        resolve_tutorcore_path(tmp_path, env={})

    fallback = tmp_path / "build" / lib_name
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes(b"stub")
    assert resolve_tutorcore_path(tmp_path, env={}) == fallback

    primary = tmp_path / "build" / "tutorcore" / lib_name
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"stub")
    assert resolve_tutorcore_path(tmp_path, env={}) == primary


@pytest.mark.unit
def test_pre_ctypes_validation_rejects_bad_types_and_wraparound() -> None:
    with pytest.raises(TypeError, match="sample_rate_hz"):
        AudioCaptureSession(sample_rate_hz=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate_hz"):
        AudioCaptureSession(sample_rate_hz=NATIVE_SAMPLE_RATE_HZ + 2**32)
    with pytest.raises(ValueError, match="ring_capacity"):
        AudioCaptureSession(ring_capacity=MAX_RING_CAPACITY + 1)
    with pytest.raises(ValueError, match="ring_capacity"):
        AudioCaptureSession(ring_capacity=-1)
    with pytest.raises(TypeError, match="loopback_source"):
        AudioCaptureSession(loopback_source=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AudioCaptureSession(loopback_source=99)
    with pytest.raises(TypeError, match="permission_granted"):
        AudioCaptureSession(permission_granted="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="permission_granted"):
        AudioCaptureSession(permission_granted=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="samples"):
        _to_c_float_buffer("abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="samples"):
        _to_c_float_buffer(b"\x00\x00")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="typecode"):
        _to_c_float_buffer(array("d", [1.0, 2.0]))
    assert _to_c_float_buffer(array("f")) == (None, None, 0)
    assert _to_c_float_buffer([]) == (None, None, 0)
    c_buf, owner, count = _to_c_float_buffer([0.25, -0.5])
    assert count == 2 and owner is not None and c_buf is not None

    with pytest.raises(TypeError, match="max_delay_ms"):
        estimate_loopback_offset_ms([1.0], [1.0, 1.0], max_delay_ms=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_delay_ms"):
        estimate_loopback_offset_ms([1.0], [1.0, 1.0], max_delay_ms=float("nan"))
    with pytest.raises(ValueError, match="max_delay_ms"):
        estimate_loopback_offset_ms([1.0], [1.0, 1.0], max_delay_ms=float("inf"))
    with pytest.raises(ValueError, match="max_delay_ms"):
        estimate_loopback_offset_ms([1.0], [1.0, 1.0], max_delay_ms=0.0)


@pytest.mark.unit
def test_session_sample_rate_and_permission_fail_closed() -> None:
    for bad_rate in (8_000, 16_000, 44_100, 96_000):
        with pytest.raises(DhadakAudioError) as exc_info:
            AudioCaptureSession(sample_rate_hz=bad_rate, ring_capacity=64)
        assert exc_info.value.status == DhadakStatus.UNSUPPORTED_SAMPLE_RATE

    with pytest.raises(DhadakAudioError) as exc_info:
        AudioCaptureSession(permission_granted=False, ring_capacity=64)
    assert exc_info.value.status == DhadakStatus.PERMISSION_DENIED


@pytest.mark.unit
def test_session_streams_wrap_timestamps_wipe_and_error_paths() -> None:
    with AudioCaptureSession(
        ring_capacity=0, loopback_source=LoopbackSource.DRIVER_REPORTED_USB_DI
    ) as default_session:
        assert default_session.ring_capacity == DEFAULT_RING_CAPACITY
        assert default_session.sample_rate_hz == NATIVE_SAMPLE_RATE_HZ
        assert default_session.loopback_source == LoopbackSource.DRIVER_REPORTED_USB_DI
        assert default_session.is_active is True

    assert default_session.is_active is False
    assert default_session.is_wiped is True
    # Idempotent post-close calls.
    default_session.stop()
    default_session.revoke_permission()
    default_session.close()
    with pytest.raises(DhadakAudioError) as closed_exc:
        _ = default_session.mic_size
    assert closed_exc.value.status == DhadakStatus.NOT_ACTIVE

    with AudioCaptureSession(ring_capacity=16) as session:
        block = array("f", [float(i) * 0.1 for i in range(10)])
        session.push_mic(block, 0)
        assert session.mic_size == 10
        assert session.is_wiped is False

        with pytest.raises(DhadakAudioError) as dup_exc:
            session.push_mic([0.1, 0.2], 5)
        assert dup_exc.value.status == DhadakStatus.INVALID_ARG

        with pytest.raises(ValueError, match="start_timestamp_frame"):
            session.push_mic([0.1], 2**64)

        with pytest.raises(DhadakAudioError) as full_exc:
            session.push_mic([0.5] * 8, 10)
        assert full_exc.value.status == DhadakStatus.BUFFER_FULL
        assert session.dropped_mic == 8

        with pytest.raises(DhadakAudioError) as zero_pop:
            session.pop_mic(0)
        assert zero_pop.value.status == DhadakStatus.INVALID_ARG

        popped, ts = session.pop_mic(16)
        assert ts == 0 and popped == block

        # Push across the capacity-16 wrap boundary and verify payload + timestamp order.
        wrap_mic = array("f", [float(i) * -0.25 for i in range(12)])
        session.push_mic(wrap_mic, 10)
        assert session.mic_size == 12
        popped_wrap, wrap_ts = session.pop_mic(12)
        assert wrap_ts == 10 and popped_wrap == wrap_mic

        with pytest.raises(DhadakAudioError) as empty_exc:
            session.pop_mic(4)
        assert empty_exc.value.status == DhadakStatus.BUFFER_EMPTY

        # Separate RB_REF stream with timestamp gap split, wrap-around, and FULL tracking.
        ref_part_a = array("f", [0.2, 0.3])
        ref_part_b = array("f", [0.4, 0.5])
        session.push_ref(ref_part_a, 0)
        session.push_ref(ref_part_b, 50)
        assert session.ref_size == 4
        with pytest.raises(DhadakAudioError) as ref_full:
            session.push_ref([0.9] * 13, 52)
        assert ref_full.value.status == DhadakStatus.BUFFER_FULL
        assert session.dropped_ref == 13
        ref_a, ts_a = session.pop_ref(8)
        ref_b, ts_b = session.pop_ref(8)
        assert ts_a == 0 and ref_a == ref_part_a
        assert ts_b == 50 and ref_b == ref_part_b
        with pytest.raises(DhadakAudioError) as ref_empty:
            session.pop_ref(4)
        assert ref_empty.value.status == DhadakStatus.BUFFER_EMPTY

        session.revoke_permission()
        assert session.is_active is False
        assert session.is_wiped is True
        with pytest.raises(DhadakAudioError) as revoked_exc:
            session.push_mic([0.1], 100)
        assert revoked_exc.value.status == DhadakStatus.PERMISSION_DENIED

    # Active stop() immediately zero-wipes both buffers and fails subsequent ops with NOT_ACTIVE.
    with AudioCaptureSession(ring_capacity=16) as stop_session:
        stop_session.push_mic([0.25, 0.5], 0)
        stop_session.push_ref([-0.25, -0.5], 0)
        assert stop_session.is_active is True
        assert stop_session.is_wiped is False
        stop_session.stop()
        assert stop_session.is_active is False
        assert stop_session.is_wiped is True
        with pytest.raises(DhadakAudioError) as stopped_push:
            stop_session.push_mic([0.1], 2)
        assert stopped_push.value.status == DhadakStatus.NOT_ACTIVE
        with pytest.raises(DhadakAudioError) as stopped_pop:
            stop_session.pop_ref(2)
        assert stopped_pop.value.status == DhadakStatus.NOT_ACTIVE

    # Exception inside context manager still closes and wipes cleanly.
    with pytest.raises(RuntimeError, match="boom"):
        with AudioCaptureSession(ring_capacity=16) as err_session:
            err_session.push_mic([0.1, 0.2], 0)
            raise RuntimeError("boom")
    assert err_session.is_wiped is True

    # Ensure __del__ cleans up an unclosed session cleanly.
    unclosed = AudioCaptureSession(ring_capacity=16)
    unclosed.__del__()
    assert unclosed.is_active is False
    assert unclosed.is_wiped is True


@pytest.mark.unit
def test_estimate_loopback_offset_ms_unit_and_errors() -> None:
    sr = NATIVE_SAMPLE_RATE_HZ
    ref = array(
        "f",
        [
            math.exp(-5.0 * (i / sr))
            * math.sin(2.0 * math.pi * (200.0 + 1500.0 * (i / sr)) * (i / sr))
            for i in range(4096)
        ],
    )
    delay = 240  # 5.0 ms at 48 kHz
    mic = array("f", [0.0] * delay) + ref[:-delay]
    est = estimate_loopback_offset_ms(ref, mic, sample_rate=sr, max_delay_ms=25.0)
    assert abs(est - 5.0) <= 0.5

    with pytest.raises(DhadakAudioError) as rate_exc:
        estimate_loopback_offset_ms(ref, mic, sample_rate=44_100, max_delay_ms=25.0)
    assert rate_exc.value.status == DhadakStatus.UNSUPPORTED_SAMPLE_RATE

    with pytest.raises(DhadakAudioError) as empty_exc:
        estimate_loopback_offset_ms([], mic)
    assert empty_exc.value.status == DhadakStatus.INVALID_ARG

    with pytest.raises(DhadakAudioError) as short_exc:
        estimate_loopback_offset_ms([0.5], [0.5])
    assert short_exc.value.status == DhadakStatus.INVALID_ARG

    with pytest.raises(DhadakAudioError) as silence_exc:
        estimate_loopback_offset_ms([0.0] * 128, [0.0] * 128)
    assert silence_exc.value.status == DhadakStatus.INVALID_ARG

    with pytest.raises(TypeError, match="sample_rate"):
        estimate_loopback_offset_ms(ref, mic, sample_rate=True)  # type: ignore[arg-type]


@pytest.mark.unit
def test_build_core_pure_helpers(tmp_path: Path) -> None:
    assert build_core.expected_library_name("win32") == "tutorcore.dll"
    assert build_core.expected_library_name("darwin") == "libtutorcore.dylib"
    assert build_core.expected_library_name("linux") == "libtutorcore.so"
    assert build_core.find_test_executable(tmp_path, "win32").name == "tutorcore_tests.exe"
    assert build_core.find_test_executable(tmp_path, "linux").name == "tutorcore_tests"

    assert build_core.resolve_cmake_command(which_fn=lambda _: "/usr/bin/cmake") == [
        "/usr/bin/cmake"
    ]
    assert build_core.resolve_cmake_command(
        which_fn=lambda _: None,
        find_spec_fn=lambda _: object(),
        python_exe="/py",
    ) == ["/py", "-B", "-m", "cmake"]
    with pytest.raises(RuntimeError, match="CMake not found"):
        build_core.resolve_cmake_command(which_fn=lambda _: None, find_spec_fn=lambda _: None)

    win_script = build_core._format_wrapper_script(
        r"C:\Program Files\Python\python.exe", ["-B", "-m", "ziglang", "c++"], is_windows=True
    )
    assert '@echo off\r\n"C:\\Program Files\\Python\\python.exe"' in win_script
    assert win_script.endswith("%*\r\n")

    with pytest.raises(ValueError, match="empty"):
        build_core._format_wrapper_script("", ["-B"], is_windows=True)
    with pytest.raises(ValueError, match="metacharacter"):
        build_core._format_wrapper_script("py&evil", ["-B"], is_windows=True)

    posix_script = build_core._format_wrapper_script(
        "/opt/my python/bin/python3", ["-B", "-m", "ninja"], False
    )
    assert "exec '/opt/my python/bin/python3' -B -m ninja \"$@\"" in posix_script

    wrapper_dir = tmp_path / "wrappers"
    assert build_core.resolve_ninja_executable(
        wrapper_dir, which_fn=lambda _: "/usr/bin/ninja"
    ) == Path("/usr/bin/ninja")

    bin_dir = tmp_path / "ninja_bin"
    bin_dir.mkdir()
    ninja_bin = bin_dir / "ninja.exe"
    ninja_bin.write_bytes(b"exe")
    assert (
        build_core.resolve_ninja_executable(
            wrapper_dir,
            which_fn=lambda _: None,
            import_module_fn=lambda _: SimpleNamespace(BIN_DIR=str(bin_dir)),
            is_windows=True,
        )
        == ninja_bin
    )

    shim = build_core.resolve_ninja_executable(
        wrapper_dir,
        which_fn=lambda _: None,
        import_module_fn=lambda _: SimpleNamespace(BIN_DIR=None),
        is_windows=False,
        python_exe="/usr/bin/python3",
    )
    assert shim.name == "ninja.sh" and shim.is_file()

    empty_bin_dir = tmp_path / "empty_ninja_bin"
    empty_bin_dir.mkdir()
    fallback_shim = build_core.resolve_ninja_executable(
        wrapper_dir,
        which_fn=lambda _: None,
        import_module_fn=lambda _: SimpleNamespace(BIN_DIR=str(empty_bin_dir)),
        is_windows=True,
        python_exe=r"C:\py.exe",
    )
    assert fallback_shim.name == "ninja.cmd" and fallback_shim.is_file()

    def _missing_ninja(_: str) -> object:
        raise ModuleNotFoundError("ninja")

    with pytest.raises(RuntimeError, match="Ninja not found"):
        build_core.resolve_ninja_executable(
            wrapper_dir, which_fn=lambda _: None, import_module_fn=_missing_ninja
        )

    cc, cxx = build_core.write_zig_wrappers(wrapper_dir, python_exe=r"C:\py.exe", is_windows=True)
    assert cc.name == "zig-cc.cmd" and cxx.name == "zig-cxx.cmd"

    assert build_core.detect_compilers(wrapper_dir, explicit_cxx="/opt/g++") == (
        None,
        Path("/opt/g++"),
    )
    assert build_core.detect_compilers(wrapper_dir, env={"CXX": "clang++"}) == (
        None,
        Path("clang++"),
    )
    assert (
        build_core.detect_compilers(
            wrapper_dir, env={}, which_fn=lambda name: "/usr/bin/g++" if name == "g++" else None
        )
        is None
    )
    zig_pair = build_core.detect_compilers(
        wrapper_dir,
        env={},
        which_fn=lambda _: None,
        find_spec_fn=lambda _: object(),
        is_windows=True,
        python_exe=r"C:\py.exe",
    )
    assert zig_pair is not None and zig_pair[0] is not None and zig_pair[1].name == "zig-cxx.cmd"

    with pytest.raises(RuntimeError, match="No C\\+\\+20 compiler"):
        build_core.detect_compilers(
            wrapper_dir, env={}, which_fn=lambda _: None, find_spec_fn=lambda _: None
        )

    cfg = build_core.build_configure_command(
        ["cmake"],
        tmp_path / "core",
        tmp_path / "build",
        Path("/usr/bin/ninja"),
        build_type="RelWithDebInfo",
        sanitizers=True,
        compilers=(Path("/w/cc.sh"), Path("/w/cxx.sh")),
    )
    assert "-G" in cfg and "Ninja" in cfg
    assert "-DCMAKE_MAKE_PROGRAM=/usr/bin/ninja" in cfg
    assert "-DDHADAK_ENABLE_SANITIZERS=ON" in cfg
    assert "-DCMAKE_C_COMPILER=/w/cc.sh" in cfg
    assert "-DCMAKE_CXX_COMPILER=/w/cxx.sh" in cfg
    cfg_cxx_only = build_core.build_configure_command(
        ["cmake"],
        tmp_path / "core",
        tmp_path / "build",
        Path("/usr/bin/ninja"),
        compilers=(None, Path("/opt/g++")),
    )
    assert "-DCMAKE_C_COMPILER=" not in " ".join(cfg_cxx_only)
    assert "-DCMAKE_CXX_COMPILER=/opt/g++" in cfg_cxx_only
    assert "-DDHADAK_ENABLE_SANITIZERS=OFF" in cfg_cxx_only

    assert build_core.build_compile_command(["cmake"], tmp_path / "build") == [
        "cmake",
        "--build",
        (tmp_path / "build").as_posix(),
    ]


@pytest.mark.unit
def test_build_core_main_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build_dir = tmp_path / "build" / "tutorcore"
    build_dir.mkdir(parents=True)
    test_exe = build_core.find_test_executable(build_dir)
    test_exe.write_bytes(b"exe")

    with (
        patch.object(build_core, "resolve_cmake_command", return_value=["cmake"]),
        patch.object(build_core, "resolve_ninja_executable", return_value=Path("/usr/bin/ninja")),
        patch.object(build_core, "detect_compilers", return_value=None),
        patch.object(
            build_core.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
        ) as mock_run,
    ):
        assert build_core.main(["--repo-root", str(tmp_path)]) == 0
    assert mock_run.call_count == 3
    assert "[dhadak-core]" in capsys.readouterr().out

    # Toolchain error fails closed.
    with patch.object(build_core, "resolve_cmake_command", side_effect=RuntimeError("no cmake")):
        assert build_core.main(["--repo-root", str(tmp_path)]) == 1
    assert "no cmake" in capsys.readouterr().err

    # Configure failure stops early.
    with (
        patch.object(build_core, "resolve_cmake_command", return_value=["cmake"]),
        patch.object(build_core, "resolve_ninja_executable", return_value=Path("/usr/bin/ninja")),
        patch.object(build_core, "detect_compilers", return_value=None),
        patch.object(build_core.subprocess, "run", return_value=subprocess.CompletedProcess([], 3)),
    ):
        assert build_core.main(["--repo-root", str(tmp_path), "--sanitizers"]) == 3

    # Missing test executable fails closed.
    test_exe.unlink()
    with (
        patch.object(build_core, "resolve_cmake_command", return_value=["cmake"]),
        patch.object(build_core, "resolve_ninja_executable", return_value=Path("/usr/bin/ninja")),
        patch.object(build_core, "detect_compilers", return_value=None),
        patch.object(build_core.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)),
    ):
        assert build_core.main(["--repo-root", str(tmp_path)]) == 1
    assert "test executable missing" in capsys.readouterr().err

    # Test executable failure propagates exit code.
    test_exe.write_bytes(b"exe")
    with (
        patch.object(build_core, "resolve_cmake_command", return_value=["cmake"]),
        patch.object(build_core, "resolve_ninja_executable", return_value=Path("/usr/bin/ninja")),
        patch.object(build_core, "detect_compilers", return_value=None),
        patch.object(
            build_core.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0),
                subprocess.CompletedProcess([], 0),
                subprocess.CompletedProcess([], 2),
            ],
        ),
    ):
        assert build_core.main(["--repo-root", str(tmp_path)]) == 2

    # --skip-tests succeeds even without test executable.
    test_exe.unlink()
    with (
        patch.object(build_core, "resolve_cmake_command", return_value=["cmake"]),
        patch.object(build_core, "resolve_ninja_executable", return_value=Path("/usr/bin/ninja")),
        patch.object(build_core, "detect_compilers", return_value=None),
        patch.object(
            build_core.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
        ) as mock_skip,
    ):
        assert build_core.main(["--repo-root", str(tmp_path), "--skip-tests"]) == 0
    assert mock_skip.call_count == 2
