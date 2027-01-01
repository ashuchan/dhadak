"""Thin typed ctypes facade over the C++20 libtutorcore audio capture library.

Strictly in-memory: never writes raw PCM audio to disk.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from array import array
from collections.abc import Mapping, Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any

NATIVE_SAMPLE_RATE_HZ = 48_000
DEFAULT_RING_CAPACITY = 65_536
MAX_RING_CAPACITY = 16 * 1024 * 1024
_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


class DhadakStatus(IntEnum):
    """Status codes returned by the tutorcore C ABI."""

    OK = 0
    INVALID_ARG = 1
    UNSUPPORTED_SAMPLE_RATE = 2
    PERMISSION_DENIED = 3
    BUFFER_FULL = 4
    BUFFER_EMPTY = 5
    NOT_ACTIVE = 6
    INTERNAL_ERROR = 7


class LoopbackSource(IntEnum):
    """Reference loopback latency calibration source."""

    CHIRP_SAFE_DB = 0
    DRIVER_REPORTED_USB_DI = 1
    OS_LATENCY_FALLBACK = 2


class DhadakAudioError(RuntimeError):
    """Raised when a tutorcore C ABI call returns a non-OK status."""

    def __init__(self, status: DhadakStatus, message: str) -> None:
        self.status = status
        super().__init__(f"{status.name} ({int(status)}): {message}")


def _library_filename(platform_name: str | None = None) -> str:
    plat = (sys.platform if platform_name is None else platform_name).lower()
    if plat.startswith("win"):
        return "tutorcore.dll"
    if plat == "darwin":
        return "libtutorcore.dylib"
    return "libtutorcore.so"


def resolve_tutorcore_path(
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the built tutorcore shared library path, failing closed on bad env overrides."""
    active_env = os.environ if env is None else env
    override = active_env.get("DHADAK_TUTORCORE_PATH", "").strip()
    if override:
        override_path = Path(override)
        if not override_path.is_file():
            raise FileNotFoundError(
                f"DHADAK_TUTORCORE_PATH points to a missing library: {override_path}"
            )
        return override_path

    root = _DEFAULT_REPO_ROOT if repo_root is None else repo_root
    lib_name = _library_filename()
    candidates = (root / "build" / "tutorcore" / lib_name, root / "build" / lib_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"tutorcore shared library not found (searched: {searched}). "
        "Build it with `python -B scripts/build_core.py`."
    )


def _validate_uint(value: int, name: str, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if value < 0 or value > max_value:
        raise ValueError(f"{name} must be in [0, {max_value}], got {value}")
    return value


def _validate_permission_granted(value: bool) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"permission_granted must be a bool, got {type(value).__name__}")
    return value


def _validate_loopback_source(source: LoopbackSource | int) -> LoopbackSource:
    if isinstance(source, bool):
        raise TypeError("loopback_source must not be a bool")
    return LoopbackSource(source)


def _validate_max_delay_ms(max_delay_ms: float) -> float:
    if isinstance(max_delay_ms, bool) or not isinstance(max_delay_ms, (int, float)):
        raise TypeError(
            f"max_delay_ms must be a finite positive number, got {type(max_delay_ms).__name__}"
        )
    delay = float(max_delay_ms)
    if not math.isfinite(delay) or delay <= 0.0:
        raise ValueError(f"max_delay_ms must be finite and > 0, got {max_delay_ms}")
    return delay


def _to_c_float_buffer(samples: array | Sequence[float]) -> tuple[Any, Any, int]:
    """Convert float samples into a ctypes float array view without Python stack unpacking."""
    if isinstance(samples, (str, bytes, bytearray)):
        raise TypeError(f"samples must be a float array or sequence, got {type(samples).__name__}")
    if isinstance(samples, array):
        if samples.typecode != "f":
            raise TypeError(f"array samples must have typecode 'f', got {samples.typecode!r}")
        count = len(samples)
        if count == 0:
            return (None, None, 0)
        c_buf = (ctypes.c_float * count).from_buffer(samples)
        return (c_buf, samples, count)

    buf = array("f", samples)
    count = len(buf)
    if count == 0:
        return (None, None, 0)
    c_buf = (ctypes.c_float * count).from_buffer(buf)
    return (c_buf, buf, count)


class _TutorcoreLibrary:
    """Typed ctypes binding wrapper for a loaded tutorcore shared library."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lib = ctypes.CDLL(str(path))
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        c_void_p = ctypes.c_void_p
        c_void_pp = ctypes.POINTER(c_void_p)
        c_float_p = ctypes.POINTER(ctypes.c_float)
        c_size_p = ctypes.POINTER(ctypes.c_size_t)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_double_p = ctypes.POINTER(ctypes.c_double)

        lib = self.lib
        lib.dhadak_session_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_int,
            c_void_pp,
        ]
        lib.dhadak_session_create.restype = ctypes.c_int

        lib.dhadak_session_stop.argtypes = [c_void_p]
        lib.dhadak_session_stop.restype = ctypes.c_int
        lib.dhadak_session_revoke_permission.argtypes = [c_void_p]
        lib.dhadak_session_revoke_permission.restype = ctypes.c_int
        lib.dhadak_session_destroy.argtypes = [c_void_p]
        lib.dhadak_session_destroy.restype = None

        for stream in ("mic", "ref"):
            push_fn = getattr(lib, f"dhadak_session_push_{stream}")
            push_fn.argtypes = [c_void_p, c_float_p, ctypes.c_size_t, ctypes.c_uint64]
            push_fn.restype = ctypes.c_int

            pop_fn = getattr(lib, f"dhadak_session_pop_{stream}")
            pop_fn.argtypes = [c_void_p, c_float_p, ctypes.c_size_t, c_u64_p, c_size_p]
            pop_fn.restype = ctypes.c_int

        lib.dhadak_session_mic_size.argtypes = [c_void_p]
        lib.dhadak_session_mic_size.restype = ctypes.c_size_t
        lib.dhadak_session_ref_size.argtypes = [c_void_p]
        lib.dhadak_session_ref_size.restype = ctypes.c_size_t
        lib.dhadak_session_capacity.argtypes = [c_void_p]
        lib.dhadak_session_capacity.restype = ctypes.c_size_t
        lib.dhadak_session_dropped_mic.argtypes = [c_void_p]
        lib.dhadak_session_dropped_mic.restype = ctypes.c_uint64
        lib.dhadak_session_dropped_ref.argtypes = [c_void_p]
        lib.dhadak_session_dropped_ref.restype = ctypes.c_uint64
        lib.dhadak_session_sample_rate_hz.argtypes = [c_void_p]
        lib.dhadak_session_sample_rate_hz.restype = ctypes.c_uint32
        lib.dhadak_session_loopback_source.argtypes = [c_void_p]
        lib.dhadak_session_loopback_source.restype = ctypes.c_int
        lib.dhadak_session_is_active.argtypes = [c_void_p]
        lib.dhadak_session_is_active.restype = ctypes.c_int
        lib.dhadak_session_is_wiped.argtypes = [c_void_p]
        lib.dhadak_session_is_wiped.restype = ctypes.c_int

        lib.dhadak_estimate_loopback_offset_ms.argtypes = [
            c_float_p,
            ctypes.c_size_t,
            c_float_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_double,
            c_double_p,
        ]
        lib.dhadak_estimate_loopback_offset_ms.restype = ctypes.c_int

        lib.dhadak_status_message.argtypes = [ctypes.c_int]
        lib.dhadak_status_message.restype = ctypes.c_char_p

    def check_status(self, code: int, context: str = "") -> None:
        status = DhadakStatus(code)
        if status == DhadakStatus.OK:
            return
        raw_msg = self.lib.dhadak_status_message(code)
        message = raw_msg.decode("utf-8", errors="replace") if raw_msg else status.name
        if context:
            message = f"{message} [{context}]"
        raise DhadakAudioError(status, message)


_LIBRARY_CACHE: dict[Path, _TutorcoreLibrary] = {}


def _load_library(library_path: Path | None = None) -> _TutorcoreLibrary:
    path = (resolve_tutorcore_path() if library_path is None else Path(library_path)).resolve()
    cached = _LIBRARY_CACHE.get(path)
    if cached is not None:
        return cached
    loaded = _TutorcoreLibrary(path)
    _LIBRARY_CACHE[path] = loaded
    return loaded


class AudioCaptureSession:
    """In-memory 48 kHz dual lock-free SPSC capture session backed by libtutorcore.

    Context-manager exit guarantees stop, zero-wipe of both RB_MIC and RB_REF buffers,
    and native handle destruction. `pop_mic()` and `pop_ref()` raise
    `DhadakAudioError(DhadakStatus.BUFFER_EMPTY)` when the target ring buffer is empty.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = NATIVE_SAMPLE_RATE_HZ,
        ring_capacity: int = DEFAULT_RING_CAPACITY,
        loopback_source: LoopbackSource | int = LoopbackSource.CHIRP_SAFE_DB,
        permission_granted: bool = True,
        library_path: Path | None = None,
    ) -> None:
        sr = _validate_uint(sample_rate_hz, "sample_rate_hz", _UINT32_MAX)
        cap = _validate_uint(ring_capacity, "ring_capacity", MAX_RING_CAPACITY)
        source = _validate_loopback_source(loopback_source)
        granted = _validate_permission_granted(permission_granted)

        self._core = _load_library(library_path)
        self._handle: ctypes.c_void_p | None = None
        handle = ctypes.c_void_p()
        code = self._core.lib.dhadak_session_create(
            sr,
            cap,
            int(source),
            1 if granted else 0,
            ctypes.byref(handle),
        )
        self._core.check_status(
            code,
            context=f"dhadak_session_create(sample_rate_hz={sr}, ring_capacity={cap})",
        )
        self._handle = handle
        self._destroyed = False

    def __enter__(self) -> AudioCaptureSession:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        destroyed = getattr(self, "_destroyed", True)
        core = getattr(self, "_core", None)
        if handle is not None and not destroyed and core is not None:
            core.lib.dhadak_session_destroy(handle)
            self._handle = None
            self._destroyed = True

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or self._destroyed:
            raise DhadakAudioError(DhadakStatus.NOT_ACTIVE, "capture session has been closed")
        return self._handle

    def _push(
        self,
        fn: Any,
        op_name: str,
        samples: array | Sequence[float],
        start_timestamp_frame: int,
    ) -> None:
        handle = self._require_handle()
        ts = _validate_uint(start_timestamp_frame, "start_timestamp_frame", _UINT64_MAX)
        # Keep `_owner` bound for the C call so `c_buf` never outlives a temporary array('f').
        c_buf, _owner, count = _to_c_float_buffer(samples)
        code = fn(handle, c_buf, count, ts)
        self._core.check_status(code, context=f"{op_name}(count={count}, start_ts={ts})")

    def _pop(self, fn: Any, op_name: str, max_count: int) -> tuple[array, int]:
        """Pop contiguous samples from one ring buffer.

        Raises `DhadakAudioError(DhadakStatus.BUFFER_EMPTY)` when the buffer is empty.
        """
        handle = self._require_handle()
        limit = _validate_uint(max_count, "max_count", MAX_RING_CAPACITY)
        if limit == 0:
            code = fn(handle, None, 0, None, None)
            self._core.check_status(code, context=f"{op_name}(max_count=0)")
        out = array("f", [0.0]) * limit
        c_out = (ctypes.c_float * limit).from_buffer(out)
        first_ts = ctypes.c_uint64(0)
        popped = ctypes.c_size_t(0)
        code = fn(handle, c_out, limit, ctypes.byref(first_ts), ctypes.byref(popped))
        self._core.check_status(code, context=f"{op_name}(max_count={limit})")
        count = int(popped.value)
        # Release the ctypes buffer export before shrinking `out`, or CPython raises BufferError.
        del c_out
        if count < limit:
            del out[count:]
        return out, int(first_ts.value)

    def push_mic(self, samples: array | Sequence[float], start_timestamp_frame: int) -> None:
        """Push a contiguous block of float32 microphone samples into RB_MIC."""
        self._push(
            self._core.lib.dhadak_session_push_mic,
            "push_mic",
            samples,
            start_timestamp_frame,
        )

    def pop_mic(self, max_count: int) -> tuple[array, int]:
        """Pop a gap-free contiguous block from RB_MIC; raises BUFFER_EMPTY if empty."""
        return self._pop(self._core.lib.dhadak_session_pop_mic, "pop_mic", max_count)

    def push_ref(self, samples: array | Sequence[float], start_timestamp_frame: int) -> None:
        """Push a contiguous block of float32 render-reference samples into RB_REF."""
        self._push(
            self._core.lib.dhadak_session_push_ref,
            "push_ref",
            samples,
            start_timestamp_frame,
        )

    def pop_ref(self, max_count: int) -> tuple[array, int]:
        """Pop a gap-free contiguous block from RB_REF; raises BUFFER_EMPTY if empty."""
        return self._pop(self._core.lib.dhadak_session_pop_ref, "pop_ref", max_count)

    def stop(self) -> None:
        """Stop the session and immediately zero-wipe both RB_MIC and RB_REF."""
        if self._handle is None or self._destroyed:
            return
        self._core.check_status(self._core.lib.dhadak_session_stop(self._handle), context="stop")

    def revoke_permission(self) -> None:
        """Revoke mic permission, zero-wipe both buffers, and fail closed on future ops."""
        if self._handle is None or self._destroyed:
            return
        self._core.check_status(
            self._core.lib.dhadak_session_revoke_permission(self._handle),
            context="revoke_permission",
        )

    def close(self) -> None:
        """Idempotently stop, zero-wipe, and destroy the underlying native session."""
        if self._handle is None or self._destroyed:
            return
        try:
            self._core.lib.dhadak_session_stop(self._handle)
        finally:
            self._core.lib.dhadak_session_destroy(self._handle)
            self._handle = None
            self._destroyed = True

    @property
    def sample_rate_hz(self) -> int:
        return int(self._core.lib.dhadak_session_sample_rate_hz(self._require_handle()))

    @property
    def loopback_source(self) -> LoopbackSource:
        return LoopbackSource(self._core.lib.dhadak_session_loopback_source(self._require_handle()))

    @property
    def ring_capacity(self) -> int:
        return int(self._core.lib.dhadak_session_capacity(self._require_handle()))

    @property
    def is_active(self) -> bool:
        if self._handle is None or self._destroyed:
            return False
        return bool(self._core.lib.dhadak_session_is_active(self._handle))

    @property
    def is_wiped(self) -> bool:
        if self._handle is None or self._destroyed:
            return True
        return bool(self._core.lib.dhadak_session_is_wiped(self._handle))

    @property
    def mic_size(self) -> int:
        return int(self._core.lib.dhadak_session_mic_size(self._require_handle()))

    @property
    def ref_size(self) -> int:
        return int(self._core.lib.dhadak_session_ref_size(self._require_handle()))

    @property
    def dropped_mic(self) -> int:
        return int(self._core.lib.dhadak_session_dropped_mic(self._require_handle()))

    @property
    def dropped_ref(self) -> int:
        return int(self._core.lib.dhadak_session_dropped_ref(self._require_handle()))


def estimate_loopback_offset_ms(
    ref_samples: array | Sequence[float],
    mic_samples: array | Sequence[float],
    sample_rate: int = NATIVE_SAMPLE_RATE_HZ,
    max_delay_ms: float = 300.0,
    *,
    library_path: Path | None = None,
) -> float:
    """Estimate loopback delay (ms) between render reference and captured mic audio."""
    sr = _validate_uint(sample_rate, "sample_rate", _UINT32_MAX)
    delay_limit = _validate_max_delay_ms(max_delay_ms)
    # Keep `_ref_owner` / `_mic_owner` alive across the C call so the buffer views stay valid.
    ref_buf, _ref_owner, ref_count = _to_c_float_buffer(ref_samples)
    mic_buf, _mic_owner, mic_count = _to_c_float_buffer(mic_samples)

    core = _load_library(library_path)
    out_ms = ctypes.c_double(0.0)
    code = core.lib.dhadak_estimate_loopback_offset_ms(
        ref_buf,
        ref_count,
        mic_buf,
        mic_count,
        sr,
        delay_limit,
        ctypes.byref(out_ms),
    )
    core.check_status(
        code,
        context=f"estimate_loopback_offset_ms(ref={ref_count}, mic={mic_count}, sr={sr})",
    )
    return float(out_ms.value)
