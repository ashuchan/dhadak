"""ADR-0001 Appendix G metadata-only local feedback logger.

Pure Python 3.11+ stdlib only. Never stores raw audio, PII, free text, timestamps,
or client metadata. Requires an explicit `feedback_dir` on `FeedbackLogger` and
enforces <= 5 entries per session atomically under lock. Stage 1 defers the
Appendix G 30-day local retention TTL pruner to Stage 2 (no timestamps are stored
inside feedback entries).
"""

from __future__ import annotations

import json
import math
import os
import secrets
import stat
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dhadak.diagnosis_aggregator import FaultKind
from dhadak.dsp import AbstainReason
from dhadak.instrument_profile import _require_strict_int
from dhadak.tab_json_license import require_tab_id
from dhadak.telemetry_schema import _check_exact_keys, _require_str_choice

MAX_FEEDBACK_PER_SESSION = 5
FEEDBACK_KEYS = frozenset(
    {"exercise_id", "bar_index", "fault_enum", "profile_id", "snr_bucket", "abstain_enum"}
)
ALLOWED_FAULT_ENUMS = frozenset(fault.name for fault in FaultKind)
ALLOWED_ABSTAIN_ENUMS = frozenset(reason.name for reason in AbstainReason)
SNR_BUCKETS = frozenset({"silent", "low", "fair", "good", "unknown"})

_UINT32_MAX = 0xFFFF_FFFF
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    # os.path.isjunction was added in Python 3.12; fall back to lstat reparse-point check on 3.11.
    is_junction = getattr(os.path, "isjunction", None)
    if callable(is_junction):
        return bool(is_junction(path))
    if os.name == "nt":
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        try:
            attrs = getattr(os.lstat(path), "st_file_attributes", 0)
        except FileNotFoundError:
            return False
        return bool(attrs & reparse_flag)
    return False


def _assert_no_link_ancestors(path: Path) -> None:
    if "\x00" in str(path):
        raise ValueError("feedback path must not contain NUL bytes")
    current = path.absolute()
    while True:
        if _is_link_or_junction(current):
            raise ValueError(f"feedback path must not traverse symlinks or junctions: {current}")
        parent = current.parent
        if parent == current:
            break
        current = parent


def resolve_default_feedback_dir() -> Path:
    """Resolve the CLI default feedback directory strictly outside the repository root."""
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if not local_app_data or "\x00" in local_app_data or not os.path.isabs(local_app_data):
            raise ValueError(
                "LOCALAPPDATA must be set to an absolute path without NUL bytes on Windows"
            )
        candidate = Path(local_app_data) / "dhadak" / "feedback"
    else:
        candidate = Path.home() / ".local" / "state" / "dhadak" / "feedback"

    _assert_no_link_ancestors(candidate)
    resolved = candidate.resolve(strict=False)
    repo_resolved = _DEFAULT_REPO_ROOT.resolve(strict=False)
    if resolved.is_relative_to(repo_resolved):
        raise ValueError(f"default feedback directory must lie outside repo root: {resolved}")
    return candidate


def bucket_snr_db(
    snr_db: float | None,
    *,
    abstain_reason: AbstainReason = AbstainReason.NONE,
) -> str:
    """Map an SNR estimate (dB) and abstention code to a coarse Appendix G bucket."""
    if abstain_reason == AbstainReason.SILENT:
        return "silent"
    # core/src/strum_scorer.cpp:295-305 short-circuits CLIPPING with zero-initialized snr_db=0.0.
    if abstain_reason == AbstainReason.CLIPPING:
        return "unknown"
    if snr_db is None or isinstance(snr_db, bool) or not isinstance(snr_db, (int, float)):
        return "unknown"
    value = float(snr_db)
    if not math.isfinite(value):
        return "unknown"
    if value < 0.0:
        return "low"
    if value < 12.0:
        return "fair"
    return "good"


@dataclass(frozen=True)
class FeedbackEntry:
    """Immutable 6-key ADR-0001 Appendix G feedback record (zero audio, zero PII)."""

    exercise_id: str
    bar_index: int
    fault_enum: str
    profile_id: str
    snr_bucket: str
    abstain_enum: str

    def __post_init__(self) -> None:
        # require_tab_id rejects '.', '..', and trailing dots that _require_profile_id permits.
        exercise_id = require_tab_id(self.exercise_id, "exercise_id")
        profile_id = require_tab_id(self.profile_id, "profile_id")
        bar_index = _require_strict_int(self.bar_index, "bar_index", 0, _UINT32_MAX)
        fault_enum = _require_str_choice(self.fault_enum, "fault_enum", ALLOWED_FAULT_ENUMS)
        snr_bucket = _require_str_choice(self.snr_bucket, "snr_bucket", SNR_BUCKETS)
        abstain_enum = _require_str_choice(self.abstain_enum, "abstain_enum", ALLOWED_ABSTAIN_ENUMS)

        object.__setattr__(self, "exercise_id", exercise_id)
        object.__setattr__(self, "profile_id", profile_id)
        object.__setattr__(self, "bar_index", bar_index)
        object.__setattr__(self, "fault_enum", fault_enum)
        object.__setattr__(self, "snr_bucket", snr_bucket)
        object.__setattr__(self, "abstain_enum", abstain_enum)

    def to_dict(self) -> dict[str, Any]:
        """Serialize strictly the 6 allowlisted Appendix G keys."""
        return {
            "exercise_id": self.exercise_id,
            "bar_index": self.bar_index,
            "fault_enum": self.fault_enum,
            "profile_id": self.profile_id,
            "snr_bucket": self.snr_bucket,
            "abstain_enum": self.abstain_enum,
        }


def validate_feedback_entry(mapping: Mapping[str, Any]) -> FeedbackEntry:
    """Validate an untrusted mapping against the exact 6-key Appendix G schema."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"feedback entry must be a Mapping, got {type(mapping).__name__}")
    _check_exact_keys(mapping, FEEDBACK_KEYS, "feedback entry")
    return FeedbackEntry(
        exercise_id=mapping["exercise_id"],
        bar_index=mapping["bar_index"],
        fault_enum=mapping["fault_enum"],
        profile_id=mapping["profile_id"],
        snr_bucket=mapping["snr_bucket"],
        abstain_enum=mapping["abstain_enum"],
    )


def _atomic_write_json(
    feedback_dir: Path, target_path: Path, payload: list[dict[str, Any]]
) -> None:
    _assert_no_link_ancestors(feedback_dir)
    feedback_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _is_link_or_junction(feedback_dir):
        raise ValueError(f"feedback_dir must not be a symlink or junction: {feedback_dir}")
    if _is_link_or_junction(target_path):
        raise ValueError(f"feedback target must not be a symlink or junction: {target_path}")
    dir_resolved = feedback_dir.resolve(strict=True)
    if target_path.resolve(strict=False).parent != dir_resolved:
        raise ValueError(f"feedback target escapes feedback_dir: {target_path}")

    tmp_name = f".tmp_{secrets.token_hex(6)}.json"
    tmp_path = feedback_dir / tmp_name
    # O_NOFOLLOW is POSIX-only; Windows relies on the _is_link_or_junction guards above/below.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    use_dir_fd = (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and os.open in os.supports_dir_fd
        and os.replace in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
    )
    dir_fd: int | None = None
    try:
        if use_dir_fd:
            dir_fd = os.open(str(dir_resolved), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
        else:
            # Open before inner try so an O_EXCL failure never unlinks a file we did not create.
            fd = os.open(str(tmp_path), flags, 0o600)
    except Exception:
        if dir_fd is not None:
            os.close(dir_fd)
        raise
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, allow_nan=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if _is_link_or_junction(target_path):
            raise ValueError(f"feedback target became a symlink or junction: {target_path}")
        if dir_fd is not None:
            os.replace(tmp_name, target_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        else:
            os.replace(tmp_path, target_path)
    except Exception:
        if dir_fd is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
        else:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


class FeedbackLogger:
    """Thread-safe, lazily created, <= 5/session metadata-only feedback JSON writer.

    Assumes one logger instance per `(feedback_dir, session_id)`.
    """

    def __init__(
        self,
        feedback_dir: Path,
        *,
        session_id: str,
        max_entries: int = MAX_FEEDBACK_PER_SESSION,
    ) -> None:
        if not isinstance(feedback_dir, Path):
            raise TypeError(f"feedback_dir must be a Path, got {type(feedback_dir).__name__}")
        _assert_no_link_ancestors(feedback_dir)
        self._feedback_dir = feedback_dir.absolute()
        self._session_id = require_tab_id(session_id, "session_id")
        self._max_entries = _require_strict_int(
            max_entries, "max_entries", 1, MAX_FEEDBACK_PER_SESSION
        )
        self._target_path = self._feedback_dir / f"feedback_{self._session_id}.json"
        self._entries: list[FeedbackEntry] = []
        self._lock = threading.Lock()

    @property
    def feedback_dir(self) -> Path:
        return self._feedback_dir

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def target_path(self) -> Path:
        return self._target_path

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._max_entries - len(self._entries)

    def record(self, entry: FeedbackEntry | Mapping[str, Any]) -> FeedbackEntry:
        """Validate and atomically append one Appendix G entry up to `max_entries`."""
        validated = validate_feedback_entry(
            entry.to_dict() if isinstance(entry, FeedbackEntry) else entry
        )
        with self._lock:
            if len(self._entries) >= self._max_entries:
                raise ValueError(
                    f"session feedback cap reached ({self._max_entries}/{self._max_entries}) "
                    f"for session_id={self._session_id!r}"
                )
            if not self._entries and self._target_path.exists():
                raise ValueError(f"feedback session file already exists: {self._target_path.name}")
            next_entries = [*self._entries, validated]
            _atomic_write_json(
                self._feedback_dir,
                self._target_path,
                [item.to_dict() for item in next_entries],
            )
            self._entries = next_entries
        return validated


__all__ = [
    "ALLOWED_ABSTAIN_ENUMS",
    "ALLOWED_FAULT_ENUMS",
    "FEEDBACK_KEYS",
    "FeedbackEntry",
    "FeedbackLogger",
    "MAX_FEEDBACK_PER_SESSION",
    "SNR_BUCKETS",
    "bucket_snr_db",
    "resolve_default_feedback_dir",
    "validate_feedback_entry",
]
