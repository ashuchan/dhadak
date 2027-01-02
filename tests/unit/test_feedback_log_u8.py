"""Unit tests for U8 ADR-0001 Appendix G metadata-only feedback logger."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from dhadak.dsp import AbstainReason
from dhadak.feedback_log import (
    FEEDBACK_KEYS,
    MAX_FEEDBACK_PER_SESSION,
    FeedbackEntry,
    FeedbackLogger,
    bucket_snr_db,
    resolve_default_feedback_dir,
    validate_feedback_entry,
)
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "exercise_id": "guitar_open_em_g_intro",
        "bar_index": 0,
        "fault_enum": "NONE",
        "profile_id": "guitar_steel_standard",
        "snr_bucket": "good",
        "abstain_enum": "NONE",
    }
    data.update(overrides)
    return data


@pytest.mark.unit
def test_bucket_snr_db_edges_including_silent_and_clipping() -> None:
    assert bucket_snr_db(20.0, abstain_reason=AbstainReason.SILENT) == "silent"
    assert bucket_snr_db(0.0, abstain_reason=AbstainReason.CLIPPING) == "unknown"
    assert bucket_snr_db(None) == "unknown"
    assert bucket_snr_db(True) == "unknown"  # type: ignore[arg-type]
    assert bucket_snr_db("bad") == "unknown"  # type: ignore[arg-type]
    assert bucket_snr_db(float("nan")) == "unknown"
    assert bucket_snr_db(float("inf")) == "unknown"
    assert bucket_snr_db(-3.0) == "low"
    assert bucket_snr_db(0.0) == "fair"
    assert bucket_snr_db(11.99) == "fair"
    assert bucket_snr_db(12.0) == "good"


@pytest.mark.unit
def test_validate_feedback_entry_strict_schema_and_allowlists() -> None:
    entry = validate_feedback_entry(_sample_dict())
    assert set(entry.to_dict().keys()) == FEEDBACK_KEYS
    assert entry.bar_index == 0

    with pytest.raises(TypeError):
        validate_feedback_entry(["not", "a", "mapping"])  # type: ignore[arg-type]

    # Extra audio/free-text PII keys must be rejected.
    with pytest.raises(ValueError, match="extra"):
        validate_feedback_entry(_sample_dict(audio_b64="AAAA"))
    with pytest.raises(ValueError, match="extra"):
        validate_feedback_entry(_sample_dict(user_email="kid@example.com"))
    with pytest.raises(ValueError, match="missing"):
        bad = _sample_dict()
        del bad["abstain_enum"]
        validate_feedback_entry(bad)

    # Reject '.', '..', and trailing dots on profile_id via require_tab_id.
    for bad_pid in (".", "..", "guitar_steel."):
        with pytest.raises(ValueError):
            validate_feedback_entry(_sample_dict(profile_id=bad_pid))

    # Reject bool-as-int, negative bar_index, unknown enums, and control chars.
    with pytest.raises(TypeError):
        validate_feedback_entry(_sample_dict(bar_index=True))
    with pytest.raises(ValueError):
        validate_feedback_entry(_sample_dict(bar_index=-1))
    with pytest.raises(ValueError):
        validate_feedback_entry(_sample_dict(fault_enum="UNKNOWN_FAULT"))
    with pytest.raises(ValueError):
        validate_feedback_entry(_sample_dict(snr_bucket="loud"))
    with pytest.raises(ValueError):
        validate_feedback_entry(_sample_dict(abstain_enum="NO_SUCH_REASON"))
    with pytest.raises(ValueError):
        validate_feedback_entry(_sample_dict(exercise_id="bad\x00id"))


@pytest.mark.unit
def test_feedback_logger_lazy_creation_cap_and_atomic_write(tmp_path: Path) -> None:
    fb_dir = tmp_path / "feedback"
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        logger = FeedbackLogger(fb_dir, session_id="s_test_01")
        assert logger.feedback_dir == fb_dir.absolute()
        assert logger.session_id == "s_test_01"
        assert logger.max_entries == MAX_FEEDBACK_PER_SESSION
        assert logger.count == 0
        assert logger.remaining == 5
        assert not logger.target_path.exists()

        for bar in range(MAX_FEEDBACK_PER_SESSION):
            recorded = logger.record(FeedbackEntry(**_sample_dict(bar_index=bar)))
            assert recorded.bar_index == bar
        assert logger.count == 5
        assert logger.remaining == 0

        with pytest.raises(ValueError, match="cap reached"):
            logger.record(_sample_dict(bar_index=5))

        raw = json.loads(logger.target_path.read_text(encoding="utf-8"))
        assert len(raw) == 5
        for item in raw:
            assert set(item.keys()) == FEEDBACK_KEYS
        assert list(fb_dir.glob(".tmp_*")) == []


@pytest.mark.unit
def test_feedback_logger_concurrent_cap_enforcement(tmp_path: Path) -> None:
    logger = FeedbackLogger(tmp_path / "conc", session_id="s_conc")
    errors: list[Exception] = []
    successes: list[FeedbackEntry] = []
    lock = threading.Lock()

    def _worker(idx: int) -> None:
        try:
            entry = logger.record(_sample_dict(bar_index=idx))
            with lock:
                successes.append(entry)
        except ValueError as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(successes) == MAX_FEEDBACK_PER_SESSION
    assert len(errors) == 5
    assert logger.count == MAX_FEEDBACK_PER_SESSION


@pytest.mark.unit
def test_feedback_logger_validation_and_link_junction_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(TypeError):
        FeedbackLogger("not-a-path", session_id="s_ok")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NUL"):
        FeedbackLogger(tmp_path / "bad\x00dir", session_id="s_ok")
    with pytest.raises(ValueError):
        FeedbackLogger(tmp_path / "fb", session_id="../escape")
    for bad_max in (0, -1, True, 6):
        with pytest.raises((TypeError, ValueError)):
            FeedbackLogger(tmp_path / "fb", session_id="s_ok", max_entries=bad_max)  # type: ignore[arg-type]

    # Simulate symlink/junction rejection cleanly without requiring Windows admin privileges.
    real_dir = tmp_path / "junction_like"
    real_dir.mkdir()
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == real_dir)
    with pytest.raises(ValueError, match="symlinks or junctions"):
        FeedbackLogger(real_dir, session_id="s_sym")

    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    real_dir_str = os.fspath(real_dir)
    monkeypatch.setattr(
        os.path, "isjunction", lambda p: os.fspath(p) == real_dir_str, raising=False
    )
    with pytest.raises(ValueError, match="symlinks or junctions"):
        FeedbackLogger(real_dir, session_id="s_junc")

    # Python 3.11 Windows fallback: os.path.isjunction absent -> lstat reparse-point check.
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.delattr(os.path, "isjunction", raising=False)

    class _FakeReparseStat:
        st_file_attributes = 0x0400

    orig_lstat = os.lstat

    def _fake_lstat(p: object) -> object:
        # Compare via os.fspath so Path(str(p)) does not instantiate WindowsPath on Linux.
        if os.fspath(p) == real_dir_str:  # type: ignore[arg-type]
            return _FakeReparseStat()
        return orig_lstat(p)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="symlinks or junctions"):
        FeedbackLogger(real_dir, session_id="s_py311")
    # Missing path under fallback returns False without raising.
    from dhadak.feedback_log import _is_link_or_junction

    assert _is_link_or_junction(tmp_path / "does_not_exist_yet") is False
    # Non-nt without os.path.isjunction returns False cleanly.
    monkeypatch.setattr(os, "name", "posix")
    assert _is_link_or_junction(real_dir) is False
    monkeypatch.undo()

    # Relative path ancestor check succeeds for clean cwd and single-owner collision fails closed.
    rel_logger = FeedbackLogger(Path("rel_fb_test"), session_id="s_rel")
    assert rel_logger.feedback_dir.is_absolute()

    ok_dir = tmp_path / "safe"
    ok_dir.mkdir()
    existing = ok_dir / "feedback_s_dup.json"
    existing.write_text("[]\n", encoding="utf-8")
    dup_logger = FeedbackLogger(ok_dir, session_id="s_dup")
    with pytest.raises(ValueError, match="already exists"):
        dup_logger.record(_sample_dict())

    # Simulate target file swapped to a link AFTER os.open right before os.replace.
    logger = FeedbackLogger(ok_dir, session_id="s_swap")
    target_checks = 0
    orig_is_symlink = Path.is_symlink

    def _swap_is_symlink(self: Path) -> bool:
        nonlocal target_checks
        if self == logger.target_path:
            target_checks += 1
            return target_checks >= 2
        return orig_is_symlink(self)

    monkeypatch.setattr(os.path, "isjunction", lambda p: False, raising=False)
    monkeypatch.setattr(Path, "is_symlink", _swap_is_symlink)
    with pytest.raises(ValueError, match="became a symlink"):
        logger.record(_sample_dict())
    assert list(ok_dir.glob(".tmp_*")) == []

    # Trigger pre-open symlink rejection cleanly.
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == logger.target_path)
    with pytest.raises(ValueError, match="target must not be a symlink"):
        logger.record(_sample_dict())

    # Trigger failure mid-replace so temp file unlink runs in exception handler (POSIX dir_fd safe).
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    monkeypatch.setattr(
        os,
        "replace",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        logger.record(_sample_dict())
    assert list(ok_dir.glob(".tmp_*")) == []
    assert logger.count == 0


@pytest.mark.unit
def test_resolve_default_feedback_dir_outside_repo_and_rejects_bad_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        outside = tmp_path / "localappdata"
        monkeypatch.setenv("LOCALAPPDATA", str(outside))
        resolved = resolve_default_feedback_dir()
        assert resolved == outside / "dhadak" / "feedback"
        assert not resolved.resolve(strict=False).is_relative_to(REPO_ROOT.resolve(strict=False))

        monkeypatch.setenv("LOCALAPPDATA", "relative\\path")
        with pytest.raises(ValueError, match="absolute path"):
            resolve_default_feedback_dir()

        monkeypatch.setenv("LOCALAPPDATA", str(REPO_ROOT / "inside"))
        with pytest.raises(ValueError, match="outside repo root"):
            resolve_default_feedback_dir()

        monkeypatch.setenv("LOCALAPPDATA", "")
        with pytest.raises(ValueError, match="LOCALAPPDATA"):
            resolve_default_feedback_dir()
    else:  # pragma: no cover
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        resolved = resolve_default_feedback_dir()
        assert resolved == tmp_path / ".local" / "state" / "dhadak" / "feedback"
        assert not resolved.resolve(strict=False).is_relative_to(REPO_ROOT.resolve(strict=False))
