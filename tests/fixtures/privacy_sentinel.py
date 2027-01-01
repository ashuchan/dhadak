"""Context manager ensuring tests never persist raw audio or video files to disk."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from scripts.run_tests import RAW_MEDIA_EXTENSIONS


def _snapshot_media_files(root_dir: Path) -> set[Path]:
    return {
        path.resolve()
        for path in root_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in RAW_MEDIA_EXTENSIONS
    }


@contextmanager
def assert_no_raw_media_written(root_dir: Path) -> Iterator[None]:
    """Fail if any raw audio/video file is created under root_dir inside the block."""
    before = _snapshot_media_files(root_dir)
    yield
    after = _snapshot_media_files(root_dir)
    created = sorted(path.relative_to(root_dir.resolve()).as_posix() for path in (after - before))
    if created:
        raise AssertionError(f"Raw media file(s) written during test: {', '.join(created)}")
