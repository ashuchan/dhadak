"""IP allowlist, provenance validation, string sanitization, and forbidden-asset gate.

Pure Python 3.11+ stdlib only (no external runtime dependencies).
Enforces ADR-0001 §3.B, §4 Minor 7, and Appendix E licensing boundaries fail-closed.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from dhadak.telemetry_schema import _check_exact_keys, _require_bool, _require_id_field

ALLOWED_LICENSES = frozenset({"ORIGINAL_PROCEDURAL", "PUBLIC_DOMAIN", "CC0-1.0", "CC-BY-4.0"})

LICENSE_TO_SOURCE_TYPE: dict[str, str] = {
    "ORIGINAL_PROCEDURAL": "procedural_generator",
    "PUBLIC_DOMAIN": "public_domain_score",
    "CC0-1.0": "cc0_dataset",
    "CC-BY-4.0": "cc_by_4_dataset",
}

PROVENANCE_SOURCE_TYPES = frozenset(LICENSE_TO_SOURCE_TYPE.values())

FORBIDDEN_LICENSE_TOKENS = frozenset(
    {"NC", "ND", "SA", "NONCOMMERCIAL", "NODERIVS", "NODERIVATIVES", "SHAREALIKE"}
)

FORBIDDEN_ASSET_PATTERNS: tuple[tuple[str, str], ...] = (
    ("idmtsmtguitar", "IDMT-SMT-Guitar"),
    ("qwen253b", "Qwen2.5-3B"),
)

MAX_FREE_TEXT_LEN = 512

PROVENANCE_KEYS = frozenset(
    {
        "source_type",
        "author_or_generator",
        "origin_ref",
        "created_or_published_date",
        "attribution",
        "arrangement_verified",
        "contour_anti_memorization_hash",
    }
)

_CONTOUR_HASH_RE = re.compile(r"sha256:[0-9a-f]{64}")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")


def scan_forbidden_assets(text: str, field_name: str) -> None:
    """Reject ASCII control characters and normalized forbidden-asset references."""
    if not isinstance(text, str):
        raise TypeError(f"{field_name} must be a str, got {type(text).__name__}")
    for idx, ch in enumerate(text):
        code = ord(ch)
        if code < 32 or code == 127:
            raise ValueError(
                f"{field_name} must not contain ASCII control characters "
                f"(found 0x{code:02X} at index {idx})"
            )
    # NFKC normalization catches fullwidth homoglyphs, and stripping non-alphanumerics
    # catches zero-width spaces, case shifts, and separator variants.
    normalized = _NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", text).lower())
    for needle, label in FORBIDDEN_ASSET_PATTERNS:
        if needle in normalized:
            raise ValueError(f"{field_name} references forbidden asset {label!r}")


def require_clean_str(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = False,
    max_len: int = MAX_FREE_TEXT_LEN,
) -> str:
    """Validate a trimmed, bounded, control-char-free, forbidden-asset-free string."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    if len(value) > max_len:
        raise ValueError(f"{field_name} length {len(value)} exceeds max_len ({max_len})")
    scan_forbidden_assets(value, field_name)
    if value != value.strip():
        raise ValueError(f"{field_name} must not have leading or trailing whitespace")
    if not allow_empty and not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def require_tab_id(value: Any, field_name: str) -> str:
    """Validate a cross-platform-safe Tab-JSON identifier and scan forbidden assets."""
    valid = _require_id_field(value, field_name)
    # Reject traversal tokens and trailing dots that NTFS silently strips relative to Linux CI.
    if valid in {".", ".."} or valid.endswith("."):
        raise ValueError(f"{field_name} must not be '.', '..', or end with '.', got {valid!r}")
    scan_forbidden_assets(valid, field_name)
    return valid


def validate_license(value: Any) -> str:
    """Enforce the strict Tab-JSON IP allowlist and emit actionable NC/ND/SA rejections."""
    valid = require_clean_str(value, "license")
    # Allowlisted constants are guaranteed clean and free of forbidden NC/ND/SA tokens.
    if valid in ALLOWED_LICENSES:
        return valid
    tokens = _TOKEN_SPLIT_RE.split(unicodedata.normalize("NFKC", valid).upper())
    forbidden = sorted({tok for tok in tokens if tok in FORBIDDEN_LICENSE_TOKENS})
    if forbidden:
        raise ValueError(f"license {valid!r} contains forbidden token(s): {forbidden}")
    raise ValueError(f"license must be one of {sorted(ALLOWED_LICENSES)}, got {valid!r}")


def validate_provenance(raw: Any, license_id: str) -> dict[str, Any]:
    """Validate provenance metadata and 1-to-1 license <-> source_type bijection.

    Note: Jurisdiction-dependent public-domain expiration cutoffs must be verified
    externally before ingestion; this validator checks structured date validity and
    explicit ``arrangement_verified=True`` attestation (ADR-0001 §4 Minor 7).
    """
    checked_license = validate_license(license_id)
    if not isinstance(raw, Mapping):
        raise TypeError(f"provenance must be a Mapping, got {type(raw).__name__}")
    _check_exact_keys(raw, PROVENANCE_KEYS, "provenance")

    source_type = require_clean_str(raw["source_type"], "provenance.source_type")
    if source_type not in PROVENANCE_SOURCE_TYPES:
        raise ValueError(
            f"provenance.source_type must be one of {sorted(PROVENANCE_SOURCE_TYPES)}, "
            f"got {source_type!r}"
        )
    expected_source = LICENSE_TO_SOURCE_TYPE[checked_license]
    if source_type != expected_source:
        raise ValueError(
            f"provenance.source_type {source_type!r} does not match license "
            f"{checked_license!r} (expected {expected_source!r})"
        )

    author = require_clean_str(raw["author_or_generator"], "provenance.author_or_generator")
    origin_ref = require_clean_str(raw["origin_ref"], "provenance.origin_ref")
    date_str = require_clean_str(
        raw["created_or_published_date"], "provenance.created_or_published_date"
    )
    # Python 3.11+ fromisoformat accepts compact, week, and ordinal forms beyond YYYY-MM-DD.
    if _ISO_DATE_RE.fullmatch(date_str) is None:
        raise ValueError(
            f"provenance.created_or_published_date must match YYYY-MM-DD, got {date_str!r}"
        )
    try:
        datetime.date.fromisoformat(date_str)
    except ValueError as exc:
        raise ValueError(
            f"provenance.created_or_published_date is not a valid calendar date: {date_str!r}"
        ) from exc

    attribution = require_clean_str(
        raw["attribution"],
        "provenance.attribution",
        allow_empty=(checked_license != "CC-BY-4.0"),
    )
    arrangement_verified = _require_bool(
        raw["arrangement_verified"], "provenance.arrangement_verified"
    )
    if checked_license == "PUBLIC_DOMAIN" and not arrangement_verified:
        raise ValueError("provenance.arrangement_verified must be True for PUBLIC_DOMAIN works")

    contour_hash = require_clean_str(
        raw["contour_anti_memorization_hash"], "provenance.contour_anti_memorization_hash"
    )
    if _CONTOUR_HASH_RE.fullmatch(contour_hash) is None:
        raise ValueError(
            "provenance.contour_anti_memorization_hash must match 'sha256:<64 hex>', "
            f"got {contour_hash!r}"
        )

    return {
        "source_type": source_type,
        "author_or_generator": author,
        "origin_ref": origin_ref,
        "created_or_published_date": date_str,
        "attribution": attribution,
        "arrangement_verified": arrangement_verified,
        "contour_anti_memorization_hash": contour_hash,
    }


def compute_contour_hash(events: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic sha256 anti-memorization contour digest over events."""
    canonical = [
        [ev["beat_slot"], sorted(ev["pitch_class_set"]), ev["gesture"]["type"]] for ev in events
    ]
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
