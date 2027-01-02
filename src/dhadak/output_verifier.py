"""5-layer deterministic anti-jargon, readability, exercise_id, and polarity verifier.

Pure Python 3.11+ stdlib only (zero external dependencies, zero disk/network I/O,
zero clock calls, zero RNG/UUIDs — executes in well under 5 ms p95 on the
``CoachRenderer`` cached-allowlist hot path; direct ``verify_coaching_output`` calls
with very large uncached ``allowed_exercise_ids`` pay per-call ID validation cost).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from types import MappingProxyType

from dhadak.eli5_templates import _UNICODE_CONTROL_CATEGORIES, _find_unicode_control
from dhadak.instrument_profile import _require_strict_int
from dhadak.pedagogy_policy import PolicyDirective
from dhadak.tab_json_license import MAX_FREE_TEXT_LEN, require_tab_id, scan_forbidden_assets
from dhadak.tab_json_schema import AGE_BANDS
from dhadak.telemetry_schema import _require_bool, _require_bounded_float, _require_str_choice

MAX_CANDIDATE_CHARS = MAX_FREE_TEXT_LEN


@dataclass(frozen=True)
class ReadabilityLimit:
    """Per-age-band word, sentence, and Flesch-Kincaid grade ceilings."""

    max_words: int
    max_sentences: int
    max_fk_grade: float

    def __post_init__(self) -> None:
        max_w = _require_strict_int(self.max_words, "max_words", 1, 64)
        max_s = _require_strict_int(self.max_sentences, "max_sentences", 1, 4)
        max_fk = _require_bounded_float(self.max_fk_grade, "max_fk_grade", 1.0, 20.0)
        object.__setattr__(self, "max_words", max_w)
        object.__setattr__(self, "max_sentences", max_s)
        object.__setattr__(self, "max_fk_grade", max_fk)


AGE_BAND_READABILITY_LIMITS: Mapping[str, ReadabilityLimit] = MappingProxyType(
    {
        "6-8": ReadabilityLimit(max_words=18, max_sentences=2, max_fk_grade=5.0),
        "9-12": ReadabilityLimit(max_words=24, max_sentences=2, max_fk_grade=7.0),
        "13-17": ReadabilityLimit(max_words=28, max_sentences=2, max_fk_grade=9.0),
        "adult": ReadabilityLimit(max_words=32, max_sentences=2, max_fk_grade=10.0),
    }
)
if frozenset(AGE_BAND_READABILITY_LIMITS) != AGE_BANDS:  # pragma: no cover
    raise AssertionError("AGE_BAND_READABILITY_LIMITS must match AGE_BANDS exactly")


class VerifierLayer(StrEnum):
    """Canonical layer identifiers emitted in ``VerificationResult.failed_layers``."""

    JARGON = "layer1_jargon"
    ANALOGY = "layer2_analogy"
    READABILITY_TONE = "layer3_readability_tone"
    EXERCISE_ID = "layer4_exercise_id"
    POLARITY_ANCHORS = "layer5_polarity_anchors"


_VALID_LAYER_VALUES = frozenset(layer.value for layer in VerifierLayer)


@dataclass(frozen=True)
class VerificationResult:
    """Immutable 5-layer verifier verdict.

    ``failed_layers`` and ``reasons`` feed ADR-0001 §4 Minor 4 fallback-rate
    observability (monitoring the 15-20% fallback ceiling on the >=400-case eval).
    """

    passed: bool
    failed_layers: tuple[str, ...]
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        passed = _require_bool(self.passed, "passed")
        if not isinstance(self.failed_layers, tuple):
            raise TypeError(
                f"failed_layers must be a tuple of str, got {type(self.failed_layers).__name__}"
            )
        if not isinstance(self.reasons, tuple):
            raise TypeError(f"reasons must be a tuple of str, got {type(self.reasons).__name__}")
        for layer in self.failed_layers:
            if not isinstance(layer, str) or layer not in _VALID_LAYER_VALUES:
                raise ValueError(f"invalid verifier layer identifier: {layer!r}")
        for reason in self.reasons:
            if not isinstance(reason, str) or not reason:
                raise ValueError("reasons items must be non-empty strings")
        if passed != (len(self.failed_layers) == 0):
            raise ValueError(
                f"passed ({passed}) must equal (len(failed_layers) == 0) "
                f"(failed_layers={self.failed_layers!r})"
            )
        if passed != (len(self.reasons) == 0):
            raise ValueError("reasons must be empty iff passed is True")


PHYSICAL_ANALOGY_MAP: Mapping[str, str] = MappingProxyType(
    {
        "fret wire": "shiny metal line",
        "fret buzz": "buzzy mosquito sound",
        "rasgueado": "flick your fingers open like a fan",
        "wrist flexion": "swing from a loose wrist hinge like waving goodbye",
        "wrist translation": "swing from a loose wrist hinge like waving goodbye",
        "dead string": "sleepy muted string",
        "golpe": "soft wood tap",
        "chuck": "soft pillow mute",
        "accent": "stronger beat push",
        "pulse drift": "steady heartbeat",
        "chord switch": "smooth hand hop to the next chord",
    }
)

DISCOURAGING_TERMS: frozenset[str] = frozenset(
    {
        "bad",
        "badly",
        "wrong",
        "wrongly",
        "terrible",
        "terribly",
        "awful",
        "horrible",
        "stupid",
        "dumb",
        "idiot",
        "lazy",
        "fail",
        "failed",
        "failing",
        "failure",
        "hopeless",
        "hopelessly",
        "useless",
        "pathetic",
        "worst",
        "sloppy",
        "clumsy",
        "quit",
        "give up",
        "can't",
        "never learn",
        "mess",
        "messed",
        "messing",
        "messy",
        "ruined",
        "quitting",
        "shame",
        "embarrassing",
        "disappointing",
        "weak",
        "slowpoke",
        "tone-deaf",
    }
)

_WS_CONTROLS = frozenset({"\t", "\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x1f", "\u0085"})
# Stage 1 English coaching permits only chord-quality letters outside ASCII after diacritic folding.
_ALLOWED_NON_ASCII_ALPHA = frozenset({"\u00f8", "\u00d8", "\u0394"})
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_CURLY_APOSTROPHE_RE = re.compile(r"[\u2019\u2018\u02bc]")
# U+3002 (ideographic full stop) is NFKC-invariant; fullwidth '.', '!', '?' normalize via NFKC.
_SENTENCE_END_RE = re.compile(r"[.!?\u3002]+")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ID_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_THINK_TAG_RE = re.compile(r"<\s*(?:/\s*)?think\b")
_GROWN_UP_RE = re.compile(r"\bgrown[- ]ups?\b")

_SYLLABLE_EXCEPTIONS: dict[str, int] = {
    "again": 2,
    "arch": 1,
    "awesome": 2,
    "bounce": 1,
    "breathe": 1,
    "buzzy": 2,
    "chord": 1,
    "chords": 1,
    "cozy": 2,
    "curve": 1,
    "easier": 3,
    "easy": 2,
    "every": 2,
    "finger": 2,
    "fingers": 2,
    "gentle": 2,
    "gently": 2,
    "glide": 1,
    "goodbye": 2,
    "groove": 1,
    "guitar": 2,
    "happy": 2,
    "hinge": 1,
    "listen": 2,
    "little": 2,
    "loose": 1,
    "lovely": 2,
    "magic": 2,
    "metal": 2,
    "minute": 2,
    "mosquito": 3,
    "move": 1,
    "moved": 1,
    "music": 2,
    "nice": 1,
    "patience": 2,
    "pause": 1,
    "peppy": 2,
    "pulse": 1,
    "quiet": 2,
    "ready": 2,
    "rhythm": 2,
    "shiny": 2,
    "sleepy": 2,
    "smile": 1,
    "smiles": 1,
    "smooth": 1,
    "smoothly": 2,
    "space": 1,
    "steady": 2,
    "super": 2,
    "tiny": 2,
    "together": 3,
    "ukulele": 4,
    "water": 2,
    "waving": 2,
    "wire": 1,
    "woohoo": 2,
}


def _separator_pattern(
    phrase: str,
    *,
    suffix: str = "",
    allow_digit_prefix: bool = False,
) -> re.Pattern[str]:
    """Compile boundary-guarded, disjoint separator pattern matching evasion variants."""
    word_parts = [r"[\s._/'-]*".join(re.escape(ch) for ch in word) for word in phrase.split()]
    body = r"[\s._/'-]+".join(word_parts)
    left_boundary = r"(?<![a-z])" if allow_digit_prefix else r"(?<![a-z0-9])"
    return re.compile(rf"{left_boundary}{body}{suffix}(?![a-z0-9])")


_SEP_STRIP_RE = re.compile(r"[\s._/'-]+")

_JARGON_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("bpm", "bpm", _separator_pattern("bpm", allow_digit_prefix=True)),
    ("16th", "16th", _separator_pattern("16th", suffix=r"(?:s|notes?)?")),
    ("sixteenth", "sixteenth", _separator_pattern("sixteenth", suffix=r"(?:s|notes?)?")),
    ("8th", "8th", _separator_pattern("8th", suffix=r"(?:s|notes?)?")),
    ("eighth", "eighth", _separator_pattern("eighth", suffix=r"(?:s|notes?)?")),
    ("rasg.", "rasg", _separator_pattern("rasg")),
    ("rasgueado", "rasgueado", _separator_pattern("rasgueado", suffix="s?")),
    ("syncopation", "syncopat", _separator_pattern("syncopat", suffix=r"(?:ions?|e[sd]?|ing)")),
    ("re-entrant", "reentrant", _separator_pattern("re entrant", suffix="s?")),
    ("reentrant", "reentrant", _separator_pattern("reentrant", suffix="s?")),
    ("inversion", "invers", _separator_pattern("invers", suffix=r"ions?")),
    ("invert", "invert", _separator_pattern("invert", suffix=r"(?:s|ed|ing)?")),
    ("compas", "compas", _separator_pattern("compas", suffix=r"(?:es)?")),
    (
        "arpeggio",
        "arpeggi",
        _separator_pattern("arpeggi", suffix=r"(?:os?|ations?|at(?:e[sd]?|ing))"),
    ),
    ("barre", "barr", _separator_pattern("barr", suffix=r"(?:es?|ed|ing)")),
    (
        "cents",
        "cent",
        _separator_pattern("cent", suffix=r"(?:s|(?!'s(?![a-z0-9])))", allow_digit_prefix=True),
    ),
    ("optical flow", "opticalflow", _separator_pattern("optical flow")),
    ("opticalflow", "opticalflow", _separator_pattern("opticalflow")),
    ("optical", "optical", _separator_pattern("optical")),
    ("landmark", "landmark", _separator_pattern("landmark", suffix="s?")),
    ("keypoint", "keypoint", _separator_pattern("keypoint", suffix="s?")),
    ("pendulum", "pendulum", _separator_pattern("pendulum", suffix="s?")),
    ("ratio", "ratio", _separator_pattern("ratio", suffix="s?")),
    ("fps", "fps", _separator_pattern("fps", allow_digit_prefix=True)),
    ("frame rate", "framerate", _separator_pattern("frame rate", suffix="s?")),
    ("framerate", "framerate", _separator_pattern("framerate", suffix="s?")),
    ("flexion", "flexion", _separator_pattern("flexion", suffix="s?")),
    (
        "translation",
        "translat",
        _separator_pattern("translat", suffix=r"(?:ions?|ors?|e[sd]?|ing)"),
    ),
)

# Exact and lemmatized inflections are compiled directly into _JARGON_PATTERNS above.
# All fuzzy stems are len >= 7; short terms (eighth, compas, barre, ratio) are excluded
# to prevent false positives on plain words ("eight", "compass", "ration", "bearing").
_FUZZY_JARGON_STEMS: tuple[str, ...] = (
    "arpeggiate",
    "arpeggio",
    "flexion",
    "framerate",
    "inversion",
    "keypoint",
    "landmark",
    "optical",
    "pendulum",
    "rasgueado",
    "reentrant",
    "sixteenth",
    "syncopate",
    "syncopated",
    "syncopation",
    "translation",
)


def _build_fuzzy_edit1_tables(
    stems: tuple[str, ...],
) -> tuple[
    Mapping[str, str],
    Mapping[str, str],
    Mapping[str, str],
    Mapping[tuple[int, str], str],
    int,
    int,
]:
    """Precompute exact OSA distance <= 1 lookup maps returning the canonical stem.

    Returns ``(exact, del1, trans1, sub1, min_token_len, max_token_len)``.
    """
    exact = {stem: stem for stem in stems}
    del1: dict[str, str] = {}
    trans1: dict[str, str] = {}
    sub1: dict[tuple[int, str], str] = {}
    for stem in stems:
        stem_len = len(stem)
        for idx in range(stem_len):
            deleted = stem[:idx] + stem[idx + 1 :]
            del1.setdefault(deleted, stem)
            sub1.setdefault((idx, deleted), stem)
        for idx in range(stem_len - 1):
            if stem[idx] != stem[idx + 1]:
                trans1.setdefault(stem[:idx] + stem[idx + 1] + stem[idx] + stem[idx + 2 :], stem)
    min_len = min(len(stem) for stem in stems) - 1
    max_len = max(len(stem) for stem in stems) + 1
    return (
        MappingProxyType(exact),
        MappingProxyType(del1),
        MappingProxyType(trans1),
        MappingProxyType(sub1),
        min_len,
        max_len,
    )


(
    _FUZZY_EXACT_MAP,
    _FUZZY_DEL1_MAP,
    _FUZZY_TRANS1_MAP,
    _FUZZY_SUB1_MAP,
    _MIN_FUZZY_TOKEN_LEN,
    _MAX_FUZZY_TOKEN_LEN,
) = _build_fuzzy_edit1_tables(_FUZZY_JARGON_STEMS)


def _match_fuzzy_stem(token: str) -> str | None:
    """Return canonical jargon stem if ``token`` is within exact OSA distance 1, else None."""
    tok_len = len(token)
    if tok_len < _MIN_FUZZY_TOKEN_LEN or tok_len > _MAX_FUZZY_TOKEN_LEN:
        return None
    hit = _FUZZY_EXACT_MAP.get(token) or _FUZZY_DEL1_MAP.get(token) or _FUZZY_TRANS1_MAP.get(token)
    if hit is not None:
        return hit
    for idx in range(tok_len):
        deleted = token[:idx] + token[idx + 1 :]
        hit = _FUZZY_EXACT_MAP.get(deleted) or _FUZZY_SUB1_MAP.get((idx, deleted))
        if hit is not None:
            return hit
    return None


_ANALOGY_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("fret wire", "s?"),
    ("fret buzz", r"(?:es|ed|ing)?"),
    ("rasgueado", "s?"),
    ("wrist flexion", "s?"),
    ("wrist translation", "s?"),
    ("dead string", "s?"),
    ("golpe", "s?"),
    ("chuck", r"(?:s|ed|ing)?"),
    ("accent", r"(?:s|ed|ing)?"),
    ("pulse drift", r"(?:s|ed|ing)?"),
    ("chord switch", r"(?:es|ed|ing)?"),
)

_ANALOGY_PATTERNS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = tuple(
    (
        term,
        term.replace(" ", ""),
        PHYSICAL_ANALOGY_MAP[term],
        _separator_pattern(term, suffix=suffix),
    )
    for term, suffix in _ANALOGY_SUFFIXES
)

_DISCOURAGING_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (
        term,
        term.replace(" ", "").replace("-", "").replace("'", ""),
        (
            re.compile(r"(?<![a-z0-9])can[\s._'-]*t(?![a-z0-9])")
            if term == "can't"
            else _separator_pattern(term.replace("-", " "))
        ),
    )
    for term in sorted(DISCOURAGING_TERMS)
)

_NEGATION_ACTION_GROUP = (
    r"(?:down(?:ward|wards|strokes?|strums?|strumming)?|up(?:ward|wards|strokes?|strums?|strumming)?|"
    r"strum(?:s|med|ming)?|brush(?:es|ed|ing)?|play(?:s|ed|ing)?|"
    r"go(?:es|ing)?|mov(?:es?|ed|ing)|swing(?:s|ing)?|"
    r"hit(?:s|ting)?|press(?:es|ed|ing)?)\b"
)
_NEGATION_MODIFIER_GROUP = (
    r"(?:a|an|the|your|that|this|any|just|only|even|still|more|other|extra|"
    r"all|always|to|really|ever|longer|need|trying)"
)
_NEGATION_SEP = r"[\s-]+"

# Covers direction/action negations; standalone chord negations ("not Em") are tracked separately.
_NEGATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "negated auxiliary",
        re.compile(
            r"\b(?:don'?t|do\s+not|doesn'?t|does\s+not|didn'?t|did\s+not|"
            r"shouldn'?t|should\s+not|mustn'?t|must\s+not|wouldn'?t|would\s+not|"
            r"won'?t|will\s+not|isn'?t|is\s+not|aren'?t|are\s+not|cannot|can'?t)\b"
        ),
    ),
    (
        "negated cue phrase",
        re.compile(
            r"\b(?:never|avoid|without|skip|hold\s+off\s+on|instead\s+of|rather\s+than|"
            r"opposite\s+of)\b"
        ),
    ),
    (
        "stop-action negation",
        re.compile(
            rf"\bstop(?:{_NEGATION_SEP}{_NEGATION_MODIFIER_GROUP}){{0,3}}"
            rf"{_NEGATION_SEP}{_NEGATION_ACTION_GROUP}"
        ),
    ),
    (
        "not-action negation",
        re.compile(
            rf"\bnot(?:{_NEGATION_SEP}{_NEGATION_MODIFIER_GROUP}){{0,3}}"
            rf"{_NEGATION_SEP}{_NEGATION_ACTION_GROUP}"
        ),
    ),
    (
        "no-direction negation",
        re.compile(
            rf"\bno(?:{_NEGATION_SEP}{_NEGATION_MODIFIER_GROUP}){{0,3}}"
            rf"{_NEGATION_SEP}{_NEGATION_ACTION_GROUP}"
        ),
    ),
)

_OPPOSITE_DIRECTION_PATTERNS: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "down": re.compile(
            r"(?<![a-z0-9])up(?:ward|wards|strokes?|strums?|strumming)?(?![a-z0-9])"
        ),
        "up": re.compile(
            r"(?<![a-z0-9])down(?:ward|wards|strokes?|strums?|strumming)?(?![a-z0-9])"
        ),
    }
)

_DIRECTION_ANCHOR_PATTERNS: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "down": re.compile(r"(?<![A-Za-z0-9])down(?![A-Za-z0-9])", re.IGNORECASE | re.ASCII),
        "up": re.compile(r"(?<![A-Za-z0-9])up(?![A-Za-z0-9])", re.IGNORECASE | re.ASCII),
    }
)


def _strip_cc_cf(text: str) -> str:
    """Map ASCII/C0/C1 whitespace controls (incl. 0x1C-0x1F, U+0085) to space; strip other Cc/Cf."""
    if text.isascii() and text.isprintable():
        return text
    out: list[str] = []
    for ch in text:
        if unicodedata.category(ch) in _UNICODE_CONTROL_CATEGORIES:
            if ch in _WS_CONTROLS:
                out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def _normalize_for_id_scan(text: str, *, prevalidated: bool = False) -> str:
    """NFKC + Unicode dash normalization (+ Cc/Cf stripping unless prevalidated)."""
    # Printable ASCII is unchanged by NFKC, has no Unicode dashes, and contains no Cc/Cf chars.
    if text.isascii() and text.isprintable():
        return text
    normalized = unicodedata.normalize("NFKC", text)
    dashed = _UNICODE_DASH_RE.sub("-", normalized)
    return dashed if prevalidated else _strip_cc_cf(dashed)


def _strip_marks_keep_case(id_scan_text: str) -> str:
    """Diacritic-fold (incl. Turkish dotless 'ı') and normalize apostrophes, preserving case."""
    # ASCII has no combining marks (Mn), no curly apostrophes, and is unchanged by NFD.
    if id_scan_text.isascii():
        return id_scan_text
    decomposed = unicodedata.normalize("NFD", id_scan_text)
    # Exhaustively verified: zero Unicode 'Mn' combining marks exist below U+0300.
    no_marks = "".join(
        ch for ch in decomposed if ord(ch) < 0x300 or unicodedata.category(ch) != "Mn"
    )
    return _CURLY_APOSTROPHE_RE.sub("'", no_marks).replace("\u0131", "i")


def _find_disallowed_non_ascii_alpha(no_marks: str) -> tuple[int, str] | None:
    """Return ``(index, 'U+XXXX')`` for the first non-ASCII confusable letter, else None."""
    if no_marks.isascii():
        return None
    for idx, ch in enumerate(no_marks):
        if not ch.isascii() and ch.isalpha() and ch not in _ALLOWED_NON_ASCII_ALPHA:
            return (idx, f"U+{ord(ch):04X}")
    return None


def _fold_normalized(id_scan_text: str) -> str:
    """Lowercase, diacritic-fold (incl. Turkish dotless 'ı'), and normalize apostrophes."""
    return _strip_marks_keep_case(id_scan_text).lower()


def _fold_text(text: str) -> str:
    """Canonical lowercase, diacritic-folded, dash/apostrophe-normalized text."""
    return _fold_normalized(_normalize_for_id_scan(text))


def _syllable_count(word: str) -> int:
    if word.isdigit():
        return 1
    clean = word.lower().replace("'", "")
    if clean in _SYLLABLE_EXCEPTIONS:
        return _SYLLABLE_EXCEPTIONS[clean]
    groups = len(_VOWEL_GROUP_RE.findall(clean))
    if clean.endswith("e") and len(clean) > 2 and groups > 1:
        if not clean.endswith(("ee", "oe", "ye", "ue")) and not (
            clean.endswith("le") and clean[-3] not in "aeiouy"
        ):
            groups -= 1
    return max(1, groups)


def _count_words_and_sentences(folded: str) -> tuple[list[str], int]:
    words = _WORD_TOKEN_RE.findall(folded)
    if not words:
        return ([], 0)
    return (words, max(1, len(_SENTENCE_END_RE.findall(folded))))


def _fk_from_words_sentences(words: list[str], sentences: int) -> float:
    total_syllables = sum(_syllable_count(w) for w in words)
    raw = 0.39 * (len(words) / sentences) + 11.8 * (total_syllables / len(words)) - 15.59
    return max(0.0, raw)


def compute_flesch_kincaid_grade(text: str) -> float:
    """Compute pure-Python Flesch-Kincaid Grade Level clamped to ``>= 0.0``."""
    if type(text) is not str:
        raise TypeError(f"text must be an exact str, got {type(text).__name__}")
    words, sentences = _count_words_and_sentences(_fold_text(text))
    if not words:
        return 0.0
    return _fk_from_words_sentences(words, sentences)


def _check_layer1_jargon(folded: str, compact: str) -> list[str]:
    reasons: list[str] = []
    # Exact needle prefilter avoids running 28 separator regexes on every position of clean text.
    for label, needle, pattern in _JARGON_PATTERNS:
        if needle in compact and pattern.search(folded) is not None:
            reasons.append(f"banned jargon term '{label}'")
    if reasons:
        return reasons
    tokens = _ALNUM_TOKEN_RE.findall(folded)
    for idx, tok in enumerate(tokens):
        matched_stem = _match_fuzzy_stem(tok)
        if matched_stem is not None:
            reasons.append(f"fuzzy jargon match '{tok}' ~= '{matched_stem}'")
            break
        # "re" (2 chars) fused with nxt must land within edit distance 1 of 9-char "reentrant".
        if tok == "re" and idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            if 6 <= len(nxt) <= 8 and _match_fuzzy_stem(tok + nxt) is not None:
                reasons.append(f"fuzzy jargon match '{tok}-{nxt}' ~= 'reentrant'")
                break
    return reasons


def _check_layer2_analogy(folded: str, compact: str) -> list[str]:
    return [
        f"raw term '{term}'; say '{analogy}'"
        for term, needle, analogy, pattern in _ANALOGY_PATTERNS
        if needle in compact and pattern.search(folded) is not None
    ]


def _check_layer3_readability_tone(
    raw_text: str,
    id_scan_text: str,
    no_marks: str,
    folded: str,
    compact: str,
    limit: ReadabilityLimit,
    *,
    prevalidated: bool = False,
) -> list[str]:
    reasons: list[str] = []
    if not prevalidated:
        ctrl = _find_unicode_control(raw_text)
        if ctrl is not None:
            idx, codepoint, cat = ctrl
            reasons.append(f"Unicode control/format char {codepoint} [{cat}] at index {idx}")
    if not prevalidated or not id_scan_text.isascii():
        try:
            # Re-scan diacritic-folded text when non-ASCII so precomposed/combining marks cannot
            # bypass forbidden-asset checks even after prevalidated raw-text screening.
            scan_forbidden_assets(no_marks, "candidate_text")
        except ValueError as exc:
            reasons.append(str(exc))

    # Reject cross-script confusable letters (e.g. Cyrillic/Greek homoglyphs) across all paths.
    confusable = _find_disallowed_non_ascii_alpha(no_marks)
    if confusable is not None:
        idx, codepoint = confusable
        reasons.append(f"disallowed non-ASCII alphabetic char {codepoint} at index {idx}")

    if _THINK_TAG_RE.search(folded) is not None:
        reasons.append("forbidden '<think>' token detected")
    if "{" in folded or "}" in folded:
        reasons.append("unslotted or stray brace character detected")

    words, sentences = _count_words_and_sentences(folded)
    if not words:
        reasons.append("candidate text must contain at least one word")
    else:
        if len(words) > limit.max_words:
            reasons.append(f"word count {len(words)} exceeds limit {limit.max_words}")
        if sentences > limit.max_sentences:
            reasons.append(f"sentence count {sentences} exceeds limit {limit.max_sentences}")
        fk_grade = _fk_from_words_sentences(words, sentences)
        if fk_grade > limit.max_fk_grade:
            reasons.append(
                f"Flesch-Kincaid grade {fk_grade:.2f} exceeds limit {limit.max_fk_grade:.1f}"
            )

    for term, needle, pattern in _DISCOURAGING_PATTERNS:
        if needle in compact and pattern.search(folded) is not None:
            reasons.append(f"discouraging term '{term}'")
    return reasons


_LAYER4_RUN_RE = re.compile(r"[A-Za-z0-9_\u0130\u0131\u017f\u212a.-]+")


def _fold_id_token(token: str) -> str:
    """Fold ASCII case plus Python re.IGNORECASE's 4 non-ASCII ASCII-match characters."""
    if token.isascii():
        return token.lower()
    return (
        token.replace("\u0130", "i")
        .replace("\u0131", "i")
        .replace("\u017f", "s")
        .replace("\u212a", "k")
        .lower()
    )


@lru_cache(maxsize=64)
def _build_layer4_matcher(
    directive_exercise_id: str,
    allowed_ids: frozenset[str],
) -> tuple[re.Pattern[str], frozenset[str], str, tuple[int, ...]]:
    """Build exact directive mask regex, folded allowlist set, and dot widths in O(N) time."""
    # Reject trailing double-dots ("id..") and dotted suffixes ("id.v2") while permitting
    # a single trailing sentence period ("id.").
    dir_span_pat = re.compile(
        rf"(?<![A-Za-z0-9_.-]){re.escape(directive_exercise_id)}"
        rf"(?!(?:[A-Za-z0-9_-]|\.[A-Za-z0-9_.-]))"
    )
    folded_ids = frozenset(_fold_id_token(oid) for oid in allowed_ids)
    directive_folded = _fold_id_token(directive_exercise_id)
    dot_widths = tuple(sorted({oid.count(".") + 1 for oid in folded_ids}))
    return (dir_span_pat, folded_ids, directive_folded, dot_widths)


def _has_marked_directive_id(id_scan_text: str, directive_folded: str) -> bool:
    """Return True if a combining mark or Turkish I alters a token matching ``directive_folded``.

    Non-underscore directive IDs with adjacent Turkish ``İ``/``ı`` (e.g. ``a-bİ``) fold to
    ``a-bI``/``a-bi`` and only fail when that folded ID is in ``allowed_ids`` (matching ASCII).
    """
    nfd = unicodedata.normalize("NFD", id_scan_text)
    idx = 0
    length = len(nfd)
    while idx < length:
        ch = nfd[idx]
        is_mark = not ch.isascii() and (ch == "\u0131" or unicodedata.category(ch) == "Mn")
        if not (is_mark or (ch.isascii() and (ch.isalnum() or ch in "_.-"))):
            idx += 1
            continue
        end = idx + 1
        has_mark = is_mark
        while end < length:
            nxt = nfd[end]
            nxt_mark = not nxt.isascii() and (nxt == "\u0131" or unicodedata.category(nxt) == "Mn")
            if not (nxt_mark or (nxt.isascii() and (nxt.isalnum() or nxt in "_.-"))):
                break
            has_mark = has_mark or nxt_mark
            end += 1
        if has_mark:
            stripped = "".join(
                c for c in nfd[idx:end] if c.isascii() or unicodedata.category(c) != "Mn"
            )
            if _fold_id_token(stripped.strip(".")) == directive_folded:
                return True
        idx = end
    return False


def _check_layer4_exercise_id(
    id_scan_text: str,
    no_marks: str,
    directive_exercise_id: str,
    candidate_exercise_id: str | None,
    allowed_ids: frozenset[str] | None,
) -> list[str]:
    reasons: list[str] = []
    raw_eff_id = directive_exercise_id if candidate_exercise_id is None else candidate_exercise_id
    if type(raw_eff_id) is not str:
        reasons.append(
            f"invalid candidate_exercise_id: must be an exact str, got {type(raw_eff_id).__name__}"
        )
    else:
        try:
            eff_id = require_tab_id(raw_eff_id, "candidate_exercise_id")
        except (TypeError, ValueError) as exc:
            reasons.append(f"invalid candidate_exercise_id: {exc}")
        else:
            if eff_id != directive_exercise_id:
                reasons.append(
                    f"candidate_exercise_id {eff_id!r} != directive {directive_exercise_id!r}"
                )
            elif allowed_ids is not None and eff_id not in allowed_ids:
                reasons.append(f"exercise_id {eff_id!r} not in allowed_exercise_ids")

    # Scan no_marks so Latin diacritics and Turkish İ/ı fold before token/directive matching.
    for match in _ID_TOKEN_RE.finditer(no_marks):
        raw_tok = match.group(0)
        # Require '_' to separate exercise IDs from hyphenated prose (e.g. "grown-up").
        if "_" not in raw_tok:
            continue
        tok = raw_tok.rstrip(".")
        if tok != directive_exercise_id:
            reasons.append(f"foreign or altered exercise_id token {tok!r} in prose")
            break

    if no_marks != id_scan_text and _has_marked_directive_id(
        id_scan_text, _fold_id_token(directive_exercise_id)
    ):
        reasons.append(
            f"altered exercise_id token with combining mark for {directive_exercise_id!r}"
        )

    if allowed_ids is not None:
        dir_span_pat, folded_ids, directive_folded, dot_widths = _build_layer4_matcher(
            directive_exercise_id, allowed_ids
        )
        other_scan = dir_span_pat.sub(" ", no_marks)
        directive_prefix = f"{directive_folded}."
        for match in _LAYER4_RUN_RE.finditer(other_scan):
            cleaned = match.group(0).strip(".")
            if not cleaned:
                continue
            folded_seg = _fold_id_token(cleaned)
            if folded_seg in folded_ids or folded_seg.startswith(directive_prefix):
                reasons.append(f"foreign allowed exercise_id {cleaned!r} referenced in prose")
                return reasons
            if "." not in folded_seg:
                continue
            # Scan dot-offset slices so internal ".." IDs (e.g. "foo..bar", "x.foo..bar") stay
            # intact while skipping spans with empty edge segments ("a..b" != "a.b").
            dot_pos = [-1, *(i for i, ch in enumerate(folded_seg) if ch == "."), len(folded_seg)]
            num_parts = len(dot_pos) - 1
            for width in dot_widths:
                if width >= num_parts:
                    break
                for start in range(num_parts - width + 1):
                    if (
                        dot_pos[start] + 1 == dot_pos[start + 1]
                        or dot_pos[start + width - 1] + 1 == dot_pos[start + width]
                    ):
                        continue
                    sub = folded_seg[dot_pos[start] + 1 : dot_pos[start + width]]
                    if sub in folded_ids:
                        reasons.append(f"foreign allowed exercise_id {sub!r} referenced in prose")
                        return reasons
    return reasons


def _check_layer5_polarity_anchors(
    raw_text: str,
    folded: str,
    directive: PolicyDirective,
    require_anchors: bool,
) -> list[str]:
    reasons: list[str] = []
    for label, pattern in _NEGATION_PATTERNS:
        if pattern.search(folded) is not None:
            reasons.append(f"polarity negation trap ({label})")

    anchors = directive.factual_anchors
    if anchors.direction is not None:
        # Mask "grown-up(s)" so PAIN_BREAK cues do not trip the opposite-direction check for "down".
        direction_scan = _GROWN_UP_RE.sub(" ", folded)
        opposite_pat = _OPPOSITE_DIRECTION_PATTERNS[anchors.direction]
        if opposite_pat.search(direction_scan) is not None:
            reasons.append(f"conflicting direction opposite to '{anchors.direction}'")

    if not require_anchors:
        return reasons

    # NFKC catches fullwidth homoglyphs ("C＃", "C／G", "2０") while retaining Cc/Cf chars
    # so zero-width-obfuscated anchors ("E\u200bm") and "string 2" / "G6" still fail Layer 5.
    remaining = raw_text if raw_text.isascii() else unicodedata.normalize("NFKC", raw_text)
    if anchors.string_cue is not None:
        # Enforce re.ASCII so Turkish U+0130/U+0131 cannot spoof ASCII 'i' in "string 1".
        pat = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(anchors.string_cue)}(?![A-Za-z0-9])",
            re.IGNORECASE | re.ASCII,
        )
        if pat.search(remaining) is None:
            reasons.append(f"missing factual anchor string_cue {anchors.string_cue!r}")
        else:
            remaining = pat.sub(" ", remaining)

    if anchors.chord is not None:
        # Include ASCII/Unicode slashes ('/', U+2215, U+2044), accidentals ('#', '♭', '♮', '♯'),
        # and chord-quality symbols ('+', '°', 'ø', 'Ø', 'Δ', '∆') while leaving '-' open for
        # "C-shape". Case-sensitive match rejects lowercase "a"; sentence-initial capitalized
        # "A" or "Am" (e.g. "A calm breath!", "Am I steady?") remain inherent ambiguities.
        pat = re.compile(
            rf"(?<![A-Za-z0-9#/\u266d\u266e\u266f\u2215\u2044+\u00b0\u00f8\u00d8\u0394\u2206])"
            rf"{re.escape(anchors.chord)}"
            rf"(?![A-Za-z0-9#/\u266d\u266e\u266f\u2215\u2044+\u00b0\u00f8\u00d8\u0394\u2206])"
        )
        if pat.search(remaining) is None:
            reasons.append(f"missing factual anchor chord {anchors.chord!r}")
        else:
            remaining = pat.sub(" ", remaining)

    if anchors.direction is not None:
        pat = _DIRECTION_ANCHOR_PATTERNS[anchors.direction]
        if pat.search(remaining) is None:
            reasons.append(f"missing factual anchor direction {anchors.direction!r}")

    if anchors.count is not None:
        count_str = str(anchors.count)
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(count_str)}(?![A-Za-z0-9])")
        if pat.search(remaining) is None:
            reasons.append(f"missing factual anchor count {anchors.count}")

    return reasons


def _validate_allowed_exercise_ids(allowed_exercise_ids: AbstractSet[str]) -> frozenset[str]:
    if not isinstance(allowed_exercise_ids, AbstractSet):
        raise TypeError(
            "allowed_exercise_ids must be a set or frozenset of str, "
            f"got {type(allowed_exercise_ids).__name__}"
        )
    validated: list[str] = []
    for eid in allowed_exercise_ids:
        if type(eid) is not str:
            raise TypeError(
                f"allowed_exercise_ids item must be an exact str, got {type(eid).__name__}"
            )
        validated.append(require_tab_id(eid, "allowed_exercise_ids item"))
    return frozenset(validated)


def _verify_coaching_output_checked(
    candidate_text: str,
    directive: PolicyDirective,
    *,
    candidate_exercise_id: str | None,
    age_band: str,
    allowed_ids: frozenset[str] | None,
    require_anchors: bool,
    prevalidated: bool = False,
) -> VerificationResult:
    """Package-internal entry point avoiding repeat allowlist checks for CoachRenderer.

    When ``prevalidated=True``, the caller guarantees ``candidate_text`` is exact ``str``,
    contains zero Unicode ``Cc``/``Cf`` characters, and has already passed
    ``scan_forbidden_assets``.
    """
    # O(1) fast-fail before regex/normalization work to guard latency against oversized payloads.
    if len(candidate_text) > MAX_CANDIDATE_CHARS:
        return VerificationResult(
            passed=False,
            failed_layers=(VerifierLayer.READABILITY_TONE.value,),
            reasons=(
                f"{VerifierLayer.READABILITY_TONE.value}: candidate length "
                f"{len(candidate_text)} exceeds MAX_CANDIDATE_CHARS ({MAX_CANDIDATE_CHARS})",
            ),
        )

    id_scan_text = _normalize_for_id_scan(candidate_text, prevalidated=prevalidated)
    no_marks = _strip_marks_keep_case(id_scan_text)
    folded = no_marks.lower()
    compact = _SEP_STRIP_RE.sub("", folded)
    limit = AGE_BAND_READABILITY_LIMITS[age_band]

    layer_checks = (
        (VerifierLayer.JARGON.value, _check_layer1_jargon(folded, compact)),
        (VerifierLayer.ANALOGY.value, _check_layer2_analogy(folded, compact)),
        (
            VerifierLayer.READABILITY_TONE.value,
            _check_layer3_readability_tone(
                candidate_text,
                id_scan_text,
                no_marks,
                folded,
                compact,
                limit,
                prevalidated=prevalidated,
            ),
        ),
        (
            VerifierLayer.EXERCISE_ID.value,
            _check_layer4_exercise_id(
                id_scan_text, no_marks, directive.exercise_id, candidate_exercise_id, allowed_ids
            ),
        ),
        (
            VerifierLayer.POLARITY_ANCHORS.value,
            _check_layer5_polarity_anchors(candidate_text, folded, directive, require_anchors),
        ),
    )

    failed_layers: list[str] = []
    reasons: list[str] = []
    for layer_name, layer_reasons in layer_checks:
        if layer_reasons:
            failed_layers.append(layer_name)
            reasons.extend(f"{layer_name}: {msg}" for msg in layer_reasons)

    return VerificationResult(
        passed=not failed_layers,
        failed_layers=tuple(failed_layers),
        reasons=tuple(reasons),
    )


def verify_coaching_output(
    candidate_text: str,
    directive: PolicyDirective,
    *,
    candidate_exercise_id: str | None = None,
    age_band: str = "6-8",
    allowed_exercise_ids: AbstractSet[str] | None = None,
    require_anchors: bool = True,
) -> VerificationResult:
    """Run all 5 deterministic verification layers and return an immutable verdict."""
    if type(candidate_text) is not str:
        raise TypeError(f"candidate_text must be an exact str, got {type(candidate_text).__name__}")
    if not isinstance(directive, PolicyDirective):
        raise TypeError(f"directive must be a PolicyDirective, got {type(directive).__name__}")
    band = _require_str_choice(age_band, "age_band", AGE_BANDS)
    req_anchors = _require_bool(require_anchors, "require_anchors")
    allowed_ids = (
        None
        if allowed_exercise_ids is None
        else _validate_allowed_exercise_ids(allowed_exercise_ids)
    )
    return _verify_coaching_output_checked(
        candidate_text,
        directive,
        candidate_exercise_id=candidate_exercise_id,
        age_band=band,
        allowed_ids=allowed_ids,
        require_anchors=req_anchors,
    )


__all__ = [
    "AGE_BAND_READABILITY_LIMITS",
    "DISCOURAGING_TERMS",
    "MAX_CANDIDATE_CHARS",
    "PHYSICAL_ANALOGY_MAP",
    "ReadabilityLimit",
    "VerificationResult",
    "VerifierLayer",
    "compute_flesch_kincaid_grade",
    "verify_coaching_output",
]
