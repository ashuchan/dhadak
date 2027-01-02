"""Fail-closed ``CoachRenderer`` adapter interface for optional v1 LLM phrasing.

Always guarantees verified zero-jargon ELI5 coaching output in <5 ms p95 using
the deterministic template bank whenever no provider is attached or a candidate fails
any validation or verification layer. ``ai_badge_required`` is strictly ``True`` iff
verified LLM prose is emitted (Reg. (EU) 2026/1744).
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from dhadak.diagnosis_aggregator import _require_nonneg_strict_int
from dhadak.eli5_templates import (
    _MAX_ACTION_CUE_LEN,
    SLOT_FREE_SITUATIONS,
    CoachingSituation,
    _require_slot_value,
    inject_prose_slots,
    render_template,
    resolve_situation,
)
from dhadak.output_verifier import (
    VerificationResult,
    _validate_allowed_exercise_ids,
    _verify_coaching_output_checked,
)
from dhadak.pedagogy_policy import DrillGraph, PolicyDirective
from dhadak.tab_json_license import require_tab_id
from dhadak.tab_json_schema import AGE_BANDS
from dhadak.telemetry_schema import TimingDriftLabel, _require_bool, _require_str_choice

_SAFETY_TEMPLATE_ONLY_SITUATIONS: frozenset[CoachingSituation] = frozenset(
    {
        CoachingSituation.PAIN_BREAK,
        CoachingSituation.RETUNE,
        CoachingSituation.ABSTAIN,
    }
)


@dataclass(frozen=True)
class CoachingCandidate:
    """Untrusted candidate returned by a ``CoachCandidateProvider``.

    Validation is performed fail-closed by ``CoachRenderer`` so malformed provider
    outputs silently fall back to the deterministic template bank instead of raising.
    """

    text_template: str
    exercise_id: str
    source: str = "llm"


@runtime_checkable
class CoachCandidateProvider(Protocol):
    """Pluggable provider protocol for optional v1 local LLM phrasing (e.g. Qwen3)."""

    def propose_candidate(
        self,
        directive: PolicyDirective,
        situation: CoachingSituation,
        *,
        age_band: str,
        bar_index: int,
        drill_seed: int,
    ) -> CoachingCandidate | None: ...


@dataclass(frozen=True)
class RenderedCoaching:
    """Immutable, verified coaching message ready for display.

    Note for v1 telemetry: ``rejected_verification.reasons`` may include short snippets
    of rejected LLM text strictly for volatile-RAM diagnostics; never persist or transmit
    those reasons verbatim in "Report coaching message" payloads (ADR-0001 Appendix G
    permits only ``reason_enum``, ``directive_id``, ``template_or_llm_hash``,
    ``pack_version``, and ``locale``).
    """

    text: str
    exercise_id: str
    situation: CoachingSituation
    source: Literal["template", "llm"]
    used_fallback: bool
    ai_badge_required: bool
    variant_index: int | None
    verification: VerificationResult
    fallback_reason: str | None = None
    rejected_verification: VerificationResult | None = None

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise TypeError(f"text must be a str, got {type(self.text).__name__}")
        if not self.text.strip():
            raise ValueError("text must be non-empty")
        if type(self.exercise_id) is not str:
            raise TypeError(f"exercise_id must be a str, got {type(self.exercise_id).__name__}")
        require_tab_id(self.exercise_id, "exercise_id")
        if not isinstance(self.situation, CoachingSituation):
            raise TypeError(
                f"situation must be a CoachingSituation, got {type(self.situation).__name__}"
            )
        if type(self.source) is not str:
            raise TypeError(f"source must be a str, got {type(self.source).__name__}")
        if self.source not in ("template", "llm"):
            raise ValueError(f"source must be 'template' or 'llm', got {self.source!r}")
        used_fb = _require_bool(self.used_fallback, "used_fallback")
        ai_badge = _require_bool(self.ai_badge_required, "ai_badge_required")
        if ai_badge != (self.source == "llm" and not used_fb):
            raise ValueError(
                "ai_badge_required must be True iff source == 'llm' and used_fallback is False"
            )
        if used_fb:
            if self.source != "template":
                raise ValueError("used_fallback=True requires source == 'template'")
            if type(self.fallback_reason) is not str or not self.fallback_reason.strip():
                raise ValueError("used_fallback=True requires a non-empty fallback_reason")
            if self.fallback_reason == "verifier_rejected":
                if self.rejected_verification is None:
                    raise ValueError(
                        "fallback_reason='verifier_rejected' requires rejected_verification"
                    )
            elif self.rejected_verification is not None:
                raise ValueError(
                    "rejected_verification is only allowed when "
                    "fallback_reason == 'verifier_rejected'"
                )
        elif self.fallback_reason is not None or self.rejected_verification is not None:
            raise ValueError(
                "fallback_reason and rejected_verification must be None when used_fallback is False"
            )
        if self.rejected_verification is not None and (
            type(self.rejected_verification) is not VerificationResult
            or self.rejected_verification.passed
        ):
            raise ValueError("rejected_verification must be a failed VerificationResult or None")
        if self.source == "llm":
            if self.variant_index is not None:
                raise ValueError("variant_index must be None when source == 'llm'")
        else:
            _require_nonneg_strict_int(self.variant_index, "variant_index")
        if type(self.verification) is not VerificationResult or not self.verification.passed:
            raise ValueError("verification must be a passed VerificationResult")


class CoachRenderer:
    """Fail-closed renderer composing optional candidate phrasing with the 5-layer verifier."""

    def __init__(
        self,
        *,
        provider: CoachCandidateProvider | None = None,
        drill_graph: DrillGraph | None = None,
        allowed_exercise_ids: AbstractSet[str] | None = None,
        default_age_band: str = "6-8",
    ) -> None:
        self._default_age_band = _require_str_choice(
            default_age_band, "default_age_band", AGE_BANDS
        )
        if drill_graph is not None and allowed_exercise_ids is not None:
            raise ValueError("pass at most one of drill_graph or allowed_exercise_ids")
        if drill_graph is not None:
            if not isinstance(drill_graph, DrillGraph):
                raise TypeError(
                    f"drill_graph must be a DrillGraph or None, got {type(drill_graph).__name__}"
                )
            self._allowed_exercise_ids: frozenset[str] | None = frozenset(drill_graph.topo_order)
        elif allowed_exercise_ids is not None:
            self._allowed_exercise_ids = _validate_allowed_exercise_ids(allowed_exercise_ids)
        else:
            self._allowed_exercise_ids = None

        # Check callability directly; @runtime_checkable Protocols only check attribute presence.
        if provider is not None and not callable(getattr(provider, "propose_candidate", None)):
            raise TypeError(
                "provider must expose a callable propose_candidate method, "
                f"got {type(provider).__name__}"
            )
        self._provider = provider

    def _try_provider(
        self,
        provider: CoachCandidateProvider,
        directive: PolicyDirective,
        resolved_situation: CoachingSituation,
        *,
        age_band: str,
        bar_index: int,
        drill_seed: int,
        action_cue: str | None,
        require_anchors: bool,
    ) -> RenderedCoaching | tuple[str, VerificationResult | None]:
        try:
            candidate = provider.propose_candidate(
                directive,
                resolved_situation,
                age_band=age_band,
                bar_index=bar_index,
                drill_seed=drill_seed,
            )
        except Exception:
            return ("provider_error", None)
        if candidate is None:
            return ("provider_none", None)
        try:
            if type(candidate) is not CoachingCandidate:
                return ("invalid_candidate", None)
            text_template = candidate.text_template
            cand_exercise_id = candidate.exercise_id
            cand_source = candidate.source
        except Exception:
            return ("invalid_candidate", None)
        if (
            type(text_template) is not str
            or type(cand_exercise_id) is not str
            or type(cand_source) is not str
            or cand_source != "llm"
        ):
            return ("invalid_candidate", None)
        try:
            rendered = inject_prose_slots(
                text_template,
                directive.factual_anchors,
                action_cue=action_cue,
                situation=resolved_situation,
            )
        except (TypeError, ValueError):
            return ("slot_injection_error", None)
        verification = _verify_coaching_output_checked(
            rendered,
            directive,
            candidate_exercise_id=cand_exercise_id,
            age_band=age_band,
            allowed_ids=self._allowed_exercise_ids,
            require_anchors=require_anchors,
            prevalidated=True,
        )
        if not verification.passed:
            return ("verifier_rejected", verification)
        return RenderedCoaching(
            text=rendered,
            exercise_id=directive.exercise_id,
            situation=resolved_situation,
            source="llm",
            used_fallback=False,
            ai_badge_required=True,
            variant_index=None,
            verification=verification,
        )

    def _render_template_floor(
        self,
        directive: PolicyDirective,
        resolved_situation: CoachingSituation,
        *,
        age_band: str,
        bar_index: int,
        drill_seed: int,
        action_cue: str | None,
        require_anchors: bool,
        fallback_reason: str | None,
        rejected_verification: VerificationResult | None,
    ) -> RenderedCoaching:
        selection = render_template(
            resolved_situation,
            directive.factual_anchors,
            bar_index=bar_index,
            drill_seed=drill_seed,
            action_cue=action_cue,
        )
        verification = _verify_coaching_output_checked(
            selection.rendered_text,
            directive,
            candidate_exercise_id=None,
            age_band=age_band,
            allowed_ids=self._allowed_exercise_ids,
            require_anchors=require_anchors,
            prevalidated=True,
        )
        if not verification.passed:
            raise RuntimeError(
                f"built-in template floor failed verification for {resolved_situation.value!r}: "
                f"{verification.reasons}"
            )
        return RenderedCoaching(
            text=selection.rendered_text,
            exercise_id=directive.exercise_id,
            situation=resolved_situation,
            source="template",
            used_fallback=fallback_reason is not None,
            ai_badge_required=False,
            variant_index=selection.variant_index,
            verification=verification,
            fallback_reason=fallback_reason,
            rejected_verification=rejected_verification,
        )

    def render(
        self,
        directive: PolicyDirective,
        *,
        bar_index: int,
        drill_seed: int,
        age_band: str | None = None,
        situation: CoachingSituation | None = None,
        timing_drift: TimingDriftLabel | None = None,
        is_missed_strum: bool = False,
        is_dead_string: bool = False,
        is_choppy_pause: bool = False,
        action_cue: str | None = None,
    ) -> RenderedCoaching:
        """Render one verified ELI5 coaching message, failing closed to templates."""
        if not isinstance(directive, PolicyDirective):
            raise TypeError(f"directive must be a PolicyDirective, got {type(directive).__name__}")
        bar = _require_nonneg_strict_int(bar_index, "bar_index")
        seed = _require_nonneg_strict_int(drill_seed, "drill_seed")
        eff_age_band = (
            self._default_age_band
            if age_band is None
            else _require_str_choice(age_band, "age_band", AGE_BANDS)
        )
        if (
            self._allowed_exercise_ids is not None
            and directive.exercise_id not in self._allowed_exercise_ids
        ):
            raise ValueError(
                f"directive.exercise_id {directive.exercise_id!r} is not in allowed_exercise_ids"
            )
        resolved_situation = resolve_situation(
            directive,
            situation=situation,
            timing_drift=timing_drift,
            is_missed_strum=is_missed_strum,
            is_dead_string=is_dead_string,
            is_choppy_pause=is_choppy_pause,
        )
        require_anchors = resolved_situation not in SLOT_FREE_SITUATIONS

        safe_action_cue: str | None = None
        if action_cue is not None:
            # Coerce malformed caller action_cue once before calling any provider so caller bugs
            # never waste inference budget or skew provider fallback-rate telemetry.
            try:
                safe_action_cue = _require_slot_value(
                    action_cue, "action_cue", max_len=_MAX_ACTION_CUE_LEN
                )
            except (TypeError, ValueError):
                safe_action_cue = None

        fallback_reason: str | None = None
        rejected_verification: VerificationResult | None = None
        if (
            self._provider is not None
            and resolved_situation not in _SAFETY_TEMPLATE_ONLY_SITUATIONS
        ):
            outcome = self._try_provider(
                self._provider,
                directive,
                resolved_situation,
                age_band=eff_age_band,
                bar_index=bar,
                drill_seed=seed,
                action_cue=safe_action_cue,
                require_anchors=require_anchors,
            )
            if isinstance(outcome, RenderedCoaching):
                return outcome
            fallback_reason, rejected_verification = outcome

        return self._render_template_floor(
            directive,
            resolved_situation,
            age_band=eff_age_band,
            bar_index=bar,
            drill_seed=seed,
            action_cue=safe_action_cue,
            require_anchors=require_anchors,
            fallback_reason=fallback_reason,
            rejected_verification=rejected_verification,
        )


__all__ = [
    "CoachCandidateProvider",
    "CoachRenderer",
    "CoachingCandidate",
    "RenderedCoaching",
]
