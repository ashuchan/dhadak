"""Unit tests for U8 pure view models, chord finger assignment, and jargon/tone audits."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from dhadak.coach_renderer import CoachingCandidate, CoachRenderer
from dhadak.diagnosis_aggregator import FactualAnchors, FaultKind
from dhadak.drill_catalog import load_starter_drill, load_starter_drills
from dhadak.dsp import AbstainReason, Articulation, SlotAbstainReason, StringCheckResult
from dhadak.feedback_log import FeedbackLogger
from dhadak.instrument_profile import get_seed_profile
from dhadak.pedagogy_policy import DrillGraph, LadderAction, PolicyDirective, initial_ladder_state
from dhadak.practice_view_models import (
    assign_chord_fingers,
    audit_learner_text,
    build_beat_pulse_vm,
    build_chord_diagram_vm,
    build_coach_card_vm,
    build_feedback_vm,
    build_string_check_vm,
    build_strum_hit_strip_vm,
    build_tuner_bar_vm,
    safe_drill_title,
)
from dhadak.strum_scorer import OPEN_GUITAR_CHORD_VOICINGS
from dhadak.telemetry_schema import (
    DiagnosticTelemetryFrame,
    StrokeArticulation,
    StrokeEvent,
    StrokeLabel,
    TimingDrift,
    TimingDriftLabel,
)
from dhadak.tuner import TunerAbstainReason, TuneResult, TunerStatus

WEB_DIR = Path(__file__).resolve().parents[2] / "src" / "dhadak" / "web"


class _VisibleTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            text = data.strip()
            if text:
                self.chunks.append(text)


def _make_tune(status: TunerStatus, cents: float | None, idx: int | None) -> TuneResult:
    abstain = status == TunerStatus.ABSTAIN
    return TuneResult(
        status=status,
        abstain_reason=TunerAbstainReason.SILENT if abstain else TunerAbstainReason.NONE,
        has_pitch=not abstain,
        matched_string_index=idx,
        target_midi=None if abstain else 40,
        target_freq_hz=None if abstain else 82.41,
        detected_freq_hz=None if abstain else 82.41,
        cents_offset=cents,
        confidence=0.0 if abstain else 0.95,
        fundamental_salience=0.0 if abstain else 0.8,
        harmonic_salience=0.0 if abstain else 0.7,
        is_detuned=status == TunerStatus.DETUNED,
    )


def _make_frame(
    lesson_id: str,
    events: tuple[StrokeEvent, ...],
    *,
    abstain: AbstainReason = AbstainReason.NONE,
) -> DiagnosticTelemetryFrame:
    return DiagnosticTelemetryFrame(
        schema_version="1.1.0",
        instrument_profile_id="guitar_steel_standard",
        exercise_id=lesson_id,
        bar_index=0,
        meter="4/4",
        target_bpm=60.0,
        swing_ratio=0.5,
        capo_fret=0,
        loopback_offset_ms=0.0,
        loopback_source=0,  # type: ignore[arg-type]
        snr_db=20.0,
        clipping_flag=False,
        rt60_proxy_ms=120.0,
        tuning_offset_cents_max=0.0,
        confidence=0.95,
        abstain_reason=abstain,
        timing_drift=TimingDrift(0.0, 0.0, 2.0, TimingDriftLabel.ON_TIME),
        chord_switch_delay_ms=None,
        stroke_events=events,
    )


@pytest.mark.unit
def test_audit_learner_text_and_all_15_safe_drill_titles() -> None:
    assert audit_learner_text("Great steady beat!") == ()
    assert audit_learner_text("Keep pace at 80 bpm") != ()
    assert audit_learner_text("Try a barre chord") != ()
    assert audit_learner_text("That felt lazy and messy") != ()
    assert audit_learner_text("b\u0440m") != ()
    assert audit_learner_text("<think>x</think>") != ()
    assert audit_learner_text("IDMT-SMT-Guitar") != ()
    assert audit_learner_text("Keep\u200bgoing") != ()
    with pytest.raises(TypeError):
        audit_learner_text(123)  # type: ignore[arg-type]

    for lesson in load_starter_drills():
        title = safe_drill_title(lesson)
        assert audit_learner_text(title) == (), f"unsafe title for {lesson.lesson_id}: {title!r}"
        assert "lazy" not in title.lower()
        assert "bpm" not in title.lower()

    # Unmapped safe and unsafe drill title fallbacks.
    base_lesson = load_starter_drill("guitar_open_em_g_intro")
    from dataclasses import replace as dc_replace

    safe_custom = dc_replace(base_lesson, lesson_id="custom_safe_drill", title="Gentle Strum")
    unsafe_custom = dc_replace(base_lesson, lesson_id="custom_bad_drill", title="Lazy 90 bpm")
    assert safe_drill_title(safe_custom) == "Gentle Strum"
    assert safe_drill_title(unsafe_custom) == "Practice Groove"


@pytest.mark.unit
def test_tuner_bar_vm_all_states_capo_and_handedness() -> None:
    base = get_seed_profile("guitar_steel_standard")
    expected_notes = {
        0: ["E", "A", "D", "G", "B", "E"],
        2: ["F#", "B", "E", "A", "C#", "F#"],
        5: ["A", "D", "G", "C", "E", "A"],
        7: ["B", "E", "A", "D", "F#", "B"],
    }
    for capo in (0, 2, 5, 7):
        profile = base.with_overrides(capo_fret=capo, handedness="left" if capo == 7 else "right")
        idle = build_tuner_bar_vm(profile, None)
        assert idle["status"] == "idle"
        assert idle["capo_fret"] == capo
        assert idle["handedness"] == profile.handedness
        assert [s["string_number"] for s in idle["strings"]] == [1, 2, 3, 4, 5, 6]
        assert [s["note_label"] for s in idle["strings"]] == expected_notes[capo]
        assert audit_learner_text(idle["label"]) == ()

    in_tune = build_tuner_bar_vm(base, _make_tune(TunerStatus.IN_TUNE, 1.0, 0))
    assert in_tune["in_tune"] is True
    assert in_tune["string_number"] == 1
    assert in_tune["note_label"] == "E"

    flat = build_tuner_bar_vm(base, _make_tune(TunerStatus.FLAT, -10.0, 1))
    assert flat["status"] == "flat" and flat["direction"] == "low"
    assert flat["string_number"] == 2

    sharp = build_tuner_bar_vm(base, _make_tune(TunerStatus.SHARP, 12.0, 2))
    assert sharp["status"] == "sharp" and sharp["direction"] == "high"

    det_lo = build_tuner_bar_vm(base, _make_tune(TunerStatus.DETUNED, -35.0, 3))
    det_hi = build_tuner_bar_vm(base, _make_tune(TunerStatus.DETUNED, 40.0, 4))
    assert det_lo["direction"] == "low" and det_hi["direction"] == "high"

    abstain = build_tuner_bar_vm(base, _make_tune(TunerStatus.ABSTAIN, None, None))
    assert abstain["status"] == "abstain" and abstain["meter_offset"] == 0.0

    # Non-finite cents_offset and out-of-bounds matched_string_index fail safe.
    for bad_cents in (float("nan"), float("inf"), float("-inf")):
        vm_bad = build_tuner_bar_vm(base, _make_tune(TunerStatus.FLAT, bad_cents, 0))
        assert vm_bad["meter_offset"] == 0.0
    oob = build_tuner_bar_vm(base, _make_tune(TunerStatus.IN_TUNE, 0.0, 99))
    assert oob["string_number"] is None and oob["note_label"] is None
    neg_idx = build_tuner_bar_vm(base, _make_tune(TunerStatus.IN_TUNE, 0.0, -1))
    assert neg_idx["string_number"] is None and neg_idx["note_label"] is None

    for vm in (in_tune, flat, sharp, det_lo, det_hi, abstain):
        assert audit_learner_text(vm["label"]) == ()
        assert "cents" not in vm["label"].lower()


@pytest.mark.unit
def test_beat_pulse_vm_across_meters_and_zero_bpm_text() -> None:
    for lid, expected_num in (
        ("guitar_open_em_g_intro", 4),
        ("guitar_pluck_check_em_all6", 6),
        ("guitar_spanish_compas_12_intro", 12),
        ("guitar_pop_44_chuck_backbeat", 4),
    ):
        lesson = load_starter_drill(lid)
        vm = build_beat_pulse_vm(lesson, lesson.target_bpm, active_beat=1)
        assert vm["meter_num"] == expected_num
        assert len(vm["beats"]) == expected_num
        assert vm["beats"][0]["is_active"] is True
        assert vm["beat_duration_ms"] == pytest.approx(round(60_000.0 / lesson.target_bpm, 2))
        assert "bpm" not in vm["speed_label"].lower()
        assert audit_learner_text(vm["speed_label"]) == ()
        for beat in vm["beats"]:
            assert beat["accent_strength"] in ("strong", "normal", "light", "ghost")
            assert beat["gesture_icon"] in ("×", "◎", "▲", "▼", "●")
            assert audit_learner_text(beat["accent_label"]) == ()

    em_g = load_starter_drill("guitar_open_em_g_intro")
    for bad_bpm in (0.0, -60.0, True, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            build_beat_pulse_vm(em_g, bad_bpm)  # type: ignore[arg-type]


@pytest.mark.unit
def test_assign_chord_fingers_and_diagram_barre_lefty_and_percussive() -> None:
    for frets in (
        OPEN_GUITAR_CHORD_VOICINGS["Em"].valid_voicings[0],
        OPEN_GUITAR_CHORD_VOICINGS["G"].valid_voicings[0],
        OPEN_GUITAR_CHORD_VOICINGS["C"].valid_voicings[0],
        OPEN_GUITAR_CHORD_VOICINGS["D"].valid_voicings[0],
        OPEN_GUITAR_CHORD_VOICINGS["Am"].valid_voicings[0],
        OPEN_GUITAR_CHORD_VOICINGS["A"].valid_voicings[0],
        OPEN_GUITAR_CHORD_VOICINGS["E"].valid_voicings[0],
    ):
        fingers = assign_chord_fingers(frets)
        assert all(f in (-1, 0, 1, 2, 3, 4) for f in fingers)

    # All-open chord shortcut (nut_fret=0 and nut_fret=5).
    assert assign_chord_fingers((0, 0, 0, 0, 0, 0)) == (0, 0, 0, 0, 0, 0)
    assert assign_chord_fingers((5, 5, 5, 5, 5, 5), nut_fret=5) == (0, 0, 0, 0, 0, 0)
    assert assign_chord_fingers((2, 2, 2, 4, 4, 2), nut_fret=2) == (0, 0, 0, 1, 2, 0)
    nut_vm = build_chord_diagram_vm("Em", (2, 2, 2, 4, 4, 2), capo_fret=2, nut_fret=2)
    assert nut_vm["strings"][0]["marker"] == "O"
    assert nut_vm["strings"][0]["relative_fret"] == 0
    assert nut_vm["strings"][3]["marker"] == "1"
    assert nut_vm["strings"][3]["relative_fret"] == 2
    # Barre chords F, Bm, F#m.
    assert assign_chord_fingers((1, 3, 3, 2, 1, 1)) == (1, 3, 4, 2, 1, 1)
    assert assign_chord_fingers((-1, 2, 4, 4, 3, 2)) == (-1, 1, 3, 4, 2, 1)
    assert assign_chord_fingers((2, 4, 4, 2, 2, 2)) == (1, 2, 3, 1, 1, 1)

    # >4 fingers fails closed (broken barre and impossible barre with 4 higher notes).
    with pytest.raises(ValueError, match="more than 4"):
        assign_chord_fingers((1, 0, 1, 2, 3, 1))
    with pytest.raises(ValueError, match="more than 4"):
        assign_chord_fingers((1, 1, 2, 3, 4, 5))

    # Left-handed barre normalizes start_column <= end_column.
    f_left = build_chord_diagram_vm("F", (1, 3, 3, 2, 1, 1), capo_fret=2, handedness="left")
    assert f_left["barre"] is not None
    assert f_left["barre"]["start_column"] <= f_left["barre"]["end_column"]
    assert f_left["capo_label"] == "Capo 2"
    assert f_left["strings"][0]["column_index"] == 5

    # High-position chord uses base_fret > 1.
    high = build_chord_diagram_vm("A", (5, 7, 7, 6, 5, 5))
    assert high["base_fret"] == 5

    # Open 'O' and muted 'X' markers.
    c_vm = build_chord_diagram_vm("C", (-1, 3, 2, 0, 1, 0))
    assert c_vm["strings"][0]["marker"] == "X"
    assert c_vm["strings"][3]["marker"] == "O"

    # Percussive fallbacks and handedness/capo validation.
    chuck_vm = build_chord_diagram_vm("CHUCK", None)
    golpe_vm = build_chord_diagram_vm("GOLPE", None)
    palm_vm = build_chord_diagram_vm("PALM_MUTE", None)
    assert chuck_vm["is_percussive"] is True and chuck_vm["display_label"] == "Mute tap"
    assert golpe_vm["is_percussive"] is True and golpe_vm["display_label"] == "Wood tap"
    assert palm_vm["is_percussive"] is True and palm_vm["display_label"] == "Palm mute"
    assert audit_learner_text(chuck_vm["display_label"]) == ()
    assert audit_learner_text(golpe_vm["display_label"]) == ()
    assert audit_learner_text(palm_vm["display_label"]) == ()

    with pytest.raises(ValueError, match="handedness"):
        build_chord_diagram_vm("C", (-1, 3, 2, 0, 1, 0), handedness="middle")
    for bad_capo in (True, -1, 25):
        with pytest.raises((TypeError, ValueError)):
            build_chord_diagram_vm("C", (-1, 3, 2, 0, 1, 0), capo_fret=bad_capo)  # type: ignore[arg-type]


@pytest.mark.unit
def test_strum_hit_strip_all_7_states_plus_pending_and_percussive() -> None:
    lesson = load_starter_drill("guitar_pop_44_chuck_backbeat")
    pending = build_strum_hit_strip_vm(None, lesson)
    assert all(item["state"] == "pending" for item in pending)

    bar_abs = build_strum_hit_strip_vm(
        _make_frame(lesson.lesson_id, (), abstain=AbstainReason.SILENT), lesson
    )
    assert all(item["state"] == "abstain" for item in bar_abs)

    def _ev(
        slot: int,
        expected: StrokeLabel,
        detected: StrokeLabel,
        *,
        err_ms: float = 0.0,
        art: StrokeArticulation = StrokeArticulation.CLEAN,
        slot_abs: SlotAbstainReason = SlotAbstainReason.NONE,
    ) -> StrokeEvent:
        return StrokeEvent(
            slot=slot,
            expected=expected,
            detected=detected,
            dir_conf=0.9,
            onset_err_ms=err_ms,
            rms_rel_db=0.0,
            accent_ok=True,
            articulation=art,
            strings_missing=(),
            extra_open_strings=(),
            slot_abstain_reason=slot_abs,
        )

    frame = _make_frame(
        lesson.lesson_id,
        (
            _ev(0, StrokeLabel.DOWN, StrokeLabel.DOWN, err_ms=-15.0),  # exact early boundary
            _ev(1, StrokeLabel.UP, StrokeLabel.UP, err_ms=-20.0),  # early
            _ev(2, StrokeLabel.CHUCK, StrokeLabel.CHUCK, art=StrokeArticulation.CHUCK),  # mute ok
            _ev(3, StrokeLabel.UP, StrokeLabel.UP, err_ms=15.0),  # exact late boundary
            _ev(4, StrokeLabel.DOWN, StrokeLabel.MISSED, art=StrokeArticulation.MISSED),  # missed
            _ev(5, StrokeLabel.UP, StrokeLabel.UP, art=StrokeArticulation.BUZZ),  # buzz
            _ev(6, StrokeLabel.PALM_MUTE, StrokeLabel.PALM_MUTE, art=StrokeArticulation.CLEAN),
            # slot 7 intentionally omitted -> pending
        ),
    )
    strip = build_strum_hit_strip_vm(frame, lesson)
    assert [item["state"] for item in strip] == [
        "early",
        "early",
        "correct",
        "late",
        "missed",
        "buzz",
        "correct",
        "pending",
    ]
    assert strip[2]["label"] == "Nice mute"
    assert strip[6]["label"] == "Nice mute"

    dead_frame = _make_frame(
        lesson.lesson_id,
        (_ev(0, StrokeLabel.DOWN, StrokeLabel.DOWN, art=StrokeArticulation.DEAD),),
    )
    assert build_strum_hit_strip_vm(dead_frame, lesson)[0]["state"] == "dead"

    slot_abs_frame = _make_frame(
        lesson.lesson_id,
        (_ev(0, StrokeLabel.DOWN, StrokeLabel.DOWN, slot_abs=SlotAbstainReason.SPEECH_BLEED),),
    )
    assert build_strum_hit_strip_vm(slot_abs_frame, lesson)[0]["state"] == "abstain"
    for item in strip:
        assert audit_learner_text(item["label"]) == ()


@pytest.mark.unit
def test_coach_card_string_check_and_feedback_vms(tmp_path: Path) -> None:
    graph = DrillGraph(load_starter_drills())
    state = initial_ladder_state(graph)
    lesson = graph.get_lesson(state.current_exercise_id)
    directive = PolicyDirective(
        directive_id="0" * 64,
        primary_fault=FaultKind.NONE,
        exercise_id=lesson.lesson_id,
        simplification_tier=lesson.simplification_tiers[state.simplification_tier_index],
        target_bpm=state.current_bpm,
        factual_anchors=FactualAnchors(),
        abstain_reason=AbstainReason.NONE,
        retune_required=False,
        pause_session=False,
        fatigue_break_nudge=True,
        ladder_action=LadderAction.SIMPLIFY,
        detected_faults=(FaultKind.NONE,),
        next_state=state,
    )

    # Template floor: ai_badge_required is strictly False.
    tmpl_renderer = CoachRenderer(drill_graph=graph, default_age_band=lesson.target_age_band)
    tmpl = tmpl_renderer.render(directive, bar_index=0, drill_seed=7)
    card_tmpl = build_coach_card_vm(tmpl, directive, has_next_drill=True, can_simplify=True)
    assert card_tmpl["ai_badge_required"] is False
    assert card_tmpl["ai_badge_label"] is None
    assert card_tmpl["auto_simplified"] is True
    assert card_tmpl["fatigue_break"] is True
    assert card_tmpl["pause_session"] is False
    assert card_tmpl["show_next_drill"] is True
    assert card_tmpl["show_simplify"] is True

    # Verified LLM candidate: ai_badge_required is True.
    class _GoodProvider:
        def propose_candidate(
            self, _d: object, _s: object, *, age_band: str, bar_index: int, drill_seed: int
        ) -> CoachingCandidate:
            return CoachingCandidate(
                text_template="Keep your hand soft and tap one steady beat!",
                exercise_id=lesson.lesson_id,
            )

    llm_renderer = CoachRenderer(
        provider=_GoodProvider(), drill_graph=graph, default_age_band=lesson.target_age_band
    )
    llm = llm_renderer.render(directive, bar_index=0, drill_seed=7)
    card_llm = build_coach_card_vm(llm, directive, has_next_drill=False, can_simplify=False)
    assert card_llm["ai_badge_required"] is True
    assert card_llm["ai_badge_label"] == "AI Practice Helper"

    # String-check VM uses 1-based string numbers and U3 verdicts.
    profile = get_seed_profile("guitar_steel_standard")
    res = {
        0: StringCheckResult(
            Articulation.CLEAN, AbstainReason.NONE, 400, 400, 1.0, 0.0, 0.9, 0.2, 0.9
        ),
        1: StringCheckResult(
            Articulation.BUZZ, AbstainReason.NONE, 400, 380, 0.9, 0.5, 0.8, 0.3, 0.9
        ),
        2: StringCheckResult(
            Articulation.DEAD, AbstainReason.NONE, 400, 90, 0.2, 0.1, 0.3, 0.1, 0.9
        ),
        3: StringCheckResult(
            Articulation.ABSTAIN, AbstainReason.SILENT, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0
        ),
    }
    sc_vm = build_string_check_vm(profile, res, prompt_active=True)
    assert [s["string_number"] for s in sc_vm["strings"]] == [1, 2, 3, 4, 5, 6]
    assert [s["state"] for s in sc_vm["strings"]] == [
        "clean",
        "buzz",
        "dead",
        "abstain",
        "pending",
        "pending",
    ]
    assert audit_learner_text(sc_vm["prompt_label"]) == ()
    sc_idle = build_string_check_vm(profile, {}, prompt_active=False)
    assert sc_idle["prompt_active"] is False
    assert audit_learner_text(sc_idle["prompt_label"]) == ()
    for st in sc_vm["strings"]:
        assert audit_learner_text(st["label"]) == ()

    # Feedback VM disables when no bar scored, when already_logged, or at 5/5.
    logger = FeedbackLogger(tmp_path / "fb", session_id="s_vm")
    vm_no_bar = build_feedback_vm(logger, has_scored_bar=False)
    assert vm_no_bar["disabled"] is True and vm_no_bar["count"] == 0
    assert vm_no_bar["max_entries"] == 5 and vm_no_bar["remaining"] == 5
    assert vm_no_bar["remaining_label"] == "5 of 5 left"
    vm_dup = build_feedback_vm(logger, has_scored_bar=True, already_logged=True)
    assert vm_dup["disabled"] is True and vm_dup["already_logged"] is True
    assert build_feedback_vm(logger, has_scored_bar=True, already_logged=False)["disabled"] is False
    for idx in range(5):
        logger.record(
            {
                "exercise_id": lesson.lesson_id,
                "bar_index": idx,
                "fault_enum": FaultKind.NONE.name,
                "profile_id": "guitar_steel_standard",
                "snr_bucket": "good",
                "abstain_enum": AbstainReason.NONE.name,
            }
        )
    assert build_feedback_vm(logger, has_scored_bar=True)["disabled"] is True


@pytest.mark.unit
def test_static_web_html_and_js_pass_jargon_and_tone_audit() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    parser = _VisibleTextExtractor()
    parser.feed(html)
    for chunk in parser.chunks:
        assert audit_learner_text(chunk) == (), f"HTML jargon/tone leak: {chunk!r}"

    # Verify no inline script/style/event attributes, no CDN URLs, no web storage APIs.
    assert "http://" not in html and "https://" not in html
    assert not re.search(r"\bon[a-z]+\s*=", html, re.IGNORECASE)
    assert "<style" not in html.lower()

    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    for forbidden in (
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "Function(",
        "document.cookie",
        "caches",
        "eval(",
    ):
        assert forbidden not in js

    # Extract actual learner-facing quoted literals assigned/passed to text sinks in app.js.
    ui_literals = re.findall(
        r"""(?:showNotice|textContent\s*=|aria-label",\s*)\(?["']([^"']+)["']""",
        js,
    )
    assert ui_literals
    for literal in ui_literals:
        assert audit_learner_text(literal) == (), f"JS jargon/tone leak: {literal!r}"
    # Also scan status label map values directly.
    for match in re.findall(r":\s*\"([A-Z][^\"]{2,80})\"", js):
        assert audit_learner_text(match) == (), f"JS map label leak: {match!r}"
