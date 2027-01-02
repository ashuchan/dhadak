"""Stage 1 Gate cross-unit integration suite (real U1-U8, fixed-seed 48 kHz PCM, zero mocks)."""

from __future__ import annotations

import base64
import contextlib
import json
import math
import sys
import threading
import urllib.error
import urllib.request
from array import array
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from dhadak.audio_capture import (
    NATIVE_SAMPLE_RATE_HZ,
    AudioCaptureSession,
    DhadakAudioError,
    DhadakStatus,
    LoopbackSource,
    estimate_loopback_offset_ms,
)
from dhadak.coach_renderer import CoachingCandidate, CoachRenderer
from dhadak.diagnosis_aggregator import (
    DiagnosisSummary,
    FactualAnchors,
    FaultKind,
    aggregate_diagnosis,
)
from dhadak.drill_catalog import load_starter_drill, load_starter_drills
from dhadak.dsp import AbstainReason, SlotAbstainReason, cancel_clicks, evaluate_bar_health
from dhadak.eli5_templates import CoachingSituation
from dhadak.feedback_log import (
    FEEDBACK_KEYS,
    SNR_BUCKETS,
    FeedbackEntry,
    FeedbackLogger,
    bucket_snr_db,
)
from dhadak.instrument_profile import get_seed_profile
from dhadak.output_verifier import VerifierLayer
from dhadak.pedagogy_policy import (
    DrillGraph,
    LadderAction,
    PolicyDirective,
    evaluate_policy,
    initial_ladder_state,
)
from dhadak.practice_server import create_practice_server
from dhadak.practice_session import PracticeSession, lesson_to_strum_request
from dhadak.practice_view_models import SAFE_DRILL_TITLES, audit_learner_text
from dhadak.strum_scorer import score_strum_bar, score_strum_bar_json
from dhadak.tab_json_schema import TabLesson
from dhadak.telemetry_schema import (
    StrokeArticulation,
    StrokeLabel,
    from_json,
    validate_telemetry_json,
)
from dhadak.tuner import TunerStatus, evaluate_tuning
from tests.fixtures.audio_synth import (
    add_fft_pink_noise,
    add_pink_noise,
    generate_chord_strum,
    generate_metronome_click_track,
    generate_mute_burst,
    generate_string_pluck,
)
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
_STD_TUNING = (40, 45, 50, 55, 59, 64)
_DEFAULT_ACCENT_GAINS = {"strong": 1.0, "normal": 0.55, "light": 0.30, "ghost": 0.25}


def _midi_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _mix_into(dst: array, src: array, *, offset_samples: int = 0, gain: float = 1.0) -> None:
    limit = min(len(dst), offset_samples + len(src))
    for i in range(max(0, offset_samples), limit):
        dst[i] = max(-1.0, min(1.0, dst[i] + src[i - offset_samples] * gain))


def _grid_time_s(beat_slot: str, bpm: float, swing_ratio: float) -> float:
    """Return expected slot onset (s), matching slot_expected_time_ms in core/src/strum_align.cpp.

    Kept local instead of importing `_expected_grid_ms` to avoid a circular test oracle.
    """
    beat_pos = float(Decimal(beat_slot) - Decimal(1))
    beat_dur_ms = 60_000.0 / bpm
    whole = float(int(beat_pos + 1e-9))
    frac = max(0.0, beat_pos - whole)
    eff_frac = frac
    if abs(frac - 0.5) < 1e-3:
        eff_frac = swing_ratio
    elif abs(frac - 0.25) < 1e-3:
        eff_frac = 0.5 * swing_ratio
    elif abs(frac - 0.75) < 1e-3:
        eff_frac = 0.5 + 0.5 * swing_ratio
    return (whole + eff_frac) * beat_dur_ms / 1000.0


def _synth_lesson_bar(
    lesson: TabLesson,
    *,
    capo_fret: int = 0,
    bpm: float | None = None,
    onset_offsets_s: Sequence[float] | None = None,
    omitted_slots: Sequence[int] = (),
    string_modes: Sequence[str] | None = None,
    accent_gains: Mapping[str, float] | None = None,
    pluck_dur_s: float = 0.7,
    seed: int = 0,
) -> array:
    resolved_bpm = lesson.target_bpm if bpm is None else bpm
    duration_s = lesson.meter.num * (60.0 / resolved_bpm)
    n_samples = int(round(duration_s * NATIVE_SAMPLE_RATE_HZ))
    buf = array("f", [0.0]) * n_samples
    omitted = set(omitted_slots)
    gains = _DEFAULT_ACCENT_GAINS if accent_gains is None else accent_gains
    for idx, ev in enumerate(lesson.events):
        if idx in omitted:
            continue
        offset_s = 0.0 if onset_offsets_s is None else onset_offsets_s[idx]
        onset_s = max(
            0.0,
            _grid_time_s(ev.beat_slot, resolved_bpm, lesson.meter.swing_ratio) + offset_s,
        )
        if ev.gesture.type == "chuck":
            seg = generate_mute_burst(
                duration_s,
                onset_s=onset_s,
                kind="chuck",
                tau_ms=30.0,
                peak_dbfs=-10.0,
                seed=seed + idx * 17,
            )
            _mix_into(buf, seg, gain=1.0)
            continue
        frets = ev.voicings_for("guitar_steel_standard")[0]
        direction = "D" if ev.gesture.direction == "down" else "U"
        gain = gains[ev.accent]
        seg = generate_chord_strum(
            _STD_TUNING,
            frets,
            capo_fret=capo_fret,
            onset_s=onset_s,
            direction=direction,
            duration_s=duration_s,
            pluck_dur_s=pluck_dur_s,
            gain=gain,
            string_modes=string_modes,
            seed=seed + idx * 17,
        )
        _mix_into(buf, seg, gain=1.0)
    return buf


def _roundtrip_dual_ring(
    ref_buf: array,
    mic_buf: array,
    *,
    ring_capacity: int = 262_144,
) -> tuple[array, array]:
    with AudioCaptureSession(
        ring_capacity=ring_capacity,
        loopback_source=LoopbackSource.CHIRP_SAFE_DB,
    ) as session:
        session.push_ref(ref_buf, 0)
        session.push_mic(mic_buf, 0)
        popped_ref, ref_ts = session.pop_ref(len(ref_buf))
        popped_mic, mic_ts = session.pop_mic(len(mic_buf))
        assert ref_ts == 0 and mic_ts == 0
        assert popped_ref == ref_buf
        assert popped_mic == mic_buf
        assert session.dropped_ref == 0 and session.dropped_mic == 0
        assert session.ref_size == 0 and session.mic_size == 0
        # Assert C++ zero-wipe while the handle is still live (close() short-circuits to True).
        session.stop()
        assert session.is_active is False
        assert session.is_wiped is True
        return popped_ref, popped_mic


def _assert_snapshot_clean_and_jargon_free(snap: Mapping[str, Any]) -> None:
    assert snap["coach_card"]["ai_badge_required"] is False
    texts = [
        snap["coach_card"]["text"],
        snap["drill_title"],
        snap["tuner"]["label"],
        snap["chord_diagram"]["display_label"],
        snap["string_check"]["prompt_label"],
        *(item["label"] for item in snap["string_check"]["strings"]),
        *(item["label"] for item in snap["hit_strip"]),
    ]
    for text in texts:
        assert audit_learner_text(text) == (), f"jargon leak in {text!r}"


def _new_session(
    stack: contextlib.ExitStack,
    tmp_path: Path,
    name: str,
    *,
    exercise_id: str | None = None,
) -> PracticeSession:
    session = PracticeSession(exercise_id=exercise_id, feedback_dir=tmp_path / f"fb_{name}")
    stack.callback(session.close)
    session.start_mic(permission_granted=True)
    return session


def _encode_pcm(samples: array) -> str:
    payload = array("f", samples)
    if sys.byteorder != "little":  # pragma: no cover
        payload.byteswap()
    return base64.b64encode(payload.tobytes()).decode("ascii")


def _http_post_json(
    base_url: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps({} if payload is None else payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        with exc:
            raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError as err:
            raise AssertionError(
                f"POST {path} returned non-JSON HTTP {exc.code}: {raw[:200]!r}"
            ) from err


def _assert_single_low_snr_feedback(fb_dir: Path) -> dict[str, Any]:
    files = list(fb_dir.glob("feedback_*.json"))
    assert len(files) == 1, f"expected 1 feedback file in {fb_dir}, got {files}"
    records = json.loads(files[0].read_text(encoding="utf-8"))
    assert len(records) == 1, f"expected 1 feedback record in {files[0]}, got {records}"
    assert set(records[0].keys()) == FEEDBACK_KEYS, records[0]
    assert records[0]["abstain_enum"] == "LOW_SNR", records[0]
    return records[0]


class _RecordingProvider:
    def __init__(self, candidate: CoachingCandidate) -> None:
        self._candidate = candidate
        self.call_count = 0

    def propose_candidate(
        self,
        directive: PolicyDirective,
        situation: CoachingSituation,
        *,
        age_band: str,
        bar_index: int,
        drill_seed: int,
    ) -> CoachingCandidate:
        self.call_count += 1
        return self._candidate


@pytest.mark.integration
def test_stage1_low_level_u1_to_u8_loopback_click_cancel_15_drills_and_verifier(
    tmp_path: Path,
) -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        # U1: Dual SPSC loopback offset recovery (60 ms delay) with live C++ wipe check.
        delay_ms = 60.0
        delay_samples = int(round(delay_ms * NATIVE_SAMPLE_RATE_HZ / 1000.0))
        cal_ref = generate_metronome_click_track(
            [0.0, 0.11, 0.29, 0.67], duration_s=1.2, amplitude=0.6
        )
        cal_mic = array("f", [0.0]) * len(cal_ref)
        _mix_into(cal_mic, cal_ref, offset_samples=delay_samples, gain=0.8)
        p_cal_ref, p_cal_mic = _roundtrip_dual_ring(cal_ref, cal_mic, ring_capacity=131_072)
        est_loop_ms = estimate_loopback_offset_ms(p_cal_ref, p_cal_mic)
        assert abs(est_loop_ms - delay_ms) <= 5.0, (
            f"loopback offset {est_loop_ms:.2f} ms deviated from {delay_ms:.2f} ms"
        )

        # U2: Clean E2 tuning through dual SPSC ring buffer.
        e2 = generate_string_pluck(_midi_freq(40), 0.45, seed=1)
        _, e2_cap = _roundtrip_dual_ring(e2, e2, ring_capacity=65_536)
        tune = evaluate_tuning(e2_cap, guitar, string_index=0)
        assert tune.status == TunerStatus.IN_TUNE
        assert tune.is_detuned is False
        assert tune.cents_offset is not None
        tuning_cents = max(0.0, abs(tune.cents_offset))

        # U3: Delayed metronome click cancellation (>= 15 dB reduction) on Em -> G bar.
        em_g = load_starter_drill("guitar_open_em_g_intro")
        clean_bar = _synth_lesson_bar(em_g, seed=11)
        ref_clicks = generate_metronome_click_track(
            [0.25, 1.25, 2.25, 3.25], duration_s=4.0, amplitude=0.85
        )
        mic_bleed = array("f", clean_bar)
        _mix_into(mic_bleed, ref_clicks, offset_samples=1200, gain=0.55)
        ref_cap, mic_cap = _roundtrip_dual_ring(ref_clicks, mic_bleed, ring_capacity=262_144)
        cancelled = cancel_clicks(mic_cap, ref_cap, delay_samples=1200)
        assert cancelled.filter_applied is True
        e_before = 0.0
        e_after = 0.0
        # 12 ms window spans the residual click impulse after the 1200-sample delay.
        click_win_samples = int(round(0.012 * NATIVE_SAMPLE_RATE_HZ))
        for t0 in (0.25, 1.25, 2.25, 3.25):
            start = int(round(t0 * NATIVE_SAMPLE_RATE_HZ)) + 1200
            for i in range(start, min(len(clean_bar), start + click_win_samples)):
                e_before += (mic_cap[i] - clean_bar[i]) ** 2
                e_after += (cancelled.samples[i] - clean_bar[i]) ** 2
        reduction_db = 10.0 * math.log10(e_before / max(1e-18, e_after))
        assert reduction_db >= 15.0, f"click reduction {reduction_db:.2f} dB < 15.0 dB"
        assert (
            evaluate_bar_health(
                cancelled.samples, tuning_offset_cents_max=tuning_cents
            ).abstain_reason
            == AbstainReason.NONE
        )

        # U4: Strum scorer JSON + schema round-trip.
        req = lesson_to_strum_request(
            em_g,
            guitar,
            bar_index=0,
            current_bpm=em_g.target_bpm,
            tuning_offset_cents_max=tuning_cents,
        )
        raw_json = score_strum_bar_json(cancelled.samples, guitar, req)
        validate_telemetry_json(raw_json)
        f_clean = from_json(raw_json)
        assert f_clean.wrist_vision_summary is None
        assert f_clean.abstain_reason == AbstainReason.NONE

        # U5: Full 15-drill prerequisite-ordered DAG catalog.
        graph = DrillGraph(load_starter_drills())
        assert len(graph.lessons) == 15
        positions = {lid: idx for idx, lid in enumerate(graph.topo_order)}
        for lesson in graph.lessons:
            for prereq in lesson.prerequisites:
                assert positions[prereq] < positions[lesson.lesson_id]

        # U6: Clean -> noisy room (SNR < 10 dB) abstention preserves clean_streak -> SPEED_UP.
        state0 = initial_ladder_state(graph)
        d_clean = evaluate_policy(aggregate_diagnosis([f_clean], lesson=em_g), state0, graph)
        assert d_clean.ladder_action == LadderAction.CLEAN_PROGRESS
        assert d_clean.next_state.clean_streak == 1

        noisy_bar = add_fft_pink_noise(clean_bar, snr_db=4.0, seed=7)
        f_noisy = from_json(score_strum_bar_json(noisy_bar, guitar, req))
        assert f_noisy.abstain_reason == AbstainReason.LOW_SNR
        d_abs = evaluate_policy(
            aggregate_diagnosis([f_noisy], lesson=em_g), d_clean.next_state, graph
        )
        assert d_abs.ladder_action == LadderAction.PAUSE_ABSTAIN
        assert d_abs.next_state.clean_streak == 1

        d_clean2 = evaluate_policy(
            aggregate_diagnosis([f_clean], lesson=em_g), d_abs.next_state, graph
        )
        d_speed = evaluate_policy(
            aggregate_diagnosis([f_clean], lesson=em_g), d_clean2.next_state, graph
        )
        assert d_speed.ladder_action == LadderAction.SPEED_UP
        assert d_speed.target_bpm == 63.0

        # U7: Safety-template-only gate skips provider on ABSTAIN.
        safety_provider = _RecordingProvider(
            CoachingCandidate("Great BPM tempo!", d_abs.exercise_id, source="llm")
        )
        r_abs = CoachRenderer(provider=safety_provider, drill_graph=graph).render(
            d_abs, bar_index=1, drill_seed=3
        )
        assert safety_provider.call_count == 0
        assert r_abs.source == "template"
        assert r_abs.used_fallback is False
        assert r_abs.ai_badge_required is False
        assert r_abs.verification.passed is True

        # U7: Adversarial providers on non-safety directives (jargon, wrong id, polarity flip).
        dir_summary = DiagnosisSummary(
            exercise_id=em_g.lesson_id,
            instrument_profile_id=guitar.profile_id,
            window_bar_count=1,
            scored_bar_count=1,
            abstained_bar_count=0,
            bar_indices=(0,),
            scorable_event_count=4,
            abstained_event_count=0,
            detected_faults=(FaultKind.STROKE_DIRECTION,),
            abstain_reason=AbstainReason.NONE,
            retune_required=False,
            all_abstained=False,
            is_clean_rep=False,
            has_playing_fault=True,
            pain_stop=False,
            wrist_vision_present=False,
            factual_anchors=FactualAnchors(chord="Em", direction="down", count=1),
            anchors_by_fault=(
                (FaultKind.STROKE_DIRECTION, FactualAnchors(chord="Em", direction="down", count=1)),
            ),
        )
        d_dir = evaluate_policy(dir_summary, state0, graph)
        adversarial_cases = (
            (
                d_clean,
                CoachingCandidate("Great BPM tempo!", d_clean.exercise_id, source="llm"),
                VerifierLayer.JARGON,
            ),
            (
                d_clean,
                CoachingCandidate(
                    "Super smooth strums! Keep going.",
                    "guitar_open_c_am_intro",
                    source="llm",
                ),
                VerifierLayer.EXERCISE_ID,
            ),
            (
                d_dir,
                CoachingCandidate(
                    "For {chord}, try not brushing up on {count} hit.",
                    d_dir.exercise_id,
                    source="llm",
                ),
                VerifierLayer.POLARITY_ANCHORS,
            ),
        )
        for directive, candidate, expected_layer in adversarial_cases:
            provider = _RecordingProvider(candidate)
            rendered = CoachRenderer(provider=provider, drill_graph=graph).render(
                directive, bar_index=0, drill_seed=1
            )
            assert provider.call_count == 1
            assert rendered.used_fallback is True
            assert rendered.fallback_reason == "verifier_rejected"
            assert rendered.rejected_verification is not None
            assert rendered.rejected_verification.passed is False
            assert expected_layer.value in rendered.rejected_verification.failed_layers
            assert rendered.source == "template"
            assert rendered.ai_badge_required is False

        # U8: Appendix G exact 6-key metadata-only feedback log.
        fb_dir = tmp_path / "u8_fb"
        logger = FeedbackLogger(fb_dir, session_id="gate_s1")
        logger.record(
            FeedbackEntry(
                exercise_id=f_noisy.exercise_id,
                bar_index=f_noisy.bar_index,
                fault_enum=d_abs.primary_fault.name,
                profile_id=f_noisy.instrument_profile_id,
                snr_bucket=bucket_snr_db(f_noisy.snr_db, abstain_reason=f_noisy.abstain_reason),
                abstain_enum=f_noisy.abstain_reason.name,
            )
        )
        record = _assert_single_low_snr_feedback(fb_dir)
        assert record["snr_bucket"] in SNR_BUCKETS, record


@pytest.mark.integration
def test_stage1_practice_session_all_required_scenarios(tmp_path: Path) -> None:
    guitar = get_seed_profile("guitar_steel_standard")
    em_g = load_starter_drill("guitar_open_em_g_intro")
    c_am = load_starter_drill("guitar_open_c_am_intro")
    accent_drill = load_starter_drill("guitar_pop_44_accent_pulse")
    chuck_drill = load_starter_drill("guitar_pop_44_chuck_backbeat")

    with (
        assert_no_raw_media_written(tmp_path),
        assert_no_raw_media_written(REPO_ROOT),
        contextlib.ExitStack() as stack,
    ):
        # 1. Clean open chords: Em/G -> next_drill() -> C/Am.
        clean_sess = _new_session(stack, tmp_path, "clean_progression")
        clean_em_g_bar = _synth_lesson_bar(em_g, seed=1)
        snap_em_g = clean_sess.score_bar_audio(clean_em_g_bar)
        assert [s["state"] for s in snap_em_g["hit_strip"]] == ["correct"] * 4
        assert snap_em_g["coach_card"]["situation"] == "clean_progress"
        _assert_snapshot_clean_and_jargon_free(snap_em_g)

        snap_next = clean_sess.next_drill()
        assert snap_next["exercise_id"] == "guitar_open_c_am_intro"
        assert snap_next["drill_title"] == SAFE_DRILL_TITLES["guitar_open_c_am_intro"]
        _assert_snapshot_clean_and_jargon_free(snap_next)

        snap_c_am = clean_sess.score_bar_audio(_synth_lesson_bar(c_am, seed=2))
        assert [s["state"] for s in snap_c_am["hit_strip"]] == ["correct"] * 4
        _assert_snapshot_clean_and_jargon_free(snap_c_am)

        # 2. Fret buzz (bar + string check).
        buzz_sess = _new_session(stack, tmp_path, "buzz")
        snap_buzz = buzz_sess.score_bar_audio(
            _synth_lesson_bar(em_g, string_modes=["buzz"] * 6, seed=3)
        )
        assert "buzz" in [s["state"] for s in snap_buzz["hit_strip"]]
        assert snap_buzz["string_check"]["prompt_active"] is True
        assert snap_buzz["coach_card"]["situation"] == "buzz"
        _assert_snapshot_clean_and_jargon_free(snap_buzz)
        sc_buzz = buzz_sess.check_string_audio(
            generate_string_pluck(_midi_freq(45), 0.4, mode="buzz", seed=4),
            string_index=1,
        )
        assert sc_buzz["string_check"]["strings"][1]["state"] == "buzz"
        _assert_snapshot_clean_and_jargon_free(sc_buzz)

        # 3. Dead/muted strings (bar + string check + clean comparison).
        dead_sess = _new_session(stack, tmp_path, "dead")
        snap_dead = dead_sess.score_bar_audio(
            _synth_lesson_bar(em_g, string_modes=["dead"] * 6, seed=5)
        )
        assert "dead" in [s["state"] for s in snap_dead["hit_strip"]]
        assert snap_dead["coach_card"]["situation"] == "dead_string"
        _assert_snapshot_clean_and_jargon_free(snap_dead)
        sc_dead = dead_sess.check_string_audio(
            generate_string_pluck(_midi_freq(50), 0.4, mode="dead", seed=6),
            string_index=2,
        )
        assert sc_dead["string_check"]["strings"][2]["state"] == "dead"
        sc_clean = dead_sess.check_string_audio(
            generate_string_pluck(_midi_freq(40), 0.4, mode="clean", seed=7),
            string_index=0,
        )
        assert sc_clean["string_check"]["strings"][0]["state"] == "clean"
        _assert_snapshot_clean_and_jargon_free(sc_clean)

        # 4. Rushing (early beats) and Dragging (late beats) isolated at 60.0 BPM.
        rush_sess = _new_session(stack, tmp_path, "rushing")
        snap_rush = rush_sess.score_bar_audio(
            _synth_lesson_bar(em_g, onset_offsets_s=(0.0, -0.08, -0.12, -0.16), seed=8)
        )
        assert [s["state"] for s in snap_rush["hit_strip"]] == [
            "correct",
            "early",
            "early",
            "early",
        ]
        assert snap_rush["coach_card"]["situation"] == "rushing"
        _assert_snapshot_clean_and_jargon_free(snap_rush)

        drag_sess = _new_session(stack, tmp_path, "dragging")
        snap_drag = drag_sess.score_bar_audio(
            _synth_lesson_bar(em_g, onset_offsets_s=(0.0, 0.08, 0.12, 0.16), seed=9)
        )
        assert [s["state"] for s in snap_drag["hit_strip"]] == [
            "correct",
            "late",
            "late",
            "late",
        ]
        assert snap_drag["coach_card"]["situation"] == "dragging"
        _assert_snapshot_clean_and_jargon_free(snap_drag)

        # 5. Missed strums (beats 2 and 4 omitted).
        miss_sess = _new_session(stack, tmp_path, "missed")
        snap_miss = miss_sess.score_bar_audio(
            _synth_lesson_bar(em_g, omitted_slots=(1, 3), seed=10)
        )
        assert [s["state"] for s in snap_miss["hit_strip"]] == [
            "correct",
            "missed",
            "correct",
            "missed",
        ]
        assert snap_miss["coach_card"]["situation"] == "missed_strum"
        _assert_snapshot_clean_and_jargon_free(snap_miss)

        # 6. Wrong accents on guitar_pop_44_accent_pulse (inverted dynamics).
        accent_bar = _synth_lesson_bar(
            accent_drill,
            accent_gains={"strong": 0.45, "normal": 0.55, "light": 0.85, "ghost": 1.0},
            pluck_dur_s=0.30,
            seed=11,
        )
        accent_req = lesson_to_strum_request(
            accent_drill, guitar, bar_index=0, current_bpm=accent_drill.target_bpm
        )
        accent_frame = score_strum_bar(accent_bar, guitar, accent_req)
        accent_sum = aggregate_diagnosis([accent_frame], lesson=accent_drill)
        assert any(
            ev.accent_ok is False
            for ev in accent_frame.stroke_events
            if ev.expected != StrokeLabel.NONE
        )
        assert accent_sum.detected_faults[0] == FaultKind.ACCENT
        acc_sess = _new_session(
            stack, tmp_path, "wrong_accent", exercise_id="guitar_pop_44_accent_pulse"
        )
        snap_acc = acc_sess.score_bar_audio(accent_bar)
        assert snap_acc["coach_card"]["situation"] == "accent"
        _assert_snapshot_clean_and_jargon_free(snap_acc)

        # 7. Intentional chuck on guitar_pop_44_chuck_backbeat rewarded (not missed/dead).
        chuck_bar = _synth_lesson_bar(chuck_drill, pluck_dur_s=0.30, seed=12)
        chuck_req = lesson_to_strum_request(
            chuck_drill, guitar, bar_index=0, current_bpm=chuck_drill.target_bpm
        )
        chuck_frame = score_strum_bar(chuck_bar, guitar, chuck_req)
        for slot_idx in (2, 6):
            ev = chuck_frame.stroke_events[slot_idx]
            assert ev.detected == StrokeLabel.CHUCK
            assert ev.articulation == StrokeArticulation.CHUCK
            assert ev.slot_abstain_reason == SlotAbstainReason.NONE
        chuck_sess = _new_session(
            stack, tmp_path, "chuck", exercise_id="guitar_pop_44_chuck_backbeat"
        )
        snap_chuck = chuck_sess.score_bar_audio(chuck_bar)
        for slot_idx in (2, 6):
            assert snap_chuck["hit_strip"][slot_idx]["state"] == "correct"
            assert snap_chuck["hit_strip"][slot_idx]["label"] == "Nice mute"
        _assert_snapshot_clean_and_jargon_free(snap_chuck)

        # 8. Noisy room (SNR < 10 dB) abstention + exact 6-key feedback entry.
        noisy_sess = _new_session(stack, tmp_path, "noisy_room")
        noisy_bar = add_pink_noise(clean_em_g_bar, snr_db=4.0, seed=13)
        snap_noisy = noisy_sess.score_bar_audio(noisy_bar)
        assert [s["state"] for s in snap_noisy["hit_strip"]] == ["abstain"] * 4
        assert snap_noisy["coach_card"]["situation"] == "abstain"
        _assert_snapshot_clean_and_jargon_free(snap_noisy)
        noisy_sess.record_played_it_right()
        _assert_single_low_snr_feedback(tmp_path / "fb_noisy_room")

        # 9. Capoed tuning AND capoed chord bar scoring (capo=2 and capo=5).
        for capo in (2, 5):
            capo_profile = guitar.with_overrides(capo_fret=capo)
            capo_sess = _new_session(stack, tmp_path, f"capo_{capo}")
            capo_sess.update_profile(capo_fret=capo)
            tune_results = []
            for s_idx, open_midi in enumerate(_STD_TUNING):
                pluck = generate_string_pluck(
                    _midi_freq(open_midi + capo), 0.4, seed=100 + capo * 10 + s_idx
                )
                res = evaluate_tuning(pluck, capo_profile, string_index=s_idx)
                assert res.status == TunerStatus.IN_TUNE
                assert res.is_detuned is False
                assert res.cents_offset is not None
                tune_results.append(res)
                t_snap = capo_sess.evaluate_tuner_audio(pluck, string_index=s_idx)
                assert t_snap["tuner"]["in_tune"] is True
                _assert_snapshot_clean_and_jargon_free(t_snap)
            measured_max_cents = max(
                abs(r.cents_offset) for r in tune_results if r.cents_offset is not None
            )
            capo_bar = _synth_lesson_bar(em_g, capo_fret=capo, seed=20 + capo)
            capo_req = lesson_to_strum_request(
                em_g,
                capo_profile,
                bar_index=0,
                current_bpm=em_g.target_bpm,
                tuning_offset_cents_max=measured_max_cents,
            )
            capo_frame = score_strum_bar(capo_bar, capo_profile, capo_req)
            assert capo_frame.abstain_reason == AbstainReason.NONE
            assert capo_frame.capo_fret == capo
            snap_capo = capo_sess.score_bar_audio(
                capo_bar, tuning_offset_cents_max=measured_max_cents
            )
            assert [s["state"] for s in snap_capo["hit_strip"]] == ["correct"] * 4
            _assert_snapshot_clean_and_jargon_free(snap_capo)

        # 10. Clean mic teardown on page_hide and revoke_mic.
        tear_sess = _new_session(stack, tmp_path, "teardown")
        hide_snap = tear_sess.page_hide()
        assert tear_sess.is_listening is False
        assert hide_snap["mic_state"] == "stopped"
        # Reuse clean_em_g_bar: NOT_ACTIVE rejects before scoring (~3s saved per synth).
        with pytest.raises(DhadakAudioError) as hide_exc:
            tear_sess.score_bar_audio(clean_em_g_bar)
        assert hide_exc.value.status == DhadakStatus.NOT_ACTIVE

        tear_sess.start_mic(permission_granted=True)
        rev_snap = tear_sess.revoke_mic()
        assert tear_sess.is_listening is False
        assert rev_snap["mic_state"] == "revoked"
        with pytest.raises(DhadakAudioError) as rev_exc:
            tear_sess.score_bar_audio(clean_em_g_bar)
        assert rev_exc.value.status == DhadakStatus.NOT_ACTIVE


@pytest.mark.integration
def test_stage1_loopback_http_json_gate_flow(tmp_path: Path) -> None:
    em_g = load_starter_drill("guitar_open_em_g_intro")
    fb_dir = tmp_path / "http_fb"
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        session = PracticeSession(feedback_dir=fb_dir)
        server = create_practice_server(session, host="127.0.0.1", port=0, owns_session=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.bound_port}"
        try:
            code, snap = _http_post_json(
                base_url, "/api/session/start", {"permission_granted": True}
            )
            assert code == 200 and snap["mic_state"] == "listening"

            code, snap = _http_post_json(base_url, "/api/profile", {"capo_fret": 2})
            assert code == 200 and snap["capo_fret"] == 2

            fs2_b64 = _encode_pcm(generate_string_pluck(_midi_freq(42), 0.4, seed=1))
            code, snap = _http_post_json(
                base_url,
                "/api/tune",
                {"pcm_f32_b64": fs2_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
            )
            assert code == 200 and snap["tuner"]["in_tune"] is True
            _assert_snapshot_clean_and_jargon_free(snap)

            clean_capo_bar = _synth_lesson_bar(em_g, capo_fret=2, seed=2)
            clean_b64 = _encode_pcm(clean_capo_bar)
            buzz_b64 = _encode_pcm(
                _synth_lesson_bar(em_g, capo_fret=2, string_modes=["buzz"] * 6, seed=3)
            )
            dead_b64 = _encode_pcm(
                _synth_lesson_bar(em_g, capo_fret=2, string_modes=["dead"] * 6, seed=4)
            )
            noisy_b64 = _encode_pcm(add_pink_noise(clean_capo_bar, snr_db=4.0, seed=5))

            for label, pcm_b64, check_fn in (
                (
                    "clean",
                    clean_b64,
                    lambda s: [x["state"] for x in s["hit_strip"]] == ["correct"] * 4,
                ),
                ("buzz", buzz_b64, lambda s: "buzz" in [x["state"] for x in s["hit_strip"]]),
                ("dead", dead_b64, lambda s: "dead" in [x["state"] for x in s["hit_strip"]]),
                (
                    "noisy",
                    noisy_b64,
                    lambda s: [x["state"] for x in s["hit_strip"]] == ["abstain"] * 4,
                ),
            ):
                code, snap = _http_post_json(
                    base_url,
                    "/api/score-bar",
                    {"pcm_f32_b64": pcm_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
                )
                assert code == 200 and check_fn(snap), (
                    f"{label}: status={code}, hit_strip={snap.get('hit_strip')!r}"
                )
                _assert_snapshot_clean_and_jargon_free(snap)

            # Log feedback immediately after LOW_SNR before /api/drill/next clears metadata.
            code, snap = _http_post_json(base_url, "/api/feedback")
            assert code == 200 and snap["feedback"]["count"] == 1, f"status={code}, snap={snap!r}"
            _assert_single_low_snr_feedback(fb_dir)

            for s_idx, midi, mode in ((0, 42, "buzz"), (1, 47, "dead"), (2, 52, "clean")):
                pluck_b64 = _encode_pcm(
                    generate_string_pluck(_midi_freq(midi), 0.4, mode=mode, seed=10 + s_idx)
                )
                code, snap = _http_post_json(
                    base_url,
                    "/api/check-string",
                    {
                        "pcm_f32_b64": pluck_b64,
                        "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ,
                        "string_index": s_idx,
                    },
                )
                assert code == 200 and snap["string_check"]["strings"][s_idx]["state"] == mode, (
                    f"string {s_idx} ({mode}): status={code}, "
                    f"string_check={snap.get('string_check')!r}"
                )
                _assert_snapshot_clean_and_jargon_free(snap)

            code, snap = _http_post_json(base_url, "/api/drill/next")
            assert code == 200
            assert snap["drill_title"] == SAFE_DRILL_TITLES["guitar_open_c_am_intro"]
            _assert_snapshot_clean_and_jargon_free(snap)

            code, snap = _http_post_json(base_url, "/api/page-hide")
            assert code == 200 and snap["mic_state"] == "stopped"
            code, _ = _http_post_json(
                base_url,
                "/api/tune",
                {"pcm_f32_b64": fs2_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
            )
            assert code == 409

            code, snap = _http_post_json(
                base_url, "/api/session/start", {"permission_granted": True}
            )
            assert code == 200 and snap["mic_state"] == "listening"
            code, snap = _http_post_json(base_url, "/api/session/revoke")
            assert code == 200 and snap["mic_state"] == "revoked"
            code, _ = _http_post_json(
                base_url,
                "/api/tune",
                {"pcm_f32_b64": fs2_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
            )
            assert code == 409
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
            assert not thread.is_alive(), "practice server thread failed to stop within 5s"
