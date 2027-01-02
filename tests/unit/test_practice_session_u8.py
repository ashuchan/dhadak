"""Unit tests for U8 volatile-RAM PracticeSession orchestrating U1-U7."""

from __future__ import annotations

import threading
from array import array
from pathlib import Path

import pytest

from dhadak.audio_capture import (
    NATIVE_SAMPLE_RATE_HZ,
    DhadakAudioError,
    DhadakStatus,
    LoopbackSource,
)
from dhadak.drill_catalog import load_starter_drill, load_starter_drills
from dhadak.dsp import DSP_STRING_CHECK_MIN_SAMPLES, AbstainReason
from dhadak.instrument_profile import get_seed_profile
from dhadak.pedagogy_policy import DrillGraph
from dhadak.practice_session import (
    MAX_AUDIO_SAMPLES,
    PracticeSession,
    SessionConflictError,
    _beat_slot_to_position_and_subdivision,
    _convert_event_voicing,
    _prerequisite_closure,
    _zero_wipe_f32_array,
    lesson_to_strum_request,
    resolve_voicing_profile_id,
)
from dhadak.tab_json_schema import TabEvent
from dhadak.telemetry_schema import (
    DiagnosticTelemetryFrame,
    SlotAbstainReason,
    StrokeArticulation,
    StrokeEvent,
    StrokeLabel,
    Subdivision,
    TimingDrift,
    TimingDriftLabel,
)
from tests.fixtures.audio_synth import generate_chord_strum, generate_string_pluck
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_bar_pcm(duration_s: float = 4.0) -> array:
    return generate_chord_strum(
        (40, 45, 50, 55, 59, 64),
        (0, 2, 2, 0, 0, 0),
        onset_s=0.05,
        duration_s=duration_s,
    )


@pytest.mark.unit
def test_lesson_to_strum_request_b1_meters_swing_and_capo() -> None:
    steel = get_seed_profile("guitar_steel_standard")

    # 4/4, 6/8, and 12/8 use bar_duration_ms = meter.num * (60_000 / bpm) (no 4/den scaling).
    em_g = load_starter_drill("guitar_open_em_g_intro")
    req_44 = lesson_to_strum_request(em_g, steel, bar_index=0, current_bpm=60.0)
    assert req_44.bar_duration_ms == pytest.approx(4_000.0)
    assert [s.beat_position for s in req_44.expected_slots] == [0.0, 1.0, 2.0, 3.0]

    pluck_68 = load_starter_drill("guitar_pluck_check_em_all6")
    req_68 = lesson_to_strum_request(pluck_68, steel, bar_index=0, current_bpm=60.0)
    assert req_68.bar_duration_ms == pytest.approx(6_000.0)

    compas_12 = load_starter_drill("guitar_spanish_compas_12_intro")
    req_12 = lesson_to_strum_request(compas_12, steel, bar_index=0, current_bpm=45.0)
    assert req_12.bar_duration_ms == pytest.approx(16_000.0)

    # guitar_pop_44_chuck_backbeat '.5' slots map to Subdivision.EIGHTH for swing_ratio=0.52.
    chuck = load_starter_drill("guitar_pop_44_chuck_backbeat")
    req_sw = lesson_to_strum_request(chuck, steel, bar_index=0, current_bpm=chuck.target_bpm)
    assert req_sw.expected_slots[1].subdivision == Subdivision.EIGHTH
    assert req_sw.swing_ratio == pytest.approx(0.52)

    # Subdivision classification for SIXTEENTH and TRIPLET.
    assert _beat_slot_to_position_and_subdivision("1.25", 4)[2] == Subdivision.SIXTEENTH
    assert _beat_slot_to_position_and_subdivision("1.75", 4)[2] == Subdivision.SIXTEENTH
    assert _beat_slot_to_position_and_subdivision("1.333", 4)[2] == Subdivision.TRIPLET
    with pytest.raises(ValueError, match="outside meter"):
        _beat_slot_to_position_and_subdivision("5.0", 4)

    # Capo=2 shifts open-shape pitch_class_mask by +2 semitones.
    capo2 = steel.with_overrides(capo_fret=2)
    req_c2 = lesson_to_strum_request(em_g, capo2, bar_index=0, current_bpm=60.0)
    expected_shifted = sum(
        1 << ((pc + 2) % 12)
        for pc in range(12)
        if (req_44.expected_slots[0].chord.pitch_class_mask >> pc) & 1
    )
    assert req_c2.expected_slots[0].chord.pitch_class_mask == expected_shifted

    # Physical fret + capo_fret > max fret rejected.
    capo5 = steel.with_overrides(capo_fret=5)
    high_ev = TabEvent(
        beat_slot="1.0",
        chord_symbol="Em",
        pitch_class_set=(4, 7, 11),
        valid_voicings=(("guitar_steel_standard", ((0, 16, 16, 16, 16, 16),)),),
        gesture=em_g.events[0].gesture,
        composite=None,
        accent="strong",
    )
    with pytest.raises(ValueError, match="max fret"):
        _convert_event_voicing(high_ev, "guitar_steel_standard", capo5)

    # Palm-mute and golpe gesture mappings & lesson_to_strum_request error guards.
    pm_lesson = load_starter_drill("guitar_pop_44_palm_mute_drive")
    req_pm = lesson_to_strum_request(
        pm_lesson, steel, bar_index=0, current_bpm=pm_lesson.target_bpm
    )
    assert any(s.expected_direction == StrokeLabel.PALM_MUTE for s in req_pm.expected_slots)
    golpe_lesson = load_starter_drill("guitar_spanish_rumba_golpe_intro")
    req_gp = lesson_to_strum_request(
        golpe_lesson, steel, bar_index=0, current_bpm=golpe_lesson.target_bpm
    )
    assert any(s.expected_direction == StrokeLabel.CHUCK for s in req_gp.expected_slots)

    with pytest.raises(ValueError, match="bar_duration_ms"):
        lesson_to_strum_request(em_g, steel, bar_index=0, current_bpm=1.0)
    with pytest.raises(ValueError, match="non-increasing beat_slot"):
        from dataclasses import replace as dc_replace

        dup_events = (em_g.events[0], em_g.events[0])
        lesson_to_strum_request(
            dc_replace(em_g, events=dup_events), steel, bar_index=0, current_bpm=60.0
        )


@pytest.mark.unit
def test_resolve_voicing_profile_id_b2_nylon_and_mismatch() -> None:
    nylon = get_seed_profile("guitar_classical_nylon")
    for lid in (
        "guitar_pop_44_accent_pulse",
        "guitar_pop_44_chuck_backbeat",
        "guitar_pop_44_palm_mute_drive",
    ):
        lesson = load_starter_drill(lid)
        assert resolve_voicing_profile_id(lesson, nylon) == "guitar_steel_standard"

    uke = get_seed_profile("uke_concert_high_g_reentrant")
    with pytest.raises(ValueError, match="tuning does not match"):
        resolve_voicing_profile_id(load_starter_drill("guitar_pop_44_accent_pulse"), uke)


@pytest.mark.unit
def test_practice_session_mic_lifecycle_and_48khz_bounds(tmp_path: Path) -> None:
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        session = PracticeSession(feedback_dir=tmp_path / "fb")
        try:
            init_snap = session.snapshot()
            assert init_snap["mic_state"] == "stopped"
            assert init_snap["listen_only_mode"] is True
            assert init_snap["coach_card"]["source"] == "template"
            assert init_snap["coach_card"]["ai_badge_required"] is False

            # Inactive mic rejects audio calls.
            with pytest.raises(DhadakAudioError) as exc_info:
                session.evaluate_tuner_audio(generate_string_pluck(82.41, 0.2))
            assert exc_info.value.status == DhadakStatus.NOT_ACTIVE

            # Denied permission fails closed into listen-only mode.
            denied = session.start_mic(permission_granted=False)
            assert denied["mic_state"] == "denied"
            assert denied["listen_only_mode"] is True

            # Active mic runs chunked >65,536 RB_MIC passthrough cleanly.
            started = session.start_mic(permission_granted=True)
            assert started["mic_state"] == "listening"
            big_pluck = generate_string_pluck(82.41, 1.5)  # 72,000 > 65,536
            tuned = session.evaluate_tuner_audio(big_pluck)
            assert tuned["tuner"]["in_tune"] is True
            # Auto-match string check (-1) resolves string_number 1 cleanly; silent auto-match
            # must NOT overwrite String 1 'clean' with 'abstain'.
            checked = session.check_string_audio(
                generate_string_pluck(82.41, 0.35), string_index=-1
            )
            assert checked["string_check"]["strings"][0]["state"] == "clean"
            silent_chk = session.check_string_audio(
                array("f", [0.0]) * DSP_STRING_CHECK_MIN_SAMPLES, string_index=-1
            )
            assert silent_chk["string_check"]["strings"][0]["state"] == "clean"
            # Disallowed profile_id raises ValueError (HTTP 400).
            with pytest.raises(ValueError, match="profile_id"):
                session.update_profile(profile_id="uke_concert_high_g_reentrant")
            # Bool capo_fret rejected even when equal to current int value (False == 0).
            with pytest.raises(TypeError, match="capo_fret"):
                session.update_profile(capo_fret=False)  # type: ignore[arg-type]

            # Strict 48 kHz & bounds checks.
            with pytest.raises(ValueError, match="48000"):
                session.evaluate_tuner_audio(big_pluck, sample_rate_hz=44100)
            with pytest.raises(TypeError, match="not bool"):
                session.evaluate_tuner_audio(big_pluck, sample_rate_hz=True)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="sample count"):
                session.score_bar_audio(array("f", [0.0]) * 100)
            with pytest.raises(ValueError, match="sample count"):
                session.score_bar_audio(array("f", [0.0]) * (MAX_AUDIO_SAMPLES + 1))
            with pytest.raises(ValueError, match="finite"):
                session.score_bar_audio(array("f", [float("nan")]) * 4096)
            with pytest.raises(ValueError, match="finite"):
                session.score_bar_audio([1e40] * 4096)
            with pytest.raises(TypeError):
                session.score_bar_audio(b"\x00" * 4096)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                session.score_bar_audio(array("d", [0.0]) * 4096)

            revoked = session.revoke_mic()
            assert revoked["mic_state"] == "revoked"
            assert revoked["listen_only_mode"] is True

            session.start_mic(permission_granted=True)
            hidden = session.page_hide()
            assert hidden["mic_state"] == "stopped"
            assert hidden["listen_only_mode"] is True
        finally:
            session.close()


@pytest.mark.unit
def test_practice_session_profile_reset_12_8_16s_and_feedback_dedupe(tmp_path: Path) -> None:
    session = PracticeSession(
        feedback_dir=tmp_path / "fb",
        exercise_id="guitar_spanish_compas_12_intro",
    )
    try:
        # Non-root init computes strict transitive prerequisite closure.
        graph = DrillGraph(load_starter_drills())
        closure = _prerequisite_closure(graph, "guitar_spanish_compas_12_intro")
        assert "guitar_open_em_g_intro" in closure
        assert "guitar_spanish_compas_12_intro" not in closure

        session.start_mic(permission_granted=True)
        # B4: simplify down to 45 BPM via public simplify_drill() calls -> 16.0 s (768,000 samples).
        for _ in range(10):
            session.simplify_drill()
        assert session.snapshot()["beat_pulse"]["speed_value"] == 45
        bar_16s = array("f", [0.0]) * (16 * NATIVE_SAMPLE_RATE_HZ)
        scored = session.score_bar_audio(bar_16s)
        assert scored["bar_index"] == 1
        assert scored["feedback"]["disabled"] is False

        # Negative and overflowing elapsed_seconds fail atomically without mutating _bar_window.
        win_len_before = len(session._bar_window)
        bar_idx_before = scored["bar_index"]
        with pytest.raises(ValueError, match="elapsed_seconds"):
            session.score_bar_audio(bar_16s, elapsed_seconds=-1.0)
        assert len(session._bar_window) == win_len_before
        assert session.snapshot()["bar_index"] == bar_idx_before
        # First 1e308 call sets active_practice_seconds=1e308; second overflows atomically.
        ov_session = PracticeSession(feedback_dir=tmp_path / "fb_ov")
        try:
            ov_session.start_mic(permission_granted=True)
            ov_session.score_bar_audio(array("f", [0.0]) * 8192, elapsed_seconds=1e308)
            ov_len = len(ov_session._bar_window)
            with pytest.raises(ValueError, match="overflows"):
                ov_session.score_bar_audio(array("f", [0.0]) * 8192, elapsed_seconds=1e308)
            assert len(ov_session._bar_window) == ov_len
        finally:
            ov_session.close()

        # First feedback succeeds; double-click on same bar fails closed with conflict.
        after_fb = session.record_played_it_right()
        assert after_fb["feedback"]["count"] == 1
        assert after_fb["feedback"]["already_logged"] is True
        assert after_fb["feedback"]["disabled"] is True
        assert session._last_feedback_meta is not None
        assert session._last_feedback_meta["abstain_enum"] == "SILENT"
        assert session._last_feedback_meta["snr_bucket"] == "silent"
        with pytest.raises(SessionConflictError, match="already marked"):
            session.record_played_it_right()

        # B3: acoustic profile change clears bar window, last frame, streaks, and bar_index.
        switched = session.update_profile(profile_id="guitar_classical_nylon", capo_fret=2)
        assert switched["bar_index"] == 0
        assert switched["capo_fret"] == 2
        assert switched["feedback"]["disabled"] is True
        assert session._state.clean_streak == 0 and session._state.fail_streak == 0
        assert all(s["state"] == "pending" for s in switched["hit_strip"])
        # pain_stop=True pauses session; positive elapsed triggers fatigue_break at >=900s.
        pain = session.score_bar_audio(array("f", [0.0]) * 8192, pain_stop=True)
        assert pain["coach_card"]["pause_session"] is True
        fatigue = session.score_bar_audio(array("f", [0.0]) * 8192, elapsed_seconds=950.0)
        assert fatigue["coach_card"]["fatigue_break"] is True
        # No-op profile update returns cleanly.
        assert (
            session.update_profile(profile_id="guitar_classical_nylon", capo_fret=2)["capo_fret"]
            == 2
        )
        # Handedness-only change clears tuner/string checks without losing bar_index.
        hand = session.update_profile(handedness="left")
        assert hand["handedness"] == "left"
    finally:
        session.close()


@pytest.mark.unit
def test_practice_session_simplify_floor_dag_exhaustion_and_generation_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = PracticeSession(feedback_dir=tmp_path / "fb")
    try:
        # Simplify down to floor; calling again at floor makes zero BPM/tier mutation.
        for _ in range(10):
            session.simplify_drill()
        at_floor = session.snapshot()
        assert at_floor["can_simplify"] is False
        pace_floor = at_floor["beat_pulse"]["speed_value"]
        again = session.simplify_drill()
        assert again["beat_pulse"]["speed_value"] == pace_floor
        assert again["coach_card"]["auto_simplified"] is False

        # Advance through all 15 drills to exhaustion; extra calls are idempotent no-ops.
        for _ in range(20):
            snap = session.next_drill()
        assert snap["has_next_drill"] is False
        assert snap["coach_card"]["show_next_drill"] is False
        step_at_end = session._state.step_index
        session.next_drill()
        assert session._state.step_index == step_at_end

        # Pre-bar feedback raises SessionConflictError.
        fresh = PracticeSession(feedback_dir=tmp_path / "fb_empty")
        try:
            with pytest.raises(SessionConflictError, match="play a bar"):
                fresh.record_played_it_right()
        finally:
            fresh.close()

        # M4c: racing stop_mic() during C DSP discards result and raises NOT_ACTIVE.
        session.start_mic(permission_granted=True)
        import dhadak.practice_session as ps_mod

        orig_eval = ps_mod.evaluate_tuning

        def _racing_eval(*args: object, **kwargs: object) -> object:
            session.stop_mic()
            return orig_eval(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(ps_mod, "evaluate_tuning", _racing_eval)
        with pytest.raises(DhadakAudioError) as exc_info:
            session.evaluate_tuner_audio(generate_string_pluck(82.41, 0.2))
        assert exc_info.value.status == DhadakStatus.NOT_ACTIVE
        assert session.snapshot()["tuner"]["status"] == "idle"
        monkeypatch.setattr(ps_mod, "evaluate_tuning", orig_eval)

        # Abstained MISSED slot alongside rushing keeps 'rushing' situation (never 'missed_strum').
        rush_lesson = session._graph.get_lesson(session._state.current_exercise_id)
        rush_frame = DiagnosticTelemetryFrame(
            schema_version="1.1.0",
            instrument_profile_id="guitar_steel_standard",
            exercise_id=rush_lesson.lesson_id,
            bar_index=0,
            meter="4/4",
            target_bpm=rush_lesson.target_bpm,
            swing_ratio=0.5,
            capo_fret=0,
            loopback_offset_ms=0.0,
            loopback_source=LoopbackSource.CHIRP_SAFE_DB,
            snr_db=20.0,
            clipping_flag=False,
            rt60_proxy_ms=100.0,
            tuning_offset_cents_max=0.0,
            confidence=0.9,
            abstain_reason=AbstainReason.NONE,
            timing_drift=TimingDrift(-35.0, -5.0, 4.0, TimingDriftLabel.RUSHING),
            chord_switch_delay_ms=None,
            stroke_events=(
                StrokeEvent(
                    slot=0,
                    expected=StrokeLabel.DOWN,
                    detected=StrokeLabel.MISSED,
                    dir_conf=0.0,
                    onset_err_ms=0.0,
                    rms_rel_db=-60.0,
                    accent_ok=False,
                    articulation=StrokeArticulation.ABSTAIN,
                    strings_missing=(),
                    extra_open_strings=(),
                    slot_abstain_reason=SlotAbstainReason.SPEECH_BLEED,
                ),
            ),
        )
        session.start_mic(permission_granted=True)
        monkeypatch.setattr(ps_mod, "score_strum_bar", lambda *_a, **_k: rush_frame)
        snap_rush = session.score_bar_audio(_make_bar_pcm(1.0))
        assert snap_rush["coach_card"]["situation"] == "rushing"
    finally:
        session.close()


@pytest.mark.unit
def test_zero_wipe_f32_array_clears_buffer_and_concurrent_page_hide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = array("f", [0.5, -0.5, 0.25])
    _zero_wipe_f32_array(buf)
    assert list(buf) == [0.0, 0.0, 0.0]
    empty = array("f")
    _zero_wipe_f32_array(empty)

    import dhadak.practice_session as ps_mod

    orig_score = ps_mod.score_strum_bar
    entered = threading.Event()
    release = threading.Event()

    def _gated_score(*args: object, **kwargs: object) -> object:
        entered.set()
        release.wait(timeout=5.0)
        return orig_score(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ps_mod, "score_strum_bar", _gated_score)
    session = PracticeSession(feedback_dir=tmp_path / "fb")
    try:
        session.start_mic(permission_granted=True)
        caught: list[DhadakAudioError] = []
        errors: list[Exception] = []

        def _bg() -> None:
            try:
                session.score_bar_audio(_make_bar_pcm(2.0))
            except DhadakAudioError as exc:
                caught.append(exc)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t = threading.Thread(target=_bg)
        t.start()
        assert entered.wait(timeout=5.0)
        session.page_hide()
        release.set()
        t.join(timeout=5.0)
        assert not errors
        assert len(caught) == 1 and caught[0].status == DhadakStatus.NOT_ACTIVE
        assert session.snapshot()["mic_state"] == "stopped"
    finally:
        session.close()


@pytest.mark.unit
def test_concurrent_score_bar_audio_rejects_stale_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dhadak.practice_session as ps_mod

    orig_score = ps_mod.score_strum_bar
    both_entered = threading.Barrier(2, timeout=5.0)
    first_committed = threading.Event()
    call_count = 0
    count_lock = threading.Lock()

    def _synced_score(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        with count_lock:
            idx = call_count
            call_count += 1
        both_entered.wait()
        if idx == 1:
            first_committed.wait(timeout=5.0)
        return orig_score(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ps_mod, "score_strum_bar", _synced_score)
    session = PracticeSession(feedback_dir=tmp_path / "fb_conc")
    try:
        session.start_mic(permission_granted=True)
        pcm = _make_bar_pcm(1.0)
        outcomes: list[str] = []
        outcome_lock = threading.Lock()

        def _worker() -> None:
            try:
                session.score_bar_audio(pcm)
                with outcome_lock:
                    outcomes.append("ok")
                first_committed.set()
            except SessionConflictError:
                with outcome_lock:
                    outcomes.append("conflict")

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert sorted(outcomes) == ["conflict", "ok"]
        assert session.snapshot()["bar_index"] == 1
    finally:
        first_committed.set()
        session.close()
