"""Integration tests wiring real U1-U8 modules with deterministic 48 kHz synthetic PCM."""

from __future__ import annotations

import json
from array import array
from pathlib import Path

import pytest

from dhadak.audio_capture import NATIVE_SAMPLE_RATE_HZ, DhadakAudioError, DhadakStatus
from dhadak.feedback_log import FEEDBACK_KEYS
from dhadak.practice_session import PracticeSession
from dhadak.practice_view_models import audit_learner_text
from tests.fixtures.audio_synth import generate_chord_strum, generate_string_pluck
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]
STD_TUNING = (40, 45, 50, 55, 59, 64)


def _mix_bar(
    beats: list[tuple[float, tuple[int, ...], str, list[str] | None]],
    *,
    duration_s: float = 4.0,
    capo_fret: int = 0,
    seed: int = 0,
) -> array:
    buf = array("f", [0.0]) * int(round(duration_s * NATIVE_SAMPLE_RATE_HZ))
    for idx, (onset_s, frets, direction, modes) in enumerate(beats):
        seg = generate_chord_strum(
            STD_TUNING,
            frets,
            capo_fret=capo_fret,
            onset_s=onset_s,
            direction=direction,
            duration_s=duration_s,
            pluck_dur_s=0.65,
            string_modes=modes,
            seed=seed + idx * 17,
        )
        for i, sample in enumerate(seg):
            buf[i] = max(-1.0, min(1.0, buf[i] + sample))
    return buf


@pytest.mark.integration
def test_full_u1_to_u8_guitar_coaching_loop_and_feedback_schema(tmp_path: Path) -> None:
    fb_dir = tmp_path / "feedback"
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        session = PracticeSession(feedback_dir=fb_dir)
        try:
            session.start_mic(permission_granted=True)

            # 1. Tune open string, capo=2 string, and detuned string.
            e_pluck = generate_string_pluck(82.41, 0.35)
            snap_tune = session.evaluate_tuner_audio(e_pluck)
            assert snap_tune["tuner"]["in_tune"] is True
            assert snap_tune["tuner"]["string_number"] == 1

            detuned_pluck = generate_string_pluck(84.8, 0.35)
            snap_det = session.evaluate_tuner_audio(detuned_pluck)
            assert snap_det["tuner"]["status"] in ("sharp", "detuned")

            session.update_profile(capo_fret=2)
            fs_pluck = generate_string_pluck(92.50, 0.35)
            snap_capo = session.evaluate_tuner_audio(fs_pluck)
            assert snap_capo["tuner"]["in_tune"] is True
            assert snap_capo["tuner"]["capo_fret"] == 2
            session.update_profile(capo_fret=0)

            # 2. Play clean, rushing, missed, and buzzing bars on guitar_open_em_g_intro.
            em = (0, 2, 2, 0, 0, 0)
            g = (3, 2, 0, 0, 0, 3)
            clean_bar = _mix_bar(
                [
                    (0.005, em, "D", None),
                    (1.005, em, "D", None),
                    (2.005, g, "D", None),
                    (3.005, g, "D", None),
                ],
                seed=1,
            )
            rushing_bar = _mix_bar(
                [
                    (0.005, em, "D", None),
                    (0.92, em, "D", None),
                    (1.88, g, "D", None),
                    (2.84, g, "D", None),
                ],
                seed=2,
            )
            missed_bar = _mix_bar([(0.005, em, "D", None), (2.005, g, "D", None)], seed=3)
            # After auto-simplify (60 -> 51 BPM), beat period is 60/51 ~= 1.1765 s.
            beat_s = 60.0 / 51.0
            buzz_bar = _mix_bar(
                [
                    (0.005, em, "D", ["buzz"] * 6),
                    (beat_s + 0.005, em, "D", ["buzz"] * 6),
                    (2 * beat_s + 0.005, g, "D", ["buzz"] * 6),
                    (3 * beat_s + 0.005, g, "D", ["buzz"] * 6),
                ],
                duration_s=4 * beat_s,
                seed=4,
            )

            snap_clean = session.score_bar_audio(clean_bar)
            assert [s["state"] for s in snap_clean["hit_strip"]] == ["correct"] * 4
            assert snap_clean["coach_card"]["source"] == "template"
            assert snap_clean["coach_card"]["ai_badge_required"] is False
            assert audit_learner_text(snap_clean["coach_card"]["text"]) == ()

            snap_rush = session.score_bar_audio(rushing_bar)
            assert [s["state"] for s in snap_rush["hit_strip"]] == [
                "correct",
                "early",
                "early",
                "early",
            ]
            assert snap_rush["coach_card"]["situation"] == "rushing"
            assert audit_learner_text(snap_rush["coach_card"]["text"]) == ()

            snap_miss = session.score_bar_audio(missed_bar)
            assert [s["state"] for s in snap_miss["hit_strip"]] == [
                "correct",
                "missed",
                "correct",
                "missed",
            ]
            assert snap_miss["coach_card"]["auto_simplified"] is True
            assert snap_miss["beat_pulse"]["speed_value"] == 51
            assert audit_learner_text(snap_miss["coach_card"]["text"]) == ()

            snap_buzz = session.score_bar_audio(buzz_bar)
            assert [s["state"] for s in snap_buzz["hit_strip"]] == ["buzz"] * 4
            assert snap_buzz["string_check"]["prompt_active"] is True
            assert audit_learner_text(snap_buzz["coach_card"]["text"]) == ()

            # 3. U3 string check (clean / buzz / dead) mapped to 1-based strings.
            sc1 = session.check_string_audio(
                generate_string_pluck(82.41, 0.4, mode="clean"), string_index=0
            )
            sc2 = session.check_string_audio(
                generate_string_pluck(110.0, 0.4, mode="buzz"), string_index=1
            )
            sc3 = session.check_string_audio(
                generate_string_pluck(146.83, 0.4, mode="dead"), string_index=2
            )
            assert sc1["string_check"]["strings"][0]["state"] == "clean"
            assert sc2["string_check"]["strings"][1]["state"] == "buzz"
            assert sc3["string_check"]["strings"][2]["state"] == "dead"

            # 4. Clipping bar logs snr_bucket='unknown' per Appendix G (m1).
            clipped = array("f", [1.0 if i % 2 == 0 else -1.0 for i in range(9600)])
            session.score_bar_audio(clipped)
            session.record_played_it_right()

            # 5. Pain-stop check, simplify, next drill, and Nylon toggle on steel-only chuck drill.
            pain_snap = session.score_bar_audio(clipped, pain_stop=True)
            assert pain_snap["coach_card"]["pause_session"] is True
            simplified = session.simplify_drill()
            assert simplified["beat_pulse"]["speed_value"] < 60
            nxt = session.next_drill()
            assert nxt["exercise_id"] != "guitar_open_em_g_intro"

            # Verify feedback JSON schema on disk.
            files = list(fb_dir.glob("feedback_*.json"))
            assert len(files) == 1
            entries = json.loads(files[0].read_text(encoding="utf-8"))
            assert len(entries) == 1
            assert set(entries[0].keys()) == FEEDBACK_KEYS
            assert entries[0]["abstain_enum"] == "CLIPPING"
            assert entries[0]["snr_bucket"] == "unknown"

            # 6. Instant teardown on page_hide and revoke.
            session.page_hide()
            with pytest.raises(DhadakAudioError) as exc_info:
                session.evaluate_tuner_audio(e_pluck)
            assert exc_info.value.status == DhadakStatus.NOT_ACTIVE
            session.start_mic(permission_granted=True)
            rev = session.revoke_mic()
            assert rev["mic_state"] == "revoked"
        finally:
            session.close()


@pytest.mark.integration
def test_nylon_on_steel_only_chuck_drill_and_20_cycle_soak(tmp_path: Path) -> None:
    fb_dir = tmp_path / "soak_fb"
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        session = PracticeSession(
            feedback_dir=fb_dir,
            profile_id="guitar_classical_nylon",
            exercise_id="guitar_pop_44_chuck_backbeat",
        )
        try:
            pluck = generate_string_pluck(82.41, 0.25)
            bar = _mix_bar([(0.02, (3, 2, 0, 0, 0, 3), "D", None)], duration_s=3.0, seed=11)
            prev_bar_index = 0
            for _ in range(20):
                assert session.start_mic(permission_granted=True)["mic_state"] == "listening"
                assert session.evaluate_tuner_audio(pluck)["tuner"]["in_tune"] is True
                snap = session.score_bar_audio(bar)
                assert snap["bar_index"] in (0, prev_bar_index + 1)
                prev_bar_index = snap["bar_index"]
                assert len(snap["hit_strip"]) == 8
                assert snap["coach_card"]["ai_badge_required"] is False
                assert session.page_hide()["mic_state"] == "stopped"
        finally:
            session.close()
