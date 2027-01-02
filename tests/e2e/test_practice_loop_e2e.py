"""Black-box loopback HTTP E2E test for Stage 1 practice loop (zero Playwright dependency)."""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from array import array
from pathlib import Path
from typing import Any

import pytest

from dhadak.audio_capture import NATIVE_SAMPLE_RATE_HZ
from dhadak.feedback_log import FEEDBACK_KEYS
from dhadak.practice_server import SECURITY_HEADERS, create_practice_server
from dhadak.practice_session import PracticeSession
from dhadak.practice_view_models import audit_learner_text
from tests.fixtures.audio_synth import generate_chord_strum, generate_string_pluck
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

REPO_ROOT = Path(__file__).resolve().parents[2]


def _encode(samples: array) -> str:
    return base64.b64encode(samples.tobytes()).decode("ascii")


def _req(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10.0) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


@pytest.mark.e2e
def test_practice_loop_http_e2e_full_journey(tmp_path: Path) -> None:
    fb_dir = tmp_path / "e2e_fb"
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        session = PracticeSession(feedback_dir=fb_dir)
        server = create_practice_server(session, host="127.0.0.1", port=0, owns_session=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.bound_port}"
        try:
            # Static assets and headers.
            for asset in ("/", "/styles.css", "/app.js"):
                code, hdrs, body = _req(base_url, "GET", asset)
                assert code == 200 and body
                for key, val in SECURITY_HEADERS:
                    assert hdrs.get(key.lower()) == val

            # Start mic, tune open E2, toggle capo=2 + lefty + nylon.
            code, _, body = _req(
                base_url, "POST", "/api/session/start", {"permission_granted": True}
            )
            assert code == 200 and json.loads(body)["mic_state"] == "listening"

            e_b64 = _encode(generate_string_pluck(82.41, 0.3))
            code, _, body = _req(
                base_url,
                "POST",
                "/api/tune",
                {"pcm_f32_b64": e_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
            )
            tune_snap = json.loads(body)
            assert code == 200
            assert tune_snap["tuner"]["in_tune"] is True
            assert tune_snap["tuner"]["string_number"] == 1

            code, _, body = _req(
                base_url,
                "POST",
                "/api/profile",
                {"profile_id": "guitar_classical_nylon", "capo_fret": 2, "handedness": "left"},
            )
            prof_snap = json.loads(body)
            assert code == 200 and prof_snap["capo_fret"] == 2 and prof_snap["handedness"] == "left"
            assert prof_snap["chord_diagram"]["handedness"] == "left"
            assert prof_snap["chord_diagram"]["capo_label"] == "Capo 2"

            # Score 5 bars across the loop and log feedback on each distinct bar (dedupe + 5/5 cap).
            bar_b64 = _encode(
                generate_chord_strum(
                    (40, 45, 50, 55, 59, 64),
                    (0, 2, 2, 0, 0, 0),
                    capo_fret=2,
                    onset_s=0.04,
                    duration_s=1.2,
                    string_modes=["buzz"] * 6,
                )
            )
            for idx in range(5):
                code, _, body = _req(
                    base_url,
                    "POST",
                    "/api/score-bar",
                    {"pcm_f32_b64": bar_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
                )
                snap = json.loads(body)
                assert code == 200
                assert snap["coach_card"]["ai_badge_required"] is False
                assert audit_learner_text(snap["coach_card"]["text"]) == ()
                assert audit_learner_text(snap["drill_title"]) == ()
                code, _, fb_body = _req(base_url, "POST", "/api/feedback", {})
                assert code == 200 and json.loads(fb_body)["feedback"]["count"] == idx + 1
                # Duplicate click on same bar returns 409.
                dup_code, _, _ = _req(base_url, "POST", "/api/feedback", {})
                assert dup_code == 409

            # 6th distinct bar feedback also returns 409 (cap strictly enforced).
            code, _, _ = _req(
                base_url,
                "POST",
                "/api/score-bar",
                {"pcm_f32_b64": bar_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
            )
            assert code == 200
            cap_code, _, _ = _req(base_url, "POST", "/api/feedback", {})
            assert cap_code == 409

            # String check with 0-based string_index -> 1-based UI string_number and verdict.
            sc_b64 = _encode(generate_string_pluck(92.50, 0.35, mode="buzz"))
            code, _, sc_body = _req(
                base_url,
                "POST",
                "/api/check-string",
                {"pcm_f32_b64": sc_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ, "string_index": 0},
            )
            sc_snap = json.loads(sc_body)
            assert code == 200
            assert sc_snap["string_check"]["strings"][0]["string_number"] == 1
            assert sc_snap["string_check"]["strings"][0]["state"] == "buzz"
            assert audit_learner_text(sc_snap["string_check"]["prompt_label"]) == ()

            # Simplify & next drill.
            code, _, simp_body = _req(base_url, "POST", "/api/drill/simplify", {})
            assert code == 200 and json.loads(simp_body)["beat_pulse"]["speed_value"] < 60
            code, _, next_body = _req(base_url, "POST", "/api/drill/next", {})
            assert code == 200 and json.loads(next_body)["exercise_id"] != "guitar_open_em_g_intro"

            # Verify feedback JSON schema on disk.
            files = list(fb_dir.glob("feedback_*.json"))
            assert len(files) == 1
            entries = json.loads(files[0].read_text(encoding="utf-8"))
            assert len(entries) == 5
            for item in entries:
                assert set(item.keys()) == FEEDBACK_KEYS

            # Page-hide beacon stops mic immediately; subsequent /api/tune fails with 409.
            code, _, hide_body = _req(base_url, "POST", "/api/page-hide", {})
            assert code == 200 and json.loads(hide_body)["mic_state"] == "stopped"
            after_code, _, _ = _req(
                base_url,
                "POST",
                "/api/tune",
                {"pcm_f32_b64": e_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ},
            )
            assert after_code == 409
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
