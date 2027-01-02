"""Standalone headless Chromium Playwright E2E runner for the U8 practice UI.

Run directly with:
    python -B tests/e2e/playwright_ui_e2e.py

Deliberately NOT named `test_*.py` so CI pytest never auto-collects or skips it when
Playwright is absent.
"""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import threading
import time
from array import array
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dhadak.feedback_log import FEEDBACK_KEYS  # noqa: E402
from dhadak.practice_server import create_practice_server  # noqa: E402
from dhadak.practice_session import PracticeSession  # noqa: E402
from dhadak.practice_view_models import SAFE_DRILL_TITLES, audit_learner_text  # noqa: E402
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written  # noqa: E402

_EM_FREQS = [82.41, 123.47, 164.81, 196.00, 246.94, 329.63]
_G_FREQS = [98.00, 123.47, 146.83, 196.00, 246.94, 392.00]
_C_FREQS = [130.81, 164.81, 196.00, 261.63, 329.63]
_AM_FREQS = [110.00, 164.81, 220.00, 261.63, 329.63]
# Exceeds headless Chromium's ~270 ms MediaStream tail so residual audio never crosses wipeChunks().
_MEDIA_STREAM_DRAIN_MS = 450

SYNTH_INIT_JS = r"""
(() => {
  let synthCtx = null;
  let dest = null;
  let currentTrack = null;

  function ensureStream() {
    if (!synthCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      synthCtx = new Ctx({ sampleRate: 48000 });
      dest = synthCtx.createMediaStreamDestination();
    }
    if (synthCtx.state === "suspended") {
      synthCtx.resume().catch(() => {});
    }
    currentTrack = dest.stream.getAudioTracks()[0];
    return dest.stream;
  }

  function makeRng(seed) {
    let state = seed >>> 0;
    return () => {
      state = (1664525 * state + 1013904223) >>> 0;
      return state / 4294967296;
    };
  }

  function playBuffer(buf) {
    const src = synthCtx.createBufferSource();
    src.buffer = buf;
    src.connect(dest);
    src.onended = () => {
      window.__dhadakTestSynth.pluckDoneAt = performance.now();
    };
    src.start();
  }

  let preparedBuf = null;

  function buildChordBarBuffer(beats, durationS = 4.0, noiseSnrDb = null) {
    ensureStream();
    const sr = synthCtx.sampleRate;
    const n = Math.floor(sr * durationS);
    const buf = synthCtx.createBuffer(1, n, sr);
    const data = buf.getChannelData(0);
    const rng = makeRng(20270102);
    const spreadS = 0.008;
    const attackLen = Math.max(1, Math.floor(0.004 * sr));
    const harmWeights = [1.0, 0.55, 0.3, 0.18, 0.1];
    const hasNoise = noiseSnrDb !== null && Number.isFinite(noiseSnrDb);

    beats.forEach((beat) => {
      const freqs = beat.direction === "U" ? [...beat.freqs].reverse() : beat.freqs;
      const mode = beat.mode || "clean";
      const decay = mode === "dead" ? 22.0 : mode === "buzz" ? 4.0 : 3.0;
      const pLen = Math.min(
        Math.floor(0.65 * sr),
        Math.max(Math.floor(0.05 * sr), Math.floor((durationS - beat.onsetS) * sr)),
      );
      const gain = (hasNoise ? 0.25 : 0.85) / Math.max(1, freqs.length);
      freqs.forEach((freq, sIdx) => {
        const pluck = new Float32Array(pLen);
        // Per-string rattle freqs match generate_chord_strum in tests/fixtures/audio_synth.py
        // (staggered to avoid pi-phase cancellation across the 8 ms strum spread).
        const rattleA = 2730 + sIdx * 173;
        const rattleB = 4190 + sIdx * 191;
        let peak = 0;
        for (let i = 0; i < pLen; i += 1) {
          const t = i / sr;
          const env = Math.min(1, i / attackLen) * Math.exp(-decay * t);
          let val = 0;
          for (let h = 0; h < harmWeights.length; h += 1) {
            const hf = freq * (h + 1);
            if (hf >= sr * 0.5) break;
            val += harmWeights[h] * Math.sin(2 * Math.PI * hf * t);
          }
          if (mode === "buzz") {
            val +=
              0.55 * Math.sin(2 * Math.PI * rattleA * t + 0.3 * rng()) +
              0.45 * Math.sin(2 * Math.PI * rattleB * t + 0.3 * rng()) +
              0.25 * (2 * rng() - 1);
          }
          const sample = val * env;
          pluck[i] = sample;
          if (Math.abs(sample) > peak) peak = Math.abs(sample);
        }
        const scale = peak > 0 ? gain / peak : 0;
        const start = Math.max(0, Math.round((beat.onsetS + sIdx * spreadS) * sr));
        const limit = Math.min(n, start + pLen);
        for (let i = start; i < limit; i += 1) {
          data[i] += pluck[i - start] * scale;
        }
      });
    });

    if (hasNoise) {
      let sigSq = 0;
      for (let i = 0; i < n; i += 1) sigSq += data[i] * data[i];
      const sigRms = Math.sqrt(sigSq / Math.max(1, n));
      const noise = new Float32Array(n);
      let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
      let noiseSq = 0;
      for (let i = 0; i < n; i += 1) {
        const u1 = Math.max(1e-7, rng());
        const u2 = rng();
        const white = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.969 * b2 + white * 0.153852;
        b3 = 0.8665 * b3 + white * 0.3104856;
        b4 = 0.55 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.016898;
        const pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;
        noise[i] = pink;
        noiseSq += pink * pink;
      }
      const noiseRms = Math.sqrt(noiseSq / Math.max(1, n));
      const targetRms = sigRms > 0 ? sigRms / Math.pow(10, noiseSnrDb / 20) : 0.05;
      const scale = noiseRms > 1e-12 ? targetRms / noiseRms : 0;
      for (let i = 0; i < n; i += 1) {
        data[i] = data[i] + noise[i] * scale;
      }
    }
    // Clamp to [-0.9, 0.9] so noisy bars trigger LOW_SNR instead of CLIPPING.
    for (let i = 0; i < n; i += 1) {
      data[i] = Math.max(-0.9, Math.min(0.9, data[i]));
    }
    return buf;
  }

  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: async () => ensureStream(),
    },
  });

  window.__dhadakTestSynth = {
    pluckDoneAt: 0,
    playPluck: (freqHz = 82.41, durS = 0.45, modeOrBuzz = false) => {
      ensureStream();
      window.__dhadakTestSynth.pluckDoneAt = 0;
      const mode =
        typeof modeOrBuzz === "string" ? modeOrBuzz : modeOrBuzz ? "buzz" : "clean";
      const decay = mode === "dead" ? 22.0 : mode === "buzz" ? 4.0 : 3.5;
      const n = Math.floor(synthCtx.sampleRate * durS);
      const buf = synthCtx.createBuffer(1, n, synthCtx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < n; i += 1) {
        const t = i / synthCtx.sampleRate;
        const env = Math.min(1, i / 120) * Math.exp(-decay * t);
        let v =
          Math.sin(2 * Math.PI * freqHz * t) +
          0.5 * Math.sin(4 * Math.PI * freqHz * t) +
          0.25 * Math.sin(6 * Math.PI * freqHz * t);
        if (mode === "buzz") {
          v +=
            0.55 * Math.sin(2 * Math.PI * 2900 * t) +
            0.3 * Math.sin(2 * Math.PI * 4190 * t);
        }
        data[i] = Math.max(-0.9, Math.min(0.9, 0.3 * env * v));
      }
      playBuffer(buf);
    },
    prepareChordBar: (beats, durationS = 4.0, noiseSnrDb = null) => {
      preparedBuf = buildChordBarBuffer(beats, durationS, noiseSnrDb);
    },
    playPrepared: () => {
      if (!preparedBuf) throw new Error("No prepared buffer");
      const buf = preparedBuf;
      preparedBuf = null;
      window.__dhadakTestSynth.pluckDoneAt = 0;
      playBuffer(buf);
    },
    playChordBar: (beats, durationS = 4.0, noiseSnrDb = null) => {
      window.__dhadakTestSynth.pluckDoneAt = 0;
      playBuffer(buildChordBarBuffer(beats, durationS, noiseSnrDb));
    },
    isReadyToRead: (minAfterMs = 450) => {
      const doneAt = window.__dhadakTestSynth.pluckDoneAt;
      return doneAt > 0 && performance.now() - doneAt >= minAfterMs;
    },
    endTrack: () => {
      if (currentTrack) {
        currentTrack.dispatchEvent(new Event("ended"));
      }
    },
  };
})();
"""

DENY_INIT_JS = r"""
(() => {
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: async () => {
        const err = new Error("Permission denied");
        err.name = "NotAllowedError";
        throw err;
      },
    },
  });
})();
"""


def _wait_until(predicate: Callable[[], bool], *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"condition not met within {timeout_s:.1f}s")


def _assert_dom_jargon_free(page: Any) -> None:
    lines: list[str] = page.evaluate(
        """() => {
          const out = [...document.body.innerText.split(/\\r?\\n/)];
          if (document.title) out.push(document.title);
          document.querySelectorAll('[aria-label]').forEach((el) => {
            const val = el.getAttribute('aria-label');
            if (val) out.push(val);
          });
          return out;
        }"""
    )
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        issues = audit_learner_text(line)
        if issues:
            raise AssertionError(
                f"Learner-facing DOM leaked jargon/discouraging text in {line!r}: {issues}"
            )


def _first_audible_ms(b64_pcm: str, *, threshold: float = 0.03) -> float:
    raw = base64.b64decode(b64_pcm)
    samples = array("f")
    samples.frombytes(raw)
    if sys.byteorder != "little":  # pragma: no cover
        samples.byteswap()
    for idx, val in enumerate(samples):
        if abs(val) >= threshold:
            return (idx / 48_000.0) * 1000.0
    raise AssertionError("Captured WebAudio buffer contained no audible strum")


def _install_loopback_align_route(
    page: Any,
    *,
    enabled_flag: list[bool],
    last_align: dict[str, float] | None = None,
) -> None:
    """Supply headless Chromium's MediaStream/btoa capture delay as loopback_offset_ms.

    `app.js` sends loopback_offset_ms=0 because Stage 1 has no browser calibration UI yet.
    On Windows headless Chromium, MediaStreamDestination -> ScriptProcessorNode(4096) plus
    synchronous btoa() adds 170-600 ms of leading silence (past strum_align's 180 ms band).
    """

    def _route(route: Any) -> None:
        if not enabled_flag[0]:
            route.continue_()
            return
        data = json.loads(route.request.post_data or "{}")
        onset_ms = _first_audible_ms(data["pcm_f32_b64"])
        assert 0.0 <= onset_ms <= 850.0, f"unexpected WebAudio capture delay: {onset_ms:.1f} ms"
        # Subtract the 20 ms scripted Beat 1 onsetS so loopback_offset_ms isolates capture delay.
        offset_ms = max(0.0, round(onset_ms - 20.0, 2))
        data["loopback_offset_ms"] = offset_ms
        if last_align is not None:
            last_align["onset_ms"] = round(onset_ms, 2)
            last_align["loopback_offset_ms"] = offset_ms
        route.continue_(post_data=json.dumps(data))

    page.route("**/api/score-bar", _route)


def _wait_mic_state(page: Any, expected: str) -> None:
    page.wait_for_function(
        "exp => document.getElementById('mic-status').dataset.state === exp",
        arg=expected,
    )


def _set_visibility(page: Any, state: str) -> None:
    page.evaluate(
        """(val) => {
          Object.defineProperty(document, 'visibilityState', {
            configurable: true,
            value: val,
          });
          document.dispatchEvent(new Event('visibilitychange'));
        }""",
        state,
    )


def _assert_one_eli5_tip_card(page: Any) -> None:
    coach_text = page.locator("#coach-text")
    assert coach_text.is_visible()
    assert coach_text.inner_text().strip()
    assert page.locator("#ai-badge").is_hidden()
    _assert_dom_jargon_free(page)


def _queue_bar_after_wipe(
    page: Any,
    beats: list[dict[str, Any]],
    *,
    trigger_js: str,
    observe_id: str,
    expected_text: str | None = None,
    duration_s: float = 4.0,
    noise_snr_db: float | None = None,
) -> None:
    """Pre-synthesize buffer, trigger an async wiping action, then play after wipeChunks()."""
    page.evaluate(
        "([trig, obsId, exp, b, d, snr]) => new Promise((resolve, reject) => {"
        " window.__dhadakTestSynth.prepareChordBar(b, d, snr);"
        " const target = document.getElementById(obsId);"
        " const timer = setTimeout(() => {"
        "   obs.disconnect();"
        "   reject(new Error(`timed out waiting for '${obsId}' update "
        "(expected=${exp}, last='${target.textContent}')`));"
        " }, 5000);"
        " const obs = new MutationObserver(() => {"
        "   if (exp === null || target.textContent === exp) {"
        "     obs.disconnect(); clearTimeout(timer);"
        # Next macrotask ensures the handler's post-render wipeChunks() microtask completes first.
        "     setTimeout(() => {"
        "       window.__dhadakTestSynth.playPrepared(); resolve();"
        "     }, 0);"
        "   }"
        " });"
        " obs.observe(target, { childList: true, characterData: true, subtree: true });"
        " (new Function(trig))();"
        "})",
        [trigger_js, observe_id, expected_text, beats, duration_s, noise_snr_db],
    )


def _queue_bar_after_next_drill(
    page: Any,
    expected_title: str,
    beats: list[dict[str, Any]],
    *,
    duration_s: float = 4.0,
) -> None:
    """Pre-synthesize buffer, click #next-drill-btn, start playback after wipeChunks()."""
    _queue_bar_after_wipe(
        page,
        beats,
        trigger_js="document.getElementById('next-drill-btn').click();",
        observe_id="drill-title",
        expected_text=expected_title,
        duration_s=duration_s,
    )


def _read_hit_states(page: Any) -> list[str]:
    """Wait for a freshly scored bar (caller ensures #feedback-btn is disabled beforehand)."""
    page.wait_for_function("() => document.getElementById('feedback-btn').disabled === false")
    return page.evaluate(
        "() => Array.from(document.querySelectorAll('#hit-strip .hit-tile'), "
        "(el) => el.dataset.state)"
    )


def _click_feedback_and_wait(page: Any, expected_remaining: str) -> None:
    page.click("#feedback-btn")
    page.wait_for_function(
        "exp => document.getElementById('feedback-remaining').textContent === exp",
        arg=expected_remaining,
    )
    assert page.locator("#feedback-btn").is_disabled()


def _check_string_verdict(
    page: Any,
    button_index: int,
    freq_hz: float,
    mode: str,
    expected_state: str,
) -> None:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    page.evaluate("([f, m]) => window.__dhadakTestSynth.playPluck(f, 0.45, m)", [freq_hz, mode])
    page.wait_for_function(
        f"() => window.__dhadakTestSynth.isReadyToRead({_MEDIA_STREAM_DRAIN_MS})"
    )
    page.locator("#string-check-grid button").nth(button_index).click()
    try:
        page.wait_for_function(
            "([idx, exp]) => document.querySelectorAll('.string-tile')[idx].dataset.state === exp",
            arg=[button_index, expected_state],
        )
    except PlaywrightTimeoutError as exc:
        actual = page.evaluate(
            "idx => { const el = document.querySelectorAll('.string-tile')[idx]; "
            "return el ? el.dataset.state : null; }",
            button_index,
        )
        notice = page.locator("#ui-notice").inner_text().strip()
        raise AssertionError(
            f"string check {button_index} ({mode}) expected {expected_state!r}, "
            f"got {actual!r}; notice={notice!r}"
        ) from exc


def _em_g_beats(mode: str = "clean", *, half_bar: bool = False) -> list[dict[str, Any]]:
    if half_bar:
        return [
            {"onsetS": 0.02, "freqs": _EM_FREQS, "direction": "D", "mode": mode},
            {"onsetS": 1.02, "freqs": _G_FREQS, "direction": "D", "mode": mode},
        ]
    return [
        {"onsetS": 0.02, "freqs": _EM_FREQS, "direction": "D", "mode": mode},
        {"onsetS": 1.02, "freqs": _EM_FREQS, "direction": "D", "mode": mode},
        {"onsetS": 2.02, "freqs": _G_FREQS, "direction": "D", "mode": mode},
        {"onsetS": 3.02, "freqs": _G_FREQS, "direction": "D", "mode": mode},
    ]


def main() -> int:
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp_dir:
        fb_dir = Path(tmp_dir) / "playwright_fb"
        with assert_no_raw_media_written(REPO_ROOT), assert_no_raw_media_written(Path(tmp_dir)):
            session = PracticeSession(feedback_dir=fb_dir)
            try:
                server = create_practice_server(
                    session, host="127.0.0.1", port=0, owns_session=True
                )
            except Exception:
                session.close()
                raise
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{server.bound_port}"
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(
                        headless=True,
                        args=["--autoplay-policy=no-user-gesture-required"],
                    )
                    try:
                        context = browser.new_context()
                        context.add_init_script(SYNTH_INIT_JS)
                        page = context.new_page()

                        console_errors: list[str] = []
                        page_errors: list[str] = []
                        external_requests: list[str] = []
                        expected_abort_errors: list[str] = []
                        expect_revoke_abort = False

                        def _on_console(msg: Any) -> None:
                            if msg.type != "error":
                                return
                            text = msg.text
                            if (
                                expect_revoke_abort
                                and text == "Failed to load resource: net::ERR_FAILED"
                            ):
                                expected_abort_errors.append(text)
                            else:
                                console_errors.append(text)

                        page.on("console", _on_console)
                        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                        page.on(
                            "request",
                            lambda req: (
                                external_requests.append(req.url)
                                if not req.url.startswith(base_url)
                                else None
                            ),
                        )

                        page.goto(base_url, wait_until="networkidle")
                        assert page.locator("#ai-badge").is_hidden()
                        assert page.locator("#feedback-btn").is_disabled()
                        assert page.locator(".beat-tile[data-active='true']").count() == 0, (
                            "No beat tile should be active while stopped"
                        )
                        _assert_dom_jargon_free(page)

                        # Profile/capo/lefty mirror checks.
                        page.click("#handedness-toggle")
                        page.wait_for_function(
                            "() => document.getElementById('handedness-toggle')"
                            ".getAttribute('aria-pressed') === 'true'"
                        )
                        assert "left hand" in (
                            page.locator("#chord-svg").get_attribute("aria-label") or ""
                        )
                        page.select_option("#capo-select", "2")
                        page.wait_for_function(
                            "() => document.getElementById('capo-badge').hidden === false"
                        )
                        page.select_option("#capo-select", "0")
                        page.wait_for_function(
                            "() => document.getElementById('capo-badge').hidden === true"
                        )
                        page.click("#handedness-toggle")
                        page.wait_for_function(
                            "() => document.getElementById('handedness-toggle')"
                            ".getAttribute('aria-pressed') === 'false'"
                        )

                        # Start mic, confirm active beat tile contrast (#fff on #005b8f), tune E2.
                        page.click("#mic-toggle")
                        _wait_mic_state(page, "listening")
                        page.wait_for_function(
                            "() => document.querySelectorAll("
                            "'.beat-tile[data-active=\"true\"]').length === 1"
                        )
                        subtle_color = page.evaluate(
                            "() => getComputedStyle("
                            "document.querySelector('.beat-tile[data-active=\"true\"] .subtle')"
                            ").color"
                        )
                        assert subtle_color == "rgb(255, 255, 255)", subtle_color

                        drain_js = (
                            "() => window.__dhadakTestSynth"
                            f".isReadyToRead({_MEDIA_STREAM_DRAIN_MS})"
                        )
                        page.evaluate("window.__dhadakTestSynth.playPluck(82.41, 0.45, 'clean')")
                        page.wait_for_function(drain_js)
                        # Complete /api/tune before starting Bar 1 so tune IPC and DOM render
                        # never overlap ScriptProcessorNode(4096) capture on the main thread.
                        page.click("#tune-btn")
                        page.wait_for_function(
                            "() => document.querySelector('.tuner-card')"
                            ".dataset.status === 'in_tune'"
                        )

                        align_enabled = [True]
                        last_align: dict[str, float] = {}
                        _install_loopback_align_route(
                            page, enabled_flag=align_enabled, last_align=last_align
                        )

                        # Bar 1: wipe post-tune silence via no-op #capo-select change, then play.
                        wipe_trigger = (
                            "document.getElementById('capo-select')"
                            ".dispatchEvent(new Event('change'));"
                        )
                        _queue_bar_after_wipe(
                            page,
                            _em_g_beats("clean"),
                            trigger_js=wipe_trigger,
                            observe_id="bar-counter",
                        )
                        page.wait_for_function(drain_js)
                        page.click("#score-bar-btn")
                        clean_states = _read_hit_states(page)
                        assert len(clean_states) == 4, f"{clean_states} align={last_align}"
                        assert not ({"buzz", "dead", "missed", "abstain"} & set(clean_states)), (
                            f"{clean_states} align={last_align}"
                        )
                        _assert_one_eli5_tip_card(page)
                        _click_feedback_and_wait(page, "4 of 5 left")
                        page.wait_for_function(drain_js)

                        # Bar 2: buzzing Em -> G activates string-check guidance (no IPC overlap).
                        _queue_bar_after_wipe(
                            page,
                            _em_g_beats("buzz"),
                            trigger_js=wipe_trigger,
                            observe_id="bar-counter",
                        )
                        page.wait_for_function(drain_js)
                        page.click("#score-bar-btn")
                        buzz_states = _read_hit_states(page)
                        assert "buzz" in buzz_states, f"{buzz_states} align={last_align}"
                        assert page.locator("#string-check-card.string-check-active").count() == 1
                        _assert_one_eli5_tip_card(page)
                        _click_feedback_and_wait(page, "3 of 5 left")
                        page.wait_for_function(drain_js)

                        # Bar 3: dead/muted Em -> G chords (no IPC overlap).
                        _queue_bar_after_wipe(
                            page,
                            _em_g_beats("dead"),
                            trigger_js=wipe_trigger,
                            observe_id="bar-counter",
                        )
                        page.wait_for_function(drain_js)
                        page.click("#score-bar-btn")
                        dead_states = _read_hit_states(page)
                        assert "dead" in dead_states, f"{dead_states} align={last_align}"
                        _assert_one_eli5_tip_card(page)
                        _click_feedback_and_wait(page, "2 of 5 left")
                        page.wait_for_function(drain_js)

                        # Bar 4: noisy room (SNR=3 dB < 10 dB, clamped [-0.9, 0.9]) -> LOW_SNR.
                        _queue_bar_after_wipe(
                            page,
                            _em_g_beats("clean", half_bar=True),
                            trigger_js=wipe_trigger,
                            observe_id="bar-counter",
                            duration_s=2.0,
                            noise_snr_db=3.0,
                        )
                        page.wait_for_function(drain_js)
                        align_enabled[0] = False
                        page.click("#score-bar-btn")
                        noisy_states = _read_hit_states(page)
                        assert noisy_states and set(noisy_states) == {"abstain"}, noisy_states
                        _assert_one_eli5_tip_card(page)
                        _click_feedback_and_wait(page, "1 of 5 left")

                        # Drain Chromium's ~270 ms MediaStream tail before wiping via simplify so
                        # Bar 4 pink noise never leaks into String Check 0.
                        page.wait_for_function(drain_js)
                        pace_before = page.locator("#speed-label").inner_text()
                        page.click("#simplify-btn")
                        page.wait_for_function(
                            "prev => document.getElementById('speed-label').textContent !== prev",
                            arg=pace_before,
                        )
                        # Let simplify's post-render wipeChunks() microtask finish before playPluck.
                        page.evaluate("() => new Promise(resolve => setTimeout(resolve, 0))")

                        # String checks with pinned frequencies covering buzz, dead, and clean.
                        _check_string_verdict(page, 0, 82.41, "buzz", "buzz")
                        _check_string_verdict(page, 1, 110.0, "dead", "dead")
                        _check_string_verdict(page, 2, 146.83, "clean", "clean")

                        # Next drill: simplify already lowered speed, so assert drill title.
                        expected_next_title = SAFE_DRILL_TITLES["guitar_open_c_am_intro"]
                        # Bar 5 on C -> Am re-enables feedback after next_drill() clears meta.
                        align_enabled[0] = True
                        c_am_beats = [
                            {"onsetS": 0.02, "freqs": _C_FREQS, "direction": "D", "mode": "clean"},
                            {"onsetS": 1.02, "freqs": _C_FREQS, "direction": "D", "mode": "clean"},
                            {"onsetS": 2.02, "freqs": _AM_FREQS, "direction": "D", "mode": "clean"},
                            {"onsetS": 3.02, "freqs": _AM_FREQS, "direction": "D", "mode": "clean"},
                        ]
                        _queue_bar_after_next_drill(page, expected_next_title, c_am_beats)
                        _assert_one_eli5_tip_card(page)
                        page.wait_for_function(drain_js)
                        page.click("#score-bar-btn")
                        c_am_states = _read_hit_states(page)
                        assert len(c_am_states) == 4, f"{c_am_states} align={last_align}"
                        assert not ({"buzz", "dead", "missed", "abstain"} & set(c_am_states)), (
                            f"{c_am_states} align={last_align}"
                        )
                        _assert_one_eli5_tip_card(page)
                        _click_feedback_and_wait(page, "0 of 5 left")
                        page.unroute("**/api/score-bar")

                        # Storage & cookies must remain completely empty.
                        storage_counts = page.evaluate(
                            """async () => {
                              let idbCount = 0;
                              if (indexedDB.databases) {
                                const dbs = await indexedDB.databases();
                                idbCount = dbs.length;
                              }
                              return {
                                local: localStorage.length,
                                session: sessionStorage.length,
                                idb: idbCount,
                                cookie: document.cookie,
                              };
                            }"""
                        )
                        assert storage_counts == {
                            "local": 0,
                            "session": 0,
                            "idb": 0,
                            "cookie": "",
                        }

                        # Stop Mic button stops session and clears active beat tile.
                        page.click("#mic-toggle")
                        _wait_mic_state(page, "stopped")
                        assert page.locator(".beat-tile[data-active='true']").count() == 0

                        # Restart & verify visibilitychange hidden -> visible syncs UI to stopped.
                        page.click("#mic-toggle")
                        _wait_mic_state(page, "listening")
                        _set_visibility(page, "hidden")
                        _wait_until(lambda: session.snapshot()["mic_state"] == "stopped")
                        # Mutate server state while hidden to prove visible tab re-syncs DOM.
                        session.update_profile(capo_fret=3)
                        _set_visibility(page, "visible")
                        _wait_mic_state(page, "stopped")
                        page.wait_for_function(
                            "() => document.getElementById('capo-badge').textContent === 'Capo 3'"
                        )
                        session.update_profile(capo_fret=0)
                        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
                        page.wait_for_function(
                            "() => document.getElementById('capo-badge').hidden === true"
                        )

                        # Hide, then become visible while /api/session/start is still held:
                        # UI must NEVER display 'listening' without live local mediaStream/audioCtx.
                        page.evaluate(
                            """() => {
                              window.__origFetch = window.fetch.bind(window);
                              window.__startInFlight = false;
                              window.__releaseStart = null;
                              window.fetch = async (url, opts) => {
                                if (url === '/api/session/start') {
                                  const res = await window.__origFetch(url, opts);
                                  window.__startInFlight = true;
                                  await new Promise((resolve) => {
                                    window.__releaseStart = resolve;
                                  });
                                  window.__startInFlight = false;
                                  return res;
                                }
                                return window.__origFetch(url, opts);
                              };
                            }"""
                        )
                        page.click("#mic-toggle")
                        page.wait_for_function("() => window.__startInFlight === true")
                        _set_visibility(page, "hidden")
                        _wait_until(lambda: session.snapshot()["mic_state"] == "stopped")
                        _set_visibility(page, "visible")
                        _wait_mic_state(page, "stopped")
                        assert page.locator("#mic-status").get_attribute("data-state") == "stopped"
                        page.evaluate(
                            """() => {
                              if (window.__releaseStart) window.__releaseStart();
                              window.fetch = window.__origFetch;
                            }"""
                        )
                        _wait_until(lambda: session.snapshot()["mic_state"] == "stopped")
                        _wait_mic_state(page, "stopped")

                        # Rapid Stop -> Start: stale /api/session/stop must not clobber Start.
                        page.click("#mic-toggle")
                        _wait_mic_state(page, "listening")
                        page.evaluate(
                            """() => {
                              window.__origFetchStop = window.fetch.bind(window);
                              window.__stopHeld = false;
                              window.__releaseStop = null;
                              window.fetch = async (url, opts) => {
                                if (url === '/api/session/stop') {
                                  window.__stopHeld = true;
                                  await new Promise((resolve) => {
                                    window.__releaseStop = resolve;
                                  });
                                  window.__stopHeld = false;
                                }
                                return window.__origFetchStop(url, opts);
                              };
                            }"""
                        )
                        page.click("#mic-toggle")  # Stop (held)
                        page.wait_for_function("() => window.__stopHeld === true")
                        page.click("#mic-toggle")  # Start immediately
                        page.evaluate(
                            """() => {
                              if (window.__releaseStop) window.__releaseStop();
                              window.fetch = window.__origFetchStop;
                            }"""
                        )
                        _wait_mic_state(page, "listening")
                        assert session.snapshot()["mic_state"] == "listening"

                        # track.ended triggers revoke; on network failure UI still fails closed.
                        expect_revoke_abort = True
                        page.route("**/api/session/revoke", lambda route: route.abort())
                        page.evaluate("window.__dhadakTestSynth.endTrack()")
                        _wait_mic_state(page, "revoked")
                        assert page.locator("#mic-toggle").get_attribute("aria-pressed") == "false"
                        _wait_until(lambda: len(expected_abort_errors) >= 1)
                        assert len(expected_abort_errors) == 1, expected_abort_errors
                        expect_revoke_abort = False
                        page.unroute("**/api/session/revoke")
                        page.click("#mic-toggle")
                        _wait_mic_state(page, "listening")
                        page.evaluate("window.__dhadakTestSynth.endTrack()")
                        _wait_mic_state(page, "revoked")

                        # Restart & verify pagehide instant stop (polled without fixed sleep).
                        page.click("#mic-toggle")
                        _wait_mic_state(page, "listening")
                        page.evaluate("window.dispatchEvent(new Event('pagehide'))")
                        _wait_until(lambda: session.snapshot()["mic_state"] == "stopped")
                        context.close()

                        # Fresh context verifying mic-denied UX + zero external requests.
                        deny_ctx = browser.new_context()
                        deny_ctx.add_init_script(DENY_INIT_JS)
                        deny_page = deny_ctx.new_page()
                        deny_page.on(
                            "console",
                            lambda msg: (
                                console_errors.append(msg.text) if msg.type == "error" else None
                            ),
                        )
                        deny_page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                        deny_page.on(
                            "request",
                            lambda req: (
                                external_requests.append(req.url)
                                if not req.url.startswith(base_url)
                                else None
                            ),
                        )
                        deny_page.goto(base_url, wait_until="networkidle")
                        deny_page.click("#mic-toggle")
                        deny_page.wait_for_function(
                            "() => document.getElementById('mic-status').dataset.state === 'denied'"
                        )
                        assert deny_page.locator("#mic-banner").is_visible()
                        _assert_dom_jargon_free(deny_page)
                        deny_ctx.close()
                    finally:
                        browser.close()

                # Check feedback JSON on disk.
                files = list(fb_dir.glob("feedback_*.json"))
                assert len(files) == 1, files
                entries = json.loads(files[0].read_text(encoding="utf-8"))
                assert len(entries) == 5, entries
                for item in entries:
                    assert set(item.keys()) == FEEDBACK_KEYS, item
                assert any(item["abstain_enum"] == "LOW_SNR" for item in entries), entries
                assert any(item["exercise_id"] == "guitar_open_c_am_intro" for item in entries), (
                    entries
                )

                assert len(expected_abort_errors) == 1, expected_abort_errors
                assert not console_errors, f"Console errors: {console_errors}"
                assert not page_errors, f"Page errors: {page_errors}"
                assert not external_requests, f"External requests: {external_requests}"
                print("[playwright-ui-e2e] PASS")
                return 0
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5.0)
                assert not thread.is_alive()


if __name__ == "__main__":
    raise SystemExit(main())
