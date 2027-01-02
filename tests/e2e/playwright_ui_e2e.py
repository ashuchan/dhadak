"""Standalone headless Chromium Playwright E2E runner for the U8 practice UI.

Run directly with:
    python -B tests/e2e/playwright_ui_e2e.py

Deliberately NOT named `test_*.py` so CI pytest never auto-collects or skips it when
Playwright is absent.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dhadak.feedback_log import FEEDBACK_KEYS  # noqa: E402
from dhadak.practice_server import create_practice_server  # noqa: E402
from dhadak.practice_session import PracticeSession  # noqa: E402
from dhadak.practice_view_models import audit_learner_text  # noqa: E402
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written  # noqa: E402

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

  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: async () => ensureStream(),
    },
  });

  window.__dhadakTestSynth = {
    pluckDoneAt: 0,
    playPluck: (freqHz = 82.41, durS = 0.45, buzz = false) => {
      ensureStream();
      window.__dhadakTestSynth.pluckDoneAt = 0;
      const n = Math.floor(synthCtx.sampleRate * durS);
      const buf = synthCtx.createBuffer(1, n, synthCtx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < n; i += 1) {
        const t = i / synthCtx.sampleRate;
        const env = Math.min(1, i / 120) * Math.exp(-3.5 * t);
        let v =
          Math.sin(2 * Math.PI * freqHz * t) +
          0.5 * Math.sin(4 * Math.PI * freqHz * t) +
          0.25 * Math.sin(6 * Math.PI * freqHz * t);
        if (buzz) {
          v += 0.55 * Math.sin(2 * Math.PI * 2900 * t) + 0.3 * Math.sin(2 * Math.PI * 4190 * t);
        }
        data[i] = Math.max(-0.9, Math.min(0.9, 0.3 * env * v));
      }
      const src = synthCtx.createBufferSource();
      src.buffer = buf;
      src.connect(dest);
      src.onended = () => {
        window.__dhadakTestSynth.pluckDoneAt = performance.now();
      };
      src.start();
    },
    isReadyToRead: () => {
      const doneAt = window.__dhadakTestSynth.pluckDoneAt;
      return doneAt > 0 && performance.now() - doneAt >= 180;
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


def _wait_until(predicate: object, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return
        time.sleep(0.02)
    raise AssertionError(f"condition not met within {timeout_s:.1f}s")


def _assert_dom_jargon_free(page: object) -> None:
    lines: list[str] = page.evaluate(  # type: ignore[attr-defined]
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


def _wait_mic_state(page: object, expected: str) -> None:
    page.wait_for_function(  # type: ignore[attr-defined]
        "exp => document.getElementById('mic-status').dataset.state === exp",
        arg=expected,
    )


def main() -> int:
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp_dir:
        fb_dir = Path(tmp_dir) / "playwright_fb"
        with assert_no_raw_media_written(REPO_ROOT), assert_no_raw_media_written(Path(tmp_dir)):
            session = PracticeSession(feedback_dir=fb_dir)
            server = create_practice_server(session, host="127.0.0.1", port=0, owns_session=True)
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

                        def _on_console(msg: object) -> None:
                            if msg.type != "error":  # type: ignore[attr-defined]
                                return
                            text = msg.text  # type: ignore[attr-defined]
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

                        page.evaluate("window.__dhadakTestSynth.playPluck(82.41, 0.45, false)")
                        page.wait_for_function("() => window.__dhadakTestSynth.isReadyToRead()")
                        page.click("#tune-btn")
                        page.wait_for_function(
                            "() => document.querySelector('.tuner-card')"
                            ".dataset.status === 'in_tune'"
                        )

                        # Play 5 bars, verify template AI badge stays hidden, log 5 entries.
                        for idx in range(5):
                            page.evaluate("window.__dhadakTestSynth.playPluck(82.41, 0.4, true)")
                            page.wait_for_function("() => window.__dhadakTestSynth.isReadyToRead()")
                            page.click("#score-bar-btn")
                            page.wait_for_function(
                                "() => document.getElementById('feedback-btn').disabled === false"
                            )
                            assert page.locator("#ai-badge").is_hidden()
                            page.click("#feedback-btn")
                            page.wait_for_function(
                                "expected => document.getElementById('feedback-remaining')"
                                ".textContent === expected",
                                arg=f"{4 - idx} of 5 left",
                            )
                            assert page.locator("#feedback-btn").is_disabled()

                        # String check button triggers U3 'buzz' verdict deterministically.
                        page.evaluate("window.__dhadakTestSynth.playPluck(82.41, 0.45, true)")
                        page.wait_for_function("() => window.__dhadakTestSynth.isReadyToRead()")
                        page.locator("#string-check-grid button").first.click()
                        page.wait_for_function(
                            "() => document.querySelector('.string-tile').dataset.state === 'buzz'"
                        )

                        # Simplify & Next drill controls.
                        pace_before = page.locator("#speed-label").inner_text()
                        page.click("#simplify-btn")
                        page.wait_for_function(
                            "prev => document.getElementById('speed-label').textContent !== prev",
                            arg=pace_before,
                        )
                        title_before = page.locator("#drill-title").inner_text()
                        page.click("#next-drill-btn")
                        page.wait_for_function(
                            "prev => document.getElementById('drill-title').textContent !== prev",
                            arg=title_before,
                        )
                        _assert_dom_jargon_free(page)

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
                        page.evaluate(
                            """() => {
                              Object.defineProperty(document, 'visibilityState', {
                                configurable: true,
                                value: 'hidden',
                              });
                              document.dispatchEvent(new Event('visibilitychange'));
                            }"""
                        )
                        _wait_until(lambda: session.snapshot()["mic_state"] == "stopped")
                        # Mutate server state while hidden to prove visible tab re-syncs DOM.
                        session.update_profile(capo_fret=3)
                        page.evaluate(
                            """() => {
                              Object.defineProperty(document, 'visibilityState', {
                                configurable: true,
                                value: 'visible',
                              });
                              document.dispatchEvent(new Event('visibilitychange'));
                            }"""
                        )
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
                        page.evaluate(
                            """() => {
                              Object.defineProperty(document, 'visibilityState', {
                                configurable: true,
                                value: 'hidden',
                              });
                              document.dispatchEvent(new Event('visibilitychange'));
                            }"""
                        )
                        _wait_until(lambda: session.snapshot()["mic_state"] == "stopped")
                        page.evaluate(
                            """() => {
                              Object.defineProperty(document, 'visibilityState', {
                                configurable: true,
                                value: 'visible',
                              });
                              document.dispatchEvent(new Event('visibilitychange'));
                            }"""
                        )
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
                assert len(files) == 1
                entries = json.loads(files[0].read_text(encoding="utf-8"))
                assert len(entries) == 5
                for item in entries:
                    assert set(item.keys()) == FEEDBACK_KEYS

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
