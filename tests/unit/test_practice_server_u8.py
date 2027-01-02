"""Unit tests for U8 hardened loopback PracticeHTTPServer and CLI."""

from __future__ import annotations

import base64
import http.client
import json
import socket
import threading
from array import array
from pathlib import Path

import pytest

import dhadak
from dhadak.audio_capture import NATIVE_SAMPLE_RATE_HZ
from dhadak.practice_server import (
    MAX_AUDIO_BASE64_CHARS,
    MAX_CONTROL_BODY_BYTES,
    SECURITY_HEADERS,
    PracticeHTTPServer,
    _decode_pcm_f32_b64,
    _validate_loopback_host,
    create_practice_server,
    main,
)
from dhadak.practice_session import PracticeSession
from tests.fixtures.audio_synth import generate_string_pluck


def _encode_pcm(samples: array) -> str:
    return base64.b64encode(samples.tobytes()).decode("ascii")


def _raw_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    is_ipv6: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    conn_host = f"[{host}]" if is_ipv6 else host
    conn = http.client.HTTPConnection(conn_host, port, timeout=10.0)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        default_host = f"[{host}]:{port}" if is_ipv6 else f"{host}:{port}"
        req_headers = {"Host": default_host}
        if headers:
            req_headers.update(headers)
        for key, val in req_headers.items():
            conn.putheader(key, val)
        if body and "Content-Length" not in req_headers and "Transfer-Encoding" not in req_headers:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _assert_security_headers(headers: dict[str, str]) -> None:
    for key, val in SECURITY_HEADERS:
        assert headers.get(key.lower()) == val


@pytest.mark.unit
def test_loopback_validation_and_dhadak_sorted_exports() -> None:
    assert _validate_loopback_host("127.0.0.1") == ("127.0.0.1", False)
    assert _validate_loopback_host("::1") == ("::1", True)

    for bad_host in (
        "",
        "0.0.0.0",
        "::",
        "::ffff:127.0.0.1",
        "192.168.1.10",
        "localhost",
        "example.com",
    ):
        with pytest.raises(ValueError):
            _validate_loopback_host(bad_host)

    # Confirm __all__ is strictly sorted and exports U8 symbols.
    assert dhadak.__all__ == sorted(dhadak.__all__)
    for name in (
        "FeedbackEntry",
        "FeedbackLogger",
        "PracticeHTTPServer",
        "PracticeSession",
        "create_practice_server",
        "lesson_to_strum_request",
        "resolve_voicing_profile_id",
        "assign_chord_fingers",
        "audit_learner_text",
    ):
        assert name in dhadak.__all__


@pytest.mark.unit
def test_decode_pcm_f32_b64_validation() -> None:
    good = generate_string_pluck(82.41, 0.1)
    decoded = _decode_pcm_f32_b64(_encode_pcm(good), min_samples=100)
    assert len(decoded) == len(good)

    for bad in (123, None, "", "!!!", "abc", "éééé", "A" * (MAX_AUDIO_BASE64_CHARS + 4)):
        with pytest.raises(ValueError):
            _decode_pcm_f32_b64(bad, min_samples=1)  # type: ignore[arg-type]
    # Non-multiple of 4 bytes.
    with pytest.raises(ValueError, match="multiple of 4"):
        _decode_pcm_f32_b64(base64.b64encode(b"\x00\x01").decode("ascii"), min_samples=1)
    # Sample count below min_samples.
    with pytest.raises(ValueError, match="sample count"):
        _decode_pcm_f32_b64(base64.b64encode(b"\x00\x00\x00\x00").decode("ascii"), min_samples=10)
    # Non-finite float32 (NaN, +inf, -inf).
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_arr = array("f", [bad_val] * 16)
        with pytest.raises(ValueError, match="non-finite"):
            _decode_pcm_f32_b64(_encode_pcm(bad_arr), min_samples=1)


@pytest.mark.unit
def test_server_headers_csrf_static_allowlist_and_errors(tmp_path: Path) -> None:
    session = PracticeSession(feedback_dir=tmp_path / "fb")
    server = create_practice_server(session, host="127.0.0.1", port=0, owns_session=True)
    assert server.allow_reuse_address is False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.bound_port
    try:
        # Static allowlist works and carries full security headers; /favicon.ico returns 204.
        for path, ctype in (
            ("/", "text/html"),
            ("/index.html", "text/html"),
            ("/styles.css", "text/css"),
            ("/app.js", "application/javascript"),
        ):
            code, hdrs, body = _raw_request("127.0.0.1", port, "GET", path)
            assert code == 200 and ctype in hdrs["content-type"] and body
            _assert_security_headers(hdrs)
        code, hdrs, body = _raw_request("127.0.0.1", port, "GET", "/favicon.ico")
        assert code == 204 and body == b""
        _assert_security_headers(hdrs)

        # Path traversal & missing routes -> 404; wrong HTTP methods -> 405.
        for bad_path in ("/../../pyproject.toml", "/web/index.html", "/api/unknown"):
            code, hdrs, _ = _raw_request("127.0.0.1", port, "GET", bad_path)
            assert code == 404
            _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request("127.0.0.1", port, "GET", "/api/tune")
        assert code == 405 and hdrs.get("allow") == "POST"
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/state",
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )
        assert code == 405 and hdrs.get("allow") == "GET"
        _assert_security_headers(hdrs)

        # M1: Host mismatch, localhost alias, Origin mismatch/'null', same-site -> 403.
        for bad_hdrs in (
            {"Host": f"localhost:{port}"},
            {"Host": "evil.example:80"},
        ):
            code, hdrs, _ = _raw_request("127.0.0.1", port, "GET", "/api/state", headers=bad_hdrs)
            assert code == 403
            _assert_security_headers(hdrs)

        for bad_csrf in (
            {"Origin": "http://evil.example", "Content-Type": "application/json"},
            {"Origin": "null", "Content-Type": "application/json"},
            {"Sec-Fetch-Site": "same-site", "Content-Type": "application/json"},
            {"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
        ):
            code, hdrs, _ = _raw_request(
                "127.0.0.1", port, "POST", "/api/session/start", headers=bad_csrf, body=b"{}"
            )
            assert code == 403
            _assert_security_headers(hdrs)

        # Duplicate framing/security headers rejected with raw socket.
        for dup_name, dup_val, exp_status in (
            ("Host", f"127.0.0.1:{port}", b"HTTP/1.1 403"),
            ("Origin", f"http://127.0.0.1:{port}", b"HTTP/1.1 403"),
            ("Sec-Fetch-Site", "same-origin", b"HTTP/1.1 403"),
            ("Content-Type", "application/json", b"HTTP/1.1 400"),
            ("Content-Length", "2", b"HTTP/1.1 400"),
            ("Transfer-Encoding", "chunked", b"HTTP/1.1 400"),
        ):
            extra = (
                f"{dup_name}: {dup_val}\r\n{dup_name}: {dup_val}\r\n"
                if dup_name == "Host"
                else f"Host: 127.0.0.1:{port}\r\n{dup_name}: {dup_val}\r\n{dup_name}: {dup_val}\r\n"
            )
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                sock.sendall(
                    f"POST /api/state HTTP/1.1\r\n{extra}Connection: close\r\n\r\n".encode("ascii")
                )
                raw_resp = sock.recv(4096)
            assert raw_resp.startswith(exp_status), f"{dup_name}: {raw_resp!r}"

        # Expect: 100-continue rejected cleanly with 417 JSON.
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            sock.sendall(
                f"POST /api/session/start HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Expect: 100-continue\r\nContent-Type: application/json\r\n"
                f"Content-Length: 2\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            raw_exp = sock.recv(4096)
        assert raw_exp.startswith(b"HTTP/1.1 417")

        # Malformed HTTP request line uses send_error JSON (zero HTML leakage).
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            sock.sendall(b"BADREQUEST\r\n\r\n")
            chunks = []
            while True:
                part = sock.recv(4096)
                if not part:
                    break
                chunks.append(part)
            raw_bad = b"".join(chunks)
        assert raw_bad.startswith(b"HTTP/1.1 400") and b"bad_request" in raw_bad

        # HTTP/0.9 request (GET /\r\n\r\n) returns proper HTTP/1.1 400 + SECURITY_HEADERS.
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            sock.sendall(b"GET /\r\n\r\n")
            chunks = []
            while True:
                part = sock.recv(4096)
                if not part:
                    break
                chunks.append(part)
            raw_09 = b"".join(chunks)
        assert raw_09.startswith(b"HTTP/1.1 400")
        assert b"content-security-policy:" in raw_09.lower()
        assert b"bad_request" in raw_09

        # Valid same-origin + charset=utf-8 accepted.
        code, _, data = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/session/start",
            headers={
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json; charset=utf-8",
            },
            body=b'{"permission_granted":true}',
        )
        assert code == 200 and json.loads(data)["mic_state"] == "listening"

        # 415 on non-JSON, 413 on oversized control/audio bodies, 400 on bad Content-Length/JSON.
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "text/plain"},
            body=b'{"capo_fret":1}',
        )
        assert code == 415
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "application/json"},
            body=b" " * (MAX_CONTROL_BODY_BYTES + 1),
        )
        assert code == 413
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/tune",
            headers={"Content-Type": "application/json", "Content-Length": str(7 * 1024 * 1024)},
            body=b"{}",
        )
        assert code == 413
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Transfer-Encoding": "chunked", "Content-Type": "application/json"},
            body=b"0\r\n\r\n",
        )
        assert code == 400
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "application/json", "Content-Length": "+10"},
        )
        assert code == 400
        _assert_security_headers(hdrs)
        code, hdrs, body = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "application/json", "Content-Length": "9" * 5000},
        )
        assert code == 400 and json.loads(body) == {"error": "invalid_content_length"}
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "application/json"},
        )
        assert code == 400
        _assert_security_headers(hdrs)
        for bad_body in (
            b"{bad",
            b'{"capo_fret":NaN}',
            b'{"capo_fret":1,"capo_fret":2}',
            b"[]",
            b"\xff\xfe",
        ):
            code, hdrs, _ = _raw_request(
                "127.0.0.1",
                port,
                "POST",
                "/api/profile",
                headers={"Content-Type": "application/json"},
                body=bad_body,
            )
            assert code == 400
            _assert_security_headers(hdrs)

        # Explicit null profile field -> 400; missing body on /api/profile -> 400.
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "application/json"},
            body=b'{"capo_fret":null}',
        )
        assert code == 400
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Type": "application/json"},
            body=b"",
        )
        assert code == 400

        # Bounded concurrency semaphore returns 503 with full security headers when saturated.
        acquired: list[bool] = []
        try:
            for _ in range(16):
                acquired.append(server._req_sem.acquire(blocking=True, timeout=2.0))
            assert all(acquired)
            code, hdrs, body = _raw_request("127.0.0.1", port, "GET", "/api/state")
            assert code == 503 and b"server_overloaded" in body
            _assert_security_headers(hdrs)
        finally:
            for ok in acquired:
                if ok:
                    server._req_sem.release()

        # Audio routes validation (wrong sample_rate_hz -> 400, missing fields -> 400).
        pluck_b64 = _encode_pcm(generate_string_pluck(82.41, 0.2))
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/tune",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"pcm_f32_b64": pluck_b64, "sample_rate_hz": 44100}).encode("utf-8"),
        )
        assert code == 400
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/check-string",
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )
        assert code == 400
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/score-bar",
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )
        assert code == 400

        # Feedback before scoring -> 409; invalid Content-Length -> 400.
        code, _, _ = _raw_request("127.0.0.1", port, "POST", "/api/feedback")
        assert code == 409
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/profile",
            headers={"Content-Length": "-1", "Content-Type": "application/json"},
        )
        assert code == 400

        # Exercise /api/tune, /api/check-string (None -> -1),
        # /api/drill/simplify, /api/drill/next, /api/session/stop, /api/session/revoke
        # (/api/score-bar is exercised in the IPv6 20 s boundary test below).
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/tune",
            headers={"Content-Type": "application/json"},
            body=json.dumps(
                {"pcm_f32_b64": pluck_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ}
            ).encode("utf-8"),
        )
        assert code == 200
        code, _, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/check-string",
            headers={"Content-Type": "application/json"},
            body=json.dumps(
                {
                    "pcm_f32_b64": _encode_pcm(generate_string_pluck(82.41, 0.25)),
                    "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ,
                    "string_index": None,
                }
            ).encode("utf-8"),
        )
        assert code == 200
        code, _, _ = _raw_request("127.0.0.1", port, "POST", "/api/drill/simplify")
        assert code == 200
        code, _, _ = _raw_request("127.0.0.1", port, "POST", "/api/drill/next")
        assert code == 200
        code, _, data = _raw_request("127.0.0.1", port, "POST", "/api/session/stop")
        assert code == 200 and json.loads(data)["mic_state"] == "stopped"
        code, _, data = _raw_request("127.0.0.1", port, "POST", "/api/session/revoke")
        assert code == 200 and json.loads(data)["mic_state"] == "revoked"
        code, _, data = _raw_request("127.0.0.1", port, "POST", "/api/page-hide")
        assert code == 200 and json.loads(data)["mic_state"] == "stopped"
        # Audio while stopped -> 409 (short-circuited before reading/decoding oversized PCM).
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/tune",
            headers={"Content-Type": "application/json", "Content-Length": str(7 * 1024 * 1024)},
            body=b"{}",
        )
        assert code == 409
        _assert_security_headers(hdrs)
        code, hdrs, _ = _raw_request(
            "127.0.0.1",
            port,
            "POST",
            "/api/tune",
            headers={"Content-Type": "application/json"},
            body=json.dumps(
                {"pcm_f32_b64": pluck_b64, "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ}
            ).encode("utf-8"),
        )
        assert code == 409
        _assert_security_headers(hdrs)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


@pytest.mark.unit
def test_server_internal_error_returns_500_without_stderr_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = PracticeSession(feedback_dir=tmp_path / "fb")
    server = create_practice_server(session, host="127.0.0.1", port=0, owns_session=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(
            session,
            "snapshot",
            lambda: (_ for _ in ()).throw(RuntimeError("boom secret 127.0.0.1")),
        )
        code, hdrs, body = _raw_request("127.0.0.1", server.bound_port, "GET", "/api/state")
        assert code == 500 and json.loads(body) == {"error": "internal_error"}
        _assert_security_headers(hdrs)
        monkeypatch.setattr(
            session,
            "next_drill",
            lambda: (_ for _ in ()).throw(RuntimeError("post boom")),
        )
        code, hdrs, body = _raw_request("127.0.0.1", server.bound_port, "POST", "/api/drill/next")
        assert code == 500 and json.loads(body) == {"error": "internal_error"}
        _assert_security_headers(hdrs)
        server.handle_error(None, ("127.0.0.1", 12345))
        captured = capsys.readouterr()
        assert captured.err == ""
    finally:
        monkeypatch.undo()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


@pytest.mark.unit
def test_server_ipv6_loopback_and_16s_audio_payload(tmp_path: Path) -> None:
    session = PracticeSession(
        feedback_dir=tmp_path / "fb", exercise_id="guitar_spanish_compas_12_intro"
    )
    server = create_practice_server(session, host="::1", port=0, owns_session=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, hdrs, data = _raw_request("::1", server.bound_port, "GET", "/api/state", is_ipv6=True)
        assert code == 200 and json.loads(data)["profile_id"] == "guitar_steel_standard"
        _assert_security_headers(hdrs)

        code, _, _ = _raw_request(
            "::1",
            server.bound_port,
            "POST",
            "/api/session/start",
            headers={"Content-Type": "application/json"},
            body=b'{"permission_granted":true}',
            is_ipv6=True,
        )
        assert code == 200

        # B4: full 20 s MAX_AUDIO_SAMPLES (960,000 float32 samples, ~5.12 MB base64) boundary.
        pcm_20s = array("f", [0.0]) * (20 * NATIVE_SAMPLE_RATE_HZ)
        payload = json.dumps(
            {"pcm_f32_b64": _encode_pcm(pcm_20s), "sample_rate_hz": NATIVE_SAMPLE_RATE_HZ}
        ).encode("utf-8")
        code, _, data = _raw_request(
            "::1",
            server.bound_port,
            "POST",
            "/api/score-bar",
            headers={"Content-Type": "application/json"},
            body=payload,
            is_ipv6=True,
        )
        assert code == 200 and json.loads(data)["bar_index"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


@pytest.mark.unit
def test_server_cli_main_clean_shutdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called = False
    closed = False
    orig_close = PracticeSession.close

    def _instant_serve(self: PracticeHTTPServer) -> None:
        nonlocal called
        called = True

    def _spy_close(self: PracticeSession) -> None:
        nonlocal closed
        closed = True
        orig_close(self)

    monkeypatch.setattr(PracticeHTTPServer, "serve_forever", _instant_serve)
    monkeypatch.setattr(PracticeSession, "close", _spy_close)
    rc = main(["--host", "127.0.0.1", "--port", "0", "--feedback-dir", str(tmp_path / "cli_fb")])
    assert rc == 0
    assert called is True
    assert closed is True
