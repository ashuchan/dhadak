"""Hardened loopback-only pure-stdlib HTTP server and CLI for the Stage 1 practice UI.

Binds strictly to `127.0.0.1` or `::1`, enforces Host/Origin/Sec-Fetch-Site CSRF guards,
strict CSP, bounded concurrency (503), bounded payload caps (413), strict JSON parsing,
and base64 float32 PCM validation with immediate mutable buffer zero-wiping.
"""

from __future__ import annotations

import argparse
import binascii
import ipaddress
import json
import math
import socket
import sys
import threading
import time
from array import array
from collections.abc import Callable, Sequence
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dhadak.audio_capture import NATIVE_SAMPLE_RATE_HZ, DhadakAudioError, DhadakStatus
from dhadak.dsp import DSP_STRING_CHECK_MIN_SAMPLES
from dhadak.feedback_log import resolve_default_feedback_dir
from dhadak.practice_session import (
    MAX_AUDIO_SAMPLES,
    MIN_BAR_AUDIO_SAMPLES,
    PracticeSession,
    SessionConflictError,
    _zero_wipe_f32_array,
)
from dhadak.telemetry_schema import (
    _check_exact_keys,
    _reject_constant,
    _reject_duplicate_keys,
    _require_bool,
)
from dhadak.tuner import TUNER_MIN_SAMPLES

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_CONTROL_BODY_BYTES = 16 * 1024
MAX_AUDIO_BODY_BYTES = 6 * 1024 * 1024
MAX_AUDIO_BASE64_CHARS = ((MAX_AUDIO_SAMPLES * 4 + 2) // 3) * 4
MAX_CONCURRENT_REQUESTS = 16
SOCKET_READ_TIMEOUT_S = 10.0
_MAX_CONTENT_LENGTH_DIGITS = 20

STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; media-src 'none'; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)"),
    ("X-Frame-Options", "DENY"),
)

_SINGLE_HEADERS = (
    "Host",
    "Origin",
    "Sec-Fetch-Site",
    "Content-Type",
    "Content-Length",
    "Transfer-Encoding",
)
_ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})
_POST_ROUTES = frozenset(
    {
        "/api/session/start",
        "/api/session/stop",
        "/api/session/revoke",
        "/api/page-hide",
        "/api/profile",
        "/api/tune",
        "/api/check-string",
        "/api/score-bar",
        "/api/drill/next",
        "/api/drill/simplify",
        "/api/feedback",
    }
)
_EMPTY_KEYS: frozenset[str] = frozenset()
_START_KEYS = frozenset({"permission_granted"})
_PROFILE_KEYS = frozenset({"profile_id", "capo_fret", "handedness"})
_STRING_AUDIO_KEYS = frozenset({"pcm_f32_b64", "sample_rate_hz", "string_index"})
_SCORE_BAR_KEYS = frozenset(
    {
        "pcm_f32_b64",
        "sample_rate_hz",
        "loopback_offset_ms",
        "tuning_offset_cents_max",
        "pain_stop",
        "elapsed_seconds",
    }
)
_BODY_503_BYTES = b'{"error":"server_overloaded"}'
_HEADER_503_BYTES = (
    "HTTP/1.1 503 Service Unavailable\r\n"
    + "".join(f"{name}: {val}\r\n" for name, val in SECURITY_HEADERS)
    + "Content-Type: application/json; charset=utf-8\r\n"
    + f"Content-Length: {len(_BODY_503_BYTES)}\r\n"
    + "Connection: close\r\n\r\n"
).encode("ascii") + _BODY_503_BYTES


class _HTTPError(Exception):
    def __init__(self, status_code: int, error: str) -> None:
        super().__init__(error)
        self.status_code = status_code
        self.error = error


def _validate_loopback_host(host: str) -> tuple[str, bool]:
    if not isinstance(host, str) or not host:
        raise ValueError("host must be a non-empty loopback IP literal ('127.0.0.1' or '::1')")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f"non-loopback or non-literal host rejected: {host!r} "
            "(only '127.0.0.1' or '::1' allowed)"
        ) from exc
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        raise ValueError(f"IPv4-mapped IPv6 host rejected: {host!r}")
    if addr == ipaddress.IPv4Address("127.0.0.1"):
        return ("127.0.0.1", False)
    if addr == ipaddress.IPv6Address("::1"):
        return ("::1", True)
    raise ValueError(f"non-loopback host rejected: {host!r} (only '127.0.0.1' or '::1' allowed)")


def _decode_pcm_f32_b64(value: Any, *, min_samples: int) -> array:
    if type(value) is not str or not value:
        raise ValueError("pcm_f32_b64 must be a non-empty base64 str")
    if len(value) > MAX_AUDIO_BASE64_CHARS:
        raise ValueError(f"pcm_f32_b64 exceeds max length ({MAX_AUDIO_BASE64_CHARS})")
    if len(value) % 4 != 0 or not value.isascii():
        raise ValueError("pcm_f32_b64 must be padded ASCII base64")
    try:
        raw = binascii.a2b_base64(value, strict_mode=True)
    except binascii.Error as exc:
        raise ValueError(f"invalid base64 audio payload: {exc}") from exc
    if len(raw) % 4 != 0:
        raise ValueError("decoded pcm_f32_b64 byte length must be a multiple of 4")
    sample_count = len(raw) // 4
    if not (min_samples <= sample_count <= MAX_AUDIO_SAMPLES):
        raise ValueError(
            f"decoded sample count {sample_count} must be in [{min_samples}, {MAX_AUDIO_SAMPLES}]"
        )
    buf = array("f")
    buf.frombytes(raw)
    # Immutable CPython bytes/str cannot be memset-wiped; drop the bytes reference immediately.
    del raw
    if sys.byteorder != "little":  # pragma: no cover
        buf.byteswap()
    if not math.isfinite(sum(buf)):
        _zero_wipe_f32_array(buf)
        raise ValueError("decoded PCM contains non-finite float32 sample")
    return buf


def _check_allowed_keys(body: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(set(body.keys()) - allowed)
    if extra:
        raise ValueError(f"unexpected {ctx} keys: {extra}")


# CPython lru_cache is lock-guarded and packaged web assets are immutable bytes at runtime.
@lru_cache(maxsize=len(STATIC_ASSETS))
def _load_static_asset(asset_name: str) -> bytes:
    return resources.files("dhadak").joinpath("web", asset_name).read_bytes()


class PracticeHTTPServer(ThreadingHTTPServer):
    """Loopback-only threaded HTTP server with bounded concurrency and IPv6 support."""

    # Override ThreadingHTTPServer default (True) to block local port hijacking via SO_REUSEADDR.
    allow_reuse_address = False
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: PracticeSession,
        *,
        is_ipv6: bool,
        owns_session: bool = False,
    ) -> None:
        self.address_family = socket.AF_INET6 if is_ipv6 else socket.AF_INET
        self.session = session
        self.owns_session = owns_session
        self.is_ipv6 = is_ipv6
        self._req_sem = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
        super().__init__(server_address, _PracticeRequestHandler)
        bound_ip = self.server_address[0]
        self.bound_port = int(self.server_address[1])
        self.expected_host = (
            f"[{bound_ip}]:{self.bound_port}" if is_ipv6 else (f"{bound_ip}:{self.bound_port}")
        )
        self.expected_origin = f"http://{self.expected_host}"
        self.expected_host_lower = self.expected_host.lower()
        self.expected_origin_lower = self.expected_origin.lower()

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Never print client IPs or tracebacks to stderr on unexpected request errors.
        return

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._req_sem.acquire(blocking=False):
            try:
                request.settimeout(0.05)
                request.sendall(_HEADER_503_BYTES)
                # Half-close and drain unread request bytes so Windows does not send TCP RST.
                request.shutdown(socket.SHUT_WR)
                request.recv(4096)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._req_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._req_sem.release()

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self.owns_session:
                self.session.close()


class _PracticeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: PracticeHTTPServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(SOCKET_READ_TIMEOUT_S)

    def log_message(self, format: str, *args: Any) -> None:
        # Never log PCM payloads, headers, request bodies, query strings, or client IPs.
        return

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        # BaseHTTPRequestHandler emits plain dict headers without get_all on HTTP/0.9 requests.
        if self.request_version == "HTTP/0.9" or not hasattr(self.headers, "get_all"):
            self.request_version = self.protocol_version
            self._send_json(400, {"error": "bad_request"}, drain_unread=True)
            return False
        return True

    def handle_expect_100(self) -> bool:
        self._send_json(417, {"error": "expectation_failed"}, drain_unread=True)
        return False

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        if getattr(self, "request_version", None) == "HTTP/0.9":
            self.request_version = self.protocol_version
        self._send_json(code, {"error": "bad_request"}, drain_unread=True)

    def _drain_unread_request(self, *, max_bytes: int = 65536) -> None:
        # Half-close and bounded-drain unread request bytes so Windows Winsock avoids TCP RST.
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.05)
            remaining = max_bytes
            while remaining > 0:
                chunk = self.connection.recv(min(4096, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def _write_response(
        self,
        status_code: int,
        content_type: str,
        body: bytes,
        *,
        extra_headers: Sequence[tuple[str, str]] = (),
        drain_unread: bool = False,
    ) -> None:
        self.send_response(status_code)
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        for name, value in extra_headers:
            self.send_header(name, value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        if drain_unread:
            self._drain_unread_request()

    def _send_json(
        self,
        status_code: int,
        payload: dict[str, Any],
        *,
        extra_headers: Sequence[tuple[str, str]] = (),
        drain_unread: bool = False,
    ) -> None:
        raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._write_response(
            status_code,
            "application/json; charset=utf-8",
            raw,
            extra_headers=extra_headers,
            drain_unread=drain_unread,
        )

    def _validate_headers(self, *, is_post: bool) -> None:
        for name in _SINGLE_HEADERS:
            values = self.headers.get_all(name)
            if values is not None and len(values) > 1:
                raise _HTTPError(
                    403 if name in ("Host", "Origin", "Sec-Fetch-Site") else 400,
                    f"duplicate_{name.lower().replace('-', '_')}",
                )
        host = self.headers.get("Host")
        if host is None or host.strip().lower() != self.server.expected_host_lower:
            raise _HTTPError(403, "invalid_host")
        if is_post:
            origin = self.headers.get("Origin")
            if origin is not None and origin.strip().lower() != self.server.expected_origin_lower:
                raise _HTTPError(403, "invalid_origin")
            fetch_site = self.headers.get("Sec-Fetch-Site")
            if fetch_site is not None and fetch_site.strip().lower() not in _ALLOWED_FETCH_SITES:
                raise _HTTPError(403, "invalid_fetch_site")

    def _read_json_body(self, max_bytes: int, *, allow_empty: bool = False) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding") is not None:
            raise _HTTPError(400, "transfer_encoding_rejected")
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            if allow_empty:
                return {}
            raise _HTTPError(400, "missing_content_length")
        stripped_len = raw_len.strip()
        if (
            not stripped_len.isascii()
            or not stripped_len.isdigit()
            or len(stripped_len) > _MAX_CONTENT_LENGTH_DIGITS
        ):
            raise _HTTPError(400, "invalid_content_length")
        content_length = int(stripped_len)
        if content_length > max_bytes:
            raise _HTTPError(413, "payload_too_large")
        if content_length == 0:
            if allow_empty:
                return {}
            raise _HTTPError(400, "empty_body")
        raw_ctype = self.headers.get("Content-Type")
        media_type = "" if raw_ctype is None else raw_ctype.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            raise _HTTPError(415, "unsupported_media_type")
        deadline = time.monotonic() + SOCKET_READ_TIMEOUT_S
        chunks: list[bytes] = []
        remaining = content_length
        try:
            while remaining > 0:
                budget = deadline - time.monotonic()
                if budget <= 0.0:
                    raise _HTTPError(400, "read_failed")
                self.connection.settimeout(budget)
                chunk = self.rfile.read1(min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            body_bytes = b"".join(chunks)
        except OSError as exc:
            raise _HTTPError(400, "read_failed") from exc
        finally:
            chunks.clear()
        if len(body_bytes) != content_length:
            raise _HTTPError(400, "incomplete_body")
        try:
            text = body_bytes.decode("utf-8")
            parsed = json.loads(
                text,
                parse_constant=_reject_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise _HTTPError(400, "invalid_json") from exc
        finally:
            del body_bytes
        if not isinstance(parsed, dict):
            raise _HTTPError(400, "json_object_required")
        return parsed

    def _run_session_action(self, fn: Callable[[], dict[str, Any]]) -> None:
        try:
            self._send_json(200, fn())
        except _HTTPError as exc:
            extra = (("Allow", "GET"),) if exc.status_code == 405 else ()
            self._send_json(
                exc.status_code,
                {"error": exc.error},
                extra_headers=extra,
                drain_unread=True,
            )
        except SessionConflictError as exc:
            self._send_json(409, {"error": str(exc)}, drain_unread=True)
        except DhadakAudioError as exc:
            status_code = (
                409
                if exc.status in (DhadakStatus.NOT_ACTIVE, DhadakStatus.PERMISSION_DENIED)
                else 400
            )
            self._send_json(status_code, {"error": str(exc)}, drain_unread=True)
        except (TypeError, ValueError) as exc:
            self._send_json(400, {"error": str(exc)}, drain_unread=True)
        except Exception:
            self._send_json(500, {"error": "internal_error"}, drain_unread=True)

    def _with_decoded_pcm(
        self,
        body: dict[str, Any],
        *,
        allowed: frozenset[str],
        ctx: str,
        min_samples: int,
        action: Callable[[array], dict[str, Any]],
    ) -> dict[str, Any]:
        _check_allowed_keys(body, allowed, ctx)
        if "pcm_f32_b64" not in body or "sample_rate_hz" not in body:
            raise ValueError(f"{ctx} requires pcm_f32_b64 and sample_rate_hz")
        b64_pcm = body.pop("pcm_f32_b64")
        pcm = _decode_pcm_f32_b64(b64_pcm, min_samples=min_samples)
        del b64_pcm
        try:
            return action(pcm)
        finally:
            _zero_wipe_f32_array(pcm)

    def _handle_tune(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._with_decoded_pcm(
            body,
            allowed=_STRING_AUDIO_KEYS,
            ctx="tune",
            min_samples=TUNER_MIN_SAMPLES,
            action=lambda pcm: self.server.session.evaluate_tuner_audio(
                pcm,
                sample_rate_hz=body["sample_rate_hz"],
                string_index=body.get("string_index"),
            ),
        )

    def _handle_check_string(self, body: dict[str, Any]) -> dict[str, Any]:
        raw_idx = body.get("string_index", -1)
        idx = -1 if raw_idx is None else raw_idx
        return self._with_decoded_pcm(
            body,
            allowed=_STRING_AUDIO_KEYS,
            ctx="check-string",
            min_samples=DSP_STRING_CHECK_MIN_SAMPLES,
            action=lambda pcm: self.server.session.check_string_audio(
                pcm, sample_rate_hz=body["sample_rate_hz"], string_index=idx
            ),
        )

    def _handle_score_bar(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._with_decoded_pcm(
            body,
            allowed=_SCORE_BAR_KEYS,
            ctx="score-bar",
            min_samples=MIN_BAR_AUDIO_SAMPLES,
            action=lambda pcm: self.server.session.score_bar_audio(
                pcm,
                sample_rate_hz=body["sample_rate_hz"],
                loopback_offset_ms=body.get("loopback_offset_ms", 0.0),
                tuning_offset_cents_max=body.get("tuning_offset_cents_max", 0.0),
                pain_stop=body.get("pain_stop", False),
                elapsed_seconds=body.get("elapsed_seconds", 0.0),
            ),
        )

    def do_GET(self) -> None:
        self.close_connection = True
        try:
            self._validate_headers(is_post=False)
            path = urlsplit(self.path).path
            if path in STATIC_ASSETS:
                filename, content_type = STATIC_ASSETS[path]
                self._write_response(200, content_type, _load_static_asset(filename))
                return
            if path == "/favicon.ico":
                self.send_response(204)
                for name, value in SECURITY_HEADERS:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            if path == "/api/state":
                self._send_json(200, self.server.session.snapshot())
                return
            if path in _POST_ROUTES:
                self._send_json(
                    405, {"error": "method_not_allowed"}, extra_headers=(("Allow", "POST"),)
                )
                return
            self._send_json(404, {"error": "not_found"})
        except _HTTPError as exc:
            self._send_json(exc.status_code, {"error": exc.error}, drain_unread=True)
        except Exception:
            self._send_json(500, {"error": "internal_error"}, drain_unread=True)

    def do_POST(self) -> None:
        self.close_connection = True
        path = urlsplit(self.path).path

        def _dispatch() -> dict[str, Any]:
            self._validate_headers(is_post=True)
            session = self.server.session
            if path == "/api/session/start":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_allowed_keys(body, _START_KEYS, "session/start")
                granted = _require_bool(body.get("permission_granted", True), "permission_granted")
                return session.start_mic(permission_granted=granted)
            if path == "/api/session/stop":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_exact_keys(body, _EMPTY_KEYS, "session/stop")
                return session.stop_mic()
            if path == "/api/session/revoke":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_exact_keys(body, _EMPTY_KEYS, "session/revoke")
                return session.revoke_mic()
            if path == "/api/page-hide":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_exact_keys(body, _EMPTY_KEYS, "page-hide")
                return session.page_hide()
            if path == "/api/profile":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES)
                _check_allowed_keys(body, _PROFILE_KEYS, "profile")
                for key in ("profile_id", "capo_fret", "handedness"):
                    if key in body and body[key] is None:
                        raise ValueError(f"{key} must not be null")
                return session.update_profile(
                    profile_id=body.get("profile_id"),
                    capo_fret=body.get("capo_fret"),
                    handedness=body.get("handedness"),
                )
            if path == "/api/tune":
                if not session.is_listening:
                    raise SessionConflictError("microphone capture is not active")
                return self._handle_tune(self._read_json_body(MAX_AUDIO_BODY_BYTES))
            if path == "/api/check-string":
                if not session.is_listening:
                    raise SessionConflictError("microphone capture is not active")
                return self._handle_check_string(self._read_json_body(MAX_AUDIO_BODY_BYTES))
            if path == "/api/score-bar":
                if not session.is_listening:
                    raise SessionConflictError("microphone capture is not active")
                return self._handle_score_bar(self._read_json_body(MAX_AUDIO_BODY_BYTES))
            if path == "/api/drill/next":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_exact_keys(body, _EMPTY_KEYS, "drill/next")
                return session.next_drill()
            if path == "/api/drill/simplify":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_exact_keys(body, _EMPTY_KEYS, "drill/simplify")
                return session.simplify_drill()
            if path == "/api/feedback":
                body = self._read_json_body(MAX_CONTROL_BODY_BYTES, allow_empty=True)
                _check_exact_keys(body, _EMPTY_KEYS, "feedback")
                return session.record_played_it_right()
            if path in STATIC_ASSETS or path == "/api/state":
                raise _HTTPError(405, "method_not_allowed")
            raise _HTTPError(404, "not_found")

        self._run_session_action(_dispatch)


def create_practice_server(
    session: PracticeSession,
    *,
    host: str = DEFAULT_HOST,
    port: int = 0,
    owns_session: bool = False,
) -> PracticeHTTPServer:
    """Create a hardened loopback-only `PracticeHTTPServer` bound to `127.0.0.1` or `::1`."""
    normalized_host, is_ipv6 = _validate_loopback_host(host)
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port must be an int in [0, 65535], got {port!r}")
    return PracticeHTTPServer(
        (normalized_host, port),
        session,
        is_ipv6=is_ipv6,
        owns_session=owns_session,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: `python -B -m dhadak.practice_server`."""
    parser = argparse.ArgumentParser(description="Start the local Dhadak practice server.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Loopback IP ('127.0.0.1' or '::1').")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (0 for auto).")
    parser.add_argument("--feedback-dir", type=Path, default=None, help="Feedback JSON directory.")
    args = parser.parse_args(argv)

    feedback_dir = (
        resolve_default_feedback_dir() if args.feedback_dir is None else args.feedback_dir
    )
    session = PracticeSession(feedback_dir=feedback_dir)
    server = create_practice_server(session, host=args.host, port=args.port, owns_session=True)
    host_label = f"[{server.server_address[0]}]" if server.is_ipv6 else server.server_address[0]
    print(f"Dhadak practice UI listening at http://{host_label}:{server.bound_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MAX_AUDIO_BASE64_CHARS",
    "MAX_AUDIO_BODY_BYTES",
    "MAX_CONCURRENT_REQUESTS",
    "MAX_CONTROL_BODY_BYTES",
    "NATIVE_SAMPLE_RATE_HZ",
    "PracticeHTTPServer",
    "SECURITY_HEADERS",
    "STATIC_ASSETS",
    "create_practice_server",
    "main",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
