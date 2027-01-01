"""Pure-stdlib deterministic 48 kHz synthetic guitar PCM fixtures (strictly in-memory)."""

from __future__ import annotations

import math
import random
from array import array
from collections.abc import Sequence

DEFAULT_SAMPLE_RATE = 48_000


def generate_string_pluck(
    freq_hz: float,
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mode: str = "clean",
    missing_fundamental: bool = False,
    seed: int = 0,
) -> array:
    """Synthesize one deterministic string pluck strictly in RAM (float32 array)."""
    if freq_hz <= 0 or duration_s <= 0 or sample_rate <= 0:
        raise ValueError("freq_hz, duration_s, and sample_rate must be positive")
    if mode not in ("clean", "buzz", "dead"):
        raise ValueError(f"Unsupported pluck mode: {mode}")

    rng = random.Random(seed)
    n_samples = int(round(duration_s * sample_rate))
    samples = array("f", [0.0]) * n_samples

    decay_rate = {"clean": 3.0, "buzz": 4.0, "dead": 22.0}[mode]
    harmonic_weights = (
        (0.05, 0.70, 0.55, 0.35, 0.20) if missing_fundamental else (1.0, 0.55, 0.30, 0.18, 0.10)
    )
    attack_len = max(1, int(0.004 * sample_rate))
    nyquist = sample_rate * 0.5

    for idx in range(n_samples):
        t = idx / sample_rate
        attack = min(1.0, idx / attack_len)
        env = attack * math.exp(-decay_rate * t)
        val = 0.0
        for harmonic_idx, weight in enumerate(harmonic_weights, start=1):
            h_freq = freq_hz * harmonic_idx
            if h_freq >= nyquist:
                break
            val += weight * math.sin(2.0 * math.pi * h_freq * t)
        if mode == "buzz":
            # Inharmonic metallic fret rattle in the 2-6 kHz band.
            rattle = (
                0.35 * math.sin(2.0 * math.pi * 2730.0 * t + 0.3 * rng.random())
                + 0.25 * math.sin(2.0 * math.pi * 4190.0 * t + 0.3 * rng.random())
                + 0.15 * (2.0 * rng.random() - 1.0)
            )
            val += rattle * math.exp(-2.5 * t)
        samples[idx] = val * env

    peak = max((abs(s) for s in samples), default=0.0)
    if peak > 0.0:
        scale = 0.85 / peak
        for idx in range(n_samples):
            samples[idx] *= scale
    return samples


def _mix_into(target: array, source: array, offset_idx: int, gain: float) -> None:
    limit = min(len(target), offset_idx + len(source))
    for i in range(max(0, offset_idx), limit):
        target[i] += source[i - offset_idx] * gain


def generate_strum_bar(
    string_freqs: Sequence[float],
    beat_times_s: Sequence[float],
    direction_seq: Sequence[str],
    *,
    duration_s: float = 2.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    noise_snr_db: float | None = None,
    clip: bool = False,
    seed: int = 0,
) -> array:
    """Synthesize a multi-strum guitar bar with deterministic timing and micro-spread."""
    if not string_freqs:
        raise ValueError("string_freqs must not be empty")
    if len(beat_times_s) != len(direction_seq):
        raise ValueError("beat_times_s and direction_seq must have equal length")

    n_samples = int(round(duration_s * sample_rate))
    buffer = array("f", [0.0]) * n_samples
    spread_s = 0.008  # 8 ms per string (~40 ms across 6 strings).

    for strum_idx, (beat_t, direction) in enumerate(zip(beat_times_s, direction_seq, strict=True)):
        if direction not in ("D", "U"):
            raise ValueError(f"Unsupported stroke direction: {direction}")
        ordered_freqs = list(string_freqs) if direction == "D" else list(reversed(string_freqs))
        gain = 1.0 / len(ordered_freqs)
        for s_idx, freq in enumerate(ordered_freqs):
            pluck = generate_string_pluck(
                freq_hz=freq,
                duration_s=min(0.6, max(0.1, duration_s - beat_t)),
                sample_rate=sample_rate,
                seed=seed + strum_idx * 100 + s_idx,
            )
            offset = int(round((beat_t + s_idx * spread_s) * sample_rate))
            _mix_into(buffer, pluck, offset, gain=gain)

    if clip:
        # Apply single post-mix overdrive/clamp pass so earlier strings never compound gain.
        for i in range(n_samples):
            buffer[i] = max(-1.0, min(1.0, buffer[i] * 2.2))

    if noise_snr_db is not None:
        rng = random.Random(seed + 9999)
        signal_rms = math.sqrt(sum(s * s for s in buffer) / max(1, len(buffer)))
        noise_rms = signal_rms / (10.0 ** (noise_snr_db / 20.0)) if signal_rms > 0 else 0.01
        for i in range(n_samples):
            sample = buffer[i] + rng.gauss(0.0, noise_rms)
            buffer[i] = max(-1.0, min(1.0, sample))
    return buffer


def _require_positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return result


def highpass_biquad(
    samples: Sequence[float] | array,
    cutoff_hz: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    q: float = 1.0 / math.sqrt(2.0),
) -> array:
    """Apply a pure-stdlib 2nd-order RBJ Butterworth high-pass biquad filter in RAM."""
    if isinstance(samples, (str, bytes, bytearray)):
        raise TypeError(f"samples must be a float array or sequence, got {type(samples).__name__}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")
    fc = _require_positive_finite(cutoff_hz, "cutoff_hz")
    if fc >= sample_rate * 0.5:
        raise ValueError(f"cutoff_hz ({fc}) must be < Nyquist ({sample_rate * 0.5})")
    q_val = _require_positive_finite(q, "q")

    omega = 2.0 * math.pi * fc / sample_rate
    cos_w = math.cos(omega)
    alpha = math.sin(omega) / (2.0 * q_val)
    a0 = 1.0 + alpha
    b0 = ((1.0 + cos_w) * 0.5) / a0
    b1 = -(1.0 + cos_w) / a0
    b2 = b0
    a1 = (-2.0 * cos_w) / a0
    a2 = (1.0 - alpha) / a0

    out = array("f", [0.0]) * len(samples)
    x1 = 0.0
    x2 = 0.0
    y1 = 0.0
    y2 = 0.0
    for i, raw in enumerate(samples):
        x0 = float(raw)
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = x0
        y2 = y1
        y1 = y0
        out[i] = y0
    return out
