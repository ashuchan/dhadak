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
    decay_rate: float | None = None,
    buzz_tone_hz: float = 2730.0,
    seed: int = 0,
) -> array:
    """Synthesize one deterministic string pluck strictly in RAM (float32 array)."""
    if freq_hz <= 0 or duration_s <= 0 or sample_rate <= 0:
        raise ValueError("freq_hz, duration_s, and sample_rate must be positive")
    if mode not in ("clean", "buzz", "dead"):
        raise ValueError(f"Unsupported pluck mode: {mode}")

    nyquist = sample_rate * 0.5
    resolved_buzz_hz = _require_positive_finite(buzz_tone_hz, "buzz_tone_hz")
    if resolved_buzz_hz >= nyquist:
        raise ValueError(f"buzz_tone_hz ({resolved_buzz_hz}) must be < Nyquist ({nyquist})")
    if decay_rate is not None:
        resolved_decay = _require_positive_finite(decay_rate, "decay_rate")
    else:
        resolved_decay = {"clean": 3.0, "buzz": 4.0, "dead": 22.0}[mode]

    rng = random.Random(seed)
    n_samples = int(round(duration_s * sample_rate))
    samples = array("f", [0.0]) * n_samples

    harmonic_weights = (
        (0.05, 0.70, 0.55, 0.35, 0.20) if missing_fundamental else (1.0, 0.55, 0.30, 0.18, 0.10)
    )
    attack_len = max(1, int(0.004 * sample_rate))

    for idx in range(n_samples):
        t = idx / sample_rate
        attack = min(1.0, idx / attack_len)
        env = attack * math.exp(-resolved_decay * t)
        val = 0.0
        for harmonic_idx, weight in enumerate(harmonic_weights, start=1):
            h_freq = freq_hz * harmonic_idx
            if h_freq >= nyquist:
                break
            val += weight * math.sin(2.0 * math.pi * h_freq * t)
        if mode == "buzz":
            # Inharmonic metallic fret rattle in the 2-6 kHz band.
            rattle = (
                0.35 * math.sin(2.0 * math.pi * resolved_buzz_hz * t + 0.3 * rng.random())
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
    pluck_dur_s: float = 0.6,
    seed: int = 0,
) -> array:
    """Synthesize a multi-strum guitar bar with deterministic timing and micro-spread."""
    if not string_freqs:
        raise ValueError("string_freqs must not be empty")
    if len(beat_times_s) != len(direction_seq):
        raise ValueError("beat_times_s and direction_seq must have equal length")
    resolved_pluck_dur = _require_positive_finite(pluck_dur_s, "pluck_dur_s")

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
                duration_s=min(resolved_pluck_dur, max(0.1, duration_s - beat_t)),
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


def _require_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value}")
    return result


def _validate_samples_array(samples: Sequence[float] | array) -> list[float]:
    if isinstance(samples, (str, bytes, bytearray)):
        raise TypeError(f"samples must be a float array or sequence, got {type(samples).__name__}")
    return [float(x) for x in samples]


def _radix2_fft_inplace(re: list[float], im: list[float], *, inverse: bool = False) -> None:
    n = len(re)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    sign = 2.0 * math.pi if inverse else -2.0 * math.pi
    length = 2
    while length <= n:
        half = length >> 1
        angle = sign / length
        wlen_re = math.cos(angle)
        wlen_im = math.sin(angle)
        for i in range(0, n, length):
            wr = 1.0
            wi = 0.0
            for k in range(half):
                u = i + k
                v = u + half
                ur = re[u]
                ui = im[u]
                vr = re[v] * wr - im[v] * wi
                vi = re[v] * wi + im[v] * wr
                re[u] = ur + vr
                im[u] = ui + vi
                re[v] = ur - vr
                im[v] = ui - vi
                wr, wi = wr * wlen_re - wi * wlen_im, wr * wlen_im + wi * wlen_re
        length <<= 1
    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            re[i] *= inv_n
            im[i] *= inv_n


def _scale_and_mix_noise(src: list[float], noise: list[float], snr_db: float) -> array:
    n = len(src)
    if n == 0:
        return array("f")
    sig_rms = math.sqrt(sum(x * x for x in src) / n)
    noise_rms = math.sqrt(sum(x * x for x in noise) / n)
    target_rms = sig_rms / (10.0 ** (snr_db / 20.0)) if sig_rms > 0.0 else 0.01
    scale = (target_rms / noise_rms) if noise_rms > 1e-12 else 0.0
    out = array("f", [0.0]) * n
    for i in range(n):
        out[i] = max(-1.0, min(1.0, src[i] + noise[i] * scale))
    return out


def add_pink_noise(
    samples: Sequence[float] | array,
    snr_db: float,
    *,
    seed: int = 0,
) -> array:
    """Mix Paul Kellet 7-pole pink noise into samples at the requested SNR (dB)."""
    src = _validate_samples_array(samples)
    target_snr = _require_finite_number(snr_db, "snr_db")
    rng = random.Random(seed)
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
    noise: list[float] = [0.0] * len(src)
    for i in range(len(src)):
        white = rng.gauss(0.0, 1.0)
        b0 = 0.99886 * b0 + white * 0.0555179
        b1 = 0.99332 * b1 + white * 0.0750759
        b2 = 0.96900 * b2 + white * 0.1538520
        b3 = 0.86650 * b3 + white * 0.3104856
        b4 = 0.55000 * b4 + white * 0.5329522
        b5 = -0.7616 * b5 - white * 0.0168980
        noise[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362
        b6 = white * 0.115926
    return _scale_and_mix_noise(src, noise, target_snr)


def add_fft_pink_noise(
    samples: Sequence[float] | array,
    snr_db: float,
    *,
    seed: int = 0,
) -> array:
    """Mix short-block N=4096 overlap-add FFT-shaped 1/sqrt(f) pink noise at SNR (dB)."""
    src = _validate_samples_array(samples)
    target_snr = _require_finite_number(snr_db, "snr_db")
    n = len(src)
    if n == 0:
        return array("f")
    rng = random.Random(seed)
    fft_n = 4096
    hop = 2048
    half = fft_n // 2
    win = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / fft_n) for i in range(fft_n)]
    inv_sqrt_k = [0.0] + [1.0 / math.sqrt(k) for k in range(1, half)] + [1.0 / math.sqrt(half)]

    padded_len = n + fft_n
    acc = [0.0] * padded_len
    for start in range(0, n, hop):
        re = [0.0] * fft_n
        im = [0.0] * fft_n
        re[0] = 0.0
        for k in range(1, half):
            phase = rng.uniform(0.0, 2.0 * math.pi)
            mag = inv_sqrt_k[k]
            vr = mag * math.cos(phase)
            vi = mag * math.sin(phase)
            re[k] = vr
            im[k] = vi
            re[fft_n - k] = vr
            im[fft_n - k] = -vi
        re[half] = inv_sqrt_k[half] * (1.0 if rng.random() >= 0.5 else -1.0)
        _radix2_fft_inplace(re, im, inverse=True)
        for i in range(fft_n):
            acc[start + i] += re[i] * win[i]
    noise = acc[:n]
    return _scale_and_mix_noise(src, noise, target_snr)


def generate_metronome_click_track(
    click_times_s: Sequence[float],
    *,
    duration_s: float = 2.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    click_dur_s: float = 0.012,
    freq_hz: float = 1200.0,
    amplitude: float = 0.85,
    decay_tau_s: float = 0.003,
) -> array:
    """Synthesize deterministic damped-sine metronome clicks strictly in RAM."""
    dur = _require_positive_finite(duration_s, "duration_s")
    c_dur = _require_positive_finite(click_dur_s, "click_dur_s")
    fc = _require_positive_finite(freq_hz, "freq_hz")
    amp = _require_positive_finite(amplitude, "amplitude")
    tau = _require_positive_finite(decay_tau_s, "decay_tau_s")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")
    if fc >= sample_rate * 0.5:
        raise ValueError(f"freq_hz ({fc}) must be < Nyquist ({sample_rate * 0.5})")

    n_samples = int(round(dur * sample_rate))
    click_len = max(1, int(round(c_dur * sample_rate)))
    buf = array("f", [0.0]) * n_samples
    for raw_t in click_times_s:
        t0 = _require_finite_number(raw_t, "click_time_s")
        if t0 < 0.0:
            raise ValueError(f"click_time_s must be >= 0, got {t0}")
        offset = int(round(t0 * sample_rate))
        limit = min(n_samples, offset + click_len)
        for i in range(offset, limit):
            dt = (i - offset) / sample_rate
            val = amp * math.sin(2.0 * math.pi * fc * dt) * math.exp(-dt / tau)
            buf[i] = max(-1.0, min(1.0, buf[i] + val))
    return buf


def generate_reverberant_bar(
    dry_samples: Sequence[float] | array,
    rt60_s: float,
    *,
    drr_db: float = 3.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mode: str = "dense",
    seed: int = 0,
) -> array:
    """Apply deterministic dense-RIR or 4-line Householder FDN reverberation in RAM."""
    dry = _validate_samples_array(dry_samples)
    rt60 = _require_positive_finite(rt60_s, "rt60_s")
    drr = _require_finite_number(drr_db, "drr_db")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")
    if mode not in ("dense", "fdn"):
        raise ValueError(f"Unsupported reverb mode: {mode}")
    n = len(dry)
    if n == 0:
        return array("f")

    if mode == "dense":
        rng = random.Random(seed)
        rir_len = max(1, min(int(round(rt60 * sample_rate)), int(round(2.0 * sample_rate))))
        decay_const = 6.907755278982137 / rt60  # ln(1000) / RT60
        rir = [
            rng.gauss(0.0, 1.0) * math.exp(-decay_const * (i / sample_rate)) for i in range(rir_len)
        ]
        block_len = 8192
        fft_len = 16384
        n_blocks = (n + block_len - 1) // block_len
        n_parts = (rir_len + block_len - 1) // block_len
        sig_re: list[list[float]] = []
        sig_im: list[list[float]] = []
        for b in range(n_blocks):
            re = [0.0] * fft_len
            im = [0.0] * fft_len
            base = b * block_len
            take = min(block_len, n - base)
            re[:take] = dry[base : base + take]
            _radix2_fft_inplace(re, im, inverse=False)
            sig_re.append(re)
            sig_im.append(im)
        rir_re: list[list[float]] = []
        rir_im: list[list[float]] = []
        for p in range(n_parts):
            re = [0.0] * fft_len
            im = [0.0] * fft_len
            base = p * block_len
            take = min(block_len, rir_len - base)
            re[:take] = rir[base : base + take]
            _radix2_fft_inplace(re, im, inverse=False)
            rir_re.append(re)
            rir_im.append(im)
        wet = [0.0] * n
        for out_b in range(n_blocks):
            acc_re = [0.0] * fft_len
            acc_im = [0.0] * fft_len
            max_p = min(n_parts, out_b + 1)
            for p in range(max_p):
                sr_b = sig_re[out_b - p]
                si_b = sig_im[out_b - p]
                hr_p = rir_re[p]
                hi_p = rir_im[p]
                for k in range(fft_len):
                    acc_re[k] += sr_b[k] * hr_p[k] - si_b[k] * hi_p[k]
                    acc_im[k] += sr_b[k] * hi_p[k] + si_b[k] * hr_p[k]
            _radix2_fft_inplace(acc_re, acc_im, inverse=True)
            base = out_b * block_len
            for i in range(fft_len):
                pos = base + i
                if pos >= n:
                    break
                wet[pos] += acc_re[i]
    else:
        scale_sr = sample_rate / DEFAULT_SAMPLE_RATE
        delays = [max(32, int(round(d * scale_sr))) for d in (1399, 1777, 2063, 2543)]
        gains = [10.0 ** (-3.0 * d / (rt60 * sample_rate)) for d in delays]
        bufs = [[0.0] * d for d in delays]
        ptrs = [0, 0, 0, 0]
        wet = [0.0] * n
        for i, x in enumerate(dry):
            y0 = bufs[0][ptrs[0]]
            y1 = bufs[1][ptrs[1]]
            y2 = bufs[2][ptrs[2]]
            y3 = bufs[3][ptrs[3]]
            wet[i] = 0.25 * (y0 + y1 + y2 + y3)
            half_sum = 0.5 * (y0 + y1 + y2 + y3)
            fb = (y0 - half_sum, y1 - half_sum, y2 - half_sum, y3 - half_sum)
            for ch in range(4):
                bufs[ch][ptrs[ch]] = x + gains[ch] * fb[ch]
                ptrs[ch] = (ptrs[ch] + 1) % delays[ch]

    dry_rms = math.sqrt(sum(x * x for x in dry) / n)
    wet_rms = math.sqrt(sum(x * x for x in wet) / n)
    wet_gain = (
        (dry_rms * (10.0 ** (-drr / 20.0)) / wet_rms) if dry_rms > 0.0 and wet_rms > 1e-12 else 0.0
    )
    mixed = [dry[i] + wet[i] * wet_gain for i in range(n)]
    peak = max((abs(x) for x in mixed), default=0.0)
    norm = (0.95 / peak) if peak > 0.95 else 1.0
    out = array("f", [0.0]) * n
    for i, x in enumerate(mixed):
        out[i] = x * norm
    return out


def generate_cough_knock_burst(
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    burst_start_s: float = 0.0,
    burst_dur_s: float = 0.08,
    amplitude: float = 0.75,
    seed: int = 0,
) -> array:
    """Synthesize a broadband percussive cough/knock burst strictly in RAM."""
    dur = _require_positive_finite(duration_s, "duration_s")
    b_start = _require_finite_number(burst_start_s, "burst_start_s")
    b_dur = _require_positive_finite(burst_dur_s, "burst_dur_s")
    amp = _require_positive_finite(amplitude, "amplitude")
    if b_start < 0.0:
        raise ValueError(f"burst_start_s must be >= 0, got {b_start}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")

    n_samples = int(round(dur * sample_rate))
    start_idx = int(round(b_start * sample_rate))
    burst_len = max(1, int(round(b_dur * sample_rate)))
    rng = random.Random(seed)
    buf = array("f", [0.0]) * n_samples
    for i in range(burst_len):
        idx = start_idx + i
        if idx >= n_samples:
            break
        env = math.sin(math.pi * (i / max(1, burst_len - 1))) ** 0.5
        buf[idx] = max(-1.0, min(1.0, amp * env * rng.uniform(-1.0, 1.0)))
    return buf


def generate_speech_bleed_burst(
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.45,
    seed: int = 0,
) -> array:
    """Synthesize gliding formant-band vowel-like speech bleed strictly in ~[330, 1775] Hz."""
    dur = _require_positive_finite(duration_s, "duration_s")
    amp = _require_positive_finite(amplitude, "amplitude")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")

    rng = random.Random(seed)
    phase_offset = rng.uniform(0.0, 2.0 * math.pi)
    n_samples = int(round(dur * sample_rate))
    buf = array("f", [0.0]) * n_samples
    phase = 0.0
    weights = ((2, 1.0), (3, 0.8), (4, 0.6), (5, 0.4))
    for i in range(n_samples):
        t = i / sample_rate
        f0 = 260.0 + 95.0 * math.sin(2.0 * math.pi * 3.5 * t + phase_offset)
        phase += 2.0 * math.pi * f0 / sample_rate
        env = 0.55 + 0.45 * math.sin(2.0 * math.pi * 4.2 * t + 0.4)
        sample = sum(w * math.sin(k * phase) for k, w in weights) / 2.8
        buf[i] = max(-1.0, min(1.0, amp * env * sample))
    return buf


def _chord_harmonic_weights(
    harmonic_weights: Sequence[float] | None,
    rolloff_db_oct: float | None,
) -> tuple[float, ...]:
    if harmonic_weights is not None:
        return tuple(_require_positive_finite(w, "harmonic_weight") for w in harmonic_weights)
    if rolloff_db_oct is not None:
        roll = _require_finite_number(rolloff_db_oct, "rolloff_db_oct")
        if roll > 0.0:
            raise ValueError(f"rolloff_db_oct must be <= 0, got {roll}")
        return tuple(2.0 ** (roll * math.log2(k) / 6.0) for k in range(1, 6))
    return (1.0, 0.55, 0.30, 0.18, 0.10)


def generate_chord_strum(
    midi_tuning: Sequence[int],
    frets: Sequence[int],
    *,
    capo_fret: int = 0,
    onset_s: float = 0.0,
    direction: str = "D",
    duration_s: float = 1.0,
    pluck_dur_s: float = 0.7,
    spread_s: float = 0.008,
    fade_out_s: float = 0.0,
    gain: float = 1.0,
    string_modes: Sequence[str] | None = None,
    stray_open_strings: Sequence[int] = (),
    omitted_strings: Sequence[int] = (),
    harmonic_weights: Sequence[float] | None = None,
    rolloff_db_oct: float | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 0,
) -> array:
    """Synthesize one capo-aware chord strum with optional missing/stray/buzz/dead strings."""
    if direction not in ("D", "U"):
        raise ValueError(f"Unsupported stroke direction: {direction}")
    if len(midi_tuning) != len(frets) or not midi_tuning:
        raise ValueError(
            "midi_tuning and frets must be non-empty and equal length, "
            f"got {len(midi_tuning)} and {len(frets)}"
        )
    if string_modes is not None and len(string_modes) != len(midi_tuning):
        raise ValueError(
            "string_modes length must match midi_tuning length, "
            f"got {len(string_modes)} and {len(midi_tuning)}"
        )
    dur = _require_positive_finite(duration_s, "duration_s")
    t_onset = _require_finite_number(onset_s, "onset_s")
    if t_onset < 0.0:
        raise ValueError(f"onset_s must be >= 0, got {t_onset}")
    pluck_dur = _require_positive_finite(pluck_dur_s, "pluck_dur_s")
    spread = _require_finite_number(spread_s, "spread_s")
    if spread < 0.0:
        raise ValueError(f"spread_s must be >= 0, got {spread}")
    fade_out = _require_finite_number(fade_out_s, "fade_out_s")
    if fade_out < 0.0:
        raise ValueError(f"fade_out_s must be >= 0, got {fade_out}")
    resolved_gain = _require_positive_finite(gain, "gain")
    weights = _chord_harmonic_weights(harmonic_weights, rolloff_db_oct)

    n_samples = int(round(dur * sample_rate))
    buf = array("f", [0.0]) * n_samples
    omitted_set = set(omitted_strings)
    stray_set = set(stray_open_strings)
    active_entries: list[tuple[int, float, str]] = []
    for s_idx, (open_midi, fret) in enumerate(zip(midi_tuning, frets, strict=True)):
        if s_idx in omitted_set:
            continue
        if fret < 0:
            if s_idx not in stray_set:
                continue
            sounding_midi = open_midi + capo_fret
        else:
            sounding_midi = open_midi + capo_fret + fret
        freq = 440.0 * (2.0 ** ((sounding_midi - 69) / 12.0))
        mode = "clean" if string_modes is None else string_modes[s_idx]
        active_entries.append((s_idx, freq, mode))

    if not active_entries:
        return buf
    if direction == "U":
        active_entries.reverse()

    nyquist = sample_rate * 0.5
    attack_len = max(1, int(0.004 * sample_rate))
    fade_len = int(round(fade_out * sample_rate)) if fade_out > 0.0 else 0
    per_string_gain = (0.85 * resolved_gain) / max(1, len(active_entries))
    for order_idx, (s_idx, freq, mode) in enumerate(active_entries):
        if mode not in ("clean", "buzz", "dead"):
            raise ValueError(f"Unsupported string mode: {mode}")
        decay_rate = {"clean": 3.0, "buzz": 4.0, "dead": 22.0}[mode]
        p_len = int(round(min(pluck_dur, max(0.05, dur - onset_s)) * sample_rate))
        pluck = array("f", [0.0]) * p_len
        rng = random.Random(seed + s_idx * 31)
        for i in range(p_len):
            t = i / sample_rate
            attack = min(1.0, i / attack_len)
            fade = min(1.0, (p_len - 1 - i) / max(1, fade_len)) if fade_len > 0 else 1.0
            env = attack * fade * math.exp(-decay_rate * t)
            val = 0.0
            for h_idx, w in enumerate(weights, start=1):
                hf = freq * h_idx
                if hf >= nyquist:
                    break
                val += w * math.sin(2.0 * math.pi * hf * t)
            if mode == "buzz":
                # Per-string rattle freqs prevent pi-phase cancellation across 8 ms spread.
                rattle_a = 2730.0 + s_idx * 173.0
                rattle_b = 4190.0 + s_idx * 191.0
                rattle = (
                    0.55 * math.sin(2.0 * math.pi * rattle_a * t + 0.3 * rng.random())
                    + 0.45 * math.sin(2.0 * math.pi * rattle_b * t + 0.3 * rng.random())
                    + 0.25 * (2.0 * rng.random() - 1.0)
                )
                val += rattle
            pluck[i] = val * env
        peak = max((abs(s) for s in pluck), default=0.0)
        if peak > 0.0:
            norm = per_string_gain / peak
            for i in range(p_len):
                pluck[i] *= norm
        offset = int(round((onset_s + order_idx * spread) * sample_rate))
        _mix_into(buf, pluck, offset, gain=1.0)
    return buf


def generate_mute_burst(
    duration_s: float,
    *,
    onset_s: float = 0.0,
    kind: str = "chuck",
    tau_ms: float | None = None,
    peak_dbfs: float = -8.0,
    midi_tuning: Sequence[int] = (40, 45, 50, 55, 59, 64),
    frets: Sequence[int] = (0, 2, 2, 0, 0, 0),
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 0,
) -> array:
    """Synthesize a sharp-attack percussive chuck or damped palm-mute burst strictly in RAM."""
    if kind not in ("chuck", "palm_mute"):
        raise ValueError(f"Unsupported mute burst kind: {kind}")
    dur = _require_positive_finite(duration_s, "duration_s")
    t_onset = _require_finite_number(onset_s, "onset_s")
    if t_onset < 0.0:
        raise ValueError(f"onset_s must be >= 0, got {t_onset}")
    resolved_tau_s = (
        _require_positive_finite(tau_ms, "tau_ms") * 0.001
        if tau_ms is not None
        else (0.030 if kind == "chuck" else 0.110)
    )
    target_peak = 10.0 ** (_require_finite_number(peak_dbfs, "peak_dbfs") / 20.0)
    n_samples = int(round(dur * sample_rate))
    buf = array("f", [0.0]) * n_samples
    start_idx = int(round(t_onset * sample_rate))
    if start_idx >= n_samples:
        return buf

    rng = random.Random(seed)
    attack_len = max(1, int(0.002 * sample_rate))
    raw = [0.0] * (n_samples - start_idx)
    if kind == "chuck":
        for i in range(len(raw)):
            t = i / sample_rate
            attack = min(1.0, i / attack_len)
            env = attack * math.exp(-t / resolved_tau_s)
            if i > attack_len and env < 1e-6:
                break
            noise = rng.uniform(-1.0, 1.0)
            click = math.sin(2.0 * math.pi * 1800.0 * t) * 0.05
            raw[i] = env * (0.95 * noise + click)
    else:
        freqs = [
            440.0 * (2.0 ** ((m + f - 69) / 12.0))
            for m, f in zip(midi_tuning, frets, strict=True)
            if f >= 0
        ]
        for i in range(len(raw)):
            t = i / sample_rate
            attack = min(1.0, i / attack_len)
            env = attack * math.exp(-t / resolved_tau_s)
            if i > attack_len and env < 1e-6:
                break
            val = sum(
                math.sin(2.0 * math.pi * f * t) + 0.3 * math.sin(4.0 * math.pi * f * t)
                for f in freqs
            ) / max(1, len(freqs))
            raw[i] = env * val

    peak = max((abs(v) for v in raw), default=0.0)
    if peak > 0.0:
        scale = min(0.95, target_peak) / peak
        for i, v in enumerate(raw):
            buf[start_idx + i] = v * scale
    return buf
