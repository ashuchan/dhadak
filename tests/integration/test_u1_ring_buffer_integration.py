"""Integration tests verifying U1 48 kHz dual ring buffers and loopback estimation."""

from __future__ import annotations

import random
from array import array
from pathlib import Path

import pytest

from dhadak import (
    NATIVE_SAMPLE_RATE_HZ,
    AudioCaptureSession,
    LoopbackSource,
    estimate_loopback_offset_ms,
)
from tests.fixtures.audio_synth import generate_strum_bar
from tests.fixtures.privacy_sentinel import assert_no_raw_media_written

G_MAJOR_FREQS = (196.0, 246.94, 293.66, 392.0, 493.88, 587.33)
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
@pytest.mark.parametrize("delay_ms", [18.5, 64.0, 142.0])
def test_u1_loopback_delay_recovery_on_synthetic_guitar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delay_ms: float
) -> None:
    monkeypatch.chdir(tmp_path)
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        ref_bar = generate_strum_bar(
            G_MAJOR_FREQS,
            beat_times_s=(0.05, 0.35),
            direction_seq=("D", "U"),
            duration_s=0.8,
            sample_rate=NATIVE_SAMPLE_RATE_HZ,
            seed=42,
        )
        delay_samples = int(round(delay_ms * (NATIVE_SAMPLE_RATE_HZ / 1000.0)))
        rng = random.Random(101 + delay_samples)
        mic_bar = array("f", [0.0]) * len(ref_bar)
        for i in range(delay_samples, len(ref_bar)):
            mic_bar[i] = max(
                -1.0, min(1.0, 0.8 * ref_bar[i - delay_samples] + rng.gauss(0.0, 0.01))
            )

        with AudioCaptureSession(
            ring_capacity=65_536, loopback_source=LoopbackSource.CHIRP_SAFE_DB
        ) as session:
            session.push_ref(ref_bar, 0)
            session.push_mic(mic_bar, 0)
            popped_ref, ref_ts = session.pop_ref(len(ref_bar))
            popped_mic, mic_ts = session.pop_mic(len(mic_bar))
            assert ref_ts == 0 and mic_ts == 0
            assert popped_ref == ref_bar
            assert popped_mic == mic_bar
            estimated_ms = estimate_loopback_offset_ms(
                popped_ref,
                popped_mic,
                sample_rate=NATIVE_SAMPLE_RATE_HZ,
                max_delay_ms=300.0,
            )
            assert abs(estimated_ms - delay_ms) <= 5.0
        assert session.is_wiped is True


@pytest.mark.integration
def test_u1_ten_minute_48khz_soak_zero_dropped_and_no_disk_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    block_size = 4_800  # 100 ms per block at 48 kHz
    num_blocks = 6_000  # 10 simulated minutes = 28,800,000 samples
    total_samples = block_size * num_blocks
    assert total_samples == 28_800_000

    # Reuse one deterministic synthetic guitar block to keep soak memory flat and fast.
    block = generate_strum_bar(
        G_MAJOR_FREQS,
        beat_times_s=(0.01,),
        direction_seq=("D",),
        duration_s=block_size / NATIVE_SAMPLE_RATE_HZ,
        sample_rate=NATIVE_SAMPLE_RATE_HZ,
        seed=7,
    )
    assert len(block) == block_size

    monkeypatch.chdir(tmp_path)
    with assert_no_raw_media_written(tmp_path), assert_no_raw_media_written(REPO_ROOT):
        with AudioCaptureSession(
            ring_capacity=16_384, loopback_source=LoopbackSource.CHIRP_SAFE_DB
        ) as session:
            seen_mic = 0
            seen_ref = 0
            for block_idx in range(num_blocks):
                ts = block_idx * block_size
                session.push_mic(block, ts)
                session.push_ref(block, ts)
                popped_mic, mic_ts = session.pop_mic(block_size)
                popped_ref, ref_ts = session.pop_ref(block_size)
                assert mic_ts == ts and len(popped_mic) == block_size
                assert ref_ts == ts and len(popped_ref) == block_size
                assert popped_mic[0] == block[0] and popped_mic[-1] == block[-1]
                assert popped_ref[0] == block[0] and popped_ref[-1] == block[-1]
                if block_idx % 1_000 == 0 or block_idx == num_blocks - 1:
                    assert popped_mic == block
                    assert popped_ref == block
                seen_mic += len(popped_mic)
                seen_ref += len(popped_ref)

            assert seen_mic == total_samples
            assert seen_ref == total_samples
            assert session.dropped_mic == 0
            assert session.dropped_ref == 0
            assert session.mic_size == 0
            assert session.ref_size == 0
        assert session.is_wiped is True
