"""Unit and slow integration tests for streaming DeepFilterNet3 denoising."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import pytest

from reachy_assistant.voice import denoise as denoise_mod
from reachy_assistant.voice.denoise import (
    DEFAULT_DIR,
    DEFAULT_LIB_NAME,
    DEFAULT_MODEL_NAME,
    INPUT_SAMPLE_RATE,
    DeepFilterDenoiser,
    NullDenoiser,
    load_denoiser,
)

# ---------------------------------------------------------------------------
# Unit tests (no native library required)
# ---------------------------------------------------------------------------


def _passthrough_frame(frame: np.ndarray) -> np.ndarray:
    return frame.copy()


@pytest.mark.parametrize("chunk_size", [37, 160, 1000])
def test_resampler_continuity_across_chunk_sizes(chunk_size: int) -> None:
    """Streaming in arbitrary chunk sizes matches single-shot processing within 1e-5."""
    n = 4800  # 300 ms at 16 kHz
    t = np.arange(n, dtype=np.float32) / float(INPUT_SAMPLE_RATE)
    signal = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 1230.0 * t)).astype(
        np.float32
    )

    oneshot = DeepFilterDenoiser(_frame_fn=_passthrough_frame)
    streamed = DeepFilterDenoiser(_frame_fn=_passthrough_frame)
    try:
        ref = oneshot.process(signal)
        parts = [streamed.process(signal[i : i + chunk_size]) for i in range(0, n, chunk_size)]
        got = np.concatenate(parts)
    finally:
        oneshot.close()
        streamed.close()

    assert ref.shape == signal.shape
    assert got.shape == signal.shape
    assert ref.dtype == np.float32
    assert got.dtype == np.float32
    max_diff = float(np.max(np.abs(got - ref)))
    assert max_diff < 1e-5, f"chunk_size={chunk_size} diverged from one-shot by {max_diff:.3e}"


def test_resampler_mixed_random_chunk_sizes_and_same_length() -> None:
    """Output length always matches input length, even for tiny or irregular chunk sizes."""
    rng = np.random.default_rng(7)
    signal = rng.uniform(-0.5, 0.5, size=3217).astype(np.float32)
    chunk_sizes = [0, 1, 2, 3, 17, 37, 159, 160, 161, 512, 1000, 1165]
    assert sum(chunk_sizes) == signal.size

    oneshot = DeepFilterDenoiser(_frame_fn=_passthrough_frame)
    streamed = DeepFilterDenoiser(_frame_fn=_passthrough_frame)
    try:
        ref = oneshot.process(signal)
        parts: list[np.ndarray] = []
        offset = 0
        for size in chunk_sizes:
            chunk = signal[offset : offset + size]
            offset += size
            out = streamed.process(chunk)
            assert out.shape == (size,)
            assert out.dtype == np.float32
            parts.append(out)
        got = np.concatenate(parts)
    finally:
        oneshot.close()
        streamed.close()

    assert float(np.max(np.abs(got - ref))) < 1e-5


def test_passthrough_delay_matches_delay_samples() -> None:
    """A 300 Hz sine passed through the passthrough denoiser emerges delayed by delay_samples."""
    n = 3200
    t = np.arange(n, dtype=np.float32) / float(INPUT_SAMPLE_RATE)
    signal = np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32)

    with DeepFilterDenoiser(_frame_fn=_passthrough_frame) as denoiser:
        out = denoiser.process(signal)
        delay = denoiser.delay_samples

    assert delay > 0
    # After filter settle, output[delay:] should match input[:-delay] closely.
    settle = delay + 100
    err = float(np.max(np.abs(out[settle:] - signal[settle - delay : n - delay])))
    assert err < 1e-3, f"expected passthrough sine match at delay={delay}, max err={err:.4e}"


def test_reset_restores_initial_state() -> None:
    """Calling reset() clears resampler and framing buffers cleanly."""
    t = np.arange(1600, dtype=np.float32) / float(INPUT_SAMPLE_RATE)
    signal = (0.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    with DeepFilterDenoiser(_frame_fn=_passthrough_frame) as denoiser:
        first = denoiser.process(signal)
        # Leave partial samples in the internal frame buffer before resetting.
        _ = denoiser.process(signal[:53])
        denoiser.reset()
        second = denoiser.process(signal)

    np.testing.assert_allclose(second, first, atol=1e-6)


def test_close_is_idempotent_and_rejects_further_processing() -> None:
    denoiser = DeepFilterDenoiser(_frame_fn=_passthrough_frame)
    denoiser.close()
    denoiser.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        denoiser.process(np.zeros(160, dtype=np.float32))
    with pytest.raises(RuntimeError, match="closed"):
        denoiser.reset()


def test_missing_library_or_model_raises_helpful_error(tmp_path: Path) -> None:
    missing_lib = tmp_path / "libdf.so"
    missing_model = tmp_path / "DeepFilterNet3_onnx.tar.gz"

    with pytest.raises(FileNotFoundError, match=r"code/scripts/build-deepfilter\.sh"):
        DeepFilterDenoiser(lib_path=missing_lib, model_path=missing_model)

    # Create a dummy lib file so the missing-model branch is exercised too.
    missing_lib.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=r"code/scripts/build-deepfilter\.sh"):
        DeepFilterDenoiser(lib_path=missing_lib, model_path=missing_model)


def test_null_denoiser_api() -> None:
    denoiser = NullDenoiser()
    assert denoiser.delay_samples == 0

    src = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    out = denoiser.process(src)
    assert out.dtype == np.float32
    assert out.shape == src.shape
    np.testing.assert_allclose(out, src.astype(np.float32))

    # Returns a copy, not an alias.
    src_f32 = np.array([0.25, -0.5, 0.75], dtype=np.float32)
    out_f32 = denoiser.process(src_f32)
    out_f32[0] = 0.0
    assert src_f32[0] == pytest.approx(0.25)

    denoiser.reset()
    denoiser.close()


def test_load_denoiser_disabled_and_missing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    disabled = load_denoiser(enabled=False, atten_lim_db=100.0)
    assert isinstance(disabled, NullDenoiser)

    monkeypatch.setattr(denoise_mod, "DEFAULT_DIR", tmp_path)
    with caplog.at_level(logging.WARNING, logger=denoise_mod.__name__):
        fallback = load_denoiser(enabled=True, atten_lim_db=100.0)

    assert isinstance(fallback, NullDenoiser)
    assert any("NullDenoiser" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# Slow integration test (requires built libdf.so + DeepFilterNet3_onnx.tar.gz)
# ---------------------------------------------------------------------------


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


@pytest.mark.slow
def test_deepfilter_native_noise_suppression_and_rtf() -> None:
    """Suppress white noise around a 300 Hz tone-burst using the real native libdf.so."""
    lib_path = DEFAULT_DIR / DEFAULT_LIB_NAME
    model_path = DEFAULT_DIR / DEFAULT_MODEL_NAME
    if not lib_path.is_file() or not model_path.is_file():
        pytest.skip(f"DeepFilterNet artifacts missing under {DEFAULT_DIR}; run build-deepfilter.sh")

    sr = INPUT_SAMPLE_RATE
    duration_s = 3.0
    n_total = int(sr * duration_s)
    rng = np.random.default_rng(12345)

    # White noise background across the full 3 s signal.
    noise = (0.05 * rng.standard_normal(n_total)).astype(np.float32)

    # 300 Hz tone-burst "voice" from 1.0 s to 1.8 s with 20 ms raised-cosine ramps.
    burst_start = int(1.0 * sr)
    burst_end = int(1.8 * sr)
    burst_len = burst_end - burst_start
    t_burst = np.arange(burst_len, dtype=np.float64) / float(sr)
    tone = 0.25 * np.sin(2.0 * math.pi * 300.0 * t_burst)
    ramp = int(0.02 * sr)
    env = np.ones(burst_len, dtype=np.float64)
    env[:ramp] = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, ramp)))
    env[-ramp:] = env[:ramp][::-1]

    noisy = noise.copy()
    noisy[burst_start:burst_end] += (tone * env).astype(np.float32)

    chunk_size = 320  # 20 ms chunks at 16 kHz (typical streaming microphone chunk)
    chunks = [noisy[i : i + chunk_size] for i in range(0, n_total, chunk_size)]

    with DeepFilterDenoiser(atten_lim_db=100.0, lib_path=lib_path, model_path=model_path) as denoiser:
        delay = denoiser.delay_samples
        assert delay > 0
        out_chunks: list[np.ndarray] = []
        t0 = time.perf_counter()
        for chunk in chunks:
            out_chunk = denoiser.process(chunk)
            assert out_chunk.shape == chunk.shape
            assert out_chunk.dtype == np.float32
            out_chunks.append(out_chunk)
        elapsed_s = time.perf_counter() - t0

        # Verify reset() works cleanly on the real native state as well.
        denoiser.reset()
        post_reset = denoiser.process(chunks[0])
        assert post_reset.shape == chunks[0].shape

    cleaned = np.concatenate(out_chunks)
    assert cleaned.shape == noisy.shape

    # Measure tone-burst preservation (shifted by delay) and noise-only attenuation.
    tone_win_start = int(1.2 * sr)
    tone_win_end = int(1.6 * sr)
    tone_rms_out = _rms(cleaned[tone_win_start + delay : tone_win_end + delay])

    noise_win_start = int(2.2 * sr)
    noise_win_end = int(2.9 * sr)
    rms_in = _rms(noisy[noise_win_start:noise_win_end])
    rms_out = _rms(cleaned[noise_win_start:noise_win_end])
    noise_drop_db = 20.0 * math.log10(rms_in / max(rms_out, 1e-12))

    rtf = elapsed_s / duration_s
    per_chunk_ms = (elapsed_s / len(chunks)) * 1000.0
    print(
        f"\n[DeepFilterNet3] duration={duration_s:.2f}s chunks={len(chunks)}x{chunk_size} "
        f"elapsed={elapsed_s * 1000:.1f}ms RTF={rtf:.4f} "
        f"per_chunk={per_chunk_ms:.3f}ms "
        f"tone_rms_out={tone_rms_out:.4f} "
        f"noise_rms_in={rms_in:.5f} noise_rms_out={rms_out:.5f} drop={noise_drop_db:.1f} dB"
    )

    assert tone_rms_out > 0.10, f"300 Hz tone-burst was over-attenuated: rms={tone_rms_out:.4f}"
    assert noise_drop_db > 10.0, f"Expected > 10 dB noise RMS reduction, got {noise_drop_db:.2f} dB"
