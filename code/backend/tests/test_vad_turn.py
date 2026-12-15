"""Unit and slow real-model tests for Silero VAD v6 and Smart Turn v3.2."""

from __future__ import annotations

import io
import math
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import respx
from scipy.signal import resample_poly

from reachy_assistant.voice import turn as turn_module
from reachy_assistant.voice.models import ensure_file
from reachy_assistant.voice.turn import SmartTurn
from reachy_assistant.voice.vad import SileroVAD

SPEACHES_TTS_URL = "http://127.0.0.1:8000/v1/audio/speech"
TARGET_SR = 16000


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


class _FakeSileroSession:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.calls: list[dict[str, Any]] = []

    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        idx = len(self.calls)
        self.calls.append(
            {
                "output_names": output_names,
                "input": input_feed["input"].copy(),
                "state": input_feed["state"].copy(),
                "sr": input_feed["sr"].copy(),
            }
        )
        prob = self._probs[idx] if idx < len(self._probs) else 0.5
        next_state = np.full((2, 1, 128), float(idx + 1), dtype=np.float32)
        return [np.array([[prob]], dtype=np.float32), next_state]


class _FakeSmartTurnSession:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.calls: list[dict[str, Any]] = []

    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        idx = len(self.calls)
        self.calls.append(
            {
                "output_names": output_names,
                "input_features": input_feed["input_features"].copy(),
            }
        )
        prob = self._probs[idx] if idx < len(self._probs) else 0.5
        return [np.array([[prob]], dtype=np.float32)]


def _decode_wav_to_16k_float32(wav_bytes: bytes) -> np.ndarray:
    """Decode PCM WAV bytes into mono 16 kHz float32 audio in [-1, 1]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)

    if sr != TARGET_SR:
        gcd = math.gcd(TARGET_SR, sr)
        pcm = resample_poly(pcm, TARGET_SR // gcd, sr // gcd).astype(np.float32, copy=False)
    return pcm


def _fetch_speaches_pcm(text: str) -> np.ndarray:
    """Synthesize Dutch speech via the local Speaches TTS server, or skip if unreachable."""
    payload = {
        "model": "speaches-ai/piper-nl_BE-nathalie-medium",
        "voice": "nathalie",
        "input": text,
        "response_format": "wav",
    }
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(SPEACHES_TTS_URL, json=payload)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        pytest.skip(f"Local Speaches TTS server unreachable at {SPEACHES_TTS_URL}: {exc}")
    return _decode_wav_to_16k_float32(resp.content)


# ---------------------------------------------------------------------------
# Unit tests: ensure_file
# ---------------------------------------------------------------------------


def test_ensure_file_noop_when_exists(tmp_path: Path) -> None:
    dest = tmp_path / "existing.onnx"
    dest.write_bytes(b"already-here")
    url = "https://models.example.test/existing.onnx"

    with respx.mock(assert_all_called=False) as router:
        route = router.get(url).mock(return_value=httpx.Response(200, content=b"new-bytes"))
        result = ensure_file(url, dest)

    assert result == dest
    assert dest.read_bytes() == b"already-here"
    assert not route.called


def test_ensure_file_atomic_download_follows_redirects(tmp_path: Path) -> None:
    dest = tmp_path / "nested" / "model.onnx"
    url = "https://models.example.test/download/model.onnx"
    redirect_url = "https://cdn.example.test/blob/model.onnx"
    payload = b"onnx-binary-payload-0123456789" * 64

    with respx.mock(assert_all_called=True) as router:
        router.get(url).mock(return_value=httpx.Response(302, headers={"Location": redirect_url}))
        router.get(redirect_url).mock(return_value=httpx.Response(200, content=payload))
        result = ensure_file(url, dest)

    assert result == dest
    assert dest.read_bytes() == payload
    assert list(dest.parent.iterdir()) == [dest]


def test_ensure_file_cleans_up_temp_file_on_error(tmp_path: Path) -> None:
    dest = tmp_path / "broken.onnx"
    url = "https://models.example.test/broken.onnx"

    with respx.mock(assert_all_called=True) as router:
        router.get(url).mock(return_value=httpx.Response(500, text="server error"))
        with pytest.raises(httpx.HTTPStatusError):
            ensure_file(url, dest)

    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Unit tests: SileroVAD
# ---------------------------------------------------------------------------


def test_silero_vad_carries_state_and_context_and_resets() -> None:
    fake = _FakeSileroSession(probs=[0.11, 0.87, 0.22])
    vad = SileroVAD(session=fake)

    frame1 = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
    frame2 = np.linspace(0.2, -0.2, 512, dtype=np.float32)
    frame3 = np.full(512, 0.05, dtype=np.float32)

    p1 = vad.probability(frame1)
    p2 = vad.probability(frame2)
    vad.reset()
    p3 = vad.probability(frame3)

    assert p1 == pytest.approx(0.11)
    assert p2 == pytest.approx(0.87)
    assert p3 == pytest.approx(0.22)
    assert len(fake.calls) == 3

    # Call 1: zero context, zero state, scalar int64 sr=16000.
    c1 = fake.calls[0]
    assert c1["input"].shape == (1, 576)
    assert c1["input"].dtype == np.float32
    np.testing.assert_array_equal(c1["input"][0, :64], np.zeros(64, dtype=np.float32))
    np.testing.assert_array_equal(c1["input"][0, 64:], frame1)
    assert c1["state"].shape == (2, 1, 128)
    assert c1["state"].dtype == np.float32
    np.testing.assert_array_equal(c1["state"], np.zeros((2, 1, 128), dtype=np.float32))
    assert c1["sr"].shape == ()
    assert c1["sr"].dtype == np.int64
    assert int(c1["sr"]) == 16000

    # Call 2: context is last 64 samples of call 1's 576-sample input; state is stateN from call 1.
    c2 = fake.calls[1]
    np.testing.assert_array_equal(c2["input"][0, :64], frame1[-64:])
    np.testing.assert_array_equal(c2["input"][0, 64:], frame2)
    np.testing.assert_array_equal(c2["state"], np.full((2, 1, 128), 1.0, dtype=np.float32))

    # Call 3 (after reset): context and state are back to zeros.
    c3 = fake.calls[2]
    np.testing.assert_array_equal(c3["input"][0, :64], np.zeros(64, dtype=np.float32))
    np.testing.assert_array_equal(c3["input"][0, 64:], frame3)
    np.testing.assert_array_equal(c3["state"], np.zeros((2, 1, 128), dtype=np.float32))


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.zeros(0, dtype=np.float32),
        np.zeros(511, dtype=np.float32),
        np.zeros(513, dtype=np.float32),
        np.zeros((1, 512), dtype=np.float32),
    ],
)
def test_silero_vad_wrong_frame_shape_raises(bad_frame: np.ndarray) -> None:
    fake = _FakeSileroSession(probs=[0.5])
    vad = SileroVAD(session=fake)

    with pytest.raises(ValueError):
        vad.probability(bad_frame)

    assert fake.calls == []


# ---------------------------------------------------------------------------
# Unit tests: SmartTurn
# ---------------------------------------------------------------------------


def test_smart_turn_empty_audio_returns_zero() -> None:
    fake = _FakeSmartTurnSession(probs=[0.99])
    turn = SmartTurn(session=fake)

    assert turn.completion_probability(np.zeros(0, dtype=np.float32)) == 0.0
    assert fake.calls == []


def test_smart_turn_left_pads_short_audio_and_skips_sigmoid(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[np.ndarray, bool]] = []
    stub_mel = np.full((80, 800), 0.25, dtype=np.float32)

    def fake_features(audio: np.ndarray, *, do_normalize: bool = True) -> np.ndarray:
        captured.append((audio.copy(), do_normalize))
        return stub_mel

    monkeypatch.setattr(turn_module, "compute_whisper_log_mel_features", fake_features)

    # Raw output 0.73 (if wrongly sigmoided would become ~0.6748).
    fake_session = _FakeSmartTurnSession(probs=[0.73])
    turn = SmartTurn(session=fake_session)

    short_pcm = np.linspace(0.1, 0.9, 1000, dtype=np.float32)
    prob = turn.completion_probability(short_pcm)

    assert prob == pytest.approx(0.73)
    assert len(captured) == 1
    fed_audio, do_normalize = captured[0]
    assert do_normalize is True
    assert fed_audio.shape == (128000,)
    assert fed_audio.dtype == np.float32
    np.testing.assert_array_equal(fed_audio[:127000], np.zeros(127000, dtype=np.float32))
    np.testing.assert_array_equal(fed_audio[127000:], short_pcm)

    assert len(fake_session.calls) == 1
    feats = fake_session.calls[0]["input_features"]
    assert feats.shape == (1, 80, 800)
    assert feats.dtype == np.float32
    np.testing.assert_array_equal(feats[0], stub_mel)


def test_smart_turn_keeps_last_8s_of_long_audio_and_skips_sigmoid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[np.ndarray] = []

    def fake_features(audio: np.ndarray, *, do_normalize: bool = True) -> np.ndarray:
        assert do_normalize is True
        captured.append(audio.copy())
        return np.zeros((80, 800), dtype=np.float32)

    monkeypatch.setattr(turn_module, "compute_whisper_log_mel_features", fake_features)

    # Raw output 0.12 (if wrongly sigmoided would become ~0.5300).
    fake_session = _FakeSmartTurnSession(probs=[0.12])
    turn = SmartTurn(session=fake_session)

    leading = np.ones(32000, dtype=np.float32)
    trailing = np.linspace(-0.5, 0.5, 128000, dtype=np.float32)
    long_pcm = np.concatenate((leading, trailing))

    prob = turn.completion_probability(long_pcm)

    assert prob == pytest.approx(0.12)
    assert len(captured) == 1
    assert captured[0].shape == (128000,)
    np.testing.assert_array_equal(captured[0], trailing)


def test_smart_turn_warmup_runs_one_inference_on_silence() -> None:
    fake_session = _FakeSmartTurnSession(probs=[0.05])
    turn = SmartTurn(session=fake_session)

    turn.warmup()

    assert len(fake_session.calls) == 1
    assert fake_session.calls[0]["input_features"].shape == (1, 80, 800)


# ---------------------------------------------------------------------------
# Slow real-model tests (downloads ONNX models to code/.models/)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_silero_vad_real_silence_and_dutch_speech() -> None:
    vad = SileroVAD()

    # Silence should stay well below 0.2 across frames.
    silence_probs = [vad.probability(np.zeros(vad.frame_samples, dtype=np.float32)) for _ in range(16)]
    print(f"\n[VAD] silence max_prob={max(silence_probs):.4f}, mean_prob={np.mean(silence_probs):.4f}")
    assert max(silence_probs) < 0.2

    pcm = _fetch_speaches_pcm("Wat is het verschil tussen React en Vue?")
    vad.reset()
    n_frames = pcm.shape[0] // vad.frame_samples
    speech_probs = [
        vad.probability(pcm[i * vad.frame_samples : (i + 1) * vad.frame_samples]) for i in range(n_frames)
    ]
    print(
        f"[VAD] Dutch speech frames={n_frames}, max_prob={max(speech_probs):.4f}, "
        f"frames>0.5={sum(p > 0.5 for p in speech_probs)}"
    )
    assert max(speech_probs) > 0.5


@pytest.mark.slow
def test_smart_turn_real_complete_vs_incomplete_dutch() -> None:
    pcm_full = _fetch_speaches_pcm("Wat is het verschil tussen React en Vue?")

    # Trim trailing near-silence before slicing so "cut mid-sentence" lands inside active speech
    # (roughly after "Wat is het verschil tussen"), then append 300 ms silence to the complete clip.
    active_idx = np.flatnonzero(np.abs(pcm_full) > 0.01)
    speech_end = int(active_idx[-1]) + 1 if active_idx.size > 0 else pcm_full.shape[0]
    complete_clip = np.concatenate((pcm_full[:speech_end], np.zeros(int(0.3 * TARGET_SR), dtype=np.float32)))
    incomplete_clip = pcm_full[: int(speech_end * 0.58)]

    turn = SmartTurn()
    turn.warmup()

    t0 = time.perf_counter()
    complete_prob = turn.completion_probability(complete_clip)
    complete_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    incomplete_prob = turn.completion_probability(incomplete_clip)
    incomplete_ms = (time.perf_counter() - t1) * 1000.0

    print(
        f"\n[SMART_TURN] complete_prob={complete_prob:.4f} ({complete_ms:.1f} ms) | "
        f"incomplete_prob={incomplete_prob:.4f} ({incomplete_ms:.1f} ms)"
    )
    assert complete_prob > incomplete_prob
