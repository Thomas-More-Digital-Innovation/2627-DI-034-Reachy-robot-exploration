"""Hands-free listening in VoicePipeline: mic -> (denoiser) -> VAD -> turn model -> STT, with fakes."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np
import pytest

from reachy_assistant.api.events import EventHub
from reachy_assistant.config import ListenConfig, VoiceConfig
from reachy_assistant.robot.fake import FakeRobotController
from reachy_assistant.robot.types import AUDIO_IN_RATE
from reachy_assistant.voice.base import Transcript
from reachy_assistant.voice.fakes import FakeLLM, FakeTTS
from reachy_assistant.voice.listener import ListenParams, TurnDetector
from reachy_assistant.voice.pipeline import VoicePipeline, denoise_recording
from tests.test_pipeline import _collect_until, _make_robot_config


class AmplitudeVAD:
    frame_samples = 512

    def probability(self, frame: np.ndarray) -> float:
        return 1.0 if float(np.mean(np.abs(frame))) > 0.05 else 0.0

    def reset(self) -> None:
        pass


class AlwaysDone:
    def completion_probability(self, pcm: np.ndarray) -> float:
        return 0.9


class RecordingSTT:
    def __init__(self, text: str = "Wat is React?") -> None:
        self.text = text
        self.inputs: list[np.ndarray] = []

    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> Transcript:
        self.inputs.append(np.asarray(pcm))
        return Transcript(text=self.text, language="nl", audio_s=len(pcm) / sample_rate)


class DelayDenoiser:
    """Halves the signal and delays it by `delay_samples` (like a real streaming denoiser)."""

    def __init__(self, delay: int = 100) -> None:
        self.delay_samples = delay
        self._buf = np.zeros(delay, dtype=np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        stream = np.concatenate([self._buf, chunk.astype(np.float32) * 0.5])
        self._buf = stream[len(chunk) :]
        return stream[: len(chunk)]

    def reset(self) -> None:
        self._buf = np.zeros(self.delay_samples, dtype=np.float32)


def _speech(seconds: float) -> np.ndarray:
    t = np.arange(int(AUDIO_IN_RATE * seconds)) / AUDIO_IN_RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(AUDIO_IN_RATE * seconds), dtype=np.float32)


def _make(
    *, barge_in: bool = False, tts_s: float = 0.05, with_detector: bool = True
) -> tuple[VoicePipeline, FakeRobotController, RecordingSTT, asyncio.Queue[dict[str, Any]]]:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()
    stt = RecordingSTT()
    cfg = VoiceConfig(listen=ListenConfig(barge_in=barge_in))
    detector = (
        TurnDetector(AmplitudeVAD(), AlwaysDone(), ListenParams(min_speech_ms=100, silence_ms=200))
        if with_detector
        else None
    )
    pipeline = VoicePipeline(
        controller,
        stt,
        FakeLLM(deltas=["Dat is een bibliotheek. "], delay_s=0.01),
        FakeTTS(sample_rate=16000, duration_s=tts_s),
        cfg,
        hub,
        detector=detector,
    )
    return pipeline, controller, stt, q


async def _wait_for(predicate: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_hands_free_turn_runs_without_ptt() -> None:
    pipeline, controller, stt, q = _make()
    assert await pipeline.set_listening(True) is True
    assert pipeline.listening
    await asyncio.sleep(0.1)  # first loop pass resets the detector and drains the mic
    controller.inject_mic(_speech(0.6))
    controller.inject_mic(_silence(0.4))

    events = await _collect_until(q, lambda ev, _all: ev.get("type") == "turn_metrics", timeout=5.0)
    types = [e["type"] for e in events]
    assert {"type": "voice_listen", "enabled": True} in events
    assert {"type": "vad", "speech": True} in events
    assert {"type": "vad", "speech": False} in events
    assert types.index("vad") < types.index("transcript")
    states = [e["state"] for e in events if e["type"] == "voice_state"]
    assert states[:2] == ["listening", "thinking"]
    user = [e for e in events if e["type"] == "transcript" and e["role"] == "user"]
    assert user[0]["text"] == "Wat is React?"
    assert len(stt.inputs) == 1
    assert 0.6 <= len(stt.inputs[0]) / AUDIO_IN_RATE <= 1.2

    await pipeline.close()
    assert not pipeline.listening


@pytest.mark.asyncio
async def test_robot_does_not_hear_itself_without_barge_in() -> None:
    pipeline, controller, stt, _q = _make(tts_s=1.0)
    await pipeline.set_listening(True)
    await asyncio.sleep(0.1)
    controller.inject_mic(_speech(0.6))
    controller.inject_mic(_silence(0.4))
    await _wait_for(lambda: pipeline.state == "speaking")
    controller.inject_mic(_speech(0.6))  # e.g. the robot's own voice
    controller.inject_mic(_silence(0.4))
    await asyncio.sleep(0.3)
    assert len(stt.inputs) == 1
    assert controller.stop_playback_calls == 0
    await pipeline.close()


@pytest.mark.asyncio
async def test_barge_in_interrupts_the_robot() -> None:
    pipeline, controller, stt, _q = _make(barge_in=True, tts_s=2.0)
    await pipeline.set_listening(True)
    await asyncio.sleep(0.1)
    controller.inject_mic(_speech(0.6))
    controller.inject_mic(_silence(0.4))
    await _wait_for(lambda: pipeline.state == "speaking")
    controller.inject_mic(_speech(0.6))
    controller.inject_mic(_silence(0.4))
    await _wait_for(lambda: len(stt.inputs) == 2)
    assert controller.stop_playback_calls >= 1
    await pipeline.close()


@pytest.mark.asyncio
async def test_listening_unavailable_without_detector() -> None:
    pipeline, _controller, _stt, q = _make(with_detector=False)
    assert pipeline.hands_free_available is False
    assert await pipeline.set_listening(True) is False
    events = await _collect_until(q, lambda ev, _all: ev.get("type") == "voice_listen")
    assert any(e["type"] == "voice_error" for e in events)
    assert events[-1] == {"type": "voice_listen", "enabled": False}


@pytest.mark.asyncio
async def test_set_listening_off_returns_to_idle() -> None:
    pipeline, controller, _stt, _q = _make()
    await pipeline.set_listening(True)
    await asyncio.sleep(0.1)
    controller.inject_mic(_speech(0.3))  # turn started, not finished
    await _wait_for(lambda: pipeline.state == "listening")
    assert await pipeline.set_listening(False) is False
    assert pipeline.state == "idle"


def test_denoise_recording_compensates_delay() -> None:
    pcm = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    out = denoise_recording(DelayDenoiser(delay=123), pcm)
    assert out.shape == pcm.shape
    np.testing.assert_allclose(out, pcm * 0.5, atol=1e-6)


@pytest.mark.asyncio
async def test_push_to_talk_audio_is_denoised_before_stt() -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()
    stt = RecordingSTT()
    pipeline = VoicePipeline(
        controller,
        stt,
        FakeLLM(deltas=["Ok. "], delay_s=0.01),
        FakeTTS(sample_rate=16000, duration_s=0.02),
        VoiceConfig(),
        hub,
        ptt_denoiser=DelayDenoiser(delay=50),
    )
    await pipeline.ptt_start()
    speech = _speech(0.6)
    controller.inject_mic(speech)
    await asyncio.sleep(0.05)
    await pipeline.ptt_stop()
    await _collect_until(q, lambda ev, _all: ev.get("type") == "turn_metrics")
    heard = stt.inputs[0]
    np.testing.assert_allclose(heard[: len(speech)], speech * 0.5, atol=1e-6)


class LangSTT(RecordingSTT):
    def __init__(self, text: str, language: str) -> None:
        super().__init__(text)
        self.language = language

    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> Transcript:
        tr = super().transcribe(pcm, sample_rate)
        return tr.model_copy(update={"language": self.language})


class CapturingLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__(deltas=["Sure. "], delay_s=0.0)
        self.messages: list[Any] = []

    def stream(self, messages: Any) -> Any:
        self.messages = list(messages)
        return super().stream(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("lang", ["en", "nl"])
async def test_reply_follows_the_spoken_language(lang: str) -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()
    nl_tts = FakeTTS(sample_rate=22050, duration_s=0.02)
    en_tts = FakeTTS(sample_rate=24000, duration_s=0.02)
    llm = CapturingLLM()
    pipeline = VoicePipeline(
        controller,
        LangSTT("What is React?", lang),
        llm,
        nl_tts,
        VoiceConfig(),
        hub,
        reply_tts={"en": en_tts},
    )
    await pipeline.ptt_start()
    controller.inject_mic(_speech(0.6))
    await asyncio.sleep(0.05)
    await pipeline.ptt_stop()
    await _collect_until(q, lambda ev, _all: ev.get("type") == "turn_metrics")

    system = llm.messages[0].content
    assert ("Answer in natural spoken English" in system) is (lang == "en")
    rates = {sr for _pcm, sr in controller.played_audio}
    assert rates == ({24000} if lang == "en" else {22050})
