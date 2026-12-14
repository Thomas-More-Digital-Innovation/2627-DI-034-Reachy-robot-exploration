"""Unit tests for VoicePipeline, EventHub, and fake voice/audio components."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest

from reachy_assistant.api.events import EventHub
from reachy_assistant.config import (
    Limits,
    LLMGenConfig,
    PersonaConfig,
    RobotConfig,
    Speed,
    VoiceConfig,
)
from reachy_assistant.robot.fake import FakeRobotController
from reachy_assistant.robot.types import AUDIO_IN_RATE
from reachy_assistant.voice.base import ChatMessage, Transcript
from reachy_assistant.voice.fakes import FakeLLM, FakeSTT, FakeTTS, SimpleChunker
from reachy_assistant.voice.pipeline import VoicePipeline


def _make_robot_config() -> RobotConfig:
    return RobotConfig(
        host="127.0.0.1",
        stop_conflicting_apps=False,
        limits=Limits(
            body_yaw_deg=(-90.0, 90.0),
            head_yaw_deg=(-12.0, 12.0),
            head_pitch_deg=(-15.0, 15.0),
        ),
        speed=Speed(
            body_deg_s=180.0,
            body_deg_s2=720.0,
            head_deg_s=120.0,
            head_deg_s2=480.0,
        ),
        control_hz=50,
    )


async def _collect_until(
    q: asyncio.Queue[dict[str, Any]],
    predicate: Any,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = max(0.01, deadline - time.monotonic())
        ev = await asyncio.wait_for(q.get(), timeout=remaining)
        events.append(ev)
        if predicate(ev, events):
            return events
    raise AssertionError(f"Timed out waiting for event; collected={events}")


@pytest.mark.asyncio
async def test_full_turn_events_order_metrics_and_history() -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()

    stt = FakeSTT(text="Wat is React?", delay_s=0.02)
    llm = FakeLLM(
        deltas=[
            "React is een ",
            "JavaScript-bibliotheek. ",
            "Je bouwt er ",
            "componenten mee.",
        ],
        delay_s=0.04,
    )
    tts = FakeTTS(sample_rate=22050, duration_s=0.08)
    voice_cfg = VoiceConfig(
        llm=LLMGenConfig(history_turns=2),
        persona=PersonaConfig(name="Reachy", system_prompt="Je bent Reachy."),
    )
    pipeline = VoicePipeline(controller, stt, llm, tts, voice_cfg, hub)

    await pipeline.ptt_start()
    controller.inject_mic(np.zeros(int(AUDIO_IN_RATE * 0.6), dtype=np.float32))
    await asyncio.sleep(0.04)
    turn_id = await pipeline.ptt_stop()
    assert turn_id is not None
    assert len(turn_id) == 8

    events = await _collect_until(
        q,
        lambda ev, _all: ev.get("type") == "voice_state" and ev.get("state") == "idle",
    )

    state_seq = [e["state"] for e in events if e["type"] == "voice_state"]
    assert state_seq == ["listening", "thinking", "speaking", "idle"]

    user_transcripts = [e for e in events if e["type"] == "transcript" and e["role"] == "user"]
    assert len(user_transcripts) == 1
    assert user_transcripts[0] == {
        "type": "transcript",
        "turn_id": turn_id,
        "role": "user",
        "text": "Wat is React?",
        "final": True,
    }

    assistant_partials = [
        e for e in events if e["type"] == "transcript" and e["role"] == "assistant" and not e["final"]
    ]
    assistant_finals = [
        e for e in events if e["type"] == "transcript" and e["role"] == "assistant" and e["final"]
    ]
    assert len(assistant_partials) >= 1
    assert len(assistant_finals) == 1
    assert assistant_finals[0]["text"] == "React is een JavaScript-bibliotheek. Je bouwt er componenten mee."
    assert assistant_finals[0]["turn_id"] == turn_id

    # Verify ordering: user transcript before assistant partials before assistant final before metrics.
    idx_user = events.index(user_transcripts[0])
    idx_first_partial = events.index(assistant_partials[0])
    idx_final = events.index(assistant_finals[0])
    metrics_events = [e for e in events if e["type"] == "turn_metrics"]
    assert len(metrics_events) == 1
    idx_metrics = events.index(metrics_events[0])
    assert idx_user < idx_first_partial < idx_final < idx_metrics

    metrics = metrics_events[0]
    assert metrics["turn_id"] == turn_id
    assert metrics["stt_ms"] > 0
    assert metrics["llm_first_token_ms"] >= metrics["stt_ms"]
    assert metrics["first_audio_ms"] >= metrics["llm_first_token_ms"]
    assert metrics["total_ms"] >= metrics["first_audio_ms"]
    assert metrics["llm_endpoint"] == "fake"

    # Two sentences were synthesized and played.
    assert len(controller.played_audio) == 2
    assert pipeline.state == "idle"
    assert pipeline.history() == [
        {"role": "user", "content": "Wat is React?"},
        {
            "role": "assistant",
            "content": "React is een JavaScript-bibliotheek. Je bouwt er componenten mee.",
        },
    ]

    # System prompt + user message passed to LLM.
    assert llm.last_messages[0] == ChatMessage(role="system", content="Je bent Reachy.")
    assert llm.last_messages[-1] == ChatMessage(role="user", content="Wat is React?")

    pipeline.reset_history()
    assert pipeline.history() == []
    hub.unsubscribe(q)


@pytest.mark.asyncio
async def test_too_short_recording_publishes_voice_error() -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()

    pipeline = VoicePipeline(controller, FakeSTT(), FakeLLM(), FakeTTS(), VoiceConfig(), hub)

    await pipeline.ptt_start()
    controller.inject_mic(np.zeros(int(AUDIO_IN_RATE * 0.1), dtype=np.float32))
    await asyncio.sleep(0.03)
    turn_id = await pipeline.ptt_stop()

    assert turn_id is None
    assert pipeline.state == "idle"

    events = await _collect_until(
        q,
        lambda ev, _all: ev.get("type") == "voice_state" and ev.get("state") == "idle",
    )
    errors = [e for e in events if e["type"] == "voice_error"]
    assert errors == [{"type": "voice_error", "message": "te kort"}]
    hub.unsubscribe(q)


@pytest.mark.asyncio
async def test_barge_in_during_speaking_cancels_turn_and_closes_llm() -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()

    class _SlowLLM:
        last_endpoint = "slow-fake"

        def __init__(self) -> None:
            self.closed = False
            self.yielded = 0

        async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
            del messages
            self.closed = False
            try:
                for idx in range(20):
                    self.yielded += 1
                    yield f"Zin nummer {idx}. "
                    await asyncio.sleep(0.15)
            finally:
                self.closed = True

    slow_llm = _SlowLLM()
    stt = FakeSTT(text="Vertel veel", delay_s=0.01)
    tts = FakeTTS(sample_rate=22050, duration_s=0.3)
    pipeline = VoicePipeline(controller, stt, slow_llm, tts, VoiceConfig(), hub)

    await pipeline.ptt_start()
    controller.inject_mic(np.zeros(int(AUDIO_IN_RATE * 0.5), dtype=np.float32))
    await asyncio.sleep(0.03)
    turn_id = await pipeline.ptt_stop()
    assert turn_id is not None

    # Wait until first sentence starts speaking.
    await _collect_until(
        q,
        lambda ev, _all: ev.get("type") == "voice_state" and ev.get("state") == "speaking",
    )
    assert controller.audio_playing() is True

    # Barge-in via ptt_start() while speaking.
    await pipeline.ptt_start()
    played_at_barge_in = len(controller.played_audio)
    assert pipeline.state == "listening"
    assert controller.stop_playback_calls >= 1
    assert controller.audio_playing() is False
    assert slow_llm.closed is True

    # Wait to ensure no further audio_play calls happen from the cancelled turn.
    await asyncio.sleep(0.25)
    assert len(controller.played_audio) == played_at_barge_in

    await pipeline.cancel()
    assert pipeline.state == "idle"
    hub.unsubscribe(q)


@pytest.mark.asyncio
async def test_stt_exception_publishes_voice_error_and_returns_idle() -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()

    class _FailingSTT:
        def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> Transcript:
            del pcm, sample_rate
            raise RuntimeError("whisper boom")

    pipeline = VoicePipeline(controller, _FailingSTT(), FakeLLM(), FakeTTS(), VoiceConfig(), hub)

    await pipeline.ptt_start()
    controller.inject_mic(np.zeros(int(AUDIO_IN_RATE * 0.5), dtype=np.float32))
    await asyncio.sleep(0.03)
    turn_id = await pipeline.ptt_stop()
    assert turn_id is not None

    events = await _collect_until(
        q,
        lambda ev, _all: ev.get("type") == "voice_state" and ev.get("state") == "idle",
    )
    errors = [e for e in events if e["type"] == "voice_error"]
    assert errors == [{"type": "voice_error", "message": "whisper boom"}]
    assert pipeline.state == "idle"
    hub.unsubscribe(q)


@pytest.mark.asyncio
async def test_say_plays_audio_via_sentence_path() -> None:
    controller = FakeRobotController(_make_robot_config())
    hub = EventHub()
    hub.bind()
    q = hub.subscribe()

    tts = FakeTTS(sample_rate=22050, duration_s=0.05)
    pipeline = VoicePipeline(controller, FakeSTT(), FakeLLM(), tts, VoiceConfig(), hub)

    await pipeline.say("Hallo klas! Welkom bij het vak.")

    assert len(controller.played_audio) == 2
    assert pipeline.state == "idle"
    assert pipeline.history() == []

    events = []
    while not q.empty():
        events.append(q.get_nowait())
    states = [e["state"] for e in events if e["type"] == "voice_state"]
    assert states == ["speaking", "idle"]
    hub.unsubscribe(q)


@pytest.mark.asyncio
async def test_event_hub_threadsafe_publish_and_overflow_drops_oldest() -> None:
    hub = EventHub(maxsize=3)
    hub.bind()
    q = hub.subscribe()

    def _worker() -> None:
        for i in range(5):
            hub.publish({"n": i})

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join()

    # Give call_soon_threadsafe callbacks a tick to run.
    await asyncio.sleep(0.02)
    items = []
    while not q.empty():
        items.append(q.get_nowait()["n"])
    assert items == [2, 3, 4]
    hub.unsubscribe(q)


def test_simple_chunker_splits_on_punctuation_and_flushes() -> None:
    chunker = SimpleChunker()
    assert chunker.feed("Eerste zin.") == []
    assert chunker.feed(" Tweede zin! Derde? ") == ["Eerste zin.", "Tweede zin!", "Derde?"]
    assert chunker.feed("Laatste stuk") == []
    assert chunker.flush() == "Laatste stuk"
    assert chunker.flush() is None
