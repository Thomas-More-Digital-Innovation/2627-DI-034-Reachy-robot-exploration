"""HTTP and WebSocket tests for the voice API using TestClient and fakes."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from reachy_assistant.api.app import create_app
from reachy_assistant.api.events import EventHub
from reachy_assistant.config import Limits, RobotConfig, Settings, Speed
from reachy_assistant.robot.fake import FakeRobotController
from reachy_assistant.robot.types import AUDIO_IN_RATE
from reachy_assistant.voice.base import ChatMessage
from reachy_assistant.voice.fakes import FakeLLM, FakeSTT, FakeTTS
from reachy_assistant.voice.pipeline import VoicePipeline


def _make_settings() -> Settings:
    robot = RobotConfig(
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
    return Settings(robot=robot, endpoints={}, use_fake_robot=True, port=8100)


def test_voice_ptt_flow_and_websocket_events() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()
    stt = FakeSTT(text="Wat is Docker?", delay_s=0.02)
    llm = FakeLLM(
        deltas=["Docker verpakt ", "apps in containers."],
        delay_s=0.02,
    )
    tts = FakeTTS(sample_rate=22050, duration_s=0.05)
    pipeline = VoicePipeline(controller, stt, llm, tts, settings.voice, hub)
    app = create_app(controller, settings, pipeline=pipeline, hub=hub)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/state") as ws:
            first = ws.receive_json()
            assert first["type"] == "robot_state"

            r_start = client.post("/api/voice/ptt/start")
            assert r_start.status_code == 200
            assert r_start.json() == {"state": "listening"}

            controller.inject_mic(np.zeros(int(AUDIO_IN_RATE * 0.6), dtype=np.float32))
            time.sleep(0.05)

            r_stop = client.post("/api/voice/ptt/stop")
            assert r_stop.status_code == 200
            body = r_stop.json()
            assert isinstance(body["turn_id"], str) and len(body["turn_id"]) == 8

            seen: list[dict[str, Any]] = [first]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                seen.append(msg)
                if msg.get("type") == "voice_state" and msg.get("state") == "idle":
                    break

            types = {m["type"] for m in seen}
            assert "robot_state" in types
            assert "transcript" in types
            assert "turn_metrics" in types

            transcripts = [m for m in seen if m["type"] == "transcript"]
            assert any(t["role"] == "user" and t["text"] == "Wat is Docker?" for t in transcripts)
            assert any(
                t["role"] == "assistant" and t["final"] is True and "Docker verpakt" in t["text"]
                for t in transcripts
            )

        r_state = client.get("/api/voice/state")
        assert r_state.status_code == 200
        state_data = r_state.json()
        assert state_data["state"] == "idle"
        assert len(state_data["history"]) == 2
        assert state_data["history"][0] == {"role": "user", "content": "Wat is Docker?"}

        r_reset = client.post("/api/voice/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["history"] == []

        r_say = client.post("/api/voice/say", json={"text": "Test speaker."})
        assert r_say.status_code == 200
        assert r_say.json() == {"state": "idle"}


def test_voice_cancel_endpoint() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()

    class _LongLLM:
        last_endpoint = "fake-long"

        def __init__(self) -> None:
            self.closed = False

        async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
            del messages
            self.closed = False
            try:
                for i in range(50):
                    yield f"Zin {i}. "
                    await asyncio.sleep(0.1)
            finally:
                self.closed = True

    long_llm = _LongLLM()
    pipeline = VoicePipeline(
        controller,
        FakeSTT(text="Lange vraag", delay_s=0.01),
        long_llm,
        FakeTTS(duration_s=0.2),
        settings.voice,
        hub,
    )
    app = create_app(controller, settings, pipeline=pipeline, hub=hub)

    with TestClient(app) as client:
        assert client.post("/api/voice/ptt/start").status_code == 200
        controller.inject_mic(np.zeros(int(AUDIO_IN_RATE * 0.5), dtype=np.float32))
        time.sleep(0.05)

        stop_resp = client.post("/api/voice/ptt/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["turn_id"] is not None

        time.sleep(0.08)
        cancel_resp = client.post("/api/voice/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json() == {"state": "idle"}
        assert long_llm.closed is True
        assert controller.audio_playing() is False


def test_app_without_pipeline_omits_voice_routes() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    app = create_app(controller, settings)

    with TestClient(app) as client:
        assert client.get("/api/voice/state").status_code == 404
        assert client.get("/api/health").status_code == 200


def test_speaker_volume_get_and_set() -> None:
    from fastapi.testclient import TestClient

    from reachy_assistant.api.app import create_app
    from reachy_assistant.config import load_settings
    from reachy_assistant.robot.fake import FakeRobotController

    settings = load_settings()
    with TestClient(create_app(FakeRobotController(settings.robot), settings)) as client:
        assert client.get("/api/robot/volume").json() == {"volume": 80}
        assert client.post("/api/robot/volume", json={"volume": 35}).json() == {"volume": 35}
        assert client.get("/api/robot/volume").json() == {"volume": 35}
        assert client.post("/api/robot/volume", json={"volume": 150}).status_code == 422


def test_voice_listen_route_toggles_hands_free() -> None:
    from reachy_assistant.voice.listener import TurnDetector

    class _VAD:
        frame_samples = 512

        def probability(self, frame: np.ndarray) -> float:
            return 0.0

        def reset(self) -> None:
            pass

    class _Turn:
        def completion_probability(self, pcm: np.ndarray) -> float:
            return 1.0

    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()
    pipeline = VoicePipeline(
        controller,
        FakeSTT(),
        FakeLLM(),
        FakeTTS(),
        settings.voice,
        hub,
        detector=TurnDetector(_VAD(), _Turn()),
    )
    app = create_app(controller, settings, pipeline=pipeline, hub=hub)

    with TestClient(app) as client:
        state = client.get("/api/voice/state").json()
        assert state["listening"] is False
        assert state["hands_free_available"] is True

        r_on = client.post("/api/voice/listen", json={"enabled": True})
        assert r_on.status_code == 200
        assert r_on.json() == {"state": "idle", "listening": True}
        assert client.get("/api/voice/state").json()["listening"] is True

        r_off = client.post("/api/voice/listen", json={"enabled": False})
        assert r_off.json() == {"state": "idle", "listening": False}

        assert client.post("/api/voice/listen", json={}).status_code == 422
