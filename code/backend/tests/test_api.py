"""API and WebSocket tests using FakeRobotController."""

from __future__ import annotations

import time
from typing import cast

from fastapi.testclient import TestClient

from reachy_assistant import __version__
from reachy_assistant.api.app import create_app
from reachy_assistant.config import Limits, RobotConfig, Settings, Speed, load_settings
from reachy_assistant.robot.fake import FakeRobotController


def _make_fast_settings() -> Settings:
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


def test_load_settings_reads_repo_config() -> None:
    settings = load_settings()
    assert settings.robot.host == "10.42.0.1"
    assert settings.robot.control_hz == 50
    assert settings.robot.limits.body_yaw_deg == (-90.0, 90.0)
    assert "llm" in settings.endpoints
    assert settings.endpoints["llm"].api_style == "openai"


def test_robot_lifecycle_and_controls() -> None:
    settings = _make_fast_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.05, sleep_seconds=0.05)
    app = create_app(controller, settings)

    with TestClient(app) as client:
        # Health
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json() == {
            "status": "ok",
            "robot": {"connected": True},
            "version": __version__,
        }

        # Look ignored before wake
        r = client.post("/api/robot/look", json={"body_yaw_deg": 30.0})
        assert r.status_code == 200
        data = r.json()
        assert data["awake"] is False
        assert data["message"] == "ignored: robot is asleep"
        assert data["target"]["body_yaw_deg"] == 0.0

        # Wake
        r = client.post("/api/robot/wake")
        assert r.status_code == 200
        data = r.json()
        assert data["awake"] is True
        assert data["motors"] == "enabled"
        assert data["busy"] is False

        # Look sets target and present moves toward target over time
        r = client.post(
            "/api/robot/look",
            json={"body_yaw_deg": 45.0, "head_yaw_deg": 8.0, "head_pitch_deg": -5.0},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["target"]["body_yaw_deg"] == 45.0
        assert data["target"]["head_yaw_deg"] == 8.0
        assert data["target"]["head_pitch_deg"] == -5.0

        time.sleep(0.15)
        r = client.get("/api/robot/state")
        assert r.status_code == 200
        moved = r.json()
        assert moved["present"]["body_yaw_deg"] > 1.0

        # Nudge
        r = client.post("/api/robot/nudge", json={"d_body_yaw_deg": 10.0, "d_head_pitch_deg": 2.0})
        assert r.status_code == 200
        nudged = r.json()
        assert nudged["target"]["body_yaw_deg"] == 55.0
        assert nudged["target"]["head_pitch_deg"] == -3.0

        # Stop brakes smoothly to a halt (no velocity step), motors stay enabled
        r = client.post("/api/robot/stop")
        assert r.status_code == 200
        stopped = r.json()
        assert stopped["motors"] == "enabled"
        deadline = time.time() + 3.0
        while time.time() < deadline:
            s = client.get("/api/robot/state").json()
            if s["present"]["body_yaw_deg"] == s["target"]["body_yaw_deg"]:
                break
            time.sleep(0.02)
        settled_yaw = s["present"]["body_yaw_deg"]
        assert settled_yaw == s["target"]["body_yaw_deg"]
        time.sleep(0.08)
        after_stop = client.get("/api/robot/state").json()
        assert after_stop["present"]["body_yaw_deg"] == settled_yaw

        # Snapshot JPEG
        snap = client.get("/api/video/snapshot.jpg")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert snap.content.startswith(b"\xff\xd8")

        # WebSocket /ws/state
        with client.websocket_connect("/ws/state") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "robot_state"
            assert msg["state"]["connected"] is True
            assert msg["state"]["awake"] is True

        # MJPEG stream returns right content type and at least one JPEG frame
        with client.stream("GET", "/api/video/mjpeg") as stream:
            assert stream.status_code == 200
            assert "multipart/x-mixed-replace; boundary=frame" in stream.headers["content-type"]
            buf = b""
            for chunk in stream.iter_bytes():
                buf += chunk
                if b"\xff\xd8" in buf and b"\xff\xd9" in buf:
                    break
            assert b"--frame\r\n" in buf
            assert b"Content-Type: image/jpeg" in buf
            assert b"\xff\xd8" in buf

        # Sleep
        r = client.post("/api/robot/sleep")
        assert r.status_code == 200
        asleep = r.json()
        assert asleep["awake"] is False
        assert asleep["motors"] == "disabled"


def test_snapshot_returns_503_when_no_frame() -> None:
    settings = _make_fast_settings()

    class _NoFrameController(FakeRobotController):
        def latest_frame(self) -> None:
            return None

    no_frame = _NoFrameController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    app = create_app(cast(FakeRobotController, no_frame), settings)
    with TestClient(app) as client:
        r = client.get("/api/video/snapshot.jpg")
        assert r.status_code == 503
        assert r.json() == {"detail": "no frame"}
