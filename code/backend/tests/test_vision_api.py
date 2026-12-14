"""HTTP, WebSocket, and MJPEG tests for the vision API using fakes and FakeRobotController."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from reachy_assistant.api.app import create_app
from reachy_assistant.api.events import EventHub
from reachy_assistant.config import Limits, RobotConfig, Settings, Speed
from reachy_assistant.robot.fake import FakeRobotController
from reachy_assistant.vision.fakes import FakeEnroller, FakeFaceEngine, FakeGallery, make_embedding
from reachy_assistant.vision.types import FaceDet, Target, VisionStatus
from reachy_assistant.vision.worker import VisionWorker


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


def _wait_until(predicate: Any, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def test_vision_mode_status_and_runtime_on_target() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()
    engine = FakeFaceEngine(detections=[FaceDet(x=200.0, y=80.0, w=120.0, h=140.0, score=0.95)])
    gallery = FakeGallery()
    worker = VisionWorker(
        controller,
        engine,
        gallery,
        hub,
        on_target=None,
        fps=30.0,
        enroller_factory=FakeEnroller,
    )
    app = create_app(controller, settings, hub=hub, vision=worker)
    assert app.state.vision is worker

    # Assign on_target at runtime before/during execution.
    received: list[tuple[Target | None, VisionStatus]] = []
    app.state.vision.on_target = lambda tgt, st: received.append((tgt, st))

    with TestClient(app) as client:
        st0 = client.get("/api/vision/status")
        assert st0.status_code == 200
        assert st0.json()["mode"] == "off"
        assert st0.json()["state"] == "idle"

        r_mode = client.post("/api/vision/mode", json={"mode": "any_face"})
        assert r_mode.status_code == 200
        assert r_mode.json()["mode"] == "any_face"

        _wait_until(lambda: client.get("/api/vision/status").json()["state"] == "locked")
        st = client.get("/api/vision/status").json()
        assert st["mode"] == "any_face"
        assert st["state"] == "locked"
        assert st["target"] is not None
        assert st["target"]["u"] == 260.0
        assert st["target"]["v"] == 80.0 + 0.4 * 140.0
        assert len(st["faces"]) == 1
        assert st["faces"][0]["is_target"] is True

        _wait_until(lambda: any(tgt is not None for tgt, _ in received))

        # Back to off.
        r_off = client.post("/api/vision/mode", json={"mode": "off"})
        assert r_off.status_code == 200
        assert r_off.json()["state"] == "idle"


def test_vision_enroll_202_409_completion_and_teachers_crud() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()
    teacher_emb = make_embedding(42)
    engine = FakeFaceEngine(
        detections=[FaceDet(x=220.0, y=90.0, w=120.0, h=150.0, score=0.96)],
        default_embedding=teacher_emb,
    )
    gallery = FakeGallery()

    # Slow down FakeEnroller slightly (target_samples=6) so 409 check reliably hits while active.
    def _enroller_factory(eng: Any) -> FakeEnroller:
        return FakeEnroller(eng, target_samples=6, min_samples=3)

    worker = VisionWorker(
        controller,
        engine,
        gallery,
        hub,
        fps=20.0,
        enroller_factory=_enroller_factory,
    )
    app = create_app(controller, settings, hub=hub, vision=worker)

    with TestClient(app) as client:
        # Validation checks on enroll name.
        assert client.post("/api/vision/enroll", json={"name": ""}).status_code == 422
        assert client.post("/api/vision/enroll", json={"name": "   "}).status_code == 422
        assert client.post("/api/vision/enroll", json={"name": "bad_name!"}).status_code == 422
        assert client.post("/api/vision/enroll", json={"name": "Alice\t"}).status_code == 422
        assert client.post("/api/vision/enroll", json={"name": "a" * 41}).status_code == 422

        # Teachers initially empty.
        assert client.get("/api/vision/teachers").json() == []
        assert client.delete("/api/vision/teachers/Nobody").status_code == 404

        with client.websocket_connect("/ws/state") as ws:
            first = ws.receive_json()
            assert first["type"] == "robot_state"

            # Start enrollment -> 202.
            r1 = client.post("/api/vision/enroll", json={"name": "Marie-Claire 1", "seconds": 5.0})
            assert r1.status_code == 202
            assert r1.json() == {"enrolling": "Marie-Claire 1"}

            # Duplicate enrollment while active -> 409.
            r2 = client.post("/api/vision/enroll", json={"name": "Other"})
            assert r2.status_code == 409

            # Wait for vision_enrolled event on WebSocket.
            enrolled_evt: dict[str, Any] | None = None
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "vision_enrolled":
                    enrolled_evt = msg
                    break
            assert enrolled_evt is not None
            assert enrolled_evt["name"] == "Marie-Claire 1"
            assert enrolled_evt["samples"] == 6

        # Teacher is now in the gallery.
        teachers = client.get("/api/vision/teachers").json()
        assert len(teachers) == 1
        assert teachers[0]["name"] == "Marie-Claire 1"
        assert teachers[0]["samples"] == 6

        # Switching to teacher mode locks onto the newly enrolled teacher!
        client.post("/api/vision/mode", json={"mode": "teacher"})
        _wait_until(
            lambda: client.get("/api/vision/status").json()["target_name"] == "Marie-Claire 1",
            timeout_s=3.0,
        )
        st = client.get("/api/vision/status").json()
        assert st["state"] == "locked"
        assert st["target_name"] == "Marie-Claire 1"
        assert st["similarity"] is not None and st["similarity"] > 0.9

        # Delete teacher -> 200, then 404 on second delete.
        d1 = client.delete("/api/vision/teachers/Marie-Claire 1")
        assert d1.status_code == 200
        assert client.get("/api/vision/teachers").json() == []
        assert client.delete("/api/vision/teachers/Marie-Claire 1").status_code == 404


def test_vision_enroll_error_and_cancel() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()
    # No faces -> enrollment fails with too few samples.
    engine = FakeFaceEngine(detections=[])
    gallery = FakeGallery()
    worker = VisionWorker(
        controller,
        engine,
        gallery,
        hub,
        fps=30.0,
        enroller_factory=FakeEnroller,
    )
    app = create_app(controller, settings, hub=hub, vision=worker)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/state") as ws:
            ws.receive_json()
            r = client.post("/api/vision/enroll", json={"name": "Ghost", "seconds": 0.25})
            assert r.status_code == 202

            err_evt: dict[str, Any] | None = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "vision_error":
                    err_evt = msg
                    break
            assert err_evt is not None
            assert "samples" in err_evt["message"].lower()

        # Test cancel endpoint.
        r2 = client.post("/api/vision/enroll", json={"name": "CancelMe", "seconds": 10.0})
        assert r2.status_code == 202
        c = client.post("/api/vision/enroll/cancel")
        assert c.status_code == 200
        assert c.json() == {"cancelled": True}
        assert client.get("/api/vision/status").json()["enrolling"] is None


def test_vision_enroll_low_consistency_error() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()

    # Alternate orthogonal embeddings so pairwise consistency is 0.0 < 0.5.
    counter = {"i": 0}

    def _orthogonal_emb(_frame: np.ndarray, _face: FaceDet) -> np.ndarray:
        vec = np.zeros(128, dtype=np.float32)
        vec[counter["i"] % 128] = 1.0
        counter["i"] += 1
        return vec

    engine = FakeFaceEngine(
        detections=[FaceDet(x=200.0, y=80.0, w=120.0, h=140.0, score=0.95)],
        embeddings=_orthogonal_emb,
    )
    worker = VisionWorker(controller, engine, FakeGallery(), hub, fps=30.0, enroller_factory=FakeEnroller)
    app = create_app(controller, settings, hub=hub, vision=worker)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/state") as ws:
            ws.receive_json()
            assert (
                client.post("/api/vision/enroll", json={"name": "Inconsistent", "seconds": 5.0}).status_code
                == 202
            )

            err_evt: dict[str, Any] | None = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg.get("type") == "vision_error":
                    err_evt = msg
                    break
            assert err_evt is not None
            assert "consistency" in err_evt["message"].lower()


def test_mjpeg_serves_frames_with_vision_and_preserves_source_frame() -> None:
    settings = _make_settings()
    fixed_frame = np.full((360, 640, 3), 42, dtype=np.uint8)
    original_copy = fixed_frame.copy()

    class _StaticFrameController(FakeRobotController):
        def latest_frame(self) -> np.ndarray | None:
            return fixed_frame

    controller = _StaticFrameController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    hub = EventHub()
    engine = FakeFaceEngine(detections=[FaceDet(x=100.0, y=60.0, w=120.0, h=140.0, score=0.95)])
    gallery = FakeGallery()
    worker = VisionWorker(
        controller,
        engine,
        gallery,
        hub,
        fps=20.0,
        enroller_factory=FakeEnroller,
    )
    app = create_app(controller, settings, hub=hub, vision=worker)

    def read_frame(client: TestClient) -> np.ndarray:
        with client.stream("GET", "/api/video/mjpeg") as stream:
            assert stream.status_code == 200
            assert "multipart/x-mixed-replace; boundary=frame" in stream.headers["content-type"]
            buf = b""
            for chunk in stream.iter_bytes():
                buf += chunk
                if b"\xff\xd8" in buf and b"\xff\xd9" in buf:
                    break
            start = buf.index(b"\xff\xd8")
            end = buf.index(b"\xff\xd9", start) + 2
            decoded = cv2.imdecode(np.frombuffer(buf[start:end], dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None
            return decoded

    with TestClient(app) as client:
        assert np.array_equal(read_frame(client), original_copy)
        client.post("/api/vision/mode", json={"mode": "any_face"})
        _wait_until(lambda: client.get("/api/vision/status").json()["state"] == "locked")

        decoded = read_frame(client)
        assert decoded.shape == fixed_frame.shape
        blue, green, red = decoded[60, 160]
        assert int(green) > max(int(blue), int(red)) + 40
        assert np.array_equal(fixed_frame, original_copy)


def test_app_without_vision_omits_vision_routes() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    app = create_app(controller, settings)
    assert app.state.vision is None

    with TestClient(app) as client:
        assert client.get("/api/vision/status").status_code == 404
        assert client.get("/api/vision/teachers").status_code == 404


def test_worker_survives_detect_exception() -> None:
    settings = _make_settings()
    controller = FakeRobotController(settings.robot, wake_seconds=0.02, sleep_seconds=0.02)
    calls = {"n": 0}

    def _flaky_detect(_frame: np.ndarray) -> list[FaceDet]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient detector failure")
        return [FaceDet(x=100.0, y=100.0, w=100.0, h=100.0, score=0.9)]

    engine = FakeFaceEngine(detections=_flaky_detect)
    worker = VisionWorker(
        controller, engine, FakeGallery(), hub=None, fps=40.0, enroller_factory=FakeEnroller
    )
    controller.start()
    worker.set_mode("any_face")
    worker.start()
    try:
        _wait_until(lambda: worker.status().state == "locked", timeout_s=2.0)
        assert calls["n"] >= 2
    finally:
        worker.stop()
        controller.shutdown()
