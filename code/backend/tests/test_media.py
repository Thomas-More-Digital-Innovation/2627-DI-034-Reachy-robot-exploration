"""Camera startup readiness without opening a robot control connection."""

import json
from unittest.mock import MagicMock

import pytest

from reachy_assistant.config import load_settings
from reachy_assistant.robot import reachy


def test_waits_for_producer_after_signalling_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = reachy.ReachyRobotController(load_settings().robot)
    ws = MagicMock()
    ws.recv.side_effect = [
        "welcome",
        json.dumps({"type": "list", "producers": []}),
        "welcome",
        json.dumps({"type": "list", "producers": [{"meta": {"name": "reachymini"}}]}),
    ]
    connection = MagicMock()
    connection.return_value.__enter__.return_value = ws
    monkeypatch.setattr(reachy, "connect", connection)
    monkeypatch.setattr(reachy.time, "sleep", lambda _: None)

    controller._wait_for_media_producer()

    assert connection.call_count == 2
    assert ws.send.call_count == 2


def test_missing_producer_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = reachy.ReachyRobotController(load_settings().robot)
    ws = MagicMock()
    ws.recv.side_effect = ["welcome", json.dumps({"type": "list", "producers": []})]
    connection = MagicMock()
    connection.return_value.__enter__.return_value = ws
    monkeypatch.setattr(reachy, "connect", connection)
    monkeypatch.setattr(reachy.time, "monotonic", MagicMock(side_effect=[0, 0, 16]))
    monkeypatch.setattr(reachy.time, "sleep", lambda _: None)

    with pytest.raises(TimeoutError, match="video stream did not become ready"):
        controller._wait_for_media_producer()


@pytest.mark.parametrize("released", [False, True])
def test_waits_for_camera_availability(monkeypatch: pytest.MonkeyPatch, released: bool) -> None:
    controller = reachy.ReachyRobotController(load_settings().robot)
    status = MagicMock(side_effect=[{"released": released}, {"available": False}, {"available": True}])
    post = MagicMock()
    monkeypatch.setattr(controller, "_get", status)
    monkeypatch.setattr(controller, "_post", post)
    monkeypatch.setattr(reachy.time, "sleep", lambda _: None)

    controller._ensure_media_acquired()

    assert status.call_count == 3
    assert post.call_count == int(released)


def test_connection_waits_before_sdk_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = reachy.ReachyRobotController(load_settings().robot)
    events: list[str] = []
    monkeypatch.setattr(controller, "_ensure_media_acquired", lambda: events.append("acquired"))
    monkeypatch.setattr(controller, "_wait_for_media_producer", lambda: events.append("producer"))
    mini = MagicMock()

    def create_mini(**kwargs: object) -> MagicMock:
        assert kwargs["media_backend"] == "webrtc"
        events.append("sdk")
        return mini

    monkeypatch.setattr(reachy, "ReachyMini", create_mini)
    monkeypatch.setattr(controller, "_get", lambda _: {"mode": "disabled"})

    controller._connect()

    assert events == ["acquired", "producer", "sdk"]
    assert controller._media_ok
