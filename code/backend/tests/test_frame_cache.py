"""Camera consumers share immutable snapshots instead of competing for the SDK sink."""

import threading
from types import SimpleNamespace

import numpy as np

from reachy_assistant.robot.reachy import ReachyRobotController


def test_gui_and_tracker_get_same_frame_without_reading_camera(monkeypatch) -> None:
    robot = ReachyRobotController.__new__(ReachyRobotController)
    robot._lock = threading.RLock()
    robot._frame = np.zeros((10, 10, 3), dtype=np.uint8)
    robot._frame_received_ts = 100.0
    monkeypatch.setattr("reachy_assistant.robot.reachy.time.time", lambda: 100.1)
    # No SDK client at all: reads must use the cache and preserve its reception time.
    for _ in range(10):
        frame, ts = robot.latest_frame_sample()
        assert robot.latest_frame() is frame is robot._frame
        assert ts == 100.0
    monkeypatch.setattr("reachy_assistant.robot.reachy.time.time", lambda: 100.6)
    assert robot.latest_frame_sample() == (None, 100.0)


def test_single_reader_publishes_received_frame(monkeypatch) -> None:
    robot = ReachyRobotController.__new__(ReachyRobotController)
    robot._lock = threading.RLock()
    robot._stop_evt = threading.Event()
    robot._media_ok = True
    robot.cfg = SimpleNamespace(video_width=640)
    frame = np.ones((10, 10, 3), dtype=np.uint8)

    def read():
        robot._stop_evt.set()
        return frame

    robot._mini = SimpleNamespace(media=SimpleNamespace(get_frame=read))
    monkeypatch.setattr("reachy_assistant.robot.reachy.time.time", lambda: 100.0)
    robot._video_loop()
    assert robot.latest_frame() is frame
    assert robot.latest_frame_sample()[1] == 100.0


def test_single_reader_downscales_once_preserving_aspect_and_timestamp(monkeypatch) -> None:
    robot = ReachyRobotController.__new__(ReachyRobotController)
    robot._lock = threading.RLock()
    robot._stop_evt = threading.Event()
    robot._media_ok = True
    robot.cfg = SimpleNamespace(video_width=640)

    def read():
        robot._stop_evt.set()
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    robot._mini = SimpleNamespace(media=SimpleNamespace(get_frame=read))
    monkeypatch.setattr("reachy_assistant.robot.reachy.time.time", lambda: 100.0)
    robot._video_loop()
    frame, ts = robot.latest_frame_sample()
    assert frame is not None and frame.shape == (360, 640, 3)
    assert ts == 100.0
    assert robot.latest_frame() is frame
