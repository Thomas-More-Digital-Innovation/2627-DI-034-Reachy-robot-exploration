"""Simulated RobotController backed by PoseLimiter and synthetic video frames."""

from __future__ import annotations

import threading
import time
from typing import Literal

import cv2
import numpy as np

from reachy_assistant.config import RobotConfig
from reachy_assistant.robot.motion import PoseLimiter
from reachy_assistant.robot.types import LookRequest, NudgeRequest, RobotState


class FakeRobotController:
    """In-process simulated robot controller implementing RobotController."""

    FRAME_WIDTH = 640
    FRAME_HEIGHT = 360

    def __init__(
        self,
        config: RobotConfig,
        wake_seconds: float = 1.0,
        sleep_seconds: float = 1.0,
    ) -> None:
        self._config = config
        self._wake_seconds = wake_seconds
        self._sleep_seconds = sleep_seconds
        self._limiter = PoseLimiter(config)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._connected = True
        self._motors: Literal["enabled", "disabled", "unknown"] = "disabled"
        self._awake = False
        self._busy = False
        self._message: str | None = None

        # Precompute a static BGR gradient background (640x360x3 uint8).
        x_grad = np.linspace(30, 180, self.FRAME_WIDTH, dtype=np.uint8)
        y_grad = np.linspace(40, 160, self.FRAME_HEIGHT, dtype=np.uint8)
        bg = np.zeros((self.FRAME_HEIGHT, self.FRAME_WIDTH, 3), dtype=np.uint8)
        bg[:, :, 0] = x_grad[np.newaxis, :]
        bg[:, :, 1] = y_grad[:, np.newaxis]
        bg[:, :, 2] = 60
        self._base_frame = bg

    def start(self) -> None:
        with self._lock:
            self._connected = True
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._control_loop,
                name="fake-robot-control",
                daemon=True,
            )
            self._thread.start()

    def shutdown(self) -> None:
        with self._lock:
            is_awake = self._awake
        if is_awake:
            self.sleep()

        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        with self._lock:
            self._thread = None
            self._connected = False
            self._motors = "disabled"
            self._awake = False
            self._busy = False

    def _control_loop(self) -> None:
        period = 1.0 / max(1, self._config.control_hz)
        last_time = time.monotonic()
        while not self._stop_event.wait(timeout=period):
            now = time.monotonic()
            dt = min(now - last_time, 0.1)
            last_time = now
            with self._lock:
                if self._motors == "enabled":
                    self._limiter.step(dt)

    def state(self) -> RobotState:
        with self._lock:
            return RobotState(
                connected=self._connected,
                motors=self._motors,
                awake=self._awake,
                busy=self._busy,
                conflict=None,
                present=self._limiter.present(),
                target=self._limiter.target(),
                doa=None,
                message=self._message,
                ts=time.time(),
            )

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            if not self._connected:
                return None
            body_yaw = self._limiter.body_yaw.value

        img = self._base_frame.copy()
        lo, hi = self._config.limits.body_yaw_deg
        span = hi - lo
        frac = (body_yaw - lo) / span if span > 0 else 0.5
        frac = max(0.0, min(1.0, frac))
        bar_x = int(round(20 + frac * (self.FRAME_WIDTH - 40)))

        cv2.rectangle(
            img,
            (bar_x - 6, 0),
            (bar_x + 6, self.FRAME_HEIGHT),
            (255, 255, 255),
            thickness=-1,
        )
        cv2.putText(
            img,
            "FAKE",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return img

    def wake(self) -> None:
        with self._lock:
            if self._busy:
                self._message = "ignored: robot is busy"
                return
            self._busy = True
            self._motors = "enabled"
            self._message = "waking up"

        time.sleep(self._wake_seconds)

        with self._lock:
            self._limiter.set_target(LookRequest(body_yaw_deg=0.0, head_yaw_deg=0.0, head_pitch_deg=0.0))
            self._awake = True
            self._motors = "enabled"
            self._busy = False
            self._message = "awake"

    def sleep(self) -> None:
        with self._lock:
            if self._busy:
                self._message = "ignored: robot is busy"
                return
            self._busy = True
            self._awake = False
            self._message = "going to sleep"
            self._limiter.set_target(LookRequest(body_yaw_deg=0.0, head_yaw_deg=0.0, head_pitch_deg=0.0))

        time.sleep(self._sleep_seconds)

        with self._lock:
            self._awake = False
            self._motors = "disabled"
            self._busy = False
            self._message = "asleep"
            for axis in (
                self._limiter.body_yaw,
                self._limiter.head_yaw,
                self._limiter.head_pitch,
            ):
                axis.velocity = 0.0

    def look(self, req: LookRequest) -> None:
        with self._lock:
            if self._busy:
                self._message = "ignored: robot is busy"
                return
            if not self._awake:
                self._message = "ignored: robot is asleep"
                return
            self._limiter.set_target(req)
            self._message = None

    def nudge(self, req: NudgeRequest) -> None:
        with self._lock:
            if self._busy:
                self._message = "ignored: robot is busy"
                return
            if not self._awake:
                self._message = "ignored: robot is asleep"
                return
            self._limiter.nudge(req)
            self._message = None

    def stop(self) -> None:
        with self._lock:
            self._limiter.freeze()
            self._message = "stopped"

    # ---- audio stubs (Phase 2): silent mic, playback is discarded ----
    def audio_start(self) -> None:
        return None

    def audio_read(self) -> np.ndarray | None:
        return None

    def audio_play(self, pcm: np.ndarray, sample_rate: int) -> None:
        return None

    def audio_stop_playback(self) -> None:
        return None

    def audio_playing(self) -> bool:
        return False
