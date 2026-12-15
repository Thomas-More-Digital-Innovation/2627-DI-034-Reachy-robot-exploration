"""Shared robot types used by the API and all RobotController implementations."""

from __future__ import annotations

from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field


class Pose(BaseModel):
    """Robot aim. head_yaw_deg is RELATIVE to the body; positive = robot's left."""

    body_yaw_deg: float = 0.0
    head_yaw_deg: float = 0.0
    head_roll_deg: float = 0.0  # side-to-side tilt
    head_pitch_deg: float = 0.0  # positive = look down (SDK convention)


class Doa(BaseModel):
    angle_deg: float  # 0 = left, 90 = front, 180 = right (daemon convention)
    speech: bool


class RobotState(BaseModel):
    connected: bool = False
    motors: Literal["enabled", "disabled", "unknown"] = "unknown"
    awake: bool = False  # True after wake() completed, False after sleep()
    busy: bool = False  # a wake/sleep sequence is running
    conflict: str | None = None  # e.g. another app holds the robot ("reachy_mini_conversation_app")
    present: Pose = Field(default_factory=Pose)
    target: Pose = Field(default_factory=Pose)
    doa: Doa | None = None
    message: str | None = None  # last notable event, human readable
    ts: float = 0.0  # unix time of this state


class LookRequest(BaseModel):
    """Absolute target; None = keep current target for that axis."""

    body_yaw_deg: float | None = None
    head_yaw_deg: float | None = None
    head_pitch_deg: float | None = None
    head_roll_deg: float | None = None


class NudgeRequest(BaseModel):
    """Relative change added to the current target."""

    d_body_yaw_deg: float = 0.0
    d_head_yaw_deg: float = 0.0
    d_head_pitch_deg: float = 0.0


class RobotController(Protocol):
    """Single owner of robot motion. All motion is ramped/rate-limited inside the controller.

    Implementations clamp targets to configured limits. look/nudge are ignored (with a message
    in state) while not awake or busy. Methods must not block longer than ~50 ms except
    wake()/sleep(), which may block until the sequence finishes.
    """

    def start(self) -> None: ...
    def shutdown(self) -> None: ...  # MUST end in sleep pose before motors off
    def state(self) -> RobotState: ...
    def latest_frame(self) -> np.ndarray | None: ...  # BGR uint8 HxWx3, or None
    def wake(self) -> None: ...
    def sleep(self) -> None: ...
    def look(self, req: LookRequest) -> None: ...
    def nudge(self, req: NudgeRequest) -> None: ...
    def stop(self) -> None: ...  # freeze target at present pose, motors stay on

    # ---- audio (Phase 2). Mic input is always float32 MONO at AUDIO_IN_RATE. ----
    def audio_start(self) -> None: ...  # start mic capture and speaker playback (idempotent)
    def audio_read(self) -> np.ndarray | None: ...  # next mic chunk, float32 mono 16 kHz, or None
    # enqueue float32 mono at any rate for the speaker; returns fast
    def audio_play(self, pcm: np.ndarray, sample_rate: int) -> None: ...
    def audio_stop_playback(self) -> None: ...  # barge-in: drop everything queued/playing now
    def audio_playing(self) -> bool: ...  # True while queued audio is still being played (estimate)
    def get_volume(self) -> int | None: ...  # speaker volume 0-100, None if unknown
    def set_volume(self, volume: int) -> int | None: ...  # returns the volume actually set


AUDIO_IN_RATE = 16000
