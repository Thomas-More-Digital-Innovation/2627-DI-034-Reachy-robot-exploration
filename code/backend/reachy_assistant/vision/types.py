"""Shared vision types (Phase 4: teacher face recognition and following)."""

from __future__ import annotations

from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

FollowMode = Literal["off", "teacher", "any_face"]
TrackState = Literal["idle", "searching", "locked", "lost"]


class FaceDet(BaseModel):
    """One detected face in a frame (pixel coordinates of that frame)."""

    x: float
    y: float
    w: float
    h: float
    score: float
    # YuNet's 5 landmarks (right eye, left eye, nose, right mouth corner, left mouth corner)
    landmarks: list[float] = Field(default_factory=list)  # 10 values x1,y1,...,x5,y5

    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


class FaceView(BaseModel):
    """A tracked face as shown in the GUI."""

    track_id: int
    box: tuple[float, float, float, float]  # x, y, w, h in frame pixels
    label: str | None = None  # teacher name if recognized
    similarity: float | None = None
    is_target: bool = False


class Target(BaseModel):
    """Where the robot should look, in the frame that was analysed."""

    u: float  # pixel x of the aim point (face center)
    v: float  # pixel y
    frame_ts: float  # time.time() when the frame was grabbed
    track_id: int
    name: str | None = None
    image_roll_deg: float | None = None  # eye-line tilt relative to the camera


class VisionStatus(BaseModel):
    mode: FollowMode = "off"
    state: TrackState = "idle"
    target: Target | None = None
    target_name: str | None = None
    similarity: float | None = None
    faces: list[FaceView] = Field(default_factory=list)
    frame_size: tuple[int, int] | None = None  # (w, h)
    fps: float = 0.0
    frame_age_ms: float = 0.0  # local reception -> completed detection; excludes camera/network delay
    processing_ms: float = 0.0
    enrolling: str | None = None  # name being enrolled right now
    message: str | None = None
    ts: float = 0.0


class TeacherInfo(BaseModel):
    name: str
    samples: int
    updated: str


class FaceEngine(Protocol):
    """Face detection + recognition embeddings (OpenCV YuNet + SFace)."""

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDet]: ...
    def embed(self, frame_bgr: np.ndarray, face: FaceDet) -> np.ndarray: ...  # L2-normalized float32
    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float: ...  # cosine, higher = more alike
