"""Enrollment sample collector for a single teacher from successive video frames."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from reachy_assistant.vision.faces import normalize_embedding
from reachy_assistant.vision.types import FaceEngine

MIN_LAPLACIAN_VAR: float = 40.0
SECOND_FACE_AREA_RATIO: float = 0.30
MAX_DUPLICATE_SIMILARITY: float = 0.93
VARIETY_WARMUP_SAMPLES: int = 5
MIN_OK_SAMPLES: int = 8
MIN_OK_CONSISTENCY: float = 0.5


class Enroller:
    """Collects sharp, varied face embeddings of one person across successive frames."""

    def __init__(
        self,
        engine: FaceEngine,
        min_face_px: int = 90,
        target_samples: int = 20,
        min_interval_s: float = 0.15,
    ) -> None:
        self._engine = engine
        self._min_face_px = min_face_px
        self._target_samples = target_samples
        self._min_interval_s = min_interval_s

        self._samples: list[np.ndarray] = []
        self._last_accept_ts: float | None = None

    def add_frame(self, frame: np.ndarray, ts: float | None = None) -> str | None:
        """Inspect one BGR frame and accept a sample if valid.

        Returns None when a sample was accepted, or a Dutch guidance hint otherwise.
        """
        if self.done:
            return "klaar"

        now = time.monotonic() if ts is None else ts

        faces = self._engine.detect(frame)
        if not faces:
            return "geen gezicht"

        ordered = sorted(faces, key=lambda d: d.w * d.h, reverse=True)
        largest = ordered[0]
        largest_area = largest.w * largest.h

        if len(ordered) > 1:
            second_area = ordered[1].w * ordered[1].h
            if largest_area <= 0.0 or second_area > SECOND_FACE_AREA_RATIO * largest_area:
                return "meerdere gezichten: alleen de leerkracht in beeld"

        if largest.w < self._min_face_px:
            return "kom dichterbij"

        if _face_sharpness(frame, largest.x, largest.y, largest.w, largest.h) < MIN_LAPLACIAN_VAR:
            return "beweeg trager"

        if self._last_accept_ts is not None and (now - self._last_accept_ts) < self._min_interval_s:
            return "even wachten"

        emb = normalize_embedding(self._engine.embed(frame, largest))

        if len(self._samples) >= VARIETY_WARMUP_SAMPLES:
            max_sim = max(self._engine.similarity(emb, kept) for kept in self._samples)
            if max_sim >= MAX_DUPLICATE_SIMILARITY:
                return "draai je hoofd een beetje"

        self._samples.append(emb)
        self._last_accept_ts = now
        return None

    def progress(self) -> float:
        """Fraction of target_samples collected, clamped to [0.0, 1.0]."""
        if self._target_samples <= 0:
            return 1.0
        return min(1.0, len(self._samples) / self._target_samples)

    @property
    def done(self) -> bool:
        """Whether target_samples have been collected."""
        return len(self._samples) >= self._target_samples

    def embeddings(self) -> list[np.ndarray]:
        """Return a copy of the collected embeddings."""
        return list(self._samples)

    def consistency(self) -> float:
        """Minimum cosine similarity of each kept sample to their normalized mean."""
        if not self._samples:
            return 0.0
        stacked = np.stack(self._samples, axis=0)
        mean = normalize_embedding(np.mean(stacked, axis=0).astype(np.float32))
        if float(np.linalg.norm(mean)) == 0.0:
            return 0.0
        return min(self._engine.similarity(sample, mean) for sample in self._samples)

    def ok(self) -> bool:
        """Whether enough consistent samples were collected to enroll safely."""
        return len(self._samples) >= MIN_OK_SAMPLES and self.consistency() >= MIN_OK_CONSISTENCY


def _face_sharpness(frame: np.ndarray, x: float, y: float, w: float, h: float) -> float:
    """Variance of Laplacian on the clamped face crop."""
    if frame.size == 0 or frame.ndim < 2:
        return 0.0
    img_h, img_w = int(frame.shape[0]), int(frame.shape[1])
    x1 = max(0, int(math.floor(x)))
    y1 = max(0, int(math.floor(y)))
    x2 = min(img_w, int(math.ceil(x + w)))
    y2 = min(img_h, int(math.ceil(y + h)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
