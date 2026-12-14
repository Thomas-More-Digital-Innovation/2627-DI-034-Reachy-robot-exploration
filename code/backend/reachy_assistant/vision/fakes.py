"""Fake vision components (engine, gallery, enroller) for tests and REACHY_FAKE_VISION=1."""

from __future__ import annotations

import builtins
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import numpy as np

from reachy_assistant.vision.types import FaceDet, FaceEngine, TeacherInfo

MATCH_THRESHOLD = 0.363


def make_embedding(seed: int, dim: int = 128) -> np.ndarray:
    """Create a deterministic L2-normalized float32 embedding vector."""
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def _normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


class FakeFaceEngine:
    """Scriptable in-process FaceEngine for tests and fake-vision mode."""

    def __init__(
        self,
        detections: list[FaceDet] | Callable[[np.ndarray], list[FaceDet]] | None = None,
        embeddings: dict[int, np.ndarray] | Callable[[np.ndarray, FaceDet], np.ndarray] | None = None,
        default_embedding: np.ndarray | None = None,
        script: Sequence[list[FaceDet]] | None = None,
    ) -> None:
        if detections is None and script is None:
            self.detections: list[FaceDet] | Callable[[np.ndarray], list[FaceDet]] = [
                FaceDet(x=240.0, y=90.0, w=140.0, h=170.0, score=0.95)
            ]
        elif detections is not None:
            self.detections = detections
        else:
            self.detections = []
        self._script: list[list[FaceDet]] | None = (
            [list(frame_dets) for frame_dets in script] if script is not None else None
        )
        self.embeddings = embeddings
        self.default_embedding = (
            _normalize(default_embedding) if default_embedding is not None else make_embedding(1)
        )
        self._last_dets: list[FaceDet] = []
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDet]:
        self.detect_calls += 1
        if self._script is not None:
            dets = list(self._script.pop(0)) if self._script else []
        elif callable(self.detections):
            dets = list(self.detections(frame_bgr))
        else:
            dets = list(self.detections)
        self._last_dets = dets
        return dets

    def embed(self, frame_bgr: np.ndarray, face: FaceDet) -> np.ndarray:
        self.embed_calls += 1
        if callable(self.embeddings):
            return _normalize(self.embeddings(frame_bgr, face))
        if isinstance(self.embeddings, dict):
            for idx, det in enumerate(self._last_dets):
                if det == face and idx in self.embeddings:
                    return _normalize(self.embeddings[idx])
        return self.default_embedding.copy()

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        va = np.asarray(a, dtype=np.float32).reshape(-1)
        vb = np.asarray(b, dtype=np.float32).reshape(-1)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))


class FakeGallery:
    """In-memory TeacherGallery stand-in matching the TeacherGallery interface."""

    def __init__(self, threshold: float = MATCH_THRESHOLD) -> None:
        self._threshold = threshold
        self._lock = threading.Lock()
        self._teachers: dict[str, tuple[list[np.ndarray], str]] = {}

    def enroll(self, name: str, embeddings: Sequence[np.ndarray]) -> TeacherInfo:
        normalized = [_normalize(e) for e in embeddings]
        updated = datetime.now(UTC).isoformat()
        with self._lock:
            self._teachers[name] = (normalized, updated)
        return TeacherInfo(name=name, samples=len(normalized), updated=updated)

    def delete(self, name: str) -> bool:
        with self._lock:
            return self._teachers.pop(name, None) is not None

    def list(self) -> list[TeacherInfo]:
        with self._lock:
            return [
                TeacherInfo(name=name, samples=len(embs), updated=updated)
                for name, (embs, updated) in sorted(self._teachers.items())
            ]

    def match(self, emb: np.ndarray) -> tuple[str | None, float]:
        query = _normalize(emb)
        best_name: str | None = None
        best_sim = 0.0
        with self._lock:
            for name, (embs, _updated) in self._teachers.items():
                for ref in embs:
                    sim = FakeFaceEngine.similarity(query, ref)
                    if sim > best_sim:
                        best_sim = sim
                        best_name = name
        if best_name is not None and best_sim >= self._threshold:
            return best_name, best_sim
        return None, best_sim

    def names(self) -> builtins.list[str]:
        with self._lock:
            return sorted(self._teachers.keys())


class FakeEnroller:
    """Minimal Enroller stand-in matching the Enroller(engine) interface."""

    def __init__(
        self,
        engine: FaceEngine,
        target_samples: int = 3,
        min_samples: int = 2,
        min_consistency: float = 0.5,
    ) -> None:
        self._engine = engine
        self._target_samples = target_samples
        self._min_samples = min_samples
        self._min_consistency = min_consistency
        self._embeddings: list[np.ndarray] = []

    def add_frame(self, frame: np.ndarray, ts: float) -> str | None:
        del ts
        if self.done:
            return None
        dets = self._engine.detect(frame)
        if not dets:
            return "No face visible"
        if len(dets) > 1:
            return "Multiple faces visible; keep only one face in view"
        emb = self._engine.embed(frame, dets[0])
        self._embeddings.append(_normalize(emb))
        return None

    def progress(self) -> float:
        if self._target_samples <= 0:
            return 1.0
        return min(1.0, len(self._embeddings) / float(self._target_samples))

    @property
    def done(self) -> bool:
        return len(self._embeddings) >= self._target_samples

    def embeddings(self) -> list[np.ndarray]:
        return [e.copy() for e in self._embeddings]

    def consistency(self) -> float:
        n = len(self._embeddings)
        if n == 0:
            return 0.0
        if n == 1:
            return 1.0
        sims: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                sims.append(self._engine.similarity(self._embeddings[i], self._embeddings[j]))
        return float(sum(sims) / len(sims))

    def ok(self) -> bool:
        return len(self._embeddings) >= self._min_samples and self.consistency() >= self._min_consistency
