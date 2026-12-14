"""Persistent teacher face-embedding gallery (no images stored)."""

from __future__ import annotations

import builtins
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from reachy_assistant.config import REPO_ROOT
from reachy_assistant.vision.faces import MATCH_THRESHOLD, OpenCVFaceEngine, normalize_embedding
from reachy_assistant.vision.types import TeacherInfo

DEFAULT_GALLERY_PATH: Path = REPO_ROOT / "code" / ".faces" / "teachers.json"
MAX_SAMPLES_PER_TEACHER: int = 30


@dataclass
class _TeacherEntry:
    samples: list[np.ndarray]
    mean: np.ndarray
    updated: str


class TeacherGallery:
    """Thread-safe JSON gallery storing only L2-normalized teacher face embeddings."""

    def __init__(self, path: Path = DEFAULT_GALLERY_PATH) -> None:
        self._path = Path(path)
        self._lock = threading.RLock()
        self._teachers: dict[str, _TeacherEntry] = {}
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        if not self._path.is_file():
            return
        with self._path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        teachers_raw = raw.get("teachers", {}) if isinstance(raw, dict) else {}
        loaded: dict[str, _TeacherEntry] = {}
        for name, entry in teachers_raw.items():
            samples = [
                normalize_embedding(np.asarray(vec, dtype=np.float32))
                for vec in entry.get("samples", [])[:MAX_SAMPLES_PER_TEACHER]
            ]
            if not samples:
                continue
            mean_raw = entry.get("mean")
            if mean_raw is not None:
                mean = normalize_embedding(np.asarray(mean_raw, dtype=np.float32))
            else:
                mean = _compute_mean(samples)
            updated = str(entry.get("updated", ""))
            loaded[str(name)] = _TeacherEntry(samples=samples, mean=mean, updated=updated)
        self._teachers = loaded

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "teachers": {
                name: {
                    "updated": entry.updated,
                    "mean": entry.mean.tolist(),
                    "samples": [vec.tolist() for vec in entry.samples],
                }
                for name, entry in sorted(self._teachers.items())
            },
        }
        data = json.dumps(payload, indent=2).encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.",
            suffix=".tmp",
            dir=self._path.parent,
        )
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self._path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def enroll(
        self,
        name: str,
        embeddings: list[np.ndarray],
        replace: bool = True,
    ) -> TeacherInfo:
        """Enroll or update a teacher with up to 30 normalized embeddings."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Teacher name must not be empty")

        normed: list[np.ndarray] = []
        for emb in embeddings:
            vec = normalize_embedding(emb)
            if float(np.linalg.norm(vec)) > 0.0:
                normed.append(vec)
        if not normed:
            raise ValueError("At least one non-zero embedding is required")

        with self._lock:
            if not replace and clean_name in self._teachers:
                combined = self._teachers[clean_name].samples + normed
            else:
                combined = normed
            kept = combined[-MAX_SAMPLES_PER_TEACHER:]
            mean = _compute_mean(kept)
            updated = datetime.now(UTC).isoformat()
            self._teachers[clean_name] = _TeacherEntry(samples=kept, mean=mean, updated=updated)
            self._save()
            return TeacherInfo(name=clean_name, samples=len(kept), updated=updated)

    def delete(self, name: str) -> bool:
        """Delete a teacher from the gallery. Returns True if removed."""
        with self._lock:
            if name not in self._teachers:
                return False
            del self._teachers[name]
            self._save()
            return True

    def list(self) -> list[TeacherInfo]:
        """List all enrolled teachers sorted by name."""
        with self._lock:
            return [
                TeacherInfo(name=name, samples=len(entry.samples), updated=entry.updated)
                for name, entry in sorted(self._teachers.items())
            ]

    def names(self) -> builtins.list[str]:
        """Return sorted list of enrolled teacher names."""
        with self._lock:
            return sorted(self._teachers.keys())

    def match(
        self,
        emb: np.ndarray,
        threshold: float = MATCH_THRESHOLD,
    ) -> tuple[str | None, float]:
        """Match an embedding against enrolled teachers.

        Scores each teacher by max(similarity to mean, 2nd-best sample similarity).
        Returns (None, best_sim) when below threshold (or (None, 0.0) if gallery is empty).
        """
        query = normalize_embedding(emb)
        if float(np.linalg.norm(query)) == 0.0:
            return None, 0.0

        with self._lock:
            if not self._teachers:
                return None, 0.0

            best_name: str | None = None
            best_sim = -1.0

            for name, entry in self._teachers.items():
                sim_mean = OpenCVFaceEngine.similarity(query, entry.mean)
                sample_sims = sorted(
                    (OpenCVFaceEngine.similarity(query, s) for s in entry.samples),
                    reverse=True,
                )
                second_best = sample_sims[1] if len(sample_sims) >= 2 else sample_sims[0]
                score = max(sim_mean, second_best)
                if score > best_sim:
                    best_sim = score
                    best_name = name

            if best_sim < threshold:
                return None, best_sim
            return best_name, best_sim


def _compute_mean(samples: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(samples, axis=0)
    mean = np.mean(stacked, axis=0).astype(np.float32)
    return normalize_embedding(mean)
