"""Face detection (YuNet) and recognition embeddings (SFace) via OpenCV."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

from reachy_assistant.config import REPO_ROOT
from reachy_assistant.vision.types import FaceDet

logger = logging.getLogger(__name__)

MATCH_THRESHOLD: float = 0.363  # SFace cosine default
STRICT_THRESHOLD: float = 0.45

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
YUNET_URL = f"https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/{YUNET_FILENAME}"
SFACE_URL = f"https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/{SFACE_FILENAME}"
DEFAULT_MODEL_DIR: Path = REPO_ROOT / "code" / ".models"


def _download_model(url: str, dest: Path) -> Path:
    """Download a model file atomically if not already present."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading face model from %s -> %s", url, dest)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    logger.info("Saved face model: %s (%d bytes)", dest, dest.stat().st_size)
    return dest


def ensure_face_models(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    """Ensure both YuNet and SFace ONNX models exist locally, downloading if needed."""
    yunet = _download_model(YUNET_URL, model_dir / YUNET_FILENAME)
    sface = _download_model(SFACE_URL, model_dir / SFACE_FILENAME)
    return yunet, sface


def normalize_embedding(vec: np.ndarray) -> np.ndarray:
    """Return a 1D float32 L2-normalized copy of an embedding vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


class OpenCVFaceEngine:
    """Thread-safe OpenCV YuNet face detector + SFace face embedder."""

    def __init__(
        self,
        det_width: int = 640,
        score_threshold: float = 0.7,
        nms: float = 0.3,
        top_k: int = 20,
        model_dir: Path | None = None,
    ) -> None:
        if det_width <= 0:
            raise ValueError("det_width must be positive")
        self._det_width = det_width
        self._score_threshold = score_threshold
        self._nms = nms
        self._top_k = top_k
        self._model_dir = model_dir if model_dir is not None else DEFAULT_MODEL_DIR

        self._lock = threading.Lock()
        self._detector: cv2.FaceDetectorYN | None = None
        self._recognizer: cv2.FaceRecognizerSF | None = None
        self._input_size: tuple[int, int] | None = None

    def _get_detector(self, width: int, height: int) -> cv2.FaceDetectorYN:
        if self._detector is None:
            model_path = _download_model(YUNET_URL, self._model_dir / YUNET_FILENAME)
            self._detector = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (width, height),
                self._score_threshold,
                self._nms,
                self._top_k,
            )
            self._input_size = (width, height)
        elif self._input_size != (width, height):
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)
        return self._detector

    def _get_recognizer(self) -> cv2.FaceRecognizerSF:
        if self._recognizer is None:
            model_path = _download_model(SFACE_URL, self._model_dir / SFACE_FILENAME)
            self._recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")
        return self._recognizer

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDet]:
        """Detect faces in a BGR frame and return detections sorted by area (largest first)."""
        if frame_bgr.size == 0 or frame_bgr.ndim < 2:
            return []

        orig_h, orig_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if orig_w <= 0 or orig_h <= 0:
            return []

        if orig_w > self._det_width:
            new_w = self._det_width
            new_h = max(1, round(orig_h * (new_w / orig_w)))
            det_img = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = orig_w, orig_h
            det_img = frame_bgr

        t0 = time.perf_counter()
        with self._lock:
            detector = self._get_detector(new_w, new_h)
            _, raw_faces = detector.detect(det_img)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        dets: list[FaceDet] = []
        if raw_faces is not None and len(raw_faces) > 0:
            scale_x = orig_w / new_w
            scale_y = orig_h / new_h
            for row in raw_faces:
                landmarks = [
                    float(row[4 + idx]) * (scale_x if idx % 2 == 0 else scale_y) for idx in range(10)
                ]
                dets.append(
                    FaceDet(
                        x=float(row[0]) * scale_x,
                        y=float(row[1]) * scale_y,
                        w=float(row[2]) * scale_x,
                        h=float(row[3]) * scale_y,
                        score=float(row[14]),
                        landmarks=landmarks,
                    )
                )
            dets.sort(key=lambda d: d.w * d.h, reverse=True)

        logger.debug(
            "Face detect %dx%d (input %dx%d): %d face(s) in %.1f ms",
            orig_w,
            orig_h,
            new_w,
            new_h,
            len(dets),
            dt_ms,
        )
        return dets

    def embed(self, frame_bgr: np.ndarray, face: FaceDet) -> np.ndarray:
        """Align a detected face on the original BGR frame and return a 128-d L2-normalized float32 vector."""
        if len(face.landmarks) != 10:
            raise ValueError(f"Expected 10 face landmarks for alignment, got {len(face.landmarks)}")

        row = np.array(
            [face.x, face.y, face.w, face.h, *face.landmarks, face.score],
            dtype=np.float32,
        )

        t0 = time.perf_counter()
        with self._lock:
            recognizer = self._get_recognizer()
            aligned = recognizer.alignCrop(frame_bgr, row)
            feat = recognizer.feature(aligned)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug("Face embed: %.1f ms", dt_ms)

        return normalize_embedding(feat)

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two embedding vectors."""
        va = np.asarray(a, dtype=np.float32).reshape(-1)
        vb = np.asarray(b, dtype=np.float32).reshape(-1)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.clip(float(np.dot(va, vb)) / (na * nb), -1.0, 1.0))
