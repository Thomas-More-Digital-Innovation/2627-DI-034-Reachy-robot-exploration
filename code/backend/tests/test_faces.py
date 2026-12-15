"""Tests for OpenCVFaceEngine (YuNet detection + SFace embedding)."""

from __future__ import annotations

import cv2
import httpx
import numpy as np
import pytest

from reachy_assistant.vision.faces import (
    DEFAULT_MODEL_DIR,
    MATCH_THRESHOLD,
    STRICT_THRESHOLD,
    YUNET_FILENAME,
    OpenCVFaceEngine,
)
from reachy_assistant.vision.types import FaceEngine


def test_engine_protocol_and_constants() -> None:
    engine: FaceEngine = OpenCVFaceEngine()
    assert 0.0 < MATCH_THRESHOLD < STRICT_THRESHOLD < 1.0

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert engine.similarity(a, a) == pytest.approx(1.0, abs=1e-6)
    assert engine.similarity(a, b) == pytest.approx(0.0, abs=1e-6)
    assert engine.similarity(a, -a) == pytest.approx(-1.0, abs=1e-6)


def test_detect_downloads_model_and_handles_blank_and_synthetic() -> None:
    engine = OpenCVFaceEngine(det_width=640)

    # Blank 1280x720 image -> downloads YuNet on first use, detects no faces
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert engine.detect(blank) == []
    assert (DEFAULT_MODEL_DIR / YUNET_FILENAME).is_file()

    # Synthetic geometric image at a different resolution (tests setInputSize update) -> no crash
    synth = np.full((480, 640, 3), 200, dtype=np.uint8)
    cv2.circle(synth, (320, 240), 90, (180, 200, 230), -1)
    cv2.circle(synth, (290, 220), 10, (30, 30, 30), -1)
    cv2.circle(synth, (350, 220), 10, (30, 30, 30), -1)
    cv2.ellipse(synth, (320, 275), (30, 12), 0, 0, 180, (50, 50, 120), 3)
    dets = engine.detect(synth)
    assert isinstance(dets, list)

    # Smaller than det_width -> no crash
    tiny = np.zeros((160, 240, 3), dtype=np.uint8)
    assert engine.detect(tiny) == []


@pytest.mark.slow
def test_real_camera_snapshot_detect_and_embed() -> None:
    """Fetch a live snapshot from the robot camera; skip if unreachable or no face is visible."""
    url = "http://localhost:8100/api/video/snapshot.jpg"
    try:
        resp = httpx.get(url, timeout=3.0)
    except httpx.HTTPError as exc:
        pytest.skip(f"Camera snapshot endpoint unreachable ({exc})")

    if resp.status_code != 200 or not resp.content:
        pytest.skip(f"Camera snapshot unavailable (HTTP {resp.status_code})")

    buf = np.frombuffer(resp.content, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        pytest.skip("Failed to decode snapshot JPEG")

    engine = OpenCVFaceEngine(det_width=640)
    dets = engine.detect(frame)
    if not dets:
        pytest.skip("No face detected in current robot camera snapshot")

    face = dets[0]
    assert len(face.landmarks) == 10
    emb1 = engine.embed(frame, face)
    emb2 = engine.embed(frame, face)

    assert emb1.dtype == np.float32
    assert emb1.shape == (128,)
    assert float(np.linalg.norm(emb1)) == pytest.approx(1.0, abs=1e-4)
    assert engine.similarity(emb1, emb2) == pytest.approx(1.0, abs=1e-4)
