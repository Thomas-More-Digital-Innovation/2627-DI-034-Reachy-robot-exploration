"""Unit tests for TeacherGallery and Enroller (no ML models required)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from reachy_assistant.vision.enroll import Enroller
from reachy_assistant.vision.faces import MATCH_THRESHOLD, OpenCVFaceEngine
from reachy_assistant.vision.gallery import MAX_SAMPLES_PER_TEACHER, TeacherGallery
from reachy_assistant.vision.types import FaceDet, FaceEngine


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _perturbed(base: np.ndarray, noise_scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise_scale * rng.standard_normal(base.shape).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _sharp_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """High-contrast checkerboard frame so Laplacian variance >> 40 inside any face box."""
    yy, xx = np.indices((height, width))
    pattern = (((xx // 4) + (yy // 4)) % 2 * 255).astype(np.uint8)
    return np.stack([pattern, pattern, pattern], axis=-1)


def _blurry_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Uniform gray frame whose Laplacian variance is 0."""
    return np.full((height, width, 3), 128, dtype=np.uint8)


class _FakeFaceEngine:
    """Scripted FaceEngine implementation for deterministic Enroller tests."""

    def __init__(
        self,
        detections: list[list[FaceDet]],
        embeddings: list[np.ndarray],
    ) -> None:
        self._detections = list(detections)
        self._embeddings = list(embeddings)
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDet]:
        idx = min(self.detect_calls, len(self._detections) - 1)
        self.detect_calls += 1
        return list(self._detections[idx])

    def embed(self, frame_bgr: np.ndarray, face: FaceDet) -> np.ndarray:
        idx = min(self.embed_calls, len(self._embeddings) - 1)
        self.embed_calls += 1
        return self._embeddings[idx]

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        return OpenCVFaceEngine.similarity(a, b)


# ---------------------------------------------------------------------------
# TeacherGallery tests
# ---------------------------------------------------------------------------


def test_gallery_enroll_list_names_delete(tmp_path: Path) -> None:
    gallery_path = tmp_path / "nested" / "teachers.json"
    gallery = TeacherGallery(path=gallery_path)

    assert gallery.list() == []
    assert gallery.names() == []
    assert gallery.match(_unit_vec(1)) == (None, 0.0)

    base_a = _unit_vec(10)
    samples_a = [_perturbed(base_a, 0.1, i) for i in range(5)]
    info_a = gallery.enroll("Alice", samples_a)
    assert info_a.name == "Alice"
    assert info_a.samples == 5
    assert info_a.updated

    base_b = _unit_vec(20)
    gallery.enroll("Bob", [_perturbed(base_b, 0.1, i) for i in range(3)])

    assert gallery.names() == ["Alice", "Bob"]
    listed = gallery.list()
    assert [t.name for t in listed] == ["Alice", "Bob"]
    assert [t.samples for t in listed] == [5, 3]

    # Replace=False appends up to MAX_SAMPLES_PER_TEACHER
    gallery.enroll("Bob", [_perturbed(base_b, 0.1, 100 + i) for i in range(40)], replace=False)
    bob_info = {t.name: t for t in gallery.list()}["Bob"]
    assert bob_info.samples == MAX_SAMPLES_PER_TEACHER

    # Replace=True overwrites
    gallery.enroll("Bob", [base_b], replace=True)
    bob_info = {t.name: t for t in gallery.list()}["Bob"]
    assert bob_info.samples == 1

    assert gallery.delete("Alice") is True
    assert gallery.delete("Alice") is False
    assert gallery.names() == ["Bob"]


def test_gallery_match_scoring_and_threshold(tmp_path: Path) -> None:
    gallery = TeacherGallery(path=tmp_path / "teachers.json")

    # Orthogonal unit vectors in R^128
    e0 = np.zeros(128, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(128, dtype=np.float32)
    e1[1] = 1.0
    e2 = np.zeros(128, dtype=np.float32)
    e2[2] = 1.0
    e3 = np.zeros(128, dtype=np.float32)
    e3[3] = 1.0

    # Alice has 2 samples near e0 and 1 near e1; Bob is at e2.
    gallery.enroll("Alice", [e0, e0, e1])
    gallery.enroll("Bob", [e2, e2])

    # Query e0 matches Alice strongly (2nd-best sample is 1.0)
    name, sim = gallery.match(e0)
    assert name == "Alice"
    assert sim == pytest.approx(1.0, abs=1e-5)

    # Query orthogonal to everyone (e3) -> similarity 0.0 < MATCH_THRESHOLD -> None
    name, sim = gallery.match(e3)
    assert name is None
    assert sim < MATCH_THRESHOLD

    # Query just below MATCH_THRESHOLD -> returns (None, best_sim)
    sub = MATCH_THRESHOLD - 0.05
    below = (sub * e2 + np.sqrt(1.0 - sub * sub) * e3).astype(np.float32)
    name, sim = gallery.match(below)
    assert name is None
    assert sim == pytest.approx(sub, abs=1e-4)

    # Query just above MATCH_THRESHOLD -> matches Bob
    sup = MATCH_THRESHOLD + 0.05
    above = (sup * e2 + np.sqrt(1.0 - sup * sup) * e3).astype(np.float32)
    name, sim = gallery.match(above)
    assert name == "Bob"
    assert sim == pytest.approx(sup, abs=1e-4)

    # Verify 2nd-best rule: a single outlier sample at e3 shouldn't carry a 1.0 score
    gallery.enroll("Charlie", [e0, e0, e0, e3])
    # Mean of Charlie is dominated by e0; only ONE sample is e3, so 2nd-best for e3 is 0.0
    # and mean similarity to e3 is 1/sqrt(10) ≈ 0.316 < 0.363 -> no match.
    name, sim = gallery.match(e3)
    assert name is None
    assert sim == pytest.approx(1.0 / np.sqrt(10.0), abs=1e-4)


def test_gallery_persistence_atomic_write_and_permissions(tmp_path: Path) -> None:
    gallery_path = tmp_path / "faces" / "teachers.json"
    gallery = TeacherGallery(path=gallery_path)

    base = _unit_vec(42)
    gallery.enroll("Mevrouw Janssens", [_perturbed(base, 0.08, i) for i in range(4)])

    # Check permissions are 0600 and no leftover temp files remain
    mode = stat.S_IMODE(os.stat(gallery_path).st_mode)
    assert mode == 0o600
    sibling_files = list(gallery_path.parent.iterdir())
    assert sibling_files == [gallery_path]

    # Verify JSON contains only embeddings/metadata (no image fields)
    raw = json.loads(gallery_path.read_text(encoding="utf-8"))
    entry = raw["teachers"]["Mevrouw Janssens"]
    assert set(entry.keys()) == {"updated", "mean", "samples"}
    assert len(entry["samples"]) == 4
    assert len(entry["mean"]) == 128

    # Reload into a new TeacherGallery instance and confirm match works
    reloaded = TeacherGallery(path=gallery_path)
    assert reloaded.names() == ["Mevrouw Janssens"]
    name, sim = reloaded.match(base)
    assert name == "Mevrouw Janssens"
    assert sim > 0.9


def test_gallery_validation_errors(tmp_path: Path) -> None:
    gallery = TeacherGallery(path=tmp_path / "teachers.json")
    with pytest.raises(ValueError):
        gallery.enroll("   ", [_unit_vec(1)])
    with pytest.raises(ValueError):
        gallery.enroll("Alice", [])
    with pytest.raises(ValueError):
        gallery.enroll("Alice", [np.zeros(128, dtype=np.float32)])


# ---------------------------------------------------------------------------
# Enroller tests
# ---------------------------------------------------------------------------


def test_enroller_rejects_no_face_multiple_faces_small_and_blurry() -> None:
    sharp = _sharp_frame()
    blurry = _blurry_frame()

    good_face = FaceDet(x=100, y=100, w=120, h=140, score=0.95)
    # 2nd face area = 90*90 = 8100 > 0.30 * (120*140 = 16800 -> 5040) -> reject
    big_second = FaceDet(x=300, y=100, w=90, h=90, score=0.9)
    # Tiny background face area = 50*50 = 2500 <= 5040 -> allowed
    tiny_second = FaceDet(x=400, y=50, w=50, h=50, score=0.8)
    small_face = FaceDet(x=100, y=100, w=80, h=100, score=0.95)

    engine: FaceEngine = _FakeFaceEngine(
        detections=[
            [],
            [big_second, good_face],  # unsorted on purpose
            [small_face],
            [good_face],  # paired with blurry frame
            [tiny_second, good_face],  # acceptable!
        ],
        embeddings=[_unit_vec(1)],
    )
    enroller = Enroller(engine=engine, min_face_px=90, target_samples=10, min_interval_s=0.15)

    assert enroller.add_frame(sharp, ts=0.0) == "geen gezicht"
    assert enroller.add_frame(sharp, ts=0.2) == "meerdere gezichten: alleen de leerkracht in beeld"
    assert enroller.add_frame(sharp, ts=0.4) == "kom dichterbij"
    assert enroller.add_frame(blurry, ts=0.6) == "beweeg trager"
    assert enroller.embeddings() == []

    # Tiny background face (<= 30% of largest area) does NOT block enrollment
    assert enroller.add_frame(sharp, ts=0.8) is None
    assert len(enroller.embeddings()) == 1
    assert enroller.progress() == pytest.approx(0.1)
    assert enroller.done is False


def test_enroller_interval_variety_and_near_duplicates() -> None:
    sharp = _sharp_frame()
    face = FaceDet(x=100, y=100, w=120, h=140, score=0.95)
    base = _unit_vec(99)

    # First 5 embeddings are identical -> must all be accepted because < 5 kept
    # 6th embedding is also identical (sim == 1.0 >= 0.93) -> must be rejected as near-duplicate
    # 7th embedding differs enough (sim < 0.93) -> must be accepted
    # Construct a vector with cosine similarity ~0.80 to base
    ortho = _unit_vec(100)
    ortho = ortho - float(np.dot(ortho, base)) * base
    ortho = (ortho / np.linalg.norm(ortho)).astype(np.float32)
    varied = (0.80 * base + 0.60 * ortho).astype(np.float32)

    engine = _FakeFaceEngine(
        detections=[[face]],
        embeddings=[base, base, base, base, base, base, varied],
    )
    enroller = Enroller(engine=engine, min_face_px=90, target_samples=6, min_interval_s=0.15)

    # First sample at ts=0.0 accepted
    assert enroller.add_frame(sharp, ts=0.0) is None
    # Too soon (dt=0.05 < 0.15) -> rejected without consuming embed
    hint_wait = enroller.add_frame(sharp, ts=0.05)
    assert hint_wait is not None
    assert engine.embed_calls == 1

    # Remaining 4 of initial 5 identical samples accepted (warmup < 5)
    ts = 0.2
    for _ in range(4):
        assert enroller.add_frame(sharp, ts=ts) is None
        ts += 0.2
    assert len(enroller.embeddings()) == 5

    # 6th call has identical embedding -> max_sim = 1.0 >= 0.93 -> ignored!
    dup_hint = enroller.add_frame(sharp, ts=ts)
    assert dup_hint is not None
    assert len(enroller.embeddings()) == 5
    ts += 0.2

    # 7th call has varied pose (sim = 0.80 < 0.93) -> accepted -> done!
    assert enroller.add_frame(sharp, ts=ts) is None
    assert len(enroller.embeddings()) == 6
    assert enroller.done is True
    assert enroller.progress() == pytest.approx(1.0)


def test_enroller_consistency_and_ok_check() -> None:
    sharp = _sharp_frame()
    face = FaceDet(x=50, y=50, w=120, h=140, score=0.95)
    base = _unit_vec(7)

    # Build 10 varied embeddings of the SAME person (sim to base ~0.82,pairwise < 0.93)
    same_person: list[np.ndarray] = []
    for idx in range(10):
        noise = _unit_vec(1000 + idx)
        noise = noise - float(np.dot(noise, base)) * base
        noise = noise / np.linalg.norm(noise)
        vec = (0.82 * base + np.sqrt(1.0 - 0.82**2) * noise).astype(np.float32)
        same_person.append(vec)

    engine_ok = _FakeFaceEngine(detections=[[face]], embeddings=same_person)
    enroller_ok = Enroller(engine=engine_ok, target_samples=10, min_interval_s=0.1)

    for i in range(7):
        assert enroller_ok.add_frame(sharp, ts=i * 0.2) is None
    # Fewer than 8 samples -> ok() must be False even though consistency is high
    assert enroller_ok.consistency() > 0.7
    assert enroller_ok.ok() is False

    # 8th sample -> ok() becomes True
    assert enroller_ok.add_frame(sharp, ts=7 * 0.2) is None
    assert enroller_ok.consistency() >= 0.5
    assert enroller_ok.ok() is True

    # Mixed people: 10 mutually orthogonal embeddings -> low consistency
    ortho_people = []
    for k in range(10):
        v = np.zeros(128, dtype=np.float32)
        v[k] = 1.0
        ortho_people.append(v)

    engine_mixed = _FakeFaceEngine(detections=[[face]], embeddings=ortho_people)
    enroller_mixed = Enroller(engine=engine_mixed, target_samples=10, min_interval_s=0.1)
    for i in range(10):
        assert enroller_mixed.add_frame(sharp, ts=i * 0.2) is None
    assert len(enroller_mixed.embeddings()) == 10
    # Mean of 10 orthogonal unit vectors has similarity 1/sqrt(10) ≈ 0.316 < 0.5
    assert enroller_mixed.consistency() == pytest.approx(1.0 / np.sqrt(10.0), abs=1e-4)
    assert enroller_mixed.ok() is False
