"""Unit tests for FaceTracker association, identity voting, selection, and state machine."""

from __future__ import annotations

import pytest

from reachy_assistant.vision.tracker import FaceTracker
from reachy_assistant.vision.types import FaceDet


def _det(x: float, y: float, w: float = 100.0, h: float = 120.0, score: float = 0.95) -> FaceDet:
    return FaceDet(x=x, y=y, w=w, h=h, score=score)


def test_association_iou_and_center_fallback() -> None:
    tracker = FaceTracker(mode="off")

    # Frame 1: two distinct faces get increasing IDs 1 and 2.
    tracker.update([_det(100, 100, 100, 100), _det(400, 100, 100, 100)], ts=1.0, frame_size=(640, 360))
    ids1 = [f.track_id for f in tracker.status().faces]
    assert ids1 == [1, 2]

    # Frame 2: slight shift (high IoU >= 0.3) preserves IDs.
    tracker.update([_det(115, 105, 100, 100), _det(390, 110, 100, 100)], ts=1.1, frame_size=(640, 360))
    ids2 = [f.track_id for f in tracker.status().faces]
    assert ids2 == [1, 2]

    # The smaller box has IoU 0.25 and its center moved about 7 px.
    tracker.update([_det(145, 135, 50, 50)], ts=1.2, frame_size=(640, 360))
    faces3 = tracker.status().faces
    assert [f.track_id for f in faces3] == [1]

    # Frame 4: far-away face outside 0.5 * width -> new track ID 3.
    tracker.update([_det(145, 135, 50, 50), _det(520, 200, 60, 60)], ts=1.3, frame_size=(640, 360))
    assert [f.track_id for f in tracker.status().faces] == [1, 3]


def test_track_dropped_after_timeout() -> None:
    tracker = FaceTracker(mode="off", drop_s=0.7)

    tracker.update([_det(100, 100)], ts=10.0, frame_size=(640, 360))
    assert [f.track_id for f in tracker.status().faces] == [1]

    # Unseen for 0.6 s (<= 0.7 s): track stays alive and re-associates on return.
    tracker.update([], ts=10.6, frame_size=(640, 360))
    assert tracker.status().faces == []
    tracker.update([_det(102, 101)], ts=10.65, frame_size=(640, 360))
    assert [f.track_id for f in tracker.status().faces] == [1]

    # Unseen for 0.8 s (> 0.7 s): track 1 is dropped; same position gets new ID 2.
    tracker.update([], ts=11.46, frame_size=(640, 360))
    tracker.update([_det(102, 101)], ts=11.5, frame_size=(640, 360))
    assert [f.track_id for f in tracker.status().faces] == [2]


def test_needs_recognition_cadence() -> None:
    tracker = FaceTracker(mode="teacher")
    tracker.update([_det(100, 100)], ts=5.0, frame_size=(640, 360))

    # New track immediately needs recognition.
    assert tracker.needs_recognition(1, 5.0) is True

    # After unrecognized vote, wait 0.3 s.
    tracker.set_identity(1, None, 0.12)
    assert tracker.needs_recognition(1, 5.1) is False
    assert tracker.needs_recognition(1, 5.29) is False
    assert tracker.needs_recognition(1, 5.3) is True

    # Once recognized, wait 1.0 s.
    tracker.update([_det(100, 100)], ts=5.3, frame_size=(640, 360))
    tracker.set_identity(1, "Alice", 0.75)
    tracker.set_identity(1, "Alice", 0.78)
    assert tracker.needs_recognition(1, 5.8) is False
    assert tracker.needs_recognition(1, 6.29) is False
    assert tracker.needs_recognition(1, 6.3) is True

    # Unseen or unknown track returns False.
    tracker.update([], ts=6.4, frame_size=(640, 360))
    assert tracker.needs_recognition(1, 8.0) is False
    assert tracker.needs_recognition(999, 8.0) is False


def test_identity_voting_majority_and_single_non_match() -> None:
    tracker = FaceTracker(mode="teacher")
    tracker.update([_det(100, 100)], ts=1.0, frame_size=(640, 360))

    # First positive match recognizes Alice.
    tracker.set_identity(1, "Alice", 0.72)
    assert tracker.status().faces[0].label == "Alice"
    assert tracker.status().faces[0].similarity == pytest.approx(0.72)

    # A single non-match must NOT drop a recognized teacher (1-1 tie retains Alice).
    tracker.set_identity(1, None, 0.20)
    assert tracker.status().faces[0].label == "Alice"
    assert tracker.status().faces[0].similarity == pytest.approx(0.72)

    # More Alice votes solidify majority; another single non-match keeps Alice.
    tracker.set_identity(1, "Alice", 0.80)
    tracker.set_identity(1, "Alice", 0.81)
    tracker.set_identity(1, None, 0.15)
    assert tracker.status().faces[0].label == "Alice"

    # Additional non-matches push the 5-vote window to a None majority -> identity cleared.
    tracker.set_identity(1, None, 0.12)  # [N, A, A, N, N] -> 3 None vs 2 Alice -> None
    assert tracker.status().faces[0].label is None


def test_identity_voting_exact_window_of_five() -> None:
    tracker = FaceTracker(mode="teacher")
    tracker.update([_det(100, 100)], ts=1.0, frame_size=(640, 360))

    tracker.set_identity(1, "Alice", 0.70)  # [A] -> A
    tracker.set_identity(1, "Alice", 0.75)  # [A, A] -> A
    tracker.set_identity(1, "Alice", 0.80)  # [A, A, A] -> A
    tracker.set_identity(1, None, 0.10)  # [A, A, A, N] -> A
    assert tracker.status().faces[0].label == "Alice"

    tracker.set_identity(1, None, 0.10)  # [A, A, A, N, N] -> A (3 vs 2)
    assert tracker.status().faces[0].label == "Alice"

    tracker.set_identity(1, None, 0.10)  # [A, A, N, N, N] -> None (3 N vs 2 A)
    assert tracker.status().faces[0].label is None


def test_teacher_selection_highest_similarity_and_stickiness() -> None:
    tracker = FaceTracker(mode="teacher")

    # Frame 1: two faces, both recognized as teachers -> pick highest similarity (Bob).
    tracker.update([_det(50, 50, 100, 100), _det(300, 50, 100, 100)], ts=1.0, frame_size=(640, 360))
    tracker.set_identities([(1, "Alice", 0.55), (2, "Bob", 0.82)])
    st = tracker.status()
    assert st.state == "locked"
    assert st.target is not None
    assert st.target.track_id == 2
    assert st.target_name == "Bob"
    assert st.similarity == pytest.approx(0.82)
    # Verify aim point: u = x + 0.5*w, v = y + 0.4*h.
    assert st.target.u == pytest.approx(350.0)
    assert st.target.v == pytest.approx(90.0)

    # Stickiness: even if Alice's similarity becomes higher than Bob's, stay on Bob while Bob is visible.
    tracker.update([_det(50, 50, 100, 100), _det(300, 50, 100, 100)], ts=1.5, frame_size=(640, 360))
    tracker.set_identity(1, "Alice", 0.95)
    tracker.set_identity(2, "Bob", 0.60)
    st2 = tracker.status()
    assert st2.state == "locked"
    assert st2.target is not None
    assert st2.target.track_id == 2
    assert st2.target_name == "Bob"

    # Once Bob disappears for > drop_s (0.7 s), switch to Alice.
    tracker.update([_det(50, 50, 100, 100)], ts=2.0, frame_size=(640, 360))
    tracker.update([_det(50, 50, 100, 100)], ts=2.3, frame_size=(640, 360))
    st3 = tracker.status()
    assert st3.state == "locked"
    assert st3.target is not None
    assert st3.target.track_id == 1
    assert st3.target_name == "Alice"


def test_any_face_selection_largest_and_stickiness() -> None:
    tracker = FaceTracker(mode="any_face")

    # Small face (track 1) and large face (track 2) -> selects largest (track 2).
    tracker.update([_det(50, 50, 60, 60), _det(300, 50, 120, 140)], ts=1.0, frame_size=(640, 360))
    st = tracker.status()
    assert st.state == "locked"
    assert st.target is not None
    assert st.target.track_id == 2
    assert [f.is_target for f in st.faces] == [False, True]

    # Track 1 grows larger than track 2 -> stick to track 2!
    tracker.update([_det(50, 50, 105, 105), _det(300, 50, 90, 100)], ts=1.2, frame_size=(640, 360))
    st2 = tracker.status()
    assert st2.state == "locked"
    assert st2.target is not None
    assert st2.target.track_id == 2

    # Track 2 disappears for > 0.7 s -> switches to track 1.
    tracker.update([_det(50, 50, 105, 105)], ts=1.6)
    tracker.update([_det(50, 50, 105, 105)], ts=2.0, frame_size=(640, 360))
    st3 = tracker.status()
    assert st3.state == "locked"
    assert st3.target is not None
    assert st3.target.track_id == 1


def test_state_transitions_and_lost_hold_timeout() -> None:
    tracker = FaceTracker(mode="off", drop_s=0.7, hold_s=1.5)
    assert tracker.status().state == "idle"
    assert tracker.target() is None

    # Switch to teacher mode with no faces -> searching.
    tracker.set_mode("teacher")
    tracker.update([], ts=10.0, frame_size=(640, 360))
    assert tracker.status().state == "searching"
    assert tracker.target() is None

    # Unrecognized face -> still searching in teacher mode.
    tracker.update([_det(200, 100, 100, 100)], ts=10.1, frame_size=(640, 360))
    tracker.set_identity(1, None, 0.15)
    assert tracker.status().state == "searching"
    assert tracker.target() is None

    # Face recognized as teacher -> locked with aim point (250, 140).
    tracker.update([_det(200, 100, 100, 100)], ts=10.5, frame_size=(640, 360))
    tracker.set_identity(1, "David", 0.78)
    tracker.set_identity(1, "David", 0.80)
    st_locked = tracker.status()
    assert st_locked.state == "locked"
    assert st_locked.target is not None
    assert (st_locked.target.u, st_locked.target.v) == (pytest.approx(250.0), pytest.approx(140.0))
    assert st_locked.target.frame_ts == pytest.approx(10.5)

    # Target unseen for 0.4 s (< drop_s and < hold_s) -> lost, target STILL held at last position.
    tracker.update([], ts=10.9, frame_size=(640, 360))
    st_lost1 = tracker.status()
    assert st_lost1.state == "lost"
    assert st_lost1.target is not None
    assert (st_lost1.target.u, st_lost1.target.v) == (pytest.approx(250.0), pytest.approx(140.0))

    # Target unseen for 1.1 s (> drop_s=0.7 s, still < hold_s=1.5 s) -> STILL lost & holding target!
    tracker.update([], ts=11.6, frame_size=(640, 360))
    st_lost2 = tracker.status()
    assert st_lost2.state == "lost"
    assert st_lost2.target is not None
    assert (st_lost2.target.u, st_lost2.target.v) == (pytest.approx(250.0), pytest.approx(140.0))

    # Target unseen for 1.5 s (>= hold_s) -> searching, target cleared.
    tracker.update([], ts=12.0, frame_size=(640, 360))
    st_search = tracker.status()
    assert st_search.state == "searching"
    assert st_search.target is None
    assert st_search.target_name is None

    # Switch back to off -> idle.
    tracker.set_mode("off")
    assert tracker.status().state == "idle"
    assert tracker.target() is None
