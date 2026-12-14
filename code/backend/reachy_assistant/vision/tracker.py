"""Multi-face tracker and teacher-lock state machine."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from reachy_assistant.vision.camera import eye_line_roll
from reachy_assistant.vision.types import FaceDet, FaceView, FollowMode, Target, TrackState, VisionStatus


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def _box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, w, h = box
    return x + 0.5 * w, y + 0.5 * h


@dataclass
class _Track:
    track_id: int
    det: FaceDet
    box: tuple[float, float, float, float]
    last_seen: float
    visible: bool = True
    votes: deque[tuple[str | None, float]] = field(default_factory=lambda: deque(maxlen=5))
    identity: str | None = None
    similarity: float | None = None
    last_recog_ts: float | None = None


class FaceTracker:
    """Associates detections across frames, smooths identity votes, and picks the follow target."""

    def __init__(
        self,
        mode: FollowMode = "off",
        *,
        drop_s: float = 0.7,
        hold_s: float = 1.5,
        iou_threshold: float = 0.3,
        center_dist_factor: float = 0.5,
        vote_window: int = 5,
        recog_recognized_s: float = 1.0,
        recog_unrecognized_s: float = 0.3,
    ) -> None:
        self._mode: FollowMode = mode
        self._drop_s = drop_s
        self._hold_s = hold_s
        self._iou_threshold = iou_threshold
        self._center_dist_factor = center_dist_factor
        self._vote_window = vote_window
        self._recog_recognized_s = recog_recognized_s
        self._recog_unrecognized_s = recog_unrecognized_s

        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        self._frame_size: tuple[int, int] | None = None
        self._last_ts: float = 0.0

        self._state: TrackState = "idle" if mode == "off" else "searching"
        self._target_track_id: int | None = None
        self._last_target: Target | None = None
        self._last_target_seen_ts: float | None = None
        self._last_target_name: str | None = None
        self._last_target_similarity: float | None = None

    @property
    def mode(self) -> FollowMode:
        return self._mode

    @property
    def state(self) -> TrackState:
        return self._state

    def set_mode(self, mode: FollowMode) -> None:
        self._mode = mode
        self._refresh_state(self._last_ts)

    def clear_identity(self, name: str) -> None:
        """Remove votes for a deleted teacher from all active tracks."""
        changed = False
        for track in self._tracks.values():
            if any(v_name == name for v_name, _ in track.votes):
                filtered = deque(
                    ((v_name, sim) for v_name, sim in track.votes if v_name != name),
                    maxlen=self._vote_window,
                )
                track.votes = filtered
                if track.identity == name:
                    track.identity = None
                self._recompute_identity(track)
                track.last_recog_ts = None
                changed = True
        if self._last_target_name == name:
            self._clear_target()
            changed = True
        if changed:
            self._refresh_state(self._last_ts)

    def reset_recognition(self) -> None:
        """Force re-recognition on all active tracks (e.g. after enrolling a new teacher)."""
        for track in self._tracks.values():
            track.last_recog_ts = None
            if track.identity is None:
                track.votes.clear()

    def update(
        self,
        dets: list[FaceDet],
        ts: float,
        frame_size: tuple[int, int] | None = None,
        *,
        select_target: bool = True,
    ) -> None:
        """Associate frame detections with existing tracks and update the state machine."""
        self._last_ts = ts
        if frame_size is not None:
            self._frame_size = (int(frame_size[0]), int(frame_size[1]))

        # Drop tracks that have been unseen longer than drop_s.
        expired = [tid for tid, tr in self._tracks.items() if ts > tr.last_seen + self._drop_s]
        for tid in expired:
            del self._tracks[tid]

        unmatched_tracks = set(self._tracks.keys())
        unmatched_dets = set(range(len(dets)))
        matched_pairs: list[tuple[int, int]] = []

        # Stage 1: Greedy matching by IoU >= iou_threshold.
        iou_candidates: list[tuple[float, int, int]] = []
        for tid in unmatched_tracks:
            tbox = self._tracks[tid].box
            for didx in unmatched_dets:
                d = dets[didx]
                iou = _box_iou(tbox, (d.x, d.y, d.w, d.h))
                if iou >= self._iou_threshold:
                    iou_candidates.append((iou, tid, didx))
        iou_candidates.sort(key=lambda item: item[0], reverse=True)
        for _iou, tid, didx in iou_candidates:
            if tid in unmatched_tracks and didx in unmatched_dets:
                matched_pairs.append((tid, didx))
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(didx)

        # Stage 2: Nearest center within center_dist_factor * face width.
        dist_candidates: list[tuple[float, int, int]] = []
        for tid in unmatched_tracks:
            tcx, tcy = _box_center(self._tracks[tid].box)
            for didx in unmatched_dets:
                d = dets[didx]
                dcx, dcy = d.center()
                dist = math.hypot(tcx - dcx, tcy - dcy)
                if dist < self._center_dist_factor * d.w:
                    dist_candidates.append((dist, tid, didx))
        dist_candidates.sort(key=lambda item: item[0])
        for _dist, tid, didx in dist_candidates:
            if tid in unmatched_tracks and didx in unmatched_dets:
                matched_pairs.append((tid, didx))
                unmatched_tracks.remove(tid)
                unmatched_dets.remove(didx)

        # Apply matches.
        for tid, didx in matched_pairs:
            d = dets[didx]
            tr = self._tracks[tid]
            tr.det = d
            tr.box = (d.x, d.y, d.w, d.h)
            tr.last_seen = ts
            tr.visible = True

        # Mark remaining existing tracks as not visible in this frame.
        for tid in unmatched_tracks:
            self._tracks[tid].visible = False

        # Spawn new tracks for unmatched detections.
        for didx in sorted(unmatched_dets):
            d = dets[didx]
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(
                track_id=tid,
                det=d,
                box=(d.x, d.y, d.w, d.h),
                last_seen=ts,
                visible=True,
                votes=deque(maxlen=self._vote_window),
            )

        if select_target:
            self._refresh_state(ts)

    def visible_tracks(self) -> list[tuple[int, FaceDet]]:
        """Return (track_id, FaceDet) for tracks currently visible in the latest frame."""
        return [(tid, tr.det) for tid, tr in sorted(self._tracks.items()) if tr.visible]

    def needs_recognition(self, track_id: int, ts: float) -> bool:
        """Whether track_id should be embedded & matched against the gallery at timestamp ts."""
        track = self._tracks.get(track_id)
        if track is None or not track.visible:
            return False
        if track.last_recog_ts is None:
            return True
        interval = self._recog_recognized_s if track.identity is not None else self._recog_unrecognized_s
        return ts >= track.last_recog_ts + interval

    def set_identity(
        self,
        track_id: int,
        name: str | None,
        similarity: float,
        ts: float | None = None,
    ) -> None:
        """Record a recognition vote for track_id and update majority-voted identity."""
        self.set_identities([(track_id, name, similarity)], ts=ts)

    def set_identities(self, votes: Iterable[tuple[int, str | None, float]], ts: float | None = None) -> None:
        """Apply the frame's recognition votes before selecting a sticky target."""
        for track_id, name, similarity in votes:
            track = self._tracks.get(track_id)
            if track is not None:
                track.votes.append((name, float(similarity)))
                track.last_recog_ts = self._last_ts if ts is None else ts
                self._recompute_identity(track)
        self._refresh_state(self._last_ts)

    def _recompute_identity(self, track: _Track) -> None:
        if not track.votes:
            track.identity = None
            track.similarity = None
            return

        counts = Counter(v_name for v_name, _ in track.votes)
        total = len(track.votes)
        top_label, top_count = counts.most_common(1)[0]

        if top_count > total / 2.0:
            track.identity = top_label
        elif counts.get(track.identity, 0) == top_count:
            # Tie: keep current identity so a single non-match doesn't drop a recognized teacher.
            pass
        else:
            track.identity = None

        # Use the most recent vote's similarity matching the resolved identity.
        resolved_sim: float | None = None
        for v_name, sim in reversed(track.votes):
            if v_name == track.identity:
                resolved_sim = sim
                break
        if resolved_sim is None:
            resolved_sim = track.votes[-1][1]
        track.similarity = resolved_sim

    def _clear_target(self) -> None:
        self._target_track_id = None
        self._last_target = None
        self._last_target_seen_ts = None
        self._last_target_name = None
        self._last_target_similarity = None

    def _make_target(self, track: _Track) -> Target:
        x, y, w, h = track.box
        return Target(
            u=x + 0.5 * w,
            v=y + 0.4 * h,
            frame_ts=track.last_seen,
            track_id=track.track_id,
            name=track.identity,
            image_roll_deg=eye_line_roll(track.det.landmarks, *(self._frame_size or (1280, 720))),
        )

    def _lock_on(self, track: _Track) -> None:
        self._target_track_id = track.track_id
        self._last_target = self._make_target(track)
        self._last_target_seen_ts = track.last_seen
        self._last_target_name = track.identity
        self._last_target_similarity = track.similarity
        self._state = "locked"

    def _is_eligible(self, track: _Track) -> bool:
        if self._mode == "teacher":
            return track.identity is not None
        if self._mode == "any_face":
            return True
        return False

    def _refresh_state(self, ts: float) -> None:
        if self._mode == "off":
            self._clear_target()
            self._state = "idle"
            return

        visible = [tr for tr in self._tracks.values() if tr.visible]
        eligible = [tr for tr in visible if self._is_eligible(tr)]

        cur = self._tracks.get(self._target_track_id) if self._target_track_id is not None else None

        # Stick to current target while visible and eligible.
        if cur is not None and cur.visible and self._is_eligible(cur):
            self._lock_on(cur)
            return

        # If current target track is still alive (briefly occluded <= drop_s), hold it in 'lost'.
        if (
            cur is not None
            and not cur.visible
            and self._is_eligible(cur)
            and self._last_target is not None
            and self._last_target_seen_ts is not None
            and ts < self._last_target_seen_ts + self._hold_s
        ):
            self._state = "lost"
            return

        # Current target disappeared or is no longer eligible; try selecting a new eligible target.
        if eligible:
            if self._mode == "teacher":
                chosen = max(
                    eligible,
                    key=lambda tr: (
                        tr.similarity if tr.similarity is not None else -1.0,
                        tr.box[2] * tr.box[3],
                        -tr.track_id,
                    ),
                )
            else:
                chosen = max(eligible, key=lambda tr: (tr.box[2] * tr.box[3], -tr.track_id))
            self._lock_on(chosen)
            return

        # No eligible visible target: hold the last target position until hold_s elapses.
        can_hold = (
            self._last_target is not None
            and self._last_target_seen_ts is not None
            and ts < self._last_target_seen_ts + self._hold_s
            and (cur is None or not cur.visible)
            and (self._mode == "any_face" or self._last_target_name is not None)
        )
        if can_hold:
            self._state = "lost"
            return

        self._clear_target()
        self._state = "searching"

    def target(self) -> Target | None:
        """Return the active Target when locked or holding in lost state, else None."""
        if self._state in ("locked", "lost"):
            return self._last_target
        return None

    def status(
        self,
        *,
        fps: float = 0.0,
        enrolling: str | None = None,
        message: str | None = None,
        ts: float | None = None,
    ) -> VisionStatus:
        """Build a VisionStatus snapshot from the current tracker state."""
        faces = [
            FaceView(
                track_id=tr.track_id,
                box=tr.box,
                label=tr.identity,
                similarity=tr.similarity,
                is_target=(self._state == "locked" and tr.track_id == self._target_track_id),
            )
            for tr in sorted(self._tracks.values(), key=lambda t: t.track_id)
            if tr.visible
        ]
        tgt = self.target()
        return VisionStatus(
            mode=self._mode,
            state=self._state,
            target=tgt,
            target_name=self._last_target_name if tgt is not None else None,
            similarity=self._last_target_similarity if tgt is not None else None,
            faces=faces,
            frame_size=self._frame_size,
            fps=fps,
            enrolling=enrolling,
            message=message,
            ts=self._last_ts if ts is None else ts,
        )
