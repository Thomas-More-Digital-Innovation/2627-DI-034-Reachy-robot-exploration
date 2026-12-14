"""Turn the tracked face into look targets for the robot (Phase 4).

The camera sits in the head, so a face at pixel (u, v) means "look this many degrees further
than where the head pointed WHEN THE FRAME WAS TAKEN". Video arrives ~0.25 s late (Phase 0), so
the pose at capture time is looked up in a short pose history; using the present pose instead
would make the robot overshoot and oscillate.

Motion style (the user's tuning, see memory/feedback-slow-smooth-motion):
- the controller's rate limiter does all smoothing; we only set targets (max 20/s)
- dead zone of a few degrees, so the motors don't hunt around a face that is already centred
- the head does the fine aim; the body turns only when the head would look > body_hysteresis_deg
  sideways, and then turns fully so the head can come back to the middle
"""

from __future__ import annotations

import bisect
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

from reachy_assistant.robot.types import LookRequest, Pose, RobotController
from reachy_assistant.vision.camera import pixel_to_angles
from reachy_assistant.vision.types import Target, VisionStatus

log = logging.getLogger(__name__)


@dataclass
class FollowConfig:
    video_latency_s: float = 0.25  # camera -> laptop delay; pose is looked up at frame_ts - this
    deadband_deg: float = 3.0  # don't correct smaller errors (stops hunting)
    min_change_deg: float = 0.5  # don't resend targets that barely changed
    gain: float = 1.0  # < 1: approach the face without overshooting
    body_hysteresis_deg: float = 15.0  # head may look this far sideways before the body turns
    max_rate_hz: float = 20.0
    sample_hz: float = 20.0  # pose history sampling


class FollowController:
    def __init__(self, controller: RobotController, cfg: FollowConfig | None = None) -> None:
        self.controller = controller
        self.cfg = cfg or FollowConfig()
        self._history: deque[tuple[float, Pose]] = deque(maxlen=200)  # ~10 s at 20 Hz
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sent_t = 0.0
        self._last_sent: LookRequest | None = None
        self.enabled = True

    # ---------------------------------------------------------------- pose history
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, name="follow-poses", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _sample_loop(self) -> None:
        period = 1.0 / self.cfg.sample_hz
        while not self._stop.wait(period):
            try:
                self.record_pose(time.time(), self.controller.state().present)
            except Exception:  # noqa: BLE001 - sampling is best effort
                log.debug("pose sample failed", exc_info=True)

    def record_pose(self, ts: float, pose: Pose) -> None:
        with self._lock:
            self._history.append((ts, pose))

    def pose_at(self, ts: float) -> Pose | None:
        """Linear interpolation in the pose history (nearest end if outside)."""
        with self._lock:
            hist = list(self._history)
        if not hist:
            return None
        times = [t for t, _ in hist]
        i = bisect.bisect_left(times, ts)
        if i <= 0:
            return hist[0][1]
        if i >= len(hist):
            return hist[-1][1]
        (t0, p0), (t1, p1) = hist[i - 1], hist[i]
        a = 0.0 if t1 == t0 else (ts - t0) / (t1 - t0)

        def lerp(x: float, y: float) -> float:
            return x + a * (y - x)

        return Pose(
            body_yaw_deg=lerp(p0.body_yaw_deg, p1.body_yaw_deg),
            head_yaw_deg=lerp(p0.head_yaw_deg, p1.head_yaw_deg),
            head_pitch_deg=lerp(p0.head_pitch_deg, p1.head_pitch_deg),
        )

    # ---------------------------------------------------------------- following
    def plan(self, target: Target, frame_size: tuple[int, int], now: float) -> LookRequest | None:
        """Look request for this target, or None if no correction is needed."""
        w, h = frame_size
        d_yaw, d_pitch = pixel_to_angles(target.u, target.v, w, h)
        state = self.controller.state()
        body_moving = abs(state.target.body_yaw_deg - state.present.body_yaw_deg) >= self.cfg.min_change_deg
        if not body_moving and abs(d_yaw) < self.cfg.deadband_deg and abs(d_pitch) < self.cfg.deadband_deg:
            return None
        seen_from = self.pose_at(target.frame_ts - self.cfg.video_latency_s)
        if seen_from is None:
            return None
        g = self.cfg.gain
        want_yaw = seen_from.body_yaw_deg + seen_from.head_yaw_deg + g * d_yaw  # world yaw
        want_pitch = seen_from.head_pitch_deg + g * d_pitch

        body = state.target.body_yaw_deg
        if abs(want_yaw - body) > self.cfg.body_hysteresis_deg:
            body = want_yaw
        # Track immediately from the body's present angle. As the body catches up,
        # the head returns to centre without interrupting the world-space aim.
        head = want_yaw - state.present.body_yaw_deg
        return LookRequest(body_yaw_deg=body, head_yaw_deg=head, head_pitch_deg=want_pitch)

    def on_target(self, target: Target | None, status: VisionStatus) -> None:
        """Vision worker callback (worker thread, ~12 Hz)."""
        if not self.enabled or target is None or status.state != "locked" or status.frame_size is None:
            return  # lost/searching: hold the last aim
        now = time.time()
        if now - self._last_sent_t < 1.0 / self.cfg.max_rate_hz:
            return
        req = self.plan(target, status.frame_size, now)
        if req is None:
            return
        last = self._last_sent
        if last is not None and all(
            abs((getattr(req, f) or 0.0) - (getattr(last, f) or 0.0)) < self.cfg.min_change_deg
            for f in ("body_yaw_deg", "head_yaw_deg", "head_pitch_deg")
        ):
            return
        self.controller.look(req)  # ignored by the controller while asleep/busy
        self._last_sent, self._last_sent_t = req, now
