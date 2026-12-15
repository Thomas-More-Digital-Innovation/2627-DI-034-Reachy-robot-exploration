"""Turn the tracked face into look targets for the robot (Phase 4).

The camera sits in the head, so a face at pixel (u, v) means "look this many degrees further
than where the head pointed WHEN THE FRAME WAS TAKEN". Video arrives ~0.25 s late (Phase 0), so
the pose at capture time is looked up in a short pose history; using the present pose instead
would make the robot overshoot and oscillate.

Motion style (the user's tuning, see memory/feedback-slow-smooth-motion):
- the controller's rate limiter does all smoothing; we only set targets (max 60/s)
- dead zone of a few degrees, so the motors don't hunt around a face that is already centred
- the head does the fine aim; the body turns only when the head would look > body_hysteresis_deg
  sideways, and then turns fully so the head can come back to the middle
"""

from __future__ import annotations

import bisect
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

from reachy_assistant.config import Limits
from reachy_assistant.robot.types import LookRequest, Pose, RobotController
from reachy_assistant.vision.camera import pixel_to_angles
from reachy_assistant.vision.pid import PIDAxis
from reachy_assistant.vision.types import Target, VisionStatus

log = logging.getLogger(__name__)


@dataclass
class FollowConfig:
    video_latency_s: float = 0.25  # camera -> laptop delay; pose is looked up at frame_ts - this
    deadband_deg: float = 3.0  # don't correct smaller errors (stops hunting)
    min_change_deg: float = 0.5  # don't resend targets that barely changed
    gain: float = 0.65  # < 1: approach the face without overshooting
    body_hysteresis_deg: float = 15.0  # head may look this far sideways before the body turns
    max_rate_hz: float = 60.0
    sample_hz: float = 50.0  # pose history sampling
    max_frame_age_s: float = 0.5
    sentry_delay_s: float = 0.6  # allow brief occlusions before starting a scan
    sentry_dwell_s: float = 0.5
    sentry_settle_timeout_s: float = 1.5
    sentry_speed_deg_s: float = 25.0


class FollowController:
    def __init__(
        self, controller: RobotController, cfg: FollowConfig | None = None, *, limits: Limits | None = None
    ) -> None:
        self.controller = controller
        self.cfg = cfg or FollowConfig()
        self._history: deque[tuple[float, Pose]] = deque(maxlen=500)  # ~10 s at 50 Hz
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sent_t = 0.0
        self._last_sent: LookRequest | None = None
        self.enabled = True
        self._limits = limits
        self._missing_since: float | None = None
        self._scan_goal: Pose | None = None
        self._scan_command: Pose | None = None
        self._scan_index = 0
        self._scan_arrived: float | None = None
        self._scan_settle_since: float | None = None
        self._scan_last_t = 0.0
        self._yaw_pid = PIDAxis(kp=self.cfg.gain)
        self._pitch_pid = PIDAxis(kp=self.cfg.gain, output_limit=10)
        self._pid_ts: float | None = None
        self._pid_track: int | None = None
        self._roll_filtered: float | None = None
        self._roll_ts: float | None = None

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
                state = self.controller.state()
                self.record_pose(state.ts or time.time(), state.present)
            except Exception:  # noqa: BLE001 - sampling is best effort
                log.debug("pose sample failed", exc_info=True)

    def record_pose(self, ts: float, pose: Pose) -> None:
        with self._lock:
            if not self._history or ts > self._history[-1][0]:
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
            head_roll_deg=lerp(p0.head_roll_deg, p1.head_roll_deg),
        )

    # ---------------------------------------------------------------- following
    def plan(
        self, target: Target, frame_size: tuple[int, int], now: float, *, force: bool = False
    ) -> LookRequest | None:
        """Look request for this target, or None if no correction is needed."""
        w, h = frame_size
        d_yaw, d_pitch = pixel_to_angles(target.u, target.v, w, h)
        state = self.controller.state()
        seen_from = self.pose_at(target.frame_ts - self.cfg.video_latency_s)
        if seen_from is None:
            return None
        # Undo the camera's roll before using horizontal/vertical position errors.
        r = math.radians(seen_from.head_roll_deg)
        y, p = math.radians(d_yaw), math.radians(d_pitch)
        forward, left, up = math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)
        rotated_left = math.cos(r) * left - math.sin(r) * up
        rotated_up = math.sin(r) * left + math.cos(r) * up
        d_yaw = math.degrees(math.atan2(rotated_left, forward))
        d_pitch = math.degrees(math.atan2(-rotated_up, math.hypot(forward, rotated_left)))
        current_yaw = state.present.body_yaw_deg + state.present.head_yaw_deg
        # First reconstruct the person's direction at capture time, THEN compare it
        # with where the robot points now. Applying gain to the old image error can
        # send the head back towards an obsolete camera pose.
        error_yaw = seen_from.body_yaw_deg + seen_from.head_yaw_deg + d_yaw - current_yaw
        error_pitch = seen_from.head_pitch_deg + d_pitch - state.present.head_pitch_deg
        if self._pid_track != target.track_id or self._pid_ts is None or now - self._pid_ts > 0.5:
            self._reset_pid()
            self._pid_track = target.track_id
        dt = 1 / self.cfg.max_rate_hz if self._pid_ts is None else now - self._pid_ts
        self._pid_ts = now
        yaw = self._yaw_pid.step(error_yaw, dt, deadband=self.cfg.deadband_deg)
        pitch = self._pitch_pid.step(error_pitch, dt, deadband=self.cfg.deadband_deg)
        desired_roll = self._mirror_roll(target, seen_from, now)
        if (
            yaw == pitch == 0
            and abs(desired_roll - state.target.head_roll_deg) < 0.5
            and (desired_roll != 0 or state.target.head_roll_deg == 0)
            and not force
            and all(
                abs(getattr(state.target, axis) - value) < self.cfg.min_change_deg
                for axis, value in state.present.model_dump().items()
            )
        ):
            return None
        world_aim = current_yaw + yaw
        body = state.present.body_yaw_deg
        if abs(current_yaw + error_yaw - body) > self.cfg.body_hysteresis_deg:
            body += 0.35 * (world_aim - body)
        # Head + body targets must sum to ONE world-space aim. Subtracting the
        # present body angle here made both motors add the same correction.
        head = world_aim - body
        req = LookRequest(
            body_yaw_deg=body,
            head_yaw_deg=head,
            head_pitch_deg=state.present.head_pitch_deg + pitch,
            head_roll_deg=desired_roll,
        )
        if self._limits is not None:
            for axis in ("body_yaw_deg", "head_yaw_deg", "head_pitch_deg"):
                lo, hi = getattr(self._limits, axis)
                value = getattr(req, axis)
                if value < lo or value > hi:
                    self._reset_pid()
        return req

    def _mirror_roll(self, target: Target, capture_pose: Pose, now: float) -> float:
        # Camera rotation makes even an upright face appear tilted. Adding its roll
        # at capture time reconstructs the face tilt instead of feeding our own
        # movement back into the next command.
        desired = 0.0 if target.image_roll_deg is None else target.image_roll_deg + capture_pose.head_roll_deg
        if abs(desired) < 2.0:
            desired = 0.0
        lo, hi = self._limits.head_roll_deg if self._limits is not None else (-10.0, 10.0)
        desired = max(lo, min(hi, desired))
        dt = 1 / 30 if self._roll_ts is None else max(0.0, min(now - self._roll_ts, 0.2))
        previous = self._roll_filtered or 0.0
        self._roll_filtered = previous + dt / (0.15 + dt) * (desired - previous)
        if desired == 0 and abs(self._roll_filtered) < 0.25:
            self._roll_filtered = 0.0
        self._roll_ts = now
        return self._roll_filtered

    def _reset_pid(self) -> None:
        self._yaw_pid.reset()
        self._pitch_pid.reset()
        self._pid_ts = None
        self._pid_track = None

    def _reset_sentry(self, *, stop: bool = False) -> None:
        if stop and self._scan_goal is not None:
            self.controller.stop()
        self._missing_since = None
        self._scan_goal = None
        self._scan_command = None
        self._scan_arrived = None
        self._scan_settle_since = None

    def _sentry_waypoint(self, index: int) -> Pose:
        # Sweep both sides at eye level, then a little higher. The combined body/head
        # aim covers behind the shoulders without exceeding the robot's rotation limits.
        side = 1 if index % 2 == 0 else -1
        body, head, pitch = side * 90.0, side * 45.0, 0.0 if index % 4 < 2 else -12.0
        limits = self._limits
        if limits is not None:
            body = max(limits.body_yaw_deg[0], min(limits.body_yaw_deg[1], body))
            head = max(limits.head_yaw_deg[0], min(limits.head_yaw_deg[1], head))
            pitch = max(limits.head_pitch_deg[0], min(limits.head_pitch_deg[1], pitch))
        return Pose(body_yaw_deg=body, head_yaw_deg=head, head_pitch_deg=pitch)

    def _sentry(self, now: float, present: Pose) -> LookRequest | None:
        if self._missing_since is None:
            self._missing_since = now
        if now - self._missing_since < self.cfg.sentry_delay_s:
            return None
        if self._scan_goal is None:
            self._scan_index = 0 if present.body_yaw_deg + present.head_yaw_deg >= 0 else 1
            self._scan_goal = self._sentry_waypoint(self._scan_index)
            self._scan_command = present.model_copy()
            self._scan_last_t = now
            self._last_sent = None
        goal = self._scan_goal
        command = self._scan_command or present
        command_arrived = all(
            abs(getattr(command, axis) - value) < 0.01 for axis, value in goal.model_dump().items()
        )
        arrived = all(abs(getattr(present, axis) - value) < 3 for axis, value in goal.model_dump().items())
        if command_arrived:
            if self._scan_settle_since is None:
                self._scan_settle_since = now
            if arrived:
                if self._scan_arrived is None:
                    self._scan_arrived = now
            else:
                self._scan_arrived = None
            settled = self._scan_arrived is not None and now - self._scan_arrived >= self.cfg.sentry_dwell_s
            timed_out = now - self._scan_settle_since >= self.cfg.sentry_settle_timeout_s
            if settled or timed_out:
                # Real joints can stop several degrees short because of hysteresis.
                # Once the ramp is complete, never wait forever for exact arrival.
                self._scan_index = (self._scan_index + 1) % 4
                goal = self._scan_goal = self._sentry_waypoint(self._scan_index)
                self._scan_arrived = self._scan_settle_since = None
        # Advance a slow moving target; the normal motor limiter still controls
        # acceleration and clamps all axes, including the head/body collision envelope.
        step = self.cfg.sentry_speed_deg_s * max(0.0, min(now - self._scan_last_t, 0.2))
        command = self._scan_command or present
        self._scan_command = Pose(
            **{
                axis: old + max(-step, min(step, getattr(goal, axis) - old))
                for axis, old in command.model_dump().items()
            }
        )
        self._scan_last_t = now
        return LookRequest(**self._scan_command.model_dump())

    def on_target(self, target: Target | None, status: VisionStatus) -> None:
        """Follow visible targets; otherwise scan until an eligible face is reacquired."""
        state = self.controller.state()
        if (
            not self.enabled
            or status.mode == "off"
            or status.enrolling is not None
            or not state.awake
            or state.busy
        ):
            self._reset_sentry(stop=True)
            if state.awake and not state.busy and state.target.head_roll_deg != 0:
                self.controller.look(LookRequest(head_roll_deg=0.0))
            self._roll_filtered = self._roll_ts = None
            self._last_sent = None
            self._reset_pid()
            return
        now = time.time()
        if now - self._last_sent_t < 1.0 / self.cfg.max_rate_hz:
            return
        if target is not None and status.state == "locked" and status.frame_size is not None:
            if now - target.frame_ts > self.cfg.max_frame_age_s:
                self._reset_pid()
                self.controller.stop()
                self._last_sent = None
                return
            reacquired = self._scan_goal is not None
            self._reset_sentry()
            if reacquired or self._pid_track != target.track_id:
                self._roll_filtered = self._roll_ts = None
                self._last_sent = None
            req = self.plan(target, status.frame_size, now, force=reacquired)
        elif status.state in ("lost", "searching"):
            self._reset_pid()
            self._roll_filtered = self._roll_ts = None
            req = self._sentry(now, state.present)
        else:
            self._reset_sentry(stop=True)
            return
        if req is None:
            return
        last = self._last_sent
        neutral_roll = req.head_roll_deg == 0 and last is not None and last.head_roll_deg not in (0, None)
        if (
            last is not None
            and not neutral_roll
            and all(
                abs((getattr(req, f) or 0.0) - (getattr(last, f) or 0.0)) < self.cfg.min_change_deg
                for f in ("body_yaw_deg", "head_yaw_deg", "head_pitch_deg", "head_roll_deg")
            )
        ):
            return
        self.controller.look(req)
        self._last_sent, self._last_sent_t = req, now
