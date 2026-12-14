"""Pure trapezoidal velocity/acceleration rate limiters for robot axes."""

from __future__ import annotations

import math

from reachy_assistant.config import RobotConfig
from reachy_assistant.robot.types import LookRequest, NudgeRequest, Pose


class AxisLimiter:
    """Single-axis trapezoidal velocity profile limiter with clamping and no overshoot."""

    def __init__(
        self,
        max_vel: float,
        max_acc: float,
        lo: float,
        hi: float,
        value: float = 0.0,
    ) -> None:
        self.max_vel = float(max_vel)
        self.max_acc = float(max_acc)
        self.lo = float(lo)
        self.hi = float(hi)
        self.value = float(value)
        self.target = self._clamp(float(value))
        self.velocity = 0.0

    def _clamp(self, x: float) -> float:
        return max(self.lo, min(self.hi, x))

    def set_target(self, target: float) -> None:
        self.target = self._clamp(float(target))

    def step(self, dt: float) -> float:
        if dt <= 0.0:
            return self.value

        error = self.target - self.value
        dist = abs(error)
        max_dv = self.max_acc * dt

        if dist < 1e-3 and abs(self.velocity) <= min(1e-3, max_dv):
            self.value = self.target
            self.velocity = 0.0
            return self.value

        # Exact discrete-time safe speed for semi-implicit Euler integration
        # (x_{k+1} = x_k + v_{k+1} * dt) so stopping distance <= dist without overshoot.
        a_dt2 = max_dv * dt
        if a_dt2 > 0.0 and dist > 0.0:
            n = int((-1.0 + math.sqrt(1.0 + 8.0 * dist / a_dt2)) / 2.0)
            while n > 0 and 0.5 * n * (n + 1) * a_dt2 > dist:
                n -= 1
            d_n = 0.5 * n * (n + 1) * a_dt2
            v_safe = n * max_dv + (dist - d_n) / ((n + 1) * dt)
        else:
            v_safe = 0.0

        direction = 1.0 if error > 0.0 else (-1.0 if error < 0.0 else 0.0)
        desired_vel = direction * min(self.max_vel, v_safe)

        dv = desired_vel - self.velocity
        if dv > max_dv:
            dv = max_dv
        elif dv < -max_dv:
            dv = -max_dv

        new_vel = self.velocity + dv
        if new_vel > self.max_vel:
            new_vel = self.max_vel
        elif new_vel < -self.max_vel:
            new_vel = -self.max_vel

        prev_value = self.value
        self.velocity = new_vel
        self.value = prev_value + new_vel * dt

        # Guard against 1-ulp floating-point overshoot when landing on target.
        if (prev_value <= self.target < self.value or prev_value >= self.target > self.value) and abs(
            self.value - self.target
        ) < 1e-9:
            self.value = self.target

        if (
            abs(self.target - self.value) < 1e-3
            and abs(self.velocity) <= min(1e-3, max_dv)
            and abs(self.target - prev_value) <= self.max_vel * dt
        ):
            self.value = self.target
            self.velocity = 0.0

        return self.value


class PoseLimiter:
    """Three-axis pose rate limiter built from RobotConfig."""

    def __init__(self, config: RobotConfig) -> None:
        self.body_yaw = AxisLimiter(
            max_vel=config.speed.body_deg_s,
            max_acc=config.speed.body_deg_s2,
            lo=config.limits.body_yaw_deg[0],
            hi=config.limits.body_yaw_deg[1],
        )
        self.head_yaw = AxisLimiter(
            max_vel=config.speed.head_deg_s,
            max_acc=config.speed.head_deg_s2,
            lo=config.limits.head_yaw_deg[0],
            hi=config.limits.head_yaw_deg[1],
        )
        self.head_pitch = AxisLimiter(
            max_vel=config.speed.head_deg_s,
            max_acc=config.speed.head_deg_s2,
            lo=config.limits.head_pitch_deg[0],
            hi=config.limits.head_pitch_deg[1],
        )
        self.head_roll = AxisLimiter(
            max_vel=min(20.0, config.speed.head_deg_s),
            max_acc=min(80.0, config.speed.head_deg_s2),
            lo=config.limits.head_roll_deg[0],
            hi=config.limits.head_roll_deg[1],
        )
        self._down_curve = sorted(config.limits.head_down_vs_yaw)

    def max_down(self, head_yaw: float) -> float:
        """Largest allowed look-down pitch (+ = down) at this head yaw."""
        pts = self._down_curve
        hi = self.head_pitch.hi
        if not pts:
            return hi
        y = abs(head_yaw)
        if y <= pts[0][0]:
            lim = pts[0][1]
        elif y >= pts[-1][0]:
            lim = pts[-1][1]
        else:
            lim = pts[-1][1]
            for (x0, v0), (x1, v1) in zip(pts, pts[1:], strict=False):
                if x0 <= y <= x1:
                    lim = v0 + (v1 - v0) * (y - x0) / (x1 - x0)
                    break
        return min(hi, lim)

    def _couple_target(self) -> None:
        """Sideways + down hits the body: lower the pitch target to what the yaw target allows."""
        # A rolled head lowers one side: reserve clearance before tilting.
        cap = self.max_down(self.head_yaw.target) - abs(self.head_roll.target)
        if self.head_pitch.target > cap:
            self.head_pitch.target = cap

    def set_target(self, req: LookRequest) -> None:
        if req.body_yaw_deg is not None:
            self.body_yaw.set_target(req.body_yaw_deg)
        if req.head_yaw_deg is not None:
            self.head_yaw.set_target(req.head_yaw_deg)
        if req.head_pitch_deg is not None:
            self.head_pitch.set_target(req.head_pitch_deg)
        if req.head_roll_deg is not None:
            self.head_roll.set_target(req.head_roll_deg)
        self._couple_target()

    def nudge(self, req: NudgeRequest) -> None:
        if req.d_body_yaw_deg != 0.0:
            self.body_yaw.set_target(self.body_yaw.target + req.d_body_yaw_deg)
        if req.d_head_yaw_deg != 0.0:
            self.head_yaw.set_target(self.head_yaw.target + req.d_head_yaw_deg)
        if req.d_head_pitch_deg != 0.0:
            self.head_pitch.set_target(self.head_pitch.target + req.d_head_pitch_deg)
        self._couple_target()

    def step(self, dt: float) -> Pose:
        body = self.body_yaw.step(dt)
        # Limit the roll target to the clearance available NOW. This lets the
        # head lift first without abruptly zeroing a moving roll axis.
        roll_target = self.head_roll.target
        clearance = max(0.0, self.max_down(self.head_yaw.value) - self.head_pitch.value)
        self.head_roll.set_target(max(-clearance, min(clearance, roll_target)))
        roll = self.head_roll.step(dt)
        self.head_roll.set_target(roll_target)
        pitch = self.head_pitch.step(dt)
        # Mid-move safety: don't let the head turn further sideways than the CURRENT down pitch
        # allows. Hold yaw (brake) until the pitch has come up far enough, then continue.
        prev_yaw = self.head_yaw.value
        yaw = self.head_yaw.step(dt)
        if pitch > self.max_down(yaw) - abs(roll) and abs(yaw) > abs(prev_yaw):
            self.head_yaw.value = prev_yaw
            self.head_yaw.velocity = 0.0
            yaw = prev_yaw
        # Backstop (should not trigger when targets are coupled): never exceed the curve.
        cap = self.max_down(yaw) - abs(roll)
        if pitch > cap:
            self.head_pitch.value = pitch = cap
            self.head_pitch.velocity = min(self.head_pitch.velocity, 0.0)
        return Pose(body_yaw_deg=body, head_yaw_deg=yaw, head_pitch_deg=pitch, head_roll_deg=roll)

    def step_with_expression(self, dt: float, yaw_deg: float, pitch_deg: float) -> Pose:
        """Compose gestures before limiting, preserving the caller's aiming target."""
        aim = self.target()
        try:
            self.set_target(
                LookRequest(
                    head_yaw_deg=aim.head_yaw_deg + yaw_deg,
                    head_pitch_deg=aim.head_pitch_deg + pitch_deg,
                )
            )
            return self.step(dt)
        finally:
            self.set_target(LookRequest(**aim.model_dump()))

    def target(self) -> Pose:
        return Pose(
            body_yaw_deg=self.body_yaw.target,
            head_yaw_deg=self.head_yaw.target,
            head_pitch_deg=self.head_pitch.target,
            head_roll_deg=self.head_roll.target,
        )

    def present(self) -> Pose:
        return Pose(
            body_yaw_deg=self.body_yaw.value,
            head_yaw_deg=self.head_yaw.value,
            head_pitch_deg=self.head_pitch.value,
            head_roll_deg=self.head_roll.value,
        )

    def freeze(self) -> None:
        """Stop as soon as possible WITHOUT a jerk: brake at max_acc to the stopping point.

        Zeroing the velocity instantly would be a step in speed, which shakes the robot.
        """
        for axis in (self.body_yaw, self.head_yaw, self.head_pitch, self.head_roll):
            v = axis.velocity
            stop_dist = v * v / (2.0 * axis.max_acc) if axis.max_acc > 0 else 0.0
            axis.target = axis._clamp(axis.value + math.copysign(stop_dist, v))

    def reset(self, pose: Pose) -> None:
        self.body_yaw.value = float(pose.body_yaw_deg)
        self.body_yaw.target = float(pose.body_yaw_deg)
        self.body_yaw.velocity = 0.0

        self.head_yaw.value = float(pose.head_yaw_deg)
        self.head_yaw.target = float(pose.head_yaw_deg)
        self.head_yaw.velocity = 0.0

        self.head_pitch.value = float(pose.head_pitch_deg)
        self.head_pitch.target = float(pose.head_pitch_deg)
        self.head_pitch.velocity = 0.0

        self.head_roll.value = float(pose.head_roll_deg)
        self.head_roll.target = float(pose.head_roll_deg)
        self.head_roll.velocity = 0.0
