"""Unit tests for AxisLimiter and PoseLimiter."""

from __future__ import annotations

import pytest

from reachy_assistant.config import Limits, RobotConfig, Speed
from reachy_assistant.robot.motion import AxisLimiter, PoseLimiter
from reachy_assistant.robot.types import LookRequest, NudgeRequest, Pose


def _make_config() -> RobotConfig:
    return RobotConfig(
        host="127.0.0.1",
        stop_conflicting_apps=False,
        limits=Limits(
            body_yaw_deg=(-90.0, 90.0),
            head_yaw_deg=(-12.0, 12.0),
            head_pitch_deg=(-15.0, 15.0),
        ),
        speed=Speed(
            body_deg_s=15.0,
            body_deg_s2=30.0,
            head_deg_s=10.0,
            head_deg_s2=20.0,
        ),
        control_hz=50,
    )


@pytest.mark.parametrize("target", [45.0, -60.0, 3.5, -1.25])
def test_axis_limiter_reaches_target_without_overshoot_or_bound_violation(target: float) -> None:
    max_vel = 15.0
    max_acc = 30.0
    dt = 0.02
    steps = int(10.0 / dt)

    lim = AxisLimiter(max_vel=max_vel, max_acc=max_acc, lo=-90.0, hi=90.0, value=0.0)
    lim.set_target(target)

    for _ in range(steps):
        prev_val = lim.value
        prev_vel = lim.velocity
        new_val = lim.step(dt)

        step_vel = abs(new_val - prev_val) / dt
        step_acc = abs(lim.velocity - prev_vel) / dt

        assert abs(lim.velocity) <= max_vel + 1e-6
        assert step_vel <= max_vel + 1e-6
        assert step_acc <= max_acc + 1e-6

        if target >= 0.0:
            assert new_val >= prev_val - 1e-9
            assert new_val <= target + 1e-9
        else:
            assert new_val <= prev_val + 1e-9
            assert new_val >= target - 1e-9

    assert lim.value == pytest.approx(target, abs=1e-3)
    assert lim.velocity == pytest.approx(0.0, abs=1e-3)


def test_axis_limiter_clamps_targets() -> None:
    lim = AxisLimiter(max_vel=10.0, max_acc=20.0, lo=-12.0, hi=12.0)
    lim.set_target(50.0)
    assert lim.target == 12.0
    lim.set_target(-99.0)
    assert lim.target == -12.0


def test_pose_limiter_freeze_stops_motion() -> None:
    limiter = PoseLimiter(_make_config())
    limiter.set_target(LookRequest(body_yaw_deg=60.0, head_yaw_deg=10.0, head_pitch_deg=-10.0))

    for _ in range(25):
        limiter.step(0.02)

    mid_pose = limiter.present()
    assert mid_pose.body_yaw_deg > 0.0

    limiter.freeze()
    assert limiter.target() == mid_pose
    assert limiter.body_yaw.velocity == 0.0
    assert limiter.head_yaw.velocity == 0.0
    assert limiter.head_pitch.velocity == 0.0

    after = limiter.step(0.02)
    assert after == mid_pose


def test_pose_limiter_nudge_accumulates_and_clamps() -> None:
    limiter = PoseLimiter(_make_config())

    limiter.nudge(NudgeRequest(d_body_yaw_deg=40.0, d_head_yaw_deg=8.0, d_head_pitch_deg=-10.0))
    assert limiter.target() == Pose(body_yaw_deg=40.0, head_yaw_deg=8.0, head_pitch_deg=-10.0)

    limiter.nudge(NudgeRequest(d_body_yaw_deg=80.0, d_head_yaw_deg=10.0, d_head_pitch_deg=-20.0))
    assert limiter.target() == Pose(body_yaw_deg=90.0, head_yaw_deg=12.0, head_pitch_deg=-15.0)

    limiter.set_target(LookRequest(body_yaw_deg=-20.0))
    assert limiter.target() == Pose(body_yaw_deg=-20.0, head_yaw_deg=12.0, head_pitch_deg=-15.0)

    limiter.reset(Pose(body_yaw_deg=5.0, head_yaw_deg=-2.0, head_pitch_deg=3.0))
    assert limiter.present() == Pose(body_yaw_deg=5.0, head_yaw_deg=-2.0, head_pitch_deg=3.0)
    assert limiter.target() == Pose(body_yaw_deg=5.0, head_yaw_deg=-2.0, head_pitch_deg=3.0)
