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


def test_pose_limiter_freeze_brakes_smoothly() -> None:
    """Stop must decelerate within max_acc (no velocity step) and then hold still."""
    cfg = _make_config()
    limiter = PoseLimiter(cfg)
    limiter.set_target(LookRequest(body_yaw_deg=60.0, head_yaw_deg=10.0, head_pitch_deg=-10.0))
    for _ in range(25):
        limiter.step(0.02)
    assert limiter.body_yaw.velocity > 0.0

    limiter.freeze()
    dt = 0.02
    prev_v = limiter.body_yaw.velocity
    for _ in range(500):
        limiter.step(dt)
        v = limiter.body_yaw.velocity
        assert abs(v - prev_v) <= cfg.speed.body_deg_s2 * dt + 1e-9  # no jerk-like speed step
        prev_v = v
    settled = limiter.present()
    assert limiter.body_yaw.velocity == 0.0
    assert settled == limiter.target()
    assert limiter.step(dt) == settled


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


def _wide_config() -> RobotConfig:
    """The real head range (config/robot.yaml), default head-down curve."""
    cfg = _make_config()
    cfg.limits = Limits(body_yaw_deg=(-90.0, 90.0), head_yaw_deg=(-45.0, 45.0), head_pitch_deg=(-30.0, 15.0))
    return cfg


def test_head_down_is_limited_when_turned_sideways() -> None:
    """Sideways + down makes the head hit the body: pitch target is capped by head yaw."""
    limiter = PoseLimiter(_wide_config())  # default curve: 15 deg down up to |yaw| 15, 0 from |yaw| 35
    assert limiter.max_down(0.0) == 15.0
    assert limiter.max_down(-25.0) == 7.5
    assert limiter.max_down(45.0) == 0.0

    limiter.set_target(LookRequest(head_yaw_deg=45.0, head_pitch_deg=15.0))
    assert limiter.target().head_pitch_deg == 0.0

    limiter.set_target(LookRequest(head_yaw_deg=-25.0, head_pitch_deg=15.0))
    assert limiter.target().head_pitch_deg == 7.5

    # nudging down while far sideways stays capped; looking up is always allowed
    limiter.set_target(LookRequest(head_yaw_deg=40.0, head_pitch_deg=-10.0))
    limiter.nudge(NudgeRequest(d_head_pitch_deg=30.0))
    assert limiter.target().head_pitch_deg == 0.0
    assert limiter.target().head_pitch_deg >= -10.0


def test_moves_never_enter_the_forbidden_zone_midway() -> None:
    """From 'straight ahead, looking down' to 'far sideways': no intermediate pose breaks the curve."""
    limiter = PoseLimiter(_wide_config())
    limiter.reset(Pose(head_yaw_deg=0.0, head_pitch_deg=15.0))
    limiter.set_target(LookRequest(head_yaw_deg=45.0, head_pitch_deg=15.0))  # pitch gets capped to 0
    for _ in range(500):
        p = limiter.step(0.02)
        assert p.head_pitch_deg <= limiter.max_down(p.head_yaw_deg) + 1e-9
    assert limiter.present().head_yaw_deg == 45.0
    assert limiter.present().head_pitch_deg == 0.0


def test_roll_obeys_motion_limits_and_lifts_head_before_tilting() -> None:
    config = _make_config()
    limiter = PoseLimiter(config)
    limiter.reset(Pose(head_pitch_deg=15))
    limiter.set_target(LookRequest(head_yaw_deg=12, head_pitch_deg=15, head_roll_deg=30))
    assert limiter.target().head_roll_deg == 10
    previous_roll, velocity = 0.0, 0.0
    for _ in range(400):
        pose = limiter.step(0.02)
        assert abs(pose.head_roll_deg) <= 10
        assert pose.head_pitch_deg + abs(pose.head_roll_deg) <= limiter.max_down(pose.head_yaw_deg) + 1e-6
        v = (pose.head_roll_deg - previous_roll) / 0.02
        assert abs(v) <= limiter.head_roll.max_vel + 1e-6
        assert abs(v - velocity) / 0.02 <= limiter.head_roll.max_acc + 1e-6
        previous_roll, velocity = pose.head_roll_deg, v
    assert abs(pose.head_roll_deg - 10) < 0.01
    limiter.reset(Pose())
    assert limiter.present().head_roll_deg == limiter.target().head_roll_deg == 0
