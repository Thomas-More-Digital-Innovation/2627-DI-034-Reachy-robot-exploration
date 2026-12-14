"""Speaking gestures fade out and retain aiming, speed and collision constraints."""

import math

from reachy_assistant.config import load_settings
from reachy_assistant.robot.expression import SpeakingMotion
from reachy_assistant.robot.motion import PoseLimiter
from reachy_assistant.robot.types import LookRequest, Pose


def test_antennas_wiggle_upright_and_settle_when_audio_ends() -> None:
    motion = SpeakingMotion()
    rest = motion.step(False, 0.02)
    frames = [motion.step(True, 0.02) for _ in range(200)]
    assert max(f.head_yaw_deg for f in frames) > 1
    assert max(f.head_pitch_deg for f in frames) > 1.5
    assert any(f.antennas != rest.antennas for f in frames)
    previous = rest
    for frame in frames:
        right, left = map(math.degrees, frame.antennas)
        assert -20.01 <= right <= -9.99
        assert 9.99 <= left <= 20.01
        assert all(
            abs(b - a) <= math.radians(60) * 0.02 + 1e-9
            for a, b in zip(previous.antennas, frame.antennas, strict=True)
        )
        previous = frame
    for _ in range(100):
        settled = motion.step(False, 0.02)
    assert settled.head_yaw_deg == settled.head_pitch_deg == 0
    assert all(abs(a - b) < 1e-6 for a, b in zip(settled.antennas, rest.antennas, strict=True))


def test_speaking_keeps_aim_and_obeys_head_collision_and_speed_limits() -> None:
    cfg = load_settings().robot
    lim = PoseLimiter(cfg)
    lim.reset(Pose(head_yaw_deg=34, head_pitch_deg=-2))
    lim.set_target(LookRequest(head_yaw_deg=40, head_pitch_deg=0))
    aim = lim.target()
    motion = SpeakingMotion()
    previous = lim.present()
    velocities = (0.0, 0.0)
    for i in range(400):
        expression = motion.step(i < 200, 0.02)
        pose = lim.step_with_expression(0.02, expression.head_yaw_deg, expression.head_pitch_deg)
        assert lim.target() == aim
        assert cfg.limits.head_yaw_deg[0] <= pose.head_yaw_deg <= cfg.limits.head_yaw_deg[1]
        assert pose.head_pitch_deg <= lim.max_down(pose.head_yaw_deg)
        next_velocities = tuple(
            (getattr(pose, axis) - getattr(previous, axis)) / 0.02
            for axis in ("head_yaw_deg", "head_pitch_deg")
        )
        for old_v, new_v in zip(velocities, next_velocities, strict=True):
            assert abs(new_v) <= cfg.speed.head_deg_s + 1e-6
            assert abs(new_v - old_v) / 0.02 <= cfg.speed.head_deg_s2 + 1e-6
        previous, velocities = pose, next_velocities
    assert abs(pose.head_yaw_deg - aim.head_yaw_deg) < 0.01
    assert abs(pose.head_pitch_deg - aim.head_pitch_deg) < 0.01
