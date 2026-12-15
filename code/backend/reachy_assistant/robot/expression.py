"""Small speaking gestures, composed with aiming by the robot's motion owner."""

from __future__ import annotations

import math
from dataclasses import dataclass

from reachy_assistant.robot.motion import AxisLimiter


@dataclass(frozen=True)
class Expression:
    head_yaw_deg: float
    head_pitch_deg: float
    antennas: tuple[float, float]  # radians, SDK order (right, left)


class SpeakingMotion:
    """Upright antennas with asymmetric wiggles and small, smoothly fading nods."""

    def __init__(self) -> None:
        self._phase = 0.0
        self._amount = 0.0
        self._right = AxisLimiter(60, 180, -35, -5, value=-10)
        self._left = AxisLimiter(60, 180, 5, 35, value=10)

    def step(self, speaking: bool, dt: float) -> Expression:
        dt = max(0.0, min(dt, 0.1))
        self._phase += dt
        self._amount = max(0.0, min(1.0, self._amount + (dt / 0.4 if speaking else -dt / 0.5)))
        t, a = self._phase, self._amount
        self._right.set_target(-10 - a * (5 + 5 * math.sin(2 * math.pi * 0.85 * t)))
        self._left.set_target(10 + a * (5 + 5 * math.sin(2 * math.pi * 1.05 * t + 0.7)))
        return Expression(
            head_yaw_deg=a * 1.5 * math.sin(2 * math.pi * 0.35 * t),
            head_pitch_deg=a * 2.0 * math.sin(2 * math.pi * 0.7 * t),
            antennas=(math.radians(self._right.step(dt)), math.radians(self._left.step(dt))),
        )
