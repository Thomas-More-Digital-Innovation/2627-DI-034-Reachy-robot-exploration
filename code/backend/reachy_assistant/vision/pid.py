"""Damped visual feedback with filtered derivative and bounded integral memory."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PIDAxis:
    kp: float = 0.65
    ki: float = 0.04
    kd: float = 0.10
    integral_limit: float = 2.0  # degrees of output, not unbounded accumulated error
    output_limit: float = 12.0
    derivative_tau: float = 0.15
    integral: float = 0.0
    previous: float | None = None
    derivative: float = 0.0

    def reset(self) -> None:
        self.integral = self.derivative = 0.0
        self.previous = None

    def step(self, error: float, dt: float, *, deadband: float = 0.0) -> float:
        dt = max(0.001, min(dt, 0.2))
        if abs(error) < deadband:
            self.reset()
            return 0.0
        raw = 0.0 if self.previous is None else (error - self.previous) / dt
        self.derivative += dt / (self.derivative_tau + dt) * (raw - self.derivative)
        self.previous = error
        candidate = max(-self.integral_limit, min(self.integral_limit, self.integral + self.ki * error * dt))
        output = self.kp * error + candidate + self.kd * self.derivative
        limited = max(-self.output_limit, min(self.output_limit, output))
        # Integrate only while unsaturated or unwinding a saturated output.
        if output == limited or error * output < 0:
            self.integral = candidate
        return limited
