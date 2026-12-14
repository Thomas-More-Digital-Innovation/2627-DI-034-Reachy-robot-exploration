"""Damping, saturation and resets for the visual PID."""

from reachy_assistant.vision.pid import PIDAxis


def test_derivative_brakes_approach_and_integral_does_not_wind_up() -> None:
    pid = PIDAxis()
    pid.step(15, 0.04)
    correction = pid.step(10, 0.04)
    assert correction < pid.kp * 10  # already approaching: brake the position correction
    for _ in range(1000):
        assert abs(pid.step(200, 0.04)) <= pid.output_limit
    assert abs(pid.integral) <= pid.integral_limit
    assert pid.step(1, 0.04, deadband=3) == 0
    assert pid.integral == 0 and pid.previous is None


def test_reacquisition_has_no_derivative_kick() -> None:
    pid = PIDAxis()
    pid.step(-15, 0.04)
    pid.reset()
    assert 0 < pid.step(10, 0.04) < 7
