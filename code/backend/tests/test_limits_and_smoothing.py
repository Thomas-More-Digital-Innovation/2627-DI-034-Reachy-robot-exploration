"""Limits endpoint and control-loop low-pass smoothing."""

from fastapi.testclient import TestClient

from reachy_assistant.api.app import create_app
from reachy_assistant.config import load_settings
from reachy_assistant.robot.fake import FakeRobotController


def test_limits_endpoint_reports_config_ranges() -> None:
    settings = load_settings()
    app = create_app(FakeRobotController(settings.robot), settings)
    with TestClient(app) as client:
        limits = client.get("/api/robot/limits").json()
    assert limits["head_yaw_deg"] == list(settings.robot.limits.head_yaw_deg)
    assert limits["head_pitch_deg"] == list(settings.robot.limits.head_pitch_deg)
    assert limits["body_yaw_deg"] == list(settings.robot.limits.body_yaw_deg)


def test_lowpass_never_overshoots_and_settles() -> None:
    from reachy_assistant.robot.reachy import _lowpass  # imports the SDK; fine offline

    v = (0.0, 0.0, 0.0)
    target = (30.0, -10.0, 5.0)
    prev_err = None
    for _ in range(200):
        v = _lowpass(v, target, 0.2)
        err = tuple(abs(t - x) for t, x in zip(target, v, strict=True))
        assert all(x <= t for x, t in zip((v[0],), (target[0],), strict=True))  # no overshoot
        assert v[1] >= target[1] and v[2] <= target[2]
        if prev_err is not None:
            assert all(e <= p for e, p in zip(err, prev_err, strict=True))  # monotone approach
        prev_err = err
    assert v == target  # snapped: motion really ends
