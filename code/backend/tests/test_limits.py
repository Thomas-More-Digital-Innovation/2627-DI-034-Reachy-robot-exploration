"""Limits endpoint."""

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
