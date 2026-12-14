"""Configuration models and loader for reachy-assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[3]


class Limits(BaseModel):
    body_yaw_deg: tuple[float, float]
    head_yaw_deg: tuple[float, float]
    head_pitch_deg: tuple[float, float]
    # Max look-DOWN pitch as a function of |head yaw| (points, linear in between, flat outside).
    # Looking down while turned far sideways makes the head hit the body.
    head_down_vs_yaw: list[tuple[float, float]] = [(15.0, 15.0), (35.0, 0.0)]


class Speed(BaseModel):
    body_deg_s: float
    body_deg_s2: float
    head_deg_s: float
    head_deg_s2: float


class RobotConfig(BaseModel):
    host: str
    stop_conflicting_apps: bool
    limits: Limits
    speed: Speed
    control_hz: int
    body_relax_after_s: float = 1.0  # 0 = never relax the body motor


class Endpoint(BaseModel):
    url: str
    api_style: Literal["openai", "ollama"]
    model: str


class Settings(BaseModel):
    robot: RobotConfig
    endpoints: dict[str, Endpoint]
    use_fake_robot: bool = False
    port: int = 8100


def load_settings(config_dir: Path | None = None) -> Settings:
    """Load robot and endpoint YAML configs along with environment overrides."""
    if config_dir is None:
        env_dir = os.environ.get("REACHY_CONFIG_DIR")
        resolved_dir = Path(env_dir) if env_dir else REPO_ROOT / "config"
    else:
        resolved_dir = config_dir

    with (resolved_dir / "robot.yaml").open("r", encoding="utf-8") as fh:
        robot_raw = yaml.safe_load(fh) or {}

    with (resolved_dir / "endpoints.yaml").open("r", encoding="utf-8") as fh:
        endpoints_raw = yaml.safe_load(fh) or {}

    robot = RobotConfig.model_validate(robot_raw)
    endpoints = {name: Endpoint.model_validate(cfg) for name, cfg in endpoints_raw.items()}

    use_fake_robot = os.environ.get("REACHY_FAKE") == "1"
    port_env = os.environ.get("REACHY_PORT")
    port = int(port_env) if port_env else 8100

    return Settings(
        robot=robot,
        endpoints=endpoints,
        use_fake_robot=use_fake_robot,
        port=port,
    )
