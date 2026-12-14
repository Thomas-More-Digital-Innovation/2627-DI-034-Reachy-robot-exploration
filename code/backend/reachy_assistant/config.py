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
    head_roll_deg: tuple[float, float] = (-10.0, 10.0)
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
    video_width: int = 640  # maximum cached frame width; 0 preserves native size (client-side only)
    body_relax_after_s: float = 1.0  # 0 = never relax the body motor


class Endpoint(BaseModel):
    url: str
    api_style: Literal["openai", "ollama"]
    model: str


class STTConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: str = "nl"
    initial_prompt: str = ""


class TTSConfig(BaseModel):
    # "xtts": the teacher's cloned voice (needs `uv sync --extra xtts` + a recorded reference);
    # falls back to "piper" automatically when either is missing
    engine: Literal["piper", "xtts"] = "piper"
    reference: str = "../code/.voices/reference/user.wav"  # relative to the config dir
    pronunciations: str = "pronunciations.yaml"  # relative to the config dir
    voice: str = "nl_BE-nathalie-medium"
    # English voice for glossary terms inside Dutch speech; "" = speak everything in Dutch
    voice_en: str = "en_US-amy-medium"
    glossary: str = "glossary.yaml"  # relative to the config dir
    # semantic nl/en decision by an LLM (endpoint "tagger" in endpoints.yaml); rules are the fallback
    semantic_tagger: bool = True
    tagger_timeout_s: float = 0.8


class LLMGenConfig(BaseModel):
    max_tokens: int = 160
    temperature: float = 0.6
    history_turns: int = 6


class PersonaConfig(BaseModel):
    name: str = "Reachy"
    system_prompt: str = "Je bent een behulpzame klasassistent. Antwoord kort in het Nederlands."


class VoiceConfig(BaseModel):
    stt: STTConfig = STTConfig()
    tts: TTSConfig = TTSConfig()
    llm: LLMGenConfig = LLMGenConfig()
    persona: PersonaConfig = PersonaConfig()


class Settings(BaseModel):
    config_dir: Path = REPO_ROOT / "config"
    robot: RobotConfig
    endpoints: dict[str, Endpoint]
    voice: VoiceConfig = VoiceConfig()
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

    voice_path = resolved_dir / "voice.yaml"
    voice_raw: dict[str, object] = {}
    if voice_path.exists():
        with voice_path.open("r", encoding="utf-8") as fh:
            voice_raw = yaml.safe_load(fh) or {}

    robot = RobotConfig.model_validate(robot_raw)
    endpoints = {name: Endpoint.model_validate(cfg) for name, cfg in endpoints_raw.items()}

    use_fake_robot = os.environ.get("REACHY_FAKE") == "1"
    port_env = os.environ.get("REACHY_PORT")
    port = int(port_env) if port_env else 8100

    return Settings(
        config_dir=resolved_dir,
        robot=robot,
        endpoints=endpoints,
        voice=VoiceConfig.model_validate(voice_raw),
        use_fake_robot=use_fake_robot,
        port=port,
    )
