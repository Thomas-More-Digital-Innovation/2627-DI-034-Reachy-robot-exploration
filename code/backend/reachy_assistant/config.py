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
    # "speaches": Whisper on the Speaches server (endpoint "speaches"); "local": faster-whisper in-process
    engine: Literal["speaches", "local"] = "speaches"
    model: str = "Systran/faster-whisper-large-v3"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: str = "nl"  # "auto" = detect per turn (Speaches engine), limited to `languages`
    languages: list[str] = ["nl", "en"]  # first one is the fallback
    initial_prompt: str = ""


class TTSConfig(BaseModel):
    # "xtts": the teacher's cloned voice (needs `uv sync --extra xtts` + a recorded reference);
    # falls back to "piper" automatically when either is missing
    # "supertonic": Supertonic 3 speaks Dutch AND the English terms in one voice (endpoint "supertonic");
    # "speaches": Piper (nl) + Kokoro (en terms) on the Speaches server (endpoint "speaches")
    engine: Literal["supertonic", "speaches", "piper", "xtts"] = "supertonic"
    supertonic_voice: str = "M1"  # built-in voices: M1-M5, F1-F5
    nl_model: str = "speaches-ai/piper-nl_BE-nathalie-medium"
    nl_voice: str = "nathalie"
    # Kokoro on Speaches: whole English replies (and the English terms for engine "speaches")
    en_model: str = "speaches-ai/Kokoro-82M-v1.0-ONNX"
    en_voice: str = "am_michael"
    sample_rate: int = 24000  # both voices are resampled to this before blending
    reference: str = "../code/.voices/reference/user.wav"  # relative to the config dir
    pronunciations: str = "pronunciations.yaml"  # relative to the config dir
    voice: str = "nl_BE-nathalie-medium"
    # English voice for glossary terms inside Dutch speech; "" = speak everything in Dutch
    voice_en: str = "en_US-amy-medium"
    glossary: str = "glossary.yaml"  # relative to the config dir
    # semantic nl/en decision by an LLM (endpoint "tagger" in endpoints.yaml); rules are the fallback
    semantic_tagger: bool = True
    tagger_timeout_s: float = 0.8


class DenoiseConfig(BaseModel):
    enabled: bool = True  # DeepFilterNet3 on the mic audio
    atten_lim_db: float = 100.0  # max noise attenuation; lower keeps more background (less artefacts)
    stt_on_denoised: bool = True  # False: Whisper hears the raw audio, denoising only feeds VAD/turn


class VADConfig(BaseModel):
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: int = 200
    pre_roll_ms: int = 300


class TurnConfig(BaseModel):
    model: str = "../code/.models/smart-turn-v3.2-cpu.onnx"  # relative to the config dir; downloaded
    threshold: float = 0.5
    silence_ms: int = 250  # pause before Smart Turn is asked
    max_silence_ms: int = 2000  # pause that always ends the turn
    max_turn_s: float = 30.0


class ListenConfig(BaseModel):
    hands_free: bool = False  # start in hands-free mode (toggle in the GUI); push-to-talk always works
    barge_in: bool = False  # speech while the robot talks interrupts it (needs good echo cancellation)
    denoise: DenoiseConfig = DenoiseConfig()
    vad: VADConfig = VADConfig()
    turn: TurnConfig = TurnConfig()


class LLMGenConfig(BaseModel):
    max_tokens: int = 160
    temperature: float = 0.6
    history_turns: int = 6


class PersonaConfig(BaseModel):
    name: str = "Reachy"
    system_prompt: str = "Je bent een behulpzame klasassistent. Antwoord kort in het Nederlands."
    # added for a turn in that language (key = STT language code); the reply is spoken in that language
    reply_language_prompts: dict[str, str] = {
        "en": (
            "The user is speaking English. Answer in natural spoken English, with the same personality and "
            "style rules as above (no markdown, no lists, no emoji, no code)."
        ),
    }


class VoiceConfig(BaseModel):
    stt: STTConfig = STTConfig()
    tts: TTSConfig = TTSConfig()
    listen: ListenConfig = ListenConfig()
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
