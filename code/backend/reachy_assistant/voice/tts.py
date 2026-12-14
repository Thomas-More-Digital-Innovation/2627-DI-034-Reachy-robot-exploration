"""Piper TTS engine with automatic Hugging Face voice download."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import httpx
import numpy as np

from reachy_assistant.config import TTSConfig

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_VOICES_DIR = REPO_ROOT / "code" / ".voices"
PIPER_VOICES_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def _voice_url_base(name: str) -> str:
    """Build Hugging Face directory URL for a Piper voice name like 'nl_BE-nathalie-medium'."""
    parts = name.split("-")
    if len(parts) < 3 or not parts[0] or not parts[-1]:
        raise ValueError(f"Invalid Piper voice name: {name!r} (expected <lang_REGION>-<voice>-<quality>)")
    lang_region = parts[0]
    quality = parts[-1]
    voice = "-".join(parts[1:-1])
    if not voice:
        raise ValueError(f"Invalid Piper voice name: {name!r} (missing voice segment)")
    lang = lang_region.split("_", 1)[0]
    return f"{PIPER_VOICES_BASE_URL}/{lang}/{lang_region}/{voice}/{quality}"


def ensure_voice(name: str, voices_dir: Path = DEFAULT_VOICES_DIR) -> Path:
    """Ensure <name>.onnx and <name>.onnx.json exist in voices_dir, downloading if missing."""
    voices_dir.mkdir(parents=True, exist_ok=True)
    base_url = _voice_url_base(name)
    model_path = voices_dir / f"{name}.onnx"
    config_path = voices_dir / f"{name}.onnx.json"

    missing = [path for path in (model_path, config_path) if not path.is_file()]
    if not missing:
        return model_path

    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for target in missing:
            url = f"{base_url}/{target.name}"
            logger.info("Downloading Piper voice file %s -> %s", url, target)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=voices_dir,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    with client.stream("GET", url) as response:
                        response.raise_for_status()
                        for chunk in response.iter_bytes(chunk_size=65536):
                            tmp_file.write(chunk)
                tmp_path.replace(target)
                tmp_path = None
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

    return model_path


class PiperTTS:
    """Implements TTSEngine using local Piper ONNX voices."""

    def __init__(self, cfg: TTSConfig, voices_dir: Path | None = None) -> None:
        self._cfg = cfg
        self._voices_dir = voices_dir if voices_dir is not None else DEFAULT_VOICES_DIR
        model_path = ensure_voice(cfg.voice, self._voices_dir)
        config_path = model_path.with_suffix(".onnx.json")

        try:
            from piper_tts import PiperVoice
        except ImportError:  # pragma: no cover - fallback for older piper-tts versions
            from piper import PiperVoice  # type: ignore[no-redef]

        self._voice = PiperVoice.load(model_path, config_path=config_path)
        self.sample_rate: int = int(self._voice.config.sample_rate)

    def synthesize(self, text: str) -> np.ndarray:
        """Synthesize text into float32 mono PCM in [-1, 1] at self.sample_rate."""
        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32)

        chunks = [
            np.asarray(chunk.audio_float_array, dtype=np.float32) for chunk in self._voice.synthesize(text)
        ]
        if not chunks:
            return np.zeros(0, dtype=np.float32)

        audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0].copy()
        np.clip(audio, -1.0, 1.0, out=audio)
        return audio
