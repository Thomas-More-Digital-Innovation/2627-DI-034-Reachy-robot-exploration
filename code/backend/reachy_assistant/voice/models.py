"""Shared ONNX model download and caching helpers for local voice components."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import httpx

from reachy_assistant.config import REPO_ROOT

logger = logging.getLogger(__name__)

MODELS_DIR = REPO_ROOT / "code" / ".models"

SILERO_VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.0/src/silero_vad/data/silero_vad.onnx"
)
SMART_TURN_URL = "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"


def ensure_file(url: str, dest: Path, timeout_s: float = 120.0) -> Path:
    """Ensure ``dest`` exists locally, downloading ``url`` atomically if missing."""
    if dest.is_file():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading model file %s -> %s", url, dest)

    timeout = httpx.Timeout(
        connect=min(30.0, timeout_s),
        read=timeout_s,
        write=min(30.0, timeout_s),
        pool=min(30.0, timeout_s),
    )
    tmp_path: Path | None = None
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(chunk_size=65536):
                        tmp_file.write(chunk)
        tmp_path.replace(dest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return dest
