"""The user's own voice recording, used as the reference for voice cloning.

Stored LOCALLY only (code/.voices/reference/user.wav, git-ignored). Browsers record WebM/Opus;
ffmpeg converts whatever arrives to mono 24 kHz 16-bit WAV.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
import wave
from pathlib import Path

from reachy_assistant.config import REPO_ROOT

REFERENCE_DIR = REPO_ROOT / "code" / ".voices" / "reference"
USER_REFERENCE = REFERENCE_DIR / "user.wav"
MIN_SECONDS = 5.0
MAX_BYTES = 20 * 1024 * 1024


class ReferenceError(ValueError):
    pass


def save_reference(data: bytes, path: Path = USER_REFERENCE) -> dict[str, object]:
    if not data:
        raise ReferenceError("empty recording")
    if len(data) > MAX_BYTES:
        raise ReferenceError("recording too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".in", delete=False) as src:
        src.write(data)
        src_path = Path(src.name)
    tmp_out = path.with_suffix(".tmp.wav")
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src_path),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-sample_fmt",
                "s16",
                str(tmp_out),
            ],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise ReferenceError(f"could not decode audio: {proc.stderr.decode(errors='replace')[:200]}")
        info = reference_info(tmp_out)
        if float(info["duration_s"]) < MIN_SECONDS:  # type: ignore[arg-type]
            raise ReferenceError(f"recording too short ({info['duration_s']} s, need >= {MIN_SECONDS:.0f} s)")
        tmp_out.replace(path)
        return reference_info(path)
    finally:
        src_path.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def reference_info(path: Path = USER_REFERENCE) -> dict[str, object]:
    if not path.exists():
        return {"exists": False, "duration_s": 0.0, "updated": None}
    with wave.open(str(path), "rb") as w:
        dur = w.getnframes() / float(w.getframerate())
    return {
        "exists": True,
        "duration_s": round(dur, 1),
        "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime)),
    }


def delete_reference(path: Path = USER_REFERENCE) -> None:
    path.unlink(missing_ok=True)
