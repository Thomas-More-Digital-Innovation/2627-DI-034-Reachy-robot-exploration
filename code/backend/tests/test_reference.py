"""User voice reference: conversion, validation, deletion (needs ffmpeg)."""

import io
import shutil
import wave

import numpy as np
import pytest

from reachy_assistant.voice import reference

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _wav_bytes(seconds: float, rate: int = 48000, channels: int = 2) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    if channels == 2:
        x = np.repeat(x[:, None], 2, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(x.tobytes())
    return buf.getvalue()


def test_save_converts_to_mono_24k(tmp_path) -> None:  # type: ignore[no-untyped-def]
    dst = tmp_path / "user.wav"
    info = reference.save_reference(_wav_bytes(8.0), dst)
    assert info["exists"] is True and 7.5 <= float(info["duration_s"]) <= 8.5  # type: ignore[arg-type]
    with wave.open(str(dst), "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == 24000


def test_rejects_short_empty_and_garbage(tmp_path) -> None:  # type: ignore[no-untyped-def]
    dst = tmp_path / "user.wav"
    with pytest.raises(reference.ReferenceError, match="too short"):
        reference.save_reference(_wav_bytes(2.0), dst)
    with pytest.raises(reference.ReferenceError, match="empty"):
        reference.save_reference(b"", dst)
    with pytest.raises(reference.ReferenceError, match="decode"):
        reference.save_reference(b"not audio at all" * 100, dst)
    assert not dst.exists()
    assert not list(tmp_path.glob("*.in")) and not list(tmp_path.glob("*.tmp.wav"))


def test_delete(tmp_path) -> None:  # type: ignore[no-untyped-def]
    dst = tmp_path / "user.wav"
    reference.save_reference(_wav_bytes(6.0), dst)
    reference.delete_reference(dst)
    assert reference.reference_info(dst)["exists"] is False
