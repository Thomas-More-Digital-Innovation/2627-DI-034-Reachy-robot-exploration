"""Unit and slow real-model tests for voice-cloning TTS engines."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from reachy_assistant.voice.base import TTSEngine
from reachy_assistant.voice.bilingual import BilingualTTS, Glossary
from reachy_assistant.voice.clone import (
    ChatterboxClone,
    Lang,
    LangView,
    XTTSClone,
    make_clone_engine,
    prepare_reference,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEV_REFERENCE_WAV = REPO_ROOT / "code" / ".voices" / "reference" / "dev_reference.wav"


class _FakeCloneEngine:
    """In-memory CloneTTS fake recording (text, lang) calls."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, Lang]] = []

    def synthesize_lang(self, text: str, lang: Lang) -> np.ndarray:
        self.calls.append((text, lang))
        freq = 440.0 if lang == "nl" else 660.0
        n = int(0.15 * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        return (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# prepare_reference tests (synthetic audio, no models)
# ---------------------------------------------------------------------------


def test_prepare_reference_resamples_mono_trims_and_normalizes(tmp_path: Path) -> None:
    src_sr = 48000
    target_sr = 24000
    # 0.5 s silence + 0.4 s quiet stereo tone (amp 0.15) + 0.6 s silence
    lead = np.zeros(int(0.5 * src_sr), dtype=np.float32)
    t = np.arange(int(0.4 * src_sr), dtype=np.float32) / float(src_sr)
    left = 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    tail = np.zeros(int(0.6 * src_sr), dtype=np.float32)

    mono_signal = np.concatenate([lead, left, tail])
    stereo = np.stack([mono_signal, np.concatenate([lead, right, tail])], axis=-1)
    src = tmp_path / "raw_stereo_48k.wav"
    wavfile.write(src, src_sr, np.round(stereo * 32767.0).astype(np.int16))

    dst = tmp_path / "out" / "prepared.wav"
    returned = prepare_reference(src, dst, target_sr=target_sr)

    assert returned == dst
    assert dst.is_file()

    out_sr, out_raw = wavfile.read(dst)
    assert out_sr == target_sr
    assert out_raw.ndim == 1  # mono

    out_f32 = out_raw.astype(np.float32) / 32767.0
    duration_s = len(out_f32) / float(out_sr)
    # Original was 1.5 s; trimmed signal (0.4 s + 2 * 0.05 s padding) should be ~0.5 s.
    assert 0.40 <= duration_s <= 0.60
    peak = float(np.max(np.abs(out_f32)))
    assert 0.90 <= peak <= 1.0


def test_prepare_reference_supports_22050_and_float_wav(tmp_path: Path) -> None:
    src_sr = 44100
    target_sr = 22050
    t = np.arange(int(0.3 * src_sr), dtype=np.float32) / float(src_sr)
    # Deliberately over-driven float32 signal (> 1.0) to confirm peak <= 1.0 after normalization
    tone = (2.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    src = tmp_path / "loud_float.wav"
    wavfile.write(src, src_sr, tone)

    dst = tmp_path / "prepared_22k.wav"
    prepare_reference(src, dst, target_sr=target_sr)

    out_sr, out_raw = wavfile.read(dst)
    assert out_sr == target_sr
    assert out_raw.ndim == 1
    out_f32 = out_raw.astype(np.float32) / 32767.0
    assert float(np.max(np.abs(out_f32))) <= 1.0
    assert float(np.max(np.abs(out_f32))) >= 0.90


def test_prepare_reference_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_reference(tmp_path / "nope.wav", tmp_path / "out.wav")


# ---------------------------------------------------------------------------
# LangView and factory tests
# ---------------------------------------------------------------------------


def test_lang_view_delegates_with_matching_language() -> None:
    fake = _FakeCloneEngine(sample_rate=24000)
    nl_view: TTSEngine = LangView(fake, "nl")
    en_view: TTSEngine = LangView(fake, "en")

    assert nl_view.sample_rate == 24000
    assert en_view.sample_rate == 24000

    pcm_nl = nl_view.synthesize("Hallo wereld")
    pcm_en = en_view.synthesize("Docker container")

    assert fake.calls == [("Hallo wereld", "nl"), ("Docker container", "en")]
    assert pcm_nl.dtype == np.float32 and pcm_nl.size > 0
    assert pcm_en.dtype == np.float32 and pcm_en.size > 0


def test_lang_view_works_with_bilingual_tts() -> None:
    fake = _FakeCloneEngine(sample_rate=24000)
    glossary = Glossary(["Docker", "container"], use_frequency=False)
    bilingual = BilingualTTS(LangView(fake, "nl"), LangView(fake, "en"), glossary, tagger=None)

    pcm = bilingual.synthesize("Met Docker draai je een container.")

    assert pcm.dtype == np.float32
    assert pcm.size > 0
    assert float(np.max(np.abs(pcm))) <= 1.0
    langs = [lang for _, lang in fake.calls]
    assert "nl" in langs and "en" in langs


def test_make_clone_engine_lazy_construction(tmp_path: Path) -> None:
    ref = tmp_path / "ref.wav"
    assert isinstance(make_clone_engine("xtts", ref, device="cpu"), XTTSClone)
    assert isinstance(make_clone_engine("chatterbox", ref, device="cpu"), ChatterboxClone)
    with pytest.raises(ValueError):
        make_clone_engine("unknown", ref)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Slow real-model tests (skipped when optional engine package is not installed)
# ---------------------------------------------------------------------------


def _ensure_test_reference(tmp_path: Path) -> Path:
    if DEV_REFERENCE_WAV.is_file():
        return DEV_REFERENCE_WAV
    # Fallback synthetic 3 s reference WAV if dev_reference.wav has not been generated yet.
    sr = 24000
    t = np.arange(3 * sr, dtype=np.float32) / float(sr)
    pcm = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    ref = tmp_path / "synthetic_ref.wav"
    wavfile.write(ref, sr, np.round(pcm * 32767.0).astype(np.int16))
    return ref


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("TTS") is None, reason="coqui-tts extra not installed")
def test_xtts_clone_synthesizes_dutch(tmp_path: Path) -> None:
    ref = prepare_reference(_ensure_test_reference(tmp_path), tmp_path / "ref_24k.wav")
    engine = XTTSClone(reference_wav=ref, device="cuda")
    engine.warmup()

    audio = engine.synthesize_lang("Goeiemorgen allemaal, we testen XTTS.", "nl")

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.size > 0
    assert float(np.max(np.abs(audio))) <= 1.0


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("chatterbox") is None,
    reason="chatterbox-tts not installed",
)
def test_chatterbox_clone_synthesizes_dutch(tmp_path: Path) -> None:
    ref = prepare_reference(_ensure_test_reference(tmp_path), tmp_path / "ref_24k.wav")
    engine = ChatterboxClone(reference_wav=ref, device="cuda")
    engine.warmup()

    audio = engine.synthesize_lang("Goeiemorgen allemaal, we testen Chatterbox.", "nl")

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.size > 0
    assert float(np.max(np.abs(audio))) <= 1.0
