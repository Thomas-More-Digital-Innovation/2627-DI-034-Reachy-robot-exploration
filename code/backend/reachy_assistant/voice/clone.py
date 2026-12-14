"""Voice-cloning TTS engines (XTTS-v2 and Chatterbox Multilingual) and reference audio prep.

Heavy ML libraries (torch, TTS, chatterbox) are imported lazily inside the engine classes
so the rest of the backend imports cleanly without any cloning extras installed.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

Lang = Literal["nl", "en"]
CloneKind = Literal["xtts", "chatterbox"]

DEFAULT_XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_REFERENCE_SR = 24000


class CloneTTS(Protocol):
    """Multilingual voice-cloning TTS engine."""

    sample_rate: int

    def synthesize_lang(self, text: str, lang: Lang, temperature: float = 0.65) -> np.ndarray:
        """Blocking. Synthesize text in `lang`, returning float32 mono PCM in [-1, 1]."""
        ...


class LangView:
    """Adapts a CloneTTS engine to the single-language TTSEngine protocol."""

    def __init__(self, engine: CloneTTS, lang: Lang) -> None:
        self._engine = engine
        self.lang: Lang = lang
        self.sample_rate: int = engine.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        return self._engine.synthesize_lang(text, self.lang)


def _wav_to_float32_mono(data: np.ndarray) -> np.ndarray:
    """Convert any scipy.io.wavfile array (int/uint/float, mono/multi-channel) to mono float32 [-1, 1]."""
    arr = np.asarray(data)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        if info.min == 0:
            # Unsigned PCM (e.g. uint8): centered around midpoint
            mid = (info.max + 1) / 2.0
            pcm = (arr.astype(np.float32) - mid) / mid
        else:
            pcm = arr.astype(np.float32) / float(max(abs(info.min), info.max))
    else:
        pcm = arr.astype(np.float32, copy=False)

    if pcm.ndim > 1:
        pcm = pcm.mean(axis=-1, dtype=np.float32)
    return np.asarray(pcm, dtype=np.float32).reshape(-1)


def prepare_reference(
    src: Path,
    dst: Path,
    *,
    target_sr: int = DEFAULT_REFERENCE_SR,
    peak: float = 0.95,
    silence_threshold: float = 0.01,
    keep_s: float = 0.05,
) -> Path:
    """Prepare a reference WAV for voice cloning.

    Converts any WAV to mono at `target_sr` (default 24000 Hz, works cleanly for both XTTS-v2
    and Chatterbox), trims leading/trailing silence, peak-normalizes to `peak` (<= 1.0),
    writes 16-bit PCM WAV to `dst`, and returns `dst`.
    """
    src_path = Path(src)
    dst_path = Path(dst)
    if not src_path.is_file():
        raise FileNotFoundError(f"Reference WAV not found: {src_path}")
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")
    if not (0.0 < peak <= 1.0):
        raise ValueError(f"peak must be in (0, 1], got {peak}")

    src_sr, raw = wavfile.read(src_path)
    pcm = _wav_to_float32_mono(raw)

    if src_sr != target_sr and pcm.size > 0:
        g = math.gcd(int(src_sr), int(target_sr))
        pcm = np.asarray(resample_poly(pcm, target_sr // g, src_sr // g), dtype=np.float32)

    # Trim leading/trailing near-silence while keeping a short margin around speech.
    if pcm.size > 0:
        loud = np.flatnonzero(np.abs(pcm) > silence_threshold)
        if loud.size > 0:
            keep = int(keep_s * target_sr)
            start = max(0, int(loud[0]) - keep)
            end = min(pcm.size, int(loud[-1]) + keep + 1)
            pcm = pcm[start:end]

    max_amp = float(np.max(np.abs(pcm))) if pcm.size > 0 else 0.0
    if max_amp > 0.0:
        pcm = pcm * (peak / max_amp)
    pcm = np.clip(pcm, -1.0, 1.0)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pcm_i16 = np.round(pcm * 32767.0).astype(np.int16)
    wavfile.write(dst_path, target_sr, pcm_i16)
    return dst_path


def _resolve_torch_device(requested: str) -> str:
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested (%s) but unavailable; falling back to cpu", requested)
        return "cpu"
    return requested


class XTTSClone:
    """Coqui XTTS-v2 multilingual voice-cloning engine with cached speaker latents."""

    def __init__(
        self,
        reference_wav: Path,
        device: str = "cuda",
        model_name: str = DEFAULT_XTTS_MODEL,
    ) -> None:
        self.reference_wav = Path(reference_wav)
        self.device = device
        self.model_name = model_name
        self.sample_rate: int = 24000

        self._tts: Any = None
        self._model: Any = None
        self._gpt_cond_latent: Any = None
        self._speaker_embedding: Any = None
        self._lock = threading.RLock()  # XTTS is not thread-safe (say + turn may overlap)

    def load(self) -> None:
        """Load XTTS-v2 weights and precompute reference speaker conditioning latents once."""
        if self._model is not None:
            return
        if not self.reference_wav.is_file():
            raise FileNotFoundError(f"Reference WAV not found: {self.reference_wav}")

        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise ImportError(
                "coqui-tts is required for XTTSClone. Install with: uv sync --extra xtts"
            ) from exc

        resolved = _resolve_torch_device(self.device)
        self.device = resolved

        tts = TTS(self.model_name).to(resolved)
        model = tts.synthesizer.tts_model
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=str(self.reference_wav)
        )

        self._tts = tts
        self._model = model
        self._gpt_cond_latent = gpt_cond_latent
        self._speaker_embedding = speaker_embedding
        self.sample_rate = int(model.config.audio.output_sample_rate)
        logger.info(
            "Loaded XTTS-v2 on %s (sr=%d, ref=%s)",
            self.device,
            self.sample_rate,
            self.reference_wav,
        )

    def warmup(self) -> None:
        """Load model + speaker latents and run one short synthesis to warm CUDA kernels."""
        self.load()
        _ = self.synthesize_lang("Hallo.", "nl")

    def set_reference(self, reference_wav: Path) -> None:
        """Switch to a new voice recording (recomputes the speaker latents; model stays loaded)."""
        with self._lock:
            self.reference_wav = Path(reference_wav)
            if self._model is not None:
                gpt, spk = self._model.get_conditioning_latents(audio_path=str(self.reference_wav))
                self._gpt_cond_latent, self._speaker_embedding = gpt, spk
                logger.info("XTTS voice reference updated: %s", self.reference_wav)

    def synthesize_lang(self, text: str, lang: Lang, temperature: float = 0.65) -> np.ndarray:
        """Synthesize `text` in `lang` ("nl" or "en") using precomputed speaker latents."""
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(0, dtype=np.float32)
        if lang not in ("nl", "en"):
            raise ValueError(f"Unsupported language: {lang!r} (expected 'nl' or 'en')")

        with self._lock:
            self.load()
            out = self._model.inference(
                text=cleaned,
                language=lang,
                gpt_cond_latent=self._gpt_cond_latent,
                speaker_embedding=self._speaker_embedding,
                temperature=temperature,
                top_p=0.75,
                repetition_penalty=8.0,
                enable_text_splitting=len(cleaned) > 200,
            )
        wav = np.asarray(out["wav"], dtype=np.float32).reshape(-1)
        np.clip(wav, -1.0, 1.0, out=wav)
        return wav


def _patch_chatterbox_alignment_analyzer() -> None:
    """Guard AlignmentStreamAnalyzer.step against IndexError on short segments (<= 5 tokens).

    Upstream chatterbox-tts slices `A[completed_at:, :-5].max(dim=1)` without checking `S > 5`,
    which crashes on short single-word segments like "In" or "API" from BilingualTTS.
    """
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer

    if getattr(AlignmentStreamAnalyzer.step, "_reachy_short_text_patched", False):
        return

    orig_step = AlignmentStreamAnalyzer.step

    def _safe_step(self: Any, logits: Any, next_token: Any = None) -> Any:
        i, j = self.text_tokens_slice
        if j - i > 5:
            return orig_step(self, logits, next_token=next_token)

        import torch

        if next_token is not None:
            token_id = (
                next_token.item()
                if isinstance(next_token, torch.Tensor) and next_token.numel() == 1
                else next_token.view(-1)[0].item()
                if isinstance(next_token, torch.Tensor)
                else next_token
            )
            self.generated_tokens.append(token_id)
            if len(self.generated_tokens) > 8:
                self.generated_tokens = self.generated_tokens[-8:]

        token_repetition = len(self.generated_tokens) >= 3 and len(set(self.generated_tokens[-2:])) == 1
        if token_repetition or self.curr_frame_pos >= 150:
            logits = -(2**15) * torch.ones_like(logits)
            logits[..., self.eos_idx] = 2**15

        self.curr_frame_pos += 1
        return logits

    _safe_step._reachy_short_text_patched = True  # type: ignore[attr-defined]
    AlignmentStreamAnalyzer.step = _safe_step


class ChatterboxClone:
    """Chatterbox Multilingual voice-cloning engine with cached speaker conditionals."""

    def __init__(self, reference_wav: Path, device: str = "cuda") -> None:
        self.reference_wav = Path(reference_wav)
        self.device = device
        self.sample_rate: int = 24000
        self._model: Any = None

    def load(self) -> None:
        """Load Chatterbox Multilingual weights and prepare reference speaker conditionals once."""
        if self._model is not None:
            return
        if not self.reference_wav.is_file():
            raise FileNotFoundError(f"Reference WAV not found: {self.reference_wav}")

        try:
            import perth
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        except ImportError as exc:
            raise ImportError(
                "chatterbox-tts is required for ChatterboxClone. "
                "Install it in a dedicated Python 3.12 venv (chatterbox-tts + setuptools<81)."
            ) from exc

        # resemble-perth sets PerthImplicitWatermarker=None when setuptools>=81 removes pkg_resources.
        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            logger.warning(
                "perth.PerthImplicitWatermarker unavailable (pin setuptools<81 to enable); "
                "falling back to DummyWatermarker"
            )
            perth.PerthImplicitWatermarker = perth.DummyWatermarker

        _patch_chatterbox_alignment_analyzer()

        resolved = _resolve_torch_device(self.device)
        self.device = resolved

        model = ChatterboxMultilingualTTS.from_pretrained(device=resolved)
        model.prepare_conditionals(str(self.reference_wav))

        self._model = model
        self.sample_rate = int(model.sr)
        logger.info(
            "Loaded ChatterboxMultilingualTTS on %s (sr=%d, ref=%s)",
            self.device,
            self.sample_rate,
            self.reference_wav,
        )

    def warmup(self) -> None:
        """Load model + speaker conditionals and run one short synthesis to warm CUDA kernels."""
        self.load()
        _ = self.synthesize_lang("Hallo.", "nl")

    def synthesize_lang(self, text: str, lang: Lang, temperature: float = 0.65) -> np.ndarray:
        """Synthesize `text` in `lang` ("nl" or "en") using precomputed speaker conditionals."""
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(0, dtype=np.float32)
        if lang not in ("nl", "en"):
            raise ValueError(f"Unsupported language: {lang!r} (expected 'nl' or 'en')")

        self.load()
        wav_tensor = self._model.generate(cleaned, language_id=lang)
        wav = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
        wav = np.array(wav, dtype=np.float32, copy=True)
        np.clip(wav, -1.0, 1.0, out=wav)
        return wav


def make_clone_engine(kind: CloneKind, reference_wav: Path, device: str = "cuda") -> CloneTTS:
    """Create a voice-cloning TTS engine by name (lazy imports; weights load on load/warmup/synth)."""
    if kind == "xtts":
        return XTTSClone(reference_wav=reference_wav, device=device)
    if kind == "chatterbox":
        return ChatterboxClone(reference_wav=reference_wav, device=device)
    raise ValueError(f"Unknown clone engine kind: {kind!r} (expected 'xtts' or 'chatterbox')")
