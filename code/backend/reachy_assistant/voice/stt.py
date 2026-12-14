"""faster-whisper STT engine with pip-installed CUDA library preloading and CPU fallback."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.signal import resample_poly

from reachy_assistant.config import STTConfig
from reachy_assistant.voice.base import Transcript

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
_CUDA_LIB_PACKAGES = ("nvidia.cublas", "nvidia.cudnn")
_PRELOADED_HANDLES: list[ctypes.CDLL] = []
_CUDA_LIBS_PRELOADED = False


def _preload_cuda_libs() -> None:
    """Preload cuBLAS 12 and cuDNN 9 .so files from pip packages before importing faster_whisper."""
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED:
        return
    _CUDA_LIBS_PRELOADED = True

    so_files: list[Path] = []
    for pkg_name in _CUDA_LIB_PACKAGES:
        spec = importlib.util.find_spec(pkg_name)
        if spec is None or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            lib_dir = Path(loc) / "lib"
            if lib_dir.is_dir():
                so_files.extend(sorted(lib_dir.glob("*.so*")))

    if not so_files:
        return

    # Multi-pass loading handles intra-package shared library dependencies (e.g. libcublasLt -> libcublas).
    pending = [p for p in so_files if p.is_file()]
    while pending:
        next_pending: list[Path] = []
        for so_path in pending:
            try:
                handle = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                _PRELOADED_HANDLES.append(handle)
            except OSError:
                next_pending.append(so_path)
        if len(next_pending) == len(pending):
            logger.debug(
                "Could not preload some CUDA libraries: %s",
                [p.name for p in next_pending],
            )
            break
        pending = next_pending


def _looks_like_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in ("cuda", "cudnn", "cublas", "gpu", "driver"))


class WhisperSTT:
    """Implements STTEngine using faster-whisper."""

    def __init__(self, cfg: STTConfig) -> None:
        self._cfg = cfg
        self._model: WhisperModel | None = None
        self.device: str = cfg.device
        self.compute_type: str = cfg.compute_type

    def _load_model(self, device: str, compute_type: str) -> WhisperModel:
        if device == "cuda":
            _preload_cuda_libs()
        from faster_whisper import WhisperModel

        return WhisperModel(self._cfg.model, device=device, compute_type=compute_type)

    def _ensure_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model

        if self._cfg.device == "cuda":
            try:
                self._model = self._load_model("cuda", self._cfg.compute_type)
                self.device = "cuda"
                self.compute_type = self._cfg.compute_type
                logger.info(
                    "Loaded WhisperModel %s on cuda (compute_type=%s)",
                    self._cfg.model,
                    self._cfg.compute_type,
                )
                return self._model
            except Exception as exc:
                logger.warning(
                    "CUDA init failed for WhisperModel %s (%s); falling back to cpu/int8",
                    self._cfg.model,
                    exc,
                )
                self._model = self._load_model("cpu", "int8")
                self.device = "cpu"
                self.compute_type = "int8"
                return self._model

        self._model = self._load_model(self._cfg.device, self._cfg.compute_type)
        self.device = self._cfg.device
        self.compute_type = self._cfg.compute_type
        logger.info(
            "Loaded WhisperModel %s on %s (compute_type=%s)",
            self._cfg.model,
            self.device,
            self.compute_type,
        )
        return self._model

    def _fallback_to_cpu(self, exc: Exception) -> WhisperModel:
        logger.warning(
            "CUDA runtime error for WhisperModel %s (%s); falling back to cpu/int8",
            self._cfg.model,
            exc,
        )
        self._model = self._load_model("cpu", "int8")
        self.device = "cpu"
        self.compute_type = "int8"
        return self._model

    def _run_model(self, audio: np.ndarray, *, vad_filter: bool) -> tuple[str, str | None]:
        model = self._ensure_model()
        kwargs: dict[str, Any] = {
            "language": self._cfg.language,
            "initial_prompt": self._cfg.initial_prompt or None,
            "beam_size": 1,
            "vad_filter": vad_filter,
            "condition_on_previous_text": False,
        }
        try:
            segments, info = model.transcribe(audio, **kwargs)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            return text, getattr(info, "language", None)
        except Exception as exc:
            if self.device != "cuda" or not _looks_like_cuda_error(exc):
                raise
            model = self._fallback_to_cpu(exc)
            segments, info = model.transcribe(audio, **kwargs)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            return text, getattr(info, "language", None)

    def warmup(self) -> None:
        """Load the model and transcribe 0.5 s of silence to warm kernels and VAD."""
        silence = np.zeros(TARGET_SAMPLE_RATE // 2, dtype=np.float32)
        self._ensure_model()
        # Run once without VAD so GPU encoder/decoder kernels are warmed up, then once through transcribe.
        self._run_model(silence, vad_filter=False)
        self.transcribe(silence, sample_rate=TARGET_SAMPLE_RATE)

    def transcribe(self, pcm: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> Transcript:
        """Transcribe mono float32 PCM audio (resampling to 16 kHz if needed)."""
        t0 = time.perf_counter()
        audio = np.asarray(pcm, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1, dtype=np.float32)
        audio_s = len(audio) / float(sample_rate) if sample_rate > 0 else 0.0

        if audio.size == 0:
            return Transcript(
                text="",
                language=self._cfg.language,
                audio_s=audio_s,
                elapsed_s=time.perf_counter() - t0,
            )

        if sample_rate != TARGET_SAMPLE_RATE:
            gcd = math.gcd(TARGET_SAMPLE_RATE, sample_rate)
            up = TARGET_SAMPLE_RATE // gcd
            down = sample_rate // gcd
            audio = resample_poly(audio, up, down).astype(np.float32, copy=False)

        text, detected_lang = self._run_model(audio, vad_filter=True)
        elapsed_s = time.perf_counter() - t0
        return Transcript(
            text=text,
            language=detected_lang or self._cfg.language,
            audio_s=audio_s,
            elapsed_s=elapsed_s,
        )
