"""Torch-free Smart Turn v3.2 end-of-turn detector backed by ONNX Runtime."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from reachy_assistant.voice._whisper_features import compute_whisper_log_mel_features
from reachy_assistant.voice.models import MODELS_DIR, SMART_TURN_URL, ensure_file

_SAMPLE_RATE = 16000
_MAX_SECONDS = 8
_MAX_SAMPLES = _SAMPLE_RATE * _MAX_SECONDS


def _truncate_or_left_pad(audio: np.ndarray) -> np.ndarray:
    """Keep the trailing 8 s of audio, or left-pad with zeros up to 8 s."""
    if audio.shape[0] > _MAX_SAMPLES:
        return audio[-_MAX_SAMPLES:]
    if audio.shape[0] < _MAX_SAMPLES:
        padding = _MAX_SAMPLES - audio.shape[0]
        return np.pad(audio, (padding, 0), mode="constant", constant_values=0.0)
    return audio


class SmartTurn:
    """CPU Smart Turn v3.2 endpointing classifier for mono 16 kHz float32 audio."""

    def __init__(
        self,
        model_path: Path | None = None,
        threads: int = 2,
        *,
        session: Any | None = None,
    ) -> None:
        self._lock = threading.Lock()
        if session is not None:
            self._session: Any = session
        else:
            resolved = model_path if model_path is not None else MODELS_DIR / "smart-turn-v3.2-cpu.onnx"
            ensure_file(SMART_TURN_URL, resolved)
            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.inter_op_num_threads = 1
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(resolved),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )

    def completion_probability(self, pcm: np.ndarray) -> float:
        """Estimate turn-completion probability in [0, 1] for mono 16 kHz float32 PCM."""
        audio = np.asarray(pcm, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"Expected 1-D mono PCM audio, got shape {audio.shape}")
        if audio.size == 0:
            return 0.0

        prepared = _truncate_or_left_pad(audio)
        log_mel = compute_whisper_log_mel_features(prepared, do_normalize=True)
        input_features = np.expand_dims(log_mel, axis=0)

        with self._lock:
            outputs = self._session.run(["logits"], {"input_features": input_features})
        return float(np.asarray(outputs[0]).reshape(-1)[0])

    def warmup(self) -> None:
        """Run one inference on 1 second of silence to warm ONNX Runtime kernels."""
        self.completion_probability(np.zeros(_SAMPLE_RATE, dtype=np.float32))
