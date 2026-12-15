"""Torch-free Silero VAD v6 voice activity detector backed by ONNX Runtime."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from reachy_assistant.voice.models import MODELS_DIR, SILERO_VAD_URL, ensure_file

_SAMPLE_RATE = 16000
_CONTEXT_SAMPLES = 64
_STATE_SHAPE = (2, 1, 128)


class SileroVAD:
    """Streaming Silero VAD v6 wrapper for mono 16 kHz float32 audio frames."""

    frame_samples: int = 512

    def __init__(self, model_path: Path | None = None, *, session: Any | None = None) -> None:
        self._lock = threading.Lock()
        if session is not None:
            self._session: Any = session
        else:
            resolved = model_path if model_path is not None else MODELS_DIR / "silero_vad_v6.onnx"
            ensure_file(SILERO_VAD_URL, resolved)
            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(resolved),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )

        self._sr = np.array(_SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros(_CONTEXT_SAMPLES, dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        """Return speech probability in [0, 1] for one 512-sample 16 kHz float32 frame."""
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.frame_samples:
            raise ValueError(
                f"Expected 1-D frame of {self.frame_samples} float32 samples, got shape {arr.shape}"
            )

        with self._lock:
            window = np.concatenate((self._context, arr), axis=0)
            inputs = {
                "input": window[np.newaxis, :],
                "state": self._state,
                "sr": self._sr,
            }
            outputs = self._session.run(["output", "stateN"], inputs)
            prob = float(np.asarray(outputs[0]).reshape(-1)[0])
            self._state = np.asarray(outputs[1], dtype=np.float32)
            self._context = window[-_CONTEXT_SAMPLES:].copy()
            return prob

    def reset(self) -> None:
        """Reset recurrent hidden state and 64-sample lookback context."""
        with self._lock:
            self._state = np.zeros(_STATE_SHAPE, dtype=np.float32)
            self._context = np.zeros(_CONTEXT_SAMPLES, dtype=np.float32)
