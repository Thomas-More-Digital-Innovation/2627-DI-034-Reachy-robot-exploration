"""Streaming DeepFilterNet3 noise suppressor via the official Rust C API (ctypes)."""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.signal import firwin, lfilter

from reachy_assistant.config import REPO_ROOT

logger = logging.getLogger(__name__)

DEFAULT_DIR = REPO_ROOT / "code" / ".models" / "deepfilter"
DEFAULT_LIB_NAME = "libdf.so"
DEFAULT_MODEL_NAME = "DeepFilterNet3_onnx.tar.gz"
BUILD_SCRIPT_HINT = "code/scripts/build-deepfilter.sh"

INPUT_SAMPLE_RATE = 16000
MODEL_SAMPLE_RATE = 48000
RESAMPLE_RATIO = MODEL_SAMPLE_RATE // INPUT_SAMPLE_RATE  # 3
DEFAULT_FRAME_LEN = 480  # 10 ms at 48 kHz

# Causal linear-phase FIR low-pass filter for stateful 16 kHz <-> 48 kHz resampling.
# Mirrors scipy.signal.resample_poly's default Kaiser(beta=5.0) design for ratio 3:
# 61 taps -> exact group delay of 30 samples at 48 kHz (10 samples at 16 kHz) per direction.
_FIR_HALF_LEN = 10 * RESAMPLE_RATIO  # 30 samples @ 48 kHz
_FIR_NUMTAPS = 2 * _FIR_HALF_LEN + 1  # 61 taps
_FIR_KAISER_BETA = 5.0
_RESAMPLE_DELAY_16K = (2 * _FIR_HALF_LEN) // RESAMPLE_RATIO  # 20 samples @ 16 kHz (1.25 ms)

# DeepFilterNet3 algorithmic delay: 10 ms STFT overlap-add + 20 ms conv lookahead ≈ 30 ms.
_MODEL_ALGO_DELAY_16K = 480  # 30 ms at 16 kHz

# Module-level immutable FIR prototypes (float64 for high-precision stateful filtering).
_DOWN_TAPS: np.ndarray = firwin(_FIR_NUMTAPS, 1.0 / RESAMPLE_RATIO, window=("kaiser", _FIR_KAISER_BETA))
_UP_TAPS: np.ndarray = _DOWN_TAPS * float(RESAMPLE_RATIO)
_FIR_DENOM: np.ndarray = np.array([1.0], dtype=np.float64)


class Denoiser(Protocol):
    """Common interface for streaming 16 kHz mono float32 noise suppressors."""

    def process(self, chunk: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...

    @property
    def delay_samples(self) -> int: ...


class _StatefulResampler3x:
    """Stateful causal x3 upsampler and /3 decimator with continuous FIR filter memory."""

    def __init__(self) -> None:
        self._zi_up: np.ndarray = np.zeros(_FIR_NUMTAPS - 1, dtype=np.float64)
        self._zi_down: np.ndarray = np.zeros(_FIR_NUMTAPS - 1, dtype=np.float64)

    def reset(self) -> None:
        self._zi_up.fill(0.0)
        self._zi_down.fill(0.0)

    def upsample(self, x16: np.ndarray) -> np.ndarray:
        """Upsample 1D 16 kHz audio by 3x to 48 kHz float32, preserving filter state."""
        n = x16.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        stuffed = np.zeros(n * RESAMPLE_RATIO, dtype=np.float64)
        stuffed[::RESAMPLE_RATIO] = x16
        y48, self._zi_up = lfilter(_UP_TAPS, _FIR_DENOM, stuffed, zi=self._zi_up)
        return np.asarray(y48, dtype=np.float32)

    def downsample(self, x48: np.ndarray) -> np.ndarray:
        """Downsample 1D 48 kHz audio (length multiple of 3) by /3 to 16 kHz float32."""
        n48 = x48.shape[0]
        if n48 == 0:
            return np.empty(0, dtype=np.float32)
        if n48 % RESAMPLE_RATIO != 0:
            raise ValueError(f"Expected 48 kHz chunk length divisible by {RESAMPLE_RATIO}, got {n48}")
        y48, self._zi_down = lfilter(
            _DOWN_TAPS,
            _FIR_DENOM,
            x48.astype(np.float64, copy=False),
            zi=self._zi_down,
        )
        return np.asarray(y48[::RESAMPLE_RATIO], dtype=np.float32)


def _bind_capi(lib: ctypes.CDLL) -> bool:
    """Configure ctypes argtypes/restype on libdf.so. Returns True if df_create takes log_level."""
    has_log_level = hasattr(lib, "df_next_log_msg")
    if has_log_level:
        lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
    else:
        lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float]
    lib.df_create.restype = ctypes.c_void_p

    lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
    lib.df_get_frame_length.restype = ctypes.c_size_t

    lib.df_process_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.df_process_frame.restype = ctypes.c_float

    lib.df_free.argtypes = [ctypes.c_void_p]
    lib.df_free.restype = None
    return has_log_level


class DeepFilterDenoiser:
    """Streaming DeepFilterNet3 denoiser for 16 kHz mono float32 audio chunks.

    Internally resamples 16 kHz -> 48 kHz using a stateful FIR filter, buffers into
    fixed-size native frames (480 samples / 10 ms), runs `df_process_frame`, and
    decimates back to 16 kHz. Output length always equals input length with a fixed
    streaming latency (pre-filled zeros on init/reset).
    """

    def __init__(
        self,
        atten_lim_db: float = 100.0,
        lib_path: Path | None = None,
        model_path: Path | None = None,
        *,
        _frame_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        _frame_len: int = DEFAULT_FRAME_LEN,
    ) -> None:
        # Initialize teardown-critical fields first so __del__ is always safe.
        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._state: int | None = None
        self._closed = False
        self._has_log_level = False

        self._atten_lim_db = float(atten_lim_db)
        self._lib_path = Path(lib_path) if lib_path is not None else DEFAULT_DIR / DEFAULT_LIB_NAME
        self._model_path = Path(model_path) if model_path is not None else DEFAULT_DIR / DEFAULT_MODEL_NAME
        self._frame_fn = _frame_fn

        if _frame_fn is None:
            if not self._lib_path.is_file():
                raise FileNotFoundError(
                    f"DeepFilterNet native library not found at {self._lib_path}. "
                    f"Run {BUILD_SCRIPT_HINT} to build it."
                )
            if not self._model_path.is_file():
                raise FileNotFoundError(
                    f"DeepFilterNet model archive not found at {self._model_path}. "
                    f"Run {BUILD_SCRIPT_HINT} to download it."
                )
            try:
                lib = ctypes.CDLL(str(self._lib_path))
                self._has_log_level = _bind_capi(lib)
            except (OSError, AttributeError) as exc:
                raise OSError(
                    f"Failed to load DeepFilterNet C API from {self._lib_path}: {exc}. "
                    f"Rebuild it with {BUILD_SCRIPT_HINT}."
                ) from exc
            self._lib = lib
            self._state = self._create_native_state()
            frame_len = int(self._lib.df_get_frame_length(self._state))
            if frame_len <= 0:
                self._free_native_state()
                raise OSError(f"Invalid DeepFilterNet frame length: {frame_len}")
            self._frame_len = frame_len
            self._model_delay_16k = _MODEL_ALGO_DELAY_16K
        else:
            if _frame_len <= 0:
                raise ValueError(f"_frame_len must be positive, got {_frame_len}")
            self._frame_len = _frame_len
            self._model_delay_16k = 0

        self._resampler = _StatefulResampler3x()
        self._frame_in = np.empty(self._frame_len, dtype=np.float32)
        self._frame_out = np.empty(self._frame_len, dtype=np.float32)
        self._in_buf = np.empty(0, dtype=np.float32)
        # Pre-fill one frame of zeros so output length == input length with exact constant latency,
        # independent of how the input stream is chunked.
        self._out_buf = np.zeros(self._frame_len, dtype=np.float32)

    def _create_native_state(self) -> int:
        assert self._lib is not None
        model_bytes = str(self._model_path).encode("utf-8")
        if self._has_log_level:
            ptr = self._lib.df_create(model_bytes, ctypes.c_float(self._atten_lim_db), None)
        else:
            ptr = self._lib.df_create(model_bytes, ctypes.c_float(self._atten_lim_db))
        if not ptr:
            raise OSError(
                f"df_create failed for model {self._model_path}. "
                f"Re-run {BUILD_SCRIPT_HINT} to verify the library and model archive."
            )
        return int(ptr)

    def _free_native_state(self) -> None:
        if self._state is not None and self._lib is not None:
            self._lib.df_free(self._state)
            self._state = None

    def _run_frame(self, frame: np.ndarray) -> np.ndarray:
        if self._frame_fn is not None:
            out = np.asarray(self._frame_fn(frame), dtype=np.float32)
            if out.shape != (self._frame_len,):
                raise ValueError(
                    f"Injected _frame_fn returned shape {out.shape}, expected ({self._frame_len},)"
                )
            return out

        assert self._lib is not None and self._state is not None
        np.copyto(self._frame_in, frame)
        in_ptr = self._frame_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_ptr = self._frame_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._lib.df_process_frame(self._state, in_ptr, out_ptr)
        return self._frame_out.copy()

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Denoise a 1D float32 mono 16 kHz chunk; returns float32 array of identical length."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono float32 audio array, got shape {arr.shape}")
        if arr.size == 0:
            return np.empty(0, dtype=np.float32)

        with self._lock:
            if self._closed:
                raise RuntimeError("DeepFilterDenoiser is closed")

            up = self._resampler.upsample(arr)
            n48 = up.shape[0]
            combined = np.concatenate((self._in_buf, up)) if self._in_buf.size else up

            n_frames = combined.shape[0] // self._frame_len
            consumed = n_frames * self._frame_len
            self._in_buf = combined[consumed:].copy()

            if n_frames > 0:
                frames_out = [
                    self._run_frame(combined[i * self._frame_len : (i + 1) * self._frame_len])
                    for i in range(n_frames)
                ]
                out_combined = np.concatenate([self._out_buf, *frames_out])
            else:
                out_combined = self._out_buf

            y48 = out_combined[:n48]
            self._out_buf = out_combined[n48:].copy()
            return self._resampler.downsample(y48)

    def reset(self) -> None:
        """Reset native DeepFilterNet state, resampler filter memory, and framing buffers."""
        with self._lock:
            if self._closed:
                raise RuntimeError("DeepFilterDenoiser is closed")
            if self._frame_fn is None:
                self._free_native_state()
                self._state = self._create_native_state()
            self._resampler.reset()
            self._in_buf = np.empty(0, dtype=np.float32)
            self._out_buf = np.zeros(self._frame_len, dtype=np.float32)

    def close(self) -> None:
        """Release the native DeepFilterNet state. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._free_native_state()
            self._closed = True

    def __enter__(self) -> DeepFilterDenoiser:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def delay_samples(self) -> int:
        """Estimated total latency in 16 kHz samples (frame buffer + resampling + model)."""
        frame_delay_16k = self._frame_len // RESAMPLE_RATIO
        return frame_delay_16k + _RESAMPLE_DELAY_16K + self._model_delay_16k


class NullDenoiser:
    """Passthrough denoiser matching DeepFilterDenoiser's API with zero latency."""

    def process(self, chunk: np.ndarray) -> np.ndarray:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono float32 audio array, got shape {arr.shape}")
        return np.array(arr, dtype=np.float32, copy=True)

    def reset(self) -> None:
        return None

    def close(self) -> None:
        return None

    def __enter__(self) -> NullDenoiser:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def delay_samples(self) -> int:
        return 0


def load_denoiser(
    enabled: bool,
    atten_lim_db: float = 100.0,
    *,
    lib_path: Path | None = None,
    model_path: Path | None = None,
) -> DeepFilterDenoiser | NullDenoiser:
    """Load DeepFilterDenoiser if enabled and available, otherwise fall back to NullDenoiser."""
    if not enabled:
        return NullDenoiser()
    try:
        return DeepFilterDenoiser(atten_lim_db=atten_lim_db, lib_path=lib_path, model_path=model_path)
    except Exception as exc:
        logger.warning("DeepFilterNet denoiser unavailable (%s); falling back to NullDenoiser", exc)
        return NullDenoiser()
