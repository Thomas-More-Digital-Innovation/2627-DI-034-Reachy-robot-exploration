"""Supertonic 3 TTS server on the GPU (OpenAI-compatible POST /v1/audio/speech, plus /v1/tts).

Extra endpoint POST /v1/segments: the nl/en pieces of one mixed sentence in one request. Pieces of the
same language go through the model as one batch, so a sentence costs one pass per language instead of
one request per piece. Returns base64 float32 PCM per piece.

The supertonic package only uses the CPU. This wrapper makes its ONNX sessions use CUDA, with cuDNN
algorithm search off: every sentence has a different length, and re-tuning per shape makes the GPU
slower than the CPU (1.2 s -> 0.4 s per sentence on an RTX 4080).

    uv run --project code/services/supertonic python code/services/supertonic/serve.py [--port 8001]
"""

from __future__ import annotations

import argparse
import base64
import logging
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

PROVIDERS: list[Any] = [
    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
    "CPUExecutionProvider",
]

_Session = ort.InferenceSession


class _GpuSession(_Session):  # type: ignore[misc, valid-type]
    def __init__(self, path: Any, sess_options: Any = None, providers: Any = None, **kw: Any) -> None:
        opts = sess_options or ort.SessionOptions()
        opts.log_severity_level = 3  # hide the "Memcpy nodes added" warnings
        super().__init__(path, sess_options=opts, providers=PROVIDERS, **kw)


class Piece(BaseModel):
    text: str = Field(..., min_length=1)
    lang: str = "nl"


class SegmentsRequest(BaseModel):
    voice: str = "M1"
    segments: list[Piece] = Field(..., min_length=1, max_length=32)
    steps: int | None = Field(None, ge=1, le=100)
    speed: float | None = Field(None, ge=0.7, le=2.0)


def add_segments_route(app: FastAPI) -> None:
    from supertonic.config import DEFAULT_SPEED, DEFAULT_TOTAL_STEPS
    from supertonic.core import Style
    from supertonic.server.routes import _resolve_voice, _state

    @app.post("/v1/segments")
    def segments(req: SegmentsRequest, request: Request) -> dict[str, Any]:
        state = _state(request)
        tts = state.tts
        style = _resolve_voice(state, req.voice)
        steps = req.steps or DEFAULT_TOTAL_STEPS
        speed = req.speed or DEFAULT_SPEED
        out: list[str] = [""] * len(req.segments)
        by_lang: dict[str, list[int]] = {}
        for i, seg in enumerate(req.segments):
            by_lang.setdefault(seg.lang, []).append(i)
        with state.synth_lock:
            for lang, idx in by_lang.items():
                n = len(idx)
                batch_style = Style(np.repeat(style.ttl, n, axis=0), np.repeat(style.dp, n, axis=0))
                texts = [req.segments[i].text for i in idx]
                wav, dur = tts.model(texts, batch_style, steps, speed, lang)
                for row, i in enumerate(idx):
                    pcm = wav[row, : int(float(dur[row]) * tts.sample_rate)].astype("<f4")
                    out[i] = base64.b64encode(pcm.tobytes()).decode("ascii")
        return {"sample_rate": tts.sample_rate, "audio": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default="supertonic-3")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    ort.preload_dlls()  # CUDA / cuDNN from the nvidia-* wheels
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        logging.warning("CUDA not available; Supertonic runs on the CPU (about 3x slower)")
    ort.InferenceSession = _GpuSession  # type: ignore[misc]

    import uvicorn
    from supertonic.server import create_app

    app = create_app(model=args.model)
    add_segments_route(app)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
