"""Shared voice interfaces (Phase 2). Engines implement these; the pipeline only uses these."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

import numpy as np
from pydantic import BaseModel


class Transcript(BaseModel):
    text: str
    language: str | None = None
    audio_s: float = 0.0  # length of the input audio
    elapsed_s: float = 0.0  # processing time


class STTEngine(Protocol):
    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> Transcript:
        """Blocking. pcm: float32 mono in [-1, 1]. Called from a worker thread."""
        ...


class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMEngine(Protocol):
    def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Async generator of text deltas (thinking disabled). Cancel by closing the generator
        / cancelling the task; must not leave the HTTP request running."""
        ...


class TTSEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray:
        """Blocking. Returns float32 mono at self.sample_rate. Called from a worker thread."""
        ...
