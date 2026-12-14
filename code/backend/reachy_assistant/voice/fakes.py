"""Fake voice engines and fallback sentence chunker for development and tests."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Sequence

import numpy as np

from reachy_assistant.voice.base import ChatMessage, Transcript

_SENTENCE_SPLIT_RE = re.compile(r"([.!?])\s+")

DEFAULT_FAKE_DELTAS: tuple[str, ...] = (
    "React is een JavaScript-bibliotheek ",
    "voor het bouwen van gebruikersinterfaces. ",
    "Je maakt er herbruikbare ",
    "componenten mee.",
)


class SimpleChunker:
    """Fallback sentence chunker that splits after '.', '!' or '?' followed by whitespace."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        sentences: list[str] = []
        while True:
            match = _SENTENCE_SPLIT_RE.search(self._buf)
            if match is None:
                break
            sentence = self._buf[: match.end(1)].strip()
            self._buf = self._buf[match.end() :]
            if sentence:
                sentences.append(sentence)
        return sentences

    def flush(self) -> str | None:
        remaining = self._buf.strip()
        self._buf = ""
        return remaining or None


def clean_for_speech(text: str) -> str:
    """Trivial text cleanup for speech synthesis."""
    cleaned = re.sub(r"[*_`#]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


class FakeSTT:
    """In-process fake STTEngine returning a fixed transcript after a short delay."""

    def __init__(self, text: str = "Wat is React?", delay_s: float = 0.05) -> None:
        self.text = text
        self.delay_s = delay_s
        self.warmed_up = False

    def warmup(self) -> None:
        self.warmed_up = True

    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> Transcript:
        t0 = time.monotonic()
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        audio_s = len(pcm) / float(sample_rate) if sample_rate > 0 else 0.0
        return Transcript(
            text=self.text,
            language="nl",
            audio_s=audio_s,
            elapsed_s=time.monotonic() - t0,
        )


class FakeLLM:
    """In-process fake LLMEngine yielding configured text deltas asynchronously."""

    def __init__(
        self,
        deltas: Sequence[str] | None = None,
        delay_s: float = 0.01,
    ) -> None:
        self.deltas: list[str] = list(DEFAULT_FAKE_DELTAS if deltas is None else deltas)
        self.delay_s = delay_s
        self.last_endpoint: str | None = "fake"
        self.last_messages: list[ChatMessage] = []
        self.closed = False

    async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        self.last_messages = list(messages)
        self.closed = False
        try:
            for delta in self.deltas:
                if self.delay_s > 0:
                    await asyncio.sleep(self.delay_s)
                yield delta
        finally:
            self.closed = True


class FakeTTS:
    """In-process fake TTSEngine returning a 0.3 s 440 Hz sine wave per call."""

    def __init__(self, sample_rate: int = 22050, duration_s: float = 0.3) -> None:
        self.sample_rate = sample_rate
        self.duration_s = duration_s

    def synthesize(self, text: str) -> np.ndarray:
        del text
        num_samples = int(round(self.sample_rate * self.duration_s))
        t = np.arange(num_samples, dtype=np.float32) / float(self.sample_rate)
        return (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
