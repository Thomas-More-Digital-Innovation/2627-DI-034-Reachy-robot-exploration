"""Hands-free turn-detection state machine (denoiser -> VAD -> smart turn)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Protocol

import numpy as np

SAMPLE_RATE = 16000


class Denoiser(Protocol):
    """Stateful streaming audio denoiser at 16 kHz mono float32."""

    def process(self, chunk: np.ndarray) -> np.ndarray: ...
    def reset(self) -> None: ...


class VoiceActivity(Protocol):
    """Fixed-frame voice activity detector at 16 kHz mono float32."""

    frame_samples: int

    def probability(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class TurnModel(Protocol):
    """End-of-turn classifier scoring the full denoised turn audio."""

    def completion_probability(self, pcm: np.ndarray) -> float: ...


@dataclass
class ListenParams:
    vad_threshold: float = 0.5  # frame counts as speech at >= this
    vad_neg_threshold: float = 0.35  # frame counts as silence at < this (between = keeps previous kind)
    min_speech_ms: int = 200  # consecutive speech needed to start a turn
    pre_roll_ms: int = 300  # audio kept from before the speech start
    silence_ms: int = 250  # trailing silence before asking the turn model
    turn_threshold: float = 0.5  # turn model prob >= this ends the turn
    max_silence_ms: int = 2000  # trailing silence that always ends the turn
    max_turn_s: float = 30.0  # turn length that always ends the turn


@dataclass
class SpeechStarted:
    pass


@dataclass
class TurnEnded:
    pcm: np.ndarray  # the turn audio after the denoiser (== raw if no denoiser), pre-roll included
    raw: np.ndarray  # same span, before the denoiser
    reason: Literal["smart_turn", "silence", "max_length"]
    probability: float | None  # last turn-model probability, None if never asked


ListenEvent = SpeechStarted | TurnEnded


def _ms_to_frames(ms: int, frame_samples: int) -> int:
    if ms <= 0:
        return 0
    num = ms * SAMPLE_RATE
    den = 1000 * frame_samples
    return (num + den - 1) // den


def _s_to_frames(seconds: float, frame_samples: int) -> int:
    if seconds <= 0:
        return 0
    return math.ceil(Fraction(str(seconds)) * SAMPLE_RATE / frame_samples)


class TurnDetector:
    """Streams mic audio through optional denoiser, VAD gate, and end-of-turn model."""

    def __init__(
        self,
        vad: VoiceActivity,
        turn: TurnModel,
        params: ListenParams | None = None,
        denoiser: Denoiser | None = None,
    ) -> None:
        if vad.frame_samples <= 0:
            raise ValueError(f"vad.frame_samples must be positive, got {vad.frame_samples}")

        self._vad = vad
        self._turn = turn
        self._params = params if params is not None else ListenParams()
        self._denoiser = denoiser

        self._frame_samples = vad.frame_samples
        self._min_speech_frames = max(1, _ms_to_frames(self._params.min_speech_ms, self._frame_samples))
        self._pre_roll_frames = _ms_to_frames(self._params.pre_roll_ms, self._frame_samples)
        self._silence_frames = max(1, _ms_to_frames(self._params.silence_ms, self._frame_samples))
        self._max_silence_frames = max(1, _ms_to_frames(self._params.max_silence_ms, self._frame_samples))
        self._max_turn_frames = max(1, _s_to_frames(self._params.max_turn_s, self._frame_samples))

        self._in_speech = False
        self._last_is_speech = False
        self._rem_raw = np.empty(0, dtype=np.float32)
        self._rem_denoised = np.empty(0, dtype=np.float32)

        self._pre_roll_denoised: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._pre_roll_raw: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._pending_denoised: list[np.ndarray] = []
        self._pending_raw: list[np.ndarray] = []
        self._turn_denoised: list[np.ndarray] = []
        self._turn_raw: list[np.ndarray] = []

        self._trailing_silence_frames = 0
        self._turn_checked_this_pause = False
        self._last_turn_prob: float | None = None

    @property
    def in_speech(self) -> bool:
        """True between SpeechStarted and TurnEnded."""
        return self._in_speech

    def reset(self) -> None:
        """Return to idle, clear all buffers, and reset the VAD and denoiser."""
        self._clear_turn_state()
        self._rem_raw = np.empty(0, dtype=np.float32)
        self._rem_denoised = np.empty(0, dtype=np.float32)
        self._vad.reset()
        if self._denoiser is not None:
            self._denoiser.reset()

    def feed(self, chunk: np.ndarray) -> list[ListenEvent]:
        """Process a chunk of arbitrary length and return emitted events in order."""
        raw_chunk = np.array(chunk, dtype=np.float32, copy=True).reshape(-1)
        if raw_chunk.size == 0:
            return []

        if self._denoiser is not None:
            denoised_chunk = np.array(
                self._denoiser.process(raw_chunk),
                dtype=np.float32,
                copy=True,
            ).reshape(-1)
            if denoised_chunk.size != raw_chunk.size:
                raise ValueError(
                    f"Denoiser returned {denoised_chunk.size} samples for {raw_chunk.size}-sample chunk"
                )
        else:
            denoised_chunk = raw_chunk

        if self._rem_raw.size > 0:
            raw_stream = np.concatenate((self._rem_raw, raw_chunk))
            denoised_stream = (
                raw_stream if self._denoiser is None else np.concatenate((self._rem_denoised, denoised_chunk))
            )
        else:
            raw_stream = raw_chunk
            denoised_stream = denoised_chunk

        frame_len = self._frame_samples
        n_frames = raw_stream.size // frame_len
        events: list[ListenEvent] = []

        for idx in range(n_frames):
            start = idx * frame_len
            end = start + frame_len
            raw_frame = raw_stream[start:end]
            denoised_frame = raw_frame if self._denoiser is None else denoised_stream[start:end]
            self._process_frame(denoised_frame, raw_frame, events)

        rem_start = n_frames * frame_len
        self._rem_raw = raw_stream[rem_start:].copy()
        self._rem_denoised = self._rem_raw if self._denoiser is None else denoised_stream[rem_start:].copy()
        return events

    def _classify_frame(self, denoised_frame: np.ndarray) -> bool:
        prob = self._vad.probability(denoised_frame)
        if prob >= self._params.vad_threshold:
            self._last_is_speech = True
        elif prob < self._params.vad_neg_threshold:
            self._last_is_speech = False
        return self._last_is_speech

    def _process_frame(
        self,
        denoised_frame: np.ndarray,
        raw_frame: np.ndarray,
        events: list[ListenEvent],
    ) -> None:
        is_speech = self._classify_frame(denoised_frame)

        if not self._in_speech:
            if is_speech:
                self._pending_denoised.append(denoised_frame)
                self._pending_raw.append(raw_frame)
                if len(self._pending_denoised) >= self._min_speech_frames:
                    self._in_speech = True
                    self._turn_denoised = list(self._pre_roll_denoised) + self._pending_denoised
                    self._turn_raw = list(self._pre_roll_raw) + self._pending_raw
                    self._pre_roll_denoised.clear()
                    self._pre_roll_raw.clear()
                    self._pending_denoised = []
                    self._pending_raw = []
                    self._trailing_silence_frames = 0
                    self._turn_checked_this_pause = False
                    self._last_turn_prob = None
                    events.append(SpeechStarted())
                    if len(self._turn_denoised) >= self._max_turn_frames:
                        self._finish_turn("max_length", events)
            else:
                if self._pending_denoised:
                    self._pre_roll_denoised.extend(self._pending_denoised)
                    self._pre_roll_raw.extend(self._pending_raw)
                    self._pending_denoised.clear()
                    self._pending_raw.clear()
                self._pre_roll_denoised.append(denoised_frame)
                self._pre_roll_raw.append(raw_frame)
            return

        self._turn_denoised.append(denoised_frame)
        self._turn_raw.append(raw_frame)

        if is_speech:
            self._trailing_silence_frames = 0
            self._turn_checked_this_pause = False
        else:
            self._trailing_silence_frames += 1
            if not self._turn_checked_this_pause and self._trailing_silence_frames >= self._silence_frames:
                self._turn_checked_this_pause = True
                pcm = np.concatenate(self._turn_denoised)
                prob = float(self._turn.completion_probability(pcm))
                self._last_turn_prob = prob
                if prob >= self._params.turn_threshold:
                    self._finish_turn("smart_turn", events, pcm=pcm)
                    return

            if self._trailing_silence_frames >= self._max_silence_frames:
                self._finish_turn("silence", events)
                return

        if len(self._turn_denoised) >= self._max_turn_frames:
            self._finish_turn("max_length", events)

    def _finish_turn(
        self,
        reason: Literal["smart_turn", "silence", "max_length"],
        events: list[ListenEvent],
        *,
        pcm: np.ndarray | None = None,
    ) -> None:
        turn_pcm = pcm if pcm is not None else np.concatenate(self._turn_denoised)
        turn_raw = turn_pcm.copy() if self._denoiser is None else np.concatenate(self._turn_raw)
        events.append(
            TurnEnded(
                pcm=turn_pcm,
                raw=turn_raw,
                reason=reason,
                probability=self._last_turn_prob,
            )
        )
        self._clear_turn_state()

    def _clear_turn_state(self) -> None:
        self._in_speech = False
        self._last_is_speech = False
        self._pre_roll_denoised.clear()
        self._pre_roll_raw.clear()
        self._pending_denoised.clear()
        self._pending_raw.clear()
        self._turn_denoised.clear()
        self._turn_raw.clear()
        self._trailing_silence_frames = 0
        self._turn_checked_this_pause = False
        self._last_turn_prob = None
