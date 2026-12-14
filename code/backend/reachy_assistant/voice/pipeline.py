"""Async voice pipeline orchestrating PTT capture, STT, streaming LLM, and TTS playback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from typing import Literal

import numpy as np

from reachy_assistant.api.events import EventHub
from reachy_assistant.config import VoiceConfig
from reachy_assistant.robot.types import AUDIO_IN_RATE, RobotController
from reachy_assistant.voice.base import ChatMessage, LLMEngine, STTEngine, TTSEngine

try:
    from reachy_assistant.voice.sentences import SentenceChunker, clean_for_speech
except ImportError:  # pragma: no cover - replaced at merge time
    from reachy_assistant.voice.fakes import SimpleChunker as SentenceChunker
    from reachy_assistant.voice.fakes import clean_for_speech

logger = logging.getLogger(__name__)

VoiceState = Literal["idle", "listening", "thinking", "speaking"]

MIN_RECORD_SECONDS = 0.4
MAX_RECORD_SECONDS = 30.0
MAX_RECORD_SAMPLES = int(MAX_RECORD_SECONDS * AUDIO_IN_RATE)
RECORD_POLL_SECONDS = 0.01
PLAYBACK_POLL_SECONDS = 0.05
MAX_PLAYBACK_WAIT_SECONDS = 60.0
PARTIAL_MIN_INTERVAL_SECONDS = 0.1
MAX_DRAIN_CHUNKS = 200


class VoicePipeline:
    """Coordinates push-to-talk audio capture, STT, LLM streaming, TTS, and playback."""

    def __init__(
        self,
        controller: RobotController,
        stt: STTEngine,
        llm: LLMEngine,
        tts: TTSEngine,
        voice_cfg: VoiceConfig,
        hub: EventHub,
    ) -> None:
        self._controller = controller
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._voice_cfg = voice_cfg
        self._hub = hub

        self._state: VoiceState = "idle"
        self._history: list[ChatMessage] = []
        self._record_chunks: list[np.ndarray] = []
        self._record_samples = 0
        self._record_task: asyncio.Task[None] | None = None
        self._turn_task: asyncio.Task[None] | None = None

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def stt(self) -> STTEngine:
        return self._stt

    @property
    def hub(self) -> EventHub:
        return self._hub

    def _set_state(self, new_state: VoiceState) -> None:
        if new_state == self._state:
            return
        self._state = new_state
        self._hub.publish({"type": "voice_state", "state": new_state})

    def history(self) -> list[dict[str, str]]:
        return [{"role": msg.role, "content": msg.content} for msg in self._history]

    def reset_history(self) -> None:
        self._history.clear()

    async def _stop_recording_task(self) -> None:
        task = self._record_task
        self._record_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _cancel_turn_task(self) -> None:
        task = self._turn_task
        self._turn_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def ptt_start(self) -> None:
        """Start push-to-talk listening, barging in if a turn is currently active."""
        if self._state in ("thinking", "speaking") or (
            self._turn_task is not None and not self._turn_task.done()
        ):
            self._controller.audio_stop_playback()
            await self._cancel_turn_task()

        await self._stop_recording_task()

        self._controller.audio_start()
        # Drain any stale mic chunks buffered prior to PTT press.
        for _ in range(MAX_DRAIN_CHUNKS):
            if self._controller.audio_read() is None:
                break

        self._record_chunks = []
        self._record_samples = 0
        self._set_state("listening")
        self._record_task = asyncio.create_task(self._record_loop())

    async def _record_loop(self) -> None:
        try:
            while self._record_samples < MAX_RECORD_SAMPLES:
                await asyncio.sleep(RECORD_POLL_SECONDS)
                chunk = self._controller.audio_read()
                if chunk is None:
                    continue
                arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    continue
                remaining = MAX_RECORD_SAMPLES - self._record_samples
                if arr.size > remaining:
                    arr = arr[:remaining]
                self._record_chunks.append(arr)
                self._record_samples += arr.size
        except asyncio.CancelledError:
            raise

    async def ptt_stop(self) -> str | None:
        """Finish push-to-talk capture and launch the voice turn task."""
        await self._stop_recording_task()

        chunks = self._record_chunks
        self._record_chunks = []
        self._record_samples = 0

        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        audio_s = len(pcm) / float(AUDIO_IN_RATE)
        if audio_s < MIN_RECORD_SECONDS:
            self._hub.publish({"type": "voice_error", "message": "te kort"})
            self._set_state("idle")
            return None

        turn_id = uuid.uuid4().hex[:8]
        t0 = time.monotonic()
        self._set_state("thinking")
        self._turn_task = asyncio.create_task(self._run_turn(turn_id, pcm, t0))
        return turn_id

    async def cancel(self) -> None:
        """Stop any recording or active turn, flush playback, and return to idle."""
        await self._stop_recording_task()
        self._record_chunks = []
        self._record_samples = 0
        self._controller.audio_stop_playback()
        await self._cancel_turn_task()
        self._set_state("idle")

    async def say(self, text: str) -> None:
        """Speak text through the sentence chunking + TTS playback path."""
        await self.cancel()
        task = asyncio.create_task(self._run_say(text))
        self._turn_task = task
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _speak_sentence(self, sentence: str) -> bool:
        cleaned = clean_for_speech(sentence)
        if not cleaned:
            return False
        pcm = await asyncio.to_thread(self._tts.synthesize, cleaned)
        if pcm.size == 0:
            return False
        self._controller.audio_play(pcm, self._tts.sample_rate)
        return True

    async def _wait_playback_done(self) -> None:
        deadline = time.monotonic() + MAX_PLAYBACK_WAIT_SECONDS
        while self._controller.audio_playing() and time.monotonic() < deadline:
            await asyncio.sleep(PLAYBACK_POLL_SECONDS)

    def _build_messages(self, user_text: str) -> list[ChatMessage]:
        messages: list[ChatMessage] = []
        system_prompt = self._voice_cfg.persona.system_prompt.strip()
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        max_history_msgs = max(0, self._voice_cfg.llm.history_turns) * 2
        if max_history_msgs > 0 and self._history:
            messages.extend(self._history[-max_history_msgs:])
        messages.append(ChatMessage(role="user", content=user_text))
        return messages

    async def _run_turn(self, turn_id: str, pcm: np.ndarray, t0: float) -> None:
        try:
            # (a) Speech-to-text in a worker thread.
            transcript = await asyncio.to_thread(self._stt.transcribe, pcm, AUDIO_IN_RATE)
            stt_ms = (time.monotonic() - t0) * 1000.0
            user_text = transcript.text.strip()
            self._hub.publish(
                {
                    "type": "transcript",
                    "turn_id": turn_id,
                    "role": "user",
                    "text": user_text,
                    "final": True,
                }
            )
            if not user_text:
                self._set_state("idle")
                return

            # (b) Build LLM message list.
            messages = self._build_messages(user_text)

            # (c) Stream LLM deltas -> partial transcripts + sentence TTS enqueueing.
            self._set_state("thinking")
            chunker = SentenceChunker()
            accumulated = ""
            llm_first_token_ms: float | None = None
            first_audio_ms: float | None = None
            last_partial_ts = float("-inf")

            stream = self._llm.stream(messages)
            try:
                async for delta in stream:
                    if not delta:
                        continue
                    now = time.monotonic()
                    if llm_first_token_ms is None:
                        llm_first_token_ms = (now - t0) * 1000.0
                    accumulated += delta
                    if now - last_partial_ts >= PARTIAL_MIN_INTERVAL_SECONDS:
                        last_partial_ts = now
                        self._hub.publish(
                            {
                                "type": "transcript",
                                "turn_id": turn_id,
                                "role": "assistant",
                                "text": accumulated,
                                "final": False,
                            }
                        )
                    for sentence in chunker.feed(delta):
                        if await self._speak_sentence(sentence) and first_audio_ms is None:
                            first_audio_ms = (time.monotonic() - t0) * 1000.0
                            self._set_state("speaking")
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()

            # (d) Flush remaining text, publish final transcript, and update history.
            remainder = chunker.flush()
            if remainder and await self._speak_sentence(remainder) and first_audio_ms is None:
                first_audio_ms = (time.monotonic() - t0) * 1000.0
                self._set_state("speaking")

            assistant_text = accumulated.strip()
            self._hub.publish(
                {
                    "type": "transcript",
                    "turn_id": turn_id,
                    "role": "assistant",
                    "text": assistant_text,
                    "final": True,
                }
            )
            self._history.append(ChatMessage(role="user", content=user_text))
            self._history.append(ChatMessage(role="assistant", content=assistant_text))

            # (e) Wait for playback to complete, emit metrics, and return to idle.
            await self._wait_playback_done()
            total_ms = (time.monotonic() - t0) * 1000.0
            self._hub.publish(
                {
                    "type": "turn_metrics",
                    "turn_id": turn_id,
                    "stt_ms": round(stt_ms, 1),
                    "llm_first_token_ms": (
                        round(llm_first_token_ms, 1) if llm_first_token_ms is not None else None
                    ),
                    "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
                    "total_ms": round(total_ms, 1),
                    "llm_endpoint": getattr(self._llm, "last_endpoint", None),
                }
            )
            self._set_state("idle")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Voice turn %s failed", turn_id)
            self._hub.publish({"type": "voice_error", "message": str(exc)})
            self._set_state("idle")
        finally:
            if self._turn_task is asyncio.current_task():
                self._turn_task = None

    async def _run_say(self, text: str) -> None:
        try:
            self._controller.audio_start()
            chunker = SentenceChunker()
            sentences = chunker.feed(text)
            remainder = chunker.flush()
            if remainder:
                sentences.append(remainder)

            spoke = False
            for sentence in sentences:
                if await self._speak_sentence(sentence) and not spoke:
                    spoke = True
                    self._set_state("speaking")

            if spoke:
                await self._wait_playback_done()
            self._set_state("idle")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Voice say failed")
            self._hub.publish({"type": "voice_error", "message": str(exc)})
            self._set_state("idle")
        finally:
            if self._turn_task is asyncio.current_task():
                self._turn_task = None
