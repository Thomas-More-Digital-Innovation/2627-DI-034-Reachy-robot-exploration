"""Async voice pipeline orchestrating PTT capture, STT, streaming LLM, and TTS playback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from reachy_assistant.api.events import EventHub
from reachy_assistant.config import VoiceConfig
from reachy_assistant.robot.types import AUDIO_IN_RATE, RobotController
from reachy_assistant.voice.base import ChatMessage, LLMEngine, STTEngine, TTSEngine
from reachy_assistant.voice.sentences import SentenceChunker, clean_for_speech

if TYPE_CHECKING:
    from reachy_assistant.voice.listener import TurnDetector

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
LISTEN_POLL_SECONDS = 0.02


class OfflineDenoiser(Protocol):
    """A streaming denoiser (see voice.listener.Denoiser), used here on a whole recording."""

    def process(self, chunk: np.ndarray) -> np.ndarray: ...
    def reset(self) -> None: ...


def denoise_recording(denoiser: OfflineDenoiser, pcm: np.ndarray) -> np.ndarray:
    """Denoise a finished recording with a streaming denoiser, compensating its fixed delay."""
    delay = int(getattr(denoiser, "delay_samples", 0))
    denoiser.reset()
    padded = np.concatenate([pcm.astype(np.float32, copy=False), np.zeros(delay, dtype=np.float32)])
    out = denoiser.process(padded)
    return np.asarray(out[delay : delay + len(pcm)], dtype=np.float32)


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
        detector: TurnDetector | None = None,
        ptt_denoiser: OfflineDenoiser | None = None,
        reply_tts: dict[str, TTSEngine] | None = None,
    ) -> None:
        """detector: hands-free turn detection (denoiser -> VAD -> Smart Turn); None = push-to-talk only.
        ptt_denoiser: denoises push-to-talk recordings before STT; None = raw audio.
        reply_tts: voice per reply language (STT language code), e.g. {"en": Kokoro}; others use `tts`."""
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

        self._detector = detector
        self._ptt_denoiser = ptt_denoiser
        self._reply_tts = dict(reply_tts or {})
        self._listen_task: asyncio.Task[None] | None = None
        self._listen_paused = False  # True while the mic is ignored (robot busy, PTT); reset on resume

    @property
    def listening(self) -> bool:
        """Hands-free mode is on."""
        return self._listen_task is not None and not self._listen_task.done()

    @property
    def hands_free_available(self) -> bool:
        return self._detector is not None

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
                # Drain everything that is waiting: after a Wi-Fi hiccup chunks arrive in bursts.
                while self._record_samples < MAX_RECORD_SAMPLES:
                    chunk = self._controller.audio_read()
                    if chunk is None:
                        break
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
        self._turn_task = asyncio.create_task(self._run_turn(turn_id, pcm, t0, denoise=True))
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

    async def _speak_sentence(self, sentence: str, lang: str | None = None) -> bool:
        cleaned = clean_for_speech(sentence)
        if not cleaned:
            return False
        tts = self._reply_tts.get(lang, self._tts) if lang else self._tts
        pcm = await asyncio.to_thread(tts.synthesize, cleaned)
        if pcm.size == 0:
            return False
        self._controller.audio_play(pcm, tts.sample_rate)
        return True

    async def _wait_playback_done(self) -> None:
        deadline = time.monotonic() + MAX_PLAYBACK_WAIT_SECONDS
        while self._controller.audio_playing() and time.monotonic() < deadline:
            await asyncio.sleep(PLAYBACK_POLL_SECONDS)

    def _build_messages(self, user_text: str, lang: str | None = None) -> list[ChatMessage]:
        messages: list[ChatMessage] = []
        system_prompt = self._voice_cfg.persona.system_prompt.strip()
        lang_prompt = self._voice_cfg.persona.reply_language_prompts.get(lang or "", "").strip()
        if lang_prompt:
            system_prompt = f"{system_prompt}\n\n{lang_prompt}".strip()
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        max_history_msgs = max(0, self._voice_cfg.llm.history_turns) * 2
        if max_history_msgs > 0 and self._history:
            messages.extend(self._history[-max_history_msgs:])
        messages.append(ChatMessage(role="user", content=user_text))
        return messages

    async def _run_turn(self, turn_id: str, pcm: np.ndarray, t0: float, denoise: bool = False) -> None:
        try:
            if denoise and self._ptt_denoiser is not None:
                denoiser = self._ptt_denoiser
                pcm = await asyncio.to_thread(denoise_recording, denoiser, pcm)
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
            reply_lang = transcript.language
            messages = self._build_messages(user_text, reply_lang)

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
                        if await self._speak_sentence(sentence, reply_lang) and first_audio_ms is None:
                            first_audio_ms = (time.monotonic() - t0) * 1000.0
                            self._set_state("speaking")
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()

            # (d) Flush remaining text, publish final transcript, and update history.
            remainder = chunker.flush()
            if remainder and await self._speak_sentence(remainder, reply_lang) and first_audio_ms is None:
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

    # ---- hands-free listening: mic -> denoiser -> Silero VAD -> Smart Turn -> turn ----

    async def set_listening(self, enabled: bool) -> bool:
        """Switch hands-free mode on/off. Returns the new mode (False if no detector is configured)."""
        if enabled and self._detector is None:
            self._hub.publish({"type": "voice_error", "message": "hands-free is niet beschikbaar"})
            enabled = False
        if enabled and not self.listening:
            self._controller.audio_start()
            self._listen_paused = True  # start with a reset + mic drain
            self._listen_task = asyncio.create_task(self._listen_loop())
        elif not enabled and self._listen_task is not None:
            task = self._listen_task
            self._listen_task = None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            if self._state == "listening" and self._record_task is None:
                self._set_state("idle")
        self._hub.publish({"type": "voice_listen", "enabled": self.listening})
        return self.listening

    async def close(self) -> None:
        await self.set_listening(False)
        await self.cancel()

    def _turn_busy(self) -> bool:
        return self._turn_task is not None and not self._turn_task.done()

    def _drain_mic(self) -> None:
        for _ in range(MAX_DRAIN_CHUNKS):
            if self._controller.audio_read() is None:
                break

    def _read_mic(self) -> np.ndarray | None:
        chunks: list[np.ndarray] = []
        for _ in range(MAX_DRAIN_CHUNKS):
            chunk = self._controller.audio_read()
            if chunk is None:
                break
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if arr.size:
                chunks.append(arr)
        if not chunks:
            return None
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    async def _listen_loop(self) -> None:
        from reachy_assistant.voice.listener import SpeechStarted, TurnEnded

        detector = self._detector
        assert detector is not None
        barge_in = self._voice_cfg.listen.barge_in
        use_denoised = self._voice_cfg.listen.denoise.stt_on_denoised
        try:
            while True:
                await asyncio.sleep(LISTEN_POLL_SECONDS)
                # push-to-talk owns the mic; without barge-in the robot does not listen while it works
                busy = self._record_task is not None or (self._turn_busy() and not barge_in)
                if busy:
                    self._listen_paused = True
                    if self._record_task is None:
                        self._drain_mic()  # keep the mic queue from growing while the robot talks
                    continue
                if self._listen_paused:
                    # stale audio (incl. the robot's own voice) must not start a turn
                    self._listen_paused = False
                    self._drain_mic()
                    await asyncio.to_thread(detector.reset)
                    continue
                audio = self._read_mic()
                if audio is None:
                    continue
                events = await asyncio.to_thread(detector.feed, audio)
                for ev in events:
                    if isinstance(ev, SpeechStarted):
                        self._hub.publish({"type": "vad", "speech": True})
                        if self._turn_busy():  # barge-in
                            self._controller.audio_stop_playback()
                            await self._cancel_turn_task()
                        self._set_state("listening")
                    elif isinstance(ev, TurnEnded):
                        self._hub.publish({"type": "vad", "speech": False})
                        pcm = ev.pcm if use_denoised else ev.raw
                        if len(pcm) / float(AUDIO_IN_RATE) < MIN_RECORD_SECONDS:
                            self._set_state("idle")
                            continue
                        logger.info(
                            "hands-free turn: %.1f s, end=%s p=%s",
                            len(pcm) / AUDIO_IN_RATE,
                            ev.reason,
                            None if ev.probability is None else round(ev.probability, 2),
                        )
                        turn_id = uuid.uuid4().hex[:8]
                        self._set_state("thinking")
                        self._turn_task = asyncio.create_task(self._run_turn(turn_id, pcm, time.monotonic()))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("hands-free listening failed")
            self._hub.publish({"type": "voice_error", "message": f"hands-free gestopt: {exc}"})
            self._hub.publish({"type": "voice_listen", "enabled": False})
            if self._listen_task is asyncio.current_task():
                self._listen_task = None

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
