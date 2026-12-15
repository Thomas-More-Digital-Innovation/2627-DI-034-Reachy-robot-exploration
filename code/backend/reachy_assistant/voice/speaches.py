"""HTTP clients for a Speaches OpenAI-compatible STT/TTS server."""

from __future__ import annotations

import io
import logging
import math
import time
import wave

import httpx
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from reachy_assistant.voice.base import Transcript

logger = logging.getLogger(__name__)

TARGET_STT_SAMPLE_RATE = 16000


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D float32 audio from src_rate to dst_rate using polyphase filtering."""
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(src_rate, dst_rate)
    up = dst_rate // gcd
    down = src_rate // gcd
    return resample_poly(audio, up, down).astype(np.float32, copy=False)


def _encode_wav_pcm16(audio: np.ndarray, sample_rate: int) -> bytes:
    """Clip float32 mono audio to [-1, 1] and encode as 16-bit PCM mono WAV bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _decode_wav(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes (8/16/24/32-bit int PCM or IEEE float) to mono float32 in [-1, 1]."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            wav_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except wave.Error:
        wav_rate_raw, data = wavfile.read(io.BytesIO(wav_bytes))
        wav_rate = int(wav_rate_raw)
        if data.size == 0:
            return np.zeros(0, dtype=np.float32), wav_rate
        if np.issubdtype(data.dtype, np.floating):
            audio = data.astype(np.float32, copy=False)
        elif data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(data.dtype, np.signedinteger):
            scale = float(1 << (data.dtype.itemsize * 8 - 1))
            audio = data.astype(np.float32) / scale
        else:
            raise ValueError(f"Unsupported WAV sample dtype: {data.dtype}") from None
        if audio.ndim > 1:
            audio = audio.mean(axis=-1, dtype=np.float32)
        return audio, wav_rate

    if not raw:
        return np.zeros(0, dtype=np.float32), wav_rate

    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_bytes.shape[0], 4), dtype=np.uint8)
        padded[:, 1:] = raw_bytes
        audio = padded.view("<i4").ravel().astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=-1, dtype=np.float32)
    return audio, wav_rate


def ensure_model(client: httpx.Client, url: str, model: str) -> None:
    """POST {url}/v1/models/{model} (model ids contain '/', keep them unescaped in the path) so Speaches
    downloads it. 2xx or 409 = fine. Any other status or transport error: log a warning, do not raise."""
    endpoint = f"{url.rstrip('/')}/v1/models/{model}"
    try:
        resp = client.post(endpoint)
    except httpx.HTTPError as exc:
        logger.warning("Speaches ensure_model(%s) failed: %s", model, exc)
        return

    if 200 <= resp.status_code < 300 or resp.status_code == 409:
        logger.debug("Speaches model %s ready (HTTP %d)", model, resp.status_code)
        return

    logger.warning(
        "Speaches ensure_model(%s) returned HTTP %d: %s",
        model,
        resp.status_code,
        resp.text,
    )


class SpeachesSTT:
    """Implements STTEngine against a Speaches OpenAI-compatible transcription endpoint."""

    def __init__(
        self,
        url: str,
        model: str,
        language: str = "nl",
        prompt: str = "",
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
        languages: list[str] | None = None,
    ) -> None:
        """language "auto": Whisper detects it; a result outside `languages` is redone in languages[0]."""
        self._url = url.rstrip("/")
        self._model = model
        self._language = language
        self._languages = list(languages) if languages else ["nl", "en"]
        self._prompt = prompt
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=httpx.Timeout(timeout_s))

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def transcribe(self, pcm: np.ndarray, sample_rate: int = 16000) -> Transcript:
        """Transcribe float PCM audio via Speaches /v1/audio/transcriptions."""
        t0 = time.perf_counter()
        audio = np.asarray(pcm, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1, dtype=np.float32)
        if audio.size == 0:
            return Transcript(
                text="", language=self._languages[0] if self._language == "auto" else self._language
            )

        audio_s = len(audio) / float(sample_rate) if sample_rate > 0 else 0.0
        if sample_rate != TARGET_STT_SAMPLE_RATE:
            audio = _resample(audio, sample_rate, TARGET_STT_SAMPLE_RATE)

        wav_bytes = _encode_wav_pcm16(audio, TARGET_STT_SAMPLE_RATE)
        if self._language == "auto":
            text, detected = self._request(wav_bytes, None)
            if detected not in self._languages:
                logger.info(
                    "STT detected %r, not in %s: redoing as %s", detected, self._languages, self._languages[0]
                )
                text, detected = self._request(wav_bytes, self._languages[0])
            language = detected or self._languages[0]
        else:
            text, _ = self._request(wav_bytes, self._language)
            language = self._language
        return Transcript(
            text=text,
            language=language,
            audio_s=audio_s,
            elapsed_s=time.perf_counter() - t0,
        )

    def _request(self, wav_bytes: bytes, language: str | None) -> tuple[str, str | None]:
        """One transcription call. language None = auto-detect (verbose_json returns the language)."""
        data: dict[str, str] = {
            "model": self._model,
            "response_format": "json" if language else "verbose_json",
            "temperature": "0",
        }
        if language:
            data["language"] = language
        if self._prompt:
            data["prompt"] = self._prompt

        resp = self._client.post(
            f"{self._url}/v1/audio/transcriptions",
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data=data,
        )
        if resp.is_error:
            logger.error("Speaches STT failed (HTTP %d): %s", resp.status_code, resp.text)
            resp.raise_for_status()

        payload = resp.json()
        detected = payload.get("language") if language is None else language
        return str(payload.get("text", "")).strip(), (str(detected).lower() if detected else None)

    def warmup(self) -> None:
        """Ensure the model is downloaded, then transcribe 0.5 s of silence."""
        ensure_model(self._client, self._url, self._model)
        silence = np.zeros(TARGET_STT_SAMPLE_RATE // 2, dtype=np.float32)
        try:
            self.transcribe(silence, sample_rate=TARGET_STT_SAMPLE_RATE)
        except Exception as exc:
            logger.warning("Speaches STT warmup failed (%s): %s", self._model, exc)


class SpeachesTTS:
    """Implements TTSEngine against a Speaches OpenAI-compatible speech endpoint."""

    def __init__(
        self,
        url: str,
        model: str,
        voice: str,
        sample_rate: int = 24000,
        speed: float = 1.0,
        extra: dict[str, object] | None = None,
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._url = url.rstrip("/")
        self._model = model
        self._voice = voice
        self.sample_rate: int = int(sample_rate)
        self._speed = speed
        self._extra: dict[str, object] = dict(extra) if extra else {}
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=httpx.Timeout(timeout_s))

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def synthesize(self, text: str) -> np.ndarray:
        """Synthesize text into mono float32 PCM in [-1, 1] at self.sample_rate."""
        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32)

        body: dict[str, object] = {
            "model": self._model,
            "voice": self._voice,
            "input": text,
            "response_format": "wav",
            "speed": self._speed,
            **self._extra,
        }
        resp = self._client.post(f"{self._url}/v1/audio/speech", json=body)
        if resp.is_error:
            logger.error("Speaches TTS failed (HTTP %d): %s", resp.status_code, resp.text)
            resp.raise_for_status()

        audio, wav_rate = _decode_wav(resp.content)
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)

        if wav_rate != self.sample_rate:
            audio = _resample(audio, wav_rate, self.sample_rate)

        audio = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)
        return audio

    def warmup(self) -> None:
        """Ensure the model is downloaded and run a short synthesis, swallowing exceptions."""
        ensure_model(self._client, self._url, self._model)
        try:
            self.synthesize("Hallo.")
        except Exception as exc:
            logger.warning("Speaches TTS warmup failed (%s): %s", self._model, exc)
