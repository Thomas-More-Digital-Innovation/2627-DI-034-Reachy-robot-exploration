"""Client for the Supertonic 3 TTS service (code/services/supertonic): Dutch and English in one voice."""

from __future__ import annotations

import base64
import logging
import math

import httpx
import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)


class SupertonicTTS:
    """TTSEngine for one language; `synthesize_segments` renders mixed nl/en pieces in one request.

    Engines made with `for_lang` share the HTTP client and `batch_key`, so BilingualTTS can send all
    pieces of a sentence to the server at once (one model pass per language)."""

    def __init__(
        self,
        url: str,
        voice: str = "M1",
        lang: str = "nl",
        sample_rate: int = 24000,
        speed: float | None = None,
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._url = url.rstrip("/")
        self.voice = voice
        self.lang = lang
        self.sample_rate = int(sample_rate)
        self._speed = speed
        self._timeout_s = timeout_s
        self._client = client if client is not None else httpx.Client(timeout=httpx.Timeout(timeout_s))
        self.batch_key = (self._url, voice)

    def for_lang(self, lang: str) -> SupertonicTTS:
        return SupertonicTTS(
            self._url, self.voice, lang, self.sample_rate, self._speed, self._timeout_s, self._client
        )

    def synthesize(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32)
        return self.synthesize_segments([(text, self.lang)])[0]

    def synthesize_segments(self, pieces: list[tuple[str, str]]) -> list[np.ndarray]:
        """[(text, lang)] -> float32 mono audio per piece at self.sample_rate (blank pieces -> empty)."""
        todo = [(i, t.strip(), lang) for i, (t, lang) in enumerate(pieces) if t and t.strip()]
        out = [np.zeros(0, dtype=np.float32) for _ in pieces]
        if not todo:
            return out
        body: dict[str, object] = {
            "voice": self.voice,
            "segments": [{"text": t, "lang": lang} for _, t, lang in todo],
        }
        if self._speed is not None:
            body["speed"] = self._speed
        resp = self._client.post(f"{self._url}/v1/segments", json=body)
        if resp.is_error:
            logger.error("Supertonic TTS failed (HTTP %d): %s", resp.status_code, resp.text)
            resp.raise_for_status()
        data = resp.json()
        src = int(data["sample_rate"])
        for (i, _t, _lang), b64 in zip(todo, data["audio"], strict=True):
            pcm = np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(np.float32)
            if src != self.sample_rate and pcm.size:
                g = math.gcd(src, self.sample_rate)
                pcm = resample_poly(pcm, self.sample_rate // g, src // g).astype(np.float32)
            out[i] = np.clip(pcm, -1.0, 1.0)
        return out

    def warmup(self) -> None:
        try:
            self.synthesize_segments([("Hallo.", "nl"), ("Hello.", "en")])
        except Exception as exc:
            logger.warning("Supertonic warmup failed (%s): %s", self._url, exc)
