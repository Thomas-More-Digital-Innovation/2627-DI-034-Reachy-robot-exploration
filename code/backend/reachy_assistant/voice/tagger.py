"""Semantic Dutch/English decision: an LLM reads each sentence and lists what a Flemish IT
teacher would pronounce in English. Context decides, not word lists ("class" in Java context is
English, "klas" never; "data" and "computer" stay Dutch).

Benchmarked 2026-12-14 (qwen3.8:27b): RTX 3090 Ti Ollama ~0.3 s per sentence; V100 llama.cpp
~1.0 s (fixed ~0.7 s prompt overhead), so the RTX is the default. Callers must survive `None`
(timeout / model not loaded): BilingualTTS then falls back to the rule-based splitter.
"""

from __future__ import annotations

import logging
import time

import httpx

from reachy_assistant.config import Endpoint

log = logging.getLogger(__name__)

TAGGER_PROMPT = (
    "Je krijgt één Nederlandse zin uit een Vlaamse IT-les die hardop wordt voorgelezen. "
    "Geef de woorden of woordgroepen die een Vlaamse IT-leerkracht in het ENGELS zou uitspreken: "
    "Engelse vaktermen, product- en technologienamen, Engelse afkortingen (XML, API), "
    "Engelse werkwoorden in IT-context. Ingeburgerde woorden met Nederlandse uitspraak "
    "(computer, data, klas, bestand, netwerk) en gewone Nederlandse woorden NIET. "
    "Neem elke woordgroep letterlijk over zoals ze in de zin staat. "
    "Antwoord met de Engelse woordgroepen gescheiden door |, of met - als er geen zijn."
)


def parse_tagger_output(text: str) -> list[str]:
    """'Docker | pull request' -> ['Docker', 'pull request']; '-' -> []."""
    out = []
    for part in text.replace("\n", "|").split("|"):
        p = part.strip().strip("\"'`[]").strip()
        if p and p != "-":
            out.append(p)
    return out


class SemanticTagger:
    def __init__(self, endpoint: Endpoint, timeout_s: float = 0.8, prompt: str = TAGGER_PROMPT) -> None:
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.prompt = prompt
        self._client = httpx.Client()
        self.last_ms: float | None = None

    def _request(self, sentence: str, timeout: float) -> str:
        msgs = [{"role": "system", "content": self.prompt}, {"role": "user", "content": sentence}]
        ep = self.endpoint
        if ep.api_style == "ollama":
            r = self._client.post(
                f"{ep.url}/api/chat",
                timeout=timeout,
                json={
                    "model": ep.model,
                    "stream": False,
                    "think": False,
                    "keep_alive": "2h",  # the RTX is shared: keep our model resident
                    "options": {"temperature": 0, "num_predict": 48},
                    "messages": msgs,
                },
            )
            r.raise_for_status()
            return str(r.json()["message"]["content"])
        r = self._client.post(
            f"{ep.url}/v1/chat/completions",
            timeout=timeout,
            json={
                "model": ep.model,
                "temperature": 0,
                "max_tokens": 48,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": msgs,
            },
        )
        r.raise_for_status()
        return str(r.json()["choices"][0]["message"]["content"])

    def tag(self, sentence: str) -> list[str] | None:
        """English phrases in the sentence, or None if the tagger didn't answer in time."""
        t0 = time.perf_counter()
        try:
            phrases = parse_tagger_output(self._request(sentence, self.timeout_s))
        except Exception as e:  # noqa: BLE001 - timeouts/evicted model: caller falls back
            self.last_ms = None
            log.warning("semantic tagger unavailable (%s); using rule-based split", type(e).__name__)
            return None
        self.last_ms = (time.perf_counter() - t0) * 1000
        log.info("tagger %.0f ms: %s", self.last_ms, phrases)
        return phrases

    def warmup(self) -> None:
        """Load the model on the server (can take ~30 s if it was evicted)."""
        try:
            self._request("Met Docker draai je een container.", timeout=120)
            log.info("semantic tagger ready (%s %s)", self.endpoint.url, self.endpoint.model)
        except Exception as e:  # noqa: BLE001
            log.warning("semantic tagger warmup failed: %s", e)
