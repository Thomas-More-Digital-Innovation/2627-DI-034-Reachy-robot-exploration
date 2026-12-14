"""Unit and slow real-model tests for the Phase 2 voice engines."""

from __future__ import annotations

import json
import time

import httpx
import numpy as np
import pytest
import respx

from reachy_assistant.config import Endpoint, LLMGenConfig, load_settings
from reachy_assistant.voice.base import ChatMessage
from reachy_assistant.voice.llm import ChatLLM
from reachy_assistant.voice.sentences import SentenceChunker, clean_for_speech
from reachy_assistant.voice.stt import WhisperSTT
from reachy_assistant.voice.tts import PiperTTS

# ---------------------------------------------------------------------------
# SentenceChunker tests
# ---------------------------------------------------------------------------


def test_sentence_chunker_streaming_deltas() -> None:
    chunker = SentenceChunker()
    deltas = ["Hallo ", "allemaal. ", "Hoe gaat ", "het? ", "Super goed! ", "Tot straks"]
    emitted: list[str] = []
    for delta in deltas:
        emitted.extend(chunker.feed(delta))

    assert emitted == ["Hallo allemaal.", "Hoe gaat het?", "Super goed!"]
    assert chunker.flush() == "Tot straks"
    assert chunker.flush() is None


def test_sentence_chunker_preserves_numbers_and_abbreviations() -> None:
    chunker = SentenceChunker()
    text = "Gebruik bv. Python 3.5 of o.a. Docker, enz. voor het project. Klaar! "
    emitted: list[str] = []
    # Stream in small slices to verify boundary handling across deltas
    for i in range(0, len(text), 4):
        emitted.extend(chunker.feed(text[i : i + 4]))

    assert emitted == [
        "Gebruik bv. Python 3.5 of o.a. Docker, enz. voor het project.",
        "Klaar!",
    ]
    assert chunker.flush() is None


def test_sentence_chunker_cuts_long_text_at_comma() -> None:
    chunker = SentenceChunker(max_chars=160)
    part1 = "Dit is een vrij lange Nederlandse zin zonder eindpunt die blijft doorgaan over React en Docker"
    part2 = " en daarnaast ook nog Proxmox en Kubernetes bespreekt voor alle studenten in de klas"
    text = f"{part1}, {part2}"
    assert len(text) > 160

    emitted = chunker.feed(text)
    assert emitted == [f"{part1},"]
    assert chunker.flush() == part2.strip()


def test_sentence_chunker_merges_tiny_fragments() -> None:
    chunker = SentenceChunker()
    emitted = chunker.feed("! Hallo wereld. ")
    assert emitted == ["! Hallo wereld."]

    # A single non-space character left at flush is not emitted.
    chunker.feed(".")
    assert chunker.flush() is None


# ---------------------------------------------------------------------------
# clean_for_speech tests
# ---------------------------------------------------------------------------


def test_clean_for_speech_removes_markdown_tags_urls_and_emoji() -> None:
    raw = (
        "## Koptekst\n"
        "> Citaat met **vet**, _cursief_ en `code`.\n"
        "- Gebruik <en>React</en> en zie https://react.dev/learn voor meer 🚀\n"
        "* Nog een punt met [documentatie](https://docs.docker.com)!"
    )
    cleaned = clean_for_speech(raw)

    assert "*" not in cleaned
    assert "_" not in cleaned
    assert "#" not in cleaned
    assert "`" not in cleaned
    assert ">" not in cleaned
    assert "<en>" not in cleaned
    assert "</en>" not in cleaned
    assert "https://" not in cleaned
    assert "🚀" not in cleaned
    assert "React" in cleaned
    assert "documentatie" in cleaned
    assert "  " not in cleaned
    assert "\n" not in cleaned


# ---------------------------------------------------------------------------
# ChatLLM tests (respx mocks)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_llm_openai_sse_and_ignores_reasoning() -> None:
    primary = Endpoint(url="http://llm-primary.local:11438", api_style="openai", model="qwen3.8:27b")
    gen = LLMGenConfig(max_tokens=120, temperature=0.5)

    sse_body = "\n".join(
        [
            'data: {"choices":[{"delta":{"reasoning_content":"laat mij nadenken..."}}]}',
            "",
            'data: {"choices":[{"delta":{"content":"Hallo "}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"nog meer denken","content":"klas!"}}]}',
            "data: [DONE]",
            "",
        ]
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://llm-primary.local:11438/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=sse_body,
            )
        )
        llm = ChatLLM(primary=primary, fallback=None, gen=gen, timeout_s=5.0)
        try:
            chunks = [delta async for delta in llm.stream([ChatMessage(role="user", content="Zeg hallo")])]
        finally:
            await llm.aclose()

    assert chunks == ["Hallo ", "klas!"]
    assert llm.last_endpoint == primary.url

    req_body = json.loads(route.calls.last.request.content)
    assert req_body["model"] == "qwen3.8:27b"
    assert req_body["stream"] is True
    assert req_body["max_tokens"] == 120
    assert req_body["temperature"] == 0.5
    assert req_body["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.asyncio
async def test_chat_llm_ollama_ndjson() -> None:
    primary = Endpoint(url="http://ollama.local:11434", api_style="ollama", model="qwen3.8:27b")
    gen = LLMGenConfig(max_tokens=90, temperature=0.4)

    ndjson_body = "\n".join(
        [
            json.dumps({"message": {"role": "assistant", "content": "Dag "}, "done": False}),
            json.dumps({"message": {"role": "assistant", "content": "iedereen!"}, "done": False}),
            json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
            json.dumps({"message": {"role": "assistant", "content": "ignored after done"}, "done": False}),
        ]
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://ollama.local:11434/api/chat").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/x-ndjson"},
                text=ndjson_body,
            )
        )
        llm = ChatLLM(primary=primary, fallback=None, gen=gen, timeout_s=5.0)
        try:
            chunks = [delta async for delta in llm.stream([ChatMessage(role="user", content="Hallo")])]
        finally:
            await llm.aclose()

    assert chunks == ["Dag ", "iedereen!"]
    assert llm.last_endpoint == primary.url

    req_body = json.loads(route.calls.last.request.content)
    assert req_body["model"] == "qwen3.8:27b"
    assert req_body["stream"] is True
    assert req_body["think"] is False
    assert req_body["options"] == {"num_predict": 90, "temperature": 0.4}


@pytest.mark.asyncio
async def test_chat_llm_falls_back_on_primary_connect_error() -> None:
    primary = Endpoint(url="http://primary-down.local:11438", api_style="openai", model="qwen3.8:27b")
    fallback = Endpoint(url="http://fallback.local:11434", api_style="ollama", model="qwen3.8:27b")

    ndjson_body = "\n".join(
        [
            json.dumps({"message": {"role": "assistant", "content": "Via fallback."}, "done": False}),
            json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
        ]
    )

    with respx.mock(assert_all_called=True) as router:
        router.post("http://primary-down.local:11438/v1/chat/completions").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        fallback_route = router.post("http://fallback.local:11434/api/chat").mock(
            return_value=httpx.Response(200, text=ndjson_body)
        )
        llm = ChatLLM(primary=primary, fallback=fallback, gen=LLMGenConfig(), timeout_s=5.0)
        try:
            chunks = [delta async for delta in llm.stream([ChatMessage(role="user", content="Test")])]
        finally:
            await llm.aclose()

    assert chunks == ["Via fallback."]
    assert llm.last_endpoint == fallback.url
    req_body = json.loads(fallback_route.calls.last.request.content)
    assert req_body["think"] is False


@pytest.mark.asyncio
async def test_chat_llm_raises_midstream_error_without_fallback() -> None:
    primary = Endpoint(url="http://primary-midfail.local:11438", api_style="openai", model="qwen3.8:27b")
    fallback = Endpoint(url="http://fallback-unused.local:11434", api_style="ollama", model="qwen3.8:27b")

    class FailingByteStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"Eerste deel "}}]}\n'
            raise httpx.ReadTimeout("stream stalled")

    with respx.mock(assert_all_called=False) as router:
        router.post("http://primary-midfail.local:11438/v1/chat/completions").mock(
            return_value=httpx.Response(200, stream=FailingByteStream())
        )
        fallback_route = router.post("http://fallback-unused.local:11434/api/chat").mock(
            return_value=httpx.Response(200, text='{"message":{"content":"nope"},"done":true}\n')
        )
        llm = ChatLLM(primary=primary, fallback=fallback, gen=LLMGenConfig(), timeout_s=5.0)
        received: list[str] = []
        try:
            with pytest.raises(httpx.ReadTimeout):
                async for delta in llm.stream([ChatMessage(role="user", content="Test")]):
                    received.append(delta)
        finally:
            await llm.aclose()

    assert received == ["Eerste deel "]
    assert not fallback_route.called


# ---------------------------------------------------------------------------
# Slow real-model tests (Piper TTS + faster-whisper STT)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_piper_tts_and_whisper_stt_roundtrip() -> None:
    settings = load_settings()
    sentence = "Vandaag leren we werken met React en Docker."

    tts = PiperTTS(settings.voice.tts)
    t0 = time.perf_counter()
    audio = tts.synthesize(sentence)
    piper_s = time.perf_counter() - t0

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.size > 0
    assert float(np.max(np.abs(audio))) <= 1.0

    stt = WhisperSTT(settings.voice.stt)
    stt.warmup()
    transcript = stt.transcribe(audio, sample_rate=tts.sample_rate)

    print(
        f"\n[TIMING] piper_s={piper_s:.3f}s (sr={tts.sample_rate}, audio_s={transcript.audio_s:.2f}s) | "
        f"whisper_s={transcript.elapsed_s:.3f}s | device={stt.device} ({stt.compute_type}) | "
        f"text={transcript.text!r}"
    )

    assert "react" in transcript.text.lower(), f"Expected 'React' in transcript: {transcript.text!r}"
