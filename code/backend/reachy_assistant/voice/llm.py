"""Streaming chat LLM engine supporting OpenAI-compatible SSE and Ollama NDJSON endpoints."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from reachy_assistant.config import Endpoint, LLMGenConfig
from reachy_assistant.voice.base import ChatMessage

logger = logging.getLogger(__name__)


class ChatLLM:
    """Implements LLMEngine over OpenAI-compatible or Ollama streaming HTTP APIs."""

    def __init__(
        self,
        primary: Endpoint,
        fallback: Endpoint | None = None,
        gen: LLMGenConfig | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._gen = gen if gen is not None else LLMGenConfig()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s))
        self.last_endpoint: str = ""

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    def _build_request(self, endpoint: Endpoint, messages: list[ChatMessage]) -> tuple[str, dict[str, Any]]:
        base_url = endpoint.url.rstrip("/")
        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
        if endpoint.api_style == "openai":
            url = f"{base_url}/v1/chat/completions"
            body: dict[str, Any] = {
                "model": endpoint.model,
                "messages": msg_dicts,
                "stream": True,
                "max_tokens": self._gen.max_tokens,
                "temperature": self._gen.temperature,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            return url, body
        if endpoint.api_style == "ollama":
            url = f"{base_url}/api/chat"
            body = {
                "model": endpoint.model,
                "messages": msg_dicts,
                "stream": True,
                "think": False,
                "options": {
                    "num_predict": self._gen.max_tokens,
                    "temperature": self._gen.temperature,
                },
            }
            return url, body
        raise ValueError(f"Unsupported LLM api_style: {endpoint.api_style!r}")

    async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Yield streamed text deltas; fall back once if primary fails to connect before first byte."""
        endpoints = [self._primary]
        if self._fallback is not None:
            endpoints.append(self._fallback)

        for idx, endpoint in enumerate(endpoints):
            has_fallback = idx < len(endpoints) - 1
            url, body = self._build_request(endpoint, messages)
            received_any = False

            try:
                async with self._client.stream("POST", url, json=body) as response:
                    response.raise_for_status()
                    self.last_endpoint = endpoint.url
                    logger.info(
                        "Streaming LLM response from %s (%s, model=%s)",
                        endpoint.url,
                        endpoint.api_style,
                        endpoint.model,
                    )
                    if endpoint.api_style == "openai":
                        async for line in response.aiter_lines():
                            received_any = True
                            stripped = line.strip()
                            if not stripped.startswith("data:"):
                                continue
                            payload = stripped[5:].strip()
                            if not payload:
                                continue
                            if payload == "[DONE]":
                                break
                            data = json.loads(payload)
                            choices = data.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content")
                            if isinstance(content, str) and content:
                                yield content
                    else:
                        async for line in response.aiter_lines():
                            received_any = True
                            stripped = line.strip()
                            if not stripped:
                                continue
                            data = json.loads(stripped)
                            msg = data.get("message") or {}
                            content = msg.get("content")
                            if isinstance(content, str) and content:
                                yield content
                            if data.get("done"):
                                break
                return
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                if received_any or not has_fallback:
                    raise
                logger.warning(
                    "Primary LLM endpoint %s failed before first byte (%s); retrying fallback %s",
                    endpoint.url,
                    exc,
                    endpoints[idx + 1].url,
                )
