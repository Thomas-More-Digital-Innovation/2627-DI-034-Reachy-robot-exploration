"""Thread-safe async pub/sub hub for WebSocket event broadcasting."""

from __future__ import annotations

import asyncio
from typing import Any


class EventHub:
    """Broadcasts JSON-serializable event dicts to subscribed asyncio queues."""

    def __init__(self, maxsize: int = 200) -> None:
        self._maxsize = maxsize
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def bind(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Bind this hub to an event loop (defaults to the currently running loop)."""
        self._loop = loop if loop is not None else asyncio.get_running_loop()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """Register a new bounded subscriber queue (must be called on the event loop)."""
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._maxsize)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a subscriber queue."""
        self._subscribers.discard(q)

    def publish(self, event: dict[str, Any]) -> None:
        """Publish an event safely from any thread or coroutine."""
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
                self._loop = loop
            except RuntimeError:
                return

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is loop:
            self._deliver(event)
        elif not loop.is_closed():
            loop.call_soon_threadsafe(self._deliver, event)

    def _deliver(self, event: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
