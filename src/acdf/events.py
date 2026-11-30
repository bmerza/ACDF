"""Event bus for the live dashboard (SSE)."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections import deque
from typing import Any

from .config import SSE_HISTORY


class EventBus:
    def __init__(self, maxlen: int = SSE_HISTORY) -> None:
        self.history: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.subscribers: set[asyncio.Queue] = set()
        self._counter = itertools.count(1)
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self.subscribers.discard(queue)

    async def publish(self, event_type: str, payload: dict[str, Any] | None = None) -> dict:
        event = {
            "id": next(self._counter),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "type": event_type,
            "payload": payload or {},
        }
        self.history.append(event)
        for queue in tuple(self.subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # The client is too slow; let it reconnect and replay from the snapshot.
                self.unsubscribe(queue)
        return event

    def publish_threadsafe(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        """Called from the training thread."""
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(
            lambda: asyncio.create_task(self.publish(event_type, payload))
        )

    def snapshot(self) -> list[dict]:
        return list(self.history)


def sse_frame(event: dict) -> str:
    import json

    return f"id: {event['id']}\nevent: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
