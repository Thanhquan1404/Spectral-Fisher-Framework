"""
Event Broadcaster for SFF-OD Research Portal.
Dispatches telemetry, metrics, and logs to connected WebSockets.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional
from fastapi import WebSocket


class Broadcaster:
    """Manages active WebSockets and broadcasts JSON events."""

    def __init__(self) -> None:
        self.active_sockets: List[WebSocket] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active_sockets.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active_sockets:
            self.active_sockets.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self.active_sockets:
            return
        msg = json.dumps(payload, default=str)
        for ws in list(self.active_sockets):
            try:
                await ws.send_text(msg)
            except Exception:
                self.disconnect(ws)

    def broadcast_sync(self, payload: Dict[str, Any]) -> None:
        """Safe thread-safe broadcast for synchronous runner callbacks."""
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self._loop)


broadcaster = Broadcaster()
