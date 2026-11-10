"""
FastAPI Backend Application for SFF-OD Research Portal.
Serves HTML dashboard, provides WebSocket stream, and polls hardware telemetry.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from utils.hardware import HardwareManager
from dashboard.broadcaster import broadcaster

BASE_DIR = Path(__file__).resolve().parent


async def poll_telemetry():
    while True:
        try:
            stats = HardwareManager.get_system_telemetry()
            await broadcaster.broadcast({"type": "telemetry", "data": stats})
        except Exception:
            pass
        await asyncio.sleep(1.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes broadcaster event loop and background telemetry poller."""
    loop = asyncio.get_running_loop()
    broadcaster.set_loop(loop)
    telemetry_task = asyncio.create_task(poll_telemetry())
    try:
        yield
    finally:
        telemetry_task.cancel()


app = FastAPI(title="SFF-OD Research Portal", version="2.0.0", lifespan=lifespan)

static_dir = BASE_DIR / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates_dir = BASE_DIR / "templates"
templates_dir.mkdir(parents=True, exist_ok=True)
templates = Jinja2Templates(directory=str(templates_dir))


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    """Serve the clean light academic research portal."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """WebSocket endpoint for real-time telemetry, trial results, and logs."""
    await broadcaster.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        broadcaster.disconnect(websocket)
