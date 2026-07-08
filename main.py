"""
Sherlock — Interview Candidate Identification System
FastAPI backend: ingests simulated webhook events, runs them through the
fusion engine, and broadcasts live scoreboard updates over a WebSocket.
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from models import EVENT_MODELS
from fusion_engine import FusionEngine
import mock_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sherlock.main")

event_queue: asyncio.Queue = asyncio.Queue()
fusion_engine = FusionEngine()


class ConnectionManager:
    """Tracks connected dashboard WebSocket clients and fans out state updates."""

    def __init__(self):
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
        logger.info(f"Dashboard client connected. Total: {len(self.active)}")

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)
        logger.info(f"Dashboard client disconnected. Total: {len(self.active)}")

    async def broadcast(self, message: dict):
        payload = json.dumps(message, default=str)
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


def parse_event(raw: dict):
    event_type = raw.get("event_type")
    model = EVENT_MODELS.get(event_type)
    if model is None:
        raise ValueError(f"Unknown event_type: {event_type!r}")
    return model(**raw)


async def event_consumer():
    """Single-consumer loop: pulls raw events off the queue, runs fusion
    logic (which internally batches any LLM calls), and broadcasts the
    resulting scoreboard to every connected dashboard client."""
    while True:
        raw_event = await event_queue.get()
        try:
            event = parse_event(raw_event)
            state = await fusion_engine.process_event(event)
            if state is not None:
                await manager.broadcast(state)
        except (ValidationError, ValueError) as e:
            logger.warning(f"Dropping malformed event: {e}")
        except Exception:
            logger.exception("Unexpected error while processing event")
        finally:
            event_queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    consumer_task = asyncio.create_task(event_consumer())
    simulator_task = asyncio.create_task(mock_data.simulate(event_queue))
    logger.info("Sherlock backend started: consumer + simulator tasks running.")
    yield
    for t in (consumer_task, simulator_task):
        t.cancel()
    for t in (consumer_task, simulator_task):
        try:
            await t
        except asyncio.CancelledError:
            pass
    logger.info("Sherlock backend shut down cleanly.")


app = FastAPI(
    title="Sherlock - Interview Candidate Identification System",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return JSONResponse({"message": "Sherlock API is running. Dashboard not found in /static."})


@app.post("/webhook")
async def webhook(request: Request):
    """Simulated webhook ingestion endpoint. Accepts any of the five event
    payload shapes (discriminated by `event_type`) and queues them."""
    raw = await request.json()
    await event_queue.put(raw)
    return {"status": "queued", "event_type": raw.get("event_type")}


@app.get("/state")
async def get_state():
    """Polling fallback for clients that can't hold a WebSocket open."""
    return fusion_engine.snapshot()


@app.websocket("/ws/dashboard")
async def dashboard_ws(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Push current snapshot immediately so late-joining dashboards
        # don't have to wait for the next event to render anything.
        await websocket.send_text(json.dumps(fusion_engine.snapshot(), default=str))
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)