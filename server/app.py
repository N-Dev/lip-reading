"""HTTP server: serves the web app and runs lip reading on mouth-crop clips."""

from __future__ import annotations

import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from .cleanup import Cleaner
from .vsr import CROP, FPS, LipReader

mimetypes.add_type("application/manifest+json", ".webmanifest")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_SECONDS = float(os.environ.get("LIPREAD_MAX_SECONDS", 30))
MIN_FRAMES = 8
# A public server gets requests from many people; beyond this many waiting
# clips, answer "busy" instead of queueing forever.
MAX_QUEUE = int(os.environ.get("LIPREAD_MAX_QUEUE", 8))
_waiting = 0

reader = LipReader()
cleaner: Cleaner | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global cleaner
    await run_in_threadpool(reader.load)
    print(f"[lipread] {reader.status()}")
    cleaner = await run_in_threadpool(Cleaner)
    print(f"[lipread] AI clean-up: {cleaner.status()}")
    yield


app = FastAPI(title="Lip Reader", lifespan=lifespan)


@app.get("/api/status")
def status() -> dict:
    return {**reader.status(), "fps": FPS, "crop": CROP, "max_seconds": MAX_SECONDS,
            "cleanup": cleaner.status() if cleaner else {"available": False, "error": "starting"}}


@app.post("/api/transcribe")
async def transcribe(request: Request, frames: int = Query(..., ge=1)) -> dict:
    """Body: raw uint8 grayscale mouth crops, `frames` x 96 x 96, at 25 fps."""
    if not reader.ready:
        raise HTTPException(503, reader.error or "model not loaded")
    if frames > MAX_SECONDS * FPS:
        raise HTTPException(413, f"clip longer than {MAX_SECONDS:.0f}s; split it first")
    body = await request.body()
    if len(body) != frames * CROP * CROP:
        raise HTTPException(400, f"expected {frames * CROP * CROP} bytes, got {len(body)}")
    if frames < MIN_FRAMES:
        return {"text": "", "frames": frames, "seconds": 0.0}
    global _waiting
    if _waiting >= MAX_QUEUE:
        raise HTTPException(429, "server busy, try again in a moment")
    clip = np.frombuffer(body, dtype=np.uint8).reshape(frames, CROP, CROP)
    _waiting += 1
    try:
        result = await run_in_threadpool(reader.transcribe, clip)
    finally:
        _waiting -= 1
    return {"text": result.text, "frames": result.frames, "seconds": round(result.seconds, 3)}


class CleanupRequest(BaseModel):
    text: str = Field(max_length=1000)
    context: list[str] = Field(default_factory=list, max_length=10)


@app.post("/api/cleanup")
async def cleanup(req: CleanupRequest) -> dict:
    """Correct one transcript line with Claude (see server/cleanup.py)."""
    if not cleaner or not cleaner.available:
        raise HTTPException(503, (cleaner and cleaner.error) or "AI clean-up unavailable")
    try:
        text = await run_in_threadpool(cleaner.clean, req.text, [c[:1000] for c in req.context])
    except Exception as err:
        print(f"[lipread] clean-up failed: {err!r}")
        raise HTTPException(502, "AI clean-up failed; showing the raw transcript")
    return {"text": text, "changed": text != req.text.strip()}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
