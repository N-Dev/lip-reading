"""HTTP server: serves the web app and runs lip reading on mouth-crop clips."""

from __future__ import annotations

import io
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


GRID_COLS = 16  # frames per row when a clip is sent as one JPEG


def _decode_jpeg_grid(body: bytes, frames: int) -> np.ndarray:
    """A clip sent as one JPEG: frames in reading order, GRID_COLS per row.
    About 4x smaller than raw bytes, which matters on phone uploads; on our
    test clips quality 95 gave the same word error rate as raw."""
    from PIL import Image

    rows = -(-frames // GRID_COLS)
    cols = min(frames, GRID_COLS)
    try:
        img = Image.open(io.BytesIO(body))
        if img.format != "JPEG" or img.size != (cols * CROP, rows * CROP):
            raise ValueError(f"expected a {cols * CROP}x{rows * CROP} JPEG")
        grid = np.asarray(img.convert("L"))
    except Exception as err:
        raise HTTPException(400, f"bad JPEG clip: {err}")
    tiles = grid.reshape(rows, CROP, cols, CROP).swapaxes(1, 2).reshape(rows * cols, CROP, CROP)
    return np.ascontiguousarray(tiles[:frames])


@app.post("/api/transcribe")
async def transcribe(request: Request, frames: int = Query(..., ge=1)) -> dict:
    """Body: grayscale mouth crops at 25 fps, `frames` x 96 x 96, either raw
    uint8 bytes or (Content-Type image/jpeg) one JPEG with GRID_COLS frames
    per row."""
    if not reader.ready:
        raise HTTPException(503, reader.error or "model not loaded")
    if frames > MAX_SECONDS * FPS:
        raise HTTPException(413, f"clip longer than {MAX_SECONDS:.0f}s; split it first")
    body = await request.body()
    jpeg = request.headers.get("content-type", "").startswith("image/jpeg")
    if jpeg and len(body) > frames * CROP * CROP:
        raise HTTPException(400, "JPEG larger than the raw clip")
    if not jpeg and len(body) != frames * CROP * CROP:
        raise HTTPException(400, f"expected {frames * CROP * CROP} bytes, got {len(body)}")
    if frames < MIN_FRAMES:
        return {"text": "", "frames": frames, "seconds": 0.0}
    global _waiting
    if _waiting >= MAX_QUEUE:
        raise HTTPException(429, "server busy, try again in a moment")
    if jpeg:
        clip = await run_in_threadpool(_decode_jpeg_grid, body, frames)
    else:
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
