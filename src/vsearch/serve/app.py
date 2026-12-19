"""HTTP API and web UI.

GET  /                       the web UI
GET  /health                 index size, kind, embedding dimension
POST /api/propose            image -> candidate object boxes (detector + SCDA)
POST /api/search             image [+ box, k, verify, expand] -> ranked results with timings
GET  /api/image/{id}         gallery thumbnail (JPEG)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from ..data.images import decode_rgb, load_rgb, resize_short
from ..engine import SearchEngine, results_to_json

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 12 * 2**20


def _read_image(data: bytes):
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD // 2**20} MB")
    try:
        return decode_rgb(data)
    except ValueError as e:
        raise HTTPException(400, "not a decodable image") from e


def _parse_box(box: str | None, shape) -> tuple[float, float, float, float] | None:
    if not box:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box.split(","))
    except ValueError as e:
        raise HTTPException(400, "box must be 'x1,y1,x2,y2'") from e
    h, w = shape[:2]
    x1, x2 = sorted((max(0.0, min(w, x1)), max(0.0, min(w, x2))))
    y1, y2 = sorted((max(0.0, min(h, y1)), max(0.0, min(h, y2))))
    if x2 - x1 < 8 or y2 - y1 < 8:
        raise HTTPException(400, "box is smaller than 8 px")
    return x1, y1, x2, y2


def create_app(engine: SearchEngine) -> FastAPI:
    app = FastAPI(title="Visual search", version="0.1.0")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @lru_cache(maxsize=2048)
    def thumbnail(i: int) -> bytes:
        image = resize_short(load_rgb(engine._image_path(i)), 224)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise HTTPException(500, "could not encode thumbnail")
        return buf.tobytes()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "gallery": len(engine.gallery),
            "index": engine.index.kind,
            "dim": engine.embedder.dim,
            "detector": engine.detector is not None,
        }

    @app.post("/api/propose")
    def propose(file: Annotated[UploadFile, File()]) -> dict:
        image = _read_image(file.file.read())
        proposals = engine.propose(image)
        return {
            "width": image.shape[1],
            "height": image.shape[0],
            "proposals": [{"box": p.box, "score": p.score, "label": p.label, "source": p.source} for p in proposals],
        }

    @app.post("/api/search")
    def search(
        file: Annotated[UploadFile, File()],
        box: Annotated[str | None, Form()] = None,
        k: Annotated[int, Form()] = 24,
        verify: Annotated[bool, Form()] = False,
        expand: Annotated[bool, Form()] = False,
    ) -> dict:
        image = _read_image(file.file.read())
        results, timing = engine.search(
            image, _parse_box(box, image.shape), k=max(1, min(k, 100)), expand=expand, verify_top=20 if verify else 0
        )
        return {"results": results_to_json(results), "timing": {k: round(v, 1) for k, v in timing.items()}}

    @app.get("/api/image/{image_id}")
    def image(image_id: int) -> Response:
        if not 0 <= image_id < len(engine.gallery):
            raise HTTPException(404, "no such image")
        return Response(thumbnail(image_id), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    return app
