"""Local web API. One reconstruction runs at a time; results live in ./data/projects."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from queue import Queue

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .customise import Look, export_glb, export_obj
from .preprocess import VIEW_LABELS

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GARAGESPLAT_DATA", ROOT / "data")) / "projects"
WEB = ROOT / "frontend/dist"
FILES = {"initial.glb", "refined.glb", "albedo.png", "masks.png", "provenance.png", "report.json"}
MAX_PHOTOS, MAX_BYTES = 6, 40 * 1024 * 1024

app = FastAPI(title="GarageSplat")
_queue: Queue = Queue()
_state: dict[str, dict] = {}
_inspect_lock = threading.Lock()


@app.middleware("http")
async def local_only(request: Request, call_next):
    """The API is for this machine's own page: refuse other hosts (DNS rebinding) and cross-site posts."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    origin = request.headers.get("origin")
    if host not in ("127.0.0.1", "localhost", "testserver"):
        return JSONResponse({"detail": "forbidden host"}, 403)
    if origin and not re.fullmatch(r"https?://(127\.0\.0\.1|localhost)(:\d+)?", origin):
        return JSONResponse({"detail": "forbidden origin"}, 403)
    return await call_next(request)


def _dir(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", pid) or not (DATA / pid).is_dir():
        raise HTTPException(404, "No such project")
    return DATA / pid


def _worker() -> None:
    while True:
        pid, photos, slots, preset, backend = _queue.get()
        st = _state[pid]
        try:
            from .pipeline import Reconstruction

            def progress(text, frac, extra):
                st.update(stage=text, progress=round(frac, 3), **extra)

            st.update(status="running", started=time.time())
            with _inspect_lock:
                Reconstruction(DATA / pid, preset, backend, progress).run(photos, slots)
            st.update(status="done", progress=1.0)
        except Exception as e:
            traceback.print_exc()
            st.update(status="failed", error=str(e) or type(e).__name__)
        finally:
            from .memory import release
            release()


threading.Thread(target=_worker, daemon=True).start()


async def _save(files: list[UploadFile], folder: Path) -> list[tuple[str, Path]]:
    if not 1 <= len(files) <= MAX_PHOTOS:
        raise HTTPException(400, f"Upload between 1 and {MAX_PHOTOS} photos")
    folder.mkdir(parents=True)
    out = []
    try:
        for i, f in enumerate(files):
            data = await f.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise HTTPException(413, f"{f.filename} is larger than 40 MB")
            p = folder / f"photo_{i}"
            p.write_bytes(data)
            from .preprocess import load_photo
            try:
                im = load_photo(p)
            except Exception:
                raise HTTPException(415, f"{f.filename} is not a readable image")
            if min(im.size) < 200:
                raise HTTPException(415, f"{f.filename} is too small")
            out.append((Path(f.filename or f"Photo {i + 1}").stem[:40], p))
    except HTTPException:
        shutil.rmtree(folder)
        if folder.parent.parent == DATA:  # the project created for this upload is now empty
            folder.parent.rmdir()
        raise
    return out


@app.get("/api/system")
def system() -> dict:
    from .backends import REGISTRY
    from .memory import available_gb
    from .pipeline import PRESETS, fit_to_memory
    free = available_gb()
    engines = []
    for k, b in REGISTRY.items():
        ok, why = b.availability()
        engines.append({"id": k, "label": b.label, "available": ok, "detail": why, "license": b.license})
    return {"free_gb": round(free, 1), "engines": engines,
            "presets": [{"id": k, "label": p.label, "notes": fit_to_memory(p, free)[1]} for k, p in PRESETS.items()]}


@app.post("/api/inspect")
async def inspect(photos: list[UploadFile] = File(...)) -> dict:
    """Capture feedback before committing to a reconstruction."""
    import anyio
    tmp = DATA.parent / "tmp" / uuid.uuid4().hex
    saved = await _save(photos, tmp)

    def work():
        from .preprocess import choose_primary, load_photo, prepare
        with _inspect_lock:
            views = prepare([(n, load_photo(p)) for n, p in saved])
        return {"photos": [{"facing": v.facing, "score": v.quality["score"], "warnings": v.warnings, "sure": v.hint_confidence > 0.6} for v in views],
                "primary": choose_primary(views), "advice": advice([v.facing for v in views if v.quality["score"] > 0])}

    try:
        return await anyio.to_thread.run_sync(work)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def advice(facings: list[str]) -> str:
    f = set(facings)
    if not f:
        return "No vehicle found yet. Try a photo showing the whole car."
    front, rear = any("front" in x for x in f), any("rear" in x for x in f)
    side = any(x in f for x in ("left", "right"))
    if not front: return "Add a front three-quarter photo for the best result."
    if not rear: return "Add a photo of the rear: it is guessed otherwise."
    if not side: return "Good coverage. A straight side photo would sharpen proportions."
    return "Great coverage."


@app.post("/api/projects")
async def create(photos: list[UploadFile] = File(...), preset: str = Form("balanced"), backend: str = Form("auto"), slots: str = Form("")) -> dict:
    from .backends import REGISTRY
    from .pipeline import PRESETS
    if preset not in PRESETS or (backend != "auto" and backend not in REGISTRY):
        raise HTTPException(400, "Unknown preset or engine")
    names = [s if s in VIEW_LABELS else None for s in slots.split(",")] if slots else [None] * len(photos)
    if len(names) != len(photos):
        raise HTTPException(400, "slots must match photos")
    pid = uuid.uuid4().hex[:12]
    saved = await _save(photos, DATA / pid / "photos")
    _state[pid] = {"id": pid, "status": "queued", "stage": "Waiting", "progress": 0.0, "created": time.time(), "preset": preset}
    _queue.put((pid, saved, names, preset, backend))
    return _state[pid]


@app.get("/api/projects/{pid}")
def status(pid: str) -> dict:
    d = _dir(pid)
    st = dict(_state.get(pid) or {"id": pid, "status": "done" if (d / "refined.glb").exists() else "failed", "error": "Interrupted"})
    if st["status"] == "running":
        st["elapsed"] = round(time.time() - st["started"], 1)
    if st["status"] == "done":
        st["report"] = json.loads((d / "report.json").read_text())
    return st


@app.get("/api/projects")
def recent() -> list[dict]:
    out = []
    for d in DATA.glob("*"):
        if (d / "refined.glb").exists():
            out.append({"id": d.name, "created": (d / "refined.glb").stat().st_mtime})
    return sorted(out, key=lambda x: -x["created"])[:12]


@app.get("/api/projects/{pid}/files/{name}")
def file(pid: str, name: str) -> FileResponse:
    p = _dir(pid) / name
    if name not in FILES or not p.exists():
        raise HTTPException(404, "No such file")
    return FileResponse(p, headers={"Cache-Control": "no-cache"})


@app.get("/api/projects/{pid}/photos/{i}")
def photo(pid: str, i: int) -> FileResponse:
    p = _dir(pid) / "photos" / f"photo_{i}"
    if not p.exists():
        raise HTTPException(404, "No such photo")
    cached = p.with_name(f"thumb_{i}.jpg")
    if not cached.exists():  # normalises HEIC and strips metadata
        from .preprocess import load_photo
        im = load_photo(p)
        im.thumbnail((900, 900))
        im.save(cached, quality=88)
    return FileResponse(cached, media_type="image/jpeg")


class ExportRequest(BaseModel):
    format: str = "glb"
    paint: str | None = None
    finish: str = "gloss"
    wheels: str = "original"
    tint: float = 0.0
    chrome_delete: bool = False
    ride_height: float = 0.0


@app.post("/api/projects/{pid}/export")
def export(pid: str, r: ExportRequest) -> FileResponse:
    d = _dir(pid)
    if not (d / "model.npz").exists():
        raise HTTPException(409, "The model is not finished")
    try:
        look = Look(r.paint, r.finish, r.wheels, r.tint, r.chrome_delete, r.ride_height).validate()
    except ValueError as e:
        raise HTTPException(400, str(e))
    if r.format == "glb":
        return FileResponse(export_glb(d, d / "export.glb", look), filename="vehicle.glb", media_type="model/gltf-binary")
    if r.format == "obj":
        return FileResponse(export_obj(d, d / "export.zip", look), filename="vehicle_obj.zip", media_type="application/zip")
    raise HTTPException(400, "format must be glb or obj")


@app.delete("/api/projects/{pid}")
def delete(pid: str) -> dict:
    d = _dir(pid)
    if _state.get(pid, {}).get("status") in ("queued", "running"):
        raise HTTPException(409, "Still running")
    shutil.rmtree(d)
    _state.pop(pid, None)
    return {"deleted": pid}


@app.get("/api/wheels/{style}.png")
def wheel(style: str) -> FileResponse:
    from PIL import Image

    from .customise import WHEEL_STYLES, wheel_face
    if style not in WHEEL_STYLES[1:]:
        raise HTTPException(404, "Unknown style")
    p = DATA.parent / "cache" / f"wheel_{style}.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((wheel_face(style) * 255).astype("uint8")).save(p)
    return FileResponse(p)


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
