"""Loopback-only Studio API for local character generation."""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException

from img_sculptor import __version__
from img_sculptor.core.config import data_directory
from img_sculptor.core.hardware import inspect_hardware
from img_sculptor.core.provenance import ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_BYTES
from img_sculptor.core.schemas import GeneratorMode, PosePreset, QualityProfile, RenderBackend
from img_sculptor.pipeline.harness import create_asset

STUDIO_DIR = Path(__file__).resolve().parents[1] / "resources" / "studio"
OUTPUTS_DIR = data_directory() / "outputs"
MAX_UPLOAD_BYTES = 2 * MAX_IMAGE_BYTES
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 1024 * 1024

app = FastAPI(title="img-sculptor Studio", version=__version__)


class GenerationLimits:
    """Bound the request before multipart parsing and admit one generation per process."""

    def __init__(self, app):
        self.app = app
        self.busy = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/generate":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        origin = headers.get("origin")
        expected_origin = f'{scope["scheme"]}://{headers.get("host")}'
        if origin is not None and origin != expected_origin:
            await JSONResponse({"detail": "Open Studio on this server to submit images."}, 403)(scope, receive, send)
            return

        content_length = headers.get("content-length")
        if content_length is not None:
            if not content_length.isascii() or not content_length.isdecimal() or len(content_length) > 12:
                await JSONResponse({"detail": "Invalid Content-Length."}, 400)(scope, receive, send)
                return
            if int(content_length) > MAX_REQUEST_BYTES:
                await JSONResponse({"detail": "Upload request exceeds the total size limit."}, 413)(scope, receive, send)
                return

        if self.busy:
            await JSONResponse({"detail": "A generation is already running."}, 429)(scope, receive, send)
            return

        self.busy = True
        received = 0
        exceeded = False

        async def bounded_receive():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
            if received > MAX_REQUEST_BYTES:
                exceeded = True
                # Let Starlette close its temporary multipart files on parse failure.
                raise MultiPartException("Upload request exceeds the total size limit.")
            return message

        async def bounded_send(message):
            if exceeded and message["type"] == "http.response.start":
                message = {**message, "status": 413}
            await send(message)

        try:
            await self.app(scope, bounded_receive, bounded_send)
        finally:
            self.busy = False


app.add_middleware(GenerationLimits)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/studio-assets", StaticFiles(directory=STUDIO_DIR / "vendor"), name="studio-assets")


async def _save_upload(directory: Path, tag: str, upload: UploadFile, remaining: int) -> tuple[Path, int]:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(422, detail=f"Unsupported {tag} image extension.")
    dest = directory / f"{tag}{suffix}"
    written = 0
    with dest.open("wb") as stream:
        while chunk := await upload.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_IMAGE_BYTES:
                raise HTTPException(413, detail=f"Uploaded {tag} image exceeds 50 MB.")
            if written > remaining:
                raise HTTPException(413, detail="Reference images exceed 100 MB combined.")
            await asyncio.to_thread(stream.write, chunk)
    if not written:
        raise HTTPException(422, detail=f"The {tag} image is empty.")
    return dest, written


@app.get("/api/health")
def health():
    return {"status": "ok", "engine": "img-sculptor", "version": __version__}


@app.get("/api/doctor")
def doctor():
    return inspect_hardware(probe_tools=True).model_dump()


@app.post("/api/generate")
async def generate(
    prompt: str = Form("Fictional clothed survivor, 176cm, hazel eyes", max_length=4000),
    quality: QualityProfile = Form(QualityProfile.HIGH),
    render_backend: RenderBackend = Form(RenderBackend.AUTO),
    mode: GeneratorMode = Form(GeneratorMode.AUTO),
    simulate: bool = Form(False),
    atlas_anatomy: bool = Form(False),
    height_cm: float | None = Form(None, ge=120, le=220),
    muscle_mass: float | None = Form(None, ge=0, le=1),
    body_fat: float | None = Form(None, ge=0.05, le=0.45),
    skin_melanin: float | None = Form(None, ge=0, le=1),
    pore_detail: float | None = Form(None, ge=0, le=1),
    skin_template: Literal["auto", "adult_a", "adult_b", "mature"] | None = Form(None),
    skin_seed: int | None = Form(None, ge=0, le=2**31 - 1),
    face_resolution: Literal["1024", "2048", "4096", "8192"] | None = Form(None),
    pose: PosePreset | None = Form(None),
    image: UploadFile | None = File(None),
    front: UploadFile | None = File(None),
    side: UploadFile | None = File(None),
    back: UploadFile | None = File(None),
    held_out: UploadFile | None = File(None),
    face_front: UploadFile | None = File(None),
    face_side: UploadFile | None = File(None),
):
    if simulate and mode == GeneratorMode.MANNEQUIN:
        raise HTTPException(422, detail="Clothing dynamics require auto or clothed mode.")
    if mode == GeneratorMode.MANNEQUIN and (skin_template or skin_seed is not None or face_resolution):
        raise HTTPException(422, detail="Dedicated face options require auto or clothed mode.")
    job_id = uuid.uuid4().hex
    overrides = {
        key: value for key, value in {
            "height_cm": height_cm, "muscle_mass": muscle_mass, "body_fat": body_fat,
            "skin_melanin": skin_melanin, "pose": pose,
            "pore_detail": pore_detail, "skin_template": skin_template, "skin_seed": skin_seed,
            "face_resolution": int(face_resolution) if face_resolution else None,
        }.items() if value is not None
    }
    with tempfile.TemporaryDirectory(prefix="img-sculptor-upload-") as directory:
        views = {}
        remaining = MAX_UPLOAD_BYTES
        face_views = {}
        uploads = (("front", front or image), ("side", side), ("back", back),
                   ("three_quarter", held_out), ("face_front", face_front), ("face_side", face_side))
        for name, upload in uploads:
            if upload is not None:
                path, written = await _save_upload(Path(directory), name, upload, remaining)
                remaining -= written
                if name.startswith("face_"):
                    face_views[name.removeprefix("face_")] = path
                else:
                    views[name] = path
        try:
            manifest = await run_in_threadpool(
                create_asset, prompt, OUTPUTS_DIR / job_id, views=views, face_views=face_views, quality=quality,
                explicit_overrides=overrides, render_backend=render_backend, mode=mode,
                simulate=simulate, atlas_anatomy=atlas_anatomy,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(422, detail=str(exc)) from exc
    response_manifest = manifest.model_dump(mode="json")
    response_manifest["artifacts"] = {key: str(Path(path).relative_to(OUTPUTS_DIR / job_id)) for key, path in manifest.artifacts.items()}
    response_manifest["hardware"]["blender_path"] = None
    return {
        "job_id": job_id,
        "glb_url": f"/api/models/{job_id}/model.glb",
        "manifest": response_manifest,
    }


@app.get("/api/models/{job_id}/model.glb")
def get_glb(job_id: str):
    if len(job_id) not in (10, 32) or any(c not in "0123456789abcdef" for c in job_id):
        raise HTTPException(400, detail="Invalid job ID.")
    glb = OUTPUTS_DIR / job_id / "model.glb"
    if not glb.is_file() or not (glb.parent / "manifest.json").is_file():
        raise HTTPException(404, detail="Model not found.")
    return FileResponse(glb, media_type="model/gltf-binary", filename=f"{job_id}.glb")


@app.get("/")
def studio_ui():
    return FileResponse(
        STUDIO_DIR / "index.html", media_type="text/html",
        headers={"Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                 "style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self' blob:; "
                 "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"},
    )
