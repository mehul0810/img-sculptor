"""FastAPI server exposing generation, validation, and Three.js AI Studio UI."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from img_sculptor.core.hardware import inspect_hardware
from img_sculptor.core.schemas import AnatomyGenome, PosePreset, QualityProfile
from img_sculptor.pipeline.harness import create_asset
from img_sculptor.vision.prompt_parser import parse_prompt_to_genome

ROOT_DIR = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = ROOT_DIR / "outputs"
UPLOADS_DIR = ROOT_DIR / "uploads"
FRONTEND_FILE = ROOT_DIR / "frontend" / "index.html"

app = FastAPI(title="img-sculptor AI 3D Anatomy Engine", version="0.1.0")


@app.get("/api/health")
def health():
    return {"status": "ok", "engine": "img-sculptor", "version": "0.1.0"}


@app.get("/api/doctor")
def doctor():
    return inspect_hardware().model_dump()


@app.post("/api/generate")
async def generate(
    prompt: str = Form("Athletic human character, 175cm, defined musculature"),
    quality: str = Form("high"),
    height_cm: Optional[float] = Form(None),
    muscle_mass: Optional[float] = Form(None),
    body_fat: Optional[float] = Form(None),
    skin_melanin: Optional[float] = Form(None),
    pose: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
):
    job_id = uuid.uuid4().hex[:10]
    out_dir = OUTPUTS_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_img: Optional[Path] = None
    if image is not None and image.filename:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(image.filename).suffix.lower() or ".png"
        saved_img = UPLOADS_DIR / f"{job_id}{suffix}"
        content = await image.read()
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Uploaded image exceeds 50MB limit.")
        saved_img.write_bytes(content)

    genome: AnatomyGenome = parse_prompt_to_genome(prompt)
    if height_cm is not None:
        genome.height_cm = max(120.0, min(220.0, height_cm))
    if muscle_mass is not None:
        genome.muscle_mass = max(0.0, min(1.0, muscle_mass))
    if body_fat is not None:
        genome.body_fat = max(0.05, min(0.45, body_fat))
    if skin_melanin is not None:
        genome.skin_melanin = max(0.0, min(1.0, skin_melanin))
    if pose is not None:
        genome.pose = PosePreset(pose)

    manifest = create_asset(
        prompt=prompt,
        output_dir=out_dir,
        image_path=saved_img,
        quality=QualityProfile(quality),
        genome_overrides=genome,
    )
    return {
        "job_id": job_id,
        "glb_url": f"/api/models/{job_id}/model.glb",
        "manifest": manifest.model_dump(),
    }


@app.get("/api/models/{job_id}/model.glb")
def get_glb(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid job_id")
    glb = OUTPUTS_DIR / job_id / "model.glb"
    if not glb.exists():
        raise HTTPException(status_code=404, detail="Model not found")
    return FileResponse(glb, media_type="model/gltf-binary", filename=f"{job_id}.glb")


@app.get("/", response_class=HTMLResponse)
def studio_ui():
    if FRONTEND_FILE.exists():
        return HTMLResponse(FRONTEND_FILE.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>img-sculptor API running</h1>")
