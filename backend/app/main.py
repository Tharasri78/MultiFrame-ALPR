"""FastAPI Server for the Recognition-Guided Multi-Frame ALPR System."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import DEFAULT_DEMO_VIDEO, PipelineConfig
from app.models.schemas import PipelineResponse
from app.pipeline.orchestrator import run_alpr_pipeline
from app.pipeline.stage2_detect import PlateDetectorTracker
from app.pipeline.stage5_ocr import OCRAdapter, create_ocr_engine

app = FastAPI(
    title="Recognition-Guided Multi-Frame ALPR API",
    version="1.0.0",
    description="9-stage ALPR pipeline with Recognition-Guided Feedback Loop.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cached detector and OCR engines keyed by config signature
_DETECTOR_CACHE: Dict[str, PlateDetectorTracker] = {}
_OCR_CACHE: Dict[str, OCRAdapter] = {}


def _get_detector(cfg: PipelineConfig) -> PlateDetectorTracker:
    key = cfg.yolo_model_path or "default"
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = PlateDetectorTracker(cfg)
    return _DETECTOR_CACHE[key]


def _get_ocr(cfg: PipelineConfig) -> OCRAdapter:
    key = f"{cfg.ocr_engine}:{cfg.fallback_ocr_engine}"
    if key not in _OCR_CACHE:
        _OCR_CACHE[key] = create_ocr_engine(cfg)
    return _OCR_CACHE[key]


def _parse_config(config_json: Optional[str]) -> PipelineConfig:
    if not config_json:
        return PipelineConfig()
    try:
        return PipelineConfig(**json.loads(config_json))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config_json: {exc}") from exc


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "demo_video_ready": DEFAULT_DEMO_VIDEO.exists(),
        "demo_video_path": str(DEFAULT_DEMO_VIDEO),
    }


@app.get("/api/config", response_model=PipelineConfig)
def get_default_config():
    return PipelineConfig()


@app.post("/api/process", response_model=PipelineResponse)
async def process_media(
    file: UploadFile = File(...),
    config_json: Optional[str] = Form(default=None),
):
    cfg = _parse_config(config_json)
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        return run_alpr_pipeline(
            tmp_path,
            config=cfg,
            ocr_engine=_get_ocr(cfg),
            detector=_get_detector(cfg),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/demo", response_model=PipelineResponse)
def run_builtin_demo(config_json: Optional[str] = Form(default=None)):
    cfg = _parse_config(config_json)
    if not DEFAULT_DEMO_VIDEO.exists():
        from scripts.generate_test_video import generate_demo_video

        generate_demo_video(DEFAULT_DEMO_VIDEO)

    return run_alpr_pipeline(
        DEFAULT_DEMO_VIDEO,
        config=cfg,
        ocr_engine=_get_ocr(cfg),
        detector=_get_detector(cfg),
    )
