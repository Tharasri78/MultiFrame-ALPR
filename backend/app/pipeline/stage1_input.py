"""Stage 1: Data Input — Video and Still Image Ingestion with Frame Metadata."""

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Tuple

import cv2
import numpy as np

from app.config import PipelineConfig
from app.models.schemas import FrameMetadata

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class SampledFrame:
    metadata: FrameMetadata
    image_bgr: np.ndarray


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.cc."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:05.2f}"


def encode_bgr_to_b64(image_bgr: np.ndarray, max_width: int = 960) -> str:
    """Encode an OpenCV BGR image as a base64 PNG data URL."""
    if image_bgr is None or image_bgr.size == 0:
        return ""
    h, w = image_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        image_bgr = cv2.resize(image_bgr, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_input_frames(
    file_path: Path, config: PipelineConfig
) -> Tuple[Literal["video", "image"], List[SampledFrame]]:
    """Load frames from a video file or a single still image."""
    suffix = file_path.suffix.lower()

    if suffix in IMAGE_EXTENSIONS:
        img = cv2.imread(str(file_path))
        if img is None:
            raise ValueError(f"Could not read image file: {file_path}")
        h, w = img.shape[:2]
        meta = FrameMetadata(
            frame_index=0,
            timestamp_sec=0.0,
            timestamp_str=format_timestamp(0.0),
            width=w,
            height=h,
        )
        return "image", [SampledFrame(metadata=meta, image_bgr=img)]

    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {suffix}")

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {file_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames: List[SampledFrame] = []
    idx = 0

    try:
        while len(frames) < config.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % config.frame_sample_stride == 0:
                t_sec = idx / fps
                h, w = frame.shape[:2]
                meta = FrameMetadata(
                    frame_index=idx,
                    timestamp_sec=round(t_sec, 3),
                    timestamp_str=format_timestamp(t_sec),
                    width=w,
                    height=h,
                )
                frames.append(SampledFrame(metadata=meta, image_bgr=frame))
            idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames could be extracted from video: {file_path}")

    return "video", frames
