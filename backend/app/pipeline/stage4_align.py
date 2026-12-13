"""Stage 4: Plate Alignment and Preprocessing — Deskew, Denoise, CLAHE, and Sharpening."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from app.config import PipelineConfig
from app.models.schemas import PreprocessedFrameResult
from app.pipeline.stage1_input import encode_bgr_to_b64
from app.pipeline.stage3_quality import QualityEvaluatedDetection


@dataclass
class PreprocessedPlateData:
    evaluated: QualityEvaluatedDetection
    before_bgr: np.ndarray
    after_bgr: np.ndarray
    schema: PreprocessedFrameResult


def estimate_skew_angle(plate_bgr: np.ndarray) -> float:
    """Estimate plate tilt angle in degrees using foreground bounding orientation."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180.0, threshold=35, minLineLength=max(20, plate_bgr.shape[1] // 4), maxLineGap=10
    )
    angles: List[float] = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = line
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) < 5:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if -20.0 <= angle <= 20.0:
                angles.append(angle)
    if not angles:
        return 0.0
    median_angle = float(np.median(angles))
    return 0.0 if abs(median_angle) < 1.0 else round(median_angle, 2)


def deskew_plate(plate_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate plate around its center to correct tilt."""
    if abs(angle_deg) < 0.5:
        return plate_bgr
    h, w = plate_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        plate_bgr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_plate_image(
    plate_bgr: np.ndarray, config: PipelineConfig
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resize, deskew, denoise, apply CLAHE, and sharpen a plate crop."""
    target_size = (config.target_plate_width, config.target_plate_height)
    resized_before = cv2.resize(plate_bgr, target_size, interpolation=cv2.INTER_CUBIC)
    processed = resized_before.copy()

    angle = 0.0
    if config.enable_deskew:
        angle = estimate_skew_angle(processed)
        processed = deskew_plate(processed, angle)

    if config.enable_denoise:
        processed = cv2.bilateralFilter(processed, d=5, sigmaColor=45, sigmaSpace=45)

    if config.enable_clahe:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 4))
        l_enhanced = clahe.apply(l_chan)
        processed = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    if config.enable_sharpen:
        gaussian = cv2.GaussianBlur(processed, (0, 0), sigmaX=1.2)
        processed = cv2.addWeighted(processed, 1.45, gaussian, -0.45, 0)

    return resized_before, processed, angle


def preprocess_selected_frames(
    evaluated_items: List[QualityEvaluatedDetection], config: PipelineConfig
) -> List[PreprocessedPlateData]:
    """Run alignment and preprocessing on all selected candidate frames."""
    selected = [e for e in evaluated_items if e.metrics.selected]
    results: List[PreprocessedPlateData] = []

    for item in selected:
        before_bgr, after_bgr, angle = preprocess_plate_image(item.tracked.crop_bgr, config)
        schema = PreprocessedFrameResult(
            frame_index=item.metrics.frame_index,
            track_id=item.metrics.track_id,
            deskew_angle_deg=angle,
            crop_before_b64=encode_bgr_to_b64(before_bgr, max_width=360),
            crop_after_b64=encode_bgr_to_b64(after_bgr, max_width=360),
        )
        results.append(
            PreprocessedPlateData(
                evaluated=item,
                before_bgr=before_bgr,
                after_bgr=after_bgr,
                schema=schema,
            )
        )

    return results
