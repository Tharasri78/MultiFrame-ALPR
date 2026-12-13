"""Stage 3: Image Quality Analysis — Sharpness, Brightness, Contrast, Duplicate Removal, and Selection."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from app.config import PipelineConfig
from app.models.schemas import FrameQualityMetrics
from app.pipeline.stage1_input import encode_bgr_to_b64
from app.pipeline.stage2_detect import TrackedDetection


@dataclass
class QualityEvaluatedDetection:
    tracked: TrackedDetection
    metrics: FrameQualityMetrics


def _compute_crop_similarity(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
    """Compute normalized cross-correlation similarity between two plate crops."""
    ga = cv2.resize(cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY), (80, 24)).astype(np.float32)
    gb = cv2.resize(cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY), (80, 24)).astype(np.float32)
    ga -= ga.mean()
    gb -= gb.mean()
    denom = float(np.linalg.norm(ga) * np.linalg.norm(gb))
    if denom < 1e-6:
        return 1.0
    return float(np.sum(ga * gb) / denom)


def _score_quality(
    sharpness: float, brightness: float, contrast: float, config: PipelineConfig
) -> Tuple[float, str]:
    """Compute a 0-100 quality score and category (High/Medium/Low)."""
    sharp_norm = min(1.0, sharpness / max(1.0, config.high_quality_sharpness * 1.4))
    contrast_norm = min(1.0, contrast / 65.0)
    # Ideal brightness centered around 135
    bright_dist = abs(brightness - 135.0) / 135.0
    bright_norm = max(0.0, 1.0 - bright_dist)

    score = round(100.0 * (0.55 * sharp_norm + 0.25 * contrast_norm + 0.20 * bright_norm), 2)

    if sharpness >= config.high_quality_sharpness and contrast >= config.min_contrast * 1.4 and score >= 58.0:
        category = "High"
    elif sharpness >= config.min_laplacian_variance and score >= 34.0:
        category = "Medium"
    else:
        category = "Low"

    return score, category


def analyze_track_quality(
    detections: List[TrackedDetection], config: PipelineConfig
) -> List[QualityEvaluatedDetection]:
    """Evaluate quality metrics for all detections in a track and select candidate frames."""
    evaluated: List[QualityEvaluatedDetection] = []
    kept_crops: List[np.ndarray] = []

    for item in detections:
        crop = item.crop_bgr
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        score, category = _score_quality(sharpness, brightness, contrast, config)

        rejection_reason = None
        if sharpness < config.min_laplacian_variance:
            rejection_reason = f"Low sharpness ({sharpness:.1f} < {config.min_laplacian_variance})"
        elif brightness < config.min_brightness or brightness > config.max_brightness:
            rejection_reason = f"Poor brightness ({brightness:.1f})"
        elif contrast < config.min_contrast:
            rejection_reason = f"Low contrast ({contrast:.1f} < {config.min_contrast})"
        elif any(
            _compute_crop_similarity(crop, prev) >= config.duplicate_similarity_threshold
            for prev in kept_crops
        ):
            rejection_reason = "Near-duplicate crop"

        usable = rejection_reason is None
        if usable:
            kept_crops.append(crop)

        metrics = FrameQualityMetrics(
            frame_index=item.detection.frame_index,
            track_id=item.detection.track_id,
            sharpness_laplacian=round(sharpness, 2),
            brightness=round(brightness, 2),
            contrast=round(contrast, 2),
            quality_score=score,
            category=category,
            selected=False,
            rejection_reason=rejection_reason,
            crop_before_b64=encode_bgr_to_b64(crop, max_width=320),
        )
        evaluated.append(QualityEvaluatedDetection(tracked=item, metrics=metrics))

    # Select top usable frames up to max_candidate_frames
    usable_items = [e for e in evaluated if e.metrics.rejection_reason is None]
    usable_items.sort(key=lambda e: e.metrics.quality_score, reverse=True)

    if not usable_items and evaluated:
        # Fallback: select top 3 best available frames even if degraded, so feedback loop can act
        fallback_items = sorted(evaluated, key=lambda e: e.metrics.quality_score, reverse=True)
        for item in fallback_items[: min(3, len(fallback_items))]:
            item.metrics.selected = True
    else:
        for item in usable_items[: config.max_candidate_frames]:
            item.metrics.selected = True

    return evaluated
