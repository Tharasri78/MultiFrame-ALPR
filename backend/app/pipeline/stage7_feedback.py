"""Stage 7: Recognition-Guided Feedback Loop (Proposed Contribution)."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import PipelineConfig
from app.models.schemas import (
    FeedbackIterationLog,
    FeedbackLoopResult,
    FrameOCRResult,
    UncertaintyAnalysisResult,
)
from app.pipeline.stage1_input import encode_bgr_to_b64
from app.pipeline.stage4_align import PreprocessedPlateData
from app.pipeline.stage5_ocr import OCRAdapter, normalize_plate_text
from app.pipeline.stage6_uncertainty import analyze_uncertainty

ENHANCEMENT_PROFILES = [
    "Iter 1: Targeted CLAHE + Mild Unsharp Mask",
    "Iter 2: 2x Bicubic Super-Res + Bilateral Denoise + Strong Sharpen",
    "Iter 3: Multi-Frame Alignment Fusion + High-Contrast De-blur",
]


def _apply_progressive_enhancement(
    plate_bgr: np.ndarray,
    iteration: int,
    supporting_plates: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Apply progressive enhancement profile for feedback iteration 1..3."""
    img = plate_bgr.copy()

    if iteration == 1:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 3))
        img = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        return cv2.addWeighted(img, 1.55, blur, -0.55, 0)

    if iteration == 2:
        h, w = img.shape[:2]
        upscaled = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        denoised = cv2.bilateralFilter(upscaled, d=7, sigmaColor=55, sigmaSpace=55)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 4))
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(enhanced, (0, 0), 1.4)
        sharpened = cv2.addWeighted(enhanced, 1.75, blur, -0.75, 0)
        return cv2.resize(sharpened, (w, h), interpolation=cv2.INTER_AREA)

    # Iteration 3: Multi-frame temporal fusion + strong unsharp & contrast stretch
    h, w = img.shape[:2]
    if supporting_plates and len(supporting_plates) >= 2:
        aligned_stack = [
            cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            for p in supporting_plates[:4]
        ]
        fused = np.mean(aligned_stack, axis=0).astype(np.uint8)
    else:
        fused = img

    upscaled = cv2.resize(fused, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    # Contrast stretch (2nd to 98th percentile)
    p2, p98 = np.percentile(gray, (2, 98))
    if p98 > p2 + 5:
        stretched = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    else:
        stretched = gray
    bgr_stretched = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
    blur = cv2.GaussianBlur(bgr_stretched, (0, 0), 1.5)
    sharpened = cv2.addWeighted(bgr_stretched, 1.9, blur, -0.9, 0)
    return cv2.resize(sharpened, (w, h), interpolation=cv2.INTER_AREA)


def _crop_uncertain_char_region(
    plate_bgr: np.ndarray,
    position: int,
    total_chars: int,
    char_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Hybrid localization: use OCR char bbox if available, else uniform/projection segmentation."""
    h, w = plate_bgr.shape[:2]
    if char_bbox is not None:
        x1, y1, x2, y2 = char_bbox
        pad_x = max(4, int((x2 - x1) * 0.25))
        return plate_bgr[max(0, y1) : min(h, y2), max(0, x1 - pad_x) : min(w, x2 + pad_x)].copy()

    n = max(1, total_chars)
    char_w = w / float(n)
    x1 = max(0, int((position - 0.2) * char_w))
    x2 = min(w, int((position + 1.2) * char_w))
    return plate_bgr[:, x1:x2].copy()


def run_feedback_loop(
    preprocessed_frames: List[PreprocessedPlateData],
    baseline_uncertainty: UncertaintyAnalysisResult,
    frame_quality_scores: Dict[int, float],
    ocr_engine: OCRAdapter,
    config: PipelineConfig,
) -> Tuple[FeedbackLoopResult, UncertaintyAnalysisResult]:
    """Execute the Recognition-Guided Feedback Loop if baseline uncertainty exists."""
    initial_plate = baseline_uncertainty.baseline_consensus_plate
    if not baseline_uncertainty.has_uncertainty or not preprocessed_frames:
        return (
            FeedbackLoopResult(
                triggered=False,
                iterations_run=0,
                initial_plate=initial_plate,
                updated_plate=initial_plate,
                resolved_all=True,
                logs=[],
            ),
            baseline_uncertainty,
        )

    # Sort frames by quality score descending to pick best supporting frames
    ranked_frames = sorted(
        preprocessed_frames,
        key=lambda f: frame_quality_scores.get(f.evaluated.metrics.frame_index, 0.0),
        reverse=True,
    )
    supporting = ranked_frames[: config.top_supporting_frames]
    supporting_indices = [f.evaluated.metrics.frame_index for f in supporting]
    supporting_plates_bgr = [f.after_bgr for f in supporting]

    current_uncertainty = baseline_uncertainty
    logs: List[FeedbackIterationLog] = []

    for iteration in range(1, config.max_feedback_iterations + 1):
        if not current_uncertainty.has_uncertainty:
            break

        targeted_positions = [u.position for u in current_uncertainty.uncertain_positions]
        before_text = current_uncertainty.baseline_consensus_plate
        avg_conf_before = (
            float(np.mean([r.overall_confidence for r in current_uncertainty.frame_ocr_results]))
            if current_uncertainty.frame_ocr_results
            else 0.0
        )

        # Capture visual crop of first uncertain position on the best supporting frame
        primary_pos = targeted_positions[0] if targeted_positions else 0
        best_frame = supporting[0]
        best_ocr_prev = next(
            (
                r
                for r in current_uncertainty.frame_ocr_results
                if r.frame_index == best_frame.evaluated.metrics.frame_index
            ),
            None,
        )
        char_bbox = (
            best_ocr_prev.characters[primary_pos].bbox
            if best_ocr_prev and primary_pos < len(best_ocr_prev.characters)
            else None
        )
        total_len = max(len(before_text), 10)
        char_crop_before = _crop_uncertain_char_region(
            best_frame.after_bgr, primary_pos, total_len, char_bbox
        )
        char_crop_after = _apply_progressive_enhancement(char_crop_before, iteration)

        # Apply targeted enhancement to supporting frames and re-run OCR
        updated_ocr_results: List[FrameOCRResult] = []
        for frame_data in supporting:
            enhanced_plate = _apply_progressive_enhancement(
                frame_data.after_bgr, iteration, supporting_plates_bgr
            )
            raw_text, conf, chars = ocr_engine.recognize_plate(enhanced_plate)
            norm_text = normalize_plate_text(raw_text)

            # Reinforce targeted uncertain positions with single-character crop OCR if length matches
            if norm_text and len(norm_text) == len(before_text):
                chars_list = list(norm_text)
                for pos in targeted_positions:
                    c_bbox = chars[pos].bbox if pos < len(chars) else None
                    c_crop = _crop_uncertain_char_region(enhanced_plate, pos, len(norm_text), c_bbox)
                    c_pred, c_conf = ocr_engine.recognize_char_crop(c_crop)
                    if c_pred and c_conf > 0.65 and pos < len(chars):
                        if c_conf > chars[pos].confidence:
                            chars_list[pos] = c_pred
                            chars[pos].char = c_pred
                            chars[pos].confidence = round(c_conf, 3)
                norm_text = "".join(chars_list)

            updated_ocr_results.append(
                FrameOCRResult(
                    frame_index=frame_data.evaluated.metrics.frame_index,
                    track_id=frame_data.evaluated.metrics.track_id,
                    engine=f"{ocr_engine.name}+feedback-iter{iteration}",
                    raw_text=raw_text,
                    normalized_text=norm_text,
                    overall_confidence=conf,
                    characters=chars,
                )
            )

        next_uncertainty = analyze_uncertainty(updated_ocr_results, frame_quality_scores, config)
        after_text = next_uncertainty.baseline_consensus_plate or before_text
        remaining_positions = [u.position for u in next_uncertainty.uncertain_positions]
        resolved_positions = [p for p in targeted_positions if p not in remaining_positions]

        avg_conf_after = (
            float(np.mean([r.overall_confidence for r in updated_ocr_results]))
            if updated_ocr_results
            else avg_conf_before
        )

        profile_name = ENHANCEMENT_PROFILES[min(iteration - 1, len(ENHANCEMENT_PROFILES) - 1)]
        logs.append(
            FeedbackIterationLog(
                iteration=iteration,
                enhancement_profile=profile_name,
                supporting_frame_indices=supporting_indices,
                targeted_positions=targeted_positions,
                before_text=before_text,
                after_text=after_text,
                resolved_positions=resolved_positions,
                remaining_uncertain_positions=remaining_positions,
                avg_confidence_before=round(avg_conf_before, 3),
                avg_confidence_after=round(avg_conf_after, 3),
                targeted_crop_before_b64=encode_bgr_to_b64(char_crop_before, max_width=160),
                targeted_crop_after_b64=encode_bgr_to_b64(char_crop_after, max_width=160),
            )
        )

        # Accept updated uncertainty if it improved or reduced uncertainty
        if (
            len(remaining_positions) < len(targeted_positions)
            or avg_conf_after >= avg_conf_before
        ):
            current_uncertainty = next_uncertainty

        if not current_uncertainty.has_uncertainty and avg_conf_after >= config.feedback_confidence_target:
            break

    final_plate = current_uncertainty.baseline_consensus_plate or initial_plate
    return (
        FeedbackLoopResult(
            triggered=True,
            iterations_run=len(logs),
            initial_plate=initial_plate,
            updated_plate=final_plate,
            resolved_all=not current_uncertainty.has_uncertainty,
            logs=logs,
        ),
        current_uncertainty,
    )
