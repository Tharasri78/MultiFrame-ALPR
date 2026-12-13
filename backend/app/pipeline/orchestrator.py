"""End-to-End Orchestrator for the 9-Stage Recognition-Guided Multi-Frame ALPR Pipeline."""

import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from app.config import PipelineConfig
from app.models.schemas import PipelineResponse, TrackedPlateResult
from app.pipeline.stage1_input import encode_bgr_to_b64, load_input_frames
from app.pipeline.stage2_detect import PlateDetectorTracker
from app.pipeline.stage3_quality import analyze_track_quality
from app.pipeline.stage4_align import preprocess_selected_frames
from app.pipeline.stage5_ocr import OCRAdapter, create_ocr_engine, run_baseline_ocr
from app.pipeline.stage6_uncertainty import analyze_uncertainty
from app.pipeline.stage7_feedback import run_feedback_loop
from app.pipeline.stage8_verify import verify_final_plate


def _annotate_best_frame(frame_bgr, bbox, label: str):
    annotated = frame_bgr.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 3)
    if label:
        cv2.putText(
            annotated,
            label,
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (34, 197, 94),
            2,
            cv2.LINE_AA,
        )
    return annotated


def run_alpr_pipeline(
    file_path: Path,
    config: Optional[PipelineConfig] = None,
    ocr_engine: Optional[OCRAdapter] = None,
    detector: Optional[PlateDetectorTracker] = None,
) -> PipelineResponse:
    """Execute Stages 1 through 8 on a video or still image and return structured results."""
    t_start = time.perf_counter()
    cfg = config or PipelineConfig()

    # Stage 1: Data Input
    source_type, sampled_frames = load_input_frames(file_path, cfg)
    first_meta = sampled_frames[0].metadata
    resolution = f"{first_meta.width}x{first_meta.height}"

    # Stage 2: Frame Sampling, Detection, and Tracking
    det_tracker = detector or PlateDetectorTracker(cfg)
    detector_used, tracks_map = det_tracker.detect_and_track(sampled_frames)

    # Initialize OCR engine once for all tracks
    ocr = ocr_engine or create_ocr_engine(cfg)

    track_results: List[TrackedPlateResult] = []

    for tid, detections in sorted(tracks_map.items()):
        # Stage 3: Image Quality Analysis
        evaluated = analyze_track_quality(detections, cfg)
        quality_scores: Dict[int, float] = {
            e.metrics.frame_index: e.metrics.quality_score for e in evaluated
        }

        # Stage 4: Plate Alignment & Preprocessing
        preprocessed = preprocess_selected_frames(evaluated, cfg)

        # Stage 5: Baseline OCR Analysis
        baseline_ocr = run_baseline_ocr(preprocessed, ocr)

        # Stage 6: Uncertainty & Disagreement Analysis
        baseline_uncertainty = analyze_uncertainty(baseline_ocr, quality_scores, cfg)

        # Stage 7: Recognition-Guided Feedback Loop (Proposed Contribution)
        feedback_res, final_uncertainty = run_feedback_loop(
            preprocessed, baseline_uncertainty, quality_scores, ocr, cfg
        )

        # Stage 8: Final Verification & Decision
        verification = verify_final_plate(final_uncertainty, feedback_res, cfg)

        # Identify best supporting frame for Stage 9 dashboard
        if preprocessed:
            best_prep = max(
                preprocessed,
                key=lambda p: p.evaluated.metrics.quality_score,
            )
            best_det = best_prep.evaluated.tracked
            before_b64 = best_prep.schema.crop_before_b64
            after_b64 = best_prep.schema.crop_after_b64
        else:
            best_det = detections[0]
            before_b64 = encode_bgr_to_b64(best_det.crop_bgr, max_width=360)
            after_b64 = before_b64

        annotated_best = _annotate_best_frame(
            best_det.frame.image_bgr,
            best_det.detection.bbox,
            verification.final_plate or "DETECTED",
        )

        track_results.append(
            TrackedPlateResult(
                track_id=tid,
                total_frames_detected=len(detections),
                selected_frames_count=len(preprocessed),
                best_supporting_frame_index=best_det.detection.frame_index,
                best_supporting_frame_b64=encode_bgr_to_b64(annotated_best, max_width=720),
                before_plate_b64=before_b64,
                after_plate_b64=after_b64,
                quality_metrics=[e.metrics for e in evaluated],
                preprocessed_frames=[p.schema for p in preprocessed],
                uncertainty=baseline_uncertainty,
                feedback_loop=feedback_res,
                verification=verification,
            )
        )

    # Pick primary track (verified first, then highest confidence, then most frames)
    primary_tid = None
    if track_results:
        best_track = max(
            track_results,
            key=lambda t: (
                1 if t.verification.status == "VERIFIED" else 0,
                t.verification.overall_confidence,
                t.total_frames_detected,
            ),
        )
        primary_tid = best_track.track_id

    elapsed = round(time.perf_counter() - t_start, 3)

    return PipelineResponse(
        source_name=file_path.name,
        source_type=source_type,
        total_frames_sampled=len(sampled_frames),
        resolution=resolution,
        detector_used=detector_used,
        ocr_engine_used=ocr.name,
        processing_time_sec=elapsed,
        tracks=track_results,
        primary_track_id=primary_tid,
    )
