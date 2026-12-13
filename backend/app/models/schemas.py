"""Pydantic schemas for all 9 stages of the Recognition-Guided Multi-Frame ALPR system."""

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


class FrameMetadata(BaseModel):
    frame_index: int
    timestamp_sec: float
    timestamp_str: str
    width: int
    height: int


class PlateDetection(BaseModel):
    frame_index: int
    timestamp_str: str
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    track_id: int
    detector_source: str = "yolo"


class FrameQualityMetrics(BaseModel):
    frame_index: int
    track_id: int
    sharpness_laplacian: float
    brightness: float
    contrast: float
    quality_score: float
    category: Literal["High", "Medium", "Low"]
    selected: bool
    rejection_reason: Optional[str] = None
    crop_before_b64: Optional[str] = None


class PreprocessedFrameResult(BaseModel):
    frame_index: int
    track_id: int
    deskew_angle_deg: float
    crop_before_b64: str
    crop_after_b64: str


class CharacterPrediction(BaseModel):
    position: int
    char: str
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]] = None  # relative to preprocessed plate


class FrameOCRResult(BaseModel):
    frame_index: int
    track_id: int
    engine: str
    raw_text: str
    normalized_text: str
    overall_confidence: float
    characters: List[CharacterPrediction] = Field(default_factory=list)


class UncertainPosition(BaseModel):
    position: int  # 0-based index
    candidates: Dict[str, float]  # char -> aggregated weight/count
    top_char: str
    min_confidence: float
    agreement_ratio: float
    reason: str
    confusion_pair_detected: Optional[str] = None


class UncertaintyAnalysisResult(BaseModel):
    baseline_consensus_plate: str
    has_uncertainty: bool
    uncertain_positions: List[UncertainPosition] = Field(default_factory=list)
    frame_ocr_results: List[FrameOCRResult] = Field(default_factory=list)


class FeedbackIterationLog(BaseModel):
    iteration: int
    enhancement_profile: str
    supporting_frame_indices: List[int]
    targeted_positions: List[int]
    before_text: str
    after_text: str
    resolved_positions: List[int]
    remaining_uncertain_positions: List[int]
    avg_confidence_before: float
    avg_confidence_after: float
    targeted_crop_before_b64: Optional[str] = None
    targeted_crop_after_b64: Optional[str] = None


class FeedbackLoopResult(BaseModel):
    triggered: bool
    iterations_run: int
    initial_plate: str
    updated_plate: str
    resolved_all: bool
    logs: List[FeedbackIterationLog] = Field(default_factory=list)


class VerificationDecision(BaseModel):
    final_plate: str
    overall_confidence: float
    format_valid: bool
    matched_rule: Optional[str] = None
    status: Literal["VERIFIED", "NEEDS REVIEW"]
    reason: str
    character_summary: List[CharacterPrediction] = Field(default_factory=list)
    uncertain_positions_final: List[int] = Field(default_factory=list)


class TrackedPlateResult(BaseModel):
    track_id: int
    total_frames_detected: int
    selected_frames_count: int
    best_supporting_frame_index: int
    best_supporting_frame_b64: str
    before_plate_b64: str
    after_plate_b64: str
    quality_metrics: List[FrameQualityMetrics] = Field(default_factory=list)
    preprocessed_frames: List[PreprocessedFrameResult] = Field(default_factory=list)
    uncertainty: UncertaintyAnalysisResult
    feedback_loop: FeedbackLoopResult
    verification: VerificationDecision


class PipelineResponse(BaseModel):
    source_name: str
    source_type: Literal["video", "image"]
    total_frames_sampled: int
    resolution: str
    detector_used: str
    ocr_engine_used: str
    processing_time_sec: float
    tracks: List[TrackedPlateResult] = Field(default_factory=list)
    primary_track_id: Optional[int] = None
