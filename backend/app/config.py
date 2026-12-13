"""Configuration for the Recognition-Guided Multi-Frame ALPR Pipeline."""

from pathlib import Path
from typing import Dict, List, Set, Tuple
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

DEFAULT_DEMO_VIDEO = SAMPLES_DIR / "demo_tn38ab1234.mp4"


class PipelineConfig(BaseModel):
    """Configurable parameters across all 9 pipeline stages."""

    # Stage 1: Input & Sampling
    frame_sample_stride: int = Field(default=1, ge=1, description="Process every Nth frame")
    max_frames: int = Field(default=90, ge=1, description="Maximum frames to sample from video")

    # Stage 2: Detection & Tracking
    yolo_model_path: str = Field(
        default="",
        description="Optional path to custom YOLO .pt weights; auto-downloads or uses fallback if empty",
    )
    detection_confidence: float = Field(default=0.25, ge=0.05, le=0.99)
    iou_tracking_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    min_track_frames: int = Field(default=2, ge=1)

    # Stage 3: Image Quality Analysis
    min_laplacian_variance: float = Field(default=35.0, ge=0.0)
    high_quality_sharpness: float = Field(default=110.0, ge=10.0)
    min_brightness: float = Field(default=35.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=235.0, ge=0.0, le=255.0)
    min_contrast: float = Field(default=18.0, ge=0.0)
    duplicate_similarity_threshold: float = Field(default=0.96, ge=0.5, le=0.999)
    max_candidate_frames: int = Field(default=12, ge=1, le=50)

    # Stage 4: Alignment & Preprocessing
    target_plate_width: int = Field(default=320, ge=120)
    target_plate_height: int = Field(default=80, ge=40)
    enable_deskew: bool = Field(default=True)
    enable_denoise: bool = Field(default=True)
    enable_clahe: bool = Field(default=True)
    enable_sharpen: bool = Field(default=True)

    # Stage 5: Baseline OCR
    ocr_engine: str = Field(default="paddleocr", pattern="^(paddleocr|tesseract)$")
    fallback_ocr_engine: str = Field(default="tesseract", pattern="^(paddleocr|tesseract|none)$")

    # Stage 6: Uncertainty & Disagreement Analysis
    low_char_confidence_threshold: float = Field(default=0.80, ge=0.1, le=0.99)
    min_agreement_ratio: float = Field(default=0.65, ge=0.1, le=1.0)
    confusion_pairs: List[Tuple[str, str]] = Field(
        default_factory=lambda: [
            ("B", "8"),
            ("O", "0"),
            ("D", "0"),
            ("S", "5"),
            ("Z", "2"),
            ("I", "1"),
            ("G", "6"),
        ]
    )

    # Stage 7: Recognition-Guided Feedback Loop
    max_feedback_iterations: int = Field(default=3, ge=1, le=5)
    top_supporting_frames: int = Field(default=5, ge=1, le=15)
    feedback_confidence_target: float = Field(default=0.85, ge=0.3, le=0.99)

    # Stage 8: Verification & Format Rules (Indian License Plates)
    plate_format_patterns: List[str] = Field(
        default_factory=lambda: [
            r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$",  # Standard Indian: TN38AB1234
            r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$",        # Bharat series: 22BH1234AA
        ]
    )
    require_valid_format_for_verified: bool = Field(default=True)
    min_overall_confidence_verified: float = Field(default=0.78, ge=0.1, le=0.99)


INDIAN_STATE_CODES: Set[str] = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP",
    "WB",
}


def build_confusion_lookup(pairs: List[Tuple[str, str]]) -> Dict[str, Set[str]]:
    """Build symmetric lookup table for visually confusing character pairs."""
    lookup: Dict[str, Set[str]] = {}
    for a, b in pairs:
        lookup.setdefault(a, set()).add(b)
        lookup.setdefault(b, set()).add(a)
    return lookup
