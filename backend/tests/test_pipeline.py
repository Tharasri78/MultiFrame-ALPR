"""Unit and integration tests for the Recognition-Guided Multi-Frame ALPR pipeline."""

import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import PipelineConfig  # noqa: E402
from app.models.schemas import CharacterPrediction, FrameOCRResult  # noqa: E402
from app.pipeline.stage6_uncertainty import analyze_uncertainty  # noqa: E402
from app.pipeline.stage8_verify import validate_plate_format, verify_final_plate  # noqa: E402
from app.models.schemas import FeedbackLoopResult  # noqa: E402


def test_indian_plate_format_validation():
    cfg = PipelineConfig()
    valid, rule = validate_plate_format("TN38AB1234", cfg.plate_format_patterns)
    assert valid is True
    assert rule is not None

    invalid, _ = validate_plate_format("TN38A81234", cfg.plate_format_patterns)
    assert invalid is False

    invalid_state, _ = validate_plate_format("ZZ38AB1234", cfg.plate_format_patterns)
    assert invalid_state is False


def test_uncertainty_detects_b8_confusion():
    cfg = PipelineConfig()
    f1 = FrameOCRResult(
        frame_index=1,
        track_id=1,
        engine="test",
        raw_text="TN38A81234",
        normalized_text="TN38A81234",
        overall_confidence=0.82,
        characters=[
            CharacterPrediction(position=i, char=c, confidence=0.65 if i == 5 else 0.92)
            for i, c in enumerate("TN38A81234")
        ],
    )
    f2 = FrameOCRResult(
        frame_index=2,
        track_id=1,
        engine="test",
        raw_text="TN38AB1234",
        normalized_text="TN38AB1234",
        overall_confidence=0.88,
        characters=[
            CharacterPrediction(position=i, char=c, confidence=0.78 if i == 5 else 0.94)
            for i, c in enumerate("TN38AB1234")
        ],
    )

    res = analyze_uncertainty([f1, f2], {1: 60.0, 2: 85.0}, cfg)
    assert res.has_uncertainty is True
    assert any(u.position == 5 and u.confusion_pair_detected == "8/B" for u in res.uncertain_positions)


def test_verification_never_forces_uncertain_plate():
    cfg = PipelineConfig()
    f1 = FrameOCRResult(
        frame_index=1,
        track_id=1,
        engine="test",
        raw_text="TN38A81234",
        normalized_text="TN38A81234",
        overall_confidence=0.70,
        characters=[
            CharacterPrediction(position=i, char=c, confidence=0.60 if i == 5 else 0.90)
            for i, c in enumerate("TN38A81234")
        ],
    )
    unc = analyze_uncertainty([f1], {1: 50.0}, cfg)
    fb = FeedbackLoopResult(
        triggered=True,
        iterations_run=3,
        initial_plate="TN38A81234",
        updated_plate="TN38A81234",
        resolved_all=False,
        logs=[],
    )
    decision = verify_final_plate(unc, fb, cfg)
    assert decision.status == "NEEDS REVIEW"
    assert decision.format_valid is False
