"""Stage 8: Final Verification and Decision — Format Validation & VERIFIED vs NEEDS REVIEW."""

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.config import INDIAN_STATE_CODES, PipelineConfig
from app.models.schemas import (
    CharacterPrediction,
    FeedbackLoopResult,
    UncertaintyAnalysisResult,
    VerificationDecision,
)


def validate_plate_format(plate: str, patterns: List[str]) -> Tuple[bool, Optional[str]]:
    """Validate plate against configurable regex rules and Indian state codes."""
    if not plate:
        return False, None
    for pat in patterns:
        if re.match(pat, plate):
            # If standard Indian 10-char or 9-char state plate, check state code
            if pat.startswith("^[A-Z]{2}") and plate[:2] not in INDIAN_STATE_CODES:
                continue
            return True, pat
    return False, None


def verify_final_plate(
    final_uncertainty: UncertaintyAnalysisResult,
    feedback_result: FeedbackLoopResult,
    config: PipelineConfig,
) -> VerificationDecision:
    """Make the final VERIFIED vs NEEDS REVIEW decision without forcing uncertain predictions."""
    final_plate = feedback_result.updated_plate or final_uncertainty.baseline_consensus_plate
    non_empty_ocr = [r for r in final_uncertainty.frame_ocr_results if r.normalized_text == final_plate]
    if not non_empty_ocr:
        non_empty_ocr = [r for r in final_uncertainty.frame_ocr_results if r.normalized_text]

    # Build character-level summary across supporting frames
    char_summary: List[CharacterPrediction] = []
    pos_confs: Dict[int, List[float]] = {}
    for r in non_empty_ocr:
        for ch_pred in r.characters:
            pos_confs.setdefault(ch_pred.position, []).append(ch_pred.confidence)

    for idx, ch in enumerate(final_plate):
        confs = pos_confs.get(idx, [])
        avg_c = round(float(np.mean(confs)), 3) if confs else 0.0
        char_summary.append(CharacterPrediction(position=idx, char=ch, confidence=avg_c))

    overall_conf = (
        round(float(np.mean([c.confidence for c in char_summary])), 3) if char_summary else 0.0
    )
    format_valid, matched_rule = validate_plate_format(final_plate, config.plate_format_patterns)
    remaining_uncertain = [u.position for u in final_uncertainty.uncertain_positions]

    reasons: List[str] = []
    if not final_plate:
        reasons.append("No plate text recognized")
    if remaining_uncertain:
        pos_str = ", ".join(str(p + 1) for p in remaining_uncertain)
        reasons.append(f"Uncertainty remains at character position(s): {pos_str}")
    if overall_conf < config.min_overall_confidence_verified:
        reasons.append(
            f"Overall confidence ({overall_conf:.2f}) below threshold ({config.min_overall_confidence_verified:.2f})"
        )
    if config.require_valid_format_for_verified and not format_valid:
        reasons.append("Plate does not match configured Indian format rules")

    if not reasons:
        status = "VERIFIED"
        reason = "Sufficient supporting evidence across frames and valid plate format."
    else:
        status = "NEEDS REVIEW"
        reason = "; ".join(reasons)

    return VerificationDecision(
        final_plate=final_plate,
        overall_confidence=overall_conf,
        format_valid=format_valid,
        matched_rule=matched_rule,
        status=status,
        reason=reason,
        character_summary=char_summary,
        uncertain_positions_final=remaining_uncertain,
    )
