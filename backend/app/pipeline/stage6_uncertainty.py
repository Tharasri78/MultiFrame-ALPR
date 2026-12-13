"""Stage 6: Uncertainty and Disagreement Analysis across Multi-Frame OCR Predictions."""

from collections import Counter
from typing import Dict, List, Optional

from app.config import PipelineConfig, build_confusion_lookup
from app.models.schemas import FrameOCRResult, UncertainPosition, UncertaintyAnalysisResult


def analyze_uncertainty(
    ocr_results: List[FrameOCRResult],
    frame_quality_scores: Dict[int, float],
    config: PipelineConfig,
) -> UncertaintyAnalysisResult:
    """Compare OCR predictions across frames to identify uncertain or conflicting character positions."""
    non_empty = [r for r in ocr_results if r.normalized_text]
    if not non_empty:
        return UncertaintyAnalysisResult(
            baseline_consensus_plate="",
            has_uncertainty=True,
            uncertain_positions=[],
            frame_ocr_results=ocr_results,
        )

    # Determine modal plate length (preferring length 9 or 10 for Indian plates on ties)
    length_counts = Counter(len(r.normalized_text) for r in non_empty)
    target_len = max(
        length_counts.keys(),
        key=lambda length: (length_counts[length], 1 if length in (9, 10) else 0),
    )

    aligned = [r for r in non_empty if len(r.normalized_text) == target_len]
    if not aligned:
        aligned = non_empty
        target_len = len(aligned[0].normalized_text)

    confusion_lookup = build_confusion_lookup(config.confusion_pairs)
    consensus_chars: List[str] = []
    uncertain_positions: List[UncertainPosition] = []

    for pos in range(target_len):
        char_weights: Dict[str, float] = {}
        char_confs: List[float] = []

        for r in aligned:
            if pos >= len(r.normalized_text):
                continue
            ch = r.normalized_text[pos]
            ch_conf = (
                r.characters[pos].confidence
                if pos < len(r.characters)
                else r.overall_confidence
            )
            q_weight = max(0.2, frame_quality_scores.get(r.frame_index, 50.0) / 100.0)
            weight = q_weight * max(0.1, ch_conf)
            char_weights[ch] = round(char_weights.get(ch, 0.0) + weight, 4)
            char_confs.append(ch_conf)

        if not char_weights:
            consensus_chars.append("?")
            continue

        total_weight = sum(char_weights.values())
        sorted_cands = sorted(char_weights.items(), key=lambda kv: kv[1], reverse=True)
        top_char, top_weight = sorted_cands[0]
        consensus_chars.append(top_char)

        agreement_ratio = round(top_weight / total_weight, 3) if total_weight > 0 else 0.0
        min_conf = round(min(char_confs), 3) if char_confs else 0.0

        # Check for visually confusing pairs among observed candidates
        observed_chars = list(char_weights.keys())
        confusion_pair_str: Optional[str] = None
        for c1 in observed_chars:
            for c2 in observed_chars:
                if c1 < c2 and c2 in confusion_lookup.get(c1, set()):
                    confusion_pair_str = f"{c1}/{c2}"
                    break
            if confusion_pair_str:
                break

        # Also flag Indian 10-char position-type mismatch (e.g. '8' where letter expected or 'B' where digit expected)
        format_type_conflict = False
        if target_len == 10:
            expects_alpha = pos in (0, 1, 4, 5)
            expects_digit = pos in (2, 3, 6, 7, 8, 9)
            if (expects_alpha and top_char.isdigit()) or (expects_digit and top_char.isalpha()):
                format_type_conflict = True
                if not confusion_pair_str and top_char in confusion_lookup:
                    alt = sorted(confusion_lookup[top_char])[0]
                    confusion_pair_str = f"{top_char}/{alt}"

        reasons: List[str] = []
        if min_conf < config.low_char_confidence_threshold:
            reasons.append(f"Low confidence ({min_conf:.2f} < {config.low_char_confidence_threshold:.2f})")
        if agreement_ratio < config.min_agreement_ratio:
            reasons.append(f"Cross-frame disagreement ({agreement_ratio:.2f} < {config.min_agreement_ratio:.2f})")
        if confusion_pair_str:
            reasons.append(f"Confusing pair detected ({confusion_pair_str})")
        if format_type_conflict:
            reasons.append("Character class conflicts with plate position rule")

        if reasons:
            uncertain_positions.append(
                UncertainPosition(
                    position=pos,
                    candidates=char_weights,
                    top_char=top_char,
                    min_confidence=min_conf,
                    agreement_ratio=agreement_ratio,
                    reason="; ".join(reasons),
                    confusion_pair_detected=confusion_pair_str,
                )
            )

    baseline_plate = "".join(consensus_chars)
    return UncertaintyAnalysisResult(
        baseline_consensus_plate=baseline_plate,
        has_uncertainty=len(uncertain_positions) > 0,
        uncertain_positions=uncertain_positions,
        frame_ocr_results=ocr_results,
    )
