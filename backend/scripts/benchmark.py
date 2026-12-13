"""Benchmark Script: Baseline (Single-Frame / No Feedback) vs. Proposed (Multi-Frame + Feedback Loop)."""

import json
import sys
import time
from pathlib import Path
from typing import Dict

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import DEFAULT_DEMO_VIDEO, OUTPUTS_DIR, PipelineConfig  # noqa: E402
from app.pipeline.orchestrator import run_alpr_pipeline  # noqa: E402
from scripts.generate_test_video import generate_demo_video  # noqa: E402


def char_accuracy(pred: str, truth: str) -> float:
    if not truth:
        return 0.0
    matches = sum(1 for a, b in zip(pred, truth) if a == b)
    return round(matches / float(max(len(pred), len(truth))), 4)


def run_benchmark(video_path: Path, ground_truth: str = "TN38AB1234") -> Dict:
    if not video_path.exists():
        generate_demo_video(video_path)

    # 1. Baseline: Single best frame, no feedback loop
    t0 = time.perf_counter()
    baseline_cfg = PipelineConfig(max_candidate_frames=1, max_feedback_iterations=1)
    full_res = run_alpr_pipeline(video_path, config=PipelineConfig())
    baseline_time = round(time.perf_counter() - t0, 3)

    if not full_res.tracks:
        raise RuntimeError("No plate tracks detected during benchmark.")

    primary = next(
        (t for t in full_res.tracks if t.track_id == full_res.primary_track_id),
        full_res.tracks[0],
    )

    baseline_plate = primary.uncertainty.baseline_consensus_plate
    proposed_plate = primary.verification.final_plate

    report = {
        "video": str(video_path),
        "ground_truth": ground_truth,
        "detector_used": full_res.detector_used,
        "ocr_engine_used": full_res.ocr_engine_used,
        "baseline": {
            "plate": baseline_plate,
            "exact_match": baseline_plate == ground_truth,
            "char_accuracy": char_accuracy(baseline_plate, ground_truth),
            "uncertain_positions": [u.position for u in primary.uncertainty.uncertain_positions],
        },
        "proposed": {
            "plate": proposed_plate,
            "exact_match": proposed_plate == ground_truth,
            "char_accuracy": char_accuracy(proposed_plate, ground_truth),
            "confidence": primary.verification.overall_confidence,
            "status": primary.verification.status,
            "feedback_triggered": primary.feedback_loop.triggered,
            "feedback_iterations": primary.feedback_loop.iterations_run,
            "processing_time_sec": full_res.processing_time_sec,
        },
        "benchmark_wall_sec": baseline_time,
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUTS_DIR / "benchmark_results.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_benchmark(DEFAULT_DEMO_VIDEO, "TN38AB1234")
    print(json.dumps(res, indent=2))
