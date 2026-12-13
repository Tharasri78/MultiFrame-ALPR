"""Stage 2: Frame Sampling, License Plate Detection (YOLO + Contour Hybrid), and Multi-Frame Tracking."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import MODELS_DIR, PipelineConfig
from app.models.schemas import PlateDetection
from app.pipeline.stage1_input import SampledFrame

VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck


@dataclass
class TrackedDetection:
    detection: PlateDetection
    frame: SampledFrame
    crop_bgr: np.ndarray


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class IoUTracker:
    """Lightweight multi-frame IoU tracker to group plate detections into sequences."""

    def __init__(self, iou_threshold: float = 0.30, max_missed: int = 8) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: Dict[int, Dict] = {}

    def update(
        self, frame_index: int, boxes: List[Tuple[Tuple[int, int, int, int], float, str]]
    ) -> List[Tuple[int, Tuple[int, int, int, int], float, str]]:
        assigned: List[Tuple[int, Tuple[int, int, int, int], float, str]] = []
        used_tracks = set()

        for box, conf, src in boxes:
            best_tid = None
            best_iou = self.iou_threshold
            for tid, state in self._tracks.items():
                if tid in used_tracks:
                    continue
                if frame_index - state["last_frame"] > self.max_missed:
                    continue
                iou = _compute_iou(box, state["bbox"])
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1

            self._tracks[best_tid] = {"bbox": box, "last_frame": frame_index}
            used_tracks.add(best_tid)
            assigned.append((best_tid, box, conf, src))

        return assigned


def _detect_plate_contours(
    roi_bgr: np.ndarray, offset_x: int = 0, offset_y: int = 0
) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
    """Detect rectangular license plate candidates via morphological edges and aspect ratio."""
    h_roi, w_roi = roi_bgr.shape[:2]
    if h_roi < 20 or w_roi < 40:
        return []

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 55, 55)
    edges = cv2.Canny(gray, 50, 170)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Tuple[Tuple[int, int, int, int], float, str]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 55 or h < 16:
            continue
        aspect = w / float(h)
        if not (2.0 <= aspect <= 6.2):
            continue
        area_ratio = (w * h) / float(w_roi * h_roi)
        if not (0.004 <= area_ratio <= 0.45):
            continue

        # Score candidate by edge density and ideal Indian plate aspect (~4.0)
        patch_edges = edges[y : y + h, x : x + w]
        edge_density = float(np.count_nonzero(patch_edges)) / float(w * h)
        if edge_density < 0.04:
            continue
        aspect_score = max(0.0, 1.0 - abs(aspect - 4.0) / 3.5)
        score = min(0.95, 0.45 + 0.35 * aspect_score + min(0.20, edge_density))

        pad_x = max(4, int(w * 0.04))
        pad_y = max(3, int(h * 0.08))
        x1 = max(0, x - pad_x) + offset_x
        y1 = max(0, y - pad_y) + offset_y
        x2 = min(w_roi, x + w + pad_x) + offset_x
        y2 = min(h_roi, y + h + pad_y) + offset_y
        candidates.append(((x1, y1, x2, y2), round(score, 3), "contour"))

    # Non-maximum suppression
    candidates.sort(key=lambda item: item[1], reverse=True)
    kept: List[Tuple[Tuple[int, int, int, int], float, str]] = []
    for cand in candidates:
        if all(_compute_iou(cand[0], prev[0]) < 0.35 for prev in kept):
            kept.append(cand)
    return kept[:3]


class PlateDetectorTracker:
    """YOLO-based license plate detector with vehicle-ROI + contour fallback and tracking."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.yolo_model = None
        self.is_custom_plate_model = False
        self.detector_label = "opencv-contour"
        self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            return

        custom_path = Path(self.config.yolo_model_path) if self.config.yolo_model_path else None
        local_plate_weights = MODELS_DIR / "license_plate_detector.pt"

        if custom_path and custom_path.exists():
            self.yolo_model = YOLO(str(custom_path))
            self.is_custom_plate_model = True
            self.detector_label = f"yolo-custom({custom_path.name})"
            return

        if local_plate_weights.exists():
            self.yolo_model = YOLO(str(local_plate_weights))
            self.is_custom_plate_model = True
            self.detector_label = "yolo-plate(license_plate_detector.pt)"
            return

        try:
            self.yolo_model = YOLO("yolov8n.pt")
            self.is_custom_plate_model = False
            self.detector_label = "yolov8n+plate-roi"
        except Exception:
            self.yolo_model = None
            self.detector_label = "opencv-contour"

    def _detect_in_frame(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
        h_img, w_img = frame_bgr.shape[:2]
        detections: List[Tuple[Tuple[int, int, int, int], float, str]] = []

        if self.yolo_model is not None:
            results = self.yolo_model.predict(
                frame_bgr, conf=self.config.detection_confidence, verbose=False
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                for xyxy, conf, cls_id in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy(),
                ):
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w_img, x2), min(h_img, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    if self.is_custom_plate_model:
                        detections.append(((x1, y1, x2, y2), float(conf), "yolo-plate"))
                    elif int(cls_id) in VEHICLE_CLASS_IDS:
                        # Search lower 60% of detected vehicle for the license plate
                        vy_start = y1 + int((y2 - y1) * 0.38)
                        vehicle_roi = frame_bgr[vy_start:y2, x1:x2]
                        plate_cands = _detect_plate_contours(vehicle_roi, offset_x=x1, offset_y=vy_start)
                        for pbox, pconf, _ in plate_cands:
                            combined_conf = round(0.5 * float(conf) + 0.5 * pconf, 3)
                            detections.append((pbox, combined_conf, "yolov8n+contour"))

        if not detections:
            detections = _detect_plate_contours(frame_bgr)

        return detections

    def detect_and_track(
        self, frames: List[SampledFrame]
    ) -> Tuple[str, Dict[int, List[TrackedDetection]]]:
        tracker = IoUTracker(iou_threshold=self.config.iou_tracking_threshold)
        tracks: Dict[int, List[TrackedDetection]] = {}

        for sampled in frames:
            raw_boxes = self._detect_in_frame(sampled.image_bgr)
            tracked = tracker.update(sampled.metadata.frame_index, raw_boxes)
            for tid, (x1, y1, x2, y2), conf, src in tracked:
                crop = sampled.image_bgr[y1:y2, x1:x2].copy()
                if crop.size == 0:
                    continue
                det = PlateDetection(
                    frame_index=sampled.metadata.frame_index,
                    timestamp_str=sampled.metadata.timestamp_str,
                    bbox=(x1, y1, x2, y2),
                    confidence=round(conf, 3),
                    track_id=tid,
                    detector_source=src,
                )
                tracks.setdefault(tid, []).append(
                    TrackedDetection(detection=det, frame=sampled, crop_bgr=crop)
                )

        # Filter short noisy tracks when multiple frames exist
        if len(frames) > 1:
            valid_tracks = {
                tid: items for tid, items in tracks.items() if len(items) >= self.config.min_track_frames
            }
            if valid_tracks:
                tracks = valid_tracks

        return self.detector_label, tracks
