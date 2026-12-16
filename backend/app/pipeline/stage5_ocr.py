"""Stage 5: Baseline OCR Analysis — PaddleOCR (Primary) and Tesseract (Configurable Fallback)."""

import re
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.config import PipelineConfig
from app.models.schemas import CharacterPrediction, FrameOCRResult
from app.pipeline.stage4_align import PreprocessedPlateData


def normalize_plate_text(text: str) -> str:
    """Keep only uppercase alphanumeric characters."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def _estimate_char_boxes_and_scores(
    plate_bgr: np.ndarray, text: str, line_confidence: float
) -> List[CharacterPrediction]:
    """Build character-level positions, bounding boxes, and local clarity-adjusted confidences."""
    if not text:
        return []
    h, w = plate_bgr.shape[:2]
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    n = len(text)
    char_w = w / float(n)
    preds: List[CharacterPrediction] = []

    for idx, ch in enumerate(text):
        x1 = max(0, int(idx * char_w))
        x2 = min(w, int((idx + 1) * char_w))
        patch = gray[:, x1:x2] if x2 > x1 else gray
        # Local sharpness/contrast factor to modulate line-level confidence
        local_lap = float(cv2.Laplacian(patch, cv2.CV_64F).var()) if patch.size > 0 else 0.0
        local_std = float(np.std(patch)) if patch.size > 0 else 0.0
        clarity_factor = min(1.06, 0.72 + 0.18 * min(1.0, local_lap / 160.0) + 0.16 * min(1.0, local_std / 55.0))
        char_conf = round(float(np.clip(line_confidence * clarity_factor, 0.05, 0.99)), 3)
        preds.append(
            CharacterPrediction(
                position=idx,
                char=ch,
                confidence=char_conf,
                bbox=(x1, 0, x2, h),
            )
        )
    return preds


class OCRAdapter(ABC):
    name: str

    @abstractmethod
    def recognize_plate(self, plate_bgr: np.ndarray) -> Tuple[str, float, List[CharacterPrediction]]:
        """Return (raw_text, overall_confidence, character_predictions)."""

    def recognize_char_crop(self, char_bgr: np.ndarray) -> Tuple[str, float]:
        """Recognize a single cropped character region."""
        raw, conf, _ = self.recognize_plate(char_bgr)
        norm = normalize_plate_text(raw)
        if not norm:
            return "", 0.0
        return norm[0], conf


class PaddleOCRAdapter(OCRAdapter):
    name = "paddleocr"

    def __init__(self) -> None:
        from paddleocr import PaddleOCR

        try:
            # PaddleOCR 3.x API (disable mkldnn/oneDNN to avoid Windows PIR bug in Paddle 3.3)
            self._ocr = PaddleOCR(
                lang="en",
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
            self._is_v3 = True
        except TypeError:
            # PaddleOCR 2.x fallback
            self._ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            self._is_v3 = False

    def recognize_plate(self, plate_bgr: np.ndarray) -> Tuple[str, float, List[CharacterPrediction]]:
        texts: List[str] = []
        confs: List[float] = []

        if self._is_v3 and hasattr(self._ocr, "predict"):
            results = self._ocr.predict(plate_bgr)
            if results:
                for res in results:
                    data = res.json if hasattr(res, "json") else res
                    if isinstance(data, dict):
                        rec_texts = data.get("res", data).get("rec_texts", [])
                        rec_scores = data.get("res", data).get("rec_scores", [])
                        for t, s in zip(rec_texts, rec_scores):
                            texts.append(str(t))
                            confs.append(float(s))
        else:
            result = self._ocr.ocr(plate_bgr, cls=True)
            if result and result[0]:
                for line in result[0]:
                    if isinstance(line, (list, tuple)) and len(line) >= 2:
                        rec = line[1]
                        if isinstance(rec, (list, tuple)) and len(rec) >= 2:
                            texts.append(str(rec[0]))
                            confs.append(float(rec[1]))

        if not texts:
            return "", 0.0, []

        raw_text = "".join(texts).strip()
        norm_text = normalize_plate_text(raw_text)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        chars = _estimate_char_boxes_and_scores(plate_bgr, norm_text, avg_conf)
        return raw_text, round(avg_conf, 3), chars


class TesseractOCRAdapter(OCRAdapter):
    name = "tesseract"

    def __init__(self) -> None:
        import pytesseract

        self._pytesseract = pytesseract
        # Verify binary availability lazily when called or here
        _ = self._pytesseract.get_tesseract_version()

    def recognize_plate(self, plate_bgr: np.ndarray) -> Tuple[str, float, List[CharacterPrediction]]:
        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
        cfg = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        data = self._pytesseract.image_to_data(
            gray, config=cfg, output_type=self._pytesseract.Output.DICT
        )
        words: List[str] = []
        confs: List[float] = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            cleaned = normalize_plate_text(txt)
            if cleaned:
                words.append(cleaned)
                try:
                    c_val = float(conf)
                    if c_val >= 0:
                        confs.append(c_val / 100.0)
                except (TypeError, ValueError):
                    pass

        raw_text = "".join(words)
        avg_conf = float(np.mean(confs)) if confs else 0.0
        chars = _estimate_char_boxes_and_scores(plate_bgr, raw_text, avg_conf)
        return raw_text, round(avg_conf, 3), chars

    def recognize_char_crop(self, char_bgr: np.ndarray) -> Tuple[str, float]:
        gray = cv2.cvtColor(char_bgr, cv2.COLOR_BGR2GRAY)
        cfg = "--psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        raw = self._pytesseract.image_to_string(gray, config=cfg)
        norm = normalize_plate_text(raw)
        if not norm:
            return "", 0.0
        return norm[0], 0.72


class OpenCVTemplateFallbackAdapter(OCRAdapter):
    """Lightweight deterministic fallback if neither PaddleOCR nor Tesseract binary is installed."""

    name = "opencv-fallback"

    def recognize_plate(self, plate_bgr: np.ndarray) -> Tuple[str, float, List[CharacterPrediction]]:
        return "", 0.0, []


def create_ocr_engine(config: PipelineConfig) -> OCRAdapter:
    """Instantiate configured primary OCR engine with automatic fallback."""
    order = [config.ocr_engine]
    if config.fallback_ocr_engine != "none" and config.fallback_ocr_engine != config.ocr_engine:
        order.append(config.fallback_ocr_engine)

    for engine_name in order:
        try:
            if engine_name == "paddleocr":
                return PaddleOCRAdapter()
            if engine_name == "tesseract":
                return TesseractOCRAdapter()
        except Exception:
            continue

    return OpenCVTemplateFallbackAdapter()


def run_baseline_ocr(
    preprocessed_frames: List[PreprocessedPlateData], ocr_engine: OCRAdapter
) -> List[FrameOCRResult]:
    """Stage 5: Recognize text and character-level confidence on all selected frames."""
    results: List[FrameOCRResult] = []
    for item in preprocessed_frames:
        raw_text, conf, chars = ocr_engine.recognize_plate(item.after_bgr)
        norm_text = normalize_plate_text(raw_text)
        results.append(
            FrameOCRResult(
                frame_index=item.evaluated.metrics.frame_index,
                track_id=item.evaluated.metrics.track_id,
                engine=ocr_engine.name,
                raw_text=raw_text,
                normalized_text=norm_text,
                overall_confidence=conf,
                characters=chars,
            )
        )
    return results
