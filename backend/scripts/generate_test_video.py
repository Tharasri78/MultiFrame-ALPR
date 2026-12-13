"""Synthetic Degraded Demo Video Generator for TN38AB1234 (with blur & B/8 ambiguity)."""

import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import DEFAULT_DEMO_VIDEO  # noqa: E402


def _render_plate(text: str = "TN38AB1234", width: int = 340, height: int = 86) -> np.ndarray:
    """Render a crisp Indian-style white license plate with IND blue strip."""
    plate = np.full((height, width, 3), 245, dtype=np.uint8)
    # Outer black border
    cv2.rectangle(plate, (2, 2), (width - 3, height - 3), (25, 25, 25), 3)
    # Left blue IND band
    cv2.rectangle(plate, (4, 4), (36, height - 5), (180, 75, 25), -1)
    cv2.putText(plate, "IND", (7, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    # Render characters evenly across remaining space
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 1.18
    thickness = 3
    x_start = 46
    usable_w = width - x_start - 12
    step = usable_w / float(len(text))

    for i, ch in enumerate(text):
        cx = int(x_start + i * step + 2)
        cy = int(height * 0.68)
        cv2.putText(plate, ch, (cx, cy), font, font_scale, (18, 18, 18), thickness, cv2.LINE_AA)

    return plate


def _apply_localized_b8_degradation(plate: np.ndarray) -> np.ndarray:
    """Degrade character position 5 ('B' in TN38AB1234) so it resembles '8' under blur/low-contrast."""
    degraded = plate.copy()
    h, w = degraded.shape[:2]
    # Position 5 ('B') in 10-char plate starting at x=46
    x_start = 46
    step = (w - x_start - 12) / 10.0
    bx1 = max(0, int(x_start + 5 * step - 2))
    bx2 = min(w, int(x_start + 6 * step + 2))
    by1, by2 = int(h * 0.14), int(h * 0.84)

    roi = degraded[by1:by2, bx1:bx2]
    roi = cv2.GaussianBlur(roi, (7, 7), 2.4)
    # Slightly darken the left edge of 'B' to mimic an '8' loop
    cv2.ellipse(
        roi,
        (int((bx2 - bx1) * 0.25), int((by2 - by1) * 0.34)),
        (3, 5),
        0,
        0,
        360,
        (60, 60, 60),
        1,
    )
    degraded[by1:by2, bx1:bx2] = roi
    return degraded


def _apply_motion_blur(img: np.ndarray, ksize: int = 9) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = np.ones(ksize, dtype=np.float32) / float(ksize)
    return cv2.filter2D(img, -1, kernel)


def generate_demo_video(output_path: Path = DEFAULT_DEMO_VIDEO, num_frames: int = 36) -> Path:
    """Generate a 1280x720 synthetic road video with moving vehicle and TN38AB1234 plate."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    fps = 15.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    base_plate = _render_plate("TN38AB1234", width=340, height=86)

    try:
        for i in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            # Sky & road background
            frame[:300, :] = (210, 195, 175)
            frame[300:, :] = (78, 80, 84)
            # Road lane markings
            for dash_x in range(40, w, 160):
                cv2.rectangle(frame, (dash_x, 510), (dash_x + 80, 522), (220, 220, 210), -1)

            # Moving car body (approaching slightly)
            scale = 0.82 + 0.26 * (i / float(max(1, num_frames - 1)))
            car_w = int(460 * scale)
            car_h = int(260 * scale)
            cx = int(w * 0.48 + np.sin(i * 0.15) * 18)
            cy = int(430 + (i * 1.4))

            x1, y1 = cx - car_w // 2, cy - car_h // 2
            x2, y2 = cx + car_w // 2, cy + car_h // 2

            # Car silhouette
            cv2.rectangle(frame, (x1 + 35, y1), (x2 - 35, y1 + car_h // 2), (205, 208, 212), -1)
            cv2.rectangle(frame, (x1, y1 + car_h // 3), (x2, y2), (225, 228, 232), -1)
            cv2.rectangle(frame, (x1, y1 + car_h // 3), (x2, y2), (120, 125, 130), 3)
            # Windshield & headlights
            cv2.rectangle(frame, (x1 + 55, y1 + 14), (x2 - 55, y1 + car_h // 3), (65, 75, 88), -1)
            cv2.rectangle(frame, (x1 + 16, y1 + car_h // 2), (x1 + 78, y1 + car_h // 2 + 28), (200, 235, 255), -1)
            cv2.rectangle(frame, (x2 - 78, y1 + car_h // 2), (x2 - 16, y1 + car_h // 2 + 28), (200, 235, 255), -1)

            # Prepare plate for this frame with varied conditions
            plate_img = base_plate.copy()
            if i < 14:
                # Early frames: stronger blur + B/8 ambiguity
                plate_img = _apply_localized_b8_degradation(plate_img)
                plate_img = _apply_motion_blur(plate_img, ksize=7)
            elif i < 24:
                # Mid frames: mild low contrast + slight B/8 blur
                plate_img = _apply_localized_b8_degradation(plate_img)
                plate_img = cv2.convertScaleAbs(plate_img, alpha=0.80, beta=18)
            else:
                # Later frames: sharper supporting frames with slight tilt
                if i % 3 == 0:
                    rot = cv2.getRotationMatrix2D((170, 43), 1.8, 1.0)
                    plate_img = cv2.warpAffine(plate_img, rot, (340, 86), borderValue=(230, 230, 230))

            pw = int(230 * scale)
            ph = int(58 * scale)
            plate_resized = cv2.resize(plate_img, (pw, ph), interpolation=cv2.INTER_AREA)

            px1 = cx - pw // 2
            py1 = y2 - ph - int(28 * scale)
            frame[py1 : py1 + ph, px1 : px1 + pw] = plate_resized

            writer.write(frame)
    finally:
        writer.release()

    return output_path


if __name__ == "__main__":
    out = generate_demo_video()
    print(f"Generated demo video at: {out}")
