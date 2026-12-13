# Recognition-Guided Multi-Frame License Plate Enhancement and Verification

End-to-end 9-stage ALPR system with a Recognition-Guided Feedback Loop, FastAPI backend, and React + TypeScript + Tailwind CSS dashboard.

## Architecture Stages
1. **Data Input**: Video or still image ingestion with frame timestamps and resolution metadata.
2. **Frame Sampling & Plate Detection**: Ultralytics YOLO + contour hybrid plate detection with multi-frame IoU tracking.
3. **Image Quality Analysis**: Laplacian variance sharpness, brightness, contrast, duplicate removal, and candidate frame selection.
4. **Plate Alignment & Preprocessing**: Tilt/deskew correction, bilateral denoising, CLAHE contrast enhancement, and sharpening.
5. **Baseline OCR Analysis**: Configurable PaddleOCR (primary) / Tesseract (fallback) with character-level confidence mapping.
6. **Uncertainty & Disagreement Analysis**: Detects low-confidence characters, cross-frame disagreements, and confusion pairs (`B/8`, `O/0`, `S/5`, `Z/2`).
7. **Recognition-Guided Feedback Loop (Proposed Contribution)**: Targets uncertain character regions on top supporting frames with progressive enhancement (up to 3 iterations).
8. **Final Verification & Decision**: Validates Indian plate format rules (`TN38AB1234`) and marks `VERIFIED` or `NEEDS REVIEW`.
9. **Output & Dashboard**: Interactive React dashboard with one-click demo, confidence gauge, character heatmap, before/after crops, and feedback loop trace.

## Quick Start

### 1. Backend (FastAPI)
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\generate_test_video.py
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```

### 3. Benchmark & Tests
```powershell
cd backend
pytest tests/
python scripts\benchmark.py
```
