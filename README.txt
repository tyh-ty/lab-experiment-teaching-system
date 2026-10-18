==========================================
Lab Scoring System Demo - User Guide
==========================================

[System Overview]
AI-powered lab experiment scoring system:
- Upload experiment videos, auto keyframe detection
- Step-by-step scoring (completeness / duration / order / equipment)
- Custom experiment types (create in Experiment Management)
- Emotion recognition (calm/happy/surprised/tense/uncomfortable)
- Lab safety detection (gloves, beverage alerts, posture risk, dangerous behavior)
- Equipment recognition: 23 classes (physics + chemistry + biology)

[Action scoring implementation]
The main analysis flow now recognizes semantic action segments first, then
assembles evidence-backed experiment steps and computes a provisional score.
The initial supported scoring experiment is the simple pendulum. Other
templates require their own compatible semantic action model and rubric.
Low evidence produces no grade; missing dimensions are marked for review.
The installed action model is a prototype and requires teacher review.
See backend/ACTION_SCORING.md for the rubric, limitations and validation.

[Requirements]
1. Windows 10/11
2. Python 3.10+ (installed)
3. Node.js 20+ (installed)

[First-time dependency install]
Open cmd/PowerShell and run:
    pip install flask flask-cors opencv-python mediapipe ultralytics numpy onnxruntime

[Start]
Double-click start-demo.cmd
- Picks a Python that has the backend deps, in order:
  LAB_PYTHON env var > %USERPROFILE%\anaconda3 / miniconda3 > python on PATH
- Check which Python will be used: start-demo.cmd --check
- Backend auto-starts (port 5001)
- Frontend auto-installs deps and starts (port 5000)
- Open http://localhost:5000 in browser

[Quick test]
1. Open http://localhost:5000
2. Choose Physics / Chemistry / Biology
3. Go to Analysis, pick an experiment type
4. Upload a video -> Start evaluation
5. View: keyframes, step scores, score breakdown, emotion, safety

[FAQ]
Q: Frontend won't open?
A: Check Node.js (node --version). First run needs internet for dependencies.

Q: Analysis fails?
A: Check backend at http://localhost:5001/api/health

Q: Video too large?
A: Max 1GB supported; long videos auto frame-skipped. Keep under 10 min recommended.

[Structure]
Lab_Scoring_System_Demo/
+-- start-demo.cmd
+-- backend/
|   +-- backend_api.py        Analysis API
|   +-- emotion_safety.py     Emotion + safety module
|   +-- lab_detector_v4.pt    23-class equipment model
|   +-- yolov8s.pt            Daily objects model
|   +-- models/               MediaPipe pose + hand
|   +-- emotion_danger/       Emotion ViT + safety YOLO + MLPs
+-- frontend/                 Next.js UI
