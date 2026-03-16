Hip X-Ray Analysis System
Desktop application for automated analysis of hip X-ray images. Detects implant components (Cup & Aperture) via YOLO and classifies implant positioning using trained sklearn models.
Features

YOLO-based object detection for Cup and Aperture
Binary classification of implant positioning: inclination (assessment_inc) and anteversion (assessment_ante)
Image mode: file browser + Drag & Drop support
Camera mode: live analysis via webcam (every 15th frame)
Thread-safe GUI via Tkinter queue architecture
Confidence scores per prediction

Models Required
FileDescriptionbest.ptYOLO model for Cup & Aperture detectionassessment_inc_model.pklsklearn classifier for inclination assessmentassessment_ante_model.pklsklearn classifier for anteversion assessment
Place all three files in the same directory as main.py.
Requirements
bashpip install opencv-python numpy ultralytics joblib pandas Pillow tkinterdnd2
tkinterdnd2 is optional — the app falls back to click-to-browse without it.
Usage
bashpython main.py
```

## Pipeline
```
Input (Image or Camera)
    └── YOLO Detection
        └── Cup + Aperture localized?
            ├── No  → "Not detected"
            └── Yes → Angle & Distance calculation
                    └── sklearn classifiers
                        └── Assessment Inc: correct / false
                            Assessment Ante: correct / false
                                └── Overlay visualization
