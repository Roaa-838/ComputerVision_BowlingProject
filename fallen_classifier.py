# fallen_classifier.py
"""
Optional smoothing layer: wraps the tracker's fallen_confirm logic.
Exposed here so you can adjust the confirmation window without touching tracker.py.
"""
FALLEN_CONFIRM_FRAMES = 5       # ~5 frames ≈ 0.17 s at 30 fps