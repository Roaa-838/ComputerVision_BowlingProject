# renderer.py
"""
Draws pin markers, fallen timestamps, and the end-of-video summary.
"""
import cv2
import numpy as np

# Visual style
STANDING_COLOR = (0,   255,   0)   # green circle = standing
FALLEN_COLOR   = (0,   0,   255)   # red  circle  = fallen
TEXT_COLOR     = (255, 255, 255)
FONT           = cv2.FONT_HERSHEY_SIMPLEX


def draw_pin(frame, pin, show_id=True):
    cx, cy = pin.center
    color  = FALLEN_COLOR if pin.state == "fallen" else STANDING_COLOR
    cv2.circle(frame, (cx, cy), 18, color, 3)

    if show_id:
        cv2.putText(frame, f"P{pin.id}", (cx-10, cy-22),
                    FONT, 0.5, color, 1, cv2.LINE_AA)

    if pin.fallen_time is not None:
        label = f"fell {pin.fallen_time:.1f}s"
        cv2.putText(frame, label, (cx-30, cy+35),
                    FONT, 0.45, FALLEN_COLOR, 1, cv2.LINE_AA)


def draw_hud(frame, current_sec: float, fallen_count: int):
    """Top-left HUD: elapsed time + running pin count."""
    cv2.putText(frame, f"Time: {current_sec:.1f}s",
                (10, 30), FONT, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Pins down: {fallen_count}",
                (10, 60), FONT, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)


def draw_final_summary(frame, total_sec: float, total_pins: int):
    """Overlay a semi-transparent box with the game summary."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (w//4, h//3), (3*w//4, 2*h//3), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    lines = [
        "GAME OVER",
        f"Total time : {total_sec:.1f} s",
        f"Pins knocked: {total_pins}",
    ]
    y0 = h//3 + 50
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (w//4 + 20, y0 + i*45),
                    FONT, 1.0, TEXT_COLOR, 2, cv2.LINE_AA)