# pipeline.py
import cv2, argparse, os
from detector import YOLODetector
from tracker  import PinTracker
from renderer import draw_pin, draw_hud, draw_final_summary

SUMMARY_EXTRA_SECONDS = 5

def run(input_path, weights_path, output_path):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {input_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(output_path,
                          cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (width, height))

    detector = YOLODetector(weights_path)
    tracker  = PinTracker()

    total_sec            = total_frames / fps
    summary_extra_frames = int(SUMMARY_EXTRA_SECONDS * fps)

    print(f"Video: {width}x{height}  {fps:.1f}fps  "
          f"{total_frames} frames  ({total_sec:.1f}s)")

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        current_sec = frame_idx / fps

        # ── detect ──
        pin_dets, pinsetter = detector.detect(frame)

        # ── track ──
        pins = tracker.update(pin_dets, pinsetter, current_sec)

        # ── render ──
        for pin in pins.values():
            draw_pin(frame, pin)
        draw_hud(frame, current_sec, tracker.total_fallen)

        # optional: show pinsetter indicator
        if pinsetter:
            cv2.putText(frame, "PINSETTER", (width//2 - 80, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

        out.write(frame)

        if frame_idx % 100 == 0:
            print(f"  processed {frame_idx}/{total_frames} frames  "
                  f"(round {tracker.round_num}, "
                  f"total fallen: {tracker.total_fallen})")

    cap.release()

    # ── summary frames ──
    cap2 = cv2.VideoCapture(input_path)
    last_frame = None
    while True:
        r, f = cap2.read()
        if not r: break
        last_frame = f
    cap2.release()

    if last_frame is not None:
        for _ in range(summary_extra_frames):
            sf = last_frame.copy()
            draw_final_summary(sf, total_sec, tracker.total_fallen)
            out.write(sf)

    out.release()
    print(f"\nDone! → {output_path}")
    print(f"Total rounds: {tracker.round_num}")
    print(f"Total pins knocked down: {tracker.total_fallen}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",   required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--output",  default="output/annotated.mp4")
    args = p.parse_args()
    run(args.input, args.weights, args.output)