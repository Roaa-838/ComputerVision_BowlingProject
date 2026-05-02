# train.py
"""
Fine-tunes YOLOv8n on the bowling pin dataset.
Output weights land in runs/detect/bowling_pins/weights/best.pt
"""
from ultralytics import YOLO
import argparse, os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="bowling-pin-detection-1/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--batch",  type=int, default=16)
    parser.add_argument("--model",  default="yolov8n.pt")   # nano = fast fine-tune
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data    = args.data,
        epochs  = args.epochs,
        imgsz   = args.imgsz,
        batch   = args.batch,
        name    = "bowling_pins",
        project = "runs/detect",
        exist_ok= True,
    )
    print("Training complete. Best weights:", "runs/detect/bowling_pins/weights/best.pt")

if __name__ == "__main__":
    main()