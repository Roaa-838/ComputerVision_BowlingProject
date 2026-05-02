# setup.py
"""
Downloads the bowling-pin-detection dataset (1120 images, YOLOv8 format).
Run once before training.
"""
import os
from roboflow import Roboflow

API_KEY = "tOOWi94Y9JWqHvI6Vzl4"   # ← paste your free key from roboflow.com

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("lsc-kik8c").project("bowling-pin-detection")
version  = project.version(1)
dataset  = version.download("yolov8")          # saves to ./bowling-pin-detection-1/
print("Dataset path:", dataset.location)