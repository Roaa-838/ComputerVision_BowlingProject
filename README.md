# 🎳 Bowling Pin Detection & Scoring System
> DSAI 352 — Computer Vision Final Project | Zewail City

A computer vision pipeline that processes a bowling video, detects when each pin falls, annotates the output video with visual markers and timestamps, and reports the total score across all rounds.

---

## Demo

| Before | After |
|--------|-------|
| Raw bowling video | Annotated video with per-pin fall timestamps, round detection, and final score |

- ✅ Green circle = standing pin  
- 🔴 Red circle + timestamp = fallen pin  
- 🟡 "PINSETTER" label = round boundary detected  
- 📊 Final overlay = total time + total pins knocked down  

---

## Project Structure

```
BowlingProject/
├── videos/
│   └── bowling video.mp4        ← input video (not tracked by git)
├── output/
│   └── annotated.mp4            ← output video (not tracked by git)
├── Bowling-Pin-Detection--1/    ← Roboflow dataset (downloaded by setup.py)
├── runs/                        ← YOLO training output (weights here)
├── setup.py                     ← downloads dataset from Roboflow
├── train.py                     ← fine-tunes YOLOv8n on pin dataset
├── detector.py                  ← YOLODetector class (pin + pinsetter detection)
├── tracker.py                   ← IoU-based pin identity tracker + round reset
├── fallen_classifier.py         ← disappearance-based fallen state constants
├── renderer.py                  ← draws markers, timestamps, HUD, summary
├── pipeline.py                  ← main orchestrator
├── requirements.txt
└── README.md
```

---

## Model & Approach

### Modeling requirement
The project uses **transfer learning**: YOLOv8n (pretrained on COCO) is fine-tuned on a custom bowling-pin dataset sourced from Roboflow (1120 images, 3 classes).

| Class | Description |
|-------|-------------|
| `bowling-ball` | The ball rolling down the lane |
| `bowling-pins` | Individual pins (tracked) |
| `sweep board` | The pinsetter machine — used as round boundary signal |

### Training results (30 epochs, CPU)
| Metric | Value |
|--------|-------|
| mAP50 | **0.974** |
| Precision | 0.969 |
| Recall | 0.882 |
| mAP50-95 | 0.821 |

### Fallen pin detection strategy
Aspect ratio alone fails at broadcast camera angles (standing pins look nearly square). Instead, a **disappearance-based criterion** is used:

> A pin is declared **fallen** when it disappears from the YOLO detector output for `DISAPPEAR_CONFIRM = 8` consecutive frames, after having been tracked for at least `MIN_SEEN_FRAMES = 10` frames.

The fall timestamp is **backdated** to when the pin first disappeared, not when the confirmation threshold was crossed.

### Round detection
> A new round is triggered when the **sweep board (pinsetter machine)** is detected for 3+ consecutive frames, followed by its disappearance and the appearance of 4+ fresh pin detections.

This cleanly separates rounds without relying on fragile heuristics.

---

## Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/BowlingProject.git
cd BowlingProject
```

### 2. Install dependencies
```bash
pip install ultralytics roboflow opencv-python numpy
```

### 3. Download the dataset
Edit `setup.py` and insert your free [Roboflow API key](https://roboflow.com), then:
```bash
python setup.py
```

### 4. Train the model
```bash
python train.py --data "Bowling-Pin-Detection--1/data.yaml" --epochs 30
```
Weights are saved to:
```
runs/detect/bowling_pins/weights/best.pt
```
> Training takes ~2.5 hours on CPU (AMD Ryzen 5). Use `--epochs 15` for a faster run.

### 5. Run the pipeline
```bash
python pipeline.py --input "videos/bowling video.mp4" --weights "runs/detect/bowling_pins/weights/best.pt" --output "output/annotated.mp4"
```

---

## Output Format

The annotated video contains:
- **Green circle** on each detected standing pin, labelled with its track ID
- **Red circle + `fell Xs` label** on each pin from the moment it falls onward
- **Top-left HUD**: elapsed time + cumulative pins knocked down
- **"PINSETTER"** overlay when the round-clearing machine is detected
- **Final 5-second summary screen**: total game duration + total pins knocked down

---

## Tuning Parameters

| File | Parameter | Default | Effect |
|------|-----------|---------|--------|
| `tracker.py` | `DISAPPEAR_CONFIRM` | `8` | Frames missing before pin declared fallen. Lower = faster but noisier |
| `tracker.py` | `MIN_SEEN_FRAMES` | `10` | Minimum frames tracked before a pin can fall. Prevents false positives |
| `tracker.py` | `MAX_MISSING_LIVE` | `60` | Frames before dropping a non-fallen ghost track |
| `tracker.py` | `DIST_THRESHOLD` | `120` | Pixel distance for fallback IoU matching |
| `detector.py` | `CONF_THRESHOLD` | `0.35` | YOLO confidence threshold. Lower = more detections, more noise |

---

## Pipeline Diagram

```
Input Video
    │
    ▼
YOLODetector.detect()
    │ pin bounding boxes
    │ pinsetter_visible flag
    ▼
PinTracker.update()
    │ stable pin IDs
    │ fallen timestamps
    │ round resets on pinsetter
    ▼
renderer.draw_pin / draw_hud / draw_final_summary
    │
    ▼
Output Annotated Video
```

---

## Dataset

- **Source**: [Roboflow Universe — Bowling Pin Detection](https://universe.roboflow.com/lsc-kik8c/bowling-pin-detection)
- **Images**: 964 source images → 1120 after augmentation
- **Format**: YOLOv8
- **Augmentations**: horizontal flip, brightness/exposure jitter, shear, Gaussian blur, salt-and-pepper noise

---

## Requirements

```
ultralytics>=8.0.0
roboflow
opencv-python
numpy
```

Python 3.11 | Tested on Windows 10

---

## Team

| Name | Role |
|------|------|
| [Your Name] | CV pipeline, training, tracking |
| [Teammate Name] | Video collection, evaluation |

Zewail City of Science and Technology — DSAI 352 Computer Vision, Spring 2025
