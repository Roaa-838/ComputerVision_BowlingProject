# Tracking bowling pins across video frames

YOLO detects pins and the sweep board. [The tracker](tracker.py) associates detections using box overlap and center distance. OpenCV draws pin identities, round indicators and a final summary.

## What counts as a fall?

A track needs at least ten observations. Eight consecutive missing frames then confirm a fall. The tracker backdates its estimate using a 30 fps assumption. Occlusions, camera motion and a different frame rate can affect counts and timing. A labeled sequence would allow event-level precision, recall and timing error to be measured.

## Local use

Use an isolated Python environment and a video you have permission to process. The tracker tests run with NumPy alone.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python pipeline.py --input match.mp4 --weights best.pt --output output/annotated.mp4
```

Supply a checkpoint trained on the classes in [detector.py](detector.py). To train one, set `ROBOFLOW_API_KEY` in the process environment and run `python setup.py` with authorized access to the `lsc-kik8c/bowling-pin-detection` project, version 1. Then run `python train.py --data bowling-pin-detection-1/data.yaml` with the actual dataset path. The default starting model is YOLOv8n.

Check the Roboflow project terms and Ultralytics license before sharing images, weights or clips.

## Attribution

No code license is specified. Contact the authors before reuse. External datasets, model weights and third-party software retain their own terms.
