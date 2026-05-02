# detector.py
from ultralytics import YOLO
import numpy as np

CONF_THRESHOLD    = 0.35
PIN_CLASS_NAMES   = {"bowling-pins", "bowling-pin", "pin", "pins"}
SWEEP_CLASS_NAMES = {"sweep board", "sweep", "pinsetter", "machine"}


class Detection:
    def __init__(self, box_xyxy, conf):
        self.box  = box_xyxy
        self.conf = conf

    @property
    def center(self):
        x1,y1,x2,y2 = self.box
        return (int((x1+x2)/2), int((y1+y2)/2))

    @property
    def area(self):
        x1,y1,x2,y2 = self.box
        return max(0, x2-x1) * max(0, y2-y1)


class YOLODetector:
    def __init__(self, weights_path: str):
        self.model      = YOLO(weights_path)
        self.names      = self.model.names
        self.pin_ids    = self._find_ids(PIN_CLASS_NAMES)
        self.sweep_ids  = self._find_ids(SWEEP_CLASS_NAMES)
        print(f"[Detector] Model classes  : {self.names}")
        print(f"[Detector] Pin class IDs  : {self.pin_ids}")
        print(f"[Detector] Sweep class IDs: {self.sweep_ids}")

    def _find_ids(self, name_set: set) -> set:
        return {cid for cid, name in self.names.items()
                if name.lower() in name_set}

    def detect(self, frame: np.ndarray):
        """
        Returns:
            pin_detections  : list[Detection]
            pinsetter_visible: bool
        """
        results = self.model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
        pin_detections    = []
        pinsetter_visible = False

        for box in results.boxes:
            cls_id = int(box.cls[0])
            x1,y1,x2,y2 = box.xyxy[0].tolist()

            if cls_id in self.sweep_ids:
                pinsetter_visible = True
                continue

            if cls_id not in self.pin_ids:
                continue

            if (y2-y1)*(x2-x1) < 400:   # skip tiny noise
                continue

            pin_detections.append(
                Detection((x1,y1,x2,y2), float(box.conf[0]))
            )

        return pin_detections, pinsetter_visible