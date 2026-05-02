# tracker.py
import numpy as np

# ── tuning knobs ──────────────────────────────────────────────
DISAPPEAR_CONFIRM   = 8     # frames missing → fallen (~0.27s @ 30fps)
MIN_SEEN_FRAMES     = 10    # must be tracked this long before it can fall
MAX_MISSING_LIVE    = 60    # frames before dropping a non-fallen track (~2s)
IOU_THRESHOLD       = 0.25
DIST_THRESHOLD      = 120   # px fallback matching distance
# ─────────────────────────────────────────────────────────────


def iou(a, b):
    ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
    ix1=max(ax1,bx1); iy1=max(ay1,by1)
    ix2=min(ax2,bx2); iy2=min(ay2,by2)
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    aA=max(0,ax2-ax1)*max(0,ay2-ay1)
    aB=max(0,bx2-bx1)*max(0,by2-by1)
    return inter/(aA+aB-inter+1e-6)


def cdist(a, b):
    ax=(a[0]+a[2])/2; ay=(a[1]+a[3])/2
    bx=(b[0]+b[2])/2; by=(b[1]+b[3])/2
    return ((ax-bx)**2+(ay-by)**2)**0.5


class TrackedPin:
    def __init__(self, pin_id, box):
        self.id             = pin_id
        self.box            = box
        self.state          = "standing"
        self.fallen_time    = None      # set once, never cleared
        self.frames_seen    = 1
        self.frames_missing = 0

    @property
    def center(self):
        x1,y1,x2,y2 = self.box
        return (int((x1+x2)/2), int((y1+y2)/2))


class PinTracker:
    def __init__(self):
        self.pins: dict[int, TrackedPin] = {}
        self._next_id           = 0
        self.round_num          = 1
        self._total_fallen_ever = 0
        self._pinsetter_seen    = False   # True once sweep board detected this round
        self._pinsetter_frames  = 0       # consecutive frames with pinsetter visible
        self._reset_pending     = False   # reset on next fresh-pin frame

    # ── main update — call once per frame ────────────────────
    def update(self,
               pin_detections:       list,   # Detection objects (class=pin only)
               pinsetter_visible:    bool,   # True if sweep board seen this frame
               timestamp_sec:        float
               ) -> dict[int, TrackedPin]:

        # ── pinsetter / round-boundary logic ──
        if pinsetter_visible:
            self._pinsetter_frames += 1
            if self._pinsetter_frames >= 3:          # seen 3 consecutive frames
                self._pinsetter_seen = True
                self._reset_pending  = True
        else:
            self._pinsetter_frames = 0

        # ── if pinsetter just left and new pins appear → reset ──
        if self._reset_pending and not pinsetter_visible and len(pin_detections) >= 4:
            self._do_reset(timestamp_sec)

        # ── match detections → existing tracks ──
        matched_track_ids = set()
        matched_det_idxs  = set()

        for di, det in enumerate(pin_detections):
            best_score, best_pin = -1, None
            for pin in self.pins.values():
                if pin.id in matched_track_ids:
                    continue
                score = iou(pin.box, det.box)
                if score < IOU_THRESHOLD:
                    d = cdist(pin.box, det.box)
                    score = (0.01 + (DIST_THRESHOLD-d)/DIST_THRESHOLD
                             if d < DIST_THRESHOLD else -1)
                if score > best_score:
                    best_score, best_pin = score, pin

            if best_score > 0 and best_pin is not None:
                matched_track_ids.add(best_pin.id)
                matched_det_idxs.add(di)
                best_pin.box             = det.box
                best_pin.frames_seen    += 1
                best_pin.frames_missing  = 0

        # ── register new detections ──
        for di, det in enumerate(pin_detections):
            if di not in matched_det_idxs:
                pin = TrackedPin(self._next_id, det.box)
                self.pins[self._next_id] = pin
                self._next_id += 1

        # ── age unmatched tracks; detect fallen by disappearance ──
        for pin in list(self.pins.values()):
            if pin.id in matched_track_ids:
                continue
            if pin.state == "fallen":
                continue   # keep for display

            pin.frames_missing += 1

            # ── confirm fallen: disappeared long enough ──
            if (pin.frames_missing >= DISAPPEAR_CONFIRM
                    and pin.frames_seen >= MIN_SEEN_FRAMES
                    and pin.fallen_time is None):
                pin.state = "fallen"
                # backdate: fell when it first disappeared
                pin.fallen_time = timestamp_sec - (pin.frames_missing / 30.0)
                self._total_fallen_ever += 1
                print(f"  [Tracker] Round {self.round_num} | "
                      f"Pin {pin.id} fell at {pin.fallen_time:.1f}s")

            elif pin.frames_missing > MAX_MISSING_LIVE:
                del self.pins[pin.id]

        return self.pins

    @property
    def total_fallen(self):
        return self._total_fallen_ever

    # ── private ───────────────────────────────────────────────
    def _do_reset(self, timestamp_sec: float):
        fallen_ids = [pid for pid, p in self.pins.items() if p.state == "fallen"]
        # also drop standing pins that are likely ghosts from old round
        ghost_ids  = [pid for pid, p in self.pins.items()
                      if p.state == "standing" and p.frames_missing > 10]
        for pid in fallen_ids + ghost_ids:
            if pid in self.pins:
                del self.pins[pid]
        self._reset_pending  = False
        self._pinsetter_seen = False
        self.round_num      += 1
        print(f"\n  ── Round {self.round_num} started at {timestamp_sec:.1f}s "
              f"(cleared {len(fallen_ids)} fallen + {len(ghost_ids)} ghost pins) ──\n")