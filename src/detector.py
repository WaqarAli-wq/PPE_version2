"""Version 2 detector: our fine-tuned YOLOv8n finds workers, helmets, uniforms and gloves in one run per frame.

Version 1 ran three models (people, PPE, pose) and judged sleeves and gloves by skin colour. In our tests the
fine-tuned model did better than those colour rules, so version 2 uses it alone, with version 1's zone rules.
"""
from collections import deque
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT

WEIGHTS = "models/ppe_yolov8n_finetuned.pt"
IMGSZ = 640  # the size the model was trained at

# Minimum confidence per class, tuned on the training videos (Music/model_comparison/fyp_rules_tuned.json).
# Gloves are low on purpose: the model is unsure about most gloves, and a higher limit misses nearly all of them.
CONF = {"person": 0.30, "helmet": 0.30, "vest": 0.30, "gloves": 0.05}

# Where an item's centre must be inside the worker's box (0 = top, 1 = bottom), same as version 1
ZONES = {"helmet": (0.0, 0.45), "vest": (0.15, 0.80), "gloves": (0.35, 1.0)}

# Decisions use the last WINDOW_SECONDS, not one frame: a worker has an item if it was seen in at least this share of
# those frames. Gloves need fewer sightings because hands are hidden, small or blurred much of the time.
WINDOW_SECONDS = 1.5
MIN_SHARE = {"helmet": 0.5, "vest": 0.5, "gloves": 0.25}

# BoT-SORT = version 1's ByteTrack plus a correction for camera movement, so worker IDs change less often
TRACKER = dict(track_high_thresh=CONF["person"], track_low_thresh=0.1, new_track_thresh=CONF["person"],
               track_buffer=30, match_thresh=0.8, fuse_score=True, gmc_method="sparseOptFlow",
               proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model="auto", device="cpu")
TRACK_SCALE = 0.5  # the tracker works on a half-size frame: same result, much faster


def in_zone(item_box: List[int], person_box: List[int], category: str) -> bool:
    cx, cy = (item_box[0] + item_box[2]) / 2, (item_box[1] + item_box[3]) / 2
    x1, y1, x2, y2 = person_box
    top, bottom = ZONES[category]
    return x1 <= cx <= x2 and y1 + top * (y2 - y1) <= cy <= y1 + bottom * (y2 - y1)


def assign_items(persons: List[Dict[str, Any]], items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mark what each worker is wearing. Returns the items that belong to a worker."""
    used = []
    for it in items:
        owners = [p for p in persons if in_zone(it["bbox"], p["bbox"], it["category"])]
        for p in owners:
            p["ppe_status"][it["category"]] = True
        if owners:
            used.append(it)
    return used


class Smoother:
    """Turns flickering per-frame results into a steady decision per worker."""

    def __init__(self):
        self.seen: Dict[int, deque] = {}  # worker ID -> (time, items seen in that frame)

    def update(self, persons: List[Dict[str, Any]], t: float) -> None:
        for p in persons:
            h = self.seen.setdefault(p["track_id"], deque())
            h.append((t, p["ppe_status"]))
            while t - h[0][0] > WINDOW_SECONDS:
                h.popleft()
            p["ppe_status"] = {k: sum(s[k] for _, s in h) / len(h) >= share for k, share in MIN_SHARE.items()}
        for i in [i for i, h in self.seen.items() if t - h[-1][0] > WINDOW_SECONDS]:
            del self.seen[i]


class PPEDetector:
    """One per video: it remembers the worker IDs of that video."""

    def __init__(self, weights: str = WEIGHTS):
        self.model = YOLO(weights)
        self.tracker = BOTSORT(SimpleNamespace(**TRACKER))
        self.smoother = Smoother()

    def process_frame(self, frame: np.ndarray, t: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """t = time of the frame in seconds. Returns (tracked workers with their PPE status, PPE items worn by a worker)."""
        boxes = self.model.predict(frame, imgsz=IMGSZ, conf=min(CONF.values()), verbose=False)[0].boxes.cpu().numpy()
        names = np.array([self.model.names[int(c)] for c in boxes.cls], dtype=object)

        people = boxes[names == "person"].data.copy()
        people[:, :4] *= TRACK_SCALE
        small = cv2.resize(frame, None, fx=TRACK_SCALE, fy=TRACK_SCALE, interpolation=cv2.INTER_AREA)
        persons = [{"track_id": int(k[4]), "bbox": [int(v / TRACK_SCALE) for v in k[:4]], "conf": float(k[5]),
                    "ppe_status": {"helmet": False, "vest": False, "gloves": False}}
                   for k in self.tracker.update(Boxes(people, small.shape[:2]), small)]
        items = [{"category": n, "conf": float(c), "bbox": [int(v) for v in b]}
                 for n, c, b in zip(names, boxes.conf, boxes.xyxy) if n != "person" and c >= CONF[n]]
        used = assign_items(persons, items)
        self.smoother.update(persons, t)
        return persons, used
