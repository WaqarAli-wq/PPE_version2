from collections import defaultdict, deque
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
from ultralytics import YOLO

from src.detector import PPEDetector, pick_device
from src.pose_analyzer import PoseSafetyAnalyzer

PPE_KEYS = ("helmet", "vest", "full_sleeves", "gloves")

# Vertical band of the person box (fraction of height) where each item's centre must fall
REGIONS = {"helmet": (0.0, 0.45), "no_helmet": (0.0, 0.45),
           "vest": (0.15, 0.80), "no_vest": (0.15, 0.80),
           "gloves": (0.35, 1.0)}


def centre_in_band(item_box: List[int], person_box: List[int], band: Tuple[float, float]) -> bool:
    cx, cy = (item_box[0] + item_box[2]) / 2.0, (item_box[1] + item_box[3]) / 2.0
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    return x1 <= cx <= x2 and y1 + band[0] * h <= cy <= y1 + band[1] * h


class PPETracker:
    """
    Tracks people with YOLOv8 + ByteTrack (every frame) and checks PPE
    (helmet, full sleeves, gloves; vest for information) every `ppe_every` frames.

    Each track keeps its last `vote_window` PPE results (True / False / None = not visible),
    and the shown status is the majority of the known votes, so one missed detection does
    not flip SAFE/VIOLATION. An item that was never visible stays None (unknown).
    """

    def __init__(self, tracking_weights: str = "models/yolov8n.pt",
                 ppe_detector: Optional[PPEDetector] = None,
                 pose_weights: str = "models/yolov8n-pose.pt",
                 conf: float = 0.35, ppe_every: int = 3, ppe_imgsz: int = 1280,
                 vote_window: int = 5, pose_imgsz: int = 256, device: Optional[str] = None):
        self.device = device or pick_device()
        self.tracking_model = YOLO(tracking_weights)
        self.detector = ppe_detector or PPEDetector(device=self.device)
        self.pose_analyzer = PoseSafetyAnalyzer(pose_weights, device=self.device, imgsz=pose_imgsz)
        self.conf = conf
        self.ppe_every = max(1, ppe_every)
        self.ppe_imgsz = ppe_imgsz
        self.votes = defaultdict(lambda: {k: deque(maxlen=vote_window) for k in PPE_KEYS})
        self.last_seen: Dict[int, int] = {}
        self.ppe_items: List[Dict[str, Any]] = []
        self.frame_idx = 0

    def process_frame(self, frame: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return (tracked persons with smoothed ppe_status, latest PPE item detections)."""
        h, w = frame.shape[:2]
        res = self.tracking_model.track(frame, tracker="bytetrack.yaml", persist=True, classes=[0],
                                        conf=self.conf, device=self.device, verbose=False)[0]
        persons = []
        if res.boxes is not None and res.boxes.id is not None:
            for box, tid, score in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().numpy(),
                                       res.boxes.conf.cpu().numpy()):
                persons.append({"track_id": int(tid), "bbox": [int(v) for v in box], "conf": float(score)})

        if self.frame_idx % self.ppe_every == 0:
            self._update_ppe(frame, persons, w, h)

        for p in persons:
            self.last_seen[p["track_id"]] = self.frame_idx
            p["ppe_status"] = self._smoothed(p["track_id"])
        self._forget_old_tracks()
        self.frame_idx += 1
        return persons, self.ppe_items

    def _update_ppe(self, frame: np.ndarray, persons: List[Dict[str, Any]], w: int, h: int) -> None:
        self.ppe_items = self.detector.detect(frame, imgsz=self.ppe_imgsz)

        # Pose checks for all people in one batched call
        crops, crop_owner = [], []
        for i, p in enumerate(persons):
            x1, y1, x2, y2 = p["bbox"]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 > 20 and y2 - y1 > 40:
                crops.append(frame[y1:y2, x1:x2])
                crop_owner.append(i)
        pose = [{"full_sleeves": None, "gloves": None} for _ in persons]
        for i, info in zip(crop_owner, self.pose_analyzer.analyze_people(crops)):
            pose[i] = info

        for p, pz in zip(persons, pose):
            found = {cat: any(it["category"] == cat and centre_in_band(it["bbox"], p["bbox"], band)
                              for it in self.ppe_items)
                     for cat, band in REGIONS.items()}
            sleeves = pz["full_sleeves"]  # True / False / None (arms hidden)
            v = self.votes[p["track_id"]]
            v["helmet"].append(found["helmet"] and not found["no_helmet"])
            # Full sleeves are required on their own; a vest does NOT replace them
            v["full_sleeves"].append(sleeves)
            # Vest is recorded for information only (not part of the compliance rule)
            v["vest"].append(False if found["no_vest"] else (True if found["vest"] else None))
            # Gloves: a glove detection is enough; otherwise the wrist skin check (None if hidden)
            v["gloves"].append(True if found["gloves"] else pz["gloves"])

    def _smoothed(self, track_id: int) -> Dict[str, Optional[bool]]:
        """Majority of the known votes; None (unknown) if there are no known votes yet."""
        out = {}
        for k, votes in self.votes[track_id].items():
            known = [x for x in votes if x is not None]
            out[k] = None if not known else sum(known) * 2 > len(known)
        return out

    def _forget_old_tracks(self, max_age: int = 90) -> None:
        for tid in [t for t, seen in self.last_seen.items() if self.frame_idx - seen > max_age]:
            self.last_seen.pop(tid, None)
            self.votes.pop(tid, None)
