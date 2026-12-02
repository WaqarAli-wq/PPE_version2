"""
Detection features that can be switched on per camera.

To add a feature later (number plates, virtual fence): subclass Feature, implement
process(), and set available = True in FEATURES. The UI picks it up automatically.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import cv2
import numpy as np

from src.visualizer import draw_corner_rect, draw_hud, draw_person_track, draw_ppe_item


@dataclass
class Alert:
    camera_id: str
    camera_name: str
    feature: str
    object_id: int               # e.g. the tracked person's ID
    title: str                   # short text, e.g. "PPE violation - ID #12"
    detail: str                  # e.g. "Missing: helmet, gloves"
    snapshot: np.ndarray         # BGR crop of the object
    time: float = field(default_factory=time.time)
    id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = f"{self.camera_id}-{self.feature}-{self.object_id}-{int(self.time)}"


class Feature:
    key = ""
    title = ""
    description = ""
    available = True

    def __init__(self, camera_id: str, camera_name: str):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self._suppressed: Set[int] = set()
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load models (called once, in the camera's worker thread)."""

    def process(self, frame: np.ndarray) -> List[Alert]:
        """Draw results onto `frame` in place and return NEW alerts."""
        raise NotImplementedError

    def suppress(self, object_id: int) -> None:
        """Operator marked this object's alert as a false alarm: don't alert on it again."""
        with self._lock:
            self._suppressed.add(object_id)

    def is_suppressed(self, object_id: int) -> bool:
        with self._lock:
            return object_id in self._suppressed


class PPEFeature(Feature):
    """Runs the team's original PPE pipeline (src/tracker.py, src/visualizer.py) unchanged."""

    key = "ppe"
    title = "PPE check"
    description = "Helmet + (vest or full sleeves) + gloves on every worker"

    def __init__(self, camera_id: str, camera_name: str, confirm_frames: int = 3):
        super().__init__(camera_id, camera_name)
        # Alert only after this many processed frames in a row show a violation,
        # so one missed detection doesn't raise an alarm.
        self.confirm_frames = confirm_frames
        self.tracker = None
        self.frame_idx = 0
        self._alerted: Set[int] = set()
        self._streak: Dict[int, int] = {}

    def load(self) -> None:
        from src.tracker import PPETracker  # heavy (PyTorch): imported only when PPE is used
        self.tracker = PPETracker(conf=0.30)  # same settings as track_video.py

    @staticmethod
    def _items(status: Dict[str, bool]) -> Dict[str, bool]:
        """The 3 mandatory items, exactly as track_video.py computes them."""
        return {"helmet": status.get("helmet", False),
                "vest or full sleeves": status.get("vest", False) or status.get("full_sleeves", False),
                "gloves": status.get("gloves", False)}

    def process(self, frame: np.ndarray) -> List[Alert]:
        persons, items = self.tracker.process_frame(frame, frame_idx=self.frame_idx)
        self.frame_idx += 1
        snapshot_src = frame.copy()  # clean copy for alert thumbnails

        # --- drawing: same as track_video.py ---
        for it in items:
            if it["category"] in ("helmet", "vest", "gloves"):
                draw_ppe_item(frame, it["label"], it["conf"], it["bbox"])

        alerts = []
        counts = {"helmet": 0, "vest or full sleeves": 0, "gloves": 0, "safe": 0}
        for p in persons:
            tid, status = p["track_id"], p["ppe_status"]
            have = self._items(status)
            for k, ok in have.items():
                counts[k] += ok
            compliant = all(have.values())
            counts["safe"] += compliant

            if self.is_suppressed(tid):  # operator marked it as a false alarm
                x1, y1, x2, y2 = p["bbox"]
                draw_corner_rect(frame, (x1, y1, x2, y2), (150, 150, 150))
                cv2.putText(frame, f"ID: #{tid} [FALSE ALARM]", (x1 + 3, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                continue
            draw_person_track(frame, tid, p["bbox"], status)

            # --- alerts (UI addition) ---
            self._streak[tid] = self._streak.get(tid, 0) + 1 if not compliant else 0
            if self._streak[tid] >= self.confirm_frames and tid not in self._alerted:
                self._alerted.add(tid)
                x1, y1, x2, y2 = [max(0, v) for v in p["bbox"]]
                alerts.append(Alert(
                    camera_id=self.camera_id, camera_name=self.camera_name, feature=self.key,
                    object_id=tid, title=f"PPE violation - ID #{tid}",
                    detail="Missing: " + ", ".join(k for k, ok in have.items() if not ok),
                    snapshot=snapshot_src[y1:y2, x1:x2].copy()))

        n = len(persons)
        draw_hud(frame, "SURVEILLANCE SAFETY AUDIT", {
            "Tracked Persons": n,
            "Helmets Detected": f"{counts['helmet']}/{n}",
            "Sleeves/Vest OK": f"{counts['vest or full sleeves']}/{n}",
            "Gloves Detected": f"{counts['gloves']}/{n}",
            "Compliant (Safe)": counts["safe"],
            "Violations (Risk)": n - counts["safe"],
            "Compliance Rate": f"{counts['safe'] / n * 100:.1f}%" if n else "N/A",
        })
        present = {p["track_id"] for p in persons}
        self._streak = {t: k for t, k in self._streak.items() if t in present}
        return alerts


class ComingSoon(Feature):
    available = False

    def process(self, frame):
        return []


class PlateFeature(ComingSoon):
    key = "plate"
    title = "Truck number plates"
    description = "Read plates and log entry / exit times"


class FenceFeature(ComingSoon):
    key = "fence"
    title = "Virtual fence"
    description = "Alert when someone enters a marked zone"


FEATURES: Dict[str, type] = {f.key: f for f in (PPEFeature, PlateFeature, FenceFeature)}


def make_feature(key: str, camera_id: str, camera_name: str) -> Optional[Feature]:
    cls = FEATURES.get(key)
    return cls(camera_id, camera_name) if cls and cls.available else None
