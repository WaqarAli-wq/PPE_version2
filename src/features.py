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

    def process(self, frame: np.ndarray, t: float) -> List[Alert]:
        """Draw results onto `frame` in place and return NEW alerts.
        t = time of the frame in seconds (video time for files, clock time for live)."""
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

    GRACE_SECONDS = 5.0     # a violation must last this long before it is shown / alerted
    RECOVER_SECONDS = 1.0   # "recovered" = compliant for at least this long without a break
    FORGET_SECONDS = 2.0    # forget a person's timer if they are not seen for this long

    def __init__(self, camera_id: str, camera_name: str, grace_seconds: float = GRACE_SECONDS):
        super().__init__(camera_id, camera_name)
        # If the worker fixes the problem within the grace time (e.g. puts the helmet back
        # on), nothing is reported. The detector's per-frame result flickers, so a single
        # OK frame does not count as recovering: they must stay OK for RECOVER_SECONDS.
        self.grace_seconds = grace_seconds
        self.tracker = None
        self.frame_idx = 0
        self._alerted: Set[int] = set()
        self._violating_since: Dict[int, float] = {}  # track id -> time the violation started
        self._ok_since: Dict[int, float] = {}         # track id -> start of the current OK run
        self._last_seen: Dict[int, float] = {}
        self._last_bad: Dict[int, dict] = {}          # track id -> last non-compliant ppe_status

    def load(self) -> None:
        from src.tracker import PPETracker  # heavy (PyTorch): imported only when PPE is used
        self.tracker = PPETracker(conf=0.30)  # same settings as track_video.py

    @staticmethod
    def _items(status: Dict[str, bool]) -> Dict[str, bool]:
        """The 3 mandatory items, exactly as track_video.py computes them."""
        return {"helmet": status.get("helmet", False),
                "vest or full sleeves": status.get("vest", False) or status.get("full_sleeves", False),
                "gloves": status.get("gloves", False)}

    @staticmethod
    def _draw_checking(frame: np.ndarray, tid: int, bbox, seconds_left: float) -> None:
        """Worker is non-compliant but still inside the grace time: neutral amber box, no 'violation'."""
        x1, y1, x2, y2 = bbox
        amber = (0, 165, 255)
        draw_corner_rect(frame, (x1, y1, x2, y2), amber, thickness=2)
        text = f"ID: #{tid} [CHECKING {seconds_left:.0f}s]"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - 24)), (x1 + tw + 10, y1), amber, -1)
        cv2.putText(frame, text, (x1 + 5, max(16, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2,
                    cv2.LINE_AA)

    def process(self, frame: np.ndarray, t: float) -> List[Alert]:
        """t = time of this frame in seconds (video time for files, clock time for live)."""
        persons, items = self.tracker.process_frame(frame, frame_idx=self.frame_idx)
        self.frame_idx += 1
        snapshot_src = frame.copy()  # clean copy for alert thumbnails

        # --- drawing: same as track_video.py ---
        for it in items:
            if it["category"] in ("helmet", "vest", "gloves"):
                draw_ppe_item(frame, it["label"], it["conf"], it["bbox"])

        alerts = []
        counts = {"helmet": 0, "vest or full sleeves": 0, "gloves": 0, "safe": 0, "violation": 0, "checking": 0}
        for p in persons:
            tid, status = p["track_id"], p["ppe_status"]
            have = self._items(status)
            for k, ok in have.items():
                counts[k] += ok
            compliant = all(have.values())

            # --- 5-second grace timer ---
            self._last_seen[tid] = t
            if not compliant:
                self._last_bad[tid] = status  # what was missing, to keep showing it during flickers
            if compliant:
                ok_since = self._ok_since.setdefault(tid, t)
                if t - ok_since >= self.RECOVER_SECONDS:
                    self._violating_since.pop(tid, None)  # really recovered: forget the violation
            else:
                self._ok_since.pop(tid, None)
                self._violating_since.setdefault(tid, t)
            in_violation = tid in self._violating_since  # includes a brief OK flicker
            elapsed = t - self._violating_since.get(tid, t)
            confirmed = in_violation and elapsed >= self.grace_seconds
            if in_violation and compliant and not confirmed:
                compliant = False  # a one-frame "OK" inside the grace time is still "checking"

            if self.is_suppressed(tid):  # operator marked it as a false alarm
                x1, y1, x2, y2 = p["bbox"]
                draw_corner_rect(frame, (x1, y1, x2, y2), (150, 150, 150))
                cv2.putText(frame, f"ID: #{tid} [FALSE ALARM]", (x1 + 3, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                counts["safe"] += compliant
                continue

            if compliant and not confirmed:
                counts["safe"] += 1
                draw_person_track(frame, tid, p["bbox"], status)          # green SAFE (original)
            elif confirmed:
                counts["violation"] += 1
                bad = self._last_bad.get(tid, status)
                draw_person_track(frame, tid, p["bbox"], bad)             # red VIOLATION (original)
                if tid not in self._alerted:
                    self._alerted.add(tid)
                    x1, y1, x2, y2 = [max(0, v) for v in p["bbox"]]
                    alerts.append(Alert(
                        camera_id=self.camera_id, camera_name=self.camera_name, feature=self.key,
                        object_id=tid, title=f"PPE violation - ID #{tid}",
                        detail="Missing: " + ", ".join(k for k, ok in self._items(bad).items() if not ok),
                        snapshot=snapshot_src[y1:y2, x1:x2].copy()))
            else:
                counts["checking"] += 1
                self._draw_checking(frame, tid, p["bbox"], self.grace_seconds - elapsed)

        n = len(persons)
        judged = counts["safe"] + counts["violation"]
        draw_hud(frame, "SURVEILLANCE SAFETY AUDIT", {
            "Tracked Persons": n,
            "Helmets Detected": f"{counts['helmet']}/{n}",
            "Sleeves/Vest OK": f"{counts['vest or full sleeves']}/{n}",
            "Gloves Detected": f"{counts['gloves']}/{n}",
            "Compliant (Safe)": counts["safe"],
            "Violations (Risk)": counts["violation"],
            f"Checking (<{self.grace_seconds:.0f}s)": counts["checking"],
            "Compliance Rate": f"{counts['safe'] / judged * 100:.1f}%" if judged else "N/A",
        })
        # forget people who have not been seen for a while (short detection gaps are tolerated)
        gone = [i for i, seen in self._last_seen.items() if t - seen > self.FORGET_SECONDS]
        for i in gone:
            for d in (self._last_seen, self._violating_since, self._ok_since, self._last_bad):
                d.pop(i, None)
        return alerts


class ComingSoon(Feature):
    available = False

    def process(self, frame, t):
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
