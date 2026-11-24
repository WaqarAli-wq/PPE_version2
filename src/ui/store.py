"""Saved cameras (config/cameras.json) and the alert log (outputs/alerts_log.csv)."""
import csv
import json
import os
from datetime import datetime
from typing import List

import cv2

from src.camera import CameraConfig
from src.features import Alert

CAMERAS_FILE = "config/cameras.json"
ALERT_LOG = "outputs/alerts_log.csv"
SNAPSHOT_DIR = "outputs/alert_snapshots"


def load_cameras() -> List[CameraConfig]:
    if not os.path.exists(CAMERAS_FILE):
        return []
    with open(CAMERAS_FILE, encoding="utf-8") as f:
        return [CameraConfig(**c) for c in json.load(f)]


def save_cameras(cams: List[CameraConfig]) -> None:
    os.makedirs(os.path.dirname(CAMERAS_FILE), exist_ok=True)
    # uploaded video files are one-off jobs, not cameras: don't restore them on restart
    with open(CAMERAS_FILE, "w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in cams if c.is_live], f, indent=2)


def log_alert(alert: Alert, status: str) -> None:
    """status: 'raised', 'false_alarm' or 'confirmed'."""
    os.makedirs(os.path.dirname(ALERT_LOG), exist_ok=True)
    snap = ""
    if status == "raised" and alert.snapshot is not None and alert.snapshot.size:
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        snap = os.path.join(SNAPSHOT_DIR, f"{alert.id}.jpg")
        cv2.imwrite(snap, alert.snapshot)
    new = not os.path.exists(ALERT_LOG)
    with open(ALERT_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["logged_at", "alert_time", "camera", "feature", "object_id", "title", "detail",
                        "status", "snapshot"])
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    datetime.fromtimestamp(alert.time).isoformat(timespec="seconds"),
                    alert.camera_name, alert.feature, alert.object_id, alert.title, alert.detail, status, snap])
