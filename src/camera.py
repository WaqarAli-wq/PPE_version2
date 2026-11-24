"""Camera sources: laptop/USB webcam, RTSP, HTTP/MJPEG stream, or a video file."""
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import cv2
import numpy as np

# RTSP over TCP is far more reliable than UDP on Wi-Fi / through routers
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

WEBCAM, RTSP, HTTP, FILE = "webcam", "rtsp", "http", "file"
SOURCE_LABELS = {WEBCAM: "Laptop / USB webcam", RTSP: "IP camera (RTSP)", HTTP: "IP camera (HTTP / MJPEG)",
                 FILE: "Video file"}


@dataclass
class CameraConfig:
    name: str
    kind: str                      # WEBCAM / RTSP / HTTP / FILE
    source: str                    # webcam index ("0"), URL, or file path
    features: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def is_live(self) -> bool:
        return self.kind != FILE

    def to_dict(self) -> dict:
        return asdict(self)


def open_capture(cfg: CameraConfig) -> cv2.VideoCapture:
    if cfg.kind == WEBCAM:
        # DirectShow opens Windows webcams much faster than the default backend
        cap = cv2.VideoCapture(int(cfg.source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cfg.source, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def list_webcams(max_index: int = 4) -> List[int]:
    """Indexes of webcams that open and return a frame."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    return found


class FrameSource:
    """
    Reads frames from a camera.
    - Live sources: a background thread keeps only the NEWEST frame, so slow detection
      never builds up a delay; frames in between are dropped.
    - Video files: frames are read in order (none dropped) so the whole file is processed.
    Reconnects automatically if a live stream drops.
    """

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 25.0
        self.total_frames = 0
        self._latest: Optional[np.ndarray] = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error = ""

    def open(self) -> bool:
        self.cap = open_capture(self.cfg)
        if not self.cap.isOpened():
            self.error = "Cannot open source"
            return False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not 1 <= self.fps <= 120:
            self.fps = 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.cfg.is_live else 0
        if self.cfg.is_live:
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()
        return True

    def _reader(self):
        fails = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok:
                fails = 0
                with self._lock:
                    self._latest, self._seq = frame, self._seq + 1
                continue
            fails += 1
            if fails >= 25:  # stream dropped: reconnect
                self.error = "Reconnecting..."
                self.cap.release()
                time.sleep(2)
                self.cap = open_capture(self.cfg)
                fails = 0
                if self.cap.isOpened():
                    self.error = ""
            else:
                time.sleep(0.02)

    def read(self, last_seq: int = -1):
        """Return (frame, seq). Live: newest frame, or (None, seq) if nothing new yet.
        File: next frame in order, or (None, -1) at the end."""
        if self.cfg.is_live:
            with self._lock:
                if self._latest is None or self._seq == last_seq:
                    return None, self._seq
                return self._latest, self._seq
        ok, frame = self.cap.read()
        return (frame, last_seq + 1) if ok else (None, -1)

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self.cap:
            self.cap.release()
