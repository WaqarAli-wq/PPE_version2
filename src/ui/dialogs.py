from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from src.camera import FILE, HTTP, RTSP, SOURCE_LABELS, WEBCAM, CameraConfig, list_webcams
from src.features import FEATURES

VIDEO_FILTER = "Videos (*.mp4 *.mov *.avi *.mkv *.MOV *.MP4);;All files (*)"


class FeatureChecklist(QGroupBox):
    """Checkboxes for every feature; unavailable ones are shown but disabled ('coming soon')."""

    def __init__(self, selected: List[str], parent=None):
        super().__init__("Features to run on this camera", parent)
        lay = QVBoxLayout(self)
        self.boxes = {}
        for key, cls in FEATURES.items():
            text = cls.title if cls.available else f"{cls.title}  (coming soon)"
            cb = QCheckBox(text)
            cb.setToolTip(cls.description)
            cb.setEnabled(cls.available)
            cb.setChecked(cls.available and key in selected)
            lay.addWidget(cb)
            self.boxes[key] = cb

    def selected(self) -> List[str]:
        return [k for k, cb in self.boxes.items() if cb.isChecked()]


class AddCameraDialog(QDialog):
    def __init__(self, parent=None, default_name: str = "Camera 1"):
        super().__init__(parent)
        self.setWindowTitle("Add camera")
        self.setMinimumWidth(460)
        self.result_config: Optional[CameraConfig] = None

        self.name = QLineEdit(default_name)
        self.kind = QComboBox()
        for k in (WEBCAM, RTSP, HTTP, FILE):
            self.kind.addItem(SOURCE_LABELS[k], k)

        # one input page per source type
        self.pages = QStackedWidget()
        # webcam
        wc = QWidget(); wl = QHBoxLayout(wc); wl.setContentsMargins(0, 0, 0, 0)
        self.webcam = QComboBox(); self.webcam.setEditable(True); self.webcam.addItem("0")
        detect = QPushButton("Detect"); detect.clicked.connect(self._detect_webcams)
        wl.addWidget(self.webcam, 1); wl.addWidget(detect)
        self.pages.addWidget(wc)
        # rtsp
        self.rtsp = QLineEdit(); self.rtsp.setPlaceholderText("rtsp://user:password@192.168.1.64:554/Streaming/Channels/101")
        self.pages.addWidget(self.rtsp)
        # http
        self.http = QLineEdit(); self.http.setPlaceholderText("http://192.168.1.20:8080/video  (e.g. IP Webcam phone app)")
        self.pages.addWidget(self.http)
        # file
        fc = QWidget(); fl = QHBoxLayout(fc); fl.setContentsMargins(0, 0, 0, 0)
        self.file = QLineEdit(); browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        fl.addWidget(self.file, 1); fl.addWidget(browse)
        self.pages.addWidget(fc)
        self.kind.currentIndexChanged.connect(self.pages.setCurrentIndex)

        self.hint = QLabel(); self.hint.setStyleSheet("color:#e5534b")
        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Source type", self.kind)
        form.addRow("Source", self.pages)

        self.features = FeatureChecklist(["ppe"])
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.features)
        lay.addWidget(self.hint)
        lay.addWidget(buttons)

    def _detect_webcams(self):
        self.hint.setText("Looking for webcams...")
        self.repaint()
        found = list_webcams()
        self.webcam.clear()
        for i in found or [0]:
            self.webcam.addItem(str(i))
        self.hint.setText("" if found else "No webcam answered. Check it isn't used by another app.")

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose video", "", VIDEO_FILTER)
        if path:
            self.file.setText(path)

    def _accept(self):
        kind = self.kind.currentData()
        source = {WEBCAM: self.webcam.currentText().strip(), RTSP: self.rtsp.text().strip(),
                  HTTP: self.http.text().strip(), FILE: self.file.text().strip()}[kind]
        if kind == WEBCAM and not source.isdigit():
            return self.hint.setText("Webcam must be a number (0 = built-in laptop camera).")
        if kind == RTSP and not source.lower().startswith("rtsp://"):
            return self.hint.setText("RTSP address must start with rtsp://")
        if kind == HTTP and not source.lower().startswith(("http://", "https://")):
            return self.hint.setText("Stream address must start with http:// or https://")
        if kind == FILE and not source:
            return self.hint.setText("Choose a video file.")
        name = self.name.text().strip() or SOURCE_LABELS[kind]
        self.result_config = CameraConfig(name=name, kind=kind, source=source,
                                          features=self.features.selected())
        self.accept()


class FeaturesDialog(QDialog):
    """Change which features run on an existing camera."""

    def __init__(self, camera_name: str, selected: List[str], parent=None, title: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title or f"Features - {camera_name}")
        self.checklist = FeatureChecklist(selected)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.checklist)
        lay.addWidget(buttons)

    def selected(self) -> List[str]:
        return self.checklist.selected()
