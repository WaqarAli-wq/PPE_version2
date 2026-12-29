import math
import os
from pathlib import Path
from typing import Dict, List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QSplitter, QToolBar, QVBoxLayout, QWidget)

from src.camera import FILE, CameraConfig
from src.features import Alert
from src.ui import store
from src.ui.alerts_panel import AlertsPanel
from src.ui.camera_tile import CameraTile
from src.ui.dialogs import VIDEO_FILTER, AddCameraDialog, FeaturesDialog
from src.ui.worker import OUTPUT_DIR, CameraWorker

SITE_VIDEOS = Path(__file__).resolve().parents[3] / "originals"  # Music/originals

STYLE = """
QMainWindow, QWidget { background:#0d1117; color:#e6edf3; font-size:13px; }
QLabel { background:transparent; }
QToolBar { background:#161b22; border-bottom:1px solid #2d333b; spacing:6px; padding:4px; }
QPushButton { background:#21262d; border:1px solid #363b42; border-radius:6px; padding:5px 12px; }
QPushButton:hover { background:#30363d; }
QPushButton#primary { background:#1f6feb; border-color:#1f6feb; color:white; font-weight:bold; }
QToolButton { background:transparent; border:none; padding:2px 6px; font-size:15px; color:#c9d1d9; }
QToolButton:hover { background:#30363d; border-radius:4px; }
QLineEdit, QComboBox { background:#0d1117; border:1px solid #363b42; border-radius:4px; padding:4px; }
QGroupBox { border:1px solid #2d333b; border-radius:6px; margin-top:14px; padding-top:8px; }
QGroupBox::title { subcontrol-origin: margin; left:8px; padding:0 4px; }
QCheckBox:disabled { color:#6e7681; }
QProgressBar { background:#21262d; border:none; } QProgressBar::chunk { background:#1f6feb; }
QScrollArea { background:transparent; }
QSplitter::handle { background:#2d333b; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Surveillance System - Version 2")
        self.resize(1400, 850)
        self.setStyleSheet(STYLE)
        self.tiles: Dict[str, CameraTile] = {}
        self.workers: Dict[str, CameraWorker] = {}
        self.minimized: Dict[str, QPushButton] = {}

        tb = QToolBar()
        tb.setMovable(False)
        add = QPushButton("+  Add camera")
        add.setObjectName("primary")
        add.clicked.connect(self.add_camera)
        upload = QPushButton("⇪  Upload video")
        upload.clicked.connect(self.upload_video)
        tb.addWidget(add)
        tb.addWidget(upload)
        results = QPushButton("Open results folder")
        results.clicked.connect(self.open_results)
        tb.addWidget(results)
        self.summary = QLabel()
        self.summary.setStyleSheet("color:#9aa4af; padding-left:12px;")
        tb.addWidget(self.summary)
        self.addToolBar(tb)

        # camera grid + minimized bar
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        grid_holder = QWidget()
        grid_holder.setLayout(self.grid)
        self.empty = QLabel("No cameras yet.\n\nClick  “+ Add camera”  for a webcam, RTSP or HTTP camera,\n"
                            "or  “Upload video”  to process a recorded video.")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setStyleSheet("color:#9aa4af; font-size:15px;")

        self.min_bar = QHBoxLayout()
        self.min_label = QLabel("Minimized:")
        self.min_label.setStyleSheet("color:#9aa4af;")
        self.min_bar.addWidget(self.min_label)
        self.min_bar.addStretch(1)
        min_holder = QWidget()
        min_holder.setLayout(self.min_bar)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 8, 8, 8)
        ll.addWidget(self.empty, 1)
        ll.addWidget(grid_holder, 1)
        ll.addWidget(min_holder)

        self.alerts = AlertsPanel()
        self.alerts.false_alarm.connect(self.on_false_alarm)
        self.alerts.confirmed.connect(lambda a: self._after_resolve(a, "confirmed"))

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.alerts)
        split.setStretchFactor(0, 1)
        split.setSizes([1080, 320])
        self.setCentralWidget(split)

        for cfg in store.load_cameras():
            self._start(cfg, save=False)
        self._relayout()

    # ---- cameras ----
    def add_camera(self):
        dlg = AddCameraDialog(self, default_name=f"Camera {len(self.tiles) + 1}")
        if dlg.exec() and dlg.result_config:
            self._start(dlg.result_config)

    def upload_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Upload a video to process",
                                              str(SITE_VIDEOS) if SITE_VIDEOS.is_dir() else "", VIDEO_FILTER)
        if not path:
            return
        dlg = FeaturesDialog(os.path.basename(path), ["ppe"], self, title="Process video - choose features")
        if dlg.exec():
            self._start(CameraConfig(name=os.path.basename(path), kind=FILE, source=path,
                                     features=dlg.selected()))

    def open_results(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.startfile(os.path.abspath(OUTPUT_DIR))

    def _start(self, cfg: CameraConfig, save: bool = True):
        tile = CameraTile(cfg)
        tile.minimize_requested.connect(self.minimize)
        tile.remove_requested.connect(self.remove)
        tile.features_requested.connect(self.edit_features)
        tile.fullscreen_changed.connect(self._fullscreen_changed)
        w = CameraWorker(cfg)
        w.frame_ready.connect(tile.on_frame)
        w.status.connect(tile.on_status)
        w.stats.connect(tile.on_fps)
        w.progress.connect(tile.on_progress)
        w.alert.connect(self.on_alert)
        w.finished_file.connect(lambda path, c=cfg: self._file_done(c, path))
        self.tiles[cfg.id], self.workers[cfg.id] = tile, w
        w.start()
        self._relayout()
        if save:
            self._save()

    def remove(self, cam_id: str):
        cfg = self.tiles[cam_id].cfg
        if cfg.is_live and QMessageBox.question(self, "Remove camera", f"Remove “{cfg.name}”?") != QMessageBox.Yes:
            return
        self.workers.pop(cam_id).stop()
        tile = self.tiles.pop(cam_id)
        if tile.fullscreen:
            tile.fullscreen.close()
        tile.deleteLater()
        if cam_id in self.minimized:
            self.minimized.pop(cam_id).deleteLater()
        self.alerts.remove_camera(cam_id)
        self._relayout()
        self._save()

    def minimize(self, cam_id: str):
        tile = self.tiles[cam_id]
        btn = QPushButton(f"▢  {tile.cfg.name}")
        btn.setToolTip("Restore")
        btn.clicked.connect(lambda: self.restore(cam_id))
        self.min_bar.insertWidget(self.min_bar.count() - 1, btn)
        self.minimized[cam_id] = btn
        self._relayout()

    def restore(self, cam_id: str):
        self.minimized.pop(cam_id).deleteLater()
        self._relayout()

    def edit_features(self, cam_id: str):
        tile = self.tiles[cam_id]
        dlg = FeaturesDialog(tile.cfg.name, tile.cfg.features, self)
        if dlg.exec():
            keys = dlg.selected()
            tile.set_features(keys)
            self.workers[cam_id].set_features(keys)
            self._save()

    def _fullscreen_changed(self, cam_id: str, on: bool):
        if cam_id in self.workers:
            self.workers[cam_id].display_width = 1920 if on else 960

    def _file_done(self, cfg: CameraConfig, path: str):
        if path and cfg.id in self.tiles:
            self.tiles[cfg.id].on_status("Finished - saved")

    def _relayout(self):
        while self.grid.count():
            self.grid.takeAt(0)
        visible: List[CameraTile] = [t for cid, t in self.tiles.items() if cid not in self.minimized]
        for cid, t in self.tiles.items():
            t.setVisible(cid not in self.minimized)
        cols = max(1, math.ceil(math.sqrt(len(visible))))
        for i, t in enumerate(visible):
            self.grid.addWidget(t, i // cols, i % cols)
        self.empty.setVisible(not self.tiles)
        self.min_label.setVisible(bool(self.minimized))
        live = sum(1 for t in self.tiles.values() if t.cfg.is_live)
        self.summary.setText(f"{live} camera{'s' if live != 1 else ''}  ·  "
                             f"{len(self.tiles) - live} video job{'s' if len(self.tiles) - live != 1 else ''}")

    def _save(self):
        store.save_cameras([t.cfg for t in self.tiles.values()])

    # ---- alerts ----
    def on_alert(self, alert: Alert):
        if alert.camera_id not in self.tiles:
            return
        self.alerts.add(alert)
        store.log_alert(alert, "raised")
        self._update_badge(alert.camera_id)

    def on_false_alarm(self, alert: Alert):
        if alert.camera_id in self.workers:
            self.workers[alert.camera_id].suppress(alert.feature, alert.object_id)
        self._after_resolve(alert, "false_alarm")

    def _after_resolve(self, alert: Alert, status: str):
        store.log_alert(alert, status)
        self._update_badge(alert.camera_id)

    def _update_badge(self, cam_id: str):
        if cam_id in self.tiles:
            self.tiles[cam_id].set_alert_count(self.alerts.count_for(cam_id))

    def closeEvent(self, e):
        for w in self.workers.values():
            w.stop()
        for t in self.tiles.values():
            if t.fullscreen:
                t.fullscreen.close()
        super().closeEvent(e)
