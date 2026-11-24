from datetime import datetime
from typing import Dict

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from src.features import Alert


def _thumb(bgr, h: int = 84) -> QPixmap:
    if bgr is None or not bgr.size:
        return QPixmap()
    w = max(1, int(bgr.shape[1] * h / bgr.shape[0]))
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h)), cv2.COLOR_BGR2RGB)
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class AlertCard(QFrame):
    false_alarm = Signal(object)
    confirmed = Signal(object)

    def __init__(self, alert: Alert):
        super().__init__()
        self.alert = alert
        self.setStyleSheet("AlertCard { background:#2a1517; border:1px solid #5a2a2d; border-radius:6px; }")
        img = QLabel()
        img.setPixmap(_thumb(alert.snapshot))
        img.setFixedWidth(64)
        img.setAlignment(Qt.AlignCenter)

        t = datetime.fromtimestamp(alert.time).strftime("%H:%M:%S")
        text = QLabel(f"<b>{alert.title}</b><br><span style='color:#f0b3ae'>{alert.detail}</span>"
                      f"<br><span style='color:#9aa4af'>{alert.camera_name} · {t}</span>")
        text.setWordWrap(True)

        fa = QPushButton("False alarm")
        fa.setToolTip("Dismiss: this is not a real violation. It won't alert again for this person.")
        ok = QPushButton("Confirm")
        ok.setToolTip("Real violation: record it and remove it from the list")
        fa.clicked.connect(lambda: self.false_alarm.emit(self))
        ok.clicked.connect(lambda: self.confirmed.emit(self))
        btns = QHBoxLayout()
        btns.addWidget(fa)
        btns.addWidget(ok)

        right = QVBoxLayout()
        right.addWidget(text)
        right.addLayout(btns)
        lay = QHBoxLayout(self)
        lay.addWidget(img)
        lay.addLayout(right, 1)


class AlertsPanel(QWidget):
    false_alarm = Signal(object)   # Alert
    confirmed = Signal(object)     # Alert

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(300)
        self.header = QLabel()
        self.header.setStyleSheet("font-size:15px; font-weight:bold; padding:6px 2px;")
        self.empty = QLabel("No active alerts")
        self.empty.setStyleSheet("color:#9aa4af; padding:12px;")
        self.empty.setAlignment(Qt.AlignCenter)

        self.list = QVBoxLayout()
        self.list.setSpacing(6)
        self.list.addWidget(self.empty)
        self.list.addStretch(1)
        holder = QWidget()
        holder.setLayout(self.list)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 0, 6, 6)
        lay.addWidget(self.header)
        lay.addWidget(scroll, 1)
        self.cards: Dict[str, AlertCard] = {}
        self._refresh()

    def add(self, alert: Alert):
        card = AlertCard(alert)
        card.false_alarm.connect(lambda c: self._resolve(c, self.false_alarm))
        card.confirmed.connect(lambda c: self._resolve(c, self.confirmed))
        self.list.insertWidget(0, card)  # newest on top
        self.cards[alert.id] = card
        self._refresh()

    def remove_camera(self, camera_id: str):
        for c in [c for c in self.cards.values() if c.alert.camera_id == camera_id]:
            self.cards.pop(c.alert.id)
            c.deleteLater()
        self._refresh()

    def count_for(self, camera_id: str) -> int:
        return sum(1 for c in self.cards.values() if c.alert.camera_id == camera_id)

    def _resolve(self, card: AlertCard, signal):
        self.cards.pop(card.alert.id, None)
        card.deleteLater()
        self._refresh()
        signal.emit(card.alert)

    def _refresh(self):
        n = len(self.cards)
        self.header.setText(f"Alerts ({n})")
        self.empty.setVisible(n == 0)
