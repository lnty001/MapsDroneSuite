"""Modern panels: processing progress card, activity log and photo gallery."""
from __future__ import annotations

import html
import time
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QProgressBar, QPushButton, QTextBrowser, QVBoxLayout, QWidget)

# share of the whole job taken by each stage (sums to 100)
STAGES = [
    ("Reading images", "Images", 2),
    ("Features", "Features", 9),
    ("Matching", "Matching", 13),
    ("Structure from motion", "Alignment", 12),
    ("Ground control", "GCPs", 2),
    ("Loading images for dense matching", "Load", 4),
    ("Dense matching", "Dense", 34),
    ("Orthophoto", "Ortho", 12),
    ("Point cloud", "Cloud", 5),
    ("DTM", "DTM", 4),
    ("Quality report", "Report", 3),
]


def _fmt(sec):
    sec = int(max(sec, 0))
    if sec >= 3600:
        return f"{sec // 3600} h {sec % 3600 // 60:02d} min"
    if sec >= 60:
        return f"{sec // 60} min {sec % 60:02d} s"
    return f"{sec} s"


class ProgressPanel(QFrame):
    """Card with one overall percentage bar for the whole job, the current stage and its own bar,
    stage chips (done / running / waiting), elapsed time, time left and a Cancel button."""
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ProgressCard")
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(6)
        top = QHBoxLayout()
        self.title = QLabel("Processing")
        self.title.setObjectName("CardTitle")
        self.times = QLabel("")
        self.times.setObjectName("CardMuted")
        self.cancel = QPushButton("Cancel")
        self.cancel.setObjectName("Danger")
        self.cancel.clicked.connect(self._cancel)
        self.hide_btn = QPushButton("Hide")
        self.hide_btn.clicked.connect(self.hide)
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.times)
        top.addSpacing(10)
        top.addWidget(self.cancel)
        top.addWidget(self.hide_btn)
        v.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setObjectName("BigProgress")
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(True)
        self.bar.setFormat("0%")
        v.addWidget(self.bar)
        row = QHBoxLayout()
        self.stage = QLabel("")
        self.stage.setObjectName("CardStage")
        self.sub = QProgressBar()
        self.sub.setObjectName("SmallProgress")
        self.sub.setRange(0, 1000)
        self.sub.setTextVisible(False)
        self.sub.setFixedWidth(220)
        row.addWidget(self.stage, 1)
        row.addWidget(self.sub)
        v.addLayout(row)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.chips = {}
        for key, short, _ in STAGES:
            c = QLabel(short)
            c.setObjectName("ChipWait")
            c.setAlignment(Qt.AlignCenter)
            chips.addWidget(c)
            self.chips[key] = c
        chips.addStretch(1)
        v.addLayout(chips)
        self.t0 = time.time()
        self.running = False
        self.hide()

    def start(self, title):
        self.title.setText(title)
        self.t0 = time.time()
        self.running = True
        self.bar.setValue(0)
        self.bar.setFormat("0%")
        self.sub.setValue(0)
        self.stage.setText("Starting…")
        self.cancel.setEnabled(True)
        self.cancel.setText("Cancel")
        for c in self.chips.values():
            self._chip(c, "ChipWait")
        self.show()

    def _chip(self, c, name):
        c.setObjectName(name)
        c.style().unpolish(c)
        c.style().polish(c)

    def update_stage(self, name, frac):
        if not self.running:
            return
        frac = min(max(float(frac), 0.0), 1.0)
        keys = [k for k, _, _ in STAGES]
        if name == "Done":
            overall = 1.0
        elif name in keys:
            k = keys.index(name)
            done_w = sum(w for _, _, w in STAGES[:k])
            overall = (done_w + STAGES[k][2] * frac) / 100.0
            for j, key in enumerate(keys):
                self._chip(self.chips[key], "ChipDone" if j < k else "ChipRun" if j == k else "ChipWait")
        else:
            overall = self.bar.value() / 1000
        overall = max(overall, self.bar.value() / 1000)
        self.bar.setValue(int(overall * 1000))
        self.bar.setFormat(f"{overall * 100:.0f}%")
        self.sub.setValue(int(frac * 1000))
        self.stage.setText(f"{name}  ·  {frac * 100:.0f}%")
        el = time.time() - self.t0
        left = el / overall * (1 - overall) if overall > 0.03 else None
        self.times.setText(f"Elapsed {_fmt(el)}" + (f"   ·   about {_fmt(left)} left" if left is not None else ""))

    def finish(self, ok=True, message=""):
        self.running = False
        self.cancel.setEnabled(False)
        el = time.time() - self.t0
        if ok:
            self.bar.setValue(1000)
            self.bar.setFormat("100%  ·  finished")
            for c in self.chips.values():
                self._chip(c, "ChipDone")
            self.stage.setText(message or "Finished")
        else:
            self.bar.setFormat(f"{self.bar.value() / 10:.0f}%  ·  stopped")
            self.stage.setText(message or "Stopped")
        self.times.setText(f"Total {_fmt(el)}")

    def _cancel(self):
        self.cancel.setEnabled(False)
        self.cancel.setText("Cancelling…")
        self.cancel_requested.emit()


class ActivityLog(QWidget):
    """Time-stamped activity feed with colour-coded entries (info, success, warning, error)."""

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        self.count = QLabel("")
        self.count.setObjectName("CardMuted")
        bar.addWidget(self.count)
        bar.addStretch(1)
        b1, b2 = QPushButton("Save log…"), QPushButton("Clear")
        b1.clicked.connect(self.save)
        b2.clicked.connect(self.clear)
        bar.addWidget(b1)
        bar.addWidget(b2)
        v.addLayout(bar)
        self.view = QTextBrowser()
        self.view.setObjectName("ActivityLog")
        self.view.setOpenExternalLinks(True)
        v.addWidget(self.view, 1)
        self.lines = []
        self.theme = theme

    def set_theme(self, theme):
        self.theme = theme

    def _kind(self, msg):
        m = msg.strip()
        low = m.lower()
        if low.startswith(("error", "✗")) or "traceback" in low or "failed" in low:
            return "error"
        if low.startswith("warning") or "warning:" in low:
            return "warn"
        if m.startswith(("✓", "Done", "Project saved", "Quality report")) or " done" in low[:40]:
            return "ok"
        if m.startswith(("▶", "====")):
            return "start"
        return "info"

    def add(self, msg):
        msg = str(msg)
        t = self.theme
        kind = self._kind(msg)
        colour = {"error": t["danger"], "warn": "#E9A23B", "ok": t["accent2"], "start": t["accent"], "info": t["muted"]}[kind]
        icon = {"error": "✖", "warn": "▲", "ok": "✔", "start": "▶", "info": "•"}[kind]
        stamp = time.strftime("%H:%M:%S")
        self.lines.append(f"{stamp}  {msg}")
        indent = 18 if msg.startswith("  ") else 0
        body = html.escape(msg.strip().lstrip("▶✓✔✗✖ ")).replace("\n", "<br>")
        weight = "600" if kind in ("start", "ok", "error") else "400"
        self.view.append(
            f"<table cellspacing=0 cellpadding=1 style='margin-left:{indent}px'><tr>"
            f"<td style='color:{t['muted']}; font-family:Consolas,monospace; font-size:8.5pt; padding-right:8px'>{stamp}</td>"
            f"<td style='color:{colour}; padding-right:6px'>{icon}</td>"
            f"<td style='color:{t['text'] if kind == 'info' else colour}; font-weight:{weight}'>{body}</td></tr></table>")
        self.count.setText(f"{len(self.lines)} entries")
        sb = self.view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear(self):
        self.view.clear()
        self.lines = []
        self.count.setText("")

    def save(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save log", "mapsdrone_log.txt", "Text (*.txt)")
        if p:
            Path(p).write_text("\n".join(self.lines), encoding="utf-8")

    def toPlainText(self):
        return "\n".join(self.lines)


def make_thumbnail(path, size=(240, 180)):
    """Fast JPEG thumbnail (decoded at reduced size). Returns (rgb bytes, w, h) or None. Thread safe."""
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im.draft("RGB", (size[0] * 2, size[1] * 2))
            im = ImageOps.exif_transpose(im.convert("RGB"))
            im.thumbnail(size)
            return im.tobytes(), im.width, im.height
    except Exception:
        return None


class PhotoGallery(QWidget):
    """Grid of thumbnails of the imported drone photos with their metadata; double-click to enlarge."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.header = QLabel("No photos imported yet. Use Photogrammetry ▸ Scan images (or File ▸ Import ▸ Drone images folder).")
        self.header.setObjectName("GalleryHeader")
        self.header.setWordWrap(True)
        v.addWidget(self.header)
        self.list = QListWidget()
        self.list.setObjectName("Gallery")
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setIconSize(QSize(200, 150))
        self.list.setGridSize(QSize(222, 200))
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setMovement(QListWidget.Static)
        self.list.setSpacing(6)
        self.list.itemDoubleClicked.connect(self._open)
        v.addWidget(self.list, 1)
        self.infos = {}

    def set_images(self, infos, summary=""):
        self.list.clear()
        self.infos = {}
        ph = QPixmap(200, 150)
        ph.fill(Qt.darkGray)
        placeholder = QIcon(ph)
        for im in infos:
            name = Path(im.path).name
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, im.path)
            it.setIcon(placeholder)
            tip = [f"<b>{html.escape(name)}</b>", f"Camera: {html.escape(str(im.model))}"]
            if im.lat is not None:
                tip.append(f"Lat {im.lat:.6f}  Lon {im.lon:.6f}")
            if im.alt is not None:
                tip.append(f"Altitude {im.alt:.1f} m" + (f" (above take-off {im.rel_alt:.1f} m)" if im.rel_alt is not None else ""))
            if im.yaw is not None:
                tip.append(f"Heading {im.yaw:.1f}°")
            tip.append(f"GNSS: {im.rtk or 'standard'}")
            it.setToolTip("<br>".join(tip))
            it.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            self.list.addItem(it)
            self.infos[im.path] = it
        self.header.setText(summary or f"{len(infos)} photos")

    def set_thumbnail(self, path, data):
        it = self.infos.get(path)
        if it is None or data is None:
            return
        buf, w, h = data
        img = QImage(buf, w, h, 3 * w, QImage.Format_RGB888).copy()
        it.setIcon(QIcon(QPixmap.fromImage(img)))

    def _open(self, item):
        path = item.data(Qt.UserRole)
        d = QDialog(self)
        d.setWindowTitle(Path(path).name)
        lay = QVBoxLayout(d)
        lbl = QLabel()
        data = make_thumbnail(path, (1400, 1000))
        if data:
            buf, w, h = data
            lbl.setPixmap(QPixmap.fromImage(QImage(buf, w, h, 3 * w, QImage.Format_RGB888).copy()))
        lay.addWidget(lbl)
        info = QLabel(item.toolTip())
        info.setTextFormat(Qt.RichText)
        lay.addWidget(info)
        d.resize(min(1500, (data[1] if data else 800) + 40), min(1100, (data[2] if data else 600) + 120))
        d.exec()
