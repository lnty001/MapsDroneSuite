"""Reusable UI pieces: ribbon, parameter dialog, background worker, map canvas."""
from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from .icons import make_icon


# ------------------------------------------------------------------ ribbon
class RibbonGroup(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("RibbonGroup")
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 4, 6, 2)
        v.setSpacing(2)
        self.row = QHBoxLayout()
        self.row.setSpacing(2)
        v.addLayout(self.row)
        lbl = QLabel(title)
        lbl.setObjectName("RibbonGroupTitle")
        lbl.setAlignment(Qt.AlignCenter)
        v.addWidget(lbl)

    def add(self, text, glyph, color, slot, tip=""):
        b = QToolButton()
        b.setObjectName("RibbonButton")
        b.setText(text)
        b.setIcon(make_icon(glyph, color))
        b.setIconSize(QSize(30, 30))
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setMinimumWidth(70)
        b.setMinimumHeight(76)
        b.setMaximumWidth(96)
        b.setToolTip(f"<b>{text.replace(chr(10), ' ')}</b><br>{tip}" if tip else text)
        b.clicked.connect(slot)
        self.row.addWidget(b)
        return b


class Ribbon(QTabWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("Ribbon")
        self.setDocumentMode(True)
        self.setFixedHeight(150)

    def page(self, title):
        w = QWidget()
        w.setObjectName("RibbonPage")
        h = QHBoxLayout(w)
        h.setContentsMargins(8, 6, 8, 6)
        h.setSpacing(8)
        h.addStretch(1)
        self.addTab(w, title)
        return w

    @staticmethod
    def group(page, title) -> RibbonGroup:
        g = RibbonGroup(title)
        lay = page.layout()
        lay.insertWidget(lay.count() - 1, g)
        return g


# ------------------------------------------------------------------ parameter dialog
class ParamDialog(QDialog):
    """Build a form from a spec: [(key, label, default, kind/choices, tooltip)].
    kind: float | int | bool | str | file | savefile | dir | list of choices."""

    def __init__(self, title, spec, parent=None, intro=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(480)
        v = QVBoxLayout(self)
        if intro:
            l = QLabel(intro)
            l.setWordWrap(True)
            v.addWidget(l)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        v.addLayout(form)
        self.widgets = {}
        for item in spec:
            key, label, default, kind = item[:4]
            tip = item[4] if len(item) > 4 else ""
            if isinstance(kind, (list, tuple)):
                w = QComboBox()
                w.addItems([str(c) for c in kind])
                if default is not None:
                    w.setCurrentText(str(default))
                get = w.currentText
            elif kind == "float":
                w = QDoubleSpinBox()
                w.setDecimals(4)
                w.setRange(-1e9, 1e9)
                w.setValue(float(default))
                get = w.value
            elif kind == "int":
                w = QSpinBox()
                w.setRange(-1_000_000, 1_000_000)
                w.setValue(int(default))
                get = w.value
            elif kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(default))
                get = w.isChecked
            elif kind in ("file", "savefile", "dir"):
                w = QWidget()
                h = QHBoxLayout(w)
                h.setContentsMargins(0, 0, 0, 0)
                e = QLineEdit(str(default or ""))
                b = QPushButton("Browse…")
                h.addWidget(e, 1)
                h.addWidget(b)
                def browse(_=False, e=e, kind=kind):
                    if kind == "file":
                        p, _ = QFileDialog.getOpenFileName(self, label)
                    elif kind == "savefile":
                        p, _ = QFileDialog.getSaveFileName(self, label)
                    else:
                        p = QFileDialog.getExistingDirectory(self, label)
                    if p:
                        e.setText(p)
                b.clicked.connect(browse)
                get = e.text
            else:
                w = QLineEdit(str(default))
                get = w.text
            if tip:
                w.setToolTip(tip)
            form.addRow(label, w)
            self.widgets[key] = get
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setObjectName("Primary")
        bb.button(QDialogButtonBox.Ok).setText("Run")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def values(self):
        return {k: g() for k, g in self.widgets.items()}

    @classmethod
    def ask(cls, parent, title, spec, intro=""):
        d = cls(title, spec, parent, intro)
        return d.values() if d.exec() == QDialog.Accepted else None


# ------------------------------------------------------------------ worker
class WorkerSignals(QObject):
    done = Signal(object)
    failed = Signal(str)
    log = Signal(str)
    progress = Signal(str, float)
    item = Signal(object)


class Worker(QRunnable):
    _alive = set()   # keep Python wrappers alive until their results are delivered (PySide ownership)

    def __init__(self, fn, *a, **kw):
        super().__init__()
        self.setAutoDelete(False)
        self.fn, self.a, self.kw = fn, a, kw
        self.signals = WorkerSignals()
        Worker._alive.add(self)
        self.signals.done.connect(self._release)
        self.signals.failed.connect(self._release)

    def _release(self, *_):
        from PySide6.QtCore import QTimer
        QTimer.singleShot(1000, lambda: Worker._alive.discard(self))   # after all slots have run

    def run(self):
        try:
            self.signals.done.emit(self.fn(*self.a, **self.kw))
        except Exception as exc:
            self.signals.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


# ------------------------------------------------------------------ map canvas
class MapCanvas(QWidget):
    cursor_moved = Signal(float, float)

    def __init__(self, theme):
        super().__init__()
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        self.fig = Figure(facecolor=theme["canvas"])
        self.ax = self.fig.add_axes([0.09, 0.07, 0.89, 0.91])
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.toolbar)
        v.addWidget(self.canvas, 1)
        self.apply_theme(theme)
        self.canvas.mpl_connect("motion_notify_event", self._move)

    def apply_theme(self, t):
        self.theme = t
        self.fig.set_facecolor(t["canvas"])
        self.ax.set_facecolor(t["canvas"])
        for s in self.ax.spines.values():
            s.set_color(t["border"])
        self.ax.tick_params(colors=t["muted"], labelsize=7)
        self.canvas.draw_idle()

    def _move(self, ev):
        if ev.inaxes and ev.xdata is not None:
            self.cursor_moved.emit(ev.xdata, ev.ydata)

    def clear(self):
        self.ax.clear()
        self.apply_theme(self.theme)

    def finish(self, keep_view=False):
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.ticklabel_format(useOffset=False, style="plain")
        self.ax.grid(True, color=self.theme["border"], lw=0.4, ls=":")
        self.canvas.draw_idle()
