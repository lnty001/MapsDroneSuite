"""Reusable UI pieces: ribbon, parameter dialog, background worker, map canvas."""
from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QTimer, Signal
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
        b.setText(text.replace("&", "&&"))        # a single & would be read as a shortcut mark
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
        self.fig = Figure(facecolor=theme["canvas"], dpi=100)
        self.ax = self.fig.add_axes([0.065, 0.05, 0.925, 0.94])
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.toolbar)
        v.addWidget(self.canvas, 1)
        self.apply_theme(theme)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("key_press_event", self._key)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self._dig = None            # active drawing: {"mode", "done", "pts"}
        self._dig_art = []
        # level-of-detail rasters: only the visible window, at screen resolution, is ever drawn
        self._rasters = []          # [{"img", "src", "extent", "kind", "cell", ...}]
        self._overviews = {}        # id(src) -> (src ref, stride, overview array)
        self._lod_timer = QTimer(self)
        self._lod_timer.setSingleShot(True)
        self._lod_timer.setInterval(120)
        self._lod_timer.timeout.connect(self.update_rasters)
        self._drag = None
        self.canvas.mpl_connect("scroll_event", self._scroll)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("resize_event", lambda ev: self._lod_timer.start())
        self.zoom_all_callback = None

    # ---- fast raster display --------------------------------------------------------
    MAX_OVERVIEW = 2048

    def _overview(self, src):
        """Small copy of a big raster (cached), used for the first paint and for whole-site views."""
        key = id(src)
        hit = self._overviews.get(key)
        if hit is not None and hit[0] is src:
            return hit[1], hit[2]
        st = max(1, int(np.ceil(max(src.shape[:2]) / self.MAX_OVERVIEW)))
        ov = np.ascontiguousarray(src[::st, ::st])
        if len(self._overviews) > 24:
            self._overviews.clear()
        self._overviews[key] = (src, st, ov)
        return st, ov

    def add_raster(self, src, extent, kind="rgb", cell=None, zorder=0, alpha=1.0, cmap=None, vmin=None, vmax=None, hide_below=None):
        """Show a raster of any size without freezing the window. kind: 'rgb' (uint8 RGB/RGBA), 'scalar'
        (elevations or analysis values with a colour map) or 'hillshade' (shaded relief of an elevation grid).
        Returns the matplotlib image (for a colour bar)."""
        st, ov = self._overview(src)
        spec = {"src": src, "extent": tuple(map(float, extent)), "kind": kind, "cell": cell, "hide": hide_below, "win": None}
        data = self._prepare(spec, ov, st)
        kw = {}
        if kind == "scalar":
            if vmin is None or vmax is None:
                fin = ov[np.isfinite(ov)]
                lo, hi = (np.percentile(fin, [0.5, 99.5]) if fin.size else (0, 1))
                vmin = lo if vmin is None else vmin
                vmax = hi if vmax is None else vmax
            kw = dict(cmap=cmap or "terrain", vmin=vmin, vmax=vmax)
        elif kind == "hillshade":
            kw = dict(cmap="gray", vmin=0, vmax=1)
        spec["img"] = self.ax.imshow(data, extent=spec["extent"], zorder=zorder, alpha=alpha, interpolation="nearest",
                                     resample=False, **kw)
        self._rasters.append(spec)
        return spec["img"]

    def _prepare(self, spec, arr, stride):
        if spec["kind"] == "hillshade":
            from ..core.surface import Grid, hillshade
            return hillshade(Grid(arr, 0.0, 0.0, (spec["cell"] or 1.0) * stride))
        if spec["kind"] == "scalar" and spec["hide"] is not None:
            return np.where(arr < spec["hide"], np.nan, arr)
        return arr

    def update_rasters(self):
        """Re-cut every raster to the current view at about screen resolution."""
        if not self._rasters:
            return
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        bb = self.ax.get_window_extent()
        scr_w, scr_h = max(bb.width, 100), max(bb.height, 100)
        changed = False
        for sp in self._rasters:
            src = sp["src"]
            H, W = src.shape[:2]
            L, R, B, T = sp["extent"]
            px, py = (R - L) / W, (T - B) / H
            # visible window plus a margin, so a short pan shows no empty edge
            mx, my = (x1 - x0) * 0.25, (y1 - y0) * 0.25
            c0 = int(np.clip(np.floor((x0 - mx - L) / px), 0, W)); c1 = int(np.clip(np.ceil((x1 + mx - L) / px), 0, W))
            r0 = int(np.clip(np.floor((T - (y1 + my)) / py), 0, H)); r1 = int(np.clip(np.ceil((T - (y0 - my)) / py), 0, H))
            if c1 <= c0 or r1 <= r0:
                continue
            st = max(1, int(np.floor(min((x1 - x0) / px / scr_w, (y1 - y0) / py / scr_h))))
            ov_st, ov = self._overview(src)
            if st >= ov_st and c0 == 0 and r0 == 0 and c1 == W and r1 == H:
                win = ("ov",)
            else:
                c0, r0 = c0 - c0 % st, r0 - r0 % st
                win = (r0, r1, c0, c1, st)
            if win == sp["win"]:
                continue
            sp["win"] = win
            if win == ("ov",):
                arr, s_used, (r0, c0) = ov, ov_st, (0, 0)
                r1, c1 = H, W
            else:
                arr, s_used = src[r0:r1:st, c0:c1:st], st
            data = self._prepare(sp, arr, s_used)
            nr, nc = data.shape[:2]
            sp["img"].set_data(data)
            sp["img"].set_extent((L + c0 * px, L + (c0 + nc * s_used) * px, T - (r0 + nr * s_used) * py, T - r0 * py))
            changed = True
        if changed:
            self.canvas.draw_idle()

    def _view_changed(self, *_):
        self._lod_timer.start()

    # ---- mouse: wheel zoom about the cursor, drag to pan, double-click = zoom to extent
    def _scroll(self, ev):
        if ev.xdata is None or ev.inaxes is not self.ax:
            return
        f = 1 / 1.25 if ev.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim(); y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(ev.xdata - (ev.xdata - x0) * f, ev.xdata + (x1 - ev.xdata) * f)
        self.ax.set_ylim(ev.ydata - (ev.ydata - y0) * f, ev.ydata + (y1 - ev.ydata) * f)
        self.canvas.draw_idle()

    def zoom_by(self, f):
        x0, x1 = self.ax.get_xlim(); y0, y1 = self.ax.get_ylim()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.ax.set_xlim(cx - (cx - x0) * f, cx + (x1 - cx) * f)
        self.ax.set_ylim(cy - (cy - y0) * f, cy + (y1 - cy) * f)
        self.canvas.draw_idle()

    def pan_by(self, fx, fy):
        x0, x1 = self.ax.get_xlim(); y0, y1 = self.ax.get_ylim()
        dx, dy = (x1 - x0) * fx, (y1 - y0) * fy
        self.ax.set_xlim(x0 + dx, x1 + dx)
        self.ax.set_ylim(y0 + dy, y1 + dy)
        self.canvas.draw_idle()

    def _start_drag(self, ev):
        inv = self.ax.transData.inverted()
        self._drag = (ev.x, ev.y, self.ax.get_xlim(), self.ax.get_ylim(), inv)
        self.canvas.setCursor(Qt.ClosedHandCursor)

    def _release(self, ev):
        if self._drag is not None:
            self._drag = None
            self.canvas.unsetCursor() if self._dig is None else self.canvas.setCursor(Qt.CrossCursor)

    def apply_theme(self, t):
        self.theme = t
        self.fig.set_facecolor(t["canvas"])
        self.ax.set_facecolor(t["canvas"])
        for s in self.ax.spines.values():
            s.set_color(t["border"])
        self.ax.tick_params(colors=t["muted"], labelsize=7)
        self.canvas.draw_idle()

    def _move(self, ev):
        if self._drag is not None:
            x, y, xl, yl, inv = self._drag
            (ax0, ay0), (ax1, ay1) = inv.transform([(x, y), (ev.x, ev.y)])
            self.ax.set_xlim(xl[0] - (ax1 - ax0), xl[1] - (ax1 - ax0))
            self.ax.set_ylim(yl[0] - (ay1 - ay0), yl[1] - (ay1 - ay0))
            self.canvas.draw_idle()
            return
        if ev.inaxes and ev.xdata is not None:
            self.cursor_moved.emit(ev.xdata, ev.ydata)

    # ---- drawing points, lines and areas on the map
    HINTS = {"point": "Click a point on the map.  Esc cancels.",
             "line": "Click along the line.  Double-click, right-click or Enter finishes, Backspace undoes, Esc cancels.",
             "polygon": "Click round the area.  Double-click, right-click or Enter finishes, Backspace undoes, Esc cancels."}

    def digitise(self, mode, done):
        """Let the user click a point, line or polygon; ``done`` receives an Nx2 array (polygons are closed)."""
        if self.toolbar.mode == "pan/zoom":
            self.toolbar.pan()
        elif self.toolbar.mode == "zoom rect":
            self.toolbar.zoom()
        self._dig = {"mode": mode, "done": done, "pts": []}
        self.canvas.setCursor(Qt.CrossCursor)
        self.canvas.setFocus()
        self._draw_dig()

    def _press(self, ev):
        d = self._dig
        if self.toolbar.mode or ev.inaxes is None:
            return
        # middle button always pans; left button pans when not drawing; double-click zooms to the whole site
        if ev.button == 2 or (d is None and ev.button == 1 and not ev.dblclick):
            self._start_drag(ev)
            return
        if d is None and ev.dblclick and ev.button == 1:
            if self.zoom_all_callback:
                self.zoom_all_callback()
            return
        if d is None or ev.xdata is None:
            return
        if ev.button == 3 or ev.dblclick:
            self._finish_dig()
            return
        if ev.button != 1:
            return
        x, y = self.ax.transData.inverted().transform((ev.x, ev.y))      # also right over the colour bar
        d["pts"].append((float(x), float(y)))
        self._finish_dig() if d["mode"] == "point" else self._draw_dig()

    def _key(self, ev):
        nav = {"+": (0.8,), "=": (0.8,), "-": (1.25,), "left": (-0.15, 0), "right": (0.15, 0), "up": (0, 0.15), "down": (0, -0.15)}
        if ev.key in nav and (self._dig is None or ev.key not in ("backspace",)):
            a = nav[ev.key]
            self.zoom_by(*a) if len(a) == 1 else self.pan_by(*a)
            return
        if ev.key == "home" and self.zoom_all_callback:
            self.zoom_all_callback()
            return
        if self._dig is None:
            return
        if ev.key == "escape":
            self._end_dig()
        elif ev.key in ("enter", "return"):
            self._finish_dig()
        elif ev.key == "backspace" and self._dig["pts"]:
            self._dig["pts"].pop()
            self._draw_dig()

    def _finish_dig(self):
        d = self._dig
        if len(d["pts"]) < {"point": 1, "line": 2, "polygon": 3}[d["mode"]]:
            return
        pts = np.array(d["pts"] + (d["pts"][:1] if d["mode"] == "polygon" else []))
        self._end_dig()
        d["done"](pts)

    def _end_dig(self):
        self._dig = None
        self.canvas.unsetCursor()
        self._draw_dig()

    def _draw_dig(self):
        for a in self._dig_art:
            try:
                a.remove()
            except (ValueError, NotImplementedError):
                pass                # already gone with a cleared map
        self._dig_art = []
        if self._dig is not None:
            view = self.ax.get_xlim(), self.ax.get_ylim()
            p = self._dig["pts"]
            ring = p + p[:1] if self._dig["mode"] == "polygon" and len(p) > 2 else p
            if p:
                self._dig_art += self.ax.plot(*zip(*ring), "-o", color="#FF6BD6", mec="white", lw=2, ms=6, zorder=30)
            self._dig_art.append(self.ax.text(0.5, 0.98, self.HINTS[self._dig["mode"]], transform=self.ax.transAxes, ha="center", va="top", fontsize=10,
                                              color=self.theme["text"], zorder=31,
                                              bbox=dict(facecolor=self.theme["canvas"], edgecolor="#FF6BD6", boxstyle="round,pad=0.5")))
            self.ax.set_xlim(view[0])
            self.ax.set_ylim(view[1])
        self.canvas.draw_idle()

    def clear(self):
        self.ax.clear()
        self._rasters = []
        self.apply_theme(self.theme)
        self.ax.callbacks.connect("xlim_changed", self._view_changed)
        self.ax.callbacks.connect("ylim_changed", self._view_changed)

    def finish(self, keep_view=False):
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.ticklabel_format(useOffset=False, style="plain")
        self.ax.grid(True, color=self.theme["border"], lw=0.4, ls=":")
        self._draw_dig()
        self._lod_timer.start()
        self.canvas.draw_idle()
