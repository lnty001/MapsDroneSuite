"""Interactive 3D view of point clouds, surfaces (DSM / DTM) and orthophoto-textured models.

OpenGL through pyqtgraph: orbit with the left mouse button, pan with the middle button
(or Ctrl + left), zoom with the wheel. Coordinates are shown relative to a local origin
so that large UTM values (e.g. Arc 1950 / UTM 35S) keep full precision on the GPU.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

MAX_POINTS = 3_000_000
MAX_GRID = 900


def _terrain_colors(z):
    """Elevation colour ramp (blue - green - yellow - brown - white), z normalised to 0..1."""
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    cols = np.array([[0.13, 0.30, 0.65], [0.20, 0.62, 0.35], [0.93, 0.85, 0.35], [0.60, 0.40, 0.22], [0.97, 0.97, 0.97]])
    z = np.clip(np.nan_to_num(z, nan=0.0), 0, 1)
    out = np.empty(z.shape + (4,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(z, stops, cols[:, c])
    out[..., 3] = 1.0
    return out


class View3D(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("View3DBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 4, 8, 4)
        self.color_mode = QComboBox()
        self.color_mode.addItems(["Natural colour (RGB / ortho)", "Elevation", "Classification"])
        self.psize = QSpinBox()
        self.psize.setRange(1, 10)
        self.psize.setValue(2)
        self.zex = QDoubleSpinBox()
        self.zex.setRange(0.1, 20)
        self.zex.setSingleStep(0.5)
        self.zex.setValue(1.0)
        self.show_clouds = QCheckBox("Point clouds")
        self.show_clouds.setChecked(True)
        self.show_surf = QCheckBox("Surfaces")
        self.show_surf.setChecked(True)
        for w in (QLabel("Colour"), self.color_mode, QLabel("Point size"), self.psize, QLabel("Vertical exaggeration"),
                  self.zex, self.show_clouds, self.show_surf):
            h.addWidget(w)
        h.addStretch(1)
        self.btn_reset = QPushButton("Reset view")
        self.btn_top = QPushButton("Top view")
        self.btn_shot = QPushButton("Snapshot…")
        for b in (self.btn_reset, self.btn_top, self.btn_shot):
            h.addWidget(b)
        v.addWidget(bar)
        self.gl = None
        self.message = QLabel("3D view: load or process a point cloud or surface.")
        self.message.setAlignment(Qt.AlignCenter)
        try:
            import pyqtgraph.opengl as gl  # noqa: F401
            from pyqtgraph.opengl import GLViewWidget
            self.gl = GLViewWidget()
            self.gl.setBackgroundColor((22, 27, 34))
            v.addWidget(self.gl, 1)
        except Exception as exc:  # pragma: no cover - needs OpenGL
            self.message.setText(f"3D view unavailable: {exc}\nUpdate the graphics driver (OpenGL 2.0+).")
            v.addWidget(self.message, 1)
        self.items = []
        self.origin = None
        self.layers = []
        self.extent = None
        for sig in (self.color_mode.currentIndexChanged, self.psize.valueChanged, self.zex.valueChanged,
                    self.show_clouds.toggled, self.show_surf.toggled):
            sig.connect(lambda *_: self.rebuild())
        self.btn_reset.clicked.connect(self.reset_view)
        self.btn_top.clicked.connect(self.top_view)
        self.btn_shot.clicked.connect(self.snapshot)

    # ------------------------------------------------------------------ public
    def set_background(self, rgb):
        if self.gl is not None:
            self.gl.setBackgroundColor(rgb)

    def set_layers(self, layers):
        """layers: project Layer objects (kind cloud / surface / ortho / points), visible ones are drawn."""
        self.layers = [l for l in layers if l.visible and l.kind in ("cloud", "surface", "ortho", "points")
                       and not (l.kind == "surface" and l.data.meta.get("cmap"))]      # slope, indices... are not elevations
        if self.origin is None or not self._has_content():
            self.origin = self._find_origin()
        self.rebuild()

    def _has_content(self):
        return any(l.kind in ("cloud", "surface", "points") for l in self.layers)

    def _find_origin(self):
        for l in self.layers:
            if l.kind == "cloud":
                return np.nanmedian(l.data.xyz[:: max(1, len(l.data.xyz) // 100000)], 0)
            if l.kind == "points":
                return np.nanmedian(np.asarray(l.data)[:, :3], 0)
            if l.kind == "surface":
                g = l.data
                x0, x1, y0, y1 = g.extent
                return np.array([(x0 + x1) / 2, (y0 + y1) / 2, float(np.nanmedian(g.z))])
        return None

    # ------------------------------------------------------------------ drawing
    def clear(self):
        if self.gl is None:
            return
        for it in self.items:
            self.gl.removeItem(it)
        self.items = []

    def rebuild(self):
        if self.gl is None:
            return
        import pyqtgraph.opengl as gl
        self.clear()
        if self.origin is None:
            return
        o = self.origin
        ex = float(self.zex.value())
        mode = self.color_mode.currentIndex()
        ortho = next((l.data for l in self.layers if l.kind == "ortho"), None)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        zr = self._z_range()
        for l in self.layers:
            if l.kind in ("cloud", "points") and self.show_clouds.isChecked():
                if l.kind == "cloud":
                    pc = l.data
                    step = max(1, int(np.ceil(len(pc.xyz) / MAX_POINTS)))
                    xyz = pc.xyz[::step]
                    rgb = None if pc.rgb is None else pc.rgb[::step]
                    cls = None if pc.classification is None else np.asarray(pc.classification)[::step]
                else:
                    xyz = np.asarray(l.data, float)[:, :3]
                    rgb = cls = None
                pos = (xyz - o).astype(np.float32)
                pos[:, 2] *= ex
                if mode == 0 and rgb is not None:
                    col = np.column_stack([np.asarray(rgb, np.float32) / 255.0, np.ones(len(rgb), np.float32)])
                elif mode == 2 and cls is not None:
                    pal = {1: (0.75, 0.75, 0.75), 2: (0.62, 0.42, 0.22), 3: (0.4, 0.8, 0.3), 4: (0.2, 0.7, 0.2),
                           5: (0.1, 0.5, 0.1), 6: (0.9, 0.3, 0.2), 7: (1, 0, 1), 9: (0.2, 0.5, 1.0)}
                    col = np.array([pal.get(int(c), (0.8, 0.8, 0.8)) + (1.0,) for c in range(256)], np.float32)[cls.astype(int) % 256]
                else:
                    col = _terrain_colors((xyz[:, 2] - zr[0]) / max(zr[1] - zr[0], 1e-6))
                it = gl.GLScatterPlotItem(pos=pos, color=col, size=float(self.psize.value()), pxMode=True)
                it.setGLOptions("opaque")
                self.gl.addItem(it)
                self.items.append(it)
                lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
            elif l.kind == "surface" and self.show_surf.isChecked():
                mesh, plo, phi = self._surface_mesh(l.data, o, ex, ortho if mode == 0 else None, zr)
                if mesh is not None:
                    self.gl.addItem(mesh)
                    self.items.append(mesh)
                    lo, hi = np.minimum(lo, plo), np.maximum(hi, phi)
        if np.isfinite(lo).all():
            g = gl.GLGridItem()
            size = float(max(hi[0] - lo[0], hi[1] - lo[1]) * 1.1)
            spacing = 10 ** np.floor(np.log10(max(size / 10, 1e-3)))
            g.setSize(size, size)
            g.setSpacing(spacing, spacing)
            g.translate((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
            g.setColor((150, 160, 175, 90))
            self.gl.addItem(g)
            self.items.append(g)
            ax = gl.GLAxisItem()
            ax.setSize(size * 0.08, size * 0.08, size * 0.08)
            ax.translate(lo[0], lo[1], lo[2])
            self.gl.addItem(ax)
            self.items.append(ax)
            first = self.extent is None
            self.extent = (lo, hi)
            if first:
                self.reset_view()

    def _z_range(self):
        zs = []
        for l in self.layers:
            if l.kind == "cloud":
                z = l.data.xyz[:: max(1, len(l.data.xyz) // 200000), 2]
            elif l.kind == "surface":
                z = l.data.z[::4, ::4].ravel()
            elif l.kind == "points":
                z = np.asarray(l.data)[:, 2]
            else:
                continue
            zs.append(z[np.isfinite(z)])
        if not zs or not sum(len(z) for z in zs):
            return 0.0, 1.0
        z = np.concatenate(zs)
        return float(np.percentile(z, 1)), float(np.percentile(z, 99))

    def _surface_mesh(self, g, o, ex, ortho, zr):
        import pyqtgraph.opengl as gl
        step = max(1, int(np.ceil(max(g.z.shape) / MAX_GRID)))
        z = g.z[::step, ::step]
        nr, nc = z.shape
        if nr < 2 or nc < 2:
            return None, None, None
        xs = g.x0 + (np.arange(0, g.z.shape[1], step) + 0.5) * g.cell
        ys = g.y0 - (np.arange(0, g.z.shape[0], step) + 0.5) * g.cell
        X, Y = np.meshgrid(xs, ys)
        valid = np.isfinite(z)
        verts = np.column_stack([(X - o[0]).ravel(), (Y - o[1]).ravel(), ((np.nan_to_num(z, nan=zr[0]) - o[2]) * ex).ravel()]).astype(np.float32)
        idx = np.arange(nr * nc).reshape(nr, nc)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        va, vb, vc, vd = valid[:-1, :-1], valid[:-1, 1:], valid[1:, :-1], valid[1:, 1:]
        t1 = np.column_stack([a[va & vb & vc], b[va & vb & vc], c[va & vb & vc]])
        t2 = np.column_stack([b[vb & vd & vc], d[vb & vd & vc], c[vb & vd & vc]])
        faces = np.vstack([t1, t2]).astype(np.uint32)
        if not len(faces):
            return None, None, None
        colors = None
        if ortho is not None:
            rgb = np.asarray(ortho["rgb"])
            ext = ortho["extent"]                      # left, right, bottom, top
            ci = ((X - ext[0]) / (ext[1] - ext[0]) * rgb.shape[1]).astype(int)
            ri = ((ext[3] - Y) / (ext[3] - ext[2]) * rgb.shape[0]).astype(int)
            inside = (ci >= 0) & (ci < rgb.shape[1]) & (ri >= 0) & (ri < rgb.shape[0])
            if inside.mean() > 0.2:
                col = np.full(X.shape + (4,), 0.6, np.float32)
                col[..., 3] = 1
                col[inside, :3] = rgb[ri[inside], ci[inside], :3] / 255.0
                colors = col.reshape(-1, 4)
        shader = None
        if colors is None:
            colors = _terrain_colors((z - zr[0]) / max(zr[1] - zr[0], 1e-6)).reshape(-1, 4)
            shader = "shaded"
        md = gl.MeshData(vertexes=verts, faces=faces, vertexColors=colors)
        m = gl.GLMeshItem(meshdata=md, smooth=True, shader=shader, glOptions="opaque")
        vv = verts[valid.ravel()]
        return m, vv.min(0), vv.max(0)

    # ------------------------------------------------------------------ camera
    def reset_view(self):
        if self.gl is None or self.extent is None:
            return
        lo, hi = self.extent
        c = (lo + hi) / 2
        from PySide6.QtGui import QVector3D
        size = float(np.linalg.norm(hi - lo))
        self.gl.setCameraPosition(pos=QVector3D(*map(float, c)), distance=size * 1.1, elevation=35, azimuth=-60)

    def top_view(self):
        if self.gl is None or self.extent is None:
            return
        lo, hi = self.extent
        from PySide6.QtGui import QVector3D
        self.gl.setCameraPosition(pos=QVector3D(*map(float, (lo + hi) / 2)), distance=float(max(hi[:2] - lo[:2])) * 1.2,
                                  elevation=90, azimuth=-90)

    def snapshot(self, path=None):
        if self.gl is None:
            return None
        if not path:
            from PySide6.QtWidgets import QFileDialog
            path, _ = QFileDialog.getSaveFileName(self, "Save 3D snapshot", "view3d.png", "PNG (*.png);;JPEG (*.jpg)")
            if not path:
                return None
        img = self.gl.grabFramebuffer()
        img.save(path)
        return path
