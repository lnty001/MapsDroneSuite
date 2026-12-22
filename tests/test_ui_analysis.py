"""Drives every analysis, canopy and mine-index tool in the real main window (dialogs answered with their defaults)."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import QThreadPool
    from PySide6.QtWidgets import QApplication, QMessageBox
    from mapsdrone.ui import analysis_tools, main_window
except ImportError as exc:                       # no Qt libraries on this machine
    pytest.skip(f"Qt is not available: {exc}", allow_module_level=True)

from mapsdrone import demo
from mapsdrone.core.surface import Grid

E0, N0 = demo.E0, demo.N0


def scene(cell=0.5):
    n = int(320 / cell)
    dtm = Grid(np.zeros((n, n)), E0, N0 + 320, cell, "EPSG:20935", "DTM")
    X, Y = dtm.mesh()
    dtm.z = demo.site_surface(X, Y)
    rng = np.random.default_rng(4)
    h = np.zeros(X.shape)
    for _ in range(70):
        e, m, H, R = E0 + rng.uniform(5, 110), N0 + rng.uniform(180, 315), rng.uniform(4, 13), rng.uniform(2, 4)
        h = np.maximum(h, H * np.sqrt(np.clip(1 - (np.hypot(X - e, Y - m) / R) ** 2, 0, None)))
    dsm = dtm.like(dtm.z + h, "DSM")
    rgb = np.empty(X.shape + (3,), np.uint8)
    rgb[:] = (176, 132, 96)
    rgb[np.hypot(X - E0 - 100, Y - N0 - 100) < 25] = (190, 96, 60)
    rgb[h > 0.3] = (70, 128, 52)
    noise = rng.normal(0, 6, X.shape + (1,))
    return dsm, dtm, {"rgb": np.clip(rgb + noise, 1, 255).astype(np.uint8), "extent": dtm.extent, "path": ""}


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    w = main_window.MainWindow()
    w.resize(1500, 920)
    w.errors = []
    w.error = lambda m: w.errors.append(m)
    mp = pytest.MonkeyPatch()
    mp.setattr(QMessageBox, "information", lambda *a: w.errors.append(a[-1]))
    w.answers = {}

    def ask(parent, title, spec, intro=""):
        d = main_window.ParamDialog(title, spec, parent, intro)      # builds the real form
        return {**d.values(), **{k: v for k, v in w.answers.items() if k in d.values()}}
    mp.setattr(main_window.ParamDialog, "ask", ask)

    def wait():
        for _ in range(3):
            QThreadPool.globalInstance().waitForDone(60_000)
            app.processEvents()
        assert not w.errors, w.errors
    w.wait = wait

    def click(*pts):
        """Real mouse events on the canvas at map coordinates (relative to the site origin)."""
        from matplotlib.backend_bases import MouseEvent
        w.map.canvas.draw()
        for e, n in pts:
            x, y = w.map.ax.transData.transform((E0 + e, N0 + n))
            w.map.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", w.map.canvas, x, y, 1))
        if w.map._dig is not None:
            w.map.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", w.map.canvas, x, y, 3))
        w.wait()
    w.click = click
    dsm, dtm, ortho = scene()
    w.add_layer("Orthophoto", "ortho", ortho)
    w.add_layer("DSM", "surface", dsm)
    w.add_layer("DTM", "surface", dtm)
    w.redraw_full()
    w.app = app
    w.show()
    yield w
    mp.undo()
    w.dirty = False
    w.close()


def value(w, title, item):
    rows = next(a["rows"] for a in w.project.analyses if a["title"].startswith(title))
    return next(r["Value"] for r in rows if item in list(r.values())[0])


def test_terrain_tools(win):
    for k in ("slope", "aspect", "curvature", "tpi", "rough"):
        win.terrain_map(k)
        win.wait()
    assert win.layers.currentItem().text(0) == "DTM"      # results do not take over the selection
    win.drainage_map(); win.wait()
    win.ponding_map(); win.wait()
    win.flood_map(); win.wait()
    win.catchment_map(); win.click((180, 240))
    assert value(win, "Catchment", "area (m²)") > 5000
    win.viewshed_map(); win.click((100, 100))


def test_drawn_lines(win):
    win.section_chart(); win.click((60, 100), (140, 100))
    assert win.views.currentWidget() is win.section_view
    win.bench_section(); win.click((180, 240), (255, 240))
    rows = next(a["rows"] for a in win.project.analyses if a["title"].startswith("Bench"))
    assert sum(r["Item"].startswith("Bench") for r in rows) >= 4
    win.haul_road(); win.click((20, 20), (150, 25), (300, 30))
    win.answers = {"z": 1185.0}
    win.freeboard(); win.click((80, 100), (120, 100))
    win.answers = {}
    win.draw_feature("boundary"); win.click((10, 180), (110, 180), (110, 310), (10, 310))


def test_canopy(win):
    win.canopy_model(); win.wait()
    win.canopy_trees(); win.wait()
    n = value(win, "Canopy statistics", "Trees")
    assert 50 <= n <= 70                                    # 70 planted, some overlap
    win.canopy_stats(); win.wait()


def test_mine_indices(win):
    win.pit_sectors(); win.wait()
    win.answers = {"a": "DSM", "d": "DTM"}
    win.design_conformance(); win.wait()
    win.answers = {"ore_t": 1000.0, "waste_m3": 2000.0}
    win.ratio_calculator(); win.wait()
    assert value(win, "Mining ratios", "t waste") == pytest.approx(5)
    win.answers = {}
    for g in ("Vegetation", "Minerals"):
        win.image_index(g); win.wait()
    win.image_index("Water")
    assert "near" in win.errors[-1] or "nir" in win.errors[-1]
    win.errors.clear()


def test_saved_and_reported(win, tmp_path):
    from mapsdrone.core import report as R
    from mapsdrone.core.project import Project
    p = Project.load(win.project.save(tmp_path / "a.mdsproj"))
    assert not p.load_errors and [a["title"] for a in p.analyses] == [a["title"] for a in win.project.analyses]
    chm = next(l.data for l in p.layers if l.name == "Canopy height")
    assert chm.meta["product"] == "CHM" and chm.meta["trees"]
    maps = [l.data for l in p.layers if l.kind == "surface" and l.data.meta.get("analysis")]
    out = R.build_pdf(tmp_path / "r.pdf", R.ReportData(crs="EPSG:20935", analyses=p.analyses, maps=maps[:3]))
    assert out.stat().st_size > 50_000
