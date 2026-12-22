"""MapsDrone Suite main window: ribbon, layers, map view, results, log."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QThreadPool
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QTableWidget, QTableWidgetItem, QTabWidget,
                               QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..core import crs as CRSmod
from ..core import gpu
from ..core.project import Project
from .analysis_tools import AnalysisTools, SectionView
from .icons import PALETTE as C
from .theme import THEMES, stylesheet
from .widgets import MapCanvas, ParamDialog, Ribbon, RibbonGroup, Worker

POINT_FILTER = "Point data (*.las *.laz *.ply *.e57 *.xyz *.txt *.csv *.pts);;All files (*)"
RASTER_FILTER = "GeoTIFF (*.tif *.tiff);;All files (*)"
PROJECT_FILTER = "MapsDrone project (*.mdsproj);;Project folder file (project.json);;All files (*)"
ASSETS = Path(__file__).parent / "assets"


def app_icon() -> QIcon:
    ico = QIcon()
    for f in ("eagle_256.png", "eagle.png"):
        if (ASSETS / f).exists():
            ico.addFile(str(ASSETS / f))
    return ico


class MainWindow(AnalysisTools, QMainWindow):
    def __init__(self, theme="Midnight Mine"):
        super().__init__()
        self.theme_name = theme
        self.project = Project()
        self.pool = QThreadPool.globalInstance()
        self.results = []
        self.dirty = False
        self.settings = QSettings("MapsDrone", "MapsDroneSuite")
        self.setWindowIcon(app_icon())
        self._update_title()
        self.resize(1500, 920)
        self.theme_name = str(self.settings.value("theme", theme)) if str(self.settings.value("theme", theme)) in THEMES else theme
        if self.settings.value("use_gpu", "true") == "false":
            gpu._FORCE_CPU = True
        self._build_ui()
        self.apply_theme(self.theme_name)
        self.gpu_info = gpu.detect()
        self._update_gpu_badge()
        self.log(f"{APP_NAME} {__version__} ready. Compute device: {self.gpu_info.summary()}")
        for n in self.gpu_info.notes:
            self.log("  " + n)

    # ================================================================ layout
    def _build_ui(self):
        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        title = QWidget()
        title.setObjectName("TitleBar")
        th = QHBoxLayout(title)
        th.setContentsMargins(14, 6, 14, 2)
        logo = QLabel()
        logo.setPixmap(QPixmap(str(ASSETS / "eagle_256.png")).scaled(34, 34, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        logo.setStyleSheet("background: transparent;")
        th.addWidget(logo)
        t1 = QLabel("MapsDrone Suite")
        t1.setObjectName("AppTitle")
        t2 = QLabel("Mine survey processing · Drone photogrammetry · LiDAR · Scanners")
        t2.setObjectName("AppSubtitle")
        th.addWidget(t1)
        th.addSpacing(16)
        th.addWidget(t2)
        th.addStretch(1)
        th.addWidget(QLabel("CRS"))
        self.crs_box = QComboBox()
        self.crs_box.setMinimumWidth(330)
        for p in CRSmod.PRESETS:
            self.crs_box.addItem(f"{p.code}  {p.label}", p.code)
        self.crs_box.addItem("Search worldwide EPSG…", "__search__")
        self.crs_box.currentIndexChanged.connect(self._crs_changed)
        th.addWidget(self.crs_box)
        v.addWidget(title)
        self.ribbon = Ribbon()
        v.addWidget(self.ribbon)
        self._build_ribbon()
        self.map = MapCanvas(THEMES[self.theme_name])
        self.map.cursor_moved.connect(self._cursor)
        from .view3d import View3D
        self.view3d = View3D()
        self.views = QTabWidget()
        self.views.setObjectName("Views")
        self.views.addTab(self.map, "2D Map")
        self.views.addTab(self.view3d, "3D View")
        from .panels import PhotoGallery, ProgressPanel
        self.gallery = PhotoGallery()
        self.views.addTab(self.gallery, "Photos")
        self.section_view = SectionView(THEMES[self.theme_name])
        self.views.addTab(self.section_view, "Sections")
        self.views.currentChanged.connect(lambda i: self.refresh_3d() if i == 1 else None)
        v.addWidget(self.views, 1)
        self.progress_card = ProgressPanel()
        v.addWidget(self.progress_card)
        self.setCentralWidget(central)

        # docks
        self.layers = QTreeWidget()
        self.layers.setHeaderLabels(["Layer", "Type"])
        self.layers.setColumnWidth(0, 170)
        self.layers.setMinimumWidth(230)
        self.layers.setContextMenuPolicy(Qt.CustomContextMenu)
        self.layers.customContextMenuRequested.connect(self._layer_menu)
        self.layers.itemDoubleClicked.connect(lambda it, c: self.zoom_to_layer(it.data(0, Qt.UserRole)))
        self.layers.itemChanged.connect(lambda *_: self.redraw())
        self.layers.itemSelectionChanged.connect(self._layer_selected)
        self._dock("Layers", self.layers, Qt.LeftDockWidgetArea)
        self.props = QTableWidget(0, 2)
        self.props.setHorizontalHeaderLabels(["Property", "Value"])
        self.props.horizontalHeader().setStretchLastSection(True)
        self.props.verticalHeader().hide()
        self._dock("Properties", self.props, Qt.LeftDockWidgetArea)
        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self._dock("Results", self.table, Qt.BottomDockWidgetArea)
        from .panels import ActivityLog
        self.console = ActivityLog(THEMES[self.theme_name])
        self._dock("Activity", self.console, Qt.BottomDockWidgetArea)

        sb = self.statusBar()
        self.coord_lbl = QLabel("E —  N —  Z —")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, 1)
        self.gpu_badge = QLabel()
        sb.addWidget(self.coord_lbl, 1)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.gpu_badge)
        self._build_file_menu()
        self.map.zoom_all_callback = self.zoom_all
        for keys, fn in (("F11", self.toggle_full_screen), ("F10", self.toggle_map_only)):
            a = QAction(self)
            a.setShortcut(QKeySequence(keys))
            a.setShortcutContext(Qt.ApplicationShortcut)
            a.triggered.connect(fn)
            self.addAction(a)
        self._arrange_docks()

    # ================================================================ File menu (backstage)
    def _build_file_menu(self):
        btn = QToolButton()
        btn.setObjectName("FileButton")
        btn.setText("  File  ")
        btn.setPopupMode(QToolButton.InstantPopup)
        m = QMenu(btn)
        m.setObjectName("FileMenu")
        self.file_menu = m

        def act(menu, text, slot, key=None, tip=""):
            a = QAction(text, self)
            if key is not None:
                a.setShortcut(key)
                a.setShortcutContext(Qt.ApplicationShortcut)
            a.setStatusTip(tip)
            a.triggered.connect(lambda *_: slot())
            menu.addAction(a)
            self.addAction(a)
            return a

        act(m, "New project", self.new_project, QKeySequence.New, "Start a new survey project")
        act(m, "Open project…", self.open_project, QKeySequence.Open, "Open a .mdsproj project")
        self.recent_menu = m.addMenu("Open recent")
        self._fill_recent()
        m.addSeparator()
        act(m, "Save", self.save_project, QKeySequence.Save, "Save the project")
        act(m, "Save as…", self.save_project_as, QKeySequence("Ctrl+Shift+S"), "Save the project under a new name")
        act(m, "Close project", self.close_project, QKeySequence("Ctrl+W"))
        m.addSeparator()
        imp = m.addMenu("Import")
        act(imp, "Drone images folder…", self.scan_images, QKeySequence("Ctrl+I"))
        act(imp, "Point cloud / scan (LAS, LAZ, PLY, E57, XYZ)…", self.import_points)
        act(imp, "Raster: DEM / DSM / orthophoto (GeoTIFF)…", self.import_raster)
        act(imp, "GCPs / check points…", self.import_gcps)
        act(imp, "Breaklines (DXF / CSV)…", self.import_breaklines)
        act(imp, "Processed MapsDrone output folder…", self.load_results)
        exp = m.addMenu("Export")
        act(exp, "Point cloud (LAS / LAZ)…", self.export_las)
        act(exp, "Surface (GeoTIFF)…", self.export_geotiff)
        act(exp, "Contours (DXF)…", self.export_contours_dxf)
        act(exp, "Contours (GeoJSON)…", self.export_contours_geojson)
        act(exp, "Plan sheet (PDF / PNG)…", self.render_plan)
        act(exp, "Plan (DXF for CAD)…", self.export_plan_dxf)
        act(exp, "Results table (CSV / Excel)…", self.export_results)
        act(exp, "3D view snapshot (PNG)…", lambda: self.view3d.snapshot())
        act(m, "Survey report (PDF)…", self.build_report, QKeySequence.Print)
        m.addSeparator()
        act(m, "Project properties…", self.project_properties)
        act(m, "Options…", self.options)
        m.addSeparator()
        act(m, "About MapsDrone Suite", self.about)
        act(m, "Exit", self.close, QKeySequence("Ctrl+Q"))
        btn.setMenu(m)
        self.ribbon.setCornerWidget(btn, Qt.TopLeftCorner)

    def _fill_recent(self):
        self.recent_menu.clear()
        files = [f for f in (self.settings.value("recent", []) or []) if f]
        if isinstance(files, str):
            files = [files]
        for f in files[:10]:
            a = self.recent_menu.addAction(f)
            a.triggered.connect(lambda *_, f=f: self.open_project(f))
        if not files:
            self.recent_menu.addAction("(none)").setEnabled(False)

    def _add_recent(self, path):
        files = [f for f in (self.settings.value("recent", []) or []) if f]
        if isinstance(files, str):
            files = [files]
        files = [str(path)] + [f for f in files if f != str(path)]
        self.settings.setValue("recent", files[:10])
        self._fill_recent()

    def _update_title(self):
        name = Path(self.project.path).stem if self.project.path else self.project.name
        self.setWindowTitle(f"{'● ' if self.dirty else ''}{name} - {APP_NAME} {__version__}")

    def mark_dirty(self, flag=True):
        self.dirty = flag
        self._update_title()

    def _confirm_discard(self) -> bool:
        """Ask to save unsaved changes. Returns False if the user cancels."""
        if not self.dirty or not self.project.layers:
            return True
        r = QMessageBox.question(self, APP_NAME, "Save changes to the current project?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save_project(blocking=True)
        return True

    def closeEvent(self, ev):
        if self._confirm_discard():
            ev.accept()
        else:
            ev.ignore()

    def refresh_3d(self):
        self._sync_visibility()
        self.view3d.set_background(tuple(int(THEMES[self.theme_name]["canvas"][i:i + 2], 16) for i in (1, 3, 5)))
        self.view3d.set_layers(self.project.layers)

    def show_3d(self):
        self.views.setCurrentIndex(1)
        self.refresh_3d()

    def _sync_visibility(self):
        visible = {}
        for i in range(self.layers.topLevelItemCount()):
            it = self.layers.topLevelItem(i)
            visible[it.data(0, Qt.UserRole)] = it.checkState(0) == Qt.Checked
        for l in self.project.layers:
            l.visible = visible.get(l.name, True)

    def project_properties(self):
        p = self.project
        v = ParamDialog.ask(self, "Project properties", [
            ("name", "Project name", p.name, "str"), ("mine", "Mine", p.mine, "str"), ("site", "Site / area", p.site, "str"),
            ("client", "Client", p.client, "str"), ("surveyor", "Surveyor", p.surveyor, "str"), ("notes", "Notes", p.notes, "str")])
        if v:
            for k, val in v.items():
                setattr(p, k, val)
            self.mark_dirty()

    def options(self):
        v = ParamDialog.ask(self, "Options", [
            ("theme", "Theme", self.theme_name, list(THEMES)),
            ("gpu", "Use the GPU when available", self.settings.value("use_gpu", "true") != "false", "bool"),
            ("autosave", "Remind me to save after processing", self.settings.value("remind_save", "true") != "false", "bool")])
        if not v:
            return
        self.apply_theme(v["theme"])
        self.settings.setValue("theme", v["theme"])
        self.settings.setValue("use_gpu", "true" if v["gpu"] else "false")
        self.settings.setValue("remind_save", "true" if v["autosave"] else "false")
        import os
        os.environ["MAPSDRONE_FORCE_CPU"] = "0" if v["gpu"] else "1"
        gpu._FORCE_CPU = not v["gpu"]
        self.gpu_info = gpu.detect(force_refresh=True)
        self._update_gpu_badge()
        self.log(f"Compute device: {self.gpu_info.summary()}")

    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        d.setObjectName(title)
        self.addDockWidget(area, d)
        self.__dict__.setdefault("_docks", []).append(d)
        return d

    def _arrange_docks(self):
        """Give the map most of the screen: slim side panels, Results and Activity share one short tabbed panel."""
        docks = {d.objectName(): d for d in getattr(self, "_docks", [])}
        if "Results" in docks and "Activity" in docks:
            self.tabifyDockWidget(docks["Results"], docks["Activity"])
            docks["Activity"].raise_()
            self.resizeDocks([docks["Activity"]], [170], Qt.Vertical)
        side = [docks[k] for k in ("Layers", "Properties") if k in docks]
        if side:
            self.resizeDocks(side, [250] * len(side), Qt.Horizontal)

    def toggle_full_screen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def toggle_map_only(self):
        """Hide or show every panel and the ribbon so the map / 3D view fills the window (F10)."""
        docks = getattr(self, "_docks", [])
        hide = any(d.isVisible() for d in docks)
        if hide:
            self._hidden_docks = [d for d in docks if d.isVisible()]
            for d in self._hidden_docks:
                d.hide()
            if self.ribbon.maximumHeight() >= 100:
                self._toggle_ribbon()
            self.progress_card.hide()
        else:
            for d in getattr(self, "_hidden_docks", docks):
                d.show()
            if self.ribbon.maximumHeight() < 100:
                self._toggle_ribbon()
        self.map.canvas.setFocus()

    def _build_ribbon(self):
        R = self.ribbon
        # HOME
        p = R.page("Home")
        g = R.group(p, "Project")
        g.add("New", "+", C["data"], self.new_project, "Start a new survey project")
        g.add("Open", "↥", C["data"], self.open_project, "Open a .mdsproj project folder")
        g.add("Save", "↧", C["data"], self.save_project, "Save the project (Ctrl+S)")
        g.add("Save\nas", "⇩", C["data"], self.save_project_as, "Save the project under a new name (Ctrl+Shift+S)")
        g = R.group(p, "Import")
        g.add("Points /\nScan", "#cloud", C["lidar"], self.import_points, "LAS/LAZ, PLY, E57, XYZ, CSV from drones, TLS or mobile scanners")
        g.add("Raster\nDEM/Ortho", "▦", C["surface"], self.import_raster, "GeoTIFF DEM, DSM or orthophoto")
        g.add("GCPs", "#target", C["georef"], self.import_gcps, "Auto-detects Name, Easting/Northing/Elevation, X/Y/Z, Lat/Lon columns")
        g.add("Breaklines", "╱", C["surface"], self.import_breaklines, "3D polylines (DXF/CSV): toes, crests, roads, water edges")
        g = R.group(p, "Coordinate system")
        g.add("Set CRS", "⊕", C["georef"], self.choose_crs, "Any EPSG/ESRI system worldwide; Arc 1950 UTM 35S/36S preset")
        g.add("Transform\nlayer", "⇄", C["georef"], self.transform_layer, "Reproject points between CRSs (e.g. WGS 84 → Arc 1950)")
        g = R.group(p, "Compute")
        g.add("GPU\ninfo", "⚡", C["report"], self.show_gpu, "Show the detected GPU and acceleration backend")

        # PHOTOGRAMMETRY
        p = R.page("Photogrammetry")
        g = R.group(p, "Images")
        g.add("Scan\nimages", "#drone", C["photo"], self.scan_images, "Read EXIF/XMP: GNSS, RTK status, gimbal, GSD")
        g.add("Auto-tag\nGCPs", "#target", C["photo"], self.autotag_gcps, "Find GCP targets in photos automatically")
        g = R.group(p, "Process (MapsDrone engine)")
        g.add("Process\nimages", "▶", C["photo"], lambda: self.process_images(),
              "Raw drone images to dense point cloud, DSM, DTM and true orthophoto. Built-in SfM, bundle adjustment, "
              "lens self-calibration and dense matching; uses the GPU when one is found")
        g.add("Optimize\nwith GCPs", "#target", C["georef"], self.optimize_with_gcps,
              "After importing GCPs: re-adjust the camera positions, orientations and lens calibration to the GCPs "
              "(re-uses the saved alignment, no new matching), then rebuild the DSM, orthophoto and report. "
              "Use this for drones without RTK.")
        g.add("Load\nresults", "↥", C["photo"], self.load_results, "Load a processed MapsDrone output folder")
        g = R.group(p, "Quick")
        g.add("Quick\nmosaic", "▦", C["photo"], self.quick_mosaic, "Fast field mosaic from EXIF (not survey grade)")

        # LIDAR
        p = R.page("LiDAR && Scans")
        g = R.group(p, "Clean")
        g.add("Denoise", "✶", C["lidar"], self.lidar_denoise, "Statistical outlier removal (class 7 noise)")
        g.add("Thin", "⋯", C["lidar"], self.lidar_thin, "Voxel thinning")
        g.add("Ground\n(SMRF)", "⏚", C["lidar"], self.lidar_ground, "Classify bare-earth ground (ASPRS class 2)")
        g = R.group(p, "Models")
        g.add("DSM", "▲", C["surface"], lambda: self.lidar_dem("dsm"), "Digital surface model (highest return)")
        g.add("DTM", "△", C["surface"], lambda: self.lidar_dem("dtm"), "Digital terrain model from ground points")
        g = R.group(p, "Scanner")
        g.add("Register\n(ICP)", "⇆", C["lidar"], self.lidar_icp, "Align a scan to a reference cloud (point-to-plane ICP)")
        g.add("Tunnel\nprofile", "◠", C["lidar"], self.tunnel_profile, "Underground profiles, overbreak / underbreak")
        g.add("Export\nLAS", "↧", C["lidar"], self.export_las, "Write LAS/LAZ 1.4 with classification and CRS")

        # SURFACES
        p = R.page("Surfaces")
        g = R.group(p, "Interpolate")
        g.add("TIN", "#tin", C["surface"], lambda: self.make_surface("tin"), "Delaunay TIN, linear (honours breaklines)")
        g.add("TIN\ncubic", "#tin", C["surface"], lambda: self.make_surface("tin_cubic"), "Clough-Tocher C1 smooth TIN")
        g.add("IDW", "⁘", C["surface"], lambda: self.make_surface("idw"), "Inverse distance weighting (GPU)")
        g.add("Kriging", "≈", C["surface"], lambda: self.make_surface("kriging"), "Ordinary kriging, auto variogram (GPU)")
        g = R.group(p, "Condition")
        g.add("Despike", "✂", C["surface"], self.despike, "Remove spikes and pits")
        g.add("Smooth", "∿", C["surface"], self.smooth_surface, "NaN-aware Gaussian smoothing")
        g.add("Fill\ngaps", "◍", C["surface"], self.fill_gaps, "Fill small no-data holes")
        g = R.group(p, "Analyse / export")
        g.add("Slope", "⦟", C["surface"], self.slope_map, "Slope map in degrees")
        g.add("GeoTIFF", "↧", C["surface"], self.export_geotiff, "Export DEM as Cloud-optimised GeoTIFF / ASCII grid")

        # CONTOURS
        p = R.page("Contours")
        g = R.group(p, "Generate")
        g.add("Contours", "#contours", C["contour"], self.make_contours, "From any surface: TIN, IDW, kriging, with breaklines")
        g.add("Clean &\nsmooth", "∿", C["contour"], self.make_contours, "Despike, simplify, smooth with no crossings")
        g = R.group(p, "QC / export")
        g.add("Check\ncrossings", "✓", C["contour"], self.check_crossings, "Verify no contours cross")
        g.add("DXF", "↧", C["contour"], self.export_contours_dxf, "AutoCAD DXF, index/intermediate layers, labels")
        g.add("GeoJSON", "↧", C["contour"], self.export_contours_geojson, "GIS export")

        # VOLUMES
        p = R.page("Volumes")
        g = R.group(p, "Stockpiles & dumps")
        g.add("Stockpile", "#pile", C["volume"], self.stockpile_volume, "Toe polygon + base surface; TIN prism + grid cross-check")
        g.add("Auto-detect\npiles", "#pile", C["volume"], self.detect_piles, "Find all stockpiles/dumps and measure them")
        g = R.group(p, "Surfaces")
        g.add("Cut / fill\n2 surveys", "⇅", C["volume"], self.surface_change, "Pit advance, dump growth, tailings deposition")
        g.add("To level", "▭", C["volume"], self.volume_to_level, "Volume above/below a fixed elevation")
        g.add("Storage\ncurve", "≋", C["volume"], self.storage_curve, "Elevation-area-capacity: dams, TSF, reservoirs")
        g = R.group(p, "Output")
        g.add("Export\nCSV", "↧", C["volume"], self.export_results, "Save results table")

        self._build_analysis_ribbon(R)

        # GEOREFERENCE
        p = R.page("Georeference")
        g = R.group(p, "Control")
        g.add("GCP\nadjust", "#target", C["georef"], self.gcp_adjust, "Least squares, blunder rejection, ASPRS 2023 stats")
        g.add("Optimise\ncloud", "⊛", C["georef"], self.optimise_cloud, "7-parameter Helmert of point cloud to GCPs")
        g = R.group(p, "Raster")
        g.add("Georef\nimage", "▦", C["georef"], self.georef_image, "Warp an image with pixel↔ground GCPs (poly/TPS)")
        g.add("Auto\ngeoref", "✦", C["georef"], self.auto_georef, "Automatic tie points against a reference ortho")

        # VECTORISE & PLANS
        p = R.page("Vectorise && Plans")
        g = R.group(p, "Vectorise")
        g.add("Crest /\nToe", "⌒", C["vector"], self.crest_toe, "Bench crests and toes from slope breaks")
        g.add("Spot\nheights", "•", C["vector"], self.spot_heights, "Grid and high/low spot heights")
        g.add("Ortho\nclasses", "◩", C["vector"], self.ortho_classes, "Water, vegetation, roads from orthophoto")
        g = R.group(p, "Plans")
        g.add("Surface\nplan", "#doc", C["vector"], self.render_plan, "Plan sheet A4-A0 with title block, grid, legend")
        g.add("CAD\nDXF", "↧", C["vector"], self.export_plan_dxf, "All layers to DXF")

        # REPORTS
        p = R.page("Reports")
        g = R.group(p, "Report")
        g.add("Survey\nreport", "#doc", C["report"], self.build_report, "Full PDF report: CRS, accuracy, surfaces, contours, volumes")

        # VIEW
        p = R.page("View")
        g = R.group(p, "Display")
        g.add("Zoom\nall", "⤢", C["view"], self.zoom_all, "Whole site (Home key or double-click the map)")
        g.add("Zoom\nin", "+", C["view"], lambda: self.map.zoom_by(0.7), "Or turn the mouse wheel (+ key)")
        g.add("Zoom\nout", "−", C["view"], lambda: self.map.zoom_by(1 / 0.7), "Or turn the mouse wheel (- key)")
        g.add("Measure\ndistance", "↔", C["view"], lambda: self.measure("line"), "Click points along a line; double-click to finish. Horizontal and surface distance, height change, bearing")
        g.add("Measure\narea", "▱", C["view"], lambda: self.measure("polygon"), "Click round an area; double-click to finish. Area (m², ha) and perimeter")
        g.add("Map\nonly", "⛶", C["view"], self.toggle_map_only, "Hide panels and ribbon so the map fills the window (F10)")
        g.add("Full\nscreen", "⤧", C["view"], self.toggle_full_screen, "Full screen on/off (F11)")
        g.add("Redraw", "↻", C["view"], self.redraw)
        g = R.group(p, "3D")
        g.add("3D\nview", "◈", C["view"], self.show_3d, "Orbit, pan and zoom point clouds, DSM/DTM and orthophoto-draped models")
        g.add("2D\nmap", "▦", C["view"], lambda: self.views.setCurrentIndex(0), "Back to the plan view")
        g.add("3D\nsnapshot", "⎙", C["view"], lambda: self.view3d.snapshot(), "Save the 3D view as an image")
        g = R.group(p, "Theme")
        g.add("Dark", "◐", C["view"], lambda: self.apply_theme("Midnight Mine"), "High contrast dark theme")
        g.add("Light", "◑", C["view"], lambda: self.apply_theme("Daylight Survey"), "High contrast light theme")
        g = R.group(p, "Help")
        g.add("About", "?", C["view"], self.about)
        g = R.group(p, "Photos")
        g.add("Photo\ngallery", "▤", C["view"], lambda: self.views.setCurrentWidget(self.gallery), "Thumbnails of the imported drone photos")
        # every ribbon tab ends with a Close / Exit group on its right-hand side
        for i in range(R.count()):
            g = RibbonGroup("Close")
            g.add("Close\nproject", "⊠", "#C0504D", self.close_project, "Close the current project (asks to save changes)")
            g.add("Exit", "✕", "#C0504D", self.close, "Exit MapsDrone Suite (Ctrl+Q)")
            R.widget(i).layout().addWidget(g)
        corner = QWidget()
        ch = QHBoxLayout(corner)
        ch.setContentsMargins(0, 0, 6, 0)
        ch.setSpacing(2)
        for txt, tip, fn in (("▴", "Collapse or expand the ribbon", self._toggle_ribbon),
                             ("✕", "Exit MapsDrone Suite", self.close)):
            b = QToolButton()
            b.setText(txt)
            b.setToolTip(tip)
            b.setObjectName("RibbonCorner")
            b.clicked.connect(fn)
            ch.addWidget(b)
        self._collapse_btn = ch.itemAt(0).widget()
        R.setCornerWidget(corner, Qt.TopRightCorner)

    def _toggle_ribbon(self):
        R = self.ribbon
        collapsed = R.maximumHeight() < 100
        R.setFixedHeight(150 if collapsed else R.tabBar().sizeHint().height() + 4)
        self._collapse_btn.setText("▴" if collapsed else "▾")

    # ================================================================ helpers
    def apply_theme(self, name):
        self.theme_name = name
        self.setStyleSheet(stylesheet(name))
        if hasattr(self, "map"):
            self.map.apply_theme(THEMES[name])
            self.redraw()
        if hasattr(self, "console"):
            self.console.set_theme(THEMES[name])
        if hasattr(self, "section_view"):
            self.section_view.set_theme(THEMES[name])
        if hasattr(self, "view3d"):
            self.view3d.set_background(tuple(int(THEMES[name]["canvas"][i:i + 2], 16) for i in (1, 3, 5)))

    def _update_gpu_badge(self):
        i = self.gpu_info
        self.gpu_badge.setObjectName("GpuBadge" if i.available else "CpuBadge")
        self.gpu_badge.setText(("⚡ GPU: " if i.available else "") + i.summary())
        self.gpu_badge.setStyleSheet("")
        self.setStyleSheet(stylesheet(self.theme_name))

    @property
    def crs(self):
        return self.project.crs

    def _crs_changed(self, idx):
        code = self.crs_box.itemData(idx)
        if code == "__search__":
            self.choose_crs()
            return
        self.project.crs = code
        self.log(f"Project CRS: {CRSmod.describe(code)['name']} (datum {CRSmod.describe(code)['datum']}, "
                 f"ellipsoid {CRSmod.describe(code)['ellipsoid']})")

    def log(self, msg):
        self.console.add(str(msg))

    def error(self, msg):
        self.log("ERROR: " + msg.split("\n\n")[0])
        if "\n\n" in msg:
            self.console.lines.append(msg)
        QMessageBox.critical(self, APP_NAME, msg.split("\n\n")[0])
        self.progress.setRange(0, 1)

    def run(self, label, fn, on_done, *a, **kw):
        self.log(f"▶ {label}…")
        self.progress.setRange(0, 0)
        w = Worker(fn, *a, **kw)
        def done(res):
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.log(f"✓ {label} done")
            on_done(res)
        w.signals.done.connect(done)
        w.signals.failed.connect(self.error)
        self.pool.start(w)

    def add_layer(self, name, kind, data, source=""):
        lyr = self.project.add(name, kind, data, source)
        it = QTreeWidgetItem([lyr.name, kind])
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(0, Qt.Checked)
        it.setData(0, Qt.UserRole, lyr.name)
        self.layers.blockSignals(True)
        self.layers.insertTopLevelItem(0, it)
        self.layers.blockSignals(False)
        self.layers.setCurrentItem(it)
        self.redraw()
        self.mark_dirty()
        if self.views.currentIndex() == 1:
            self.refresh_3d()
        return lyr

    def layer_by_name(self, name):
        return next((l for l in self.project.layers if l.name == name), None)

    def pick(self, kind, title="Select layer"):
        """Selected layer of a kind, or ask the user."""
        cur = self.layers.currentItem()
        if cur:
            l = self.layer_by_name(cur.data(0, Qt.UserRole))
            if l and (l.kind == kind or (isinstance(kind, tuple) and l.kind in kind)):
                return l
        kinds = kind if isinstance(kind, tuple) else (kind,)
        cands = [l for l in self.project.layers if l.kind in kinds]
        if not cands:
            QMessageBox.information(self, APP_NAME, f"No {' / '.join(kinds)} layer loaded yet.")
            return None
        if len(cands) == 1:
            return cands[0]
        v = ParamDialog.ask(self, title, [("layer", "Layer", cands[-1].name, [c.name for c in cands])])
        return self.layer_by_name(v["layer"]) if v else None

    def points_of(self, layer):
        d = layer.data
        return d.xyz if hasattr(d, "xyz") and not hasattr(d, "points") else np.asarray(d)

    def show_table(self, rows, title=""):
        if not rows:
            return
        self.results = rows
        cols = list(rows[0].keys())
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(cols)
        for r, row in enumerate(rows):
            for c, k in enumerate(cols):
                v = row[k]
                txt = f"{v:,.3f}" if isinstance(v, float) else ("" if v is None else str(v))
                it = QTableWidgetItem(txt)
                if isinstance(v, (int, float)):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        if title:
            self.log(title)

    def _layer_selected(self):
        cur = self.layers.currentItem()
        if not cur:
            return
        l = self.layer_by_name(cur.data(0, Qt.UserRole))
        if not l:
            return
        info = {"Name": l.name, "Type": l.kind, "Source": l.source}
        d = l.data
        if hasattr(d, "stats"):
            cache = self.__dict__.setdefault("_stats_cache", {})
            key = (id(d), getattr(getattr(d, "z", None), "shape", None))
            if key not in cache:
                if len(cache) > 32:
                    cache.clear()
                cache[key] = d.stats()
            info.update({k: v for k, v in cache[key].items() if not isinstance(v, dict)})
        if hasattr(d, "meta"):
            info.update({k: v for k, v in d.meta.items() if isinstance(v, (str, int, float))})
        if hasattr(d, "report"):
            info.update(d.report)
        self.props.setRowCount(len(info))
        for r, (k, v) in enumerate(info.items()):
            self.props.setItem(r, 0, QTableWidgetItem(str(k)))
            self.props.setItem(r, 1, QTableWidgetItem(f"{v:,.3f}" if isinstance(v, float) else str(v)))

    def _cursor(self, x, y):
        from ..core.terrain import sample_grid
        z = value = ""
        for l in reversed(self.project.layers):
            if l.kind == "surface" and l.visible:
                derived = bool(l.data.meta.get("cmap"))     # slope, canopy height, indices... are not elevations
                if (value if derived else z):
                    continue
                v = sample_grid(l.data, [x], [y])[0]
                if np.isfinite(v) and derived:
                    value = f"   {l.data.meta.get('analysis', l.name)}: {v:.3f} {l.data.meta.get('unit', '')}"
                elif np.isfinite(v):
                    z = f"{v:.3f}"
        self.coord_lbl.setText(f"E {x:,.3f}   N {y:,.3f}   Z {z or '—'}{value}   [{self.crs}]")

    # ================================================================ drawing
    def redraw(self):
        if not hasattr(self, "map"):
            return
        from ..core.surface import hillshade
        ax = self.map.ax
        xl, yl = ax.get_xlim(), ax.get_ylim()
        had = bool(ax.images or ax.lines or ax.collections)
        self.map.clear()
        visible = {}
        for i in range(self.layers.topLevelItemCount()):
            it = self.layers.topLevelItem(i)
            visible[it.data(0, Qt.UserRole)] = it.checkState(0) == Qt.Checked
        t = THEMES[self.theme_name]
        top_derived = None
        for l in self.project.layers:
            l.visible = visible.get(l.name, True)
            if not l.visible:
                continue
            d = l.data
            st = getattr(l, "style", None) or {}
            if l.kind == "ortho":
                self.map.add_raster(d["rgb"], d["extent"], "rgb", zorder=0, alpha=st.get("opacity", 1.0))
            elif l.kind == "surface":
                derived = d.meta.get("cmap") is not None
                hide = d.meta.get("hide_below")            # e.g. bare ground on a canopy model shows the map beneath
                cmap = st.get("cmap") or d.meta.get("cmap") or "terrain"
                if st.get("invert"):
                    cmap = cmap[:-2] if cmap.endswith("_r") else cmap + "_r"
                vmin, vmax = d.meta.get("vmin"), d.meta.get("vmax")
                if st.get("stretch"):
                    vmin, vmax = st["stretch"]
                im = self.map.add_raster(d.z, d.extent, "scalar", d.cell, zorder=2.5 if derived else 1, alpha=st.get("opacity", 0.9),
                                         cmap=cmap, vmin=vmin, vmax=vmax, hide_below=hide)
                if derived:
                    top_derived, self._analysis_image = l, im
                elif st.get("hillshade", True):
                    self.map.add_raster(d.z, d.extent, "hillshade", d.cell, zorder=2, alpha=0.3 * st.get("opacity", 0.9) / 0.9)
            elif l.kind in ("cloud", "points"):
                xyz = self.points_of(l)
                step = max(1, len(xyz) // 150_000)
                s = xyz[::step]
                if getattr(d, "classification", None) is not None and (d.classification == 2).any():
                    cls = d.classification[::step]
                    ax.scatter(s[:, 0], s[:, 1], c=np.where(cls == 2, 0.2, np.where(cls == 7, 1.0, 0.6)), cmap="viridis", s=0.3, zorder=0.5, linewidths=0)
                elif l.kind == "points" and len(s) <= 5000:
                    # camera stations and other small point sets: big bright markers with a white rim
                    ax.scatter(s[:, 0], s[:, 1], s=26, c=t["accent"], edgecolors="white", linewidths=0.8, zorder=6)
                else:
                    ax.scatter(s[:, 0], s[:, 1], c=s[:, 2], cmap="terrain", s=0.3, zorder=0.5, linewidths=0)
            elif l.kind == "contours":
                for ln in d.lines:
                    ax.plot(ln.xy[:, 0], ln.xy[:, 1], color=t["accent"] if ln.major else "#E9C46A", lw=1.1 if ln.major else 0.5, zorder=4)
            elif l.kind == "vector":
                for layer, lines in d.items():
                    col = {"crest": "#FF4D4D", "toe": "#4DA3FF", "stockpile": "#FF8FA3", "breakline": "#80ED99", "stream": "#3FA7FF",
                           "crown": "#FFD166", "section": "#FF6BD6", "steep": "#FF2D2D", "catchment": "#00B4D8",
                           "boundary": "#FFFFFF" if "Midnight" in self.theme_name else "#111111"}.get(layer, t["accent2"])
                    for xy in lines:
                        xy = np.asarray(xy)
                        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=0.8 if layer in ("crown", "stream") else 1.4, zorder=5, ls="--" if layer == "toe" else "-")
            elif l.kind == "gcps":
                for p in d.points:
                    ax.plot(p.easting, p.northing, "^", color="#2EC4B6" if p.is_check else "#FF4D4D", mec="white", ms=8, zorder=6)
                    ax.annotate(p.name, (p.easting, p.northing), xytext=(5, 5), textcoords="offset points", color=t["text"], fontsize=7, zorder=6)
        self.map.finish()
        if top_derived is not None:
            self._colour_bar(top_derived)
        if had and xl != (0.0, 1.0):
            ax.set_xlim(xl)
            ax.set_ylim(yl)
        self.map.canvas.draw_idle()

    # ---- layer menu (right-click a layer): zoom to, opacity, colours, stretch, hillshade
    RAMPS = ["terrain", "gist_earth", "viridis", "cividis", "magma", "turbo", "Spectral_r", "RdYlGn_r", "coolwarm", "gray"]

    def _layer_extent(self, l):
        d = l.data
        if l.kind == "ortho":
            return d["extent"]
        if hasattr(d, "extent"):
            return d.extent
        try:
            xyz = None
            if l.kind in ("cloud", "points"):
                xyz = self.points_of(l)
            elif l.kind == "gcps":
                xyz = np.array([[p.easting, p.northing] for p in d.points])
            elif l.kind == "contours":
                xyz = np.vstack([ln.xy[:, :2] for ln in d.lines])
            elif l.kind == "vector":
                xyz = np.vstack([np.asarray(xy)[:, :2] for lines in d.values() for xy in lines])
            if xyz is not None and len(xyz):
                return (xyz[:, 0].min(), xyz[:, 0].max(), xyz[:, 1].min(), xyz[:, 1].max())
        except Exception:
            pass
        return None

    def zoom_to_layer(self, name):
        l = self.layer_by_name(name)
        e = self._layer_extent(l) if l else None
        if e is None:
            return
        pad = max(e[1] - e[0], e[3] - e[2], 1.0) * 0.03
        self.views.setCurrentIndex(0)
        self.map.ax.set_xlim(e[0] - pad, e[1] + pad)
        self.map.ax.set_ylim(e[2] - pad, e[3] + pad)
        self.map.canvas.draw_idle()

    def _layer_menu(self, pos):
        it = self.layers.itemAt(pos)
        l = self.layer_by_name(it.data(0, Qt.UserRole)) if it else None
        if l is None:
            return
        st = l.__dict__.setdefault("style", {})
        m = QMenu(self)
        m.addAction("Zoom to layer", lambda: self.zoom_to_layer(l.name))
        if l.kind in ("ortho", "surface"):
            om = m.addMenu("Opacity")
            cur = st.get("opacity", 1.0 if l.kind == "ortho" else 0.9)
            for pct in (100, 75, 50, 25):
                a = om.addAction(f"{pct} %", lambda p=pct: self._set_style(l, opacity=p / 100))
                a.setCheckable(True)
                a.setChecked(abs(cur - pct / 100) < 0.06)
        if l.kind == "surface":
            rm = m.addMenu("Colour ramp")
            cur = st.get("cmap") or l.data.meta.get("cmap") or "terrain"
            for r in self.RAMPS:
                a = rm.addAction(r.replace("_r", " (reversed)"), lambda r=r: self._set_style(l, cmap=r))
                a.setCheckable(True)
                a.setChecked(cur == r)
            m.addAction("Stretch colours to the visible area (2-98 %)", lambda: self._stretch(l))
            m.addAction("Full colour range", lambda: self._set_style(l, stretch=None))
            a = m.addAction("Invert colours", lambda: self._set_style(l, invert=not st.get("invert", False)))
            a.setCheckable(True)
            a.setChecked(bool(st.get("invert")))
            if l.data.meta.get("cmap") is None:
                a = m.addAction("Hillshade", lambda: self._set_style(l, hillshade=not st.get("hillshade", True)))
                a.setCheckable(True)
                a.setChecked(st.get("hillshade", True))
        m.exec(self.layers.viewport().mapToGlobal(pos))

    def _set_style(self, l, **kw):
        l.__dict__.setdefault("style", {}).update(kw)
        self.redraw()

    def _stretch(self, l):
        g = l.data
        x0, x1 = sorted(self.map.ax.get_xlim())
        y0, y1 = sorted(self.map.ax.get_ylim())
        L, R, B, T = g.extent
        H, W = g.z.shape
        c0, c1 = int(np.clip((x0 - L) / g.cell, 0, W)), int(np.clip((x1 - L) / g.cell, 0, W))
        r0, r1 = int(np.clip((T - y1) / g.cell, 0, H)), int(np.clip((T - y0) / g.cell, 0, H))
        sub = g.z[r0:r1, c0:c1] if (r1 > r0 and c1 > c0) else g.z
        stp = max(1, int(np.sqrt(sub.size / 1e6)))
        v = sub[::stp, ::stp]
        v = v[np.isfinite(v)]
        if v.size:
            self._set_style(l, stretch=tuple(np.percentile(v, [2, 98]).tolist()))

    # ---- measure distance and area on the map
    def measure(self, mode):
        self.views.setCurrentIndex(0)

        def done(xy):
            from ..core.terrain import sample_grid
            seg = np.diff(xy, axis=0)
            l2 = float(np.hypot(seg[:, 0], seg[:, 1]).sum())
            dsm = next((l.data for l in reversed(self.project.layers)
                        if l.kind == "surface" and l.visible and not l.data.meta.get("cmap")), None)
            msg = []
            if mode == "polygon":
                x, y = xy[:, 0], xy[:, 1]
                a = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))
                msg += [f"Area {a:,.2f} m²  ({a / 1e4:,.4f} ha)", f"Perimeter {l2:,.2f} m"]
            else:
                msg.append(f"Distance {l2:,.3f} m (horizontal)")
                if dsm is not None:
                    n = int(np.clip(l2 / max(dsm.cell, 0.05), 2, 20000))
                    t = np.linspace(0, 1, n)
                    cum = np.r_[0, np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))] / max(l2, 1e-9)
                    px, py = np.interp(t, cum, xy[:, 0]), np.interp(t, cum, xy[:, 1])
                    z = np.asarray(sample_grid(dsm, px, py), float)
                    ok = np.isfinite(z)
                    if ok.sum() > 1:
                        d3 = np.sqrt(np.diff(px[ok]) ** 2 + np.diff(py[ok]) ** 2 + np.diff(z[ok]) ** 2).sum()
                        msg.append(f"Surface distance {d3:,.3f} m;  height change {z[ok][-1] - z[ok][0]:+.3f} m")
                if len(xy) == 2:
                    b = (np.degrees(np.arctan2(seg[0, 0], seg[0, 1])) + 360) % 360
                    msg.append(f"Grid bearing {int(b):03d}° {int(b * 60 % 60):02d}' {b * 3600 % 60:04.1f}\"")
            self.log("Measure: " + ";  ".join(msg))
            QMessageBox.information(self, "Measure", "\n".join(msg))
        self.map.digitise(mode, done)

    def zoom_all(self):
        self.map.ax.autoscale()
        self.map.ax.relim()
        self.map.ax.autoscale_view()
        self.redraw_full()

    def redraw_full(self):
        self.map.ax.set_xlim(0, 1)
        self.map.ax.set_ylim(0, 1)
        self.map.clear()
        self.redraw()

    # ================================================================ HOME actions
    def new_project(self):
        if not self._confirm_discard():
            return
        self.project = Project(crs=self.crs)
        self.layers.clear()
        self.view3d.origin = None
        self.view3d.extent = None
        self.view3d.set_layers([])
        self.mark_dirty(False)
        self.redraw_full()

    def close_project(self):
        self.new_project()

    def save_project(self, blocking=False):
        if not self.project.path or not str(self.project.path).lower().endswith(".mdsproj"):
            return self.save_project_as(blocking)
        return self._save_to(self.project.path, blocking)

    def save_project_as(self, blocking=False):
        start = self.project.path or str(Path.home() / f"{self.project.name or 'Survey'}.mdsproj")
        path, _ = QFileDialog.getSaveFileName(self, "Save project as", str(Path(start).with_suffix(".mdsproj")),
                                              "MapsDrone project (*.mdsproj)")
        if not path:
            return False
        if not path.lower().endswith(".mdsproj"):
            path += ".mdsproj"
        return self._save_to(path, blocking)

    def _save_to(self, path, blocking=False):
        self._sync_visibility()
        def done(p):
            self._add_recent(p)
            self.mark_dirty(False)
            self.log(f"Project saved: {p}")
        if blocking:
            try:
                done(self.project.save(path))
                return True
            except Exception as exc:
                self.error(f"Could not save the project: {exc}")
                return False
        self.run("Saving project", self.project.save, done, path)
        return True

    def open_project(self, path=None):
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", str(Path(self.project.path).parent) if self.project.path else "",
                                                  PROJECT_FILTER)
        if not path:
            return
        def loaded(p):
            self.project = Project(name=p.name, crs=p.crs, mine=p.mine, site=p.site, surveyor=p.surveyor,
                                   client=p.client, notes=p.notes)
            self.project.gcps, self.project.adjustment, self.project.volumes = p.gcps, p.adjustment, p.volumes
            self.project.analyses = p.analyses
            self.layers.clear()
            self.view3d.origin = None
            self.view3d.extent = None
            for l in p.layers:
                self.add_layer(l.name, l.kind, l.data, l.source)
            self.project.path = p.path
            idx = self.crs_box.findData(p.crs)
            if idx >= 0:
                self.crs_box.setCurrentIndex(idx)
            for e in getattr(p, "load_errors", []):
                self.log("Could not load layer " + e)
            self._add_recent(path)
            self.mark_dirty(False)
            self.redraw_full()
            if self.views.currentIndex() == 1:
                self.refresh_3d()
        self.run("Opening project", Project.load, loaded, path)

    def import_points(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import point cloud / scan", "", POINT_FILTER)
        if not path:
            return
        from ..core import lidar
        def done(pc):
            if pc.crs and pc.crs != self.crs:
                self.log(f"File CRS is {pc.crs}; project CRS is {self.crs}. Use Home ▸ Transform layer if they differ.")
            pc.crs = pc.crs or self.crs
            self.add_layer(Path(path).stem, "cloud", pc, path)
            self.log(json.dumps(pc.stats(), default=str))
            self.redraw_full()
        self.run(f"Reading {Path(path).name}", lidar.read, done, path, self.crs)

    def import_raster(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import raster", "", RASTER_FILTER)
        if not path:
            return
        def read(p):
            import rasterio
            with rasterio.open(p) as src:
                if src.count >= 3:
                    rgb = np.moveaxis(src.read([1, 2, 3], out_shape=(3, min(src.height, 3000), min(src.width, 3000) * src.width // max(src.width, 1))), 0, -1)
                    if rgb.dtype != np.uint8:      # 16-bit / float multispectral images: stretch for display
                        lo, hi = np.nanpercentile(rgb, [1, 99])
                        rgb = (np.clip((np.nan_to_num(rgb) - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
                    b = src.bounds
                    return ("ortho", {"rgb": rgb, "extent": (b.left, b.right, b.bottom, b.top), "path": p})
            from ..core.surface import read_geotiff
            return ("surface", read_geotiff(p))
        def done(res):
            self.add_layer(Path(path).stem, res[0], res[1], path)
            self.redraw_full()
        self.run(f"Reading {Path(path).name}", read, done, path)

    def import_gcps(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import GCPs", "", "GCP files (*.csv *.txt *.xyz *.xlsx *.dat);;All files (*)")
        if not path:
            return
        from ..core.gcp import load_gcps
        v = ParamDialog.ask(self, "GCP import", [("src", "Coordinates in file are", "Same as project CRS",
                                                    ["Same as project CRS", "WGS 84 lat/long (EPSG:4326)", "Other EPSG…"]),
                                                   ("other", "Other source EPSG", "EPSG:32735", "str")],
                            "Columns are detected automatically (Name, Easting/Northing/Elevation, X/Y/Z, Lat/Lon, Check). "
                            "Files using Y = Easting, X = Northing are recognised from the coordinate values.")
        if not v:
            return
        src = None if v["src"].startswith("Same") else ("EPSG:4326" if v["src"].startswith("WGS") else v["other"])
        def done(gs):
            self.project.gcps = gs
            self.add_layer(Path(path).stem, "gcps", gs, path)
            self.log(f"Detected columns: {gs.mapping}")
            for w in gs.warnings:
                self.log("⚠ " + w)
            self.show_table([{"Name": p.name, "Easting": p.easting, "Northing": p.northing, "Elevation": p.elevation,
                              "Type": "Check" if p.is_check else "Control"} for p in gs.points], f"{len(gs.points)} GCPs loaded")
        self.run("Loading GCPs", load_gcps, done, path, self.crs, src)

    def import_breaklines(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import breaklines", "", "DXF / CSV (*.dxf *.csv *.txt);;All files (*)")
        if not path:
            return
        def read(p):
            lines = []
            if p.lower().endswith(".dxf"):
                import ezdxf
                doc = ezdxf.readfile(p)
                for e in doc.modelspace():
                    if e.dxftype() == "POLYLINE":
                        lines.append(np.array([v.dxf.location[:3] for v in e.vertices]))
                    elif e.dxftype() == "LWPOLYLINE":
                        el = e.dxf.elevation
                        lines.append(np.array([(x, y, el) for x, y, *_ in e.get_points()]))
                    elif e.dxftype() == "LINE":
                        lines.append(np.array([e.dxf.start[:3], e.dxf.end[:3]]))
            else:
                from ..core.gcp import load_gcps
                gs = load_gcps(p, self.crs)
                lines.append(gs.xyz)
            return lines
        self.run("Reading breaklines", read, lambda ls: self.add_layer(Path(path).stem, "vector", {"breakline": ls}, path), path)

    def choose_crs(self):
        from PySide6.QtWidgets import QInputDialog
        text, ok = QInputDialog.getText(self, "Coordinate system", "Search name or code (e.g. 'Arc 1950', 'UTM zone 36S', '32736'):")
        if not ok or not text:
            return
        hits = CRSmod.search(text, 200)
        if not hits:
            QMessageBox.information(self, APP_NAME, "No coordinate system found.")
            return
        v = ParamDialog.ask(self, "Select CRS", [("crs", "CRS", None, [f"{c}  {n}" for c, n in hits])])
        if not v:
            return
        code = v["crs"].split()[0]
        self.crs_box.blockSignals(True)
        self.crs_box.insertItem(0, v["crs"], code)
        self.crs_box.setCurrentIndex(0)
        self.crs_box.blockSignals(False)
        self._crs_changed(0)

    def transform_layer(self):
        l = self.pick(("cloud", "points", "gcps"))
        if not l:
            return
        v = ParamDialog.ask(self, "Transform layer", [("src", "From CRS", getattr(l.data, "crs", "EPSG:4326") or "EPSG:4326", "str"),
                                                       ("dst", "To CRS", self.crs, "str")])
        if not v:
            return
        t = CRSmod.Transformer3D(v["src"], v["dst"])
        self.log(f"Transformation: {t.description}" + (f" (accuracy {t.accuracy_m} m)" if t.accuracy_m else ""))
        if l.kind == "gcps":
            x, y, z = t([p.easting for p in l.data.points], [p.northing for p in l.data.points], [p.elevation for p in l.data.points])
            for p, a, b, c in zip(l.data.points, x, y, z):
                p.easting, p.northing, p.elevation = float(a), float(b), float(c)
            l.data.crs = v["dst"]
        else:
            xyz = self.points_of(l)
            x, y, z = t(xyz[:, 0], xyz[:, 1], xyz[:, 2])
            l.data.xyz = np.column_stack([x, y, z])
            l.data.crs = v["dst"]
        self.redraw_full()

    def show_gpu(self):
        self.gpu_info = gpu.detect(force_refresh=True)
        self._update_gpu_badge()
        i = self.gpu_info
        devs = "\n".join(f"  • {d['vendor']} {d['name']} ({d.get('memory_mb', 0)} MB)" for d in i.devices) or "  none found"
        QMessageBox.information(self, "Compute device",
                                f"Active backend: {i.summary()}\n\nGPUs on this machine:\n{devs}\n\n" + "\n".join(i.notes) +
                                "\n\nTo enable NVIDIA acceleration install CuPy: pip install cupy-cuda12x")

    # ================================================================ PHOTOGRAMMETRY
    def scan_images(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with drone images")
        if not d:
            return
        from ..core import photogrammetry as P
        def work(folder):
            ims = P.scan_images(folder)
            return ims, P.flight_summary(ims, self.crs)
        def done(res):
            ims, summ = res
            self._images = ims
            self._images_dir = d
            self.show_table([{"Image": Path(i.path).name, "Lat": i.lat, "Lon": i.lon, "Alt": i.alt, "Rel. alt": i.rel_alt,
                              "Yaw": i.yaw, "Camera": i.model, "RTK": i.rtk, "GSD cm": P.gsd_cm(i)} for i in ims],
                            "Flight summary: " + json.dumps(summ, default=str))
            from ..core.crs import transform
            pos = [(i.lon, i.lat) for i in ims if i.lat is not None]
            if pos:
                e, n = transform(*zip(*pos), src="EPSG:4326", dst=self.crs)
                self.add_layer("Camera positions", "points", np.column_stack([e, n, np.zeros(len(e))]), d)
                self.redraw_full()
            g = [P.gsd_cm(i) for i in ims if P.gsd_cm(i)]
            cams_ = sorted({str(i.model) for i in ims})
            self.gallery.set_images(ims, f"{len(ims)} photos  ·  {', '.join(cams_)}  ·  GSD about {np.median(g):.2f} cm  ·  "
                                         f"{sum(1 for i in ims if i.lat is not None)} geotagged  ·  "
                                         f"{sum(1 for i in ims if i.rtk == 'RTK fixed')} RTK fixed" if g else f"{len(ims)} photos")
            self.views.setCurrentWidget(self.gallery)
            self._load_thumbnails([i.path for i in ims])
        self.run("Scanning images", work, done, d)

    def _load_thumbnails(self, paths):
        from .panels import make_thumbnail
        def work(paths, emit):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(6) as ex:
                for p, data in zip(paths, ex.map(make_thumbnail, paths)):
                    emit((p, data))
            return len(paths)
        w = Worker(work, paths)
        w.kw["emit"] = w.signals.item.emit
        w.signals.item.connect(lambda pd: self.gallery.set_thumbnail(*pd))
        self.pool.start(w)

    def autotag_gcps(self):
        if not getattr(self, "_images", None) or not self.project.gcps:
            QMessageBox.information(self, APP_NAME, "Scan images and import GCPs first.")
            return
        from ..core import photogrammetry as P
        self.run("Auto-tagging GCPs", P.tag_gcps_in_images, lambda n: self.log(f"{n} GCP image observations found"),
                 self._images, self.project.gcps, self.crs)

    def optimize_with_gcps(self):
        """Add or change GCPs after processing: re-adjust the saved alignment against them (no new matching),
        then rebuild the DSM, orthophoto, point cloud and report."""
        if not self.project.gcps or not len(self.project.gcps.points):
            QMessageBox.information(self, APP_NAME, "Import the GCPs first (Home ▸ GCPs). Mark which are control and which are check points.")
            return
        self.process_images(optimize=True)

    def process_images(self, optimize=False):
        d = getattr(self, "_images_dir", None) or QFileDialog.getExistingDirectory(self, "Raw drone images folder")
        if not d:
            return
        out0 = getattr(self, "_last_out", None) or str(Path(d).parent / (Path(d).name + "_mapsdrone"))
        if optimize and not (Path(out0) / "alignment.pkl").exists():
            o = QFileDialog.getExistingDirectory(self, "Output folder of the earlier processing (with alignment.pkl)", out0)
            if not o:
                return
            out0 = o
        title = "Optimize cameras with GCPs" if optimize else "Process drone images"
        v = ParamDialog.ask(self, title, [
            ("quality", "Quality (image scale for dense matching)", "high", ["ultra", "high", "medium", "low"]),
            ("ortho", "Orthophoto cell (cm, 0 = GSD)", 0.0, "float"),
            ("dsm", "DSM cell (cm, 0 = auto)", 0.0, "float"),
            ("gnss", "GNSS accuracy (m, 0 = from RTK flag in EXIF)", 0.0, "float"),
            ("altoff", "Altitude offset (m, geoid / take-off)", 0.0, "float"),
            ("use_gcp", "Use project GCPs / check points", True, "bool"),
            ("panel", "GCP target size (m)", 0.9, "float"),
            ("dtm", "Produce DTM (bare earth)", True, "bool"),
            ("slope", "DTM slope tolerance (pit walls / dumps 0.4-0.8)", 0.6, "float"),
            ("window", "DTM largest object to remove (m)", 12.0, "float"),
            ("reuse", "Re-use saved alignment (only re-adjust with GCPs)", bool(optimize), "bool"),
            ("out", "Output folder", out0, "dir")],
            "MapsDrone's own photogrammetry engine: feature matching, global/incremental SfM, bundle adjustment with "
            "GNSS/RTK and GCPs, lens self-calibration, dense matching, true orthophoto. No external programs.")
        if not v:
            return
        from ..sfm import PhotogrammetryOptions, run_pipeline
        opts = PhotogrammetryOptions(
            crs=self.crs, quality=v["quality"], ortho_cell=v["ortho"] / 100 or None, dsm_cell=v["dsm"] / 100 or None,
            gnss_sigma_h=v["gnss"] or None, gnss_sigma_v=(2 * v["gnss"]) or None, altitude_offset=v["altoff"],
            gcp_panel_m=v["panel"], dtm=v["dtm"], dtm_slope=v["slope"], dtm_window=v["window"], reuse_alignment=v["reuse"])
        self._last_out = v["out"]
        gcps = self.project.gcps if v["use_gcp"] and self.project.gcps and len(self.project.gcps.points) else None
        self.log(f"▶ Processing {d} -> {v['out']}")
        from ..sfm.dense import Cancelled
        cancel = {"flag": False}
        w = Worker(run_pipeline, d, v["out"], opts, gcps)

        def prog(name, f, emit=w.signals.progress.emit):
            if cancel["flag"]:
                raise Cancelled("Processing cancelled by the user")
            emit(name, float(f))

        w.kw.update(log=w.signals.log.emit, progress=prog)
        w.signals.log.connect(self.log)
        n_img = len(getattr(self, "_images", []) or []) or "drone"
        self.progress_card.start(f"Processing {n_img} images  ·  {Path(d).name}  →  {Path(v['out']).name}")
        try:
            self.progress_card.cancel_requested.disconnect()
        except (RuntimeError, TypeError):
            pass
        self.progress_card.cancel_requested.connect(lambda: (cancel.update(flag=True), self.log("WARNING: cancelling after the current step…")))
        self.progress.setRange(0, 1000)
        w.signals.progress.connect(lambda name, f: (self.progress.setValue(int(f * 1000)), self.progress.setFormat(f"{name} %p%"),
                                                    self.progress_card.update_stage(name, f)))

        def done(res):
            self.progress.setValue(1000)
            self.progress.setFormat("%p%")
            self._photo_stats = res
            st = res.get("stats", {})
            self.progress_card.finish(True, f"Finished: {st.get('dense_points', 0):,} points, DSM, orthophoto"
                                            f"{', DTM' if 'dtm' in res else ''} and quality report in {v['out']}")
            self._load_products({k: p for k, p in res.items() if k not in ("stats",)})
            if "quality_report" in res:
                self.log(f"✓ Quality report: {res['quality_report']}")

        def failed(msg):
            if "cancelled by the user" in msg:
                self.progress_card.finish(False, "Cancelled. Products of finished steps stay in the output folder.")
                self.log("WARNING: processing cancelled")
                self.progress.setRange(0, 1)
                return
            self.progress_card.finish(False, "Stopped with an error: " + msg.split("\n")[0][:160]
                                      + f"  (details in {Path(v['out']) / 'processing_log.txt'})")
            self.error(msg)
        w.signals.done.connect(done)
        w.signals.failed.connect(failed)
        self.pool.start(w)

    def load_results(self):
        d = QFileDialog.getExistingDirectory(self, "MapsDrone output folder")
        if d:
            from ..core import photogrammetry as P
            self._load_products(P.product_paths(d))

    def _load_products(self, prods):
        from ..core import lidar
        from ..core.surface import read_geotiff
        self.log("Products: " + json.dumps(prods, indent=1))
        for k in ("dtm", "dsm"):
            if k in prods:
                g = read_geotiff(prods[k])
                g.name = k.upper()
                self.add_layer(k.upper(), "surface", g, prods[k])
        if "point_cloud" in prods:
            self.add_layer("Dense cloud", "cloud", lidar.read(prods["point_cloud"], self.crs), prods["point_cloud"])
        if "orthophoto" in prods:
            import rasterio
            with rasterio.open(prods["orthophoto"]) as src:
                f = max(src.width, src.height) / 3000
                rgb = np.moveaxis(src.read([1, 2, 3], out_shape=(3, int(src.height / max(f, 1)), int(src.width / max(f, 1)))), 0, -1)
                b = src.bounds
            self.add_layer("Orthophoto", "ortho", {"rgb": rgb, "extent": (b.left, b.right, b.bottom, b.top), "path": prods["orthophoto"]})
        self.redraw_full()

    def quick_mosaic(self):
        if not getattr(self, "_images", None):
            QMessageBox.information(self, APP_NAME, "Scan an image folder first.")
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save mosaic", "quick_mosaic.tif", RASTER_FILTER)
        if out:
            from ..core import photogrammetry as P
            self.run("Quick mosaic", P.quick_orthomosaic, lambda p: self._load_products({"orthophoto": p}),
                     self._images, out, self.crs, log=lambda m: None)

    # ================================================================ LIDAR
    def lidar_denoise(self):
        l = self.pick("cloud")
        if not l:
            return
        v = ParamDialog.ask(self, "Denoise", [("k", "Neighbours", 12, "int"), ("std", "Std ratio", 2.5, "float")])
        if v:
            from ..core import lidar
            def done(res):
                pc, n = res
                l.data = pc
                self.log(f"{n:,} noise points classified (class 7)")
                self.redraw()
            self.run("Denoising", lidar.denoise, done, l.data, v["k"], v["std"])

    def lidar_thin(self):
        l = self.pick("cloud")
        v = l and ParamDialog.ask(self, "Voxel thinning", [("size", "Voxel size (m)", 0.1, "float")])
        if v:
            from ..core import lidar
            self.run("Thinning", lidar.voxel_thin, lambda pc: self.add_layer(l.name + " thinned", "cloud", pc), l.data, v["size"])

    def lidar_ground(self):
        l = self.pick("cloud")
        v = l and ParamDialog.ask(self, "SMRF ground filter", [
            ("cell", "Cell (m)", 1.0, "float"), ("slope", "Slope (rise/run)", 0.15, "float", "0.15 flat; 0.3-0.7 pits, dumps, dam walls"),
            ("window", "Max object size (m)", 18.0, "float", "Largest building/plant/vehicle to remove"),
            ("thr", "Elevation threshold (m)", 0.5, "float")])
        if v:
            from ..core import lidar
            def done(pc):
                l.data = pc
                self.log(json.dumps(pc.stats().get("classes", {})))
                self.redraw()
            self.run("Ground classification", lidar.classify_ground, done, l.data, cell=v["cell"], slope=v["slope"],
                     window=v["window"], elevation_threshold=v["thr"])

    def lidar_dem(self, kind):
        l = self.pick(("cloud", "points"))
        if not l:
            return
        from ..core import surface as S
        xyz = self.points_of(l)
        v = ParamDialog.ask(self, kind.upper(), [("cell", "Cell size (m)", S.suggest_cell(xyz), "float"),
                                                 ("method", "Interpolation (DTM)", "tin", ["tin", "tin_cubic", "idw", "kriging"])])
        if not v:
            return
        def work():
            if kind == "dsm":
                return S.dsm_from_points(xyz, v["cell"], self.crs)
            cls = getattr(l.data, "classification", None)
            mask = (cls == 2) if cls is not None and (cls == 2).any() else None
            return S.dtm_from_points(xyz, v["cell"], self.crs, mask, v["method"])
        self.run(f"Building {kind.upper()}", work, lambda g: self.add_layer(f"{kind.upper()} {l.name}", "surface", g))

    def lidar_icp(self):
        if len(self.project.get("cloud")) < 2:
            QMessageBox.information(self, APP_NAME, "Load two scans (moving and reference).")
            return
        names = [c.name for c in self.project.get("cloud")]
        v = ParamDialog.ask(self, "ICP registration", [("mov", "Moving scan", names[-1], names), ("ref", "Reference", names[0], names),
                                                       ("iters", "Max iterations", 50, "int")])
        if not v:
            return
        from ..core import lidar
        mov, ref = self.layer_by_name(v["mov"]), self.layer_by_name(v["ref"])
        def work():
            a = lidar.voxel_thin(mov.data, 0.2).xyz
            b = lidar.voxel_thin(ref.data, 0.2).xyz
            R, t, rms, it = lidar.icp(a, b, v["iters"])
            mov.data.xyz = mov.data.xyz @ R.T + t
            return rms, it
        self.run("ICP registration", work, lambda r: (self.log(f"ICP RMS {r[0]:.4f} m after {r[1]} iterations"), self.redraw()))

    def tunnel_profile(self):
        l = self.pick("cloud")
        v = l and ParamDialog.ask(self, "Tunnel / drive profile", [
            ("ax", "Axis start E,N,Z", "", "str"), ("bx", "Axis end E,N,Z", "", "str"), ("st", "Station (m)", 5.0, "float"),
            ("th", "Slice thickness (m)", 0.2, "float"), ("w", "Design width (m)", 5.0, "float"), ("h", "Design height (m)", 5.0, "float")])
        if not v:
            return
        from ..core import lidar
        a = [float(s) for s in v["ax"].split(",")]
        b = [float(s) for s in v["bx"].split(",")]
        off, hgt = lidar.tunnel_profile(l.data.xyz, a, b, v["st"], v["th"])
        w, h = v["w"], v["h"]
        arc = [(w / 2 * np.cos(t), h - w / 2 + w / 2 * np.sin(t)) for t in np.linspace(0, np.pi, 20)]
        design = [(-w / 2, 0), (w / 2, 0)] + arc[:: 1]
        design = [(-w / 2, 0), (w / 2, 0), (w / 2, h - w / 2)] + arc[1:-1] + [(-w / 2, h - w / 2)]
        res = lidar.over_under_break(off, hgt - hgt.min(), design)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(off, hgt - hgt.min(), s=2, c=res["deviation"], cmap="coolwarm")
        dx, dy = zip(*(design + [design[0]]))
        ax.plot(dx, dy, "k-")
        ax.set_aspect("equal")
        ax.set_title(f"Station {v['st']} m: overbreak max {res['max_overbreak']:.2f} m, underbreak max {res['max_underbreak']:.2f} m")
        plt.show(block=False)
        self.show_table([{k: v_ for k, v_ in res.items() if k != "deviation"}], "Tunnel profile")

    def export_las(self):
        l = self.pick("cloud")
        if not l:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export LAS/LAZ", l.name + ".laz", "LAZ (*.laz);;LAS (*.las)")
        if out:
            from ..core import lidar
            self.run("Writing LAS", lidar.write_las, lambda p: self.log(f"Saved {p}"), l.data, out)

    # ================================================================ SURFACES
    def make_surface(self, method):
        l = self.pick(("cloud", "points", "gcps"))
        if not l:
            return
        from ..core import surface as S
        xyz = l.data.xyz if l.kind == "gcps" else self.points_of(l)
        cls = getattr(l.data, "classification", None)
        spec = [("cell", "Cell size (m)", S.suggest_cell(xyz), "float"),
                ("max_edge", "Max triangle edge (0 = none)", 0.0, "float", "Stops triangles bridging gaps / outside the survey")]
        if cls is not None and (cls == 2).any():
            spec.append(("ground", "Use ground points only (DTM)", True, "bool"))
        if method == "idw":
            spec += [("power", "Power", 2.0, "float"), ("k", "Neighbours", 12, "int")]
        if method == "kriging":
            spec += [("vg", "Variogram", "auto", ["auto", "spherical", "exponential", "gaussian", "linear"]), ("k", "Neighbours", 16, "int"),
                     ("sub", "Max points (subsample)", 200000, "int")]
        bl = [b for l2 in self.project.get("vector") for b in l2.data.get("breakline", [])]
        if bl:
            spec.append(("use_bl", f"Use {len(bl)} breaklines", True, "bool"))
        v = ParamDialog.ask(self, f"Surface: {method}", spec)
        if not v:
            return
        def work():
            pts = xyz[cls == 2] if v.get("ground") else xyz
            kw = {"crs": self.crs, "max_edge": v["max_edge"] or None}
            if method == "idw":
                kw.update(power=v["power"], k=v["k"])
            if method == "kriging":
                kw.update(variogram=v["vg"], k=v["k"])
                if len(pts) > v["sub"]:
                    pts = pts[np.random.default_rng(0).choice(len(pts), v["sub"], replace=False)]
            return S.make_surface(pts, v["cell"], method, breaklines=bl if v.get("use_bl") else None, **kw)
        self.run(f"{method} surface", work, lambda g: self.add_layer(f"{g.name} {l.name}", "surface", g))

    def _surface_op(self, title, fn, spec=None):
        l = self.pick("surface")
        if not l:
            return
        v = ParamDialog.ask(self, title, spec) if spec else {}
        if v is None:
            return
        self.run(title, fn, lambda g: self.add_layer(g.name, "surface", g), l.data, **v)

    def despike(self):
        from ..core.surface import remove_spikes
        def f(g, k):
            out, n = remove_spikes(g, k)
            self.log(f"{n} spike cells removed")
            return out
        self._surface_op("Despike", f, [("k", "Threshold (× MAD)", 4.0, "float")])

    def smooth_surface(self):
        from ..core.surface import nan_gaussian
        self._surface_op("Smooth", lambda g, sigma: g.like(nan_gaussian(g.z, sigma), g.name + " smoothed"),
                         [("sigma", "Sigma (cells)", 1.0, "float")])

    def fill_gaps(self):
        from ..core.surface import fill_gaps
        self._surface_op("Fill gaps", lambda g, n: fill_gaps(g, n), [("n", "Max hole size (cells)", 200, "int")])

    def export_geotiff(self):
        l = self.pick("surface")
        if not l:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export surface", l.name + ".tif", "GeoTIFF (*.tif);;ESRI ASCII grid (*.asc)")
        if out:
            from ..core import surface as S
            (S.write_ascii_grid if out.endswith(".asc") else S.write_geotiff)(l.data, out)
            self.log(f"Saved {out}")

    # ================================================================ CONTOURS
    def make_contours(self):
        l = self.pick("surface")
        if not l:
            return
        from ..core import contours as Cn
        st = l.data.stats()
        rng = st.get("max", 1) - st.get("min", 0)
        iv = float(next((x for x in (0.25, 0.5, 1, 2, 5, 10, 20) if rng / x <= 60), 20))
        v = ParamDialog.ask(self, "Contours", [
            ("interval", "Interval (m)", iv, "float"), ("major", "Index contour every", 5, "int"), ("base", "Base elevation", 0.0, "float"),
            ("despike", "Remove spikes / pits", True, "bool"), ("sigma", "Surface smoothing (cells, 0 = off)", 1.0, "float"),
            ("line", "Line smoothing", "chaikin", ["none", "chaikin", "gaussian"]), ("iters", "Smoothing strength", 3, "int"),
            ("simplify", "Simplify tolerance (m, 0 = auto)", 0.0, "float"), ("min_area", "Drop closed rings smaller than (m², 0 = auto)", 0.0, "float"),
            ("nocross", "Guarantee no crossing contours", True, "bool")],
            "Contours of a single surface never cross; line smoothing is automatically reduced wherever it would cause a crossing.")
        if not v:
            return
        opts = Cn.ContourOptions(interval=v["interval"], major_every=v["major"], base=v["base"], surface_smoothing=v["sigma"],
                                 despike=v["despike"], line_smoothing=v["line"], smoothing_iterations=v["iters"],
                                 simplify_tolerance=v["simplify"], min_closed_area=v["min_area"], prevent_crossing=v["nocross"])
        def done(cs):
            self.add_layer(f"Contours {v['interval']:g} m {l.name}", "contours", cs)
            self.show_table([cs.report], f"Contours: {len(cs.lines)} lines, crossings = {cs.report['crossings_after']}")
        self.run("Generating contours", Cn.generate, done, l.data, opts)

    def check_crossings(self):
        l = self.pick("contours")
        if l:
            from ..core.contours import count_crossings
            n = count_crossings(l.data)
            QMessageBox.information(self, "Contour QC", f"{n} crossing pairs found." + (" ✓ Clean." if n == 0 else ""))

    def export_contours_dxf(self):
        l = self.pick("contours")
        if l:
            out, _ = QFileDialog.getSaveFileName(self, "Export DXF", "contours.dxf", "DXF (*.dxf)")
            if out:
                from ..core.contours import to_dxf
                to_dxf(l.data, out)
                self.log(f"Saved {out}")

    def export_contours_geojson(self):
        l = self.pick("contours")
        if l:
            out, _ = QFileDialog.getSaveFileName(self, "Export GeoJSON", "contours.geojson", "GeoJSON (*.geojson)")
            if out:
                from ..core.contours import to_geojson
                Path(out).write_text(json.dumps(to_geojson(l.data)))
                self.log(f"Saved {out}")

    # ================================================================ VOLUMES
    def _toe_polygons(self):
        polys = []
        for l in self.project.get("vector"):
            for key in ("stockpile", "boundary", "breakline"):
                polys += [(f"{l.name}:{key}{i + 1}", np.asarray(p)) for i, p in enumerate(l.data.get(key, []))]
        return polys

    def stockpile_volume(self):
        l = self.pick("surface")
        if not l:
            return
        polys = self._toe_polygons()
        v = ParamDialog.ask(self, "Stockpile volume", [
            ("name", "Name", "Stockpile 1", "str"),
            ("toe", "Toe polygon", "From file…", ["From file…"] + [p[0] for p in polys]),
            ("base", "Base surface", "triangulated", ["triangulated", "plane", "average", "lowest", "elevation"]),
            ("elev", "Base elevation (if 'elevation')", 0.0, "float"),
            ("density", "Density (t/m³, 0 = none)", 0.0, "float"), ("swell", "Swell / bulking factor", 1.0, "float")],
            "TIN prism (exact) and grid Simpson / average methods are computed and compared.")
        if not v:
            return
        if v["toe"] == "From file…":
            path, _ = QFileDialog.getOpenFileName(self, "Toe polygon (CSV/TXT)")
            if not path:
                return
            from ..core.gcp import load_gcps
            toe = load_gcps(path, self.crs).xyz
        else:
            toe = dict(polys)[v["toe"]]
        from ..core import volume as V
        src_pts = next((self.points_of(x) for x in self.project.layers if x.kind in ("cloud", "points")), None)
        def done(res):
            self.project.volumes += res["results"]
            self.show_table([r.as_row() for r in res["results"]], f"Methods agree within {res['difference_pct']:.2f}%")
            self.add_layer(v["name"] + " toe", "vector", {"stockpile": [toe]})
        self.run("Stockpile volume", V.stockpile, done, v["name"], src_pts, l.data, toe, v["base"], v["elev"],
                 None, v["density"] or None, v["swell"])

    def detect_piles(self):
        l = self.pick("surface")
        v = l and ParamDialog.ask(self, "Auto-detect stockpiles", [("h", "Min height (m)", 1.0, "float"), ("a", "Min area (m²)", 50.0, "float"),
                                                                    ("w", "Base window (m)", 60.0, "float"), ("density", "Density (t/m³)", 0.0, "float")])
        if not v:
            return
        from ..core import vectorize as Vz, volume as V
        def work():
            piles = Vz.detect_stockpiles(l.data, v["h"], v["a"], v["w"])
            rows, res = [], []
            for i, p in enumerate(piles):
                r = V.stockpile(f"Pile {i + 1}", None, l.data, p["toe"], "triangulated", density=v["density"] or None)
                res += r["results"]
                rows.append(r["results"][0].as_row())
            return piles, rows, res
        def done(out):
            piles, rows, res = out
            self.project.volumes += res
            self.add_layer("Detected stockpiles", "vector", {"stockpile": [p["toe"] for p in piles]})
            self.show_table(rows, f"{len(piles)} stockpiles detected")
        self.run("Detecting stockpiles", work, done)

    def surface_change(self):
        surfs = self.project.get("surface")
        if len(surfs) < 2:
            QMessageBox.information(self, APP_NAME, "Load two surfaces (e.g. this month and last month).")
            return
        names = [s.name for s in surfs]
        v = ParamDialog.ask(self, "Cut / fill between surveys", [("new", "Current surface", names[-1], names), ("old", "Previous / design", names[0], names)])
        if not v:
            return
        from ..core import volume as V
        def done(res):
            r, diff = res
            diff.meta["cmap"] = "RdBu"
            self.project.volumes.append(r)
            self.add_layer("Cut/fill " + v["new"], "surface", diff)
            self.show_table([r.as_row()], "Cut/fill computed")
        self.run("Surface difference", V.surface_difference, done, self.layer_by_name(v["new"]).data, self.layer_by_name(v["old"]).data)

    def volume_to_level(self):
        l = self.pick("surface")
        v = l and ParamDialog.ask(self, "Volume to level", [("z", "Reference elevation (m)", float(np.nanmean(l.data.z)), "float")])
        if v:
            from ..core import volume as V
            r = V.grid_volume(l.data, v["z"], None, f"{l.name} vs {v['z']:g}", "simpson")
            self.project.volumes.append(r)
            self.show_table([r.as_row()], "Volume to level")

    def storage_curve(self):
        l = self.pick("surface")
        if l:
            from ..core import volume as V
            self.show_table(V.water_storage_curve(l.data), "Elevation-area-capacity table")

    def export_results(self):
        if not self.results:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export CSV", "results.csv", "CSV (*.csv)")
        if out:
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.results[0].keys()))
                w.writeheader()
                w.writerows(self.results)
            self.log(f"Saved {out}")

    # ================================================================ GEOREFERENCE
    def gcp_adjust(self):
        if not self.project.gcps:
            QMessageBox.information(self, APP_NAME, "Import surveyed GCPs first.")
            return
        v = ParamDialog.ask(self, "GCP adjustment", [
            ("model_file", "Model/measured coordinates of GCPs (CSV)", "", "file", "Coordinates of the same targets picked in the ortho / cloud"),
            ("model", "Transformation", "helmert3d", ["helmert3d", "helmert", "affine", "poly2"]),
            ("k", "Blunder rejection (× sigma)", 3.0, "float")])
        if not v or not v["model_file"]:
            return
        from ..core import georef
        from ..core.gcp import load_gcps
        meas = {p.name: p for p in load_gcps(v["model_file"], self.crs).points}
        ctrl = [p for p in self.project.gcps.points if p.name in meas and not p.is_check]
        chk = [p for p in self.project.gcps.points if p.name in meas and p.is_check]
        arr = lambda ps, src: np.array([[q.easting, q.northing, q.elevation] for q in ([meas[p.name] for p in ps] if src else ps)])
        res = georef.adjust(arr(ctrl, True), arr(ctrl, False), v["model"], [p.name for p in ctrl], v["k"],
                            arr(chk, True) if chk else None, arr(chk, False) if chk else None, [p.name for p in chk])
        self.project.adjustment = res
        rows = [{"Name": n, "dE": float(r[0]), "dN": float(r[1]), "dZ": float(r[2]) if len(r) > 2 else None, "Used": bool(u)}
                for n, r, u in zip(res.names, res.residuals, res.used)]
        self.show_table(rows, "Accuracy: " + json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in res.stats.items() if not isinstance(x, dict)}))

    def optimise_cloud(self):
        if not self.project.adjustment or self.project.adjustment.model != "helmert3d":
            QMessageBox.information(self, APP_NAME, "Run GCP adjust with the helmert3d model first.")
            return
        l = self.pick("cloud")
        if l:
            l.data.xyz = self.project.adjustment.transform.apply(l.data.xyz)
            self.log("Point cloud transformed: " + json.dumps(self.project.adjustment.transform.describe()))
            self.redraw()

    def georef_image(self):
        v = ParamDialog.ask(self, "Georeference image", [("img", "Image", "", "file"), ("gcp", "Pixel GCPs CSV (col,row,E,N)", "", "file"),
                                                         ("model", "Model", "poly1", ["poly1", "poly2", "poly3", "tps"]), ("out", "Output GeoTIFF", "", "savefile")])
        if not v or not v["img"]:
            return
        from ..core import georef
        rows = np.loadtxt(v["gcp"], delimiter=",", skiprows=1, usecols=(0, 1, 2, 3))
        self.run("Georeferencing", georef.georeference_raster, lambda p: self.log(f"Saved {p}"), v["img"], v["out"], rows.tolist(), self.crs, v["model"])

    def auto_georef(self):
        v = ParamDialog.ask(self, "Automatic georeferencing", [("img", "Image to georeference", "", "file"), ("ref", "Reference orthophoto (GeoTIFF)", "", "file"),
                                                               ("model", "Model", "poly2", ["helmert", "affine", "poly2", "poly3"]), ("out", "Output GeoTIFF", "", "savefile")])
        if not v or not v["img"]:
            return
        from ..core import georef
        def work():
            import cv2
            import rasterio
            img = cv2.cvtColor(cv2.imread(v["img"]), cv2.COLOR_BGR2RGB)
            with rasterio.open(v["ref"]) as r:
                ref = np.moveaxis(r.read([1, 2, 3]), 0, -1)
                tr, crs = r.transform, r.crs.to_string()
            p_img, p_ref, ratio = georef.auto_tie_points(img, ref)
            xs, ys = tr * (p_ref[:, 0], p_ref[:, 1])
            sel = np.linspace(0, len(p_img) - 1, min(len(p_img), 60)).astype(int)
            gcps = [(p_img[i, 0], p_img[i, 1], xs[i], ys[i]) for i in sel]
            georef.georeference_raster(v["img"], v["out"], gcps, crs, "poly2" if v["model"] in ("poly2", "poly3") else "poly1")
            T, res = georef.auto_georeference(img, ref, tr, v["model"])
            return res, len(p_img), ratio
        self.run("Auto georeferencing", work, lambda r: self.log(f"{r[1]} tie points (inlier ratio {r[2]:.0%}); RMSE_H {r[0].stats['rmse_h']:.3f} m. Saved {v['out']}"))

    # ================================================================ VECTORISE & PLANS
    def crest_toe(self):
        l = self.pick("surface")
        v = l and ParamDialog.ask(self, "Crest / toe", [("slope", "Face slope ≥ (°)", 30.0, "float"), ("sigma", "Smoothing (cells)", 1.0, "float"),
                                                         ("minlen", "Min line length (m)", 10.0, "float")])
        if v:
            from ..core.vectorize import crest_toe_lines
            def done(r):
                self.add_layer("Crest/Toe " + l.name, "vector", {"crest": r["crest"], "toe": r["toe"]})
                self.log(f"{len(r['crest'])} crest and {len(r['toe'])} toe lines")
            self.run("Crest / toe extraction", crest_toe_lines, done, l.data, v["slope"], v["sigma"], v["minlen"])

    def spot_heights(self):
        l = self.pick("surface")
        v = l and ParamDialog.ask(self, "Spot heights", [("sp", "Spacing (m)", 20.0, "float")])
        if v:
            from ..core.vectorize import spot_heights
            pts = spot_heights(l.data, v["sp"])
            self._spots = pts
            self.add_layer("Spot heights", "points", np.array([p[:3] for p in pts]))
            self.show_table([{"E": p[0], "N": p[1], "Z": p[2], "Type": p[3]} for p in pts], f"{len(pts)} spot heights")

    def ortho_classes(self):
        l = self.pick("ortho")
        if l:
            from ..core.vectorize import classify_orthophoto
            cls = classify_orthophoto(l.data["rgb"])
            names = ["other", "water", "vegetation", "road/bare", "shadow"]
            area_px = np.bincount(cls.ravel(), minlength=5)
            self.show_table([{"Class": n, "Share %": float(a / cls.size * 100)} for n, a in zip(names, area_px)], "Orthophoto classes")

    def render_plan(self):
        surf = self.pick("surface")
        if not surf:
            return
        from ..core import plan
        v = ParamDialog.ask(self, "Surface plan", [("title", "Title", "Mine Surface Plan", "str"), ("mine", "Mine", self.project.mine, "str"),
                                                   ("area", "Area", "", "str"), ("surveyor", "Surveyor", self.project.surveyor, "str"),
                                                   ("date", "Date", __import__("datetime").date.today().isoformat(), "str"),
                                                   ("drawing", "Drawing no.", "", "str"), ("paper", "Paper", "A3", list(plan.PAPER)),
                                                   ("out", "Output (PNG/PDF)", str(Path.home() / "surface_plan.pdf"), "savefile")])
        if not v:
            return
        cs = next((l.data for l in reversed(self.project.layers) if l.kind == "contours"), None)
        feats = {}
        for l in self.project.get("vector"):
            for k, ls in l.data.items():
                feats.setdefault(k, []).extend(ls)
        ortho = next((l.data for l in self.project.layers if l.kind == "ortho"), None)
        info = plan.PlanInfo(v["title"], v["mine"], v["area"], v["surveyor"], "", v["date"], v["drawing"], "A", self.crs)
        self.run("Rendering plan", plan.render_plan, lambda p: self.log(f"Plan saved: {p}"), v["out"], surf.data, cs,
                 ortho["rgb"] if ortho else None, ortho["extent"] if ortho else None, feats, self.project.gcps, info, v["paper"])

    def export_plan_dxf(self):
        out, _ = QFileDialog.getSaveFileName(self, "Export DXF", "surface_plan.dxf", "DXF (*.dxf)")
        if not out:
            return
        from ..core import plan
        cs = next((l.data for l in reversed(self.project.layers) if l.kind == "contours"), None)
        feats = {}
        for l in self.project.get("vector"):
            for k, ls in l.data.items():
                feats.setdefault(k, []).extend(ls)
        plan.export_dxf(out, cs, feats, self.project.gcps, getattr(self, "_spots", None))
        self.log(f"Saved {out}")

    # ================================================================ REPORT
    def build_report(self):
        from ..core import report as R
        v = ParamDialog.ask(self, "Survey report", [
            ("title", "Title", "Drone & Scanner Survey Report", "str"), ("mine", "Mine", self.project.mine, "str"),
            ("site", "Site / area", "", "str"), ("client", "Client", "", "str"), ("surveyor", "Surveyor", self.project.surveyor, "str"),
            ("reg", "Registration no.", "", "str"), ("date", "Survey date", __import__("datetime").date.today().isoformat(), "str"),
            ("equip", "Equipment (; separated)", "", "str"), ("out", "Save PDF", str(Path.home() / "survey_report.pdf"), "savefile")])
        if not v:
            return
        rd = R.ReportData(title=v["title"], mine=v["mine"], site=v["site"], client=v["client"], surveyor=v["surveyor"],
                          registration=v["reg"], survey_date=v["date"], crs=self.crs,
                          equipment=[e.strip() for e in v["equip"].split(";") if e.strip()],
                          gcp_adjustment=self.project.adjustment, surfaces=[l.data for l in self.project.get("surface") if not l.data.meta.get("cmap")],
                          contour_sets=[l.data for l in self.project.get("contours")], volumes=self.project.volumes,
                          analyses=self.project.analyses, maps=[l.data for l in self.project.get("surface") if l.data.meta.get("analysis") and l.visible],
                          lidar=[l.data.stats() for l in self.project.get("cloud")], gpu=self.gpu_info.summary())
        self.run("Building report", R.build_pdf, lambda p: self.log(f"Report saved: {p}"), v["out"], rd)

    def about(self):
        QMessageBox.about(self, APP_NAME, f"<h2>{APP_NAME} {__version__}</h2><p>Mine survey software for drone photogrammetry, "
                                          "LiDAR and laser scanners: surfaces, contours, volumes, georeferencing, plans and reports.</p>"
                                          f"<p>Compute: {self.gpu_info.summary()}</p>")
