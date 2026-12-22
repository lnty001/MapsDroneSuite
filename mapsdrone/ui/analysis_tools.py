"""Ribbon tabs and actions for surface analysis, canopy modelling and mine / image indices (mixed into MainWindow)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QMessageBox, QVBoxLayout, QWidget

from .. import APP_NAME
from .icons import PALETTE as C
from .theme import THEMES
from .widgets import ParamDialog

DRAW = "Draw on the map…"
WHOLE = "Whole survey"


class SectionView(QWidget):
    """Chart tab for sections and long-sections."""

    def __init__(self, theme):
        super().__init__()
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        self.theme = theme
        self.fig = Figure(dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(NavigationToolbar2QT(self.canvas, self))
        v.addWidget(self.canvas, 1)
        self.last = None
        self.message("Sections, bench profiles and road grades are drawn here. Start from the Analysis or Mine Indices tab.")

    def set_theme(self, theme):
        self.theme = theme
        self.last() if self.last else None

    def message(self, text):
        self.fig.clear()
        self.fig.set_facecolor(self.theme["canvas"])
        self.fig.text(0.5, 0.5, text, ha="center", va="center", color=self.theme["muted"], fontsize=10)
        self.last = lambda: self.message(text)
        self.canvas.draw_idle()

    def _axes(self, n=1, ratios=None):
        self.fig.clear()
        self.fig.set_facecolor(self.theme["canvas"])
        axs = self.fig.subplots(n, 1, sharex=True, squeeze=False, height_ratios=ratios or [1] * n)[:, 0]
        for a in axs:
            a.set_facecolor(self.theme["canvas"])
            a.tick_params(colors=self.theme["muted"], labelsize=8)
            a.grid(True, color=self.theme["border"], lw=0.5)
            a.ticklabel_format(useOffset=False, style="plain")
            for lab in (a.xaxis.label, a.yaxis.label, a.title):
                lab.set_color(self.theme["text"])
            for s in a.spines.values():
                s.set_color(self.theme["border"])
        axs[-1].set_xlabel("Chainage (m)")
        return axs

    def _finish(self, ax):
        ax.legend(fontsize=8, facecolor=self.theme["canvas"], edgecolor=self.theme["border"], labelcolor=self.theme["text"], loc="best")
        w, h = self.fig.get_size_inches()                 # fixed margins, so labels fit in a small window too
        self.fig.subplots_adjust(left=min(0.8 / w, 0.3), right=0.98, top=1 - min(0.35 / h, 0.3), bottom=min(0.5 / h, 0.3), hspace=0.12)
        self.canvas.draw_idle()

    COLOURS = ("#2EC4B6", "#F4A261", "#B388FF", "#FF8FA3", "#4EA8DE", "#E9C46A")

    def section(self, title, chainage, heights: dict, walls=(), level=None):
        self.last = lambda: self.section(title, chainage, heights, walls, level)
        ax, = self._axes()
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Elevation (m)")
        for (name, z), col in zip(heights.items(), self.COLOURS * 9):
            ax.plot(chainage, z, color=col, lw=1.6, label=name)
        for w in walls:
            for b in w["benches"]:
                ax.plot([b["toe_ch"], b["crest_ch"]], [b["toe_z"], b["crest_z"]], color="#FF4D4D", lw=2.4)
                ax.annotate(f"{b['face_angle']:.0f}°", ((b["toe_ch"] + b["crest_ch"]) / 2, (b["toe_z"] + b["crest_z"]) / 2), xytext=(9, 0),
                            textcoords="offset points", color=self.theme["text"], fontsize=8, va="center")
            lo, hi = w["benches"][0], w["benches"][-1]
            ax.plot([w["toe_ch"], w["crest_ch"]], [lo["toe_z"], hi["crest_z"]], color="#FFD166", lw=1.2, ls="--",
                    label=f"Overall slope {w['overall_angle']:.1f}°")
        if level is not None:
            ax.axhline(level, color="#4DA3FF", lw=1.2, ls="--", label=f"Water level {level:g} m")
        self._finish(ax)

    def road(self, title, r, max_grade):
        self.last = lambda: self.road(title, r, max_grade)
        a, b = self._axes(2, [3, 2])
        a.set_title(title, fontsize=11)
        a.set_ylabel("Elevation (m)")
        a.plot(r["chainage"], r["z"], color="#2EC4B6", lw=1.6, label="Road level")
        a.legend(fontsize=8, facecolor=self.theme["canvas"], edgecolor=self.theme["border"], labelcolor=self.theme["text"])
        b.set_ylabel("Grade (%)")
        b.plot(r["chainage"], r["grade"], color="#F4A261", lw=1.4, label="Grade")
        b.fill_between(r["chainage"], r["grade"], 0, where=np.abs(r["grade"]) > max_grade, color="#FF4D4D", alpha=0.5, label=f"Over {max_grade:g}%")
        for s in (-1, 1):
            b.axhline(s * max_grade, color="#FF4D4D", lw=0.8, ls="--")
        self._finish(b)


class AnalysisTools:
    # ================================================================ ribbon
    def _build_analysis_ribbon(self, R):
        p = R.page("Analysis")
        g = R.group(p, "Terrain")
        g.add("Slope", "⦟", C["surface"], lambda: self.terrain_map("slope"), "Slope in degrees or percent, with area by slope class")
        g.add("Aspect", "✥", C["surface"], lambda: self.terrain_map("aspect"), "Direction each face looks towards")
        g.add("Curvature", "⌒", C["surface"], lambda: self.terrain_map("curvature"), "Convex and concave ground: crests, toes, gullies")
        g.add("Position\n(TPI)", "▲", C["surface"], lambda: self.terrain_map("tpi"), "Height above or below the surrounding ground")
        g.add("Roughness", "∿", C["surface"], lambda: self.terrain_map("rough"), "Ruggedness (TRI) or vector roughness (VRM)")
        g = R.group(p, "Water")
        g.add("Drainage", "⑂", C["contour"], self.drainage_map, "Flow paths, catchment areas and wetness")
        g.add("Ponding", "◍", C["contour"], self.ponding_map, "Where water collects: area, depth, volume, spill level")
        g.add("Catchment", "◔", C["contour"], self.catchment_map, "Area draining to a point you click")
        g.add("Flood\nlevel", "≋", C["contour"], self.flood_map, "Flooded area, depth and volume at a water level")
        g = R.group(p, "Section & view")
        g.add("Section", "#profile", C["vector"], self.section_chart, "Section through one or several surfaces along a line")
        g.add("Viewshed", "◉", C["vector"], self.viewshed_map, "Ground visible from a point you click")
        g = R.group(p, "Draw")
        g.add("Line", "╱", C["view"], lambda: self.draw_feature("line"), "Draw a line on the map and keep it as a layer")
        g.add("Area", "▱", C["view"], lambda: self.draw_feature("boundary"), "Draw an area on the map; also usable as a stockpile toe")

        p = R.page("Canopy")
        g = R.group(p, "Canopy height")
        g.add("Canopy\nmodel", "#tree", C["georef"], self.canopy_model, "Canopy height model: DSM minus DTM")
        g.add("Trees &\ncrowns", "#tree", C["georef"], self.canopy_trees, "Count trees; height, crown diameter and position of each")
        g.add("Canopy\nstatistics", "Σ", C["georef"], self.canopy_stats, "Cover, heights, trees per hectare, canopy volume")
        g = R.group(p, "Monitoring")
        g.add("Canopy\nchange", "⇅", C["georef"], self.canopy_change, "Clearing and regrowth between two canopy models")
        g.add("Classify\ncloud", "#cloud", C["georef"], self.canopy_classify, "Low, medium and high vegetation classes (ASPRS 3, 4, 5)")

        p = R.page("Mine Indices")
        g = R.group(p, "Slope geometry")
        g.add("Bench\nsection", "#bench", C["volume"], self.bench_section, "Face, inter-ramp and overall angles, bench heights, berm widths")
        g.add("Pit\nsectors", "✳", C["volume"], self.pit_sectors, "Wall angles all round the pit by azimuth")
        g.add("Design\nconformance", "✓", C["volume"], self.design_conformance, "As-built against design: under- and over-digging")
        g = R.group(p, "Mining")
        g.add("Stripping\nratio", "#ratio", C["volume"], self.stripping_ratio, "From ground, pit, ore roof and ore floor surfaces")
        g.add("Ratios\ncalculator", "Σ", C["volume"], self.ratio_calculator, "Stripping and break-even ratio, powder factor, truck loads")
        g.add("Haul road\ngrade", "⟋", C["volume"], self.haul_road, "Gradient along a road and the stretches over the limit")
        g.add("Freeboard", "≋", C["volume"], self.freeboard, "Lowest crest point of a dam or tailings wall against water level")
        g = R.group(p, "Image indices")
        g.add("Vegetation", "❀", C["georef"], lambda: self.image_index("Vegetation"), "ExG, GLI, VARI, NGRDI; NDVI family with a near-infrared band")
        g.add("Iron &\nminerals", "◆", C["photo"], lambda: self.image_index("Minerals"), "Iron oxide, redness, brightness; clay and ferrous iron with SWIR bands")
        g.add("Water\n(NDWI)", "≈", C["contour"], lambda: self.image_index("Water"), "Open water; needs a near-infrared band")

    # ================================================================ helpers
    def _dems(self):
        return [l for l in self.project.get("surface") if not l.data.meta.get("cmap")]

    def _need_dem(self, title, n=1):
        d = self._dems()
        if len(d) < n:
            QMessageBox.information(self, APP_NAME, f"{title} needs {n} elevation surface{'s' if n > 1 else ''} (DSM, DTM or TIN); {len(d)} loaded.")
            return None
        return d

    def _pick_dem(self, title):
        d = self._need_dem(title)
        if not d:
            return None
        cur = self.layers.currentItem()
        sel = cur and next((l for l in d if l.name == cur.data(0, 0x0100)), None)
        if sel or len(d) == 1:
            return sel or d[0]
        v = ParamDialog.ask(self, title, [("l", "Surface", d[-1].name, [x.name for x in d])])
        return next(x for x in d if x.name == v["l"]) if v else None

    @staticmethod
    def _guess(layers, *words, default=-1):
        return next((l.name for w in words for l in layers if w in l.name.lower()), layers[default].name)

    def _vector_lines(self, closed=False):
        keys = ("boundary", "stockpile", "catchment", "crown") if closed else None
        out = {}
        for l in self.project.get("vector"):
            for k, ls in l.data.items():
                if (keys is None and k not in ("crown", "stream")) or (keys and k in keys and k != "crown"):
                    for i, xy in enumerate(ls[:200]):
                        out[f"{l.name}: {k} {i + 1}"] = np.asarray(xy, float)
        return out

    def _line_spec(self, label):
        return ("line", label, DRAW, [DRAW] + list(self._vector_lines()))

    def _area_spec(self):
        return ("area", "Area", WHOLE, [WHOLE, DRAW] + list(self._vector_lines(closed=True)))

    def _with_line(self, choice, go, feature="section", name="Section line"):
        if choice != DRAW:
            return go(self._vector_lines()[choice])
        self._digitise("line", lambda xy: (self.add_overlay(name, "vector", {feature: [xy]}), go(xy)))

    def _with_area(self, choice, go):
        if choice == WHOLE:
            return go(None)
        if choice != DRAW:
            return go(self._vector_lines(closed=True)[choice])
        self._digitise("polygon", lambda xy: (self.add_overlay("Area", "vector", {"boundary": [xy]}), go(xy)))

    def _digitise(self, mode, done):
        self.views.setCurrentWidget(self.map)
        self.map.digitise(mode, done)

    def draw_feature(self, key):
        self._digitise("line" if key == "line" else "polygon", lambda xy: self.add_overlay("Line" if key == "line" else "Area", "vector", {key: [xy]}))

    def add_overlay(self, name, kind, data, source=""):
        """Add a derived layer but leave the user's selected layer selected."""
        cur = self.layers.currentItem()
        lyr = self.add_layer(name, kind, data, source)
        if cur is not None:
            self.layers.setCurrentItem(cur)
        return lyr

    def record(self, title, rows, note=""):
        """Show rows in Results and keep them for the PDF report."""
        self.show_table(rows, title)
        self.project.analyses = [a for a in self.project.analyses if a["title"] != title] + [{"title": title, "rows": rows, "note": note}]
        self.mark_dirty()

    @staticmethod
    def _pairs(d):
        return [{"Item": k, "Value": v} for k, v in d.items()]

    # ================================================================ TERRAIN
    def terrain_map(self, kind):
        titles = {"slope": "Slope", "aspect": "Aspect", "curvature": "Curvature", "tpi": "Topographic position", "rough": "Roughness"}
        l = self._pick_dem(titles[kind])
        if not l:
            return
        from ..core import terrain as T
        spec = [("cell", "Analysis cell (m)", l.data.cell, "float", "Larger cells ignore small detail and noise")]
        spec += {"slope": [("unit", "Unit", "degrees", ["degrees", "percent"])], "aspect": [],
                 "curvature": [("kind", "Type", "profile", ["profile", "plan"]), ("smooth", "Smoothing (cells)", 1.0, "float")],
                 "tpi": [("radius", "Neighbourhood radius (m)", 10.0, "float")],
                 "rough": [("m", "Measure", "Ruggedness (TRI)", ["Ruggedness (TRI)", "Vector roughness (VRM)"])]}[kind]
        v = ParamDialog.ask(self, titles[kind], spec)
        if not v:
            return

        def work():
            g = T.limit_cells(l.data, v["cell"])
            g.name = l.name
            if kind == "slope":
                return T.slope(g, v["unit"]), T.slope_table(g)
            if kind == "aspect":
                return T.aspect(g), None
            if kind == "curvature":
                return T.curvature(g, v["kind"], max(v["smooth"], 0)), None
            if kind == "tpi":
                return T.tpi(g, v["radius"]), None
            return (T.tri(g) if "TRI" in v["m"] else T.roughness(g)), None

        def done(res):
            g, rows = res
            self.add_overlay(g.name, "surface", g)
            self.log(f"{titles[kind]} calculated on {g.cell:g} m cells")
            if rows:
                self.record(f"Slope classes - {l.name}", rows)
        self.run(titles[kind], work, done)

    def slope_map(self):
        self.terrain_map("slope")

    # ================================================================ WATER
    def _drain(self, l, threshold, done):
        from ..core import terrain as T
        self.run("Drainage analysis", T.drainage, done, l.data, threshold)

    def drainage_map(self):
        l = self._pick_dem("Drainage")
        v = l and ParamDialog.ask(self, "Drainage", [
            ("area", "Start a channel at catchment (m²)", 1000.0, "float", "Smaller values draw more, finer channels"),
            ("map", "Map to show", "Flow accumulation", ["Flow accumulation", "Wetness index", "Channels only"])])
        if not v:
            return

        def done(d):
            if v["map"] != "Channels only":
                g = d["accumulation" if v["map"].startswith("Flow") else "wetness"]
                self.add_overlay(f"{v['map']} {l.name}", "surface", g)
            self.add_overlay(f"Channels {l.name}", "vector", {"stream": d["streams"]})
            length = sum(float(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1).sum()) for s in d["streams"])
            self.record(f"Drainage - {l.name}", self._pairs({
                "Channel lines": len(d["streams"]), "Channel length (m)": length, "Largest catchment (m²)": float(np.nanmax(d["catchment_m2"].z)),
                "Cell used (m)": d["cell_m"]}))
        self._drain(l, v["area"], done)

    def ponding_map(self):
        l = self._pick_dem("Ponding")
        v = l and ParamDialog.ask(self, "Ponding", [("d", "Ignore ponds shallower than (m)", 0.05, "float"), ("a", "Ignore ponds smaller than (m²)", 5.0, "float")],
                                  "Shows closed hollows full to their spill level. Rainfall, seepage and pumping are not modelled.")
        if not v:
            return
        from ..core import terrain as T

        def done(d):
            rows = T.pond_table(d["ponding"], d["grid"], v["d"], v["a"])
            if not rows:
                self.log("No ponds larger than the limits")
                return
            self.add_overlay(f"Ponding {l.name}", "surface", d["ponding"])
            self.record(f"Ponding - {l.name}", rows)
        self._drain(l, 1000.0, done)

    def catchment_map(self):
        l = self._pick_dem("Catchment")
        if not l:
            return
        from ..core import terrain as T
        from ..core.vectorize import mask_to_polygons

        def picked(xy):
            def work():
                d = T.drainage(l.data)
                mask, area = T.catchment(d, *xy[0])
                polys = mask_to_polygons(mask, d["grid"], min_area=0, smooth=False)
                return [np.asarray(p.exterior.coords) for p in polys], area

            def done(r):
                self.add_overlay("Catchment", "vector", {"catchment": r[0]})
                self.record("Catchment", self._pairs({"Outlet E": float(xy[0][0]), "Outlet N": float(xy[0][1]), "Catchment area (m²)": r[1],
                                                      "Catchment area (ha)": r[1] / 1e4}))
            self.run("Catchment", work, done)
        self._digitise("point", picked)

    def flood_map(self):
        l = self._pick_dem("Flood level")
        v = l and ParamDialog.ask(self, "Flood level", [
            ("z", "Water level (m)", float(np.nanpercentile(l.data.z, 10)), "float"),
            ("mode", "Flood", "Everything below the level", ["Everything below the level", "Only from a point I click"])])
        if not v:
            return
        from ..core import terrain as T

        def go(xy=None):
            def work():
                return T.flood(T.limit_cells(l.data), v["z"], None if xy is None else tuple(xy[0]))

            def done(r):
                self.add_overlay(f"Flood {v['z']:g} m", "surface", r[0])
                self.record(f"Flood to {v['z']:g} m - {l.name}", self._pairs(r[1]))
            self.run("Flood level", work, done)
        go() if v["mode"].startswith("Every") else self._digitise("point", go)

    # ================================================================ SECTION / VIEW
    def section_chart(self):
        d = self._need_dem("Section")
        if not d:
            return
        v = ParamDialog.ask(self, "Section", [("which", "Surfaces", "All elevation surfaces", ["All elevation surfaces"] + [x.name for x in d]),
                                              self._line_spec("Section line"), ("step", "Point spacing (m, 0 = cell)", 0.0, "float")])
        if not v:
            return
        from dataclasses import replace
        from ..core import terrain as T
        use = [replace(x.data, name=x.name) for x in d if v["which"] in ("All elevation surfaces", x.name)]

        def go(xy):
            p = T.profile(use, xy, v["step"] or None)
            rows = [{"Surface": n, **T.profile_stats(p["chainage"], z)} for n, z in p["z"].items() if np.isfinite(z).sum() > 1]
            if not rows:
                self.error("The section line does not cross the surface")
                return
            self.section_view.section("Section", p["chainage"], p["z"])
            self.views.setCurrentWidget(self.section_view)
            self.record("Section", rows)
        self._with_line(v["line"], go)

    def viewshed_map(self):
        l = self._pick_dem("Viewshed")
        v = l and ParamDialog.ask(self, "Viewshed", [("h", "Observer height above ground (m)", 1.7, "float"), ("t", "Target height (m)", 0.0, "float"),
                                                     ("r", "Maximum distance (m, 0 = all)", 0.0, "float")], "Then click the observer position on the map.")
        if not v:
            return
        from ..core import terrain as T

        def picked(xy):
            def done(r):
                self.add_overlay("Viewshed", "surface", r[0])
                self.record("Viewshed", self._pairs(r[1]))
            self.run("Viewshed", T.viewshed, done, l.data, xy[0][0], xy[0][1], v["h"], v["t"], v["r"] or None)
        self._digitise("point", picked)

    # ================================================================ CANOPY
    def _chms(self):
        return [l for l in self.project.get("surface") if l.data.meta.get("product") == "CHM"]

    def _pick_chm(self, title):
        c = self._chms()
        if not c:
            QMessageBox.information(self, APP_NAME, f"{title} needs a canopy model. Run Canopy ▸ Canopy model first.")
            return None
        if len(c) == 1:
            return c[0]
        v = ParamDialog.ask(self, title, [("l", "Canopy model", c[-1].name, [x.name for x in c])])
        return next(x for x in c if x.name == v["l"]) if v else None

    def canopy_model(self):
        d = self._need_dem("Canopy model", 2)
        if not d:
            return
        names = [x.name for x in d]
        ortho = next((l for l in reversed(self.project.layers) if l.kind == "ortho"), None)
        spec = [("dsm", "Surface with vegetation (DSM)", self._guess(d, "dsm"), names), ("dtm", "Bare ground (DTM)", self._guess(d, "dtm", "ground", default=0), names),
                ("cell", "Cell (m, 0 = DSM cell)", 0.0, "float", "0.25 - 0.5 m suits most trees"), ("max", "Ignore heights above (m)", 60.0, "float")]
        if ortho:
            spec += [("mask", "Keep green areas only (orthophoto)", True, "bool", "Leaves out buildings, plant and stockpiles; turn off in the dry season"),
                     ("green", "Greenness limit (ExG)", 0.05, "float")]
        v = ParamDialog.ask(self, "Canopy height model", spec, "Canopy height = DSM - DTM. Photos cannot see the ground under closed canopy, so LiDAR "
                                                               "gives a better DTM there.")
        if not v:
            return
        if v["dsm"] == v["dtm"]:
            self.error("Choose two different surfaces for the DSM and the DTM")
            return
        from ..core import canopy as K, indices as I
        dsm, dtm = self.layer_by_name(v["dsm"]).data, self.layer_by_name(v["dtm"]).data

        def work():
            veg = I.compute("ExG", *self._bands_of(ortho, None)) if v.get("mask") else None
            return K.canopy_height_model(dsm, dtm, v["cell"] or None, v["max"], vegetation=veg, veg_threshold=v.get("green", 0.05))

        def done(g):
            self.add_overlay("Canopy height", "surface", g)
            stats, classes = K.canopy_summary(g)
            self.record("Canopy height classes", classes)
            self.record("Canopy statistics", stats)
            if g.meta["below_ground_share"] > 0.05:
                self.log(f"WARNING: the DSM is more than 0.3 m below the DTM on {g.meta['below_ground_share']:.0%} of the area. "
                         "Check that the two surfaces are in the right order and on the same datum.")
        self.run("Canopy height model", work, done)

    def canopy_trees(self):
        l = self._pick_chm("Trees & crowns")
        v = l and ParamDialog.ask(self, "Trees & crowns", [
            ("h", "Smallest tree (m)", 2.0, "float"), ("a", "Search window: base (m)", 1.2, "float", "Larger = fewer trees, less splitting of wide crowns"),
            ("b", "Search window: per metre of height", 0.16, "float"), ("s", "Smoothing (m)", 0.3, "float"), ("c", "Widest crown (m)", 20.0, "float")],
            "Counts are best checked against a small plot counted on the ground; then adjust the search window.")
        if not v:
            return
        from ..core import canopy as K
        from ..core.terrain import sample_grid

        def done(r):
            if not r["trees"]:
                self.log("No trees above the smallest tree height")
                return
            self.add_overlay("Tree crowns", "vector", {"crown": r["crowns"]})
            dem = self._dems()
            if dem:
                ground = sample_grid(self.layer_by_name(self._guess(dem, "dtm", "ground", default=0)).data, r["tops"][:, 0], r["tops"][:, 1])
                ok = np.isfinite(ground)
                self.add_overlay("Tree tops", "points", np.column_stack([r["tops"][ok, :2], ground[ok] + r["tops"][ok, 2]]))
            self.record("Canopy statistics", K.canopy_summary(l.data, r["trees"], v["h"])[0])
            l.data.meta["trees"] = r["trees"]
            self.record("Trees", r["trees"])
        self.run("Finding trees", K.detect_trees, done, l.data, v["h"], v["a"], v["b"], v["s"], v["c"])

    def canopy_stats(self):
        l = self._pick_chm("Canopy statistics")
        v = l and ParamDialog.ask(self, "Canopy statistics", [("h", "Count as canopy from (m)", 2.0, "float"), self._area_spec()])
        if not v:
            return
        from ..core import canopy as K
        self._with_area(v["area"], lambda xy: self.run("Canopy statistics", K.canopy_summary, lambda r: (
            self.record("Canopy height classes", r[1]), self.record("Canopy statistics", r[0])), l.data, l.data.meta.get("trees"), v["h"], xy))

    def canopy_change(self):
        c = self._chms()
        if len(c) < 2:
            QMessageBox.information(self, APP_NAME, "Canopy change needs two canopy models, one from each survey.")
            return
        names = [x.name for x in c]
        v = ParamDialog.ask(self, "Canopy change", [("new", "Later survey", names[-1], names), ("old", "Earlier survey", names[0], names),
                                                    ("h", "Count as canopy from (m)", 2.0, "float")])
        if not v:
            return
        from ..core import canopy as K
        self.run("Canopy change", K.change, lambda r: (self.add_overlay("Canopy change", "surface", r[0]), self.record("Canopy change", r[1])),
                 self.layer_by_name(v["new"]).data, self.layer_by_name(v["old"]).data, v["h"])

    def canopy_classify(self):
        l = self.pick("cloud")
        d = l and self._need_dem("Classify cloud")
        v = d and ParamDialog.ask(self, "Vegetation classes", [("dtm", "Bare ground (DTM)", self._guess(d, "dtm", "ground", default=0), [x.name for x in d]),
                                                               ("lo", "Low from (m)", 0.3, "float"), ("me", "Medium from (m)", 0.5, "float"), ("hi", "High from (m)", 2.0, "float")],
                                  "Ground, buildings, water and noise keep their class. Unclassified plant and stockpiles will be counted as vegetation.")
        if not v:
            return
        from ..core import canopy as K

        def done(pc):
            l.data = pc
            self.mark_dirty()
            self.redraw()
            self.show_table(self._pairs(pc.stats()["classes"]), "Vegetation classified")
        self.run("Classifying vegetation", K.classify_vegetation, done, l.data, self.layer_by_name(v["dtm"]).data, v["lo"], v["me"], v["hi"])

    # ================================================================ MINE FIGURES
    GEOMETRY = [("face", "A face is steeper than (°)", 35.0, "float"), ("minh", "Smallest face height (m)", 2.0, "float"),
                ("ramp", "Berms this wide are ramps (m)", 15.0, "float")]
    LIMITS = [("lface", "Design: steepest face (°, 0 = no check)", 0.0, "float"), ("lover", "Design: steepest overall slope (°, 0 = no check)", 0.0, "float"),
              ("lheight", "Design: highest bench (m, 0 = no check)", 0.0, "float"), ("lberm", "Design: narrowest berm (m, 0 = no check)", 0.0, "float")]

    @staticmethod
    def _geometry_args(v):
        return {"face_angle": v["face"], "min_face_height": v["minh"], "ramp_width": v["ramp"], "max_berm": max(60.0, 3 * v["ramp"]),
                "limits": {"face": v["lface"], "overall": v["lover"], "height": v["lheight"], "berm": v["lberm"]}}

    def bench_section(self):
        l = self._pick_dem("Bench section")
        v = l and ParamDialog.ask(self, "Bench section", [self._line_spec("Section line")] + self.GEOMETRY + self.LIMITS,
                                  "Draw the line straight up or down the wall. These are measured angles, not a stability assessment.")
        if not v:
            return
        from ..core import mining as M

        def go(xy):
            def done(s):
                self.section_view.section(f"Bench section - {l.name}", s["profile"]["chainage"], {l.name: next(iter(s["profile"]["z"].values()))}, s["walls"])
                self.views.setCurrentWidget(self.section_view)
                if s["rows"]:
                    self.record(f"Bench section - {l.name}", s["rows"])
                else:
                    self.log("WARNING: no faces found on this line. Lower the face angle or the smallest face height.")
            self.run("Bench section", M.slope_section, done, l.data, xy, **self._geometry_args(v))
        self._with_line(v["line"], go)

    def pit_sectors(self):
        l = self._pick_dem("Pit sectors")
        v = l and ParamDialog.ask(self, "Pit sectors", [("n", "Number of sections", 12, "int"),
                                                        ("c", "Pit centre", "Lowest part of the surface", ["Lowest part of the surface", "I will click it"])]
                                  + self.GEOMETRY + self.LIMITS, "Sections run from the pit floor outwards. Measured angles, not a stability assessment.")
        if not v:
            return
        from ..core import mining as M

        def go(xy=None):
            def done(r):
                if r["lines"]:
                    self.add_overlay("Pit sections", "vector", {"section": r["lines"]})
                self.record(f"Pit sectors - {l.name}", r["rows"])
            self.run("Pit sectors", M.pit_sectors, done, l.data, max(v["n"], 1), None if xy is None else tuple(xy[0]), **self._geometry_args(v))
        go() if v["c"].startswith("Lowest") else self._digitise("point", go)

    def design_conformance(self):
        d = self._need_dem("Design conformance", 2)
        if not d:
            return
        names = [x.name for x in d]
        v = ParamDialog.ask(self, "Design conformance", [("a", "As-built surface", names[-1], names), ("d", "Design surface", self._guess(d, "design", default=0), names),
                                                         ("t", "Tolerance (± m)", 0.5, "float"), self._area_spec()])
        if not v:
            return
        from ..core import mining as M
        self._with_area(v["area"], lambda xy: self.run("Design conformance", M.conformance, lambda r: (
            self.add_overlay("Conformance", "surface", r[0]), self.record("Design conformance", r[1])),
            self.layer_by_name(v["a"]).data, self.layer_by_name(v["d"]).data, v["t"], xy))

    def stripping_ratio(self):
        d = self._dems()
        if len(d) < 4:
            QMessageBox.information(self, APP_NAME, "Stripping ratio from surfaces needs four: original ground, pit, ore roof and ore floor. "
                                                    "If you already have tonnages, use Ratios calculator.")
            return
        names = [x.name for x in d]
        v = ParamDialog.ask(self, "Stripping ratio", [
            ("topo", "Original ground", self._guess(d, "topo", "original", "dtm", default=0), names), ("pit", "Pit (mined or design)", self._guess(d, "pit"), names),
            ("roof", "Ore roof (hangingwall)", self._guess(d, "roof", "hanging"), names), ("floor", "Ore floor (footwall)", self._guess(d, "floor", "footwall"), names),
            ("od", "Ore density (t/m³)", 2.7, "float"), ("wd", "Waste density (t/m³)", 2.5, "float"), self._area_spec()],
            "Everything between the ground and the pit is mined; the part between roof and floor is ore.")
        if not v:
            return
        from ..core import mining as M
        s = [self.layer_by_name(v[k]).data for k in ("topo", "pit", "roof", "floor")]
        self._with_area(v["area"], lambda xy: self.run("Stripping ratio", M.stripping_ratio, lambda r: self.record("Stripping ratio", self._pairs(r)),
                                                       *s, v["od"], v["wd"], xy))

    def ratio_calculator(self):
        v = ParamDialog.ask(self, "Ratios calculator", [
            ("ore_t", "Ore (t)", 0.0, "float"), ("od", "Ore density (t/m³)", 2.7, "float"), ("waste_m3", "Waste (bank m³)", 0.0, "float"),
            ("waste_density", "Waste density (t/m³)", 2.5, "float"), ("swell", "Swell factor", 1.3, "float"),
            ("value_per_t", "Recovered value per t ore (0 = skip)", 0.0, "float"), ("ore_cost_per_t", "Cost per t ore, without stripping", 0.0, "float"),
            ("waste_cost_per_t", "Stripping cost per t waste", 0.0, "float"), ("explosive_kg", "Explosive used (kg, 0 = skip)", 0.0, "float"),
            ("payload_t", "Truck payload (t, 0 = skip)", 0.0, "float")])
        if not v:
            return
        from ..core import mining as M
        od = v.pop("od")
        try:
            self.record("Mining ratios", self._pairs(M.ratio_figures(ore_m3=v["ore_t"] / od if od > 0 else None, **v)))
        except ValueError as exc:
            self.error(str(exc))

    def haul_road(self):
        l = self._pick_dem("Haul road grade")
        v = l and ParamDialog.ask(self, "Haul road grade", [self._line_spec("Road centreline"), ("g", "Steepest allowed grade (%)", 10.0, "float"),
                                                            ("w", "Measure over (m)", 10.0, "float", "About one truck length")])
        if not v:
            return
        from ..core import mining as M

        def go(xy):
            def done(r):
                self.section_view.road(f"Haul road - {l.name}", r, v["g"])
                self.views.setCurrentWidget(self.section_view)
                if r["steep_lines"]:
                    self.add_overlay("Steep road", "vector", {"steep": r["steep_lines"]})
                if r["steep"]:
                    self.record("Haul road - stretches over the limit", r["steep"])
                self.record("Haul road grade", self._pairs(r["summary"]))
            self.run("Haul road grade", M.haul_road, done, l.data, xy, v["g"], v["w"])
        self._with_line(v["line"], go, "road", "Haul road")

    def freeboard(self):
        l = self._pick_dem("Freeboard")
        v = l and ParamDialog.ask(self, "Freeboard", [self._line_spec("Crest line"), ("z", "Water / pond level (m)", float(np.nanmean(l.data.z)), "float"),
                                                      ("r", "Required freeboard (m)", 1.0, "float"), ("s", "Look for the crest within (m)", 3.0, "float")])
        if not v:
            return
        from ..core import mining as M

        def go(xy):
            def done(r):
                self.section_view.section(f"Crest level - {l.name}", r["chainage"], {"Crest": r["crest"]}, level=v["z"])
                self.views.setCurrentWidget(self.section_view)
                self.record("Freeboard", self._pairs(r["summary"]))
            self.run("Freeboard", M.freeboard, done, l.data, xy, v["z"], v["r"], v["s"])
        self._with_line(v["line"], go, "crest", "Dam crest")

    # ================================================================ IMAGE INDICES
    def _bands_of(self, layer, bands):
        """Full image from disk when it is still there, otherwise the preview held in the project."""
        from ..core import indices as I
        path = layer.data.get("path")
        if path and Path(path).is_file():
            return I.load_bands(path, bands or I.guess_bands(path))
        return I.from_rgb(layer.data["rgb"], layer.data["extent"])

    def image_index(self, group):
        l = self.pick("ortho")
        if not l:
            return
        from ..core import indices as I
        path = l.data.get("path")
        bands = I.guess_bands(path) if path and Path(path).is_file() else {"red": 1, "green": 2, "blue": 3}
        items = [i for i in I.INDICES.values() if i.group == group]
        label = {f"{i.key} - {i.name}" + ("" if set(i.bands) <= set(bands) else f"  (needs {', '.join(b for b in i.bands if b not in bands)})"): i for i in items}
        first = next((k for k, i in label.items() if set(i.bands) <= set(bands)), next(iter(label)))
        v = ParamDialog.ask(self, f"{group} index", [
            ("ix", "Index", first, list(label)), ("bands", "Image bands", ", ".join(f"{k}={n}" for k, n in bands.items()), "str",
                                                  "Band numbers in the image; names: " + ", ".join(I.BANDS)),
            ("auto", "Find the threshold automatically", True, "bool"), ("t", "Threshold, if not automatic", 0.0, "float"), self._area_spec()],
            "Values are relative within one survey. Mineral indices show where to sample; they are not assays.")
        if not v:
            return
        ix = label[v["ix"]]
        try:
            chosen = {k.strip().lower(): int(n) for k, n in (s.split("=") for s in v["bands"].split(",") if s.strip())}
        except ValueError:
            self.error("Write the bands like this: red=1, green=2, blue=3, nir=4")
            return
        missing = [b for b in ix.bands if b not in chosen]
        if missing:
            self.error(f"{ix.name} needs a {' and '.join(missing)} band, which this image does not have. A normal RGB camera does not record it.")
            return

        def go(xy):
            def work():
                b, frame = self._bands_of(l, {k: chosen[k] for k in ix.bands})
                g = I.compute(ix.key, b, frame)
                g.crs = g.crs or self.crs
                return g, I.threshold_area(g, None if v["auto"] else v["t"], xy)

            def done(r):
                self.add_overlay(f"{ix.key} {l.name}", "surface", r[0])
                self.record(f"{ix.name} - {l.name}", self._pairs(r[1]), ix.use)
            self.run(ix.name, work, done)
        self._with_area(v["area"], go)

    # ================================================================ drawing
    def _colour_bar(self, layer):
        ax = self.map.ax
        im = getattr(self, "_analysis_image", None)
        t = THEMES[self.theme_name]
        cax = ax.inset_axes([0.975, 0.04, 0.014, 0.36], zorder=20)
        cb = self.map.fig.colorbar(im, cax=cax)
        cax.yaxis.set_ticks_position("left")
        cax.tick_params(colors=t["text"], labelsize=8)
        cax.set_title(f"{layer.data.meta.get('analysis', layer.name)}\n{layer.data.meta.get('unit', '')}".strip(), fontsize=8, color=t["text"], loc="right")
        for lab in [*cax.get_yticklabels(), cax.title]:
            lab.set_bbox(dict(facecolor=t["canvas"], edgecolor="none", alpha=0.75, pad=1.5))
        cb.outline.set_edgecolor(t["border"])
