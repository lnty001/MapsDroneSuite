"""Mine surface plans: map sheet rendering (PNG/PDF) and CAD export (DXF).

Sheet layout follows common mine survey drafting practice: grid with coordinate
labels, north arrow, scale bar, legend, title block (mine, area, surveyor,
date, CRS, datum, contour interval, scale) and a revision line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import surface as S

PAPER = {"A4": (11.69, 8.27), "A3": (16.54, 11.69), "A2": (23.39, 16.54), "A1": (33.11, 23.39), "A0": (46.81, 33.11)}


@dataclass
class PlanInfo:
    title: str = "Mine Surface Plan"
    mine: str = ""
    area: str = ""
    surveyor: str = ""
    checked_by: str = ""
    date: str = ""
    drawing_no: str = ""
    revision: str = "A"
    crs: str = ""
    notes: list = field(default_factory=list)


def nice_scale(extent_m: float, paper_mm: float) -> int:
    raw = extent_m * 1000 / paper_mm
    for s in (100, 200, 250, 500, 1000, 1250, 2000, 2500, 5000, 10000, 20000, 25000, 50000):
        if s >= raw:
            return s
    return int(np.ceil(raw / 10000) * 10000)


def render_plan(path, grid: S.Grid | None = None, contours=None, ortho=None, ortho_extent=None, features=None,
                gcps=None, info: PlanInfo | None = None, paper="A3", dpi=200, theme="light"):
    """Render a plan sheet to PNG or PDF. features: {layer: [Nx2 arrays]}"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrow, Rectangle
    info = info or PlanInfo()
    W, H = PAPER[paper]
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    ax = fig.add_axes([0.04, 0.06, 0.70, 0.88])
    side = fig.add_axes([0.76, 0.06, 0.22, 0.88])
    side.axis("off")
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.set_autoscale_on(False)
    ext = grid.extent if grid is not None else ortho_extent
    if ortho is not None:
        ax.imshow(ortho, extent=ortho_extent, zorder=0)
    if grid is not None:
        hs = S.hillshade(grid)
        if ortho is None:
            ax.imshow(grid.z, extent=grid.extent, cmap="terrain", alpha=0.85, zorder=0)
            ax.imshow(hs, extent=grid.extent, cmap="gray", alpha=0.35, zorder=1)
    if contours is not None:
        for ln in contours.lines:
            ax.plot(ln.xy[:, 0], ln.xy[:, 1], color="#7a3b0c" if ln.major else "#c07a3c",
                    lw=0.9 if ln.major else 0.4, zorder=3)
            if ln.major and len(ln.xy) > 8:
                m = len(ln.xy) // 2
                a, b = ln.xy[m - 1], ln.xy[m + 1]
                ang = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
                ang = ang + 180 if abs(ang) > 90 else ang
                ax.text(*ln.xy[m], f"{ln.level:g}", fontsize=5, rotation=ang, ha="center", va="center", color="#5a2a05",
                        bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.8), zorder=4)
    colors = {"crest": "#d00000", "toe": "#0050d0", "boundary": "#000000", "road": "#555555", "water": "#0077be",
              "stockpile": "#8b008b"}
    for layer, lines in (features or {}).items():
        for xy in lines:
            xy = np.asarray(xy)
            ax.plot(xy[:, 0], xy[:, 1], color=colors.get(layer, "#222"), lw=1.0,
                    ls="--" if layer == "toe" else "-", zorder=5, label=layer)
    if gcps is not None:
        for p in gcps.points:
            ax.plot(p.easting, p.northing, marker="^", color="#e00" if not p.is_check else "#0a0", ms=6, mec="k", zorder=6)
            ax.annotate(p.name, (p.easting, p.northing), xytext=(4, 4), textcoords="offset points", fontsize=6, zorder=6)
    if ext is not None:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.grid(True, color="#888", lw=0.3, ls=":")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=6)
    for lbl in ax.get_yticklabels():
        lbl.set_rotation(90)
    ax.set_xlabel("Easting (m)", fontsize=7)
    ax.set_ylabel("Northing (m)", fontsize=7)
    # north arrow
    ax.add_patch(FancyArrow(0.95, 0.88, 0, 0.07, width=0.008, transform=ax.transAxes, color="k", zorder=10))
    ax.text(0.95, 0.965, "N", transform=ax.transAxes, ha="center", fontsize=10, weight="bold", zorder=10)
    # scale bar
    if ext is not None:
        span = ext[1] - ext[0]
        bar = 10 ** np.floor(np.log10(span / 4))
        bar *= 5 if span / 4 / bar >= 5 else (2 if span / 4 / bar >= 2 else 1)
        x0, y0 = ext[0] + span * 0.04, ext[2] + (ext[3] - ext[2]) * 0.04
        for i in range(4):
            ax.add_patch(Rectangle((x0 + i * bar / 4, y0), bar / 4, span * 0.008, fc="k" if i % 2 == 0 else "w", ec="k", lw=0.5, zorder=10))
        ax.text(x0, y0 + span * 0.012, "0", fontsize=6, zorder=10)
        ax.text(x0 + bar, y0 + span * 0.012, f"{bar:g} m", fontsize=6, zorder=10)
        scale = nice_scale(span, W * 25.4 * 0.70)
    else:
        scale = 0
    # title block
    from .crs import describe
    crs_d = describe(info.crs or (grid.crs if grid is not None else "EPSG:20935"))
    y = 0.98
    def line(txt, size=8, bold=False, gap=0.03):
        nonlocal y
        side.text(0, y, txt, fontsize=size, weight="bold" if bold else "normal", va="top", wrap=True, transform=side.transAxes)
        y -= gap
    line("MapsDrone Suite", 13, True, 0.04)
    line(info.title, 11, True, 0.04)
    for k, v in (("Mine", info.mine), ("Area", info.area), ("Surveyor", info.surveyor), ("Checked", info.checked_by),
                 ("Date", info.date), ("Drawing", info.drawing_no), ("Revision", info.revision)):
        if v:
            line(f"{k}: {v}")
    y -= 0.01
    line("Coordinate reference system", 8, True)
    line(crs_d["name"], 7, gap=0.025)
    line(f"Datum: {crs_d['datum']}", 7, gap=0.025)
    line(f"Ellipsoid: {crs_d['ellipsoid']}", 7, gap=0.025)
    line(f"Projection: {crs_d['projection']}", 7, gap=0.025)
    if scale:
        line(f"Scale 1:{scale:,} ({paper})", 8, True)
    if contours is not None:
        line(f"Contour interval {contours.interval:g} m, index every {contours.major_every}", 7, gap=0.025)
    if grid is not None:
        st = grid.stats()
        line(f"Surface: {grid.meta.get('method', grid.name)}, cell {grid.cell:g} m", 7, gap=0.025)
        line(f"Elevation range {st.get('min', 0):.2f} - {st.get('max', 0):.2f} m", 7, gap=0.025)
    y -= 0.01
    line("Legend", 8, True)
    for lbl, col, ls in (("Index contour", "#7a3b0c", "-"), ("Intermediate contour", "#c07a3c", "-"), ("Crest", "#d00000", "-"),
                         ("Toe", "#0050d0", "--"), ("Boundary", "#000", "-")):
        side.plot([0, 0.12], [y - 0.008, y - 0.008], color=col, ls=ls, transform=side.transAxes)
        side.text(0.16, y, lbl, fontsize=7, va="top", transform=side.transAxes)
        y -= 0.025
    side.plot([0.04], [y - 0.008], marker="^", color="#e00", mec="k", transform=side.transAxes)
    side.text(0.16, y, "Ground control point", fontsize=7, va="top", transform=side.transAxes)
    y -= 0.025
    for n in info.notes:
        line(n, 6, gap=0.022)
    side.add_patch(Rectangle((-0.03, 0), 1.03, 1, fill=False, lw=1.2, transform=side.transAxes))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def export_dxf(path, contours=None, features=None, gcps=None, spot_heights=None, boundary=None, crs=""):
    import ezdxf
    doc = ezdxf.new("R2010")
    layers = {"CONTOUR_INDEX": 1, "CONTOUR_INTER": 8, "CONTOUR_LABELS": 7, "CREST": 1, "TOE": 5, "BOUNDARY": 7,
              "GCP": 3, "SPOT_HEIGHTS": 2, "STOCKPILE": 6, "ROAD": 9, "WATER": 4}
    for n, c in layers.items():
        doc.layers.add(n, color=c)
    msp = doc.modelspace()
    if contours is not None:
        for ln in contours.lines:
            msp.add_polyline3d([(x, y, ln.level) for x, y in ln.xy], dxfattribs={"layer": "CONTOUR_INDEX" if ln.major else "CONTOUR_INTER"},
                               close=ln.closed)
    for layer, lines in (features or {}).items():
        for xy in lines:
            xy = np.asarray(xy)
            pts = [(p[0], p[1], p[2] if len(p) > 2 else 0) for p in xy]
            msp.add_polyline3d(pts, dxfattribs={"layer": layer.upper()})
    if boundary is not None:
        b = np.asarray(boundary)
        msp.add_lwpolyline(b[:, :2].tolist(), close=True, dxfattribs={"layer": "BOUNDARY"})
    if gcps is not None:
        for p in gcps.points:
            msp.add_point((p.easting, p.northing, p.elevation), dxfattribs={"layer": "GCP"})
            msp.add_text(p.name, dxfattribs={"layer": "GCP", "height": 1.0, "insert": (p.easting + 0.5, p.northing + 0.5, p.elevation)})
    for x, y, z, *_ in (spot_heights or []):
        msp.add_point((x, y, z), dxfattribs={"layer": "SPOT_HEIGHTS"})
        msp.add_text(f"{z:.2f}", dxfattribs={"layer": "SPOT_HEIGHTS", "height": 0.8, "insert": (x + 0.3, y + 0.3, z)})
    doc.header["$INSUNITS"] = 6  # metres
    doc.saveas(path)
    return path
