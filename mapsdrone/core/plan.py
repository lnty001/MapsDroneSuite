"""Mine surface plans: map sheet rendering (PNG/PDF) and CAD export (DXF).

Sheet layout follows international drafting practice (ISO 5457 / ISO 7200 style):
map frame with coordinate grid, north arrow in the top-right corner, legend in the
bottom-left corner, title block in the bottom-right corner (mine, area, surveyor,
checked, date, drawing no., revision, scale), and the coordinate reference system,
datum, scale bar and notes in the panel between legend and title block.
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
    from matplotlib.patches import Rectangle
    info = info or PlanInfo()
    W, H = PAPER[paper]
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    # sheet: border, map frame on top, information strip along the bottom
    M, STRIP = 0.02, 0.21
    ax = fig.add_axes([M + 0.035, M + STRIP + 0.035, 1 - 2 * M - 0.05, 1 - 2 * M - STRIP - 0.05])
    def panel(x, w):
        a_ = fig.add_axes([x, M, w, STRIP])
        a_.set_xlim(0, 1)
        a_.set_ylim(0, 1)
        a_.set_xticks([])
        a_.set_yticks([])
        a_.set_autoscale_on(False)
        for sp in a_.spines.values():
            sp.set_linewidth(1.0)
        return a_
    inner = 1 - 2 * M
    leg_ax = panel(M, inner * 0.30)                      # bottom-left: legend
    mid_ax = panel(M + inner * 0.30, inner * 0.30)       # centre: CRS, scale, notes
    tb_ax = panel(M + inner * 0.60, inner * 0.40)        # bottom-right: title block
    fig.add_artist(Rectangle((M, M), inner, inner, fill=False, lw=1.6, transform=fig.transFigure))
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
              "stockpile": "#8b008b", "crown": "#2e7d32", "stream": "#1e88e5", "catchment": "#00838f", "section": "#c2185b", "steep": "#ff0000"}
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
    ax.apply_aspect()
    pos = ax.get_position()
    # north arrow: top-right corner of the map frame (grid north)
    na = fig.add_axes([pos.x1 - 0.055, pos.y1 - 0.11, 0.045, 0.10])
    na.axis("off")
    na.set_xlim(-1, 1)
    na.set_ylim(-1, 1.4)
    na.add_patch(plt.Polygon([[0, 1], [-0.45, -0.7], [0, -0.3]], fc="k", ec="k", lw=0.8))
    na.add_patch(plt.Polygon([[0, 1], [0.45, -0.7], [0, -0.3]], fc="w", ec="k", lw=0.8))
    na.text(0, 1.08, "N", ha="center", va="bottom", fontsize=12, weight="bold")
    na.patch.set_alpha(0)
    # scale
    from .crs import describe
    crs_d = describe(info.crs or (grid.crs if grid is not None else "EPSG:20935"))
    scale = 0
    bar = 0.0
    if ext is not None:
        span = ext[1] - ext[0]
        scale = nice_scale(span, W * 25.4 * pos.width)
        bar = 10 ** np.floor(np.log10(span / 4))
        bar *= 5 if span / 4 / bar >= 5 else (2 if span / 4 / bar >= 2 else 1)

    def txt(a_, x, y, t, size=7, bold=False, **kw):
        a_.text(x, y, t, fontsize=size, weight="bold" if bold else "normal", va="top", transform=a_.transAxes, **kw)

    # ---- legend (bottom-left)
    txt(leg_ax, 0.04, 0.95, "LEGEND", 9, True)
    items = [("line", "Index contour", "#7a3b0c", "-", 1.2), ("line", "Intermediate contour", "#c07a3c", "-", 0.6)]
    present = set((features or {}).keys())
    for key, lbl, col, ls in (("crest", "Crest", "#d00000", "-"), ("toe", "Toe", "#0050d0", "--"), ("boundary", "Boundary", "#000000", "-"),
                              ("road", "Road", "#555555", "-"), ("water", "Water", "#0077be", "-"), ("stockpile", "Stockpile", "#8b008b", "-"), ("crown", "Tree crown", "#2e7d32", "-"),
                              ("stream", "Drainage channel", "#1e88e5", "-"), ("catchment", "Catchment", "#00838f", "-"),
                              ("section", "Section line", "#c2185b", "-"), ("steep", "Road over grade limit", "#ff0000", "-")):
        if key in present or key in ("crest", "toe", "boundary"):
            items.append(("line", lbl, col, ls, 1.0))
    if gcps is not None:
        items.append(("mark", "Ground control point", "#e00000", "^", 6))
        if any(p.is_check for p in gcps.points):
            items.append(("mark", "Check point", "#00a000", "^", 6))
    ncol = 2 if len(items) > 6 else 1
    rows = int(np.ceil(len(items) / ncol))
    dy = min(0.11, 0.78 / max(rows, 1))
    for i, (kind, lbl, col, sty, size) in enumerate(items):
        cx = 0.04 + (i // rows) * 0.5
        cy = 0.80 - (i % rows) * dy
        if kind == "line":
            leg_ax.plot([cx, cx + 0.10], [cy - 0.03, cy - 0.03], color=col, ls=sty, lw=size, transform=leg_ax.transAxes)
        else:
            leg_ax.plot([cx + 0.05], [cy - 0.03], marker=sty, color=col, mec="k", ms=size, transform=leg_ax.transAxes)
        txt(leg_ax, cx + 0.13, cy, lbl, 6.5)

    # ---- centre panel: CRS, scale bar, notes
    txt(mid_ax, 0.04, 0.95, "COORDINATE REFERENCE SYSTEM", 7.5, True)
    yy = 0.83
    for t in (crs_d["name"], f"Datum: {crs_d['datum']}", f"Ellipsoid: {crs_d['ellipsoid']}", f"Projection: {crs_d['projection']}",
              "Heights: metres above datum"):
        txt(mid_ax, 0.04, yy, t, 6.2)
        yy -= 0.085
    if contours is not None:
        txt(mid_ax, 0.04, yy, f"Contour interval {contours.interval:g} m, index every {contours.major_every}", 6.2)
        yy -= 0.085
    if grid is not None:
        st = grid.stats()
        txt(mid_ax, 0.04, yy, f"Surface: {grid.meta.get('method', grid.name)}, cell {grid.cell:g} m; "
                              f"Z {st.get('min', 0):.2f} to {st.get('max', 0):.2f} m", 6.2)
        yy -= 0.085
    for n in info.notes[:2]:
        txt(mid_ax, 0.04, yy, n, 5.8)
        yy -= 0.075
    if bar:
        # graphic scale bar drawn at true sheet scale
        bw = bar / (ext[1] - ext[0]) * pos.width / (inner * 0.30)
        bw = min(bw, 0.8)
        for i in range(4):
            mid_ax.add_patch(Rectangle((0.06 + i * bw / 4, 0.07), bw / 4, 0.045, fc="k" if i % 2 == 0 else "w", ec="k", lw=0.5,
                                       transform=mid_ax.transAxes))
        mid_ax.text(0.06, 0.13, "0", fontsize=6, ha="center", transform=mid_ax.transAxes)
        mid_ax.text(0.06 + bw, 0.13, f"{bar:g} m", fontsize=6, ha="center", transform=mid_ax.transAxes)

    # ---- title block (bottom-right)
    tb_ax.axhline(0.70, color="k", lw=0.8)
    tb_ax.axhline(0.22, color="k", lw=0.8)
    tb_ax.axvline(0.5, ymin=0.22, ymax=0.70, color="k", lw=0.6)
    txt(tb_ax, 0.03, 0.95, "MapsDrone Suite", 8, True, color="#1f4e79")
    txt(tb_ax, 0.03, 0.85, info.title, 12, True)
    txt(tb_ax, 0.97, 0.95, info.mine or "", 8, True, ha="right")
    fields_l = [("Mine", info.mine), ("Area", info.area), ("Surveyed by", info.surveyor), ("Checked by", info.checked_by)]
    fields_r = [("Date", info.date), ("Drawing no.", info.drawing_no), ("Revision", info.revision),
                ("Scale", f"1:{scale:,} ({paper})" if scale else "")]
    for col_x, flds in ((0.03, fields_l), (0.53, fields_r)):
        yy = 0.64
        for k, v in flds:
            txt(tb_ax, col_x, yy, f"{k}:", 6.2, True)
            txt(tb_ax, col_x + 0.17, yy, str(v or "-"), 6.5)
            yy -= 0.105
    txt(tb_ax, 0.03, 0.17, f"Coordinates: {crs_d['name']}", 6)
    txt(tb_ax, 0.03, 0.09, "All dimensions in metres. Do not scale from reproductions.", 5.6, color="#444")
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
