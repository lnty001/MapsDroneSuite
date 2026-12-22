"""Detailed survey report (PDF) benchmarked against international standards.

Standards referenced in the report:
* ASPRS Positional Accuracy Standards for Digital Geospatial Data, Edition 2 (2023)
* FGDC-STD-007.3-1998 National Standard for Spatial Data Accuracy (NSSDA, 95% confidence)
* ISO 19157-1:2023 Geographic information - Data quality
* ISO 19111:2019 Referencing by coordinates (CRS description)
* ISO 17123 (instrument field procedures) for control survey equipment checks
* USGS Lidar Base Specification (point density, classification, QL levels)
"""
from __future__ import annotations

import datetime as dt
import io
from dataclasses import dataclass, field

import numpy as np

from .. import __version__


@dataclass
class ReportData:
    title: str = "Drone & Scanner Survey Report"
    mine: str = ""
    site: str = ""
    client: str = ""
    surveyor: str = ""
    registration: str = ""
    survey_date: str = ""
    crs: str = "EPSG:20935"
    vertical_datum: str = "Orthometric heights (local mine datum / national levelling network)"
    equipment: list = field(default_factory=list)       # e.g. ["DJI M300 RTK + Zenmuse P1", "Leica RTC360"]
    flight: dict = field(default_factory=dict)
    gcp_adjustment: object = None                       # georef.AdjustmentResult
    surfaces: list = field(default_factory=list)        # Grid objects
    contour_sets: list = field(default_factory=list)
    volumes: list = field(default_factory=list)         # VolumeResult
    analyses: list = field(default_factory=list)        # {"title", "rows", "note"} tables
    maps: list = field(default_factory=list)            # analysis Grids (slope, canopy height, indices...)
    lidar: list = field(default_factory=list)           # PointCloud stats dicts
    figures: list = field(default_factory=list)         # (caption, PNG bytes or path)
    gpu: str = ""
    notes: list = field(default_factory=list)


def _table(data, col_widths=None, header_bg="#0B2545"):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4ED")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#8DA9C4")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ]))
    return t


def _fig_to_image(fig, width_cm=16):
    from reportlab.lib.units import cm
    from reportlab.platypus import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    buf.seek(0)
    w, h = fig.get_size_inches()
    return Image(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def surface_figure(grid, contours=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .surface import hillshade
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid.z, extent=grid.extent, cmap="terrain")
    ax.imshow(hillshade(grid), extent=grid.extent, cmap="gray", alpha=0.35)
    if contours is not None:
        for ln in contours.lines:
            ax.plot(ln.xy[:, 0], ln.xy[:, 1], color="#5a2a05" if ln.major else "#a0602a", lw=0.8 if ln.major else 0.35)
    fig.colorbar(im, ax=ax, label="Elevation (m)", shrink=0.8)
    ax.set_title(grid.meta.get("method", grid.name))
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal")
    return fig


def analysis_figure(grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = grid.meta
    fig, ax = plt.subplots(figsize=(7, 5))
    step = max(1, max(grid.shape) // 1500)
    im = ax.imshow(grid.z[::step, ::step], extent=grid.extent, cmap=m.get("cmap"), vmin=m.get("vmin"), vmax=m.get("vmax"))
    fig.colorbar(im, ax=ax, label=m.get("unit", ""), shrink=0.8)
    ax.set_title(m.get("analysis", grid.name), fontsize=10)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal")
    return fig


def _analysis_table(a, head, small, limit=30):
    """One results table; long lists (trees, ponds) are cut and say so."""
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph
    rows = a["rows"]
    if not rows:
        return []
    cell = ParagraphStyle("cell", parent=small, fontSize=7, leading=8.5, textColor="#111111")
    hdr = ParagraphStyle("hdr", parent=cell, textColor="#FFFFFF", fontName="Helvetica-Bold")
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace("≥", "&gt;=")
    txt = lambda v: "-" if v is None else f"{v:,.2f}" if isinstance(v, float) else esc(v)
    cols = list(rows[0])
    data = [[Paragraph(esc(c), hdr) for c in cols]] + [[Paragraph(txt(r.get(c)), cell) for c in cols] for r in rows[:limit]]
    width = 17.5 if len(cols) > 2 else 13
    out = [Paragraph(esc(a["title"]), head), _table(data, [width / len(cols) * cm] * len(cols))]
    notes = ([a["note"]] if a.get("note") else []) + ([f"First {limit} of {len(rows)} rows; export the results table for all of them."] if len(rows) > limit else [])
    return out + [Paragraph(esc(n), small) for n in notes]


def residual_figure(adj):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = adj.residuals
    fig, axes = plt.subplots(1, 2 if r.shape[1] > 2 else 1, figsize=(9, 3.6))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    ax.bar(range(len(r)), np.hypot(r[:, 0], r[:, 1]) * 100, color=["#13315C" if u else "#C1121F" for u in adj.used])
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels(adj.names, rotation=90, fontsize=6)
    ax.set_ylabel("Horizontal residual (cm)")
    ax.set_title("Horizontal residuals (red = rejected)")
    if r.shape[1] > 2:
        axes[1].bar(range(len(r)), r[:, 2] * 100, color="#2A9D8F")
        axes[1].axhline(0, color="k", lw=0.5)
        axes[1].set_xticks(range(len(r)))
        axes[1].set_xticklabels(adj.names, rotation=90, fontsize=6)
        axes[1].set_ylabel("Vertical residual (cm)")
        axes[1].set_title("Vertical residuals")
    fig.tight_layout()
    return fig


def build_pdf(path, rd: ReportData):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    from .crs import describe

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#0B2545"), fontSize=15, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#13315C"), fontSize=11.5)
    P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=P, fontSize=7.5, textColor=colors.HexColor("#444"))
    story = []
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    # cover
    story += [Spacer(1, 3 * cm), Paragraph("MapsDrone Suite", ParagraphStyle("brand", parent=H1, fontSize=26, textColor=colors.HexColor("#F4A261"))),
              Paragraph(rd.title, ParagraphStyle("t", parent=H1, fontSize=20)), Spacer(1, 0.6 * cm)]
    cover = [["Item", "Detail"], ["Mine / operation", rd.mine or "-"], ["Site / area", rd.site or "-"], ["Client", rd.client or "-"],
             ["Surveyor", rd.surveyor or "-"], ["Registration no.", rd.registration or "-"], ["Survey date", rd.survey_date or "-"],
             ["Coordinate system", describe(rd.crs)["name"]], ["Report generated", now], ["Software", f"MapsDrone Suite {__version__}"],
             ["Compute device", rd.gpu or "-"]]
    story += [_table(cover, [5 * cm, 11 * cm]), PageBreak()]

    # 1 CRS
    story.append(Paragraph("1. Coordinate reference system (ISO 19111)", H1))
    d = describe(rd.crs)
    rows = [["Parameter", "Value"]] + [[k.replace("param:", ""), f"{v:.9g}" if isinstance(v, float) else str(v)]
                                       for k, v in d.items() if v not in (None, "")]
    rows.append(["Vertical datum", rd.vertical_datum])
    story += [_table(rows, [6 * cm, 10 * cm]), Spacer(1, 0.3 * cm)]
    if "Arc 1950" in d.get("name", ""):
        story.append(Paragraph(
            "Arc 1950 is the classical geodetic datum of Zimbabwe, Zambia, Botswana and Malawi, on the Clarke 1880 (Arc) "
            "ellipsoid. GNSS (WGS 84 / ITRF) observations were transformed to Arc 1950 with the PROJ transformation "
            "pipeline shown below; where a site calibration (localisation) to mine control is used, its residuals are "
            "reported in Section 3.", P))
    # 2 Acquisition
    story.append(Paragraph("2. Data acquisition", H1))
    if rd.equipment:
        story.append(_table([["Equipment"]] + [[e] for e in rd.equipment], [16 * cm]))
    if rd.flight:
        f = rd.flight
        rows = [["Flight parameter", "Value"]] + [[k.replace("_", " "), str(v)] for k, v in f.items()]
        story += [Spacer(1, 0.2 * cm), _table(rows, [6 * cm, 10 * cm])]
    for i, l in enumerate(rd.lidar):
        rows = [["LiDAR / scan parameter", "Value"]] + [[k, str(v)] for k, v in l.items()]
        story += [Spacer(1, 0.2 * cm), Paragraph(f"Point cloud {i + 1}", H2), _table(rows, [6 * cm, 10 * cm])]
        dens = l.get("density_pts_m2", 0)
        ql = "QL0/QL1 density (>= 8 pts/m²)" if dens >= 8 else "QL2 density (>= 2 pts/m²)" if dens >= 2 else "below QL2 density"
        story.append(Paragraph(f"USGS Lidar Base Specification density class: <b>{ql}</b> (aggregate nominal pulse density {dens:.1f} pts/m²).", small))

    # 3 Accuracy
    story.append(Paragraph("3. Ground control and positional accuracy", H1))
    adj = rd.gcp_adjustment
    if adj is not None:
        s = adj.stats
        story.append(Paragraph(
            f"Transformation model: <b>{adj.model}</b>. Points used: {int(adj.used.sum())} of {len(adj.used)} "
            f"(automatic blunder rejection at 3σ). Degrees of freedom: {s.get('dof', '-')}.", P))
        rows = [["Name", "dE (m)", "dN (m)", "dH (m)"] + (["dZ (m)"] if adj.residuals.shape[1] > 2 else []) + ["Status"]]
        for n, r, u in zip(adj.names, adj.residuals, adj.used):
            row = [n, f"{r[0]:+.3f}", f"{r[1]:+.3f}", f"{np.hypot(r[0], r[1]):.3f}"]
            if len(r) > 2:
                row.append(f"{r[2]:+.3f}")
            rows.append(row + ["used" if u else "REJECTED"])
        story += [_table(rows), Spacer(1, 0.3 * cm)]
        acc = [["Statistic (ASPRS 2023 Ed.2 / NSSDA)", "Control", "Check points"]]
        cp = s.get("checkpoints", {})
        def fmt(dct, k, mult=1, unit=" m"):
            v = dct.get(k)
            return "-" if v is None else f"{v * mult:.3f}{unit}"
        for label, key in (("RMSE Easting", "rmse_e"), ("RMSE Northing", "rmse_n"), ("RMSE Horizontal (RMSE_H)", "rmse_h"),
                           ("RMSE Vertical (RMSE_V)", "rmse_v"), ("RMSE 3D", "rmse_3d"), ("Mean vertical error (bias)", "mean_v"),
                           ("NSSDA horizontal accuracy @95%", "nssda_h95"), ("NSSDA vertical accuracy @95%", "nssda_v95")):
            acc.append([label, fmt(s, key), fmt(cp, key)])
        acc.append(["ASPRS horizontal accuracy class", f"{s.get('asprs_h_class_cm', '-')} cm", f"{cp.get('asprs_h_class_cm', '-')} cm" if cp else "-"])
        acc.append(["ASPRS vertical accuracy class", f"{s.get('asprs_v_class_cm', '-')} cm", f"{cp.get('asprs_v_class_cm', '-')} cm" if cp else "-"])
        story += [_table(acc, [8 * cm, 4 * cm, 4 * cm]), Spacer(1, 0.2 * cm)]
        n_cp = cp.get("n", 0)
        story.append(Paragraph(
            "Accuracy is reported as RMSE per ASPRS Positional Accuracy Standards, Edition 2 (2023), which names accuracy "
            "classes by RMSE (e.g. '5-cm class'). NSSDA 95% values (FGDC-STD-007.3-1998) are given for legacy specifications. "
            + ("Check points were withheld from the adjustment and give the independent accuracy assessment. "
               if n_cp else "<b>No independent check points were supplied</b>; ASPRS 2023 requires independent check points "
               "(at least 30 for a full assessment) for a formal accuracy statement. ")
            + ("" if n_cp >= 30 else f"{n_cp} check points used; ASPRS 2023 recommends at least 30 for statistically robust reporting. "), P))
        story.append(_fig_to_image(residual_figure(adj)))
    else:
        story.append(Paragraph("No ground control adjustment was performed for this survey.", P))

    # 4 Surfaces
    if rd.surfaces:
        story += [PageBreak(), Paragraph("4. Surface models (DEM / DSM / DTM)", H1)]
        rows = [["Surface", "Method", "Cell (m)", "Min (m)", "Max (m)", "Mean (m)", "Area (m²)"]]
        for g in rd.surfaces:
            st = g.stats()
            rows.append([g.name, str(g.meta.get("method", "-")), f"{g.cell:g}", f"{st.get('min', 0):.3f}", f"{st.get('max', 0):.3f}",
                         f"{st.get('mean', 0):.3f}", f"{st.get('area_m2', 0):,.1f}"])
        story.append(_table(rows))
        for g in rd.surfaces:
            if "variogram" in g.meta:
                vg = g.meta["variogram"]
                story.append(Paragraph(f"Kriging variogram ({g.name}): {vg['model']} model, nugget {vg['nugget']:.4g}, "
                                       f"sill {vg['sill']:.4g}, range {vg['range']:.2f} m (weighted least squares fit).", small))
        for i, g in enumerate(rd.surfaces[:3]):
            cs = rd.contour_sets[i] if i < len(rd.contour_sets) else None
            story.append(_fig_to_image(surface_figure(g, cs), 15))

    # 5 Contours
    if rd.contour_sets:
        story.append(Paragraph("5. Contours - generation and quality control", H1))
        rows = [["Set", "Interval (m)", "Index every", "Lines", "Length (m)", "Spikes removed", "Fragments removed", "Crossings"]]
        for i, cs in enumerate(rd.contour_sets):
            r = cs.report
            rows.append([str(i + 1), f"{cs.interval:g}", str(cs.major_every), str(len(cs.lines)), f"{cs.total_length():,.0f}",
                         str(r.get("spike_cells_removed", 0)), str(r.get("fragments_removed", 0)), str(r.get("crossings_after", "-"))])
        story.append(_table(rows))
        story.append(Paragraph("Contours were traced by marching squares on the conditioned surface, cleaned (spike "
                               "vertices, fragments, Douglas-Peucker) and smoothed with topology protection: any line "
                               "that would cross a neighbouring contour has its smoothing reduced until the set is "
                               "crossing-free. The crossings column must be 0.", small))

    # 6 Volumes
    if rd.volumes:
        story += [PageBreak(), Paragraph("6. Volumes", H1)]
        rows = [["Name", "Method", "Base", "Fill (m³)", "Cut (m³)", "Net (m³)", "Area 2D (m²)", "Tonnes"]]
        for v in rd.volumes:
            rows.append([v.name, v.method, v.base[:28], f"{v.fill_m3:,.1f}", f"{v.cut_m3:,.1f}", f"{v.net_m3:,.1f}",
                         f"{v.area_2d_m2:,.1f}", "-" if v.tonnes is None else f"{v.tonnes:,.1f}"])
        story.append(_table(rows))
        names = sorted({v.name for v in rd.volumes})
        cmp_rows = [["Name", "Methods", "Spread (%)", "Vertical uncertainty (± m³)"]]
        rmse_v = (adj.stats.get("checkpoints", {}).get("rmse_v") or adj.stats.get("rmse_v")) if adj is not None else None
        for n in names:
            vs = [v for v in rd.volumes if v.name == n]
            f = np.array([v.fill_m3 for v in vs])
            spread = (f.max() - f.min()) / max(f.mean(), 1e-9) * 100
            unc = f"{vs[0].area_2d_m2 * rmse_v:,.1f}" if rmse_v else "-"
            cmp_rows.append([n, str(len(vs)), f"{spread:.2f}", unc])
        story += [Spacer(1, 0.2 * cm), _table(cmp_rows)]
        story.append(Paragraph("Volumes are computed by the exact TIN prism method (triangles split along the base intersection) "
                               "and cross-checked by grid methods (Simpson composite and cell average). A spread under 1% "
                               "between methods indicates a well-sampled surface. Uncertainty is the systematic bound "
                               "(2D area × RMSE_V). Tonnage = volume × in-situ density ÷ swell factor.", small))

    # 7 Analyses
    if rd.analyses or rd.maps:
        story += [PageBreak(), Paragraph("7. Surface analysis, canopy and mine indices", H1)]
        for a in rd.analyses:
            story += _analysis_table(a, H2, small)
        for g in rd.maps[:8]:
            story += [Spacer(1, 0.2 * cm), _fig_to_image(analysis_figure(g), 13)]
        story.append(Paragraph("Slope and bench angles are measured geometry, not a stability assessment. Image indices are relative "
                               "values from uncalibrated imagery; mineral indices guide sampling and are not assay results.", small))

    # 8 QA / standards
    story += [Paragraph("8. Quality assurance and standards", H1)]
    stds = ["ASPRS Positional Accuracy Standards for Digital Geospatial Data, Edition 2 (2023)",
            "FGDC-STD-007.3-1998 Geospatial Positioning Accuracy Standards, Part 3: NSSDA",
            "ISO 19157-1:2023 Geographic information - Data quality",
            "ISO 19111:2019 Geographic information - Referencing by coordinates",
            "USGS Lidar Base Specification (point density and classification)",
            "ASPRS LAS 1.4 specification (point classification codes)"]
    story.append(_table([["Standard / reference"]] + [[s] for s in stds], [16 * cm]))
    for n in rd.notes:
        story.append(Paragraph(n, P))
    story += [Spacer(1, 1.2 * cm), Paragraph("Surveyor: ____________________________    Signature: ________________    Date: ____________", P),
              Spacer(1, 0.5 * cm), Paragraph("Checked by: __________________________    Signature: ________________    Date: ____________", P)]

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#0B2545"))
        canvas.rect(0, A4[1] - 0.9 * cm, A4[0], 0.9 * cm, fill=1, stroke=0)
        canvas.setFillColor(colors.HexColor("#F4A261"))
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(1.5 * cm, A4[1] - 0.6 * cm, "MapsDrone Suite")
        canvas.setFillColor(colors.white)
        canvas.drawRightString(A4[0] - 1.5 * cm, A4[1] - 0.6 * cm, f"{rd.mine} {rd.site}".strip())
        canvas.setFillColor(colors.HexColor("#444"))
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(1.5 * cm, 1 * cm, f"{rd.title} - generated {now}")
        canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title=rd.title, author=rd.surveyor or "MapsDrone Suite")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return path
