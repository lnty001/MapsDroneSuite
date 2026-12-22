"""Photogrammetry quality report (PDF) written at the end of every processing run.

Contents: summary, quality checks with pass/warn flags, camera calibration (initial and optimised),
camera layout and image overlap map, GNSS and ground-control residuals with ASPRS 2023 classes,
DSM and orthophoto previews, and processing time per stage.
"""
from __future__ import annotations

import datetime as dt
import io

import numpy as np

from .. import __version__


def _img(fig, width_cm):
    from reportlab.lib.units import cm
    from reportlab.platypus import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    w, h = fig.get_size_inches()
    import matplotlib.pyplot as plt
    plt.close(fig)
    return Image(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def _table(rows, widths, flags=None):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle
    t = Table(rows, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2C4C")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#A9BCD0")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for r, flag in (flags or {}).items():
        col = {"pass": "#1B998B", "warn": "#E9A23B", "fail": "#C0392B"}[flag]
        st += [("TEXTCOLOR", (-1, r), (-1, r), colors.HexColor(col)), ("FONTNAME", (-1, r), (-1, r), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def build_quality_report(path, d: dict):
    """d: dictionary assembled by the pipeline (see pipeline._report_data)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#0F2C4C"), fontSize=14, spaceAfter=4)
    P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=8.5, leading=11)
    st = d["stats"]
    story = []
    story.append(Paragraph("<font color='#C2570C'>MapsDrone Suite</font> &nbsp; Photogrammetry Quality Report",
                           ParagraphStyle("T", parent=H1, fontSize=18)))
    story.append(Paragraph(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} · MapsDrone {__version__} · {st.get('compute', '')}", P))
    story.append(Spacer(1, 0.3 * cm))

    # ---- summary
    cam = st["cameras"][0] if st.get("cameras") else {}
    gsd = st.get("native_gsd_m") or st.get("gsd_m", 0)
    rows = [["Summary", ""],
            ["Images", f"{st.get('registered', 0)} of {st.get('images', 0)} calibrated"],
            ["Camera", f"{cam.get('name', '-')}, {d.get('native_size', '')}"],
            ["Average flying height above ground", f"{d.get('flight_height_m', 0):.1f} m"],
            ["Ground sampling distance (GSD)", f"{gsd * 100:.2f} cm/px"],
            ["Area covered", f"{d.get('area_ha', 0):.2f} ha"],
            ["Coordinate system", d.get("crs_name", st.get("crs", ""))],
            ["Quality setting", st.get("quality", "")],
            ["DSM / orthophoto cell", f"{st.get('dsm_cell_m', 0) * 100:.1f} cm / {st.get('ortho_cell_m', 0) * 100:.1f} cm"],
            ["Dense points", f"{st.get('dense_points', 0):,}"],
            ["Processing time", f"{st.get('seconds', 0) / 60:.1f} min"]]
    story += [_table(rows, [7 * cm, 10 * cm]), Spacer(1, 0.3 * cm)]

    # ---- quality checks
    checks, flags = [["Quality check", "Value", "Status"]], {}

    def add(name, value, flag):
        checks.append([name, value, {"pass": "PASS", "warn": "CHECK", "fail": "FAIL"}[flag]])
        flags[len(checks) - 1] = flag

    frac = st.get("registered", 0) / max(st.get("images", 1), 1)
    add("Images calibrated", f"{frac * 100:.0f}%", "pass" if frac >= 0.95 else "warn" if frac >= 0.8 else "fail")
    rp = st.get("reprojection_rms_px", 9)
    add("Reprojection error (RMS)", f"{rp:.2f} px", "pass" if rp < 1 else "warn" if rp < 2 else "fail")
    g = st.get("gnss_residual_rms_m")
    if g:
        gh = float(np.hypot(g[0], g[1]))
        lim = 0.10 if d.get("rtk") else 5.0
        add("Camera GNSS residual (horizontal RMS)", f"{gh:.3f} m", "pass" if gh < lim else "warn")
    if st.get("gnss_along_track_offset_m") is not None:
        add("GNSS timing offset corrected", f"{st['gnss_along_track_offset_m']:+.2f} m along track", "pass")
    gc = st.get("gcp") or {}
    if gc.get("check"):
        c = gc["check"]
        add("Check points RMSE horizontal", f"{c['rmse_h'] * 100:.1f} cm (ASPRS {c.get('asprs_h_class_cm', '-')} cm class)",
            "pass" if c["rmse_h"] < 3 * gsd else "warn")
        add("Check points RMSE vertical", f"{c.get('rmse_v', 0) * 100:.1f} cm (ASPRS {c.get('asprs_v_class_cm', '-')} cm class)",
            "pass" if c.get("rmse_v", 0) < 5 * gsd else "warn")
    elif gc.get("measured", 0) == 0:
        add("Ground control", "no GCPs used: absolute accuracy follows the drone GNSS", "warn")
    fill = st.get("dsm_fill_pct", 0)
    add("DSM completeness (covered area)", f"{fill:.1f}%", "pass" if fill > 85 else "warn")
    ncc = st.get("dense_median_ncc", 0)
    add("Dense matching score (median NCC)", f"{ncc:.2f}", "pass" if ncc > 0.6 else "warn")
    story += [Paragraph("Quality checks", H1), _table(checks, [7 * cm, 7.5 * cm, 2.5 * cm], flags), PageBreak()]

    # ---- camera layout and overlap
    cov = d.get("coverage")
    if cov is not None:
        fig, ax = plt.subplots(figsize=(7, 5.4))
        ext = d["coverage_extent"]
        im = ax.imshow(np.where(cov > 0, cov, np.nan), extent=ext, cmap="RdYlGn", vmin=0, vmax=max(9, np.nanmax(cov)))
        cc = d.get("camera_xy")
        if cc is not None:
            ax.plot(cc[:, 0], cc[:, 1], "-", color="#334", lw=0.4)
            ax.plot(cc[:, 0], cc[:, 1], "o", ms=2.5, color="#0F2C4C")
        plt.colorbar(im, ax=ax, label="number of overlapping photos", shrink=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=7)
        ax.set_title("Camera positions and image overlap (5+ photos is good)", fontsize=10)
        story += [Paragraph("Image overlap", H1), _img(fig, 16)]

    # ---- calibration
    if st.get("cameras"):
        story.append(Paragraph("Camera calibration (self-calibrated in the bundle adjustment)", H1))
        init = d.get("cameras_initial") or [{}] * len(st["cameras"])
        for c0, c in zip(init, st["cameras"]):
            rows = [["Parameter", "Initial (EXIF / database)", "Optimised"]]
            for k in ("f", "cx", "cy"):
                rows.append([k + " (px)", f"{c0.get(k, float('nan')):.2f}", f"{c[k]:.2f}"])
            for j, k in enumerate(("k1", "k2", "k3")):
                rows.append([k, f"{(c0.get('k') or [0, 0, 0])[j]:+.5f}", f"{c['k'][j]:+.5f}"])
            for j, k in enumerate(("p1", "p2")):
                rows.append([k, f"{(c0.get('p') or [0, 0])[j]:+.6f}", f"{c['p'][j]:+.6f}"])
            story += [Paragraph(c.get("name", ""), P), _table(rows, [5 * cm, 6 * cm, 6 * cm]), Spacer(1, 0.2 * cm)]

    # ---- georeferencing
    story.append(Paragraph("Georeferencing", H1))
    if g:
        story.append(Paragraph(f"Camera positions versus drone GNSS (RMS): E {g[0]:.3f} m, N {g[1]:.3f} m, Z {g[2]:.3f} m.", P))
    for kind in ("control", "check"):
        if gc.get(f"{kind}_names"):
            rows = [["Point", "dE (m)", "dN (m)", "dZ (m)"]]
            for n, r in zip(gc[f"{kind}_names"], gc[f"{kind}_residuals"]):
                rows.append([n] + [f"{v:+.3f}" for v in r])
            s = gc[kind]
            rows.append(["RMSE", f"{s.get('rmse_e', 0):.3f}", f"{s.get('rmse_n', 0):.3f}", f"{s.get('rmse_v', 0):.3f}"])
            story += [Spacer(1, 0.2 * cm), Paragraph(("Control points (used in the adjustment)" if kind == "control"
                                                       else "Check points (independent, ASPRS 2023)"), P),
                      _table(rows, [4 * cm, 4 * cm, 4 * cm, 4 * cm])]
    story.append(PageBreak())

    # ---- previews
    prev = []
    if d.get("ortho_preview") is not None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(d["ortho_preview"], extent=d["preview_extent"])
        ax.set_title("Orthophoto", fontsize=10)
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=6)
        prev.append(_img(fig, 13))
    if d.get("dsm_preview") is not None:
        z = d["dsm_preview"]
        fig, ax = plt.subplots(figsize=(7, 6))
        from matplotlib.colors import LightSource
        ls = LightSource(315, 45)
        zz = np.where(np.isfinite(z), z, np.nanmin(z))
        rgb = ls.shade(zz, plt.get_cmap("terrain"), vert_exag=2, blend_mode="soft")
        rgb[~np.isfinite(z)] = 1
        ax.imshow(rgb, extent=d["preview_extent"])
        sm = plt.cm.ScalarMappable(cmap="terrain", norm=plt.Normalize(np.nanmin(z), np.nanmax(z)))
        plt.colorbar(sm, ax=ax, label="elevation (m)", shrink=0.8)
        ax.set_title("Digital surface model (DSM)", fontsize=10)
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=6)
        prev.append(_img(fig, 13))
    if prev:
        story += [Paragraph("Products", H1)] + prev

    # ---- timing
    times = d.get("stage_times") or []
    if times:
        rows = [["Processing stage", "Time"]] + [[n, f"{t / 60:.1f} min" if t >= 60 else f"{t:.0f} s"] for n, t in times]
        story += [KeepTogether([Paragraph("Processing time", H1), _table(rows, [10 * cm, 4 * cm])])]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(1.5 * cm, 1 * cm, "MapsDrone Suite - photogrammetry quality report")
        canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.4 * cm,
                            bottomMargin=1.6 * cm, title="Photogrammetry quality report")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return path
