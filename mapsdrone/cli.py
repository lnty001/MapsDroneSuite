"""Command line interface for batch processing.

Examples
  mapsdrone gpu
  mapsdrone crs --search "Arc 1950"
  mapsdrone gcp control.csv --crs EPSG:20935
  mapsdrone surface points.laz --method kriging --cell 0.5 -o dem.tif
  mapsdrone contours dem.tif --interval 1 --smooth 1.5 -o contours.dxf
  mapsdrone volume dem.tif --toe toe.csv --base triangulated --density 1.8
  mapsdrone lidar scan.laz --ground --denoise --thin 0.1 -o clean.laz
  mapsdrone process images/ out/ --gcp control.csv --quality high --crs EPSG:20935
  mapsdrone simulate sim/        (synthetic drone survey for testing the engine)
  mapsdrone canopy dsm.tif dtm.tif -o chm.tif --trees trees.csv
  mapsdrone terrain dtm.tif slope -o slope.tif          (slope, aspect, curvature, tpi, tri, roughness, flow, wetness, ponding)
  mapsdrone index ortho.tif ExG -o exg.tif
  mapsdrone pit dtm.tif --sectors 12
  mapsdrone demo out/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_points(path, crs=""):
    from .core import lidar
    return lidar.read(path, crs).xyz


def main(argv=None):
    ap = argparse.ArgumentParser("mapsdrone", description="MapsDrone Suite - mine survey processing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gpu", help="show detected compute device")
    c = sub.add_parser("crs"); c.add_argument("--search"); c.add_argument("--describe")
    g = sub.add_parser("gcp"); g.add_argument("file"); g.add_argument("--crs", default="EPSG:20935"); g.add_argument("--source-crs")
    s = sub.add_parser("surface"); s.add_argument("points"); s.add_argument("--method", default="tin", choices=["tin", "tin_cubic", "idw", "kriging"])
    s.add_argument("--cell", type=float); s.add_argument("--crs", default="EPSG:20935"); s.add_argument("--max-edge", type=float)
    s.add_argument("--product", default="dtm", choices=["dtm", "dsm", "surface"]); s.add_argument("-o", "--out", required=True)
    k = sub.add_parser("contours"); k.add_argument("dem"); k.add_argument("--interval", type=float, default=1.0)
    k.add_argument("--major", type=int, default=5); k.add_argument("--smooth", type=float, default=1.0)
    k.add_argument("--line-smoothing", default="chaikin"); k.add_argument("--iterations", type=int, default=3); k.add_argument("-o", "--out", required=True)
    v = sub.add_parser("volume"); v.add_argument("dem"); v.add_argument("--toe"); v.add_argument("--base", default="triangulated")
    v.add_argument("--elevation", type=float); v.add_argument("--base-dem"); v.add_argument("--density", type=float); v.add_argument("--swell", type=float, default=1.0)
    li = sub.add_parser("lidar"); li.add_argument("file"); li.add_argument("--ground", action="store_true"); li.add_argument("--denoise", action="store_true")
    li.add_argument("--thin", type=float); li.add_argument("--slope", type=float, default=0.15); li.add_argument("--crs", default=""); li.add_argument("-o", "--out")
    o = sub.add_parser("process", help="raw drone images -> point cloud, DSM, DTM, true orthophoto (built-in engine)")
    o.add_argument("images"); o.add_argument("out"); o.add_argument("--quality", default="high", choices=["ultra", "high", "medium", "low"])
    o.add_argument("--gcp", help="GCP / check point file (CSV, TXT, XLSX); columns detected automatically")
    o.add_argument("--crs", default="EPSG:20935"); o.add_argument("--gnss-sigma", type=float, help="GNSS horizontal sigma m (default from RTK flag)")
    o.add_argument("--altitude-offset", type=float, default=0.0); o.add_argument("--no-dtm", action="store_true")
    o.add_argument("--dtm-slope", type=float, default=0.6); o.add_argument("--dtm-window", type=float, default=12.0)
    o.add_argument("--ortho-cell", type=float); o.add_argument("--dsm-cell", type=float)
    m = sub.add_parser("simulate", help="write a synthetic drone survey (images with EXIF + GCP file)")
    m.add_argument("out"); m.add_argument("--width", type=float, default=30.0); m.add_argument("--height", type=float, default=25.0)
    ca = sub.add_parser("canopy", help="canopy height model, trees and crowns from a DSM and a DTM")
    ca.add_argument("dsm"); ca.add_argument("dtm"); ca.add_argument("--cell", type=float); ca.add_argument("--min-height", type=float, default=2.0)
    ca.add_argument("--trees", help="write the tree list to this CSV"); ca.add_argument("-o", "--out", required=True)
    t = sub.add_parser("terrain", help="surface analysis map"); t.add_argument("dem")
    t.add_argument("map", choices=["slope", "aspect", "curvature", "tpi", "tri", "roughness", "flow", "wetness", "ponding"])
    t.add_argument("--cell", type=float); t.add_argument("-o", "--out", required=True)
    ix = sub.add_parser("index", help="vegetation, mineral or water index from an orthophoto"); ix.add_argument("ortho"); ix.add_argument("name")
    ix.add_argument("--bands", help="e.g. red=1,green=2,blue=3,nir=4 (detected when left out)"); ix.add_argument("--threshold", type=float)
    ix.add_argument("-o", "--out", required=True)
    pt = sub.add_parser("pit", help="bench, inter-ramp and overall angles all round a pit"); pt.add_argument("dem")
    pt.add_argument("--sectors", type=int, default=12); pt.add_argument("--face-angle", type=float, default=35.0)
    d = sub.add_parser("demo"); d.add_argument("out")
    a = ap.parse_args(argv)

    if a.cmd == "gpu":
        from .core.gpu import detect
        i = detect()
        print(i.summary())
        for n in i.notes:
            print(" -", n)
    elif a.cmd == "crs":
        from .core import crs
        if a.search:
            for code, name in crs.search(a.search):
                print(f"{code:12s} {name}")
        else:
            print(json.dumps(crs.describe(a.describe or crs.DEFAULT_CRS), indent=2, default=str))
    elif a.cmd == "gcp":
        from .core.gcp import load_gcps
        gs = load_gcps(a.file, a.crs, a.source_crs)
        print("Detected columns:", gs.mapping)
        for p in gs.points:
            print(f"{p.name:10s} E={p.easting:.3f} N={p.northing:.3f} Z={p.elevation:.3f}{' (check)' if p.is_check else ''}")
        for w in gs.warnings:
            print("WARNING:", w)
    elif a.cmd == "surface":
        from .core import surface as S
        xyz = _load_points(a.points, a.crs)
        cell = a.cell or S.suggest_cell(xyz)
        if a.product == "dsm":
            g = S.dsm_from_points(xyz, cell, a.crs)
        elif a.product == "dtm" and a.method == "tin" and len(xyz) > 50000:
            g = S.dtm_from_points(xyz, cell, a.crs)
        else:
            g = S.make_surface(xyz, cell, a.method, crs=a.crs, max_edge=a.max_edge)
        (S.write_geotiff if a.out.endswith(".tif") else S.write_ascii_grid)(g, a.out)
        print(json.dumps(g.stats(), indent=2))
    elif a.cmd == "contours":
        from .core import contours as C, surface as S
        g = S.read_geotiff(a.dem)
        cs = C.generate(g, interval=a.interval, major_every=a.major, surface_smoothing=a.smooth,
                        line_smoothing=a.line_smoothing, smoothing_iterations=a.iterations)
        if a.out.endswith(".dxf"):
            C.to_dxf(cs, a.out)
        else:
            Path(a.out).write_text(json.dumps(C.to_geojson(cs)))
        print(json.dumps(cs.report, indent=2))
    elif a.cmd == "volume":
        from .core import surface as S, volume as V
        from .core.gcp import load_gcps
        g = S.read_geotiff(a.dem)
        toe = load_gcps(a.toe, g.crs or "EPSG:20935").xyz if a.toe else None
        if a.base_dem:
            base = S.read_geotiff(a.base_dem)
            r = V.grid_volume(g, base, toe, "Volume", "simpson")
        else:
            f, lbl = V.base_from_toe(g, toe, a.base, a.elevation)
            r = V.grid_volume(g, f, toe, "Volume", "simpson", lbl)
        r.density_t_m3, r.swell_factor = a.density, a.swell
        print(json.dumps(r.as_row(), indent=2, ensure_ascii=False))
    elif a.cmd == "lidar":
        from .core import lidar as L
        pc = L.read(a.file, a.crs)
        if a.thin:
            pc = L.voxel_thin(pc, a.thin)
        if a.denoise:
            pc, n = L.denoise(pc)
            print(f"noise points: {n}")
        if a.ground:
            pc = L.classify_ground(pc, slope=a.slope)
        print(json.dumps(pc.stats(), indent=2))
        if a.out:
            L.write_las(pc, a.out)
    elif a.cmd == "process":
        from .sfm import PhotogrammetryOptions, run_pipeline
        gcps = None
        if a.gcp:
            from .core.gcp import load_gcps
            gcps = load_gcps(a.gcp, a.crs)
        opts = PhotogrammetryOptions(crs=a.crs, quality=a.quality, gnss_sigma_h=a.gnss_sigma,
                                     gnss_sigma_v=None if a.gnss_sigma is None else 2 * a.gnss_sigma,
                                     altitude_offset=a.altitude_offset, dtm=not a.no_dtm, dtm_slope=a.dtm_slope,
                                     dtm_window=a.dtm_window, ortho_cell=a.ortho_cell, dsm_cell=a.dsm_cell)
        res = run_pipeline(a.images, a.out, opts, gcps)
        print(json.dumps(res, indent=2, default=str))
    elif a.cmd == "simulate":
        from .sfm.simulate import simulate_survey
        simulate_survey(a.out, a.width, a.height)
        print(f"Synthetic survey written to {a.out}")
    elif a.cmd == "canopy":
        from .core import canopy as K, surface as S
        chm = K.canopy_height_model(S.read_geotiff(a.dsm), S.read_geotiff(a.dtm), a.cell)
        trees = K.detect_trees(chm, a.min_height)["trees"]
        S.write_geotiff(chm, a.out)
        if a.trees and trees:
            import csv
            with open(a.trees, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(trees[0]))
                w.writeheader()
                w.writerows(trees)
        for r in K.canopy_summary(chm, trees, a.min_height)[0]:
            print(f"{r['Canopy statistic']:45s} {r['Value']:,.2f}")
    elif a.cmd == "terrain":
        from .core import surface as S, terrain as T
        g = S.read_geotiff(a.dem)
        if a.map in ("flow", "wetness", "ponding"):
            out = T.drainage(T.limit_cells(g, a.cell))[{"flow": "catchment_m2"}.get(a.map, a.map)]
        else:
            out = getattr(T, a.map)(T.limit_cells(g, a.cell))
        S.write_geotiff(out, a.out)
        print(json.dumps({"map": out.meta["analysis"], "unit": out.meta["unit"], **out.stats()}, indent=2, ensure_ascii=False))
    elif a.cmd == "index":
        from .core import indices as I, surface as S
        if a.name not in I.INDICES:
            ap.error(f"unknown index {a.name}; choose from {', '.join(I.INDICES)}")
        bands = {k: int(n) for k, n in (q.split("=") for q in a.bands.split(","))} if a.bands else I.guess_bands(a.ortho)
        g = I.compute(a.name, *I.load_bands(a.ortho, bands))
        S.write_geotiff(g, a.out)
        print(json.dumps(I.threshold_area(g, a.threshold), indent=2, ensure_ascii=False))
    elif a.cmd == "pit":
        from .core import mining as M, surface as S
        print(json.dumps(M.pit_sectors(S.read_geotiff(a.dem), a.sectors, face_angle=a.face_angle)["rows"], indent=2, ensure_ascii=False))
    elif a.cmd == "demo":
        run_demo(a.out)
    return 0


def run_demo(out):
    """End-to-end demo: points -> GCP adjustment -> surfaces -> contours -> volumes -> plan -> PDF report."""
    from . import demo
    from .core import contours as C, georef, gpu, plan, report as R, surface as S, volume as V
    from .core.gcp import load_gcps
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    crs = "EPSG:20935"
    xyz = demo.make_points()
    truth = demo.make_gcps(out / "gcps.csv")
    gs = load_gcps(out / "gcps.csv", crs)
    # simulate a model with a small georeferencing error, then adjust it to the GCPs
    rng = np.random.default_rng(5)
    model = truth + [0.08, -0.05, 0.06] + rng.normal(0, 0.015, truth.shape)
    ctrl = [i for i, p in enumerate(gs.points) if not p.is_check]
    chk = [i for i, p in enumerate(gs.points) if p.is_check]
    adj = georef.adjust(model[ctrl], gs.xyz[ctrl], "helmert3d", names=[gs.points[i].name for i in ctrl],
                        check_src=model[chk], check_dst=gs.xyz[chk], check_names=[gs.points[i].name for i in chk])
    dem = S.make_surface(xyz, 0.5, "tin", crs=crs)
    dem.name = "DTM (TIN)"
    krig = S.make_surface(xyz[::6], 1.0, "kriging", crs=crs)
    krig.name = "DTM (Kriging)"
    S.write_geotiff(dem, out / "dtm.tif")
    cs = C.generate(dem, interval=1.0, major_every=5, surface_smoothing=1.5)
    C.to_dxf(cs, out / "contours.dxf")
    toe = demo.stockpile_toe()
    sp = V.stockpile("Stockpile ROM-1", xyz, dem, toe, "triangulated", density=1.8, swell=1.0)
    print(f"Stockpile volume (design cone on flat ground = {np.pi * 25 ** 2 * 9 / 3:,.1f} m³; terrain under pile is undulating):")
    for r in sp["results"]:
        print(f"  {r.method:22s} {r.fill_m3:10,.1f} m³")
    plan.render_plan(out / "surface_plan.png", dem, cs, info=plan.PlanInfo(title="Demo Surface Plan", mine="Demo Mine", crs=crs,
                                                                           surveyor="Mine Surveyor"), gcps=gs, dpi=120)
    rd = R.ReportData(mine="Demo Mine", site="ROM pad", surveyor="Mine Surveyor", crs=crs, gcp_adjustment=adj,
                      surfaces=[dem, krig], contour_sets=[cs], volumes=sp["results"], gpu=gpu.detect().summary(),
                      equipment=["DJI Matrice 350 RTK + Zenmuse P1 (35 mm)", "Trimble R12i GNSS (control)"],
                      flight={"images": 412, "flight_height_m": 80, "gsd_cm": 1.0, "front_overlap_%": 80, "side_overlap_%": 70})
    R.build_pdf(out / "survey_report.pdf", rd)
    print(f"Demo outputs written to {out}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
