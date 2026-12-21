"""End-to-end photogrammetry pipeline: raw drone images -> point cloud, DSM, DTM, true orthophoto."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..core import gpu
from ..core.crs import transform
from . import features as F
from .camera import Camera, Pose, camera_from_exif, project, scaled
from .reconstruction import GlobalSfM, IncrementalSfM, triangulate_multi

QUALITY = {  # (feature max dim, dense image scale, DSM cell in GSD units)
    "ultra": (3200, 1.0, 1.0),
    "high": (2400, 0.5, 1.0),
    "medium": (1600, 0.25, 1.0),
    "low": (1000, 0.125, 1.0),
}


@dataclass
class PhotogrammetryOptions:
    crs: str = "EPSG:20935"
    quality: str = "high"
    max_features: int = 12000
    match_neighbours: int = 12
    gnss_sigma_h: float | None = None    # metres; None = from EXIF RTK flag (0.05 fixed, 3.0 otherwise)
    gnss_sigma_v: float | None = None
    altitude_offset: float = 0.0         # add to EXIF altitudes (e.g. geoid separation / take-off height)
    gcp_sigma: float = 0.02
    gcp_panel_m: float = 0.9          # GCP target panel size (m)
    dtm: bool = True
    dtm_slope: float = 0.6               # mines: keep stockpile and dump faces as ground
    dtm_window: float = 12.0             # largest object (plant, vehicle, building) to remove, m
    ortho_cell: float | None = None      # metres; None = GSD of dense images
    dsm_cell: float | None = None
    zrange: float | None = None          # +/- metres around sparse surface for dense sweep
    min_score: float = 0.45
    images: list = field(default_factory=list)  # explicit list of image paths (else folder scan)


def _log_default(msg):
    print(msg, flush=True)


def run_pipeline(images_dir, out_dir, opts: PhotogrammetryOptions | None = None, gcps=None, log=_log_default, progress=None):
    """Process a folder of drone images. Returns a dict of product paths and statistics.

    Everything logged is also written to <out_dir>/processing_log.txt, including the full error
    report if processing stops, so a failed job can be diagnosed afterwards."""
    import platform
    import traceback
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "processing_log.txt", "a", encoding="utf-8")

    def tee(msg):
        fh.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")
        fh.flush()
        log(msg)

    tee(f"==== MapsDrone {__import__('mapsdrone').__version__} | {platform.platform()} | {os.cpu_count()} CPU threads ====")
    try:
        return _run(images_dir, out, opts, gcps, tee, progress)
    except MemoryError:
        tee("ERROR: out of memory. Use a lower quality setting or close other programs.")
        fh.write(traceback.format_exc())
        raise
    except Exception as exc:
        tee(f"ERROR: {type(exc).__name__}: {exc}")
        fh.write(traceback.format_exc())
        raise
    finally:
        fh.close()


def _run(images_dir, out, opts, gcps, log, progress):
    from ..core import photogrammetry as P
    opts = opts or PhotogrammetryOptions()
    t0 = time.time()
    feat_dim, dense_scale, cell_gsd = QUALITY[opts.quality]
    stage = lambda name, frac: progress and progress(name, frac)
    log(f"MapsDrone photogrammetry engine | compute: {gpu.detect().summary()} | quality {opts.quality}")

    # 1. images and cameras ---------------------------------------------------------
    paths = [Path(p) for p in opts.images] or sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in P.IMAGE_EXT)
    infos = [P.read_image_info(p) for p in paths]
    if len(infos) < 3:
        raise ValueError("At least 3 overlapping images are required")
    groups, cam_of, cams = {}, [], []
    for inf in infos:
        key = (inf.make, inf.model, inf.width, inf.height, round(inf.focal_mm or 0, 2))
        if key not in groups:
            groups[key] = len(cams)
            cams.append(camera_from_exif(inf, max_dim=feat_dim))
        cam_of.append(groups[key])
    cam_of = np.array(cam_of)
    log(f"{len(infos)} images, {len(cams)} camera model(s): " + "; ".join(c.name for c in cams))

    # GNSS -> project CRS, local frame
    has = np.array([i.lat is not None and i.alt is not None for i in infos])
    gps = np.full((len(infos), 3), np.nan)
    if has.any():
        e, n = transform([infos[i].lon for i in np.nonzero(has)[0]], [infos[i].lat for i in np.nonzero(has)[0]], src="EPSG:4326", dst=opts.crs)
        gps[has, 0], gps[has, 1] = e, n
        gps[has, 2] = [infos[i].alt + opts.altitude_offset for i in np.nonzero(has)[0]]
    origin = np.nanmean(gps, 0) if has.sum() >= 3 else np.zeros(3)
    origin = np.where(np.isfinite(origin), np.round(origin), 0.0)
    gps_local = gps - origin
    rtk = np.array([i.rtk == "RTK fixed" for i in infos])
    sig_h = np.where(rtk, 0.05, 3.0) if opts.gnss_sigma_h is None else np.full(len(infos), opts.gnss_sigma_h)
    sig_v = np.where(rtk, 0.10, 5.0) if opts.gnss_sigma_v is None else np.full(len(infos), opts.gnss_sigma_v)
    log(f"Geotagged: {int(has.sum())}/{len(infos)} (RTK fixed: {int(rtk.sum())}); local origin {origin.tolist()}")

    # 2. features & matching ---------------------------------------------------------
    stage("Features", 0)
    feats = F.extract_all(paths, feat_dim, opts.max_features, progress=lambda a, b: stage("Features", a / b))
    log(f"Features: median {int(np.median([len(f.kp) for f in feats]))} per image")
    pairs = F.select_pairs(gps_local[:, :2] if has.all() else None, len(infos), opts.match_neighbours)
    stage("Matching", 0)
    matches = F.match_all(feats, pairs, cams, cam_of, progress=lambda a, b: stage("Matching", a / b))
    tracks = F.build_tracks(matches)
    log(f"Matching: {len(matches)}/{len(pairs)} verified pairs, {len(tracks)} tracks")

    # 3. structure from motion --------------------------------------------------------
    stage("Structure from motion", 0)
    gsig_all = np.sqrt((np.column_stack([sig_h, sig_h, sig_v]) ** 2).mean(1))
    Solver = GlobalSfM if has.mean() >= 0.8 and has.sum() >= 4 else IncrementalSfM
    log(f"Structure from motion: {'global (rotation averaging + GNSS)' if Solver is GlobalSfM else 'incremental'}")
    sfm = Solver(feats, cams, cam_of, matches, tracks, gps_local if has.sum() >= 3 else None, log=log, gps_sigma=gsig_all)
    sfm.run(progress=lambda a, b: stage("Structure from motion", a / b))
    reg = sfm.rec.registered()
    log(f"Registered {len(reg)}/{len(infos)} images, {len(sfm._pts)} sparse points")
    stats = {"images": len(infos), "registered": len(reg), "cameras": None}
    if sfm.aligned:
        for _ in range(2):
            info = sfm.bundle("full", gps_sigma=gsig_all, max_nfev=50)
            sfm.retriangulate()
        use = [i for i in reg if np.isfinite(gps_local[i]).all()]
        res = np.array([sfm.rec.poses[i].center - gps_local[i] for i in use])
        stats["gnss_residual_rms_m"] = np.sqrt(np.mean(res ** 2, 0)).round(4).tolist()
        log(f"Georeferenced to GNSS ({opts.crs}); camera position RMS E/N/Z {stats['gnss_residual_rms_m']} m, "
            f"reprojection {info['rms_px']:.3f} px")
    else:
        info = sfm.bundle("focal_k", max_nfev=50)
        log("WARNING: not enough geotagged images to georeference; model is in a local frame (add GCPs)")
    log(f"Self-calibration: " + "; ".join(f"f={c.f:.1f}px k1={c.k[0]:+.4f} k2={c.k[1]:+.4f}" for c in cams))
    stats["cameras"] = [c.to_dict() for c in cams]
    stats["reprojection_rms_px"] = info["rms_px"]

    # 5. ground control ---------------------------------------------------------------
    if gcps is not None and len(gcps.points):
        gstats = _apply_gcps(sfm, gcps, origin, paths, feats, opts, log)
        stats["gcp"] = gstats

    rec = sfm.finish()
    # drop far-away points (near-parallel rays, sky, reflections) that would break bounds and LAS scaling
    cc = np.array([rec.poses[i].center for i in reg])
    hgt = max(float(np.median(cc[:, 2]) - np.median(rec.points[:, 2])), 1.0)
    keep = (np.isfinite(rec.points).all(1)
            & (rec.points[:, 2] < cc[:, 2].min()) & (rec.points[:, 2] > cc[:, 2].min() - 4 * hgt)
            & (rec.points[:, 0] > cc[:, 0].min() - 2 * hgt) & (rec.points[:, 0] < cc[:, 0].max() + 2 * hgt)
            & (rec.points[:, 1] > cc[:, 1].min() - 2 * hgt) & (rec.points[:, 1] < cc[:, 1].max() + 2 * hgt))
    if not keep.all():
        log(f"Sparse cloud: removed {int((~keep).sum())} far outlier points")
        rec.points, rec.colors = rec.points[keep], rec.colors[keep]
        rec.track_of_point = [t for t, k in zip(rec.track_of_point, keep) if k]
    sparse = rec.points
    _write_cameras(out / "cameras.json", rec, cams, paths, origin, opts.crs)
    from ..core import lidar
    lidar.write_las(lidar.PointCloud(sparse + origin, rec.colors, crs=opts.crs, name="sparse"), out / "sparse_cloud.laz")

    # 6. dense matching -----------------------------------------------------------------
    stage("Dense matching", 0)
    from .dense import DenseView, dense_dsm
    views, colors = [], []
    for i in reg:
        img, s0 = F.load_image(paths[i])
        s = dense_scale * (cams[cam_of[i]].width / img.shape[1])  # cams are at feature resolution
        cam_full = scaled(cams[cam_of[i]], img.shape[1] / cams[cam_of[i]].width)
        if dense_scale < 1:
            import cv2
            img = cv2.resize(img, (round(img.shape[1] * dense_scale), round(img.shape[0] * dense_scale)), interpolation=cv2.INTER_AREA)
        cam_d = scaled(cam_full, img.shape[1] / cam_full.width)
        import cv2
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        views.append(DenseView(gray, cam_d, rec.poses[i], rec.poses[i].center))
        colors.append(img)
    depth = np.median([np.median((sparse @ v.pose.R.T + v.pose.t)[:, 2]) for v in views[:: max(1, len(views) // 10)]])
    gsd = float(depth / np.median([v.cam.f for v in views]))
    cell = opts.dsm_cell or max(gsd * cell_gsd, 0.01)
    lo, hi = np.percentile(sparse[:, :2], 0.5, 0), np.percentile(sparse[:, :2], 99.5, 0)
    x0, y0 = np.floor(lo[0] / cell) * cell, np.ceil(hi[1] / cell) * cell
    nc, nr = int((hi[0] - x0) / cell) + 1, int((y0 - lo[1]) / cell) + 1
    log(f"Dense matching: GSD {gsd * 100:.1f} cm, DSM cell {cell * 100:.1f} cm, grid {nc} x {nr}")
    from ..core.surface import Grid, make_surface, grid_frame
    zi = _sparse_surface(sparse, x0, y0, cell, nr, nc)
    zrange = opts.zrange or float(np.clip(4 * np.nanstd(sparse[:, 2] - _sample(zi, sparse, x0, y0, cell)), 1.0, 8.0))
    Z, score = dense_dsm(views, x0, y0, cell, nr, nc, zi, zrange, gsd, min_score=opts.min_score, log=log,
                         progress=lambda a, b: stage("Dense matching", a / b))
    cover = _coverage(views, x0, y0, cell, nr, nc, float(np.nanmedian(zi)))
    need = 3 if (cover >= 3).mean() > 0.5 * (cover >= 2).mean() else 2
    Z[cover < need] = np.nan          # block edges seen by too few photos give unreliable heights
    dsm = Grid(Z.astype(float), x0, y0, cell, opts.crs, "DSM", {"method": "MapsDrone multi-view plane sweep", "product": "DSM"})
    from ..core.surface import fill_gaps
    dsm = fill_gaps(dsm, 400)
    dsm.name = "DSM"
    log(f"DSM: {np.isfinite(dsm.z).mean() * 100:.1f}% of grid filled, median NCC {np.nanmedian(score):.2f}")

    # 7. orthophoto ---------------------------------------------------------------------
    stage("Orthophoto", 0)
    from .ortho import true_ortho
    ocell = opts.ortho_cell or max(gsd, 0.005)
    from scipy import ndimage
    zfull = dsm.z.copy()
    holes = ~np.isfinite(zfull)
    if holes.any():  # the orthophoto needs a surface everywhere: nearest-neighbour fill, then smooth the fill only
        idx = ndimage.distance_transform_edt(holes, return_distances=False, return_indices=True)
        zfull = zfull[tuple(idx)]
        zs = ndimage.uniform_filter(zfull, 9)
        zfull[holes] = zs[holes]
    rgba = true_ortho(colors, views, zfull, x0, y0, cell, ocell, progress=lambda a, b: stage("Orthophoto", a / b))

    # 8. dense point cloud (coloured from ortho), DTM -------------------------------------
    m = np.isfinite(dsm.z)
    rr, cc = np.nonzero(m)
    X = x0 + (cc + 0.5) * cell
    Y = y0 - (rr + 0.5) * cell
    oi = np.clip(((y0 - Y) / ocell).astype(int), 0, rgba.shape[0] - 1)
    oj = np.clip(((X - x0) / ocell).astype(int), 0, rgba.shape[1] - 1)
    pc = lidar.PointCloud(np.column_stack([X, Y, dsm.z[m]]) + origin, rgba[oi, oj, :3], crs=opts.crs, name="dense")
    products = {}
    lidar.write_las(pc, out / "point_cloud.laz")
    products["point_cloud"] = str(out / "point_cloud.laz")
    from ..core.surface import write_geotiff
    dsm_world = Grid(dsm.z + origin[2], x0 + origin[0], y0 + origin[1], cell, opts.crs, "DSM", dsm.meta)
    write_geotiff(dsm_world, out / "dsm.tif")
    products["dsm"] = str(out / "dsm.tif")
    _write_rgba(out / "orthophoto.tif", rgba, x0 + origin[0], y0 + origin[1], ocell, opts.crs)
    products["orthophoto"] = str(out / "orthophoto.tif")
    if opts.dtm:
        stage("DTM", 0)
        ground = lidar.smrf_ground(pc.xyz, cell=max(cell * 4, 0.5), slope=opts.dtm_slope, window=opts.dtm_window)
        dtm = make_surface(pc.xyz[ground][:: max(1, int(ground.sum() // 2_000_000))], cell * 2, "tin", crs=opts.crs,
                           frame=grid_frame(pc.xyz, cell * 2))
        # keep the DTM inside the area actually measured (no TIN extrapolation across the convex hull)
        from scipy import ndimage
        cov = np.zeros(dtm.z.shape, bool)
        ci = ((pc.xyz[:, 0] - dtm.x0) / dtm.cell).astype(int)
        ri = ((dtm.y0 - pc.xyz[:, 1]) / dtm.cell).astype(int)
        ok_ = (ci >= 0) & (ci < cov.shape[1]) & (ri >= 0) & (ri < cov.shape[0])
        cov[ri[ok_], ci[ok_]] = True
        cov = ndimage.binary_closing(cov, iterations=3) | ndimage.binary_dilation(cov, iterations=1)
        cov = ndimage.binary_fill_holes(cov)
        dtm.z = np.where(cov, dtm.z, np.nan)
        dtm.name, dtm.meta["product"] = "DTM", "DTM"
        write_geotiff(dtm, out / "dtm.tif")
        products["dtm"] = str(out / "dtm.tif")
        cls = np.where(ground, 2, 1).astype(np.uint8)
        pc.classification = cls
        lidar.write_las(pc, out / "point_cloud.laz")
    products["sparse_cloud"] = str(out / "sparse_cloud.laz")
    products["cameras"] = str(out / "cameras.json")
    stats.update(gsd_m=gsd, dsm_cell_m=cell, ortho_cell_m=ocell, dense_points=int(len(pc)),
                 dsm_fill_pct=float(np.isfinite(dsm.z).mean() * 100), seconds=round(time.time() - t0, 1),
                 compute=gpu.detect().summary(), crs=opts.crs, quality=opts.quality)
    (out / "processing_report.json").write_text(json.dumps(stats, indent=2, default=float))
    products["report"] = str(out / "processing_report.json")
    products["stats"] = stats
    log(f"Done in {stats['seconds']} s: {len(pc):,} dense points, products in {out}")
    stage("Done", 1)
    return products


# ------------------------------------------------------------------------------ helpers
def _coverage(views, x0, y0, cell, nr, nc, zref, margin=0.03):
    """Number of photos whose footprint (at height zref, inset by margin) covers each DSM cell."""
    import cv2
    cnt = np.zeros((nr, nc), np.uint16)
    for v in views:
        h, w = v.gray.shape
        px = np.array([[w * margin, h * margin], [w * (1 - margin), h * margin],
                       [w * (1 - margin), h * (1 - margin)], [w * margin, h * (1 - margin)]])
        # densify the border so lens distortion and tilt are followed
        t = np.linspace(0, 1, 8, endpoint=False)[:, None]
        border = np.vstack([px[k] + t * (px[(k + 1) % 4] - px[k]) for k in range(4)])
        rays = v.cam.undistort_pixels(border)
        d = np.column_stack([rays, np.ones(len(rays))]) @ v.pose.R
        ok = d[:, 2] < -1e-6
        if ok.sum() < 3:
            continue
        lam = (zref - v.center[2]) / d[ok, 2]
        xy = v.center[None, :2] + lam[:, None] * d[ok, :2]
        poly = np.column_stack([(xy[:, 0] - x0) / cell, (y0 - xy[:, 1]) / cell]).round().astype(np.int32)
        m = np.zeros((nr, nc), np.uint8)
        cv2.fillPoly(m, [poly], 1)
        cnt += m
    return cnt


def _gps_bundle(sfm, gps_local, sigma):
    """Bundle adjustment with GNSS camera-centre priors (sigma: n_images x 3, combined per image)."""
    return sfm.bundle("full", gps_sigma=np.sqrt((sigma ** 2).mean(1)), max_nfev=60)


def _sample(grid_z, pts, x0, y0, cell):
    from scipy import ndimage
    r = (y0 - pts[:, 1]) / cell - 0.5
    c = (pts[:, 0] - x0) / cell - 0.5
    z = np.where(np.isfinite(grid_z), grid_z, np.nanmedian(grid_z))
    return ndimage.map_coordinates(z, [r, c], order=1, mode="nearest")


def _sparse_surface(sparse, x0, y0, cell, nr, nc):
    """Robust initial surface from sparse points (median-filtered TIN, extended to full grid)."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy import ndimage
    pts = sparse
    # remove gross outliers by local median
    from scipy.spatial import cKDTree
    d, idx = cKDTree(pts[:, :2]).query(pts[:, :2], k=min(15, len(pts)))
    med = np.median(pts[idx, 2], axis=1)
    mad = np.median(np.abs(pts[idx, 2] - med[:, None]), axis=1) * 1.4826 + 0.05
    pts = pts[np.abs(pts[:, 2] - med) < 4 * mad]
    f = max(1, int(round(4 / max(cell, 1e-3) * 0.1)))  # coarse grid ~ 0.4 m
    xs = x0 + (np.arange(nc) + 0.5) * cell
    ys = y0 - (np.arange(nr) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    z = LinearNDInterpolator(pts[:, :2], pts[:, 2])(X, Y)
    nan = np.isnan(z)
    if nan.any():
        z[nan] = NearestNDInterpolator(pts[:, :2], pts[:, 2])(X[nan], Y[nan])
    k = max(3, int(round(1.0 / cell)) | 1)
    return ndimage.median_filter(z, size=min(k, 15)).astype(np.float32)


def _write_rgba(path, rgba, x0, y0, cell, crs):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=rgba.shape[1], height=rgba.shape[0], count=4, dtype="uint8",
                       crs=crs, transform=from_origin(x0, y0, cell, cell), compress="deflate", tiled=True,
                       photometric="RGB") as dst:
        for b in range(4):
            dst.write(rgba[..., b], b + 1)
        dst.colorinterp = [rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                           rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha]


def _write_cameras(path, rec, cams, paths, origin, crs):
    data = {"crs": crs, "origin": origin.tolist(), "cameras": [c.to_dict() for c in cams], "images": []}
    for i, P in rec.poses.items():
        data["images"].append({"file": paths[i].name, "camera": int(rec.cam_of[i]), "R": P.R.round(9).tolist(),
                               "center": (P.center + origin).round(4).tolist()})
    Path(path).write_text(json.dumps(data, indent=1))


def _apply_gcps(sfm, gcps, origin, paths, feats, opts, log):
    """Find GCPs in images (given observations or automatic target search), triangulate,
    correct the block with a 3D Helmert from control points, then constrain the bundle
    adjustment with them. Check points are reported independently."""
    from ..core.georef import adjust, accuracy_stats
    import cv2
    from .targets import locate_target
    reg = sfm.rec.poses
    file_idx = {paths[i].name: i for i in reg}
    sig = float(np.nanmedian(sfm.gps_sigma)) if getattr(sfm, "gps_sigma", None) is not None else 3.0
    gray_cache = {}
    obs = {}
    for g in gcps.points:
        lst = [(file_idx[img], np.array([px, py]) * feats[file_idx[img]].scale) for img, px, py in g.image_obs if img in file_idx]
        if not lst:  # automatic: predict from the oriented block, then measure the target
            Xw = np.array([g.easting, g.northing, g.elevation]) - origin
            for i in reg:
                cam = sfm.cams[sfm.cam_of[i]]
                uv, z = project(cam, reg[i], Xw[None])
                uv = uv[0]
                if z[0] <= 0 or not (20 <= uv[0] < cam.width - 20 and 20 <= uv[1] < cam.height - 20):
                    continue
                gsd = z[0] / cam.f
                if i not in gray_cache:
                    img, _ = F.load_image(paths[i], max(cam.width, cam.height))
                    gray_cache[i] = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                hit = locate_target(gray_cache[i], uv, radius_px=max(3 * sig / gsd, 8), panel_px=opts.gcp_panel_m / gsd)
                if hit is not None:
                    lst.append((i, np.array(hit[:2])))
            # reject inconsistent measurements: keep the largest set agreeing within a few pixels
            if len(lst) >= 3:
                X = triangulate_multi(sfm.cams, reg, sfm.cam_of, lst)
                if X is not None:
                    e = np.array([np.linalg.norm(project(sfm.cams[sfm.cam_of[i]], reg[i], X[None])[0][0] - uv) for i, uv in lst])
                    lst = [o for o, ee in zip(lst, e) if ee <= max(3.0, 3 * np.median(e))]
        if len(lst) >= 2:
            obs[g.name] = lst
    found = [g for g in gcps.points if g.name in obs]
    log(f"GCPs measured in images: {len(found)}/{len(gcps.points)}")
    if not found:
        return {"measured": 0}
    tri = {g.name: triangulate_multi(sfm.cams, reg, sfm.cam_of, obs[g.name]) for g in found}
    ctrl = [g for g in found if not g.is_check and tri[g.name] is not None]
    chk = [g for g in found if g.is_check and tri[g.name] is not None]
    sv = lambda g: np.array([g.easting, g.northing, g.elevation]) - origin
    out = {"measured": len(found)}
    if len(ctrl) >= 3:
        res = adjust(np.array([tri[g.name] for g in ctrl]), np.array([sv(g) for g in ctrl]), "helmert3d", [g.name for g in ctrl])
        T = res.transform
        sfm.transform(T.scale, T.R, T.t)
        # constrained bundle adjustment with GCP observations
        base = len(sfm._pts)
        for g in ctrl:
            sfm._pts.append(sv(g).astype(float))
            sfm._cols.append(np.array([255, 0, 0], np.uint8))
            sfm._trk.append(-1)
        sfm_extra = {base + k: obs[g.name] for k, g in enumerate(ctrl)}
        info = _bundle_with_extra(sfm, sfm_extra, np.array([sv(g) for g in ctrl]), opts.gcp_sigma)
        for k in sorted(sfm_extra, reverse=True):
            del sfm._pts[k], sfm._cols[k], sfm._trk[k]
        sfm.rec.point_of_track = {t: k for k, t in enumerate(sfm._trk)}
        log(f"GCP-constrained adjustment: reprojection {info['rms_px']:.3f} px")
    reg = sfm.rec.poses
    def resid(gs):
        r = []
        for g in gs:
            X = triangulate_multi(sfm.cams, reg, sfm.cam_of, obs[g.name])
            r.append(sv(g) - X)
        return np.array(r)
    if ctrl:
        out["control"] = accuracy_stats(resid(ctrl))
        out["control_names"] = [g.name for g in ctrl]
        out["control_residuals"] = resid(ctrl).round(4).tolist()
    if chk:
        out["check"] = accuracy_stats(resid(chk))
        out["check_names"] = [g.name for g in chk]
        out["check_residuals"] = resid(chk).round(4).tolist()
        log(f"Check points: RMSE_H {out['check']['rmse_h']:.3f} m, RMSE_V {out['check'].get('rmse_v', 0):.3f} m")
    return out


def _bundle_with_extra(sfm, extra_obs, gcp_xyz, gcp_sigma):
    from .bundle import bundle_adjust
    from .camera import rodrigues, rot_to_vec
    img_ids, slot, oi, op, ouv = sfm._arrays()
    ei, ep, eu = [], [], []
    for p, lst in extra_obs.items():
        for im, uv in lst:
            if im in slot:
                ei.append(slot[im]); ep.append(p); eu.append(uv)
    oi = np.r_[oi, ei].astype(int)
    op = np.r_[op, ep].astype(int)
    ouv = np.vstack([ouv, np.array(eu).reshape(-1, 2)])
    rv = np.array([rot_to_vec(sfm.rec.poses[i].R) for i in img_ids])
    tv = np.array([sfm.rec.poses[i].t for i in img_ids])
    cams_used = sorted({int(sfm.cam_of[i]) for i in img_ids})
    cslot = {c: k for k, c in enumerate(cams_used)}
    intr = np.array([sfm.cams[c].params() for c in cams_used])
    cam_of_img = np.array([cslot[int(sfm.cam_of[i])] for i in img_ids])
    pts = np.asarray(sfm._pts)
    gcp_idx = np.array(sorted(extra_obs))
    rv, tv, intr, pts, info = bundle_adjust(rv, tv, intr, cam_of_img, pts, oi, op, ouv, "full", (), None, None,
                                            gcp_idx, gcp_xyz, gcp_sigma, max_nfev=60)
    for k, im in enumerate(img_ids):
        sfm.rec.poses[im] = Pose(rodrigues(rv[k]), tv[k])
    for c, k in cslot.items():
        sfm.cams[c].set_params(intr[k])
    sfm._pts = list(pts)
    return info
