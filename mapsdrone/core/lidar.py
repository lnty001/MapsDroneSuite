"""LiDAR and laser-scanner point clouds (aerial drone LiDAR, terrestrial / mobile / underground scanners).

* Read LAS/LAZ (1.0-1.4), PLY, XYZ/TXT/CSV, E57 (with pye57), write LAS/LAZ with classes
* Statistical and radius outlier (noise) removal
* Voxel thinning
* SMRF ground filter (Pingel et al., 2013) -> ASPRS class 2 ground
* ICP registration of scans (point-to-plane), and cloud-to-cloud distance
* Tunnel / drive profiles, overbreak & underbreak against a design profile
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import gpu

ASPRS_CLASSES = {0: "Never classified", 1: "Unclassified", 2: "Ground", 3: "Low vegetation", 4: "Medium vegetation",
                 5: "High vegetation", 6: "Building", 7: "Low point (noise)", 9: "Water", 17: "Bridge deck", 18: "High noise"}


@dataclass
class PointCloud:
    xyz: np.ndarray
    rgb: np.ndarray | None = None
    intensity: np.ndarray | None = None
    classification: np.ndarray | None = None
    crs: str = ""
    name: str = "cloud"
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.xyz)

    def subset(self, mask):
        g = lambda a: None if a is None else a[mask]
        return PointCloud(self.xyz[mask], g(self.rgb), g(self.intensity), g(self.classification), self.crs, self.name, dict(self.meta))

    def stats(self):
        lo, hi = self.xyz.min(0), self.xyz.max(0)
        area = float(np.prod(hi[:2] - lo[:2])) or 1.0
        out = {"points": len(self), "min": lo.round(3).tolist(), "max": hi.round(3).tolist(),
               "density_pts_m2": len(self) / area, "spacing_m": 1 / np.sqrt(max(len(self) / area, 1e-12))}
        if self.classification is not None:
            u, c = np.unique(self.classification, return_counts=True)
            out["classes"] = {ASPRS_CLASSES.get(int(k), str(k)): int(n) for k, n in zip(u, c)}
        return out


# ------------------------------------------------------------------ IO
def read(path, crs: str = "") -> PointCloud:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".las", ".laz"):
        import laspy
        las = laspy.read(p)
        xyz = np.column_stack([las.x, las.y, las.z]).astype(float)
        rgb = None
        if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
            rgb = np.column_stack([las.red, las.green, las.blue]).astype(float)
            rgb = (rgb / (256 if rgb.max() > 255 else 1)).astype(np.uint8)
        try:
            crs_l = las.header.parse_crs()
            crs = crs or (crs_l.to_string() if crs_l else "")
        except Exception:
            pass
        return PointCloud(xyz, rgb, np.asarray(las.intensity), np.asarray(las.classification).astype(np.uint8), crs, p.stem,
                          {"version": str(las.header.version), "point_format": las.header.point_format.id})
    if ext == ".ply":
        return _read_ply(p, crs)
    if ext == ".e57":
        import pye57  # type: ignore
        e = pye57.E57(str(p))
        parts = [e.read_scan(i, ignore_missing_fields=True, colors=True) for i in range(e.scan_count)]
        xyz = np.vstack([np.column_stack([d["cartesianX"], d["cartesianY"], d["cartesianZ"]]) for d in parts])
        rgb = None
        if all("colorRed" in d for d in parts):
            rgb = np.vstack([np.column_stack([d["colorRed"], d["colorGreen"], d["colorBlue"]]) for d in parts]).astype(np.uint8)
        return PointCloud(xyz, rgb, None, None, crs, p.stem)
    return read_ascii(p, crs)


def read_ascii(path, crs=""):
    from .gcp import parse_text, detect_columns, _to_float
    text = Path(path).read_text(errors="replace")
    rows = parse_text(text)
    mapping, start, _ = detect_columns(rows[:200])
    data = rows[start:]
    cols = [mapping.get("easting", 0), mapping.get("northing", 1), mapping.get("z", 2)]
    arr = np.array([[_to_float(r[c]) for c in cols] for r in data if len(r) > max(cols)])
    arr = arr[np.isfinite(arr).all(1)]
    return PointCloud(arr, None, None, None, crs, Path(path).stem)


def _read_ply(p, crs):
    with open(p, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = next(l.split()[1] for l in header if l.startswith("format"))
        n = int(next(l.split()[2] for l in header if l.startswith("element vertex")))
        props = []
        in_vertex = False
        for l in header:
            if l.startswith("element"):
                in_vertex = l.startswith("element vertex")
            elif l.startswith("property") and in_vertex:
                _, t, name = l.split()[:3]
                props.append((name, t))
        tmap = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
                "int": "i4", "int32": "i4", "uint": "u4", "short": "i2", "ushort": "u2", "char": "i1"}
        if fmt == "ascii":
            a = np.loadtxt(f, max_rows=n)
            rec = {name: a[:, i] for i, (name, _) in enumerate(props)}
        else:
            endian = "<" if "little" in fmt else ">"
            dt = np.dtype([(name, endian + tmap[t]) for name, t in props])
            rec = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
    xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(float)
    rgb = np.column_stack([rec["red"], rec["green"], rec["blue"]]).astype(np.uint8) if "red" in (rec.dtype.names if hasattr(rec, "dtype") else rec) else None
    return PointCloud(xyz, rgb, None, None, crs, p.stem)


def write_las(pc: PointCloud, path):
    import laspy
    ok = np.isfinite(pc.xyz).all(1)
    if not ok.all():
        pc = pc.subset(ok) if hasattr(pc, "subset") else PointCloud(pc.xyz[ok], None if pc.rgb is None else pc.rgb[ok], crs=pc.crs, name=pc.name)
    hdr = laspy.LasHeader(point_format=3 if pc.rgb is not None else 1, version="1.4")
    lo = np.floor(pc.xyz.min(0)) if len(pc.xyz) else np.zeros(3)
    rng = (pc.xyz.max(0) - lo) if len(pc.xyz) else np.ones(3)
    hdr.offsets = lo
    # 1 mm resolution unless the extent needs coarser steps to fit 32-bit integers
    hdr.scales = np.maximum(0.001, np.ceil(rng / 2.0e9 * 1000) / 1000)
    if pc.crs:
        try:
            from pyproj import CRS
            hdr.add_crs(CRS.from_user_input(pc.crs))
        except Exception:
            pass
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = pc.xyz[:, 0], pc.xyz[:, 1], pc.xyz[:, 2]
    if pc.classification is not None:
        las.classification = pc.classification
    if pc.intensity is not None:
        las.intensity = np.asarray(pc.intensity).astype(np.uint16)
    if pc.rgb is not None:
        las.red, las.green, las.blue = (pc.rgb.astype(np.uint16) * 256).T
    las.write(str(path))
    return path


# ------------------------------------------------------------------ filters
def voxel_thin(pc: PointCloud, size: float) -> PointCloud:
    """Keep the point closest to each voxel centre."""
    v = np.floor((pc.xyz - pc.xyz.min(0)) / size).astype(np.int64)
    key = (v[:, 0] * 73856093) ^ (v[:, 1] * 19349663) ^ (v[:, 2] * 83492791)
    centre = (v + 0.5) * size + pc.xyz.min(0)
    d = np.linalg.norm(pc.xyz - centre, axis=1)
    order = np.lexsort((d, key))
    _, first = np.unique(key[order], return_index=True)
    return pc.subset(np.sort(order[first]))


def statistical_outliers(xyz, k=12, std_ratio=2.5) -> np.ndarray:
    """Boolean mask of inliers: mean distance to k neighbours within mean + std_ratio·std."""
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    md = d[:, 1:].mean(1)
    return md <= md.mean() + std_ratio * md.std()


def radius_outliers(xyz, radius=0.5, min_pts=4) -> np.ndarray:
    tree = cKDTree(xyz)
    counts = np.array([len(c) for c in tree.query_ball_point(xyz, radius, workers=-1)])
    return counts > min_pts


def denoise(pc: PointCloud, k=12, std_ratio=2.5) -> tuple[PointCloud, int]:
    ok = statistical_outliers(pc.xyz, k, std_ratio)
    cls = pc.classification.copy() if pc.classification is not None else np.ones(len(pc), np.uint8)
    cls[~ok] = 7
    out = PointCloud(pc.xyz, pc.rgb, pc.intensity, cls, pc.crs, pc.name, pc.meta)
    return out, int((~ok).sum())


def smrf_ground(xyz, cell=1.0, slope=0.15, window=18.0, elevation_threshold=0.5, elevation_scaling=1.25) -> np.ndarray:
    """Simple Morphological Filter (Pingel, Clarke & McBride 2013). Returns a boolean ground mask.

    slope: max terrain slope (rise/run) - raise to 0.3-0.7 for pit walls and dump faces.
    window: max object size in metres (buildings, plant) to remove.
    """
    xyz = np.asarray(xyz, float)
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].max()
    nc = int(np.ceil((xyz[:, 0].max() - x0) / cell)) + 1
    nr = int(np.ceil((y0 - xyz[:, 1].min()) / cell)) + 1
    c = ((xyz[:, 0] - x0) / cell).astype(int)
    r = ((y0 - xyz[:, 1]) / cell).astype(int)
    zmin = np.full(nr * nc, np.inf)
    np.minimum.at(zmin, r * nc + c, xyz[:, 2])
    zmin = zmin.reshape(nr, nc)
    empty = ~np.isfinite(zmin)
    if empty.any():
        idx = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
        zmin = zmin[tuple(idx)]
    # low outliers: remove points far below neighbourhood before opening
    surf = zmin.copy()
    obj = np.zeros_like(surf, bool)
    radii = np.arange(1, int(np.ceil(window / cell)) + 1)
    prev = surf
    for rad in radii:
        se = _disk(rad)
        opened = ndimage.grey_opening(prev, footprint=se)
        thresh = slope * rad * cell
        obj |= (prev - opened) > thresh
        prev = opened
    ground_cells = np.where(obj, np.nan, zmin)
    # interpolate ground surface over removed cells
    nan = np.isnan(ground_cells)
    if nan.any() and (~nan).any():
        idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
        gsurf = ground_cells[tuple(idx)]
        gsurf = ndimage.uniform_filter(gsurf, 3)
    else:
        gsurf = ground_cells
    gy, gx = np.gradient(gsurf, cell)
    sl = np.hypot(gx, gy)
    # bilinear sample of ground at point locations
    rr = (y0 - xyz[:, 1]) / cell - 0.5
    cc = (xyz[:, 0] - x0) / cell - 0.5
    gz = ndimage.map_coordinates(gsurf, [rr, cc], order=1, mode="nearest")
    gs = ndimage.map_coordinates(sl, [rr, cc], order=1, mode="nearest")
    return (xyz[:, 2] - gz) <= elevation_threshold + elevation_scaling * gs * cell


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def classify_ground(pc: PointCloud, **kw) -> PointCloud:
    g = smrf_ground(pc.xyz, **kw)
    cls = pc.classification.copy() if pc.classification is not None else np.ones(len(pc), np.uint8)
    keep_noise = cls == 7
    cls[g & ~keep_noise] = 2
    cls[~g & ~keep_noise & (cls == 2)] = 1
    return PointCloud(pc.xyz, pc.rgb, pc.intensity, cls, pc.crs, pc.name, pc.meta)


# ------------------------------------------------------------------ registration
def icp(source, target, max_iter=50, tol=1e-6, max_dist=None, point_to_plane=True):
    """Register ``source`` to ``target`` (Nx3). Returns (R, t, rms, iterations)."""
    from .georef import fit_helmert3d
    src = np.asarray(source, float)
    tgt = np.asarray(target, float)
    tree = cKDTree(tgt)
    normals = estimate_normals(tgt) if point_to_plane else None
    R, t = np.eye(3), np.zeros(3)
    prev = np.inf
    cur = src.copy()
    rms = np.inf
    for it in range(1, max_iter + 1):
        d, i = tree.query(cur, workers=-1)
        m = np.isfinite(d) & (d <= (max_dist if max_dist else np.percentile(d, 90) * 3 + 1e-9))
        if m.sum() < 6:
            break
        if point_to_plane:
            n = normals[i[m]]
            p, q = cur[m], tgt[i[m]]
            A = np.column_stack([np.cross(p, n), n])
            b = np.einsum("ij,ij->i", q - p, n)
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
            a, bb, g = x[:3]
            dR = np.array([[1, -g, bb], [g, 1, -a], [-bb, a, 1]])
            U, _, Vt = np.linalg.svd(dR)
            dR = U @ Vt
            dt = x[3:]
        else:
            H = fit_helmert3d(cur[m], tgt[i[m]], allow_scale=False)
            dR, dt = H.R, H.t
        cur = cur @ dR.T + dt
        R, t = dR @ R, dR @ t + dt
        rms = float(np.sqrt(np.mean(d[m] ** 2)))
        if abs(prev - rms) < tol:
            break
        prev = rms
    return R, t, rms, it


def estimate_normals(xyz, k=12):
    _, idx = cKDTree(xyz).query(xyz, k=min(k, len(xyz)), workers=-1)
    P = xyz[idx] - xyz[idx].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", P, P)
    _, v = np.linalg.eigh(C)
    return v[:, :, 0]


def cloud_to_cloud(a, b):
    """Nearest-neighbour distances from cloud a to cloud b (change detection, as-built vs design)."""
    d, _ = cKDTree(np.asarray(b)).query(np.asarray(a), workers=-1)
    return d


# ------------------------------------------------------------------ tunnels / underground
def tunnel_profile(xyz, axis_a, axis_b, station, thickness=0.2):
    """Points in a slice perpendicular to the tunnel axis at ``station`` (m from axis_a).
    Returns (offset, height) in the section plane."""
    a, b = np.asarray(axis_a, float), np.asarray(axis_b, float)
    d = (b - a) / np.linalg.norm(b - a)
    c = a + d * station
    rel = np.asarray(xyz) - c
    along = rel @ d
    m = np.abs(along) <= thickness / 2
    horiz = np.cross(d, [0, 0, 1.0])
    horiz /= np.linalg.norm(horiz) or 1
    up = np.cross(horiz, d)
    return rel[m] @ horiz, rel[m] @ up


def over_under_break(offset, height, design_poly):
    """Compare a profile to a design (closed polygon in offset/height). Positive = overbreak (outside design)."""
    from shapely.geometry import Point, Polygon
    poly = Polygon(design_poly)
    ring = poly.exterior
    out = np.empty(len(offset))
    for k, (o, h) in enumerate(zip(offset, height)):
        p = Point(o, h)
        dist = ring.distance(p)
        out[k] = dist if not poly.contains(p) else -dist
    over_area = None
    try:
        from shapely.geometry import MultiPoint
        actual = MultiPoint(np.column_stack([offset, height])).convex_hull
        over_area = float(actual.difference(poly).area)
        under_area = float(poly.difference(actual).area)
    except Exception:
        under_area = None
    return {"deviation": out, "max_overbreak": float(out.max(initial=0)), "max_underbreak": float(-out.min(initial=0)),
            "overbreak_area_m2": over_area, "underbreak_area_m2": under_area}
