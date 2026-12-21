"""Vectorisation: turn rasters (DEM, orthophoto) into CAD/GIS features for mine surface plans.

* Crest and toe lines of benches, dumps, stockpiles, dam walls (slope-break detection)
* Automatic stockpile / dump footprint detection (height above local base)
* Orthophoto segmentation to polygons (water, roads/haul roads, vegetation, bare ground)
* Raster mask -> polygons with smoothing and simplification
* Spot heights on a regular grid and at local highs/lows
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .surface import Grid, nan_gaussian, slope_degrees


def mask_to_polygons(mask: np.ndarray, grid: Grid, min_area=10.0, simplify=None, smooth=True):
    """Convert a boolean raster to shapely polygons in map coordinates."""
    import contourpy
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    m = np.pad(mask.astype(float), 1)
    if smooth:
        m = ndimage.gaussian_filter(m, 0.7)
    X = grid.x0 + (np.arange(m.shape[1]) - 0.5) * grid.cell
    Y = grid.y0 - (np.arange(m.shape[0]) - 0.5) * grid.cell
    gen = contourpy.contour_generator(X, Y, m, line_type="Separate")
    polys = []
    for ring in gen.lines(0.5):
        if len(ring) < 4:
            continue
        p = Polygon(ring).buffer(0)
        if p.area >= min_area:
            polys.append(p.simplify(simplify if simplify is not None else grid.cell / 2))
    if not polys:
        return []
    # nest holes: symmetric difference handles interior rings
    merged = polys[0]
    for p in polys[1:]:
        merged = merged.symmetric_difference(p)
    geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    return [g for g in geoms if g.area >= min_area]


def crest_toe_lines(grid: Grid, slope_threshold=25.0, smooth_sigma=1.0, min_length=10.0):
    """Detect crest (convex break) and toe (concave break) lines from slope and curvature.

    Returns {'crest': [Nx2 arrays], 'toe': [...], 'face_mask': bool raster}."""
    z = nan_gaussian(grid.z, smooth_sigma) if smooth_sigma else grid.z
    g = grid.like(z)
    s = slope_degrees(g)
    face = np.nan_to_num(s) >= slope_threshold
    face = ndimage.binary_opening(face, iterations=1)
    zz = np.where(np.isfinite(z), z, np.nanmean(z))
    lap = ndimage.laplace(zz) / grid.cell ** 2
    edge = face ^ ndimage.binary_erosion(face)
    crest = edge & (lap < 0)
    toe = edge & (lap > 0)
    return {"crest": _skeleton_lines(crest, grid, min_length), "toe": _skeleton_lines(toe, grid, min_length), "face_mask": face}


def _skeleton_lines(mask, grid, min_length):
    """Trace a thin boolean mask into polylines (ordered by nearest-neighbour walk)."""
    from scipy.spatial import cKDTree
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    lines = []
    for k in range(1, n + 1):
        rr, cc = np.nonzero(lab == k)
        if len(rr) * grid.cell < min_length:
            continue
        pts = np.column_stack([grid.x0 + (cc + 0.5) * grid.cell, grid.y0 - (rr + 0.5) * grid.cell])
        # order points: start at an extreme, greedy walk
        tree = cKDTree(pts)
        start = int(np.argmin(pts[:, 0] + pts[:, 1]))
        used = np.zeros(len(pts), bool)
        order = [start]
        used[start] = True
        cur = start
        for _ in range(len(pts) - 1):
            d, idx = tree.query(pts[cur], k=min(12, len(pts)))
            nxt = next((j for dj, j in zip(np.atleast_1d(d), np.atleast_1d(idx)) if not used[j] and dj < grid.cell * 2.5), None)
            if nxt is None:
                break
            used[nxt] = True
            order.append(nxt)
            cur = nxt
        line = pts[order]
        if len(line) >= 3 and np.linalg.norm(np.diff(line, axis=0), axis=1).sum() >= min_length:
            from .contours import chaikin, douglas_peucker
            lines.append(chaikin(douglas_peucker(line, grid.cell * 0.75), 2, False))
    return lines


def detect_stockpiles(grid: Grid, min_height=1.0, min_area=50.0, base_window_m=60.0):
    """Find stockpiles/dumps as areas standing above a morphological base surface.
    Returns list of dicts: polygon (shapely), toe (Nx2), peak, approx height, area."""
    z = np.where(np.isfinite(grid.z), grid.z, np.nanmin(grid.z))
    r = max(int(base_window_m / grid.cell / 2), 2)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    base = ndimage.grey_opening(z, footprint=(x * x + y * y) <= r * r)
    base = ndimage.uniform_filter(base, 5)
    h = z - base
    mask = (h >= min_height) & np.isfinite(grid.z)
    out = []
    for poly in mask_to_polygons(mask, grid, min_area):
        poly = poly.buffer(grid.cell * 1.5).simplify(grid.cell)  # extend to the toe
        xy = np.asarray(poly.exterior.coords)
        out.append({"polygon": poly, "toe": xy, "area_m2": float(poly.area),
                    "peak": float(np.nanmax(grid.sample(*np.asarray(poly.representative_point().coords)[0]))),
                    "centroid": tuple(np.asarray(poly.centroid.coords)[0])})
    return out


def classify_orthophoto(rgb: np.ndarray):
    """Pixel classes from RGB: 0 other, 1 water, 2 vegetation, 3 bright road/bare, 4 shadow.
    Uses Excess-Green (ExG) and normalised colour indices; fast, no training needed."""
    f = rgb[..., :3].astype(float) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    s = r + g + b + 1e-6
    rn, gn, bn = r / s, g / s, b / s
    exg = 2 * gn - rn - bn
    v = f.max(-1)
    cls = np.zeros(rgb.shape[:2], np.uint8)
    cls[(bn > 0.38) & (v < 0.6) & (exg < 0.05)] = 1
    cls[exg > 0.08] = 2
    cls[(v > 0.7) & (np.abs(rn - gn) < 0.05) & (np.abs(gn - bn) < 0.06)] = 3
    cls[v < 0.12] = 4
    return cls


def spot_heights(grid: Grid, spacing=20.0, extremes=True):
    pts = []
    xs = np.arange(grid.extent[0] + spacing / 2, grid.extent[1], spacing)
    ys = np.arange(grid.extent[2] + spacing / 2, grid.extent[3], spacing)
    X, Y = np.meshgrid(xs, ys)
    Z = grid.sample(X.ravel(), Y.ravel())
    pts += [(x, y, z, "grid") for x, y, z in zip(X.ravel(), Y.ravel(), Z) if np.isfinite(z)]
    if extremes:
        z = np.where(np.isfinite(grid.z), grid.z, np.nan)
        k = max(int(spacing / grid.cell), 3)
        mx = ndimage.maximum_filter(np.nan_to_num(z, nan=-1e9), size=k)
        mn = ndimage.minimum_filter(np.nan_to_num(z, nan=1e9), size=k)
        for mask, kind in ((z == mx, "high"), (z == mn, "low")):
            rr, cc = np.nonzero(mask & np.isfinite(z))
            for r_, c_ in zip(rr[:200], cc[:200]):
                pts.append((grid.x0 + (c_ + 0.5) * grid.cell, grid.y0 - (r_ + 0.5) * grid.cell, float(z[r_, c_]), kind))
    return pts
