"""Contour generation, smoothing and cleaning.

Pipeline (each step optional):

1. Surface conditioning: spike/pit removal (median ± k·MAD) and NaN-aware
   Gaussian smoothing of the grid. Contours of one single-valued surface can
   never cross, so smoothing the *surface* is the safest smoothing.
2. Tracing with marching squares (contourpy) at a regular interval, with
   index (major) contours every N-th line.
3. Line cleaning: drop tiny closed rings and short fragments, remove spike
   vertices (sharp reversals), Douglas-Peucker simplification.
4. Line smoothing: Chaikin corner cutting or a Gaussian-weighted moving
   average, constrained so a smoothed line never crosses its neighbours.
   Every smoothed line is tested against the adjacent levels; if it would
   cross, the smoothing is reduced step by step until it is topologically
   clean (worst case: the unsmoothed trace is kept).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .surface import Grid, nan_gaussian, remove_spikes


@dataclass
class ContourLine:
    level: float
    xy: np.ndarray
    closed: bool
    major: bool = False
    raw: np.ndarray | None = None  # unsmoothed trace, used as the topology-safe fallback


@dataclass
class ContourSet:
    lines: list[ContourLine]
    interval: float
    major_every: int
    crs: str = ""
    report: dict = field(default_factory=dict)

    def levels(self):
        return sorted({ln.level for ln in self.lines})

    def total_length(self):
        return float(sum(np.linalg.norm(np.diff(ln.xy, axis=0), axis=1).sum() for ln in self.lines))


@dataclass
class ContourOptions:
    interval: float = 1.0
    major_every: int = 5
    base: float = 0.0
    surface_smoothing: float = 1.0      # Gaussian sigma in cells (0 = off)
    despike: bool = True
    despike_k: float = 4.0
    line_smoothing: str = "chaikin"     # none | chaikin | gaussian
    smoothing_iterations: int = 3
    simplify_tolerance: float = 0.0     # metres, 0 = auto (cell/4)
    min_closed_area: float = 0.0        # m², 0 = auto (4 cells)
    min_length: float = 0.0             # m, 0 = auto (3 cells)
    spike_angle_deg: float = 160.0      # vertex turning angle treated as a spike
    prevent_crossing: bool = True


def trace(grid: Grid, levels) -> list[ContourLine]:
    import contourpy
    X, Y = grid.mesh()
    gen = contourpy.contour_generator(X, Y, np.ma.masked_invalid(grid.z), name="serial", line_type="Separate")
    out = []
    for lv in levels:
        for seg in gen.lines(lv):
            if len(seg) < 2:
                continue
            closed = bool(np.allclose(seg[0], seg[-1]))
            out.append(ContourLine(float(lv), np.asarray(seg, float), closed))
    return out


# ----------------------------------------------------------- line tools
def douglas_peucker(xy: np.ndarray, tol: float) -> np.ndarray:
    if len(xy) < 3 or tol <= 0:
        return xy
    keep = np.zeros(len(xy), bool)
    keep[[0, -1]] = True
    stack = [(0, len(xy) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = xy[a], xy[b]
        seg = q - p
        L = np.hypot(*seg)
        pts = xy[a + 1:b]
        if L == 0:
            d = np.hypot(*(pts - p).T)
        else:
            d = np.abs(seg[0] * (pts[:, 1] - p[1]) - seg[1] * (pts[:, 0] - p[0])) / L
        i = int(np.argmax(d))
        if d[i] > tol:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return xy[keep]


def remove_spike_vertices(xy: np.ndarray, angle_deg: float, closed: bool) -> np.ndarray:
    """Remove vertices where the line turns back on itself (turning angle > angle_deg)."""
    if len(xy) < 4:
        return xy
    for _ in range(3):
        a, b, c = xy[:-2], xy[1:-1], xy[2:]
        v1, v2 = b - a, c - b
        n1, n2 = np.linalg.norm(v1, axis=1), np.linalg.norm(v2, axis=1)
        cosang = np.einsum("ij,ij->i", v1, v2) / np.maximum(n1 * n2, 1e-12)
        turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        bad = turn > angle_deg
        if not bad.any():
            break
        keep = np.ones(len(xy), bool)
        keep[1:-1][bad] = False
        xy = xy[keep]
        if len(xy) < 4:
            break
    if closed and not np.allclose(xy[0], xy[-1]):
        xy = np.vstack([xy, xy[:1]])
    return xy


def chaikin(xy: np.ndarray, iterations: int, closed: bool) -> np.ndarray:
    for _ in range(iterations):
        if len(xy) < 3:
            return xy
        if closed:
            p = xy[:-1] if np.allclose(xy[0], xy[-1]) else xy
            q = np.roll(p, -1, axis=0)
            new = np.empty((2 * len(p), 2))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            xy = np.vstack([new, new[:1]])
        else:
            p, q = xy[:-1], xy[1:]
            new = np.empty((2 * len(p), 2))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            xy = np.vstack([xy[:1], new, xy[-1:]])  # keep end points fixed (lines end at data boundary)
    return xy


def gaussian_line(xy: np.ndarray, sigma: float, closed: bool) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d
    if len(xy) < 5 or sigma <= 0:
        return xy
    if closed:
        p = xy[:-1]
        s = np.column_stack([gaussian_filter1d(p[:, i], sigma, mode="wrap") for i in range(2)])
        return np.vstack([s, s[:1]])
    s = np.column_stack([gaussian_filter1d(xy[:, i], sigma, mode="nearest") for i in range(2)])
    s[0], s[-1] = xy[0], xy[-1]
    return s


def _area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


# ----------------------------------------------------------- main
def generate(grid: Grid, opts: ContourOptions | None = None, **kw) -> ContourSet:
    opts = opts or ContourOptions()
    for k, v in kw.items():
        setattr(opts, k, v)
    rep = {"input_cells": int(np.isfinite(grid.z).sum())}
    g = grid
    if opts.despike:
        g, n = remove_spikes(g, opts.despike_k)
        rep["spike_cells_removed"] = n
    if opts.surface_smoothing > 0:
        g = g.like(nan_gaussian(g.z, opts.surface_smoothing))
    zmin, zmax = np.nanmin(g.z), np.nanmax(g.z)
    first = opts.base + np.ceil((zmin - opts.base) / opts.interval) * opts.interval
    levels = np.arange(first, zmax + 1e-9, opts.interval)
    lines = trace(g, levels)
    rep["traced_lines"] = len(lines)

    tol = opts.simplify_tolerance or grid.cell / 4
    min_area = opts.min_closed_area or 4 * grid.cell ** 2
    min_len = opts.min_length or 3 * grid.cell
    cleaned = []
    dropped = 0
    for ln in lines:
        if ln.closed and _area(ln.xy) < min_area or _length(ln.xy) < min_len:
            dropped += 1
            continue
        xy = remove_spike_vertices(ln.xy, opts.spike_angle_deg, ln.closed)
        xy = douglas_peucker(xy, tol)
        if len(xy) >= 2:
            cleaned.append(ContourLine(ln.level, xy, ln.closed, raw=ln.xy))
    rep["fragments_removed"] = dropped

    smoothed = _smooth_constrained(cleaned, opts) if opts.line_smoothing != "none" else cleaned
    for ln in smoothed:
        idx = round((ln.level - opts.base) / opts.interval)
        ln.major = opts.major_every > 0 and idx % opts.major_every == 0
    cs = ContourSet(smoothed, opts.interval, opts.major_every, grid.crs, rep)
    rep["crossings_after"] = count_crossings(cs)
    rep["output_lines"] = len(smoothed)
    rep["levels"] = len(cs.levels())
    return cs


def _smooth_one(ln, opts, strength):
    if strength < 0:
        return ln.raw if ln.raw is not None else ln.xy
    if strength == 0:
        return ln.xy
    if opts.line_smoothing == "gaussian":
        return gaussian_line(ln.xy, strength, ln.closed)
    return chaikin(ln.xy, strength, ln.closed)


def _smooth_constrained(lines, opts):
    """Smooth every line, then iteratively back off the smoothing of any pair of lines that
    cross (or any self-intersecting line) until the set is topologically clean. Strength -1
    is the raw marching-squares trace, which is crossing-free by construction."""
    if not opts.prevent_crossing:
        return [ContourLine(l.level, _smooth_one(l, opts, opts.smoothing_iterations), l.closed, raw=l.raw) for l in lines]
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    n = len(lines)
    strength = np.full(n, opts.smoothing_iterations)
    xy = [_smooth_one(l, opts, opts.smoothing_iterations) for l in lines]
    levels = np.array([l.level for l in lines])
    dirty = np.ones(n, bool)
    while True:  # terminates: every pass lowers the strength of at least one line
        geoms = [LineString(p) for p in xy]
        tree = STRtree(geoms)
        bad = np.zeros(n, bool)
        for i in np.nonzero(dirty)[0]:
            if not geoms[i].is_simple:
                bad[i] = True
            for j in tree.query(geoms[i]):
                if j != i and levels[j] != levels[i] and geoms[i].intersects(geoms[j]):
                    bad[i] = bad[j] = True
        bad &= strength > -1
        if not bad.any():
            break
        strength[bad] -= 1
        for i in np.nonzero(bad)[0]:
            xy[i] = _smooth_one(lines[i], opts, int(strength[i]))
        dirty = bad.copy()
        # neighbours of changed lines must be re-checked as well (old and new footprint)
        for i in np.nonzero(bad)[0]:
            dirty[tree.query(geoms[i])] = True
            dirty[tree.query(LineString(xy[i]))] = True
    opts.__dict__.setdefault("_stats", {})["smoothing_reduced"] = int((strength < opts.smoothing_iterations).sum())
    return [ContourLine(l.level, xy[i], l.closed, raw=l.raw) for i, l in enumerate(lines)]


def opts_buffer(geom):
    minx, miny, maxx, maxy = geom.bounds
    return max(maxx - minx, maxy - miny) * 0.05 + 1e-6


def count_crossings(cs: ContourSet) -> int:
    """Number of intersecting pairs of contours at different levels (must be 0)."""
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    geoms = [LineString(l.xy) for l in cs.lines if len(l.xy) >= 2]
    lv = [l.level for l in cs.lines if len(l.xy) >= 2]
    if not geoms:
        return 0
    tree = STRtree(geoms)
    n = 0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            if j > i and lv[j] != lv[i] and g.intersects(geoms[j]):
                n += 1
    return n


# ----------------------------------------------------------- export
def to_geojson(cs: ContourSet) -> dict:
    feats = [{"type": "Feature", "properties": {"elevation": ln.level, "type": "index" if ln.major else "intermediate"},
              "geometry": {"type": "LineString", "coordinates": ln.xy.round(4).tolist()}} for ln in cs.lines]
    fc = {"type": "FeatureCollection", "features": feats}
    if cs.crs:
        fc["crs"] = {"type": "name", "properties": {"name": cs.crs}}
    return fc


def to_dxf(cs: ContourSet, path, z_as_elevation=True, labels=True):
    """AutoCAD DXF with CONTOUR_INDEX / CONTOUR_INTER layers, 3D polylines at contour elevation."""
    import ezdxf
    doc = ezdxf.new("R2010")
    doc.layers.add("CONTOUR_INDEX", color=1)      # red-brown index contours
    doc.layers.add("CONTOUR_INTER", color=8)
    doc.layers.add("CONTOUR_LABELS", color=7)
    msp = doc.modelspace()
    for ln in cs.lines:
        layer = "CONTOUR_INDEX" if ln.major else "CONTOUR_INTER"
        pl = msp.add_lwpolyline(ln.xy.tolist(), dxfattribs={"layer": layer, "elevation": ln.level if z_as_elevation else 0},
                                close=ln.closed)
        if labels and ln.major and len(ln.xy) > 3:
            m = len(ln.xy) // 2
            a, b = ln.xy[m - 1], ln.xy[m]
            ang = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
            if ang > 90 or ang < -90:
                ang += 180
            msp.add_text(f"{ln.level:g}", dxfattribs={"layer": "CONTOUR_LABELS", "height": max(cs.interval * 0.8, 0.5),
                                                      "rotation": ang, "insert": (*ln.xy[m], ln.level)})
    doc.saveas(path)
    return path


def to_shapefile(cs: ContourSet, path):
    import json
    from pathlib import Path
    p = Path(path).with_suffix(".geojson")
    p.write_text(json.dumps(to_geojson(cs)))
    return p
