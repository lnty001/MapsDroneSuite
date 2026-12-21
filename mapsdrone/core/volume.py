"""Volume computation for stockpiles, pits, dumps, heap leach pads, tailings and water bodies.

Methods (all reported side by side so results can be cross-checked):

* **TIN prism** (exact for the triangulated surface): each triangle contributes
  area x mean height of its three vertices above the base. Triangles cut by the
  base are split exactly along the zero line so cut and fill are separated
  without the bias of averaging.
* **Grid prismoidal** (Simpson-weighted 2D composite rule over a fine grid).
* **Grid average-height** (cell area x height, the common "grid method").
* **Average end area** and **prismoidal (Simpson)** from cross sections, as in
  traditional earthworks and mine reconciliation.

Base (reference) surfaces for stockpiles:
  'lowest'      - horizontal plane at the lowest toe point
  'average'     - horizontal plane at the mean toe elevation
  'plane'       - best-fit (least squares) tilted plane through the toe
  'triangulated'- TIN through the toe line vertices (best for piles on slopes)
  'elevation'   - user supplied fixed elevation (e.g. pit floor, spillway level)
  Grid          - any other surface (previous survey, design, original ground)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Delaunay

from .surface import Grid, build_tin


@dataclass
class VolumeResult:
    name: str
    method: str
    base: str
    cut_m3: float           # material below base / removed (surface below reference)
    fill_m3: float          # material above base (stockpile volume)
    net_m3: float
    area_2d_m2: float
    area_3d_m2: float = 0.0
    max_height: float = 0.0
    density_t_m3: float | None = None
    swell_factor: float = 1.0
    details: dict = field(default_factory=dict)

    @property
    def tonnes(self):
        if not self.density_t_m3:
            return None
        return self.fill_m3 * self.density_t_m3 / self.swell_factor

    def as_row(self):
        return {"Name": self.name, "Method": self.method, "Base": self.base, "Fill (m³)": round(self.fill_m3, 2),
                "Cut (m³)": round(self.cut_m3, 2), "Net (m³)": round(self.net_m3, 2),
                "2D area (m²)": round(self.area_2d_m2, 2), "3D area (m²)": round(self.area_3d_m2, 2),
                "Max height (m)": round(self.max_height, 3),
                "Tonnes": None if self.tonnes is None else round(self.tonnes, 1)}


# ------------------------------------------------------------------ polygon helpers
def polygon_mask(grid: Grid, polygon) -> np.ndarray:
    from matplotlib.path import Path
    X, Y = grid.mesh()
    return Path(np.asarray(polygon)[:, :2]).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)


def polygon_area(poly):
    p = np.asarray(poly)[:, :2]
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def base_from_toe(grid: Grid, toe, mode="triangulated", elevation=None):
    """Return a function base(x, y) -> z built from the toe polygon."""
    toe = np.asarray(toe, float)
    if toe.shape[1] < 3 or np.isnan(toe[:, 2]).any():
        z = grid.sample(toe[:, 0], toe[:, 1])
        toe = np.column_stack([toe[:, :2], z])
    toe = toe[np.isfinite(toe[:, 2])]
    zt = toe[:, 2]
    if mode == "lowest":
        v = float(zt.min())
        return (lambda x, y: np.full(np.shape(x), v)), f"Lowest toe point ({v:.3f} m)"
    if mode == "average":
        v = float(zt.mean())
        return (lambda x, y: np.full(np.shape(x), v)), f"Mean toe elevation ({v:.3f} m)"
    if mode == "elevation":
        v = float(elevation)
        return (lambda x, y: np.full(np.shape(x), v)), f"Fixed elevation {v:.3f} m"
    if mode == "plane":
        A = np.column_stack([np.ones(len(toe)), toe[:, 0], toe[:, 1]])
        c, *_ = np.linalg.lstsq(A, zt, rcond=None)
        return (lambda x, y: c[0] + c[1] * np.asarray(x) + c[2] * np.asarray(y)), "Best-fit plane through toe"
    if mode == "triangulated":
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        lin = LinearNDInterpolator(toe[:, :2], zt)
        near = NearestNDInterpolator(toe[:, :2], zt)
        def f(x, y):
            v = lin(x, y)
            m = np.isnan(v)
            if np.any(m):
                v = np.where(m, near(x, y), v)
            return v
        return f, "Triangulated toe surface"
    raise ValueError(mode)


# ------------------------------------------------------------------ grid methods
def _simpson_weights(n):
    w = np.ones(n)
    if n >= 3:
        w[1:-1:2] = 4
        w[2:-1:2] = 2
        if n % 2 == 0:  # even count: Simpson on first n-1, trapezoid on last panel
            w[-2] = (w[-2] + 1) if w[-2] == 2 else w[-2]
    return w


def grid_volume(top: Grid, base, polygon=None, name="Volume", method="average", base_label="") -> VolumeResult:
    """Grid volume. ``base`` is a Grid, a callable base(x, y) or a float elevation."""
    X, Y = top.mesh()
    if isinstance(base, Grid):
        bz = base.sample(X.ravel(), Y.ravel()).reshape(X.shape) if (base.shape != top.shape or base.x0 != top.x0 or base.y0 != top.y0) else base.z
        base_label = base_label or base.name
    elif callable(base):
        bz = base(X, Y)
    else:
        bz = np.full(X.shape, float(base))
        base_label = base_label or f"{float(base):.3f} m"
    dz = top.z - bz
    mask = np.isfinite(dz)
    if polygon is not None:
        mask &= polygon_mask(top, polygon)
    a = top.cell ** 2
    d = np.where(mask, dz, 0.0)
    if method == "simpson":
        wr = _simpson_weights(d.shape[0])[:, None]
        wc = _simpson_weights(d.shape[1])[None, :]
        w = wr * wc / 9.0
        w = np.where(mask, w, 0)
        # normalise so weights integrate the masked area exactly
        w *= mask.sum() / max(w.sum(), 1e-12)
        fill = float((np.clip(d, 0, None) * w).sum() * a)
        cut = float((np.clip(-d, 0, None) * w).sum() * a)
    else:
        fill = float(np.clip(d, 0, None).sum() * a)
        cut = float(np.clip(-d, 0, None).sum() * a)
    gy, gx = np.gradient(np.where(np.isfinite(top.z), top.z, 0), top.cell)
    a3 = float((np.sqrt(1 + gx ** 2 + gy ** 2) * mask).sum() * a)
    return VolumeResult(name, "Grid (Simpson)" if method == "simpson" else "Grid (cell average)", base_label,
                        cut, fill, fill - cut, float(mask.sum() * a), a3,
                        float(np.nanmax(np.where(mask, dz, np.nan))) if mask.any() else 0.0,
                        details={"cell_m": top.cell, "cells": int(mask.sum())})


# ------------------------------------------------------------------ exact TIN prism method
def _clip_triangle_by_sign(p, h):
    """Split a triangle (vertices p 3x2, heights h) at h=0. Returns (vol_pos, vol_neg, area_pos, area_neg)."""
    def tri_area(q):
        return 0.5 * abs((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))
    A = tri_area(p)
    if (h >= 0).all():
        return A * h.mean(), 0.0, A, 0.0
    if (h <= 0).all():
        return 0.0, -A * h.mean(), 0.0, A
    # one vertex on its own side
    s = np.sign(h)
    lone = int(np.argmax(s != np.median(s))) if (s > 0).sum() != (s < 0).sum() else int(np.argmax(s > 0))
    o = [i for i in range(3) if i != lone]
    t1 = h[lone] / (h[lone] - h[o[0]])
    t2 = h[lone] / (h[lone] - h[o[1]])
    q1 = p[lone] + t1 * (p[o[0]] - p[lone])
    q2 = p[lone] + t2 * (p[o[1]] - p[lone])
    small = np.array([p[lone], q1, q2])
    a_small = tri_area(small)
    v_small = a_small * h[lone] / 3.0  # tetra-like wedge: mean of (h, 0, 0)
    # remainder volume = total signed volume minus small part
    v_total = A * h.mean()
    v_rest = v_total - v_small
    if h[lone] > 0:
        return v_small, -v_rest, a_small, A - a_small
    return v_rest, -v_small, A - a_small, a_small


def tin_volume(xyz, base, polygon=None, name="Volume", base_label="", max_edge=None, breaklines=None) -> VolumeResult:
    """Exact TIN prism volume between a triangulated surface and a base."""
    xyz = np.asarray(xyz, float)
    if polygon is not None:
        from matplotlib.path import Path
        poly = np.asarray(polygon, float)
        inside = Path(poly[:, :2]).contains_points(xyz[:, :2])
        # include polygon vertices so the TIN covers the boundary exactly
        bz = poly[:, 2] if poly.shape[1] > 2 and np.isfinite(poly[:, 2]).all() else _interp_at(xyz, poly[:, :2])
        xyz = np.vstack([xyz[inside], np.column_stack([poly[:, :2], bz])])
    tin = build_tin(xyz, max_edge, breaklines)
    P = tin.points
    T = tin.triangles
    if polygon is not None:
        from matplotlib.path import Path
        cent = P[T, :2].mean(1)
        T = T[Path(np.asarray(polygon)[:, :2]).contains_points(cent)]
    if isinstance(base, Grid):
        hb = base.sample(P[:, 0], P[:, 1])
        base_label = base_label or base.name
    elif callable(base):
        hb = base(P[:, 0], P[:, 1])
    else:
        hb = np.full(len(P), float(base))
        base_label = base_label or f"{float(base):.3f} m"
    h = P[:, 2] - hb
    vp = vn = ap = an = 0.0
    tri_p, tri_h = P[T, :2], h[T]
    pos = (tri_h >= 0).all(1)
    neg = (tri_h <= 0).all(1) & ~pos
    mixed = ~(pos | neg)
    def areas(tp):
        return 0.5 * np.abs((tp[:, 1, 0] - tp[:, 0, 0]) * (tp[:, 2, 1] - tp[:, 0, 1]) - (tp[:, 2, 0] - tp[:, 0, 0]) * (tp[:, 1, 1] - tp[:, 0, 1]))
    A_pos, A_neg = areas(tri_p[pos]), areas(tri_p[neg])
    vp += float((A_pos * tri_h[pos].mean(1)).sum())
    vn += float(-(A_neg * tri_h[neg].mean(1)).sum())
    ap += float(A_pos.sum())
    an += float(A_neg.sum())
    for tp, th in zip(tri_p[mixed], tri_h[mixed]):
        a, b, c, d = _clip_triangle_by_sign(tp, th)
        vp += a; vn += b; ap += c; an += d
    a3 = float(0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum())
    return VolumeResult(name, "TIN prism (exact)", base_label, vn, vp, vp - vn, ap + an, a3,
                        float(np.nanmax(h[np.unique(T)])) if len(T) else 0.0,
                        details={"triangles": int(len(T)), "points": int(len(P)), "fill_area_m2": ap, "cut_area_m2": an})


def _interp_at(xyz, xy):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    v = LinearNDInterpolator(xyz[:, :2], xyz[:, 2])(xy)
    m = np.isnan(v)
    if m.any():
        v[m] = NearestNDInterpolator(xyz[:, :2], xyz[:, 2])(xy[m])
    return v


# ------------------------------------------------------------------ cross sections
def section_areas(top: Grid, base, alignment, spacing, width, step=None):
    """Cut/fill areas of sections perpendicular to a 2D alignment polyline."""
    alignment = np.asarray(alignment, float)[:, :2]
    seg = np.diff(alignment, axis=0)
    L = np.r_[0, np.cumsum(np.hypot(*seg.T))]
    stations = np.arange(0, L[-1] + 1e-9, spacing)
    step = step or top.cell / 2
    offs = np.arange(-width / 2, width / 2 + 1e-9, step)
    res = []
    for s in stations:
        k = min(np.searchsorted(L, s, side="right") - 1, len(seg) - 1)
        t = (s - L[k]) / max(L[k + 1] - L[k], 1e-12)
        c = alignment[k] + t * seg[k]
        d = seg[k] / np.hypot(*seg[k])
        nrm = np.array([-d[1], d[0]])
        pts = c + offs[:, None] * nrm
        zt = top.sample(pts[:, 0], pts[:, 1])
        if isinstance(base, Grid):
            zb = base.sample(pts[:, 0], pts[:, 1])
        elif callable(base):
            zb = base(pts[:, 0], pts[:, 1])
        else:
            zb = np.full(len(pts), float(base))
        dz = np.nan_to_num(zt - zb)
        fill = float(np.trapezoid(np.clip(dz, 0, None), dx=step))
        cut = float(np.trapezoid(np.clip(-dz, 0, None), dx=step))
        res.append({"station": float(s), "fill_area": fill, "cut_area": cut, "offsets": offs, "top": zt, "base": zb})
    return res


def end_area_volume(sections) -> dict:
    """Average end area and prismoidal (Simpson's rule) volumes from equally spaced sections."""
    st = np.array([s["station"] for s in sections])
    out = {}
    for key in ("fill_area", "cut_area"):
        a = np.array([s[key] for s in sections])
        aea = float(np.sum((a[:-1] + a[1:]) / 2 * np.diff(st)))
        if len(a) >= 3:
            h = st[1] - st[0]
            n = len(a) if len(a) % 2 == 1 else len(a) - 1
            simp = h / 3 * (a[0] + a[n - 1] + 4 * a[1:n - 1:2].sum() + 2 * a[2:n - 1:2].sum())
            if n < len(a):
                simp += (a[-2] + a[-1]) / 2 * (st[-1] - st[-2])
        else:
            simp = aea
        out[key.replace("_area", "")] = {"average_end_area": aea, "prismoidal": float(simp)}
    return out


# ------------------------------------------------------------------ one-call stockpile
def stockpile(name, surface_xyz=None, surface_grid: Grid | None = None, toe=None, base_mode="triangulated",
              base_elevation=None, base_grid: Grid | None = None, density=None, swell=1.0, cell=None):
    """Compute a stockpile / dump / pad volume with all methods and a consistency check.

    Returns dict with 'results' (list of VolumeResult), 'recommended' and 'difference_pct'.
    """
    from .surface import make_surface
    if surface_grid is None:
        surface_grid = make_surface(surface_xyz, cell, "tin")
    if base_grid is not None:
        base, label = base_grid, base_grid.name
    else:
        base, label = base_from_toe(surface_grid, toe, base_mode, base_elevation)
    results = []
    if surface_xyz is not None:
        results.append(tin_volume(surface_xyz, base, toe, name, label))
    results.append(grid_volume(surface_grid, base, toe, name, "simpson", label))
    results.append(grid_volume(surface_grid, base, toe, name, "average", label))
    for r in results:
        r.density_t_m3, r.swell_factor = density, swell
    fills = np.array([r.fill_m3 for r in results])
    diff = float((fills.max() - fills.min()) / max(fills.mean(), 1e-9) * 100)
    return {"results": results, "recommended": results[0], "difference_pct": diff}


def surface_difference(new: Grid, old: Grid, polygon=None, name="Change") -> tuple[VolumeResult, Grid]:
    """Cut/fill between two surveys (e.g. monthly pit advance, dump growth, tailings deposition)."""
    X, Y = new.mesh()
    oz = old.sample(X.ravel(), Y.ravel()).reshape(X.shape)
    diff = new.like(new.z - oz, f"{name} (new - old)")
    r = grid_volume(new, old, polygon, name, "simpson", f"{old.name}")
    return r, diff


def water_storage_curve(grid: Grid, levels=None, polygon=None):
    """Elevation-area-capacity table for dams, reservoirs and tailings storage facilities."""
    z = grid.z.copy()
    if polygon is not None:
        z[~polygon_mask(grid, polygon)] = np.nan
    zmin, zmax = np.nanmin(z), np.nanmax(z)
    levels = np.linspace(zmin, zmax, 25) if levels is None else np.asarray(levels)
    a = grid.cell ** 2
    rows = []
    for lv in levels:
        depth = np.clip(lv - z, 0, None)
        wet = np.isfinite(z) & (z < lv)
        rows.append({"level": float(lv), "area_m2": float(wet.sum() * a), "volume_m3": float(np.nansum(depth) * a)})
    return rows
