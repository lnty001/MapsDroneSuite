"""Surface analysis: morphometry, hydrology, visibility and sections from any DEM / DSM / DTM.

* Slope (degrees / percent), aspect, profile and plan curvature
* Ruggedness: TRI (Riley et al., 1999), TPI (Weiss, 2001), VRM (Sappington et al., 2007)
* Drainage: depression filling by priority-flood (Barnes et al., 2014), D8 flow, catchment area,
  stream lines, topographic wetness index, catchment of an outlet
* Ponding map (where water collects, depth and volume) and flooding to a given water level
* Viewshed (line of sight with curvature and refraction)
* Cross-sections and long-sections along any line

Every function returns a :class:`Grid` on the same frame as its input, or plain rows for the results table.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage

from .surface import Grid, nan_gaussian

D8 = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
HYDRO_MAX_CELLS = 1_500_000


# ------------------------------------------------------------------ grid helpers
def coarsen(grid: Grid, factor: int, stat: str = "mean") -> Grid:
    """Aggregate ``factor`` x ``factor`` cells (mean, max or min), ignoring no-data."""
    factor = int(factor)
    if factor <= 1:
        return grid
    nr, nc = grid.shape
    R, C = int(np.ceil(nr / factor)), int(np.ceil(nc / factor))
    z = np.pad(grid.z, ((0, R * factor - nr), (0, C * factor - nc)), constant_values=np.nan)
    b = z.reshape(R, factor, C, factor)
    ok = np.isfinite(b)
    n = ok.sum(axis=(1, 3))
    if stat == "mean":
        out = np.where(ok, b, 0.0).sum(axis=(1, 3)) / np.maximum(n, 1)
    elif stat == "max":
        out = np.where(ok, b, -np.inf).max(axis=(1, 3))
    else:
        out = np.where(ok, b, np.inf).min(axis=(1, 3))
    out = np.where(n > 0, out, np.nan)
    return Grid(out, grid.x0, grid.y0, grid.cell * factor, grid.crs, grid.name, dict(grid.meta))


def limit_cells(grid: Grid, cell: float | None = None, max_cells: int = 4_000_000, stat: str = "mean") -> Grid:
    """Bring a grid to the requested cell (a whole multiple of its own) and under ``max_cells``."""
    f = max(int(round(cell / grid.cell)), 1) if cell else 1
    f = max(f, int(np.ceil(np.sqrt(grid.z.size / max_cells))))
    return coarsen(grid, f, stat)


def sample_grid(grid: Grid, x, y) -> np.ndarray:
    """Bilinear sample that ignores no-data neighbours and returns NaN outside the grid."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    c = (x - grid.x0) / grid.cell - 0.5
    r = (grid.y0 - y) / grid.cell - 0.5
    nr, nc = grid.shape
    inside = (c >= -0.5) & (c <= nc - 0.5) & (r >= -0.5) & (r <= nr - 0.5)
    c, r = np.clip(c, 0, nc - 1), np.clip(r, 0, nr - 1)
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    c1, r1 = np.minimum(c0 + 1, nc - 1), np.minimum(r0 + 1, nr - 1)
    fc, fr = c - c0, r - r0
    num, den = np.zeros(c.shape), np.zeros(c.shape)
    for rr, cc, w in ((r0, c0, (1 - fr) * (1 - fc)), (r0, c1, (1 - fr) * fc), (r1, c0, fr * (1 - fc)), (r1, c1, fr * fc)):
        v = grid.z[rr, cc]
        ok = np.isfinite(v)
        num += np.where(ok, v, 0.0) * w
        den += ok * w
    return np.where(inside & (den >= 0.5), num / np.maximum(den, 1e-12), np.nan)


def resample_to(grid: Grid, ref: Grid) -> Grid:
    """Resample ``grid`` onto the frame of ``ref``."""
    if grid.shape == ref.shape and np.allclose([grid.x0, grid.y0, grid.cell], [ref.x0, ref.y0, ref.cell], atol=1e-6):
        return grid
    f = int(ref.cell // grid.cell)
    X, Y = ref.mesh()
    out = ref.like(sample_grid(coarsen(grid, f) if f > 1 else grid, X, Y), grid.name)
    out.meta = dict(grid.meta)
    return out


def _derived(grid: Grid, z, label, cmap, unit="", **meta) -> Grid:
    g = Grid(z, grid.x0, grid.y0, grid.cell, grid.crs, f"{label} {grid.name}".strip())
    g.meta.update(analysis=label, cmap=cmap, unit=unit, **meta)
    return g


def _grad(z, cell):
    """dz/dEast and dz/dNorth."""
    gr, gc = np.gradient(z, cell)
    return gc, -gr


# ------------------------------------------------------------------ morphometry
def slope(grid: Grid, unit: str = "degrees") -> Grid:
    p, q = _grad(grid.z, grid.cell)
    t = np.hypot(p, q)
    if unit == "percent":
        return _derived(grid, t * 100, "Slope %", "magma", "%")
    return _derived(grid, np.degrees(np.arctan(t)), "Slope °", "magma", "°")


def aspect(grid: Grid, flat_deg: float = 0.5) -> Grid:
    """Downslope direction as an azimuth from grid north (0-360°, clockwise); flat cells are no-data."""
    p, q = _grad(grid.z, grid.cell)
    a = np.degrees(np.arctan2(-p, -q)) % 360
    a[np.hypot(p, q) < np.tan(np.radians(flat_deg))] = np.nan
    return _derived(grid, a, "Aspect", "twilight", "° azimuth", vmin=0.0, vmax=360.0)


def curvature(grid: Grid, kind: str = "profile", smooth: float = 1.0) -> Grid:
    """Profile (down the slope) or plan (contour) curvature in 1/m; positive = convex (crests, noses)."""
    z = nan_gaussian(grid.z, smooth) if smooth else grid.z
    p, q = _grad(z, grid.cell)
    r, s = _grad(p, grid.cell)
    _, t = _grad(q, grid.cell)
    g2 = p * p + q * q
    flat = g2 < 1e-8
    g2s = np.where(flat, 1.0, g2)
    if kind == "profile":
        k = -(p * p * r + 2 * p * q * s + q * q * t) / (g2s * (1 + g2s) ** 1.5)
    else:
        k = -(q * q * r - 2 * p * q * s + p * p * t) / g2s ** 1.5
    k = np.where(flat, 0.0, k)
    k[~np.isfinite(z)] = np.nan
    lim = float(np.nanpercentile(np.abs(k), 98)) or 1e-6
    return _derived(grid, k, f"{kind.capitalize()} curvature", "RdBu_r", "1/m", vmin=-lim, vmax=lim)


def _box_mean(z, size):
    ok = np.isfinite(z)
    num = ndimage.uniform_filter(np.where(ok, z, 0.0), size, mode="constant")
    den = ndimage.uniform_filter(ok.astype(float), size, mode="constant")
    out = num / np.maximum(den, 1e-9)
    out[~ok] = np.nan
    return out


def tpi(grid: Grid, radius_m: float = 10.0) -> Grid:
    """Topographic position index: height above (+) or below (-) the mean of the neighbourhood."""
    n = 2 * max(int(round(radius_m / grid.cell)), 1) + 1
    ref = float(np.nanmean(grid.z))
    z = grid.z - ref
    ok = np.isfinite(z)
    # the cell itself is left out of the neighbourhood mean
    cnt = ndimage.uniform_filter(ok.astype(float), n, mode="constant") * n * n
    tot = _box_mean(z, n) * cnt
    k = z - (tot - z) / np.maximum(cnt - 1, 1)
    lim = float(np.nanpercentile(np.abs(k), 98)) or 1e-6
    return _derived(grid, k, "TPI", "RdBu_r", "m", vmin=-lim, vmax=lim, radius_m=radius_m)


def tri(grid: Grid) -> Grid:
    """Terrain ruggedness index: root of the summed squared height differences to the 8 neighbours."""
    z = np.pad(grid.z, 1, constant_values=np.nan)
    c = z[1:-1, 1:-1]
    acc = np.zeros(c.shape)
    for dr, dc in D8:
        d = z[1 + dr:z.shape[0] - 1 + dr, 1 + dc:z.shape[1] - 1 + dc] - c
        acc += np.where(np.isfinite(d), d, 0.0) ** 2
    out = np.sqrt(acc)
    out[~np.isfinite(c)] = np.nan
    return _derived(grid, out, "TRI", "inferno", "m")


def roughness(grid: Grid, window: int = 5) -> Grid:
    """Vector ruggedness measure: 0 = smooth plane at any slope, towards 1 = broken ground."""
    p, q = _grad(grid.z, grid.cell)
    n = np.sqrt(1 + p * p + q * q)
    v = [_box_mean(a, window) for a in (-p / n, -q / n, 1 / n)]
    out = np.clip(1 - np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2), 0, 1)
    return _derived(grid, out, "Roughness (VRM)", "inferno", "")


SLOPE_CLASSES = (0, 2, 5, 10, 15, 25, 35, 45, 60, 90)


def slope_table(grid: Grid, edges=SLOPE_CLASSES) -> list[dict]:
    """Plan area and true surface area by slope class."""
    p, q = _grad(grid.z, grid.cell)
    t = np.hypot(p, q)
    s = np.degrees(np.arctan(t))
    a = grid.cell ** 2
    total = max(float(np.isfinite(s).sum() * a), 1e-9)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & ((s < hi) | (hi == edges[-1]))
        rows.append({"Slope class (°)": f"{lo:g} - {hi:g}", "Plan area (m²)": float(m.sum() * a),
                     "Surface area (m²)": float(np.sqrt(1 + t[m] ** 2).sum() * a), "Share %": float(m.sum() * a / total * 100)})
    return rows


# ------------------------------------------------------------------ hydrology
def _hydro_grid(grid: Grid) -> Grid:
    return limit_cells(grid, max_cells=HYDRO_MAX_CELLS)


def _priority_flood(z, eps):
    """Fill depressions so every cell drains to the edge (or to a no-data border). Returns filled z, pop order."""
    nr, nc = z.shape
    W = nc + 2
    pad = np.pad(z, 1, constant_values=np.nan)
    flat = pad.ravel()
    done = ~np.isfinite(flat)
    offs = [dr * W + dc for dr, dc in D8]
    valid = np.isfinite(pad)
    edge = valid & ~ndimage.binary_erosion(valid, np.ones((3, 3)))
    filled = flat.tolist()
    closed = bytearray(done.astype(np.uint8).tobytes())
    heap = []
    for i in np.flatnonzero(edge.ravel()).tolist():
        heap.append((filled[i], i))
        closed[i] = 1
    heapq.heapify(heap)
    order = []
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        h, i = pop(heap)
        order.append(i)
        low = h + eps
        for o in offs:
            j = i + o
            if not closed[j]:
                closed[j] = 1
                v = filled[j]
                if v < low:
                    filled[j] = v = low
                push(heap, (v, j))
    return np.array(filled).reshape(pad.shape), np.array(order, dtype=np.int64), W


def _receivers(filled, cell):
    """Padded flat index of the steepest D8 downslope neighbour, -1 at outlets."""
    nr, nc = filled.shape
    best = np.zeros((nr - 2, nc - 2))
    rec = np.full((nr - 2, nc - 2), -1, dtype=np.int64)
    c = filled[1:-1, 1:-1]
    base = np.arange(nr * nc, dtype=np.int64).reshape(nr, nc)[1:-1, 1:-1]
    for dr, dc in D8:
        nb = filled[1 + dr:nr - 1 + dr, 1 + dc:nc - 1 + dc]
        d = (c - nb) / (cell * np.hypot(dr, dc))
        m = np.nan_to_num(d, nan=-1.0) > best
        best[m] = d[m]
        rec[m] = base[m] + dr * nc + dc
    out = np.full(nr * nc, -1, dtype=np.int64)
    out[base.ravel()] = rec.ravel()
    return out


def drainage(grid: Grid, stream_area_m2: float = 1000.0) -> dict:
    """Filled surface, catchment area, wetness index, ponding depth and stream lines (D8).

    The grid is coarsened to at most 1.5 million cells first; the cell used is in ``cell_m``."""
    g = _hydro_grid(grid)
    fill0, order, W = _priority_flood(g.z, 0.0)
    filled, order, W = _priority_flood(g.z, 1e-6)
    rec = _receivers(filled, g.cell)
    recl = rec.tolist()
    acc = [0] * len(recl)
    for i in order[::-1].tolist():          # upstream cells first
        acc[i] += 1
        j = recl[i]
        if j >= 0:
            acc[j] += acc[i]
    unpad = lambda a: a.reshape(filled.shape)[1:-1, 1:-1]
    a = unpad(np.array(acc, float)) * g.cell ** 2
    a[~np.isfinite(g.z)] = np.nan
    p, q = _grad(g.z, g.cell)
    twi = np.log((a / g.cell) / np.maximum(np.hypot(p, q), 1e-3))
    depth = unpad(fill0) - g.z
    depth[~(depth > 1e-9)] = np.nan
    streams = _stream_lines(a, rec, g, stream_area_m2)
    area = _derived(g, np.log10(np.maximum(a, g.cell ** 2)), "Flow accumulation", "Blues", "log10 m²")
    return {"accumulation": area, "catchment_m2": _derived(g, a, "Catchment area", "Blues", "m²"),
            "wetness": _derived(g, twi, "Wetness index (TWI)", "YlGnBu", ""),
            "ponding": _derived(g, depth, "Ponding depth", "Blues", "m"), "streams": streams, "receivers": rec,
            "order": order, "grid": g, "cell_m": g.cell}


def _stream_lines(area, rec, g, threshold):
    """Trace channels from their heads and confluences to the next confluence or outlet."""
    nr, nc = area.shape
    W = nc + 2
    is_stream = np.zeros((nr + 2) * W, bool)
    pad = np.zeros((nr + 2, W), bool)
    pad[1:-1, 1:-1] = np.nan_to_num(area) >= threshold
    is_stream = pad.ravel()
    idx = np.flatnonzero(is_stream)
    down = rec[idx]
    ups = np.bincount(down[down >= 0], minlength=len(is_stream))
    starts = idx[(ups[idx] == 0) | (ups[idx] > 1)]
    lines = []
    for s in starts.tolist():
        path = [s]
        cur = int(rec[s])
        while cur >= 0 and is_stream[cur]:
            path.append(cur)
            if ups[cur] > 1:
                break
            cur = int(rec[cur])
        if len(path) >= 2:
            k = np.array(path)
            r, c = k // W - 1, k % W - 1
            lines.append(np.column_stack([g.x0 + (c + 0.5) * g.cell, g.y0 - (r + 0.5) * g.cell, g.z[r, c]]))
    return lines


def catchment(dr: dict, x: float, y: float, snap_m: float = 5.0) -> tuple[np.ndarray, float]:
    """Cells draining through (x, y), snapped to the largest channel within ``snap_m``.
    A point inside a closed hollow (a pit, a pond) gives everything that drains into that hollow."""
    g, rec, order = dr["grid"], dr["receivers"], dr["order"]
    nr, nc = g.shape
    W = nc + 2
    r, c = int((g.y0 - y) / g.cell), int((x - g.x0) / g.cell)
    if not (0 <= r < nr and 0 <= c < nc):
        raise ValueError("The outlet point is outside the surface")
    hollow, _ = ndimage.label(np.nan_to_num(dr["ponding"].z) > 0.01, structure=np.ones((3, 3)))
    k = int(round(snap_m / g.cell))
    r0, c0 = max(r - k, 0), max(c - k, 0)
    win = np.nan_to_num(dr["catchment_m2"].z[r0:r + k + 1, c0:c + k + 1], nan=-1)
    i, j = np.unravel_index(int(np.argmax(win)), win.shape)
    start = np.zeros((nr + 2, W), np.uint8)
    if hollow[r, c]:
        start[1:-1, 1:-1] = hollow == hollow[r, c]
    else:
        start[r0 + i + 1, c0 + j + 1] = 1
    inside = bytearray(start.tobytes())
    recl = rec.tolist()
    for n in order.tolist():                # downstream cells first
        d = recl[n]
        if d >= 0 and inside[d]:
            inside[n] = 1
    mask = np.frombuffer(bytes(inside), np.uint8).reshape(nr + 2, W)[1:-1, 1:-1].astype(bool)
    return mask, float(mask.sum() * g.cell ** 2)


def pond_table(ponding: Grid, dem: Grid, min_depth=0.05, min_area=5.0) -> list[dict]:
    """Closed depressions deeper than ``min_depth``: area, depth, volume, position, spill level."""
    d = np.nan_to_num(ponding.z)
    lab, n = ndimage.label(d >= min_depth, structure=np.ones((3, 3)))
    if not n:
        return []
    ids = np.arange(1, n + 1)
    a = ponding.cell ** 2
    area = ndimage.sum(lab > 0, lab, ids) * a
    vol = ndimage.sum(d, lab, ids) * a
    deep = ndimage.maximum_position(d, lab, ids)
    rows = []
    for k in np.argsort(-vol):
        if area[k] < min_area:
            continue
        r, c = deep[k]
        rows.append({"E": float(ponding.xs[c]), "N": float(ponding.ys[r]), "Area (m²)": float(area[k]),
                     "Max depth (m)": float(d[r, c]), "Volume (m³)": float(vol[k]), "Spill level (m)": float(dem.z[r, c] + d[r, c])})
    return [{"Pond": i + 1, **r} for i, r in enumerate(rows)]


def flood(grid: Grid, level: float, seed=None) -> tuple[Grid, dict]:
    """Water depth at a level. With ``seed`` (x, y) only ground connected to that point is flooded."""
    wet = np.isfinite(grid.z) & (grid.z < level)
    if seed is not None:
        r, c = int((grid.y0 - seed[1]) / grid.cell), int((seed[0] - grid.x0) / grid.cell)
        if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]) or not wet[r, c]:
            raise ValueError("The starting point is not below the water level")
        lab, _ = ndimage.label(wet, structure=np.ones((3, 3)))
        wet = lab == lab[r, c]
    d = np.where(wet, level - grid.z, np.nan)
    a = grid.cell ** 2
    touches = bool(wet[0].any() or wet[-1].any() or wet[:, 0].any() or wet[:, -1].any()
                   or (wet & ndimage.binary_dilation(~np.isfinite(grid.z))).any())
    row = {"Water level (m)": float(level), "Area (m²)": float(wet.sum() * a), "Volume (m³)": float(np.nansum(d) * a),
           "Max depth (m)": float(np.nanmax(d)) if wet.any() else 0.0,
           "Reaches edge of survey": "yes (volume is a minimum)" if touches else "no"}
    return _derived(grid, d, f"Flood to {level:g} m", "Blues", "m"), row


# ------------------------------------------------------------------ visibility
def viewshed(grid: Grid, x: float, y: float, observer_h=1.7, target_h=0.0, radius=None, refraction=0.13) -> tuple[Grid, dict]:
    """Cells visible from (x, y). Rays run to every perimeter cell; earth curvature and refraction included."""
    g = limit_cells(grid, max_cells=1_000_000, stat="max")
    nr, nc = g.shape
    r0, c0 = int((g.y0 - y) / g.cell), int((x - g.x0) / g.cell)
    ground = float(sample_grid(grid, [x], [y])[0])
    if not np.isfinite(ground):
        raise ValueError("The observer is outside the surface")
    eye = ground + observer_h
    per = np.vstack([np.column_stack([np.zeros(nc), np.arange(nc)]), np.column_stack([np.full(nc, nr - 1), np.arange(nc)]),
                     np.column_stack([np.arange(nr), np.zeros(nr)]), np.column_stack([np.arange(nr), np.full(nr, nc - 1)])])
    vis = np.zeros((nr, nc), bool)
    r0, c0 = min(r0, nr - 1), min(c0, nc - 1)
    vis[r0, c0] = True
    for s in range(0, len(per), 512):
        v = per[s:s + 512] - [r0, c0]
        n = int(np.ceil(np.abs(v).max())) or 1
        length = np.maximum(np.abs(v).max(1), 1e-9)
        t = np.arange(1, n + 1)[None, :] / length[:, None]          # one cell per step on the long axis
        ok = t <= 1.0 + 1e-9
        rr = np.clip(np.floor(r0 + v[:, :1] * t + 0.5), 0, nr - 1).astype(int)
        cc = np.clip(np.floor(c0 + v[:, 1:] * t + 0.5), 0, nc - 1).astype(int)
        dist = np.hypot((rr - r0), (cc - c0)) * g.cell
        z = g.z[rr, cc]
        drop = dist ** 2 * (1 - refraction) / (2 * 6_371_000.0)
        d = np.maximum(dist, 1e-6)
        block = np.where(np.isfinite(z) & ok, (z - drop - eye) / d, -np.inf)
        prev = np.maximum.accumulate(block, axis=1)
        prev = np.concatenate([np.full((len(v), 1), -np.inf), prev[:, :-1]], axis=1)
        see = ok & np.isfinite(z) & ((z + target_h - drop - eye) / d >= prev - 1e-9)
        if radius:
            see &= dist <= radius
        vis[rr[see], cc[see]] = True
    valid = np.isfinite(g.z)
    if radius:
        X, Y = g.mesh()
        valid &= np.hypot(X - x, Y - y) <= radius
    out = np.where(valid, vis.astype(float), np.nan)
    a = g.cell ** 2
    row = {"Observer E": float(x), "Observer N": float(y), "Eye level (m)": eye, "Visible (m²)": float((vis & valid).sum() * a),
           "Hidden (m²)": float((~vis & valid).sum() * a), "Visible %": float((vis & valid).sum() / max(valid.sum(), 1) * 100),
           "Cell used (m)": g.cell}
    return _derived(g, out, "Viewshed", "RdYlGn", "1 = visible", vmin=0.0, vmax=1.0), row


# ------------------------------------------------------------------ sections
def profile(surfaces, line, step: float | None = None) -> dict:
    """Heights of one or more surfaces along a polyline. Returns chainage, xy and one height array per surface."""
    surfaces = surfaces if isinstance(surfaces, (list, tuple)) else [surfaces]
    line = np.asarray(line, float)[:, :2]
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    line = np.vstack([line[:1], line[1:][seg > 0]])
    seg = seg[seg > 0]
    if not len(seg):
        raise ValueError("The section line needs at least two different points")
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    step = step or min(s.cell for s in surfaces)
    ch = np.linspace(0, cum[-1], max(int(np.ceil(cum[-1] / step)), 1) + 1)
    x, y = np.interp(ch, cum, line[:, 0]), np.interp(ch, cum, line[:, 1])
    return {"chainage": ch, "x": x, "y": y, "z": {s.name: sample_grid(s, x, y) for s in surfaces}}


def profile_stats(ch, z) -> dict:
    ok = np.isfinite(z)
    if ok.sum() < 2:
        raise ValueError("The section line does not cross the surface")
    c, h = np.asarray(ch)[ok], np.asarray(z)[ok]
    dz, dc = np.diff(h), np.diff(c)
    return {"Length (m)": float(c[-1] - c[0]), "Start Z": float(h[0]), "End Z": float(h[-1]), "Min Z": float(h.min()),
            "Max Z": float(h.max()), "Climb (m)": float(dz[dz > 0].sum()), "Descent (m)": float(-dz[dz < 0].sum()),
            "Mean gradient %": float((h[-1] - h[0]) / (c[-1] - c[0]) * 100),
            "Surface length (m)": float(np.hypot(dz, dc).sum())}
