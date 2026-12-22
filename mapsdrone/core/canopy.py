"""Canopy height modelling: vegetation heights, trees, crowns and cover.

CHM = DSM - DTM. Used on mines for clearing (bush volume and tree counts before stripping), rehabilitation
monitoring, vegetation on dam walls and heritage / protected tree registers.

Tree tops: local maxima in a window that widens with tree height (Popescu & Wynne, 2004 approach).
Crowns: watershed of the CHM from the tree tops, limited to a share of each tree's height.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .surface import Grid, nan_gaussian
from .terrain import D8, _derived, limit_cells, resample_to, sample_grid


def canopy_height_model(dsm: Grid, dtm: Grid, cell: float | None = None, max_height=60.0, fill_pits=True,
                        vegetation: Grid | None = None, veg_threshold=0.05) -> Grid:
    """CHM in metres above ground.

    ``vegetation`` is an optional greenness index (e.g. ExG from the orthophoto); cells below ``veg_threshold``
    are set to zero so buildings, plant and stockpiles are not counted as trees.
    Heights above ``max_height`` (birds, power lines, matching errors) become no-data; small negatives become 0.
    """
    top = limit_cells(dsm, cell, stat="max")
    ground = resample_to(dtm, top)
    if not np.isfinite(top.z - ground.z).any():
        raise ValueError("The DSM and DTM do not overlap. Check that both are in the same coordinate system.")
    h = top.z - ground.z
    neg = float((h < -0.3).sum() / np.isfinite(h).sum())
    h = np.where(h > max_height, np.nan, np.maximum(h, 0.0))
    if fill_pits:
        # a pit is a single cell far below its neighbours inside a crown
        zz = np.nan_to_num(h)
        med = ndimage.median_filter(zz, 3)
        pit = np.isfinite(h) & (med - zz > np.maximum(0.3 * med, 0.5))
        h[pit] = med[pit]
    if vegetation is not None:
        v = resample_to(vegetation, top).z
        green = ndimage.binary_closing(np.nan_to_num(v, nan=-9.0) >= veg_threshold, np.ones((3, 3)))
        h = np.where(np.isfinite(h) & ~green, 0.0, h)
    out = _derived(top, h, "CHM", "YlGn", "m above ground")
    out.name = "Canopy height model"
    out.meta.update(product="CHM", dsm=dsm.name, dtm=dtm.name, below_ground_share=neg, vmin=0.0, hide_below=0.3)
    return out


def detect_trees(chm: Grid, min_height=2.0, window_a=1.2, window_b=0.16, smooth_m=0.3, max_crown_m=20.0,
                 crown_share=0.3) -> dict:
    """Find trees and crowns. Search window diameter (m) = a + b x tree height.

    Returns {'trees': rows, 'tops': Nx3 (E, N, height), 'crowns': [Nx2 rings], 'labels': int raster}."""
    raw = np.nan_to_num(chm.z)
    z = np.nan_to_num(nan_gaussian(chm.z, smooth_m / chm.cell)) if smooth_m > 0 else raw
    radius = lambda h: np.minimum(np.maximum((window_a + window_b * h) / 2, chm.cell), max_crown_m / 2)
    peaks = (z == ndimage.maximum_filter(z, 3)) & (z >= min_height)
    lab, n = ndimage.label(peaks, structure=np.ones((3, 3)))   # a flat top counts once
    empty = {"trees": [], "tops": np.zeros((0, 3)), "crowns": [], "labels": np.zeros(z.shape, int)}
    if not n:
        return empty
    rc = np.rint(np.array(ndimage.center_of_mass(peaks, lab, range(1, n + 1)))).astype(int)
    h = z[rc[:, 0], rc[:, 1]]
    order = np.argsort(-h, kind="stable")
    rc, h = rc[order], h[order]
    # keep a top only if no taller accepted top lies inside the window of either
    from scipy.spatial import cKDTree
    xy = rc * chm.cell
    tree = cKDTree(xy)
    rad = radius(h)
    owner = np.full(len(h), -1)                 # tree number each top belongs to
    keep = []
    for i in range(len(h)):
        if owner[i] >= 0:
            continue
        owner[i] = len(keep)
        for j in tree.query_ball_point(xy[i], rad[i]):
            if owner[j] < 0:
                owner[j] = len(keep)
        keep.append(i)
    rc, h = rc[keep], h[keep]
    # crowns: every canopy cell climbs the CHM to its top and takes that top's tree
    tree_of_peak = np.zeros(n + 1, int)
    tree_of_peak[order + 1] = owner + 1
    lab = tree_of_peak[lab.ravel()[_climb(z)]].reshape(z.shape)
    lab[z < min(min_height * 0.5, 1.0)] = 0
    ii = lab > 0
    rr, cc = np.nonzero(ii)
    k = lab[rr, cc] - 1
    far = np.hypot(rr - rc[k, 0], cc - rc[k, 1]) * chm.cell > max_crown_m / 2
    drop = far | (z[rr, cc] < crown_share * h[k])
    lab[rr[drop], cc[drop]] = 0
    ids = np.arange(1, len(rc) + 1)
    a = chm.cell ** 2
    area = ndimage.sum(lab > 0, lab, ids) * a
    top_h = np.asarray(ndimage.maximum(raw, lab, ids), float)
    top_h = np.where(area > 0, top_h, h)
    mean_h = np.where(area > 0, ndimage.mean(raw, lab, ids), h)
    vol = ndimage.sum(raw, lab, ids) * a
    xs, ys = chm.xs[rc[:, 1]], chm.ys[rc[:, 0]]
    rows = [{"Tree": i + 1, "E": float(xs[i]), "N": float(ys[i]), "Height (m)": float(top_h[i]),
             "Crown diameter (m)": float(2 * np.sqrt(max(area[i], a) / np.pi)), "Crown area (m²)": float(max(area[i], a)),
             "Mean crown height (m)": float(mean_h[i]), "Canopy volume (m³)": float(vol[i])} for i in range(len(rc))]
    return {"trees": rows, "tops": np.column_stack([xs, ys, top_h]), "crowns": _crown_rings(lab, chm), "labels": lab}


def _climb(z) -> np.ndarray:
    """Flat index of the local maximum reached by steepest ascent from each cell (watershed of the inverted CHM)."""
    nr, nc = z.shape
    idx = np.arange(nr * nc).reshape(nr, nc)
    zp = np.pad(z, 1, constant_values=-np.inf)
    ip = np.pad(idx, 1)
    best, to = z.copy(), idx.copy()
    for dr, dc in D8:
        nz = zp[1 + dr:nr + 1 + dr, 1 + dc:nc + 1 + dc]
        ni = ip[1 + dr:nr + 1 + dr, 1 + dc:nc + 1 + dc]
        up = (nz > best) | ((nz == best) & (ni < to))
        best[up], to[up] = nz[up], ni[up]
    to = to.ravel()
    while True:                                # pointer jumping
        nxt = to[to]
        if np.array_equal(nxt, to):
            return to
        to = nxt


def _crown_rings(lab, g):
    """Outer boundary ring of each crown in map coordinates."""
    import contourpy
    rings = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl is None:
            continue
        m = np.pad((lab[sl] == i + 1).astype(float), 1)
        r0, c0 = sl[0].start - 1, sl[1].start - 1
        X = g.x0 + (c0 + np.arange(m.shape[1]) + 0.5) * g.cell
        Y = g.y0 - (r0 + np.arange(m.shape[0]) + 0.5) * g.cell
        lines = contourpy.contour_generator(X, Y, m).lines(0.5)
        if lines:
            rings.append(max(lines, key=len))
    return rings


HEIGHT_CLASSES = ((0.0, 0.5, "Bare / grass"), (0.5, 2.0, "Low shrub"), (2.0, 5.0, "Bush"), (5.0, 10.0, "Low trees"),
                  (10.0, 20.0, "Trees"), (20.0, np.inf, "Tall trees"))


def canopy_summary(chm: Grid, trees: list | None = None, cover_height=2.0, polygon=None) -> tuple[list[dict], list[dict]]:
    """Site statistics and the area by height class."""
    z = chm.z
    ok = np.isfinite(z)
    if polygon is not None:
        from .volume import polygon_mask
        ok &= polygon_mask(chm, polygon)
    if not ok.any():
        raise ValueError("No canopy height cells inside the area")
    v = z[ok]
    a = chm.cell ** 2
    ha = v.size * a / 1e4
    can = v[v >= cover_height]
    gy, gx = np.gradient(np.where(np.isfinite(z), z, 0.0), chm.cell)
    rows = [("Area (ha)", ha), (f"Canopy cover ≥ {cover_height:g} m (%)", can.size / v.size * 100),
            ("Mean canopy height (m)", float(can.mean()) if can.size else 0.0),
            ("95th percentile height (m)", float(np.percentile(can, 95)) if can.size else 0.0),
            ("Maximum height (m)", float(v.max())), ("Canopy volume (m³)", float(can.sum() * a)),
            ("Rumple index (canopy surface / plan area)", float(np.sqrt(1 + gx ** 2 + gy ** 2)[ok].mean()))]
    if trees is not None:
        if polygon is not None:
            from matplotlib.path import Path
            p = Path(np.asarray(polygon)[:, :2])
            trees = [t for t in trees if p.contains_point((t["E"], t["N"]))]
        rows += [("Trees", len(trees)), ("Trees per hectare", len(trees) / max(ha, 1e-9))]
        if trees:
            rows += [("Mean tree height (m)", float(np.mean([t["Height (m)"] for t in trees]))),
                     ("Mean crown diameter (m)", float(np.mean([t["Crown diameter (m)"] for t in trees])))]
    classes = [{"Height class": f"{n} ({lo:g}-{hi:g} m)" if np.isfinite(hi) else f"{n} (≥ {lo:g} m)",
                "Area (m²)": float(((v >= lo) & (v < hi)).sum() * a), "Share %": float(((v >= lo) & (v < hi)).mean() * 100)}
               for lo, hi, n in HEIGHT_CLASSES]
    return [{"Canopy statistic": k, "Value": val} for k, val in rows], classes


def classify_vegetation(pc, dtm: Grid, low=0.3, medium=0.5, high=2.0):
    """Set ASPRS classes 3 / 4 / 5 (low / medium / high vegetation) from height above the DTM.

    Only unclassified points (0, 1) and existing vegetation classes change; ground, buildings, water and
    noise keep their class."""
    h = pc.xyz[:, 2] - sample_grid(dtm, pc.xyz[:, 0], pc.xyz[:, 1])
    cls = pc.classification.copy() if pc.classification is not None else np.ones(len(pc), np.uint8)
    free = np.isin(cls, (0, 1, 3, 4, 5)) & np.isfinite(h)
    cls[free] = 1
    for lo, code in ((low, 3), (medium, 4), (high, 5)):
        cls[free & (h >= lo)] = code
    out = pc.subset(np.ones(len(pc), bool))
    out.classification = cls
    return out


def change(new: Grid, old: Grid, cover_height=2.0) -> tuple[Grid, list[dict]]:
    """Canopy growth / clearing between two CHMs."""
    o = resample_to(old, new)
    d = new.z - o.z
    ok = np.isfinite(d)
    a = new.cell ** 2
    lost = ok & (o.z >= cover_height) & (new.z < cover_height)
    gain = ok & (o.z < cover_height) & (new.z >= cover_height)
    lim = float(np.nanpercentile(np.abs(d), 99)) if ok.any() else 1.0
    g = _derived(new, d, "Canopy change", "RdYlGn", "m", vmin=-max(lim, 0.1), vmax=max(lim, 0.1))
    rows = [("Compared area (m²)", ok.sum() * a), ("Canopy cleared (m²)", lost.sum() * a), ("New canopy (m²)", gain.sum() * a),
            ("Mean height change (m)", float(d[ok].mean()) if ok.any() else 0.0)]
    return g, [{"Canopy change": k, "Value": float(v)} for k, v in rows]


