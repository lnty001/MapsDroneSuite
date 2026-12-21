"""Surface modelling: TIN, IDW, Kriging, breaklines, DEM / DSM / DTM grids.

All gridding methods share one output type, :class:`Grid`, a north-up raster
with a GeoTIFF-compatible affine (origin = top-left corner of the top-left cell).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.optimize import curve_fit
from scipy.spatial import Delaunay, cKDTree

from . import gpu


# ------------------------------------------------------------------ grid
@dataclass
class Grid:
    z: np.ndarray          # rows x cols, NaN = no data
    x0: float              # left edge
    y0: float              # top edge
    cell: float
    crs: str = ""
    name: str = "surface"
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.z.shape

    @property
    def xs(self):
        return self.x0 + (np.arange(self.z.shape[1]) + 0.5) * self.cell

    @property
    def ys(self):
        return self.y0 - (np.arange(self.z.shape[0]) + 0.5) * self.cell

    def mesh(self):
        return np.meshgrid(self.xs, self.ys)

    @property
    def extent(self):  # matplotlib (left, right, bottom, top)
        return (self.x0, self.x0 + self.z.shape[1] * self.cell, self.y0 - self.z.shape[0] * self.cell, self.y0)

    @property
    def affine(self):
        from rasterio.transform import from_origin
        return from_origin(self.x0, self.y0, self.cell, self.cell)

    def sample(self, x, y):
        """Bilinear sample at map coordinates."""
        c = (np.asarray(x) - self.x0) / self.cell - 0.5
        r = (self.y0 - np.asarray(y)) / self.cell - 0.5
        filled = np.where(np.isnan(self.z), np.nanmean(self.z), self.z)
        v = ndimage.map_coordinates(filled, [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")
        nanmask = ndimage.map_coordinates(np.isnan(self.z).astype(float), [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")
        v[nanmask > 0.5] = np.nan
        return v

    def like(self, z, name=None):
        return Grid(z, self.x0, self.y0, self.cell, self.crs, name or self.name, dict(self.meta))

    def stats(self) -> dict:
        v = self.z[np.isfinite(self.z)]
        if v.size == 0:
            return {"cells": 0}
        return {"cells": int(v.size), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                "std": float(v.std()), "area_m2": float(v.size * self.cell ** 2), "cell_m": self.cell}


def grid_frame(xy: np.ndarray, cell: float, pad: float = 0.0):
    xmin, ymin = xy[:, :2].min(0) - pad
    xmax, ymax = xy[:, :2].max(0) + pad
    x0 = np.floor(xmin / cell) * cell
    y0 = np.ceil(ymax / cell) * cell
    ncol = int(np.ceil((xmax - x0) / cell)) + 1
    nrow = int(np.ceil((y0 - ymin) / cell)) + 1
    return x0, y0, nrow, ncol


def suggest_cell(xyz: np.ndarray) -> float:
    """Cell size from mean nearest-neighbour spacing (rounded to a 'nice' value)."""
    sample = xyz[np.random.default_rng(0).choice(len(xyz), min(len(xyz), 20000), replace=False), :2]
    d, _ = cKDTree(sample).query(sample, k=2)
    s = float(np.median(d[:, 1])) * np.sqrt(len(xyz) / len(sample)) ** -1 if len(xyz) > len(sample) else float(np.median(d[:, 1]))
    s = max(s, 0.01)
    nice = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50])
    return float(nice[np.argmin(np.abs(nice - s))])


# ------------------------------------------------------------------ breaklines
def densify_line(line: np.ndarray, spacing: float) -> np.ndarray:
    line = np.asarray(line, float)
    out = [line[0]]
    for a, b in zip(line[:-1], line[1:]):
        L = np.linalg.norm(b[:2] - a[:2])
        n = max(int(np.ceil(L / spacing)), 1)
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.extend(a + (b - a) * t)
    return np.array(out)


def add_breaklines(xyz: np.ndarray, breaklines: list, spacing: float | None = None, clear_radius: float | None = None):
    """Insert 3D breaklines (toe, crest, berm, road edge, water's edge) into the point set.

    Breakline vertices are densified so the Delaunay triangulation follows them
    (a conforming-Delaunay approximation of a constrained TIN), and surface
    points closer than ``clear_radius`` to a breakline are removed so that no
    triangle bridges across the line.
    """
    if not breaklines:
        return xyz
    spacing = spacing or suggest_cell(xyz) / 2
    clear_radius = clear_radius if clear_radius is not None else spacing * 0.5
    dense = np.vstack([densify_line(np.asarray(b, float), spacing) for b in breaklines])
    if clear_radius > 0:
        d, _ = cKDTree(dense[:, :2]).query(xyz[:, :2])
        xyz = xyz[d > clear_radius]
    return np.vstack([xyz, dense])


# ------------------------------------------------------------------ TIN
@dataclass
class TIN:
    points: np.ndarray
    tri: Delaunay
    mask: np.ndarray  # valid triangles

    @property
    def triangles(self):
        return self.tri.simplices[self.mask]

    def area_2d(self):
        p = self.points
        t = self.triangles
        a, b, c = p[t[:, 0], :2], p[t[:, 1], :2], p[t[:, 2], :2]
        return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))

    def area_3d(self):
        p = self.points
        t = self.triangles
        return 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)


def build_tin(xyz: np.ndarray, max_edge: float | None = None, breaklines=None) -> TIN:
    xyz = np.asarray(xyz, float)
    if breaklines:
        xyz = add_breaklines(xyz, breaklines)
    # remove exact XY duplicates (keep mean Z)
    keys, inv = np.unique(np.round(xyz[:, :2], 4), axis=0, return_inverse=True)
    if len(keys) < len(xyz):
        z = np.bincount(inv.ravel(), weights=xyz[:, 2]) / np.bincount(inv.ravel())
        xyz = np.column_stack([keys, z])
    tri = Delaunay(xyz[:, :2])
    mask = np.ones(len(tri.simplices), bool)
    if max_edge:
        p = xyz[tri.simplices, :2]
        e = np.max(np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2), axis=1)
        mask = e <= max_edge
    return TIN(xyz, tri, mask)


def _hull_mask(tin: TIN, X, Y):
    simplex = tin.tri.find_simplex(np.column_stack([X.ravel(), Y.ravel()]))
    ok = simplex >= 0
    ok[ok] = tin.mask[simplex[ok]]
    return ok.reshape(X.shape)


# ------------------------------------------------------------------ interpolators
def grid_tin(xyz, cell, method="linear", max_edge=None, breaklines=None, crs="", frame=None) -> Grid:
    tin = build_tin(xyz, max_edge, breaklines)
    x0, y0, nr, nc = frame or grid_frame(tin.points, cell)
    g = Grid(np.full((nr, nc), np.nan), x0, y0, cell, crs, f"TIN ({method})")
    X, Y = g.mesh()
    interp = (CloughTocher2DInterpolator if method == "cubic" else LinearNDInterpolator)(tin.tri, tin.points[:, 2])
    z = interp(X, Y)
    z[~_hull_mask(tin, X, Y)] = np.nan
    g.z = z
    g.meta.update(method=f"TIN {method}", points=len(tin.points), triangles=int(tin.mask.sum()))
    return g


def idw(xyz, cell, power=2.0, k=12, radius=None, crs="", frame=None, max_edge=None, chunk=400_000) -> Grid:
    """Inverse Distance Weighting with k nearest neighbours (KD-tree), GPU-accelerated weighting."""
    xyz = np.asarray(xyz, float)
    x0, y0, nr, nc = frame or grid_frame(xyz, cell)
    g = Grid(np.full((nr, nc), np.nan), x0, y0, cell, crs, f"IDW p={power}")
    X, Y = g.mesh()
    q = np.column_stack([X.ravel(), Y.ravel()])
    tree = cKDTree(xyz[:, :2])
    xp, _ = gpu.backend()
    out = np.empty(len(q))
    zsrc = xp.asarray(xyz[:, 2])
    for s in range(0, len(q), chunk):
        d, i = tree.query(q[s:s + chunk], k=min(k, len(xyz)), distance_upper_bound=radius or np.inf, workers=-1)
        valid = np.isfinite(d)
        i = np.where(valid, i, 0)
        dd = xp.asarray(np.where(valid, d, np.inf))
        w = 1.0 / xp.maximum(dd, 1e-9) ** power
        exact = dd[:, 0] < 1e-9
        zi = zsrc[xp.asarray(i)]
        val = (w * zi).sum(1) / xp.maximum(w.sum(1), 1e-30)
        val = xp.where(exact, zi[:, 0], val)
        val = xp.where(xp.isfinite(dd[:, 0]), val, xp.nan)
        out[s:s + chunk] = gpu.to_host(val)
    g.z = out.reshape(X.shape)
    g.z[~_coverage_mask(xyz, X, Y, max_edge)] = np.nan
    g.meta.update(method="IDW", power=power, neighbours=k, backend=gpu.detect().backend)
    return g


def _coverage_mask(xyz, X, Y, max_edge=None):
    tin = build_tin(xyz[:, :3], max_edge)
    return _hull_mask(tin, X, Y)


# --- kriging
VARIOGRAMS = {
    "spherical": lambda h, n, s, r: np.where(h < r, n + s * (1.5 * h / r - 0.5 * (h / r) ** 3), n + s),
    "exponential": lambda h, n, s, r: n + s * (1 - np.exp(-3 * h / r)),
    "gaussian": lambda h, n, s, r: n + s * (1 - np.exp(-3 * (h / r) ** 2)),
    "linear": lambda h, n, s, r: n + s * np.minimum(h / r, 1.0),
}


def experimental_variogram(xyz, nlags=15, max_pairs=200_000, maxlag=None):
    rng = np.random.default_rng(1)
    n = len(xyz)
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    h = np.linalg.norm(xyz[i, :2] - xyz[j, :2], axis=1)
    g = 0.5 * (xyz[i, 2] - xyz[j, 2]) ** 2
    maxlag = maxlag or np.percentile(h, 50)
    bins = np.linspace(0, maxlag, nlags + 1)
    idx = np.digitize(h, bins) - 1
    lags, gam, cnt = [], [], []
    for b in range(nlags):
        m = idx == b
        if m.sum() > 10:
            lags.append(h[m].mean()), gam.append(g[m].mean()), cnt.append(m.sum())
    return np.array(lags), np.array(gam), np.array(cnt)


def fit_variogram(xyz, model="auto"):
    """Weighted least-squares variogram fit (weights = pair count / h^2, Cressie 1985).
    model='auto' picks the model with the lowest weighted residual."""
    lags, gam, cnt = experimental_variogram(xyz)
    if len(lags) < 3:
        s = float(np.var(xyz[:, 2]))
        return {"model": "linear", "nugget": 0.0, "sill": max(s, 1e-6), "range": float(np.ptp(xyz[:, :2], 0).max())}
    w = cnt / np.maximum(lags, 1e-6) ** 2
    best = None
    for name in (VARIOGRAMS if model == "auto" else [model]):
        f = VARIOGRAMS[name]
        p0 = [max(gam.min() * 0.5, 0), max(gam.max(), 1e-6), lags.max() * 0.7]
        try:
            p, _ = curve_fit(f, lags, gam, p0=p0, sigma=1 / np.sqrt(w), bounds=([0, 1e-9, 1e-6], [np.inf, np.inf, np.inf]), maxfev=20000)
        except Exception:
            continue
        err = np.sum(w * (f(lags, *p) - gam) ** 2)
        if best is None or err < best[0]:
            best = (err, {"model": name, "nugget": float(p[0]), "sill": float(p[1]), "range": float(p[2])})
    if best is None:
        return {"model": "linear", "nugget": 0.0, "sill": float(np.var(xyz[:, 2])) or 1e-6, "range": float(lags.max())}
    vg = best[1]
    vg["lags"], vg["gamma"] = lags.tolist(), gam.tolist()
    return vg


def kriging(xyz, cell, variogram="auto", k=16, crs="", frame=None, max_edge=None, chunk=50_000, return_variance=False):
    """Ordinary kriging with a moving neighbourhood of k nearest points.
    The (k+1)x(k+1) kriging systems are solved in batches on the GPU when one is available."""
    xyz = np.asarray(xyz, float)
    vg = variogram if isinstance(variogram, dict) else fit_variogram(xyz, variogram)
    f = VARIOGRAMS[vg["model"]]
    gam = lambda h: f(h, vg["nugget"], vg["sill"], vg["range"])
    x0, y0, nr, nc = frame or grid_frame(xyz, cell)
    g = Grid(np.full((nr, nc), np.nan), x0, y0, cell, crs, f"Kriging ({vg['model']})")
    X, Y = g.mesh()
    cov = _coverage_mask(xyz, X, Y, max_edge).ravel()
    q = np.column_stack([X.ravel(), Y.ravel()])[cov]
    tree = cKDTree(xyz[:, :2])
    k = min(k, len(xyz))
    zout = np.full(len(q), np.nan)
    vout = np.full(len(q), np.nan)
    for s in range(0, len(q), chunk):
        qq = q[s:s + chunk]
        d, idx = tree.query(qq, k=k, workers=-1)
        P = xyz[idx]  # m,k,3
        D = np.linalg.norm(P[:, :, None, :2] - P[:, None, :, :2], axis=3)
        m = len(qq)
        A = np.ones((m, k + 1, k + 1))
        A[:, :k, :k] = gam(D)
        A[:, k, k] = 0.0
        A[:, np.arange(k), np.arange(k)] = 0.0  # gamma(0)=0 (exact interpolator at data)
        b = np.ones((m, k + 1, 1))
        b[:, :k, 0] = gam(d)
        A[:, :k, :k] += np.eye(k) * 1e-10 * vg["sill"]
        lam = gpu.batched_solve(A, b)[..., 0]
        zout[s:s + chunk] = np.einsum("mk,mk->m", lam[:, :k], P[:, :, 2])
        vout[s:s + chunk] = np.einsum("mk,mk->m", lam, b[..., 0])
    z = np.full(nr * nc, np.nan)
    z[cov] = zout
    g.z = z.reshape(nr, nc)
    g.meta.update(method="Ordinary kriging", variogram={k_: v for k_, v in vg.items() if k_ not in ("lags", "gamma")},
                  neighbours=k, backend=gpu.detect().backend)
    if return_variance:
        v = np.full(nr * nc, np.nan)
        v[cov] = vout
        return g, g.like(v.reshape(nr, nc), "Kriging variance")
    return g


METHODS = {
    "tin": lambda xyz, cell, **kw: grid_tin(xyz, cell, "linear", **kw),
    "tin_cubic": lambda xyz, cell, **kw: grid_tin(xyz, cell, "cubic", **kw),
    "idw": idw,
    "kriging": kriging,
}


def make_surface(xyz, cell=None, method="tin", breaklines=None, **kw) -> Grid:
    """One entry point for all gridding methods. Breaklines are honoured by every method."""
    xyz = np.asarray(xyz, float)
    cell = cell or suggest_cell(xyz)
    if breaklines:
        xyz = add_breaklines(xyz, breaklines, spacing=cell / 2)
    return METHODS[method](xyz, cell, **kw)


# ------------------------------------------------------------------ smoothing / cleaning
def nan_gaussian(z, sigma):
    """Gaussian smoothing that respects NaN gaps (normalised convolution)."""
    valid = np.isfinite(z)
    zz = np.where(valid, z, 0.0)
    num = ndimage.gaussian_filter(zz, sigma)
    den = ndimage.gaussian_filter(valid.astype(float), sigma)
    out = num / np.maximum(den, 1e-12)
    out[~valid] = np.nan
    return out


def remove_spikes(grid: Grid, k: float = 4.0, size: int = 5, max_blob: int = 6) -> tuple[Grid, int]:
    """Replace cells that differ from the local median by more than k·MAD (spikes / pits)."""
    z = grid.z
    filled = np.where(np.isfinite(z), z, np.nanmedian(z))
    med = ndimage.median_filter(filled, size=size)
    diff = z - med
    absdiff = np.abs(np.where(np.isfinite(diff), diff, 0))
    mad = 1.4826 * ndimage.median_filter(absdiff, size=size * 2 + 1)
    gmad = 1.4826 * float(np.nanmedian(np.abs(diff)))  # global noise level
    thr = k * np.maximum(mad, 2.0 * gmad) + 1e-6
    spikes = np.isfinite(z) & (np.abs(diff) > thr)
    # true spikes/pits are small isolated blobs; long connected runs are real breaks
    # (bench crests, highwalls, dam walls) and must be preserved
    lab, n = ndimage.label(spikes, structure=np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(spikes, lab, range(1, n + 1))
        keep = []
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sizes[i] > max_blob:
                continue
            r0, c0 = max(sl[0].start - 1, 0), max(sl[1].start - 1, 0)
            win = (slice(r0, sl[0].stop + 1), slice(c0, sl[1].stop + 1))
            blob = lab[win] == i + 1
            ring = ndimage.binary_dilation(blob, np.ones((3, 3))) & ~blob & np.isfinite(z[win])
            if not ring.any():
                continue
            vals, rv = z[win][blob], z[win][ring]
            # a spike/pit stands entirely above (or below) everything around it
            if vals.min() > rv.max() or vals.max() < rv.min():
                keep.append(i + 1)
        spikes = np.isin(lab, keep)
    out = z.copy()
    out[spikes] = med[spikes]
    return grid.like(out, grid.name + " (despiked)"), int(spikes.sum())


def fill_gaps(grid: Grid, max_cells: int = 50) -> Grid:
    """Fill small no-data holes by IDW from the hole edge."""
    z = grid.z.copy()
    nan = np.isnan(z)
    lab, n = ndimage.label(nan)
    if n == 0:
        return grid
    sizes = ndimage.sum(nan, lab, range(1, n + 1))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    small = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s <= max_cells and (i + 1) not in border])
    if small.any():
        rr, cc = np.nonzero(np.isfinite(z))
        tree = cKDTree(np.column_stack([rr, cc]))
        tr, tc = np.nonzero(small)
        d, i = tree.query(np.column_stack([tr, tc]), k=8)
        w = 1 / np.maximum(d, 1e-6) ** 2
        z[tr, tc] = (w * z[rr[i], cc[i]]).sum(1) / w.sum(1)
    return grid.like(z)


# ------------------------------------------------------------------ point cloud -> DEM/DSM
def rasterize_points(xyz, cell, stat="max", crs="", frame=None) -> Grid:
    """Bin points into cells: 'max' (DSM), 'min' (ground-seeking), 'mean', 'median', 'count'."""
    xyz = np.asarray(xyz, float)
    x0, y0, nr, nc = frame or grid_frame(xyz, cell)
    c = ((xyz[:, 0] - x0) / cell).astype(int)
    r = ((y0 - xyz[:, 1]) / cell).astype(int)
    ok = (c >= 0) & (c < nc) & (r >= 0) & (r < nr)
    flat = r[ok] * nc + c[ok]
    z = xyz[ok, 2]
    out = np.full(nr * nc, np.nan)
    if stat == "max":
        np.fmax.at(out, flat, z)
    elif stat == "min":
        np.fmin.at(out, flat, z)
    elif stat in ("mean", "count"):
        s = np.bincount(flat, z, nr * nc)
        cnt = np.bincount(flat, minlength=nr * nc).astype(float)
        out = cnt if stat == "count" else np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    elif stat == "median":
        order = np.lexsort((z, flat))
        fs, zs = flat[order], z[order]
        u, start, counts = np.unique(fs, return_index=True, return_counts=True)
        out[u] = zs[start + counts // 2]
    return Grid(out.reshape(nr, nc), x0, y0, cell, crs, f"{stat} raster")


def dsm_from_points(xyz, cell, crs="", fill=True) -> Grid:
    g = rasterize_points(xyz, cell, "max", crs)
    g.name = "DSM"
    g.meta["product"] = "DSM"
    return fill_gaps(g, 200) if fill else g


def dtm_from_points(xyz, cell, crs="", ground_mask=None, method="tin") -> Grid:
    """DTM (bare earth). If ``ground_mask`` is not given the SMRF ground filter is run first."""
    from .lidar import smrf_ground
    if ground_mask is None:
        ground_mask = smrf_ground(xyz, cell=max(cell, 0.5))
    g = make_surface(xyz[ground_mask], cell, method, crs=crs, frame=grid_frame(xyz, cell))
    g.name = "DTM"
    g.meta["product"] = "DTM"
    return g


# ------------------------------------------------------------------ IO
def write_geotiff(grid: Grid, path, nodata=-9999.0):
    import rasterio
    z = np.where(np.isfinite(grid.z), grid.z, nodata).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32",
                       crs=grid.crs or None, transform=grid.affine, nodata=nodata, compress="deflate",
                       tiled=True, predictor=3) as dst:
        dst.write(z, 1)
        dst.update_tags(SOFTWARE="MapsDrone Suite", PRODUCT=grid.meta.get("product", grid.name))
    return path


def read_geotiff(path) -> Grid:
    import rasterio
    with rasterio.open(path) as src:
        z = src.read(1).astype(float)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
        t = src.transform
        return Grid(z, t.c, t.f, t.a, src.crs.to_string() if src.crs else "", str(path))


def write_ascii_grid(grid: Grid, path, nodata=-9999.0):
    nr, nc = grid.shape
    with open(path, "w") as f:
        f.write(f"ncols {nc}\nnrows {nr}\nxllcorner {grid.x0}\nyllcorner {grid.y0 - nr * grid.cell}\n"
                f"cellsize {grid.cell}\nNODATA_value {nodata}\n")
        np.savetxt(f, np.where(np.isfinite(grid.z), grid.z, nodata), fmt="%.4f")
    return path


def hillshade(grid: Grid, azimuth=315, altitude=45, z_factor=1.0):
    z = np.where(np.isfinite(grid.z), grid.z, np.nanmean(grid.z))
    gy, gx = np.gradient(z, grid.cell)
    slope = np.arctan(z_factor * np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(360 - azimuth + 90), np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs[np.isnan(grid.z)] = np.nan
    return np.clip(hs, 0, 1)


def slope_degrees(grid: Grid):
    gy, gx = np.gradient(grid.z, grid.cell)
    return np.degrees(np.arctan(np.hypot(gx, gy)))
