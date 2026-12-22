"""Image indices from orthophotos: vegetation, soil / iron minerals, water and alteration.

RGB indices work with any drone camera. Near-infrared, red-edge and shortwave-infrared indices need a
multispectral orthophoto; the bands they need are listed with each index and checked before calculation.

RGB orthophotos are not radiometrically calibrated, so index values are relative: they show patterns inside
one survey and are not assay results. Mineral indices are a guide for where to sample.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .surface import Grid


@dataclass(frozen=True)
class Index:
    key: str
    name: str
    group: str          # Vegetation | Minerals | Water
    bands: tuple        # names out of red green blue nir rededge swir1 swir2
    fn: object
    cmap: str
    use: str


def _d(a, b):
    """a / b with no-data where the denominator vanishes."""
    ok = np.abs(b) > 1e-6
    return np.where(ok, a / np.where(ok, b, 1.0), np.nan)


def _nd(a, b):
    return _d(a - b, a + b)


def _exg(r, g, b):
    s = r + g + b
    return _d(2 * g - r - b, s)


INDICES = {i.key: i for i in (
    # vegetation, RGB
    Index("ExG", "Excess green", "Vegetation", ("red", "green", "blue"), _exg, "RdYlGn", "Plant cover from any camera"),
    Index("GLI", "Green leaf index", "Vegetation", ("red", "green", "blue"), lambda r, g, b: _d(2 * g - r - b, 2 * g + r + b), "RdYlGn", "Plant cover"),
    Index("VARI", "Visible atmospherically resistant index", "Vegetation", ("red", "green", "blue"),
          lambda r, g, b: np.clip(_d(g - r, g + r - b), -1, 1), "RdYlGn", "Plant vigour, less sensitive to haze"),
    Index("NGRDI", "Green-red difference index", "Vegetation", ("red", "green"), lambda r, g: _nd(g, r), "RdYlGn", "Green against dry or bare"),
    # vegetation, multispectral
    Index("NDVI", "Normalised difference vegetation index", "Vegetation", ("nir", "red"), _nd, "RdYlGn", "Vegetation vigour, rehabilitation"),
    Index("GNDVI", "Green NDVI", "Vegetation", ("nir", "green"), _nd, "RdYlGn", "Chlorophyll in dense cover"),
    Index("NDRE", "Red-edge NDVI", "Vegetation", ("nir", "rededge"), _nd, "RdYlGn", "Early plant stress, seepage"),
    Index("SAVI", "Soil adjusted vegetation index", "Vegetation", ("nir", "red"), lambda n, r: 1.5 * _d(n - r, n + r + 0.5), "RdYlGn",
          "Sparse vegetation on bare soil"),
    # iron and soil, RGB
    Index("IronOxide", "Iron oxide ratio (red / blue)", "Minerals", ("red", "blue"), _d, "YlOrRd", "Ferric iron staining, gossan, laterite"),
    Index("NRBI", "Red-blue difference index", "Minerals", ("red", "blue"), _nd, "YlOrRd", "Iron staining, scaled -1 to 1"),
    Index("Redness", "Soil redness (red-green)", "Minerals", ("red", "green"), _nd, "OrRd", "Haematite-rich against goethite or grey ground"),
    Index("Brightness", "Brightness", "Minerals", ("red", "green", "blue"), lambda r, g, b: np.sqrt((r * r + g * g + b * b) / 3), "gray",
          "Quartz, salts and dry tailings (bright) against wet or carbonaceous material (dark)"),
    # minerals, multispectral / SWIR
    Index("FerrousIron", "Ferrous iron ratio (SWIR1 / NIR)", "Minerals", ("swir1", "nir"), _d, "YlOrBr", "Ferrous silicates"),
    Index("Clay", "Clay ratio (SWIR1 / SWIR2)", "Minerals", ("swir1", "swir2"), _d, "PuBuGn", "Clay, mica and alunite alteration"),
    # water
    Index("NDWI", "Normalised difference water index", "Water", ("green", "nir"), _nd, "Blues", "Open water, ponds"),
)}

BANDS = ("red", "green", "blue", "nir", "rededge", "swir1", "swir2")


def available(bands) -> list[str]:
    return [k for k, i in INDICES.items() if set(i.bands) <= set(bands)]


def guess_bands(path) -> dict:
    """Band numbers from GeoTIFF colour tags and band names; falls back to 1, 2, 3 = red, green, blue."""
    import rasterio
    names = {"red": ("red", "r"), "green": ("green", "g"), "blue": ("blue", "b"), "nir": ("nir", "near infrared", "nearinfrared", "near-infrared"),
             "rededge": ("rededge", "red edge", "red-edge", "re"), "swir1": ("swir1", "swir 1", "swir-1"), "swir2": ("swir2", "swir 2", "swir-2")}
    out = {}
    with rasterio.open(path) as src:
        for i in range(1, src.count + 1):
            for label in (src.descriptions[i - 1], src.colorinterp[i - 1].name):
                key = next((k for k, v in names.items() if (label or "").strip().lower() in v), None)
                if key and key not in out:
                    out[key] = i
                    break
        usable = [i for i in range(1, src.count + 1) if src.colorinterp[i - 1].name != "alpha"]
    if not out and len(usable) >= 3:
        out = {"red": 1, "green": 2, "blue": 3}
    return out


def load_bands(path, bands: dict, max_cells=9_000_000) -> tuple[dict, Grid]:
    """Read bands averaged to at most ``max_cells`` cells, scaled to 0-1 for 8/16-bit images; masked cells become NaN."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        bad = [f"{k}={i}" for k, i in bands.items() if not 1 <= i <= src.count]
        if bad:
            raise ValueError(f"The image has {src.count} bands; not available: {', '.join(bad)}")
        t = src.transform
        if abs(t.b) > 1e-9 or abs(t.d) > 1e-9 or abs(abs(t.a) - abs(t.e)) > 1e-4 * abs(t.a):
            raise ValueError("The image is rotated or has non-square pixels. Reproject it to a north-up grid first.")
        f = max(1, int(np.ceil(np.sqrt(src.width * src.height / max_cells))))
        from rasterio.windows import Window
        shape = (src.height // f, src.width // f)       # whole blocks, so the output cell is exactly f pixels
        win = Window(0, 0, shape[1] * f, shape[0] * f)
        dt = np.dtype(src.dtypes[0])
        scale = float(np.iinfo(dt).max) if dt.kind == "u" else 1.0
        how = Resampling.average if f > 1 else Resampling.nearest
        mask = src.dataset_mask(out_shape=shape, window=win, resampling=Resampling.nearest) > 0
        out = {}
        for k, i in bands.items():
            a = src.read(i, window=win, out_shape=shape, resampling=how).astype(np.float32) / scale
            out[k] = np.where(mask, a, np.nan)
        g = Grid(np.zeros(shape), t.c, t.f, t.a * f, src.crs.to_string() if src.crs else "", "image")
    return out, g


def from_rgb(rgb, extent) -> tuple[dict, Grid]:
    """Bands from an RGB array and its (left, right, bottom, top) extent; pure black borders are no-data."""
    a = np.asarray(rgb)[..., :3]
    hi = 255.0 if a.dtype == np.uint8 else (65535.0 if a.dtype == np.uint16 else 1.0)
    f = a.astype(np.float32) / hi
    blank = (a == 0).all(-1)
    f[blank] = np.nan
    cx, cy = (extent[1] - extent[0]) / a.shape[1], (extent[3] - extent[2]) / a.shape[0]
    g = Grid(np.zeros(a.shape[:2]), extent[0], extent[3], cx, "", "image")
    if abs(cx - cy) > 1e-3 * cx:          # squeeze to square cells
        rows = max(int(round((extent[3] - extent[2]) / cx)), 1)
        r = np.clip(((np.arange(rows) + 0.5) * a.shape[0] / rows).astype(int), 0, a.shape[0] - 1)
        f = f[r]
        g = Grid(np.zeros(f.shape[:2]), extent[0], extent[3], cx, "", "image")
    return {"red": f[..., 0], "green": f[..., 1], "blue": f[..., 2]}, g


def compute(key: str, bands: dict, frame: Grid) -> Grid:
    ix = INDICES[key]
    missing = [b for b in ix.bands if b not in bands]
    if missing:
        raise ValueError(f"{ix.name} needs a {' and '.join(missing)} band, which this image does not have")
    with np.errstate(all="ignore"):
        z = np.asarray(ix.fn(*(bands[b] for b in ix.bands)), float)
    z[~np.isfinite(z)] = np.nan
    if not np.isfinite(z).any():
        raise ValueError(f"{ix.name}: no valid pixels")
    lo, hi = np.nanpercentile(z, [2, 98])
    g = Grid(z, frame.x0, frame.y0, frame.cell, frame.crs, key)
    g.meta.update(analysis=ix.name, cmap=ix.cmap, unit="", vmin=float(lo), vmax=float(hi if hi > lo else lo + 1e-6), index=key, use=ix.use)
    return g


def otsu(values) -> float:
    """Threshold that best separates two groups of values."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    h, e = np.histogram(v, 256, range=tuple(np.percentile(v, [0.5, 99.5])) if np.ptp(v) else None)
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h).astype(float)
    m = np.cumsum(h * c)
    tot, mt = w[-1], m[-1]
    with np.errstate(all="ignore"):
        s = (mt * w / tot - m) ** 2 / (w * (tot - w))
    s = np.nan_to_num(s, nan=-1, posinf=-1)
    best = np.flatnonzero(s >= s.max() * (1 - 1e-9))
    return float(e[int(np.mean(best)) + 1])


def threshold_area(index: Grid, threshold: float | None = None, polygon=None) -> dict:
    """Area at or above a threshold (automatic when none is given)."""
    m = np.isfinite(index.z)
    if polygon is not None:
        from .volume import polygon_mask
        m &= polygon_mask(index, polygon)
    if not m.any():
        raise ValueError("No image pixels inside the area")
    v = index.z[m]
    auto = threshold is None
    t = otsu(v) if auto else float(threshold)
    a = index.cell ** 2
    return {"Index": index.meta.get("index", index.name), "Mean": float(v.mean()), "Std": float(v.std()), "Min": float(v.min()), "Max": float(v.max()),
            "Threshold": t, "Threshold set": "automatic" if auto else "by user", "Area above (m²)": float((v >= t).sum() * a),
            "Share above %": float((v >= t).mean() * 100), "Cell used (m)": index.cell}
