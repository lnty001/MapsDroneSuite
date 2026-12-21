"""Ground Control Points: import with automatic column detection, validation and export.

Accepts CSV / TXT / XYZ / tab / space / semicolon delimited files and Excel
(.xlsx).  The importer works out on its own which column is the point name,
Easting (X), Northing (Y), Elevation (Z), or Latitude/Longitude, using

1. header keywords (E, East, Easting, X, N, North, Northing, Y, Z, RL, Elev, H, Lat, Lon ...)
2. numeric value ranges when headers are missing or ambiguous (e.g. southern
   hemisphere UTM northings are 1,000,000 - 10,000,000 m; eastings 160,000 - 840,000 m)
3. the southern African X/Y convention, where some surveyors write Y = Easting and
   X = Northing - the ranges decide, so swapped files are still read correctly.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HEADER_KEYS = {
    "name": ["name", "id", "point", "pt", "pointid", "point_id", "gcp", "label", "station", "stn", "code", "pnt"],
    "easting": ["e", "east", "easting", "eastings", "x_east", "mapx"],
    "northing": ["n", "north", "northing", "northings", "y_north", "mapy"],
    "x": ["x", "xcoord", "x_coord", "xcoordinate", "coordx"],
    "y": ["y", "ycoord", "y_coord", "ycoordinate", "coordy"],
    "z": ["z", "zcoord", "elev", "elevation", "height", "h", "rl", "alt", "altitude", "ht", "zcoordinate",
          "ortho", "orthoheight", "msl", "level"],
    "lat": ["lat", "latitude", "phi"],
    "lon": ["lon", "long", "longitude", "lng", "lambda"],
    "img_x": ["imx", "im_x", "pixelx", "px", "col", "u"],
    "img_y": ["imy", "im_y", "pixely", "py", "row", "v"],
    "image": ["image", "img", "photo", "filename", "image_name", "file"],
    "check": ["check", "type", "role", "use"],
}


@dataclass
class GCP:
    name: str
    easting: float
    northing: float
    elevation: float
    is_check: bool = False  # check points are excluded from adjustment and used for independent accuracy
    image_obs: list = field(default_factory=list)  # [(image_name, px, py)]


@dataclass
class GCPSet:
    points: list[GCP]
    crs: str
    mapping: dict
    detected_format: str
    warnings: list = field(default_factory=list)

    @property
    def xyz(self) -> np.ndarray:
        return np.array([[p.easting, p.northing, p.elevation] for p in self.points], dtype=float)

    def control(self):
        return [p for p in self.points if not p.is_check]

    def checks(self):
        return [p for p in self.points if p.is_check]


def _norm(h: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", h.strip().lower().replace(" ", "_")).replace("_", "")


def _to_float(s):
    try:
        return float(str(s).strip().replace(",", ".")) if str(s).strip() else np.nan
    except ValueError:
        return np.nan


def _read_rows(path: Path) -> list[list[str]]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install openpyxl to read Excel GCP files") from exc
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        return [["" if c is None else str(c) for c in row] for row in ws.iter_rows(values_only=True)]
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return parse_text(text)


def parse_text(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    sample = "\n".join(lines[:20])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t| ")
        delim = dialect.delimiter
    except csv.Error:
        delim = None
    if delim in (None, " "):
        return [re.split(r"[\s]+", ln.strip()) for ln in lines]
    # a comma used as decimal separator with ; delimiter is handled by _to_float
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)]


def _classify_numeric(col: np.ndarray) -> str:
    v = col[np.isfinite(col)]
    if v.size == 0:
        return "text"
    lo, hi = np.nanmin(np.abs(v)), np.nanmax(np.abs(v))
    if hi <= 90 and np.any(v < 0) and lo > 0.5:
        return "lat_like"
    if hi <= 180 and lo > 0.5 and np.all(v != np.round(v)):
        return "lon_like"
    if 1_000_000 <= lo and hi <= 10_000_000:
        return "northing_like"
    if 100_000 <= lo and hi < 1_000_000:
        return "easting_like"
    if -500 <= lo and hi <= 9000:
        return "elev_like"
    return "other"


def detect_columns(rows: list[list[str]]) -> tuple[dict, int, list[str]]:
    """Return ({role: column_index}, first_data_row, warnings)."""
    warnings: list[str] = []
    if not rows:
        raise ValueError("Empty GCP file")
    first = rows[0]
    numeric_first = sum(np.isfinite(_to_float(c)) for c in first)
    has_header = numeric_first < max(2, len(first) - 1)
    mapping: dict[str, int] = {}
    if has_header:
        for idx, h in enumerate(first):
            key = _norm(h)
            for role, keys in HEADER_KEYS.items():
                if role not in mapping and (key in keys or any(key.startswith(k) and len(k) > 2 for k in keys)):
                    mapping[role] = idx
                    break
    data = rows[1:] if has_header else rows
    ncol = max(len(r) for r in data)
    cols = [np.array([_to_float(r[i]) if i < len(r) else np.nan for r in data]) for i in range(ncol)]
    kinds = [_classify_numeric(c) for c in cols]

    # resolve X/Y labels by magnitude (handles Y=Easting / X=Northing southern African convention)
    if "x" in mapping and "y" in mapping and "easting" not in mapping and "northing" not in mapping:
        kx, ky = kinds[mapping["x"]], kinds[mapping["y"]]
        if kx == "northing_like" and ky == "easting_like":
            mapping["easting"], mapping["northing"] = mapping["y"], mapping["x"]
            warnings.append("Columns labelled X/Y follow the Y=Easting, X=Northing convention; swapped automatically.")
        else:
            mapping["easting"], mapping["northing"] = mapping["x"], mapping["y"]
    elif "x" in mapping and "easting" not in mapping:
        mapping["easting"] = mapping["x"]
    elif "y" in mapping and "northing" not in mapping:
        mapping["northing"] = mapping["y"]
    mapping.pop("x", None)
    mapping.pop("y", None)

    # Fallback on value ranges
    used = set(mapping.values())
    def take(kind, role):
        if role in mapping:
            return
        for i, k in enumerate(kinds):
            if i not in used and k == kind:
                mapping[role] = i
                used.add(i)
                return
    take("northing_like", "northing")
    take("easting_like", "easting")
    take("lat_like", "lat")
    take("lon_like", "lon")
    if "z" not in mapping:
        take("elev_like", "z")
    if "name" not in mapping:
        for i, k in enumerate(kinds):
            if i not in used and k == "text":
                mapping["name"] = i
                break
    has_proj = "easting" in mapping and "northing" in mapping
    has_geo = "lat" in mapping and "lon" in mapping
    if not (has_proj or has_geo):
        # generic N, E, Z after a name column: assume P,E,N,Z (most common surveyor order)
        num_idx = [i for i, k in enumerate(kinds) if k != "text"]
        if len(num_idx) >= 3:
            mapping.update({"easting": num_idx[0], "northing": num_idx[1], "z": num_idx[2]})
            warnings.append("Could not recognise columns from headers or values; assumed Easting, Northing, Elevation order.")
        else:
            raise ValueError("Could not find coordinate columns in GCP file")
    # sanity: if easting values look like northings, swap
    if has_proj and kinds[mapping["easting"]] == "northing_like" and kinds[mapping["northing"]] == "easting_like":
        mapping["easting"], mapping["northing"] = mapping["northing"], mapping["easting"]
        warnings.append("Easting and Northing columns were swapped based on coordinate magnitudes.")
    if "z" not in mapping:
        warnings.append("No elevation column found; elevations set to 0 (2D control only).")
    return mapping, (1 if has_header else 0), warnings


def load_gcps(path: str | Path, crs: str = "EPSG:20935", source_crs: str | None = None) -> GCPSet:
    """Load GCPs, auto-detecting columns. Lat/Lon files are projected into ``crs``."""
    path = Path(path)
    rows = _read_rows(path)
    # ODM gcp_list.txt: first line is a CRS, then geo_x geo_y geo_z im_x im_y image [name]
    if rows and len(rows[0]) <= 3 and not any(np.isfinite(_to_float(c)) for c in rows[0]):
        header = " ".join(rows[0])
        if header.upper().startswith(("EPSG", "WGS84", "+PROJ")):
            return _load_odm(rows, header, crs)
    mapping, start, warnings = detect_columns(rows)
    pts: dict[str, GCP] = {}
    geo = "lat" in mapping and "easting" not in mapping
    lon_l, lat_l = [], []
    for k, r in enumerate(rows[start:]):
        get = lambda role: (r[mapping[role]] if role in mapping and mapping[role] < len(r) else "")
        name = get("name") or f"GCP{k + 1}"
        z = _to_float(get("z")) if "z" in mapping else 0.0
        if geo:
            lat, lon = _to_float(get("lat")), _to_float(get("lon"))
            if not (np.isfinite(lat) and np.isfinite(lon)):
                continue
            lat_l.append(lat), lon_l.append(lon)
            e, n = lon, lat
        else:
            e, n = _to_float(get("easting")), _to_float(get("northing"))
            if not (np.isfinite(e) and np.isfinite(n)):
                continue
        is_check = str(get("check")).strip().lower() in ("check", "chk", "cp", "1", "true", "yes")
        p = pts.get(name) or GCP(name, e, n, z if np.isfinite(z) else 0.0, is_check)
        if "image" in mapping:
            px, py = _to_float(get("img_x")), _to_float(get("img_y"))
            if np.isfinite(px) and np.isfinite(py):
                p.image_obs.append((get("image"), px, py))
        pts[name] = p
    points = list(pts.values())
    if geo and points:
        from .crs import transform
        e, n = transform([p.easting for p in points], [p.northing for p in points],
                         src=source_crs or "EPSG:4326", dst=crs)
        for p, ee, nn in zip(points, e, n):
            p.easting, p.northing = float(ee), float(nn)
        warnings.append(f"Geographic coordinates projected to {crs}.")
    elif source_crs and source_crs != crs and points:
        from .crs import transform
        e, n, z = transform([p.easting for p in points], [p.northing for p in points],
                            [p.elevation for p in points], src=source_crs, dst=crs)
        for p, ee, nn, zz in zip(points, e, n, z):
            p.easting, p.northing, p.elevation = float(ee), float(nn), float(zz)
    warnings += validate(points)
    roles = {k: v for k, v in mapping.items()}
    return GCPSet(points, crs, roles, "geographic" if geo else "projected", warnings)


def _load_odm(rows, header, crs):
    pts: dict[str, GCP] = {}
    for r in rows[1:]:
        if len(r) < 6:
            continue
        x, y, z, px, py = (_to_float(v) for v in r[:5])
        name = r[6] if len(r) > 6 else f"{x:.3f}_{y:.3f}"
        p = pts.setdefault(name, GCP(name, x, y, z))
        p.image_obs.append((r[5], px, py))
    code = header.strip()
    return GCPSet(list(pts.values()), code if code.upper().startswith("EPSG") else crs,
                  {"format": "odm_gcp_list"}, "odm", validate(list(pts.values())))


def validate(points: list[GCP]) -> list[str]:
    w = []
    names = [p.name for p in points]
    if len(set(names)) != len(names):
        w.append("Duplicate GCP names found.")
    if len(points) < 5:
        w.append(f"Only {len(points)} GCPs: at least 5 well-distributed GCPs are recommended (ASPRS 2023 suggests more for large sites).")
    xyz = np.array([[p.easting, p.northing, p.elevation] for p in points]) if points else np.zeros((0, 3))
    if len(xyz) >= 3:
        from scipy.spatial.distance import pdist
        d = pdist(xyz[:, :2])
        if d.min() < 0.05:
            w.append("Some GCPs are closer than 5 cm to each other (possible duplicates).")
        # collinearity check
        c = xyz[:, :2] - xyz[:, :2].mean(0)
        s = np.linalg.svd(c, compute_uv=False)
        if s[-1] < 0.05 * s[0]:
            w.append("GCPs are nearly collinear: add points across the full site to control tilt.")
    return w


def write_odm_gcp_list(gcps: GCPSet, path: str | Path):
    """Write OpenDroneMap gcp_list.txt (requires image observations)."""
    lines = [gcps.crs]
    for p in gcps.points:
        for img, px, py in p.image_obs:
            lines.append(f"{p.easting:.4f} {p.northing:.4f} {p.elevation:.4f} {px:.2f} {py:.2f} {img} {p.name}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_csv(gcps: GCPSet, path: str | Path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Name", "Easting", "Northing", "Elevation", "Type"])
        for p in gcps.points:
            w.writerow([p.name, f"{p.easting:.4f}", f"{p.northing:.4f}", f"{p.elevation:.4f}", "Check" if p.is_check else "Control"])
