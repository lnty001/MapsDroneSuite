"""Coordinate reference systems.

Worldwide support comes from the full EPSG registry shipped with PROJ (pyproj):
any EPSG code, WKT, PROJ string or ``ESRI:`` code can be used.  Southern African
mining systems are pre-loaded as favourites, including Zimbabwe's

* Arc 1950 / UTM zone 35S  (EPSG:20935)  - datum Arc 1950, ellipsoid Clarke 1880 (Arc)
* Arc 1950 / UTM zone 36S  (EPSG:20936)  - datum Arc 1950, ellipsoid Clarke 1880 (Arc)

and the matching WGS 84 zones.  Datum shifts between Arc 1950 and WGS 84 use the
best transformation PROJ has available (grid / regional 3-parameter shifts).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer
from pyproj.database import query_crs_info
from pyproj.enums import PJType


@dataclass(frozen=True)
class CRSPreset:
    code: str
    label: str
    group: str


PRESETS: list[CRSPreset] = [
    CRSPreset("EPSG:20935", "Arc 1950 / UTM zone 35S (Clarke 1880) - Zimbabwe west", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:20936", "Arc 1950 / UTM zone 36S (Clarke 1880) - Zimbabwe east", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:20934", "Arc 1950 / UTM zone 34S (Clarke 1880)", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:4209", "Arc 1950 geographic (lat/long, Clarke 1880)", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:32735", "WGS 84 / UTM zone 35S", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:32736", "WGS 84 / UTM zone 36S", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:22235", "Cape / UTM zone 35S", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:2053", "Hartebeesthoek94 / Lo29 (South Africa)", "Zimbabwe / Southern Africa"),
    CRSPreset("EPSG:4326", "WGS 84 geographic (GNSS / drone EXIF)", "Global"),
    CRSPreset("EPSG:4979", "WGS 84 3D geographic (ellipsoidal height)", "Global"),
    CRSPreset("EPSG:3857", "WGS 84 / Pseudo-Mercator (web maps)", "Global"),
    CRSPreset("EPSG:9000", "ITRF2014 geographic", "Global"),
]

DEFAULT_CRS = "EPSG:20935"


def get_crs(code: str | int) -> CRS:
    if isinstance(code, int):
        return CRS.from_epsg(code)
    return CRS.from_user_input(code)


def describe(code: str | int) -> dict:
    """Return the key geodetic parameters of a CRS (for reports)."""
    crs = get_crs(code)
    geod = crs.geodetic_crs
    ell = crs.ellipsoid
    info = {
        "name": crs.name,
        "code": crs.to_string(),
        "type": crs.type_name,
        "datum": geod.datum.name if geod else "",
        "ellipsoid": ell.name if ell else "",
        "semi_major_m": ell.semi_major_metre if ell else None,
        "inverse_flattening": ell.inverse_flattening if ell else None,
        "projection": crs.coordinate_operation.method_name if crs.coordinate_operation else "Geographic",
        "units": crs.axis_info[0].unit_name if crs.axis_info else "",
        "area_of_use": crs.area_of_use.name if crs.area_of_use else "",
    }
    if crs.coordinate_operation:
        for p in crs.coordinate_operation.params:
            info[f"param:{p.name}"] = p.value
    return info


def search(text: str, limit: int = 50) -> list[tuple[str, str]]:
    """Search the worldwide EPSG/ESRI registry by name, e.g. 'UTM zone 35S'."""
    text_l = text.lower().strip()
    out = []
    for auth in ("EPSG", "ESRI"):
        for info in query_crs_info(auth_name=auth, pj_types=[PJType.PROJECTED_CRS, PJType.GEOGRAPHIC_2D_CRS,
                                                              PJType.GEOGRAPHIC_3D_CRS, PJType.COMPOUND_CRS]):
            label = f"{info.auth_name}:{info.code}"
            if text_l in info.name.lower() or text_l == label.lower() or text_l == info.code:
                out.append((label, info.name))
                if len(out) >= limit:
                    return out
    return out


def utm_zone_for(lon: float, lat: float) -> int:
    return int((lon + 180) // 6) + 1


def suggest_utm(lon: float, lat: float, datum: str = "WGS84") -> str:
    """Suggest the UTM CRS for a lon/lat. In Zimbabwe, Arc 1950 zones are returned when datum='Arc1950'."""
    zone = utm_zone_for(lon, lat)
    south = lat < 0
    if datum.lower().replace(" ", "") in ("arc1950", "arc"):
        if south and 34 <= zone <= 36:
            return f"EPSG:{20900 + zone}"
    return f"EPSG:{(32700 if south else 32600) + zone}"


class Transformer3D:
    """Thin wrapper over pyproj with always_xy=True (Easting/Longitude first)."""

    def __init__(self, src: str | int, dst: str | int):
        self.src, self.dst = get_crs(src), get_crs(dst)
        self._t = Transformer.from_crs(self.src, self.dst, always_xy=True)

    @property
    def description(self) -> str:
        return self._t.description

    @property
    def accuracy_m(self) -> float | None:
        acc = getattr(self._t, "accuracy", None)
        return acc if acc is not None and acc >= 0 else None

    def __call__(self, x, y, z=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if z is None:
            return self._t.transform(x, y)
        return self._t.transform(x, y, np.asarray(z, dtype=float))


def transform(x, y, z=None, src="EPSG:4326", dst=DEFAULT_CRS):
    return Transformer3D(src, dst)(x, y, z)


def scale_factor(code: str | int, lon: float, lat: float) -> float:
    """Point scale factor (grid/ground) of a projected CRS at lon/lat - used for ground-distance corrections."""
    from pyproj import Proj
    crs = get_crs(code)
    if not crs.is_projected:
        return 1.0
    f = Proj(crs).get_factors(lon, lat)
    return float(f.meridional_scale)
