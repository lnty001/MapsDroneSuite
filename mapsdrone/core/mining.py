"""Mine indices from survey surfaces: slope geometry, stripping ratio, haul roads, freeboard, design conformance.

Angle definitions (measured on a vertical section, from horizontal):
* Bench face angle: toe to crest of one face
* Inter-ramp angle: toe to toe of a stack of benches with no ramp between them
* Overall slope angle: toe of the lowest face to crest of the highest face, ramps included
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .surface import Grid
from .terrain import _derived, limit_cells, profile, resample_to, sample_grid


# ------------------------------------------------------------------ slope geometry
def analyse_section(chainage, z, face_angle=35.0, min_face_height=2.0, min_berm=1.0, max_berm=60.0, ramp_width=15.0) -> list[dict]:
    """Split a section into walls and measure every bench.

    A face is a run steeper than ``face_angle``. Flatter ground narrower than ``min_berm`` is part of the face;
    wider than ``max_berm`` ends the wall; between ``ramp_width`` and ``max_berm`` it counts as a ramp."""
    ch, z = np.asarray(chainage, float), np.asarray(z, float)
    ok = np.isfinite(z)
    ch, z = ch[ok], z[ok]
    if len(ch) < 3:
        return []
    ang = np.degrees(np.arctan2(np.diff(z), np.diff(ch)))
    sign = np.where(ang >= face_angle, 1, np.where(ang <= -face_angle, -1, 0))
    runs = []                                     # [sign, first point, last point]
    for i, s in enumerate(sign):
        if s == 0:
            continue
        if runs and runs[-1][0] == s and ch[i] - ch[runs[-1][2]] < min_berm:
            runs[-1][2] = i + 1
        else:
            runs.append([s, i, i + 1])
    runs = [r for r in runs if abs(z[r[2]] - z[r[1]]) >= min_face_height]
    groups = []
    for r in runs:
        if groups and groups[-1][-1][0] == r[0] and ch[r[1]] - ch[groups[-1][-1][2]] <= max_berm:
            groups[-1].append(r)
        else:
            groups.append([r])
    walls = []
    for g in groups:
        faces = [(a, b) if s > 0 else (b, a) for s, a, b in g]     # (toe, crest)
        faces.sort(key=lambda f: z[f[0]])
        benches, ramps = [], 0
        for k, (t, c) in enumerate(faces):
            h, w = z[c] - z[t], abs(ch[c] - ch[t])
            berm = abs(ch[faces[k + 1][0]] - ch[c]) if k + 1 < len(faces) else None
            is_ramp = berm is not None and berm >= ramp_width
            ramps += is_ramp
            benches.append({"bench": k + 1, "toe_z": float(z[t]), "crest_z": float(z[c]), "height": float(h),
                            "face_angle": float(np.degrees(np.arctan2(h, w))), "berm_above": None if berm is None else float(berm),
                            "ramp_above": bool(is_ramp), "toe_ch": float(ch[t]), "crest_ch": float(ch[c])})
        t0, c1 = faces[0][0], faces[-1][1]
        # inter-ramp stacks: toe to toe between ramps
        stacks, start = [], 0
        for k in range(len(faces)):
            if k == len(faces) - 1 or benches[k]["ramp_above"]:
                if k > start:
                    a, b = faces[start][0], faces[k][0]
                    stacks.append(float(np.degrees(np.arctan2(z[b] - z[a], abs(ch[b] - ch[a])))))
                start = k + 1
        walls.append({"benches": benches, "height": float(z[c1] - z[t0]), "width": float(abs(ch[c1] - ch[t0])),
                      "overall_angle": float(np.degrees(np.arctan2(z[c1] - z[t0], abs(ch[c1] - ch[t0])))),
                      "inter_ramp": stacks, "ramps": int(ramps), "toe_ch": float(ch[t0]), "crest_ch": float(ch[c1])})
    return walls


def slope_section(grid: Grid, line, limits: dict | None = None, **kw) -> dict:
    """Bench table for a section line drawn across a pit wall, dump or dam."""
    p = profile(grid, line)
    walls = analyse_section(p["chainage"], p["z"][grid.name], **kw)
    return {"profile": p, "walls": walls, "rows": bench_rows(walls, limits)}


def _check(row, w, b, lim):
    bad = []
    if b is not None:
        if lim.get("face") and b["face_angle"] > lim["face"]:
            bad.append("face too steep")
        if lim.get("height") and b["height"] > lim["height"]:
            bad.append("bench too high")
        if lim.get("berm") and b["berm_above"] is not None and b["berm_above"] < lim["berm"]:
            bad.append("berm too narrow")
    elif lim.get("overall") and w["overall_angle"] > lim["overall"]:
        bad.append("overall too steep")
    if any(lim.values()):
        row["Check"] = "OK" if not bad else ", ".join(bad)
    return row


def bench_rows(walls, limits=None, label="Wall") -> list[dict]:
    lim = limits or {}
    rows = []
    for i, w in enumerate(walls):
        for b in w["benches"]:
            rows.append(_check({"Wall": f"{label} {i + 1}", "Item": f"Bench {b['bench']}", "Toe Z": b["toe_z"], "Crest Z": b["crest_z"],
                                "Height (m)": b["height"], "Angle (°)": b["face_angle"], "Berm above (m)": b["berm_above"]}, w, b, lim))
        for k, a in enumerate(w["inter_ramp"]):
            rows.append(_check({"Wall": f"{label} {i + 1}", "Item": f"Inter-ramp {k + 1}", "Toe Z": None, "Crest Z": None, "Height (m)": None,
                                "Angle (°)": a, "Berm above (m)": None}, w, None, {"_": any(lim.values())}))
        rows.append(_check({"Wall": f"{label} {i + 1}", "Item": "Overall slope", "Toe Z": w["benches"][0]["toe_z"],
                            "Crest Z": w["benches"][-1]["crest_z"], "Height (m)": w["height"], "Angle (°)": w["overall_angle"],
                            "Berm above (m)": None}, w, None, lim))
    return rows


def pit_sectors(grid: Grid, sectors=8, centre=None, limits=None, **kw) -> dict:
    """Radial sections from the pit floor outwards: overall angle, bench heights and berms by azimuth."""
    g = limit_cells(grid)
    if centre is None:
        zlo, zhi = np.nanmin(g.z), np.nanmax(g.z)
        lab, n = ndimage.label(np.nan_to_num(g.z, nan=np.inf) <= zlo + 0.05 * (zhi - zlo))
        big = int(np.argmax(ndimage.sum(lab > 0, lab, range(1, n + 1)))) + 1
        r, c = ndimage.center_of_mass(lab == big)
        centre = (g.x0 + (c + 0.5) * g.cell, g.y0 - (r + 0.5) * g.cell)
    x, y = centre
    ext = grid.extent
    reach = max(np.hypot(x - ex, y - ey) for ex in ext[:2] for ey in ext[2:])
    rows, lines = [], []
    lim = limits or {}
    for k in range(int(sectors)):
        az = 360.0 * k / sectors
        end = (x + reach * np.sin(np.radians(az)), y + reach * np.cos(np.radians(az)))
        p = profile(grid, [(x, y), end])
        up = [w for w in analyse_section(p["chainage"], p["z"][grid.name], **kw) if w["crest_ch"] > w["toe_ch"]]
        if not up:
            rows.append({"Azimuth (°)": az, "Benches": 0, "Wall height (m)": None, "Overall angle (°)": None, "Inter-ramp max (°)": None,
                         "Face angle max (°)": None, "Bench height max (m)": None, "Berm min (m)": None})
            if any(lim.values()):
                rows[-1]["Check"] = "no wall found"
            continue
        w = up[0]
        b = w["benches"]
        berms = [q["berm_above"] for q in b if q["berm_above"] is not None]
        row = {"Azimuth (°)": az, "Benches": len(b), "Wall height (m)": w["height"], "Overall angle (°)": w["overall_angle"],
               "Inter-ramp max (°)": max(w["inter_ramp"]) if w["inter_ramp"] else None, "Face angle max (°)": max(q["face_angle"] for q in b),
               "Bench height max (m)": max(q["height"] for q in b), "Berm min (m)": min(berms) if berms else None}
        if any(lim.values()):
            bad = {s for q in b for s in _check({}, w, q, lim)["Check"].split(", ")} | set(_check({}, w, None, lim)["Check"].split(", "))
            row["Check"] = ", ".join(sorted(bad - {"OK"})) or "OK"
        rows.append(row)
        s, e = w["toe_ch"], w["crest_ch"]
        lines.append(np.column_stack([np.interp([s, e], p["chainage"], p["x"]), np.interp([s, e], p["chainage"], p["y"])]))
    return {"centre": centre, "rows": rows, "lines": lines}


# ------------------------------------------------------------------ stripping ratio
def stripping_ratio(topo: Grid, pit: Grid, roof: Grid, floor: Grid, ore_density=2.7, waste_density=2.5, polygon=None) -> dict:
    """Ore and waste between the original ground and the pit (as-mined or design), with ore between roof and floor."""
    ref = pit
    t, r, f = (resample_to(g, ref).z for g in (topo, roof, floor))
    total = np.where(np.isfinite(t) & np.isfinite(ref.z), np.maximum(t - ref.z, 0.0), 0.0)
    ore = np.minimum(r, t) - np.maximum(f, ref.z)
    ore = np.where(np.isfinite(ore), np.clip(ore, 0.0, None), 0.0)
    ore = np.minimum(ore, total)
    if polygon is not None:
        from .volume import polygon_mask
        m = polygon_mask(ref, polygon)
        total, ore = total * m, ore * m
    a = ref.cell ** 2
    vo, vt = float(ore.sum() * a), float(total.sum() * a)
    return ratio_figures(vo * ore_density, vt - vo, waste_density, ore_m3=vo)


def ratio_figures(ore_t: float, waste_m3: float, waste_density: float, ore_m3: float | None = None, value_per_t=0.0, ore_cost_per_t=0.0,
                  waste_cost_per_t=0.0, explosive_kg=0.0, swell=1.3, payload_t=0.0) -> dict:
    """Stripping ratio, break-even ratio, powder factor and truck loads from tonnages and costs."""
    if ore_t <= 0:
        raise ValueError("There is no ore in this calculation, so a stripping ratio cannot be given")
    waste_t = waste_m3 * waste_density
    out = {"Ore (t)": float(ore_t), "Waste (t)": float(waste_t), "Waste (bank m³)": float(waste_m3),
           "Waste (loose m³)": float(waste_m3 * swell), "Stripping ratio (t waste : t ore)": waste_t / ore_t,
           "Stripping ratio (m³ waste : t ore)": waste_m3 / ore_t}
    if ore_m3:
        out["Ore (bank m³)"] = float(ore_m3)
        out["Stripping ratio (m³ : m³)"] = waste_m3 / ore_m3
    if value_per_t and waste_cost_per_t:
        out["Break-even stripping ratio (t : t)"] = (value_per_t - ore_cost_per_t) / waste_cost_per_t
    if explosive_kg:
        out["Powder factor (kg/t)"] = explosive_kg / (ore_t + waste_t)
        if ore_m3:
            out["Powder factor (kg/m³)"] = explosive_kg / (ore_m3 + waste_m3)
    if payload_t:
        out["Truck loads"] = float(np.ceil((ore_t + waste_t) / payload_t))
    return out


# ------------------------------------------------------------------ haul roads
def haul_road(grid: Grid, line, max_grade=10.0, window_m=10.0) -> dict:
    """Gradient along a road centreline by a moving straight-line fit over ``window_m``."""
    p = profile(grid, line)
    ch, z = p["chainage"], p["z"][grid.name]
    ok = np.isfinite(z)
    if ok.sum() < 3:
        raise ValueError("The road line does not cross the surface")
    ch, z, x, y = ch[ok], z[ok], p["x"][ok], p["y"][ok]
    lo = np.searchsorted(ch, ch - window_m / 2 - 1e-9)
    hi = np.searchsorted(ch, ch + window_m / 2 + 1e-9)
    zc, cc = z - z.mean(), ch - ch.mean()
    S = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    s1, sx, sz, sxx, sxz = S(np.ones_like(cc)), S(cc), S(zc), S(cc * cc), S(cc * zc)
    n, X, Z, XX, XZ = (s[hi] - s[lo] for s in (s1, sx, sz, sxx, sxz))
    grade = (n * XZ - X * Z) / np.maximum(n * XX - X * X, 1e-12) * 100
    over = np.abs(grade) > max_grade
    L = float(ch[-1] - ch[0])
    seg = np.diff(ch)
    k = int(np.argmax(np.abs(grade)))
    summary = {"Length (m)": L, "Start Z": float(z[0]), "End Z": float(z[-1]), "Mean grade %": float((z[-1] - z[0]) / L * 100),
               "Steepest grade %": float(grade[k]), "Steepest at chainage (m)": float(ch[k]),
               f"Length over {max_grade:g}% (m)": float((seg * (over[1:] & over[:-1])).sum())}
    rows = []
    lab, m = ndimage.label(over)
    for i in range(1, m + 1):
        j = np.flatnonzero(lab == i)
        if ch[j[-1]] - ch[j[0]] <= 0:
            continue
        rows.append({"From (m)": float(ch[j[0]]), "To (m)": float(ch[j[-1]]), "Length (m)": float(ch[j[-1]] - ch[j[0]]),
                     "Max grade %": float(grade[j][np.argmax(np.abs(grade[j]))]), "E": float(x[j[0]]), "N": float(y[j[0]])})
    return {"chainage": ch, "z": z, "grade": grade, "summary": summary, "steep": rows,
            "steep_lines": [np.column_stack([x[lab == i], y[lab == i]]) for i in range(1, m + 1) if (lab == i).sum() > 1]}


# ------------------------------------------------------------------ dams
def freeboard(grid: Grid, crest_line, water_level: float, required=1.0, search_m=3.0) -> dict:
    """Freeboard along a dam or tailings wall. The crest is the highest ground within ``search_m`` of the line."""
    p = profile(grid, crest_line)
    d = np.gradient(np.column_stack([p["x"], p["y"]]), axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    off = np.arange(-search_m, search_m + grid.cell / 2, grid.cell)
    zz = sample_grid(grid, p["x"][:, None] - d[:, 1:] * off, p["y"][:, None] + d[:, :1] * off)
    crest = np.where(np.isfinite(zz), zz, -np.inf).max(1)
    crest = np.where(np.isfinite(crest), crest, np.nan)
    if not np.isfinite(crest).any():
        raise ValueError("The crest line does not cross the surface")
    k = int(np.nanargmin(crest))
    fb = crest - water_level
    low = np.nan_to_num(fb, nan=np.inf) < required
    step = p["chainage"][1] - p["chainage"][0]
    return {"chainage": p["chainage"], "crest": crest, "freeboard": fb,
            "summary": {"Water level (m)": float(water_level), "Lowest crest (m)": float(crest[k]), "Minimum freeboard (m)": float(fb[k]),
                        "At chainage (m)": float(p["chainage"][k]), "E": float(p["x"][k]), "N": float(p["y"][k]),
                        "Mean freeboard (m)": float(np.nanmean(fb)), "Required (m)": float(required),
                        "Length below required (m)": float(low.sum() * step), "Check": "below required" if low.any() else "OK"}}


# ------------------------------------------------------------------ design conformance
def conformance(as_built: Grid, design: Grid, tolerance=0.5, polygon=None) -> tuple[Grid, list[dict]]:
    """As-built against design: + above design (under-dug / over-filled), - below design (over-dug / under-filled)."""
    d = as_built.z - resample_to(design, as_built).z
    m = np.isfinite(d)
    if polygon is not None:
        from .volume import polygon_mask
        m &= polygon_mask(as_built, polygon)
    if not m.any():
        raise ValueError("The two surfaces do not overlap")
    v = d[m]
    a = as_built.cell ** 2
    rows = []
    for name, k in (("Within tolerance", np.abs(v) <= tolerance), ("Above design", v > tolerance), ("Below design", v < -tolerance)):
        rows.append({"Conformance": name, "Area (m²)": float(k.sum() * a), "Share %": float(k.mean() * 100),
                     "Volume (m³)": float(np.abs(v[k]).sum() * a), "Mean difference (m)": float(v[k].mean()) if k.any() else 0.0})
    g = _derived(as_built, np.where(m, d, np.nan), "Conformance", "RdBu_r", "m from design", vmin=-3 * tolerance, vmax=3 * tolerance)
    return g, rows
