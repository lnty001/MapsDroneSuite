"""Canopy, surface analysis, mine and image indices, checked against shapes with known answers."""
import numpy as np
import pytest

from mapsdrone.core import canopy as CH, indices as IX, mining as M, terrain as T
from mapsdrone.core.surface import Grid


def grid(fn, n=200, cell=0.5, x0=1000.0, y0=5000.0, name="s"):
    g = Grid(np.zeros((n, n)), x0, y0, cell, "EPSG:20935", name)
    X, Y = g.mesh()
    g.z = np.asarray(fn(X, Y), float)
    return g


# ------------------------------------------------------------------ surface analysis
def test_slope_aspect_on_plane():
    g = grid(lambda x, y: 1200 - 0.5 * (x - 1000))            # falls to the east
    assert np.allclose(T.slope(g).z, np.degrees(np.arctan(0.5)))
    assert np.allclose(T.slope(g, "percent").z, 50)
    assert np.allclose(T.aspect(g).z, 90)
    assert np.allclose(T.aspect(grid(lambda x, y: 0.3 * y)).z, 180)   # rises north, faces south
    assert np.allclose(T.roughness(g).z[5:-5, 5:-5], 0, atol=1e-9)
    assert np.allclose(T.tpi(g, 5).z[20:-20, 20:-20], 0, atol=1e-9)


def test_curvature_of_sphere_cap():
    R = 200.0
    g = grid(lambda x, y: np.sqrt(R ** 2 - (x - 1050) ** 2 - (y - 4950) ** 2))
    k = T.curvature(g, "profile", smooth=0).z
    assert np.nanmedian(k[60:90, 60:90]) == pytest.approx(1 / R, rel=0.02)
    # contour of radius r on the sphere: plan curvature is 1 / r
    X, Y = g.mesh()
    kp = T.curvature(g, "plan", smooth=0).z
    assert kp[100, 160] == pytest.approx(1 / np.hypot(X[100, 160] - 1050, Y[100, 160] - 4950), rel=0.02)


def test_slope_table_sums_to_area():
    g = grid(lambda x, y: 10 * np.sin(x / 9) + 5 * np.cos(y / 7))
    t = T.slope_table(g)
    assert sum(r["Plan area (m²)"] for r in t) == pytest.approx(100 * 100)
    assert sum(r["Share %"] for r in t) == pytest.approx(100)


def test_ponding_volume_of_conical_pit():
    # cone 20 m radius, 5 m deep in ground sloping very gently
    f = lambda x, y: 100 - np.clip(5 * (1 - np.hypot(x - 1050, y - 4950) / 20), 0, None)
    d = T.drainage(grid(f))
    ponds = T.pond_table(d["ponding"], d["grid"])
    assert len(ponds) == 1
    assert ponds[0]["Volume (m³)"] == pytest.approx(np.pi * 400 * 5 / 3, rel=0.01)
    assert ponds[0]["Spill level (m)"] == pytest.approx(100, abs=0.01)


def test_drainage_valley_collects_everything():
    g = grid(lambda x, y: np.abs(x - 1050.25) * 0.3 + (y - 4900) * 0.05)       # V-valley draining south
    d = T.drainage(g, stream_area_m2=2000)
    assert np.nanmax(d["catchment_m2"].z) > 0.9 * 100 * 100
    assert d["streams"]
    longest = max(d["streams"], key=len)
    assert np.allclose(longest[:, 0], 1050.25, atol=1.0) and longest[-1, 1] < longest[0, 1]
    mask, area = T.catchment(d, 1050.25, 4900.5)
    assert area > 0.9 * 100 * 100
    _, half = T.catchment(d, 1050.25, 4950.0, snap_m=1)
    assert half == pytest.approx(5000, rel=0.1)


def test_catchment_of_closed_pit():
    # everything slopes into a flat-floored bowl of 30 m radius; outside it the ground falls away
    f = lambda x, y: 100 - np.abs(np.hypot(x - 1050, y - 4950).clip(10, None) - 30) * 0.2
    d = T.drainage(grid(f))
    _, area = T.catchment(d, 1050, 4950)
    assert area == pytest.approx(np.pi * 900, rel=0.06)


def test_drainage_with_no_data_hole():
    g = grid(lambda x, y: 0.1 * x)
    g.z[80:120, 80:120] = np.nan
    d = T.drainage(g)
    assert np.isnan(d["catchment_m2"].z[100, 100]) and np.isfinite(d["catchment_m2"].z[10, 10])


def test_flood_connected_only():
    f = lambda x, y: np.minimum(np.hypot(x - 1025, y - 4950), np.hypot(x - 1075, y - 4950)) / 4 + 100
    g = grid(f)
    _, both = T.flood(g, 102)
    _, one = T.flood(g, 102, seed=(1025, 4950))
    assert both["Area (m²)"] == pytest.approx(2 * np.pi * 64, rel=0.03)
    assert one["Area (m²)"] == pytest.approx(np.pi * 64, rel=0.03)
    assert one["Volume (m³)"] == pytest.approx(np.pi * 64 * 2 / 3, rel=0.03)
    assert one["Reaches edge of survey"] == "no"
    with pytest.raises(ValueError):
        T.flood(g, 102, seed=(1050, 4905))


def test_viewshed_wall_hides_ground():
    flat, r = T.viewshed(grid(lambda x, y: 100 + 0 * x), 1020, 4950)
    assert r["Visible %"] == pytest.approx(100)
    g = grid(lambda x, y: np.where((x > 1050) & (x < 1051), 110.0, 100.0))
    v, _ = T.viewshed(g, 1020, 4950)
    c = lambda x: int((x - 1000) / 0.5)
    assert v.z[100, c(1040)] == 1 and v.z[100, c(1080)] == 0


def test_profile_and_stats():
    g = grid(lambda x, y: 100 + 0.1 * (x - 1000))
    p = T.profile(g, [(1010, 4950), (1060, 4950)])
    s = T.profile_stats(p["chainage"], p["z"]["s"])
    assert s["Length (m)"] == pytest.approx(50) and s["Climb (m)"] == pytest.approx(5) and s["Mean gradient %"] == pytest.approx(10)


def test_sample_ignores_no_data_neighbours():
    g = grid(lambda x, y: 1000 + 0 * x)
    g.z[:, 100:] = np.nan
    v = T.sample_grid(g, [1049.8, 1080.0], [4950, 4950])
    assert v[0] == pytest.approx(1000) and np.isnan(v[1])


# ------------------------------------------------------------------ canopy
TREES = [(1015, 4985, 8.0, 3.0), (1040, 4980, 12.0, 4.0), (1070, 4960, 5.0, 2.5), (1030, 4930, 15.0, 5.0), (1080, 4920, 6.0, 2.0),
         (1055, 4935, 9.0, 3.5)]


def _woodland():
    ground = lambda x, y: 1200 + 0.2 * (x - 1000) + 3 * np.sin(y / 20)
    def top(x, y):
        h = np.zeros(x.shape)
        for e, n, H, R in TREES:
            h = np.maximum(h, H * np.sqrt(np.clip(1 - (np.hypot(x - e, y - n) / R) ** 2, 0, None)))
        return ground(x, y) + h
    return grid(top, 400, 0.25, name="DSM"), grid(ground, 100, 1.0, name="DTM")


def test_canopy_heights_trees_and_crowns():
    dsm, dtm = _woodland()
    chm = CH.canopy_height_model(dsm, dtm)
    res = CH.detect_trees(chm)
    assert len(res["trees"]) == len(TREES) == len(res["crowns"])
    for e, n, H, R in TREES:
        t = min(res["trees"], key=lambda q: np.hypot(q["E"] - e, q["N"] - n))
        assert np.hypot(t["E"] - e, t["N"] - n) < 0.5
        assert t["Height (m)"] == pytest.approx(H, abs=0.25)
        assert t["Crown diameter (m)"] == pytest.approx(2 * R, rel=0.15)
    stats, classes = CH.canopy_summary(chm, res["trees"])
    assert sum(c["Share %"] for c in classes) == pytest.approx(100)
    assert next(s["Value"] for s in stats if s["Canopy statistic"] == "Trees per hectare") == pytest.approx(6, rel=0.01)


def test_buildings_removed_with_greenness():
    dsm, dtm = _woodland()
    X, Y = dsm.mesh()
    shed = (np.abs(X - 1090) < 5) & (np.abs(Y - 4985) < 5)
    dsm.z[shed] += 6
    green = dsm.like(np.where(shed, -0.1, 0.3))
    assert len(CH.detect_trees(CH.canopy_height_model(dsm, dtm))["trees"]) > len(TREES)
    assert len(CH.detect_trees(CH.canopy_height_model(dsm, dtm, vegetation=green))["trees"]) == len(TREES)


def test_no_trees_and_no_overlap():
    g = grid(lambda x, y: 100 + 0 * x)
    assert CH.detect_trees(CH.canopy_height_model(g, g))["trees"] == []
    with pytest.raises(ValueError):
        CH.canopy_height_model(g, grid(lambda x, y: 0 * x, x0=90_000))


def test_vegetation_classes_in_cloud():
    from mapsdrone.core.lidar import PointCloud
    dtm = grid(lambda x, y: 100 + 0 * x)
    pc = PointCloud(np.array([[1050, 4950, 100.0], [1050, 4950, 100.4], [1050, 4950, 101.0], [1050, 4950, 108.0], [1051, 4951, 108.0]]),
                    classification=np.array([2, 1, 1, 1, 6], np.uint8))
    assert CH.classify_vegetation(pc, dtm).classification.tolist() == [2, 3, 4, 5, 6]


def test_canopy_change():
    dsm, dtm = _woodland()
    old = CH.canopy_height_model(dsm, dtm)
    new = old.like(np.where(old.mesh()[0] > 1050, 0.0, old.z))
    _, rows = CH.change(new, old)
    r = {q["Canopy change"]: q["Value"] for q in rows}
    assert r["Canopy cleared (m²)"] > 0 and r["New canopy (m²)"] == 0


# ------------------------------------------------------------------ mine indices
def _pit(face=70.0, h=10.0, berm=6.0, n=4, r0=20.0):
    """Circular benched pit with a flat floor at 1000 m."""
    run = h / np.tan(np.radians(face))
    r, z = [0.0, r0], [1000.0, 1000.0]
    for k in range(n):
        r += [r[-1] + run]
        z += [z[-1] + h]
        r += [r[-1] + (berm if k < n - 1 else 200)]
        z += [z[-1]]
    return grid(lambda x, y: np.interp(np.hypot(x - 1100, y - 4900), r, z), 1000, 0.2, name="pit"), run


def test_bench_geometry():
    g, run = _pit()
    s = M.slope_section(g, [(1100, 4900), (1195, 4900)], limits={"face": 75, "berm": 7})
    w, = s["walls"]
    assert len(w["benches"]) == 4
    assert w["height"] == pytest.approx(40, abs=0.3)
    assert np.allclose([b["face_angle"] for b in w["benches"]], 70, atol=2)
    assert np.allclose([b["berm_above"] for b in w["benches"][:3]], 6, atol=0.5)
    assert w["overall_angle"] == pytest.approx(np.degrees(np.arctan(40 / (4 * run + 18))), abs=0.7)
    assert w["inter_ramp"][0] == pytest.approx(np.degrees(np.arctan(10 / (run + 6))), abs=0.7)
    assert [r["Check"] for r in s["rows"] if r["Item"] == "Bench 1"] == ["berm too narrow"]
    # a line right across the pit gives both walls
    assert len(M.slope_section(g, [(1005, 4900), (1195, 4900)])["walls"]) == 2


def test_pit_sectors():
    g, run = _pit()
    r = M.pit_sectors(g, 8)
    assert r["centre"] == pytest.approx((1100, 4900), abs=0.5)
    assert all(q["Benches"] == 4 for q in r["rows"])
    assert np.ptp([q["Overall angle (°)"] for q in r["rows"]]) < 1.0


def test_stripping_ratio_slab():
    flat = lambda z, n: grid(lambda x, y: z + 0 * x, name=n)
    # 20 m pit, 5 m of ore between 85 and 90
    r = M.stripping_ratio(flat(100, "topo"), flat(80, "pit"), flat(90, "roof"), flat(85, "floor"), 2.7, 2.5)
    assert r["Ore (bank m³)"] == pytest.approx(50_000) and r["Waste (bank m³)"] == pytest.approx(150_000)
    assert r["Stripping ratio (m³ : m³)"] == pytest.approx(3)
    assert r["Stripping ratio (t waste : t ore)"] == pytest.approx(150 * 2.5 / (50 * 2.7))
    # only part of the seam mined
    assert M.stripping_ratio(flat(100, "t"), flat(88, "p"), flat(90, "r"), flat(85, "f"))["Ore (bank m³)"] == pytest.approx(20_000)
    with pytest.raises(ValueError):
        M.stripping_ratio(flat(100, "t"), flat(95, "p"), flat(90, "r"), flat(85, "f"))


def test_break_even_and_powder_factor():
    r = M.ratio_figures(1000, 1200, 2.5, value_per_t=50, ore_cost_per_t=20, waste_cost_per_t=3, explosive_kg=1000, payload_t=40)
    assert r["Break-even stripping ratio (t : t)"] == pytest.approx(10)
    assert r["Powder factor (kg/t)"] == pytest.approx(0.25) and r["Truck loads"] == 100


def test_haul_road_grades():
    # 8% for 50 m, then 14%
    g = grid(lambda x, y: np.interp(x, [1000, 1050, 1100], [100, 104, 111]))
    r = M.haul_road(g, [(1002, 4950), (1098, 4950)], 10, 10)
    assert r["grade"][20] == pytest.approx(8, abs=0.05) and r["summary"]["Steepest grade %"] == pytest.approx(14, abs=0.05)
    assert len(r["steep"]) == 1 and r["steep"][0]["Length (m)"] == pytest.approx(50, abs=4)


def test_freeboard_low_spot():
    # wall 4 m wide on top, with a 0.6 m dip; the line is drawn 1 m off the crest
    f = lambda x, y: np.where(np.abs(y - 4950) < 2, 110 - 0.6 * (np.abs(x - 1060) < 3), 100.0)
    r = M.freeboard(grid(f), [(1010, 4953), (1090, 4953)], 108.5, 1.0)["summary"]
    assert r["Minimum freeboard (m)"] == pytest.approx(0.9) and r["E"] == pytest.approx(1060, abs=3.5) and r["Check"] == "below required"


def test_conformance():
    d = grid(lambda x, y: 100 + 0 * x, name="design")
    a = grid(lambda x, y: 100 + np.where(x < 1025, 1.0, np.where(x > 1075, -2.0, 0.1)))
    _, rows = M.conformance(a, d, 0.5)
    assert [r["Share %"] for r in rows] == pytest.approx([50, 25, 25])
    assert rows[2]["Volume (m³)"] == pytest.approx(25 * 100 * 2)


# ------------------------------------------------------------------ image indices
def test_rgb_indices_and_threshold():
    rgb = np.zeros((40, 80, 3), np.uint8)
    rgb[:, :20] = (60, 140, 50)
    rgb[:, 20:] = (170, 100, 60)
    bands, frame = IX.from_rgb(rgb, (0, 80, 0, 40))
    exg = IX.compute("ExG", bands, frame)
    assert exg.z[0, 0] == pytest.approx((280 - 110) / 250)
    assert IX.compute("IronOxide", bands, frame).z[0, 50] == pytest.approx(170 / 60)
    t = IX.threshold_area(exg)
    assert t["Area above (m²)"] == pytest.approx(800) and t["Share above %"] == pytest.approx(25)
    with pytest.raises(ValueError, match="nir"):
        IX.compute("NDVI", bands, frame)


def test_multispectral_file(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    p = tmp_path / "ms.tif"
    a = np.stack([np.full((60, 90), v, np.uint16) for v in (6000, 9000, 3000, 30000)])
    with rasterio.open(p, "w", driver="GTiff", height=60, width=90, count=4, dtype="uint16", crs="EPSG:20935",
                       transform=from_origin(1000, 5000, 0.1, 0.1)) as d:
        d.write(a)
        for i, n in enumerate(("Red", "Green", "Blue", "NIR"), 1):
            d.set_band_description(i, n)
    b = IX.guess_bands(p)
    assert b == {"red": 1, "green": 2, "blue": 3, "nir": 4}
    assert "NDVI" in IX.available(b) and "Clay" not in IX.available(b)
    bands, frame = IX.load_bands(p, b, max_cells=600)
    assert frame.cell == pytest.approx(0.3) and frame.z.size <= 600
    assert np.nanmean(IX.compute("NDVI", bands, frame).z) == pytest.approx(24 / 36, abs=1e-4)


# ------------------------------------------------------------------ command line
def test_command_line(tmp_path, capsys):
    from mapsdrone.cli import main
    from mapsdrone.core.surface import read_geotiff, write_geotiff
    dsm, dtm = _woodland()
    a, b, o = (str(tmp_path / n) for n in ("dsm.tif", "dtm.tif", "o.tif"))
    write_geotiff(dsm, a), write_geotiff(dtm, b)
    main(["canopy", a, b, "-o", o, "--trees", str(tmp_path / "t.csv")])
    assert len((tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()) == 7
    for m in ("slope", "aspect", "curvature", "tpi", "tri", "roughness", "flow", "wetness", "ponding"):
        main(["terrain", b, m, "-o", o])
        assert read_geotiff(o).shape == (100, 100)
    write_geotiff(_pit()[0], a)
    capsys.readouterr()
    main(["pit", a, "--sectors", "4"])
    assert capsys.readouterr().out.count('"Benches": 4') == 4
