import numpy as np
import pytest

from mapsdrone import demo
from mapsdrone.core import contours as C
from mapsdrone.core import crs, georef, lidar, surface as S, volume as V
from mapsdrone.core.gcp import detect_columns, load_gcps, parse_text


def test_arc1950_zones():
    for code, zone in (("EPSG:20935", "35S"), ("EPSG:20936", "36S")):
        d = crs.describe(code)
        assert zone in d["name"] and d["datum"] == "Arc 1950" and "Clarke 1880" in d["ellipsoid"]
    assert crs.suggest_utm(29.8, -19.5, "Arc1950") == "EPSG:20935"
    assert crs.suggest_utm(31.5, -18.0, "Arc1950") == "EPSG:20936"


def test_wgs84_to_arc1950_roundtrip():
    e, n = crs.transform(30.0, -18.0, src="EPSG:4326", dst="EPSG:20936")
    lon, lat = crs.transform(e, n, src="EPSG:20936", dst="EPSG:4326")
    assert abs(lon - 30.0) < 1e-8 and abs(lat + 18.0) < 1e-8


@pytest.mark.parametrize("text,swapped", [
    ("Point,Y,X,Z\nA,712400.1,7802300.2,1180.5\nB,712500.1,7802400.2,1181.5\nC,712450,7802350,1182\n", True),
    ("Name,Easting,Northing,Elevation\nA,712400.1,7802300.2,1180.5\nB,712500.1,7802400.2,1181.5\n", False),
    ("A 712400.1 7802300.2 1180.5\nB 712500.1 7802400.2 1181.5\n", False),
    ("ID;N;E;H\nA;7802300,2;712400,1;1180,5\nB;7802400,2;712500,1;1181,5\n", False),
])
def test_gcp_column_detection(tmp_path, text, swapped):
    p = tmp_path / "g.txt"
    p.write_text(text)
    g = load_gcps(p)
    assert g.points[0].easting == pytest.approx(712400.1)
    assert g.points[0].northing == pytest.approx(7802300.2)
    assert g.points[0].elevation == pytest.approx(1180.5)


def test_gcp_latlon(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("name,lat,lon,height\nA,-18.5,30.2,1200\nB,-18.6,30.3,1210\n")
    g = load_gcps(p, "EPSG:20936")
    assert 100_000 < g.points[0].easting < 900_000 and 7_000_000 < g.points[0].northing < 8_500_000


def _cone():
    rng = np.random.default_rng(1)
    r = np.sqrt(rng.uniform(0, 30 ** 2, 40000))
    t = rng.uniform(0, 2 * np.pi, 40000)
    z = 1000 + np.clip(10 * (1 - r / 20), 0, None)
    return np.column_stack([r * np.cos(t) + 500, r * np.sin(t) + 8_000_000, z])


def test_cone_volume_all_methods():
    xyz = _cone()
    a = np.linspace(0, 2 * np.pi, 73)[:-1]
    toe = np.column_stack([500 + 25 * np.cos(a), 8_000_000 + 25 * np.sin(a), np.full(72, 1000.0)])
    out = V.stockpile("cone", xyz, toe=toe, base_mode="average", cell=0.25)
    truth = np.pi * 400 * 10 / 3
    for r in out["results"]:
        assert abs(r.fill_m3 - truth) / truth < 0.005, r.method
    assert out["difference_pct"] < 0.5


def test_cut_fill_split_exact():
    # plane z = x over [0,10]x[0,10]; base at 5 -> fill = cut = 125
    g = np.mgrid[0:10.01:0.5, 0:10.01:0.5].reshape(2, -1).T
    xyz = np.column_stack([g, g[:, 0]])
    r = V.tin_volume(xyz, 5.0)
    assert r.fill_m3 == pytest.approx(125, rel=1e-9) and r.cut_m3 == pytest.approx(125, rel=1e-9)


def test_interpolators_accuracy():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (3000, 2))
    f = lambda x, y: 10 * np.exp(-((x - 50) ** 2 + (y - 50) ** 2) / 600) + 100
    xyz = np.column_stack([xy, f(*xy.T)])
    for m, tol in (("tin", 0.05), ("tin_cubic", 0.02), ("idw", 0.15), ("kriging", 0.02)):
        g = S.make_surface(xyz, 1.0, m)
        X, Y = g.mesh()
        assert np.sqrt(np.nanmean((g.z - f(X, Y)) ** 2)) < tol, m


def test_contours_never_cross():
    xyz = demo.make_points(60000)
    g = S.make_surface(xyz, 1.0, "tin")
    for opts in (dict(line_smoothing="chaikin", smoothing_iterations=6, surface_smoothing=0, despike=False),
                 dict(line_smoothing="gaussian", smoothing_iterations=6, surface_smoothing=0, despike=False),
                 dict(surface_smoothing=1.5)):
        cs = C.generate(g, interval=0.5, **opts)
        assert C.count_crossings(cs) == 0
        assert len(cs.lines) > 10


def test_despike_preserves_benches():
    xyz = demo.make_points(60000)
    g = S.make_surface(xyz, 1.0, "tin")
    z = g.z.copy()
    z[100, 100] += 30
    g2, n = S.remove_spikes(g.like(z))
    assert abs(g2.z[100, 100] - g.z[100, 100]) < 1.0
    assert n < 50


def test_helmert3d_recovers_transform():
    rng = np.random.default_rng(2)
    src = rng.uniform(0, 500, (10, 3))
    a = np.radians(0.01)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    dst = 1.00002 * src @ R.T + [100, 200, 5]
    dst[3] += [0.5, 0, 0]  # blunder
    res = georef.adjust(src, dst, "helmert3d")
    assert not res.used[3]
    assert res.stats["rmse_h"] < 1e-6


def test_smrf_ground_and_las_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    n = 30000
    x, y = rng.uniform(0, 80, n), rng.uniform(0, 80, n)
    z = 1000 + 0.05 * x
    bld = (x > 30) & (x < 45) & (y > 30) & (y < 45)
    z[bld] += 8
    g = lidar.smrf_ground(np.column_stack([x, y, z]))
    assert (g == ~bld).mean() > 0.99
    pc = lidar.classify_ground(lidar.PointCloud(np.column_stack([x, y, z]), crs="EPSG:20935"))
    lidar.write_las(pc, tmp_path / "a.laz")
    back = lidar.read(tmp_path / "a.laz")
    assert len(back) == n and back.crs == "EPSG:20935" and (back.classification == 2).sum() > 0


def test_geotiff_roundtrip(tmp_path):
    g = S.make_surface(demo.make_points(5000), 2.0, "tin", crs="EPSG:20935")
    S.write_geotiff(g, tmp_path / "d.tif")
    h = S.read_geotiff(tmp_path / "d.tif")
    assert np.allclose(np.nan_to_num(g.z), np.nan_to_num(h.z), atol=1e-3) and "20935" in h.crs


def test_demo_end_to_end(tmp_path):
    from mapsdrone.cli import run_demo
    out = run_demo(tmp_path)
    for f in ("survey_report.pdf", "surface_plan.png", "contours.dxf", "dtm.tif"):
        assert (out / f).stat().st_size > 1000


def test_project_single_file_roundtrip(tmp_path):
    from mapsdrone.core.project import Project
    from mapsdrone.core.surface import Grid
    from mapsdrone.core.lidar import PointCloud
    p = Project(name="Pit 3", mine="Demo Mine")
    p.add("DSM", "surface", Grid(np.arange(20.0).reshape(4, 5), 712400.0, 7802300.0, 1.0, "EPSG:20935", "DSM", {"method": "tin"}))
    p.add("Cloud", "cloud", PointCloud(np.random.default_rng(0).random((100, 3)) * 10 + [712400, 7802300, 1200],
                                       crs="EPSG:20935"))
    p.add("Ortho", "ortho", {"rgb": np.zeros((4, 4, 3), np.uint8), "extent": (0, 1, 0, 1), "path": ""})
    p.add("Lines", "vector", {"crest": [np.array([[0.0, 0.0], [1.0, 1.0]])]})
    p.volumes = [{"name": "ROM", "fill": 123.4}]
    path = p.save(tmp_path / "pit3.mdsproj")
    assert path.exists() and path.is_file()
    q = Project.load(path)
    assert [l.kind for l in q.layers] == ["surface", "cloud", "ortho", "vector"]
    assert np.allclose(q.layers[0].data.z, p.layers[0].data.z)
    assert q.layers[0].data.meta.get("method") == "tin"
    assert len(q.layers[1].data.xyz) == 100
    assert q.volumes[0]["fill"] == 123.4 and q.mine == "Demo Mine"


def test_gpu_detect_summary():
    from mapsdrone.core import gpu
    info = gpu.detect()
    assert isinstance(info.summary(), str) and info.backend in ("numpy", "cupy", "torch", "opencl")
    assert isinstance(gpu.opencl_enabled(), bool)
