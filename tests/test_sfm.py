"""Tests for MapsDrone's built-in photogrammetry engine (mapsdrone.sfm) on a simulated drone survey."""
import json

import numpy as np
import pytest

from mapsdrone.sfm.camera import Camera, rodrigues, rot_to_vec


def test_lens_distortion_roundtrip():
    cam = Camera(1200, 900, 1500.0, 603.0, 447.0, np.array([-0.06, 0.012, 0.0]), np.array([1e-4, -2e-4]), "t")
    rng = np.random.default_rng(0)
    xn = rng.uniform(-0.35, 0.35, (500, 2))
    uv = cam.project_normalized(xn)
    back = cam.undistort_pixels(uv)
    assert np.abs(back - xn).max() < 1e-7


def test_rotation_vector_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        w = rng.normal(0, 1, 3)
        w *= min(1.0, 3.0 / np.linalg.norm(w))
        R = rodrigues(w)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.allclose(rodrigues(rot_to_vec(R)), R, atol=1e-9)


@pytest.mark.slow
def test_pipeline_on_simulated_survey(tmp_path):
    """Raw images with EXIF/RTK -> SfM -> GCP adjustment -> DSM/ortho/point cloud, checked against truth."""
    from mapsdrone.core.gcp import load_gcps
    from mapsdrone.core.surface import read_geotiff
    from mapsdrone.sfm import PhotogrammetryOptions, run_pipeline
    from mapsdrone.sfm import simulate as sim
    s = sim.simulate_survey(tmp_path / "sim", 30, 25)
    r = run_pipeline(tmp_path / "sim" / "images", tmp_path / "out", PhotogrammetryOptions(quality="low"),
                     gcps=load_gcps(s["gcps"]), log=lambda m: None)
    st = r["stats"]
    assert st["registered"] == len(s["images"])
    assert st["reprojection_rms_px"] < 1.0
    chk = st["gcp"]["check"]
    assert chk["rmse_h"] < 0.05 and chk["rmse_v"] < 0.08
    for k in ("dsm", "dtm", "orthophoto", "point_cloud", "report"):
        assert r[k]
    g = read_geotiff(r["dsm"])
    X, Y = g.mesh()
    x, y = X - sim.E0, Y - sim.N0
    d = g.z - sim.terrain(x, y)
    core = (x > 3) & (x < 27) & (y > 3) & (y < 22)   # surveyed area (the simulator has no texture beyond the margin)
    assert abs(np.nanmedian(d[core])) < 0.15         # low quality = 24 cm GSD: well under 1 GSD
    assert np.isfinite(g.z[core]).mean() > 0.9
    json.loads(open(r["report"]).read())
