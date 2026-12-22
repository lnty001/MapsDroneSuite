"""Simulated drone survey for testing the photogrammetry engine end to end.

Renders photo-realistic-enough nadir images of a textured mine surface (stockpile,
bench, haul road, GCP targets) from a lawn-mower flight plan with a real lens model
(radial distortion) and writes JPEGs with DJI-style EXIF GNSS tags, plus a GCP file.
The true surface is returned so products can be compared with ground truth.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, Pose

E0, N0 = 712_400.0, 7_802_300.0     # Arc 1950 / UTM 35S
Z0 = 1180.0


def terrain(x, y):
    """Local coordinates (m) -> elevation (m)."""
    z = Z0 + 0.03 * x - 0.02 * y + 0.4 * np.sin(x / 7.0) * np.cos(y / 9.0)
    r = np.hypot(x - 22, y - 24)
    z = z + np.clip(6.0 * (1 - r / 10.0), 0, None)                 # stockpile, ~31 degree faces
    bench = 1 / (1 + np.exp(-(x - 38) / 0.8))                     # bench / berm
    return z - 3.0 * bench


def make_texture(w_m, h_m, cell, gcps_local, seed=0):
    rng = np.random.default_rng(seed)
    W, H = int(w_m / cell), int(h_m / cell)
    tex = np.zeros((H, W), np.float32)
    for scale, amp in ((800, 0.35), (200, 0.25), (50, 0.2), (12, 0.12), (3, 0.08)):
        g = rng.random((max(H // scale, 2), max(W // scale, 2))).astype(np.float32)
        tex += amp * cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-9)
    rgb = np.stack([0.55 + 0.35 * tex, 0.45 + 0.3 * tex, 0.33 + 0.25 * tex], -1)
    # gravel speckle
    speck = rng.random((H, W)) < 0.02
    rgb[speck] *= 0.5
    # haul road
    yy, xx = np.mgrid[0:H, 0:W] * cell
    road = np.abs(yy - (0.25 * xx + 8)) < 2.5
    rgb[road] = rgb[road] * 0.5 + np.array([0.75, 0.72, 0.68]) * 0.5
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    # GCP targets: 0.9 m white square with black cross
    s = int(0.45 / cell)
    for gx, gy in gcps_local:
        c, r = int(gx / cell), int((h_m - gy) / cell)
        img[r - s:r + s, c - s:c + s] = 255
        t = max(int(0.08 / cell), 1)
        img[r - s:r + s, c - t:c + t] = 20
        img[r - t:r + t, c - s:c + s] = 20
    return img


def look_down(yaw_deg, pitch_deg=0.0, roll_deg=0.0):
    """World(E,N,U) -> camera rotation for a near-nadir camera with heading yaw."""
    base = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    y = np.radians(yaw_deg)
    Rz = np.array([[np.cos(y), np.sin(y), 0], [-np.sin(y), np.cos(y), 0], [0, 0, 1]])
    p, r = np.radians(pitch_deg), np.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    return Rx @ Ry @ base @ Rz.T


def render(cam: Camera, pose: Pose, tex, tex_cell, h_m):
    v, u = np.mgrid[0:cam.height, 0:cam.width].astype(np.float64)
    xn = cam.undistort_pixels(np.stack([u, v], -1))
    d_cam = np.concatenate([xn, np.ones(xn.shape[:2] + (1,))], -1)
    d = d_cam @ pose.R          # camera -> world direction (R^T d)
    C = pose.center
    z = np.full(u.shape, Z0 + 2)
    for _ in range(25):
        s = (z - C[2]) / d[..., 2]
        X, Y = C[0] + s * d[..., 0], C[1] + s * d[..., 1]
        z = 0.5 * z + 0.5 * terrain(X, Y)
    mx = (X / tex_cell - 0.5).astype(np.float32)
    my = ((h_m - Y) / tex_cell - 0.5).astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    shade = 0.92 + 0.08 * np.sin(u / 97.0)  # mild vignetting-like variation
    return np.clip(img * shade[..., None], 0, 255).astype(np.uint8)


def _dms(v):
    from PIL.TiffImagePlugin import IFDRational
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    s = (v - d - m / 60) * 3600
    return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(int(round(s * 10000)), 10000))


def write_jpeg(path, img, lat, lon, alt, focal_mm, model="FC6310", make="DJI", rtk=True, yaw=0.0):
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational
    im = Image.fromarray(img)
    ex = Image.Exif()
    ex[271], ex[272] = make, model
    exif_ifd = ex.get_ifd(0x8769)
    exif_ifd[37386] = IFDRational(int(focal_mm * 1000), 1000)
    gps = ex.get_ifd(0x8825)
    gps[1], gps[2] = ("S" if lat < 0 else "N"), _dms(lat)
    gps[3], gps[4] = ("W" if lon < 0 else "E"), _dms(lon)
    gps[5], gps[6] = 0, IFDRational(int(alt * 1000), 1000)
    xmp = (f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           f'<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" drone-dji:GimbalYawDegree="{yaw:.2f}" '
           f'drone-dji:GimbalPitchDegree="-90.0" drone-dji:RtkFlag="{50 if rtk else 16}"/></rdf:RDF></x:xmpmeta>')
    im.save(path, quality=93, exif=ex, xmp=xmp.encode())


def simulate_survey(out_dir, width_m=50, height_m=45, alt=45.0, gsd=0.03, img_w=1200, img_h=900, front=0.75, side=0.65,
                    k=(-0.06, 0.012, 0.0), gnss_noise=0.03, n_gcps=8, seed=1, crs="EPSG:20935",
                    rtk=True, gnss_lag=0.0):
    """gnss_lag: GNSS position offset along the flight direction in metres (shutter / GNSS timing lag)."""
    from ..core.crs import transform
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    f = alt / gsd
    cam = Camera(img_w, img_h, f, img_w / 2 - 0.5 + 3.2, img_h / 2 - 0.5 - 2.1, np.array(k, float), np.zeros(2), "sim")
    margin = 15.0
    tex_cell = gsd / 2
    mx, my = min(6.0, width_m / 4), min(6.0, height_m / 4)
    gcp_xy = np.column_stack([rng.uniform(mx, width_m - mx, n_gcps), rng.uniform(my, height_m - my, n_gcps)])
    tex = make_texture(width_m + 2 * margin, height_m + 2 * margin, tex_cell, gcp_xy + margin, seed)
    foot_w, foot_h = img_w * gsd, img_h * gsd
    dx, dy = foot_w * (1 - side), foot_h * (1 - front)
    xs = np.arange(0, width_m + 1e-6, dx)
    ys = np.arange(-foot_h * 0.25, height_m + foot_h * 0.25 + 1e-6, dy)
    shots = []
    for li, x in enumerate(xs):
        line = ys if li % 2 == 0 else ys[::-1]
        for y in line:
            yaw = 0.0 if li % 2 == 0 else 180.0
            C = np.array([x, y, terrain(np.array(width_m / 2), np.array(height_m / 2)) + alt]) + rng.normal(0, [0.3, 0.3, 0.2])
            R = look_down(yaw + rng.normal(0, 2), rng.normal(0, 1.0), rng.normal(0, 1.0))
            shots.append((C, R, yaw))
    files = []
    for i, (C, R, yaw) in enumerate(shots):
        pose = Pose.from_center(R, C)
        img = render_shifted(cam, pose, tex, tex_cell, height_m, margin)
        g = C + rng.normal(0, [gnss_noise, gnss_noise, gnss_noise * 2])
        g[:2] += gnss_lag * np.array([np.sin(np.radians(yaw)), np.cos(np.radians(yaw))])
        lon, lat = transform(E0 + g[0], N0 + g[1], src=crs, dst="EPSG:4326")
        p = out / "images" / f"DJI_{i + 1:04d}.JPG"
        write_jpeg(p, img, float(lat), float(lon), float(g[2]), f * 13.2 / img_w, yaw=yaw, rtk=rtk)
        files.append(p)
    gz = terrain(gcp_xy[:, 0], gcp_xy[:, 1])
    with open(out / "gcps.csv", "w") as fh:
        fh.write("Name,Easting,Northing,Elevation,Type\n")
        for i, ((x, y), z) in enumerate(zip(gcp_xy, gz)):
            fh.write(f"GCP{i + 1},{E0 + x:.3f},{N0 + y:.3f},{z:.3f},{'Check' if i % 3 == 2 else 'Control'}\n")
    return {"images": files, "camera": cam, "shots": shots, "gcps": out / "gcps.csv", "origin": (E0, N0)}


def render_shifted(cam, pose, tex, tex_cell, h_m, margin):
    """Render with texture covering [-margin, w+margin] x [-margin, h+margin]."""
    v, u = np.mgrid[0:cam.height, 0:cam.width].astype(np.float64)
    xn = cam.undistort_pixels(np.stack([u, v], -1))
    d = np.concatenate([xn, np.ones(xn.shape[:2] + (1,))], -1) @ pose.R
    C = pose.center
    z = np.full(u.shape, Z0 + 2)
    for _ in range(30):
        s = (z - C[2]) / d[..., 2]
        X, Y = C[0] + s * d[..., 0], C[1] + s * d[..., 1]
        z = 0.5 * z + 0.5 * terrain(X, Y)
    mx = ((X + margin) / tex_cell - 0.5).astype(np.float32)
    my = ((h_m + margin - Y) / tex_cell - 0.5).astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img

