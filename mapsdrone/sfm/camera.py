"""Camera models for drone cameras.

Pinhole + Brown-Conrady distortion (k1, k2, k3 radial; p1, p2 tangential). Initial
intrinsics come from EXIF (focal length, 35 mm equivalent) and a sensor database of
common survey drones; they are then self-calibrated in the bundle adjustment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# sensor width x height in mm, keyed by EXIF Model (spaces removed, upper case)
SENSORS = {
    # DJI
    "FC6310": (13.2, 8.8), "FC6310S": (13.2, 8.8), "FC6310R": (13.2, 8.8),  # Phantom 4 Pro / V2 / RTK
    "FC6510": (13.2, 8.8), "FC6520": (17.3, 13.0), "FC6540": (23.5, 15.6),  # X4S, X5S, X7
    "L1D-20C": (13.2, 8.8),  # Mavic 2 Pro
    "FC220": (6.17, 4.55), "FC330": (6.17, 4.55), "FC300X": (6.17, 4.55), "FC2103": (6.17, 4.55), "FC2204": (6.17, 4.55),
    "FC3170": (6.4, 4.8), "FC3411": (13.2, 8.8), "FC7303": (6.3, 4.7), "FC3582": (9.7, 7.3), "FC8482": (9.7, 7.3),
    "M3E": (17.3, 13.0), "M3M": (17.3, 13.0), "M3T": (6.4, 4.8), "M30T": (6.4, 4.8), "M4E": (17.3, 13.0), "M4T": (9.7, 7.3),
    "L1": (13.2, 8.8), "L2": (17.3, 13.0), "ZENMUSEP1": (35.9, 24.0), "P1": (35.9, 24.0), "H20": (7.6, 5.7), "H20T": (7.6, 5.7),
    # Autel, Yuneec, Parrot, Skydio
    "XT705": (13.2, 8.8), "XT701": (6.4, 4.8), "EVOIIPRO": (13.2, 8.8), "E90": (13.2, 8.8), "ANAFI": (6.17, 4.55),
    "ANAFIAI": (7.6, 5.7), "SKYDIO2": (6.17, 4.55), "X10": (9.7, 7.3),
    # Fixed wing / mapping payloads
    "ILCE-6000": (23.5, 15.6), "ILCE-5100": (23.5, 15.6), "ILCE-QX1": (23.5, 15.6), "ILCE-7RM2": (35.9, 24.0),
    "ILCE-7RM4": (35.7, 23.8), "DSC-RX1RM2": (35.9, 24.0), "RX1RII": (35.9, 24.0), "DSC-RX100M3": (13.2, 8.8),
    "SODA": (13.2, 8.8), "S.O.D.A.": (13.2, 8.8), "SODA3D": (13.2, 8.8), "AERIAX": (23.5, 15.6),
    "REDEDGE-MX": (4.8, 3.6), "ALTUM": (7.1, 5.3), "SEQUOIA": (4.8, 3.6),
}


@dataclass
class Camera:
    """Intrinsics in pixels. Shared by all images taken with the same camera/lens/size."""
    width: int
    height: int
    f: float
    cx: float
    cy: float
    k: np.ndarray = field(default_factory=lambda: np.zeros(3))   # k1, k2, k3
    p: np.ndarray = field(default_factory=lambda: np.zeros(2))   # p1, p2
    name: str = "camera"

    @property
    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def params(self):
        return np.r_[self.f, self.cx, self.cy, self.k, self.p]

    def set_params(self, v):
        self.f, self.cx, self.cy = v[:3]
        self.k = np.asarray(v[3:6], float)
        self.p = np.asarray(v[6:8], float)

    def distort_normalized(self, xn):
        x, y = xn[..., 0], xn[..., 1]
        r2 = x * x + y * y
        radial = 1 + self.k[0] * r2 + self.k[1] * r2 ** 2 + self.k[2] * r2 ** 3
        xd = x * radial + 2 * self.p[0] * x * y + self.p[1] * (r2 + 2 * x * x)
        yd = y * radial + self.p[0] * (r2 + 2 * y * y) + 2 * self.p[1] * x * y
        return np.stack([xd, yd], -1)

    def project_normalized(self, xn):
        d = self.distort_normalized(xn)
        return np.stack([self.f * d[..., 0] + self.cx, self.f * d[..., 1] + self.cy], -1)

    def undistort_pixels(self, uv, iters=8):
        """Pixel -> undistorted normalized coordinates (iterative inverse)."""
        uv = np.asarray(uv, float)
        xd = np.stack([(uv[..., 0] - self.cx) / self.f, (uv[..., 1] - self.cy) / self.f], -1)
        x = xd.copy()
        if not (np.any(self.k) or np.any(self.p)):
            return x
        for _ in range(iters):
            x = x + (xd - self.distort_normalized(x))
        return x

    def to_dict(self):
        return {"name": self.name, "width": self.width, "height": self.height, "f": float(self.f), "cx": float(self.cx),
                "cy": float(self.cy), "k": self.k.tolist(), "p": self.p.tolist()}


def sensor_size(model: str):
    key = (model or "").upper().replace(" ", "").replace("_", "")
    if key in SENSORS:
        return SENSORS[key]
    for k, v in SENSORS.items():
        if k in key:
            return v
    return None


def camera_from_exif(info, max_dim=None) -> Camera:
    """Initial camera from ImageInfo (photogrammetry.read_image_info)."""
    w, h = info.width, info.height
    f_px = None
    ss = sensor_size(info.model)
    if info.focal_mm and ss:
        f_px = info.focal_mm / ss[0] * w
    elif info.focal_35mm:
        f_px = info.focal_35mm / 36.0 * max(w, h)
    elif info.focal_mm:
        f_px = info.focal_mm / 13.2 * w  # assume 1-inch sensor
    if not f_px:
        f_px = 0.5 * max(w, h) / np.tan(np.radians(84 / 2))  # typical 84 deg drone FOV
    cam = Camera(w, h, f_px, w / 2, h / 2, name=f"{info.make} {info.model} {w}x{h}".strip())
    if max_dim and max(w, h) > max_dim:
        cam = scaled(cam, max_dim / max(w, h))
    return cam


def scaled(cam: Camera, s: float) -> Camera:
    return Camera(int(round(cam.width * s)), int(round(cam.height * s)), cam.f * s, (cam.cx + 0.5) * s - 0.5,
                  (cam.cy + 0.5) * s - 0.5, cam.k.copy(), cam.p.copy(), cam.name)


# ---------------------------------------------------------------- rotations
def rodrigues(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rodrigues_batch(r):
    """Vectorised Rodrigues: (N,3) -> (N,3,3)."""
    th = np.linalg.norm(r, axis=1)[:, None, None]
    small = th[:, 0, 0] < 1e-12
    k = r / np.where(th[:, 0] == 0, 1, th[:, 0])
    Kx = np.zeros((len(r), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2] = -k[:, 2], k[:, 1]
    Kx[:, 1, 0], Kx[:, 1, 2] = k[:, 2], -k[:, 0]
    Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 1], k[:, 0]
    R = np.eye(3)[None] + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    R[small] = np.eye(3)
    return R


def rot_to_vec(R):
    import cv2
    v, _ = cv2.Rodrigues(np.asarray(R, float))
    return v.ravel()


@dataclass
class Pose:
    """World -> camera: x_cam = R @ X + t. Camera centre C = -R^T t."""
    R: np.ndarray
    t: np.ndarray

    @property
    def center(self):
        return -self.R.T @ self.t

    @classmethod
    def from_center(cls, R, C):
        return cls(R, -R @ C)


def project(cam: Camera, pose: Pose, X):
    """World points (N,3) -> pixels (N,2) and depth (N,)."""
    Xc = X @ pose.R.T + pose.t
    z = Xc[:, 2]
    xn = Xc[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]
    return cam.project_normalized(xn), z
