"""Georeferencing and accuracy optimisation.

* 2D conformal (Helmert 4-param), affine (6-param), 2nd/3rd-order polynomial
* 3D similarity (7-parameter Helmert / Bursa-Wolf) for point clouds and DEMs
* Least-squares adjustment with iterative blunder rejection (residual > k·sigma)
* Accuracy statistics to ASPRS Positional Accuracy Standards (Edition 2, 2023)
  and NSSDA (95% confidence) for reporting
* Automatic georeferencing of an image against a reference orthophoto using
  feature matching (ORB/SIFT + RANSAC), refined with GCPs
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- 2D models
def _design(src: np.ndarray, model: str) -> np.ndarray:
    x, y = src[:, 0], src[:, 1]
    one = np.ones_like(x)
    if model == "affine":
        return np.column_stack([one, x, y])
    if model == "poly2":
        return np.column_stack([one, x, y, x * y, x * x, y * y])
    if model == "poly3":
        return np.column_stack([one, x, y, x * y, x * x, y * y, x * x * y, x * y * y, x ** 3, y ** 3])
    raise ValueError(model)


MIN_POINTS = {"helmert": 2, "affine": 3, "poly2": 6, "poly3": 10, "helmert3d": 3}


@dataclass
class Transform2D:
    model: str
    params: np.ndarray
    center: np.ndarray
    scale: float

    def apply(self, pts):
        pts = (np.atleast_2d(np.asarray(pts, float))[:, :2] - self.center) / self.scale
        if self.model == "helmert":
            a, b, tx, ty = self.params
            x, y = pts[:, 0], pts[:, 1]
            out = np.column_stack([a * x - b * y + tx, b * x + a * y + ty])
        else:
            A = _design(pts, self.model)
            out = np.column_stack([A @ self.params[0], A @ self.params[1]])
        return out * self.scale + self.center

    def describe(self) -> dict:
        if self.model == "helmert":
            a, b = self.params[:2]
            return {"scale": float(np.hypot(a, b)), "rotation_deg": float(np.degrees(np.arctan2(b, a))),
                    "tx": float(self.params[2] * self.scale), "ty": float(self.params[3] * self.scale)}
        return {"model": self.model}


def fit_2d(src, dst, model="helmert", weights=None) -> Transform2D:
    src = np.asarray(src, float)[:, :2]
    dst = np.asarray(dst, float)[:, :2]
    if len(src) < MIN_POINTS[model]:
        raise ValueError(f"{model} needs at least {MIN_POINTS[model]} points")
    center = dst.mean(0)
    scale = max(np.ptp(dst, 0).max(), 1.0)
    s, d = (src - center) / scale, (dst - center) / scale
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    if model == "helmert":
        A = np.zeros((2 * len(s), 4))
        A[0::2] = np.column_stack([s[:, 0], -s[:, 1], np.ones(len(s)), np.zeros(len(s))])
        A[1::2] = np.column_stack([s[:, 1], s[:, 0], np.zeros(len(s)), np.ones(len(s))])
        L = d.reshape(-1)
        W = np.repeat(sw, 2)
        p, *_ = np.linalg.lstsq(A * W[:, None], L * W, rcond=None)
        return Transform2D(model, p, center, scale)
    A = _design(s, model) * sw[:, None]
    px, *_ = np.linalg.lstsq(A, d[:, 0] * sw, rcond=None)
    py, *_ = np.linalg.lstsq(A, d[:, 1] * sw, rcond=None)
    return Transform2D(model, np.array([px, py]), center, scale)


# ---------------------------------------------------------------- 3D Helmert
@dataclass
class Helmert3D:
    scale: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        return self.scale * pts[:, :3] @ self.R.T + self.t

    def describe(self) -> dict:
        R = self.R
        rx = np.degrees(np.arctan2(R[2, 1], R[2, 2])) * 3600
        ry = np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))) * 3600
        rz = np.degrees(np.arctan2(R[1, 0], R[0, 0])) * 3600
        return {"tx": float(self.t[0]), "ty": float(self.t[1]), "tz": float(self.t[2]),
                "rx_arcsec": float(rx), "ry_arcsec": float(ry), "rz_arcsec": float(rz),
                "scale_ppm": float((self.scale - 1) * 1e6)}


def fit_helmert3d(src, dst, allow_scale=True) -> Helmert3D:
    """Closed-form 7-parameter similarity (Umeyama / Horn quaternion-equivalent SVD solution)."""
    src = np.asarray(src, float)[:, :3]
    dst = np.asarray(dst, float)[:, :3]
    if len(src) < 3:
        raise ValueError("3D Helmert needs at least 3 points")
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / var) if allow_scale else 1.0
    t = md - s * R @ ms
    return Helmert3D(s, R, t)


# ---------------------------------------------------------------- adjustment with blunder detection
@dataclass
class AdjustmentResult:
    model: str
    transform: object
    residuals: np.ndarray  # n x 2 or n x 3 (dE, dN[, dZ])
    used: np.ndarray       # bool mask of points kept
    names: list
    stats: dict = field(default_factory=dict)
    check_residuals: np.ndarray | None = None
    check_names: list = field(default_factory=list)


def accuracy_stats(res: np.ndarray) -> dict:
    """ASPRS 2023 (Ed.2) and NSSDA statistics from residuals [dE, dN, (dZ)]."""
    res = np.atleast_2d(res)
    n = len(res)
    out = {"n": n}
    if n == 0:
        return out
    rmse_e = float(np.sqrt(np.mean(res[:, 0] ** 2)))
    rmse_n = float(np.sqrt(np.mean(res[:, 1] ** 2)))
    rmse_h = float(np.hypot(rmse_e, rmse_n))  # RMSE_H (radial), ASPRS 2023
    out.update(rmse_e=rmse_e, rmse_n=rmse_n, rmse_h=rmse_h,
               mean_e=float(res[:, 0].mean()), mean_n=float(res[:, 1].mean()),
               max_h=float(np.hypot(res[:, 0], res[:, 1]).max()))
    # NSSDA horizontal accuracy at 95% (FGDC-STD-007.3-1998)
    # NSSDA horizontal accuracy at 95% confidence (FGDC-STD-007.3-1998)
    if min(rmse_e, rmse_n) > 0 and 0.6 < rmse_e / rmse_n < 1.67:
        out["nssda_h95"] = 1.7308 * rmse_h
    else:
        out["nssda_h95"] = 2.4477 * 0.5 * (rmse_e + rmse_n)
    if res.shape[1] > 2:
        dz = res[:, 2]
        rmse_v = float(np.sqrt(np.mean(dz ** 2)))
        out.update(rmse_v=rmse_v, mean_v=float(dz.mean()), std_v=float(dz.std(ddof=1)) if n > 1 else 0.0,
                   max_v=float(np.abs(dz).max()), nssda_v95=1.96 * rmse_v,
                   rmse_3d=float(np.sqrt(rmse_h ** 2 + rmse_v ** 2)))
    out["asprs_h_class_cm"] = asprs_class(rmse_h)
    if "rmse_v" in out:
        out["asprs_v_class_cm"] = asprs_class(out["rmse_v"])
    return out


def asprs_class(rmse_m: float) -> float:
    """ASPRS 2023 accuracy classes are named by RMSE in cm (e.g. '5-cm class'). Returns the
    smallest standard class (1, 2, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 50, 100 cm) that is met."""
    for c in (1, 2, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 50, 100, 200):
        if rmse_m * 100 <= c + 1e-9:
            return float(c)
    return float(np.ceil(rmse_m * 100))


def adjust(src, dst, model="helmert", names=None, reject_k=3.0, max_iter=5,
           check_src=None, check_dst=None, check_names=None) -> AdjustmentResult:
    """Least-squares fit with iterative rejection of blunders (> reject_k * RMS, robust)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    names = names or [f"P{i + 1}" for i in range(n)]
    used = np.ones(n, bool)
    is3d = model == "helmert3d"
    for _ in range(max_iter):
        T = fit_helmert3d(src[used], dst[used]) if is3d else fit_2d(src[used], dst[used], model)
        pred = T.apply(src)
        res = dst[:, :3 if is3d else 2] - pred
        r = np.linalg.norm(res, axis=1)
        sigma = 1.4826 * np.median(np.abs(r[used] - np.median(r[used]))) + np.sqrt(np.mean(r[used] ** 2)) * 0.5
        bad = used & (r > reject_k * max(sigma, 1e-4))
        if not bad.any() or used.sum() - 1 < MIN_POINTS[model] + 1:
            break
        worst = np.argmax(np.where(bad, r, -1))
        used[worst] = False
    if not is3d and dst.shape[1] > 2 and src.shape[1] > 2:
        # vertical: fit a tilted plane correction on Z
        dz = dst[:, 2] - src[:, 2]
        A = np.column_stack([np.ones(n), dst[:, 0] - dst[:, 0].mean(), dst[:, 1] - dst[:, 1].mean()])
        cz, *_ = np.linalg.lstsq(A[used], dz[used], rcond=None) if used.sum() >= 3 else (np.array([dz[used].mean(), 0, 0]),)
        res = np.column_stack([res, dz - A @ cz])
    result = AdjustmentResult(model, T, res, used, list(names))
    result.stats = accuracy_stats(res[used])
    result.stats["dof"] = int(used.sum() * (3 if is3d else 2) - (7 if is3d else len(np.ravel(getattr(T, "params", [0]*4)))))
    if check_src is not None and len(check_src):
        cp = T.apply(np.asarray(check_src, float))
        cdst = np.asarray(check_dst, float)
        cres = cdst[:, :cp.shape[1]] - cp
        if not is3d and cdst.shape[1] > 2:
            cres = np.column_stack([cres, cdst[:, 2] - np.asarray(check_src, float)[:, 2]])
        result.check_residuals = cres
        result.check_names = list(check_names or [])
        result.stats["checkpoints"] = accuracy_stats(cres)
    return result


# ---------------------------------------------------------------- raster georeferencing
def georeference_raster(src_path, dst_path, pixel_gcps, crs, model="poly1", resolution=None):
    """Warp an image to map coordinates from pixel<->ground GCPs.

    pixel_gcps: iterable of (col, row, easting, northing[, elevation]).
    model: 'poly1' (affine), 'poly2', 'poly3' or 'tps' (thin plate spline, exact at GCPs).
    """
    import rasterio
    from rasterio.control import GroundControlPoint
    from rasterio.warp import calculate_default_transform, reproject, Resampling

    gcps = [GroundControlPoint(row=g[1], col=g[0], x=g[2], y=g[3], z=g[4] if len(g) > 4 else 0) for g in pixel_gcps]
    with rasterio.open(src_path) as src:
        kwargs = {}
        if model == "tps":
            kwargs["tps"] = True
        else:
            kwargs["order"] = {"poly1": 1, "poly2": 2, "poly3": 3}[model]
        transform, width, height = calculate_default_transform(
            crs, crs, src.width, src.height, gcps=gcps, resolution=resolution, **kwargs)
        profile = src.profile.copy()
        profile.update(driver="GTiff", crs=crs, transform=transform, width=width, height=height,
                       compress="deflate", tiled=True, nodata=0)
        with rasterio.open(dst_path, "w", **profile) as dst:
            for b in range(1, src.count + 1):
                reproject(rasterio.band(src, b), rasterio.band(dst, b), gcps=gcps, src_crs=crs,
                          dst_transform=transform, dst_crs=crs, resampling=Resampling.cubic, **kwargs)
    return dst_path


def auto_tie_points(img, ref, max_features=8000, ratio=0.75, ransac_px=3.0):
    """Automatically find matching points between an image and a georeferenced reference
    (orthophoto / basemap) using SIFT (fallback ORB) + Lowe ratio test + RANSAC homography.
    Returns (pts_img Nx2, pts_ref Nx2, inlier_ratio)."""
    import cv2

    def gray(a):
        a = np.asarray(a)
        if a.ndim == 3:
            a = cv2.cvtColor(a[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    g1, g2 = gray(img), gray(ref)
    try:
        det = cv2.SIFT_create(nfeatures=max_features)
        norm = cv2.NORM_L2
    except AttributeError:  # pragma: no cover
        det = cv2.ORB_create(nfeatures=max_features)
        norm = cv2.NORM_HAMMING
    k1, d1 = det.detectAndCompute(g1, None)
    k2, d2 = det.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0.0
    matcher = cv2.BFMatcher(norm)
    good = [m for m, n in (p for p in matcher.knnMatch(d1, d2, k=2) if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 4:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0.0
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC, ransac_px)
    if mask is None:
        return np.zeros((0, 2)), np.zeros((0, 2)), 0.0
    m = mask.ravel().astype(bool)
    return p1[m].astype(float), p2[m].astype(float), float(m.mean())


def auto_georeference(img, ref, ref_transform, model="poly2"):
    """Fully automatic georeferencing: match ``img`` to a georeferenced ``ref`` raster and fit
    a pixel->map transform. ``ref_transform`` is the reference's affine (rasterio Affine).
    Returns (Transform2D, AdjustmentResult)."""
    p_img, p_ref, _ = auto_tie_points(img, ref)
    if len(p_img) < MIN_POINTS.get(model, 3) + 2:
        raise RuntimeError("Not enough automatic tie points found; add manual GCPs.")
    xs, ys = ref_transform * (p_ref[:, 0], p_ref[:, 1])
    ground = np.column_stack([xs, ys])
    res = adjust(p_img, ground, model=model, reject_k=2.5)
    return res.transform, res
