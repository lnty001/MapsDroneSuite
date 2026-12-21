"""Dense multi-view matching: 2.5D plane-sweep stereo on the DSM grid.

For every DSM cell and every height hypothesis the cell is projected into all
overlapping images; photo-consistency is the normalised cross-correlation (NCC)
of a small object-space patch between a reference view (the most nadir camera
over the cell) and every other view. Occlusions are handled by averaging only the
best views. A coarse-to-fine sweep keeps the number of hypotheses small, then a
parabolic fit gives sub-step heights. Heavy work runs on the GPU (CuPy / PyTorch)
when available, otherwise on multi-threaded OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from ..core import gpu


@dataclass
class DenseView:
    gray: np.ndarray      # float32 image (working resolution)
    cam: object           # Camera scaled to working resolution
    pose: object          # Pose in local frame
    center: np.ndarray


class _Ops:
    """Sampling and box filtering on CPU (OpenCV) or GPU (CuPy)."""

    def __init__(self):
        info = gpu.detect()
        self.cupy = info.available and info.backend == "cupy"
        if self.cupy:
            import cupy as cp
            from cupyx.scipy import ndimage as cnd
            self.cp, self.cnd = cp, cnd

    def to_dev(self, a):
        return self.cp.asarray(a) if self.cupy else a

    def to_host(self, a):
        return a.get() if self.cupy else a

    def sample(self, img, u, v):
        """Bilinear sample; NaN outside the image."""
        if self.cupy:
            cp = self.cp
            out = self.cnd.map_coordinates(img, cp.stack([v, u]), order=1, mode="constant", cval=cp.nan)
            return out
        out = cv2.remap(img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        return out

    def box(self, a, k):
        if self.cupy:
            return self.cnd.uniform_filter(a, k, mode="nearest")
        return cv2.boxFilter(a, -1, (k, k), borderType=cv2.BORDER_REFLECT)

    @property
    def xp(self):
        return self.cp if self.cupy else np


def project_grid(view: DenseView, X, Y, Z, xp=np):
    R, t, cam = view.pose.R, view.pose.t, view.cam
    xc = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + t[0]
    yc = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + t[1]
    zc = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
    zc = xp.where(zc > 1e-6, zc, xp.nan)
    x, y = xc / zc, yc / zc
    r2 = x * x + y * y
    k1, k2, k3 = cam.k
    p1, p2 = cam.p
    rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return (cam.f * xd + cam.cx).astype(xp.float32), (cam.f * yd + cam.cy).astype(xp.float32)


def _sweep(ops, views, X, Y, zbase, offsets, patch, topk):
    """Evaluate hypotheses Z = zbase + offsets[k]. Returns cost volume (K, H, W) of NCC scores."""
    xp = ops.xp
    Xd, Yd, zb = ops.to_dev(X), ops.to_dev(Y), ops.to_dev(zbase)
    # reference view per cell: the camera whose centre is horizontally closest
    C = np.array([v.center for v in views])
    d2 = (X[None] - C[:, 0, None, None]) ** 2 + (Y[None] - C[:, 1, None, None]) ** 2
    ref = ops.to_dev(np.argmin(d2, axis=0))
    K = len(offsets)
    scores = xp.full((K,) + X.shape, -1.0, dtype=xp.float32)
    eps = 1e-7  # variance floor (images in 0..1)
    grays = [ops.to_dev(v.gray) for v in views]
    for k, off in enumerate(offsets):
        Z = zb + off
        samples = []
        for v, g in zip(views, grays):
            u, w = project_grid(v, Xd, Yd, Z, xp)
            samples.append(ops.sample(g, xp.nan_to_num(u, nan=-10), xp.nan_to_num(w, nan=-10)))
        S = xp.stack(samples)                     # V,H,W
        valid = xp.isfinite(S)
        S0 = xp.where(valid, S, 0)
        Iref = xp.take_along_axis(S0, ref[None], 0)[0]
        mr = ops.box(Iref, patch)
        vr = ops.box(Iref * Iref, patch) - mr * mr
        nccs = []
        for vi in range(len(views)):
            Iv = S0[vi]
            mv = ops.box(Iv, patch)
            vv = ops.box(Iv * Iv, patch) - mv * mv
            cov = ops.box(Iv * Iref, patch) - mv * mr
            ncc = cov / xp.sqrt(xp.maximum(vv * vr, eps * eps))
            ok = valid[vi] & (ref != vi) & (vv > eps) & (vr > eps)
            nccs.append(xp.where(ok, ncc, xp.nan))
        N = xp.stack(nccs)
        N = xp.where(xp.isfinite(N), N, -2.0)
        N = -xp.sort(-N, axis=0)[:topk]           # best views (occlusion robust)
        cnt = (N > -1.5).sum(0)
        sc = xp.where(cnt >= 1, xp.where(N > -1.5, N, 0).sum(0) / xp.maximum(cnt, 1), -1.0)
        scores[k] = sc.astype(xp.float32)
    return ops.to_host(scores)


def _winner(scores, offsets):
    K = len(offsets)
    k = np.argmax(scores, axis=0)
    best = np.take_along_axis(scores, k[None], 0)[0]
    km, kp = np.clip(k - 1, 0, K - 1), np.clip(k + 1, 0, K - 1)
    sm = np.take_along_axis(scores, km[None], 0)[0]
    sp = np.take_along_axis(scores, kp[None], 0)[0]
    den = sm - 2 * best + sp
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where((k > 0) & (k < K - 1) & (den < -1e-6), 0.5 * (sm - sp) / den, 0.0)
    step = offsets[1] - offsets[0] if K > 1 else 0
    return offsets[k] + np.clip(frac, -0.5, 0.5) * step, best


def dense_dsm(views, x0, y0, cell, nr, nc, zinit, zrange, gsd, patch=5, topk=3, min_score=0.45,
              tile=384, log=print, progress=None):
    """Compute a DSM by coarse-to-fine plane sweep.

    zinit: (nr,nc) initial surface (from sparse points), zrange: +/- search half-range in metres.
    Returns (Z, score) arrays.
    """
    ops = _Ops()
    Z = np.full((nr, nc), np.nan, np.float32)
    SC = np.full((nr, nc), np.nan, np.float32)
    centers = np.array([v.center for v in views])
    tiles = [(r, c) for r in range(0, nr, tile) for c in range(0, nc, tile)]
    for ti, (r0, c0) in enumerate(tiles):
        r1, c1 = min(r0 + tile, nr), min(c0 + tile, nc)
        xs = x0 + (np.arange(c0, c1) + 0.5) * cell
        ys = y0 - (np.arange(r0, r1) + 0.5) * cell
        X, Y = np.meshgrid(xs, ys)
        zb = zinit[r0:r1, c0:c1].astype(np.float64)
        if not np.isfinite(zb).any():
            continue
        zb = np.where(np.isfinite(zb), zb, np.nanmedian(zb))
        # views overlapping this tile
        zm = float(np.nanmedian(zb))
        sel = []
        for vi, v in enumerate(views):
            u, w = project_grid(v, X[::8, ::8], Y[::8, ::8], np.full(X[::8, ::8].shape, zm))
            inside = (u >= 0) & (u < v.gray.shape[1]) & (w >= 0) & (w < v.gray.shape[0])
            if inside.mean() > 0.02:
                sel.append(vi)
        if len(sel) < 2:
            continue
        # limit to the 10 most nadir views over the tile centre
        cx, cy = xs.mean(), ys.mean()
        sel = sorted(sel, key=lambda i: (centers[i, 0] - cx) ** 2 + (centers[i, 1] - cy) ** 2)[:10]
        vs = [views[i] for i in sel]
        # coarse pass at 1/4 resolution
        f = 4
        Xc, Yc = X[::f, ::f], Y[::f, ::f]
        zbc = zb[::f, ::f]
        step_c = max(gsd * f, zrange / 48)
        offs_c = np.arange(-zrange, zrange + 1e-9, step_c)
        sc = _sweep(ops, vs, Xc, Yc, zbc, offs_c, 3, topk)
        dz, _ = _winner(sc, offs_c)
        zc = ndimage.median_filter(zbc + dz, 3)
        zc_up = cv2.resize(zc.astype(np.float32), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_LINEAR)
        # fine pass around the coarse surface
        step_f = max(gsd * 0.5, 0.01)
        half = max(2.5 * step_c, 6 * step_f)
        offs_f = np.arange(-half, half + 1e-9, step_f)
        sf = _sweep(ops, vs, X, Y, zc_up, offs_f, patch, topk)
        dzf, best = _winner(sf, offs_f)
        z = zc_up + dzf
        z[best < min_score] = np.nan
        Z[r0:r1, c0:c1] = z
        SC[r0:r1, c0:c1] = best
        if progress:
            progress(ti + 1, len(tiles))
    # clean: median filter of valid cells, remove isolated outliers
    filled = np.where(np.isfinite(Z), Z, np.nanmedian(Z))
    med = ndimage.median_filter(filled, 5)
    bad = np.isfinite(Z) & (np.abs(Z - med) > max(5 * gsd, 0.15))
    Z[bad] = np.nan
    return Z, SC


def render_depth(view: DenseView, X, Y, Z, scale=0.25):
    """Z-buffer of the surface as seen from a camera (for orthophoto visibility)."""
    h, w = view.gray.shape
    hs, ws = max(int(h * scale), 1), max(int(w * scale), 1)
    m = np.isfinite(Z)
    u, v = project_grid(view, X[m], Y[m], Z[m])
    Xc = (view.pose.R @ np.vstack([X[m], Y[m], Z[m]])).T + view.pose.t
    d = Xc[:, 2]
    ui, vi = (u * scale).astype(int), (v * scale).astype(int)
    ok = (ui >= 0) & (ui < ws) & (vi >= 0) & (vi < hs) & (d > 0)
    buf = np.full(hs * ws, np.inf, np.float32)
    np.minimum.at(buf, vi[ok] * ws + ui[ok], d[ok])
    buf = buf.reshape(hs, ws)
    buf = ndimage.grey_erosion(buf, 3)  # close pin-holes between projected cells
    return buf, scale
