"""True orthophoto generation from the DSM and oriented images.

Each orthophoto pixel takes its colour from the images that actually see the
ground there (z-buffer visibility test against the DSM, so buildings and
stockpile faces do not lean or double), weighted toward the most nadir view and
away from image edges. Exposure differences between images are balanced first.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dense import DenseView, project_grid, render_depth


def exposure_gains(images):
    lum = [float(np.median(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))) for im in images]
    ref = float(np.median(lum))
    return [float(np.clip(ref / max(l, 1), 0.7, 1.4)) for l in lum]


def true_ortho(color_images, views: list[DenseView], dsm, x0, y0, dsm_cell, ortho_cell, tile=1024, log=print, progress=None,
               gains=None):
    """color_images: RGB uint8 at the same resolution as views[i].gray.
    Returns (rgba uint8 array, (x0, y0, ortho_cell))."""
    nr = int(round(dsm.shape[0] * dsm_cell / ortho_cell))
    nc = int(round(dsm.shape[1] * dsm_cell / ortho_cell))
    out = np.zeros((nr, nc, 4), np.uint8)
    gains = gains if gains is not None else exposure_gains([color_images[i] for i in range(len(color_images))])
    # z-buffers from the DSM at its own resolution
    Xd, Yd = np.meshgrid(x0 + (np.arange(dsm.shape[1]) + 0.5) * dsm_cell, y0 - (np.arange(dsm.shape[0]) + 0.5) * dsm_cell)
    zbufs = [render_depth(v, Xd, Yd, dsm) for v in views]
    dsm_f = np.where(np.isfinite(dsm), dsm, np.nanmedian(dsm)).astype(np.float32)
    centers = np.array([v.center for v in views])
    tiles = [(r, c) for r in range(0, nr, tile) for c in range(0, nc, tile)]
    for ti, (r0, c0) in enumerate(tiles):
        r1, c1 = min(r0 + tile, nr), min(c0 + tile, nc)
        xs = x0 + (np.arange(c0, c1) + 0.5) * ortho_cell
        ys = y0 - (np.arange(r0, r1) + 0.5) * ortho_cell
        X, Y = np.meshgrid(xs, ys)
        # DSM heights at ortho resolution
        cu = ((X - x0) / dsm_cell - 0.5).astype(np.float32)
        cv_ = ((y0 - Y) / dsm_cell - 0.5).astype(np.float32)
        Z = cv2.remap(dsm_f, cu, cv_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid_dsm = cv2.remap(np.isfinite(dsm).astype(np.float32), cu, cv_, cv2.INTER_NEAREST) > 0.5
        acc = np.zeros(X.shape + (3,), np.float32)
        wsum = np.zeros(X.shape, np.float32)
        # every view whose ground footprint can reach this tile (nearest first)
        cx, cy = xs.mean(), ys.mean()
        half = 0.5 * np.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        reach = np.array([v.center[2] - np.nanmedian(dsm_f) for v in views]) * 1.2
        dist = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy)
        cand = [i for i in np.argsort(dist) if dist[i] < half + reach[i]]
        fb_acc = np.zeros(X.shape + (3,), np.float32)   # fallback: best view ignoring occlusion
        fb_w = np.zeros(X.shape, np.float32)
        for vi in cand:
            v = views[vi]
            u, w = project_grid(v, X, Y, Z)
            h, wd = v.gray.shape
            inside = np.isfinite(u) & (u >= 0) & (u < wd - 1) & (w >= 0) & (w < h - 1)
            if inside.mean() < 0.001:
                continue
            # visibility
            buf, s = zbufs[vi]
            Xc = v.pose.R[2, 0] * X + v.pose.R[2, 1] * Y + v.pose.R[2, 2] * Z + v.pose.t[2]
            bu = np.clip((np.nan_to_num(u) * s).astype(int), 0, buf.shape[1] - 1)
            bv = np.clip((np.nan_to_num(w) * s).astype(int), 0, buf.shape[0] - 1)
            # occluded only if something is clearly in front (DSM noise and z-buffer footprint tolerated)
            visible = inside & (Xc <= buf[bv, bu] * 1.005 + 0.3)
            # weights: nadir angle and distance to image border (feathering)
            dx, dy = X - v.center[0], Y - v.center[1]
            dz = v.center[2] - Z
            cosang = dz / np.sqrt(dx * dx + dy * dy + dz * dz + 1e-9)
            edge = np.minimum.reduce([u, w, wd - 1 - u, h - 1 - w]) / (0.5 * min(h, wd))
            base = (np.clip(cosang, 0, 1) ** 8 * np.clip(np.nan_to_num(edge), 0, 1) ** 2).astype(np.float32)
            base = np.where(inside, base, 0).astype(np.float32)
            if not (base > 0).any():
                continue
            wgt = np.where(visible, base, 0).astype(np.float32)
            col = cv2.remap(color_images[vi], np.nan_to_num(u, nan=-1), np.nan_to_num(w, nan=-1), cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT).astype(np.float32) * gains[vi]
            better = base > fb_w
            fb_w = np.where(better, base, fb_w)
            fb_acc = np.where(better[..., None], col, fb_acc)
            wgt = wgt ** 2  # favour the single best view; soft seams
            acc += col * wgt[..., None]
            wsum += wgt
        # pixels no view sees un-occluded (DSM noise at block edges) take the best view's colour
        hole = (wsum <= 1e-12) & (fb_w > 0)
        acc[hole] = fb_acc[hole]
        wsum[hole] = 1.0
        ok = (wsum > 1e-12) & valid_dsm
        rgb = np.clip(acc / np.maximum(wsum, 1e-12)[..., None], 0, 255).astype(np.uint8)
        out[r0:r1, c0:c1, :3] = np.where(ok[..., None], rgb, 0)
        out[r0:r1, c0:c1, 3] = ok * 255
        if progress:
            progress(ti + 1, len(tiles))
    return out
