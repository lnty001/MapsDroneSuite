"""Dense multi-view matching: 2.5D plane-sweep stereo on the DSM grid.

For every DSM cell and every height hypothesis the cell is projected into all
overlapping images; photo-consistency is the normalised cross-correlation (NCC)
of a small object-space patch between a reference view (the most nadir camera
over the cell) and every other view. Occlusions are handled by averaging only the
best views. A coarse-to-fine sweep keeps the number of hypotheses small, then a
parabolic fit gives sub-step heights. All image work runs through OpenCV on the GPU
(OpenCL: NVIDIA, AMD, Intel) when one is found, otherwise multi-threaded on the CPU,
with tiles processed in parallel.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from ..core import gpu


@dataclass
class DenseView:
    gray: np.ndarray      # uint8 grey image (working resolution); 4x less memory than float
    cam: object           # Camera scaled to working resolution
    pose: object          # Pose in local frame
    center: np.ndarray


class _Ops:
    """Image operations through OpenCV: on the GPU via OpenCL (UMat) when a GPU driver offers it,
    otherwise multi-threaded on the CPU. The same code path serves both."""

    def __init__(self, use_gpu=None):
        self.ocl = gpu.opencl_enabled() if use_gpu is None else use_gpu
        if self.ocl:
            cv2.ocl.setUseOpenCL(True)

    def up(self, a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return cv2.UMat(a) if self.ocl else a

    def down(self, a):
        return a.get() if isinstance(a, cv2.UMat) else a


def _proj_setup(ops, view, X, Y):
    """Per-view constants: camera coordinates are linear in Z (A + B*Z)."""
    R, t = view.pose.R, view.pose.t
    A = [ops.up(R[i, 0] * X + R[i, 1] * Y + t[i]) for i in range(3)]
    return A, R[:, 2].astype(float)


def _project_dev(view, A, B, Z):
    """Project Z hypotheses with lens distortion using OpenCV array ops (GPU or CPU)."""
    cam = view.cam
    xc = cv2.scaleAdd(Z, float(B[0]), A[0])
    yc = cv2.scaleAdd(Z, float(B[1]), A[1])
    zc = cv2.scaleAdd(Z, float(B[2]), A[2])
    x = cv2.divide(xc, zc)
    y = cv2.divide(yc, zc)
    xx, yy, xy = cv2.multiply(x, x), cv2.multiply(y, y), cv2.multiply(x, y)
    r2 = cv2.add(xx, yy)
    k1, k2, k3 = (float(k) for k in cam.k)
    p1, p2 = (float(p) for p in cam.p)
    rad = cv2.addWeighted(r2, k3, r2, 0, k2)              # k2 + k3 r2
    rad = cv2.addWeighted(cv2.multiply(rad, r2), 1, r2, 0, k1)
    rad = cv2.addWeighted(cv2.multiply(rad, r2), 1, r2, 0, 1.0)   # 1 + k1 r2 + k2 r4 + k3 r6
    xd = cv2.add(cv2.multiply(x, rad), cv2.addWeighted(xy, 2 * p1, cv2.add(r2, cv2.multiply(xx, 2.0)), p2, 0))
    yd = cv2.add(cv2.multiply(y, rad), cv2.addWeighted(xy, 2 * p2, cv2.add(r2, cv2.multiply(yy, 2.0)), p1, 0))
    f = float(cam.f)
    return cv2.addWeighted(xd, f, xd, 0, float(cam.cx)), cv2.addWeighted(yd, f, yd, 0, float(cam.cy))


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


def _sweep(ops, views, grays, X, Y, zbase, offsets, patch, topk):
    """Evaluate hypotheses Z = zbase + offsets[k]. Returns cost volume (K, H, W) of NCC scores (host)."""
    V = len(views)
    C = np.array([v.center for v in views])
    d2 = (X[None] - C[:, 0, None, None]) ** 2 + (Y[None] - C[:, 1, None, None]) ** 2
    ref = np.argmin(d2, axis=0)
    refm = [ops.up((ref == vi).astype(np.float32)) for vi in range(V)]
    notref = [ops.up((ref != vi).astype(np.float32)) for vi in range(V)]
    setup = [_proj_setup(ops, v, X, Y) for v in views]
    zb = ops.up(zbase)
    K = len(offsets)
    scores = np.empty((K,) + X.shape, np.float32)
    eps = 1e-7
    ksz = (patch, patch)
    box = lambda a: cv2.boxFilter(a, -1, ksz, borderType=cv2.BORDER_REFLECT)
    for k, off in enumerate(offsets):
        Z = cv2.add(zb, float(off))
        S, M = [], []
        for v, g, (A, B) in zip(views, grays, setup):
            u, w = _project_dev(v, A, B, Z)
            h, wd = v.gray.shape
            smp = cv2.remap(g, u, w, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            S.append(cv2.multiply(smp, 1.0 / 255.0, dtype=cv2.CV_32F) if v.gray.dtype == np.uint8 else smp)
            inside = cv2.bitwise_and(cv2.inRange(u, 0, wd - 1.001), cv2.inRange(w, 0, h - 1.001))
            M.append(cv2.multiply(inside, 1.0 / 255, dtype=cv2.CV_32F))
        Iref = None
        Vref = None
        for vi in range(V):
            a = cv2.multiply(S[vi], refm[vi])
            m = cv2.multiply(M[vi], refm[vi])
            Iref = a if Iref is None else cv2.add(Iref, a)
            Vref = m if Vref is None else cv2.add(Vref, m)
        mr = box(Iref)
        vr = cv2.subtract(box(cv2.multiply(Iref, Iref)), cv2.multiply(mr, mr))
        okr = cv2.multiply(Vref, cv2.threshold(vr, eps, 1.0, cv2.THRESH_BINARY)[1])
        top = [None] * topk
        for vi in range(V):
            Iv = S[vi]
            mv = box(Iv)
            vv = cv2.subtract(box(cv2.multiply(Iv, Iv)), cv2.multiply(mv, mv))
            cov = cv2.subtract(box(cv2.multiply(Iv, Iref)), cv2.multiply(mv, mr))
            den = cv2.sqrt(cv2.max(cv2.multiply(vv, vr), eps * eps))
            ncc = cv2.divide(cov, den)
            ok = cv2.multiply(cv2.multiply(M[vi], notref[vi]), cv2.multiply(okr, cv2.threshold(vv, eps, 1.0, cv2.THRESH_BINARY)[1]))
            n = cv2.subtract(cv2.multiply(cv2.add(ncc, 2.0), ok), 2.0)     # -2 where not usable
            # running top-k (occlusion robust: average of the best views)
            for j in range(topk):
                if top[j] is None:
                    top[j] = n
                    break
                hi, lo = cv2.max(top[j], n), cv2.min(top[j], n)
                top[j], n = hi, lo
        tot, cnt = None, None
        for t in top:
            if t is None:
                continue
            m = cv2.threshold(t, -1.5, 1.0, cv2.THRESH_BINARY)[1]
            tm = cv2.multiply(t, m)
            tot = tm if tot is None else cv2.add(tot, tm)
            cnt = m if cnt is None else cv2.add(cnt, m)
        tot, cnt = ops.down(tot), ops.down(cnt)
        scores[k] = np.where(cnt >= 1, tot / np.maximum(cnt, 1), -1.0)
    return scores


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


class Cancelled(Exception):
    """Raised through a progress callback to stop processing."""


def dense_dsm(views, x0, y0, cell, nr, nc, zinit, zrange, gsd, patch=5, topk=3, min_score=0.45,
              tile=384, log=print, progress=None, workers=None, use_gpu=None, mask=None):
    """Compute a DSM by coarse-to-fine plane sweep, tiles processed in parallel.

    zinit: (nr,nc) initial surface (from sparse points), zrange: +/- search half-range in metres.
    mask: optional (nr,nc) bool, cells to compute (others stay empty; tiles without any are skipped).
    The GPU (OpenCL) is used only when a quick benchmark shows it is faster than the CPU here.
    Returns (Z, score) arrays.
    """
    import os
    import threading
    import time
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    Z = np.full((nr, nc), np.nan, np.float32)
    SC = np.full((nr, nc), np.nan, np.float32)
    centers = np.array([v.center for v in views])
    lock = threading.Lock()
    stop = threading.Event()
    state = {"ops": _Ops(False), "cache": OrderedDict()}
    mem_mb = gpu.detect().memory_mb or 4096
    max_cached = max(12, int(0.3 * mem_mb * 2**20 / max(views[0].gray.nbytes, 1)))

    def gray(vi):
        ops = state["ops"]
        if not ops.ocl:
            return views[vi].gray
        with lock:
            c = state["cache"]
            if vi in c:
                c.move_to_end(vi)
            else:
                c[vi] = cv2.UMat(views[vi].gray)
                while len(c) > max_cached:
                    c.popitem(last=False)
            return c[vi]

    def tile_job(r0, c0, size, ops):
        r1, c1 = min(r0 + size, nr), min(c0 + size, nc)
        if mask is not None and not mask[r0:r1, c0:c1].any():
            return None
        xs = x0 + (np.arange(c0, c1) + 0.5) * cell
        ys = y0 - (np.arange(r0, r1) + 0.5) * cell
        X, Y = np.meshgrid(xs, ys)
        zb = zinit[r0:r1, c0:c1].astype(np.float64)
        if not np.isfinite(zb).any():
            return None
        zb = np.where(np.isfinite(zb), zb, np.nanmedian(zb))
        zm = float(np.nanmedian(zb))
        sel = []
        for vi, v in enumerate(views):
            u, w = project_grid(v, X[::8, ::8], Y[::8, ::8], np.full(X[::8, ::8].shape, zm))
            inside = (u >= 0) & (u < v.gray.shape[1]) & (w >= 0) & (w < v.gray.shape[0])
            if inside.mean() > 0.02:
                sel.append(vi)
        if len(sel) < 2:
            return None
        cx, cy = xs.mean(), ys.mean()
        sel = sorted(sel, key=lambda i: (centers[i, 0] - cx) ** 2 + (centers[i, 1] - cy) ** 2)[:10]
        vs = [views[i] for i in sel]
        gs = [gray(i) for i in sel] if ops.ocl else [views[i].gray for i in sel]
        # coarse pass at 1/4 resolution over the full search range
        f = 4
        Xc, Yc = X[::f, ::f], Y[::f, ::f]
        zbc = zb[::f, ::f]
        step_c = max(gsd * f, zrange / 48)
        offs_c = np.arange(-zrange, zrange + 1e-9, step_c)
        sc = _sweep(ops, vs, gs, Xc, Yc, zbc, offs_c, 3, topk)
        dz, _ = _winner(sc, offs_c)
        zc = ndimage.median_filter(zbc + dz, 3)
        zc_up = cv2.resize(zc.astype(np.float32), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_LINEAR)
        # fine pass: narrow band around the coarse surface (about 17 hypotheses), sub-step by parabola
        half = 2.0 * step_c
        step_f = max(gsd * 0.75, 2 * half / 16)
        offs_f = np.arange(-half, half + 1e-9, step_f)
        sf = _sweep(ops, vs, gs, X, Y, zc_up, offs_f, patch, topk)
        dzf, best = _winner(sf, offs_f)
        z = zc_up + dzf
        z[best < min_score] = np.nan
        if mask is not None:
            z[~mask[r0:r1, c0:c1]] = np.nan
        return r0, r1, c0, c1, z, best

    tiles = [(r, c) for r in range(0, nr, tile) for c in range(0, nc, tile)]
    if mask is not None:
        tiles = [(r, c) for r, c in tiles if mask[r:r + tile, c:c + tile].any()]
    if not tiles:
        return Z, SC

    # ---- choose the device: time one representative tile on CPU and (if present) GPU
    want_gpu = gpu.opencl_enabled() if use_gpu is None else use_gpu
    if want_gpu:
        probe = tiles[len(tiles) // 2]
        try:
            t = time.time()
            tile_job(probe[0], probe[1], 128, _Ops(False))
            t_cpu = time.time() - t
            g_ops = _Ops(True)
            tile_job(probe[0], probe[1], 64, g_ops)          # warm-up: OpenCL kernels compile once
            t = time.time()
            tile_job(probe[0], probe[1], 128, g_ops)
            t_gpu = time.time() - t
            n_cpu = max(1, min(8, (os.cpu_count() or 2) // 2))
            if use_gpu or t_gpu < t_cpu / n_cpu:
                state["ops"] = g_ops
            log(f"Dense matching device test: CPU {t_cpu:.2f} s/tile on {n_cpu} threads, GPU {t_gpu:.2f} s/tile "
                f"-> using {'GPU (OpenCL)' if state['ops'].ocl else 'CPU'}")
        except Exception as exc:  # driver problem: stay on the CPU
            log(f"GPU dense matching unavailable ({type(exc).__name__}: {exc}); using the CPU")
            state["ops"] = _Ops(False)
    ops = state["ops"]
    n_workers = workers or (1 if ops.ocl else max(1, min(8, (os.cpu_count() or 2) // 2)))
    log(f"Dense matching on {'GPU (OpenCL)' if ops.ocl else f'CPU, {n_workers} parallel tiles'}: "
        f"{len(tiles)} tiles of {tile} x {tile} cells")

    def run_tile(rc):
        if stop.is_set():
            return None
        res = tile_job(rc[0], rc[1], tile, ops)
        if res is not None:
            r0, r1, c0, c1, z, best = res
            Z[r0:r1, c0:c1] = z
            SC[r0:r1, c0:c1] = best
        return True

    t0 = time.time()
    done, next_log = 0, 0.1
    ex = ThreadPoolExecutor(n_workers)
    try:
        for _ in ex.map(run_tile, tiles):
            done += 1
            frac = done / len(tiles)
            if progress:
                progress(done, len(tiles))          # may raise Cancelled
            if frac >= next_log or done == len(tiles):
                el = time.time() - t0
                left = el / frac * (1 - frac)
                log(f"  dense matching {frac * 100:.0f}% ({done}/{len(tiles)} tiles), "
                    f"elapsed {el / 60:.1f} min, about {left / 60:.1f} min left")
                next_log = np.floor(frac * 10 + 1) / 10
    except BaseException:
        stop.set()
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        state["cache"].clear()
    # clean: median filter of valid cells, remove isolated outliers
    filled = np.where(np.isfinite(Z), Z, np.nanmedian(Z)).astype(np.float32)
    med = cv2.medianBlur(filled, 5)
    bad = np.isfinite(Z) & (np.abs(Z - med) > max(5 * gsd, 0.15))
    Z[bad] = np.nan
    return Z, SC


def render_depth(view: DenseView, X, Y, Z, scale=0.25):
    """Z-buffer of the surface as seen from a camera (for orthophoto visibility).

    Only DSM cells inside the camera footprint are projected, decimated to about the
    z-buffer pixel size, so memory stays small for very large DSMs."""
    h, w = view.gray.shape
    hs, ws = max(int(h * scale), 1), max(int(w * scale), 1)
    buf = np.full(hs * ws, np.inf, np.float32)
    # footprint bounding box from the image corners at the median height
    zmed = float(np.nanmedian(Z))
    cell = abs(float(X[0, 1] - X[0, 0])) if X.shape[1] > 1 else 1.0
    gsd_buf = float(np.linalg.norm(view.center - np.array([view.center[0], view.center[1], zmed]))) / view.cam.f / scale
    stride = max(1, int(gsd_buf / cell / 1.5))
    rays = view.cam.undistort_pixels(np.array([[0, 0], [w, 0], [0, h], [w, h]], float))
    d = np.column_stack([rays, np.ones(4)]) @ view.pose.R       # world directions
    lam = (zmed - view.center[2]) / np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], 1e-9)
    corners = view.center[None, :2] + lam[:, None] * d[:, :2]
    pad = 0.25 * (corners.max(0) - corners.min(0)) + 2 * cell
    xmin, ymin = corners.min(0) - pad
    xmax, ymax = corners.max(0) + pad
    c0 = max(int((xmin - X[0, 0]) / cell), 0)
    c1 = min(int((xmax - X[0, 0]) / cell) + 1, X.shape[1])
    r0 = max(int((Y[0, 0] - ymax) / cell), 0)
    r1 = min(int((Y[0, 0] - ymin) / cell) + 1, X.shape[0])
    if c1 > c0 and r1 > r0:
        Xs, Ys, Zs = (a[r0:r1:stride, c0:c1:stride] for a in (X, Y, Z))
        m = np.isfinite(Zs)
        xs, ys, zs = Xs[m], Ys[m], Zs[m]
        u, v = project_grid(view, xs, ys, zs)
        dep = view.pose.R[2, 0] * xs + view.pose.R[2, 1] * ys + view.pose.R[2, 2] * zs + view.pose.t[2]
        ui, vi = (np.nan_to_num(u, nan=-1) * scale).astype(int), (np.nan_to_num(v, nan=-1) * scale).astype(int)
        ok = (ui >= 0) & (ui < ws) & (vi >= 0) & (vi < hs) & (dep > 0)
        np.minimum.at(buf, vi[ok] * ws + ui[ok], dep[ok].astype(np.float32))
    buf = buf.reshape(hs, ws)
    buf = ndimage.grey_erosion(buf, 3 + 2 * (stride > 1))  # close pin-holes between projected cells
    return buf, scale
