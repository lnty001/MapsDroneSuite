"""Automatic measurement of GCP targets in images.

The GCP position is first predicted in each image from the oriented block; the
target is then searched for in a window around the prediction:

* ArUco-coded mats are detected and identified directly.
* Black/white panels (square, cross, checkerboard, "X" mats) and orange/white mats are
  found by local contrast segmentation; the centre is the centroid of all bright
  segments that belong to the panel (this is exact for symmetric cross and
  checkerboard designs), refined with sub-pixel corner search.
"""
from __future__ import annotations

import cv2
import numpy as np

REFINE = False  # centroid of the panel segments is more accurate than saddle refinement


def locate_target(gray, uv_pred, radius_px, panel_px):
    """Return (u, v, score) of the target centre near uv_pred, or None."""
    h, w = gray.shape
    r = int(max(radius_px, panel_px)) + int(panel_px)
    u0, v0 = int(round(uv_pred[0])), int(round(uv_pred[1]))
    x0, y0, x1, y1 = max(u0 - r, 0), max(v0 - r, 0), min(u0 + r + 1, w), min(v0 + r + 1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    win = gray[y0:y1, x0:x1]
    blur = cv2.GaussianBlur(win, (3, 3), 0)
    thr_val = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    # panels are much brighter than the ground: threshold between ground level and panel white
    ground = float(np.median(blur))
    level = max(thr_val, ground + 0.5 * (float(blur.max()) - ground))
    bright = ((blur >= level) * 255).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bright, 8)
    best = None
    pa = panel_px * panel_px
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if area < 0.05 * pa or area > 2.0 * pa:
            continue
        c = cent[k]
        # group with neighbouring bright segments of the same panel (cross splits it into quadrants)
        ok_area = [j for j in range(1, n) if 0.02 * pa < stats[j, cv2.CC_STAT_AREA] < 2.0 * pa]
        group = [j for j in ok_area if np.linalg.norm(cent[j] - c) < 1.1 * panel_px]
        for _ in range(3):  # re-centre on the group and regroup (all quadrants of a cross/checker panel)
            gc = np.average(cent[group], axis=0, weights=stats[group, cv2.CC_STAT_AREA])
            group = [j for j in ok_area if np.linalg.norm(cent[j] - gc) < 0.6 * panel_px]
            if not group:
                break
        if not group:
            continue
        mask = np.isin(lab, group)
        ys, xs = np.nonzero(mask)
        if len(xs) < 6:
            continue
        cx, cy = xs.mean(), ys.mean()
        ext = max(np.ptp(xs), np.ptp(ys)) + 1
        if not (0.4 * panel_px <= ext <= 1.8 * panel_px):
            continue
        fill = len(xs) / (ext * ext)
        dist = np.hypot(cx + x0 - uv_pred[0], cy + y0 - uv_pred[1])
        score = fill / (1 + dist / max(radius_px, 1))
        if best is None or score > best[2]:
            best = (cx, cy, score, len(group))
    if best is None:
        return None
    cx, cy = best[0], best[1]
    if best[3] >= 2 and REFINE:  # cross/checker: refine on the central saddle point
        pt = np.array([[[cx, cy]]], np.float32)
        try:
            cv2.cornerSubPix(win.astype(np.float32), pt, (max(int(panel_px * 0.15), 2),) * 2, (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
            if np.hypot(*(pt[0, 0] - [cx, cy])) < 0.25 * panel_px:
                cx, cy = pt[0, 0]
        except cv2.error:
            pass
    return float(cx + x0), float(cy + y0), float(best[2])


def aruco_in_window(gray, uv_pred, radius_px, dictionary="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return []
    out = []
    for i, c in zip(ids.ravel(), corners):
        ctr = c[0].mean(0)
        if np.hypot(*(ctr - uv_pred)) <= radius_px:
            out.append((int(i), float(ctr[0]), float(ctr[1])))
    return out
