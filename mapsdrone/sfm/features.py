"""Feature extraction, pair selection, matching and geometric verification."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from ..core import gpu


@dataclass
class Features:
    kp: np.ndarray        # (N,2) pixel coordinates in the working resolution
    desc: np.ndarray      # (N,128) float32 RootSIFT
    colors: np.ndarray    # (N,3) uint8
    scale: float          # working / original


def load_image(path, max_dim=None):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    s = 1.0
    if max_dim and max(img.shape[:2]) > max_dim:
        s = max_dim / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img, s


def extract(path, max_dim=2400, n_features=12000) -> Features:
    """SIFT on a contrast-equalised image, converted to RootSIFT (Arandjelovic & Zisserman 2012)."""
    img, s = load_image(path, max_dim)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.01, edgeThreshold=12)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kps) == 0:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32), np.zeros((0, 3), np.uint8), s)
    desc = desc / (np.abs(desc).sum(1, keepdims=True) + 1e-7)
    desc = np.sqrt(desc).astype(np.float32)
    kp = np.array([k.pt for k in kps], float)
    ij = np.clip(np.round(kp).astype(int), 0, [img.shape[1] - 1, img.shape[0] - 1])
    colors = img[ij[:, 1], ij[:, 0]]
    return Features(kp, desc, colors, s)


def extract_all(paths, max_dim=2400, n_features=12000, workers=None, progress=None):
    out = [None] * len(paths)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(extract, p, max_dim, n_features): i for i, p in enumerate(paths)}
        for k, f in enumerate(futs):
            pass
        done = 0
        for f, i in futs.items():
            out[i] = f.result()
            done += 1
            if progress:
                progress(done, len(paths))
    return out


# ------------------------------------------------------------------ pair selection
def select_pairs(centers_xy=None, n=0, neighbours=12, max_dist=None, sequential=8):
    """Image pairs to match. With GNSS positions: k nearest neighbours (and within max_dist).
    Without GNSS: sequential window plus every pair for small sets."""
    pairs = set()
    if centers_xy is not None and len(centers_xy) == n and np.isfinite(centers_xy).all():
        from scipy.spatial import cKDTree
        tree = cKDTree(centers_xy)
        k = min(neighbours + 1, n)
        d, idx = tree.query(centers_xy, k=k)
        for i in range(n):
            for dj, j in zip(np.atleast_1d(d[i])[1:], np.atleast_1d(idx[i])[1:]):
                if max_dist is None or dj <= max_dist:
                    pairs.add((min(i, j), max(i, j)))
    else:
        if n <= 60:
            pairs = {(i, j) for i in range(n) for j in range(i + 1, n)}
        else:
            pairs = {(i, j) for i in range(n) for j in range(i + 1, min(n, i + sequential + 1))}
    return sorted(pairs)


# ------------------------------------------------------------------ matching
def _mutual_ratio_match_gpu(d1, d2, ratio):
    info = gpu.detect()
    if info.available and info.backend == "torch":
        import torch
        dev = "cuda" if torch.cuda.is_available() else ("mps" if info.vendor == "Apple" else "cpu")
        a, b = torch.as_tensor(d1, device=dev), torch.as_tensor(d2, device=dev)
        sim = a @ b.T
        top2 = torch.topk(sim, 2, dim=1)
        best_b = torch.argmax(sim, dim=0)
        s, j = top2.values.cpu().numpy(), top2.indices.cpu().numpy()
        best_b = best_b.cpu().numpy()
    else:
        xp, _ = gpu.backend()
        a, b = xp.asarray(d1), xp.asarray(d2)
        sim = a @ b.T
        j = gpu.to_host(xp.argsort(-sim, axis=1)[:, :2])
        s = gpu.to_host(xp.take_along_axis(sim, xp.asarray(j), axis=1))
        best_b = gpu.to_host(xp.argmax(sim, axis=0))
    # unit-norm descriptors: dist^2 = 2 - 2 sim
    d1st = np.sqrt(np.maximum(2 - 2 * s[:, 0], 0))
    d2nd = np.sqrt(np.maximum(2 - 2 * s[:, 1], 0))
    ok = d1st < ratio * d2nd
    i = np.nonzero(ok)[0]
    jj = j[ok, 0]
    mutual = best_b[jj] == i
    return np.column_stack([i[mutual], jj[mutual]])


def match_descriptors(f1: Features, f2: Features, ratio=0.8):
    if len(f1.kp) < 8 or len(f2.kp) < 8:
        return np.zeros((0, 2), int)
    d1 = f1.desc / np.linalg.norm(f1.desc, axis=1, keepdims=True)
    d2 = f2.desc / np.linalg.norm(f2.desc, axis=1, keepdims=True)
    info = gpu.detect()
    if info.available and info.backend in ("cupy", "torch"):
        return _mutual_ratio_match_gpu(d1, d2, ratio)
    if gpu.opencl_enabled():
        # brute-force matching on the GPU through OpenCL (any vendor)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        u1, u2 = cv2.UMat(np.ascontiguousarray(d1, np.float32)), cv2.UMat(np.ascontiguousarray(d2, np.float32))
        m12 = bf.knnMatch(u1, u2, k=2)
        m21 = bf.knnMatch(u2, u1, k=1)
    else:
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        m12 = flann.knnMatch(d1, d2, k=2)
        m21 = flann.knnMatch(d2, d1, k=1)
    back = np.full(len(d2), -1)
    for m in m21:
        if m:
            back[m[0].queryIdx] = m[0].trainIdx
    out = [(a.queryIdx, a.trainIdx) for a, b in (p for p in m12 if len(p) == 2)
           if a.distance < ratio * b.distance and back[a.trainIdx] == a.queryIdx]
    return np.array(out, int).reshape(-1, 2)


def verify(f1, f2, matches, cam1, cam2, thresh_px=2.0):
    """Essential-matrix RANSAC on undistorted normalised coordinates. Returns inlier matches."""
    if len(matches) < 20:
        return np.zeros((0, 2), int)
    x1 = cam1.undistort_pixels(f1.kp[matches[:, 0]])
    x2 = cam2.undistort_pixels(f2.kp[matches[:, 1]])
    thr = thresh_px / ((cam1.f + cam2.f) / 2)
    method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
    E, mask = cv2.findEssentialMat(x1, x2, np.eye(3), method=method, prob=0.9999, threshold=thr)
    if E is None or mask is None:
        return np.zeros((0, 2), int)
    m = mask.ravel().astype(bool)
    return matches[m] if m.sum() >= 20 else np.zeros((0, 2), int)


def match_all(feats, pairs, cams, cam_of, ratio=0.8, workers=None, progress=None):
    results = {}
    def job(pr):
        i, j = pr
        m = match_descriptors(feats[i], feats[j], ratio)
        return pr, verify(feats[i], feats[j], m, cams[cam_of[i]], cams[cam_of[j]])
    with ThreadPoolExecutor(workers) as ex:
        for k, (pr, m) in enumerate(ex.map(job, pairs)):
            if len(m):
                results[pr] = m
            if progress:
                progress(k + 1, len(pairs))
    return results


# ------------------------------------------------------------------ tracks
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        p = self.parent.setdefault(a, a)
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        self.parent[a] = p
        return p

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_tracks(matches: dict, min_len=2):
    """Connected components of (image, keypoint) nodes. Tracks with two keypoints from the
    same image are inconsistent and dropped. Returns list of {image: keypoint}."""
    uf = UnionFind()
    for (i, j), m in matches.items():
        for a, b in m:
            uf.union((i, int(a)), (j, int(b)))
    groups = {}
    for node in uf.parent:
        groups.setdefault(uf.find(node), []).append(node)
    tracks = []
    for nodes in groups.values():
        imgs = [n[0] for n in nodes]
        if len(set(imgs)) != len(imgs) or len(nodes) < min_len:
            continue
        tracks.append({im: kp for im, kp in nodes})
    return tracks
