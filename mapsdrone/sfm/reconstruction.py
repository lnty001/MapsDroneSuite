"""Incremental Structure from Motion."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .bundle import bundle_adjust
from .camera import Camera, Pose, rodrigues, rot_to_vec


@dataclass
class Reconstruction:
    cams: list[Camera]
    cam_of: np.ndarray
    poses: dict = field(default_factory=dict)         # image -> Pose
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))
    track_of_point: list = field(default_factory=list)  # point -> track index
    point_of_track: dict = field(default_factory=dict)   # track -> point
    log: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def registered(self):
        return sorted(self.poses)


def triangulate_multi(cams, poses, cam_of, obs):
    """DLT triangulation from [(image, pixel)] using undistorted normalised coordinates."""
    A = []
    for im, uv in obs:
        x = cams[cam_of[im]].undistort_pixels(np.asarray(uv)[None])[0]
        P = np.hstack([poses[im].R, poses[im].t[:, None]])
        A.append(x[0] * P[2] - P[0])
        A.append(x[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else None


def _reproj_err(cam, pose, X, uv):
    from .camera import project
    p, z = project(cam, pose, X[None])
    return float(np.linalg.norm(p[0] - uv)), float(z[0])


def _tri_angle(C1, C2, X):
    a, b = C1 - X, C2 - X
    return np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1)))


class IncrementalSfM:
    def __init__(self, feats, cams, cam_of, matches, tracks, gps_local=None, log=print,
                 max_reproj=4.0, min_angle=1.5, ba_every=5, gps_sigma=None):
        self.f, self.cams, self.cam_of = feats, cams, np.asarray(cam_of)
        self.matches, self.tracks = matches, tracks
        self.gps = gps_local
        self.log = log
        self.max_reproj, self.min_angle, self.ba_every = max_reproj, min_angle, ba_every
        self.n = len(feats)
        self.rec = Reconstruction(cams, self.cam_of)
        # image -> list of track ids
        self.tracks_in = [[] for _ in range(self.n)]
        for t, tr in enumerate(tracks):
            for im in tr:
                self.tracks_in[im].append(t)
        self._pts, self._cols, self._trk = [], [], []
        self.failed = {}
        self.gps_sigma = gps_sigma
        self.aligned = False

    # ------------------------------------------------------------------
    def uv(self, im, kp):
        return self.f[im].kp[kp]

    def initialise(self):
        best = None
        for (i, j), m in sorted(self.matches.items(), key=lambda kv: -len(kv[1]))[:40]:
            x1 = self.cams[self.cam_of[i]].undistort_pixels(self.f[i].kp[m[:, 0]])
            x2 = self.cams[self.cam_of[j]].undistort_pixels(self.f[j].kp[m[:, 1]])
            E, mask = cv2.findEssentialMat(x1, x2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / self.cams[0].f)
            if E is None:
                continue
            E = E[:3]
            n, R, t, mask2 = cv2.recoverPose(E, x1, x2, np.eye(3), mask=mask)
            if n < 30:
                continue
            P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = np.hstack([R, t])
            sel = mask2.ravel() > 0
            Xh = cv2.triangulatePoints(P1, P2, x1[sel].T, x2[sel].T)
            X = (Xh[:3] / Xh[3]).T
            C2 = (-R.T @ t).ravel()
            ang = np.median([_tri_angle(np.zeros(3), C2, x) for x in X[: 500]])
            score = n * min(ang, 8.0)
            if ang > 2.0 and (best is None or score > best[0]):
                best = (score, i, j, R, t.ravel(), ang, n)
        if best is None:
            raise RuntimeError("Could not find an initial image pair with enough parallax. Check overlap (>= 70% front, 60% side).")
        _, i, j, R, t, ang, n = best
        self.rec.poses[i] = Pose(np.eye(3), np.zeros(3))
        self.rec.poses[j] = Pose(R, t)
        self.log(f"Initial pair: images {i} and {j}, {n} inliers, triangulation angle {ang:.1f}°")
        if self.gps is not None and np.isfinite(self.gps[[i, j]]).all():
            # metric scale from GNSS baseline
            s = np.linalg.norm(self.gps[i] - self.gps[j]) / max(np.linalg.norm(t), 1e-9)
            self.rec.poses[j] = Pose(R, t * s)
        self.triangulate_new()

    def triangulate_new(self, images=None, refresh=False):
        """Vectorised multi-view triangulation of all tracks seen by >= 2 registered images.
        refresh=True re-triangulates existing points too (after poses changed)."""
        reg = self.rec.poses
        cand = set()
        for im in (images or list(reg.keys())):
            cand.update(self.tracks_in[im])
        if not refresh:
            cand = [t for t in cand if t not in self.rec.point_of_track]
        else:
            cand = list(cand)
        if not cand:
            return 0
        # gather observations
        tid, oim, ouv = [], [], []
        for t in cand:
            for im, kp in self.tracks[t].items():
                if im in reg:
                    tid.append(t); oim.append(im); ouv.append(self.f[im].kp[kp])
        if not tid:
            return 0
        tid, oim, ouv = np.array(tid), np.array(oim), np.array(ouv)
        uniq, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
        keep_obs = cnt[inv] >= 2
        tid, oim, ouv, inv = tid[keep_obs], oim[keep_obs], ouv[keep_obs], None
        if len(tid) == 0:
            return 0
        uniq, inv = np.unique(tid, return_inverse=True)
        imgs = np.unique(oim)
        Rm = np.zeros((self.n, 3, 3)); tm = np.zeros((self.n, 3)); Cm = np.zeros((self.n, 3))
        for im in imgs:
            Rm[im], tm[im], Cm[im] = reg[im].R, reg[im].t, reg[im].center
        # undistort per camera model
        xn = np.zeros_like(ouv)
        for c in np.unique(self.cam_of[oim]):
            m = self.cam_of[oim] == c
            xn[m] = self.cams[c].undistort_pixels(ouv[m])
        P = np.concatenate([Rm[oim], tm[oim][:, :, None]], 2)           # n,3,4
        r1 = xn[:, 0:1] * P[:, 2] - P[:, 0]
        r2 = xn[:, 1:2] * P[:, 2] - P[:, 1]
        M = np.einsum("ni,nj->nij", r1, r1) + np.einsum("ni,nj->nij", r2, r2)
        A = np.zeros((len(uniq), 4, 4))
        np.add.at(A, inv, M)
        w, V = np.linalg.eigh(A)
        Xh = V[:, :, 0]
        good = np.abs(Xh[:, 3]) > 1e-12
        X = Xh[:, :3] / np.where(good, Xh[:, 3], 1)[:, None]
        # checks: cheirality, reprojection, triangulation angle
        Xo = X[inv]
        Xc = np.einsum("nij,nj->ni", Rm[oim], Xo) + tm[oim]
        z = Xc[:, 2]
        err = np.full(len(oim), np.inf)
        for c in np.unique(self.cam_of[oim]):
            m = (self.cam_of[oim] == c) & (z > 0)
            uvp = self.cams[c].project_normalized(Xc[m, :2] / z[m, None])
            err[m] = np.linalg.norm(uvp - ouv[m], axis=1)
        bad_obs = (z <= 0) | (err > self.max_reproj)
        bad = np.zeros(len(uniq), bool)
        np.logical_or.at(bad, inv, bad_obs)
        ray = Cm[oim] - Xo
        ray /= np.linalg.norm(ray, axis=1, keepdims=True) + 1e-12
        # max angle approx: angle between each ray and the track's mean ray, doubled
        mean_ray = np.zeros((len(uniq), 3))
        np.add.at(mean_ray, inv, ray)
        mean_ray /= np.linalg.norm(mean_ray, axis=1, keepdims=True) + 1e-12
        ang = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", ray, mean_ray[inv]), -1, 1)))
        amax = np.zeros(len(uniq))
        np.maximum.at(amax, inv, ang)
        ok = good & ~bad & (2 * amax >= self.min_angle)
        added = 0
        for k in np.nonzero(ok)[0]:
            t = int(uniq[k])
            p = self.rec.point_of_track.get(t)
            if p is not None:
                self._pts[p] = X[k]
                continue
            im0, kp0 = next(iter(self.tracks[t].items()))
            self.rec.point_of_track[t] = len(self._pts)
            self._pts.append(X[k])
            self._cols.append(self.f[im0].colors[kp0])
            self._trk.append(t)
            added += 1
        return added

    def register_next(self):
        reg = self.rec.poses
        best, best_n = None, 0
        for im in range(self.n):
            if im in reg or self.failed.get(im, 0) >= 3:
                continue
            n = sum(1 for t in self.tracks_in[im] if t in self.rec.point_of_track)
            if n > best_n:
                best, best_n = im, n
        if best is None or best_n < 12:
            return None
        im = best
        X, x = [], []
        for t in self.tracks_in[im]:
            p = self.rec.point_of_track.get(t)
            if p is not None:
                X.append(self._pts[p])
                x.append(self.uv(im, self.tracks[t][im]))
        X, x = np.asarray(X), np.asarray(x)
        xn = self.cams[self.cam_of[im]].undistort_pixels(x)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, xn, np.eye(3), None, reprojectionError=4.0 / self.cams[self.cam_of[im]].f,
                                                 iterationsCount=2000, confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 10:
            self.failed[im] = self.failed.get(im, 0) + 1
            return -1
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X[inl], xn[inl], np.eye(3), None, rvec, tvec)
        reg[im] = Pose(rodrigues(rvec.ravel()), tvec.ravel())
        return im

    # ------------------------------------------------------------------
    def _arrays(self):
        img_ids = self.rec.registered()
        slot = {im: k for k, im in enumerate(img_ids)}
        obs_img, obs_pt, obs_uv = [], [], []
        for p, t in enumerate(self._trk):
            if t < 0:  # control points carry their own observations
                continue
            for im, kp in self.tracks[t].items():
                if im in slot:
                    obs_img.append(slot[im])
                    obs_pt.append(p)
                    obs_uv.append(self.uv(im, kp))
        return img_ids, slot, np.array(obs_img), np.array(obs_pt), np.array(obs_uv)

    def bundle(self, refine_intr="focal_k", gps_sigma=None, max_nfev=40, gcp=None, max_points=60000):
        img_ids, slot, oi, op, ouv = self._arrays()
        subset = None
        max_points = int(min(max_points, max(20000, 300 * len(img_ids))))
        if len(self._pts) > max_points:
            # adjust a well-distributed subset: in every image, the longest tracks in each cell of a
            # 6 x 4 grid; the remaining points are re-triangulated from the adjusted cameras afterwards
            lengths = np.bincount(op, minlength=len(self._pts))
            rng = np.random.default_rng(0)
            score = lengths + rng.random(len(lengths))
            ws = np.array([self.cams[self.cam_of[i]].width for i in img_ids], float)[oi]
            hs = np.array([self.cams[self.cam_of[i]].height for i in img_ids], float)[oi]
            gx = np.clip((ouv[:, 0] / ws * 6).astype(int), 0, 5)
            gy = np.clip((ouv[:, 1] / hs * 4).astype(int), 0, 3)
            cellid = oi * 24 + gy * 6 + gx
            order = np.lexsort((-score[op], cellid))
            cs = cellid[order]
            start = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]
            rank = np.arange(len(cs)) - np.repeat(start, np.diff(np.r_[start, len(cs)]))
            per_cell = max(2, int(np.ceil(max_points * max(np.mean(lengths), 2) / max(len(start), 1))))
            chosen = np.unique(op[order[rank < per_cell]])
            if len(chosen) > max_points:
                chosen = chosen[np.argsort(-score[chosen])[:max_points]]
            subset = np.sort(chosen)
            keep = np.zeros(len(self._pts), bool)
            keep[subset] = True
            remap = -np.ones(len(self._pts), int)
            remap[subset] = np.arange(len(subset))
            mo = keep[op]
            oi, op, ouv = oi[mo], remap[op[mo]], ouv[mo]
        rv = np.array([rot_to_vec(self.rec.poses[i].R) for i in img_ids])
        tv = np.array([self.rec.poses[i].t for i in img_ids])
        cams_used = sorted({int(self.cam_of[i]) for i in img_ids})
        cslot = {c: k for k, c in enumerate(cams_used)}
        intr = np.array([self.cams[c].params() for c in cams_used])
        cam_of_img = np.array([cslot[int(self.cam_of[i])] for i in img_ids])
        gps = None
        fix = ()
        if gps_sigma is not None and self.gps is not None:
            gps = self.gps[img_ids]
            gs = np.asarray(gps_sigma, float)
            gps_sigma = gs[img_ids] if gs.ndim == 1 and len(gs) == self.n else gs
        else:
            fix = (0,)  # gauge freedom: fix first image when no absolute constraints
        pts_all = np.asarray(self._pts)
        pts = pts_all[subset] if subset is not None else pts_all
        gcp_pts = gcp_xyz = None
        if gcp:
            gcp_pts, gcp_xyz, gsig = gcp
        rv, tv, intr, pts, info = bundle_adjust(rv, tv, intr, cam_of_img, pts, oi, op, ouv, refine_intr, fix, gps, gps_sigma,
                                                gcp_pts, gcp_xyz, gcp[2] if gcp else 0.02, max_nfev=max_nfev)
        for k, im in enumerate(img_ids):
            self.rec.poses[im] = Pose(rodrigues(rv[k]), tv[k])
        for c, k in cslot.items():
            self.cams[c].set_params(intr[k])
        if subset is not None:
            pts_all[subset] = pts
            self._pts = list(pts_all)
            self.triangulate_new(refresh=True)
            bad_pts = set(subset[op[info["obs_err_px"] > self.max_reproj]])
        else:
            self._pts = list(pts)
            bad_pts = set(op[info["obs_err_px"] > self.max_reproj])
        if bad_pts:
            self._drop_points(bad_pts)
        info["removed_points"] = len(bad_pts)
        return info

    def _drop_points(self, bad):
        keep = [p for p in range(len(self._pts)) if p not in bad]
        self._pts = [self._pts[p] for p in keep]
        self._cols = [self._cols[p] for p in keep]
        self._trk = [self._trk[p] for p in keep]
        self.rec.point_of_track = {t: k for k, t in enumerate(self._trk)}

    def transform(self, s, R, t):
        """Apply similarity X' = s R X + t to the whole reconstruction."""
        for im, P in list(self.rec.poses.items()):
            C = s * R @ P.center + t
            Rn = P.R @ R.T
            self.rec.poses[im] = Pose.from_center(Rn, C)
        self._pts = [s * R @ X + t for X in self._pts]

    def try_align(self):
        """Similarity-align the block to GNSS once registered cameras are not collinear."""
        if self.gps is None or self.aligned:
            return False
        from ..core.georef import fit_helmert3d
        use = [i for i in self.rec.registered() if np.isfinite(self.gps[i]).all()]
        if len(use) < 4:
            return False
        G = self.gps[use]
        sv = np.linalg.svd(G[:, :2] - G[:, :2].mean(0), compute_uv=False)
        if sv[1] < 0.15 * sv[0]:
            return False
        M = np.array([self.rec.poses[i].center for i in use])
        H = fit_helmert3d(M, G)
        self.transform(H.scale, H.R, H.t)
        self.aligned = True
        self.log(f"  Aligned to GNSS with {len(use)} cameras (scale {H.scale:.4f})")
        return True

    def _ba(self, nreg, max_nfev=30):
        if self.aligned:
            intr = "full" if nreg >= 12 else ("focal_k" if nreg >= 6 else "focal")
            return self.bundle(intr, gps_sigma=self.gps_sigma, max_nfev=max_nfev)
        return self.bundle("focal" if nreg >= 5 else "none", max_nfev=max_nfev)

    def run(self, progress=None):
        self.initialise()
        since = 0
        while True:
            im = self.register_next()
            if im is None:
                break
            if im == -1:
                self.triangulate_new()
                continue
            self.triangulate_new([im])
            since += 1
            nreg = len(self.rec.poses)
            if progress:
                progress(nreg, self.n)
            just = self.try_align()
            if just or since >= self.ba_every or nreg in (3, 5, 8):
                info = self._ba(nreg)
                self.log(f"  {nreg} images registered, BA {info['initial_rms_px']:.2f} -> {info['rms_px']:.2f} px, "
                         f"{len(self._pts)} points")
                self.retriangulate()
                since = 0
        return self.finish()

    def retriangulate(self):
        """Re-triangulate all tracks with current poses (recovers points dropped earlier)."""
        self.triangulate_new()

    def finish(self):
        self.rec.points = np.asarray(self._pts)
        self.rec.colors = np.asarray(self._cols, np.uint8)
        self.rec.track_of_point = list(self._trk)
        return self.rec


# ======================================================================================
def relative_rotations(feats, cams, cam_of, matches):
    """Relative rotation and translation direction for every verified pair (camera i frame -> j)."""
    rel = {}
    for (i, j), m in matches.items():
        if len(m) < 30:
            continue
        x1 = cams[cam_of[i]].undistort_pixels(feats[i].kp[m[:, 0]])
        x2 = cams[cam_of[j]].undistort_pixels(feats[j].kp[m[:, 1]])
        E, mask = cv2.findEssentialMat(x1, x2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / cams[cam_of[i]].f)
        if E is None:
            continue
        n, R, t, _ = cv2.recoverPose(E[:3], x1, x2, np.eye(3), mask=mask)
        if n >= 25:
            rel[(i, j)] = (R, t.ravel() / (np.linalg.norm(t) + 1e-12), n)
    return rel


def rotation_averaging(n, rel, iters=6):
    """Chordal L2 rotation averaging with iteratively reweighted least squares (Hartley et al. 2013).
    Constraint: R_j = R_ij R_i. Returns list of 3x3 rotations (None for unconnected images)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    pairs = list(rel)
    w = np.array([np.sqrt(rel[p][2]) for p in pairs], float)
    Rs = None
    for it in range(iters):
        rows, cols, vals, b = [], [], [], []
        r = 0
        for k, (i, j) in enumerate(pairs):
            Rij = rel[(i, j)][0]
            for c in range(3):          # column c of R_j - Rij @ column c of R_i
                for a in range(3):
                    rows += [r]; cols += [9 * j + 3 * c + a]; vals += [w[k]]
                    for q in range(3):
                        rows += [r]; cols += [9 * i + 3 * c + q]; vals += [-w[k] * Rij[a, q]]
                    b.append(0.0)
                    r += 1
        # gauge: R_0 = I (soft, strong)
        root = min(i for p in pairs for i in p)
        for c in range(3):
            for a in range(3):
                rows += [r]; cols += [9 * root + 3 * c + a]; vals += [1e3]
                b.append(1e3 * (1.0 if a == c else 0.0))
                r += 1
        A = coo_matrix((vals, (rows, cols)), shape=(r, 9 * n)).tocsr()
        sol = lsqr(A, np.array(b), atol=1e-12, btol=1e-12, iter_lim=20000)[0]
        Rs = []
        for i in range(n):
            M = sol[9 * i: 9 * i + 9].reshape(3, 3).T  # columns stacked
            if not np.any(M):
                Rs.append(None)
                continue
            U, _, Vt = np.linalg.svd(M)
            Rk = U @ Vt
            if np.linalg.det(Rk) < 0:
                Rk = U @ np.diag([1, 1, -1]) @ Vt
            Rs.append(Rk)
        # reweight by angular residual (Cauchy-like), drop outliers > 10 deg
        res = []
        for (i, j) in pairs:
            if Rs[i] is None or Rs[j] is None:
                res.append(180.0)
                continue
            D = Rs[j] @ Rs[i].T @ rel[(i, j)][0].T
            res.append(np.degrees(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))))
        res = np.array(res)
        base = np.array([np.sqrt(rel[p][2]) for p in pairs])
        w = base / (1 + (res / 2.0) ** 2)
        w[res > 10] = 0
    return Rs, res


class GlobalSfM(IncrementalSfM):
    """Global SfM for geotagged drone blocks: rotation averaging + GNSS camera positions,
    then triangulation and bundle adjustment. Faster and free of incremental drift/doming."""

    def run(self, progress=None):
        rel = relative_rotations(self.f, self.cams, self.cam_of, self.matches)
        Rs, res = rotation_averaging(self.n, rel)
        self.log(f"Rotation averaging: {len(rel)} pairs, median residual {np.median(res):.2f}°")
        ok = [i for i in range(self.n) if Rs[i] is not None and np.isfinite(self.gps[i]).all()]
        # global frame rotation Q: world_R_i = Rs_i @ Q ; baseline directions must agree with GNSS
        A, B, W = [], [], []
        for (i, j), (Rij, tij, n) in rel.items():
            if i in ok and j in ok:
                d_world = self.gps[j] - self.gps[i]
                L = np.linalg.norm(d_world)
                if L < 1e-3:
                    continue
                # C_j - C_i direction in the averaged frame: -R_j^T t_ij
                a = -Rs[j].T @ tij
                A.append(a / np.linalg.norm(a)); B.append(d_world / L); W.append(n)
        A, B, W = np.array(A), np.array(B), np.array(W, float)
        H = (B * W[:, None]).T @ A
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        Rw = U @ D @ Vt                     # world <- averaged frame
        for i in ok:
            R = Rs[i] @ Rw.T                 # world -> camera
            self.rec.poses[i] = Pose.from_center(R, self.gps[i].copy())
        self.aligned = True
        self.log(f"Global poses: {len(ok)} cameras from rotation averaging + GNSS")
        # triangulate with a tolerant threshold, adjust, then tighten
        strict = self.max_reproj
        for thr, intr in ((max(30.0, strict), "focal"), (10.0, "focal_k"), (strict, "full"), (strict, "full")):
            self.max_reproj = thr
            self.triangulate_new()
            info = self.bundle(intr, gps_sigma=self.gps_sigma, max_nfev=40)
            self.log(f"  BA ({intr}, gate {thr:.0f}px): {info['initial_rms_px']:.2f} -> {info['rms_px']:.2f} px, {len(self._pts)} points")
            if progress:
                progress(len(self.rec.poses), self.n)
        self.max_reproj = strict
        # images without GNSS/rotation: try to register them by PnP
        while True:
            im = self.register_next()
            if im is None:
                break
            if im >= 0:
                self.triangulate_new([im])
        return self.finish()
