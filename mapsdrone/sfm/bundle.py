"""Sparse bundle adjustment with analytic Jacobians (trust-region Levenberg-Marquardt, Huber loss).

Unknowns: per-image pose (incremental rotation w about the current rotation, R = exp([w]) R0,
and translation t), per-camera intrinsics (f, cx, cy, k1, k2, k3, p1, p2 - self-calibration)
and 3D points. Observations: image measurements, plus optional
  * GNSS / RTK camera-centre priors (sigma per image),
  * ground control points (sigma of the survey coordinates).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from .camera import rodrigues_batch

INTR_SETS = {"none": [], "focal": [0], "focal_k": [0, 3, 4], "full": [0, 1, 2, 3, 4, 6, 7], "full_k3": [0, 1, 2, 3, 4, 5, 6, 7]}


def _skew(v):
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def bundle_adjust(rvecs, tvecs, intr, cam_of_img, points, obs_img, obs_pt, obs_uv,
                  refine_intr="focal_k", fix_images=(), gps=None, gps_sigma=None,
                  gcp_pts=None, gcp_xyz=None, gcp_sigma=0.02, pixel_sigma=1.0, huber_px=2.0,
                  max_nfev=50, verbose=0):
    """rvecs are Rodrigues vectors of the current rotations. Returns (rvecs, tvecs, intr, points, info)."""
    from .camera import rot_to_vec
    R0 = rodrigues_batch(np.asarray(rvecs, float))
    n_img, n_cam, n_pt = len(rvecs), len(intr), len(points)
    ridx = list(INTR_SETS[refine_intr])
    n_ri = len(ridx)
    fix = np.zeros(n_img, bool)
    fix[list(fix_images)] = True
    free = np.nonzero(~fix)[0]
    slot = -np.ones(n_img, int)
    slot[free] = np.arange(len(free))
    off_c = len(free) * 6
    off_p = off_c + n_cam * n_ri
    nx = off_p + 3 * n_pt
    obs_img = np.asarray(obs_img, int)
    obs_pt = np.asarray(obs_pt, int)
    cam_idx = np.asarray(cam_of_img)[obs_img]
    gps_rows = np.zeros(0, int)
    if gps is not None:
        gps_rows = np.nonzero(np.isfinite(gps).all(1) & ~fix)[0]
        gsig = np.broadcast_to(np.asarray(gps_sigma if gps_sigma is not None else 1.0, float), (n_img,))
    gcp_pts = np.asarray(gcp_pts if gcp_pts is not None else [], int)
    n_obs = len(obs_img)
    m = 2 * n_obs + 3 * len(gps_rows) + 3 * len(gcp_pts)

    def unpack(x):
        w = np.zeros((n_img, 3))
        t = np.array(tvecs, float, copy=True)
        pose = x[:off_c].reshape(-1, 6)
        w[free], t[free] = pose[:, :3], pose[:, 3:]
        R = rodrigues_batch(w) @ R0
        P = np.array(intr, float, copy=True)
        if n_ri:
            P[:, ridx] = x[off_c:off_p].reshape(n_cam, n_ri)
        return R, t, P, x[off_p:].reshape(n_pt, 3)

    def model(x):
        R, t, P, X = unpack(x)
        Ri = R[obs_img]
        RX = np.einsum("nij,nj->ni", Ri, X[obs_pt])
        Xc = RX + t[obs_img]
        z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
        xx, yy = Xc[:, 0] / z, Xc[:, 1] / z
        f, cx, cy, k1, k2, k3, p1, p2 = P[cam_idx].T
        r2 = xx * xx + yy * yy
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        xd = xx * rad + 2 * p1 * xx * yy + p2 * (r2 + 2 * xx * xx)
        yd = yy * rad + p1 * (r2 + 2 * yy * yy) + 2 * p2 * xx * yy
        uv = np.column_stack([f * xd + cx, f * yd + cy])
        return R, t, P, X, Ri, RX, z, xx, yy, r2, rad, xd, yd, uv

    def resid(x):
        R, t, P, X, *_, uv = model(x)
        r = [((uv - obs_uv) / pixel_sigma).ravel()]
        if len(gps_rows):
            C = -np.einsum("nji,nj->ni", R[gps_rows], t[gps_rows])
            r.append(((C - gps[gps_rows]) / gsig[gps_rows, None]).ravel())
        if len(gcp_pts):
            r.append(((X[gcp_pts] - gcp_xyz) / gcp_sigma).ravel())
        return np.concatenate(r)

    rows_u = 2 * np.arange(n_obs)
    rows_v = rows_u + 1

    def jac(x):
        R, t, P, X, Ri, RX, z, xx, yy, r2, rad, xd, yd, uv = model(x)
        f, cx, cy, k1, k2, k3, p1, p2 = P[cam_idx].T
        drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 ** 2
        dxd_dx = rad + 2 * xx * xx * drad + 2 * p1 * yy + 6 * p2 * xx
        dxd_dy = 2 * xx * yy * drad + 2 * p1 * xx + 2 * p2 * yy
        dyd_dx = 2 * xx * yy * drad + 2 * p1 * xx + 2 * p2 * yy
        dyd_dy = rad + 2 * yy * yy * drad + 6 * p1 * yy + 2 * p2 * xx
        # d(x,y)/dXc
        iz = 1 / z
        dn = np.zeros((n_obs, 2, 3))
        dn[:, 0, 0], dn[:, 0, 2] = iz, -xx * iz
        dn[:, 1, 1], dn[:, 1, 2] = iz, -yy * iz
        D = np.zeros((n_obs, 2, 2))
        D[:, 0, 0], D[:, 0, 1], D[:, 1, 0], D[:, 1, 1] = dxd_dx, dxd_dy, dyd_dx, dyd_dy
        J_uv_Xc = f[:, None, None] * (D @ dn) / pixel_sigma   # n,2,3
        rr, cc, vv = [], [], []
        def put(rows2, cols, vals):  # vals n,2,k ; cols n,k
            k = vals.shape[2]
            rr.append(np.repeat(np.stack([rows2[0], rows2[1]], 1)[:, :, None], k, 2).ravel())
            cc.append(np.repeat(cols[:, None, :], 2, 1).ravel())
            vv.append(vals.ravel())
        sl = slot[obs_img]
        fr = sl >= 0
        if fr.any():
            J_w = -J_uv_Xc[fr] @ _skew(RX[fr])
            J_t = J_uv_Xc[fr]
            cols = sl[fr, None] * 6 + np.arange(6)[None]
            put((rows_u[fr], rows_v[fr]), cols, np.concatenate([J_w, J_t], 2))
        if n_ri:
            full = np.zeros((n_obs, 2, 8))
            full[:, 0, 0], full[:, 1, 0] = xd, yd
            full[:, 0, 1], full[:, 1, 2] = 1, 1
            full[:, 0, 3], full[:, 1, 3] = f * xx * r2, f * yy * r2
            full[:, 0, 4], full[:, 1, 4] = f * xx * r2 ** 2, f * yy * r2 ** 2
            full[:, 0, 5], full[:, 1, 5] = f * xx * r2 ** 3, f * yy * r2 ** 3
            full[:, 0, 6], full[:, 1, 6] = f * 2 * xx * yy, f * (r2 + 2 * yy * yy)
            full[:, 0, 7], full[:, 1, 7] = f * (r2 + 2 * xx * xx), f * 2 * xx * yy
            cols = off_c + cam_idx[:, None] * n_ri + np.arange(n_ri)[None]
            put((rows_u, rows_v), cols, full[:, :, ridx] / pixel_sigma)
        J_X = J_uv_Xc @ Ri
        put((rows_u, rows_v), off_p + obs_pt[:, None] * 3 + np.arange(3)[None], J_X)
        rows = [np.concatenate(rr)]
        cols = [np.concatenate(cc)]
        vals = [np.concatenate(vv)]
        base = 2 * n_obs
        if len(gps_rows):
            Rg, tg = R[gps_rows], t[gps_rows]
            s = gsig[gps_rows, None, None]
            dCdw = -np.transpose(Rg, (0, 2, 1)) @ _skew(tg) / s
            dCdt = -np.transpose(Rg, (0, 2, 1)) / s
            blk = np.concatenate([dCdw, dCdt], 2)  # g,3,6
            r_ = base + 3 * np.arange(len(gps_rows))[:, None, None] + np.arange(3)[None, :, None]
            c_ = slot[gps_rows][:, None, None] * 6 + np.arange(6)[None, None, :]
            rows.append(np.broadcast_to(r_, blk.shape).ravel())
            cols.append(np.broadcast_to(c_, blk.shape).ravel())
            vals.append(blk.ravel())
            base += 3 * len(gps_rows)
        if len(gcp_pts):
            r_ = base + np.arange(3 * len(gcp_pts))
            c_ = (off_p + gcp_pts[:, None] * 3 + np.arange(3)[None]).ravel()
            rows.append(r_)
            cols.append(c_)
            vals.append(np.full(len(r_), 1.0 / gcp_sigma))
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, nx)).tocsr()

    # ------------------------------------------------------------------ Levenberg-Marquardt with
    # Schur complement (reduced camera system) and IRLS Huber weights
    import scipy.sparse as sp
    from scipy.linalg import cho_factor, cho_solve

    x = np.r_[np.column_stack([np.zeros((len(free), 3)), np.asarray(tvecs, float)[free]]).ravel(),
              np.asarray(intr, float)[:, ridx].ravel(), np.asarray(points, float).ravel()]

    def relinearise(x):
        """Fold the rotation increments into R0 so the analytic Jacobian is exact again."""
        w = x[:off_c].reshape(-1, 6)[:, :3]
        R0[free] = rodrigues_batch(w) @ R0[free]
        x = x.copy()
        x[:off_c].reshape(-1, 6)[:, :3] = 0
        return x

    def weights(r):
        ro = r[:2 * n_obs].reshape(-1, 2)
        e = np.linalg.norm(ro, axis=1)
        k = huber_px / pixel_sigma
        wo = np.where(e <= k, 1.0, k / np.maximum(e, 1e-12))
        return np.r_[np.repeat(wo, 2), np.ones(len(r) - 2 * n_obs)]

    def robust_cost(r):
        ro = r[:2 * n_obs].reshape(-1, 2)
        e = np.linalg.norm(ro, axis=1)
        k = huber_px / pixel_sigma
        c = np.where(e <= k, 0.5 * e * e, k * e - 0.5 * k * k).sum()
        return c + 0.5 * np.sum(r[2 * n_obs:] ** 2)

    r = resid(x)
    r0 = r.copy()
    cost = robust_cost(r)
    lam = 1e-3
    nfev = 1
    P_ = n_pt
    status = 0
    for it in range(max_nfev):
        J = jac(x)
        wv = np.sqrt(weights(r))
        Jw = sp.diags(wv) @ J
        rw = r * wv
        Jc, Jp = Jw[:, :off_p].tocsc(), Jw[:, off_p:].tocsc()
        U = (Jc.T @ Jc).toarray()
        gc = Jc.T @ rw
        gp = Jp.T @ rw
        Vs = (Jp.T @ Jp).tocoo()
        V = np.zeros((P_, 3, 3))
        V[Vs.row // 3, Vs.row % 3, Vs.col % 3] = Vs.data
        W = (Jc.T @ Jp).tocsr()
        improved = False
        rel = 0.0
        dU = np.diag(np.maximum(np.diag(U), 1e-9))
        dV = np.maximum(np.einsum("pii->pi", V), 1e-9)

        def reduce(lv):
            """Eliminate the points (Schur complement) with point damping lv."""
            Vd = V.copy()
            Vd[:, [0, 1, 2], [0, 1, 2]] += lv * dV
            Vinv = np.linalg.inv(Vd)
            Vi = sp.block_diag(list(Vinv), format="csr") if P_ < 2000 else _blockdiag(Vinv)
            WVi = W @ Vi
            return Vinv, U - (WVi @ W.T).toarray(), -(gc - WVi @ gp)

        # the reduced system is built once per iteration; extra damping trials only touch its diagonal
        lv = lam
        Vinv, S0, rhs = reduce(lv)
        for trial in range(10):
            if trial in (4, 7):          # stubborn step: re-eliminate the points with the larger damping
                lv = lam
                Vinv, S0, rhs = reduce(lv)
            Sm = S0 + lam * dU
            try:
                dc = cho_solve(cho_factor(Sm), rhs)
            except np.linalg.LinAlgError:
                dc = np.linalg.lstsq(Sm, rhs, rcond=None)[0]
            dp = -(np.einsum("pij,pj->pi", Vinv, (gp + W.T @ dc).reshape(-1, 3))).ravel()
            xn = x + np.r_[dc, dp]
            rn = resid(xn)
            nfev += 1
            cn = robust_cost(rn)
            if cn < cost:
                rel = (cost - cn) / max(cost, 1e-12)
                x, r, cost = relinearise(xn), rn, cn
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            lam *= 8
        if not improved or rel < 1e-5:
            status = 1 if improved else 2
            break
    R, t, P, X = unpack(x)
    rv = np.array([rot_to_vec(Rk) for Rk in R])
    rr = r[:2 * n_obs].reshape(-1, 2) * pixel_sigma
    info = {"initial_rms_px": float(np.sqrt(np.mean(r0[:2 * n_obs] ** 2)) * pixel_sigma),
            "rms_px": float(np.sqrt(np.mean(rr ** 2))), "nfev": nfev, "iterations": it + 1, "status": status,
            "obs_err_px": np.linalg.norm(rr, axis=1)}
    return rv, t, P, X, info


def _blockdiag(B):
    """Sparse block-diagonal matrix from (n,3,3) array."""
    import scipy.sparse as sp
    n = len(B)
    rows = (np.arange(n)[:, None, None] * 3 + np.arange(3)[None, :, None]).repeat(3, 2)
    cols = (np.arange(n)[:, None, None] * 3 + np.arange(3)[None, None, :]).repeat(3, 1)
    return sp.csr_matrix((B.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * n, 3 * n))
