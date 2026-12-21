"""Synthetic mine site (stockpiles, pit, waste dump) for demos and tests, in Arc 1950 / UTM 35S."""
from __future__ import annotations

import numpy as np

E0, N0 = 712_400.0, 7_802_300.0  # near Zvishavane-type latitude, Arc 1950 UTM 35S


def site_surface(x, y):
    xr, yr = x - E0, y - N0
    z = 1180 + 0.02 * xr - 0.015 * yr + 1.5 * np.sin(xr / 60) * np.cos(yr / 80)
    # conical stockpile r=25 h=9 at (100,100)
    r1 = np.hypot(xr - 100, yr - 100)
    z += np.clip(9 * (1 - r1 / 25), 0, None)
    # elongated stockpile (ridge)
    r2 = np.hypot((xr - 230) / 2.0, yr - 90)
    z += np.clip(6 * (1 - r2 / 18), 0, None)
    # pit: benched
    rp = np.hypot(xr - 180, yr - 240)
    z -= np.clip(np.floor((70 - rp) / 12) * 5, 0, 25)
    return z


def make_points(n=120_000, seed=0, noise=0.02):
    rng = np.random.default_rng(seed)
    x = E0 + rng.uniform(0, 320, n)
    y = N0 + rng.uniform(0, 320, n)
    z = site_surface(x, y) + rng.normal(0, noise, n)
    return np.column_stack([x, y, z])


def make_gcps(path, n=12, seed=3, swap_xy_headers=True, model_offset=(0.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    pts = np.column_stack([E0 + rng.uniform(15, 305, n), N0 + rng.uniform(15, 305, n)])
    z = site_surface(pts[:, 0], pts[:, 1])
    with open(path, "w") as f:
        if swap_xy_headers:
            f.write("Point,Y,X,Z,Type\n")  # southern African convention: Y = Easting, X = Northing
            for i, (e, nn, zz) in enumerate(zip(pts[:, 0], pts[:, 1], z)):
                f.write(f"GCP{i + 1:02d},{e:.3f},{nn:.3f},{zz:.3f},{'Check' if i % 4 == 3 else 'Control'}\n")
        else:
            f.write("Name,Easting,Northing,Elevation\n")
            for i, (e, nn, zz) in enumerate(zip(pts[:, 0], pts[:, 1], z)):
                f.write(f"GCP{i + 1:02d},{e:.3f},{nn:.3f},{zz:.3f}\n")
    return np.column_stack([pts, z])


def stockpile_toe():
    a = np.linspace(0, 2 * np.pi, 49)[:-1]
    return np.column_stack([E0 + 100 + 28 * np.cos(a), N0 + 100 + 28 * np.sin(a)])
