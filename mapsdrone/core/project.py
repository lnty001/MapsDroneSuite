"""Project container: holds all layers and settings, saves to a .mdsproj folder (JSON + data files)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .crs import DEFAULT_CRS


@dataclass
class Layer:
    name: str
    kind: str          # points | cloud | surface | contours | ortho | vector | gcps | volume
    data: object
    visible: bool = True
    source: str = ""


@dataclass
class Project:
    name: str = "Untitled"
    crs: str = DEFAULT_CRS
    mine: str = ""
    site: str = ""
    surveyor: str = ""
    layers: list[Layer] = field(default_factory=list)
    volumes: list = field(default_factory=list)
    gcps: object = None
    adjustment: object = None
    path: str = ""

    def add(self, name, kind, data, source=""):
        base, k = name, 2
        while any(l.name == name for l in self.layers):
            name = f"{base} ({k})"
            k += 1
        lyr = Layer(name, kind, data, True, source)
        self.layers.append(lyr)
        return lyr

    def get(self, kind=None):
        return [l for l in self.layers if kind is None or l.kind == kind]

    def save(self, folder):
        from .surface import write_geotiff
        from .lidar import write_las
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"name": self.name, "crs": self.crs, "mine": self.mine, "site": self.site, "surveyor": self.surveyor, "layers": []}
        for i, l in enumerate(self.layers):
            entry = {"name": l.name, "kind": l.kind, "source": l.source, "visible": l.visible}
            if l.kind == "surface":
                f = f"layer{i}.tif"
                write_geotiff(l.data, folder / f)
                entry["file"] = f
            elif l.kind == "cloud":
                f = f"layer{i}.laz"
                write_las(l.data, folder / f)
                entry["file"] = f
            elif l.kind == "points":
                f = f"layer{i}.npy"
                np.save(folder / f, np.asarray(l.data))
                entry["file"] = f
            meta["layers"].append(entry)
        (folder / "project.json").write_text(json.dumps(meta, indent=2))
        self.path = str(folder)
        return folder

    @classmethod
    def load(cls, folder):
        from .surface import read_geotiff
        from .lidar import read
        folder = Path(folder)
        meta = json.loads((folder / "project.json").read_text())
        p = cls(meta["name"], meta["crs"], meta.get("mine", ""), meta.get("site", ""), meta.get("surveyor", ""), path=str(folder))
        for e in meta["layers"]:
            f = e.get("file")
            if not f:
                continue
            data = {"surface": lambda: read_geotiff(folder / f), "cloud": lambda: read(folder / f),
                    "points": lambda: np.load(folder / f)}[e["kind"]]()
            p.layers.append(Layer(e["name"], e["kind"], data, e.get("visible", True), e.get("source", "")))
        return p
