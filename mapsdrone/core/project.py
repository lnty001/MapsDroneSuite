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
    analyses: list = field(default_factory=list)   # {"title", "rows", "note"} from the analysis tools
    gcps: object = None
    adjustment: object = None
    path: str = ""
    client: str = ""
    notes: str = ""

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

    # ------------------------------------------------------------------ persistence
    # A project is one file, <name>.mdsproj: a zip archive holding project.json plus the layer data
    # (GeoTIFF surfaces, LAZ clouds, compressed arrays, and pickled vectors / contours / GCPs / volumes).
    # Older projects saved as a folder with project.json are still opened.
    def save(self, path):
        import pickle
        import shutil
        import tempfile
        import zipfile
        from .lidar import write_las
        from .surface import write_geotiff
        path = Path(path)
        as_folder = path.suffix.lower() != ".mdsproj"
        work = path if as_folder else Path(tempfile.mkdtemp(prefix="mdsproj_"))
        work.mkdir(parents=True, exist_ok=True)
        meta = {"format": "MapsDrone project", "version": 2, "name": self.name, "crs": self.crs, "mine": self.mine,
                "site": self.site, "surveyor": self.surveyor, "client": self.client, "notes": self.notes, "layers": []}
        for i, l in enumerate(self.layers):
            entry = {"name": l.name, "kind": l.kind, "source": l.source, "visible": l.visible}
            try:
                if l.kind == "surface":
                    f = f"layer{i}.tif"
                    write_geotiff(l.data, work / f)
                    (work / f"layer{i}.meta.pkl").write_bytes(pickle.dumps(dict(l.data.meta)))
                elif l.kind == "cloud":
                    f = f"layer{i}.laz"
                    write_las(l.data, work / f)
                elif l.kind == "points":
                    f = f"layer{i}.npy"
                    np.save(work / f, np.asarray(l.data))
                elif l.kind == "ortho":
                    f = f"layer{i}.npz"
                    np.savez_compressed(work / f, rgb=np.asarray(l.data["rgb"]), extent=np.asarray(l.data["extent"], float),
                                        path=str(l.data.get("path", "")))
                else:  # contours, vector, gcps, volume and other Python objects
                    f = f"layer{i}.pkl"
                    (work / f).write_bytes(pickle.dumps(l.data, protocol=pickle.HIGHEST_PROTOCOL))
                entry["file"] = f
            except Exception as exc:  # keep saving the rest; report the layer
                entry["error"] = f"{type(exc).__name__}: {exc}"
            meta["layers"].append(entry)
        extras = {"gcps": self.gcps, "adjustment": self.adjustment, "volumes": self.volumes, "analyses": self.analyses}
        try:
            (work / "extras.pkl").write_bytes(pickle.dumps(extras, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception as exc:
            meta["extras_error"] = str(exc)
        (work / "project.json").write_text(json.dumps(meta, indent=2))
        if not as_folder:
            tmp = path.with_suffix(".mdsproj.tmp")
            with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
                for f in sorted(work.iterdir()):
                    comp = zipfile.ZIP_STORED if f.suffix in (".laz", ".npz", ".tif") else zipfile.ZIP_DEFLATED
                    z.write(f, f.name, compress_type=comp)
            tmp.replace(path)          # atomic: a failed save never destroys the previous file
            shutil.rmtree(work, ignore_errors=True)
        self.path = str(path)
        if self.name in ("", "Untitled"):
            self.name = path.stem
        return path

    @classmethod
    def load(cls, path):
        import pickle
        import tempfile
        import zipfile
        from .lidar import read
        from .surface import read_geotiff
        path = Path(path)
        if path.name == "project.json":
            path = path.parent
        if path.is_dir():
            folder = path
        else:
            folder = Path(tempfile.mkdtemp(prefix="mdsproj_open_"))
            with zipfile.ZipFile(path) as z:
                z.extractall(folder)
        meta = json.loads((folder / "project.json").read_text())
        p = cls(meta.get("name", path.stem), meta.get("crs", DEFAULT_CRS), meta.get("mine", ""), meta.get("site", ""),
                meta.get("surveyor", ""), path=str(path))
        p.client, p.notes = meta.get("client", ""), meta.get("notes", "")
        p.load_errors = []
        for e in meta["layers"]:
            f = e.get("file")
            if not f:
                continue
            try:
                kind = e["kind"]
                if kind == "surface":
                    data = read_geotiff(folder / f)
                    mp = folder / f.replace(".tif", ".meta.pkl")
                    if mp.exists():
                        data.meta.update(pickle.loads(mp.read_bytes()))
                elif kind == "cloud":
                    data = read(folder / f, meta.get("crs", ""))
                elif kind == "points":
                    data = np.load(folder / f)
                elif kind == "ortho":
                    z = np.load(folder / f)
                    data = {"rgb": z["rgb"], "extent": tuple(z["extent"].tolist()), "path": str(z["path"])}
                else:
                    data = pickle.loads((folder / f).read_bytes())
                p.layers.append(Layer(e["name"], kind, data, e.get("visible", True), e.get("source", "")))
            except Exception as exc:
                p.load_errors.append(f"{e['name']}: {type(exc).__name__}: {exc}")
        ex = folder / "extras.pkl"
        if ex.exists():
            try:
                extras = pickle.loads(ex.read_bytes())
                p.gcps, p.adjustment, p.volumes = extras.get("gcps"), extras.get("adjustment"), extras.get("volumes") or []
                p.analyses = extras.get("analyses") or []
            except Exception as exc:
                p.load_errors.append(f"GCPs/volumes: {exc}")
        return p
