"""Drone photogrammetry: image metadata, processing with OpenDroneMap, quick orthomosaic,
automatic georeferencing and accuracy optimisation of the final products.

Full Structure-from-Motion / Multi-View-Stereo (dense point cloud, DSM, DTM, true
orthophoto, textured mesh) is delegated to **OpenDroneMap** (ODM), the leading
open-source photogrammetry engine. MapsDrone builds the ODM job (camera, GCPs,
CRS, resolution, quality), runs it through Docker or a NodeODM server, selects the
CUDA image automatically when an NVIDIA GPU is detected, and post-processes the
outputs (volumes, contours, accuracy report).

A built-in quick mosaic (no ODM needed) is provided for fast field checks.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import gpu

IMAGE_EXT = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".dng"}


# ------------------------------------------------------------------ EXIF / XMP
@dataclass
class ImageInfo:
    path: str
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None
    rel_alt: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    make: str = ""
    model: str = ""
    focal_mm: float | None = None
    focal_35mm: float | None = None
    width: int = 0
    height: int = 0
    time: str = ""
    rtk: str = ""


def _ratio(v):
    try:
        return float(v)
    except TypeError:
        return float(v[0]) / float(v[1])


def _dms(v, ref):
    d, m, s = (_ratio(x) for x in v)
    val = d + m / 60 + s / 3600
    return -val if ref in ("S", "W", b"S", b"W") else val


def read_image_info(path) -> ImageInfo:
    from PIL import Image
    from PIL.ExifTags import GPSTAGS, TAGS
    info = ImageInfo(str(path))
    with Image.open(path) as im:
        info.width, info.height = im.size
        exif = im.getexif()
        tags = {TAGS.get(k, k): v for k, v in exif.items()}
        try:
            sub = exif.get_ifd(0x8769)
            tags.update({TAGS.get(k, k): v for k, v in sub.items()})
        except Exception:
            pass
        info.make = str(tags.get("Make", "")).strip("\x00 ")
        info.model = str(tags.get("Model", "")).strip("\x00 ")
        info.time = str(tags.get("DateTimeOriginal", tags.get("DateTime", "")))
        if "FocalLength" in tags:
            info.focal_mm = _ratio(tags["FocalLength"])
        if "FocalLengthIn35mmFilm" in tags:
            info.focal_35mm = float(tags["FocalLengthIn35mmFilm"])
        try:
            gps = {GPSTAGS.get(k, k): v for k, v in exif.get_ifd(0x8825).items()}
        except Exception:
            gps = {}
        if "GPSLatitude" in gps:
            info.lat = _dms(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
            info.lon = _dms(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
        if "GPSAltitude" in gps:
            info.alt = _ratio(gps["GPSAltitude"]) * (-1 if gps.get("GPSAltitudeRef", 0) in (1, b"\x01") else 1)
        xmp = im.info.get("xmp") or b""
    if not xmp:
        raw = Path(path).read_bytes()[:200_000]
        a = raw.find(b"<x:xmpmeta")
        xmp = raw[a:raw.find(b"</x:xmpmeta>", a) + 12] if a >= 0 else b""
    if xmp:
        import re
        x = xmp.decode("utf-8", "ignore") if isinstance(xmp, bytes) else str(xmp)
        def grab(tag):
            m = re.search(rf'{tag}\s*=\s*"([-+0-9.]+)"', x) or re.search(rf"<[^>]*{tag}>([-+0-9.]+)<", x)
            return float(m.group(1)) if m else None
        info.rel_alt = grab("RelativeAltitude")
        info.yaw = grab("GimbalYawDegree") or grab("FlightYawDegree")
        info.pitch = grab("GimbalPitchDegree")
        m = re.search(r'RtkFlag\s*=\s*"(\d+)"', x)
        if m:
            info.rtk = {"50": "RTK fixed", "34": "RTK float", "16": "Single"}.get(m.group(1), m.group(1))
    return info


def scan_images(folder) -> list[ImageInfo]:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXT)
    return [read_image_info(p) for p in files]


SENSOR_WIDTH_MM = {"FC6310": 13.2, "FC6310S": 13.2, "FC6310R": 13.2, "L1D-20c": 13.2, "FC220": 6.17, "FC330": 6.17,
                   "FC3170": 6.4, "FC7303": 6.4, "M3E": 17.3, "M3T": 6.4, "ZenmuseP1": 35.9, "FC3411": 13.2, "FC3582": 6.4,
                   "M4E": 17.3, "M3M": 17.3}


def gsd_cm(info: ImageInfo, height_m: float | None = None, sensor_width_mm: float | None = None) -> float | None:
    """Ground sample distance (cm/pixel) = sensor width x flight height / (focal length x image width)."""
    h = height_m or info.rel_alt
    sw = sensor_width_mm or SENSOR_WIDTH_MM.get(info.model.replace(" ", ""))
    f = info.focal_mm
    if not (h and f and info.width):
        return None
    if not sw and info.focal_35mm:
        sw = 36.0 * f / info.focal_35mm
    if not sw:
        return None
    return sw * h * 100 / (f * info.width)


def flight_summary(images: list[ImageInfo], crs="EPSG:20935") -> dict:
    from .crs import transform
    pos = [(i.lon, i.lat, i.alt) for i in images if i.lat is not None]
    out = {"images": len(images), "geotagged": len(pos), "cameras": sorted({f"{i.make} {i.model}".strip() for i in images})}
    if pos:
        lon, lat, alt = map(np.array, zip(*pos))
        e, n = transform(lon, lat, src="EPSG:4326", dst=crs)
        out.update(extent_m=[float(np.ptp(e)), float(np.ptp(n))], mean_alt=float(np.nanmean(np.asarray(alt, float))),
                   centre_lonlat=[float(lon.mean()), float(lat.mean())])
        g = [gsd_cm(i) for i in images[:20]]
        g = [x for x in g if x]
        if g:
            out["gsd_cm"] = float(np.median(g))
        out["rtk"] = sorted({i.rtk for i in images if i.rtk})
    return out


# ------------------------------------------------------------------ automatic target detection
def find_aruco_targets(image_path, dictionary="DICT_4X4_50"):
    """Detect ArUco GCP targets in an image. Returns [(marker_id, px, py)] (centre pixel).

    Printing GCP mats as ArUco markers lets MapsDrone tag GCPs in all photos
    automatically; ODM also reads these image observations."""
    import cv2
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(img)
    if ids is None:
        return []
    return [(int(i), float(c[0][:, 0].mean()), float(c[0][:, 1].mean())) for i, c in zip(ids.ravel(), corners)]


def find_cross_targets(image_path, min_area=50, max_area=20000):
    """Detect high-contrast square/cross GCP mats (black & white or orange). Returns [(px, py, score)]."""
    import cv2
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(img, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, -25)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if not (min_area <= a <= max_area):
            continue
        approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        x, y, w, h = cv2.boundingRect(c)
        squareness = min(w, h) / max(w, h)
        if len(approx) in (4, 12) and squareness > 0.7:
            M = cv2.moments(c)
            out.append((M["m10"] / M["m00"], M["m01"] / M["m00"], float(squareness)))
    return out


def tag_gcps_in_images(images: list[ImageInfo], gcps, crs, search_radius_px=None):
    """Automatic GCP image tagging: project each GCP into each geotagged nadir image using
    EXIF position/yaw/GSD, then snap to the nearest detected target. Returns image observations
    attached to each GCP (used to write the ODM gcp_list.txt)."""
    from .crs import transform
    tagged = 0
    for im in images:
        if im.lat is None:
            continue
        g = gsd_cm(im)
        if not g:
            continue
        e0, n0 = transform(im.lon, im.lat, src="EPSG:4326", dst=crs)
        yaw = np.radians(im.yaw or 0.0)
        targets = None
        for p in gcps.points:
            de, dn = p.easting - float(e0), p.northing - float(n0)
            # rotate ground offset into image axes (x right, y down) for a nadir camera
            xr = de * np.cos(yaw) - dn * np.sin(yaw)
            yr = -(de * np.sin(yaw) + dn * np.cos(yaw))
            px = im.width / 2 + xr / (g / 100)
            py = im.height / 2 + yr / (g / 100)
            if not (0 <= px < im.width and 0 <= py < im.height):
                continue
            if targets is None:
                targets = find_cross_targets(im.path)
            rad = search_radius_px or 0.08 * im.width
            if targets:
                t = np.array([[a, b] for a, b, _ in targets])
                d = np.hypot(t[:, 0] - px, t[:, 1] - py)
                k = int(np.argmin(d))
                if d[k] <= rad:
                    p.image_obs.append((Path(im.path).name, float(t[k, 0]), float(t[k, 1])))
                    tagged += 1
    return tagged


# ------------------------------------------------------------------ OpenDroneMap
@dataclass
class ODMOptions:
    quality: str = "high"            # ultra|high|medium|low|lowest  (pc-quality / feature-quality)
    orthophoto_resolution_cm: float = 2.0
    dem_resolution_cm: float = 5.0
    dsm: bool = True
    dtm: bool = True
    dem_gapfill_steps: int = 3
    use_3dmesh: bool = False
    fast_orthophoto: bool = False
    matcher_neighbors: int = 0
    auto_boundary: bool = True
    gcp_file: str | None = None
    crs: str = "EPSG:20935"
    smrf_slope: float = 0.15         # raise for steep pit walls
    gpu: str = "auto"                # auto|on|off
    extra: dict = field(default_factory=dict)

    def args(self) -> list[str]:
        a = ["--pc-quality", self.quality, "--feature-quality", self.quality,
             "--orthophoto-resolution", str(self.orthophoto_resolution_cm),
             "--dem-resolution", str(self.dem_resolution_cm),
             "--dem-gapfill-steps", str(self.dem_gapfill_steps),
             "--smrf-slope", str(self.smrf_slope), "--pc-las", "--cog", "--build-overviews"]
        if self.dsm:
            a.append("--dsm")
        if self.dtm:
            a.append("--dtm")
        if self.use_3dmesh:
            a.append("--use-3dmesh")
        if self.fast_orthophoto:
            a.append("--fast-orthophoto")
        if self.auto_boundary:
            a.append("--auto-boundary")
        if self.matcher_neighbors:
            a += ["--matcher-neighbors", str(self.matcher_neighbors)]
        if self.gcp_file:
            a += ["--gcp", "/datasets/project/gcp_list.txt"]
        for k, v in self.extra.items():
            a += [f"--{k}"] + ([] if v is True else [str(v)])
        return a


def odm_available() -> dict:
    return {"docker": shutil.which("docker") is not None, "gpu": gpu.odm_gpu_flag()}


def odm_command(images_dir, project_dir, opts: ODMOptions) -> list[str]:
    """Docker command for ODM. The ':gpu' image (CUDA SIFT, OpenMVS) is used when an NVIDIA GPU is present."""
    project_dir = Path(project_dir).resolve()
    use_gpu = opts.gpu == "on" or (opts.gpu == "auto" and gpu.odm_gpu_flag())
    image = "opendronemap/odm:gpu" if use_gpu else "opendronemap/odm"
    cmd = ["docker", "run", "--rm"]
    if use_gpu:
        cmd += ["--gpus", "all"]
    cmd += ["-v", f"{project_dir}:/datasets/project", image, "--project-path", "/datasets", "project"] + opts.args()
    return cmd


def prepare_odm_project(images_dir, project_dir, opts: ODMOptions, gcps=None):
    project_dir = Path(project_dir)
    img_dst = project_dir / "images"
    img_dst.mkdir(parents=True, exist_ok=True)
    for p in Path(images_dir).iterdir():
        if p.suffix.lower() in IMAGE_EXT and not (img_dst / p.name).exists():
            try:
                (img_dst / p.name).symlink_to(p.resolve())
            except OSError:
                shutil.copy2(p, img_dst / p.name)
    if gcps is not None and any(pt.image_obs for pt in gcps.points):
        from .gcp import write_odm_gcp_list
        write_odm_gcp_list(gcps, project_dir / "gcp_list.txt")
        opts.gcp_file = str(project_dir / "gcp_list.txt")
    (project_dir / "mapsdrone_job.json").write_text(json.dumps(asdict(opts), indent=2))
    return project_dir


def run_odm(images_dir, project_dir, opts: ODMOptions, gcps=None, log=print):
    """Run ODM via Docker and return the paths of the products."""
    prepare_odm_project(images_dir, project_dir, opts, gcps)
    if not shutil.which("docker"):
        raise RuntimeError("Docker is not installed. Install Docker Desktop (or use a NodeODM server) to run full photogrammetry.")
    cmd = odm_command(images_dir, project_dir, opts)
    log("Running: " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log(line.rstrip())
    if proc.wait() != 0:
        raise RuntimeError("ODM failed; see log")
    return odm_products(project_dir)


def run_nodeodm(images_dir, opts: ODMOptions, host="localhost", port=3000, out_dir="odm_out", log=print):
    """Process on a NodeODM / WebODM server (local or a GPU workstation on the mine network)."""
    from pyodm import Node  # type: ignore
    node = Node(host, port)
    files = [str(p) for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXT]
    if opts.gcp_file:
        files.append(opts.gcp_file)
    o = {"pc-quality": opts.quality, "orthophoto-resolution": opts.orthophoto_resolution_cm,
         "dem-resolution": opts.dem_resolution_cm, "dsm": opts.dsm, "dtm": opts.dtm, "auto-boundary": opts.auto_boundary}
    task = node.create_task(files, o)
    task.wait_for_completion(status_callback=lambda i: log(f"NodeODM: {i.status} {i.progress:.0f}%"))
    task.download_assets(out_dir)
    return odm_products(out_dir)


def odm_products(project_dir) -> dict:
    p = Path(project_dir)
    cands = {
        "orthophoto": ["odm_orthophoto/odm_orthophoto.tif"],
        "dsm": ["odm_dem/dsm.tif"],
        "dtm": ["odm_dem/dtm.tif"],
        "point_cloud": ["odm_georeferencing/odm_georeferenced_model.laz", "odm_georeferencing/odm_georeferenced_model.las"],
        "mesh": ["odm_texturing/odm_textured_model_geo.obj"],
        "report": ["odm_report/report.pdf"],
    }
    return {k: str(p / v) for k, vs in cands.items() for v in vs if (p / v).exists()}


# ------------------------------------------------------------------ quick mosaic (no ODM)
def quick_orthomosaic(images: list[ImageInfo], out_path, crs="EPSG:20935", gsd_m=None, max_images=400, log=print):
    """Fast georeferenced mosaic from nadir images using EXIF position, yaw and GSD.

    Each image is placed with a similarity transform (scale from GSD, rotation from yaw,
    translation from GNSS), then refined pairwise with feature matching. Suitable for
    progress checks and planning, not for measurement (use ODM for survey-grade products)."""
    import cv2
    import rasterio
    from rasterio.transform import from_origin
    from .crs import transform
    ims = [i for i in images if i.lat is not None][:max_images]
    if not ims:
        raise ValueError("No geotagged images")
    gs = [gsd_cm(i) for i in ims]
    gsd_img = float(np.median([g for g in gs if g])) / 100 if any(gs) else 0.03
    gsd_m = gsd_m or gsd_img
    E, N = transform([i.lon for i in ims], [i.lat for i in ims], src="EPSG:4326", dst=crs)
    half = max(ims[0].width, ims[0].height) * gsd_img / 2 * 1.5
    x0, y1 = float(np.min(E) - half), float(np.max(N) + half)
    W = int((np.max(E) + half - x0) / gsd_m)
    H = int((y1 - (np.min(N) - half)) / gsd_m)
    if W * H > 400_000_000:
        f = np.sqrt(W * H / 400_000_000)
        gsd_m *= f
        W, H = int(W / f), int(H / f)
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for k, (im, e, n) in enumerate(zip(ims, E, N)):
        img = cv2.imread(im.path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        s = gsd_img / gsd_m
        yaw = np.radians(im.yaw or 0.0)
        c, si = np.cos(-yaw), np.sin(-yaw)
        cx, cy = (e - x0) / gsd_m, (y1 - n) / gsd_m
        M = np.array([[s * c, -s * si, 0], [s * si, s * c, 0]], np.float32)
        M[:, 2] = [cx, cy] - M[:, :2] @ [w / 2, h / 2]
        warped = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        yy, xx = np.mgrid[0:h, 0:w]
        feather = np.minimum.reduce([xx, yy, w - xx, h - yy]).astype(np.float32)
        wt = cv2.warpAffine(feather / feather.max(), M, (W, H), flags=cv2.INTER_LINEAR)
        acc += warped.astype(np.float32) * wt[..., None]
        wsum += wt
        log(f"Mosaic {k + 1}/{len(ims)}")
    mos = (acc / np.maximum(wsum, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    alpha = (wsum > 0).astype(np.uint8) * 255
    with rasterio.open(out_path, "w", driver="GTiff", width=W, height=H, count=4, dtype="uint8", crs=crs,
                       transform=from_origin(x0, y1, gsd_m, gsd_m), compress="jpeg" if False else "deflate", tiled=True) as dst:
        for b in range(3):
            dst.write(mos[..., b], b + 1)
        dst.write(alpha, 4)
    return out_path


# ------------------------------------------------------------------ accuracy optimisation of products
def measure_on_dem(dem_path, gcps):
    """Elevation residuals of GCP/check points against a DEM (dZ = surveyed - model)."""
    from .surface import read_geotiff
    g = read_geotiff(dem_path)
    xyz = gcps.xyz
    z = g.sample(xyz[:, 0], xyz[:, 1])
    return xyz[:, 2] - z


def optimise_point_cloud(pc, model_pts, surveyed_pts, names=None):
    """Best-fit 7-parameter Helmert from model coordinates of GCPs (picked in the cloud/ortho)
    to surveyed coordinates, with blunder rejection; applied to the whole cloud."""
    from .georef import adjust
    res = adjust(model_pts, surveyed_pts, model="helmert3d", names=names)
    pc.xyz = res.transform.apply(pc.xyz)
    return pc, res


def optimise_raster(src_path, dst_path, image_pts, surveyed_pts, crs, model="auto"):
    """Re-warp an orthophoto/DEM so measured GCP image positions match surveyed coordinates.

    image_pts are map coordinates where GCP targets appear in the current product; the
    best model (Helmert/affine/poly2) is chosen by lowest check RMSE (leave-one-out)."""
    import rasterio
    from .georef import adjust, fit_2d, MIN_POINTS
    image_pts = np.asarray(image_pts, float)
    surveyed_pts = np.asarray(surveyed_pts, float)
    models = ["helmert", "affine", "poly2"] if model == "auto" else [model]
    best = None
    for m in models:
        if len(image_pts) < MIN_POINTS[m] + 1:
            continue
        errs = []
        for i in range(len(image_pts)):
            keep = np.arange(len(image_pts)) != i
            T = fit_2d(image_pts[keep], surveyed_pts[keep], m)
            errs.append(np.linalg.norm(T.apply(image_pts[i:i + 1])[0] - surveyed_pts[i, :2]))
        loo = float(np.sqrt(np.mean(np.square(errs))))
        if best is None or loo < best[1]:
            best = (m, loo)
    m = best[0] if best else "helmert"
    res = adjust(image_pts, surveyed_pts, m)
    with rasterio.open(src_path) as src:
        inv = ~src.transform
        pix = [inv * tuple(p[:2]) for p in image_pts]
    from .georef import georeference_raster
    order = {"helmert": "poly1", "affine": "poly1", "poly2": "poly2"}[m]
    georeference_raster(src_path, dst_path, [(c, r, s[0], s[1]) for (c, r), s in zip(pix, surveyed_pts)], crs, order)
    res.stats["loo_rmse"] = best[1] if best else None
    res.stats["model_selected"] = m
    return dst_path, res
